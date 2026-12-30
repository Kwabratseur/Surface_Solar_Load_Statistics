"""The radiation on surfaces and what it does there: for years of weather at once, or for this very moment."""
import csv
from dataclasses import dataclass

import numpy as np

from . import sky, sun
from .clouds import CloudModel, clear_mean
from .house import House
from .surfaces import Surface

PARTS = 4                         # a step is worked out in quarters, because the sun moves within an hour


def _surfaces(surfaces):
    if isinstance(surfaces, House):
        surfaces = surfaces.surfaces()
    out = [surfaces] if isinstance(surfaces, Surface) else list(surfaces)
    names = [s.name for s in out]
    if len(set(names)) != len(names):
        raise ValueError("every surface needs its own name")
    return out


@dataclass
class Result:
    """``times`` are the starts of the steps (UTC). ``surfaces`` is {name: {part: W/m2, "total": W/m2, "load": W}}."""
    times: np.ndarray
    step: int
    elevation: np.ndarray
    azimuth: np.ndarray
    ghi: np.ndarray
    dhi: np.ndarray
    dni: np.ndarray
    temp: np.ndarray | None
    surfaces: dict
    about: dict

    def monthly(self, name, key="load"):
        """[year][month] sums: kWh for "load", kWh/m2 for a part or "total"."""
        m = self.times.astype("datetime64[M]").astype(int)
        year = m // 12 - m[0] // 12
        out = np.zeros((year[-1] + 1, 12))
        np.add.at(out, (year, m % 12), self.surfaces[name][key])
        return out * self.step / 3.6e6

    def typical_day(self, name, month, key="load", levels=(0.1, 0.5, 0.9)):
        """Quantiles per step of the day in a month (0..11): {"mean": [...], level: [...]}."""
        k = self.times.astype("datetime64[M]").astype(int) % 12 == month
        t, v = self.times[k], self.surfaces[name][key][k]
        slot = (t - t.astype("datetime64[D]")).astype(int) // self.step
        by = [v[slot == s] for s in range(86400 // self.step)]
        return {"mean": np.array([b.mean() if len(b) else 0.0 for b in by]),
                **{p: np.array([np.quantile(b, p) if len(b) else 0.0 for b in by]) for p in levels}}

    def columns(self, parts=True):
        """(names, arrays) of the whole table, as it is written to a file; without ``parts`` only load and total."""
        cols = [("sun_elevation_deg", self.elevation), ("sun_azimuth_deg", self.azimuth), ("ghi_wm2", self.ghi),
                ("dhi_wm2", self.dhi), ("dni_wm2", self.dni)]
        if self.temp is not None:
            cols.append(("temp_c", self.temp))
        for name, s in self.surfaces.items():
            cols += [(f"{name}.{key}_{'w' if key == 'load' else 'wm2'}", s[key]) for key in ("load", "total", *(sky.COMPONENTS if parts else ()))]
        return [c[0] for c in cols], [c[1] for c in cols]

    def to_csv(self, file, parts=True):
        """Write the table: a time (UTC, start of the step) and a column for every quantity."""
        names, arrays = self.columns(parts)
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["time_utc", *names])
        stamps = np.datetime_as_string(self.times, unit="s")
        for i in range(0, len(stamps), 20000):
            block = [np.char.mod("%.1f", np.nan_to_num(a[i:i + 20000]) + 0.0) for a in arrays]
            writer.writerows(zip((s + "Z" for s in stamps[i:i + 20000]), *block))

    def to_npz(self, file, parts=True):
        """The same table for numpy: one array per column."""
        names, arrays = self.columns(parts)
        np.savez_compressed(file, time_utc=self.times, **dict(zip(names, (np.asarray(a, "float32") for a in arrays))))


def calculate(weather, surfaces, albedo=0.2, step=None, clouds=None):
    """The loads on ``surfaces`` (a House, a Surface or a list) for all of ``weather``.

    ``albedo`` is the reflection of the ground, one number or twelve. ``step`` is the wished step in seconds, the one of
    the weather or a finer one: a measured hour is then spread like a clear sky would. A gap in the weather is filled
    with the median of ``clouds``, or else with the mean of the same month."""
    surfaces = _surfaces(surfaces)
    step = int(step or weather.step)
    if weather.step % step or step < 60:
        raise ValueError(f"the step has to divide the {weather.step} s of the weather")
    out_parts = weather.step // step                             # steps in the result per sample of the weather
    inner = max(1, -(-PARTS // out_parts)) if weather.step >= 1800 else 1
    n = out_parts * inner                                        # calculated moments per sample
    fine = weather.step / n
    shift = np.round((np.arange(n) + 0.5) * fine - weather.step / 2).astype("timedelta64[s]")
    t = (sun.utc(weather.times)[:, None] + shift[None, :])
    el, az = (a.reshape(t.shape) for a in sun.position(t.ravel(), weather.lat, weather.lon))
    extra = sun.extraterrestrial(t.ravel()).reshape(t.shape)
    clear = sun.clear_sky(el)
    mean = clear.mean(axis=1)
    ghi = _filled(weather, mean, clouds)
    # spread every sample over its moments in the shape of a clear sky; light without a sun is even
    with np.errstate(divide="ignore", invalid="ignore"):
        g = np.where(mean[:, None] > 1.0, ghi[:, None] * clear / mean[:, None], ghi[:, None])
        top = (extra * np.sin(np.radians(np.maximum(el, 0)))).mean(axis=1)
        share = np.where(top > 1.0, sky.diffuse_fraction(ghi / np.maximum(top, 1.0)), 1.0)
        if weather.dhi is not None:
            measured = weather.dhi / np.where(weather.ghi > 0, weather.ghi, np.nan)
            share = np.where(np.isfinite(measured), np.clip(measured, 0, 1), share)
    dhi, dni = sky.split(g, el, share[:, None])
    temp = None if weather.temp is None else np.repeat(weather.temp, n).reshape(t.shape)
    monthly = np.broadcast_to(np.asarray(albedo, float), 12)
    ground = monthly[t.astype("datetime64[M]").astype(int) % 12]

    def back(a):                                                 # from the moments to the steps of the result
        return a.reshape(-1, inner).mean(axis=1)

    out = {s.name: {k: back(v) for k, v in _on(s, g, dhi, dni, el, az, extra, ground, temp).items()} for s in surfaces}
    starts = (sun.utc(weather.times)[:, None] - np.timedelta64(weather.step // 2, "s")
              + (np.arange(out_parts) * step).astype("timedelta64[s]")).ravel()
    middle = inner // 2
    pick = lambda a: a.reshape(-1, inner)[:, middle]
    return Result(starts, step, pick(el), pick(az), back(g), back(dhi), back(dni), None if temp is None else back(temp), out,
                  {"lat": weather.lat, "lon": weather.lon, "weather": weather.source, "surfaces": [s.as_dict() for s in surfaces]})


def _filled(weather, clear, clouds):
    ghi = np.asarray(weather.ghi, float)
    hole = ~np.isfinite(ghi)
    if not hole.any():
        return ghi
    if clouds is not None:
        return np.where(hole, clouds.index(weather.times, 0.5) * clear, ghi)
    month = weather.times.astype("datetime64[M]").astype(int) % 12
    out = np.where(hole, 0.0, ghi)
    for m in range(12):
        k = ~hole & (month == m)
        index = ghi[k].sum() / max(clear[k].sum(), 1.0) if k.any() else 0.5
        out = np.where(hole & (month == m), index * clear, out)
    return out


def _on(s, ghi, dhi, dni, el, az, extra, albedo, temp):
    parts = sky.on_surface(s.tilt, s.azimuth, ghi, dhi, dni, el, az, extra, albedo)
    lit = s.sunlit(el, az)
    parts["beam"], parts["circumsolar"] = parts["beam"] * lit, parts["circumsolar"] * lit
    # the horizon was held to at most the rest of the diffuse light before the shade was taken off
    parts["horizon"] = np.maximum(parts["horizon"], -(parts["isotropic"] + parts["circumsolar"]))
    out = {k: parts[k] for k in sky.COMPONENTS}
    out["total"] = sum(parts.values())
    out["load"] = np.maximum(s.load(parts, sky.incidence(s.tilt, s.azimuth, el, az), temp), 0.0)
    return out


class SolarLoads:
    """The loads of this moment, for software that runs live: a controller, a simulator, a home automation.

        sun = SolarLoads(52.27, 6.89, house_or_surfaces, clouds=CloudModel.load("twenthe"))
        sun.at(now, ghi=420)["living room"]["load"]          # W through the window
        sun.from_panel(now, 1850, panel)                     # the same, from the power of the solar panels
        sun.outlook(hours, now, ghi=420)                     # W with 10, 50 and 90 % chance
    """

    def __init__(self, lat, lon, surfaces, clouds=None, albedo=0.2):
        self.lat, self.lon = float(lat), float(lon)
        self.surfaces = _surfaces(surfaces)
        self.clouds = CloudModel.load(clouds) if isinstance(clouds, str) else clouds
        self.albedo = np.broadcast_to(np.asarray(albedo, float), 12)

    def at(self, when, ghi, dhi=None, temp=None):
        """{name: {part: W/m2, "total": W/m2, "load": W}} for one moment (numbers) or a list of them (arrays)."""
        t = sun.utc(when)
        out = self._work(self.surfaces, t, np.broadcast_to(np.asarray(ghi, float), t.shape), dhi, temp)
        one = not isinstance(when, (list, tuple)) and np.ndim(when) == 0
        return {n: {k: float(v[0]) if one else v for k, v in s.items()} for n, s in out.items()}

    def _work(self, surfaces, t, ghi, dhi=None, temp=None):
        el, az = sun.position(t, self.lat, self.lon)
        extra = sun.extraterrestrial(t)
        ghi = np.maximum(np.nan_to_num(ghi), 0.0)
        top = extra * np.sin(np.radians(np.maximum(el, 0)))
        share = np.where(top > 1.0, sky.diffuse_fraction(ghi / np.maximum(top, 1.0)), 1.0)
        if dhi is not None:
            share = np.clip(np.asarray(dhi, float) / np.maximum(ghi, 1e-9), 0, 1)
        diffuse, dni = sky.split(ghi, el, share)
        ground = self.albedo[t.astype("datetime64[M]").astype(int) % 12]
        temp = None if temp is None else np.asarray(temp, float)
        return {s.name: _on(s, ghi, diffuse, dni, el, az, extra, ground, temp) for s in surfaces}

    def radiation_from_panel(self, when, power, panel, temp=None):
        """Global horizontal radiation (W/m2) that explains the ``power`` (W) of solar panels: nan when the sun is too
        low, or when no sky gives so much."""
        t = sun.utc(when)
        power = np.broadcast_to(np.asarray(power, float), t.shape)
        clear = sun.clear_sky(sun.position(t, self.lat, self.lon)[0])
        tries = np.linspace(0, 1.4, 141)
        many = np.array([self._work([panel], t, clear * x, None, temp)[panel.name]["load"] for x in tries])
        many = np.maximum.accumulate(many, axis=0)               # behind the sun more light can mean less diffuse
        out = np.full(t.shape, np.nan)
        for i in range(len(t)):
            # a small surplus over the brightest sky is the panel being better than its figures
            if clear[i] > 20 and np.isfinite(power[i]) and 0 <= power[i] <= many[-1, i] * 1.1:
                out[i] = np.interp(power[i], many[:, i] + tries * 1e-6, tries) * clear[i]
        return out

    def from_panel(self, when, power, panel, temp=None):
        """The loads from the measured or predicted ``power`` (W) of ``panel`` (a Surface of the kind "panel")."""
        t = sun.utc(when)
        ghi = self.radiation_from_panel(t, power, panel, temp)
        out = self._work(self.surfaces, t, ghi, None, temp)
        dark = np.isnan(ghi) & (sun.clear_sky(sun.position(t, self.lat, self.lon)[0]) > 20)
        one = not isinstance(when, (list, tuple)) and np.ndim(when) == 0
        out = {n: {k: np.where(dark, np.nan, v) for k, v in s.items()} for n, s in out.items()}
        return {n: {k: float(v[0]) if one else v for k, v in s.items()} for n, s in out.items()}

    def outlook(self, times, now=None, ghi=None, levels=(0.1, 0.5, 0.9), step=3600, temp=None):
        """{name: {level: W}}: the load when the sky is as clouded as it is, or worse, with that chance."""
        if self.clouds is None:
            raise ValueError("an outlook needs a cloud model: SolarLoads(..., clouds=...)")
        t = sun.utc(times)
        skies = self.clouds.outlook(t, now, ghi, levels, step)
        done = {p: self._work(self.surfaces, t, g, None, temp) for p, g in skies.items()}
        return {s.name: {p: done[p][s.name]["load"] for p in levels} for s in self.surfaces}


__all__ = ["Result", "SolarLoads", "calculate", "clear_mean"]
