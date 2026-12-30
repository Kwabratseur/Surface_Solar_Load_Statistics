"""Learn the cloud pattern of a place from years of measurements, and make new weather with it.

The model describes the clear-sky index: measured radiation divided by what a cloudless sky would give. It has

* how often every degree of cloudiness occurs, for each month and hour of the day (quantiles), and
* how long the weather lasts, for each month: a part that belongs to the day and carries over to the next one, and a
  part that comes and goes within hours.

So made-up weather has grey weeks and bright spells like the real thing, not a new lottery every hour.
"""
import json
import math
from importlib import resources

import numpy as np

from . import sun
from .weather import Weather

LEVELS = np.array([0, .01, .025, .05, .1, .15, .2, .25, .3, .35, .4, .45, .5, .55, .6, .65, .7, .75, .8, .85, .9, .95, .975, .99, 1])
DAYLIGHT = 40.0                   # W/m2 clear sky: below this a ratio says more about the horizon than about clouds
INDEX_MAX = 1.6                   # light reflected by the edges of clouds can beat a clear sky, but not by more
_Z = np.linspace(-4, 4, 1601)
_P = np.array([0.5 * (1 + math.erf(z / math.sqrt(2))) for z in _Z])


def _to_z(p):
    return np.interp(p, _P, _Z)


def _to_p(z):
    return np.interp(z, _Z, _P)


def clear_mean(times, step, lat, lon, parts=4):
    """The mean clear-sky radiation over each step: near sunrise the middle of the hour is not the mean."""
    t = sun.utc(times)
    total = np.zeros(len(t))
    for k in range(parts):
        shift = np.timedelta64(int(round((k + 0.5) / parts * step - step / 2)), "s")
        total += sun.clear_sky(sun.position(t + shift, lat, lon)[0])
    return total / parts


class CloudModel:
    """``quantiles`` [month][hour of the solar day][level], ``day_share``, ``day_carry`` and ``hour_carry`` [month]."""

    def __init__(self, lat, lon, quantiles, day_share, day_carry, hour_carry, temp=None, source="", years=None, name=""):
        self.lat, self.lon = float(lat), float(lon)
        self.quantiles = np.asarray(quantiles, float)
        self.day_share, self.day_carry, self.hour_carry = (np.asarray(a, float) for a in (day_share, day_carry, hour_carry))
        self.temp = None if temp is None else np.asarray(temp, float)               # mean temperature [month][hour]
        self.source, self.years, self.name = source, years, name
        if self.quantiles.shape != (12, 24, len(LEVELS)):
            raise ValueError("this is not a cloud model of this version")

    # --- learning ---

    @classmethod
    def learn(cls, weather, name=""):
        """Learn from at least a year of measurements; ten years or more give steady statistics."""
        if weather.step != 3600:
            weather = hourly(weather)
        t = weather.times
        clear = clear_mean(t, weather.step, weather.lat, weather.lon)
        ok = np.isfinite(weather.ghi) & (clear > DAYLIGHT)
        month, hour, day = _solar(t, weather.lon)
        if ok.sum() < 1500 or len({m for m in month[ok]}) < _months_with_sun(weather.lat):
            raise ValueError("learning a cloud pattern takes at least one whole year of hourly radiation")
        index = np.where(ok, np.clip(weather.ghi / np.maximum(clear, 1e-9), 0, INDEX_MAX), np.nan)
        table = np.full((12, 24, len(LEVELS)), np.nan)
        z = np.full(len(t), np.nan)
        for m in range(12):
            whole = index[ok & (month == m)]
            if not len(whole):
                table[m] = np.quantile(index[ok], LEVELS)                       # polar night: never used
                continue
            for h in range(24):
                k = ok & (month == m) & (hour == h)
                # an hour that is rarely light enough borrows from the rest of the month
                table[m, h] = np.quantile(index[k] if k.sum() >= 25 else whole, LEVELS)
                z[k] = _to_z(np.interp(index[k], _rising(table[m, h]), LEVELS))
        share, carry, quick = _persistence(z, month, hour, day)
        temp = None
        if weather.temp is not None:
            temp = np.array([[np.nanmean(weather.temp[k]) if (k := (month == m) & (hour == h) & np.isfinite(weather.temp)).any() else np.nan
                              for h in range(24)] for m in range(12)])
            temp = None if np.isnan(temp).any() else temp
        return cls(weather.lat, weather.lon, table, share, carry, quick, temp, weather.source, list(weather.years), name)

    # --- using ---

    def index(self, times, p):
        """The clear-sky index that is exceeded with probability 1 - ``p``."""
        month, hour, _ = _solar(sun.utc(times), self.lon)
        p = np.broadcast_to(np.asarray(p, float), month.shape)
        j = np.clip(np.searchsorted(LEVELS, p, side="right") - 1, 0, len(LEVELS) - 2)
        a, b = self.quantiles[month, hour, j], self.quantiles[month, hour, j + 1]
        return a + (b - a) * (p - LEVELS[j]) / (LEVELS[j + 1] - LEVELS[j])

    def probability(self, times, index):
        """How often it is at least this cloudy at these times of the year: 0 = never, 1 = always brighter than usual."""
        month, hour, _ = _solar(sun.utc(times), self.lon)
        index = np.broadcast_to(np.asarray(index, float), month.shape)
        return np.array([np.interp(x, _rising(self.quantiles[m, h]), LEVELS) for x, m, h in zip(index, month, hour)])

    def generate(self, first_year, years=1, seed=0):
        """New hourly weather with the statistics of this place. The same seed gives the same weather."""
        rng = np.random.default_rng(seed)
        start = np.datetime64(f"{int(first_year)}-01-01T00:30:00", "s")
        stop = np.datetime64(f"{int(first_year) + int(years)}-01-01T00:30:00", "s")
        t = np.arange(start, stop, np.timedelta64(3600, "s"))
        month, hour, day = _solar(t, self.lon)
        noise_h, quick = rng.standard_normal(len(t)), self.hour_carry[month]
        slow = np.empty(len(t))
        x, push = noise_h[0], np.sqrt(1 - quick**2)
        for i in range(len(t)):
            x = quick[i] * x + push[i] * noise_h[i]
            slow[i] = x
        days = day - day[0]
        month_of_day = np.zeros(days[-1] + 1, int)
        month_of_day[days] = month
        noise_d, d = rng.standard_normal(days[-1] + 1), np.empty(days[-1] + 1)
        x = noise_d[0]
        for i, m in enumerate(month_of_day):
            c = self.day_carry[m]
            x = c * x + math.sqrt(1 - c * c) * noise_d[i]
            d[i] = x
        share = self.day_share[month]
        z = np.sqrt(share) * d[days] + np.sqrt(1 - share) * slow
        ghi = self.index(t, _to_p(z)) * clear_mean(t, 3600, self.lat, self.lon)
        temp = None if self.temp is None else self.temp[month, hour]
        return Weather(self.lat, self.lon, t, ghi, None, temp, 3600, f"made with the cloud pattern of {self.name or self.source or 'this place'}")

    def outlook(self, times, now=None, ghi_now=None, levels=(0.1, 0.5, 0.9), step=3600):
        """Radiation at ``times`` as quantiles: {level: W/m2}. With a measurement (``ghi_now`` at ``now``) the first
        hours follow today's sky, and it fades to what is normal for the season as the learned pattern says."""
        t = sun.utc(times)
        clear = clear_mean(t, step, self.lat, self.lon)
        mean, spread = np.zeros(len(t)), np.ones(len(t))
        if ghi_now is not None:
            n = sun.utc(now)
            clear_now = clear_mean(n, 900, self.lat, self.lon)
            if clear_now[0] > DAYLIGHT:                          # in the dark the sky cannot be measured
                z0 = _to_z(self.probability(n, np.clip(ghi_now / clear_now, 0, INDEX_MAX)))[0]
                m, _, day0 = _solar(n, self.lon)
                _, _, day = _solar(t, self.lon)
                a, c, q = self.day_share[m[0]], self.day_carry[m[0]], self.hour_carry[m[0]]
                hours = np.abs((t - n[0]).astype(float)) / 3600
                r = a * c ** np.abs(day - day0[0]) + (1 - a) * q**hours
                mean, spread = r * z0, np.sqrt(np.maximum(1 - r**2, 0))
        return {p: self.index(t, _to_p(mean + spread * _to_z(p))) * clear for p in levels}

    # --- keeping ---

    def as_dict(self):
        r = lambda a, n=3: None if a is None else np.round(a, n).tolist()
        return {"format": 1, "name": self.name, "lat": self.lat, "lon": self.lon, "source": self.source, "years": self.years,
                "quantiles": r(self.quantiles), "day_share": r(self.day_share), "day_carry": r(self.day_carry),
                "hour_carry": r(self.hour_carry), "temp": r(self.temp, 1)}

    @classmethod
    def from_dict(cls, d):
        if d.get("format") != 1:
            raise ValueError("this is not a cloud model")
        return cls(d["lat"], d["lon"], d["quantiles"], d["day_share"], d["day_carry"], d["hour_carry"], d.get("temp"),
                   d.get("source", ""), d.get("years"), d.get("name", ""))

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.as_dict(), f, separators=(",", ":"))

    @classmethod
    def load(cls, path):
        """A saved model, or one that comes with the package by its name (``CloudModel.built_in()`` lists them)."""
        name = str(path)
        if name in cls.built_in():
            text = (resources.files(__package__) / "models" / f"{name}.json").read_text(encoding="utf-8")
        else:
            with open(path, encoding="utf-8") as f:
                text = f.read()
        return cls.from_dict(json.loads(text))

    @staticmethod
    def built_in():
        return sorted(p.name[:-5] for p in (resources.files(__package__) / "models").iterdir() if p.name.endswith(".json"))


def hourly(weather):
    """The same weather in steps of an hour."""
    if weather.step >= 3600:
        raise ValueError("steps longer than an hour are too coarse for a cloud pattern")
    start = weather.times - np.timedelta64(weather.step // 2, "s")
    h = start.astype("datetime64[h]")
    k = (h - h[0]).astype(int)
    n = np.bincount(k)

    def mean(a):
        if a is None:
            return None
        there = np.isfinite(a)
        count = np.bincount(k[there], minlength=len(n))
        total = np.bincount(k[there], a[there], minlength=len(n))
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(count >= 0.5 * 3600 / weather.step, total / count, np.nan)

    times = h[0].astype("datetime64[s]") + np.arange(len(n)) * np.timedelta64(3600, "s") + np.timedelta64(1800, "s")
    return Weather(weather.lat, weather.lon, times, mean(weather.ghi), mean(weather.dhi), mean(weather.temp), 3600, weather.source)


def _rising(q):
    return q + np.arange(len(q)) * 1e-9                         # np.interp wants strictly rising values


def _solar(t, lon):
    """Month 0..11, hour 0..23 and day number, by the mean sun of the place: noon is 12 everywhere on earth."""
    s = t + np.timedelta64(int(round(lon * 240)), "s")
    day = s.astype("datetime64[D]")
    return s.astype("datetime64[M]").astype(int) % 12, (s - day).astype(int) // 3600, day.astype(int)


def _months_with_sun(lat):
    mid = np.array([f"2023-{m:02d}-15T{h:02d}:00:00" for m in range(1, 13) for h in range(24)], "datetime64[s]")
    return int((sun.clear_sky(sun.position(mid, lat, 0.0)[0]).reshape(12, 24).max(axis=1) > DAYLIGHT * 1.5).sum())


def _persistence(z, month, hour, day):
    """Split how long weather lasts into a part per day and a part per hour, from correlations in the measurements."""
    first = day[0]
    grid = np.full((day[-1] - first + 1, 24), np.nan)
    grid[day - first, hour] = z
    of_day = np.zeros(len(grid), int)
    of_day[day - first] = month

    def corr(a, b):
        k = np.isfinite(a) & np.isfinite(b)
        return (np.corrcoef(a[k], b[k])[0, 1], k.sum()) if k.sum() > 60 else (np.nan, 0)

    share, carry, quick = np.full(12, 0.5), np.full(12, 0.3), np.full(12, 0.8)
    a, q = np.meshgrid(np.linspace(0, 0.95, 96), np.linspace(0, 0.98, 99), indexing="ij")
    for m in range(12):
        g = grid[of_day == m]
        miss, weight = 0.0, 0
        for lag in range(1, 9):
            r, n = corr(g[:, :-lag].ravel(), g[:, lag:].ravel())
            if n:
                miss, weight = miss + n * (a + (1 - a) * q**lag - r) ** 2, weight + n
        if not weight:
            continue
        here = np.flatnonzero(of_day[:-1] == m)
        r, n = corr(grid[here].ravel(), grid[here + 1].ravel())
        r = max(r, 0.0) if n else 0.0
        # what carries over to tomorrow is part of the day, so the day has to be large enough for it; without this the
        # short days of winter cannot tell the two apart
        miss = np.where(a >= r / 0.9, miss, np.inf)
        i = np.unravel_index(np.argmin(miss), a.shape)
        share[m], quick[m] = a[i], q[i]
        carry[m] = r / a[i] if a[i] > 0 else 0.0
    return share, carry, quick
