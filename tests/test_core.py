import datetime as dt
import io
import json
import math

import numpy as np
import pytest

from surface_solar_load_statistics import CloudModel, House, SolarLoads, Surface, Weather, WeatherError, calculate, read, sky, sun
from surface_solar_load_statistics import weather as W

LAT, LON = 52.27, 6.89


def times(start="2023-01-01T00:30", stop="2024-01-01T00:30", step=3600):
    return np.arange(start, stop, np.timedelta64(step, "s"), dtype="datetime64[s]")


@pytest.fixture(scope="module")
def model():
    return CloudModel.load("twenthe")


@pytest.fixture(scope="module")
def year(model):
    return model.generate(2023, 1, seed=3)


@pytest.mark.parametrize("lat,lon", [(52.27, 6.89), (-33.9, 151.2), (0, -78.5), (69.7, 18.9)])
def test_sun_and_sky_agree_with_pvlib(lat, lon):
    pvlib, pd = pytest.importorskip("pvlib"), pytest.importorskip("pandas")
    t = times(step=5 * 3600 + 420)
    el, az = sun.position(t, lat, lon)
    sp = pvlib.solarposition.get_solarposition(pd.DatetimeIndex(t).tz_localize("UTC"), lat, lon)
    up = sp.apparent_elevation.values > 0
    assert np.abs(el - sp.apparent_elevation.values)[up].max() < 0.03
    turn = np.abs((az - sp.azimuth.values + 180) % 360 - 180) * np.cos(np.radians(el))
    assert turn[up].max() < 0.03
    extra = sun.extraterrestrial(t)
    ghi = sun.clear_sky(el) * np.random.default_rng(0).uniform(0.05, 1.1, len(t))
    dhi, dni = sky.split(ghi, el, sky.diffuse_fraction(ghi / np.maximum(extra * np.sin(np.radians(np.maximum(el, 1))), 1)))
    ok = el > 3
    for tilt, azimuth in ((90, 180), (90, 0), (35, 220), (0, 0), (60, 90)):
        parts = sky.on_surface(tilt, azimuth, ghi, dhi, dni, el, az, extra, 0.2)
        ref = pvlib.irradiance.get_total_irradiance(tilt, azimuth, 90 - el, az, dni, ghi, dhi, dni_extra=extra, model="perez", albedo=0.2,
                                                    airmass=pvlib.atmosphere.get_relative_airmass(90 - el))
        assert np.nanmax(np.abs(sum(parts.values()) - np.asarray(ref["poa_global"]))[ok]) < 0.5


def test_split_keeps_the_energy():
    el = np.linspace(-5, 60, 200)
    ghi = np.maximum(0, sun.clear_sky(el)) + 3
    for f in (0, 0.3, 1):
        dhi, dni = sky.split(ghi, el, f)
        assert np.allclose(dhi + dni * np.maximum(np.sin(np.radians(el)), 0), ghi)
        assert dni.min() >= 0 and dhi.min() >= -1e-9


def test_upright_surface_sees_half_of_the_ground():
    parts = sky.on_surface(90, 0, 500.0, 200.0, 400.0, np.array([40.0]), np.array([180.0]), np.array([1361.0]), 0.2)
    assert parts["ground"] == pytest.approx(50)
    assert parts["beam"][0] == 0


def test_level_surface_gets_what_was_measured(year):
    r = calculate(year, Surface("flat", 0, 0, kind="opening"))
    assert r.surfaces["flat"]["total"].sum() == pytest.approx(year.ghi.sum(), rel=0.01)
    assert r.ghi.sum() == pytest.approx(year.ghi.sum(), rel=1e-9)


def test_the_parts_are_the_total_and_finer_steps_keep_the_energy(year):
    s = [Surface("s", 90, 180), Surface("n", 90, 0), Surface("pv", 35, 200, 20, "panel")]
    hour, quarter = calculate(year, s), calculate(year, s, step=900)
    assert len(quarter.times) == 4 * len(hour.times) and quarter.times[1] - quarter.times[0] == np.timedelta64(900, "s")
    for n in ("s", "n", "pv"):
        a = hour.surfaces[n]
        assert np.allclose(sum(a[k] for k in sky.COMPONENTS), a["total"])
        assert a["total"].min() >= -1e-6 and a["load"].min() >= 0
        assert np.allclose(quarter.surfaces[n]["load"].reshape(-1, 4).mean(1), a["load"])
        assert hour.monthly(n).sum() == pytest.approx(a["load"].sum() / 1000)


def test_generated_weather_has_the_learned_statistics(model):
    made = model.generate(2001, 60, seed=5)
    again = CloudModel.learn(made)
    clear = CloudModel.learn(made).quantiles
    assert np.allclose(model.generate(2001, 60, seed=5).ghi, made.ghi)
    summer = slice(4, 8), slice(8, 17)
    assert np.abs(clear[summer][..., 12] - model.quantiles[summer][..., 12]).max() < 0.06
    # weather lasts as long as it did: the part of the day, and what carries over
    assert np.abs(again.day_share * again.day_carry - model.day_share * model.day_carry).max() < 0.08


def test_outlook_starts_with_the_sky_of_now_and_ends_with_the_season(model):
    now = np.datetime64("2023-06-10T10:00:00")
    t = now + np.arange(0, 80) * np.timedelta64(3600, "s")
    grey, bright = (model.outlook(t, now, g) for g in (90, 780))
    none = model.outlook(t)
    assert grey[0.9][1] < bright[0.1][1]
    assert abs(grey[0.5][72] - none[0.5][72]) < 0.35 * none[0.5][72] and abs(bright[0.5][72] - none[0.5][72]) < 0.35 * none[0.5][72]
    assert (none[0.1] <= none[0.5] + 1e-9).all() and (none[0.5] <= none[0.9] + 1e-9).all()


def test_model_survives_a_file(model, tmp_path):
    model.save(tmp_path / "m.json")
    assert np.allclose(CloudModel.load(tmp_path / "m.json").generate(2020).ghi, model.generate(2020).ghi)


def test_learning_needs_a_year(year):
    with pytest.raises(ValueError, match="whole year"):
        CloudModel.learn(Weather(LAT, LON, year.times[:3000], year.ghi[:3000]))


def test_live_and_batch_agree(year):
    s = Surface("w", 90, 135, 3)
    i = np.flatnonzero(year.ghi > 200)[::97]
    live = SolarLoads(LAT, LON, s).at(year.times[i], year.ghi[i])["w"]["load"]
    whole = calculate(Weather(year.lat, year.lon, year.times[i[0]:i[0] + 1], year.ghi[i[0]:i[0] + 1]), s).surfaces["w"]["load"]
    assert live[0] == pytest.approx(whole[0], rel=0.05)
    one = SolarLoads(LAT, LON, s).at(dt.datetime(2023, 6, 21, 14, 0, tzinfo=dt.timezone(dt.timedelta(hours=2))), 700)["w"]
    same = SolarLoads(LAT, LON, s).at("2023-06-21T12:00", 700)["w"]
    assert isinstance(one["load"], float) and one == same


def test_panel_power_gives_the_radiation_back():
    panel = Surface("pv", 35, 180, 20, "panel")
    live = SolarLoads(LAT, LON, Surface("w", 90, 180, 4))
    t = times("2023-06-20T06:00", "2023-06-20T17:00")
    ghi = sun.clear_sky(sun.position(t, LAT, LON)[0]) * 0.7
    power = SolarLoads(LAT, LON, panel).at(t, ghi)["pv"]["load"]
    assert np.allclose(live.radiation_from_panel(t, power, panel), ghi, rtol=0.05)
    assert np.allclose(live.from_panel(t, power, panel)["w"]["load"], live.at(t, ghi)["w"]["load"], rtol=0.06)
    assert np.isnan(live.radiation_from_panel(t[5:6], 99999, panel)).all()
    assert live.from_panel("2023-06-20T23:00", 0, panel)["w"]["load"] == 0


def test_overhang_shades_the_high_sun_only():
    s = Surface("w", 90, 180, height=1.5, overhang=1.0, gap=0.2)
    assert s.sunlit(np.array([61.0]), np.array([180.0]))[0] == 0              # 1.80 m of shade, 1.7 needed
    assert s.sunlit(np.array([10.0]), np.array([180.0]))[0] == 1
    assert 0 < s.sunlit(np.array([40.0]), np.array([180.0]))[0] < 1
    assert Surface("x", 90, 180, skyline=15).sunlit(np.array([10.0, 20.0]), np.array([180.0, 180.0])).tolist() == [0, 1]


def test_house_faces_and_shell():
    h = House(width=8, depth=10, height=5, roof="gable", pitch=45, azimuth=200, eaves=0.5, openings=[
        {"name": "door", "face": "front", "x": 1, "y": 0, "w": 2, "h": 2.2},
        {"name": "pv", "face": "roof_back", "x": 1, "y": 1, "w": 5, "h": 3, "kind": "panel"}])
    f = h.faces()
    assert f["front"]["azimuth"] == 200 and f["back"]["azimuth"] == 20 and f["right"]["azimuth"] == 110 and f["left"]["azimuth"] == 290
    assert f["left"]["area"] == pytest.approx(10 * 5 + 10 * 5 / 2) and f["roof_front"]["height"] == pytest.approx(5 * math.sqrt(2))
    door, pv, *shell = h.surfaces(shell=True)
    assert (door.tilt, door.area, door.overhang) == (90, 4.4, 0.5) and door.gap == pytest.approx(5 - 0.5 - 2.2)
    assert (pv.tilt, pv.azimuth, pv.overhang) == (45, 20, 0)
    assert {s.name: s.area for s in shell}["front"] == pytest.approx(40 - 4.4)
    assert House.from_dict(json.loads(json.dumps(h.as_dict()))) == h
    with pytest.raises(ValueError, match="no face"):
        House(roof="flat", openings=[{"name": "a", "face": "roof_front", "x": 0, "y": 0, "w": 1, "h": 1}]).surfaces()
    rack = House(roof="flat", openings=[{"name": "a", "face": "roof", "x": 0, "y": 0, "w": 1, "h": 1, "kind": "panel", "tilt": 15, "azimuth": 90}])
    assert (rack.surfaces()[0].tilt, rack.surfaces()[0].azimuth) == (15, 90)


def test_csv_reads_back(year):
    r = calculate(year.between(2023, 2023), [Surface("big window", 90, 180, 2)])
    f = io.StringIO()
    r.to_csv(f)
    lines = f.getvalue().splitlines()
    assert len(lines) == 8761 and lines[1].startswith("2023-01-01T00:00:00Z,") and "big window.load_w" in lines[0]
    back = read(f.getvalue(), LAT, LON)
    assert back.times[0] == year.times[0] and np.allclose(back.ghi, year.ghi, atol=0.06)


# --- weather files ---

def test_knmi_file():
    text = "# STN,YYYYMMDD,   HH,    T,    Q\n\n  290,20230601,    1,  104,    0\n" + "".join(
        f"  290,2023060{1 + i // 24},{i % 24 + 1:5d},  150,  {'360' if i % 24 == 12 else '   '}\n" for i in range(1, 48))
    w = read(text)
    assert (w.lat, w.lon) == (52.274, 6.891) and w.source == "KNMI Twenthe (290)"
    assert w.times[0] == np.datetime64("2023-06-01T00:30") and w.ghi[12] == pytest.approx(1000) and np.isnan(w.ghi[11])


def test_other_files():
    rows = [f"2023-06-{1 + i // 24:02d} {i % 24:02d}:00;{i};{i / 2:.1f}".replace(".", ",") for i in range(48)]
    w = read("time;ghi;temp\n" + "\n".join(rows), 10, 20)
    assert w.ghi[5] == 5 and w.temp[5] == 2.5 and w.times[0] == np.datetime64("2023-06-01T00:30")
    pvgis = {"inputs": {"location": {"latitude": 45.0, "longitude": 8.0}}, "outputs": {"hourly": [
        {"time": f"2020060{1 + i // 24}:{i % 24:02d}10", "Gb(i)": 100.0, "Gd(i)": 50.0, "Gr(i)": 0.0, "H_sun": 1.0, "T2m": 9.0} for i in range(48)]}}
    w = read(json.dumps(pvgis))
    assert w.lat == 45 and w.times[1] == np.datetime64("2020-06-01T01:10") and w.ghi[0] == 150 and w.dhi[0] == 50
    epw = "LOCATION,X,Y,Z,IWEC,1,40.0,-105.0,-7.0,1650\n" + "x\n" * 7 + "\n".join(
        ",".join([str(1990 + (i // 24) % 3), "6", str(1 + i // 24), str(i % 24 + 1), "0", "?", "20.5"] + ["0"] * 6 + ["500", "0", "100"]) for i in range(48))
    w = read(epw)
    assert (w.lat, w.lon) == (40, -105) and w.times[0] == np.datetime64("2001-06-01T07:30") and w.ghi[3] == 500 and w.dhi[3] == 100


@pytest.mark.parametrize("text,why", [("a,b\n1,2", "column 'time'"), ("", "cannot be read"), ("{", "cannot be read"),
                                      ("time,ghi\nyesterday,3\n", "not understood"),
                                      ("time,ghi\n2023-01-01T00:00+02:00,3\n2023-01-01T01:00+02:00,3", "time zone")])
def test_bad_files_say_why(text, why):
    with pytest.raises(WeatherError, match=why):
        read(text, 1, 1)


def test_gaps_are_kept_and_filled(year):
    ghi = year.ghi.copy()
    ghi[4000:4030] = np.nan
    w = Weather(LAT, LON, year.times, ghi)
    r = calculate(w, Surface("w", 90, 180))
    assert w.complete < 1 and np.isfinite(r.surfaces["w"]["load"]).all() and r.ghi[4000:4030].sum() > 0


def test_sources_for_a_place():
    assert [s["id"] for s in W.suggest(52.2, 6.9)] == ["knmi", "pvgis", "openmeteo", "nasa"]
    assert [s["id"] for s in W.suggest(-75, 0)] == ["openmeteo", "nasa"]
    assert "knmi" not in [s["id"] for s in W.suggest(48.8, 2.3)]
