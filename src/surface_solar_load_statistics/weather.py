"""Measured weather: where to get it for any place on earth, and how to read a file of your own.

``SOURCES`` says what every source is; ``fetch`` downloads, ``read`` reads a file. Both give a ``Weather``.
"""
import csv
import io
import json
import math
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import date

import numpy as np

HOUR = np.timedelta64(3600, "s")
AGENT = "surface-solar-load-statistics (https://github.com/Kwabratseur/Surface_Solar_Load_Statistics)"

# KNMI stations that measure radiation: number, latitude, longitude, name (service answer of June 2026)
KNMI_STATIONS = [
    (215, 52.141, 4.437, "Voorschoten"), (235, 52.928, 4.781, "De Kooy"), (240, 52.318, 4.790, "Schiphol"),
    (249, 52.644, 4.979, "Berkhout"), (251, 53.392, 5.346, "Hoorn Terschelling"), (257, 52.506, 4.603, "Wijk aan Zee"),
    (260, 52.100, 5.180, "De Bilt"), (267, 52.898, 5.384, "Stavoren"), (269, 52.458, 5.520, "Lelystad"),
    (270, 53.224, 5.752, "Leeuwarden"), (273, 52.703, 5.888, "Marknesse"), (275, 52.056, 5.873, "Deelen"),
    (277, 53.413, 6.200, "Lauwersoog"), (278, 52.435, 6.259, "Heino"), (279, 52.750, 6.574, "Hoogeveen"),
    (280, 53.125, 6.585, "Eelde"), (283, 52.069, 6.657, "Hupsel"), (286, 53.196, 7.150, "Nieuw Beerta"),
    (290, 52.274, 6.891, "Twenthe"), (310, 51.442, 3.596, "Vlissingen"), (319, 51.226, 3.861, "Westdorpe"),
    (323, 51.527, 3.884, "Wilhelminadorp"), (330, 51.992, 4.122, "Hoek van Holland"), (344, 51.962, 4.447, "Rotterdam"),
    (348, 51.970, 4.926, "Cabauw"), (350, 51.566, 4.936, "Gilze-Rijen"), (356, 51.859, 5.146, "Herwijnen"),
    (370, 51.451, 5.377, "Eindhoven"), (375, 51.659, 5.707, "Volkel"), (377, 51.198, 5.763, "Ell"),
    (380, 50.906, 5.762, "Maastricht"), (392, 51.487, 6.056, "Horst")]
KNMI_REACH = 60.0                 # km: further away than this is another climate

SOURCES = {
    "knmi": {"name": "KNMI stations", "what": "Measured on the ground, every hour, by the Dutch weather service.",
             "area": "Netherlands", "first": 1990, "chunk": 5, "url": "https://www.knmi.nl/nederland-nu/klimatologie/uurgegevens"},
    "pvgis": {"name": "PVGIS (satellite)", "what": "Seen from space, about 5 km fine, by the EU Joint Research Centre.",
              "area": "Europe, Africa, most of Asia and the Americas", "first": 2005, "last": 2023, "chunk": 5,
              "url": "https://re.jrc.ec.europa.eu/pvg_tools/en/"},
    "openmeteo": {"name": "Open-Meteo (ERA5)", "what": "A weather model corrected with measurements. Clouds are coarser than in the other sources.",
                  "area": "Whole world", "first": 1950, "chunk": 5, "url": "https://open-meteo.com/en/docs/historical-weather-api"},
    "nasa": {"name": "NASA POWER", "what": "Satellite, on a grid of about 100 km. Good over flat land, less so on coasts and mountains.",
             "area": "Whole world", "first": 2001, "chunk": 5, "url": "https://power.larc.nasa.gov/"},
}


class WeatherError(RuntimeError):
    """Something a person can act on: the message is meant to be shown."""


@dataclass
class Weather:
    """Regular samples. ``times`` are the middles of the samples (UTC), ``step`` their length in seconds.
    Radiation is W/m2 on a level surface, averaged over the step; a gap is nan. ``dhi`` and ``temp`` are optional."""
    lat: float
    lon: float
    times: np.ndarray
    ghi: np.ndarray
    dhi: np.ndarray | None = None
    temp: np.ndarray | None = None
    step: int = 3600
    source: str = ""

    def __len__(self):
        return len(self.times)

    @property
    def years(self):
        y = self.times.astype("datetime64[Y]").astype(int) + 1970
        return int(y[0]), int(y[-1])

    @property
    def complete(self):
        """The share of the samples that is there."""
        return float(np.isfinite(self.ghi).mean())

    def between(self, first, last):
        """The calendar years ``first`` up to and including ``last``."""
        y = self.times.astype("datetime64[Y]").astype(int) + 1970
        k = (y >= first) & (y <= last)
        cut = lambda a: None if a is None else a[k]
        return Weather(self.lat, self.lon, self.times[k], self.ghi[k], cut(self.dhi), cut(self.temp), self.step, self.source)


def km(lat1, lon1, lat2, lon2):
    a, b, c, d = map(math.radians, (lat1, lon1, lat2, lon2))
    h = math.sin((c - a) / 2) ** 2 + math.cos(a) * math.cos(c) * math.sin((d - b) / 2) ** 2
    return 12742 * math.asin(min(1.0, math.sqrt(h)))


def nearest_station(lat, lon):
    """(number, latitude, longitude, name, distance in km) of the nearest KNMI station with radiation."""
    return min(((*s, km(lat, lon, s[1], s[2])) for s in KNMI_STATIONS), key=lambda s: s[4])


def suggest(lat, lon):
    """The sources for a place, best first: [{id, name, what, area, first, last, note, url}]."""
    out, last = [], date.today().year - 1
    station = nearest_station(lat, lon)
    for key, s in SOURCES.items():
        entry = {"id": key, "last": last, "note": "", **s}
        if key == "knmi":
            if station[4] > KNMI_REACH:
                continue
            entry["note"] = f"{station[3]}, {station[4]:.0f} km away"
        # PVGIS has no satellite over open ocean or far north; it answers with a clear message where it cannot help
        if key == "pvgis" and not -60 < lat < 65:
            continue
        out.append(entry)
    return out


def _get(url, form=None, timeout=120):
    data = None if form is None else urllib.parse.urlencode(form).encode()
    request = urllib.request.Request(url, data, {"User-Agent": AGENT})
    host = urllib.parse.urlsplit(url).hostname
    try:
        with urllib.request.urlopen(request, timeout=timeout) as r:
            if "unavailab" in r.url:
                raise WeatherError(f"{host} is closed for maintenance at the moment. Choose another source, or try again later.")
            return r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        if "unavailab" in (e.url or ""):
            raise WeatherError(f"{host} is closed for maintenance at the moment. Choose another source, or try again later.") from e
        try:
            told = json.loads(body)
            why = told.get("reason") or told.get("message") or told.get("detail") or body
        except (ValueError, AttributeError):
            why = body
        if e.code == 429:
            raise WeatherError(f"{host} has a limit on free downloads and it is reached: {str(why)[:200]}") from e
        raise WeatherError(f"{host} answered {e.code}: {re.sub('<[^>]+>', ' ', str(why))[:300].strip()}") from e
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise WeatherError(f"{host} cannot be reached ({getattr(e, 'reason', e)}). Check the internet connection, or choose another source.") from e


def _json(url):
    text = _get(url)
    try:
        return json.loads(text)
    except ValueError as e:
        raise WeatherError(f"{urllib.parse.urlsplit(url).hostname} gave an answer that is not data. Try again later.") from e


def _regular(lat, lon, times, ghi, dhi=None, temp=None, source=""):
    """A Weather with every hour once: sorted, without doubles, and nan where hours are missing."""
    times = np.asarray(times, "datetime64[s]")
    if len(times) < 24:
        raise WeatherError("There is not even one day of data in it.")
    order = np.argsort(times, kind="stable")
    times = times[order]
    gaps = np.diff(times).astype(int)
    if not (gaps > 0).any():
        raise WeatherError("All rows have the same time.")
    step = int(np.median(gaps[gaps > 0]))
    k = np.round((times - times[0]).astype(float) / step).astype(int)
    if k[-1] > 200 * 366 * 86400 / step:
        raise WeatherError("The times in it cannot be right: they span more than 200 years.")
    grid = times[0] + np.arange(k[-1] + 1) * np.timedelta64(step, "s")

    def lay(a, low, high):
        if a is None:
            return None
        a = np.asarray(a, float)[order]
        out = np.full(len(grid), np.nan)
        out[k] = np.where((a >= low) & (a <= high), a, np.nan)
        return out if np.isfinite(out).any() else None

    ghi = lay(ghi, -20, 1700)
    if ghi is None:
        raise WeatherError("There is no radiation in it.")
    return Weather(float(lat), float(lon), grid, np.maximum(ghi, 0), lay(dhi, 0, 1400), lay(temp, -90, 65), step, source)


# --- downloading --------------------------------------------------------------------------------------------------

def _knmi_rows(lines):
    """Rows of a KNMI file, whatever the choice and order of its columns: (station, times, ghi, temp)."""
    names, station, times, ghi, temp = None, None, [], [], []
    for line in lines:
        cells = [c.strip() for c in line.lstrip("#").split(",")]
        if "YYYYMMDD" in cells:
            names = {("HH" if c == "H" else c): i for i, c in enumerate(cells)}
            if "Q" not in names or "HH" not in names:
                raise WeatherError("This KNMI file has no hourly radiation: choose the hourly data, with the column Q.")
            continue
        if names is None or line.startswith("#") or len(cells) <= names["Q"] or not cells[names["YYYYMMDD"]].isdigit():
            continue
        if station is None:
            station = cells[names["STN"]] if "STN" in names else ""
        elif "STN" in names and cells[names["STN"]] != station:
            raise WeatherError("There is more than one station in this file. Download one station at a time.")
        d, h = cells[names["YYYYMMDD"]], int(cells[names["HH"]])
        times.append(f"{d[:4]}-{d[4:6]}-{d[6:8]}T{h - 1:02d}:30:00")           # hour 1 is 00:00-01:00 UTC
        q = cells[names["Q"]]
        ghi.append(float(q) * 10000 / 3600 if q else np.nan)                       # J/cm2 in the hour
        t = cells[names["T"]] if "T" in names and names["T"] < len(cells) else ""
        temp.append(float(t) / 10 if t else np.nan)
    return station, times, ghi, temp


def _knmi(lat, lon, first, last):
    number = nearest_station(lat, lon)[0]
    # the service applies the hours to every day, so 01 and 24 are the only ones that give whole days
    text = _get("https://www.daggegevens.knmi.nl/klimatologie/uurgegevens",
                {"stns": number, "vars": "Q:T", "start": f"{first}010101", "end": f"{last}123124"})
    _, times, ghi, temp = _knmi_rows(text.splitlines())
    return times, ghi, None, temp


def _pvgis(lat, lon, first, last):
    q = urllib.parse.urlencode({"lat": lat, "lon": lon, "startyear": first, "endyear": last, "angle": 0,
                                "components": 1, "outputformat": "json"})
    return _pvgis_rows(_json("https://re.jrc.ec.europa.eu/api/v5_3/seriescalc?" + q))


def _pvgis_rows(answer):
    rows = answer["outputs"]["hourly"]
    t = [r["time"] for r in rows]
    minute = t[0][-2:]
    # satellite rows are a moment (say 12:10), ERA5 rows are the mean of the hour and stand at :30
    times = [f"{s[:4]}-{s[4:6]}-{s[6:8]}T{s[9:11]}:{minute}:00" for s in t]
    dhi = [r["Gd(i)"] for r in rows]
    return times, [r["Gb(i)"] + r["Gd(i)"] for r in rows], dhi, [r["T2m"] for r in rows]


def _openmeteo(lat, lon, first, last):
    q = urllib.parse.urlencode({"latitude": lat, "longitude": lon, "start_date": f"{first}-01-01", "end_date": f"{last}-12-31",
                                "hourly": "shortwave_radiation,diffuse_radiation,temperature_2m", "timezone": "GMT"}, safe=",")
    return _openmeteo_rows(_json("https://archive-api.open-meteo.com/v1/archive?" + q))


def _openmeteo_rows(answer):
    h = answer["hourly"]
    number = lambda key: [np.nan if v is None else v for v in h[key]]
    times = np.array(h["time"], "datetime64[s]") - np.timedelta64(1800, "s")        # the mean of the hour before
    return times, number("shortwave_radiation"), number("diffuse_radiation"), number("temperature_2m")


def _nasa(lat, lon, first, last):
    q = urllib.parse.urlencode({"parameters": "ALLSKY_SFC_SW_DWN,ALLSKY_SFC_SW_DIFF,T2M", "community": "RE", "latitude": lat,
                                "longitude": lon, "start": f"{first}0101", "end": f"{last}1231", "format": "JSON",
                                "time-standard": "UTC"}, safe=",")
    return _nasa_rows(_json("https://power.larc.nasa.gov/api/temporal/hourly/point?" + q))


def _nasa_rows(answer):
    p, empty = answer["properties"]["parameter"], answer["header"]["fill_value"]
    keys = list(p["ALLSKY_SFC_SW_DWN"])
    times = [f"{k[:4]}-{k[4:6]}-{k[6:8]}T{k[8:]}:30:00" for k in keys]
    number = lambda name: [np.nan if p[name][k] == empty else p[name][k] for k in keys]
    return times, number("ALLSKY_SFC_SW_DWN"), number("ALLSKY_SFC_SW_DIFF"), number("T2M")


_FETCH = {"knmi": _knmi, "pvgis": _pvgis, "openmeteo": _openmeteo, "nasa": _nasa}


def fetch(source, lat, lon, first, last, progress=lambda done, text: None):
    """Download whole years of hourly weather for a place. ``progress`` gets a share 0..1 and a text."""
    if source not in SOURCES:
        raise WeatherError(f"unknown source {source!r}: choose from {', '.join(SOURCES)}")
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise WeatherError("Latitude goes from -90 to 90 and longitude from -180 to 180.")
    info = SOURCES[source]
    first, last = max(int(first), info["first"]), min(int(last), info.get("last", date.today().year - 1))
    if first > last:
        raise WeatherError(f"{info['name']} has no data for those years.")
    parts, starts = [], list(range(first, last + 1, info["chunk"]))
    for i, a in enumerate(starts):
        b = min(last, a + info["chunk"] - 1)
        progress(i / len(starts), f"{info['name']}: {a} to {b}")
        parts.append(_FETCH[source](lat, lon, a, b))
    progress(1.0, "Putting the years together")
    join = lambda i: None if parts[0][i] is None else np.concatenate([np.asarray(p[i]) for p in parts])
    name = info["name"]
    if source == "knmi":
        number, lat, lon, town, _ = nearest_station(lat, lon)                       # what was measured was measured there
        name = f"KNMI {town} ({number})"
    # a service may add a day, or count an hour to the day before
    return _regular(lat, lon, join(0), join(1), join(2), join(3), name).between(first, last)


def find_place(name, count=6):
    """Places with this name: [{name, lat, lon}] (Open-Meteo's place search)."""
    q = urllib.parse.urlencode({"name": name, "count": count, "language": "en", "format": "json"})
    found = _json("https://geocoding-api.open-meteo.com/v1/search?" + q).get("results", [])
    return [{"name": ", ".join(dict.fromkeys(x for x in (r["name"], r.get("admin1"), r.get("country")) if x)),
             "lat": r["latitude"], "lon": r["longitude"]} for r in found]


# --- files ----------------------------------------------------------------------------------------------------------

_COLUMNS = {"time": r"time|date|datetime|timestamp|date_?time|utc|period_?end|period_?start",
            "ghi": r"ghi|g\(h\)|global.*|shortwave.*|solar_?rad.*|allsky_sfc_sw_dwn|q_?glob.*|irradiance",
            "dhi": r"dhi|gd\(h\)|diffuse.*|allsky_sfc_sw_diff", "temp": r"temp.*|t2m|t_?air|air_temp.*|t"}


def read(text, lat=None, lon=None, name="own file"):
    """Weather from the text of a file. It recognises KNMI hourly files, EPW weather files, PVGIS and Open-Meteo JSON,
    and a table (CSV) with a header: a column with the time in UTC and one with global radiation in W/m2.
    In a table a time is the start of its step."""
    if isinstance(text, bytes):
        text = text.decode("utf-8-sig", "replace")
    head = text[:20000]

    def place(a, b):
        a, b = (a if lat is None else lat), (b if lon is None else lon)
        if a is None or b is None:
            raise WeatherError("This file does not say where it was measured. Choose the place first.")
        return a, b

    try:
        if "YYYYMMDD" in head:
            station, times, ghi, temp = _knmi_rows(text.splitlines())
            known = next((s for s in KNMI_STATIONS if str(s[0]) == station), None)
            where = (known[1], known[2]) if known else place(None, None)
            return _regular(*where, times, ghi, None, temp, f"KNMI {known[3]} ({station})" if known else name)
        if head.lstrip().startswith("{"):
            answer = json.loads(text)
            if "hourly" in answer:
                return _regular(*place(answer.get("latitude"), answer.get("longitude")), *_openmeteo_rows(answer), name)
            where = answer["inputs"]["location"]
            return _regular(*place(where["latitude"], where["longitude"]), *_pvgis_rows(answer), name)
        if head.startswith("LOCATION,"):
            return _epw(text, name)
        return _table(text, *place(None, None), name)
    except (KeyError, IndexError, ValueError, StopIteration) as e:
        raise WeatherError(f"This file cannot be read ({type(e).__name__}: {e}). See the help for the kinds of files that work.") from e


def _epw(text, name):
    rows = list(csv.reader(io.StringIO(text)))
    lat, lon, zone = float(rows[0][6]), float(rows[0][7]), float(rows[0][8])
    body = [r for r in rows[8:] if len(r) > 15]
    # a typical year is stitched together from months of different years: lay them all in one
    times = [np.datetime64(f"2001-{int(r[1]):02d}-{int(r[2]):02d}T00:30:00") + (int(r[3]) - 1) * HOUR
             for r in body if not (int(r[1]) == 2 and int(r[2]) == 29)]
    body = [r for r in body if not (int(r[1]) == 2 and int(r[2]) == 29)]
    times = np.array(times, "datetime64[s]") - np.timedelta64(int(zone * 3600), "s")
    return _regular(lat, lon, times, [float(r[13]) for r in body], [float(r[15]) for r in body], [float(r[6]) for r in body], name)


def _table(text, lat, lon, name):
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]
    delimiter = max(",;\t", key=lines[0].count)
    head = [h.strip().strip('"').lower() for h in next(csv.reader([lines[0]], delimiter=delimiter))]
    col = {}
    for key, pattern in _COLUMNS.items():
        col[key] = next((i for i, h in enumerate(head) if re.fullmatch(rf"(?:{pattern})(?:_utc|_w_?m2|_c)?(?:\s*[\[(].*)?", h)), None)
    if col["time"] is None or col["ghi"] is None:
        raise WeatherError("This table needs a header with a column 'time' (UTC) and a column 'ghi' (global radiation, W/m2). "
                           f"Found: {', '.join(head[:12])}.")
    comma = delimiter != ","

    def number(row, i):
        try:
            return float(row[i].replace(",", ".") if comma else row[i])
        except (ValueError, IndexError):
            return math.nan

    rows = [r for r in csv.reader(lines[1:], delimiter=delimiter) if len(r) > max(col["time"], col["ghi"])]
    stamp = [re.sub(r"(Z|\+00:?00)$", "", r[col["time"]].strip()).replace("/", "-").replace("_", "T").replace(" ", "T") for r in rows]
    if any(re.search(r"T\d\d:?\d\d.*[+-]\d\d:?\d\d$", s) for s in stamp[:50]):
        raise WeatherError("The times in this table have a time zone. Convert them to UTC first.")
    try:
        times = np.array(stamp, "datetime64[s]")
    except ValueError:
        raise WeatherError(f"The time {rows[0][col['time']]!r} is not understood. Write it as 2024-06-21 13:00.") from None
    gaps = np.diff(np.sort(times)).astype(int)
    step = int(np.median(gaps[gaps > 0])) if (gaps > 0).any() else 3600
    pick = lambda key: None if col[key] is None else [number(r, col[key]) for r in rows]
    return _regular(lat, lon, times + np.timedelta64(step // 2, "s"), pick("ghi"), pick("dhi"), pick("temp"), name)
