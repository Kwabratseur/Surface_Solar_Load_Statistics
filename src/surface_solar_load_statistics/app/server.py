"""The app: a small server on this computer only, and the pages it shows.

    solar-load                  start and open the app in the browser
    solar-load --no-browser     start and print the address (the desktop window does this)
"""
import argparse
import io
import itertools
import json
import mimetypes
import os
import re
import sys
import tempfile
import threading
import traceback
import urllib.parse
import webbrowser
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from .. import __version__, sky, sun
from ..clouds import DAYLIGHT, CloudModel, clear_mean, hourly
from ..house import House
from ..loads import SolarLoads, calculate
from ..surfaces import KINDS
from ..weather import KNMI_STATIONS, Weather, WeatherError, fetch, find_place, read, suggest

WEB = Path(__file__).parent / "web"
LIMIT = 10_000_000                # rows x surfaces in one calculation: about 600 MB
UPLOAD = 200_000_000


def data_folder():
    if os.environ.get("SOLAR_LOAD_DIR"):
        return Path(os.environ["SOLAR_LOAD_DIR"])
    if sys.platform == "win32":
        return Path(os.environ.get("APPDATA", Path.home())) / "Surface Solar Load"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "Surface Solar Load"
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "surface-solar-load"


class Problem(Exception):
    """Something to tell the person: the text goes to the page."""


def slug(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60] or "place"


def write(path, text):
    """All of it or nothing: a program that is stopped halfway leaves the old file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=path.parent, prefix=".new-")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(name, path)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise


class App:
    def __init__(self, data):
        self.data = Path(data)
        self.places, self.project = self.data / "places", self.data / "project.json"
        self.places.mkdir(parents=True, exist_ok=True)
        self.jobs, self.numbers, self.run, self.lock = {}, itertools.count(1), None, threading.Lock()

    # --- work that takes a while ---

    def start(self, work):
        """Run ``work(progress)`` next to the server; the page asks how it goes."""
        key = str(next(self.numbers))
        job = self.jobs[key] = {"state": "busy", "done": 0.0, "text": ""}
        for old in list(self.jobs)[:-20]:
            if self.jobs[old]["state"] != "busy":
                del self.jobs[old]

        def progress(done, text):
            job.update(done=float(done), text=text)

        def go():
            try:
                job.update(result=work(progress), state="done", done=1.0)
            except (WeatherError, Problem, ValueError) as e:
                job.update(state="failed", error=str(e))
            except MemoryError:
                job.update(state="failed", error="This is too much for the memory of this computer. Choose fewer years or a larger step.")
            except Exception as e:
                traceback.print_exc()
                job.update(state="failed", error=f"Something went wrong in the app: {type(e).__name__}: {e}")
        threading.Thread(target=go, daemon=True).start()
        return {"job": key}

    # --- places: weather and the cloud pattern learned from it ---

    def known(self):
        """The places that can be used without a download."""
        out = []
        for path in sorted(self.places.glob("*.json")):
            try:
                m = json.loads(path.read_text(encoding="utf-8"))
                out.append({"id": path.stem, "name": m["name"], "lat": m["lat"], "lon": m["lon"], "source": m["source"], "years": m["years"],
                            "measured": path.with_suffix(".npz").exists(), "own": True})
            except (ValueError, KeyError, OSError):
                continue
        for name in CloudModel.built_in():
            m = CloudModel.load(name)
            out.append({"id": "built-in:" + name, "name": m.name, "lat": m.lat, "lon": m.lon, "source": m.source, "years": m.years,
                        "measured": False, "own": False})
        return out

    def _path(self, key):
        if not re.fullmatch(r"[a-z0-9-]+", key):
            raise Problem("There is no such place.")
        return self.places / f"{key}.json"

    def model(self, key):
        if key.startswith("built-in:") and key[9:] in CloudModel.built_in():
            return CloudModel.load(key[9:])
        if not self._path(key).exists():
            raise Problem("There is no such place.")
        return CloudModel.load(self._path(key))

    def weather(self, key):
        path = None if key.startswith("built-in:") else self._path(key).with_suffix(".npz")
        if path is None or not path.exists():
            return None
        with np.load(path) as z:
            part = lambda k: z[k].astype(float) if k in z else None
            return Weather(float(z["lat"]), float(z["lon"]), z["times"], part("ghi"), part("dhi"), part("temp"), int(z["step"]), str(z["source"]))

    def learn(self, weather, name, progress):
        progress(0.97, "Learning the cloud pattern")
        model = CloudModel.learn(weather, name)
        key = slug(f"{name} {weather.source} {weather.years[0]} {weather.years[1]}")
        arrays = {k: getattr(weather, k).astype("float32") for k in ("ghi", "dhi", "temp") if getattr(weather, k) is not None}
        path = self._path(key).with_suffix(".npz")
        with open(path.with_suffix(".part"), "wb") as f:
            np.savez_compressed(f, lat=weather.lat, lon=weather.lon, times=weather.times, step=weather.step, source=weather.source, **arrays)
        os.replace(path.with_suffix(".part"), path)
        write(self._path(key), json.dumps(model.as_dict(), separators=(",", ":")))
        return self.describe(key)

    def describe(self, key):
        """What was learned, and how well made-up weather looks like what was measured."""
        m, w = self.model(key), self.weather(key)
        made = m.generate(2001, 20, seed=1)
        t = np.array([f"2023-{a:02d}-15T{h:02d}:30:00" for a in range(1, 13) for h in range(24)], "datetime64[s]")
        t = t - np.timedelta64(int(round(m.lon * 240)), "s")                    # hours of the sun, as in the model
        light = clear_mean(t, 3600, m.lat, m.lon).reshape(12, 24) > DAYLIGHT
        index = ((m.quantiles[..., 1:] + m.quantiles[..., :-1]) / 2 * np.diff(_levels())).sum(-1)
        out = {"id": key, "name": m.name, "lat": m.lat, "lon": m.lon, "source": m.source, "years": m.years,
               "index": [[round(float(index[a, h]), 3) if light[a, h] else None for h in range(24)] for a in range(12)],
               "made": _figures(made), "measured": None, "complete": None, "carry": np.round(m.day_share * m.day_carry, 2).tolist()}
        if w is not None:
            out["measured"], out["complete"] = _figures(w if w.step == 3600 else hourly(w)), round(w.complete, 4)
        return out

    def forget(self, key):
        path = self._path(key)
        path.unlink(missing_ok=True)
        path.with_suffix(".npz").unlink(missing_ok=True)
        return {"places": self.known()}

    # --- loads ---

    def calculate(self, q, progress):
        model, house = self.model(q["place"]), House.from_dict(q["house"])
        surfaces = house.surfaces(shell=bool(q.get("shell")))
        if not surfaces:
            raise Problem("There is nothing to calculate yet: draw a window or a panel on the house first.")
        step, years = int(q.get("step", 3600)), int(q.get("years", 10))
        if step not in (600, 900, 1800, 3600):
            raise Problem("The step can be 10, 15, 30 or 60 minutes.")
        if q.get("mode") == "measured":
            weather = self.weather(q["place"])
            if weather is None:
                raise Problem("The measured years of this place are not on this computer. Download them, or use generated weather.")
            weather = weather.between(weather.years[1] - years + 1, weather.years[1])
            if weather.step < step:
                weather = hourly(weather)
        else:
            weather = model.generate(int(q.get("first", 2025)), max(1, min(years, 100)), int(q.get("seed", 0)))
        step = min(step, weather.step)
        rows = len(weather) * weather.step // step * len(surfaces)
        if rows > LIMIT:
            raise Problem(f"That is {rows / 1e6:.0f} million values. Choose fewer years, a larger step or fewer surfaces (at most {LIMIT / 1e6:.0f} million).")
        progress(0.2, f"Calculating {len(surfaces)} surfaces for {weather.years[1] - weather.years[0] + 1} years")
        result = calculate(weather, surfaces, q.get("albedo", 0.2), step, model)
        progress(0.8, "Adding up")
        number = next(self.numbers)
        with self.lock:
            self.run = (number, result)                           # only the last one: it can be large
        out = {"run": number, "name": model.name, "years": list(weather.years), "source": weather.source, "step": step, "rows": len(result.times),
               "mode": q.get("mode"), "surfaces": []}
        for s in surfaces:
            load = result.monthly(s.name)
            whole = load.sum(axis=1)
            parts = {k: result.monthly(s.name, k).mean(axis=0) for k in (*sky.COMPONENTS, "total")}
            out["surfaces"].append({
                **s.as_dict(), "year": _band(whole), "months": [_band(load[:, m]) for m in range(12)],
                "parts": {"beam": _r(parts["beam"]), "sky": _r(parts["isotropic"] + parts["horizon"]), "circumsolar": _r(parts["circumsolar"]),
                          "ground": _r(parts["ground"])},
                "total": round(float(parts["total"].sum()), 1), "peak": round(float(np.quantile(result.surfaces[s.name]["load"], 0.9995))),
                "days": [{("mean" if k == "mean" else f"p{round(k * 100)}"): _r(v, 1) for k, v in result.typical_day(s.name, m).items()} for m in range(12)]})
        return out

    def moment(self, q):
        """The loads at one moment under a sky that lets through ``clear`` of the sun of a cloudless day."""
        house = House.from_dict(q["house"])
        when = np.datetime64(q["when"][:19], "s")
        lat, lon = float(q["lat"]), float(q["lon"])
        el, az = sun.position(when, lat, lon)
        ghi = float(sun.clear_sky(el)[0]) * float(q.get("clear", 1))
        found = SolarLoads(lat, lon, house, albedo=q.get("albedo", 0.2)).at(when, ghi) if house.openings else {}
        return {"elevation": round(float(el[0]), 2), "azimuth": round(float(az[0]), 2), "ghi": round(ghi),
                "loads": {n: {"load": round(v["load"]), "total": round(v["total"])} for n, v in found.items()}}

    def snippet(self, q):
        """A Python program with this very house and place."""
        house = House.from_dict(q["house"]).as_dict()
        house["openings"] = [{k: v for k, v in o.items() if v not in (None, 0.0) or k in ("x", "y")} for o in house["openings"]]
        m = self.model(q["place"])
        built_in = q["place"].startswith("built-in:")
        lines = ",\n".join("        " + repr(o) for o in house.pop("openings"))
        sizes = ", ".join(f"{k}={v!r}" for k, v in house.items())
        return {"file": None if built_in else f"{slug(m.name)}.json", "text": f'''from datetime import datetime, timezone

from surface_solar_load_statistics import CloudModel, House, SolarLoads

house = House(
    {sizes},
    openings=[
{lines},
    ])
clouds = CloudModel.load("{q['place'][9:] if built_in else slug(m.name) + '.json'}")
sun = SolarLoads({m.lat}, {m.lon}, house, clouds, albedo={q.get('albedo', 0.2)!r})

now = datetime.now(timezone.utc)
for name, s in sun.at(now, ghi=420).items():          # 420 W/m2 measured on a level surface
    print(name, round(s["load"]), "W, of which direct", round(s["beam"]), "W/m2")
'''}


def _levels():
    from ..clouds import LEVELS
    return LEVELS


def _r(a, n=2):
    return np.round(np.asarray(a, float), n).tolist()


def _band(a):
    return {"mean": round(float(np.mean(a)), 2), "p10": round(float(np.quantile(a, 0.1)), 2), "p90": round(float(np.quantile(a, 0.9)), 2)}


def _figures(w):
    """Figures to compare two sets of weather with: the months, the years and the days (kWh/m2)."""
    clear = clear_mean(w.times, w.step, w.lat, w.lon)
    k = np.isfinite(w.ghi)
    month = w.times.astype("datetime64[M]").astype(int) % 12
    days = np.array([28.25 if m == 1 else 30 if m in (3, 5, 8, 10) else 31 for m in range(12)])
    n = len(w) // 24 * 24
    day = np.where(k, w.ghi, np.nan)[:n].reshape(-1, 24).sum(axis=1) / 1000
    day = day[np.isfinite(day)]
    months = [float(w.ghi[k & (month == m)].mean() * 24 * days[m] / 1000) if (k & (month == m)).any() else 0.0 for m in range(12)]
    return {"months": _r(months, 1), "year": round(sum(months)), "day": {q: round(float(np.quantile(day, q / 100)), 2) for q in (10, 50, 90)},
            "through": round(float(w.ghi[k].sum() / clear[k].sum()), 3)}


class Handler(BaseHTTPRequestHandler):
    app = None
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def _local(self):
        """Only pages of this app may ask: not another website in the same browser, whatever name it gives this address."""
        host = self.headers.get("Host", "").rsplit(":", 1)[0]
        origin = self.headers.get("Origin")
        return host in ("127.0.0.1", "localhost") and (origin is None or origin == f"http://{self.headers.get('Host')}")

    def _send(self, body, kind="application/json; charset=utf-8", code=200, more=()):
        body = body if isinstance(body, bytes) else body.encode() if isinstance(body, str) else json.dumps(body).encode()
        self.send_response(code)
        for k, v in (("Content-Type", kind), ("Content-Length", str(len(body))), ("Cache-Control", "no-store"), ("X-Content-Type-Options", "nosniff"),
                     ("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:"), *more):
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _answer(self, make):
        if not self._local():
            self.close_connection = True
            return self._send({"error": "not allowed"}, code=403)
        try:
            self._send(make())
        except (Problem, WeatherError, ValueError, KeyError, TypeError) as e:
            self._send({"error": f"{e} is missing" if isinstance(e, KeyError) else str(e)}, code=400)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:
            traceback.print_exc()
            self._send({"error": f"Something went wrong in the app: {type(e).__name__}: {e}"}, code=500)

    def do_GET(self):
        url = urllib.parse.urlsplit(self.path)
        q, app = dict(urllib.parse.parse_qsl(url.query)), self.app
        if url.path == "/api/download":
            return self._download(q)
        routes = {
            "/api/start": lambda: {"version": __version__, "places": app.known(), "kinds": {k: v[0] for k, v in KINDS.items()},
                                   "stations": [{"lat": s[1], "lon": s[2], "name": s[3]} for s in KNMI_STATIONS],
                                   "project": json.loads(app.project.read_text(encoding="utf-8")) if app.project.exists() else None},
            "/api/find": lambda: {"places": find_place(q["name"][:100])},
            "/api/sources": lambda: {"sources": suggest(float(q["lat"]), float(q["lon"]))},
            "/api/place": lambda: app.describe(q["id"]),
            "/api/job": lambda: app.jobs.get(q["id"]) or {"state": "failed", "error": "This work is not known any more."},
        }
        if url.path in routes:
            return self._answer(routes[url.path])
        if not self._local():
            return self._send("not allowed", "text/plain", 403)
        path = (WEB / urllib.parse.unquote(url.path).lstrip("/")).resolve()
        if path == WEB.resolve():
            path = WEB / "index.html"
        if not path.is_relative_to(WEB.resolve()) or not path.is_file():
            return self._send("not found", "text/plain", 404)
        kind = {".js": "text/javascript", ".css": "text/css", ".html": "text/html"}.get(path.suffix) or mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self._send(path.read_bytes(), kind + ("; charset=utf-8" if kind.startswith("text/") else ""))

    def do_POST(self):
        size, app = int(self.headers.get("Content-Length") or 0), self.app
        if size > UPLOAD or not self._local():
            self.close_connection = True
            return self._send({"error": "This file is too large." if self._local() else "not allowed"}, code=413 if self._local() else 403)
        body, url = self.rfile.read(size), urllib.parse.urlsplit(self.path)
        if url.path == "/api/file":
            q = dict(urllib.parse.parse_qsl(url.query))

            def work(progress):
                progress(0.3, "Reading the file")
                here = (float(q["lat"]), float(q["lon"])) if q.get("lat") else (None, None)
                found = read(body, *here, name=q.get("name", "own file")[:80])
                return app.learn(found, q.get("place") or found.source, progress)
            return self._answer(lambda: app.start(work))

        def make():
            q = json.loads(body or b"{}")
            if url.path == "/api/fetch":
                def work(progress):
                    w = fetch(q["source"], float(q["lat"]), float(q["lon"]), int(q["first"]), int(q["last"]), lambda d, t: progress(d * 0.95, t))
                    return app.learn(w, str(q.get("name") or w.source)[:80], progress)
                return app.start(work)
            if url.path == "/api/calculate":
                return app.start(lambda progress: app.calculate(q, progress))
            if url.path == "/api/moment":
                return app.moment(q)
            if url.path == "/api/snippet":
                return app.snippet(q)
            if url.path == "/api/forget":
                return app.forget(q["id"])
            if url.path == "/api/project":
                write(app.project, json.dumps(q))
                return {"saved": True}
            raise Problem("There is no such page.")
        self._answer(make)

    def _download(self, q):
        if not self._local():
            return self._send("not allowed", "text/plain", 403)
        try:
            if q.get("what") == "model":
                m = self.app.model(q["place"])
                return self._send(json.dumps(m.as_dict(), separators=(",", ":")), more=[("Content-Disposition", f'attachment; filename="{slug(m.name)}.json"')])
            with self.app.lock:
                number, result = self.app.run or (None, None)
            if result is None or str(number) != q.get("run"):
                raise Problem("This calculation is not in memory any more. Calculate again.")
        except Problem as e:
            return self._send(str(e), "text/plain; charset=utf-8", 404)
        parts, name = q.get("parts") == "1", slug(q.get("name", "solar-loads"))
        if q.get("what") == "npz":
            f = io.BytesIO()
            result.to_npz(f, parts)
            return self._send(f.getvalue(), "application/octet-stream", more=[("Content-Disposition", f'attachment; filename="{name}.npz"')])
        self.send_response(200)                                   # large: written as it goes, the end of the connection is the end
        for k, v in (("Content-Type", "text/csv; charset=utf-8"), ("Content-Disposition", f'attachment; filename="{name}.csv"'), ("Connection", "close")):
            self.send_header(k, v)
        self.end_headers()
        self.close_connection = True
        out = io.TextIOWrapper(io.BufferedWriter(_Raw(self.wfile), 1 << 16), encoding="utf-8", newline="")
        try:
            result.to_csv(out, parts)
            out.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass


class _Raw(io.RawIOBase):
    def __init__(self, to):
        self.to = to

    def writable(self):
        return True

    def write(self, b):
        self.to.write(b)
        return len(b)


def serve(data=None, port=0):
    handler = type("Handler", (Handler,), {"app": App(data or data_folder())})
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    server.daemon_threads = True
    return server


def main(argv=None):
    parser = argparse.ArgumentParser(prog="solar-load", description="Surface Solar Load: the sun on your windows and panels")
    parser.add_argument("--port", type=int, default=0, help="0 = any free one")
    parser.add_argument("--data", type=Path, help="folder for places and the house (default: the one for apps on this system)")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--with-parent", action="store_true", help="stop when the standard input closes (the desktop window)")
    parser.add_argument("--version", action="version", version=__version__)
    args = parser.parse_args(argv)
    if getattr(sys, "frozen", False) and not os.environ.get("SSL_CERT_FILE"):
        import certifi                                            # a frozen program does not find the certificates of the system
        os.environ["SSL_CERT_FILE"] = certifi.where()
    server = serve(args.data, args.port)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print("[app] " + json.dumps({"url": url, "version": __version__, "started": datetime.now(timezone.utc).isoformat()}), flush=True)
    if args.with_parent:
        threading.Thread(target=lambda: (sys.stdin.read(), server.shutdown()), daemon=True).start()
    elif not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
