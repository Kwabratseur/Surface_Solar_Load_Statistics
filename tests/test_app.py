import http.client
import json
import threading
import time
import urllib.parse

import numpy as np
import pytest

from surface_solar_load_statistics import CloudModel
from surface_solar_load_statistics.app import server as app

HOUSE = {"width": 8, "depth": 9, "height": 5.4, "roof": "gable", "pitch": 42, "eaves": 0.4, "azimuth": 180, "openings": [
    {"name": "Living room", "face": "front", "x": 1, "y": 0.3, "w": 3, "h": 2.1, "kind": "window"},
    {"name": "Panels", "face": "roof_front", "x": 1, "y": 1, "w": 5, "h": 3, "kind": "panel"}]}


@pytest.fixture(scope="module")
def port(tmp_path_factory):
    server = app.serve(tmp_path_factory.mktemp("data"))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1]
    server.shutdown()


def ask(port, path, body=None, headers=None, raw=False):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    data = None if body is None else body if isinstance(body, bytes) else json.dumps(body)
    c.request("GET" if body is None else "POST", path, data, headers or {})
    r = c.getresponse()
    text = r.read()
    return (r.status, text) if raw else (r.status, json.loads(text))


def wait(port, answer):
    status, start = answer
    assert status == 200, start
    for _ in range(600):
        job = ask(port, f"/api/job?id={start['job']}")[1]
        if job["state"] != "busy":
            return job
        time.sleep(0.05)
    raise AssertionError("not ready in time")


def test_pages_and_what_is_not_served(port):
    for path in ("/", "/app.js", "/vendor/three.js", "/vendor/world.json", "/icon.svg"):
        assert ask(port, path, raw=True)[0] == 200, path
    for path in ("/../server.py", "/%2e%2e/server.py", "/nothing"):
        assert ask(port, path, raw=True)[0] == 404, path


def test_other_websites_get_nothing(port):
    assert ask(port, "/api/start", headers={"Host": f"evil.example:{port}"})[0] == 403
    assert ask(port, "/api/start", headers={"Origin": "https://evil.example"})[0] == 403
    assert ask(port, "/api/project", {}, headers={"Origin": "https://evil.example"})[0] == 403
    assert ask(port, "/api/download?what=model&place=built-in:twenthe", headers={"Host": "evil.example"}, raw=True)[0] == 403


def test_from_place_to_files(port):
    start = ask(port, "/api/start")[1]
    assert {p["id"] for p in start["places"]} >= {"built-in:twenthe", "built-in:de-bilt"} and len(start["stations"]) == 32
    q = {"place": "built-in:twenthe", "house": HOUSE, "mode": "generated", "years": 3, "step": 3600, "shell": True}
    job = wait(port, ask(port, "/api/calculate", q))
    assert job["state"] == "done", job
    r = job["result"]
    by = {s["name"]: s for s in r["surfaces"]}
    assert set(by) == {"Living room", "Panels", "front", "back", "left", "right", "roof_front", "roof_back"}
    window = by["Living room"]
    assert 500 < window["total"] < 1100 and window["year"]["p10"] <= window["year"]["mean"] <= window["year"]["p90"]
    assert sum(sum(p) for p in window["parts"].values()) == pytest.approx(window["total"], abs=1)
    assert sum(m["mean"] for m in window["months"]) == pytest.approx(window["year"]["mean"], abs=1)
    status, text = ask(port, f"/api/download?run={r['run']}&what=csv&parts=0", raw=True)
    lines = text.decode().splitlines()
    assert status == 200 and len(lines) == r["rows"] + 1 and "Living room.load_w" in lines[0] and "beam" not in lines[0]
    assert ask(port, "/api/download?run=999&what=csv", raw=True)[0] == 404


def test_own_file_becomes_a_place(port, tmp_path):
    w = CloudModel.load("de-bilt").generate(2010, 2, seed=2)
    table = "time,ghi\n" + "\n".join(f"{t - np.timedelta64(1800, 's')},{g:.1f}" for t, g in zip(w.times, w.ghi))
    q = urllib.parse.urlencode({"lat": 52.1, "lon": 5.18, "name": "roof.csv", "place": "My roof"})
    job = wait(port, ask(port, "/api/file?" + q, table.encode()))
    assert job["state"] == "done", job
    place = job["result"]
    assert place["name"] == "My roof" and place["years"] == [2010, 2011] and place["measured"]["year"] == pytest.approx(place["made"]["year"], rel=0.12)
    r = wait(port, ask(port, "/api/calculate", {"place": place["id"], "house": HOUSE, "mode": "measured", "years": 1, "step": 900}))["result"]
    assert r["years"] == [2011, 2011] and r["rows"] == 365 * 96
    model = ask(port, f"/api/download?what=model&place={place['id']}")[1]
    assert CloudModel.from_dict(model).name == "My roof"
    code = ask(port, "/api/snippet", {"house": HOUSE, "place": place["id"]})[1]
    (tmp_path / code["file"]).write_text(json.dumps(model))
    exec(compile(code["text"].replace(f'"{code["file"]}"', repr(str(tmp_path / code["file"]))), "snippet", "exec"), {})
    left = ask(port, "/api/forget", {"id": place["id"]})[1]["places"]
    assert place["id"] not in [p["id"] for p in left]


def test_mistakes_get_an_answer(port):
    assert "whole year" in wait(port, ask(port, "/api/file?lat=1&lon=1&name=x", b"time,ghi\n" + b"\n".join(b"2023-06-01T%02d:00,5" % h for h in range(24)) * 1))["error"]
    bad = {**HOUSE, "openings": [{**HOUSE["openings"][0], "x": 7}]}
    status, answer = ask(port, "/api/moment", {"house": bad, "lat": 52, "lon": 6, "when": "2025-06-21T12:00:00"})
    assert status == 400 and "does not fit" in answer["error"]
    assert "million" in wait(port, ask(port, "/api/calculate", {"place": "built-in:twenthe", "house": HOUSE, "years": 100, "step": 600}))["error"]
    for key in ("../../etc/passwd", "nothing"):
        assert ask(port, "/api/place?id=" + urllib.parse.quote(key))[0] == 400
    assert ask(port, "/api/sources?lat=a&lon=1")[0] == 400


def test_moment_and_project(port):
    m = ask(port, "/api/moment", {"house": HOUSE, "lat": 52.27, "lon": 6.89, "when": "2025-03-21T12:00:00.000Z"})[1]
    assert m["loads"]["Living room"]["load"] > 1000 and 30 < m["elevation"] < 45
    assert ask(port, "/api/project", {"house": HOUSE})[1] == {"saved": True}
    assert ask(port, "/api/start")[1]["project"]["house"] == HOUSE
