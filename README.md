# Surface Solar Load Statistics

How much sun falls on your windows, walls and solar panels, anywhere on earth? This project learns the cloud pattern of a place from
years of measurements, and calculates the load on every surface of a house, split into direct sun, sky, the glow around the sun and
the reflection of the ground.

![The house step](Documentation/app-house.png)

There are two parts: an **app** to do it by hand, and a small **Python package** (numpy only) to do it live in your own software.

## The app

For Windows, macOS and Linux (RPM for Fedora, DEB, AppImage): see
[Releases](https://github.com/Kwabratseur/Surface_Solar_Load_Statistics/releases). With Python it is one command:

```bash
pip install surface-solar-load-statistics
```

```bash
solar-load
```

1. **Place**: click the map, or search a town.
2. **Weather**: the app proposes the best source for that place, downloads it and learns the clouds. Your own file works too.
3. **House**: give the sizes, turn the house, and draw windows, openings and panels on it. Every surface shows its load under the sun
   of the chosen moment.
4. **Loads**: calculate measured years, or as many generated years as you like.
5. **Use it**: save the table, or copy a Python program with your house in it.

Everything runs on your own computer. Only a download or a search goes to the internet.

![The results](Documentation/app-loads.png)

## Where the weather comes from

| Source | Area | Years | What it is |
|---|---|---|---|
| [KNMI](https://www.knmi.nl/nederland-nu/klimatologie/uurgegevens) | Netherlands, 32 stations | 1990 on | measured on the ground: best where there is a station near |
| [PVGIS](https://re.jrc.ec.europa.eu/pvg_tools/en/) | Europe, Africa, most of Asia and the Americas | 2005-2023 | satellite, about 5 km |
| [Open-Meteo](https://open-meteo.com/en/docs/historical-weather-api) | whole world | 1950 on | the ERA5 weather model; has a daily limit, and is free for non-commercial use only |
| [NASA POWER](https://power.larc.nasa.gov/) | whole world | 2001 on | satellite, about 100 km |

None of them needs a key. The app also reads KNMI files, EPW files (most building simulation weather, with years of your choice at
[climate.onebuilding.org](https://climate.onebuilding.org)), PVGIS and Open-Meteo JSON, and any table with the columns `time` (UTC, start of
the step) and `ghi` (W/m²).

## The package

```python
from datetime import datetime, timezone
from surface_solar_load_statistics import CloudModel, House, SolarLoads, Surface

house = House(width=8, depth=9, height=5.4, roof="gable", pitch=42, azimuth=180, openings=[
    {"name": "living room", "face": "front", "x": 1, "y": 0.3, "w": 3, "h": 2.1},
    {"name": "bedroom", "face": "right", "x": 3, "y": 3.2, "w": 1.6, "h": 1.4}])
sun = SolarLoads(52.27, 6.89, house, clouds="twenthe")
now = datetime.now(timezone.utc)

sun.at(now, ghi=420)["living room"]["load"]                 # W through the window, from measured radiation

panels = Surface("panels", tilt=35, azimuth=180, area=20, kind="panel")
sun.from_panel(now, 1850, panels)["bedroom"]["load"]        # the same, from the power of the solar panels

hours = [f"2026-06-21T{h:02d}:30" for h in range(6, 18)]
sun.outlook(hours, now, ghi=420)["living room"][0.5]        # the coming hours: 0.1, 0.5 and 0.9 are chances
```

And for years at once:

```python
from surface_solar_load_statistics import CloudModel, calculate, fetch

weather = fetch("knmi", 52.27, 6.89, 2006, 2025)
clouds = CloudModel.learn(weather, "Twenthe")
clouds.save("twenthe.json")                                  # 45 kB, all that is needed to generate weather
result = calculate(clouds.generate(2026, years=20), house, step=900)
result.monthly("living room")                                # kWh, [year][month]
with open("loads.csv", "w") as f:
    result.to_csv(f)
```

Azimuth is a compass bearing (north 0, east 90, south 180). Times are UTC.

## How it calculates

- **Clouds.** The model holds, for every month and hour, how often each degree of cloudiness occurs, and how long weather lasts: a part per
  day that carries over to the next one and a part per hour.
- **Surfaces.** Diffuse share by Erbs, the sky by Perez 1990 (*Solar Engineering of Thermal Processes*, 2.10 and 2.16). The tests
  compare the sun and the sky with [pvlib](https://pvlib-python.readthedocs.io).
- **Loads.** A window passes its g-value, less at a flat angle. Panels lose efficiency when they are warm. Eaves, awnings and a
  skyline of one height take away direct sun.

De Bilt, 30 years, kWh/m² on level ground, measured against 20 generated years:

| | A year | Spread between years | Grey, bright summer day (1 in 10) | Tomorrow like today (summer, winter) |
|---|---|---|---|---|
| Measured | 997 | 53 | 2.24, 7.04 | 0.39, 0.54 |
| Generated | 988 | 46 | 2.28, 6.93 | 0.37, 0.54 |

### What it does not do

- Steps under an hour are a smooth version of the hour. There are no passing clouds in them, so peaks per minute are too low.
- Very sunny and very grey years are a little rarer in generated weather than in measured weather.
- The shade of eaves counts for direct sun and the glow around it, not for the rest of the sky. The house does not shade itself otherwise.
- The house is a block with a gable, single-slope or flat roof. For other shapes, give the package a list of `Surface`s.

## Development

```bash
pip install -e '.[test]' && pytest -q
```

`tools/build_engine.py` and `desktop/` make the installable app; the workflow *desktop* builds and opens it on Windows, macOS, Ubuntu
and Fedora. The workflow *publish* releases. The first version of this project is in [legacy](legacy/README.md).

MIT licence; see [THIRD_PARTY.md](THIRD_PARTY.md) for the work of others.
