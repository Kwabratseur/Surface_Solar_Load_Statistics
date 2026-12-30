# The first version (2020-2022)

`Get_Radiation.py`, its notebook and its data, as they were. The package in `src/` replaces them. The KNMI files here can be opened in
the app as your own file.

**Do not use its numbers for tilted surfaces.** While making the new version these faults came up:

| Where | What | Effect |
|---|---|---|
| `InclanatedRadiationComponents`, `theta` | uses the orientation where the slope belongs | direct sun does not depend on the slope at all |
| `GetIncidentRadiation`, ground | `1 - sin(slope)` instead of `1 - cos(slope)` | no ground reflection on a wall or window |
| `BC_AS`, last row | -1.1377 instead of -1.377 | sky light on very clear days |
| `CalcStats` / `CalcStatsSet` | the mean and the standard deviation are swapped | generated radiation is drawn from the wrong distribution |
| `CalculateLocalVariation` | `kt` is divided by radiation square to the sun, not on level ground | wrong share of diffuse light |
| `ToCSV`, `SanityCheck` | Python 2 (`"wb"`, `basestring`, `long`) | the questions and the files do not work in Python 3 |
| `Unit_Test.py` | latitude and longitude are swapped | calculates for the Indian Ocean |

With the same weather (0.6 of a clear sky, all year, ground 20 %) the old geometry gives, against the new one, which agrees with
[pvlib](https://pvlib-python.readthedocs.io):

| Surface | Old, kWh/m2 | New, kWh/m2 |
|---|---|---|
| South window | 770 | 781 |
| East window | 557 | 618 |
| North window | 302 | 413 |
| Roof, 35 degrees south | 1037 | 1131 |
| Roof, 35 degrees west | 824 | 947 |
