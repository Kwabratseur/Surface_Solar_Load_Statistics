"""Where the sun is, and how strong it would be without clouds.

Angles are in degrees. Azimuth is the compass bearing: north 0, east 90, south 180, west 270.
Times are UTC; anything numpy reads as datetime64 works, and an aware datetime is converted.
"""
from datetime import datetime, timezone

import numpy as np

SOLAR_CONSTANT = 1361.0          # W/m2


def utc(times):
    """``times`` as a datetime64[s] array in UTC. A naive datetime is taken to be UTC already."""
    def one(t):
        return t.astimezone(timezone.utc).replace(tzinfo=None) if isinstance(t, datetime) and t.tzinfo else t
    if isinstance(times, np.ndarray) and times.dtype.kind == "M":
        return times.astype("datetime64[s]")
    if isinstance(times, (list, tuple)):
        return np.array([one(t) for t in times], "datetime64[s]")
    return np.atleast_1d(np.asarray(one(times), "datetime64[s]"))


def position(times, lat, lon):
    """(elevation, azimuth) of the sun, the elevation as seen through the atmosphere (refraction)."""
    t = utc(times)
    n = (t - np.datetime64("2000-01-01T12:00:00")).astype(float) / 86400.0          # days since J2000
    rad = np.radians
    mean_lon = 280.460 + 0.98564736 * n
    g = rad(357.529 + 0.98560028 * n)
    ecl = rad(mean_lon + 1.915 * np.sin(g) + 0.020 * np.sin(2 * g))
    tilt = rad(23.439 - 0.00000036 * n)
    ra = np.arctan2(np.cos(tilt) * np.sin(ecl), np.cos(ecl))
    dec = np.arcsin(np.sin(tilt) * np.sin(ecl))
    sidereal = 280.46061837 + 360.98564736629 * n + lon
    hour = rad((sidereal - np.degrees(ra) + 180.0) % 360.0 - 180.0)
    p = rad(lat)
    el = np.degrees(np.arcsin(np.clip(np.sin(p) * np.sin(dec) + np.cos(p) * np.cos(dec) * np.cos(hour), -1, 1)))
    az = np.degrees(np.arctan2(-np.sin(hour), np.tan(dec) * np.cos(p) - np.sin(p) * np.cos(hour))) % 360.0
    low = np.maximum(el, -0.8)                                                         # Saemundsson: from true to seen
    lift = np.where(el > -0.8, 0.0170 / np.tan(rad(low + 10.3 / (low + 5.11))), 0.0)
    return el + lift, az


def extraterrestrial(times):
    """Sunlight outside the atmosphere on a surface that faces the sun (W/m2)."""
    t = utc(times)
    day = (t - t.astype("datetime64[Y]")).astype(float) / 86400.0
    b = 2 * np.pi * day / 365.2425
    return SOLAR_CONSTANT * (1.00011 + 0.034221 * np.cos(b) + 0.00128 * np.sin(b)
                             + 0.000719 * np.cos(2 * b) + 0.000077 * np.sin(2 * b))


def clear_sky(elevation):
    """Global horizontal radiation under a cloudless sky (W/m2), Haurwitz 1945. It needs no local haze data,
    and what it misses at a place ends up in the learned cloud pattern."""
    c = np.sin(np.radians(np.maximum(elevation, 0.0)))
    with np.errstate(divide="ignore", over="ignore"):
        return np.where(c > 0, 1098.0 * c * np.exp(-0.057 / np.maximum(c, 1e-6)), 0.0)


def air_mass(elevation):
    """Relative air mass, Kasten & Young 1989."""
    e = np.maximum(elevation, 0.0)
    return 1.0 / (np.sin(np.radians(e)) + 0.50572 * (e + 6.07995) ** -1.6364)
