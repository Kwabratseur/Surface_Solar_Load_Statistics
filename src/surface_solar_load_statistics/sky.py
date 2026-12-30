"""Split sunlight into its parts and put it on a tilted surface.

Method: Duffie & Beckman, Solar Engineering of Thermal Processes: Erbs for the diffuse share (2.10.1) and
Perez 1990 for the anisotropic sky (2.16).
"""
import numpy as np

from .sun import air_mass

COMPONENTS = ("beam", "circumsolar", "isotropic", "horizon", "ground")

# Perez 1990, "all sites composite": f11 f12 f13 f21 f22 f23 for each clearness class
_PEREZ_EDGES = np.array([1.065, 1.230, 1.500, 1.950, 2.800, 4.500, 6.200])
_PEREZ = np.array([[-0.008, 0.588, -0.062, -0.060, 0.072, -0.022],
                   [0.130, 0.683, -0.151, -0.019, 0.066, -0.029],
                   [0.330, 0.487, -0.221, 0.055, -0.064, -0.026],
                   [0.568, 0.187, -0.295, 0.109, -0.152, -0.014],
                   [0.873, -0.392, -0.362, 0.226, -0.462, 0.001],
                   [1.132, -1.237, -0.412, 0.288, -0.823, 0.056],
                   [1.060, -1.600, -0.359, 0.264, -1.127, 0.131],
                   [0.678, -0.327, -0.250, 0.156, -1.377, 0.251]])
_COS85 = np.cos(np.radians(85.0))
_DNI_MAX = 1100.0                 # no direct sunlight at the ground is stronger than this


def diffuse_fraction(kt):
    """The diffuse share of global horizontal radiation from the clearness index kt (Erbs et al. 1982)."""
    kt = np.clip(kt, 0.0, 1.0)
    mid = 0.9511 - 0.1604 * kt + 4.388 * kt**2 - 16.638 * kt**3 + 12.336 * kt**4
    return np.where(kt <= 0.22, 1.0 - 0.09 * kt, np.where(kt <= 0.80, mid, 0.165))


def split(ghi, elevation, fraction):
    """(dhi, dni) from global horizontal radiation and its diffuse share. Always ghi = dhi + dni * sin(elevation):
    direct light that a low sun cannot have given is counted as diffuse."""
    s = np.sin(np.radians(elevation))
    dni = np.where(s > 0.01, ghi * (1.0 - fraction) / np.maximum(s, 0.01), 0.0)
    dni = np.clip(dni, 0.0, _DNI_MAX)
    return ghi - dni * np.maximum(s, 0.0), dni


def incidence(tilt, azimuth, elevation, sun_azimuth):
    """Cosine of the angle between the sun and the line square to the surface; negative = sun behind it."""
    e, b = np.radians(elevation), np.radians(tilt)
    return np.sin(e) * np.cos(b) + np.cos(e) * np.sin(b) * np.cos(np.radians(sun_azimuth - azimuth))


def on_surface(tilt, azimuth, ghi, dhi, dni, elevation, sun_azimuth, extra, albedo=0.2):
    """The five parts of the radiation on a surface (W/m2), a dict with the keys of COMPONENTS.

    beam         straight from the sun
    circumsolar  the bright patch of sky around the sun
    isotropic    the even part of the sky
    horizon      the lighter (or, when negative, darker) band along the horizon
    ground       reflected by the ground in front of the surface
    """
    b = np.radians(tilt)
    up = elevation > 0
    a = np.maximum(incidence(tilt, azimuth, elevation, sun_azimuth), 0.0)
    c = np.maximum(np.sin(np.radians(elevation)), _COS85)
    zenith = np.radians(90.0 - np.maximum(elevation, 0.0))
    k = 1.041 * zenith**3
    with np.errstate(divide="ignore", invalid="ignore"):
        eps = np.where(dhi > 0, ((dhi + dni) / np.maximum(dhi, 1e-9) + k) / (1 + k), 1.0)
    f = _PEREZ[np.digitize(eps, _PEREZ_EDGES)]
    delta = dhi * air_mass(elevation) / extra
    f1 = np.where(up, np.maximum(0.0, f[..., 0] + f[..., 1] * delta + f[..., 2] * zenith), 0.0)
    f2 = np.where(up, f[..., 3] + f[..., 4] * delta + f[..., 5] * zenith, 0.0)
    out = {"beam": np.where(up, dni * a, 0.0),
           "circumsolar": dhi * f1 * a / c,
           "isotropic": dhi * (1 - f1) * (1 + np.cos(b)) / 2,
           "horizon": dhi * f2 * np.sin(b),
           "ground": ghi * albedo * (1 - np.cos(b)) / 2}
    # a sky cannot take light away: the dark horizon is at most as large as the rest of the diffuse light
    out["horizon"] = np.maximum(out["horizon"], -(out["isotropic"] + out["circumsolar"]))
    return out
