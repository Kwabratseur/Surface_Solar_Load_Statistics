"""A surface that catches sun, and what it does with it."""
from dataclasses import asdict, dataclass

import numpy as np

# what happens to the light: default factor, and how fast a flat angle costs light (ASHRAE b0)
KINDS = {"window": (0.60, 0.10),      # factor = g-value (SHGC) of the glass: heat that enters the room
         "opening": (1.00, 0.0),      # a hole: all of it enters
         "panel": (0.20, 0.05),       # factor = efficiency of the module: electricity, after system losses
         "wall": (0.60, 0.0)}         # factor = absorptance: heat taken up by the outside of a wall or roof
PANEL_SYSTEM = 0.90                   # inverter, cables, dirt
PANEL_TEMP = -0.0035                  # per degree above 25
PANEL_HEATING = 0.03                  # degrees above the air per W/m2


@dataclass
class Surface:
    """``tilt`` 0 = flat on the ground, 90 = upright. ``azimuth`` = the compass bearing it looks towards.

    ``overhang`` is how far an eave or canopy sticks out (m) and ``gap`` how far its edge is above the top of the
    surface; they shade the direct light of upright surfaces of ``height`` m. ``skyline`` is the angle (degrees)
    below which trees or buildings hide the sun."""
    name: str
    tilt: float
    azimuth: float
    area: float = 1.0
    kind: str = "window"
    factor: float | None = None
    height: float = 1.0
    overhang: float = 0.0
    gap: float = 0.0
    skyline: float = 0.0

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"unknown kind {self.kind!r}: choose from {', '.join(KINDS)}")
        if self.factor is None:
            self.factor = KINDS[self.kind][0]
        for key in ("tilt", "azimuth", "area", "factor", "height", "overhang", "gap", "skyline"):
            value = float(getattr(self, key))
            if not np.isfinite(value):
                raise ValueError(f"{self.name}: {key} is not a number")
            setattr(self, key, value)
        if not 0 <= self.tilt <= 180:
            raise ValueError(f"{self.name}: tilt has to be between 0 and 180 degrees")
        if self.area < 0 or self.height <= 0 or self.overhang < 0:
            raise ValueError(f"{self.name}: a size cannot be negative")

    def as_dict(self):
        return asdict(self)

    def sunlit(self, elevation, sun_azimuth):
        """The share of the surface (0..1) that the direct sun reaches past the overhang and the skyline."""
        lit = np.where(elevation > self.skyline, 1.0, 0.0)
        if self.overhang > 0 and self.tilt > 45:
            facing = np.cos(np.radians(sun_azimuth - self.azimuth))
            drop = self.overhang * np.tan(np.radians(np.clip(elevation, 0, 89))) / np.maximum(facing, 1e-3)
            lit = lit * np.where(facing > 0, 1 - np.clip((drop - self.gap) / self.height, 0, 1), 1.0)
        return lit

    def load(self, parts, cos_incidence, temp=None):
        """Watts from the parts of the radiation: heat for a window, opening or wall, electricity for a panel."""
        b0 = KINDS[self.kind][1]
        with np.errstate(divide="ignore"):
            straight = np.where(cos_incidence > 0.02, np.clip(1 - b0 * (1 / np.maximum(cos_incidence, 0.02) - 1), 0, 1), 0.0)
        if b0 == 0:
            straight = 1.0
        light = (parts["beam"] + parts["circumsolar"]) * straight \
            + (parts["isotropic"] + parts["horizon"] + parts["ground"]) * (1 - b0)
        watts = light * self.area * self.factor
        if self.kind == "panel":
            watts = watts * PANEL_SYSTEM
            if temp is not None:
                cell = np.nan_to_num(temp, nan=15.0) + PANEL_HEATING * light
                watts = watts * np.clip(1 + PANEL_TEMP * (cell - 25), 0, 1.15)
        return watts
