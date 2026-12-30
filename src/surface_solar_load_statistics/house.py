"""A simple house: a block with a roof, and windows, openings and panels on its faces.

The front looks towards ``azimuth``. Left and right are as seen by somebody who stands outside and looks at that face.
A position on a face is (x, y) in metres from its lower left corner; on a roof y runs up the slope.
"""
import math
from dataclasses import asdict, dataclass, field

from .surfaces import Surface

ROOFS = ("gable", "flat", "shed")


@dataclass
class Opening:
    name: str
    face: str
    x: float
    y: float
    w: float
    h: float
    kind: str = "window"
    factor: float | None = None
    overhang: float = 0.0             # an awning or canopy directly above it, m
    tilt: float | None = None         # panels on a flat roof: the slope of the rack ...
    azimuth: float | None = None      # ... and where it faces


def _inside(outline, o, slack=0.011):
    """Whether the whole opening lies on the (convex) face."""
    for (x1, y1), (x2, y2) in zip(outline, outline[1:] + outline[:1]):
        length = math.hypot(x2 - x1, y2 - y1)
        for px, py in ((o.x, o.y), (o.x + o.w, o.y), (o.x, o.y + o.h), (o.x + o.w, o.y + o.h)):
            if ((x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)) / length < -slack:
                return False
    return True


@dataclass
class House:
    """Sizes in metres. A gable roof has its ridge parallel to the front; a shed roof slopes down to the front."""
    width: float = 8.0
    depth: float = 9.0
    height: float = 5.5
    roof: str = "gable"
    pitch: float = 40.0
    eaves: float = 0.4
    azimuth: float = 180.0
    skyline: float = 0.0
    openings: list = field(default_factory=list)

    def __post_init__(self):
        if self.roof not in ROOFS:
            raise ValueError(f"unknown roof {self.roof!r}: choose from {', '.join(ROOFS)}")
        for key in ("width", "depth", "height", "pitch", "eaves", "azimuth", "skyline"):
            setattr(self, key, float(getattr(self, key)))
        if min(self.width, self.depth, self.height) <= 0 or not 0 <= self.pitch < 85 or self.eaves < 0:
            raise ValueError("the sizes of the house do not make a house")
        self.openings = [o if isinstance(o, Opening) else Opening(**{k: v for k, v in o.items() if k in Opening.__dataclass_fields__})
                         for o in self.openings]
        names = [o.name for o in self.openings]
        twice = {n for n in names if names.count(n) > 1}
        if twice:
            raise ValueError(f"two openings have the same name: {', '.join(sorted(twice))}")

    @property
    def rise(self):
        """How much higher the roof is than the front wall."""
        run = {"gable": self.depth / 2, "shed": self.depth, "flat": 0.0}[self.roof]
        return run * math.tan(math.radians(self.pitch))

    def faces(self):
        """{face: {tilt, azimuth, width, height, area, outline}}; height is the largest one, area the real one."""
        a, w, d, h, up = self.azimuth, self.width, self.depth, self.height, self.rise
        def face(tilt, turn, wide, high, area=None, outline=None):
            return {"tilt": tilt, "azimuth": (a + turn) % 360, "width": wide, "height": high, "area": wide * high if area is None else area,
                    "outline": outline or [(0, 0), (wide, 0), (wide, high), (0, high)]}
        back = h + up if self.roof == "shed" else h
        base = [(0, 0), (d, 0)]
        left, right = {"gable": ([(d, h), (d / 2, h + up), (0, h)],) * 2, "flat": ([(d, h), (0, h)],) * 2,
                       "shed": ([(d, h), (0, h + up)], [(d, h + up), (0, h)])}[self.roof]
        out = {"front": face(90, 0, w, h), "back": face(90, 180, w, back),
               "left": face(90, 90, d, h + up, d * (h + up / 2), base + left),
               "right": face(90, -90, d, h + up, d * (h + up / 2), base + right)}
        slope = math.cos(math.radians(self.pitch))
        if self.roof == "gable":
            out["roof_front"] = face(self.pitch, 0, w, d / 2 / slope)
            out["roof_back"] = face(self.pitch, 180, w, d / 2 / slope)
        elif self.roof == "shed":
            out["roof"] = face(self.pitch, 0, w, d / slope)
        else:
            out["roof"] = face(0, 0, w, d)
        return out

    def _eave(self, face):
        """How high the edge of the roof is that sticks out over this wall, or None without one."""
        over = ("front", "back", "left", "right") if self.roof == "flat" else ("front", "back")
        if face not in over or not self.eaves:
            return None
        fall = 0.0 if self.roof == "flat" else self.eaves * math.tan(math.radians(self.pitch))      # lower than the top of the wall
        if self.roof == "shed" and face == "back":
            return self.height + self.rise + fall
        return self.height - fall

    def surfaces(self, shell=False):
        """The openings as Surfaces; with ``shell`` also what is left of every wall and roof."""
        faces, out, taken = self.faces(), [], {}
        for o in self.openings:
            if o.face not in faces:
                raise ValueError(f"{o.name}: a house with a {self.roof} roof has no face {o.face!r}")
            f = faces[o.face]
            if not (o.w > 0 and o.h > 0):
                raise ValueError(f"{o.name}: the width and the height have to be more than zero")
            if not _inside(f["outline"], o):
                raise ValueError(f"{o.name} does not fit on the {o.face.replace('_', ' ')} of the house")
            racked = o.kind == "panel" and self.roof == "flat" and o.face == "roof" and o.tilt
            tilt = float(o.tilt) if racked else f["tilt"]
            azimuth = float(self.azimuth if o.azimuth is None else o.azimuth) if racked else f["azimuth"]
            eave = self._eave(o.face)
            if o.overhang or eave is None:                               # an awning is nearer than the eave, so it wins
                overhang, gap = float(o.overhang), 0.0
            else:
                overhang, gap = self.eaves, eave - (o.y + o.h)
            out.append(Surface(o.name, tilt, azimuth, o.w * o.h, o.kind, o.factor, o.h, overhang, gap, self.skyline))
            taken[o.face] = taken.get(o.face, 0.0) + o.w * o.h
        if shell:
            for name, f in faces.items():
                eave = self._eave(name)
                out.append(Surface(name, f["tilt"], f["azimuth"], max(0.0, f["area"] - taken.get(name, 0.0)), "wall", None, f["height"],
                                   0.0 if eave is None else self.eaves, 0.0 if eave is None else eave - f["height"], self.skyline))
        return out

    def as_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
