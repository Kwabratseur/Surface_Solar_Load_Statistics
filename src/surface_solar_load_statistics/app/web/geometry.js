// The shape of the house, the same as in house.py, and the sun as in sun.py.
const rad = d => d * Math.PI / 180, deg = r => r * 180 / Math.PI;
export const round = v => +(Math.round(v * 20) / 20).toFixed(2);                     // 5 cm

export const rise = h => ({ gable: h.depth / 2, shed: h.depth, flat: 0 })[h.roof] * Math.tan(rad(h.pitch));

// every face: o = lower left corner seen from outside, u = to the right, v = up, and its outline in metres
export function faces(h) {
  const { width: w, depth: d, height: H } = h, up = rise(h), p = rad(h.pitch), c = Math.cos(p), s = Math.sin(p);
  const box = (a, b) => [[0, 0], [a, 0], [a, b], [0, b]];
  const f = (o, u, v, outline, wall) => ({ o, u, v, outline, wall, w: Math.max(...outline.map(q => q[0])), h: Math.max(...outline.map(q => q[1])) });
  const left = { gable: [[d, H], [d / 2, H + up], [0, H]], flat: [[d, H], [0, H]], shed: [[d, H], [0, H + up]] }[h.roof];
  const right = { gable: left, flat: left, shed: [[d, H + up], [0, H]] }[h.roof], base = [[0, 0], [d, 0]];
  const out = {
    front: f([-w / 2, 0, d / 2], [1, 0, 0], [0, 1, 0], box(w, H), true),
    back: f([w / 2, 0, -d / 2], [-1, 0, 0], [0, 1, 0], box(w, h.roof === "shed" ? H + up : H), true),
    left: f([-w / 2, 0, -d / 2], [0, 0, 1], [0, 1, 0], [...base, ...left], true),
    right: f([w / 2, 0, d / 2], [0, 0, -1], [0, 1, 0], [...base, ...right], true),
  };
  if (h.roof === "gable") {
    out.roof_front = f([-w / 2, H, d / 2], [1, 0, 0], [0, s, -c], box(w, d / 2 / c));
    out.roof_back = f([w / 2, H, -d / 2], [-1, 0, 0], [0, s, c], box(w, d / 2 / c));
  } else if (h.roof === "shed") out.roof = f([-w / 2, H, d / 2], [1, 0, 0], [0, s, -c], box(w, d / c));
  else out.roof = f([-w / 2, H, d / 2], [1, 0, 0], [0, 0, -1], box(w, d));
  return out;
}

export function inside(face, r) {
  const o = face.outline;
  return o.every(([x1, y1], i) => {
    const [x2, y2] = o[(i + 1) % o.length], l = Math.hypot(x2 - x1, y2 - y1);
    return [[r.x, r.y], [r.x + r.w, r.y], [r.x, r.y + r.h], [r.x + r.w, r.y + r.h]].every(([x, y]) => ((x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)) / l > -0.01);
  });
}

// the nearest place and size for an opening that fits on its face
export function fit(face, r) {
  const q = { ...r };
  q.w = Math.min(Math.max(0.2, q.w), face.w); q.h = Math.min(Math.max(0.2, q.h), face.h);
  const hold = () => { q.x = Math.min(Math.max(0, q.x), face.w - q.w); q.y = Math.min(Math.max(0, q.y), face.h - q.h); };
  hold();
  while (!inside(face, q) && q.y > 0) q.y = Math.max(0, q.y - 0.05);
  while (!inside(face, q) && (q.w > 0.2 || q.h > 0.2)) { q.w = Math.max(0.2, q.w - 0.05); q.h = Math.max(0.2, q.h - 0.05); hold(); }
  for (const k of ["x", "y", "w", "h"]) q[k] = Math.round(q[k] * 100) / 100;
  return q;
}

export function sunAt(ms, lat, lon) {
  const n = ms / 864e5 - 10957.5, g = rad(357.529 + 0.98560028 * n), l = rad(280.46 + 0.98564736 * n + 1.915 * Math.sin(g) + 0.02 * Math.sin(2 * g)), e = rad(23.439);
  const ra = Math.atan2(Math.cos(e) * Math.sin(l), Math.cos(l)), dec = Math.asin(Math.sin(e) * Math.sin(l));
  const H = rad(280.46061837 + 360.98564736629 * n + lon) - ra, p = rad(lat);
  return { el: deg(Math.asin(Math.sin(p) * Math.sin(dec) + Math.cos(p) * Math.cos(dec) * Math.cos(H))),
    az: (deg(Math.atan2(-Math.sin(H), Math.tan(dec) * Math.cos(p) - Math.sin(p) * Math.cos(H))) + 360) % 360 };
}
// north is -z and east is +x
export const direction = (az, el) => [Math.sin(rad(az)) * Math.cos(rad(el)), Math.sin(rad(el)), -Math.cos(rad(az)) * Math.cos(rad(el))];
export const compass = a => ["north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west"][Math.round((((a % 360) + 360) % 360) / 45) % 8];
