// A world map that works without the internet: coastlines and borders of Natural Earth, drawn on a canvas.
let lines = null;
async function load() {
  const t = await (await fetch("vendor/world.json")).json(), { scale: [sx, sy], translate: [tx, ty] } = t.transform;
  const arcs = t.arcs.map(a => { let x = 0, y = 0; return a.map(([dx, dy]) => [(x += dx) * sx + tx, (y += dy) * sy + ty]); });
  const join = ids => ids.flatMap((i, k) => { const a = i < 0 ? [...arcs[~i]].reverse() : arcs[i]; return k ? a.slice(1) : a; });
  // a country that crosses the 180th meridian goes on past it, and Antarctica is closed along the pole
  const ring = ids => {
    let turn = 0, last = null; const out = join(ids).map(([x, y]) => { if (last !== null && Math.abs(x - last) > 180) turn += x < last ? 360 : -360; last = x; return [x + turn, y]; });
    if (Math.abs(turn) > 1) out.push([out.at(-1)[0], -90], [out[0][0], -90]); return out;
  };
  lines = { countries: t.objects.countries.geometries.flatMap(g => (g.type === "Polygon" ? [g.arcs] : g.arcs || []).map(p => p.map(ring))) };
}

export class WorldMap {
  constructor(canvas, choose) {
    Object.assign(this, { canvas, choose, lat: 30, lon: 10, zoom: 1, place: null, stations: [] });
    this.g = canvas.getContext("2d");
    load().then(() => this.draw());
    new ResizeObserver(() => this.draw()).observe(canvas);
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => this.draw());
    const pointers = new Map(); let moved = 0, pinch = 0;
    canvas.addEventListener("pointerdown", e => { pointers.set(e.pointerId, [e.offsetX, e.offsetY]); canvas.setPointerCapture(e.pointerId); moved = 0; });
    canvas.addEventListener("pointermove", e => {
      const was = pointers.get(e.pointerId); if (!was) return;
      const now = [e.offsetX, e.offsetY], other = [...pointers].find(([id]) => id !== e.pointerId)?.[1];
      moved += Math.hypot(now[0] - was[0], now[1] - was[1]); pointers.set(e.pointerId, now);
      if (other) { const far = Math.hypot(now[0] - other[0], now[1] - other[1]); if (pinch) this.zoomAt(now, far / pinch); pinch = far; return; }
      if (moved > 4) { this.lon -= (now[0] - was[0]) / this.k * this.squeeze; this.lat += (now[1] - was[1]) / this.k; this.draw(); }
    });
    const up = e => { if (pointers.delete(e.pointerId) && e.type === "pointerup" && moved <= 4 && !pinch) { const [lat, lon] = this.at(e.offsetX, e.offsetY); choose(lat, lon); } if (!pointers.size) pinch = 0; };
    canvas.addEventListener("pointerup", up); canvas.addEventListener("pointercancel", up);
    canvas.addEventListener("wheel", e => { e.preventDefault(); this.zoomAt([e.offsetX, e.offsetY], Math.exp(-e.deltaY * 0.0016)); }, { passive: false });
    canvas.addEventListener("keydown", e => {
      const step = 40 / this.k, go = { ArrowLeft: [0, -step], ArrowRight: [0, step], ArrowUp: [step, 0], ArrowDown: [-step, 0] }[e.key];
      if (go) { this.lat += go[0]; this.lon += go[1]; } else if (e.key === "+" || e.key === "=") this.zoom *= 1.4; else if (e.key === "-") this.zoom /= 1.4;
      else if (e.key === "Enter") choose(this.lat, this.lon); else return;
      e.preventDefault(); this.draw();
    });
  }
  // the scale follows the middle of the picture, so that a country has its own shape when it fills the screen
  measure() {
    const b = this.canvas.getBoundingClientRect(); this.W = b.width; this.H = b.height; if (!this.W || !this.H) return;
    const least = Math.max(1, this.H / 180 / (this.W / 360 || 1));
    this.zoom = Math.min(400, Math.max(least, this.zoom)); this.k = this.W / 360 * this.zoom;
    const t = Math.min(1, Math.max(0, (this.zoom - 2) / 6)); this.squeeze = 1 / (1 - t + t * Math.cos(Math.min(80, Math.abs(this.lat)) * Math.PI / 180));
    this.lon = ((this.lon + 540) % 360) - 180; const half = this.H / 2 / this.k; this.lat = Math.min(Math.max(this.lat, -90 + half), 90 - half);
  }
  xy(lat, lon) { return [this.W / 2 + (lon - this.lon) * this.k / this.squeeze, this.H / 2 - (lat - this.lat) * this.k]; }
  at(x, y) { return [Math.max(-90, Math.min(90, this.lat - (y - this.H / 2) / this.k)), ((this.lon + (x - this.W / 2) / this.k * this.squeeze + 540) % 360) - 180]; }
  zoomAt([x, y], by) { const [a, b] = this.at(x, y); this.zoom *= by; this.measure(); const [c, d] = this.at(x, y); this.lat += a - c; this.lon += b - d; this.draw(); }
  show(place) { this.place = place; if (place && (Math.abs(place.lat - this.lat) > 25 / this.zoom || Math.abs(place.lon - this.lon) > 40 / this.zoom || this.zoom < 5)) { this.lat = place.lat; this.lon = place.lon; this.zoom = Math.max(this.zoom, 12); } this.draw(); }
  draw() {
    this.measure(); const { canvas, g, W, H } = this; if (!W || !H) return;
    const dpr = devicePixelRatio || 1, css = getComputedStyle(document.documentElement), c = n => css.getPropertyValue(n).trim();
    canvas.width = W * dpr; canvas.height = H * dpr; g.setTransform(dpr, 0, 0, dpr, 0, 0);
    const dark = matchMedia("(prefers-color-scheme: dark)").matches;
    g.fillStyle = dark ? "#12202c" : "#cfe0ec"; g.fillRect(0, 0, W, H);
    if (lines) {
      g.fillStyle = dark ? "#2a3b48" : "#fbfcfa"; g.strokeStyle = dark ? "#46596a" : "#a9bac6"; g.lineWidth = 0.8; g.lineJoin = "round";
      for (const turn of [-360, 0, 360]) for (const p of lines.countries) {
        g.beginPath(); let seen = false;
        for (const r of p) r.forEach(([lon, lat], i) => { const [x, y] = this.xy(lat, lon + turn); if (x > -50 && x < W + 50 && y > -50 && y < H + 50) seen = true; i ? g.lineTo(x, y) : g.moveTo(x, y); });
        if (seen || this.zoom > 20) { g.fill("evenodd"); g.stroke(); }
      }
    }
    g.font = "12px system-ui, sans-serif"; g.textBaseline = "middle";
    if (this.zoom > 9) for (const s of this.stations) {
      const [x, y] = this.xy(s.lat, s.lon); if (x < 0 || y < 0 || x > W || y > H) continue;
      g.fillStyle = c("--act"); g.beginPath(); g.arc(x, y, 3.5, 0, 7); g.fill();
      if (this.zoom > 45) { g.fillStyle = c("--muted"); g.fillText(s.name, x + 8, y); }
    }
    if (this.place) {
      const [x, y] = this.xy(this.place.lat, this.place.lon);
      g.beginPath(); g.arc(x, y, 9, 0, 7); g.fillStyle = "#ffc233"; g.fill(); g.lineWidth = 2.5; g.strokeStyle = "#14202b"; g.stroke();
    }
  }
}
