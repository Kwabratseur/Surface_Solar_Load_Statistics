// The house in 3D: look around, draw openings on the walls and the roof, drag them, and see the sun move.
import * as T from "./vendor/three.js";
import { compass, direction, faces, fit, inside, round, sunAt } from "./geometry.js";

const V = a => new T.Vector3(...a), cm = r => Object.fromEntries(Object.entries(r).map(([k, v]) => [k, typeof v === "number" && "xywh".includes(k) ? Math.round(v * 100) / 100 : v])), std = (color, more = {}) => new T.MeshStandardMaterial({ color, roughness: 0.85, metalness: 0, ...more });
const YELLOW = 0xffc233, SIZE = { window: [1.2, 1.4], opening: [1, 2.1], panel: [1.75, 1.15] };

export class HouseView {
  // on: { change(house, final), select(index), draw(opening), face(name) }
  constructor(root, on) {
    Object.assign(this, { root, on, house: null, selected: -1, tool: null, edit: true, colours: null, texts: {}, place: { lat: 52, lon: 5 }, time: Date.now() });
    this.canvas = root.querySelector("canvas"); this.labels = root.querySelector("#labels");
    this.gl = new T.WebGLRenderer({ canvas: this.canvas, antialias: true, preserveDrawingBuffer: true });
    this.gl.shadowMap.enabled = true; this.gl.shadowMap.type = T.PCFShadowMap; this.gl.outputColorSpace = T.SRGBColorSpace;
    this.scene = new T.Scene(); this.camera = new T.PerspectiveCamera(38, 1, 0.1, 500); this.camera.position.set(13, 10, 19);
    this.look = new T.OrbitControls(this.camera, this.canvas); this.look.maxPolarAngle = Math.PI / 2 - 0.03; this.look.minDistance = 4; this.look.maxDistance = 90;
    this.look.addEventListener("change", () => this.ask());
    this.sun = new T.DirectionalLight(0xfff1d6, 3); this.sun.castShadow = true; this.sun.shadow.mapSize.set(2048, 2048); this.sun.shadow.normalBias = 0.04;
    this.air = new T.HemisphereLight(0xdcebf8, 0x8d917f, 1.5);
    this.body = new T.Group(); this.world = new T.Group(); this.path = new T.Group(); this.marks = new T.Group();
    this.scene.add(this.sun, this.sun.target, this.air, this.body, this.world, this.path);
    this.ray = new T.Raycaster();
    new ResizeObserver(() => this.resize()).observe(root);
    this.pointer();
  }
  resize() { const { clientWidth: w, clientHeight: h } = this.root; if (!w || !h) return; this.gl.setPixelRatio(Math.min(2, devicePixelRatio)); this.gl.setSize(w, h, false); this.camera.aspect = w / h; this.camera.fov = w / h < 1 ? 55 : 38; if (this.edit) this.camera.setViewOffset(w, h, 0, w < 600 ? 60 : 45, w, h); else this.camera.clearViewOffset(); this.camera.updateProjectionMatrix(); this.ask(); }
  ask() { if (!this.waiting) { this.waiting = true; requestAnimationFrame(() => { this.waiting = false; this.render(); }); } }

  set(house) { const first = !this.house; this.house = house; this.build(); if (first) this.home(); }
  home() {                                                // stand where the front and one side can be seen
    const h = this.house, r = Math.max(h.width, h.depth, h.height) * 3.5, d = direction(h.azimuth + 32, 20);
    this.look.target.set(0, h.height * 0.55, 0); this.camera.position.set(d[0] * r, d[1] * r + 1, d[2] * r); this.look.update(); this.ask();
  }
  matrix(f) { const u = V(f.u), v = V(f.v), n = u.clone().cross(v); return new T.Matrix4().makeBasis(u, v, n).setPosition(...f.o); }

  build() {
    const h = this.house; this.clear(this.body); this.clear(this.world); this.faces = faces(h);
    this.body.rotation.y = (180 - h.azimuth) * Math.PI / 180;
    const slope = Math.cos(h.pitch * Math.PI / 180), e = h.eaves;
    for (const [name, f] of Object.entries(this.faces)) {
      const tint = this.colours?.[name], m = this.matrix(f); let mesh;
      if (f.wall) mesh = new T.Mesh(new T.ShapeGeometry(new T.Shape(f.outline.map(p => new T.Vector2(...p)))), std(tint || 0xece7dc, { side: T.DoubleSide }));
      else {
        const flat = h.roof === "flat", side = flat ? e : Math.min(0.2, e), low = flat ? e : e / slope, high = h.roof === "gable" ? 0 : low;
        const g = new T.BoxGeometry(f.w + 2 * side, f.h + low + high, 0.12); g.translate(f.w / 2, (f.h + high - low) / 2, -0.055); mesh = new T.Mesh(g, std(tint || 0x5c6873));
      }
      mesh.applyMatrix4(m); mesh.castShadow = mesh.receiveShadow = true; mesh.userData = { face: name }; this.body.add(mesh);
    }
    h.openings.forEach((o, i) => this.body.add(this.opening(o, i)));
    this.body.add(this.marks); this.mark();
    this.ground(); this.sunPath(); this.setTime(this.time);
  }
  opening(o, i) {
    const g = new T.Group(), f = this.faces[o.face]; if (!f) return g;
    const tint = this.colours?.[o.name], box = (w, h, t, x, y, z, m) => { const b = new T.Mesh(new T.BoxGeometry(w, h, t), m); b.position.set(x, y, z); b.castShadow = b.receiveShadow = true; b.userData = { opening: i }; g.add(b); return b; };
    if (o.kind === "window") {
      const white = std(0xffffff), t = 0.07;
      box(o.w - t, o.h - t, 0.03, 0, 0, 0.02, tint ? std(tint) : std(0x2f5068, { roughness: 0.12, metalness: 0.35 }));
      for (const s of [-1, 1]) { box(t, o.h, 0.07, s * (o.w - t) / 2, 0, 0.035, white); box(o.w, t, 0.07, 0, s * (o.h - t) / 2, 0.035, white); }
      if (o.w > 1.5) box(0.05, o.h, 0.06, 0, 0, 0.03, white);
    } else if (o.kind === "opening") box(o.w, o.h, 0.03, 0, 0, 0.02, std(tint || 0x232a30));
    else {
      box(o.w, o.h, 0.05, 0, 0, 0.06, std(tint || 0x16243f, { roughness: 0.3, metalness: 0.3 }));
      const nx = Math.max(1, Math.round(o.w / 1.13)), ny = Math.max(1, Math.round(o.h / 1.72)), line = std(0x9fb2c4);
      for (let k = 1; k < nx; k++) box(0.025, o.h, 0.055, -o.w / 2 + o.w * k / nx, 0, 0.06, line);
      for (let k = 1; k < ny; k++) box(o.w, 0.025, 0.055, 0, -o.h / 2 + o.h * k / ny, 0.06, line);
    }
    if (o.overhang > 0) { const a = box(o.w + 0.2, 0.05, o.overhang, 0, o.h / 2 + 0.05, o.overhang / 2, std(0xd9dde0)); a.userData = { opening: i }; }
    const m = this.matrix(f), local = new T.Group(); local.add(g);
    local.position.set(o.x + o.w / 2, o.y + o.h / 2, 0);
    if (o.kind === "panel" && o.face === "roof" && this.house.roof === "flat" && o.tilt) {          // on a rack
      const tilt = o.tilt * Math.PI / 180; g.rotation.x = tilt; local.position.z = o.h / 2 * Math.sin(tilt) + 0.05; local.rotation.z = -((o.azimuth ?? this.house.azimuth) - this.house.azimuth) * Math.PI / 180;
    }
    const out = new T.Group(); out.applyMatrix4(m); out.add(local); return out;
  }
  ground() {
    const r = Math.max(this.house.width, this.house.depth) * 0.85 + 1.8; this.r = r;
    const disc = new T.Mesh(new T.CircleGeometry(r * 5, 72), std(0xa9b89a)); disc.rotation.x = -Math.PI / 2; disc.position.y = -0.02; disc.receiveShadow = true;
    const ring = new T.Mesh(new T.RingGeometry(r, r + 0.07, 96), new T.MeshBasicMaterial({ color: 0xffffff })); ring.rotation.x = -Math.PI / 2; ring.position.y = 0.01;
    this.world.add(disc, ring);
    for (const [t, a] of [["N", 0], ["E", 90], ["S", 180], ["W", 270]]) {
      const c = document.createElement("canvas"); c.width = c.height = 64; const g = c.getContext("2d"); g.font = "700 46px system-ui, sans-serif"; g.textAlign = "center"; g.textBaseline = "middle"; g.fillStyle = "#22313d"; g.fillText(t, 32, 34);
      const s = new T.Sprite(new T.SpriteMaterial({ map: new T.CanvasTexture(c) })), d = direction(a, 0); s.position.set(d[0] * (r + 0.9), 0.5, d[2] * (r + 0.9)); s.scale.setScalar(1.1); this.world.add(s);
    }
    if (this.edit) {                                      // the arrow in front of the house turns it
      const a = new T.Mesh(new T.ConeGeometry(0.38, 0.95, 24), std(YELLOW, { emissive: 0x6b4a00 })), d = direction(this.house.azimuth, 0);
      a.position.set(d[0] * r, 0.4, d[2] * r); a.rotation.set(Math.PI / 2, 0, -(180 - this.house.azimuth) * Math.PI / 180); a.userData = { turn: true }; this.world.add(a); this.arrow = a;
    }
  }
  sunPath() {
    this.clear(this.path); this.R = this.r * 1.5; const day = Math.floor((this.time / 36e5 + this.place.lon / 15) / 24), y = new Date(this.time).getUTCFullYear();
    const arc = (d, color, opacity) => {
      let run = []; const flush = () => { if (run.length > 1) this.path.add(new T.Line(new T.BufferGeometry().setFromPoints(run), new T.LineBasicMaterial({ color, transparent: true, opacity }))); run = []; };
      for (let m = 0; m <= 1440; m += 10) { const s = sunAt((d * 24 - this.place.lon / 15) * 36e5 + m * 6e4, this.place.lat, this.place.lon); if (s.el > 0) run.push(V(direction(s.az, s.el)).multiplyScalar(this.R)); else flush(); }
      flush();
    };
    arc(Date.UTC(y, 5, 21) / 864e5, 0xffffff, 0.75); arc(Date.UTC(y, 11, 21) / 864e5, 0xffffff, 0.75); arc(day, YELLOW, 1);
    this.ball = new T.Mesh(new T.SphereGeometry(0.55, 24, 16), new T.MeshBasicMaterial({ color: YELLOW })); this.path.add(this.ball); this.day = day;
  }
  setTime(ms) {
    this.time = ms; if (!this.house) return;
    if (Math.floor((ms / 36e5 + this.place.lon / 15) / 24) !== this.day) this.sunPath();
    const s = sunAt(ms, this.place.lat, this.place.lon), up = Math.max(0, Math.min(1, (s.el + 3) / 12)), d = V(direction(s.az, s.el)), far = this.r * 2.2;
    this.ball.position.copy(d).multiplyScalar(this.R); this.ball.visible = s.el > -1;
    this.sun.position.copy(d).multiplyScalar(this.r * 3); this.sun.intensity = s.el > 0 ? 1 + 2.4 * up : 0; this.sun.color.set(s.el < 12 ? 0xffd3a1 : 0xfff3df);
    Object.assign(this.sun.shadow.camera, { left: -far, right: far, top: far, bottom: -far, near: 0.1, far: this.r * 7 }); this.sun.shadow.camera.updateProjectionMatrix();
    if (this.colours) { this.sun.intensity = 0.8; this.air.intensity = 3.2; } else this.air.intensity = 0.45 + 1.2 * up;
    this.scene.background = new T.Color(0x1d2b3a).lerp(new T.Color(0xbfdcf0), this.colours ? 1 : up); this.ask();
  }
  clear(g) { g.traverse(o => { if (o !== this.marks) { o.geometry?.dispose(); o.material?.map?.dispose(); o.material?.dispose?.(); } }); g.clear(); }

  select(i) { this.selected = i; this.mark(); this.ask(); }
  mark() {
    this.clear(this.marks); const o = this.house.openings[this.selected]; if (!o || !this.edit || !this.faces[o.face]) return;
    const g = new T.Group(); g.applyMatrix4(this.matrix(this.faces[o.face])); this.marks.add(g);
    for (const [cx, cy] of [[0, 0], [1, 0], [0, 1], [1, 1]]) {
      const b = new T.Mesh(new T.SphereGeometry(0.11, 16, 12), new T.MeshBasicMaterial({ color: YELLOW, depthTest: false })); b.renderOrder = 9; b.position.set(o.x + cx * o.w, o.y + cy * o.h, 0.12); b.userData = { handle: [cx, cy] }; g.add(b);
    }
    const p = [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]].map(([a, b]) => new T.Vector3(o.x + a * o.w, o.y + b * o.h, 0.1));
    const l = new T.Line(new T.BufferGeometry().setFromPoints(p), new T.LineBasicMaterial({ color: YELLOW, depthTest: false })); l.renderOrder = 8; g.add(l);
  }

  hit(e, list) { const b = this.canvas.getBoundingClientRect(); this.ray.setFromCamera(new T.Vector2((e.clientX - b.x) / b.width * 2 - 1, 1 - (e.clientY - b.y) / b.height * 2), this.camera); return this.ray.intersectObjects(list, true); }
  on_face(e, f) {                                         // where the pointer is on a face, in its metres
    const b = this.canvas.getBoundingClientRect(); this.ray.setFromCamera(new T.Vector2((e.clientX - b.x) / b.width * 2 - 1, 1 - (e.clientY - b.y) / b.height * 2), this.camera);
    this.body.updateMatrixWorld(); const m = this.body.matrixWorld.clone().multiply(this.matrix(f)), n = V([0, 0, 1]).transformDirection(m), p = this.ray.ray.intersectPlane(new T.Plane().setFromNormalAndCoplanarPoint(n, V([0, 0, 0]).applyMatrix4(m)), new T.Vector3());
    return p && p.applyMatrix4(m.invert());
  }
  pointer() {
    let act = null;
    const c = this.canvas;
    c.addEventListener("pointerdown", e => {
      if (e.button || !this.house) return;
      if (!this.edit) { act = { kind: "look", at: [e.clientX, e.clientY] }; return; }
      if (this.hit(e, [this.arrow]).length) act = { kind: "turn" };
      else {
        const handle = this.hit(e, [this.marks]).find(h => h.object.userData.handle), first = this.hit(e, [this.body]).find(h => h.object.userData.face || h.object.userData.opening !== undefined);
        if (this.tool && first) {
          const name = first.object.userData.face ?? this.house.openings[first.object.userData.opening].face, p = this.on_face(e, this.faces[name]); act = { kind: "new", face: name, x: round(p.x), y: round(p.y), at: [e.clientX, e.clientY] };
        } else if (handle) act = { kind: "size", i: this.selected, corner: handle.object.userData.handle, was: { ...this.house.openings[this.selected] } };
        else if (first && first.object.userData.opening !== undefined) {
          const i = first.object.userData.opening, o = this.house.openings[i], p = this.on_face(e, this.faces[o.face]); this.on.select(i); act = { kind: "move", i, dx: p.x - o.x, dy: p.y - o.y };
        } else { act = { kind: "look", at: [e.clientX, e.clientY] }; return; }
      }
      this.look.enabled = false; c.setPointerCapture(e.pointerId); e.preventDefault();
    });
    c.addEventListener("pointermove", e => {
      if (!act) { if (this.edit && this.house && e.pointerType === "mouse") { const o = this.hit(e, [this.marks, this.arrow, this.body])[0]?.object.userData; c.style.cursor = this.tool ? "crosshair" : o?.turn || o?.handle || o?.opening !== undefined ? "move" : "grab"; } return; }
      if (act.kind === "look") return;
      if (act.kind === "turn") {
        const b = c.getBoundingClientRect(); this.ray.setFromCamera(new T.Vector2((e.clientX - b.x) / b.width * 2 - 1, 1 - (e.clientY - b.y) / b.height * 2), this.camera);
        const p = this.ray.ray.intersectPlane(new T.Plane(V([0, 1, 0]), 0), new T.Vector3()); if (p) { this.house.azimuth = (Math.round(Math.atan2(p.x, -p.z) * 180 / Math.PI) + 360) % 360; act.moved = true; this.on.change(false); } return;
      }
      const o = this.house.openings[act.i], f = this.faces[act.face ?? o.face], p = this.on_face(e, f); if (!p) return;
      if (act.kind === "new") {
        if (Math.hypot(e.clientX - act.at[0], e.clientY - act.at[1]) < 6) return;
        const x = round(p.x), y = round(p.y), r = fit(f, { x: Math.min(x, act.x), y: Math.min(y, act.y), w: Math.abs(x - act.x), h: Math.abs(y - act.y) });
        if (act.i === undefined) act.i = this.on.draw({ face: act.face, kind: this.tool, ...r }); else Object.assign(this.house.openings[act.i], r);
      } else if (act.kind === "move") {
        const r = { ...o, x: Math.min(Math.max(0, round(p.x - act.dx)), f.w - o.w), y: Math.min(Math.max(0, round(p.y - act.dy)), f.h - o.h) };
        if (inside(f, r)) Object.assign(o, r); else if (inside(f, { ...r, y: o.y })) o.x = r.x; else if (inside(f, { ...r, x: o.x })) o.y = r.y;
      } else {
        const [cx, cy] = act.corner, w = act.was, x1 = cx ? w.x : Math.min(round(p.x), w.x + w.w - 0.2), x2 = cx ? Math.max(round(p.x), w.x + 0.2) : w.x + w.w, y1 = cy ? w.y : Math.min(round(p.y), w.y + w.h - 0.2), y2 = cy ? Math.max(round(p.y), w.y + 0.2) : w.y + w.h;
        const r = { ...o, x: Math.max(0, x1), y: Math.max(0, y1), w: Math.min(f.w, x2) - Math.max(0, x1), h: Math.min(f.h, y2) - Math.max(0, y1) }; if (inside(f, r)) Object.assign(o, cm(r));
      }
      act.moved = true; this.dragging = act.kind !== "turn"; this.on.change(false);
    });
    const end = e => {
      const a = act; act = null; this.dragging = false; this.look.enabled = true; if (!a) return;
      if (a.kind === "look") {
        if (e.type === "pointerup" && Math.hypot(e.clientX - a.at[0], e.clientY - a.at[1]) < 5) { const u = this.hit(e, [this.body]).find(h => h.object.userData.face || h.object.userData.opening !== undefined)?.object.userData; if (this.edit) this.on.select(-1); else if (u) this.on.face(u.face ?? this.house.openings[u.opening].name); }
        return;
      }
      if (a.kind === "new" && a.i === undefined) {        // a click without dragging: the usual size, around the pointer
        const [w, h] = SIZE[this.tool], f = this.faces[a.face]; this.on.draw({ face: a.face, kind: this.tool, ...fit(f, { x: round(a.x - w / 2), y: round(a.y - h / 2), w, h }) }); a.moved = true;
      }
      if (a.moved) this.on.change(true);
    };
    c.addEventListener("pointerup", end); c.addEventListener("pointercancel", end);
  }

  render() {
    if (!this.house || !this.root.clientWidth) return;
    this.gl.render(this.scene, this.camera);
    // the texts: what every opening gets now, and the sizes of the chosen one
    const out = [], { clientWidth: w, clientHeight: h } = this.root; this.body.updateMatrixWorld();
    const put = (f, x, y, text, kind = "") => {
      const m = this.body.matrixWorld.clone().multiply(this.matrix(f)), p = V([x, y, 0.1]).applyMatrix4(m), n = V([0, 0, 1]).transformDirection(m);
      if (n.dot(this.camera.position.clone().sub(p)) <= 0) return; p.project(this.camera); if (p.z > 1) return;
      out.push(`<span class="${kind}" style="transform:translate(${((p.x + 1) / 2 * w).toFixed(1)}px,${((1 - p.y) / 2 * h).toFixed(1)}px) translate(-50%,-50%)"></span>`); out.texts = [...out.texts || [], text];
    };
    this.house.openings.forEach((o, i) => {
      const f = this.faces[o.face]; if (!f) return;
      if (i === this.selected && this.edit) { put(f, o.x + o.w / 2, o.y + o.h + 0.28, `${o.w.toFixed(2)} m`, "size"); put(f, o.x + o.w + 0.45, o.y + o.h / 2, `${o.h.toFixed(2)} m`, "size"); if (this.dragging && o.y > 0.35) put(f, o.x + o.w / 2, o.y / 2, `↕ ${o.y.toFixed(2)} m`, "size"); if (this.dragging && o.x > 0.6) put(f, o.x / 2, o.y + o.h / 2, `↔ ${o.x.toFixed(2)} m`, "size"); }
      if (this.texts[o.name]) put(f, o.x + o.w / 2, o.y + o.h / 2, this.texts[o.name]);
    });
    this.labels.innerHTML = out.join(""); [...this.labels.children].forEach((s, i) => { s.textContent = out.texts[i]; });
  }
}
export { compass };
