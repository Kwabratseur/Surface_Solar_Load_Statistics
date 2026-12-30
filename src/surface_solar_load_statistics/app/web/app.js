import { MONTHS, HEAT, amount, cloudMap, day, esc, gradient, grouped, key, num, ramp, spread, stacked, tips, width } from "./charts.js";
import { compass, faces, fit } from "./geometry.js";
import { HouseView } from "./house3d.js";
import { WorldMap } from "./map.js";

const $ = (q, el = document) => el.querySelector(q), $$ = (q, el = document) => [...el.querySelectorAll(q)];
const copy = v => JSON.parse(JSON.stringify(v));
const KIND = { window: "Window", opening: "Opening", panel: "Solar panels", wall: "Wall or roof" };
const FACTOR = { window: "Heat through the glass (g-value)", opening: "Share that enters", panel: "Efficiency of the panels" };
const FACE = { front: "front", back: "back", left: "left side", right: "right side", roof: "roof", roof_front: "roof, front", roof_back: "roof, back" };
const GROUND = [["0.2", "Grass or soil (20%)"], ["0.3", "Concrete, light tiles (30%)"], ["0.12", "Asphalt (12%)"], ["0.07", "Water (7%)"], ["snow", "Grass, with snow December to February"]];
const PARTS = [["beam", "Direct sun"], ["sky", "Sky"], ["circumsolar", "Glow around the sun"], ["ground", "Reflected by the ground"]];
const EXAMPLE = { width: 8, depth: 9, height: 5.4, roof: "gable", pitch: 42, eaves: 0.4, azimuth: 180, skyline: 0, openings: [
  { name: "Living room", face: "front", x: 0.9, y: 0.3, w: 3, h: 2.1, kind: "window" }, { name: "Kitchen", face: "front", x: 5.6, y: 1, w: 1.5, h: 1.3, kind: "window" },
  { name: "Bedroom", face: "front", x: 1.2, y: 3.4, w: 2, h: 1.3, kind: "window" }, { name: "Study", face: "right", x: 3.4, y: 3.2, w: 1.6, h: 1.4, kind: "window" },
  { name: "Garden door", face: "back", x: 2.5, y: 0.1, w: 3, h: 2.2, kind: "window" }, { name: "Panels", face: "roof_front", x: 1, y: 1.2, w: 5.65, h: 3.45, kind: "panel" }] };

const S = { step: 0, place: null, weather: null, house: copy(EXAMPLE), result: null, stale: false, on: null, month: 5, selected: -1, tool: null, busy: null, error: {}, sources: [], source: null, places: [], found: null, snippet: null,
  run: { mode: "generated", years: 20, step: 3600, ground: "0.2", shell: false }, sky: { day: "06-21", hour: 13, clear: 1 }, back: [], forth: [] };
const STEPS = [
  ["Place", () => S.place ? `${S.place.name || "Chosen on the map"} (${S.place.lat.toFixed(2)}, ${S.place.lon.toFixed(2)})` : "Where is the building?", () => true],
  ["Weather", () => S.weather ? `${S.weather.source}, ${S.weather.years?.join(" to ")}` : "Learn the clouds from years of measurements", () => !!S.place],
  ["House", () => { const n = S.house.openings.length; return `${n} ${n === 1 ? "surface" : "surfaces"}, front faces ${compass(S.house.azimuth)}`; }, () => !!S.weather],
  ["Loads", () => S.result ? `${S.result.years[1] - S.result.years[0] + 1} years calculated${S.stale ? ", the house has changed since" : ""}` : "Calculate what every surface gets", () => !!S.weather && S.house.openings.length > 0],
  ["Use it", () => "Files, or live in your own software", () => !!S.result]];

async function api(path, body) {
  let r; const raw = body instanceof Blob;
  try { r = await fetch("/api/" + path, body === undefined ? {} : { method: "POST", body: raw ? body : JSON.stringify(body), headers: raw ? {} : { "Content-Type": "application/json" } }); }
  catch { throw new Error("The app has stopped answering. Start it again."); }
  const d = await r.json(); if (!r.ok) throw new Error(d.error || r.statusText); return d;
}
async function job(step, path, body) {
  S.error[step] = null; S.busy = { step, done: 0, text: "Starting" }; guide();
  try {
    const { job: id } = await api(path, body);
    for (;;) {
      const j = await api("job?id=" + id);
      if (j.state === "done") return j.result;
      if (j.state === "failed") throw new Error(j.error);
      S.busy = { step, done: j.done, text: j.text }; const b = $(".busy"); if (b) { $("progress", b).value = j.done; $("span", b).textContent = j.text; }
      await new Promise(r => setTimeout(r, 250));
    }
  } catch (e) { S.error[step] = e.message; return null; } finally { S.busy = null; }
}
let saving;
function save() { clearTimeout(saving); saving = setTimeout(() => api("project", { place: S.place, weather: S.weather?.id, house: S.house, run: S.run, sky: S.sky }).catch(() => {}), 500); }

// --- the guide ---------------------------------------------------------------------------------------------------

const options = (list, now) => list.map(([v, t]) => `<option value="${esc(v)}"${String(v) === String(now) ? " selected" : ""}>${esc(t)}</option>`).join("");
const number = (label, id, v, more = "") => `<label>${label}<input type="number" id="${id}" value="${v}" ${more}></label>`;
const next = (text, id = "next") => `<button class="btn" id="${id}">${text}</button>`;
const status = i => (S.busy?.step === i ? `<div class="busy"><progress max="1" value="${S.busy.done}"></progress><span class="muted">${esc(S.busy.text)}</span></div>` : "") + (S.error[i] ? `<p class="error" role="alert">${esc(S.error[i])}</p>` : "");
const BODY = [placeBody, weatherBody, houseBody, loadsBody, useBody];

function guide() {
  $("#steps").innerHTML = STEPS.map(([name, now, open], i) => `<li class="${i === S.step ? "now" : STEPS[i + 1] ? (i < S.step || STEPS[i + 1][2]() ? "done" : "") : ""}"><button class="head" data-step="${i}" ${open() ? "" : "disabled"} aria-expanded="${i === S.step}"><i>${i + 1}</i><b>${name}</b><span>${esc(now())}</span></button>${i === S.step ? `<div class="body">${BODY[i]()}</div>` : ""}</li>`).join("");
  $$("[data-step]").forEach(b => { b.onclick = () => go(+b.dataset.step); });
  const n = $("#next"); if (n) n.onclick = () => go(S.step + 1);
  WIRE[S.step]?.();
}
function heads() { $$(".head span").forEach((s, i) => { s.textContent = STEPS[i][1](); }); }
function go(i) { S.step = i; if (i !== 2) setTool(null); guide(); stage(); $("#guide .now .head")?.scrollIntoView({ block: "nearest" }); if (i === 1 && S.place) sources(); if (i === 4) snippet(); }

function placeBody() {
  const p = S.place;
  return `<form id="find" class="row"><label>Town<input id="name" autocomplete="off" placeholder="For example Enschede"></label><button class="btn quiet" style="flex:none">Search</button></form>
    ${S.found ? `<div class="list">${S.found.map((f, i) => `<div class="item"><button data-found="${i}">${esc(f.name)}<span>${f.lat.toFixed(2)}, ${f.lon.toFixed(2)}</span></button></div>`).join("") || `<p class="item" style="padding:9px 12px">Nothing found. Click the map, or fill in the coordinates.</p>`}</div>` : ""}
    <div class="row">${number("Latitude (north +)", "lat", p ? +p.lat.toFixed(4) : "", 'step="any" min="-90" max="90"')}${number("Longitude (east +)", "lon", p ? +p.lon.toFixed(4) : "", 'step="any" min="-180" max="180"')}</div>
    ${status(0)}${p ? next("Choose weather") : ""}
    ${S.places.length ? `<h3>Ready to use, without a download</h3><div class="list">${S.places.map((k, i) => `<div class="item ${S.weather?.id === k.id ? "on" : ""}"><button data-known="${i}">${esc(k.name)}<span>${esc(k.source)}, ${k.years?.join(" to ")}</span></button>${k.own ? `<button class="x" data-forget="${i}" title="Remove from this computer" aria-label="Remove ${esc(k.name)}">×</button>` : ""}</div>`).join("")}</div>` : ""}`;
}
function setPlace(lat, lon, name = "") { S.place = { lat, lon, name }; S.weather = null; S.result = null; S.source = null; S.found = null; S.error = {}; map.show(S.place); guide(); save(); }

function weatherBody() {
  const last = new Date().getFullYear() - 1, s = S.sources.find(x => x.id === S.source), years = []; if (s) for (let y = s.last; y >= s.first; y--) years.push([y, y]);
  const from = s ? Math.max(s.first, Math.min(S.from ?? s.last - 19, s.last)) : last, to = s ? Math.min(S.to ?? s.last, s.last) : last;
  return `<p class="muted">The app needs years of hourly sun. Twenty years give steady statistics; ten will do.</p>
    <div class="list">${S.sources.map((x, i) => `<div class="item ${x.id === S.source ? "on" : ""}"><label><input type="radio" name="source" value="${x.id}" ${x.id === S.source ? "checked" : ""}><div><b>${esc(x.name)}</b>${i === 0 ? " · best here" : ""}<span>${esc(x.note ? x.note + ". " : "")}${esc(x.what)}</span></div></label></div>`).join("")}</div>
    ${s ? `<div class="row"><label>From<select id="from">${options(years, from)}</select></label><label>Up to and including<select id="to">${options(years, to)}</select></label></div>
    <button class="btn ${S.weather ? "quiet" : ""}" id="fetch" ${S.busy ? "disabled" : ""}>Download and learn</button>` : ""}
    ${status(1)}${S.weather ? next("Draw the house") : ""}
    <h3>Or use your own file</h3><label>KNMI, EPW, PVGIS or a table (CSV) with the columns time (UTC) and ghi (W/m²)<input type="file" id="file" accept=".csv,.txt,.epw,.json" style="padding:5px 8px"></label>`;
}
async function sources() {
  try { S.sources = (await api(`sources?lat=${S.place.lat}&lon=${S.place.lon}`)).sources; S.source = S.sources.some(s => s.id === S.source) ? S.source : S.sources[0].id; } catch (e) { S.error[1] = e.message; }
  if (S.step === 1) guide();
}
async function learned(result) { if (result) { S.weather = result; S.result = null; S.places = (await api("start")).places; save(); } if (S.step === 1 || S.step === 0) { guide(); stage(); } }

function houseBody() {
  const h = S.house, o = h.openings[S.selected], rack = o && o.kind === "panel" && o.face === "roof" && h.roof === "flat";
  const list = `<div class="list">${h.openings.map((q, i) => `<div class="item ${i === S.selected ? "on" : ""}"><button data-pick="${i}">${esc(q.name)}<span>${KIND[q.kind]}, ${FACE[q.face]}, ${(q.w * q.h).toFixed(1)} m²</span></button><button class="x" data-gone="${i}" title="Remove" aria-label="Remove ${esc(q.name)}">×</button></div>`).join("")}</div>`;
  return `<p class="muted">Pick a tool in the picture and draw on a wall or roof. Drag to move, pull the yellow corners to resize.</p>
    ${h.openings.length ? list : ""}
    ${o ? `<h3>${esc(o.name)}</h3><div class="row"><label>Name<input id="o-name" value="${esc(o.name)}" maxlength="60"></label><label>What it is<select id="o-kind">${options(["window", "opening", "panel"].map(k => [k, KIND[k]]), o.kind)}</select></label></div>
      <div class="row">${[["w", "Width (m)"], ["h", "Height (m)"]].map(([k, t]) => number(t, "o-" + k, +o[k].toFixed(2), 'step="0.05" min="0.2"')).join("")}</div>
      <div class="row">${[["x", "From the left (m)"], ["y", "From below (m)"]].map(([k, t]) => number(t, "o-" + k, +o[k].toFixed(2), 'step="0.05" min="0"')).join("")}</div>
      <div class="row">${number(FACTOR[o.kind], "o-factor", o.factor ?? S.kinds[o.kind], 'step="0.01" min="0" max="1"')}</div>
      ${o.kind !== "panel" && !o.face.startsWith("roof") ? `<div class="row">${number("Awning or canopy above it, depth (m)", "o-overhang", o.overhang || 0, 'step="0.1" min="0" max="5"')}</div>` : ""}
      ${rack ? `<div class="row">${number("Slope of the rack (°)", "o-tilt", o.tilt ?? 0, 'step="1" min="0" max="80"')}${number("Faces (° compass)", "o-azimuth", o.azimuth ?? h.azimuth, 'step="1" min="0" max="360"')}</div>` : ""}` : ""}
    <h3>The building</h3>
    <div class="row">${number("Width (m)", "h-width", h.width, 'step="0.1" min="2" max="60"')}${number("Depth (m)", "h-depth", h.depth, 'step="0.1" min="2" max="60"')}${number("Wall (m)", "h-height", h.height, 'step="0.1" min="2" max="40"')}</div>
    <div class="row"><label>Roof<select id="h-roof">${options([["gable", "Gable"], ["shed", "Single slope"], ["flat", "Flat"]], h.roof)}</select></label>${h.roof === "flat" ? "" : number("Slope (°)", "h-pitch", h.pitch, 'step="1" min="5" max="70"')}${number("Eaves (m)", "h-eaves", h.eaves, 'step="0.1" min="0" max="3"')}</div>
    <label>Front faces ${h.azimuth}° (${compass(h.azimuth)})<input type="range" id="h-azimuth" min="0" max="359" value="${h.azimuth}"></label>
    <label>Trees and buildings hide the sun below ${h.skyline}°<input type="range" id="h-skyline" min="0" max="45" value="${h.skyline}"></label>
    ${status(2)}${h.openings.length ? next("Calculate the loads") : ""}`;
}

function loadsBody() {
  const r = S.run, own = S.weather?.measured, most = own ? S.weather.years[1] - S.weather.years[0] + 1 : 100, choice = [1, 5, 10, 20, 30, 50, 100].filter(n => r.mode === "generated" || n < most).concat(r.mode === "measured" ? [most] : []);
  return `<label class="check"><input type="radio" name="mode" value="generated" ${r.mode === "generated" ? "checked" : ""}><span>Generated years<br><span class="muted">New weather with the learned cloud pattern: good and bad years, as many as you like.</span></span></label>
    <label class="check"><input type="radio" name="mode" value="measured" ${r.mode === "measured" ? "checked" : ""} ${own ? "" : "disabled"}><span>Measured years<br><span class="muted">${own ? "The weather as it really was." : "Not on this computer. Download them in the step Weather."}</span></span></label>
    <div class="row"><label>Years<select id="r-years">${options(choice.map(n => [n, n]), choice.includes(r.years) ? r.years : choice.at(-1))}</select></label><label>Step<select id="r-step">${options([[3600, "1 hour"], [1800, "30 min"], [900, "15 min"], [600, "10 min"]], r.step)}</select></label></div>
    <label>Ground around the house<select id="r-ground">${options(GROUND, r.ground)}</select></label>
    <label class="check"><input type="checkbox" id="r-shell" ${r.shell ? "checked" : ""}><span>Also the walls and roofs themselves</span></label>
    <button class="btn" id="run" ${S.busy ? "disabled" : ""}>Calculate</button>${status(3)}${S.result ? `<button class="btn quiet" id="next">Use the results</button>` : ""}`;
}
const albedo = () => S.run.ground === "snow" ? [0.5, 0.5, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.5] : +S.run.ground;

function useBody() {
  const r = S.result, file = (what, parts) => `/api/download?run=${r.run}&what=${what}&parts=${parts}&name=${encodeURIComponent("solar loads " + r.name)}`, mb = parts => { const v = r.rows * (28 + 6 * 5 + r.surfaces.length * (parts ? 7 : 2) * 5) / 1e6; return v < 1 ? "under 1 MB" : `about ${num(v)} MB`; };
  const item = (href, t, s) => `<div class="item"><a href="${esc(href)}" download style="flex:1;padding:9px 12px;text-decoration:none">${t}<span class="muted" style="display:block;font-size:13px">${s}</span></a></div>`;
  return `<h3>The calculated years</h3><div class="list">${item(file("csv", 1), "Table with all parts (CSV)", `Direct, sky, glow and ground for every surface, ${mb(true)}`)}${item(file("csv", 0), "Table with the loads (CSV)", `Total and load for every surface, ${mb(false)}`)}${item(file("npz", 1), "For Python (NPZ)", "The same columns as numpy arrays")}</div>
    <h3>The cloud pattern of ${esc(S.weather.name)}</h3><div class="list">${item(`/api/download?what=model&place=${encodeURIComponent(S.weather.id)}`, "Cloud model (JSON)", "Small enough to put in your own software")}</div>${status(4)}`;
}

const WIRE = [
  () => {
    $("#find").onsubmit = async e => { e.preventDefault(); const n = $("#name").value.trim(); if (!n) return; S.error[0] = null; try { S.found = (await api("find?name=" + encodeURIComponent(n))).places; } catch (x) { S.error[0] = x.message; } guide(); $("#name").value = n; };
    $$("[data-found]").forEach(b => { b.onclick = () => { const f = S.found[b.dataset.found]; setPlace(f.lat, f.lon, f.name.split(",")[0]); }; });
    for (const id of ["#lat", "#lon"]) $(id).onchange = () => { const a = $("#lat"), b = $("#lon"); if (a.value !== "" && b.value !== "" && a.checkValidity() && b.checkValidity()) setPlace(+a.value, +b.value); };
    $$("[data-known]").forEach(b => { b.onclick = async () => { const k = S.places[b.dataset.known]; try { const w = await api("place?id=" + encodeURIComponent(k.id)); S.place = { lat: k.lat, lon: k.lon, name: k.name }; S.weather = w; S.result = null; S.error = {}; map.show(S.place); save(); go(1); } catch (e) { S.error[0] = e.message; guide(); } }; });
    $$("[data-forget]").forEach(b => { b.onclick = async () => { const k = S.places[b.dataset.forget]; if (!confirm(`Remove the weather of ${k.name} from this computer?`)) return; S.places = (await api("forget", { id: k.id })).places; if (S.weather?.id === k.id) S.weather = S.result = null; guide(); }; });
  },
  () => {
    $$("[name=source]").forEach(r => { r.onchange = () => { S.source = r.value; S.from = S.to = undefined; guide(); }; });
    const f = $("#from"), t = $("#to"); if (f) f.onchange = t.onchange = () => { S.from = +f.value; S.to = +t.value; if (S.from > S.to) { S.to = S.from; guide(); } };
    if ($("#fetch")) $("#fetch").onclick = async () => learned(await job(1, "fetch", { source: S.source, lat: S.place.lat, lon: S.place.lon, first: +f.value, last: +t.value, name: S.place.name }));
    $("#file").onchange = async e => { const x = e.target.files[0]; if (x) learned(await job(1, `file?${new URLSearchParams({ lat: S.place.lat, lon: S.place.lon, name: x.name, place: S.place.name || x.name })}`, x)); };
  },
  () => {
    $$("[data-pick]").forEach(b => { b.onclick = () => pick(+b.dataset.pick === S.selected ? -1 : +b.dataset.pick); });
    $$("[data-gone]").forEach(b => { b.onclick = () => remove(+b.dataset.gone); });
    const o = S.house.openings[S.selected];
    if (o) {
      $("#o-name").onchange = e => { const n = e.target.value.trim(); if (n) o.name = unique(n, o); changed(true); };
      $("#o-kind").onchange = e => { o.kind = e.target.value; delete o.factor; changed(true); };
      for (const k of ["w", "h", "x", "y"]) $("#o-" + k).onchange = e => { if (e.target.value !== "") Object.assign(o, fit(faces(S.house)[o.face], { ...o, [k]: +e.target.value })); changed(true); };
      for (const k of ["factor", "overhang", "tilt", "azimuth"]) if ($("#o-" + k)) $("#o-" + k).onchange = e => { if (e.target.value !== "" && e.target.checkValidity()) o[k] = +e.target.value; changed(true); };
    }
    for (const k of ["width", "depth", "height", "pitch", "eaves"]) if ($("#h-" + k)) $("#h-" + k).onchange = e => { if (e.target.value !== "" && e.target.checkValidity()) S.house[k] = +e.target.value; refit(); changed(true); };
    $("#h-roof").onchange = e => { const h = S.house; h.roof = e.target.value; if (h.roof === "shed" && h.pitch > 25) h.pitch = 15; refit(); changed(true); };
    for (const k of ["azimuth", "skyline"]) { const r = $("#h-" + k); r.oninput = () => { S.house[k] = +r.value; r.parentElement.firstChild.data = k === "azimuth" ? `Front faces ${r.value}° (${compass(+r.value)})` : `Trees and buildings hide the sun below ${r.value}°`; changed(false); }; r.onchange = () => changed(true); }
  },
  () => {
    $$("[name=mode]").forEach(r => { r.onchange = () => { S.run.mode = r.value; guide(); save(); }; });
    $("#r-years").onchange = e => { S.run.years = +e.target.value; save(); }; $("#r-step").onchange = e => { S.run.step = +e.target.value; save(); };
    $("#r-ground").onchange = e => { S.run.ground = e.target.value; save(); }; $("#r-shell").onchange = e => { S.run.shell = e.target.checked; save(); };
    $("#run").onclick = async () => {
      S.run.years = +$("#r-years").value; const r = await job(3, "calculate", { ...S.run, place: S.weather.id, house: S.house, albedo: albedo() });
      if (r) { S.result = r; S.stale = false; S.on = r.surfaces.some(s => s.name === S.on) ? S.on : r.surfaces[0].name; } if (S.step === 3) { guide(); stage(); }
    };
  }];

// --- the house ---------------------------------------------------------------------------------------------------

let kept = JSON.stringify(EXAMPLE);
function unique(name, but) { const used = new Set(S.house.openings.filter(o => o !== but).map(o => o.name)); let n = name, k = 2; while (used.has(n) || n in FACE) n = `${name} ${k++}`; return n; }
function changed(final) {                                 // final: the end of a drag or a filled-in field
  S.stale = true; if (view.house) view.set(S.house); view.select(S.selected);
  if (final) { const now = JSON.stringify(S.house); if (now !== kept) { S.back.push(kept); S.back.splice(0, S.back.length - 60); S.forth = []; kept = now; } guide(); tools(); save(); } else heads();
  moment();
}
function refit() {                                        // after a change of the building everything still has to be on it
  const f = faces(S.house), roofs = Object.keys(f).filter(n => n.startsWith("roof"));
  for (const o of S.house.openings) { if (!f[o.face]) o.face = roofs[0]; Object.assign(o, fit(f[o.face], o)); }
}
function pick(i) { S.selected = i; view.select(i); if (S.step === 2) { guide(); $("#guide .item.on")?.scrollIntoView({ block: "nearest" }); } }
function remove(i) { S.house.openings.splice(i, 1); S.selected = -1; changed(true); }
function undo(from, to) { const s = from.pop(); if (!s) return; to.push(kept); kept = s; S.house = JSON.parse(s); S.selected = -1; S.stale = true; view.set(S.house); view.select(-1); guide(); tools(); moment(); save(); }
function setTool(t) { S.tool = view.tool = t; tools(); }
function tools() {
  const show = S.step === 2; $("#tools").hidden = !show; if (!show) return;
  $("#tools").innerHTML = ["window", "opening", "panel"].map(k => `<button class="btn quiet" data-tool="${k}" aria-pressed="${S.tool === k}">${KIND[k]}</button>`).join("") + `<button class="btn quiet" id="undo" ${S.back.length ? "" : "disabled"}>Undo</button><button class="btn quiet" id="redo" ${S.forth.length ? "" : "disabled"}>Redo</button><button class="btn quiet" id="front">Front view</button>${S.tool ? `<p>Click or drag on a wall or roof</p>` : ""}`;
  $$("[data-tool]").forEach(b => { b.onclick = () => setTool(S.tool === b.dataset.tool ? null : b.dataset.tool); });
  $("#undo").onclick = () => undo(S.back, S.forth); $("#redo").onclick = () => undo(S.forth, S.back); $("#front").onclick = () => view.home();
}
const when = () => { const [m, d] = S.sky.day.split("-").map(Number); return Date.UTC(2025, m - 1, d) + (S.sky.hour - (S.place?.lon ?? 0) / 15) * 36e5; };       // hours of the sun: noon is 12 anywhere
let asking = false, again = false;
async function moment() {
  if (S.step !== 2 || !S.place) return; if (asking) { again = true; return; }
  asking = true;
  try {
    const m = await api("moment", { house: S.house, lat: S.place.lat, lon: S.place.lon, when: new Date(when()).toISOString(), clear: S.sky.clear, albedo: albedo() });
    view.texts = Object.fromEntries(Object.entries(m.loads).map(([n, v]) => [n, v.load >= 1000 ? `${(v.load / 1000).toFixed(2)} kW` : `${v.load} W`])); S.error[2] = null;
    const out = $("#sky-now"); if (out) out.textContent = m.elevation > 0 ? `Sun ${Math.round(m.elevation)}° high in the ${compass(m.azimuth)}` : "The sun is down";
  } catch (e) { view.texts = {}; if (S.error[2] !== e.message) { S.error[2] = e.message; if (S.step === 2) guide(); } }
  asking = false; view.ask(); if (again) { again = false; moment(); }
}
let playing = null;
function skyBar() {
  const box = $("#sky"), show = S.step === 2; box.hidden = !show; if (!show) { clearInterval(playing); playing = null; return; }
  const y = Date.UTC(2025, 0, 1), [m, d] = S.sky.day.split("-").map(Number), n = Math.round((Date.UTC(2025, m - 1, d) - y) / 864e5), day_ = k => new Date(y + k * 864e5), clock = h => `${Math.floor(h)}:${String(Math.round(h % 1 * 60)).padStart(2, "0")}`, date = k => `${day_(k).getUTCDate()} ${MONTHS[day_(k).getUTCMonth()]}`;
  box.innerHTML = `<label><span>Date <output id="s-date">${date(n)}</output></span><input type="range" id="s-day" min="0" max="364" value="${n}"></label><label><span>Sun time <output id="s-clock">${clock(S.sky.hour)}</output> · <span id="sky-now"></span></span><input type="range" id="s-hour" min="0" max="23.75" step="0.25" value="${S.sky.hour}"></label>
    <label>Sky<select id="s-clear">${options([[1, "Clear"], [0.6, "Half clouded"], [0.25, "Grey"]], S.sky.clear)}</select></label><button class="btn quiet" id="play">Play the day</button>`;
  const go_ = () => { view.setTime(when()); moment(); save(); };
  $("#s-day").oninput = e => { const x = day_(+e.target.value); S.sky.day = `${x.getUTCMonth() + 1}-${x.getUTCDate()}`; $("#s-date").textContent = date(+e.target.value); go_(); };
  $("#s-hour").oninput = e => { S.sky.hour = +e.target.value; $("#s-clock").textContent = clock(S.sky.hour); go_(); };
  $("#s-clear").onchange = e => { S.sky.clear = +e.target.value; go_(); };
  $("#play").onclick = e => { if (playing) { clearInterval(playing); playing = null; e.target.textContent = "Play the day"; return; } e.target.textContent = "Stop"; playing = setInterval(() => { S.sky.hour = (S.sky.hour + 0.25) % 24; $("#s-hour").value = S.sky.hour; $("#s-clock").textContent = clock(S.sky.hour); go_(); }, 110); };
}

// --- the stage ---------------------------------------------------------------------------------------------------

function stage() {
  const s = S.step, charts = (s === 1 && S.weather) || (s === 3 && S.result) || s === 4, scene = s === 2 || s === 3;
  $("#map").hidden = !(s === 0 || (s === 1 && !S.weather)); $("#scene").hidden = !scene; $("#page").hidden = !charts; $("#stage").classList.toggle("split", scene && charts);
  if (scene) {
    view.edit = s === 2; view.place = S.place; view.time = when(); const r = s === 3 && !S.stale ? S.result : null, top = r && Math.max(...r.surfaces.map(q => q.total));
    view.colours = r && Object.fromEntries(r.surfaces.map(q => [q.name, ramp(HEAT, q.total / top)])); view.texts = r ? Object.fromEntries(r.surfaces.map(q => [q.name, `${num(q.total)}`])) : {};
    const l = $("#legend3d"); l.hidden = !r; if (r) l.innerHTML = `Sun on the surface, kWh/m² a year<i style="background:${gradient(HEAT)}"></i><div><span>0</span><span>${num(top)}</span></div>`;
    view.set(S.house); view.select(s === 2 ? S.selected : -1); view.resize();
  } else if (!$("#map").hidden) map.draw();
  tools(); skyBar(); moment();
  if (charts) [null, weatherPage, null, loadsPage, usePage][s]();
}
const room = wide => { const w = Math.min(1080, $("#page").clientWidth - 2 * parseFloat(getComputedStyle($("#page")).paddingLeft)); width((!wide && w >= 856 ? (w - 16) / 2 : w) - 36); };
const tile = (v, t) => `<div><b>${v}</b><span>${t}</span></div>`;

function weatherPage() {
  room(false); const w = S.weather, a = w.measured, b = w.made, carry = w.carry.reduce((x, y) => x + y) / 12, mood = carry > 0.45 ? "Weather lasts here: a grey day is often followed by another one." : carry > 0.2 ? "Weather lasts a day or two here." : "Weather changes from day to day here.";
  const series = [...(a ? [{ name: "Measured", colour: "var(--b)", values: a.months }] : []), { name: "Generated", colour: "var(--a)", values: b.months }];
  $("#page").innerHTML = `<h2>The clouds of ${esc(w.name)}</h2><p>${mood} The app has learned how much sun gets through for every month and hour, and how long it stays that way.</p>
    <div class="tiles">${tile(num((a || b).year) + " kWh/m²", "sun a year on level ground")}${tile(num((a || b).through * 100) + "%", "of what a clear sky would give")}${tile(w.years[1] - w.years[0] + 1, "years learned from")}${w.complete !== null && w.complete < 0.999 ? tile((w.complete * 100).toFixed(1) + "%", "of the hours were there") : ""}</div>
    <div class="charts"><div class="card"><h3>How much sun gets through</h3><p>By month and hour of the sun, noon is 12:00</p>${cloudMap(w.index)}</div>
    <div class="card"><h3>${a ? "Does generated weather look like the real thing?" : "Sun per month"}</h3><p>Sun on level ground, kWh/m² a month</p>${a ? key(series.map(s => [s.name, s.colour])) : ""}${grouped(series, "kWh/m²", "Sun on level ground per month")}</div>
    <div class="card wide"><h3>In figures</h3><div class="scroll"><table><tr><th>kWh/m² on level ground</th><th>A year</th><th>Grey day (1 in 10)</th><th>Usual day</th><th>Bright day (1 in 10)</th></tr>${[["Measured", a], ["Generated, 20 years", b]].filter(r => r[1]).map(([n, f]) => `<tr><td>${n}</td><td>${num(f.year)}</td><td>${f.day[10].toFixed(2)}</td><td>${f.day[50].toFixed(2)}</td><td>${f.day[90].toFixed(2)}</td></tr>`).join("")}</table></div></div></div>`;
}

const yields = s => s.kind === "panel" ? "electricity" : s.kind === "wall" ? "heat taken up" : "heat into the room";
function loadsPage() {
  room(false); const r = S.result, s = r.surfaces.find(q => q.name === S.on) || r.surfaces[0], n = r.years[1] - r.years[0] + 1, series = PARTS.map(([k, t]) => ({ name: t, colour: `var(--${k})`, values: s.parts[k] })), ahead = S.weather.lon / 15;
  const sum = kinds => r.surfaces.filter(q => kinds.includes(q.kind)).reduce((a, q) => a + q.year.mean, 0), heat = sum(["window", "opening"]), power = sum(["panel"]), page = $("#page"), at = page.scrollTop;
  page.innerHTML = `${S.stale ? `<p class="error" style="margin-bottom:16px">The house has changed. Calculate again to see its loads.</p>` : ""}<h2>${esc(s.name)}: ${num(s.year.mean)} kWh of ${yields(s)} a year</h2>
    <p>${n > 1 ? `Between ${num(s.year.p10)} and ${num(s.year.p90)} kWh in 8 of 10 years. ` : ""}${num(s.area, 1)} m², ${s.tilt < 1 ? "level" : `${s.tilt === 90 ? "upright" : num(s.tilt) + "° steep"}, facing ${compass(s.azimuth)}`}. At its strongest about ${num(s.peak)} W.</p>
    <div class="tiles">${heat ? tile(num(heat) + " kWh", "sun into the house a year") : ""}${power ? tile(num(power) + " kWh", "from the panels a year") : ""}${tile(n, r.mode === "measured" ? "measured years" : "generated years")}</div>
    <div class="charts"><div class="card wide"><h3>All surfaces</h3><p>Choose one to see its months and days</p><div class="scroll"><table><tr><th>Surface</th><th>What it gives</th><th>Area (m²)</th><th>Sun (kWh/m² a year)</th><th>Load (kWh a year)</th><th>8 of 10 years</th><th>Peak (W)</th></tr>
      ${r.surfaces.map((q, i) => `<tr class="pick ${q === s ? "on" : ""}" data-surface="${i}"><td><button>${esc(FACE[q.name] && q.kind === "wall" ? "Wall: " + FACE[q.name] : q.name)}</button></td><td>${yields(q)}</td><td>${num(q.area, 1)}</td><td>${num(q.total)}</td><td>${num(q.year.mean)}</td><td>${num(q.year.p10)} to ${num(q.year.p90)}</td><td>${num(q.peak)}</td></tr>`).join("")}</table></div></div>
    <div class="card"><h3>Where the sun on ${esc(s.name)} comes from</h3><p>kWh/m² a month, before glass or panel</p>${key(series.map(q => [q.name, q.colour]))}${stacked(series, "kWh/m²", "Sun on the surface per month, by part")}
      <details><summary>Show the figures</summary><div class="scroll"><table><tr><th></th>${MONTHS.map(m => `<th>${m}</th>`).join("")}</tr>${series.map(q => `<tr><td>${q.name}</td>${q.values.map(v => `<td>${amount(v)}</td>`).join("")}</tr>`).join("")}</table></div></details></div>
    <div class="card"><h3>Load per month</h3><p>kWh of ${yields(s)}${n > 1 ? "; the line is the spread between years" : ""}</p>${spread(s.months, "kWh", "var(--a)", "Load per month")}</div>
    <div class="card wide"><div class="row"><div><h3>A day in ${MONTHS[S.month]}</h3><p class="muted">W by sun time; the band holds 8 of 10 days</p></div><label style="flex:none;width:130px">Month<select id="month">${options(MONTHS.map((m, i) => [i, m]), S.month)}</select></label></div>${(room(true), day)(s.days[S.month], "W", "var(--a)", "Load over the day", ahead)}</div></div>`;
  page.scrollTop = at;
  $$("[data-surface]").forEach(t => { t.onclick = () => { S.on = r.surfaces[t.dataset.surface].name; loadsPage(); }; });
  $("#month").onchange = e => { S.month = +e.target.value; loadsPage(); };
}

async function snippet() { try { S.snippet = await api("snippet", { house: S.house, place: S.weather.id, albedo: albedo() }); S.error[4] = null; } catch (e) { S.error[4] = e.message; } if (S.step === 4) { guide(); usePage(); } }
function usePage() {
  const s = S.snippet;
  $("#page").innerHTML = `<h2>Live in your own software</h2><p>The same calculation as a small Python package that needs only numpy. This program has your house and place in it.</p>
    <pre>pip install surface-solar-load-statistics</pre>${s ? `${s.file ? `<p class="muted">Put the cloud model (${esc(s.file)}, download it on the left) next to the program.</p>` : ""}<pre id="code"></pre><button class="btn" id="copy">Copy the program</button>` : ""}
    <div class="charts" style="margin-top:26px"><div class="card wide"><h3>What it can do every minute</h3><table>
      <tr><td>sun.at(now, ghi=420)</td><td style="text-align:left;white-space:normal">The loads for a measured or predicted radiation</td></tr>
      <tr><td>sun.from_panel(now, 1850, panel)</td><td style="text-align:left;white-space:normal">The loads from the power of your solar panels: no weather station needed</td></tr>
      <tr><td>sun.outlook(hours, now, ghi=420)</td><td style="text-align:left;white-space:normal">The coming hours with 10, 50 and 90% chance, starting from the sky of now</td></tr></table></div>
    <div class="card wide"><h3>The columns of the table</h3><table>${[["time_utc", "Start of the step, UTC"], ["sun_elevation_deg, sun_azimuth_deg", "Height of the sun, and its compass direction"], ["ghi, dhi, dni", "All sun, diffuse sun, and direct sun square to the sun; W/m²"], ["….load_w", "Heat through the glass, or electricity from the panels; W"], ["….total_wm2", "All sun on the surface; the sum of the five below"], ["….beam, circumsolar, isotropic, horizon, ground", "Direct sun, glow around it, even sky, brighter or darker horizon, reflection of the ground"]].map(([a, b]) => `<tr><td>${a}</td><td style="text-align:left;white-space:normal">${b}</td></tr>`).join("")}</table></div></div>`;
  if (s) { $("#code").textContent = s.text; $("#copy").onclick = async e => { try { await navigator.clipboard.writeText(s.text); e.target.textContent = "Copied"; } catch { getSelection().selectAllChildren($("#code")); e.target.textContent = "Selected: copy it with Ctrl+C"; } }; }
}

// --- start ---------------------------------------------------------------------------------------------------------

const map = new WorldMap($("#map canvas"), (lat, lon) => { if (S.step === 1) S.step = 0; setPlace(+lat.toFixed(4), +lon.toFixed(4)); });
let view;
try {
  view = new HouseView($("#scene"), { change: changed, select: pick, face: n => { S.on = n; loadsPage(); },
    draw(o) { const names = { window: "Window", opening: "Opening", panel: "Panels" }; S.house.openings.push({ ...o, name: unique(names[o.kind]) }); S.selected = S.house.openings.length - 1; setTool(null); return S.selected; } });
} catch {                                                // no WebGL: the figures still work
  view = { set() {}, select() {}, setTime() {}, ask() {}, resize() {}, home() {} }; $("#labels").innerHTML = `<span style="left:16px;top:70px">This computer cannot show 3D. Fill in the sizes on the left.</span>`;
}
tips($("#tip"));
addEventListener("keydown", e => {
  if (S.step !== 2 || /INPUT|SELECT/.test(e.target.tagName) && e.target.type !== "range") return;
  if ((e.key === "Delete" || e.key === "Backspace") && S.selected >= 0) { e.preventDefault(); remove(S.selected); } else if (e.key === "Escape") { setTool(null); pick(-1); }
  else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") { e.preventDefault(); e.shiftKey ? undo(S.forth, S.back) : undo(S.back, S.forth); }
});
try {
  const d = await api("start"); S.places = d.places; S.kinds = d.kinds; map.stations = d.stations; document.title = `Surface Solar Load ${d.version}`;
  const p = d.project; if (p) { S.place = p.place; Object.assign(S.run, p.run); Object.assign(S.sky, p.sky); if (p.house) { S.house = p.house; kept = JSON.stringify(p.house); } if (p.weather) S.weather = await api("place?id=" + encodeURIComponent(p.weather)).catch(() => null); }
  if (S.place) map.show(S.place); go(S.weather ? 2 : 0);
} catch (e) { S.error[0] = e.message; go(0); }
window.APP = { S, view, map, go };                          // for the tests
