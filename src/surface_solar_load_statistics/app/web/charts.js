// Small charts in SVG. Colours come from the style sheet; every mark tells its value when pointed at or focused.
export const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
export const esc = s => String(s).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
export const num = (v, d = 0) => v.toLocaleString("en", { minimumFractionDigits: d, maximumFractionDigits: d });
export const amount = v => num(v, Math.abs(v) < 10 ? 1 : 0);
const RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"];
export const HEAT = ["#fff3cc", "#ffdf85", "#ffc233", "#f79a1e", "#e76624", "#c23b1e", "#8f1d1d"];
export function ramp(list, t) {
  const p = Math.min(1, Math.max(0, t)) * (list.length - 1), i = Math.min(list.length - 2, Math.floor(p)), h = k => [1, 3, 5].map(j => parseInt(list[k].slice(j, j + 2), 16)), a = h(i), b = h(i + 1);
  return "#" + a.map((v, j) => Math.round(v + (b[j] - v) * (p - i)).toString(16).padStart(2, "0")).join("");
}
export const gradient = list => `linear-gradient(90deg, ${list.join()})`;

function ticks(max, n = 4) {
  const raw = (max || 1) / n, m = 10 ** Math.floor(Math.log10(raw)), s = [1, 2, 2.5, 5, 10].map(k => k * m).find(k => k >= raw), out = [];
  for (let v = 0; v < max + s * 0.999; v += s) out.push(+v.toPrecision(10));
  return out;
}
let W = 560; const L = 44, R = 8;
export const width = w => { W = Math.max(280, Math.round(w)); };              // the text keeps its size when a card is wide or narrow
function frame(H, max, unit) {
  const t = ticks(max), top = t.at(-1), y = v => H - 24 - (H - 44) * v / top, d = t[1] % 1 ? (t[1] * 10 % 1 ? 2 : 1) : 0;
  return { y, svg: t.map(v => `<line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}" stroke="var(--grid)"/><text x="${L - 7}" y="${y(v) + 4}" text-anchor="end">${num(v, d)}</text>`).join("") + `<text x="${L - 7}" y="9" text-anchor="end">${unit}</text>` };
}
const wrap = (H, label, inner) => `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(label)}">${inner}</svg>`;
const cap = (x, y, w, h, fill) => { const r = Math.min(4, w / 2, h); return h > 0.2 ? `<path d="M${x} ${y + h}V${y + r}q0 ${-r} ${r} ${-r}h${w - 2 * r}q${r} 0 ${r} ${r}V${y + h}z" fill="${fill}"/>` : ""; };
const spot = (x, w, H, tip) => `<rect x="${x}" y="14" width="${w}" height="${H - 34}" fill="transparent" tabindex="0" data-tip="${esc(tip)}"/>`;
const names = (H, slot) => MONTHS.map((m, i) => `<text x="${L + slot * (i + 0.5)}" y="${H - 7}" text-anchor="middle">${m}</text>`).join("");

export const key = items => `<div class="key">${items.map(([n, c]) => `<span><i style="background:${c}"></i>${esc(n)}</span>`).join("")}</div>`;

// series: [{ name, colour, values[12] }] next to each other
export function grouped(series, unit, label) {
  const H = 230, slot = (W - L - R) / 12, f = frame(H, Math.max(...series.flatMap(s => s.values)), unit), bw = Math.min(16, (slot - 8) / series.length - 2);
  return wrap(H, label, f.svg + MONTHS.map((m, i) => {
    const x0 = L + slot * i + (slot - (bw + 2) * series.length + 2) / 2;
    return series.map((s, k) => cap(x0 + k * (bw + 2), f.y(s.values[i]), bw, f.y(0) - f.y(s.values[i]), s.colour)).join("") + spot(L + slot * i, slot, H, `${m}\n` + series.map(s => `${s.name}: ${amount(s.values[i])} ${unit}`).join("\n"));
  }).join("") + names(H, slot));
}

export function stacked(series, unit, label) {
  const H = 240, slot = (W - L - R) / 12, sums = MONTHS.map((_, i) => series.reduce((a, s) => a + Math.max(0, s.values[i]), 0)), f = frame(H, Math.max(...sums), unit), bw = 24;
  return wrap(H, label, f.svg + MONTHS.map((m, i) => {
    const x = L + slot * i + (slot - bw) / 2; let v = 0;
    const last = series.findLastIndex(s => s.values[i] > 0);
    return series.map((s, k) => {
      const a = Math.max(0, s.values[i]), y1 = f.y(v), y2 = f.y(v += a), h = y1 - y2 - (k < last ? 2 : 0);
      return h <= 0.3 ? "" : k === last ? cap(x, y2, bw, h, s.colour) : `<rect x="${x}" y="${y2 + 2}" width="${bw}" height="${h}" fill="${s.colour}"/>`;
    }).join("") + spot(L + slot * i, slot, H, `${m}: ${amount(sums[i])} ${unit}\n` + [...series].reverse().map(s => `${s.name}: ${amount(s.values[i])}`).join("\n"));
  }).join("") + names(H, slot));
}

// bars with a thin line from p10 to p90
export function spread(months, unit, colour, label) {
  const H = 230, slot = (W - L - R) / 12, f = frame(H, Math.max(...months.map(m => m.p90)), unit), bw = 22;
  return wrap(H, label, f.svg + months.map((m, i) => {
    const x = L + slot * (i + 0.5);
    return cap(x - bw / 2, f.y(m.mean), bw, f.y(0) - f.y(m.mean), colour) + (m.p90 > m.p10 ? `<line x1="${x}" x2="${x}" y1="${f.y(m.p10)}" y2="${f.y(m.p90)}" stroke="var(--ink)" stroke-width="1.5"/>` : "")
      + spot(L + slot * i, slot, H, `${MONTHS[i]}: ${amount(m.mean)} ${unit} on average\nbetween ${amount(m.p10)} and ${amount(m.p90)} in 8 of 10 years`);
  }).join("") + names(H, slot));
}

// d holds steps of the day in UTC; ahead = how many hours the sun time of the place is ahead of that
export function day(d, unit, colour, label, ahead) {
  const H = 230, n = d.mean.length, at = d.mean.map((_, i) => ((i + 0.5) * 24 / n + ahead + 24) % 24), order = [...at.keys()].sort((a, b) => at[a] - at[b]), g = k => order.map(i => d[k][i]);
  const mean = g("mean"), lo = g("p10"), hi = g("p90"), f = frame(H, Math.max(1, ...hi, ...mean), unit), x = i => L + (W - L - R) * at[order[i]] / 24;
  const path = a => a.map((v, i) => `${i ? "L" : "M"}${x(i).toFixed(1)} ${f.y(v).toFixed(1)}`).join("");
  const back = lo.map((v, i) => `L${x(n - 1 - i).toFixed(1)} ${f.y(lo[n - 1 - i]).toFixed(1)}`).join("");
  const clock = i => { const m = Math.round(at[order[i]] * 60); return `${Math.floor(m / 60)}:${String(m % 60).padStart(2, "0")}`; };
  const slot = (W - L - R) / n;
  return wrap(H, label, f.svg + `<path d="${path(hi)}${back}z" fill="${colour}" opacity=".16"/><path d="${path(mean)}" fill="none" stroke="${colour}" stroke-width="2" stroke-linejoin="round"/>`
    + [0, 6, 12, 18, 24].map(h => `<text x="${L + (W - L - R) * h / 24}" y="${H - 7}" text-anchor="middle">${h}:00</text>`).join("")
    + mean.map((v, i) => `<rect x="${x(i) - slot / 2}" y="14" width="${slot}" height="${H - 34}" fill="transparent" data-tip="${clock(i)}\nmean ${num(v)} ${unit}\ngrey day ${num(lo[i])}, bright day ${num(hi[i])}"/>`).join(""));
}

export function cloudMap(index) {
  const all = index.flat().filter(v => v !== null), low = Math.floor(Math.min(...all) * 10) / 10, high = Math.ceil(Math.max(...all) * 10) / 10;
  const cw = (W - 40) / 24, ch = 19, H = ch * 12 + 22;
  return wrap(H, "Share of the clear-sky sun that gets through, by month and hour", index.map((row, m) => `<text x="32" y="${m * ch + 13.5}" text-anchor="end">${MONTHS[m]}</text>` + row.map((v, h) => v === null ? "" :
    `<rect x="${40 + h * cw}" y="${m * ch}" width="${cw - 2}" height="${ch - 2}" rx="2" fill="${ramp(RAMP, (v - low) / (high - low))}" tabindex="-1" data-tip="${MONTHS[m]}, ${h}:00 to ${h + 1}:00 sun time\n${num(v * 100)}% of a clear sky gets through"/>`).join("")).join("")
    + [0, 6, 12, 18].map(h => `<text x="${40 + h * cw}" y="${H - 5}">${h}:00</text>`).join("")) + `<div class="ramp">${num(low * 100)}% <i style="background:${gradient(RAMP)}"></i> ${num(high * 100)}% of a clear sky</div>`;
}

export function tips(tip) {
  const show = e => {
    const t = e.target.closest?.("[data-tip]"); if (!t) { tip.hidden = true; return; }
    tip.textContent = t.dataset.tip; tip.hidden = false;
    const b = t.getBoundingClientRect(), x = e.clientX ?? b.x + b.width / 2, y = e.clientY ?? b.y;
    tip.style.left = Math.min(innerWidth - tip.offsetWidth - 8, x + 14) + "px"; tip.style.top = Math.max(8, y - tip.offsetHeight - 12) + "px";
  };
  addEventListener("pointermove", show); addEventListener("focusin", show); addEventListener("scroll", () => { tip.hidden = true; }, true);
}
