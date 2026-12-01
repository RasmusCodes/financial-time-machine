// Streaming demo: a synthetic stream with regime changes, BOCPD recomputed on the visible window as points arrive.
import { h, clear, fix, num, dcBadge, rafThrottle } from "../lib/util.js";
import { chart, alpha, theme } from "../lib/charts.js";
import { noiseGen, NOISE } from "../lib/sim.js";

const WIN = 300, RMAX = 150;
const P = { kind: "mean", noise: "gaussian", speed: 20, lamTrue: 150, lam: 100, w: 10, thr: 0.5, seed: 11, maxDelay: 100 };
let ctx, E = {}, S = null, running = false, resumeOnShow = false, active = false, genTimer = null, frameTimer = null, lastGen = 0, carry = 0, lut = null;

function reset() {
  const R = window.FTM.rng(Math.round(P.seed));
  S = { R, e: noiseGen(R, P.noise), t: 0, start: 0, mu: 0, sd: 1, x: [], lvl: [], sdv: [], changes: [], det: [], alarms: [], lastAlarm: -1e9, processed: -1, inject: false, delays: [], fa: 0, bo: null };
}
function step() {
  const R = S.R, since = S.changes.length ? S.t - S.changes[S.changes.length - 1] : S.t;
  if (S.t > 0 && (S.inject || (since >= 30 && R.u() < 1 / P.lamTrue))) {
    S.inject = false;
    if (P.kind === "mean") { let j = (R.u() < 0.5 ? -1 : 1) * (1 + 1.5 * R.u()); if (Math.abs(S.mu + j) > 6) j = -j; S.mu += j; }
    else { let f = R.u() < 0.5 ? 0.4 : 2.5; if (S.sd * f > 4) f = 0.4; if (S.sd * f < 0.25) f = 2.5; S.sd *= f; }
    S.changes.push(S.t); S.det.push(false);
  }
  S.x.push(S.mu + S.sd * S.e()); S.lvl.push(S.mu); S.sdv.push(S.sd); S.t++;
  if (S.x.length > WIN) { S.x.shift(); S.lvl.shift(); S.sdv.shift(); S.start++; }
}
function detect() {
  const F = window.FTM, x = S.x, n = x.length;
  if (n < 20) { S.bo = null; return; }
  const model = P.kind === "variance" ? F.zeroMeanIGModel(2, 1) : F.nigModel(F.median(x), 0.05, 2, 1);
  const w = Math.max(1, Math.round(P.w));
  S.bo = F.bocpd(x, model, Math.max(P.lam, 1.01), { window: w, threshold: P.thr, burnIn: Math.min(2 * w, 40), refractory: 1, storeRl: true, storeMax: RMAX, maxRuns: 200 });
  const firstNew = Math.max(S.processed + 1, S.start);
  for (const i of S.bo.alarms) {               // only decisions about points that just arrived; the refractory period is global
    const t = S.start + i;
    if (t < firstNew || t - S.lastAlarm < w) continue;
    S.alarms.push(t); S.lastAlarm = t;
    let j = -1;
    for (let c = S.changes.length - 1; c >= 0; c--) if (S.changes[c] <= t) { j = c; break; }
    if (j >= 0 && !S.det[j] && t - S.changes[j] <= P.maxDelay) { S.det[j] = true; S.delays.push(t - S.changes[j]); } else S.fa++;
  }
  S.processed = S.start + n - 1;
}

export function mount(panel, c) {
  ctx = c;
  const sl = (k, label, min, max, stepv, fmt = (v) => num(v)) => {
    const out = h("output", null, fmt(P[k]));
    const inp = h("input", { type: "range", min, max, step: stepv, value: P[k], "aria-label": label, oninput: () => { P[k] = +inp.value; out.textContent = fmt(P[k]); if (k === "lamTrue" || k === "speed") return; if (!running) paint(); } });
    return h("label", { class: "slider" }, h("span", null, label), out, inp);
  };
  const sel = (k, label, opts, onchange) => { const el = h("select", { "aria-label": label, onchange: () => { P[k] = el.value; onchange(); } }, opts.map(([v, t]) => h("option", { value: v, selected: P[k] === v ? true : null }, t))); return h("label", { class: "field" }, h("span", null, label), el); };
  E.start = h("button", { class: "btn primary", type: "button", onclick: start }, "Start");
  E.pause = h("button", { class: "btn", type: "button", onclick: () => { resumeOnShow = false; pause(); } }, "Pause");
  E.status = h("span", { class: "small muted num", role: "status" });
  E.counters = h("div", { class: "counters" });
  E.chart = h("div", { class: "chart" });
  E.canvas = h("canvas", { class: "heat", width: WIN, height: RMAX + 1, role: "img", "aria-label": "Run-length posterior of the visible window" });
  clear(panel, h("div", { class: "stack" },
    h("p", { class: "lead" }, "A simulated stream with regime changes arrives point by point. BOCPD is recomputed on the visible window as each batch arrives; an alarm is decided only for the newest points, so earlier decisions never change."),
    h("section", { class: "card" },
      h("div", { class: "row", style: "margin-bottom:8px" }, E.start, E.pause,
        h("button", { class: "btn", type: "button", onclick: () => { pause(); reset(); paint(); } }, "Reset"),
        h("button", { class: "btn", type: "button", onclick: () => { if (S) S.inject = true; if (!running) { step(); paint(); } } }, "Inject a change now"),
        h("span", { class: "spacer" }), E.status),
      h("div", { class: "row", style: "align-items:flex-end" },
        sel("kind", "change type", [["mean", "mean shifts"], ["variance", "variance changes"]], () => { pause(); reset(); paint(); }),
        sel("noise", "noise", NOISE, () => { if (S) S.e = noiseGen(S.R, P.noise); }),
        h("label", { class: "field" }, h("span", null, "seed"), h("input", { type: "number", value: P.seed, min: 0, step: 1, "aria-label": "seed", onchange: (ev) => { P.seed = +ev.target.value || 0; pause(); reset(); paint(); } }))),
      h("div", { class: "sliders" }, sl("speed", "speed (points / s)", 1, 100, 1), sl("lamTrue", "true mean regime length", 40, 600, 10),
        sl("lam", "BOCPD expected regime length", 10, 1000, 10), sl("w", "alarm window w", 2, 50, 1), sl("thr", "alarm threshold", 0.05, 0.99, 0.01, (v) => fix(v, 2)),
        sl("maxDelay", "max delay counted as detection", 10, 300, 5))),
    E.counters,
    h("section", { class: "card" }, h("div", { class: "card-h" }, h("h3", null, `Last ${WIN} observations`), dcBadge("synthetic")), E.chart,
      h("p", { class: "note" }, "Dotted line: the true regime level (or ±2 true sd for variance changes). Grey dotted verticals: true changes; red verticals: BOCPD alarms. Lower panel: P(new regime within the last w observations) with the alarm threshold.")),
    h("section", { class: "card" }, h("div", { class: "card-h" }, h("h3", null, "Run-length posterior, visible window"), dcBadge("synthetic")), E.canvas,
      h("p", { class: "note" }, `Time runs left to right over the visible window; run length 0 is at the bottom, ${RMAX} at the top (the posterior restarts at the window’s first point). Darker blue (lighter in dark mode) = more probability; the red trace is the most likely run length.`))));
  reset();
  paint();
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) { if (running) { resumeOnShow = true; pause(); } }
    else if (active && resumeOnShow) start();
  });
}

function start() {
  if (running) return;
  if (!window.FTM) return;
  running = true; resumeOnShow = false; lastGen = performance.now(); carry = 0;
  genLoop(); frameLoop(); buttons();
}
function pause() {
  running = false;
  clearTimeout(genTimer); clearTimeout(frameTimer); genTimer = frameTimer = null;
  buttons(); paint();
}
function genLoop() {
  if (!running) return;
  const now = performance.now();
  carry += (now - lastGen) * P.speed / 1000; lastGen = now;
  let k = Math.min(Math.floor(carry), 200);
  carry -= Math.floor(carry);
  while (k-- > 0) step();
  genTimer = setTimeout(genLoop, Math.max(16, Math.min(200, 1000 / P.speed)));
}
function frameLoop() { if (!running) return; paint(); frameTimer = setTimeout(frameLoop, 150); }
const paint = rafThrottle(() => { if (!S) return; detect(); drawChart(); drawHeat(); counters(); buttons(); ctx.postHeight(); });
function buttons() {
  E.start.disabled = running; E.pause.disabled = !running;
  E.status.textContent = `${running ? "running" : "paused"} · t = ${S ? S.t : 0} · ${P.speed} pts/s`;
}
function counters() {
  const now = S.t - 1;
  const missed = S.changes.filter((c, j) => !S.det[j] && (now - c > P.maxDelay || j + 1 < S.changes.length)).length;
  const md = S.delays.length ? S.delays.reduce((a, b) => a + b, 0) / S.delays.length : NaN;
  clear(E.counters, [[S.changes.length, "true changes"], [S.delays.length, "detected"], [S.fa, "false alarms"], [missed, "missed"], [Number.isFinite(md) ? fix(md, 1) : "–", "mean delay (obs)"], [S.alarms.length, "alarms"]]
    .map(([v, l]) => h("div", { class: "stat" }, h("b", null, String(v)), h("span", null, l))));
}
function drawChart() {
  const n = S.x.length, xs = Array.from({ length: n }, (_, i) => S.start + i), bo = S.bo;
  chart(E.chart, (t) => {
    const data = [{ type: "scatter", mode: "lines", x: xs, y: S.x, name: "observation", line: { color: t.ink2, width: 1 }, hoverinfo: "skip" }];
    if (P.kind === "mean") data.push({ type: "scatter", mode: "lines", x: xs, y: S.lvl, name: "true level", line: { color: t.ink, width: 1.4, dash: "dot", shape: "hv" }, hoverinfo: "skip" });
    else [2, -2].forEach((m, j) => data.push({ type: "scatter", mode: "lines", x: xs, y: S.sdv.map((s) => m * s), name: "true ±2 sd", showlegend: !j, line: { color: t.ink, width: 1.2, dash: "dot", shape: "hv" }, hoverinfo: "skip" }));
    if (bo) data.push({ type: "scatter", mode: "lines", x: xs, y: bo.recent, yaxis: "y2", name: "P(r < w)", showlegend: false, line: { color: t.online, width: 1.3 }, hoverinfo: "skip" });
    const shapes = [];
    for (const c of S.changes) if (c >= S.start) shapes.push({ type: "line", xref: "x", yref: "paper", x0: c, x1: c, y0: 0, y1: 1, line: { color: alpha(t.ink, 0.4), width: 1, dash: "dot" } });
    for (const a of S.alarms) if (a >= S.start) shapes.push({ type: "line", xref: "x", yref: "paper", x0: a, x1: a, y0: 0, y1: 1, line: { color: t.alarm, width: 1.4 } });
    shapes.push({ type: "line", xref: "paper", x0: 0, x1: 1, yref: "y2", y0: P.thr, y1: P.thr, line: { color: t.alarm, width: 1, dash: "dash" } });
    return { height: 340, data, layout: { transition: { duration: 0 }, hovermode: false, margin: { t: 28 }, shapes,
      xaxis: { range: [S.start, S.start + WIN - 1], title: { text: "t" } }, yaxis: { domain: [0.34, 1], title: { text: "value" } }, yaxis2: { domain: [0, 0.26], range: [0, 1.02], anchor: "x", title: { text: "P" } } } };
  });
}
function buildLut() {
  const q = theme().q.map((c) => { const n = parseInt(c.slice(1), 16); return [n >> 16, (n >> 8) & 255, n & 255]; });
  const stops = [0, 0.03, 0.12, 0.35, 0.7, 1];
  lut = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) {
    const v = i / 255; let j = 0;
    while (j < stops.length - 2 && v > stops[j + 1]) j++;
    const f = (v - stops[j]) / (stops[j + 1] - stops[j]);
    for (let c = 0; c < 3; c++) lut[3 * i + c] = q[j][c] + f * (q[j + 1][c] - q[j][c]);
  }
}
function drawHeat() {
  const cv = E.canvas, g = cv.getContext("2d"), bo = S.bo;
  if (!lut) buildLut();
  const img = g.createImageData(WIN, RMAX + 1);
  for (let p = 0; p < WIN * (RMAX + 1); p++) { img.data[4 * p] = lut[0]; img.data[4 * p + 1] = lut[1]; img.data[4 * p + 2] = lut[2]; img.data[4 * p + 3] = 255; }
  if (bo && bo.rl) {
    bo.rl.forEach((row, x) => {
      for (let r = 0; r <= RMAX; r++) {
        const v = Math.min(255, Math.round(255 * row[r])), p = 4 * ((RMAX - r) * WIN + x);
        img.data[p] = lut[3 * v]; img.data[p + 1] = lut[3 * v + 1]; img.data[p + 2] = lut[3 * v + 2];
      }
    });
  }
  g.putImageData(img, 0, 0);
  if (bo) {
    g.strokeStyle = theme().alarm; g.lineWidth = 1; g.beginPath();
    bo.mapRl.forEach((r, x) => { const y = RMAX - Math.min(r, RMAX) + 0.5; x ? g.lineTo(x + 0.5, y) : g.moveTo(x + 0.5, y); });
    g.stroke();
  }
}

export function show() { active = true; if (resumeOnShow) start(); else paint(); }
export function hide() { active = false; if (running) { resumeOnShow = true; pause(); } }
export function onTheme() { lut = null; if (S) drawHeat(); }
