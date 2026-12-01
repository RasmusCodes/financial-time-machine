// Mathematics: one section per method with the key equations (KaTeX) and a live figure computed with FTM.
import { h, clear, num, fix, link, repoFile, dcBadge, debounce, range } from "../lib/util.js";
import { chart, hline, alpha, seqScale } from "../lib/charts.js";

const KATEX = "https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/";
let katexP = null;
function loadKatex() {
  if (katexP) return katexP;
  const script = (src) => new Promise((ok, fail) => { const s = h("script", { src, defer: true }); s.onload = ok; s.onerror = fail; document.head.append(s); });
  document.head.append(h("link", { rel: "stylesheet", href: KATEX + "katex.min.css" }));
  katexP = script(KATEX + "katex.min.js").then(() => script(KATEX + "contrib/auto-render.min.js"));
  return katexP;
}
const F = () => window.FTM;
const eq = (tex) => h("div", { class: "eq" }, `$$${tex}$$`);
function slider(label, min, max, step, value, fmt, on) {
  const out = h("output", null, fmt(value));
  const inp = h("input", { type: "range", min, max, step, value, "aria-label": label });
  const deb = debounce(on, 40);
  inp.addEventListener("input", () => { out.textContent = fmt(+inp.value); deb(+inp.value); });
  return h("label", { class: "slider" }, h("span", null, label), out, inp);
}
function section(id, title, file, ...kids) {
  return h("section", { class: "msec", id: "m-" + id }, h("div", { class: "row" }, h("h2", null, title), h("span", { class: "spacer" }), link(repoFile(`docs/tutorial/${file}.md`), "Tutorial chapter")), kids);
}
const P = (...kids) => h("p", null, ...kids);
const fig = (...kids) => h("div", { class: "card", style: "margin-top:8px" }, h("div", { class: "card-h" }, h("h4", null, "Interactive figure"), dcBadge("synthetic")), kids);

export function mount(panel) {
  const S = [
    ["cusum", "CUSUM", "01_cusum", cusum], ["ph", "Page-Hinkley", "02_page_hinkley", pageHinkley], ["sprt", "SPRT, Shiryaev-Roberts, Shiryaev", "03_sequential_tests", sprt],
    ["bocpd", "Bayesian online change-point detection", "04_bocpd", bocpd], ["lrt", "Likelihood-ratio tests", "05_likelihood_ratio_tests", lrt],
    ["pelt", "Segmentation and PELT", "06_segmentation", pelt], ["fearnhead", "Exact Bayesian segmentation", "07_bayesian_segmentation", fearnhead], ["hsmm", "Hidden semi-Markov models", "08_hsmm", hsmm]];
  const nav = h("nav", { class: "math-nav", "aria-label": "Methods" }, S.map(([id, t]) => h("a", { href: "#", onclick: (ev) => { ev.preventDefault(); document.getElementById("m-" + id).scrollIntoView({ behavior: "smooth" }); } }, t)));
  const body = h("div", null, S.map(([id, t, file, fn]) => section(id, t, file, ...fn())));
  clear(panel, h("div", null, h("p", { class: "lead" }, "The detectors behind the monitor, each with its key equations and a figure recomputed in your browser by the same engine. Every figure uses simulated data whose truth is known. Notation: \\(x_t\\) observations, \\(s_t = \\log f_1(x_t)/f_0(x_t)\\), ARL0 the mean time to a false alarm."), nav, body));
  loadKatex().then(() => window.renderMathInElement(panel, { delimiters: [{ left: "$$", right: "$$", display: true }, { left: "\\(", right: "\\)", display: false }], throwOnError: false }))
    .catch(() => panel.prepend(h("p", { class: "note" }, "KaTeX (cdn.jsdelivr.net) did not load; equations are shown as TeX source.")));
}

// ------------------------------------------------------------------ 1. CUSUM
function cusum() {
  const s = { k: 0.5, h: 5, d: 1 }, n = 200, tau = 100, el = h("div", { class: "chart" }), read = h("div", { class: "readout" });
  let base = null;
  const draw = () => {
    if (!base) { const R = F().rng(42); base = range(n, () => R.normal()); }
    const z = base.map((v, t) => v + (t >= tau ? s.d : 0)), r = F().cusum(z, s.k, s.h, { twoSided: true, restart: false });
    const W = [], Wmin = []; let w = 0, mn = 0;
    z.forEach((v) => { w += v - s.k; mn = Math.min(mn, w); W.push(w); Wmin.push(mn); });
    const first = r.alarms.find((a) => a >= tau), fa = r.alarms.filter((a) => a < tau).length;
    read.textContent = `ARL0 (Brook-Evans, two-sided) = ${num(F().arlTwoSided(s.k, s.h, 0), 4)} obs \u00b7 ARL1 at \u03b4 = ${num(s.d)}: ${num(F().arlTwoSided(s.k, s.h, s.d), 3)} obs \u00b7 this path: ${fa} false alarm(s) before the change, first alarm after it at t = ${first ?? "none"}${first != null ? ` (delay ${first - tau})` : ""}`;
    chart(el, (t) => ({ height: 470, data: [
      { type: "scatter", mode: "lines", x: range(n), y: z, name: "z_t", line: { color: t.ink2, width: 1 } },
      { type: "scatter", mode: "lines", x: range(n), y: z.map((_, i) => (i >= tau ? s.d : 0)), name: "true mean", line: { color: t.ink, width: 1.3, dash: "dot", shape: "hv" } },
      { type: "scatter", mode: "lines", x: range(n), y: W, yaxis: "y2", name: "walk W_t = \u03a3(z \u2212 k)", line: { color: t.s[6], width: 1.2 } },
      { type: "scatter", mode: "lines", x: range(n), y: Wmin, yaxis: "y2", name: "running minimum", line: { color: t.s[6], width: 1, dash: "dot" } },
      { type: "scatter", mode: "lines", x: range(n), y: r.upper, yaxis: "y3", name: "C\u207a (up)", line: { color: t.s[0], width: 1.4 } },
      { type: "scatter", mode: "lines", x: range(n), y: r.lower, yaxis: "y3", name: "C\u207b (down)", line: { color: t.s[1], width: 1.2 } },
      { type: "scatter", mode: "markers", x: r.alarms, y: r.alarms.map((a) => r.statistic[a]), yaxis: "y3", name: "alarm", marker: { color: t.alarm, size: 7, symbol: "triangle-up" } }],
    layout: { xaxis: { anchor: "y3", title: { text: "t (change at 100)" } }, yaxis: { domain: [0.7, 1], title: { text: "z" } }, yaxis2: { domain: [0.37, 0.64], anchor: "x", title: { text: "W" } },
      yaxis3: { domain: [0, 0.31], anchor: "x", title: { text: "C" }, rangemode: "tozero" }, shapes: [hline(s.h, t.alarm, "dash", "y3")], margin: { t: 48 } } }));
  };
  setTimeout(draw);
  return [P("Each observation adds its log-likelihood ratio to a running score that is never allowed below zero; an alarm sounds when the score climbs above \\(h\\). Equivalently the statistic is the height of the random walk \\(W_t\\) above its running minimum, and the change-time estimate is the step after the walk last touched that minimum."),
    eq(String.raw`S_t = \max(0,\, S_{t-1} + s_t), \qquad S_0 = 0, \qquad \text{alarm when } S_t \ge h, \qquad S_t = W_t - \min_{j \le t} W_j`),
    P("For a Gaussian mean shift of \\(\\delta\\) standard deviations, dividing by \\(\\delta\\) gives the tabular two-sided form with reference value \\(k = \\delta/2\\):"),
    eq(String.raw`C^+_t = \max(0,\, C^+_{t-1} + z_t - k), \qquad C^-_t = \max(0,\, C^-_{t-1} - z_t - k)`),
    P("Average run lengths come from Brook and Evans\u2019 Markov chain: discretise \\([0, h)\\) into \\(m\\) states of width \\(w = 2h/(2m-1)\\) and solve for the expected absorption time; two arms combine as \\(1/\\text{ARL} = 1/\\text{ARL}^+ + 1/\\text{ARL}^-\\)."),
    eq(String.raw`Q_{ij} = \Phi\big((j+\tfrac12)w - c_i + k - \mu\big) - \Phi\big((j-\tfrac12)w - c_i + k - \mu\big), \qquad (I - Q)N = \mathbf 1, \qquad \text{ARL} = N_0`),
    P("With unknown parameters, Hawkins\u2019 self-starting transform turns each new observation into an exactly standard normal score using only the past, so the same ARL formulas apply:"),
    eq(String.raw`T_{n+1} = \frac{x_{n+1} - \bar x_n}{s_n\sqrt{1 + 1/n}} \sim t_{n-1}, \qquad u_{n+1} = \Phi^{-1}\big(F_{t_{n-1}}(T_{n+1})\big)`),
    fig(h("div", { class: "sliders" }, slider("reference value k", 0.05, 1.5, 0.05, s.k, (v) => fix(v, 2), (v) => { s.k = v; draw(); }), slider("threshold h", 0.5, 10, 0.1, s.h, (v) => fix(v, 1), (v) => { s.h = v; draw(); }),
      slider("shift \u03b4 at t = 100 (sd)", 0, 3, 0.05, s.d, (v) => fix(v, 2), (v) => { s.d = v; draw(); })), read, el)];
}

// ------------------------------------------------------------------ 2. Page-Hinkley
function pageHinkley() {
  const s = { delta: 0.25, lam: 8 }, n = 300, tau = 150, el = h("div", { class: "chart" }), read = h("div", { class: "readout" });
  let z = null;
  const draw = () => {
    if (!z) { const R = F().rng(7); z = range(n, (t) => R.normal() + (t >= tau ? 1 : 0)); }
    const r = F().pageHinkley(z, s.delta, s.lam, 1, 30, "both");
    read.textContent = `alarms at t = ${r.alarms.join(", ") || "none"} (change at ${tau}, shift 1 sd)`;
    chart(el, (t) => ({ height: 300, data: [
      { type: "scatter", mode: "lines", x: range(n), y: z, name: "x_t", line: { color: t.ink2, width: 1 } },
      { type: "scatter", mode: "lines", x: range(n), y: r.up, yaxis: "y2", name: "m_T \u2212 M_T (up)", line: { color: t.s[0], width: 1.4 } },
      { type: "scatter", mode: "lines", x: range(n), y: r.down, yaxis: "y2", name: "down", line: { color: t.s[1], width: 1.2 } },
      { type: "scatter", mode: "markers", x: r.alarms, y: r.alarms.map((a) => r.statistic[a]), yaxis: "y2", name: "alarm", marker: { color: t.alarm, size: 7, symbol: "triangle-up" } }],
    layout: { xaxis: { anchor: "y2" }, yaxis: { domain: [0.55, 1] }, yaxis2: { domain: [0, 0.45], anchor: "x", rangemode: "tozero" }, shapes: [hline(s.lam, t.alarm, "dash", "y2")], margin: { t: 40 } } }));
  };
  setTimeout(draw);
  return [P("Page-Hinkley replaces the unknown pre-change mean with the running mean and subtracts a tolerance \\(\\delta\\) from every step, so the cumulative sum drifts down while nothing changes and climbs after an upward shift larger than \\(\\delta\\). The running mean keeps absorbing post-change data, so the post-change drift fades: a change found late may not be found at all. The statistics restart after an alarm."),
    eq(String.raw`m_T = \alpha\, m_{T-1} + \big(x_T - \bar x_T - \delta\big), \qquad M_T = \min_{t \le T} m_t, \qquad \text{alarm when } m_T - M_T > \lambda`),
    fig(h("div", { class: "sliders" }, slider("tolerance \u03b4", 0, 1.5, 0.05, s.delta, (v) => fix(v, 2), (v) => { s.delta = v; draw(); }), slider("threshold \u03bb", 1, 40, 0.5, s.lam, (v) => fix(v, 1), (v) => { s.lam = v; draw(); })), read, el)];
}

// ------------------------------------------------------------------ 3. SPRT
function sprt() {
  const s = { alpha: 0.05, beta: 0.1, theta: 0.5 }, mu0 = 0, mu1 = 1, sig = 1;
  const elP = h("div", { class: "chart" }), elOC = h("div", { class: "chart" }), elASN = h("div", { class: "chart" }), read = h("div", { class: "readout" });
  const run = (R, theta, a, b, keep) => { let L = 0, n = 0; const path = keep ? [0] : null;
    while (L < a && L > b && n < 1000) { const x = theta + sig * R.normal(); L += (mu1 - mu0) / (sig * sig) * (x - 0.5 * (mu0 + mu1)); n++; if (keep) path.push(L); }
    return { path, n, h1: L >= a }; };
  const draw = () => {
    const a = Math.log((1 - s.beta) / s.alpha), b = Math.log(s.beta / (1 - s.alpha)), R = F().rng(99);
    const paths = range(30, () => run(R, s.theta, a, b, true));
    const sims = range(2000, () => run(R, s.theta, a, b, false)), ocEmp = sims.filter((r) => !r.h1).length / sims.length, asnEmp = sims.reduce((q, r) => q + r.n, 0) / sims.length;
    const w = F().waldOcAsn(s.theta, mu0, mu1, sig, s.alpha, s.beta);
    read.textContent = `a = ${fix(a, 3)}, b = ${fix(b, 3)} \u00b7 at \u03b8 = ${fix(s.theta, 2)}: Wald OC = ${fix(w.oc, 3)}, ASN = ${fix(w.asn, 2)} \u00b7 simulated (2,000 paths): P(accept H0) = ${fix(ocEmp, 3)}, mean N = ${fix(asnEmp, 2)} (Wald’s formulas ignore the overshoot over the boundary, so simulated sample sizes run larger)`;
    chart(elP, (t) => ({ height: 300, data: paths.map((p, i) => ({ type: "scatter", mode: "lines", x: range(p.path.length), y: p.path, showlegend: i === 0 || (i === paths.findIndex((q) => q.h1 !== paths[0].h1)),
      legendgroup: p.h1 ? "h1" : "h0", name: p.h1 ? "accepts H1" : "accepts H0", line: { color: alpha(p.h1 ? t.s[0] : t.s[1], 0.7), width: 1 }, hoverinfo: "skip" })),
    layout: { shapes: [hline(a, t.ink, "dash"), hline(b, t.ink, "dash")], xaxis: { title: { text: "n" } }, yaxis: { title: { text: "\u039b\u2099" } }, margin: { t: 40 } } }));
    const th = range(81, (i) => -0.5 + i * 0.025), cur = th.map((x) => F().waldOcAsn(x, mu0, mu1, sig, s.alpha, s.beta));
    const curve = (el, key, emp, ytitle) => chart(el, (t) => ({ height: 240, data: [
      { type: "scatter", mode: "lines", x: th, y: cur.map((c) => c[key]), name: "Wald approximation", line: { color: t.s[0], width: 1.8 } },
      { type: "scatter", mode: "markers", x: [s.theta], y: [emp], name: "simulated", marker: { color: t.s[1], size: 9, line: { color: t.surface, width: 1.5 } } }],
    layout: { xaxis: { title: { text: "true mean \u03b8" } }, yaxis: { title: { text: ytitle }, rangemode: "tozero" }, margin: { t: 34 } } }));
    curve(elOC, "oc", ocEmp, "P(accept H0)"); curve(elASN, "asn", asnEmp, "expected sample size");
  };
  setTimeout(draw);
  return [P("A sequential probability ratio test adds log-likelihood ratios until the sum leaves \\((b, a)\\). Wald\u2019s boundaries guarantee error rates at most \\(\\alpha\\) and \\(\\beta\\); because the sum overshoots the boundary, the realised rates are a little lower. No test with the same error rates needs fewer observations on average under either hypothesis."),
    eq(String.raw`a = \log\frac{1-\beta}{\alpha}, \qquad b = \log\frac{\beta}{1-\alpha}, \qquad \text{OC}(\theta) = \frac{e^{a h} - 1}{e^{a h} - e^{b h}}, \qquad h(\theta) = \frac{\mu_0 + \mu_1 - 2\theta}{\mu_1 - \mu_0}`),
    eq(String.raw`\text{ASN}(\theta) = \frac{\text{OC}\, b + (1 - \text{OC})\, a}{c\,(\theta - m)}, \qquad c = \frac{\mu_1 - \mu_0}{\sigma^2}, \quad m = \frac{\mu_0 + \mu_1}{2}`),
    P("A detector must keep watching. Restarting an SPRT whenever the evidence falls to zero is CUSUM; summing over candidate change times instead of maximising gives Shiryaev-Roberts, and a geometric prior on the change time gives Shiryaev\u2019s posterior probability:"),
    eq(String.raw`R_n = (1 + R_{n-1})\, L_n = \sum_{k \le n} \prod_{i=k}^{n} L_i, \qquad \pi_n = \frac{q L_n}{q L_n + (1 - q)}, \quad q = \pi_{n-1} + (1 - \pi_{n-1})\rho`),
    fig(h("div", { class: "sliders" }, slider("\u03b1 (false H1)", 0.001, 0.2, 0.001, s.alpha, (v) => fix(v, 3), (v) => { s.alpha = v; draw(); }),
      slider("\u03b2 (false H0)", 0.001, 0.2, 0.001, s.beta, (v) => fix(v, 3), (v) => { s.beta = v; draw(); }), slider("true mean \u03b8 (H0: 0, H1: 1)", -0.5, 1.5, 0.05, s.theta, (v) => fix(v, 2), (v) => { s.theta = v; draw(); })),
    read, elP, h("div", { class: "g2" }, elOC, elASN))];
}

// ------------------------------------------------------------------ 4. BOCPD
function bocpd() {
  const s = { lam: 50 }, el = h("div", { class: "chart" }), read = h("div", { class: "readout" });
  let x = null, grid = null;
  const model = () => F().nigModel(0, 0.05, 2, 1);
  const draw = () => {
    if (!x) {
      const R = F().rng(2024);
      x = range(150, (t) => (t < 60 ? R.normal() : t < 110 ? 2.5 + R.normal() : 0.5 + 0.4 * R.normal()));
      grid = [5, 10, 20, 35, 50, 75, 100, 150, 250, 500, 1000].map((l) => [l, F().bocpd(x, model(), l, { window: 5 }).logEvidence]);
    }
    const r = F().bocpd(x, model(), s.lam, { window: 5, storeRl: true, storeMax: 150 });
    const best = grid.reduce((b, g) => (g[1] > b[1] ? g : b));
    read.textContent = `log evidence log p(x) at \u03bb = ${num(s.lam, 3)}: ${fix(r.logEvidence, 2)} \u00b7 best on the grid: \u03bb = ${best[0]} (${fix(best[1], 2)}) \u2013 type-II maximum likelihood, as used to choose the hazard on training data. True changes at t = 60 (mean) and 110 (mean and variance).`;
    chart(el, (t) => ({ height: 430, data: [
      { type: "scatter", mode: "lines", x: range(150), y: x, name: "x_t", line: { color: t.ink2, width: 1 } },
      { type: "heatmap", x: range(150), y: range(151), z: range(151, (rr) => r.rl.map((row) => row[rr])), yaxis: "y2", colorscale: seqScale(t), zmin: 0, zmax: 1, showscale: false, name: "P(r_t | x_1:t)", hovertemplate: "t %{x}<br>run length %{y}<br>P = %{z:.3f}<extra></extra>" },
      { type: "scatter", mode: "lines", x: range(150), y: r.mapRl, yaxis: "y2", name: "MAP run length", line: { color: t.alarm, width: 1.2 } },
      { type: "scatter", mode: "lines", x: range(150), y: r.recent, yaxis: "y3", name: "P(r_t < 5)", line: { color: t.online, width: 1.4 } }],
    layout: { xaxis: { anchor: "y3" }, yaxis: { domain: [0.74, 1] }, yaxis2: { domain: [0.24, 0.69], anchor: "x", title: { text: "run length" } }, yaxis3: { domain: [0, 0.18], anchor: "x", range: [0, 1.02] }, margin: { t: 40 } } }));
  };
  setTimeout(draw);
  return [P("BOCPD keeps a full distribution over how long the current regime has lasted. At each step every candidate regime either grows by one or ends; the data reweight the candidates by how well each regime\u2019s conjugate model predicted them. A change shows up as mass falling from long run lengths to zero. The alarm statistic is the probability that a regime began within the last \\(w\\) observations."),
    eq(String.raw`P(r_t = r_{t-1}+1,\, x_{1:t}) = P(r_{t-1},\, x_{1:t-1})\,(1 - H)\; p\big(x_t \mid x^{(r_{t-1}+1)}\big)`),
    eq(String.raw`P(r_t = 0,\, x_{1:t}) = \Big[\sum_{r_{t-1}} P(r_{t-1},\, x_{1:t-1})\, H\Big]\; p_0(x_t), \qquad H = 1/\lambda`),
    P("With a Normal-Inverse-Gamma prior the predictive is a Student-t, whose heavy tails make one unusual point less likely to start a regime than a Gaussian plug-in would:"),
    eq(String.raw`p(x \mid \mu, \kappa, \alpha, \beta) = t_{2\alpha}\Big(x;\ \mu,\ \frac{\beta(\kappa+1)}{\alpha\kappa}\Big), \qquad \log p(x_{1:T}) = \sum_t \log p(x_t \mid x_{1:t-1})`),
    fig(h("div", { class: "sliders" }, slider("expected regime length \u03bb = 1/H (log scale)", Math.log10(3), 3, 0.01, Math.log10(s.lam), (v) => num(10 ** v, 3), (v) => { s.lam = 10 ** v; draw(); })), read, el)];
}

// ------------------------------------------------------------------ 5. likelihood-ratio tests
function lrt() {
  const s = { d: 0.8 }, n = 120, tau = 70, el = h("div", { class: "chart" }), read = h("div", { class: "readout" });
  let base = null, crit = null, nullMax = null;
  const trim = [Math.ceil(0.15 * n), Math.floor(0.85 * n)];
  const profile = (x) => { const S = [0]; x.forEach((v, i) => S.push(S[i] + v)); return range(n - 1, (i) => { const k = i + 1, m1 = S[k] / k, m2 = (S[n] - S[k]) / (n - k); return k * (n - k) / n * (m1 - m2) ** 2; }); };
  const draw = () => {
    if (!base) {
      const R = F().rng(5); base = range(n, () => R.normal());
      nullMax = range(500, () => { const z = range(n, () => R.normal()), p = profile(z); let m = 0; for (let k = trim[0]; k <= trim[1]; k++) m = Math.max(m, p[k - 1]); return m; }).sort((a, b) => a - b);
      crit = nullMax[Math.floor(0.95 * nullMax.length)];
    }
    const x = base.map((v, t) => v + (t >= tau ? s.d : 0)), p = profile(x);
    let best = trim[0]; for (let k = trim[0]; k <= trim[1]; k++) if (p[k - 1] > p[best - 1]) best = k;
    const chi = F().normPpf(0.975) ** 2, pv = nullMax.filter((m) => m >= p[best - 1]).length / nullMax.length;
    const m1 = x.slice(0, best).reduce((a, v) => a + v, 0) / best, m2 = x.slice(best).reduce((a, v) => a + v, 0) / (n - best);
    read.textContent = `max 2 log \u039b over the trimmed range = ${fix(p[best - 1], 2)} at \u03c4 = ${best} (true ${tau}) \u00b7 Monte Carlo p = ${pv < 0.002 ? "<0.002" : fix(pv, 3)} \u00b7 critical values: \u03c7\u00b2\u2081 95% = ${fix(chi, 2)} (wrong for a maximum), simulated 5% for the trimmed maximum = ${fix(crit, 2)}`;
    chart(el, (t) => ({ height: 400, data: [
      { type: "scatter", mode: "lines", x: range(n), y: x, name: "x_t", line: { color: t.ink2, width: 1 } },
      { type: "scatter", mode: "lines", x: [0, best, best, n - 1], y: [m1, m1, m2, m2], name: "fitted means at \u03c4\u0302", line: { color: t.online, width: 1.6, shape: "hv" } },
      { type: "scatter", mode: "lines", x: range(n - 1, (i) => i + 1), y: p, yaxis: "y2", name: "2 log \u039b(\u03c4)", line: { color: t.s[0], width: 1.6 } }],
    layout: { xaxis: { anchor: "y2", title: { text: "\u03c4" } }, yaxis: { domain: [0.6, 1] }, yaxis2: { domain: [0, 0.52], anchor: "x", rangemode: "tozero" },
      shapes: [hline(chi, t.muted, "dot", "y2"), hline(crit, t.alarm, "dash", "y2"),
        { type: "rect", xref: "x", yref: "paper", x0: 0, x1: trim[0], y0: 0, y1: 0.52, fillcolor: alpha(t.muted, 0.12), line: { width: 0 } },
        { type: "rect", xref: "x", yref: "paper", x0: trim[1], x1: n - 1, y0: 0, y1: 0.52, fillcolor: alpha(t.muted, 0.12), line: { width: 0 } }], margin: { t: 40 } } }));
  };
  setTimeout(draw);
  return [P("For one change in a Gaussian mean with known \\(\\sigma\\), the log-likelihood ratio of \u201cchange after \\(\\tau\\)\u201d against \u201cno change\u201d is the between-group sum of squares, computed for every \\(\\tau\\) from cumulative sums. Its maximum is not \\(\\chi^2_1\\): under no change the profile converges to a weighted squared Brownian bridge, whose supremum is infinite without trimming. The shaded ends are trimmed (15%)."),
    eq(String.raw`2\log\Lambda(\tau) = \frac{\tau(n - \tau)}{n}\,\frac{(\bar x_1 - \bar x_2)^2}{\sigma^2}, \qquad 2\log\Lambda(un) \Rightarrow \frac{B(u)^2}{u(1-u)}`),
    P("Online, the window-limited GLR maximises over both the change time and the post-change mean, which is why it needs no design shift:"),
    eq(String.raw`g_t = \max_{t - W \le k < t} \frac{(S_t - S_k)^2}{2(t - k)}, \qquad S_t = \sum_{i \le t} z_i`),
    fig(h("div", { class: "sliders" }, slider("shift at \u03c4 = 70 (sd)", 0, 2, 0.05, s.d, (v) => fix(v, 2), (v) => { s.d = v; draw(); })), read, el,
      h("p", { class: "note" }, "Dotted: the \u03c7\u00b2\u2081 95% point. Dashed red: the 95th percentile of the trimmed maximum over 500 simulated no-change series of the same length, computed in your browser."))];
}

// ------------------------------------------------------------------ 6. PELT
function pelt() {
  const s = { mult: 1 }, n = 400, cps = [100, 180, 300], el = h("div", { class: "chart" }), elC = h("div", { class: "chart" }), read = h("div", { class: "readout" });
  let x = null;
  const draw = () => {
    if (!x) { const R = F().rng(31); x = range(n, (t) => (t < 100 ? R.normal() : t < 180 ? 1.5 + R.normal() : t < 300 ? 0.5 + 2 * R.normal() : -1 + 0.5 * R.normal())); }
    const cost = F().makeCost(x, "meanvar", { add: 1e-4 }), pen = s.mult * F().bicPenalty(n, 2), t0 = performance.now(), r = F().pelt(cost, pen, 5), ms = performance.now() - t0;
    const b = [0, ...r.changepoints, n], xs = [], ys = [];
    for (let j = 0; j + 1 < b.length; j++) { const seg = x.slice(b[j], b[j + 1]); xs.push(b[j]); ys.push(seg.reduce((a, v) => a + v, 0) / seg.length); }
    xs.push(n - 1); ys.push(ys[ys.length - 1]);
    read.textContent = `penalty \u03b2 = ${fix(pen, 2)} (${fix(s.mult, 2)} \u00d7 BIC) \u00b7 ${r.changepoints.length} change(s) at ${r.changepoints.join(", ") || "\u2013"} (true: ${cps.join(", ")}) \u00b7 largest candidate set ${Math.max(...r.candidates)} of up to ${n} \u00b7 ${fix(ms, 1)} ms`;
    chart(el, (t) => ({ height: 260, data: [{ type: "scatter", mode: "lines", x: range(n), y: x, name: "x_t", line: { color: t.ink2, width: 1 } },
      { type: "scatter", mode: "lines", x: xs, y: ys, name: "segment means (PELT)", line: { color: t.hind, width: 1.8, shape: "hv" } }],
    layout: { shapes: cps.map((c) => ({ type: "line", xref: "x", yref: "paper", x0: c, x1: c, y0: 0, y1: 1, line: { color: alpha(t.ink, 0.4), dash: "dot", width: 1 } })), margin: { t: 34 } } }));
    chart(elC, (t) => ({ height: 220, data: [{ type: "scatter", mode: "lines", x: range(n + 1), y: range(n + 1), name: "optimal partitioning (no pruning)", line: { color: t.muted, dash: "dash", width: 1 } },
      { type: "scatter", mode: "lines", x: range(n + 1), y: r.candidates, name: "PELT candidate set |R_t|", line: { color: t.s[0], width: 1.6 } }],
    layout: { xaxis: { title: { text: "t" } }, yaxis: { type: "log", title: { text: "candidates" } }, margin: { t: 34 } } }));
  };
  setTimeout(draw);
  return [P("Offline segmentation chooses all change points at once by minimising the total segment cost plus a price \\(\\beta\\) per change. Optimal partitioning solves this exactly by dynamic programming; PELT deletes candidates that can never again be the last change, which keeps the answer exact while the candidate set collapses at every change (lower panel)."),
    eq(String.raw`F(t) = \min_{0 \le s < t}\big[F(s) + \mathcal C(x_{s+1:t}) + \beta\big], \qquad F(0) = -\beta`),
    eq(String.raw`F(s) + \mathcal C(x_{s+1:t}) + K \ge F(t) \;\Rightarrow\; s \text{ is never the last change before any } T > t, \qquad \beta_{\text{BIC}} = (p+1)\log n`),
    P("The cost here is the Gaussian mean-and-variance cost \\(n_s \\log \\hat\\sigma^2_s\\). PELT uses all the data, including observations after each change: right for hindsight, wrong for \u201cwould I have known at the time\u201d."),
    fig(h("div", { class: "sliders" }, slider("penalty multiplier \u00d7 BIC (log scale)", -1, 1.3, 0.01, 0, (v) => fix(10 ** v, 2), (v) => { s.mult = 10 ** v; draw(); })), read, el, elC)];
}

// ------------------------------------------------------------------ 7. Fearnhead
function fearnhead() {
  return [P("Looking back at a finished history, the smoothed question is where the changes are given all the data. For the same product-partition model as BOCPD there is an exact \\(O(n^2)\\) answer: closed-form segment marginal likelihoods \\(P(a,b)\\), a backward recursion and a forward recursion. The monitor\u2019s hindsight bars and step lines are this posterior and its MAP segmentation; BOCPD (filtering) and this recursion (smoothing) give the same evidence \\(\\log p(x)\\)."),
    eq(String.raw`Q(a) = \sum_{b=a+1}^{n-1} P(a, b)\, g(b - a)\, Q(b) \;+\; P(a, n)\, S(n - a), \qquad Q(n) = 1, \qquad p(x) = Q(0)`),
    eq(String.raw`F(b) = \sum_{a<b} F(a)\, P(a, b)\, g(b-a), \qquad P(\text{a regime starts at } i \mid x) = \frac{F(i)\, Q(i)}{Q(0)}`),
    eq(String.raw`\log P(a,b) = \log\Gamma(\alpha_n) - \log\Gamma(\alpha_0) + \alpha_0\log\beta_0 - \alpha_n\log\beta_n + \tfrac12\log\frac{\kappa_0}{\kappa_n} - \frac n2\log 2\pi`),
    P(h("span", { class: "muted" }, "No live figure here: the Monitor tab shows the Fearnhead posterior for every public series, labelled hindsight."))];
}

// ------------------------------------------------------------------ 8. HSMM durations
function hsmm() {
  const s = { mean: 60, r: 20 }, elP = h("div", { class: "chart" }), elH = h("div", { class: "chart" }), read = h("div", { class: "readout" });
  const draw = () => {
    const m = s.mean, r = s.r, D = Math.ceil(3 * m), d = range(D, (i) => i + 1), lg = F().lgamma;
    const p = 1 / m, q = r / (r + m - 1);
    const geo = d.map((k) => p * (1 - p) ** (k - 1));
    const nb = d.map((k) => Math.exp(lg(k - 1 + r) - lg(r) - lg(k) + r * Math.log(q) + (k - 1) * Math.log1p(-q)));
    const haz = (pmf) => { let surv = 1; return pmf.map((v) => { const hz = surv > 1e-12 ? v / surv : NaN; surv -= v; return hz; }); };
    const sd = Math.sqrt(r * (1 - q)) / q;
    read.textContent = `mean duration ${fix(m, 0)} for both \u00b7 sd: geometric ${fix(Math.sqrt(1 - p) / p, 1)}, negative binomial ${fix(sd, 1)} \u00b7 mode: geometric 1, negative binomial ${d[nb.indexOf(Math.max(...nb))]}`;
    const mk = (el, a, b, yt, ylog) => chart(el, (t) => ({ height: 250, data: [
      { type: "scatter", mode: "lines", x: d, y: a, name: "geometric (HMM)", line: { color: t.s[1], width: 1.8 } },
      { type: "scatter", mode: "lines", x: d, y: b, name: "negative binomial (HSMM)", line: { color: t.s[0], width: 1.8 } }],
    layout: { xaxis: { title: { text: "duration d" } }, yaxis: { title: { text: yt }, type: ylog ? "log" : "linear" }, margin: { t: 34 } } }));
    mk(elP, geo, nb, "P(duration = d)", false); mk(elH, haz(geo), haz(nb), "hazard P(leave | lasted d)", true);
  };
  setTimeout(draw);
  return [P("An HMM\u2019s time in a state is geometric: the most likely duration is always one step and the chance of leaving never depends on how long the state has lasted. A hidden semi-Markov model draws an explicit duration on entering a state. With geometric durations it reduces exactly to an HMM; with a negative binomial, regimes have a typical length and the hazard rises with age."),
    eq(String.raw`P_{\text{HMM}}(d) = (1 - p_{kk})\, p_{kk}^{\,d-1}, \qquad P_{\text{NB}}(d) = \frac{\Gamma(d - 1 + r)}{\Gamma(r)\,(d-1)!}\, q^{r} (1-q)^{d-1}, \quad d \ge 1`),
    eq(String.raw`\alpha_e(k) = \operatorname{logsum}_{d=1}^{\min(D,\, e+1)}\big[\varepsilon_{e-d+1}(k) + \log p_k(d) + E_k(e-d+1, e)\big], \qquad \varepsilon_{e+1}(k) = \operatorname{logsum}_j\big[\alpha_e(j) + \log A_{jk}\big]`),
    P("The last segment is censored: at the end of the data it is only known to have lasted at least \\(d\\) steps, so its probability is the survival \\(S_k(d)\\), not the pmf; forgetting this biases the likelihood and the duration estimates."),
    eq(String.raw`\log P(x) = \operatorname{logsum}_{k,d}\big[\varepsilon_{T-d}(k) + \log S_k(d) + E_k(T-d,\, T-1)\big]`),
    fig(h("div", { class: "sliders" }, slider("mean duration", 5, 120, 1, s.mean, (v) => fix(v, 0), (v) => { s.mean = v; draw(); }),
      slider("negative-binomial size r (small = dispersed)", 0.3, 60, 0.1, s.r, (v) => fix(v, 1), (v) => { s.r = v; draw(); })), read, h("div", { class: "g2" }, elP, elH))];
}
