// Seeded synthetic data (FTM.rng) and the standardisation used by the lab, the stream and the maths figures.
export function noiseGen(R, kind) {
  let prev = 0;
  switch (kind) {
    case "t3": return () => R.studentT(3) / Math.sqrt(3);                       // unit variance
    case "outliers": return () => R.normal() + (R.u() < 0.01 ? (R.u() < 0.5 ? -6 : 6) : 0);
    case "ar1": return () => (prev = 0.5 * prev + Math.sqrt(0.75) * R.normal()); // stationary variance 1
    default: return () => R.normal();
  }
}
export const NOISE = [["gaussian", "Gaussian"], ["t3", "Student-t(3)"], ["outliers", "1% outliers (6 sd)"], ["ar1", "AR(1) φ = 0.5"]];

/** Piecewise-constant mean (shifts in sd units) or scale (variance ratios) with the chosen noise. */
export function simulate({ n, cps, shifts, noise = "gaussian", seed = 1, kind = "mean" }) {
  const R = window.FTM.rng(seed), e = noiseGen(R, noise);
  const pairs = cps.map((c, i) => [Math.round(c), shifts[i] ?? shifts[shifts.length - 1] ?? 1]).filter(([c]) => c > 0 && c < n).sort((a, b) => a[0] - b[0]);
  const x = new Array(n), level = new Array(n), sd = new Array(n);
  let mu = 0, s = 1, j = 0;
  for (let t = 0; t < n; t++) {
    while (j < pairs.length && pairs[j][0] === t) { if (kind === "mean") mu += pairs[j][1]; else s *= Math.max(pairs[j][1], 1e-3); j++; }
    level[t] = mu; sd[t] = s; x[t] = mu + s * e();
  }
  return { x, level, sd, cps: pairs.map((p) => p[0]) };
}

/** Centre and scale with the median and the robust scale (MAD of first differences) of a training window. */
export function standardise(x, nTrain) {
  const F = window.FTM, tr = x.slice(0, Math.min(x.length, Math.max(5, nTrain)));
  const m = F.median(tr);
  let s = F.robustScale(tr);
  if (!(s > 0)) s = F.std(tr) || 1;
  return { z: x.map((v) => (v - m) / s), m, s, n: tr.length };
}
