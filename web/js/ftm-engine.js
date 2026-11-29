/* Financial Time Machine - browser engine.
 * A line-by-line port of the Python detectors in src/ftm/detectors (same formulas, same pruning rule, same alarm
 * rules), so the terminal can recompute everything when a control changes. web/test/parity.js checks it against
 * golden values written by scripts/export_web.py.
 * Exposes globalThis.FTM.
 */
(function (root) {
  "use strict";
  const LOG_2PI = Math.log(2 * Math.PI);
  const LN_SQRT_PI = 0.5 * Math.log(Math.PI);

  // ------------------------------------------------------------------ special functions
  const LANCZOS = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313,
    -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
  function lgamma(x) {
    if (x < 0.5) return Math.log(Math.PI / Math.abs(Math.sin(Math.PI * x))) - lgamma(1 - x);
    x -= 1;
    let a = LANCZOS[0];
    const t = x + 7.5;
    for (let i = 1; i < 9; i++) a += LANCZOS[i] / (x + i);
    return 0.5 * LOG_2PI + (x + 0.5) * Math.log(t) - t + Math.log(a);
  }
  function logsumexp(arr) {
    let m = -Infinity;
    for (const v of arr) if (v > m) m = v;
    if (!isFinite(m)) return m;
    let s = 0;
    for (const v of arr) s += Math.exp(v - m);
    return m + Math.log(s);
  }
  function studentTLogpdf(x, df, loc, scale2) {
    const z2 = (x - loc) * (x - loc) / scale2;
    return lgamma(0.5 * (df + 1)) - lgamma(0.5 * df) - 0.5 * Math.log(df * Math.PI * scale2) - 0.5 * (df + 1) * Math.log1p(z2 / df);
  }
  // regularised incomplete beta I_x(a, b) (continued fraction, modified Lentz)
  function betacf(a, b, x) {
    const FPMIN = 1e-300, EPS = 1e-16;
    let qab = a + b, qap = a + 1, qam = a - 1, c = 1, d = 1 - qab * x / qap;
    if (Math.abs(d) < FPMIN) d = FPMIN;
    d = 1 / d;
    let h = d;
    for (let m = 1; m <= 500; m++) {
      const m2 = 2 * m;
      let aa = m * (b - m) * x / ((qam + m2) * (a + m2));
      d = 1 + aa * d; if (Math.abs(d) < FPMIN) d = FPMIN;
      c = 1 + aa / c; if (Math.abs(c) < FPMIN) c = FPMIN;
      d = 1 / d; h *= d * c;
      aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
      d = 1 + aa * d; if (Math.abs(d) < FPMIN) d = FPMIN;
      c = 1 + aa / c; if (Math.abs(c) < FPMIN) c = FPMIN;
      d = 1 / d;
      const del = d * c;
      h *= del;
      if (Math.abs(del - 1) < EPS) break;
    }
    return h;
  }
  function betai(a, b, x) {
    if (x <= 0) return 0;
    if (x >= 1) return 1;
    const bt = Math.exp(lgamma(a + b) - lgamma(a) - lgamma(b) + a * Math.log(x) + b * Math.log1p(-x));
    if (x < (a + 1) / (a + b + 2)) return bt * betacf(a, b, x) / a;
    return 1 - bt * betacf(b, a, 1 - x) / b;
  }
  function studentTCdf(t, df) {
    const x = df / (df + t * t);
    const tail = 0.5 * betai(0.5 * df, 0.5, x);
    return t >= 0 ? 1 - tail : tail;
  }
  // upper incomplete gamma Q(a, x) -> erfc and the normal CDF
  function gammq(a, x) {
    if (x < 0 || a <= 0) return NaN;
    const gln = lgamma(a);
    if (x < a + 1) {
      let ap = a, sum = 1 / a, del = sum;
      for (let n = 0; n < 1000; n++) { ap += 1; del *= x / ap; sum += del; if (Math.abs(del) < Math.abs(sum) * 1e-16) break; }
      return 1 - sum * Math.exp(-x + a * Math.log(x) - gln);
    }
    let b = x + 1 - a, c = 1 / 1e-300, d = 1 / b, h = d;
    for (let i = 1; i < 1000; i++) {
      const an = -i * (i - a);
      b += 2;
      d = an * d + b; if (Math.abs(d) < 1e-300) d = 1e-300;
      c = b + an / c; if (Math.abs(c) < 1e-300) c = 1e-300;
      d = 1 / d;
      const del = d * c;
      h *= del;
      if (Math.abs(del - 1) < 1e-16) break;
    }
    return Math.exp(-x + a * Math.log(x) - gln) * h;
  }
  function erfc(x) { return x >= 0 ? gammq(0.5, x * x) : 2 - gammq(0.5, x * x); }
  function normCdf(x) { return 0.5 * erfc(-x / Math.SQRT2); }
  // Wichura (1988) AS241 PPND16: normal quantile to about 1e-16
  function normPpf(p) {
    const q = p - 0.5;
    let r, val;
    if (Math.abs(q) <= 0.425) {
      r = 0.180625 - q * q;
      val = q * (((((((r * 2509.0809287301226727 + 33430.575583588128105) * r + 67265.770927008700853) * r +
        45921.953931549871457) * r + 13731.693765509461125) * r + 1971.5909503065514427) * r + 133.14166789178437745) * r +
        3.387132872796366608) / (((((((r * 5226.495278852545925 + 28729.085735721942674) * r + 39307.89580009271061) * r +
        21213.794301586595867) * r + 5394.1960214247511077) * r + 687.1870074920579083) * r + 42.313330701600911252) * r + 1);
      return val;
    }
    r = q < 0 ? p : 1 - p;
    r = Math.sqrt(-Math.log(r));
    if (r <= 5) {
      r -= 1.6;
      val = (((((((r * 7.7454501427834140764e-4 + 0.0227238449892691845833) * r + 0.24178072517745061177) * r +
        1.27045825245236838258) * r + 3.64784832476320460504) * r + 5.7694972214606914055) * r + 4.6303378461565452959) * r +
        1.42343711074968357734) / (((((((r * 1.05075007164441684324e-9 + 5.475938084995344946e-4) * r +
        0.0151986665636164571966) * r + 0.14810397642748007459) * r + 0.68976733498510000455) * r + 1.6763848301838038494) * r +
        2.05319162663775882187) * r + 1);
    } else {
      r -= 5;
      val = (((((((r * 2.01033439929228813265e-7 + 2.71155556874348757815e-5) * r + 0.0012426609473880784386) * r +
        0.026532189526576123093) * r + 0.29656057182850489123) * r + 1.7848265399172913358) * r + 5.4637849111641143699) * r +
        6.6579046435011037772) / (((((((r * 2.04426310338993978564e-15 + 1.4215117583164458887e-7) * r +
        1.8463183175100546818e-5) * r + 7.868691311456132591e-4) * r + 0.0148753612908506148525) * r +
        0.13692988092273580531) * r + 0.59983220655588793769) * r + 1);
    }
    return q < 0 ? -val : val;
  }
  function median(a) { const s = a.slice().sort((x, y) => x - y); const n = s.length; return n % 2 ? s[(n - 1) / 2] : 0.5 * (s[n / 2 - 1] + s[n / 2]); }
  function mad(a) { const m = median(a); return 1.482602218505602 * median(a.map(v => Math.abs(v - m))); }
  function robustScale(a) {
    if (a.length < 3) return a.length > 1 ? std(a) : NaN;
    const d = []; for (let i = 1; i < a.length; i++) d.push(a[i] - a[i - 1]);
    let s = mad(d) / Math.SQRT2;
    if (!(s > 0)) s = std(a);
    return s;
  }
  function mean(a) { let s = 0; for (const v of a) s += v; return s / a.length; }
  function std(a, ddof = 0) { const m = mean(a); let s = 0; for (const v of a) s += (v - m) * (v - m); return Math.sqrt(s / (a.length - ddof)); }

  // ------------------------------------------------------------------ conjugate models
  function nigModel(mu0, kappa0, alpha0, beta0) {
    return {
      name: "normal_inverse_gamma",
      prior: () => ({ mu: [mu0], kappa: [kappa0], alpha: [alpha0], beta: [beta0] }),
      logpred: (s, x) => s.mu.map((m, i) => studentTLogpdf(x, 2 * s.alpha[i], m, s.beta[i] * (s.kappa[i] + 1) / (s.alpha[i] * s.kappa[i]))),
      update: (s, x) => ({
        mu: s.mu.map((m, i) => (s.kappa[i] * m + x) / (s.kappa[i] + 1)),
        kappa: s.kappa.map(k => k + 1),
        alpha: s.alpha.map(a => a + 0.5),
        beta: s.beta.map((b, i) => b + s.kappa[i] * (x - s.mu[i]) * (x - s.mu[i]) / (2 * (s.kappa[i] + 1))),
      }),
      moments: s => ({ mean: s.mu.slice(), var: s.alpha.map((a, i) => a > 1 ? s.beta[i] * (s.kappa[i] + 1) / (s.kappa[i] * (a - 1)) : Infinity) }),
      params: s => ({ mean: s.mu.slice(), var: s.alpha.map((a, i) => a > 1 ? s.beta[i] / (a - 1) : NaN) }),
    };
  }
  function zeroMeanIGModel(alpha0, beta0, m0 = 0) {
    return {
      name: "zero_mean_normal_ig",
      prior: () => ({ alpha: [alpha0], beta: [beta0] }),
      logpred: (s, x) => s.alpha.map((a, i) => studentTLogpdf(x, 2 * a, m0, s.beta[i] / a)),
      update: (s, x) => ({ alpha: s.alpha.map(a => a + 0.5), beta: s.beta.map(b => b + 0.5 * (x - m0) * (x - m0)) }),
      moments: s => ({ mean: s.alpha.map(() => m0), var: s.alpha.map((a, i) => a > 1 ? s.beta[i] / (a - 1) : Infinity) }),
      params: s => ({ var: s.alpha.map((a, i) => a > 1 ? s.beta[i] / (a - 1) : NaN) }),
    };
  }
  function concatStats(a, b) { const o = {}; for (const k in a) o[k] = a[k].concat(b[k]); return o; }
  function takeStats(s, idx) { const o = {}; for (const k in s) o[k] = idx.map(i => s[k][i]); return o; }

  // ------------------------------------------------------------------ BOCPD
  function bocpd(x, model, lam, opts = {}) {
    const window = opts.window ?? 5, threshold = opts.threshold ?? null, burnIn = opts.burnIn ?? 2 * window;
    const refractory = opts.refractory ?? window, storeMax = opts.storeMax ?? Math.min(x.length, 400);
    const pruneThr = opts.pruneThreshold ?? 1e-10, maxRuns = opts.maxRuns ?? null;
    const logH = Math.log(1 / lam), log1mH = Math.log1p(-1 / lam);
    const prior = model.prior();
    let rl = [], logpost = [], stats = null;
    const T = x.length;
    const out = { recent: new Array(T), cp: new Array(T), mapRl: new Array(T), meanRl: new Array(T), logPred: new Array(T),
      predMean: new Array(T), predVar: new Array(T), rl: opts.storeRl ? [] : null, params: {}, alarms: [], locations: [] };
    let lastAlarm = -1e12;
    for (let t = 0; t < T; t++) {
      // predictive moments before x_t
      const pm = model.moments(prior);
      if (t === 0) { out.predMean[t] = pm.mean[0]; out.predVar[t] = pm.var[0]; }
      else {
        const post = logpost.map(Math.exp);
        let wNew = 0; for (const p of post) wNew += p * Math.exp(logH);
        const mm = model.moments(stats);
        const means = [pm.mean[0]].concat(mm.mean), vars = [pm.var[0]].concat(mm.var);
        const ws = [wNew].concat(post.map(p => p * Math.exp(log1mH)));
        let m = 0, v = 0; for (let i = 0; i < ws.length; i++) { m += ws[i] * means[i]; v += ws[i] * (vars[i] + means[i] * means[i]); }
        out.predMean[t] = m; out.predVar[t] = Math.max(v - m * m, 0);
      }
      const xt = x[t];
      const lpNew = model.logpred(prior, xt)[0];
      let newLog, newRl, newStats;
      if (t === 0) { newLog = [lpNew]; newRl = [0]; newStats = model.update(prior, xt); }
      else {
        const lpCont = model.logpred(stats, xt);
        const growth = logpost.map((lp, i) => lp + log1mH + lpCont[i]);
        const cp = logsumexp(logpost.map(lp => lp + logH)) + lpNew;
        newLog = [cp].concat(growth);
        newRl = [0].concat(rl.map(r => r + 1));
        newStats = concatStats(model.update(prior, xt), model.update(stats, xt));
      }
      const lpred = logsumexp(newLog);
      let lpost = newLog.map(v => v - lpred);
      let keep = lpost.map(v => pruneThr > 0 ? v > Math.log(pruneThr) : true);
      let am = 0; for (let i = 1; i < lpost.length; i++) if (lpost[i] > lpost[am]) am = i;
      keep[am] = true;
      if (maxRuns !== null && keep.filter(Boolean).length > maxRuns) {
        const order = lpost.map((v, i) => i).sort((a, b) => lpost[b] - lpost[a]);
        keep = lpost.map(() => false); for (let i = 0; i < maxRuns; i++) keep[order[i]] = true;
      }
      if (!keep.every(Boolean)) {
        const idx = []; keep.forEach((k, i) => { if (k) idx.push(i); });
        lpost = idx.map(i => lpost[i]); newRl = idx.map(i => newRl[i]); newStats = takeStats(newStats, idx);
        const z = logsumexp(lpost); lpost = lpost.map(v => v - z);
      }
      rl = newRl; logpost = lpost; stats = newStats;
      const post = logpost.map(Math.exp);
      let cpP = 0, rec = 0, mr = 0, best = 0;
      for (let i = 0; i < rl.length; i++) {
        if (rl[i] === 0) cpP += post[i];
        if (rl[i] < window) rec += post[i];
        mr += rl[i] * post[i];
        if (post[i] > post[best]) best = i;
      }
      out.cp[t] = cpP; out.recent[t] = rec; out.mapRl[t] = rl[best]; out.meanRl[t] = mr; out.logPred[t] = lpred;
      const pr = model.params(stats);
      for (const k in pr) {
        let num = 0, den = 0;
        for (let i = 0; i < post.length; i++) if (isFinite(pr[k][i])) { num += post[i] * pr[k][i]; den += post[i]; }
        (out.params[k] = out.params[k] || new Array(T))[t] = den > 0 ? num / den : NaN;
      }
      if (out.rl) {
        const row = new Float32Array(storeMax + 1);
        for (let i = 0; i < rl.length; i++) row[rl[i] < storeMax ? rl[i] : storeMax] += post[i];
        out.rl.push(row);
      }
      if (threshold !== null && t >= burnIn && rec >= threshold && t - lastAlarm >= refractory) {
        let rHat = 0, bp = -1;
        for (let i = 0; i < rl.length; i++) if (rl[i] < window && post[i] > bp) { bp = post[i]; rHat = rl[i]; }
        out.alarms.push(t); out.locations.push(t - rHat); lastAlarm = t;
      }
    }
    out.logEvidence = out.logPred.reduce((a, b) => a + b, 0);
    return out;
  }

  // ------------------------------------------------------------------ CUSUM family
  function cusum(z, k = 0.5, h = 5, opts = {}) {
    const twoSided = opts.twoSided ?? true, restart = opts.restart ?? true, start = opts.start ?? 0;
    const T = z.length, up = new Array(T), lo = new Array(T), alarms = [], locations = [];
    let cu = 0, cl = 0, lzu = start - 1, lzl = start - 1;
    for (let t = 0; t < T; t++) {
      if (t < start || !isFinite(z[t])) { up[t] = cu; lo[t] = cl; continue; }
      cu = Math.max(0, cu + z[t] - k);
      cl = twoSided ? Math.max(0, cl - z[t] - k) : 0;
      if (cu === 0) lzu = t;
      if (cl === 0) lzl = t;
      up[t] = cu; lo[t] = cl;
      if (cu >= h || cl >= h) {
        alarms.push(t); locations.push((cu >= h ? lzu : lzl) + 1);
        if (restart) { cu = 0; cl = 0; lzu = t; lzl = t; }
      }
    }
    return { statistic: up.map((u, i) => Math.max(u, lo[i])), upper: up, lower: lo, alarms, locations };
  }
  function selfStartingTransform(x, minObs = 3) {
    const n = x.length, u = new Array(n).fill(NaN);
    if (n <= Math.max(minObs, 2)) return u;
    const x0 = x[0];
    let s1 = 0, s2 = 0;
    for (let t = 0; t < n; t++) {
      const c = x[t] - x0, np = t;
      if (np >= Math.max(minObs, 2)) {
        const m = s1 / np, v = Math.max((s2 - np * m * m) / (np - 1), 0), sd = Math.sqrt(v);
        if (sd > 0) {
          const Tn = (c - m) / sd / Math.sqrt(1 + 1 / np);
          const p = studentTCdf(Tn, np - 1);
          u[t] = normPpf(Math.min(Math.max(p, 1e-300), 1 - 1e-16));
        }
      }
      s1 += c; s2 += c * c;
    }
    return u;
  }
  function selfStartingCusum(x, k = 0.5, h = 5, minObs = 4, twoSided = true) {
    const T = x.length, stat = new Array(T).fill(NaN), alarms = [], locations = [];
    let segStart = 0, t = 0;
    while (t < T) {
      const u = selfStartingTransform(x.slice(segStart), minObs);
      let cu = 0, cl = 0, lzu = segStart - 1, lzl = segStart - 1, fired = false;
      for (let j = t - segStart; j < u.length; j++) {
        const tt = segStart + j;
        if (!isFinite(u[j])) { stat[tt] = NaN; continue; }
        cu = Math.max(0, cu + u[j] - k);
        cl = twoSided ? Math.max(0, cl - u[j] - k) : 0;
        if (cu === 0) lzu = tt;
        if (cl === 0) lzl = tt;
        stat[tt] = Math.max(cu, cl);
        if (cu >= h || cl >= h) {
          const c = (cu >= h ? lzu : lzl) + 1;
          alarms.push(tt); locations.push(c);
          segStart = Math.max(c, segStart + 1); t = tt + 1; fired = true; break;
        }
      }
      if (!fired) break;
    }
    return { statistic: stat, alarms, locations };
  }
  function pageHinkley(x, delta = 0.005, threshold = 50, alpha = 1, minInstances = 30, mode = "both") {
    const T = x.length, up = new Array(T), down = new Array(T), alarms = [];
    let n = 0, m = 0, su = 0, sd = 0, mu = Infinity, md = -Infinity, detected = false;
    for (let t = 0; t < T; t++) {
      if (detected) { n = 0; m = 0; su = 0; sd = 0; mu = Infinity; md = -Infinity; detected = false; }
      n += 1; m += (x[t] - m) / n;
      const dev = x[t] - m;
      su = alpha * su + dev - delta; sd = alpha * sd + dev + delta;
      mu = Math.min(mu, su); md = Math.max(md, sd);
      up[t] = su - mu; down[t] = md - sd;
      if (n >= minInstances) {
        detected = mode === "up" ? up[t] > threshold : mode === "down" ? down[t] > threshold : (up[t] > threshold || down[t] > threshold);
        if (detected) alarms.push(t);
      }
    }
    return { statistic: up.map((u, i) => mode === "both" ? Math.max(u, down[i]) : mode === "up" ? u : down[i]), up, down, alarms };
  }
  function glrMeanOnline(z, window = 100, threshold = 10, minPost = 1, restart = true) {
    const T = z.length, g = new Array(T).fill(NaN), alarms = [], locations = [];
    const S = [0]; for (let i = 0; i < T; i++) S.push(S[i] + (isFinite(z[i]) ? z[i] : 0));
    let origin = 0;
    for (let t = 0; t < T; t++) {
      const lo = Math.max(origin, t + 1 - window), hi = t + 1 - minPost;
      if (hi < lo) continue;
      let best = -Infinity, bk = lo;
      for (let k = lo; k <= hi; k++) { const m = t + 1 - k, v = (S[t + 1] - S[k]) ** 2 / (2 * m); if (v > best) { best = v; bk = k; } }
      g[t] = best;
      if (best >= threshold) { alarms.push(t); locations.push(bk); if (restart) origin = t + 1; }
    }
    return { statistic: g, alarms, locations };
  }
  function twoWindowMean(x, w = 10, W = 40, threshold = 4) {
    const T = x.length, s = new Array(T).fill(NaN);
    for (let t = w + W - 1; t < T; t++) {
      const ref = x.slice(t - w - W + 1, t - w + 1), cur = x.slice(t - w + 1, t + 1);
      const v = std(ref, 1) ** 2 / W + std(cur, 1) ** 2 / w;
      if (v > 0) s[t] = (mean(cur) - mean(ref)) / Math.sqrt(v);
    }
    const alarms = []; let last = -1e12;
    for (let t = 0; t < T; t++) if (isFinite(s[t]) && Math.abs(s[t]) >= threshold && t - last >= w) { alarms.push(t); last = t; }
    return { statistic: s, alarms, locations: alarms.map(a => Math.max(a - w + 1, 0)) };
  }

  // ------------------------------------------------------------------ PELT
  function makeCost(y, kind = "meanvar", opts = {}) {
    const n = y.length, c1 = [0], c2 = [0];
    for (let i = 0; i < n; i++) { c1.push(c1[i] + y[i]); c2.push(c2[i] + y[i] * y[i]); }
    if (kind === "mean") {
      const s2 = opts.sigma2 ?? 1;
      return { n, minSize: 1, nParams: 1, cost: (a, b) => { const m = b - a, s = c1[b] - c1[a]; return (c2[b] - c2[a] - s * s / m) / s2; } };
    }
    const eps = opts.eps ?? 1e-12, add = opts.add ?? 0;
    return { n, minSize: 2, nParams: 2, cost: (a, b) => {
      const m = b - a, s = c1[b] - c1[a];
      const v = Math.max((c2[b] - c2[a] - s * s / m) / m, 0) + add;
      return m * Math.log(Math.max(v, eps));
    } };
  }
  function pelt(cost, beta, minSize = null) {
    const n = cost.n, ms = Math.max(minSize ?? cost.minSize, cost.minSize);
    const F = new Array(n + 1).fill(Infinity); F[0] = -beta;
    const last = new Array(n + 1).fill(0);
    let R = [0];
    const candidates = new Array(n + 1).fill(0);
    for (let t = ms; t <= n; t++) {
      if (t - ms >= ms) R.push(t - ms);
      const elig = R.filter(s => t - s >= ms);
      candidates[t] = elig.length;
      let best = Infinity, arg = 0;
      const vals = elig.map(s => { const v = F[s] + cost.cost(s, t) + beta; if (v < best) { best = v; arg = s; } return v; });
      F[t] = best; last[t] = arg;
      R = elig.filter((s, i) => vals[i] - beta <= F[t]).concat(R.filter(s => t - s < ms));
    }
    const cps = []; let t = n;
    while (t > 0) { const s = last[t]; if (s > 0) cps.push(s); t = s; }
    return { changepoints: cps.reverse(), cost: F[n] + beta, candidates };
  }
  function bicPenalty(n, nParams) { return (nParams + 1) * Math.log(n); }

  // ------------------------------------------------------------------ ARL (Brook-Evans) and SPRT (Wald)
  function solve(A, b) {
    const n = b.length, M = A.map((r, i) => r.concat([b[i]]));
    for (let c = 0; c < n; c++) {
      let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
      [M[c], M[p]] = [M[p], M[c]];
      for (let r = c + 1; r < n; r++) { const f = M[r][c] / M[c][c]; if (f !== 0) for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k]; }
    }
    const x = new Array(n);
    for (let r = n - 1; r >= 0; r--) { let s = M[r][n]; for (let k = r + 1; k < n; k++) s -= M[r][k] * x[k]; x[r] = s / M[r][r]; }
    return x;
  }
  function arlBrookEvans(k, h, mu = 0, m = 150) {
    const w = 2 * h / (2 * m - 1), A = [];
    for (let i = 0; i < m; i++) {
      const row = [], drift = i * w - k + mu;
      for (let j = 0; j < m; j++) {
        const hi = (j + 0.5) * w - drift, lo = j === 0 ? -Infinity : (j - 0.5) * w - drift;
        row.push((i === j ? 1 : 0) - (normCdf(hi) - (lo === -Infinity ? 0 : normCdf(lo))));
      }
      A.push(row);
    }
    return solve(A, new Array(m).fill(1))[0];
  }
  function arlTwoSided(k, h, mu = 0, m = 150) { const a = arlBrookEvans(k, h, mu, m), b = arlBrookEvans(k, h, -mu, m); return 1 / (1 / a + 1 / b); }
  function waldOcAsn(theta, mu0, mu1, sigma, alpha, beta) {
    const a = Math.log((1 - beta) / alpha), b = Math.log(beta / (1 - alpha));
    const c = (mu1 - mu0) / (sigma * sigma), m = 0.5 * (mu0 + mu1);
    const h = (mu0 + mu1 - 2 * theta) / (mu1 - mu0), es = c * (theta - m);
    if (Math.abs(h) < 1e-8) { const oc = a / (a - b); return { oc, asn: -a * b / (c * c * sigma * sigma) }; }
    const oc = Math.expm1(a * h) / (Math.exp(a * h) - Math.exp(b * h));
    return { oc, asn: (oc * b + (1 - oc) * a) / es };
  }

  // ------------------------------------------------------------------ simulation (seeded)
  function rng(seed) {   // mulberry32 + Box-Muller
    let s = seed >>> 0, spare = null;
    const u = () => { s = (s + 0x6D2B79F5) >>> 0; let t = s; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    const normal = () => { if (spare !== null) { const v = spare; spare = null; return v; } let a, b, r; do { a = 2 * u() - 1; b = 2 * u() - 1; r = a * a + b * b; } while (r >= 1 || r === 0); const f = Math.sqrt(-2 * Math.log(r) / r); spare = b * f; return a * f; };
    const studentT = df => { let c = 0; for (let i = 0; i < df; i++) { const z = normal(); c += z * z; } return normal() / Math.sqrt(c / df); };
    return { u, normal, studentT };
  }

  // ------------------------------------------------------------------ evaluation
  function matchOnline(alarms, cps, n, maxDelay = null) {
    const a = alarms.slice().sort((x, y) => x - y), c = cps.slice().sort((x, y) => x - y), used = a.map(() => false), delays = [];
    let detected = 0;
    c.forEach((cp, i) => {
      let end = i + 1 < c.length ? c[i + 1] : n; if (maxDelay !== null) end = Math.min(end, cp + maxDelay);
      const j = a.findIndex((t, k) => !used[k] && t >= cp && t < end);
      if (j >= 0) { used[j] = true; detected++; delays.push(a[j] - cp); }
    });
    const tp = used.filter(Boolean).length;
    return { alarms: a.length, truePositives: tp, falseAlarms: a.length - tp, missed: c.length - detected,
      precision: a.length ? tp / a.length : NaN, recall: c.length ? detected / c.length : NaN, delays,
      meanDelay: delays.length ? mean(delays) : NaN };
  }

  root.FTM = { lgamma, logsumexp, studentTLogpdf, studentTCdf, betai, normCdf, normPpf, erfc, median, mad, robustScale, mean, std,
    nigModel, zeroMeanIGModel, bocpd, cusum, selfStartingTransform, selfStartingCusum, pageHinkley, glrMeanOnline,
    twoWindowMean, makeCost, pelt, bicPenalty, arlBrookEvans, arlTwoSided, waldOcAsn, rng, matchOnline };
})(typeof window !== "undefined" ? window : globalThis);
