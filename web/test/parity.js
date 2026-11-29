/* JS engine vs Python golden values (web/data/golden.json written by scripts/export_web.py).
 * Node:     node web/test/parity.js            (CI)
 * Browser:  web/test/parity.html               (same checks, results printed on the page)
 */
(function () {
  "use strict";
  function runChecks(F, G) {
    const results = [];
    const close = (name, a, b, tol) => {
      let worst = 0, n = 0;
      for (let i = 0; i < b.length; i++) {
        if (b[i] === null || b[i] === undefined) { if (a[i] === null || a[i] === undefined || Number.isNaN(a[i])) continue; worst = Infinity; continue; }
        const d = Math.abs(a[i] - b[i]); n++;
        if (!(d <= worst)) worst = Math.max(worst, isFinite(d) ? d : Infinity);
      }
      results.push({ name, ok: worst <= tol && a.length === b.length, detail: `max abs diff ${worst.toExponential(2)} over ${n}` });
    };
    const same = (name, a, b) => results.push({ name, ok: JSON.stringify(a) === JSON.stringify(b), detail: `${JSON.stringify(a).slice(0, 60)} vs ${JSON.stringify(b).slice(0, 60)}` });
    const x1 = G.x1, x2 = G.x2;
    const p = G.bocpd_nig.prior;
    const b1 = F.bocpd(x1, F.nigModel(p[0], p[1], p[2], p[3]), G.bocpd_nig.lam, { window: G.bocpd_nig.window, threshold: G.bocpd_nig.threshold, storeMax: 40, storeRl: true });
    close("BOCPD (NIG) P(r < w)", b1.recent, G.bocpd_nig.recent, 1e-9);
    close("BOCPD (NIG) P(r = 0)", b1.cp, G.bocpd_nig.cp, 1e-9);
    close("BOCPD (NIG) log predictive", b1.logPred, G.bocpd_nig.log_pred, 1e-8);
    close("BOCPD (NIG) predictive variance", b1.predVar, G.bocpd_nig.pred_var, 1e-8);
    close("BOCPD (NIG) regime mean", b1.params.mean, G.bocpd_nig.regime_mean, 1e-8);
    close("BOCPD (NIG) run-length row t=150", Array.from(b1.rl[150]), G.bocpd_nig.rl_row_150, 1e-6);
    same("BOCPD (NIG) MAP run length", b1.mapRl, G.bocpd_nig.map_rl);
    same("BOCPD (NIG) alarms", b1.alarms, G.bocpd_nig.alarms);
    same("BOCPD (NIG) change locations", b1.locations, G.bocpd_nig.locations);
    const q = G.bocpd_var.prior;
    const b2 = F.bocpd(x2, F.zeroMeanIGModel(q[0], q[1]), G.bocpd_var.lam, { window: G.bocpd_var.window, threshold: G.bocpd_var.threshold });
    close("BOCPD (variance) P(r < w)", b2.recent, G.bocpd_var.recent, 1e-9);
    close("BOCPD (variance) log predictive", b2.logPred, G.bocpd_var.log_pred, 1e-8);
    same("BOCPD (variance) alarms", b2.alarms, G.bocpd_var.alarms);
    const cu = F.cusum(G.cusum.z, G.cusum.k, G.cusum.h);
    close("CUSUM statistic", cu.statistic, G.cusum.stat, 1e-10);
    same("CUSUM alarms", cu.alarms, G.cusum.alarms);
    same("CUSUM change estimates", cu.locations, G.cusum.locations);
    const u = F.selfStartingTransform(x1, 4);
    close("Self-starting transform (t CDF + normal quantile)", u, G.self_starting.u, 1e-8);
    const ss = F.selfStartingCusum(x1, 0.5, 4.0, 6);
    same("Self-starting CUSUM alarms", ss.alarms, G.self_starting.cusum_alarms);
    same("Self-starting CUSUM change estimates", ss.locations, G.self_starting.cusum_locations);
    const ph = F.pageHinkley(x1, 0.1, 8.0, 1.0, 20);
    same("Page-Hinkley alarms", ph.alarms, G.page_hinkley.alarms);
    close("Page-Hinkley statistic", ph.statistic, G.page_hinkley.stat, 1e-9);
    const gl = F.glrMeanOnline(G.cusum.z, 80, 9.0);
    same("GLR alarms", gl.alarms, G.glr.alarms);
    close("GLR statistic", gl.statistic, G.glr.stat, 1e-9);
    const tw = F.twoWindowMean(x1, 10, 40, 4.0);
    same("Two-window alarms", tw.alarms, G.two_window.alarms);
    close("Two-window statistic", tw.statistic, G.two_window.stat, 1e-9);
    const pm = F.pelt(F.makeCost(x1, "meanvar", { add: 1e-6 }), G.pelt.beta_bic, 2);
    same("PELT (mean and variance, BIC)", pm.changepoints, G.pelt.meanvar);
    const pm2 = F.pelt(F.makeCost(x1, "mean", { sigma2: 1 }), 10.0, 1);
    same("PELT (mean, beta 10)", pm2.changepoints, G.pelt.mean_beta10);
    G.arl.forEach(r => close(`Brook-Evans ARL k=${r.k} h=${r.h} mu=${r.mu}`, [F.arlBrookEvans(r.k, r.h, r.mu, 150)], [r.arl], 1e-6 * r.arl));
    const oc = G.wald.theta.map(t => F.waldOcAsn(t, 0, 0.5, 1, 0.05, 0.05));
    close("Wald OC", oc.map(o => o.oc), G.wald.oc, 1e-12);
    close("Wald ASN", oc.map(o => o.asn), G.wald.asn, 1e-9);
    return results;
  }
  if (typeof module !== "undefined" && module.exports && typeof window === "undefined") {
    const fs = require("fs"), path = require("path"), vm = require("vm");
    vm.runInThisContext(fs.readFileSync(path.join(__dirname, "..", "js", "ftm-engine.js"), "utf8"));
    const G = JSON.parse(fs.readFileSync(path.join(__dirname, "..", "data", "golden.json"), "utf8"));
    const res = runChecks(globalThis.FTM, G);
    let fail = 0;
    for (const r of res) { console.log(`${r.ok ? "ok  " : "FAIL"} ${r.name}  (${r.detail})`); if (!r.ok) fail++; }
    console.log(`${res.length - fail}/${res.length} checks passed`);
    process.exit(fail ? 1 : 0);
  } else {
    window.runParity = runChecks;
  }
})();
