"""95% cluster-bootstrap intervals, Holm-corrected paired tests and audit-size sensitivity (target 0.90 unless stated)."""
import json, numpy as np, pandas as pd
from scipy.stats import wilcoxon, binom
from sklearn.metrics import roc_auc_score
rng = np.random.default_rng(2026); B = 2000
d = pd.read_csv("paper/tab/all_batches.csv"); d["cl"] = np.where(d.set == "CTR23", d.data, d.set + "_" + d.seed.astype(str))
g = d[d.alpha == .1]; out = {}
def boot(x, fn):
    cls = np.sort(x.cl.unique()); idx = {c: np.where(x.cl.values == c)[0] for c in cls}; v = []
    for _ in range(B):
        s = np.concatenate([idx[c] for c in rng.choice(cls, len(cls))]); r = fn(x.iloc[s])
        if r is not None and not np.isnan(r): v.append(r)
    return [float(fn(x)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
def auc(col, sign=-1): return lambda x: roc_auc_score(x.fail, sign * x[col]) if 0 < x.fail.sum() < len(x) else None
def det(col): return lambda x: x[col][x.fail].mean() if x.fail.any() else None
def fa(col): return lambda x: x[col][~x.fail].mean() if (~x.fail).any() else None
bs = g.setting.isin(["Benchmark: feature tail", "Benchmark: high noise"])
for kind in ["Split-CP", "LW-CP", "CQR"]:
    k = g[g.kind == kind]; o = {}
    for nm, x in [("controlled", k[k.type == "controlled"]), ("real", k[k.type == "real shift"]), ("noshift", k[k.type == "real, no shift"])]:
        r = {}
        if nm != "noshift":
            r["auc_joint"] = boot(x, auc("f_2d")); r["auc_ratio"] = boot(x, auc("disr", 1))
            for c in ["w_fore", "w_lf", "a20", "a50", "h20", "h50"]: r["det_" + c] = boot(x, det(c))
        for c in ["w_lf", "a20", "h20"]: r["fa_" + c] = boot(x, fa(c))
        o[nm] = r
    xs = k[bs[k.index]]
    o["mae_nom"] = boot(xs, lambda x: x.e_nom.mean()); o["mae_joint"] = boot(xs, lambda x: x.e_2d.mean()); o["mae_diff_gain"] = boot(xs, lambda x: (x.e_nom - x.e_2d).mean())
    out[kind] = o
# Holm-corrected Wilcoxon tests on the 35 task means (benchmark, shifted batches)
tests = []
for kind, cols in [("Split-CP", ["e_dr", "e_cell", "e_dis", "e_2d"]), ("LW-CP", ["e_2d"]), ("CQR", ["e_2d"])]:
    t = g[(g.kind == kind) & bs].groupby("data")[["e_nom"] + cols].mean()
    for c in cols: tests.append([f"{kind}: {c[2:]} forecast vs nominal (MAE)", float(wilcoxon(t[c], t.e_nom).pvalue), int((t[c] < t.e_nom).sum()), len(t)])
s = g[(g.kind == "Split-CP") & (g.type == "controlled") & g.fail & g.a20.notna()].groupby("data")[["w_lf", "a20", "h20"]].mean()
tests.append(["Split-CP: warning-or-audit(20) vs label-free warning (detection, controlled)", float(wilcoxon(s.h20, s.w_lf).pvalue), int((s.h20 > s.w_lf).sum()), len(s)])
tests.append(["Split-CP: warning-or-audit(20) vs audit(20) (detection, controlled)", float(wilcoxon(s.h20, s.a20).pvalue), int((s.h20 > s.a20).sum()), len(s)])
tests.append(["Split-CP: label-free warning vs audit(20) (detection, controlled)", float(wilcoxon(s.w_lf, s.a20).pvalue), int((s.w_lf > s.a20).sum()), len(s)])
p = np.array([t[1] for t in tests]); o_ = np.argsort(p); adj = np.empty(len(p)); run = 0
for r, i in enumerate(o_): run = max(run, (len(p) - r) * p[i]); adj[i] = min(1, run)
out["holm"] = [dict(test=t[0], p=t[1], p_holm=float(a), better=t[2], n_tasks=t[3]) for t, a in zip(tests, adj)]
# audit-size sensitivity (exact binomial power from each batch's observed coverage) and agreement with the simulation
rows = []
for a in (.1, .05):
    x = d[d.alpha == a]
    for m in (10, 20, 30, 50, 100, 200):
        c = max(k for k in range(-1, m + 1) if binom.cdf(k, m, 1 - a) <= .05); x = x.assign(p=binom.cdf(c, m, x.true) if c >= 0 else 0.0)
        for kind in ["Split-CP", "LW-CP", "CQR"]:
            for typ in ["controlled", "real shift", "real, no shift"]:
                z = x[(x.kind == kind) & (x.type == typ)]
                rows.append(dict(alpha=a, m=m, crit=c, kind=kind, type=typ, det=z.p[z.fail].mean() if z.fail.sum() >= 10 else np.nan, fa=z.p[~z.fail].mean()))
au = pd.DataFrame(rows); au.to_csv("paper/tab/T9_audit_size.csv", index=False)
x = g[g.a20.notna()]; out["audit_check"] = dict(max_abs_diff_m20=float((binom.cdf(15, 20, x.true) - x.a20).abs().max()), mean_abs_diff_m20=float((binom.cdf(15, 20, x.true) - x.a20).abs().mean()))
json.dump(out, open("paper/stats_ci.json", "w"), indent=1)
f = lambda v: f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"
for kind in out:
    if kind in ("holm", "audit_check"): continue
    o = out[kind]; print(kind, "| MAE nominal", f(o["mae_nom"]), "joint", f(o["mae_joint"]), "gain", f(o["mae_diff_gain"]))
    for nm in ("controlled", "real"):
        print("  ", nm, {k: f(v) for k, v in o[nm].items()})
    print("   noshift", {k: f(v) for k, v in o["noshift"].items()})
for t in out["holm"]: print(f"{t['test'][:75]:75s} p={t['p']:.2e} holm={t['p_holm']:.2e} better {t['better']}/{t['n_tasks']}")
print(out["audit_check"])
print(au[(au.alpha == .1)].pivot_table(index=["kind", "m"], columns="type", values=["det", "fa"]).round(2).to_string())
print(au[(au.alpha == .05) & (au.kind == "Split-CP")].pivot_table(index=["kind", "m"], columns="type", values=["det", "fa"]).round(2).to_string())
