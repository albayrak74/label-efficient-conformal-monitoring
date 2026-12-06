"""Tables for the further comparisons, disjoint streams, the hybrid protocol, uncertainty and robustness checks.
Inputs: results/tables/all_batches_v5.csv, results/tables/compare_batches.csv, results/compare2/*.csv.
Outputs: results/tables/T18_forecast_calibrated.csv, T19_audits_round2.csv, T20_disjoint_streams.csv, T21_bootstrap.csv,
T22_true_null_false_alarms.csv, T23_band_counts.csv, T24_large_batches.csv (printed summaries are quoted in the paper)."""
import sys, glob, json
sys.argv = ["x", "none"]
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
exec(open("compare_tables.py").read().split('if "B" not in sys.argv[1:]:')[0])
pd.set_option("display.width", 260)
rng = np.random.default_rng(2027)


def hybrid(df, warn, m, mb, keys=None, cap=8):
    keys = keys or G; w = warn.astype(float)
    r = pd.Series(w, index=df.index).groupby([df[c] for c in keys]).transform("mean").clip(lower=1e-9)
    mt = np.minimum(((m - (1 - r) * mb) / r).clip(lower=mb, upper=cap * m).round(), df.nb)
    return w * pw(df, mt) + (1 - w) * pw(df, np.full(len(df), mb)), w * mt + (1 - w) * mb


def realloc_k(df, warn, m, keys, q=.1, cap=8):
    w = warn.astype(float); r = pd.Series(w, index=df.index).groupby([df[c] for c in keys]).transform("mean").clip(lower=1e-9)
    mt = np.minimum(((m - (1 - r) * q * m) / r).clip(upper=cap * m).round(), df.nb)
    return w * pw(df, mt) + (1 - w) * q * pw(df, m), w * mt + (1 - w) * q * m


# ---------------------------------------------------------------- point-level results of compare2.py (three gradient-boosting procedures)
c = pd.read_csv(OUT + "compare_batches.csv")
r2 = pd.concat([pd.read_csv(f) for f in glob.glob("../results/compare2/*.csv") if "streams_" not in f], ignore_index=True)
key = ["data", "seed", "alpha", "batch", "method"]
c = c.merge(r2.drop(columns=["tid", "nb", "true"]), on=key, how="left")
assert c.f_lcal.notna().all(), "compare2 results missing for some batches"
c["e_lcal"] = (c.f_lcal - c.true).abs(); c["w_lcal"] = c.f_lcal < c["T"] - c.margin
rows = []
for a in (.1, .05):
    for kind in ("Split-CP", "LW-CP", "CQR"):
        for t, sel in (("Benchmark", c.type == "controlled"), ("Real shift", c.type == "real shift"), ("Real, no shift", c.type == "real, no shift")):
            z = c[sel & (c.alpha == a) & c.method.str.startswith(kind)]; ok = 0 < z.fail.sum() < len(z)
            r = dict(alpha=a, procedure=kind + "/HGB", setting=t, batches=len(z), failing=int(z.fail.sum()),
                     mae_joint=z.e_2d.mean(), mae_learned=z.e_learn.mean(), mae_calibrated=z.e_lcal.mean(),
                     auroc_joint=roc_auc_score(z.fail, -z.f_2d) if ok else np.nan, auroc_calibrated=roc_auc_score(z.fail, -z.f_lcal) if ok else np.nan)
            ww = z.w_lcal | (z.disr > 1.25); r["det_calibrated"] = ww[z.fail].mean() if z.fail.sum() >= 10 else np.nan; r["fa_calibrated"] = ww[~z.fail].mean()
            rows.append(r)
T18 = pd.DataFrame(rows); T18.round(3).to_csv(OUT + "T18_forecast_calibrated.csv", index=False); print(T18.round(3).to_string())
rows = []
for m in (20, 50):
    for name, col in (("Prediction-powered audit, learned predictor", f"ppi_learn{m}"), ("Power-tuned prediction-powered audit, calibrated predictor", f"ppipp_lcal{m}"),
                      ("Power-tuned prediction-powered audit, cell predictor", f"ppipp_cell{m}"), ("Importance-sampled betting audit, learned proposal", f"isbet{m}"),
                      ("Importance-sampled betting audit, cell proposal, bet cap 0.9/alpha", f"isbet2_cell{m}")):
        r = dict(m=m, audit=name, **summ(c, c[col].values, np.full(len(c), float(m))))
        k = c[(c.true >= c["T"]) & (c.true < c["T"] + .01)]; r["boundary_rate"] = k[col].mean()
        k = c[c.true >= c["T"]]; r["true_null_rate"] = k[col].mean(); rows.append(r)
T19 = pd.DataFrame(rows); T19.round(3).to_csv(OUT + "T19_audits_round2.csv", index=False); print(T19.round(3).to_string())

# ---------------------------------------------------------------- hybrid protocol on the HGB batches (Table 12) and on all six procedures
x = c.merge(d[key + ["set", "w_lf"]], on=key, suffixes=("", "_d")); x["set"] = x["set_d"]
x["sev"] = pd.cut(x["T"] - x.true, [-1, .05, .10, .20, 1], labels=["ok", "mild", "severe", "extreme"])
hy = []
for nm, df in (("hgb", x), ("all", d)):
    for m in (20, 50):
        for mb in (5, 10, 15):
            if mb >= m: continue
            al, lb = hybrid(df, df.w_lf.values, m, mb); hy.append(dict(set=nm, m=m, mb=mb, **summ(df, al, lb)))
HY = pd.DataFrame(hy); HY.round(3).to_csv(OUT + "T17b_hybrid_hgb_all.csv", index=False); print(HY.round(3).to_string())

# ---------------------------------------------------------------- disjoint streams
s = pd.concat([pd.read_csv(f) for f in glob.glob("../results/compare2/streams_*.csv")], ignore_index=True)
s["T"] = 1 - s.alpha; s["margin"] = np.where(s.alpha == .1, .025, .0125); s["fail"] = s.true < s["T"] - .05
s["w_lf"] = (s.f_2d < s["T"] - s.margin) | (s.disr > 1.25); s["type"] = "controlled"
s["sev"] = pd.cut(s["T"] - s.true, [-1, .05, .10, .20, 1], labels=["ok", "mild", "severe", "extreme"])
s["sid"] = s.stream.str.rsplit("-", n=1).str[0]; KS = ["data", "seed", "alpha", "method", "sid"]
def ssum(df, al, lb):
    r = {}
    for b in ("mild", "severe"):
        k = (df.sev == b).values; r[f"det_{b}"] = np.nanmean(al[k]) if k.sum() >= 10 else np.nan; r[f"n_{b}"] = int(k.sum())
    r["fa"] = np.nanmean(al[~df.fail.values]); r["fa_true_null"] = np.nanmean(al[(df.true >= df["T"]).values])
    r["labels_shifted"] = np.nanmean(lb[df.shifted.values]); r["labels_quiet"] = np.nanmean(lb[~df.shifted.values]); r["labels"] = np.nanmean(lb)
    r["warn_shifted"] = df.w_lf[df.shifted].mean(); r["warn_quiet"] = df.w_lf[~df.shifted].mean(); return r
rows = []
for (kind, prev), g in s.groupby(["kind", "prevalence"]):
    for m in (20, 50):
        rows.append(dict(kind=kind, prevalence=prev, m=m, protocol="Exact audit of every batch", **ssum(g, pw(g, m), np.full(len(g), float(m)))))
        al, lb = realloc_k(g, g.w_lf.values, m, KS); rows.append(dict(kind=kind, prevalence=prev, m=m, protocol="Warning, then reallocated audit (q = 0.1)", **ssum(g, al, lb)))
        lab = pd.Series(lb, index=g.index).groupby([g[k_] for k_ in KS]).transform("mean").values
        rows.append(dict(kind=kind, prevalence=prev, m=m, protocol="Exact audit of every batch, same labels as reallocation", **ssum(g, pw(g, lab), lab)))
        al, lb = hybrid(g, g.w_lf.values, m, 10, KS); rows.append(dict(kind=kind, prevalence=prev, m=m, protocol="Hybrid (10 labels on quiet batches)", **ssum(g, al, lb)))
        lab = pd.Series(lb, index=g.index).groupby([g[k_] for k_ in KS]).transform("mean").values
        rows.append(dict(kind=kind, prevalence=prev, m=m, protocol="Exact audit of every batch, same labels as hybrid", **ssum(g, pw(g, lab), lab)))
T20 = pd.DataFrame(rows); T20.round(3).to_csv(OUT + "T20_disjoint_streams.csv", index=False); print(T20.round(3).to_string())
print("streams:", s.groupby(KS).ngroups, "tasks:", s.data.nunique(), "batch size range:", s.nb.min(), s.nb.max(), "rows:", len(s))
print("coverage of shifted / quiet batches:", s.groupby("shifted").true.mean().round(3).to_dict(), "fail rate:", s.groupby("shifted").fail.mean().round(3).to_dict())

# ---------------------------------------------------------------- cluster bootstrap for the main comparisons (all six procedures, budget 50)
d["cl"] = np.where(d.set == "CTR23", d.data, d.set)                # tasks for the benchmark, data sets for the real problems
d["sev"] = pd.cut(d["T"] - d.true, [-1, .05, .10, .20, 1], labels=["ok", "mild", "severe", "extreme"])
alR, lbR = realloc(d, d.w_lf.values, 50); labR = pd.Series(lbR, index=d.index).groupby([d[c_] for c_ in G]).transform("mean").values
alU = pw(d, labR); alH, lbH = hybrid(d, d.w_lf.values, 50, 15); labH = pd.Series(lbH, index=d.index).groupby([d[c_] for c_ in G]).transform("mean").values
alUH = pw(d, labH); al50 = pw(d, 50)
pairs = {"reallocated vs uniform (same labels)": (alR, alU), "hybrid-15 vs uniform (same labels)": (alH, alUH), "hybrid-15 vs uniform 50": (alH, al50)}
rows = []
for t in ("controlled", "real shift"):
    for b in ("mild", "severe", "extreme"):
        sel = ((d.type == t) & (d.sev == b)).values
        if sel.sum() < 10: continue
        sub = d[sel]; cls = sub.cl.unique(); idx = {k: np.where(sub.cl.values == k)[0] for k in cls}
        for nm, (a1, a2) in pairs.items():
            v1, v2 = a1[sel], a2[sel]; est = np.nanmean(v1) - np.nanmean(v2); bs = []
            for _ in range(2000):
                ii = np.concatenate([idx[k] for k in rng.choice(cls, len(cls))]); bs.append(np.nanmean(v1[ii]) - np.nanmean(v2[ii]))
            rows.append(dict(type=t, band=b, n=int(sel.sum()), clusters=len(cls), comparison=nm, first=np.nanmean(v1), second=np.nanmean(v2),
                             diff=est, lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5)))
T21 = pd.DataFrame(rows); T21.round(3).to_csv(OUT + "T21_bootstrap.csv", index=False); print(T21.round(3).to_string())

# ---------------------------------------------------------------- false alarms on true nulls (coverage at least the target) and band counts
tn = (d.true >= d["T"]).values; rows = []
for nm, a_ in (("Exact audit, 20", pw(d, 20)), ("Exact audit, 50", al50), ("Reallocated, 50", alR), ("Hybrid-15, 50", alH),
               ("Sequential, 50", d.s50.values), ("Planned exact audit", pw(d, np.minimum(d.alpha.map({.1: 270, .05: 169}).values, d.nb.values)))):
    for t in ("controlled", "real shift", "real, no shift"):
        k = tn & (d.type == t).values; rows.append(dict(protocol=nm, type=t, n=int(k.sum()), rate=np.nanmean(a_[k])))
T22 = pd.DataFrame(rows); T22.round(4).to_csv(OUT + "T22_true_null_false_alarms.csv", index=False); print(T22.pivot(index="protocol", columns="type", values="rate").round(4))
T23 = d.groupby(["type", "sev"], observed=True).size().unstack(); T23.to_csv(OUT + "T23_band_counts.csv"); print(T23)
big = d[d.nb >= 200]; rows = []
for nm, f in (("Exact audit 50", lambda z: (pw(z, 50), np.full(len(z), 50.))), ("Reallocated 50", lambda z: realloc(z, z.w_lf.values, 50)),
              ("Hybrid-15 50", lambda z: hybrid(z, z.w_lf.values, 50, 15))):
    al_, lb_ = f(big); rows.append(dict(protocol=nm, **summ(big, al_, lb_)))
T24 = pd.DataFrame(rows); T24.round(3).to_csv(OUT + "T24_large_batches.csv", index=False); print("batches with N >= 200:", len(big)); print(T24.round(3).to_string())
