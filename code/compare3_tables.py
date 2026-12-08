"""Tables for the third round of comparisons (Section 4.7; Table 9 and Online Resource 1).
Inputs: results/tables/compare_batches.csv, results/tables/all_batches_v5.csv, results/compare3/*.csv (written by compare3.py).
Outputs: results/tables/T26_test_martingales.csv  (unweighted and weighted conformal test martingales against the exact audit),
         results/tables/T27_ppi_in_protocol.csv   (prediction-powered audits used inside the hybrid protocol)."""
import sys, glob
sys.argv = ["x", "none"]
import numpy as np, pandas as pd
exec(open("compare_tables.py").read().split('if "B" not in sys.argv[1:]:')[0])
pd.set_option("display.width", 260)
GRID = (5, 10, 15, 20, 30, 50, 75, 100, 150, 200, 300, 400)

c = pd.read_csv(OUT + "compare_batches.csv")
r3 = pd.concat([pd.read_csv(f) for f in glob.glob("../results/compare3/*.csv")], ignore_index=True)
key = ["data", "seed", "alpha", "batch", "method"]
chk = c[key + ["true"]].merge(r3[key + ["true"]], on=key, suffixes=("", "_3"))
print("batches:", len(c), "re-run:", len(r3), "matched:", len(chk), "max |coverage difference|:", float((chk.true - chk.true_3).abs().max()))
c = c.merge(r3.drop(columns=["tid", "nb", "true"]), on=key, how="left")
assert c.ctm20.notna().sum() > 0 and c["ppg15"].notna().sum() > 0
c = c.merge(d[key + ["set", "w_lf"]], on=key, suffixes=("", "_d")); c["set"] = c["set_d"]
c["sev"] = pd.cut(c["T"] - c.true, [-1, .05, .10, .20, 1], labels=["ok", "mild", "severe", "extreme"])
tail = (c.type == "controlled") & c.batch.astype(str).str.startswith("feature")
noise = (c.type == "controlled") & c.batch.astype(str).str.startswith("high")


def extra(col):
    v = c[col].values; r = {}
    for nm, z in (("tail", tail), ("noise", noise)):
        k = z & (c.sev == "mild"); r[f"B_{nm}_mild"] = np.nanmean(v[k])
    k = c.true >= c["T"]; r["true_null_rate"] = np.nanmean(v[k]); return r


# ------------------------------------------------------------------ T26: conformal test martingales at equal labels
rows = []
for m in (20, 50):
    c[f"exa{m}"] = pw(c, m)
    for name, col in (("Exact audit of every batch", f"exa{m}"), ("Conformal test martingale, unweighted", f"ctm{m}"),
                      ("Weighted conformal test martingale (WATCH-type)", f"wctm{m}"), ("Power-tuned prediction-powered audit, cell predictor", f"ppg{m}")):
        rows.append(dict(m=m, audit=name, **summ(c, c[col].values, np.full(len(c), float(m))), **extra(col)))
T26 = pd.DataFrame(rows); T26.round(3).to_csv(OUT + "T26_test_martingales.csv", index=False); print(T26.round(3).to_string())


# ------------------------------------------------------------------ T27: prediction-powered audits inside the hybrid protocol
def ppi_power(df, mt):
    """power of the PPI++ audit at mt labels, interpolated over the simulated grid (exact power where the batch is too small)"""
    P = df[[f"ppg{g}" for g in GRID]].values; out = np.empty(len(df)); ex = pw(df, mt)
    for i in range(len(df)):
        ok = ~np.isnan(P[i])
        if ok.sum() == 0: out[i] = ex[i]; continue
        g = np.array(GRID)[ok]; out[i] = np.interp(min(mt[i], g.max()), g, P[i][ok]) if mt[i] >= g.min() else P[i][ok][0] * mt[i] / g.min()
    return out


def hyb(df, m, mb, flagged_power, quiet_power, cap=8):
    w = df.w_lf.values.astype(float); r = pd.Series(w, index=df.index).groupby([df[c_] for c_ in G]).transform("mean").clip(lower=1e-9)
    mt = np.minimum(((m - (1 - r) * mb) / r).clip(lower=mb, upper=cap * m).round(), df.nb).values
    qb = np.full(len(df), float(mb))
    return w * flagged_power(df, mt) + (1 - w) * quiet_power(df, qb), w * mt + (1 - w) * mb


rows = []
for m, mb in ((20, 10), (50, 15)):
    rows.append(dict(m=m, protocol="Exact audit of every batch", **summ(c, pw(c, m), np.full(len(c), float(m)))))
    rows.append(dict(m=m, protocol="PPI++ audit of every batch", **summ(c, ppi_power(c, np.full(len(c), float(m))), np.full(len(c), float(m)))))
    for name, fp, qp in ((f"Hybrid ({mb} labels per quiet batch), exact audits", pw, pw),
                         (f"Hybrid ({mb} labels per quiet batch), PPI++ on flagged batches", ppi_power, pw),
                         (f"Hybrid ({mb} labels per quiet batch), PPI++ on all audited batches", ppi_power, ppi_power)):
        al, lb = hyb(c, m, mb, fp, qp); rows.append(dict(m=m, protocol=name, **summ(c, al, lb), true_null_rate=float(np.nanmean(al[c.true >= c["T"]]))))
T27 = pd.DataFrame(rows); T27.round(3).to_csv(OUT + "T27_ppi_in_protocol.csv", index=False); print(T27.round(3).to_string())
sim = np.nanmean(np.abs(c["exg20"] - pw(c, 20))), np.nanmean(np.abs(c["exg50"] - pw(c, 50)))
print("simulated vs analytic exact power, mean |difference| at 20 and 50 labels:", np.round(sim, 4))
