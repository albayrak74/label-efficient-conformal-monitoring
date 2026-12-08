"""Out-of-sample check of Proposition 2 (Section 4.6).
The quantities of the plug-in prediction (share s of failing batches flagged, mean labels m_f of a flagged failing batch and the
power curve of the exact test averaged over the failing batches of a loss band) are estimated on one half of the batches and the
predicted gain of the hybrid protocol over an audit of every batch is compared with the gain observed on the other half.
Two splits are used: by seed (seeds 0, 2, 4 against 1, 3) and by data set (alternate data sets in alphabetical order within the
benchmark and within the real problems). Each split is used in both directions.  -> results/tables/T28_prop2_holdout.csv"""
import sys; sys.argv = ["x", "none"]
import numpy as np, pandas as pd
src = open("compare_tables.py").read().split('if "B" not in sys.argv[1:]:')[0]; exec(src)
exec(open("hybrid.py").read().split("rows = []")[0].split('exec(src)')[1])  # defines hybrid()


def mf_of(df, warn, m, mb, cap=8):
    w = warn.astype(float); r = pd.Series(w, index=df.index).groupby([df[c] for c in G]).transform("mean").clip(lower=1e-9)
    return np.minimum(((m - (1 - r) * mb) / r).clip(lower=mb, upper=cap * m).round(), df.nb)


half_seed = d.seed.isin([0, 2, 4])
ds = sorted(d.data.astype(str).unique())
alt = {}
for t in ("controlled", "real shift", "real, no shift"):
    names = sorted(d.data[d.type == t].astype(str).unique())
    alt.update({n: i % 2 == 0 for i, n in enumerate(names)})
half_data = d.data.astype(str).map(alt).astype(bool)
splits = {"seed": half_seed, "data set": half_data}
subsets = {"Benchmark": d.type == "controlled", "Real shift": d.type == "real shift"}

rows = []
for m, mb in ((20, 10), (50, 10), (50, 15)):
    al, lb = hybrid(d, d.w_lf.values, m, mb); mf = mf_of(d, d.w_lf.values, m, mb); uni = pw(d, m)
    for sname, h in splits.items():
        for direction, (A, B) in {"A->B": (h, ~h), "B->A": (~h, h)}.items():
            for name, z in subsets.items():
                for band in ("mild", "severe", "extreme"):
                    kA = A & z & (d.sev == band); kB = B & z & (d.sev == band)
                    if kA.sum() < 10 or kB.sum() < 10: continue
                    s = float((d.w_lf[kA] == 1).mean()); flA = kA & (d.w_lf == 1)
                    mfb = float(mf[flA].mean()) if flA.sum() else float(m)
                    kk = d[kA]; bavg = lambda q: float(pw(kk, np.full(len(kk), q)).mean())
                    pH = s * bavg(mfb) + (1 - s) * bavg(mb); pU = bavg(m)
                    oH = float(al[kB].mean()); oU = float(uni[kB].mean())
                    rows.append(dict(m=m, m_b=mb, split=sname, direction=direction, subset=name, band=band,
                                     n_fit=int(kA.sum()), n_test=int(kB.sum()), s_fit=round(s, 3), s_test=round(float((d.w_lf[kB] == 1).mean()), 3),
                                     pred_hybrid=round(pH, 3), obs_hybrid=round(oH, 3), pred_gain=round(pH - pU, 3), obs_gain=round(oH - oU, 3)))
T = pd.DataFrame(rows); T.to_csv(OUT + "T28_prop2_holdout.csv", index=False)
pd.set_option("display.width", 250); print(T.to_string())
for sname in splits:
    t = T[T.split == sname]
    print(sname, "cases", len(t), "sign agreement %.3f" % (np.sign(t.pred_gain) == np.sign(t.obs_gain)).mean(),
          "mean |pred-obs| detection %.3f" % (t.pred_hybrid - t.obs_hybrid).abs().mean(),
          "mean |pred-obs| gain %.3f" % (t.pred_gain - t.obs_gain).abs().mean())
    tt = t[(t.m == 50) & (t.m_b == 15) & (t.band == "mild")]
    print(tt[["direction", "subset", "pred_gain", "obs_gain"]].to_string())
