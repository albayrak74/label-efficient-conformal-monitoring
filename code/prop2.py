"""Proposition 2 (Section 3.4): when does warning-guided allocation detect more failing batches than an audit of every batch?
For the hybrid protocol, a failing batch is detected with probability s*beta(m_f) + (1-s)*beta(m_b), against beta(m) for an audit of every
batch, where s is the share of failing batches the warning flags, m_f the labels a flagged batch receives and beta the power of the exact
test. The script compares the plug-in prediction, which uses only s and the mean m_f of the flagged failing batches and averages the power
over the batches of the loss band as if flagging were independent of power (and, as a cruder variant, the power of a typical batch), with the detection observed batch by batch, and reports the break-even sensitivity
s* = (beta(m) - beta(m_b)) / (beta(m_f) - beta(m_b)).  -> results/tables/T25_prop2.csv"""
import sys; sys.argv = ["x", "none"]
import numpy as np, pandas as pd
src = open("compare_tables.py").read().split('if "B" not in sys.argv[1:]:')[0]; exec(src)
exec(open("hybrid.py").read().split("rows = []")[0].split('exec(src)')[1])  # defines hybrid()


def mf_of(df, warn, m, mb, cap=8):
    w = warn.astype(float); r = pd.Series(w, index=df.index).groupby([df[c] for c in G]).transform("mean").clip(lower=1e-9)
    return np.minimum(((m - (1 - r) * mb) / r).clip(lower=mb, upper=cap * m).round(), df.nb), r


rows = []
subsets = {"Benchmark": d.type == "controlled", "Real shift": d.type == "real shift",
           "Real shift, bike sharing only": (d.type == "real shift") & (d.data.astype(str).str.startswith("bike"))}
for m, mb in ((20, 10), (50, 10), (50, 15)):
    al, lb = hybrid(d, d.w_lf.values, m, mb); mf, r = mf_of(d, d.w_lf.values, m, mb); uni = pw(d, m)
    for name, z in subsets.items():
        for band in ("mild", "severe", "extreme"):
            k = z & (d.sev == band)
            if k.sum() < 10: continue
            fl = k & (d.w_lf == 1); s = float((d.w_lf[k] == 1).mean())
            N = int(d.nb[k].median()); cov = float(d.true[k].mean()); a = float(d.alpha[k].mean().round(2)); a = .1 if a > .07 else .05
            beta = lambda q: power(N, int(round(cov * N)), a, int(min(max(q, 1), N)))
            mfb = float(mf[fl].mean()) if fl.sum() else float(m)
            kk = d[k]; bavg = lambda q: float(pw(kk, np.full(len(kk), q)).mean())   # power averaged over the band, flag ignored
            bH = s * bavg(mfb) + (1 - s) * bavg(mb); bU = bavg(m)
            star = (bU - bavg(mb)) / max(bavg(mfb) - bavg(mb), 1e-9)
            bH0 = s * beta(mfb) + (1 - s) * beta(mb)
            rows.append(dict(m=m, m_b=mb, subset=name, band=band, n_fail=int(k.sum()), s=round(s, 3), flagged_share=round(float(r[z].mean()), 3),
                             m_f=round(mfb, 1), pred_hybrid=round(bH, 3), pred_hybrid_typical=round(bH0, 3), pred_uniform=round(bU, 3), obs_hybrid=round(float(al[k].mean()), 3),
                             obs_uniform=round(float(uni[k].mean()), 3), s_star=round(float(star), 3),
                             pred_gain=round(bH - bU, 3), obs_gain=round(float(al[k].mean() - uni[k].mean()), 3)))
T = pd.DataFrame(rows); T.to_csv(OUT + "T25_prop2.csv", index=False)
pd.set_option("display.width", 250); print(T.to_string())
for t in ("controlled", "real shift"):
    al, lb = hybrid(d, d.w_lf.values, 50, 15); mf, r = mf_of(d, d.w_lf.values, 50, 15)
    k = (d.type == t) & (d.sev == "mild"); fl = k & (d.w_lf == 1)
    print(t, "5-10 points, m=50, m_b=15: sd of m_w over flagged failing batches %.1f; mean power of flagged batches %.3f; power at mean m_w %.3f"
          % (mf[fl].std(), pw(d[fl], mf[fl]).mean(), pw(d[fl], np.full(int(fl.sum()), mf[fl].mean())).mean()))
print("sign agreement:", float((np.sign(T.pred_gain) == np.sign(T.obs_gain)).mean()), " mean |pred-obs| hybrid:",
      float((T.pred_hybrid - T.obs_hybrid).abs().mean()))
