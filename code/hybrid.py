"""Hybrid protocol (Section 4.6/4.7): every unflagged batch receives a small exact audit of m_b labels, the rest of the budget goes to the
flagged batches of the stream (capped at 8m and the batch size). Writes results/tables/T17_hybrid.csv (all six procedures, both targets)."""
import sys; sys.argv = ["x", "none"]
import numpy as np, pandas as pd
src = open("compare_tables.py").read().split('if "B" not in sys.argv[1:]:')[0]; exec(src)
def hybrid(df, warn, m, mb, cap=8):
    w = warn.astype(float); r = pd.Series(w, index=df.index).groupby([df[c] for c in G]).transform("mean").clip(lower=1e-9)
    mt = np.minimum(((m - (1 - r) * mb) / r).clip(lower=mb, upper=cap * m).round(), df.nb)
    al = w * pw(df, mt) + (1 - w) * pw(df, np.full(len(df), mb)); lb = w * mt + (1 - w) * mb
    return al, lb
rows = []
for m in (20, 50):
    rows.append(dict(m=m, protocol="Exact audit of every batch", **summ(d, pw(d, m), np.full(len(d), float(m)))))
    al, lb = realloc(d, d.w_lf.values, m); rows.append(dict(m=m, protocol="Warning, then reallocated audit (q = 0.1)", **summ(d, al, lb)))
    lab = pd.Series(lb, index=d.index).groupby([d[c] for c in G]).transform("mean")
    rows.append(dict(m=m, protocol="Exact audit of every batch, same labels per stream as reallocation", **summ(d, pw(d, lab.values), lab.values)))
    for mb in (5, 10, 15):
        if mb >= m: continue
        al, lb = hybrid(d, d.w_lf.values, m, mb); rows.append(dict(m=m, protocol=f"Hybrid: {mb}-label audit of every quiet batch, rest reallocated", **summ(d, al, lb)))
        lab = pd.Series(lb, index=d.index).groupby([d[c] for c in G]).transform("mean")
        rows.append(dict(m=m, protocol=f"Exact audit of every batch, same labels per stream as hybrid {mb}", **summ(d, pw(d, lab.values), lab.values)))
T = pd.DataFrame(rows); T.round(3).to_csv(OUT + "T17_hybrid.csv", index=False)
pd.set_option("display.width", 250); print(T.round(3).to_string())
