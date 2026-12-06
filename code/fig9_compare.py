"""Fig. 8 of the paper: detection of 5-10-point losses against labels per batch for all ways of spending labels,
three gradient-boosting procedures, both targets. Input: results/tables/compare_batches.csv, all_batches_v5.csv"""
import numpy as np, pandas as pd, matplotlib, os, sys
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import types
ct = types.SimpleNamespace(); _src = open("compare_tables.py").read().split('if "B" not in sys.argv[1:]:')[0]; _ns = {}; exec(_src, _ns); ct.__dict__.update(_ns)
ct.pd = pd
x = ct.pd.read_csv(ct.OUT + "compare_batches.csv")
import glob as _g
_r2 = pd.concat([pd.read_csv(f) for f in _g.glob("../results/compare2/*.csv") if "streams_" not in f], ignore_index=True)
x = x.merge(_r2.drop(columns=["tid", "nb", "true"]), on=["data", "seed", "alpha", "batch", "method"], how="left")
key = ["data", "seed", "alpha", "batch", "method"]
x = x.merge(ct.d[key + ["set", "w_lf", "s20", "s50", "u20", "u50"]], on=key, suffixes=("", "_d")); x["set"] = x["set_d"]
x["sev"] = pd.cut(x["T"] - x.true, [-1, .05, .10, .20, 1], labels=["ok", "mild", "severe", "extreme"])
plt.rcParams.update({"font.size": 9, "font.family": "Liberation Sans", "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
RA = {m: ct.realloc(x, x.w_lf.values, m) for m in (20, 50)}
def _hyb(df, warn, m, mb, cap=8):
    w = warn.astype(float); r = pd.Series(w, index=df.index).groupby([df[c] for c in ct.G]).transform("mean").clip(lower=1e-9)
    mt = np.minimum(((m - (1 - r) * mb) / r).clip(lower=mb, upper=cap * m).round(), df.nb)
    return w * ct.pw(df, mt) + (1 - w) * ct.pw(df, np.full(len(df), mb)), w * mt + (1 - w) * mb
HB = _hyb(x, x.w_lf.values, 50, 15)      # streams include the unshifted batches of each deployment
fig, axs = plt.subplots(1, 2, figsize=(6.85, 3.0), sharey=True)
grid = [10, 15, 20, 30, 40, 50, 70, 100, 150, 200, 270]
styles = {"ppi": ("s", "#E69F00", "Power-tuned prediction-powered audit"), "isb": ("v", "#CC79A7", "Importance-sampled betting audit"), "hyb": ("^", "#009E73", "Hybrid (15 labels on quiet batches)"),
          "seq": ("D", "#999999", "Sequential betting audit"), "rea": ("o", "#0072B2", "Warning, then reallocated exact audit")}
for ax, (t, tag, title) in zip(axs, [("controlled", "B", "Controlled covariate shift"), ("real shift", "R", "Real shift")]):
    sel = (x.type == t).values; z = x[sel]; k = z.sev == "mild"
    xs, ys = [], []
    for m in grid:
        p = ct.pw(z, m); xs.append(m); ys.append(np.nanmean(p[k.values]))
    ax.plot(xs, ys, "-", color="#333333", lw=1.2, label="Exact audit of every batch")
    for m in (20, 50):
        pts = {"ppi": (m, np.nanmean(z[f"ppipp_lcal{m}"][k])), "isb": (m, np.nanmean(z[f"isbet2_cell{m}"][k])),
               "seq": (np.nanmean(z[f"u{m}"]), np.nanmean(z[f"s{m}"][k]))}
        al, lb = RA[m][0][sel], RA[m][1][sel]; pts["rea"] = (np.nanmean(lb), np.nanmean(al[k.values]))
        if m == 50:
            al, lb = HB[0][sel], HB[1][sel]; pts["hyb"] = (np.nanmean(lb), np.nanmean(al[k.values]))
        for s, (px, py) in pts.items():
            mk, col, lab = styles[s]; ax.plot(px, py, mk, color=col, ms=6 if m == 50 else 4.5, label=lab if m == 50 else None)
            if s == "rea": ax.annotate(f"budget {m}", (px, py), textcoords="offset points", xytext=(-14, 7), fontsize=7, color=col)
    ax.set_xscale("log"); ax.set_xticks([10, 20, 50, 100, 200]); ax.set_xticklabels(["10", "20", "50", "100", "200"])
    ax.set_xlabel("Labels used per batch (mean)"); ax.set_title(title, loc="left"); ax.set_ylim(0, 1)
axs[0].set_ylabel("Share of 5–10-point losses flagged")
for ax, l in zip(axs, "ab"): ax.text(-0.14 if l == "a" else -0.06, 1.04, l, transform=ax.transAxes, fontweight="bold", fontsize=10)
h, lab = axs[0].get_legend_handles_labels(); fig.legend(h, lab, ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.15), fontsize=7.5)
os.makedirs("paper/fig_en", exist_ok=True); fig.savefig("paper/fig_en/Fig9_compare.png", dpi=600, bbox_inches="tight")
print("saved")
