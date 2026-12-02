"""Builds the batch table from the per-design result files (results/raw/*.csv): adds the data set, the batch group, the failure indicator
and the warning flags used in the paper. Output: results/tables/batches_rebuilt.csv (same rows and values as all_batches_v5.csv, up to row order)."""
import glob, os, numpy as np, pandas as pd

RAW = "../results/raw/"
SETS = {"bike": "bike", "pm25": "pm25", "metro": "metro", "seoul": "seoul", "cal": "cal", "kings": "kings", "beijing_ms": "bjms", "appliances": "appl"}
parts = []
for f in sorted(glob.glob(RAW + "*.csv")):
    x = pd.read_csv(f); name = os.path.basename(f)[:-4]
    if name.startswith("ctr_"):
        x["set"] = "CTR23"; x["grp"] = x.batch                     # exchangeable / feature_tail / high_noise
    else:
        x["set"] = SETS[name]; x["grp"] = np.where(x.batch.str.startswith("in-distribution"), "in-dist", "shift")
    parts.append(x)
d = pd.concat(parts, ignore_index=True)
d["T"] = 1 - d.alpha
d["fail"] = d.true < d["T"] - .05                                   # coverage more than five points below the target
d["kind"] = d.method.str.split("/").str[0]
d["type"] = np.where(d.set == "CTR23", "controlled", np.where(d.grp == "in-dist", "real, no shift", "real shift"))
d["margin"] = np.where(d.alpha == .1, .025, .0125)                  # forecast-warning margin
for f in ("cell", "2d"): d["w_" + f] = d["f_" + f] < d["T"] - d.margin
d["w_dis"] = d.disr > 1.25
d["w_any"] = d.w_2d | d.w_dis                                       # label-free warning
os.makedirs("../results/tables", exist_ok=True)
d.to_csv("../results/tables/batches_rebuilt.csv", index=False); print(d.shape)
