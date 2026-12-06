"""Comparison tables for Section 4.7 of the paper.
Part A uses the batch table of the paper (results/tables/all_batches_v5.csv, all six procedures):
  * planned uniform audit in the manner of a label-budget design for an exact coverage test (Moussa 2027): every batch receives the
    number of labels that gives the exact one-sided test 80% power against a loss of five points;
  * labels that uniform auditing needs to match the detection of the reallocating protocol.
Part B uses the point-level re-run (results/compare/*.csv, written by compare.py; three gradient-boosting procedures):
  * learned error estimator against the joint-cell forecast (forecast error, AUROC, warnings);
  * prediction-powered and importance-sampled betting audits against the exact uniform audit at equal labels.
Outputs: results/tables/T13_*.csv, T14_*.csv, T15_*.csv and paper/fig_en/Fig9_compare.png"""
import functools, glob, json, os, sys, numpy as np, pandas as pd
from scipy.stats import binom, hypergeom
from sklearn.metrics import roc_auc_score
OUT = "../results/tables/"
d = pd.read_csv(OUT + "all_batches_v5.csv")
G = ["set", "data", "seed", "method", "alpha"]
d["sev"] = pd.cut(d["T"] - d.true, [-1, .05, .10, .20, 1], labels=["ok", "mild", "severe", "extreme"])


@functools.lru_cache(None)
def crit(m, alpha):
    return max(k for k in range(-1, m + 1) if binom.cdf(k, m, 1 - alpha) <= .05)


@functools.lru_cache(None)
def power(N, K, alpha, m):
    m = int(max(1, min(round(m), N))); return float(hypergeom.cdf(crit(m, round(alpha, 3)), N, K, m))


def pw(df, m):
    m = np.broadcast_to(np.asarray(m, float), (len(df),))
    return np.array([power(int(a), int(round(b * a)), float(c), int(round(e))) for a, b, c, e in zip(df.nb, df.true, df.alpha, m)])


def plan(alpha, delta=.05, target=.8):
    for n in range(5, 3000):
        if binom.cdf(crit(n, alpha), n, 1 - alpha - delta) >= target: return n


def realloc(df, warn, m, q=.1, cap=8):
    w = warn.astype(float); r = pd.Series(w, index=df.index).groupby([df[c] for c in G]).transform("mean").clip(lower=1e-9)
    mt = np.minimum(((m - (1 - r) * q * m) / r).clip(upper=cap * m).round(), df.nb)
    al = w * pw(df, mt) + (1 - w) * q * pw(df, m); lb = w * mt + (1 - w) * q * m
    return al, lb


def summ(df, al, lb):
    r = {}
    for t, tag in (("controlled", "B"), ("real shift", "R")):
        z = df.type == t
        for s in ("mild", "severe", "extreme"):
            k = z & (df.sev == s); r[f"{tag}_{s}"] = np.nanmean(al[k]) if k.sum() >= 10 else np.nan
        r[f"{tag}_fa"] = np.nanmean(al[z & ~df.fail]); r[f"{tag}_labels"] = np.nanmean(lb[z])
    z = df.type == "real, no shift"; r["N_fa"] = np.nanmean(al[z]); r["N_labels"] = np.nanmean(lb[z])
    return r


if "B" not in sys.argv[1:]:
    rows = []
    nplan = {a: plan(a) for a in (.1, .05)}; print("planned audit size (80% power against a five-point loss):", nplan)
    npl = np.minimum(d.alpha.map(nplan).values, d.nb.values)
    rows.append(dict(protocol="Planned uniform audit (80% power at a 5-point loss)", m=np.nan, **summ(d, pw(d, npl), npl.astype(float))))
    for m in (20, 50):
        al, lb = realloc(d, d.w_lf.values, m); rows.append(dict(protocol="Warning, then audit with reallocated labels", m=m, **summ(d, al, lb)))
        rows.append(dict(protocol="Uniform audit, m labels", m=m, **summ(d, pw(d, m), np.full(len(d), float(m)))))
    T13 = pd.DataFrame(rows); T13.round(3).to_csv(OUT + "T13_planned_vs_protocol.csv", index=False)
    pd.set_option("display.width", 250); print(T13.round(3).to_string())
    # labels per batch that uniform auditing needs to reach the detection of the reallocating protocol (budget 50)
    al50, lb50 = realloc(d, d.w_lf.values, 50)
    tgt = summ(d, al50, lb50); grid = list(range(10, 401, 5)); curve = []
    for m in grid: curve.append(dict(m=m, **summ(d, pw(d, m), np.full(len(d), float(m)))))
    C = pd.DataFrame(curve); C.round(4).to_csv(OUT + "T13b_uniform_curve.csv", index=False)
    need = {}
    for col in ("B_mild", "B_severe", "R_mild", "R_severe"):
        hit = C[C[col] >= tgt[col]]; need[col] = int(hit.m.iloc[0]) if len(hit) else None
    need["protocol_labels_B"] = round(tgt["B_labels"], 1); need["protocol_labels_R"] = round(tgt["R_labels"], 1); need["protocol_labels_N"] = round(tgt["N_labels"], 1)
    need["protocol"] = {k: round(v, 3) for k, v in tgt.items()}
    json.dump(need, open(OUT + "T13c_labels_needed.json", "w"), indent=1); print(need)

if "A" not in sys.argv[1:]:
    files = sorted(glob.glob("../results/compare/*.csv")); c = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    c["set"] = np.where(c.tid > 0, "CTR23", c.data.str.split("-").str[0].replace({"beijing_ms": "bjms", "appliances": "appl"}))
    c["grp"] = np.where(c.tid > 0, c.batch, np.where(c.batch.str.startswith("in-distribution"), "in-dist", "shift"))
    c["type"] = np.where(c.set == "CTR23", "controlled", np.where(c.grp == "in-dist", "real, no shift", "real shift"))
    c["T"] = 1 - c.alpha; c["fail"] = c.true < c["T"] - .05; c["margin"] = np.where(c.alpha == .1, .025, .0125)
    c["sev"] = pd.cut(c["T"] - c.true, [-1, .05, .10, .20, 1], labels=["ok", "mild", "severe", "extreme"])
    # reproducibility check against the original batch table
    raw = pd.concat([pd.read_csv(f) for f in glob.glob("../results/raw/*.csv")], ignore_index=True)
    mm = c.merge(raw[["data", "seed", "alpha", "batch", "method", "true", "f_2d", "disr"]], on=["data", "seed", "alpha", "batch", "method"], suffixes=("", "_o"))
    chk = dict(rows=len(c), matched=len(mm), max_cov_diff=float((mm.true - mm.true_o).abs().max()), max_f2d_diff=float((mm.f_2d - mm.f_2d_o).abs().max()),
               max_disr_diff=float((mm.disr - mm.disr_o).abs().max()), designs=len(files))
    print("reproducibility", chk)
    for f in ("2d", "learn"): c["e_" + f] = (c["f_" + f] - c.true).abs()
    c["e_nom"] = (c["T"] - c.true).abs()
    c["w_2d"] = c.f_2d < c["T"] - c.margin; c["w_learn"] = c.f_learn < c["T"] - c.margin; c["w_dis"] = c.disr > 1.25
    out = []
    for a in (.1, .05):
        for kind in ("Split-CP", "LW-CP", "CQR"):
            for t, sel in (("Benchmark", c.type == "controlled"), ("Real shift", c.type == "real shift"), ("Real, no shift", c.type == "real, no shift")):
                z = c[sel & (c.alpha == a) & c.method.str.startswith(kind)]
                r = dict(alpha=a, procedure=kind + "/HGB", setting=t, batches=len(z), failing=int(z.fail.sum()),
                         mae_nominal=z.e_nom.mean(), mae_joint=z.e_2d.mean(), mae_learned=z.e_learn.mean())
                ok = 0 < z.fail.sum() < len(z)
                r["auroc_joint"] = roc_auc_score(z.fail, -z.f_2d) if ok else np.nan
                r["auroc_learned"] = roc_auc_score(z.fail, -z.f_learn) if ok else np.nan
                r["auroc_ratio"] = roc_auc_score(z.fail, z.disr) if ok else np.nan
                for w in ("w_2d", "w_learn"):
                    ww = z[w] | z.w_dis
                    r[f"det_{w[2:]}"] = ww[z.fail].mean() if z.fail.sum() >= 10 else np.nan; r[f"fa_{w[2:]}"] = ww[~z.fail].mean()
                r["corr_cell"] = z.corr_cell.mean(); r["corr_learn"] = z.corr_learn.mean(); out.append(r)
    T14 = pd.DataFrame(out); T14.round(3).to_csv(OUT + "T14_forecast_comparison.csv", index=False)
    # audits at equal labels
    for m in (20, 50):
        c[f"ex{m}"] = np.where(c.nb >= m + 30, pw(c, m), np.nan)
    rows = []
    for m in (20, 50):
        for name, col in (("Exact uniform audit", f"ex{m}"), ("Prediction-powered audit (cell predictor)", f"ppi_cell{m}"),
                          ("Prediction-powered audit (learned predictor)", f"ppi_learn{m}"), ("Importance-sampled betting audit", f"isbet{m}")):
            r = dict(m=m, audit=name)
            for t, tag in (("controlled", "B"), ("real shift", "R")):
                z = c[c.type == t]
                for s in ("mild", "severe", "extreme"):
                    k = z[z.sev == s]; r[f"{tag}_{s}"] = k[col].mean() if len(k) >= 10 else np.nan
                r[f"{tag}_fa"] = z[~z.fail][col].mean()
            z = c[c.type == "real, no shift"]; r["N_fa"] = z[col].mean()
            # level at the boundary of the hypothesis: batches whose coverage lies within one point above the target
            k = c[(c.true >= c["T"]) & (c.true < c["T"] + .01)]; r["boundary_rate"] = k[col].mean(); r["boundary_n"] = len(k)
            rows.append(r)
    T15 = pd.DataFrame(rows); T15.round(3).to_csv(OUT + "T15_audit_comparison.csv", index=False)
    pd.set_option("display.width", 250); print(T14.round(3).to_string()); print(T15.round(3).to_string())
    json.dump(chk, open(OUT + "T15_reproducibility.json", "w"), indent=1)
    c.to_csv(OUT + "compare_batches.csv", index=False)

if "C" in sys.argv[1:] or len(sys.argv) == 1:
    # earlier comparison (superseded by compare2_tables.py): all ways of spending labels on the same batches (three gradient-boosting procedures, both targets)
    c = pd.read_csv(OUT + "compare_batches.csv")
    key = ["data", "seed", "alpha", "batch", "method"]
    x = c.merge(d[key + ["set", "w_lf", "a20", "a50", "s20", "s50", "u20", "u50"]], on=key, suffixes=("", "_d"))
    x["set"] = x["set_d"]; x["sev"] = pd.cut(x["T"] - x.true, [-1, .05, .10, .20, 1], labels=["ok", "mild", "severe", "extreme"])
    nplan = {a: plan(a) for a in (.1, .05)}; rows = []
    for m in (20, 50):
        exact = pw(x, m); lab = np.full(len(x), float(m))
        rows.append(dict(m=m, protocol="Exact audit of every batch", **summ(x, exact, lab)))
        rows.append(dict(m=m, protocol="Prediction-powered audit of every batch", **summ(x, x[f"ppi_learn{m}"].values, lab)))
        rows.append(dict(m=m, protocol="Importance-sampled betting audit of every batch", **summ(x, x[f"isbet{m}"].values, lab)))
        rows.append(dict(m=m, protocol="Sequential betting audit of every batch", **summ(x, x[f"s{m}"].values, x[f"u{m}"].values)))
        al, lb = realloc(x, x.w_lf.values, m); rows.append(dict(m=m, protocol="Warning, then exact audit with reallocated labels", **summ(x, al, lb)))
    npl = np.minimum(x.alpha.map(nplan).values, x.nb.values)
    rows.append(dict(m=np.nan, protocol="Planned exact audit of every batch (80% power at a five-point loss)", **summ(x, pw(x, npl), npl.astype(float))))
    T16 = pd.DataFrame(rows); T16.round(3).to_csv(OUT + "T16_all_protocols_hgb.csv", index=False)
    pd.set_option("display.width", 250); print(len(x), "batches"); print(T16.round(3).to_string())
