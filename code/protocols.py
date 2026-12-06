"""Label-budget protocols (Section 3.4, Section 4.6, Table 10, Fig. 7).
Input: ../results/tables/all_batches_v5.csv. Output: ../results/tables/T11_*.csv, T12_protocol_robustness.csv, T_trigger_audit_sweep.csv,
T_trigger_by_severity.csv, T_level_allm.csv and paper/fig_en/Fig7_protocols.png (Fig. 7 of the paper)."""
import functools, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import binom, hypergeom

OUT = "../results/tables/"
d = pd.read_csv(OUT + "all_batches_v5.csv")
G = ["set", "data", "seed", "method", "alpha"]            # a stream = the batches of one deployment (task or design, seed, procedure, target)


@functools.lru_cache(None)
def crit(m, alpha):
    """largest number of covered audit points at which the exact one-sided binomial test rejects at the 5% level"""
    return max(k for k in range(-1, m + 1) if binom.cdf(k, m, 1 - alpha) <= .05)


def power(N, true, alpha, m):
    """exact rejection probability when m labels are drawn without replacement from a batch of N points"""
    m = int(max(1, min(round(m), N))); K = int(round(true * N))
    return hypergeom.cdf(crit(m, round(alpha, 3)), N, K, m)


def realloc(d, warn, m, q=0.0, cap=8):
    """warning-then-audit with the labels saved on unflagged batches given to flagged ones, plus background audits of a share q"""
    d = d.copy(); d["w"] = warn.astype(float)
    r = d.groupby(G).w.transform("mean").clip(lower=1e-9)
    mt = np.minimum(((m - (1 - r) * q * m) / r).clip(upper=cap * m).round(), d.nb)   # never more labels than points
    pt = np.array([power(a, b, c, e) for a, b, c, e in zip(d.nb, d.true, d.alpha, mt)])
    pb = np.array([power(a, b, c, m) for a, b, c in zip(d.nb, d.true, d.alpha)])
    d["alarm"] = d.w * pt + (1 - d.w) * q * pb; d["labels"] = d.w * mt + (1 - d.w) * q * m
    return d


d["sev"] = pd.cut(d["T"] - d.true, [-1, .05, .10, .20, 1], labels=["ok(<.05)", "mild .05-.10", "severe .10-.20", "extreme >.20"])
d.groupby(["type", "sev"], observed=True).agg(n=("w_lf", "size"), trigger=("w_lf", "mean")).round(3).to_csv(OUT + "T_trigger_by_severity.csv")

# level of the exact audit under sampling without replacement, every batch size and audit size up to 400
Ns = sorted(set(d.nb.astype(int))); rows = []
for alpha in (.1, .05):
    for m in range(1, 401):
        c = crit(m, alpha)
        w = max((hypergeom.cdf(c, N, int(np.ceil((1 - alpha) * N)), m) for N in Ns if N >= m), default=np.nan)
        rows.append((alpha, m, c, binom.cdf(c, m, 1 - alpha) if c >= 0 else 0, w))
pd.DataFrame(rows, columns=["alpha", "m", "crit", "binom", "hyper_worst"]).to_csv(OUT + "T_level_allm.csv", index=False)

# background-share sweep at equal labels
out = []
for m in (20, 50):
    for q in (0, .1, .25, .5):
        v = realloc(d, d.w_lf, m, q=q)
        for (t, s), g in v.groupby(["type", "sev"], observed=True): out.append(dict(m=m, q=q, type=t, sev=str(s), alarm=g.alarm.mean(), labels=g.labels.mean()))
        lab = v.groupby(G).labels.transform("mean")
        alw = np.array([power(a, b, c, e) for a, b, c, e in zip(d.nb, d.true, d.alpha, lab)])
        for (t, s), g in d.assign(alarm=alw, labels=lab).groupby(["type", "sev"], observed=True):
            out.append(dict(m=m, q=f"always@same({q})", type=t, sev=str(s), alarm=g.alarm.mean(), labels=g.labels.mean()))
pd.DataFrame(out).round(3).to_csv(OUT + "T_trigger_audit_sweep.csv", index=False)

# Table 10
rows = []
for m in (20, 50):
    v = realloc(d, d.w_lf, m, q=.1); lab = v.groupby(G).labels.transform("mean")
    alw = np.array([power(a, b, c, e) for a, b, c, e in zip(d.nb, d.true, d.alpha, lab)])
    fix = np.array([power(a, b, c, m) for a, b, c in zip(d.nb, d.true, d.alpha)])
    P = {"Audit every batch, m labels": (fix, np.full(len(d), m)), "Audit every batch, same labels as protocol": (alw, lab.values),
         "Warning then audit, m labels": (d.w_lf.values * fix, d.w_lf.values * m),
         "Warning then audit, reallocated labels + 10% background audits": (v.alarm.values, v.labels.values),
         "Sequential betting audit, at most m labels": (d[f"s{m}"].values, d[f"u{m}"].values)}
    for name, (al, lb) in P.items():
        x = d.assign(al=al, lb=lb); r = dict(m=m, protocol=name)
        for t, tag in (("controlled", "B"), ("real shift", "R")):
            z = x[x.type == t]
            for s_ in ["mild .05-.10", "severe .10-.20", "extreme >.20"]:
                zz = z[z.sev == s_]; r[f"{tag}_{s_.split()[0]}"] = zz.al.mean() if len(zz) >= 10 else np.nan
            r[f"{tag}_fa"] = z[~z.fail].al.mean(); r[f"{tag}_labels"] = z.lb.mean()
        z = x[x.type == "real, no shift"]; r["N_fa"] = z.al.mean(); r["N_labels"] = z.lb.mean(); rows.append(r)
TP = pd.DataFrame(rows); TP.round(3).to_csv(OUT + "T11_protocols_equal_budget.csv", index=False); print(TP.round(3).to_string())

# Fig. 7 of the paper
plt.rcParams.update({"font.size": 9, "font.family": "Liberation Sans", "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
plot = TP[TP.m == 50].set_index("protocol")
names = {"Audit every batch, same labels as protocol": "Audit every batch (same labels)", "Warning then audit, m labels": "Warning, then 50-label audit",
         "Warning then audit, reallocated labels + 10% background audits": "Warning, then audit with reallocated labels",
         "Sequential betting audit, at most m labels": "Sequential betting audit (≤ 50 labels)"}
cols = ["#7f7f7f", "#9ecae1", "#0072B2", "#E69F00"]
fig, axs = plt.subplots(1, 2, figsize=(6.85, 2.9), gridspec_kw=dict(width_ratios=[2, 3]), sharey=True)
for ax, (tag, sevs, title) in zip(axs, [("B", ["mild", "severe"], "Controlled covariate shift"), ("R", ["mild", "severe", "extreme"], "Real shift")]):
    xs = np.arange(len(sevs))
    for i, (p, lab) in enumerate(names.items()): ax.bar(xs + (i - 1.5) * .2, [plot.loc[p, f"{tag}_{s}"] for s in sevs], .19, color=cols[i], label=lab)
    ax.set_xticks(xs); ax.set_xticklabels([{"mild": "5–10 points", "severe": "10–20 points", "extreme": "> 20 points"}[s] for s in sevs], fontsize=7)
    ax.set_title(title, loc="left"); ax.set_ylim(0, 1.05); ax.set_xlabel("Coverage loss of the batch")
axs[0].set_ylabel("Share of failing batches flagged")
for ax, l in zip(axs, "ab"): ax.text(-0.12 if l == "a" else -0.06, 1.04, l, transform=ax.transAxes, fontweight="bold", fontsize=10)
fig.legend(*axs[0].get_legend_handles_labels(), ncol=2, loc="upper center", bbox_to_anchor=(.5, 1.13), fontsize=8)
import os; os.makedirs("paper/fig_en", exist_ok=True); fig.savefig("paper/fig_en/Fig7_protocols.png", dpi=600, bbox_inches="tight"); plt.close(fig)

# numbers quoted in the text
print("warning rate by type", d.groupby("type").w_lf.mean().round(3).to_dict())
e = d[(d.type == "real shift") & (d.sev == "extreme >.20")]; miss = e[e.w_lf == 0]
print("extreme real-shift batches", len(e), "missed", len(miss), miss.setting.value_counts(normalize=True).round(3).to_dict(), "seq labels", round(e.u50.mean(), 1))
sw = pd.DataFrame(out); print(sw[(sw.m == 50) & (sw.sev.isin(["extreme >.20", "severe .10-.20", "mild .05-.10"]))].pivot_table(index="q", columns=["type", "sev"], values="alarm").round(3).to_string())
L = pd.read_csv(OUT + "T_level_allm.csv"); print("level max", L.hyper_worst.max(), "exceeds binom:", int((L.hyper_worst > L.binom + 1e-12).sum()), "exceeds .05:", int((L.hyper_worst > .05).sum()))
for m in (20, 50): print(m, "not audited share", round(d[f"a{m}"].isna().mean(), 4), d[d[f"a{m}"].isna()].type.unique())
fix20 = np.array([power(a, b, c, 20) for a, b, c in zip(d.nb, d.true, d.alpha)]); fix50 = np.array([power(a, b, c, 50) for a, b, c in zip(d.nb, d.true, d.alpha)])
print("mean abs diff exact vs simulated", np.nanmean(np.abs(fix20 - d.a20)).round(4), np.nanmean(np.abs(fix50 - d.a50)).round(4))
print("streams", d.groupby(G).ngroups, d.groupby(G).size().describe()[["min", "50%", "max"]].to_dict())

# ---------------------------------------------------------------------------------------------------------------------
# Robustness of the label-budget comparison (Online Resource 1, sheet ProtocolRobustness)
def summarise(x, al, lb, name, m, extra):
    x = x.assign(al=al, lb=lb); r = dict(m=m, protocol=name, **extra)
    for t, tag in (("controlled", "B"), ("real shift", "R")):
        z = x[x.type == t]
        for s_ in ["mild .05-.10", "severe .10-.20", "extreme >.20"]:
            zz = z[z.sev == s_]; r[f"{tag}_{s_.split()[0]}"] = zz.al.mean() if len(zz) >= 10 else np.nan
        r[f"{tag}_fa"] = z[~z.fail].al.mean(); r[f"{tag}_labels"] = z.lb.mean()
    z = x[x.type == "real, no shift"]; r["N_fa"] = z.al.mean(); r["N_labels"] = z.lb.mean(); return r

def online(d, m, q=.1, cap=8, G=G):
    """causal variant: every batch adds m labels to a bank; a flagged batch spends the bank (at most cap*m and the batch size),
    an unflagged batch is charged the expected cost q*m of a background audit. Uses only the warnings seen so far."""
    d = d.assign(_o=(d.grp == "in-dist").map({True: 0, False: 1})).sort_values(G + ["_o", "batch"])
    alarm = np.zeros(len(d)); labels = np.zeros(len(d)); pos = {ix: i for i, ix in enumerate(d.index)}
    for _, g in d.groupby(G, sort=False):
        bank = 0.0
        for r in g.itertuples():
            bank += m; i = pos[r.Index]
            if r.w_lf:
                use = int(min(bank, cap * m, r.nb)); bank -= use; labels[i] = use; alarm[i] = power(r.nb, r.true, r.alpha, use) if use >= 1 else 0.0
            else:
                bank -= q * m; labels[i] = q * m; alarm[i] = q * power(r.nb, r.true, r.alpha, m)
    return pd.Series(alarm, index=d.index).reindex(dfull.index).values, pd.Series(labels, index=d.index).reindex(dfull.index).values

dfull = d; rob = []
G_task = ["set", "data", "method", "alpha"]                     # alternative stream: all seeds of a task or design pooled
for m in (20, 50):
    for label, sub, GG in [("deployment streams, both targets", d, G), ("deployment streams, target 0.90", d[d.alpha == .1], G),
                           ("deployment streams, target 0.95", d[d.alpha == .05], G), ("streams pooled over seeds, both targets", d, G_task)]:
        G_save = G; G = GG
        v = realloc(sub, sub.w_lf, m, q=.1); lab = v.groupby(GG).labels.transform("mean")
        alw = np.array([power(a, b, c, e) for a, b, c, e in zip(sub.nb, sub.true, sub.alpha, lab)])
        rob.append(summarise(sub, alw, lab.values, "Audit every batch, same labels per stream", m, dict(variant=label)))
        rob.append(summarise(sub, v.alarm.values, v.labels.values, "Warning then audit, reallocated labels", m, dict(variant=label)))
        G = G_save
    al, lb = online(d, m); x = d.assign(lb=lb); lab = x.groupby(G).lb.transform("mean")
    alw = np.array([power(a, b, c, e) for a, b, c, e in zip(d.nb, d.true, d.alpha, lab)])
    rob.append(summarise(d, alw, lab.values, "Audit every batch, same labels per stream", m, dict(variant="online label bank, both targets")))
    rob.append(summarise(d, al, lb, "Warning then audit, online label bank", m, dict(variant="online label bank, both targets")))
ROB = pd.DataFrame(rob); ROB.round(3).to_csv(OUT + "T12_protocol_robustness.csv", index=False)
pd.set_option("display.width", 260); print(ROB.round(3).drop(columns=["B_extreme"]).to_string())

# level of the binomial audit under sampling without replacement for every batch size 20..5000 and every audit size up to 400
worst = 0.0; bad = 0
for alpha in (.1, .05):
    Ns = np.arange(20, 5001); Ks = np.ceil((1 - alpha) * Ns - 1e-9).astype(int)
    for m in range(1, 401):
        c = crit(m, alpha)
        if c < 0: continue
        ok = Ns >= m; h = hypergeom.cdf(c, Ns[ok], Ks[ok], m); worst = max(worst, h.max()); bad += int((h > binom.cdf(c, m, 1 - alpha) + 1e-12).sum())
print("general level check: worst", round(worst, 4), "cases above the binomial level", bad)
