"""Additional analyses: (1) add two new real-shift designs, (2) trigger-then-audit protocol,
(3) sequential (betting) audits without replacement, (4) exact level of the binomial audit
under sampling without replacement. Writes tables_new/*.csv and tables_new/stats_new.json"""
import json, numpy as np, pandas as pd
from scipy.stats import binom, hypergeom
from sklearn.metrics import roc_auc_score
OUT = "tables_new"; import os; os.makedirs(OUT, exist_ok=True)
d0 = pd.read_csv("tables/all_batches.csv")
names_new = {"beijing_ms": "Beijing six held-out stations", "appliances": "Appliances energy Mar-May 2016"}
new = []
for k in names_new:
    x = pd.read_csv(f"results_new/{k}.csv"); x["set"] = k
    x["grp"] = np.where(x.batch.str.startswith("in-distribution"), "in-dist", "shift"); new.append(x)
n = pd.concat(new, ignore_index=True)
n["key"] = n.set + " | " + n.grp; n["T"] = 1 - n.alpha; n["fail"] = n.true < n["T"] - .05
n["kind"] = n.method.str.split("/").str[0]; n["base"] = n.method.str.split("/").str[1]
n["type"] = np.where(n.grp == "in-dist", "real, no shift", "real shift"); n["margin"] = np.where(n.alpha == .1, .025, .0125)
for f in ("cell", "2d"): n["w_" + f] = n["f_" + f] < n["T"] - n.margin
n["w_dis"] = n.disr > 1.25; n["w_any"] = n.w_2d | n.w_dis
n["setting"] = np.where(n.grp == "in-dist", "Real data: no shift", n.set.map(names_new))
n["w_fore"] = n.w_2d; n["w_lf"] = n.w_any
for m in (20, 50): n[f"h{m}"] = 1 - (1 - n.w_lf.astype(float)) * (1 - n[f"a{m}"])
n["e_nom"] = (n["T"] - n.true).abs()
for f in ["dr", "cell", "dis", "2d"]: n["e_" + f] = (n["f_" + f] - n.true).abs()
d = pd.concat([d0, n[d0.columns.intersection(n.columns)]], ignore_index=True)
for m in (20, 50): d[f"t{m}"] = d.w_lf.astype(float) * d[f"a{m}"]          # trigger-then-audit alarm probability
d.to_csv(f"{OUT}/all_batches_v5.csv", index=False)

# ---- (4) level of the binomial audit when labels are drawn without replacement from a finite batch
def crit(m, alpha): return max(k for k in range(-1, m + 1) if binom.cdf(k, m, 1 - alpha) <= .05)
lev = []
for alpha in (.1, .05):
    for m in (20, 50):
        c = crit(m, alpha); worst = 0
        for N in sorted(d.nb.unique()):
            if N < m + 30: continue
            K = int(np.ceil((1 - alpha) * N))                 # fewest covered points allowed under H0
            worst = max(worst, hypergeom.cdf(c, N, K, m))
        lev.append(dict(alpha=alpha, m=m, crit=c, binom_level=binom.cdf(c, m, 1 - alpha), worst_hypergeom_level=worst))
lev = pd.DataFrame(lev); lev.to_csv(f"{OUT}/T_level.csv", index=False); print(lev)

# ---- (3) sequential betting audit, sampling without replacement (Waudby-Smith & Ramdas 2020 style)
def seq_audit(N, K, alpha, budget, R, rng, thr=20.0):
    """miss indicators Z (N-K ones); H0: miss rate <= alpha. Returns rejection prob and mean labels used"""
    M0 = alpha * N; rej = np.zeros(R, bool); used = np.full(R, budget)
    Z = np.zeros((R, N), np.int8); Z[:, : N - K] = 1
    Z = rng.permuted(Z, axis=1)[:, :budget].astype(float)
    logK = np.zeros(R); S = np.zeros(R); est = np.full(R, alpha)          # running mean estimate, starts at alpha
    alive = np.ones(R, bool)
    for t in range(budget):
        mu = np.clip((M0 - S) / (N - t), 0, 1)
        var = np.maximum(est * (1 - est), 1e-3); gap = est - mu
        lam = np.clip(gap / (var + gap ** 2), 0, 0.9 / np.maximum(mu, 1e-6)); lam = np.where(mu <= 0, 0, lam)
        z = Z[:, t]; logK = logK + np.where(alive, np.log1p(lam * (z - mu)), 0)
        S = S + z; est = (alpha + S) / (t + 2)                                # shrunk towards alpha
        hit = alive & (logK >= np.log(thr)); rej |= hit; used[hit] = t + 1; alive &= ~hit
        if mu.max() > 1 or (mu <= 0).all(): pass
    return rej.mean(), used.mean()
rng = np.random.default_rng(2026); R = 300; rows = []
for i, r in enumerate(d.itertuples()):
    N = int(r.nb); K = int(round(r.true * N)); out = {}
    for m in (20, 50, 100):
        if N < m + 30: out[f"s{m}"], out[f"u{m}"] = np.nan, np.nan; continue
        out[f"s{m}"], out[f"u{m}"] = seq_audit(N, K, r.alpha, m, R, rng)
    rows.append(out)
S = pd.DataFrame(rows, index=d.index); d = pd.concat([d, S], axis=1)
# sequential null check at the H0 boundary
chk = []
for alpha in (.1, .05):
    for N in (100, 500, 2000):
        K = int(np.ceil((1 - alpha) * N)); p, _ = seq_audit(N, K, alpha, 100, 4000, rng); chk.append(dict(alpha=alpha, N=N, seq_level_100=p))
pd.DataFrame(chk).to_csv(f"{OUT}/T_seq_level.csv", index=False); print(pd.DataFrame(chk))
d.to_csv(f"{OUT}/all_batches_v5.csv", index=False)
