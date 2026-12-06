"""Comparison with alternative monitors at equal label budgets (Section 4.7 of the Evolving Systems version).

Re-runs the designs of run_monitor.py with the same splits and seeds for the three procedures built on gradient boosting
(Split-CP/HGB, LW-CP/HGB, CQR/HGB) and keeps point-level information, so that monitors needing more than batch summaries
can be evaluated on the same batches:
  * learned error estimator: a classifier trained on the calibration sample to predict whether a point is missed by its interval,
    from the inputs, the predicted difficulty and the model disagreement (label-free; in the spirit of Amoukou et al. 2024);
  * prediction-powered audit: m uniformly drawn labels plus label-free predictions of the miss indicator for the whole batch,
    one-sided z-test on the debiased miss rate (Angelopoulos et al. 2023; approximate level);
  * importance-sampled betting audit: m labels drawn with probability proportional to the predicted miss probability (defensive
    mixture with the uniform design), Horvitz-Thompson increments and a betting test with Ville's inequality (finite-sample level);
  * the exact uniform audit of the paper (its power is computed exactly in compare_tables.py).
The random generator is consumed exactly as in run_monitor.py, so that splits, batches and models are identical; coverage values
are checked against results/raw in compare_tables.py.
python compare.py ctr <tid> | bike | pm25 | metro | seoul | cal | kings | beijing_ms | appliances"""
import sys, warnings, os
import numpy as np, pandas as pd, openml
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor as HGB, RandomForestRegressor, HistGradientBoostingClassifier as HGC
from sklearn.model_selection import cross_val_predict, KFold
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
import types
if "torch" not in sys.modules:                      # run_monitor imports torch for the neural quantile model, which is not needed here
    try: import torch  # noqa: F401
    except ImportError:
        _t = types.ModuleType("torch"); _t.set_num_threads = lambda n: None; _t.nn = types.ModuleType("torch.nn"); _t.nn.Module = object
        sys.modules["torch"] = _t; sys.modules["torch.nn"] = _t.nn
import run_monitor as rm
warnings.filterwarnings("ignore")
ALPHAS, SEEDS, MS, R = rm.ALPHAS, rm.SEEDS, rm.MS, rm.R
QS = rm.QS
OUT = "../results/compare/"; os.makedirs(OUT, exist_ok=True)


class Reduced:
    """the models of run_monitor.Fitted that the gradient-boosting procedures and the warning need (same seeds and settings)"""
    def __init__(self, Ztr, ytr, seed, need_alt):
        self.m, self.s = ytr.mean(), ytr.std() + 1e-12
        t = (ytr - self.m) / self.s; kf = KFold(2, shuffle=True, random_state=seed)
        h = lambda **k: HGB(max_iter=300, early_stopping=True, random_state=seed, **k)
        self.mu = h().fit(Ztr, t); self.mlp = rm.mlp(seed).fit(Ztr, t)
        ah = np.abs(t - cross_val_predict(h(), Ztr, t, cv=kf))
        self.sg = h(loss="absolute_error").fit(Ztr, ah)
        self.alt = RandomForestRegressor(100, min_samples_leaf=10, n_jobs=1, random_state=seed).fit(Ztr, ah) if need_alt else None
        self.q = [h(loss="quantile", quantile=a).fit(Ztr, t) for a in QS]

    def pred(self, Z):
        mu = self.mu.predict(Z)
        return dict(mu=mu, sg=np.maximum(self.sg.predict(Z), 1e-3), q=np.sort(np.c_[[m.predict(Z) for m in self.q]].T, 1),
                    dis=np.abs(mu - self.mlp.predict(Z)))


def consume(rng, sizes, nproc=6):
    """advance the generator exactly as the audits of run_monitor.evaluate do (two targets, six procedures, two audit sizes)"""
    for alpha in ALPHAS:
        for n in sizes:
            for _ in range(nproc):
                for m in MS:
                    if n < m + 30: continue
                    for _ in range(R): rng.choice(n, m, replace=False)


def ppi_reject(miss, fhat, m, alpha, rng):
    """share of R uniform draws of m labels in which the prediction-powered test rejects H0: miss rate <= alpha"""
    N = len(miss); idx = np.argsort(rng.random((R, N)), 1)[:, :m]
    d = miss[idx] - fhat[idx]; theta = fhat.mean() + d.mean(1)
    se = np.sqrt(d.var(1, ddof=1) / m * (1 - m / N) + 1e-12)
    return float(np.mean(theta - alpha > norm.ppf(.95) * se))


def is_bet_reject(miss, fhat, m, alpha, rng, thr=20.0):
    """importance-sampled betting audit: labels drawn with replacement from pi = 0.5/N + 0.5 fhat/sum(fhat);
    X = miss/(N pi) is unbiased for the miss rate and lies in [0, 2]; wealth prod(1 + lam (X - alpha)) with 0 <= lam <= 0.5/alpha"""
    N = len(miss); f = np.maximum(fhat, 1e-6); pi = .5 / N + .5 * f / f.sum()
    I = rng.choice(N, (R, m), p=pi); X = miss[I] / (N * pi[I])
    logK = np.zeros(R); rej = np.zeros(R, bool); S = np.zeros(R); S2 = np.zeros(R)
    for t in range(m):
        mean = (alpha + S) / (t + 1); var = (alpha * (1 - alpha) + S2 - S ** 2 / max(t, 1)) / (t + 1) if t > 0 else np.full(R, alpha * (1 - alpha))
        gap = mean - alpha; lam = np.clip(gap / (np.maximum(var, 1e-4) + gap ** 2), 0, .5 / alpha)
        x = X[:, t]; logK += np.log1p(lam * (x - alpha)); rej |= logK >= np.log(thr); S += x; S2 += x ** 2
    return float(rej.mean())


def evaluate(F, Zc, yc, batches, base, rng):
    yc = (yc - F.m) / F.s; P = F.pred(Zc); rows = []
    pre = {name: (F.pred(Zb), (yb - F.m) / F.s, Zb) for name, (Zb, yb) in batches.items()}
    for alpha in ALPHAS:
        j = (1, 2) if alpha == .10 else (0, 3); q = P["q"][:, list(j)]
        meth = {"Split-CP/HGB": dict(sc=np.abs(yc - P["mu"]), diff=P["sg"], kind="split"),
                "LW-CP/HGB": dict(sc=np.abs(yc - P["mu"]) / P["sg"], diff=P["sg"], kind="lw"),
                "CQR/HGB": dict(sc=np.maximum(q[:, 0] - yc, yc - q[:, 1]), diff=q[:, 1] - q[:, 0], kind="cqr")}
        for k, v in meth.items():
            v["q"] = rm.qhat(v["sc"], alpha); v["miss"] = (v["sc"] > v["q"]).astype(float)
            # learned error estimator on the calibration sample (features: inputs, difficulty, disagreement, prediction)
            Xc = np.c_[Zc, v["diff"], P["dis"], P["mu"]]
            v["clf"] = HGC(max_iter=200, learning_rate=.05, min_samples_leaf=20, random_state=base["seed"]).fit(Xc, v["miss"]) \
                if 0 < v["miss"].sum() < len(v["miss"]) else None
        for name, (B, yb, Zb) in pre.items():
            dc5, db5 = rm.cells(P["dis"], B["dis"], 5); qb = B["q"][:, list(j)]
            for k, v in meth.items():
                if v["kind"] == "split": sc, dif = np.abs(yb - B["mu"]), B["sg"]
                elif v["kind"] == "lw": sc, dif = np.abs(yb - B["mu"]) / B["sg"], B["sg"]
                else: sc, dif = np.maximum(qb[:, 0] - yb, yb - qb[:, 1]), qb[:, 1] - qb[:, 0]
                miss = (sc > v["q"]).astype(float); N = len(miss)
                c5, b5 = rm.cells(v["diff"], dif, 5); cc, cb = c5 * 5 + dc5, b5 * 5 + db5
                w2 = rm.cellw(cc, cb); f2d = 1 - np.average(v["miss"], weights=w2)
                # point-level miss prediction from the joint cells (calibration miss rate of the cell, overall rate if empty)
                kk = 25; cnt = np.bincount(cc, minlength=kk); mis = np.bincount(cc, weights=v["miss"], minlength=kk)
                rate = np.where(cnt > 0, mis / np.maximum(cnt, 1), v["miss"].mean()); fcell = rate[np.minimum(cb, kk - 1)]
                flearn = v["clf"].predict_proba(np.c_[Zb, dif, B["dis"], B["mu"]])[:, 1] if v["clf"] is not None else np.full(N, v["miss"].mean())
                r = dict(base, alpha=alpha, batch=name, nb=N, method=k, true=1 - miss.mean(), f_2d=f2d, f_learn=1 - flearn.mean(),
                         disr=np.median(B["dis"]) / (np.median(P["dis"]) + 1e-12),
                         corr_cell=np.corrcoef(fcell, miss)[0, 1] if miss.std() > 0 and fcell.std() > 0 else np.nan,
                         corr_learn=np.corrcoef(flearn, miss)[0, 1] if miss.std() > 0 and flearn.std() > 0 else np.nan)
                for m in MS:
                    if N < m + 30: continue
                    r[f"ppi_cell{m}"] = ppi_reject(miss, fcell, m, alpha, rng)
                    r[f"ppi_learn{m}"] = ppi_reject(miss, flearn, m, alpha, rng)
                    r[f"isbet{m}"] = is_bet_reject(miss, flearn, m, alpha, rng)
                rows.append(r)
    return rows


def ctr(tid):
    t = openml.tasks.get_task(tid, download_splits=False); ds = t.get_dataset()
    X, y, cat, names = ds.get_data(target=t.target_name, dataset_format="dataframe"); y = y.astype(float).values
    if len(y) > 10000:
        i = np.random.default_rng(123).permutation(len(y))[:10000]; X, y = X.iloc[i].reset_index(drop=True), y[i]
    catc = [c for c, b in zip(names, cat) if b or not pd.api.types.is_numeric_dtype(X[c])]; num = [c for c in X.columns if c not in catc]
    for c in catc: X[c] = X[c].astype(str)
    rows = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed); p = rng.permutation(len(y)); n = len(y)
        itr, ic, it = p[: int(.6 * n)], p[int(.6 * n): int(.8 * n)], p[int(.8 * n):]
        pp = rm.prep(catc, num).fit(X.iloc[itr]); Z = lambda i: np.asarray(pp.transform(X.iloc[i]), float)
        Ztr, Zc, Zt = Z(itr), Z(ic), Z(it); F = Reduced(Ztr, y[itr], seed, True)
        u = np.linalg.svd(Ztr - Ztr.mean(0), full_matrices=False)[2][0]; pr = np.abs((Zt - Ztr.mean(0)) @ u)
        far = pr >= np.quantile(pr, .75); d = F.alt.predict(Zt); noisy = d >= np.median(d)
        b = {"exchangeable": (Zt, y[it]), "feature_tail": (Zt[far], y[it][far]), "high_noise": (Zt[noisy], y[it][noisy])}
        rows += evaluate(F, Zc, y[ic], b, dict(data=ds.name, tid=tid, seed=seed), np.random.default_rng(10_000 + seed))
    return rows


def real(design):
    """same data preparation as run_monitor.real; the generator is advanced as there so that later designs get the same rows"""
    import inspect
    src_code = inspect.getsource(rm.real)
    NTR, NCAL = 5000, 2000; src = None
    if design == "appliances" and not os.path.exists("../../data/energydata_complete.csv"):
        raise FileNotFoundError("place energydata_complete.csv (UCI 374) in ../../data/")
    # reuse the loading code of run_monitor.real up to the construction of X, y, cat, src, groups
    om = openml
    if design == "seoul" and os.path.exists("../../data/seoul_46297.pq"):
        # the ARFF file of OpenML data set 46297 is no longer served (HTTP 404); the parquet copy from data.openml.org is identical
        class _DS:
            def get_data(self, **k): return (pd.read_parquet("../../data/seoul_46297.pq"), None, None, None)
        om = types.SimpleNamespace(datasets=types.SimpleNamespace(get_dataset=lambda *a, **k: _DS()))
    loc = {"design": design, "np": np, "pd": pd, "openml": om}
    body = src_code.split("\n", 1)[1]; body = body[: body.index("    y = np.asarray(y, float)")]
    exec(compile("\n".join(l[4:] for l in body.splitlines()), "real_load", "exec"), loc)
    X, y, cat, src, groups, NTR, NCAL = loc["X"], loc["y"], loc["cat"], loc["src"], loc["groups"], loc["NTR"], loc["NCAL"]
    y = np.asarray(y, float); X = X.copy()
    for c in cat: X[c] = X[c].astype(str)
    num = [c for c in X.columns if c not in cat]; rows = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        designs = [(src, groups)] if src is not None else [(~g, {k: g}) for k, g in groups.items()]
        for di, (s, grp) in enumerate(designs):
            si = rng.permutation(np.where(s)[0]); itr, ic, iin = si[:NTR], si[NTR:NTR + NCAL], si[NTR + NCAL:NTR + NCAL + 2000]
            pp = rm.prep(cat, num).fit(X.iloc[itr]); Z = lambda i: np.asarray(pp.transform(X.iloc[i]), float)
            F = Reduced(Z(itr), y[itr], seed, False)
            b = {f"in-distribution-{j}": (Z(ii), y[ii]) for j, ii in enumerate(np.array_split(iin, max(1, len(iin) // 500))) if len(ii) >= 100}
            for k, g in grp.items():
                gi = rng.permutation(np.where(g)[0])[:2000]; b[k] = (Z(gi), y[gi])
            tag = design if src is not None else design + "-" + list(grp)[0]
            rows += evaluate(F, Z(ic), y[ic], b, dict(data=tag, tid=-1, seed=seed), np.random.default_rng(20_000 + 100 * seed + di))
            consume(rng, [len(v[1]) for v in b.values()])          # keep the original generator in step for the next design
    return rows


if __name__ == "__main__":
    a = sys.argv[1:]
    try:
        rows = ctr(int(a[1])) if a[0] == "ctr" else real(a[0])
        pd.DataFrame(rows).to_csv(f"{OUT}{'_'.join(a)}.csv", index=False); print(a, "done", flush=True)
    except Exception as e:
        import traceback; traceback.print_exc(); print(a, "FAILED", repr(e), flush=True)
