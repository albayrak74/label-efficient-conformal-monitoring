"""Further comparisons (Sections 3.8, 4.6 and 4.7 of the paper).
Same splits, seeds and models as compare.py / run_monitor.py (three procedures on gradient boosting). Adds
  * a calibrated learned error estimator (isotonic calibration with five-fold cross-fitting on the calibration sample);
  * a power-tuned prediction-powered audit (PPI++: the weight of the predictions is estimated from the labelled points);
  * an importance-sampled betting audit whose proposal uses the cell-based miss rates and a less conservative bet cap;
  * disjoint streams for the benchmark tasks whose test part has at least 1000 points: ten disjoint batches per stream,
    of which 1 or 2 come from the feature tail and 1, 3 or 5 from the high-noise half (prevalence 10-50%), the others being
    uniform random batches of the remaining test points.
python compare2.py ctr <OpenML task id> | bike | pm25 | metro | seoul | cal | kings | beijing_ms | appliances"""
import sys, os, warnings
import numpy as np, pandas as pd
from scipy.stats import norm
from sklearn.calibration import CalibratedClassifierCV
import compare as cp
rm = cp.rm
warnings.filterwarnings("ignore")
OUT = "../results/compare2/"; os.makedirs(OUT, exist_ok=True)
R = rm.R; MS = rm.MS; ALPHAS = rm.ALPHAS


def ppi_pp_reject(miss, fhat, m, alpha, rng):
    """power-tuned prediction-powered test: theta = lam*mean_N(f) + mean_m(miss - lam*f), lam = cov/((1+m/N) var f) clipped to [0,1]"""
    N = len(miss); idx = np.argsort(rng.random((R, N)), 1)[:, :m]; y = miss[idx]; f = fhat[idx]
    fc = f - f.mean(1, keepdims=True); yc = y - y.mean(1, keepdims=True)
    lam = np.clip((fc * yc).sum(1) / np.maximum((1 + m / N) * (fc ** 2).sum(1), 1e-12), 0, 1)
    d = y - lam[:, None] * f; theta = lam * fhat.mean() + d.mean(1)
    se = np.sqrt(np.maximum(d.var(1, ddof=1), 1e-12) / m * (1 - m / N) + lam ** 2 * fhat.var() / N)
    return float(np.mean(theta - alpha > norm.ppf(.95) * se))


def is_bet2(miss, fhat, m, alpha, rng, thr=20.0):
    """as compare.is_bet_reject but with the bet cap 0.9/alpha (wealth stays positive because X >= 0)"""
    N = len(miss); f = np.maximum(fhat, 1e-6); pi = .5 / N + .5 * f / f.sum()
    I = rng.choice(N, (R, m), p=pi); X = miss[I] / (N * pi[I])
    logK = np.zeros(R); rej = np.zeros(R, bool); S = np.zeros(R); S2 = np.zeros(R)
    for t in range(m):
        mean = (alpha + S) / (t + 1); var = (alpha * (1 - alpha) + S2 - S ** 2 / max(t, 1)) / (t + 1) if t > 0 else np.full(R, alpha * (1 - alpha))
        gap = mean - alpha; lam = np.clip(gap / (np.maximum(var, 1e-4) + gap ** 2), 0, .9 / alpha)
        logK += np.log1p(lam * (X[:, t] - alpha)); rej |= logK >= np.log(thr); S += X[:, t]; S2 += X[:, t] ** 2
    return float(rej.mean())


def procs(P, yc, alpha):
    j = (1, 2) if alpha == .10 else (0, 3); q = P["q"][:, list(j)]
    return j, {"Split-CP/HGB": dict(sc=np.abs(yc - P["mu"]), diff=P["sg"], kind="split"),
               "LW-CP/HGB": dict(sc=np.abs(yc - P["mu"]) / P["sg"], diff=P["sg"], kind="lw"),
               "CQR/HGB": dict(sc=np.maximum(q[:, 0] - yc, yc - q[:, 1]), diff=q[:, 1] - q[:, 0], kind="cqr")}


def batch_scores(v, B, yb, j):
    qb = B["q"][:, list(j)]
    if v["kind"] == "split": return np.abs(yb - B["mu"]), B["sg"]
    if v["kind"] == "lw": return np.abs(yb - B["mu"]) / B["sg"], B["sg"]
    return np.maximum(qb[:, 0] - yb, yb - qb[:, 1]), qb[:, 1] - qb[:, 0]


def evaluate(F, Zc, yc, batches, base, rng, streams=None):
    yc = (yc - F.m) / F.s; P = F.pred(Zc); rows, srows = [], []
    pre = {name: (F.pred(Zb), (yb - F.m) / F.s, Zb) for name, (Zb, yb) in batches.items()}
    for alpha in ALPHAS:
        j, meth = procs(P, yc, alpha)
        for k, v in meth.items():
            v["q"] = rm.qhat(v["sc"], alpha); v["miss"] = (v["sc"] > v["q"]).astype(float)
            Xc = np.c_[Zc, v["diff"], P["dis"], P["mu"]]; v["clf"] = None
            if 10 <= v["miss"].sum() <= len(v["miss"]) - 10:
                v["clf"] = CalibratedClassifierCV(cp.HGC(max_iter=200, learning_rate=.05, min_samples_leaf=20, random_state=base["seed"]),
                                                  method="isotonic", cv=5).fit(Xc, v["miss"])
        for name, (B, yb, Zb) in pre.items():
            dc5, db5 = rm.cells(P["dis"], B["dis"], 5)
            for k, v in meth.items():
                sc, dif = batch_scores(v, B, yb, j); miss = (sc > v["q"]).astype(float); N = len(miss)
                c5, b5 = rm.cells(v["diff"], dif, 5); cc, cb = c5 * 5 + dc5, b5 * 5 + db5
                cnt = np.bincount(cc, minlength=25); mis = np.bincount(cc, weights=v["miss"], minlength=25)
                rate = np.where(cnt > 0, mis / np.maximum(cnt, 1), v["miss"].mean()); fcell = rate[np.minimum(cb, 24)]
                fl = v["clf"].predict_proba(np.c_[Zb, dif, B["dis"], B["mu"]])[:, 1] if v["clf"] is not None else np.full(N, v["miss"].mean())
                r = dict(base, alpha=alpha, batch=name, nb=N, method=k, true=1 - miss.mean(), f_lcal=1 - fl.mean(),
                         corr_lcal=np.corrcoef(fl, miss)[0, 1] if miss.std() > 0 and fl.std() > 0 else np.nan)
                for m in MS:
                    if N < m + 30: continue
                    r[f"ppipp_lcal{m}"] = ppi_pp_reject(miss, fl, m, alpha, rng)
                    r[f"ppipp_cell{m}"] = ppi_pp_reject(miss, fcell, m, alpha, rng)
                    r[f"isbet2_cell{m}"] = is_bet2(miss, fcell, m, alpha, rng)
                rows.append(r)
        if streams:
            for sid, (Zs, ys, shifted, kind, prev, b) in streams.items():
                B = F.pred(Zs); yb = (ys - F.m) / F.s; dc5, db5 = rm.cells(P["dis"], B["dis"], 5)
                for k, v in meth.items():
                    sc, dif = batch_scores(v, B, yb, j); c5, b5 = rm.cells(v["diff"], dif, 5)
                    w2 = rm.cellw(c5 * 5 + dc5, b5 * 5 + db5)
                    srows.append(dict(base, alpha=alpha, stream=sid, kind=kind, prevalence=prev, pos=b, shifted=shifted, nb=len(yb),
                                      method=k, true=float((sc <= v["q"]).mean()), f_2d=float(np.average(1 - v["miss"], weights=w2)),
                                      disr=float(np.median(B["dis"]) / (np.median(P["dis"]) + 1e-12))))
    return rows, srows


def make_streams(Zt, yt, far, noisy, rng, seed):
    """disjoint streams of ten batches; shifted batches from the feature tail or the high-noise half, the rest uniform"""
    n = len(yt); nb = n // 10; out = {}
    for kind, pool, prevs in (("tail", np.where(far)[0], (1, 2)), ("noise", np.where(noisy)[0], (1, 3, 5))):
        for k in prevs:
            if k * nb > len(pool): continue
            for rep in range(2):
                sh = rng.choice(pool, k * nb, replace=False); rest = rng.permutation(np.setdiff1d(np.arange(n), sh))[: (10 - k) * nb]
                parts = [(sh[i * nb:(i + 1) * nb], True) for i in range(k)] + [(rest[i * nb:(i + 1) * nb], False) for i in range(10 - k)]
                order = rng.permutation(10)
                for b, o in enumerate(order):
                    idx, s = parts[o]; out[f"{kind}-{k}-{rep}-{b}"] = (Zt[idx], yt[idx], s, kind, k / 10, b)
    return out


def ctr(tid):
    t = rm.openml.tasks.get_task(tid, download_splits=False); ds = t.get_dataset()
    X, y, cat, names = ds.get_data(target=t.target_name, dataset_format="dataframe"); y = y.astype(float).values
    if len(y) > 10000:
        i = np.random.default_rng(123).permutation(len(y))[:10000]; X, y = X.iloc[i].reset_index(drop=True), y[i]
    catc = [c for c, b in zip(names, cat) if b or not pd.api.types.is_numeric_dtype(X[c])]; num = [c for c in X.columns if c not in catc]
    for c in catc: X[c] = X[c].astype(str)
    rows, srows = [], []
    for seed in rm.SEEDS:
        rng = np.random.default_rng(seed); p = rng.permutation(len(y)); n = len(y)
        itr, ic, it = p[: int(.6 * n)], p[int(.6 * n): int(.8 * n)], p[int(.8 * n):]
        pp = rm.prep(catc, num).fit(X.iloc[itr]); Z = lambda i: np.asarray(pp.transform(X.iloc[i]), float)
        Ztr, Zc, Zt = Z(itr), Z(ic), Z(it); F = cp.Reduced(Ztr, y[itr], seed, True)
        u = np.linalg.svd(Ztr - Ztr.mean(0), full_matrices=False)[2][0]; pr = np.abs((Zt - Ztr.mean(0)) @ u)
        far = pr >= np.quantile(pr, .75); d = F.alt.predict(Zt); noisy = d >= np.median(d)
        b = {"exchangeable": (Zt, y[it]), "feature_tail": (Zt[far], y[it][far]), "high_noise": (Zt[noisy], y[it][noisy])}
        st = make_streams(Zt, y[it], far, noisy, np.random.default_rng(30_000 + seed), seed) if len(it) >= 1000 else None
        r, s = evaluate(F, Zc, y[ic], b, dict(data=ds.name, tid=tid, seed=seed), np.random.default_rng(10_000 + seed), st)
        rows += r; srows += s
    return rows, srows


def real(design):
    import inspect, types
    src_code = inspect.getsource(rm.real); om = rm.openml
    if design == "seoul" and os.path.exists("../../data/seoul_46297.pq"):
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
    for seed in rm.SEEDS:
        rng = np.random.default_rng(seed)
        designs = [(src, groups)] if src is not None else [(~g, {k: g}) for k, g in groups.items()]
        for di, (s, grp) in enumerate(designs):
            si = rng.permutation(np.where(s)[0]); itr, ic, iin = si[:NTR], si[NTR:NTR + NCAL], si[NTR + NCAL:NTR + NCAL + 2000]
            pp = rm.prep(cat, num).fit(X.iloc[itr]); Z = lambda i: np.asarray(pp.transform(X.iloc[i]), float)
            F = cp.Reduced(Z(itr), y[itr], seed, False)
            b = {f"in-distribution-{j}": (Z(ii), y[ii]) for j, ii in enumerate(np.array_split(iin, max(1, len(iin) // 500))) if len(ii) >= 100}
            for k, g in grp.items():
                gi = rng.permutation(np.where(g)[0])[:2000]; b[k] = (Z(gi), y[gi])
            tag = design if src is not None else design + "-" + list(grp)[0]
            r, _ = evaluate(F, Z(ic), y[ic], b, dict(data=tag, tid=-1, seed=seed), np.random.default_rng(20_000 + 100 * seed + di))
            rows += r; cp.consume(rng, [len(v[1]) for v in b.values()])
    return rows, []


if __name__ == "__main__":
    a = sys.argv[1:]
    try:
        rows, srows = ctr(int(a[1])) if a[0] == "ctr" else real(a[0])
        pd.DataFrame(rows).to_csv(f"{OUT}{'_'.join(a)}.csv", index=False)
        if srows: pd.DataFrame(srows).to_csv(f"{OUT}streams_{'_'.join(a)}.csv", index=False)
        print(a, "done", flush=True)
    except Exception as e:
        import traceback; traceback.print_exc(); print(a, "FAILED", repr(e), flush=True)
