"""Third round of comparisons (Sections 3.8 and 4.7): conformal test martingales and prediction-powered audits inside the protocol.
Same splits, seeds and models as compare.py / compare2.py (three procedures on gradient boosting). For every batch it records
  * an unweighted conformal test martingale on the audited points (Vovk et al. 2021): sequential conformal p-values of the
    non-conformity scores against the calibration scores and the points audited so far, combined by a mixture of power
    calibrators; alarm when the martingale reaches 1/0.05 = 20 (Ville's inequality);
  * a weighted conformal test martingale in the manner of WATCH (Prinster et al. 2025): the same, but the p-values are weighted by
    the likelihood ratio between the batch and the calibration inputs, estimated by a domain classifier on the unlabelled inputs,
    so that a shift of the inputs alone does not raise an alarm;
  * the power-tuned prediction-powered audit (PPI++) with the cell-based predictor of misses on a grid of audit sizes, so that it can
    be used inside the label-allocation protocol (compare3_tables.py);
  * the exact one-sided audit on the same grid by simulation, as a check of the analytic power used elsewhere.
python compare3.py ctr <OpenML task id> | bike | pm25 | metro | seoul | cal | kings | beijing_ms | appliances
-> results/compare3/<design>.csv"""
import sys, os, warnings
import numpy as np, pandas as pd
from scipy.stats import binom
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
import compare as cp
import compare2 as c2
rm = cp.rm
warnings.filterwarnings("ignore")
OUT = "../results/compare3/"; os.makedirs(OUT, exist_ok=True)
R = rm.R; ALPHAS = rm.ALPHAS
GRID = (5, 10, 15, 20, 30, 50, 75, 100, 150, 200, 300, 400)
CTM_M = (20, 50)
KAPPA = np.linspace(0.05, 0.95, 19)


def weights(Zc, Zb):
    """likelihood ratio batch/calibration for calibration and batch points (cross-fitted logistic domain classifier, clipped)"""
    Z = np.vstack([Zc, Zb]); lab = np.r_[np.zeros(len(Zc)), np.ones(len(Zb))]
    p = cross_val_predict(LogisticRegression(C=0.1, max_iter=2000), Z, lab, cv=3, method="predict_proba")[:, 1]
    p = np.clip(p, 1e-6, 1 - 1e-6); w = len(Zc) / len(Zb) * p / (1 - p); hi = np.quantile(w, .99)
    w = np.minimum(w, hi); return w[: len(Zc)], w[len(Zc):]


def ctm_reject(sc_cal, w_cal, sc_b, w_b, m, rng, thr=20.0):
    """share of R draws of m audited points (without replacement) in which the conformal test martingale reaches thr.
    p_t = [sum_ref w 1{s > s_t} + U (w_t + sum_ref w 1{s = s_t})] / (sum_ref w + w_t), reference = calibration + points audited so far."""
    o = np.argsort(sc_cal); s_sorted = sc_cal[o]; cw = np.r_[0, np.cumsum(w_cal[o])]; Wc = cw[-1]
    N = len(sc_b); idx = np.argsort(rng.random((R, N)), 1)[:, :m]; s = sc_b[idx]; w = w_b[idx]; U = rng.random((R, m))
    lo = np.searchsorted(s_sorted, s, "left"); hi = np.searchsorted(s_sorted, s, "right")
    gt_cal = Wc - cw[hi]; eq_cal = cw[hi] - cw[lo]
    logK = np.zeros((R, len(KAPPA))); rej = np.zeros(R, bool)
    for t in range(m):
        prev_s, prev_w = s[:, :t], w[:, :t]; st = s[:, t:t + 1]
        gt = gt_cal[:, t] + (prev_w * (prev_s > st)).sum(1); eq = eq_cal[:, t] + (prev_w * (prev_s == st)).sum(1)
        den = Wc + prev_w.sum(1) + w[:, t]
        p = np.clip((gt + U[:, t] * (w[:, t] + eq)) / den, 1e-12, 1)
        logK += np.log(KAPPA)[None, :] + (KAPPA[None, :] - 1) * np.log(p)[:, None]
        mx = logK.max(1); lmix = mx + np.log(np.exp(logK - mx[:, None]).mean(1)); rej |= lmix >= np.log(thr)
    return float(rej.mean())


def exact_sim(miss, m, alpha, rng):
    N = len(miss); idx = np.argsort(rng.random((R, N)), 1)[:, :m]; k = miss[idx].sum(1)
    c = max(j for j in range(-1, m + 1) if binom.cdf(j, m, 1 - alpha) <= .05)
    return float(np.mean(m - k <= c))


def evaluate(F, Zc, yc, batches, base, rng, streams=None):
    yc = (yc - F.m) / F.s; P = F.pred(Zc); rows = []
    pre = {name: (F.pred(Zb), (yb - F.m) / F.s, Zb) for name, (Zb, yb) in batches.items()}
    wts = {name: weights(Zc, Zb) for name, (B, yb, Zb) in pre.items()}
    for alpha in ALPHAS:
        j, meth = c2.procs(P, yc, alpha)
        for k, v in meth.items():
            v["q"] = rm.qhat(v["sc"], alpha); v["miss"] = (v["sc"] > v["q"]).astype(float)
        for name, (B, yb, Zb) in pre.items():
            dc5, db5 = rm.cells(P["dis"], B["dis"], 5); wc, wb = wts[name]
            for k, v in meth.items():
                sc, dif = c2.batch_scores(v, B, yb, j); miss = (sc > v["q"]).astype(float); N = len(miss)
                c5, b5 = rm.cells(v["diff"], dif, 5); cc, cb = c5 * 5 + dc5, b5 * 5 + db5
                cnt = np.bincount(cc, minlength=25); mis = np.bincount(cc, weights=v["miss"], minlength=25)
                rate = np.where(cnt > 0, mis / np.maximum(cnt, 1), v["miss"].mean()); fcell = rate[np.minimum(cb, 24)]
                r = dict(base, alpha=alpha, batch=name, nb=N, method=k, true=1 - miss.mean(),
                         wcov=float(np.average(1 - v["miss"], weights=wc)))
                for m in CTM_M:
                    if N < m + 30: continue
                    r[f"ctm{m}"] = ctm_reject(v["sc"], np.ones_like(v["sc"]), sc, np.ones(N), m, rng)
                    r[f"wctm{m}"] = ctm_reject(v["sc"], wc, sc, wb, m, rng)
                for m in GRID:
                    if N < m + 30: continue
                    r[f"ppg{m}"] = c2.ppi_pp_reject(miss, fcell, m, alpha, rng)
                    r[f"exg{m}"] = exact_sim(miss, m, alpha, rng)
                rows.append(r)
    return rows, []


c2.evaluate = evaluate  # ctr() and real() of compare2 call evaluate from their module namespace

if __name__ == "__main__":
    a = sys.argv[1:]
    try:
        rows, _ = c2.ctr(int(a[1])) if a[0] == "ctr" else c2.real(a[0])
        pd.DataFrame(rows).to_csv(f"{OUT}{'_'.join(a)}.csv", index=False)
        print(a, "done", flush=True)
    except Exception as e:
        import traceback; traceback.print_exc(); print(a, "FAILED", repr(e), flush=True)
