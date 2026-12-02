"""label-free forecasts (difficulty, disagreement), labelled audits and their
combination for conformal regression intervals; tree and neural base models.
python d_v3.py ctr <tid> | bike | pm25 | cal | metro | seoul | kings"""
import sys, warnings
import numpy as np, pandas as pd, openml, torch, torch.nn as nn
torch.set_num_threads(1)
from scipy.stats import binom
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingRegressor as HGB, RandomForestRegressor, HistGradientBoostingClassifier as HGC
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, KFold
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
ALPHAS, SEEDS, MS, R = [0.10, 0.05], [0, 1, 2, 3, 4], (20, 50), 300
QS = [0.025, 0.05, 0.95, 0.975]
def crit(m, alpha): return max(k for k in range(-1, m + 1) if binom.cdf(k, m, 1 - alpha) <= .05)


def wquant(s, w, level):
    o = np.argsort(s); p = np.cumsum(w[o]) / (w.sum() + w.mean())
    i = np.searchsorted(p, level); return s[o][i] if i < len(s) else s[o][-1]


class QNet:
    """multilayer perceptron with four quantile outputs trained with the pinball loss"""
    def __init__(self, Z, t, seed):
        torch.manual_seed(seed); rng = np.random.default_rng(seed); n = len(t); p = rng.permutation(n); nv = max(20, int(.15 * n))
        X, Y = torch.tensor(Z, dtype=torch.float32), torch.tensor(t, dtype=torch.float32)[:, None]
        iv, it = p[:nv], p[nv:]; q = torch.tensor(QS)[None, :]
        net = nn.Sequential(nn.Linear(Z.shape[1], 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 4))
        opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-5)
        loss = lambda o, y: torch.maximum(q * (y - o), (q - 1) * (y - o)).mean()
        best, state, bad = 1e9, None, 0
        for ep in range(200):
            net.train(); perm = torch.tensor(rng.permutation(it))
            for i in range(0, len(perm), 256):
                b = perm[i:i + 256]; opt.zero_grad(); loss(net(X[b]), Y[b]).backward(); opt.step()
            net.eval()
            with torch.no_grad(): v = loss(net(X[iv]), Y[iv]).item()
            if v < best - 1e-5: best, state, bad = v, {k: x.clone() for k, x in net.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 15: break
        net.load_state_dict(state); self.net = net
    def predict(self, Z):
        with torch.no_grad(): return np.sort(self.net(torch.tensor(Z, dtype=torch.float32)).numpy(), 1)


def prep(cat, num):
    tr = [("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num)]
    if cat:
        tr.append(("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                        OneHotEncoder(handle_unknown="ignore", min_frequency=5, sparse_output=False)), cat))
    return ColumnTransformer(tr)


def qhat(s, alpha):
    n = len(s); return np.quantile(s, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n), method="higher")


def dratio(Zc, Zb):
    Z = np.vstack([Zc, Zb]); lab = np.r_[np.zeros(len(Zc)), np.ones(len(Zb))]
    p = cross_val_predict(LogisticRegression(C=0.1, max_iter=2000), Z, lab, cv=3, method="predict_proba")[:, 1]
    pc = np.clip(p[: len(Zc)], 1e-6, 1 - 1e-6); w = len(Zc) / len(Zb) * pc / (1 - pc)
    return np.minimum(w, np.quantile(w, 0.99)), roc_auc_score(lab, p)


def cells(vc, vb, nb):
    e = np.unique(np.quantile(vc, np.linspace(0, 1, nb + 1)[1:-1]))
    return np.digitize(vc, e), np.digitize(vb, e)


def cellw(cc, cb):
    k = max(cc.max(), cb.max()) + 1
    fc = np.bincount(cc, minlength=k) / len(cc); fb = np.bincount(cb, minlength=k) / len(cb)
    return (fb / np.maximum(fc, 1e-9))[cc]


def mlp(seed):
    return MLPRegressor(hidden_layer_sizes=(128, 64), early_stopping=True, n_iter_no_change=10, max_iter=200,
                        random_state=seed)


class Fitted:
    def __init__(self, Ztr, ytr, seed):
        self.m, self.s = ytr.mean(), ytr.std() + 1e-12
        t = (ytr - self.m) / self.s; kf = KFold(2, shuffle=True, random_state=seed)
        h = lambda **k: HGB(max_iter=300, early_stopping=True, random_state=seed, **k)
        self.mu = {"HGB": h().fit(Ztr, t), "MLP": mlp(seed).fit(Ztr, t)}
        ah = np.abs(t - cross_val_predict(h(), Ztr, t, cv=kf)); am = np.abs(t - cross_val_predict(mlp(seed), Ztr, t, cv=kf))
        self.sg = {"HGB": h(loss="absolute_error").fit(Ztr, ah), "MLP": mlp(seed + 1).fit(Ztr, am)}
        self.alt = RandomForestRegressor(100, min_samples_leaf=10, n_jobs=1, random_state=seed).fit(Ztr, ah)
        self.q = [h(loss="quantile", quantile=a).fit(Ztr, t) for a in QS]; self.qn = QNet(Ztr, t, seed)

    def pred(self, Z):                      # everything in units of the training standard deviation
        o = {}
        for f in ("HGB", "MLP"):
            o[f] = (self.mu[f].predict(Z), np.maximum(self.sg[f].predict(Z), 1e-3))
        o["qH"] = np.sort(np.c_[[m.predict(Z) for m in self.q]].T, 1); o["qM"] = self.qn.predict(Z)
        o["dis"] = np.abs(o["HGB"][0] - o["MLP"][0])
        return o


def evaluate(F, Zc, yc, batches, base, rng):
    yc = (yc - F.m) / F.s; P = F.pred(Zc); rows = []
    pre = {name: (F.pred(Zb), (yb - F.m) / F.s) + dratio(Zc, Zb) for name, (Zb, yb) in batches.items()}
    for alpha in ALPHAS:
        j = (1, 2) if alpha == 0.10 else (0, 3); meth = {}
        qf = lambda O, f: O["q" + f[0]][:, list(j)]
        for f in ("HGB", "MLP"):
            mu, sg = P[f]; e = np.abs(yc - mu); q = qf(P, f)
            meth[f"Split-CP/{f}"] = dict(sc=e, diff=sg, fam=f, kind="split")
            meth[f"LW-CP/{f}"] = dict(sc=e / sg, diff=sg, fam=f, kind="lw")
            meth[f"CQR/{f}"] = dict(sc=np.maximum(q[:, 0] - yc, yc - q[:, 1]), diff=q[:, 1] - q[:, 0], fam=f, kind="cqr")
        for v in meth.values():
            v["q"] = qhat(v["sc"], alpha); v["ind"] = (v["sc"] <= v["q"]).astype(float)
        for name, (B, yb, w, auc) in pre.items():
            dc, db = cells(P["dis"], B["dis"], 10); dc5, db5 = cells(P["dis"], B["dis"], 5)
            for k, v in meth.items():
                mu, sg = B[v["fam"]]; q = qf(B, v["fam"])
                if v["kind"] == "split": sc, dif = np.abs(yb - mu), sg; wid = lambda t: 2 * t
                elif v["kind"] == "lw": sc, dif = np.abs(yb - mu) / sg, sg; wid = lambda t: (2 * t * sg).mean()
                else:
                    sc, dif = np.maximum(q[:, 0] - yb, yb - q[:, 1]), q[:, 1] - q[:, 0]; wid = lambda t: (dif + 2 * t).mean()
                cov = (sc <= v["q"]).astype(float); ind = v["ind"]
                c1, b1 = cells(v["diff"], dif, 10); c5, b5 = cells(v["diff"], dif, 5); wc = cellw(c1, b1)
                w2 = cellw(c5 * 5 + dc5, b5 * 5 + db5)
                r = dict(base, alpha=alpha, batch=name, nb=len(yb), auc=auc, method=k, true=cov.mean(), width=wid(v["q"]),
                         rmse=np.sqrt(np.mean((yb - mu) ** 2)), disr=np.median(B["dis"]) / (np.median(P["dis"]) + 1e-12),
                         f_dr=np.average(ind, weights=w), f_cell=np.average(ind, weights=wc),
                         f_dis=np.average(ind, weights=cellw(dc, db)), f_2d=np.average(ind, weights=w2))
                for tag, ww in (("rc", wc), ("rc2", w2)):          # label-free recalibration: weighted conformal quantile
                    t = wquant(v["sc"], ww, 1 - alpha); r[tag + "_cov"], r[tag + "_wr"] = (sc <= t).mean(), wid(t) / wid(v["q"])
                for m in MS:                                       # labelled audit and audit-based repair
                    if len(cov) < m + 30: continue
                    cr = crit(m, alpha); kq = int(np.ceil((m + 1) * (1 - alpha))); rej, rcov, rwr = [], [], []
                    for _ in range(R):
                        i = rng.choice(len(cov), m, replace=False); rej.append(cov[i].sum() <= cr)
                        if kq <= m:
                            t = np.sort(sc[i])[kq - 1]; rest = np.ones(len(cov), bool); rest[i] = False
                            rcov.append((sc[rest] <= t).mean()); rwr.append(wid(t) / wid(v["q"]))
                    r[f"a{m}"] = np.mean(rej)
                    if rcov: r[f"ar{m}_cov"], r[f"ar{m}_wr"] = np.mean(rcov), np.median(rwr)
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
        pp = prep(catc, num).fit(X.iloc[itr]); Z = lambda i: np.asarray(pp.transform(X.iloc[i]), float)
        Ztr, Zc, Zt = Z(itr), Z(ic), Z(it); F = Fitted(Ztr, y[itr], seed)
        u = np.linalg.svd(Ztr - Ztr.mean(0), full_matrices=False)[2][0]; pr = np.abs((Zt - Ztr.mean(0)) @ u)
        far = pr >= np.quantile(pr, .75); d = F.alt.predict(Zt); noisy = d >= np.median(d)
        b = {"exchangeable": (Zt, y[it]), "feature_tail": (Zt[far], y[it][far]), "high_noise": (Zt[noisy], y[it][noisy])}
        rows += evaluate(F, Zc, y[ic], b, dict(data=ds.name, tid=tid, seed=seed), rng)
    return rows


def real(design):
    NTR, NCAL = 5000, 2000; src = None
    if design == "bike":
        X, y, _, _ = openml.datasets.get_dataset(42712).get_data(dataset_format="dataframe", target="count")
        src = (X.year == 0).values; per = X.month.astype(int).values; X = X.drop(columns=["year"])
        cat = ["season", "month", "weekday", "weather"]; groups = {f"2012-{m:02d}": (~src) & (per == m) for m in range(1, 13)}
    elif design == "pm25":
        D = openml.datasets.get_dataset(42891).get_data(dataset_format="dataframe")[0].dropna(subset=["pm2.5"]).reset_index(drop=True)
        y = D["pm2.5"]; X = D[["month", "hour", "DEWP", "TEMP", "PRES", "cbwd", "Iws", "Is", "Ir"]].copy()
        yr, per = D.year.astype(int).values, D.month.astype(int).values; src = yr <= 2013; cat = ["month", "cbwd"]
        groups = {f"2014-{m:02d}": (yr == 2014) & (per == m) for m in range(1, 13)}
    elif design == "metro":
        D = openml.datasets.get_dataset(42998).get_data(dataset_format="dataframe")[0]
        D = D.drop_duplicates("date_time").reset_index(drop=True); dt = pd.to_datetime(D.date_time); y = D.traffic_volume
        X = pd.DataFrame(dict(hour=dt.dt.hour, weekday=dt.dt.weekday.astype(str), month=dt.dt.month.astype(str),
                              holiday=(D.holiday.fillna("None").astype(str) != "None").astype(int), temp=D.temp, rain=D.rain_1h,
                              snow=D.snow_1h, clouds=D.clouds_all.astype(float), weather=D.weather_main.astype(str)))
        cat = ["weekday", "month", "weather"]; src = (dt.dt.year <= 2016).values
        ym = dt.dt.strftime("%Y-%m").values; groups = {k: ym == k for k in sorted(set(ym[~src]))}
    elif design == "seoul":
        D = openml.datasets.get_dataset(46297).get_data(dataset_format="dataframe")[0]; D.columns = [f"c{i}" for i in range(14)]
        dt = pd.to_datetime(D.c0); y = D.c13; X = D[[f"c{i}" for i in range(1, 10)] + ["c11", "c12"]].copy()
        cat = ["c11", "c12"]; ym = dt.dt.strftime("%Y-%m").values; src = ym <= "2018-05"; NTR, NCAL = 3000, 1000
        groups = {k: ym == k for k in sorted(set(ym[~src]))}
    elif design == "beijing_ms":                      # geographic shift: train on six stations, monitor six other stations
        D = openml.datasets.get_dataset(42933, download_qualities=False, download_features_meta_data=False).get_data(dataset_format="dataframe")[0]
        D = D.dropna(subset=["PM2.5", "TEMP", "PRES", "DEWP", "RAIN", "WSPM"]).reset_index(drop=True)
        y = D["PM2.5"]; X = D[["month", "hour", "TEMP", "PRES", "DEWP", "RAIN", "wd", "WSPM"]].copy()
        X["wd"] = X["wd"].astype(str).replace("nan", "missing"); X["month"] = X["month"].astype(int).astype(str); cat = ["month", "wd"]
        st = D.station.astype(str).values; srcs = ["Aotizhongxin", "Dongsi", "Guanyuan", "Gucheng", "Tiantan", "Wanliu"]
        src = np.isin(st, srcs); groups = {k: st == k for k in sorted(set(st[~src]))}
    elif design == "appliances":                      # temporal shift: train on January-February 2016, monitor later half-months
        D = pd.read_csv("../../data/energydata_complete.csv"); dt = pd.to_datetime(D.date)
        y = np.log1p(D.Appliances.astype(float)); X = D.drop(columns=["date", "Appliances", "rv1", "rv2"]).astype(float)
        X["hour"] = dt.dt.hour.astype(str); X["weekday"] = dt.dt.weekday.astype(str); cat = ["hour", "weekday"]
        src = (dt < "2016-03-01").values; NTR, NCAL = 4000, 1500
        hm = (dt.dt.strftime("%Y-%m") + np.where(dt.dt.day <= 15, "-a", "-b")).values
        groups = {k: hm == k for k in sorted(set(hm[~src])) if (hm == k).sum() >= 300}
    else:
        tid, latc = (361255, "latitude") if design == "cal" else (361266, "lat")
        t = openml.tasks.get_task(tid, download_splits=False)
        X, y, _, _ = t.get_dataset().get_data(dataset_format="dataframe", target=t.target_name)
        band = np.digitize(X[latc].values, np.quantile(X[latc].values, [.25, .5, .75])); cat = []
        groups = {f"band{b}": band == b for b in range(4)}
    y = np.asarray(y, float); X = X.copy()
    for c in cat: X[c] = X[c].astype(str)
    num = [c for c in X.columns if c not in cat]; rows = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        designs = [(src, groups)] if src is not None else [(~g, {k: g}) for k, g in groups.items()]
        for s, grp in designs:
            si = rng.permutation(np.where(s)[0]); itr, ic, iin = si[:NTR], si[NTR:NTR + NCAL], si[NTR + NCAL:NTR + NCAL + 2000]
            pp = prep(cat, num).fit(X.iloc[itr]); Z = lambda i: np.asarray(pp.transform(X.iloc[i]), float)
            F = Fitted(Z(itr), y[itr], seed); b = {f"in-distribution-{j}": (Z(ii), y[ii]) for j, ii in enumerate(np.array_split(iin, max(1, len(iin) // 500))) if len(ii) >= 100}
            for k, g in grp.items():
                gi = rng.permutation(np.where(g)[0])[:2000]; b[k] = (Z(gi), y[gi])
            tag = design if src is not None else design + "-" + list(grp)[0]
            rows += evaluate(F, Z(ic), y[ic], b, dict(data=tag, tid=-1, seed=seed), rng)
    return rows


if __name__ == "__main__":
    a = sys.argv[1:]
    try:
        rows = ctr(int(a[1])) if a[0] == "ctr" else real(a[0])
        pd.DataFrame(rows).to_csv(f"../results/raw/{'_'.join(a)}.csv", index=False); print(a, "done", flush=True)
    except Exception as e:
        import traceback; traceback.print_exc(); print(a, "FAILED", repr(e), flush=True)
