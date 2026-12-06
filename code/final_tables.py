"""final tables and statistics from v4_all.csv -> paper/tab/*.csv, paper/stats.json"""
import json, os, numpy as np, pandas as pd
from scipy.stats import wilcoxon, spearmanr
from sklearn.metrics import roc_auc_score
os.makedirs("paper/tab", exist_ok=True)
d = pd.read_csv("v4_all.csv")
d["base"] = d.method.str.split("/").str[1]
names = {"bike": "Bike sharing 2012", "pm25": "Beijing PM2.5 2014", "metro": "Metro traffic 2017-18", "seoul": "Seoul bike Jun-Nov 2018",
         "cal": "California (held-out band)", "kings": "King County (held-out band)", "bjms": "Beijing six held-out stations", "appl": "Appliances energy Mar-May 2016"}
def setting(r):
    if r.set == "CTR23": return {"exchangeable": "Benchmark: exchangeable", "feature_tail": "Benchmark: feature tail", "high_noise": "Benchmark: high noise"}[r.grp]
    return "Real data: no shift" if r.grp == "in-dist" else names[r.set]
d["setting"] = d.apply(setting, axis=1)
ORDER = ["Benchmark: exchangeable", "Benchmark: feature tail", "Benchmark: high noise", "Real data: no shift"] + list(names.values())
d["w_fore"] = d.w_2d; d["w_lf"] = d.w_any
for m in (20, 50): d[f"h{m}"] = 1 - (1 - d.w_lf.astype(float)) * (1 - d[f"a{m}"])
d["e_nom"] = (d["T"] - d.true).abs()
for f in ["dr", "cell", "dis", "2d"]: d["e_" + f] = (d["f_" + f] - d.true).abs()
d.to_csv("paper/tab/all_batches.csv", index=False)
S = {}
def auc(x, col, sign=-1):
    return roc_auc_score(x.fail, sign * x[col]) if 0 < x.fail.sum() < len(x) else np.nan
for a in (.1, .05):
    g = d[d.alpha == a]; tag = f"{int(round((1-a)*100))}"
    # T2 coverage and failing share
    t2 = g.groupby(["setting", "kind"]).agg(n=("true", "size"), cov=("true", "mean"), fail=("fail", "mean"), auc_dom=("auc", "mean"), rmse=("rmse", "mean"), disr=("disr", "median")).unstack("kind").reindex(ORDER)
    t2.to_csv(f"paper/tab/T2_coverage_{tag}.csv")
    # T3 forecast error
    t3 = g.groupby(["setting", "kind"])[["e_nom", "e_dr", "e_cell", "e_dis", "e_2d"]].mean().unstack("kind").reindex(ORDER); t3.to_csv(f"paper/tab/T3_mae_{tag}.csv")
    # T4 detection by kind and type
    rows = []
    for (kind, typ), x in g.groupby(["kind", "type"]):
        f, o = x[x.fail], x[~x.fail]; r = dict(kind=kind, type=typ, n=len(x), n_fail=int(x.fail.sum()))
        for c, s in [("f_dr", -1), ("f_cell", -1), ("f_dis", -1), ("f_2d", -1), ("disr", 1)]: r["auc_" + c] = auc(x, c, s)
        for c in ["w_fore", "w_dis", "w_lf", "a20", "a50", "h20", "h50"]:
            r["det_" + c] = f[c].mean() if len(f) else np.nan; r["fa_" + c] = o[c].mean() if len(o) else np.nan
        rows.append(r)
    t4 = pd.DataFrame(rows); t4.to_csv(f"paper/tab/T4_detection_{tag}.csv", index=False)
    # per real data set, pooled over the six procedures
    rows = []
    for s_, x in g[g.type == "real shift"].groupby("setting"):
        f, o = x[x.fail], x[~x.fail]; r = dict(setting=s_, n=len(x), fail=x.fail.mean(), cov=x.true.mean())
        for c in ["w_fore", "w_dis", "w_lf", "a20", "a50", "h20", "h50"]:
            r["det_" + c] = f[c].mean() if len(f) else np.nan; r["fa_" + c] = o[c].mean() if len(o) else np.nan
        rows.append(r)
    t5 = pd.DataFrame(rows).set_index("setting").reindex(list(names.values())); t5.to_csv(f"paper/tab/T5_realsets_{tag}.csv")
    # repairs
    t6 = g.groupby(["setting", "kind"]).agg(stale=("true", "mean"), lf=("rc2_cov", "mean"), lf_w=("rc2_wr", "median"), a20=("ar20_cov", "mean"), a20_w=("ar20_wr", "median"),
                                           a50=("ar50_cov", "mean"), a50_w=("ar50_wr", "median")).unstack("kind").reindex(ORDER); t6.to_csv(f"paper/tab/T6_repair_{tag}.csv")
    # by base model
    tb = g.groupby(["method", "type"]).apply(lambda x: pd.Series(dict(n=len(x), fail=x.fail.mean(), auc_2d=auc(x, "f_2d"), auc_disr=auc(x, "disr", 1),
            det_lf=x.w_lf[x.fail].mean(), fa_lf=x.w_lf[~x.fail].mean(), det_h20=x.h20[x.fail].mean(), fa_h20=x.h20[~x.fail].mean())), include_groups=False)
    tb.to_csv(f"paper/tab/T7_bybase_{tag}.csv")
    if a == .1:
        pd.set_option("display.width", 250)
        print("T2\n", t2.round(3).to_string()); print("T3\n", t3.round(3).to_string()); print("T4\n", t4.round(2).to_string(index=False))
        print("T5\n", t5.round(2).to_string()); print("T6\n", t6.round(3).to_string()); print("T7\n", tb.round(2).to_string())
    else:
        print("T4 (0.95)\n", t4.round(2).to_string(index=False)); print("T5 (0.95)\n", t5.round(2).to_string())
# statistics for the text (target 0.90)
g = d[d.alpha == .1]
sp = g[g.kind == "Split-CP"]
for nm, x in [("ctr_shift", sp[sp.setting.isin(ORDER[1:3])]), ("ctr_exch", sp[sp.setting == ORDER[0]]), ("pm25", sp[sp.setting == names["pm25"]]),
              ("seoul", sp[sp.setting == names["seoul"]]), ("bike", sp[sp.setting == names["bike"]]), ("metro", sp[sp.setting == names["metro"]]),
              ("regions", sp[sp.setting.isin([names["cal"], names["kings"]])])]:
    S[nm] = dict(n=len(x), mae_nom=x.e_nom.mean(), mae_2d=x.e_2d.mean(), mae_cell=x.e_cell.mean(), mae_dr=x.e_dr.mean(), mae_dis=x.e_dis.mean(),
                 p_2d=float(wilcoxon(x.e_2d, x.e_nom).pvalue), rho_2d=float(spearmanr(x.f_2d, x.true)[0]), mean_f2d=x.f_2d.mean(), cov=x.true.mean())
ad = g[g.kind != "Split-CP"]
for nm, x in [("ad_ctr_shift", ad[ad.setting.isin(ORDER[1:3])]), ("ad_real", ad[ad.type == "real shift"])]:
    S[nm] = dict(n=len(x), mae_nom=x.e_nom.mean(), mae_2d=x.e_2d.mean(), p_2d=float(wilcoxon(x.e_2d, x.e_nom).pvalue), rho_2d=float(spearmanr(x.f_2d, x.true)[0]),
                 rho_disr=float(spearmanr(x.disr, x.true)[0]))
# sensitivity
sens = []
for a, margins in ((.1, [.01, .025, .04]), (.05, [.005, .0125, .02])):
    x = d[d.alpha == a]
    for kind in ["Split-CP", "LW-CP", "CQR"]:
        k = x[x.kind == kind]
        for mg in margins:
            w = k.f_2d < k["T"] - mg
            for typ in ["controlled", "real shift", "real, no shift"]:
                z = k[k.type == typ]; ww = w[z.index]
                sens.append(dict(alpha=a, kind=kind, rule=f"forecast margin {mg}", type=typ, det=ww[z.fail].mean() if z.fail.any() else np.nan, fa=ww[~z.fail].mean()))
        for th in [1.1, 1.25, 1.5, 2.0]:
            w = k.disr > th
            for typ in ["controlled", "real shift", "real, no shift"]:
                z = k[k.type == typ]; ww = w[z.index]
                sens.append(dict(alpha=a, kind=kind, rule=f"disagreement ratio {th}", type=typ, det=ww[z.fail].mean() if z.fail.any() else np.nan, fa=ww[~z.fail].mean()))
sens = pd.DataFrame(sens); sens.to_csv("paper/tab/T8_sensitivity.csv", index=False)
print("SENS (0.90)\n", sens[sens.alpha == .1].pivot_table(index=["kind", "rule"], columns="type", values=["det", "fa"]).round(2).to_string())
# disagreement ratio medians
S["disr"] = g[g.method == "Split-CP/HGB"].groupby("setting").disr.median().round(2).to_dict()
S["widths"] = g[g.setting == ORDER[0]].groupby("method").width.median().round(3).to_dict()
S["counts"] = dict(batches_per_proc=int(len(g) / 6), ctr=int((g.set == "CTR23").sum() / 6), real_shift=int((g.type == "real shift").sum() / 6), real_noshift=int((g.type == "real, no shift").sum() / 6), rows=len(d))
json.dump(S, open("paper/stats.json", "w"), indent=1, default=float); print(json.dumps(S, indent=0, default=lambda v: round(float(v), 4))[:6000])
