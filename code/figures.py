"""Makale D figures (300 dpi, Okabe-Ito palette). LANG=en|tr"""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import roc_auc_score
L = sys.argv[1] if len(sys.argv) > 1 else "en"; OUT = f"paper/fig_{L}"; import os; os.makedirs(OUT, exist_ok=True)
C = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000", "#F0E442"]
plt.rcParams.update({"font.size": 9, "font.family": "Liberation Sans", "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 600, "savefig.bbox": "tight"})
T = {"en": dict(true="Observed coverage", fore="Forecast coverage (joint cells)", target="target", fail="failure line", bench="Benchmark scenarios", real="Real shift",
                exch="exchangeable", tail="feature tail", noise="high noise", auroc="AUROC for failing batches", ctrl="Benchmark", rs="Real shift",
                sig=["density ratio", "difficulty cells", "disagreement cells", "joint cells", "disagreement ratio"], kinds={"Split-CP": "Split-CP", "LW-CP": "LW-CP", "CQR": "CQR"},
                month="Month of deployment", cov="Coverage", obs="observed", fc="label-free forecast", det="Share of failing batches flagged",
                rules=["label-free warning", "audit, 20 labels", "warning or audit (20)", "audit, 50 labels"], covafter="Coverage", wr="Width relative to stale interval",
                rep=["stale", "label-free recalibration", "audit-based, 20 labels", "audit-based, 50 labels"],
                sets={"Bike sharing 2012": "Bike sharing\n2012", "Beijing PM2.5 2014": "Beijing PM2.5\n2014", "Metro traffic 2017-18": "Metro traffic\n2017–18", "Seoul bike Jun-Nov 2018": "Seoul bike\nJun–Nov 2018",
                      "California (held-out band)": "California\nheld-out band", "King County (held-out band)": "King County\nheld-out band", "Beijing six held-out stations": "Beijing six\nheld-out stations", "Appliances energy Mar-May 2016": "Appliances\nMar–May 2016", "Benchmark: feature tail": "Benchmark\nfeature tail", "Benchmark: high noise": "Benchmark\nhigh noise",
                      "Benchmark: exchangeable": "Benchmark\nexchangeable", "Real data: no shift": "Real data\nno shift"},
                boxes=["Fitted model and\nconformal threshold\n(source data)", "New unlabelled batch", "Label-free signals\n• coverage forecast (difficulty ×\n  disagreement cells)\n• disagreement ratio",
                       "Warning?", "Labelled audit\n(20–50 labels,\nexact binomial test)", "Keep interval", "Repair\n• label-free recalibration\n• recalibration on audit labels\n• collect labels, refit"], yes="yes", no="no", rej="rejects", acc="accepts"),
     "tr": dict(true="Gözlenen kapsama", fore="Tahmin edilen kapsama (ortak hücreler)", target="hedef", fail="başarısızlık sınırı", bench="Kıyaslama senaryoları", real="Gerçek kayma",
                exch="değiştirilebilir", tail="öznitelik kuyruğu", noise="yüksek gürültü", auroc="Başarısız yığınlar için AUROC", ctrl="Kıyaslama", rs="Gerçek kayma",
                sig=["yoğunluk oranı", "zorluk hücreleri", "uyuşmazlık hücreleri", "ortak hücreler", "uyuşmazlık oranı"], kinds={"Split-CP": "Split-CP", "LW-CP": "LW-CP", "CQR": "CQR"},
                month="Konuşlandırma ayı", cov="Kapsama", obs="gözlenen", fc="etiketsiz tahmin", det="İşaretlenen başarısız yığın payı",
                rules=["etiketsiz uyarı", "denetim, 20 etiket", "uyarı veya denetim (20)", "denetim, 50 etiket"], covafter="Kapsama", wr="Eski aralığa göre genişlik",
                rep=["eski eşik", "etiketsiz yeniden kalibrasyon", "denetim tabanlı, 20 etiket", "denetim tabanlı, 50 etiket"],
                sets={"Bike sharing 2012": "Bisiklet paylaşımı\n2012", "Beijing PM2.5 2014": "Pekin PM2.5\n2014", "Metro traffic 2017-18": "Otoyol trafiği\n2017–18", "Seoul bike Jun-Nov 2018": "Seul bisiklet\nHaz–Kas 2018",
                      "California (held-out band)": "Kaliforniya\nayrılan kuşak", "King County (held-out band)": "King County\nayrılan kuşak", "Beijing six held-out stations": "Pekin, ayrılan\naltı istasyon", "Appliances energy Mar-May 2016": "Ev aletleri\nMar–May 2016", "Benchmark: feature tail": "Kıyaslama\nöznitelik kuyruğu", "Benchmark: high noise": "Kıyaslama\nyüksek gürültü",
                      "Benchmark: exchangeable": "Kıyaslama\ndeğiştirilebilir", "Real data: no shift": "Gerçek veri\nkayma yok"},
                boxes=["Uydurulmuş model ve\nkonformal eşik\n(kaynak veri)", "Yeni etiketsiz yığın", "Etiketsiz sinyaller\n• kapsama tahmini (zorluk ×\n  uyuşmazlık hücreleri)\n• uyuşmazlık oranı",
                       "Uyarı?", "Etiketli denetim\n(20–50 etiket,\nkesin binom testi)", "Aralığı koru", "Onarım\n• etiketsiz yeniden kalibrasyon\n• denetim etiketleriyle kalibrasyon\n• etiket topla, yeniden uydur"], yes="evet", no="hayır", rej="reddeder", acc="kabul eder")}[L]
d = pd.read_csv("paper/tab/all_batches.csv"); g = d[d.alpha == .1]
# ---------- Fig 1 schematic
fig, ax = plt.subplots(figsize=(7.4, 3.6)); ax.axis("off"); ax.set_xlim(0, 10.6); ax.set_ylim(-0.2, 4.6)
def box(x, y, w, h, t, c="#F2F2F2"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04", fc=c, ec="#333333", lw=0.8)); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=6.6)
def arr(x1, y1, x2, y2, t=None, dx=0, dy=0.12):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=0.9, color="#333333"))
    if t: ax.text((x1 + x2) / 2 + dx, (y1 + y2) / 2 + dy, t, ha="center", fontsize=7, color="#333333")
B = T["boxes"]
box(0.05, 3.2, 2.1, 1.1, B[0]); box(0.05, 1.5, 2.1, 0.8, B[1]); box(2.7, 1.2, 3.0, 1.4, B[2], "#DCEBF7"); box(6.2, 1.55, 1.1, 0.7, B[3], "#FBE6C5")
box(5.75, 3.25, 2.0, 1.1, B[4], "#DDF1E4"); box(8.7, 3.45, 1.7, 0.7, B[5]); box(7.6, -0.1, 2.9, 1.3, B[6], "#F7DDE9")
arr(1.1, 3.2, 1.1, 2.3); arr(2.15, 1.9, 2.7, 1.9); arr(5.7, 1.9, 6.2, 1.9); arr(6.75, 2.25, 6.75, 3.25, T["no"], dx=0.3, dy=0); arr(7.3, 1.75, 8.4, 1.2, T["yes"], dx=0.3, dy=0.1)
arr(7.75, 3.8, 8.7, 3.8, T["acc"], dy=0.1); arr(7.75, 3.3, 9.3, 1.2, T["rej"], dx=0.55, dy=0.1)
fig.savefig(f"{OUT}/Fig1.png"); plt.close()
# ---------- Fig 2 forecast vs observed (Split-CP)
s = g[g.kind == "Split-CP"]; fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True)
for (key, lab), c in zip([("Benchmark: exchangeable", T["exch"]), ("Benchmark: feature tail", T["tail"]), ("Benchmark: high noise", T["noise"])], C):
    x = s[s.setting == key]; axs[0].scatter(x.f_2d, x.true, s=7, alpha=.45, color=c, label=lab, lw=0)
real = [k for k in T["sets"] if not k.startswith(("Benchmark", "Real data"))]
for key, c in zip(real, C):
    x = s[s.setting == key]; axs[1].scatter(x.f_2d, x.true, s=9, alpha=.6, color=c, label=T["sets"][key].replace("\n", " "), lw=0)
for a, t in zip(axs, ["(a) " + T["bench"], "(b) " + T["real"]]):
    a.plot([.3, 1], [.3, 1], color="#555555", lw=.8, ls="--"); a.axhline(.85, color="#999999", lw=.7, ls=":"); a.set_xlabel(T["fore"]); a.set_title(t, fontsize=9, loc="left")
    a.set_xlim(.55, 1.0); a.set_ylim(.25, 1.01); a.legend(fontsize=6.5, frameon=False, loc="lower right") if a is axs[0] else a.legend(fontsize=6.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
axs[0].set_ylabel(T["true"]); fig.savefig(f"{OUT}/Fig2.png"); plt.close()
# ---------- Fig 3 AUROC
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True); sigs = [("f_dr", -1), ("f_cell", -1), ("f_dis", -1), ("f_2d", -1), ("disr", 1)]
for a, typ, t in zip(axs, ["controlled", "real shift"], ["(a) " + T["ctrl"], "(b) " + T["rs"]]):
    for i, kind in enumerate(["Split-CP", "LW-CP", "CQR"]):
        x = g[(g.kind == kind) & (g.type == typ)]
        a.bar(np.arange(5) + (i - 1) * .26, [roc_auc_score(x.fail, sg * x[c]) for c, sg in sigs], .25, color=C[i], label=kind)
    a.axhline(.5, color="#777777", lw=.7, ls="--"); a.set_xticks(range(5)); a.set_xticklabels([x.replace(" ", "\n") for x in T["sig"]], fontsize=6); a.set_ylim(.4, 1.08); a.set_title(t, fontsize=9, loc="left")
axs[0].set_ylabel(T["auroc"]); axs[0].legend(frameon=False, fontsize=7, ncol=3, loc="upper left"); fig.savefig(f"{OUT}/Fig3.png"); plt.close()
# ---------- Fig 4 monthly series
fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.6)); s = g[(g.method == "Split-CP/HGB") & (g.type == "real shift")]
for a, key, lab in zip(axs.ravel(), ["Beijing PM2.5 2014", "Metro traffic 2017-18", "Seoul bike Jun-Nov 2018", "Bike sharing 2012"], "abcd"):
    x = s[s.setting == key].groupby("batch")[["true", "f_2d"]].mean().sort_index(); k = np.arange(len(x))
    a.plot(k, x.true, "-o", ms=3, color=C[0], lw=1.2, label=T["obs"]); a.plot(k, x.f_2d, "-s", ms=3, color=C[1], lw=1.2, label=T["fc"])
    a.axhline(.9, color="#555555", lw=.7, ls="--"); a.axhline(.85, color="#999999", lw=.7, ls=":")
    step = max(1, len(x) // 6); a.set_xticks(k[::step]); a.set_xticklabels([b[2:] for b in x.index[::step]], fontsize=7); a.set_ylim(.25, 1.02)
    a.set_title(f"({lab}) " + T["sets"][key].replace("\n", " "), fontsize=9, loc="left")
axs[0, 0].legend(frameon=False, fontsize=7, loc="lower left"); [a.set_ylabel(T["cov"]) for a in axs[:, 0]]; [a.set_xlabel(T["month"]) for a in axs[1]]
fig.tight_layout(); fig.savefig(f"{OUT}/Fig4.png"); plt.close()
# ---------- Fig 5 detection by data set
fig, ax = plt.subplots(figsize=(7.2, 3.0)); keys = ["Benchmark: feature tail", "Benchmark: high noise"] + real
for i, (c, lab) in enumerate(zip(["w_lf", "a20", "h20", "a50"], T["rules"])):
    v = [g[(g.setting == k) & g.fail][c].mean() for k in keys]; ax.bar(np.arange(len(keys)) + (i - 1.5) * .2, v, .19, color=C[i], label=lab)
ax.set_xticks(range(len(keys))); ax.set_xticklabels([T["sets"][k].replace("\n", " ") for k in keys], fontsize=6.5, rotation=35, ha="right"); ax.set_ylabel(T["det"]); ax.set_ylim(0, 1.05)
ax.legend(frameon=False, fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(.5, 1.16)); fig.savefig(f"{OUT}/Fig5.png"); plt.close()
# ---------- Fig 6 repairs (Split-CP)
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.1)); s = g[g.kind == "Split-CP"]; keys = ["Benchmark: exchangeable", "Benchmark: feature tail", "Benchmark: high noise"] + real
for i, (c, w, lab) in enumerate(zip(["true", "rc2_cov", "ar20_cov", "ar50_cov"], [None, "rc2_wr", "ar20_wr", "ar50_wr"], T["rep"])):
    axs[0].bar(np.arange(len(keys)) + (i - 1.5) * .2, [s[s.setting == k][c].mean() for k in keys], .19, color=C[i], label=lab)
    if w: axs[1].bar(np.arange(len(keys)) + (i - 2) * .26, [s[s.setting == k][w].median() for k in keys], .25, color=C[i])
axs[0].axhline(.9, color="#555555", lw=.7, ls="--"); axs[0].set_ylim(.4, 1.0); axs[0].set_ylabel(T["covafter"]); axs[1].axhline(1, color="#555555", lw=.7, ls="--"); axs[1].set_ylabel(T["wr"])
for a, t in zip(axs, ["(a)", "(b)"]):
    a.set_xticks(range(len(keys))); a.set_xticklabels([T["sets"][k].replace("\n", " ") for k in keys], fontsize=6, rotation=40, ha="right"); a.set_title(t, fontsize=9, loc="left")
fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(.5, 1.04)); fig.tight_layout(); fig.savefig(f"{OUT}/Fig6.png"); plt.close()
print("figures done", L)
# ---------- Fig 7 decision flow
D7 = {"en": ["New batch from the deployed model", "Compute, without labels:\nF = joint coverage forecast\nR = disagreement ratio", "F < target − margin\nor R > 1.25 ?", "Selected for a\nbackground audit\n(10–25%)?",
             "Batch is suspect: audit it\nwith the labels saved\non quiet batches", "Background audit: m labels\n(sequential audit if\nlabels come one by one)", "Keep the interval.\nA silent monitor is no proof:\nresponse-only shift is invisible",
             "Exact binomial\ntest rejects?", "Recalibrate on the audit labels", "Width ratio\nabove 2 ?", "Collect labels\nand refit the model", "Keep the\nrecalibrated interval", "Keep the interval",
             "No labels: constant-width intervals may be\nrecalibrated label-free as a stopgap;\nadaptive intervals need labels", "yes", "no"],
      "tr": ["Konuşlandırılmış modelden yeni yığın", "Etiketsiz olarak hesapla:\nF = ortak kapsama tahmini\nR = uyuşmazlık oranı", "F < hedef − pay\nya da R > 1,25 ?", "Arka plan denetimine\nseçildi mi?\n(%10–25)",
             "Yığın şüpheli: sakin\nyığınlardan artan\netiketlerle denetle", "Arka plan denetimi: m etiket\n(etiketler tek tek gelirse\nardışık denetim)", "Aralığı koru.\nSessiz izleyici kanıt değildir:\nyalnız yanıttaki kayma görünmez",
             "Kesin binom testi\nreddediyor mu?", "Denetim etiketleriyle\nyeniden kalibre et", "Genişlik oranı\n2'nin üzerinde mi?", "Etiket topla ve\nmodeli yeniden uydur", "Yeniden kalibre edilmiş\naralığı koru", "Aralığı koru",
             "Etiket yoksa: sabit genişlikli aralıklar geçici olarak\netiketsiz yeniden kalibre edilebilir;\nuyarlanabilir aralıklar etiket gerektirir", "evet", "hayır"]}[L]
fig, ax = plt.subplots(figsize=(7.4, 6.0)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(-0.7, 10.4)
def bx(x, y, w, h, t, c="#F2F2F2", fs=6.8):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.05", fc=c, ec="#333333", lw=0.8)); ax.text(x, y, t, ha="center", va="center", fontsize=fs)
def ar(x1, y1, x2, y2, t=None, ox=0.0, oy=0.0):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=0.9, color="#333333"))
    if t: ax.text((x1 + x2) / 2 + ox, (y1 + y2) / 2 + oy, t, ha="center", va="center", fontsize=6.8, color="#333333")
Y, N = D7[14], D7[15]
bx(5, 9.9, 3.6, 0.6, D7[0]); bx(5, 8.75, 3.6, 1.0, D7[1], "#DCEBF7"); bx(5, 7.3, 2.8, 0.9, D7[2], "#FBE6C5")
bx(2.0, 5.8, 2.6, 0.8, D7[4], "#DDF1E4"); bx(7.6, 5.8, 2.2, 0.8, D7[3], "#FBE6C5")
bx(5.4, 4.3, 3.0, 0.8, D7[5], "#DDF1E4"); bx(8.6, 4.2, 2.6, 1.0, D7[6], fs=6.2)
bx(3.4, 2.9, 2.4, 0.8, D7[7], "#FBE6C5"); bx(1.6, 1.5, 2.9, 0.7, D7[8], "#F7DDE9"); bx(6.3, 1.9, 1.8, 0.6, D7[12])
bx(1.6, 0.35, 2.0, 0.6, D7[9], "#FBE6C5", 6.4); bx(4.6, 0.35, 2.2, 0.6, D7[10], "#F7DDE9", 6.4); bx(7.6, 0.35, 2.4, 0.6, D7[11], fs=6.4)
ax.text(5.3, 3.1, D7[13], fontsize=5.8, va="center", ha="left", color="#333333", style="italic")
ar(5, 9.6, 5, 9.25); ar(5, 8.25, 5, 7.75); ar(3.6, 7.1, 2.2, 6.2, Y, -0.35, 0.1); ar(6.4, 7.1, 7.4, 6.2, N, 0.35, 0.1)
ar(7.0, 5.4, 5.8, 4.7, Y, -0.3, 0.12); ar(8.2, 5.4, 8.5, 4.7, N, 0.3, 0.05)
ar(2.0, 5.4, 3.0, 3.3); ar(5.0, 3.9, 3.9, 3.3); ar(2.8, 2.5, 1.9, 1.8, Y, -0.35, 0.05); ar(4.4, 2.6, 5.6, 2.1, N, 0.1, 0.22)
ar(1.6, 1.2, 1.6, 0.65); ar(2.6, 0.35, 3.5, 0.35, Y, 0, 0.17)
ax.plot([1.6, 1.6, 7.6], [0.05, -0.3, -0.3], color="#333333", lw=0.9); ar(7.6, -0.3, 7.6, 0.05); ax.text(4.6, -0.47, N, fontsize=6.8, ha="center", color="#333333")
fig.savefig(f"{OUT}/Fig7.png"); plt.close(); print("fig7", L)
