"""Build the manuscript tables (English and Turkish) as JSON from paper/tab/*.csv"""
import json, numpy as np, pandas as pd
T = "paper/tab/"
SET_TR = {"Benchmark: exchangeable": "Kıyaslama: değiştirilebilir", "Benchmark: feature tail": "Kıyaslama: öznitelik kuyruğu", "Benchmark: high noise": "Kıyaslama: yüksek gürültü",
          "Real data: no shift": "Gerçek veri: kayma yok", "Bike sharing 2012": "Bisiklet paylaşımı 2012", "Beijing PM2.5 2014": "Pekin PM2.5 2014", "Metro traffic 2017-18": "Otoyol trafiği 2017–18",
          "Seoul bike Jun-Nov 2018": "Seul bisiklet Haz–Kas 2018", "California (held-out band)": "Kaliforniya (ayrılan kuşak)", "King County (held-out band)": "King County (ayrılan kuşak)", "Beijing six held-out stations": "Pekin, ayrılan altı istasyon", "Appliances energy Mar-May 2016": "Ev aletleri enerjisi Mar–May 2016"}
SET_EN = {k: k.replace("2017-18", "2017–18").replace("Jun-Nov", "Jun–Nov").replace("Mar-May", "Mar–May") for k in SET_TR}
TYPE = {"en": {"controlled": "Benchmark", "real shift": "Real shift", "real, no shift": "Real data, no shift"}, "tr": {"controlled": "Kıyaslama", "real shift": "Gerçek kayma", "real, no shift": "Gerçek veri, kayma yok"}}
f3 = lambda v: "–" if pd.isna(v) else f"{v:.3f}"; f2 = lambda v: "–" if pd.isna(v) else f"{v:.2f}"; pc = lambda v: "–" if pd.isna(v) else f"{100*v:.0f}"
df = lambda a, b: f"{pc(a)} / {pc(b)}"
def build(L):
    S = SET_EN if L == "en" else SET_TR; tr = L == "tr"; out = {}
    out["1"] = dict(caption=("Conformal procedures that were monitored. Each score was built on gradient boosting (HGB) and on a multilayer perceptron (MLP)" if not tr else
                             "İzlenen konformal yöntemler. Her skor hem gradyan artırma (HGB) hem de çok katmanlı algılayıcı (MLP) üzerine kuruldu"),
        header=[["Procedure", "Models", "Score s(x, y)", "Interval", "Difficulty used by the forecasts"] if not tr else ["Yöntem", "Modeller", "Skor s(x, y)", "Aralık", "Tahminlerde kullanılan zorluk"]],
        rows=[["Split-CP", "mean" if not tr else "ortalama", "|y − μ̂(x)|", "μ̂(x) ± q̂", "σ̂(x)"], ["LW-CP", "mean + scale" if not tr else "ortalama + ölçek", "|y − μ̂(x)| / σ̂(x)", "μ̂(x) ± q̂ σ̂(x)", "σ̂(x)"],
              ["CQR", "two quantiles" if not tr else "iki kantil", "max{q̂_lo(x) − y, y − q̂_hi(x)}", "[q̂_lo(x) − q̂, q̂_hi(x) + q̂]", "q̂_hi(x) − q̂_lo(x)"]], widths=[1.0, 1.3, 2.4, 2.2, 2.1])
    out["2"] = dict(caption=("Data and designs. Batches are counted per procedure and coverage level; all designs were repeated with five seeds" if not tr else
                             "Veriler ve tasarımlar. Yığın sayıları yöntem ve kapsama düzeyi başınadır; tüm tasarımlar beş tohumla tekrarlandı"),
        header=[["Data", "Response", "Source (training and calibration)", "Monitored batches", "Type of shift", "Batches"] if not tr else ["Veri", "Yanıt", "Kaynak (eğitim ve kalibrasyon)", "İzlenen yığınlar", "Kayma türü", "Yığın"]],
        rows=([["OpenML-CTR23 (35 tasks)", "task-specific", "60% and 20% of each task", "test part; feature tail; high-noise half", "none; controlled covariate shift", "525"],
               ["Bike sharing (Washington)", "hourly rentals", "2011", "12 months of 2012", "temporal; response grows", "60"],
               ["Beijing PM2.5", "hourly concentration", "2010–2013", "12 months of 2014", "temporal; seasonal", "60"],
               ["Metro traffic (I-94)", "hourly volume", "Oct 2012–2016", "21 months, Jan 2017–Sep 2018", "temporal; mild", "105"],
               ["Seoul bike sharing", "hourly rentals", "Dec 2017–May 2018", "6 months, Jun–Nov 2018", "temporal; unseen season", "30"],
               ["California housing", "median house value", "three latitude bands", "held-out band (4 designs)", "geographic", "20"],
               ["King County housing", "sale price", "three latitude bands", "held-out band (4 designs)", "geographic", "20"],
               ["Beijing multi-site air quality", "hourly PM2.5", "six stations, 2013–2017", "six other stations", "geographic; between sites", "30"],
               ["Appliances energy (Belgium)", "log energy use per 10 min", "Jan–Feb 2016", "6 half-months, Mar–May 2016", "temporal; seasonal and behavioural", "30"],
               ["All real data", "", "", "unused source points, about 500 per batch", "none", "255"]] if not tr else
              [["OpenML-CTR23 (35 görev)", "göreve özgü", "her görevin %60 ve %20'si", "test bölümü; öznitelik kuyruğu; yüksek gürültülü yarı", "yok; kontrollü ortak değişken kayması", "525"],
               ["Bisiklet paylaşımı (Washington)", "saatlik kiralama", "2011", "2012'nin 12 ayı", "zamansal; yanıt artıyor", "60"],
               ["Pekin PM2.5", "saatlik derişim", "2010–2013", "2014'ün 12 ayı", "zamansal; mevsimsel", "60"],
               ["Otoyol trafiği (I-94)", "saatlik hacim", "Eki 2012–2016", "21 ay, Oca 2017–Eyl 2018", "zamansal; hafif", "105"],
               ["Seul bisiklet paylaşımı", "saatlik kiralama", "Ara 2017–May 2018", "6 ay, Haz–Kas 2018", "zamansal; görülmemiş mevsim", "30"],
               ["Kaliforniya konut", "medyan konut değeri", "üç enlem kuşağı", "ayrılan kuşak (4 tasarım)", "coğrafi", "20"],
               ["King County konut", "satış fiyatı", "üç enlem kuşağı", "ayrılan kuşak (4 tasarım)", "coğrafi", "20"],
               ["Pekin çok istasyonlu hava kalitesi", "saatlik PM2.5", "altı istasyon, 2013–2017", "diğer altı istasyon", "coğrafi; istasyonlar arası", "30"],
               ["Ev aletleri enerjisi (Belçika)", "10 dakikalık enerji kullanımının logaritması", "Oca–Şub 2016", "6 yarım ay, Mar–May 2016", "zamansal; mevsimsel ve davranışsal", "30"],
               ["Tüm gerçek veriler", "", "", "kullanılmayan kaynak noktaları, yığın başına yaklaşık 500", "yok", "255"]]), widths=[1.7, 1.3, 1.6, 2.2, 1.7, 0.6])
    t = pd.read_csv(T + "T2_coverage_90.csv", header=[0, 1], index_col=0)
    out["3"] = dict(caption=("Mean coverage and share of failing batches (coverage more than five points below the target) at the 0.90 target, by setting and score; each score pools the two base learners. Domain AUC is the area under the ROC curve of the classifier separating batch from calibration inputs; the disagreement ratio is the median disagreement of the two mean models on the batch relative to the calibration sample" if not tr else
                             "0,90 hedefinde ortama ve skora göre ortalama kapsama ve başarısız yığın payı (kapsama hedefin beş puandan fazla altında); her skor iki taban öğreniciyi birleştirir. Alan AUC, yığın girdilerini kalibrasyon girdilerinden ayıran sınıflandırıcının ROC eğrisi altındaki alanıdır; uyuşmazlık oranı, iki ortalama modelinin yığındaki medyan uyuşmazlığının kalibrasyon örneklemine oranıdır"),
        header=[["Setting", "Batches", "Coverage", "", "", "Failing batches (%)", "", "", "Domain AUC", "Disagreement ratio"] if not tr else ["Ortam", "Yığın", "Kapsama", "", "", "Başarısız yığın (%)", "", "", "Alan AUC", "Uyuşmazlık oranı"],
                ["", "", "Split-CP", "LW-CP", "CQR", "Split-CP", "LW-CP", "CQR", "", ""]],
        rows=[[S[i], str(int(t.loc[i, ("n", "Split-CP")]))] + [f3(t.loc[i, ("cov", k)]) for k in ("Split-CP", "LW-CP", "CQR")] + [pc(t.loc[i, ("fail", k)]) for k in ("Split-CP", "LW-CP", "CQR")] +
              [f2(t.loc[i, ("auc_dom", "CQR")]), f2(t.loc[i, ("disr", "CQR")])] for i in t.index], widths=[2.2, 0.7, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 1.0])
    t = pd.read_csv(T + "T3_mae_90.csv", header=[0, 1], index_col=0)
    out["4"] = dict(caption=("Mean absolute error of coverage forecasts at the 0.90 target. Nominal: assuming the target level; the other columns are the label-free forecasts of Section 3.2" if not tr else
                             "0,90 hedefinde kapsama tahminlerinin ortalama mutlak hatası. Nominal: hedef düzeyin varsayılması; diğer sütunlar Bölüm 3.2'deki etiketsiz tahminlerdir"),
        header=[["Setting", "Split-CP", "", "", "", "", "LW-CP", "", "CQR", ""] if not tr else ["Ortam", "Split-CP", "", "", "", "", "LW-CP", "", "CQR", ""],
                (["", "Nominal", "Density ratio", "Difficulty", "Disagreement", "Joint", "Nominal", "Joint", "Nominal", "Joint"] if not tr else ["", "Nominal", "Yoğunluk oranı", "Zorluk", "Uyuşmazlık", "Ortak", "Nominal", "Ortak", "Nominal", "Ortak"])],
        rows=[[S[i]] + [f3(t.loc[i, (c, "Split-CP")]) for c in ("e_nom", "e_dr", "e_cell", "e_dis", "e_2d")] + [f3(t.loc[i, (c, k)]) for k in ("LW-CP", "CQR") for c in ("e_nom", "e_2d")] for i in t.index],
        widths=[2.2, 0.8, 0.9, 0.8, 1.0, 0.7, 0.8, 0.7, 0.8, 0.7])
    t = pd.read_csv(T + "T4_detection_90.csv")
    rows = []
    for k in ("Split-CP", "LW-CP", "CQR"):
        for ty in ("controlled", "real shift", "real, no shift"):
            r = t[(t.kind == k) & (t.type == ty)].iloc[0]
            rows.append([k, TYPE[L][ty], f"{int(r.n_fail)} / {int(r.n)}", f2(r.auc_f_2d) if r.n_fail > 10 else "–", f2(r.auc_disr) if r.n_fail > 10 else "–"] +
                        [df(r["det_" + c] if r.n_fail > 10 else np.nan, r["fa_" + c]) for c in ("w_fore", "w_dis", "w_lf", "a20", "a50", "h20", "h50")])
    out["5"] = dict(caption=("Ranking and flagging of failing batches at the 0.90 target. AUROC: area under the ROC curve of the joint forecast and of the disagreement ratio for the failure indicator. The remaining cells give the share of failing batches that were flagged / the share of non-failing batches that were flagged (%). Detection is not reported where fewer than ten batches failed" if not tr else
                             "0,90 hedefinde başarısız yığınların sıralanması ve işaretlenmesi. AUROC: ortak tahminin ve uyuşmazlık oranının başarısızlık göstergesi için ROC eğrisi altındaki alanı. Diğer hücreler işaretlenen başarısız yığın payını / işaretlenen başarısız olmayan yığın payını (%) verir. Ondan az yığının başarısız olduğu yerde yakalama oranı verilmemiştir"),
        header=[["Score", "Batches", "Failing / all", "AUROC", "", "Label-free warning", "", "", "Audit", "", "Warning or audit", ""] if not tr else ["Skor", "Yığınlar", "Başarısız / tümü", "AUROC", "", "Etiketsiz uyarı", "", "", "Denetim", "", "Uyarı veya denetim", ""],
                (["", "", "", "Joint", "Ratio", "Forecast", "Ratio", "Either", "20 labels", "50 labels", "20 labels", "50 labels"] if not tr else ["", "", "", "Ortak", "Oran", "Tahmin", "Oran", "Herhangi biri", "20 etiket", "50 etiket", "20 etiket", "50 etiket"])],
        rows=rows, widths=[0.8, 1.3, 0.9, 0.6, 0.6, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8])
    t = pd.read_csv(T + "T5_realsets_90.csv", index_col=0)
    out["6"] = dict(caption=("Real shift at the 0.90 target, pooled over the six procedures: share of failing batches flagged / share of non-failing batches flagged (%). A dash means that no batch, or fewer than ten batches, of that kind existed" if not tr else
                             "0,90 hedefinde gerçek kayma, altı yöntem birleştirilmiş: işaretlenen başarısız yığın payı / işaretlenen başarısız olmayan yığın payı (%). Çizgi, o türden yığın bulunmadığını veya ondan az bulunduğunu gösterir"),
        header=[["Data", "Batches", "Failing (%)", "Mean coverage", "Label-free warning", "Audit, 20 labels", "Audit, 50 labels", "Warning or audit (20)", "Warning or audit (50)"] if not tr else
                ["Veri", "Yığın", "Başarısız (%)", "Ortalama kapsama", "Etiketsiz uyarı", "Denetim, 20 etiket", "Denetim, 50 etiket", "Uyarı veya denetim (20)", "Uyarı veya denetim (50)"]],
        rows=[[S[i], str(int(r.n)), pc(r.fail), f2(r["cov"])] + [df(r["det_" + c], r["fa_" + c] if r.n * (1 - r.fail) >= 10 else np.nan) for c in ("w_lf", "a20", "a50", "h20", "h50")] for i, r in t.iterrows()],
        widths=[2.2, 0.7, 0.8, 0.9, 1.0, 1.0, 1.0, 1.1, 1.1])
    t = pd.read_csv(T + "T6_repair_90.csv", header=[0, 1], index_col=0); cw = lambda i, c, w, k: f"{t.loc[i, (c, k)]:.3f} ({t.loc[i, (w, k)]:.2f})"
    out["7"] = dict(caption=("Repair of flagged batches at the 0.90 target: mean coverage and, in parentheses, median ratio of the interval width after and before the repair. Stale: unchanged threshold; label-free: weighted quantile with the joint-cell weights; audit: threshold recomputed from 20 or 50 labelled points of the batch" if not tr else
                             "0,90 hedefinde işaretlenen yığınların onarımı: ortalama kapsama ve parantez içinde onarım sonrası aralık genişliğinin onarım öncesine medyan oranı. Eski: değişmeyen eşik; etiketsiz: ortak hücre ağırlıklarıyla ağırlıklı kantil; denetim: yığının 20 veya 50 etiketli noktasından yeniden hesaplanan eşik"),
        header=[["Setting", "Split-CP", "", "", "", "LW-CP", "", "", "CQR", "", ""] if not tr else ["Ortam", "Split-CP", "", "", "", "LW-CP", "", "", "CQR", "", ""],
                (["", "Stale", "Label-free", "Audit 20", "Audit 50", "Stale", "Label-free", "Audit 50", "Stale", "Label-free", "Audit 50"] if not tr else ["", "Eski", "Etiketsiz", "Denetim 20", "Denetim 50", "Eski", "Etiketsiz", "Denetim 50", "Eski", "Etiketsiz", "Denetim 50"])],
        rows=[[S[i], f3(t.loc[i, ("stale", "Split-CP")]), cw(i, "lf", "lf_w", "Split-CP"), cw(i, "a20", "a20_w", "Split-CP"), cw(i, "a50", "a50_w", "Split-CP")] +
              [x for k in ("LW-CP", "CQR") for x in (f3(t.loc[i, ("stale", k)]), cw(i, "lf", "lf_w", k), cw(i, "a50", "a50_w", k))] for i in t.index],
        widths=[1.9, 0.6, 1.0, 1.0, 1.0, 0.6, 1.0, 1.0, 0.6, 1.0, 1.0])
    out["8"] = dict(caption=("Monitoring guide derived from the experiments" if not tr else "Deneylerden türetilen izleme rehberi"),
        header=[["Situation", "What to use", "Evidence in this study"] if not tr else ["Durum", "Ne kullanılmalı", "Bu çalışmadaki kanıt"]],
        rows=([["Constant-width intervals, batch may contain more difficult inputs", "Joint label-free forecast; warn below the target minus a margin", "forecast error 0.025 against 0.056; AUROC 0.94; 87% of failures flagged, 12% false alarms"],
               ["Model applied to unseen regions or seasons", "Disagreement ratio of two models of different type, then an audit", "ratio 1.5–2.4; AUROC 0.80–0.87 under real shift; forecasts 14–16 points too optimistic"],
               ["Response may change without the inputs", "Labelled audit; label-free signals are blind", "bike sharing: forecast 0.89, observed 0.50; 20 labels detect 96% of failures"],
               ["Locally adaptive intervals (LW-CP, CQR)", "Disagreement ratio and audits; do not rely on difficulty forecasts", "difficulty forecasts AUROC 0.50–0.61; warning or 20-label audit detects 92–93%"],
               ["Any deployment in which a few labels can be obtained", "Exact binomial audit, 20 labels per batch (50 at the 0.95 target)", "75–78% of real failures detected; false alarms 3–5%; small losses missed"],
               ["Batch flagged", "Recalibrate on the audit labels; inspect the width ratio", "coverage 0.90 restored in all settings; width ratio above 2 indicates the need to refit"],
               ["Inputs differ from the source data", "Do not treat a domain classifier as an alarm", "domain AUC 0.92–0.97 for every monthly batch, including those with intact coverage"]] if not tr else
              [["Sabit genişlikli aralıklar; yığın daha zor girdiler içerebilir", "Ortak etiketsiz tahmin; hedefin bir pay altına inince uyar", "tahmin hatası 0,056 yerine 0,025; AUROC 0,94; başarısızlıkların %87'si işaretlendi, yanlış alarm %12"],
               ["Model görülmemiş bölge veya mevsime uygulanıyor", "Farklı türde iki modelin uyuşmazlık oranı, ardından denetim", "oran 1,5–2,4; gerçek kaymada AUROC 0,80–0,87; tahminler 14–16 puan iyimser"],
               ["Yanıt, girdiler değişmeden değişebilir", "Etiketli denetim; etiketsiz sinyaller kördür", "bisiklet paylaşımı: tahmin 0,89, gözlenen 0,50; 20 etiket başarısızlıkların %96'sını yakalar"],
               ["Yerel uyarlanabilir aralıklar (LW-CP, CQR)", "Uyuşmazlık oranı ve denetim; zorluk tahminlerine güvenilmemeli", "zorluk tahminlerinde AUROC 0,50–0,61; uyarı veya 20 etiketli denetim %92–93 yakalar"],
               ["Birkaç etiketin elde edilebildiği her konuşlandırma", "Kesin binom denetimi, yığın başına 20 etiket (0,95 hedefinde 50)", "gerçek başarısızlıkların %75–78'i yakalandı; yanlış alarm %3–5; küçük kayıplar kaçırıldı"],
               ["Yığın işaretlendi", "Denetim etiketleriyle yeniden kalibre et; genişlik oranına bak", "tüm ortamlarda 0,90 kapsama geri geldi; 2'nin üzerindeki genişlik oranı yeniden uydurma gereğini gösterir"],
               ["Girdiler kaynak veriden farklı", "Alan sınıflandırıcısı alarm olarak kullanılmamalı", "her aylık yığında alan AUC 0,92–0,97; kapsaması bozulmayanlar dahil"]]), widths=[2.6, 2.9, 3.5])

    # ---- positioning table and sensitivity table
    out["P"] = dict(caption=("Position of this study among approaches for assessing a deployed model. Labels: what is needed from the deployment population" if not tr else
                             "Bu çalışmanın, konuşlandırılmış bir modeli değerlendirme yaklaşımları arasındaki yeri. Etiket: konuşlandırma kitlesinden gereken bilgi"),
        header=[["Approach", "Target quantity", "Labels", "What it provides", "Relation to this study"] if not tr else ["Yaklaşım", "Hedef büyüklük", "Etiket", "Sağladığı", "Bu çalışmayla ilişkisi"]],
        rows=([["Average thresholded confidence (Garg et al. 2022)", "accuracy of a classifier", "none", "accuracy forecast from the share of confident inputs", "regression counterpart: difficulty and joint forecasts (evaluated)"],
               ["Disagreement between models (Jiang et al. 2022; Baek et al. 2022)", "accuracy of a classifier", "none", "accuracy estimate from the agreement of two networks", "disagreement forecast and disagreement ratio for interval coverage (evaluated)"],
               ["Test-time recalibration (Yilmaz and Heckel 2022)", "conformal classification sets", "none", "new threshold from unlabelled target data", "label-free recalibration of regression intervals (evaluated)"],
               ["Weighted conformal prediction (Tibshirani et al. 2019)", "conformal intervals and sets", "none; likelihood ratio", "valid intervals when the ratio is known", "density-ratio forecast; weights reused for monitoring (evaluated)"],
               ["Adaptive conformal inference (Gibbs and Candès 2021)", "conformal intervals and sets", "one after every prediction", "long-run coverage through online updates", "not applicable to unlabelled batches (not evaluated)"],
               ["Sequential risk monitoring (Podkopaev and Ramdas 2022)", "risk of any model", "labelled stream", "anytime-valid test for a harmful increase of risk", "fixed-size audit is a one-shot analogue (sequential test not evaluated)"],
               ["Conformal test martingales (Vovk et al. 2021)", "exchangeability of the data", "labelled stream", "alarm when exchangeability is rejected", "detects change, not loss of coverage (not evaluated)"],
               ["This study", "coverage of conformal regression intervals", "none, or 20–50 per batch", "forecast, warning, audit and repair, with their failure cases", "–"]] if not tr else
              [["Ortalama eşiklenmiş güven (Garg et al. 2022)", "sınıflandırıcı doğruluğu", "yok", "güvenli girdilerin payından doğruluk tahmini", "regresyondaki karşılığı: zorluk ve ortak tahmin (değerlendirildi)"],
               ["Modeller arası uyuşmazlık (Jiang et al. 2022; Baek et al. 2022)", "sınıflandırıcı doğruluğu", "yok", "iki ağın uyumundan doğruluk kestirimi", "aralık kapsaması için uyuşmazlık tahmini ve uyuşmazlık oranı (değerlendirildi)"],
               ["Test anında yeniden kalibrasyon (Yilmaz and Heckel 2022)", "konformal sınıflandırma kümeleri", "yok", "etiketsiz hedef veriden yeni eşik", "regresyon aralıklarının etiketsiz yeniden kalibrasyonu (değerlendirildi)"],
               ["Ağırlıklı konformal tahmin (Tibshirani et al. 2019)", "konformal aralık ve kümeler", "yok; olabilirlik oranı", "oran bilindiğinde geçerli aralıklar", "yoğunluk oranı tahmini; ağırlıklar izleme için yeniden kullanıldı (değerlendirildi)"],
               ["Uyarlanabilir konformal çıkarım (Gibbs and Candès 2021)", "konformal aralık ve kümeler", "her tahminden sonra bir etiket", "çevrimiçi güncellemeyle uzun dönem kapsama", "etiketsiz yığınlara uygulanamaz (değerlendirilmedi)"],
               ["Ardışık risk izleme (Podkopaev and Ramdas 2022)", "herhangi bir modelin riski", "etiketli akış", "riskteki zararlı artış için her an geçerli test", "sabit büyüklükte denetim tek seferlik bir benzeridir (ardışık test değerlendirilmedi)"],
               ["Konformal test martingalleri (Vovk et al. 2021)", "verinin değiştirilebilirliği", "etiketli akış", "değiştirilebilirlik reddedildiğinde alarm", "kapsama kaybını değil değişimi saptar (değerlendirilmedi)"],
               ["Bu çalışma", "konformal regresyon aralıklarının kapsaması", "yok ya da yığın başına 20–50", "başarısız kaldıkları durumlarla birlikte tahmin, uyarı, denetim ve onarım", "–"]]), widths=[2.3, 1.5, 1.3, 2.0, 2.2])
    sv = pd.read_csv(T + "T8_sensitivity.csv"); sv = sv[sv.alpha == .1]; au = pd.read_csv(T + "T9_audit_size.csv"); au = au[au.alpha == .1]
    def srow(lab, sub):
        r = [lab]
        for k in ("Split-CP", "LW-CP", "CQR"):
            for ty in ("controlled", "real shift"):
                z = sub[(sub.kind == k) & (sub.type == ty)].iloc[0]; r.append(df(z.det, z.fa))
        r.append(pc(sub[sub.type == "real, no shift"].fa.mean())); return r
    rows = []
    for mg in (0.01, 0.025, 0.04): rows.append(srow(("Forecast warning, margin %.1f points" if not tr else "Tahmin uyarısı, pay %.1f puan") % (100 * mg), sv[sv.rule == f"forecast margin {mg}"]))
    for th in (1.1, 1.25, 1.5, 2.0): rows.append(srow(("Disagreement ratio above %.2f" if not tr else "Uyuşmazlık oranı %.2f üzeri") % th, sv[sv.rule == f"disagreement ratio {th}"]))
    for m in (10, 20, 30, 50, 100, 200): rows.append(srow(("Audit with %d labels" if not tr else "%d etiketli denetim") % m, au[au.m == m]))
    if tr: rows = [[c.replace(".", ",") if i == 0 else c for i, c in enumerate(r)] for r in rows]
    out["S"] = dict(caption=("Sensitivity of the warning rules to their thresholds and of the audit to its size at the 0.90 target: share of failing batches flagged / share of non-failing batches flagged (%). The last column is the false-alarm rate on real batches without shift, averaged over the three scores. Audit rows give the exact binomial power computed from the observed coverage of each batch" if not tr else
                             "0,90 hedefinde uyarı kurallarının eşiklerine ve denetimin büyüklüğüne duyarlılığı: işaretlenen başarısız yığın payı / işaretlenen başarısız olmayan yığın payı (%). Son sütun, kaymasız gerçek yığınlardaki yanlış alarm oranının üç skor üzerinden ortalamasıdır. Denetim satırları, her yığının gözlenen kapsamasından hesaplanan kesin binom gücünü verir"),
        header=[["Rule", "Split-CP", "", "LW-CP", "", "CQR", "", "No shift"] if not tr else ["Kural", "Split-CP", "", "LW-CP", "", "CQR", "", "Kayma yok"],
                (["", "Benchmark", "Real shift", "Benchmark", "Real shift", "Benchmark", "Real shift", "False alarms"] if not tr else ["", "Kıyaslama", "Gerçek kayma", "Kıyaslama", "Gerçek kayma", "Kıyaslama", "Gerçek kayma", "Yanlış alarm"])],
        rows=rows, widths=[2.6, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.9])
    ren = {"P": "1", "1": "2", "2": "3", "3": "4", "4": "5", "5": "6", "S": "7", "6": "8", "7": "9", "8": "10"}
    out = {ren[k]: v for k, v in out.items()}
    for v in out.values(): v["caption"] = v["caption"].replace("Section 3.2", "Section 3.2")
    json.dump(out, open(f"paper/tables_{L}.json", "w"), ensure_ascii=False, indent=1)
    return out
o = build("en"); build("tr")
for k in ("7",):
    print("TABLE", k); [print("  ", " | ".join(r)) for r in o[k]["rows"]]
