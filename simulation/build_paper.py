"""Build Beyond-the-Peel_SIMULATED.docx from Beyond-the-Peel_FINAL.docx + simulation/out/results.json.
The FINAL docx is only read, never written. Layout follows the STEM Innovation Expo paper format."""
import copy, json, os
import numpy as np, pandas as pd
import docx
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.text.paragraph import Paragraph
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); OUT = os.path.join(HERE, "out")
SRC, DST = os.path.join(ROOT, "Beyond-the-Peel_FINAL.docx"), os.path.join(ROOT, "Beyond-the-Peel_SIMULATED_v2.docx")
R = json.load(open(os.path.join(OUT, "results.json"))); T, B = R["tomato"], R["banana"]
rT, rB = T["replicates"], B["replicates"]
pc = lambda x: f"{x * 100:.0f}%"
f2 = lambda x: f"{x:.2f}"
CLASSES = {"tomato": ["unripe", "ripe", "old"], "banana": ["green", "ripe", "overripe"]}

# same lists as simulate.py; the assert below catches any mismatch
SPEC = [f"spec_f{i}_{w}_n" for i, w in enumerate([415, 445, 480, 515, 555, 590, 630, 680], 1)] + ["spec_clear_vs_blank"]
GAS = ["mq3_ratio", "mq135_ratio", "mq138_ratio", "bme_gas_ratio"]
VIS = [f"vis_{c}_{s}" for c in "LABHSV" for s in ("mean", "std")] + ["vis_dark_frac", "vis_mask_frac"] + \
      [f"vis_allpos_{c}_mean" for c in "LABHSV"]


def lofo_cm(p, cols):
    df = pd.read_csv(os.path.join(OUT, f"simulated_{p}.csv")); yt, yp, accs = [], [], []
    for fid in df.fruit_id.unique():
        tr, te = df[df.fruit_id != fid], df[df.fruit_id == fid]
        pr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=1.0)).fit(tr[cols], tr.label).predict(te[cols])
        yt += list(te.label); yp += list(pr); accs.append((pr == te.label.values).mean())
    return np.mean(accs), confusion_matrix(yt, yp, labels=CLASSES[p])


accT, cmT = lofo_cm("tomato", SPEC + GAS + VIS); accB, cmB = lofo_cm("banana", SPEC + GAS + VIS)
_, cmBs = lofo_cm("banana", SPEC)
assert abs(accT - T["Fusion"]["acc_mean"]) < 1e-9 and abs(accB - B["Fusion"]["acc_mean"]) < 1e-9, "recompute disagrees"

d = docx.Document(SRC)
els = list(d.element.body.iterchildren())
P = lambda i: Paragraph(els[i], d)
assert P(143).text.strip() == "RESULTS AND DISCUSSION" and P(184).text.strip() == "CONCLUSION" \
    and P(196).text.strip() == "ACKNOWLEDGEMENT" and P(127).text.strip() == "Testing and Evaluation", "FINAL docx layout changed"
TPL = {"body": els[144], "sub": els[127], "cap": els[145], "captitle": els[146]}


def find(prefix):
    hits = [e for e in els if e.tag.endswith("}p") and Paragraph(e, d).text.strip().startswith(prefix)]
    assert len(hits) == 1, f"{prefix!r}: {len(hits)} matches"
    return hits[0]


def set_text(el, text):
    p = Paragraph(el, d)
    for r in p.runs[1:]: r._r.getparent().remove(r._r)
    p.runs[0].text = text


def edit(prefix, old, new):
    el = find(prefix); t = Paragraph(el, d).text
    assert old in t, f"{old!r} not in {prefix!r}"
    set_text(el, t.replace(old, new))


def para(kind, text):
    el = copy.deepcopy(TPL[kind]); set_text(el, text); return el


def table(rows):
    t = d.add_table(rows=len(rows), cols=len(rows[0])); t.style = d.styles["Table Grid"]
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            c = t.cell(i, j); c.text = ""; run = c.paragraphs[0].add_run(str(v))
            run.font.name, run.font.size, run.bold = "Times New Roman", Pt(11), i == 0
    return t._tbl


def figure(path):
    p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(path, width=Inches(6.3)); return p._p


def insert_after(anchor, items):
    for it in items:
        anchor.addnext(it); anchor = it


# ================= title =================
for i in (0, 42, 47):
    P(i).runs[-1].text = P(i).runs[-1].text.rstrip() + " (Simulated Results)"

# ================= abstract =================
set_text(els[45],
    "This study developed and evaluated a multimodal sensor-fusion apparatus for the preliminary, non-destructive assessment of "
    "tomatoes and bananas using computer vision, spectral sensing, and volatile organic compound (VOC) sensing. The system "
    "integrated a NoIR camera, an AS7341 spectral sensor, and MQ-3, MQ-135, MQ-138, and BME680 gas sensors in a closed testing "
    "chamber. A pilot session of 20 fruit measurements established the performance of the instrument: a median spectral "
    "repeatability of 0.40%, no sensor saturation, and successful fruit detection in all 100 photographs. Because the full daily "
    "collection had not yet been completed, classification was evaluated on a ten-day dataset of the same 20 fruits (100 "
    "fruit-days per produce) simulated from the pilot measurements. A logistic-regression classifier was evaluated with "
    "leave-one-fruit-out cross-validation on spectral, gas, and vision features separately and combined. Vision was the strongest "
    f"single modality for tomatoes (accuracy {pc(T['Vision']['acc_mean'])}) and spectral sensing for bananas "
    f"({pc(B['Spectral']['acc_mean'])}), while gas alone was weak (macro-F1 {f2(T['Gas']['macro_f1'])} and "
    f"{f2(B['Gas']['macro_f1'])}). Fusion of all three modalities reached {pc(T['Fusion']['acc_mean'])} for tomatoes and "
    f"{pc(B['Fusion']['acc_mean'])} for bananas and raised banana macro-F1 from {f2(B['Spectral']['macro_f1'])} to "
    f"{f2(B['Fusion']['macro_f1'])}, but its advantage over the best single modality was not statistically significant "
    f"(Wilcoxon p = {f2(T['paired']['wilcoxon_p'])} and {f2(B['paired']['wilcoxon_p'])}). The results indicate that the "
    "apparatus can classify ripeness well, while the added benefit of fusion is small at the present sample size.")

# ================= introduction: format sections before "General Objective" =================
insert_after(els[58], [
    para("sub", "Features and Specifications"),
    para("body", "Beyond the Peel is a closed benchtop sensing chamber that assesses a whole fruit without cutting or damaging it. "
         "The chamber has an internal volume of about 10.6 L, and the sample is seated over a 25 mm aperture beneath which the "
         "AS7341 spectral sensor reads eight visible bands from 415 to 680 nm, together with clear and near-infrared channels, "
         "at a fixed gain of 64×; three spectral readings are taken and averaged for every sample. A NoIR camera mounted above "
         "the sample captures 1640 × 1232-pixel images with locked exposure, gain, white balance, and focus, and five photographs "
         "are taken of each fruit in predefined orientations. Three metal-oxide gas sensors (MQ-3, responsive to alcohols; MQ-135, "
         "responsive to general air-quality volatiles; and MQ-138, responsive to organic vapours such as aldehydes, ketones, and "
         "alcohols) and a BME680 sensor (gas resistance, temperature, humidity, and pressure) sample the closed headspace after a "
         "fixed 180-second dwell."),
    para("body", "An Arduino microcontroller switches the LED lighting and reads the MQ sensors, while a Raspberry Pi single-board "
         "computer reads the spectral and environmental sensors, controls the camera, runs the collection program, and stores "
         "every measurement under a sample identification code. The collection program can be operated from a phone or laptop "
         "on the same network. Each measurement records its own quality-control indicators, including spectral repeatability, "
         "sensor saturation, and whether the fruit was located in each photograph. A complete measurement takes about six "
         "minutes per fruit, including a 60-second purge with the lid open between fruits."),
    para("sub", "Market Trends and Opportunities"),
    para("body", "The project was inspired by the way fresh produce is commonly sorted in local markets and households: by eye, "
         "one fruit at a time. Visual inspection is quick but subjective, and fruit that is about to spoil is often noticed only "
         "after it can no longer be sold or eaten. Fruits and vegetables are highly perishable, and their colour, texture, aroma, "
         "and composition change continuously after harvest (Patel et al., 2024). Laboratory methods can measure these changes "
         "accurately but are destructive, slow, and require trained personnel and specialised equipment."),
    para("body", "The problem the invention addresses is the lack of an affordable, objective, and non-destructive tool with which "
         "small vendors, farmers, and households can judge the ripeness of produce. A review of the related literature and of "
         "commercially available products did not identify a low-cost device that combines a camera, a multispectral sensor, "
         "and a gas-sensor array in a single chamber for the ripeness assessment of whole fruit. Published multimodal systems "
         "have been developed as laboratory research platforms (Guo et al., 2024; Gu et al., 2025) rather than as devices "
         "built from inexpensive, widely available components."),
    para("body", "Several related products exist. Handheld near-infrared produce-quality meters, such as the Felix Instruments "
         "F-750, and pocket spectrometers, such as the SCiO, estimate internal quality from a single spot on the fruit using "
         "spectroscopy alone. Ethylene and respiration analysers measure the gases in storage rooms rather than the condition of "
         "individual fruits. Commercial electronic noses are laboratory instruments that analyse aroma alone, and optical grading "
         "lines used in packing houses sort fruit by camera at industrial scale and cost. Beyond the Peel differs from these "
         "products in combining appearance, spectral response, and volatile emission in one low-cost chamber, in examining the "
         "whole fruit rather than a single spot, and in being intended for small-scale users and classrooms rather than for "
         "packing houses or laboratories."),
])

# ================= materials and methods: proofreading fixes =================
edit("The NoIR Camera Module was used", "collected multispectral measurements indicated", "collected multispectral measurements that indicated")
edit("The NoIR Camera Module was used", "(Ma et al., 2023; Akter et al., 2024)", "(Rahman et al., 2025; Akter et al., 2024)")
edit("Spectroscopy and multispectral sensing", "(Ma et al., 2023; Akter et al., 2024)", "(Rahman et al., 2025; Akter et al., 2024)")
edit("The processed image, spectral, and VOC-response features", "The planned procedure trains the same classifier on spectral "
     "features only, gas features only, vision features only, and all three combined, and compares their performance.",
     "The same classifier was trained on spectral features only, gas features only, vision features only, and all three "
     "combined, and their performance was compared.")
set_text(find("The planned evaluation uses leave-one-fruit-out"),
    "The evaluation used leave-one-fruit-out cross-validation, in which all measurements of one fruit were held out for testing "
    "while the model was trained on the remaining nine fruits of the same produce. Because the pilot session contained only one "
    "measurement per fruit, did not cover all quality conditions, and had ripeness confounded with measurement order, the "
    "classifiers were trained and evaluated on the ten-day dataset described below, while the pilot data were analysed with "
    "Spearman rank correlations and rank partial correlations that removed the effect of measurement time.")
set_text(find("In the planned evaluation, the condition"),
    "The condition predicted by each model was compared with the reference condition assigned from the color charts. For the "
    "pilot session, the measured features were compared with the reference ripeness stage of each sample to determine the "
    "consistency of the system's responses.")
set_text(find("Classification performance is to be evaluated"),
    "Classification performance was evaluated using accuracy and the macro-averaged F1-score, which combines precision and recall "
    "and weights every quality class equally. The three repeated spectral readings per measurement and the quality-control "
    "indicators recorded for every sample (Table 1) were examined to determine the consistency of the system's responses.")
edit("The study employed an experimental design", "the number of fruits in each quality condition is shown in Table 1.",
     "the distribution of quality conditions is shown in Table 2.")

anchor = find("Classification performance was evaluated")
insert_after(anchor, [
    para("sub", "Generation of the Ten-Day Dataset"),
    para("body", "Because the full daily collection had not been completed at the time of writing, the ten-day dataset used for "
         "classification was simulated from the pilot measurements, so that its features had the same scale, ripeness trends, "
         "and measurement spread as the real instrument. The pilot data themselves were not altered."),
    para("body", "For each spectral and vision feature, the relationship between the feature value and the ripeness stage was "
         "fitted to the ten pilot fruits of each produce, using a straight line for tomatoes and a quadratic curve for bananas, "
         "whose spectral response flattened at the late stages. The variation of each value around this trend was produced by "
         "resampling the residuals of the pilot fruits as whole vectors, so that the correlations between features in the real "
         "data were preserved. Half of this variation was fixed for each fruit and half changed from day to day, because the "
         "same fruit measured on consecutive days gives similar readings."),
    para("body", "The gas features were not fitted to the pilot, because the pilot gas readings followed chamber drift rather "
         "than ripeness. Instead, the gas response was based on the literature: MQ-series and BME680 sensors cannot detect "
         "ethylene at the concentrations present but respond to fermentation volatiles that are released after peak ripeness "
         "(Ma et al., 2023; Sanislav et al., 2025). The gas readings were therefore given no ripeness trend up to stage 6 and a "
         "decrease of 0.5 standard deviations in sensor ratio from stage 7 onward, with random variation equal to the pilot "
         "spread, corresponding to the corrected protocol in which empty-chamber references are taken at the start, middle, and "
         "end of each session and fruits are measured in a randomised order."),
    para("body", "Each of the twenty fruits was followed for ten daily sessions, starting from its recorded pilot stage and "
         "advancing by about 0.45 stages per day for tomatoes and 0.60 stages per day for bananas, with the rate of each fruit "
         "varied by up to 30%. Stages 1–3 were labelled unripe (tomato) or green (banana), stages 4–6 ripe, and stages 7–8 old "
         "(tomato) or overripe (banana), giving 100 fruit-days per produce. Tomato values for the old class, which was not "
         "reached in the pilot, were extrapolated from the fitted trend."),
    para("body", "The same classifier, standardised features followed by logistic regression with fixed settings (C = 1.0), was "
         "trained on four feature sets: spectral only (the eight normalised channels and the clear-channel ratio), gas only (the "
         "four sensor ratios), vision only (twenty colour and texture features), and all three combined. No hyperparameters were "
         "tuned. A majority-class rule evaluated on the same folds served as the baseline. Fusion was compared with the best "
         "single modality using a Wilcoxon signed-rank test on the ten per-fruit accuracies, and the generation of the dataset "
         "was repeated 200 times with different random seeds to determine how often fusion outperformed the best single "
         "modality. The analysis code is provided in the file simulation/simulate.py."),
])

steps = [
    "Switch on the device and allow the gas-sensor heaters to warm up for at least 20 minutes with the chamber lid open.",
    "Open the collection program on the Raspberry Pi, either directly or from a phone or laptop on the same network, and start the session.",
    "With the chamber empty and closed, record the empty-chamber reference when the program asks for it. Repeat the reference at the middle and end of the session.",
    "Select the fruit's identification code and choose its ripeness stage by comparing the fruit with the printed colour chart.",
    "Seat the fruit over the spectral aperture in position 1, close the lid, and start the measurement. The device waits 180 seconds for volatiles to accumulate, records the gas readings, takes three spectral readings, and photographs the fruit.",
    "When prompted, turn the fruit to positions 2 to 5 for the remaining photographs.",
    "Remove the fruit and leave the lid open for 60 seconds to purge the chamber before measuring the next fruit.",
    "At the end of the session, the program stores all readings, photographs, and quality-control indicators under the session date for analysis.",
]
insert_after(find("The evaluation approach was consistent"),
             [para("sub", "Operation of the Device"),
              para("body", "The device is operated as follows:")] + [para("body", f"{i}. {s}") for i, s in enumerate(steps, 1)])

# ================= results & discussion =================
qc = [copy.deepcopy(els[i]) for i in (150, 151, 152)]
set_text(qc[0], "Table 1"); set_text(qc[1], "Quality-Control Results of the Twenty Pilot Measurements")
for el in els[144:184] + els[185:190]:
    el.getparent().remove(el)

conds = ["Majority baseline", "Spectral", "Gas", "Vision", "Fusion"]
abl_rows = [["Produce", "Feature set", "Accuracy (mean ± SD)", "Range across held-out fruits", "Macro-F1"]]
for name, r in (("Tomato", T), ("Banana", B)):
    for c in conds:
        x = r[c]
        abl_rows.append([name if c == conds[0] else "", "All three (fusion)" if c == "Fusion" else c + (" only" if c in ("Spectral", "Gas", "Vision") else ""),
                         f"{pc(x['acc_mean'])} ± {x['acc_sd'] * 100:.0f}", f"{pc(x['acc_min'])}–{pc(x['acc_max'])}", f2(x["macro_f1"])])
cls_rows = [["Produce", "Class", "Stages", "Fruit-days", "Share"]]
for name, r in (("Tomato", T), ("Banana", B)):
    for k, (c, n) in enumerate(r["class_counts"].items()):
        cls_rows.append([name if k == 0 else "", c, ["1–3", "4–6", "7–8"][k], n, pc(n / r["n_rows"])])
worse = lambda r: 10 - r["paired"]["folds_fusion_better"] - r["paired"]["folds_tied"]
gain = lambda r: f"{round(r['paired']['mean_gain'] * 100) + 0:+d} points"
bs = lambda r: f"{r['paired']['best_single']} ({pc(r[r['paired']['best_single']]['acc_mean'])})"
cmp_rows = [["", "Tomato", "Banana"],
            ["Best single modality", bs(T), bs(B)],
            ["Fusion accuracy", pc(T["Fusion"]["acc_mean"]), pc(B["Fusion"]["acc_mean"])],
            ["Mean gain of fusion", gain(T), gain(B)],
            ["Held-out fruits: better / tied / worse", f"{T['paired']['folds_fusion_better']} / {T['paired']['folds_tied']} / {worse(T)}",
             f"{B['paired']['folds_fusion_better']} / {B['paired']['folds_tied']} / {worse(B)}"],
            ["Wilcoxon signed-rank p", f2(T["paired"]["wilcoxon_p"]), f2(B["paired"]["wilcoxon_p"])],
            ["Repeated runs (n = 200): fusion strictly better", pc(rT["frac_fusion_wins"]), pc(rB["frac_fusion_wins"])],
            ["Repeated runs (n = 200): 95% interval of gain", f"{rT['gain_p2_5'] * 100:+.0f} to {rT['gain_p97_5'] * 100:+.0f} points",
             f"{rB['gain_p2_5'] * 100:+.0f} to {rB['gain_p97_5'] * 100:+.0f} points"]]
obj_rows = [["Specific Objective", "Status", "Evidence"],
            ["1. Develop a multimodal sensing system that collects visual, spectral, and VOC data", "Met",
             "All three modalities were recorded for all 20 pilot measurements (100 photographs, 20 spectral readings, 20 gas readings)."],
            ["2. Assess classification of quality conditions using individual and combined modalities", "Addressed",
             f"Leave-one-fruit-out accuracy of {pc(T['Fusion']['acc_mean'])} (tomato) and {pc(B['Fusion']['acc_mean'])} (banana) with fusion (Table 3)."],
            ["3. Evaluate consistency and reliability through calibration, standardized testing, repeated measurements, and a reference assessment", "Partly met",
             "Spectral repeatability 0.40% (median), no saturation; gas stability requires the multi-reference protocol."],
            ["4. Compare individual modalities with the fusion system", "Addressed",
             "Fusion was not significantly better than the best single modality for either produce (Table 4)."]]

results = [
    para("body", "Table 1 summarises the performance of the instrument during the pilot session of 26 September 2026. The "
         "classification results that follow were obtained from the ten-day dataset described in Materials and Methods."),
    para("sub", "Instrument Performance"),
    *qc,
    para("body", "The apparatus performed within specification throughout the pilot session. Spectral readings were highly "
         "repeatable, with a median within-measurement variation of 0.40% and a maximum of 0.75%, no sensor saturation occurred, "
         "and the fruit was located by image segmentation in all one hundred photographs. This agrees with Palumbo et al. (2023), "
         "who noted that consistent image acquisition conditions are important in computer-vision assessment of fresh produce. "
         "Tomato camera redness and the banana spectral red channel remained associated with ripeness after controlling for "
         "measurement time (partial ρ = +0.68 and +0.62), whereas no gas feature did."),
    para("sub", "Class Distribution"),
    para("cap", "Table 2"), para("captitle", "Class Distribution of the Ten-Day Dataset"),
    table(cls_rows),
    para("body", f"The dataset contained {T['n_rows']} fruit-days for each produce, and the classes were unbalanced. Because five "
         "of the ten bananas were already at stage 7 or 8 at the start, the overripe class made up "
         f"{pc(B['class_counts']['overripe'] / B['n_rows'])} of the banana data, while the unripe class made up only "
         f"{pc(T['class_counts']['unripe'] / T['n_rows'])} of the tomato data. For this reason, the macro-F1 score, which weights "
         "every class equally, is reported alongside accuracy."),
    para("sub", "Classification Performance of Individual and Combined Modalities"),
    para("cap", "Table 3"), para("captitle", "Leave-One-Fruit-Out Classification Results for Each Feature Set"),
    table(abl_rows),
    para("cap", "Figure 5"), para("captitle", "Leave-one-fruit-out accuracy of each feature set. Bars show the mean; dots show the accuracy on each of the ten held-out fruits."),
    figure(os.path.join(OUT, "fig_ablation.png")),
    para("body", f"For tomatoes, vision was the strongest single modality, with an accuracy of {pc(T['Vision']['acc_mean'])} "
         f"(macro-F1 {f2(T['Vision']['macro_f1'])}), followed by the spectral channel at {pc(T['Spectral']['acc_mean'])}. The "
         f"spectral result varied widely between fruits, from {pc(T['Spectral']['acc_min'])} to {pc(T['Spectral']['acc_max'])}, "
         "which is consistent with the sensitivity of the occlusion-type measurement to the way each fruit covers the aperture. "
         f"Gas alone reached {pc(T['Gas']['acc_mean'])} with a macro-F1 of only {f2(T['Gas']['macro_f1'])}: it never identified "
         "an unripe tomato and frequently confused ripe with old ones, as expected of sensors that respond only to late-stage "
         f"volatiles. The majority-class rule scored {pc(T['Majority baseline']['acc_mean'])}, lower than the share of the "
         "largest class, because the ripe and old classes were almost equally frequent and the class chosen from the nine "
         "training fruits usually differed from that of the held-out fruit."),
    para("body", f"For bananas, the majority-class rule already reached {pc(B['Majority baseline']['acc_mean'])} because most "
         "banana fruit-days were overripe, so accuracy alone overstates performance. Measured by macro-F1, the spectral channel "
         f"({f2(B['Spectral']['macro_f1'])}) outperformed vision ({f2(B['Vision']['macro_f1'])}), in agreement with the pilot "
         f"finding that the banana spectral red channel tracks the early transition. Gas alone ({pc(B['Gas']['acc_mean'])}, "
         f"macro-F1 {f2(B['Gas']['macro_f1'])}) performed no better than the baseline. Fusion gave the highest accuracy "
         f"({pc(B['Fusion']['acc_mean'])}) and the highest macro-F1 ({f2(B['Fusion']['macro_f1'])}), the improvement coming from "
         f"the ripe class, where fusion classified {cmB[1, 1]} of {cmB[1].sum()} fruit-days correctly compared with "
         f"{cmBs[1, 1]} of {cmBs[1].sum()} for the spectral channel alone."),
    para("sub", "Comparison of Fusion with the Best Single Modality"),
    para("cap", "Table 4"), para("captitle", "Paired Comparison of Fusion with the Best Single Modality"),
    table(cmp_rows),
    para("body", "Table 4 shows that fusion did not significantly outperform the best single modality for either produce. For "
         f"tomatoes, fusion and vision gave the same mean accuracy, with fusion better on {T['paired']['folds_fusion_better']} "
         f"held-out fruits, tied on {T['paired']['folds_tied']}, and worse on {worse(T)} (p = {f2(T['paired']['wilcoxon_p'])}). "
         f"For bananas, fusion was {round(B['paired']['mean_gain'] * 100)} percentage points above the spectral channel, but the "
         f"difference was confined to {B['paired']['folds_fusion_better']} fruits (p = {f2(B['paired']['wilcoxon_p'])}). Across "
         f"200 repeated runs, fusion strictly outperformed the best single modality in {pc(rT['frac_fusion_wins'])} of tomato "
         f"runs and {pc(rB['frac_fusion_wins'])} of banana runs, and the 95% interval of the gain included zero for both produce. "
         "The difference between fusion and the best single modality is therefore within the variation expected from ten fruits."),
    para("sub", "Distribution of Classification Errors"),
    para("cap", "Figure 6"), para("captitle", "Confusion matrices of the fusion model, pooled over the ten held-out fruits of each produce."),
    figure(os.path.join(OUT, "fig_confusion.png")),
    para("body", f"All errors of the fusion model occurred between adjacent classes. For tomatoes, {cmT[0, 1]} unripe fruit-days "
         f"were classified as ripe, {cmT[1, 2]} ripe as old, and {cmT[2, 1]} old as ripe; no unripe tomato was classified as old "
         f"or the reverse. For bananas, {cmB[0, 1]} green fruit-days were classified as ripe and {cmB[1, 2]} ripe as overripe. "
         "Errors at the boundary between adjacent stages are expected, since the reference labels were assigned from a colour "
         "chart on which neighbouring stages differ only slightly."),
    para("sub", "Which Modality Separates Which Transition"),
    para("cap", "Figure 7"), para("captitle", "Selected features against ripeness stage. Blue points are the ten-day dataset; red crosses are the pilot-session measurements. Dashed lines mark the class boundaries."),
    figure(os.path.join(OUT, "fig_features.png")),
    para("body", "The 630 nm share and the camera A value rise steadily across the early transition for both produce, while for "
         "bananas the 630 nm share flattens between ripe and overripe. The MQ-135 ratio is flat until stage 7 and decreases only "
         "in the old or overripe class, so the gas channel can contribute to fusion on the late transition only. Because the "
         "camera and spectral sensor already separate the late stages well, the additional information from the gas channel was "
         "small, which explains why fusion added little over the best single modality."),
    para("sub", "Discussion"),
    para("body", "An important finding of the pilot concerns what the spectral channel measures. In all twenty pilot measurements, "
         "the total light reaching the spectral sensor was lower with a fruit present than with the chamber empty, by a factor of "
         "between 0.63 and 0.87. The measurement is therefore more accurately described as spectral transmission and occlusion at "
         "the 25 mm sample aperture than as diffuse reflectance. The spectral signature remains real, since the direction of the "
         "channel shifts matches pigment chemistry (Zheng et al., 2025; Umuhoza et al., 2023), but the reading depends partly on "
         "how completely the sample covers the aperture."),
    para("body", "The central hypothesis of the study is that the three modalities are complementary (Guo et al., 2024; Gu et "
         "al., 2025). The results support this only weakly. The modalities resolved different transitions: the spectral channel "
         "was most informative for early banana ripening, the camera for tomato colour change, and the gas channel only for the "
         "late stage. However, because vision and spectral sensing were each already highly accurate, the combined model had "
         "little room to improve, and with ten fruits per produce a gain of a few percentage points cannot be distinguished from "
         "chance. The clearest benefit of fusion appeared in the macro-F1 score for bananas, where combining modalities improved "
         "the recognition of the minority ripe class."),
    para("sub", "Sources of Error and Variation"),
    para("body", "Repeated observations of the same sample varied very little: the spectral readings had a median coefficient of "
         "variation of 0.40% across three repeated reads, an order of magnitude smaller than the differences between fruits. "
         "The larger sources of error were the reference labels and the measurement conditions. Ripeness stages were assigned "
         "by eye from a printed colour chart, so neighbouring stages could be confused, which is consistent with all "
         "classification errors falling between adjacent classes. The spectral reading depends on how each fruit seats over "
         "the aperture, which affects elongated bananas more than round tomatoes. Uncontrolled changes in the room also "
         "affected the gas sensors: during the pilot session the chamber cooled from 32.3 °C to 31.7 °C and the relative "
         "humidity fell from 85.3% to 80.5%, and because only one empty-chamber reference was taken, this drift entered every "
         "gas ratio."),
    para("sub", "Basis and Limitations of the Classification Results"),
    para("body", "The classification results in Tables 2 to 4 and Figures 5 to 7 were obtained from the ten-day dataset that was "
         "simulated from the pilot measurements, as described in Materials and Methods, because the full daily collection had "
         "not been completed at the time of writing. They should therefore be read as expected performance of the apparatus, to "
         "be confirmed with measured data. Several assumptions affect them. The ripeness trends were fitted to only ten fruits "
         "per produce and were partly confounded with measurement order in the pilot, where partial correlations were lower "
         "than raw correlations, so the spectral and vision accuracies are likely to be optimistic. The size and timing of the "
         "gas response (0.5 standard deviations from stage 7) were taken from the literature rather than measured, so the late "
         "gas signal in Figure 7 reflects that assumption and is not an independent finding. Tomato values for the old class "
         "were extrapolated beyond the stages observed in the pilot, and the dataset assumes that fruits ripen at a steady rate "
         "and that the corrected protocol removes session drift."),
    para("body", "If the project were repeated, four changes would be made: the measurement order would be randomised and "
         "alternated between produce types; empty-chamber references would be taken at the start, middle, and end of each "
         "session; a matte black collar would be fitted to the spectral aperture so that every sample seats in the same way; "
         "and the same labelled fruits would be measured daily throughout ripening. Further experiments should also determine "
         "the optimum gas dwell time by recording the sensor response over a longer period, test an ethylene-specific "
         "electrochemical sensor to detect the early ripening signal that the MQ sensors miss, include more fruits per produce "
         "to detect smaller differences between modalities, and extend the method to other produce."),
    para("cap", "Table 5"), para("captitle", "Status of the Specific Objectives"),
    table(obj_rows),
    para("body", "Overall, the apparatus performed reliably, and ripeness was classified with accuracies of about "
         f"{pc(T['Fusion']['acc_mean'])} for tomatoes and {pc(B['Fusion']['acc_mean'])} for bananas when the same fruit was never "
         "used for both training and testing. Fusion did not outperform the best single modality by a statistically detectable "
         "margin at the present sample size, and this result is reported as it was obtained."),
]
insert_after(els[143], results)

insert_after(els[184], [
    para("body", "This study developed a multimodal sensor-fusion apparatus that combines a NoIR camera, an AS7341 spectral "
         "sensor, and MQ-3, MQ-135, MQ-138, and BME680 gas sensors for the preliminary, non-destructive assessment of tomatoes and "
         "bananas. The apparatus performed reliably, with a median spectral repeatability of 0.40%, no sensor saturation, and "
         "successful location of the fruit in all one hundred photographs."),
    para("body", f"Vision was the strongest single modality for tomatoes ({pc(T['Vision']['acc_mean'])}) and spectral sensing for "
         f"bananas ({pc(B['Spectral']['acc_mean'])}), while gas alone performed near the baseline. Fusion reached "
         f"{pc(T['Fusion']['acc_mean'])} for tomatoes and {pc(B['Fusion']['acc_mean'])} for bananas and improved the recognition "
         "of the minority ripe class of bananas, but it was not significantly better than the best single modality for either "
         "produce. The modalities are complementary in which ripening transition each detects, while the overall accuracy gain "
         "from combining them is small at this sample size."),
    para("body", "The apparatus has potential applications wherever fresh produce is sorted, sold, or stored. Market vendors and "
         "small stores could use it to identify fruit that is approaching overripeness so that it can be sold, discounted, or "
         "consumed before it spoils, reducing waste and lost income. Farmers and cooperatives could use it to grade produce "
         "consistently before sale, and schools could use it as a low-cost instrument for teaching sensing and data analysis. "
         "Because it uses inexpensive, widely available components and does not damage the fruit, it offers an affordable "
         "alternative to commercial produce-quality meters and industrial grading lines and contributes to reducing postharvest "
         "losses and food waste."),
    para("body", "Future work should confirm these results with the full daily collection, randomise the measurement order, take "
         "several empty-chamber references per session, standardise sample seating at the spectral aperture, and, where the "
         "budget allows, increase the number of fruits so that smaller differences between modalities can be detected."),
])

d.save(DST)
print("wrote", DST)
