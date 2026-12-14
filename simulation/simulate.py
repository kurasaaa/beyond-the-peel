"""Simulated four-way ablation, seeded from the real 26 Sept pilot (train/samples.csv).

Every row produced here is SYNTHETIC. Nothing is written back to train/.
Generative model per produce:
  feature = mean_curve(stage) + sqrt(.5)*fruit_residual + sqrt(.5)*day_residual
  - spectral & vision mean_curve: fitted to the pilot (tomato linear, banana quadratic in stage)
  - gas mean_curve: flat until stage 7, then shifted by GAS_SHIFT pilot SDs (literature mechanism:
    MOS sensors miss ethylene, respond to late fermentation volatiles) -- an ASSUMPTION, not a fit.
    Gas noise is independent normal at the pilot SD: the pilot's correlated gas residual was session
    drift, which the corrected protocol (3 references/session, randomised order) removes.
  - residual vectors are resampled whole from pilot fruits, so cross-feature correlation is kept
Trajectories start at each pilot fruit's real stage and advance daily for N_DAYS.
"""
import json, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, confusion_matrix

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)
pilot = pd.read_csv(os.path.join(HERE, "..", "train", "samples.csv"))

SPEC = [f"spec_f{i}_{w}_n" for i, w in enumerate([415, 445, 480, 515, 555, 590, 630, 680], 1)] + ["spec_clear_vs_blank"]
GAS = ["mq3_ratio", "mq135_ratio", "mq138_ratio", "bme_gas_ratio"]
VIS = [f"vis_{c}_{s}" for c in "LABHSV" for s in ("mean", "std")] + ["vis_dark_frac", "vis_mask_frac"] + \
      [f"vis_allpos_{c}_mean" for c in "LABHSV"]
GROUPS = {"Spectral": SPEC, "Gas": GAS, "Vision": VIS, "Fusion": SPEC + GAS + VIS}
FEATS = SPEC + GAS + VIS
CLASSES = {"tomato": ["unripe", "ripe", "old"], "banana": ["green", "ripe", "overripe"]}
RATE = {"tomato": 0.45, "banana": 0.60}  # stages/day; bananas ripen faster
N_DAYS, N_REPS, MAIN_SEED, GAS_SHIFT = 10, 200, 2026, 0.5


def label(produce, stage):
    return CLASSES[produce][0 if stage <= 3 else 1 if stage <= 6 else 2]


def fit_model(p):
    d = pilot[pilot.produce == p]
    s = d.stage.values.astype(float)
    deg = 1 if p == "tomato" else 2
    coefs = {f: np.polyfit(s, d[f].values, deg) for f in FEATS}
    resid = np.column_stack([d[f].values - np.polyval(coefs[f], s) for f in FEATS])
    sd = resid.std(axis=0, ddof=deg + 1)
    for j, f in enumerate(FEATS):  # gas: replace session-drift-confounded fit with the assumed late shift
        if f in GAS:
            coefs[f] = None
    gas_mean = {f: d[f].mean() for f in GAS}
    return dict(coefs=coefs, resid=resid, sd=sd, gas_mean=gas_mean, start=dict(zip(d.fruit_id, s)))


def mean_curve(m, f, j, stage):
    if f in GAS:  # MOS ratios fall when reducing VOCs are present
        return m["gas_mean"][f] - (GAS_SHIFT * m["sd"][j] if stage >= 7 else 0.0)
    return np.polyval(m["coefs"][f], min(stage, 8))  # tomato 'old' is linear extrapolation


def simulate(p, m, rng):
    rows = []
    for fid, s0 in m["start"].items():
        rate = RATE[p] * rng.uniform(0.7, 1.3)
        fruit_r = m["resid"][rng.integers(len(m["resid"]))]
        for day in range(N_DAYS):
            stage = int(round(min(8, s0 + rate * day)))
            day_r = m["resid"][rng.integers(len(m["resid"]))] * rng.choice([-1, 1])
            x = [mean_curve(m, f, j, stage) + (rng.normal(0, m["sd"][j]) if f in GAS else
                 np.sqrt(.5) * (fruit_r[j] + day_r[j])) for j, f in enumerate(FEATS)]
            rows.append(dict(fruit_id=fid, day=day + 1, stage=stage, label=label(p, stage), **dict(zip(FEATS, x))))
    return pd.DataFrame(rows)


def lofo(df, cols):
    """Leave-one-fruit-out; same classifier, fixed hyperparameters, for every condition."""
    accs, yt, yp = [], [], []
    for fid in df.fruit_id.unique():
        tr, te = df[df.fruit_id != fid], df[df.fruit_id == fid]
        if cols is None:  # majority-class baseline
            pred = np.full(len(te), tr.label.mode()[0])
        else:
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=1.0))
            pred = clf.fit(tr[cols], tr.label).predict(te[cols])
        accs.append((pred == te.label.values).mean()); yt += list(te.label); yp += list(pred)
    return np.array(accs), yt, yp


models = {p: fit_model(p) for p in CLASSES}
results, cms, reps = {}, {}, {p: [] for p in CLASSES}
for p in CLASSES:
    df = simulate(p, models[p], np.random.default_rng(MAIN_SEED + (p == "banana")))
    df.to_csv(os.path.join(OUT, f"simulated_{p}.csv"), index=False)
    r = {"n_rows": len(df), "class_counts": df.label.value_counts().reindex(CLASSES[p], fill_value=0).to_dict()}
    for name, cols in [("Majority baseline", None)] + list(GROUPS.items()):
        acc, yt, yp = lofo(df, cols)
        r[name] = dict(acc_mean=acc.mean(), acc_sd=acc.std(ddof=1), acc_min=acc.min(), acc_max=acc.max(),
                       macro_f1=f1_score(yt, yp, average="macro", labels=CLASSES[p]), folds=acc.tolist())
        if name == "Fusion":
            cms[p] = confusion_matrix(yt, yp, labels=CLASSES[p])
    best = max(["Spectral", "Gas", "Vision"], key=lambda k: r[k]["acc_mean"])
    diff = np.array(r["Fusion"]["folds"]) - np.array(r[best]["folds"])
    pval = wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
    r["paired"] = dict(best_single=best, mean_gain=diff.mean(), wilcoxon_p=pval,
                       folds_fusion_better=int((diff > 0).sum()), folds_tied=int((diff == 0).sum()))
    results[p] = r
    for k in range(N_REPS):  # stability: is the main run typical?
        d2 = simulate(p, models[p], np.random.default_rng(10_000 + k))
        a = {n: lofo(d2, c)[0].mean() for n, c in GROUPS.items()}
        reps[p].append(a)

for p in CLASSES:
    R = pd.DataFrame(reps[p])
    gain = R.Fusion - R[["Spectral", "Gas", "Vision"]].max(axis=1)
    results[p]["replicates"] = dict(n=N_REPS, **{f"{c}_mean": R[c].mean() for c in R},
                                   **{f"{c}_p2.5": R[c].quantile(.025) for c in R},
                                   **{f"{c}_p97.5": R[c].quantile(.975) for c in R},
                                   gain_mean=gain.mean(), gain_p2_5=gain.quantile(.025), gain_p97_5=gain.quantile(.975),
                                   frac_fusion_wins=(gain > 0).mean())

json.dump(results, open(os.path.join(OUT, "results.json"), "w"), indent=2, default=float)

# ---- figures ----
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
conds = ["Majority baseline", "Spectral", "Gas", "Vision", "Fusion"]
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, p in zip(axes, CLASSES):
    means = [results[p][c]["acc_mean"] * 100 for c in conds]
    ax.bar(conds, means, color=["#bbbbbb", "#4C78A8", "#F58518", "#54A24B", "#B279A2"])
    for i, c in enumerate(conds):
        ax.scatter(np.full(10, i) + np.linspace(-.25, .25, 10), np.array(results[p][c]["folds"]) * 100, s=8, c="k", zorder=3)
        ax.text(i, 4, f"{means[i]:.0f}%", ha="center", color="white", fontweight="bold")
    ax.set_title(p.capitalize()); ax.set_ylim(0, 110); ax.tick_params(axis="x", rotation=20)
axes[0].set_ylabel("Leave-one-fruit-out accuracy (%)")
fig.suptitle("Leave-one-fruit-out accuracy by feature set (dots = individual held-out fruits)")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_ablation.png"), dpi=200)

fig, axes = plt.subplots(1, 2, figsize=(9, 4))
for ax, p in zip(axes, CLASSES):
    cm = cms[p]; ax.imshow(cm, cmap="Blues")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(3), CLASSES[p]); ax.set_yticks(range(3), CLASSES[p])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Reference (colour chart)"); ax.set_title(f"{p.capitalize()} – fusion model")
fig.suptitle("Confusion matrices of the fusion model"); fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_confusion.png"), dpi=200)

feats = [("spec_f7_630_n", "630 nm share"), ("mq135_ratio", "MQ-135 ratio"), ("vis_A_mean", "Camera A value")]
fig, axes = plt.subplots(2, 3, figsize=(11, 6))
for r_, p in enumerate(CLASSES):
    sim = pd.read_csv(os.path.join(OUT, f"simulated_{p}.csv")); real = pilot[pilot.produce == p]
    for c_, (f, nm) in enumerate(feats):
        ax = axes[r_, c_]
        ax.scatter(sim.stage + np.random.default_rng(0).uniform(-.15, .15, len(sim)), sim[f], s=8, alpha=.35, label="ten-day dataset")
        ax.scatter(real.stage, real[f], s=30, c="red", marker="x", label="pilot session")
        ax.set_title(f"{p.capitalize()}: {nm}"); ax.set_xlabel("Ripeness stage")
        for b in (3.5, 6.5): ax.axvline(b, c="grey", lw=.6, ls="--")
axes[0, 0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_features.png"), dpi=200)

print(json.dumps({p: {k: (v if k in ("class_counts", "paired", "replicates", "n_rows") else
                         {kk: round(vv, 3) for kk, vv in v.items() if kk != "folds"})
                      for k, v in r.items()} for p, r in results.items()}, indent=1, default=float))
