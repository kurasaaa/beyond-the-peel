"""Step 1: dataset shape, class counts per produce, and sanity checks.

Reads train/samples.csv (one row per fruit per day). Trains nothing.
"""
from pathlib import Path

import pandas as pd

DATA = Path(__file__).parent / "train" / "samples.csv"

SPEC = [f"spec_f{i}_{nm}_n" for i, nm in
        enumerate((415, 445, 480, 515, 555, 590, 630, 680), start=1)] + ["spec_clear_vs_blank"]
GAS = ["mq3_ratio", "mq135_ratio", "mq138_ratio", "bme_gas_ratio"]
GAS_COV = ["env_post_temp_c", "env_post_rh"]
VIS = ["vis_L_mean", "vis_L_std", "vis_A_mean", "vis_A_std", "vis_B_mean",
       "vis_B_std", "vis_H_mean", "vis_H_std", "vis_S_mean", "vis_S_std",
       "vis_V_mean", "vis_V_std", "vis_dark_frac", "vis_mask_frac"]
QC = ["qc_spec_steady", "qc_spec_not_blank"]

CLASSES = {"tomato": ["unripe", "ripe", "old"],
           "banana": ["green", "ripe", "overripe"]}
N_FOLDS = 10  # leave-one-fruit-out, per produce


def main():
    df = pd.read_csv(DATA)
    vis = VIS + sorted(c for c in df.columns if c.startswith("vis_allpos_"))

    print(f"File: {DATA}")
    print(f"Rows: {len(df)}   Columns: {df.shape[1]}")
    print(f"Days: {df['date'].nunique()}  ({', '.join(sorted(df['date'].unique()))})")
    print(f"Fruits: {df['fruit_id'].nunique()}")
    print()

    for produce, classes in CLASSES.items():
        sub = df[df["produce"] == produce]
        print(f"== {produce} ==")
        print(f"  rows {len(sub)}, fruits {sub['fruit_id'].nunique()}, "
              f"rows per fruit {sub.groupby('fruit_id').size().unique().tolist()}")
        counts = sub["label"].value_counts().reindex(classes, fill_value=0)
        for cls, n in counts.items():
            fruits = sorted(sub.loc[sub["label"] == cls, "fruit_id"])
            print(f"  {cls:9s} {n:3d}  {' '.join(fruits)}")
        unknown = set(sub["label"]) - set(classes)
        if unknown:
            print(f"  !! unexpected labels: {sorted(unknown)}")
        print(f"  stages: {sub['stage'].value_counts().sort_index().to_dict()}")
        print(f"  majority-class baseline accuracy: {counts.max() / len(sub):.3f}")
        print()

    print("== sanity checks ==")
    groups = {"spectral": SPEC, "gas": GAS, "gas covariates": GAS_COV, "vision": vis}
    for name, cols in groups.items():
        missing = [c for c in cols if c not in df.columns]
        nans = int(df[[c for c in cols if c in df.columns]].isna().sum().sum())
        print(f"  {name:15s} {len(cols):2d} cols, missing {missing or 'none'}, NaN cells {nans}")
    dup = df.duplicated(["fruit_id", "date"]).sum()
    print(f"  duplicate fruit/day rows: {dup}")
    print(f"  spec_saturated rows: {int((df['spec_saturated'] != 0).sum())}")
    print(f"  vis_ok_count < n_photos: {int((df['vis_ok_count'] < df['n_photos']).sum())}")
    present_qc = [c for c in QC if c in df.columns]
    if present_qc:
        for c in present_qc:
            print(f"  {c} failing: {int((df[c] == 0).sum())}")
    else:
        print(f"  QC flag columns {QC}: not present in this file")
    print(f"  spec_cv_max range: {df['spec_cv_max'].min():.4f} - {df['spec_cv_max'].max():.4f}")
    print(f"  spec_blank_l1 range: {df['spec_blank_l1'].min():.4f} - {df['spec_blank_l1'].max():.4f}")


if __name__ == "__main__":
    main()
