#!/usr/bin/env python3
"""
build_complete_splits_csv.py

Creates master_splits_1024x384_complete.csv by adding the ~930 BI-RADS 3 images
that were missing from master_splits_1024x384_5positive.csv.

Result: all 20,000 VinDr-Mammo images with correct metadata for evaluate_degradations.py.
Only reads DICOM headers (stop_before_pixels=True) — fast.

The split column is the train/val/test split the models were trained on (see
training_split), not the one inherited from the 5-positive table, which came from
an earlier BI-RADS 5 run. label_45 and label_5 are derived from breast_birads.
"""

import pydicom
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import StratifiedShuffleSplit

from paths import DATA_DIR, OUT_DIR
from tqdm import tqdm

# ── Paths ─────────────────────────────────────────────────────────────────────

VINDR_ROOT = Path(
    r"D:\Mammo\vindr-mammo-a-large-scale-benchmark-dataset-for-computer-aided-"
    r"detection-and-diagnosis-in-full-field-digital-mammography-1.0.0"
)
ANNOTATIONS_CSV = VINDR_ROOT / "breast-level_annotations.csv"
DICOM_ROOT      = VINDR_ROOT / "images"

EXISTING_CSV = DATA_DIR / "master_splits_1024x384_5positive.csv"
OUTPUT_CSV   = OUT_DIR / "master_splits_1024x384_complete.csv"

TARGET_H = 1024
TARGET_W = 384

VAL_FRACTION = 0.2
SEED = 42


# ── Geometry (matches dicom_to_tar_shards.py) ─────────────────────────────────

def compute_geometry(orig_h: int, orig_w: int) -> dict:
    scale     = min(TARGET_H / orig_h, TARGET_W / orig_w)
    resized_h = round(orig_h * scale)
    resized_w = round(orig_w * scale)
    pad_bottom = max(0, TARGET_H - resized_h)
    pad_right  = max(0, TARGET_W - resized_w)
    return dict(resized_height=resized_h, resized_width=resized_w,
                pad_bottom=pad_bottom, pad_right=pad_right)


# ── Split (matches the shards built by dicom_to_tar_shards.py) ────────────────

def training_split(ann: pd.DataFrame) -> pd.Series:
    """Map image_id to the split dicom_to_tar_shards.py drew for the training shards.

    That run used --label-scheme standard --val-fraction 0.2 --seed 42. VinDr's test
    studies stay test; its training studies are divided into train and val by study,
    stratified on each study's BI-RADS 4/5 label, so no study spans two splits.
    """
    positive = ann["breast_birads"].isin(["BI-RADS 4", "BI-RADS 5"]).astype(int)
    vindr_train = ann["split"] == "training"
    study_label = positive[vindr_train].groupby(ann.loc[vindr_train, "study_id"]).max()
    sss = StratifiedShuffleSplit(n_splits=1, test_size=VAL_FRACTION, random_state=SEED)
    _, val_idx = next(sss.split(np.zeros(len(study_label)), study_label.to_numpy()))
    val_studies = set(study_label.index[val_idx])
    split = np.where(~vindr_train, "test",
                     np.where(ann["study_id"].isin(val_studies), "val", "train"))
    return pd.Series(split, index=ann["image_id"].to_numpy())


def finalize(df: pd.DataFrame, ann: pd.DataFrame) -> pd.DataFrame:
    """Set the training split and explicit labels, and drop the stale columns."""
    df = df.copy()
    df["split"] = df["image_id"].map(training_split(ann))
    if df["split"].isna().any():
        raise ValueError("images missing from breast-level_annotations.csv")
    df["label_45"] = (df["breast_birads"] >= 4).astype(int)
    df["label_5"] = (df["breast_birads"] >= 5).astype(int)
    df = df.drop(columns=["label", "npy_path"])
    front = ["image_id", "study_id", "split", "label_45", "label_5"]
    return df[front + [c for c in df.columns if c not in front]]


def save(df: pd.DataFrame) -> None:
    df.to_csv(OUTPUT_CSV, index=False, lineterminator="\n")
    print(f"\nSaved: {OUTPUT_CSV}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    # Load existing CSV
    df_existing = pd.read_csv(EXISTING_CSV)
    existing_ids = set(df_existing["image_id"])
    print(f"Existing CSV : {len(df_existing):,} rows")

    # Load annotations — find all BI-RADS 3 images not yet in CSV
    ann = pd.read_csv(ANNOTATIONS_CSV)
    b3  = ann[ann["breast_birads"] == "BI-RADS 3"].copy()
    b3_missing = b3[~b3["image_id"].isin(existing_ids)].reset_index(drop=True)
    print(f"BI-RADS 3 total: {len(b3)}  |  missing from CSV: {len(b3_missing)}")

    if b3_missing.empty:
        print("Nothing to add — CSV is already complete.")
        save(finalize(df_existing, ann))
        return

    # Build new rows
    new_rows = []
    errors   = []

    for _, row in tqdm(b3_missing.iterrows(), total=len(b3_missing), desc="Reading DICOM headers"):
        image_id  = row["image_id"]
        study_id  = row["study_id"]
        dicom_path = DICOM_ROOT / study_id / f"{image_id}.dicom"

        if not dicom_path.exists():
            errors.append({"image_id": image_id, "error": "DICOM not found"})
            continue

        try:
            ds = pydicom.dcmread(str(dicom_path), stop_before_pixels=True)
            orig_h       = int(ds.Rows)
            orig_w       = int(ds.Columns)
            manufacturer = str(getattr(ds, "Manufacturer", "Unknown")).strip()
        except Exception as exc:
            errors.append({"image_id": image_id, "error": str(exc)})
            continue

        geom = compute_geometry(orig_h, orig_w)

        new_rows.append({
            "image_id":       image_id,
            "study_id":       study_id,
            "split":          "",  # set for every row by finalize()
            "label":          0,
            "manufacturer":   manufacturer,
            "density":        str(row.get("breast_density", "")).strip(),
            "laterality":     str(row.get("laterality",     "")).strip(),
            "npy_path":       "",
            "orig_height":    orig_h,
            "orig_width":     orig_w,
            **geom,
            "breast_birads":  3,
        })

    print(f"\nBuilt {len(new_rows):,} new rows  |  {len(errors)} errors")
    if errors:
        print("Failed images:")
        for e in errors:
            print(f"  {e['image_id']}: {e['error']}")

    # Combine and save
    df_new      = pd.DataFrame(new_rows, columns=df_existing.columns)
    df_combined = finalize(pd.concat([df_existing, df_new], ignore_index=True), ann)

    # Sanity checks
    print(f"\n{'='*50}")
    print(f"Total rows       : {len(df_combined):,}")
    print(f"\nbreast_birads distribution:")
    print(df_combined["breast_birads"].value_counts().sort_index().to_string())
    print(f"\nsplit distribution (images, BI-RADS 4/5 positives):")
    print(df_combined.groupby("split")["label_45"].agg(["size", "sum"]).to_string())
    print(f"{'='*50}")

    save(df_combined)


if __name__ == "__main__":
    main()
