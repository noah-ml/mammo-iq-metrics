#!/usr/bin/env python3
"""
dicom_to_tar_shards.py
======================
DICOM → preprocessed TAR shards in a single pass.

Full preprocessing pipeline per image:
  1. Load DICOM, apply RescaleSlope/Intercept, invert MONOCHROME1.
  2. Percentile-normalise to [0, 1] on raw DICOM pixels (no black
     padding present yet, so this is equivalent to breast-pixel-only
     normalisation).
  3. Flip R-laterality images horizontally — all breasts face left,
     pectoral muscle on the right.
  4. Remove burned-in text annotations by zeroing every connected
     foreground component except the largest (the breast itself).
  5. Crop tightly to the nonzero bounding box, expanded by
     --crop-margin-px on each side.
  6. Resize so the longest side = --target-size (bilinear, with
     anti-aliasing when downscaling).
  7. Zero-pad right and bottom to (target-size × target-size).
     Breast content is always anchored to the top-left corner.

Changing output resolution is a single flag:
  python dicom_to_tar_shards.py --target-size 256
  python dicom_to_tar_shards.py --target-size 512
  python dicom_to_tar_shards.py --target-size 1024

Output layout:
  output-dir/
    train/  train-000000.tar  train-000001.tar  …
    val/    val-000000.tar    …
    test/   test-000000.tar   …
    metadata/
      shard_manifest.csv
      dataset_summary.json
      errors.csv            (only if errors occurred)

Each TAR shard contains pairs:
  <image_id>.npy   — float32 ndarray (target_size × target_size)
  <image_id>.json  — metadata dict (image_id, study_id, label, split, …)

Label scheme (BI-RADS):
  1, 2, 3, 4  →  0  (negative / probably benign)
  5           →  1  (positive / highly suggestive of malignancy)

Usage
-----
    python dicom_to_tar_shards.py \\
        --dicom-dir D:/Mammo/.../images \\
        --existing-splits master_splits.csv \\
        --output-dir D:/vindr_tar_shards_512 \\
        --target-size 512 \\
        --samples-per-shard 500 \\
        --num-workers 8 \\
        --verify

    # Derive splits from raw annotations (no existing CSV):
    python dicom_to_tar_shards.py \\
        --dicom-dir D:/Mammo/.../images \\
        --annotations D:/Mammo/.../breast-level_annotations.csv \\
        --metadata vindr_metadata.csv \\
        --output-dir D:/vindr_tar_shards_512 \\
        --target-size 512

    # Count images without writing anything:
    python dicom_to_tar_shards.py --dry-run
"""
from __future__ import annotations

import argparse
import io
import json
import logging
import multiprocessing as mp
import platform
import sys
import tarfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
from scipy.ndimage import label as ndimage_label
from skimage.transform import resize as sk_resize
from sklearn.model_selection import StratifiedShuffleSplit
from tqdm import tqdm


# ── Constants ─────────────────────────────────────────────────────────────────

VINDR_ROOT = Path(
    r"D:\Mammo\vindr-mammo-a-large-scale-benchmark-dataset-for-computer-aided-detection-and-diagnosis-in-full-field-digital-mammography-1.0.0"
)
HERE = Path(__file__).resolve().parent

# Two supported label schemes selectable via --label-scheme:
#   "strict"  — only BI-RADS 5 is positive (Kheiron/MammoNet style)
#   "standard" — BI-RADS 4+5 are positive (cleaner decision boundary)
LABEL_SCHEMES: dict[str, dict[str, int | None]] = {
    "strict": {
        "BI-RADS 1": 0,
        "BI-RADS 2": 0,
        "BI-RADS 3": 0,
        "BI-RADS 4": 0,
        "BI-RADS 5": 1,
    },
    "standard": {
        "BI-RADS 1": 0,
        "BI-RADS 2": 0,
        "BI-RADS 3": 0,
        "BI-RADS 4": 1,
        "BI-RADS 5": 1,
    },
}


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="DICOM → preprocessed TAR shards (full pipeline, configurable resolution)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # Input
    p.add_argument("--dicom-dir", type=Path, default=VINDR_ROOT / "images",
                   help="Root: <dicom-dir>/<study_id>/<image_id>.dicom")
    p.add_argument("--annotations", type=Path,
                   default=VINDR_ROOT / "breast-level_annotations.csv",
                   help="breast-level_annotations.csv (only used without --existing-splits)")
    p.add_argument("--metadata", type=Path, default=HERE / "vindr_metadata.csv",
                   help="vindr_metadata.csv (image_id → Manufacturer)")
    p.add_argument("--existing-splits", type=Path, default=None,
                   help="CSV with pre-assigned train/val/test splits; reuses exact assignments")
    # Output
    p.add_argument("--output-dir", type=Path, default=HERE / "vindr_tar_shards",
                   help="Root directory for output TAR shards")
    p.add_argument("--output-csv", type=Path, default=None,
                   help="Optional path for a flat manifest CSV (supplements metadata/)")
    # Resolution
    p.add_argument("--target-height", type=int, default=1024,
                   help="Output canvas height in pixels.")
    p.add_argument("--target-width",  type=int, default=384,
                   help="Output canvas width in pixels.")
    p.add_argument("--target-size", type=int, default=None,
                   help="Legacy square canvas: sets both --target-height and --target-width.")
    # Breast crop
    p.add_argument("--crop-margin-px", type=int, default=10,
                   help="Extra pixels kept around the nonzero breast bounding box.")
    # Sharding
    p.add_argument("--samples-per-shard", type=int, default=500,
                   help="Maximum images per TAR shard.")
    p.add_argument("--compression", choices=["none", "gz"], default="none",
                   help="TAR compression. 'none' gives faster random reads on HPC.")
    # Execution
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-fraction", type=float, default=0.10,
                   help="Validation fraction; only used when --existing-splits is absent.")
    p.add_argument("--label-scheme", choices=["strict", "standard"], default="standard",
                   help="strict: only BI-RADS 5 = positive. "
                        "standard: BI-RADS 4+5 = positive (recommended).")
    p.add_argument("--verify", action="store_true",
                   help="After writing, verify shapes and JSON presence in every shard.")
    p.add_argument("--dry-run", action="store_true",
                   help="Count images and splits without writing any files.")
    return p.parse_args()


# ── Logging ───────────────────────────────────────────────────────────────────

def setup_logging() -> logging.Logger:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    return logging.getLogger("dicom_to_tar")


# ── Split table ───────────────────────────────────────────────────────────────

def load_split_table(args: argparse.Namespace) -> pd.DataFrame:
    if args.existing_splits is not None:
        df = pd.read_csv(args.existing_splits)
        if "breast_density" in df.columns and "density" not in df.columns:
            df = df.rename(columns={"breast_density": "density"})
        print(f"  Loaded {len(df)} rows from {args.existing_splits.name}")
        return df

    print("  No --existing-splits; computing splits from annotations.")
    df = _load_annotations(args.annotations, args.label_scheme)
    df = _merge_manufacturer(df, args.metadata)
    df = _make_train_val_split(df, args.val_fraction, args.seed)
    if "breast_density" in df.columns:
        df = df.rename(columns={"breast_density": "density"})
    return df


def _load_annotations(csv_path: Path, label_scheme: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    n_before = len(df)
    df["label"] = df["breast_birads"].map(LABEL_SCHEMES[label_scheme])
    df = df[df["label"].notna()].copy()
    df["label"] = df["label"].astype(int)
    print(f"  Annotations: {n_before} -> {len(df)} rows")
    return df


def _merge_manufacturer(df: pd.DataFrame, metadata_csv: Path) -> pd.DataFrame:
    meta = (
        pd.read_csv(metadata_csv)[["image_id", "Manufacturer"]]
        .rename(columns={"Manufacturer": "manufacturer"})
    )
    df = df.merge(meta, on="image_id", how="left")
    df["manufacturer"] = df["manufacturer"].fillna("Unknown")
    return df


def _try_stratified_split(study_info, stratum_col, val_fraction, seed):
    sss = StratifiedShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
    idx_all = np.arange(len(study_info))
    train_idx, val_idx = next(sss.split(idx_all, study_info[stratum_col].values))
    return (
        study_info.iloc[train_idx]["study_id"].tolist(),
        study_info.iloc[val_idx]["study_id"].tolist(),
    )


def _make_train_val_split(df: pd.DataFrame, val_fraction: float, seed: int) -> pd.DataFrame:
    train_mask = df["split"] == "training"
    study_info = (
        df[train_mask]
        .groupby("study_id")
        .agg(label=("label", "max"), manufacturer=("manufacturer", "first"))
        .reset_index()
    )
    study_info["stratum_joint"] = (
        study_info["label"].astype(str) + "_" + study_info["manufacturer"]
    )
    study_info["stratum_label"] = study_info["label"].astype(str)

    val_study_ids: set[str] = set()
    for col, desc in [
        ("stratum_joint", "label×manufacturer"),
        ("stratum_label", "label only"),
    ]:
        if study_info[col].value_counts().min() < 2:
            print(f"  Skipping {desc} stratification (singleton stratum)")
            continue
        try:
            _, val_ids = _try_stratified_split(study_info, col, val_fraction, seed)
            val_study_ids = set(val_ids)
            print(f"  Split strategy: {desc}")
            break
        except ValueError as e:
            print(f"  {desc} failed ({e}); trying fallback")

    if not val_study_ids:
        rng = np.random.default_rng(seed)
        n_val = max(1, int(len(study_info) * val_fraction))
        val_study_ids = set(
            rng.choice(study_info["study_id"].tolist(), n_val, replace=False)
        )
        print("  Split strategy: random fallback")

    df = df.copy()
    df.loc[train_mask & df["study_id"].isin(val_study_ids),  "split"] = "val"
    df.loc[train_mask & ~df["study_id"].isin(val_study_ids), "split"] = "train"
    # VinDr uses "testing" in the annotations CSV; normalise to "test"
    df.loc[df["split"] == "testing", "split"] = "test"
    return df


# ── Image processing ──────────────────────────────────────────────────────────

def _remove_text_annotations(arr: np.ndarray) -> np.ndarray:
    """Zero all connected foreground components except the largest (the breast)."""
    mask = arr > 0
    labeled, n_comp = ndimage_label(mask)
    if n_comp <= 1:
        return arr
    sizes = np.bincount(labeled.ravel())
    sizes[0] = 0  # exclude background label
    largest = int(sizes.argmax())
    clean = arr.copy()
    clean[labeled != largest] = 0.0
    return clean


def _process_one(task: dict) -> dict:
    """
    Pool worker: DICOM → float32 canvas ready for training.

    Pipeline:
      1. Load DICOM, apply slope/intercept, invert MONOCHROME1.
      2. Percentile-normalise [0, 1] on raw pixels (no black padding yet).
      3. Flip R-laterality images horizontally.
      4. Remove text annotations (largest connected component).
      5. Crop to nonzero bounding box + crop_margin_px.
      6. Resize longest side to target_size (bilinear, anti-aliased when downscaling).
      7. Zero-pad right and bottom to (target_size × target_size).
    """
    image_id   = task["image_id"]
    dicom_path = Path(task["dicom_path_str"])
    target_h   = task["target_h"]
    target_w   = task["target_w"]
    laterality = task["laterality"]
    margin     = task["crop_margin_px"]

    try:
        # 1. Load and rescale to physical values
        ds    = pydicom.dcmread(str(dicom_path))
        image = ds.pixel_array.astype(np.float32)
        slope = float(getattr(ds, "RescaleSlope",     1.0))
        inter = float(getattr(ds, "RescaleIntercept", 0.0))
        image = image * slope + inter

        if getattr(ds, "PhotometricInterpretation", "").strip().upper() == "MONOCHROME1":
            image = np.max(image) - image

        # 2. Percentile normalise before any spatial transforms (no padding yet,
        #    so this window is computed purely on breast tissue pixels).
        p_low  = float(np.percentile(image, 0.5))
        p_high = float(np.percentile(image, 99.5))
        if p_high > p_low:
            image = np.clip(image, p_low, p_high)
            image = (image - p_low) / (p_high - p_low)
        else:
            image = np.zeros_like(image)

        # 3. Standardise orientation: flip R so breast is always on the left
        if laterality == "R":
            image = np.ascontiguousarray(np.flip(image, axis=1))

        # 4. Remove burned-in text / annotations
        image = _remove_text_annotations(image)

        # 5. Tight breast crop with margin
        rows = np.any(image > 0, axis=1)
        cols = np.any(image > 0, axis=0)
        if not rows.any():
            raise ValueError("all-zero image after text-annotation removal")
        H, W = image.shape
        ymin = max(0, int(np.where(rows)[0][0])  - margin)
        ymax = min(H, int(np.where(rows)[0][-1]) + 1 + margin)
        xmin = max(0, int(np.where(cols)[0][0])  - margin)
        xmax = min(W, int(np.where(cols)[0][-1]) + 1 + margin)
        image = image[ymin:ymax, xmin:xmax]

        # 6. Scale to fit within (target_h × target_w), preserving aspect ratio
        h, w = image.shape
        scale = min(target_h / h, target_w / w)
        if scale != 1.0:
            new_h = int(round(h * scale))
            new_w = int(round(w * scale))
            image = sk_resize(
                image, (new_h, new_w),
                order=1,
                preserve_range=True,
                anti_aliasing=(scale < 1.0),
            ).astype(np.float32)
            h, w = new_h, new_w

        # 7. Pad right and bottom to (target_h × target_w) — breast anchored to top-left
        canvas = np.zeros((target_h, target_w), dtype=np.float32)
        canvas[:h, :w] = image

        buf = io.BytesIO()
        np.save(buf, canvas)

        meta = {
            "image_id":     image_id,
            "study_id":     task["study_id"],
            "split":        task["split"],
            "label":        task["label"],
            "manufacturer": task.get("manufacturer", ""),
            "density":      task.get("density", ""),
            "laterality":   laterality,
        }

        return {
            "success":   True,
            "image_id":  image_id,
            "npy_bytes": buf.getvalue(),
            "meta":      meta,
        }

    except Exception as exc:
        return {"success": False, "image_id": image_id, "error": str(exc)}


# ── Shard writing ─────────────────────────────────────────────────────────────

def _tar_mode(compression: str) -> str:
    return "w:gz" if compression == "gz" else "w:"


def _tar_ext(compression: str) -> str:
    return ".tar.gz" if compression == "gz" else ".tar"


def write_split_shards(
    split_df: pd.DataFrame,
    split: str,
    args: argparse.Namespace,
    pool: mp.pool.Pool,
    logger: logging.Logger,
) -> tuple[list[dict], list[dict]]:
    split_dir = args.output_dir / split
    if not args.dry_run:
        split_dir.mkdir(parents=True, exist_ok=True)

    ext  = _tar_ext(args.compression)
    mode = _tar_mode(args.compression)

    tasks = [
        {
            "image_id":       str(row["image_id"]),
            "study_id":       str(row["study_id"]),
            "split":          split,
            "label":          int(row["label"]),
            "manufacturer":   str(row.get("manufacturer", "")),
            "density":        str(row.get("density", "")),
            "laterality":     str(row.get("laterality", "L")).strip().upper(),
            "dicom_path_str": str(
                args.dicom_dir / str(row["study_id"]) / f"{row['image_id']}.dicom"
            ),
            "target_h":       args.target_height,
            "target_w":       args.target_width,
            "crop_margin_px": args.crop_margin_px,
        }
        for _, row in split_df.iterrows()
    ]

    manifest_rows: list[dict] = []
    error_rows:    list[dict] = []
    shard_idx   = 0
    shard_count = 0
    tar         = None
    shard_name  = ""

    def open_shard():
        name = f"{split}-{shard_idx:06d}{ext}"
        logger.info(f"  Opening shard {name}")
        if args.dry_run:
            return None, name
        return tarfile.open(split_dir / name, mode), name

    def close_shard(t, count):
        if t is not None:
            t.close()
        logger.info(f"    → closed ({count} samples)")

    tar, shard_name = open_shard()

    with tqdm(total=len(tasks), desc=split, unit="img") as pbar:
        for result in pool.imap(_process_one, tasks):
            if not result["success"]:
                error_rows.append({"image_id": result["image_id"], "error": result["error"]})
                tqdm.write(f"  ERROR {result['image_id']}: {result['error']}")
                pbar.update()
                continue

            image_id  = result["image_id"]
            npy_bytes = result["npy_bytes"]
            meta      = result["meta"]

            if not args.dry_run and tar is not None:
                npy_info      = tarfile.TarInfo(name=f"{image_id}.npy")
                npy_info.size = len(npy_bytes)
                tar.addfile(npy_info, io.BytesIO(npy_bytes))

                meta_bytes     = json.dumps(meta, default=str).encode("utf-8")
                meta_info      = tarfile.TarInfo(name=f"{image_id}.json")
                meta_info.size = len(meta_bytes)
                tar.addfile(meta_info, io.BytesIO(meta_bytes))

            manifest_rows.append({
                "split":        split,
                "shard":        shard_name,
                "shard_index":  shard_idx,
                "image_id":     image_id,
                "study_id":     meta["study_id"],
                "label":        meta["label"],
                "manufacturer": meta["manufacturer"],
                "density":      meta["density"],
                "laterality":   meta["laterality"],
            })
            shard_count += 1
            pbar.update()

            if shard_count >= args.samples_per_shard:
                close_shard(tar, shard_count)
                shard_idx  += 1
                shard_count = 0
                tar, shard_name = open_shard()

    close_shard(tar, shard_count)
    return manifest_rows, error_rows


# ── Verification ──────────────────────────────────────────────────────────────

def verify_split(
    output_dir: Path,
    split: str,
    target_h: int,
    target_w: int,
    compression: str,
    logger: logging.Logger,
) -> tuple[int, bool]:
    ext    = _tar_ext(compression)
    shards = sorted((output_dir / split).glob(f"{split}-*{ext}"))
    total, ok = 0, True

    for shard_path in tqdm(shards, desc=f"Verifying {split}"):
        try:
            with tarfile.open(shard_path, "r:*") as tar:
                members = {m.name: m for m in tar.getmembers()}
                for name in members:
                    if not name.endswith(".npy"):
                        continue
                    arr = np.load(io.BytesIO(tar.extractfile(members[name]).read()))
                    total += 1
                    if arr.shape != (target_h, target_w):
                        logger.error(
                            f"Bad shape {arr.shape} (expected {target_h}×{target_w})"
                            f" in {shard_path.name}::{name}"
                        )
                        ok = False
                    if arr.dtype != np.float32:
                        logger.warning(f"dtype={arr.dtype} in {shard_path.name}::{name}")
                    stem = name[:-4]
                    if (stem + ".json") not in members:
                        logger.error(f"Missing .json for {stem} in {shard_path.name}")
                        ok = False
        except Exception as exc:
            logger.error(f"Cannot open {shard_path.name}: {exc}")
            ok = False

    logger.info(
        f"  {split}: {total} samples, {len(shards)} shards "
        f"— {'OK' if ok else 'ERRORS'}"
    )
    return total, ok


# ── Metadata ──────────────────────────────────────────────────────────────────

def save_manifest(manifest_rows: list[dict], metadata_dir: Path) -> None:
    pd.DataFrame(manifest_rows).to_csv(metadata_dir / "shard_manifest.csv", index=False)


def save_summary(
    args: argparse.Namespace,
    manifest_rows: list[dict],
    metadata_dir: Path,
) -> None:
    split_counts = (
        pd.DataFrame(manifest_rows).groupby("split").size().to_dict()
        if manifest_rows else {}
    )
    payload = {
        "timestamp":         datetime.utcnow().isoformat() + "Z",
        "dicom_dir":         str(args.dicom_dir),
        "output_dir":        str(args.output_dir),
        "existing_splits":   str(args.existing_splits),
        "target_height":     args.target_height,
        "target_width":      args.target_width,
        "crop_margin_px":    args.crop_margin_px,
        "samples_per_shard": args.samples_per_shard,
        "label_scheme":      args.label_scheme,
        "compression":       args.compression,
        "num_workers":       args.num_workers,
        "seed":              args.seed,
        "total_samples":     len(manifest_rows),
        "samples_per_split": split_counts,
        "python_version":    sys.version,
        "hostname":          platform.node(),
    }
    (metadata_dir / "dataset_summary.json").write_text(json.dumps(payload, indent=2))


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()
    if args.target_size is not None:
        print(f"Warning: --target-size is deprecated; use --target-height / --target-width. "
              f"Setting both to {args.target_size}.")
        args.target_height = args.target_size
        args.target_width  = args.target_size
    logger = setup_logging()

    metadata_dir = args.output_dir / "metadata"
    if not args.dry_run:
        metadata_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading split table …")
    df = load_split_table(args)

    splits = sorted(df["split"].unique())
    logger.info(f"Splits: { {s: int((df['split'] == s).sum()) for s in splits} }")
    logger.info(f"Target size: {args.target_height}×{args.target_width}")
    logger.info(f"Label scheme: {args.label_scheme}  {LABEL_SCHEMES[args.label_scheme]}")

    if args.dry_run:
        logger.info("[DRY RUN] No files will be written.")

    all_manifest: list[dict] = []
    all_errors:   list[dict] = []

    ctx = mp.get_context("spawn")
    with ctx.Pool(args.num_workers) as pool:
        for split in splits:
            split_df = df[df["split"] == split].reset_index(drop=True)
            logger.info(f"Processing '{split}': {len(split_df)} images")
            manifest_rows, error_rows = write_split_shards(
                split_df, split, args, pool, logger
            )
            all_manifest.extend(manifest_rows)
            all_errors.extend(error_rows)

    if not args.dry_run:
        save_manifest(all_manifest, metadata_dir)
        save_summary(args, all_manifest, metadata_dir)
        logger.info(f"Manifest : {metadata_dir / 'shard_manifest.csv'}")
        logger.info(f"Summary  : {metadata_dir / 'dataset_summary.json'}")

        if all_errors:
            err_path = metadata_dir / "errors.csv"
            pd.DataFrame(all_errors).to_csv(err_path, index=False)
            logger.warning(f"Errors ({len(all_errors)}) → {err_path}")

        if args.output_csv is not None:
            pd.DataFrame(all_manifest).to_csv(args.output_csv, index=False)
            logger.info(f"CSV      : {args.output_csv}")

    if args.verify and not args.dry_run:
        logger.info("Verifying shards …")
        total_verified, all_ok = 0, True
        for split in splits:
            count, ok = verify_split(
                args.output_dir, split, args.target_height, args.target_width, args.compression, logger
            )
            total_verified += count
            all_ok = all_ok and ok

        expected = len(all_manifest)
        if total_verified == expected and all_ok:
            logger.info(f"Verification PASSED: {total_verified}/{expected} samples.")
        else:
            logger.error(f"Verification FAILED: {total_verified}/{expected} verified.")
            sys.exit(1)

    logger.info(
        f"\nTotal: {len(df)}"
        f"  |  Written: {len(all_manifest)}"
        f"  |  Failed: {len(all_errors)}"
    )
    logger.info("Done.")


if __name__ == "__main__":
    main()


# ── PyTorch Dataset ───────────────────────────────────────────────────────────
# Usage:
#   from dicom_to_tar_shards import TarShardDataset
#   ds = TarShardDataset("D:/vindr_tar_shards_512/train")
#   loader = DataLoader(ds, batch_size=32, num_workers=4, pin_memory=True)

try:
    import torch
    from torch.utils.data import Dataset

    class TarShardDataset(Dataset):
        """Read TAR shards produced by dicom_to_tar_shards.py."""

        def __init__(self, shard_dir: str | Path, transform=None, compression: str = "none"):
            self.shard_dir = Path(shard_dir)
            self.transform = transform
            ext = ".tar.gz" if compression == "gz" else ".tar"
            self.shards = sorted(self.shard_dir.glob(f"*{ext}"))
            if not self.shards:
                raise FileNotFoundError(f"No TAR shards found in {self.shard_dir}")
            self._index = self._build_index()

        def _build_index(self) -> list[tuple[int, str]]:
            index = []
            for shard_idx, shard_path in enumerate(
                tqdm(self.shards, desc="Indexing shards", leave=False)
            ):
                with tarfile.open(shard_path, "r:*") as tar:
                    for name in tar.getnames():
                        if name.endswith(".npy"):
                            index.append((shard_idx, name[:-4]))
            return index

        def __len__(self) -> int:
            return len(self._index)

        def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, dict]:
            shard_idx, sample_id = self._index[idx]
            with tarfile.open(self.shards[shard_idx], "r:*") as tar:
                arr = np.load(io.BytesIO(tar.extractfile(f"{sample_id}.npy").read()))
                try:
                    meta = json.load(tar.extractfile(f"{sample_id}.json"))
                except KeyError:
                    meta = {}
            img = torch.from_numpy(arr).unsqueeze(0).float()  # (1, H, W)
            if self.transform is not None:
                img = self.transform(img)
            return img, int(meta.get("label", -1)), meta

except ImportError:
    pass
