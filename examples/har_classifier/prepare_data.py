"""Prepare the UCI HAR Dataset.

Output (under examples/har_classifier/data/, or --out-dir):
  train_x.npy  shape [N_train, 9, 128] float32
  train_y.npy  shape [N_train]         int32  values 0..5
  val_x.npy, val_y.npy   (a random 10% of train, seeded by SPLIT_SEED -- not by subject)
  test_x.npy, test_y.npy

--no-val writes the split for runs that need every official train subject and no
validation monitor (trainers run with NO_VAL=1 HAR_DATA_DIR=<out-dir>): train is the
whole official train partition in file order, test the official test partition
unchanged, and no val_*.npy. Its default out-dir is examples/har_classifier/data_noval/,
so the default split above is never overwritten. It refuses an out-dir that already
holds val_*.npy: a run without NO_VAL would silently evaluate on that stale split.

The raw download always stays under examples/har_classifier/data/raw/.

Channels: body_acc_{x,y,z}, body_gyro_{x,y,z}, total_acc_{x,y,z}.
"""
from __future__ import annotations

import argparse
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from examples._shared.seeds import SPLIT_SEED  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
RAW_DIR = DATA_DIR / "raw"
ZIP_URL = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
ZIP_PATH = RAW_DIR / "har.zip"
EXTRACTED_DIR = RAW_DIR / "UCI HAR Dataset"

CHANNELS = (
    "body_acc_x", "body_acc_y", "body_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
    "total_acc_x", "total_acc_y", "total_acc_z",
)


def _download_if_missing() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if not ZIP_PATH.exists():
        print(f"downloading {ZIP_URL} -> {ZIP_PATH}", flush=True)
        urllib.request.urlretrieve(ZIP_URL, ZIP_PATH)
    if not EXTRACTED_DIR.exists():
        print(f"extracting {ZIP_PATH} -> {RAW_DIR}", flush=True)
        with zipfile.ZipFile(ZIP_PATH) as zf:
            zf.extractall(RAW_DIR)
        # The dataset zip nests another zip inside; modern UCI mirrors may not.
        nested = RAW_DIR / "UCI HAR Dataset.zip"
        if nested.exists():
            with zipfile.ZipFile(nested) as zf:
                zf.extractall(RAW_DIR)


def _load_partition(partition: str) -> tuple[np.ndarray, np.ndarray]:
    base = EXTRACTED_DIR / partition / "Inertial Signals"
    arrays = []
    for ch in CHANNELS:
        p = base / f"{ch}_{partition}.txt"
        arrays.append(np.loadtxt(p, dtype=np.float32))
    x = np.stack(arrays, axis=1)  # [N, 9, 128]
    assert x.shape[1] == 9 and x.shape[2] == 128, x.shape
    y = np.loadtxt(EXTRACTED_DIR / partition / f"y_{partition}.txt", dtype=np.int32) - 1  # 1..6 -> 0..5
    assert y.shape[0] == x.shape[0]
    return x, y


def out_dir_for(no_val: bool, out_dir: Path | None) -> Path:
    if out_dir is not None:
        return out_dir
    return HERE / "data_noval" if no_val else DATA_DIR


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--no-val", action="store_true",
                    help="write the full official train partition and no val split")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="output directory (default: data/, or data_noval/ with --no-val)")
    args = ap.parse_args(argv)
    out_dir = out_dir_for(args.no_val, args.out_dir)

    if args.no_val:
        stale = [p.name for p in (out_dir / "val_x.npy", out_dir / "val_y.npy") if p.exists()]
        if stale:
            sys.exit(f"prepare_data: {out_dir} already holds {', '.join(stale)}; a run without "
                     f"NO_VAL would evaluate on it next to the no-val train split. Remove it or "
                     f"choose another --out-dir.")

    _download_if_missing()
    out_dir.mkdir(parents=True, exist_ok=True)

    train_x, train_y = _load_partition("train")
    test_x, test_y = _load_partition("test")

    if args.no_val:
        np.save(out_dir / "train_x.npy", train_x)
        np.save(out_dir / "train_y.npy", train_y)
        np.save(out_dir / "test_x.npy", test_x)
        np.save(out_dir / "test_y.npy", test_y)
        print(f"train: {train_x.shape}, test: {test_x.shape}", flush=True)
        return

    # Carve 10% of train as validation, deterministic via SPLIT_SEED.
    rng = np.random.default_rng(SPLIT_SEED)
    perm = rng.permutation(train_x.shape[0])
    n_val = train_x.shape[0] // 10
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    val_x, val_y = train_x[val_idx], train_y[val_idx]
    train_x, train_y = train_x[train_idx], train_y[train_idx]

    np.save(out_dir / "train_x.npy", train_x)
    np.save(out_dir / "train_y.npy", train_y)
    np.save(out_dir / "val_x.npy", val_x)
    np.save(out_dir / "val_y.npy", val_y)
    np.save(out_dir / "test_x.npy", test_x)
    np.save(out_dir / "test_y.npy", test_y)
    print(f"train: {train_x.shape}, val: {val_x.shape}, test: {test_x.shape}", flush=True)


if __name__ == "__main__":
    main()
