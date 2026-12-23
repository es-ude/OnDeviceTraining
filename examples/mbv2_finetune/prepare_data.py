"""Precompute the Flowers102 / Oxford-IIIT Pets streams that the C trainer and the twin both read.

One pre-shuffled, augmented uint8 file per seed and epoch, so neither side needs a sampler:
both read the rows in file order and drop the partial last batch themselves.

Layout under MBV2_ROOT/data/<flowers|pets>/:
  train_s<S>_e<EE>.npy    uint8 [N, 3, 128, 128], N = the whole train split
  train_s<S>_e<EE>_y.npy  float32 one-hot [N, classes]
  test.npy, test_y.npy    eval-preprocessed test split, rows in a fixed random order so that
                          any leading subset (the per-epoch monitor) spans the classes
  test_order.npy          int64 [N]: row k holds dataset sample test_order[k]

Normalisation is not baked in: both loaders apply `normalize` (C: npyNormalizeChannels).

Usage (Flowers102 needs scipy to read its .mat files, hence `--with scipy`):
  uv run --with scipy examples/mbv2_finetune/prepare_data.py --dataset flowers \\
      --parts test,train --seeds 0 --epochs 55 --jobs 16 --download
Existing files are skipped, so an interrupted run can simply be restarted.
"""
import argparse
import math
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import datasets, transforms

IMAGE_SIZE = 128
EVAL_RESIZE = int(math.ceil(IMAGE_SIZE / 0.875))  # 147
MEAN = (0.5, 0.5, 0.5)
STD = (0.5, 0.5, 0.5)
DEFAULT_EPOCHS = 55
TEST_ORDER_SEED = 0

NUM_CLASSES = {"flowers": 102, "pets": 37}
SPLIT_SIZES = {"flowers": (2040, 6149), "pets": (3680, 3669)}


def train_transform():
    """Upstream (timm) train augmentation, on PIL, output kept as a PIL image (no ToTensor)."""
    return transforms.Compose([
        transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.08, 1.0),
                                     interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.4, 0.4, 0.4),
    ])


def eval_transform():
    return transforms.Compose([transforms.Resize(EVAL_RESIZE), transforms.CenterCrop(IMAGE_SIZE)])


def normalize(x: np.ndarray, mean=MEAN, std=STD) -> np.ndarray:
    """The loaders' uint8 -> float32 rule, bit-identical to C's npyNormalizeChannels(x, 255, mean, std).

    x is [..., C, H, W] uint8. Divide by 255 (never multiply by 1/255: the last bit differs)."""
    c = x.shape[-3]
    m = np.asarray(mean, dtype=np.float32).reshape(c, 1, 1)
    s = np.asarray(std, dtype=np.float32).reshape(c, 1, 1)
    return ((x.astype(np.float32) / np.float32(255.0)) - m) / s


def file_seed(seed: int, epoch: int) -> int:
    return 1_000_003 * seed + epoch


def _rgb(image) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    with Image.open(image) as img:
        return img.convert("RGB")


def _one_hot(labels, num_classes: int) -> np.ndarray:
    y = np.zeros((len(labels), num_classes), dtype=np.float32)
    y[np.arange(len(labels)), labels] = 1.0
    return y


def _to_chw(img: Image.Image) -> np.ndarray:
    return np.asarray(img, dtype=np.uint8).transpose(2, 0, 1)


def make_stream(images, labels, num_classes: int, seed: int, epoch: int, transform):
    """One epoch file: every source image once, in a shuffled order, each through `transform`.

    images[i] is a PIL image or a path. The torch and `random` RNGs are reseeded here, so the
    result depends only on (seed, epoch) and the source, never on which process runs it."""
    torch.manual_seed(file_seed(seed, epoch))
    random.seed(file_seed(seed, epoch))
    order = torch.randperm(len(images)).tolist()
    x = np.empty((len(images), 3, IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    for row, i in enumerate(order):
        x[row] = _to_chw(transform(_rgb(images[i])))
    return x, _one_hot([labels[i] for i in order], num_classes)


def make_eval(images, labels, num_classes: int):
    """Eval-preprocessed split in source order."""
    t = eval_transform()
    x = np.empty((len(images), 3, IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    for row, image in enumerate(images):
        x[row] = _to_chw(t(_rgb(image)))
    return x, _one_hot(labels, num_classes)


def write_test(out: Path, images, labels, num_classes: int) -> None:
    """test.npy / test_y.npy in the fixed order TEST_ORDER_SEED gives, plus that order.

    The source lists are class-sorted, so dataset order would make the first rows (the monitor
    subset, the forward check's rows) cover only a few classes. The order never depends on the
    run seed, so every run and both trainers see the same row at the same position."""
    order = np.random.default_rng(TEST_ORDER_SEED).permutation(len(images))
    out.mkdir(parents=True, exist_ok=True)
    save_npy(out / "test_order.npy", order.astype(np.int64))
    _write_pair(out / "test.npy", *make_eval([images[i] for i in order], [labels[i] for i in order],
                                             num_classes))


def load_split(dataset: str, split: str, raw: Path, download: bool = False):
    """(image paths, labels) of the real split: Flowers train = train + val, Pets train = trainval."""
    if dataset == "flowers":
        parts = ["train", "val"] if split == "train" else ["test"]
        sets = [datasets.Flowers102(raw, split=p, download=download) for p in parts]
        paths = [f for s in sets for f in s._image_files]
        labels = [y for s in sets for y in s._labels]
    else:
        s = datasets.OxfordIIITPet(raw, split="trainval" if split == "train" else "test",
                                   target_types="category", download=download)
        paths, labels = list(s._images), list(s._labels)
    expected = SPLIT_SIZES[dataset][0 if split == "train" else 1]
    if len(paths) != expected:
        sys.exit(f"{dataset} {split}: {len(paths)} images, expected {expected}")
    return paths, labels


def save_npy(path: Path, array: np.ndarray) -> None:
    """Write via a temp file and rename, so a killed job never leaves a file that looks done."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, array)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _write_pair(x_path: Path, x: np.ndarray, y: np.ndarray) -> None:
    save_npy(x_path.with_name(x_path.stem + "_y.npy"), y)
    save_npy(x_path, x)  # last: its presence marks the pair complete


def _job(dataset: str, raw: Path, out: Path, kind: str, seed: int, epoch: int) -> str:
    torch.set_num_threads(1)
    classes = NUM_CLASSES[dataset]
    if kind == "test":
        paths, labels = load_split(dataset, "test", raw)
        write_test(out, paths, labels, classes)
        return str(out / "test.npy")
    paths, labels = load_split(dataset, "train", raw)
    target = out / f"train_s{seed}_e{epoch:02d}.npy"
    _write_pair(target, *make_stream(paths, labels, classes, seed, epoch, train_transform()))
    return str(target)


def _parse_range(text: str) -> list:
    lo, _, hi = text.partition("-")
    return list(range(int(lo), int(hi or lo) + 1))


def _jobs_for(parts, seeds, epochs, out: Path):
    jobs = []
    if "test" in parts:
        jobs.append(("test", 0, 0, out / "test.npy"))
    if "train" in parts:
        jobs += [("train", s, e, out / f"train_s{s}_e{e:02d}.npy") for s in seeds for e in range(epochs)]
    return [j for j in jobs if not j[3].exists()]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=sorted(NUM_CLASSES))
    p.add_argument("--root", type=Path, default=os.environ.get("MBV2_ROOT"),
                   help="MBV2_ROOT; output goes to <root>/data/<dataset>/")
    p.add_argument("--raw", type=Path, help="torchvision dataset dir (default <root>/raw)")
    p.add_argument("--parts", default="train", help="comma list of test, train")
    p.add_argument("--seeds", default="0", help="seed range, e.g. 0 or 0-2")
    p.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="files e00..e<epochs-1>")
    p.add_argument("--jobs", type=int, default=1, help="parallel processes, one per file")
    p.add_argument("--download", action="store_true")
    args = p.parse_args()

    if args.root is None:
        p.error("--root or MBV2_ROOT is required")
    parts = set(args.parts.split(","))
    if not parts <= {"test", "train"}:
        p.error(f"unknown part in --parts {args.parts}")
    if args.epochs < 1 or args.jobs < 1:
        p.error("--epochs and --jobs must be >= 1")
    raw = args.raw or args.root / "raw"
    out = args.root / "data" / args.dataset
    out.mkdir(parents=True, exist_ok=True)

    # Download once in the parent, and fail on a wrong split size before any job starts.
    load_split(args.dataset, "train", raw, download=args.download)
    load_split(args.dataset, "test", raw, download=args.download)

    jobs = _jobs_for(parts, _parse_range(args.seeds), args.epochs, out)
    print(f"{len(jobs)} files to write into {out}", flush=True)
    ctx = get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.jobs, mp_context=ctx) as pool:
        futures = [pool.submit(_job, args.dataset, raw, out, kind, s, e) for kind, s, e, _ in jobs]
        try:
            for f in futures:
                print(f.result(), flush=True)
        except BaseException:
            pool.shutdown(cancel_futures=True)  # fail now, not after every queued file
            raise


if __name__ == "__main__":
    main()
