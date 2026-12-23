"""PyTorch twin of train_c_mbv2: fine-tunes the BN-folded MobileNetV2 in FLOAT32 on the same
per-epoch streams, with the same weights, schedule and log schema.

It reads the files the C program reads: MBV2_ROOT/data/<dataset>/train_s<S>_e<EE>.npy (+ _y),
test.npy (+ _y) from prepare_data.py, and arch.txt, backbone/pNN, head_seed<S>/pNN from
export_weights.py. Rows are used in file order; the partial last batch of every epoch is dropped.

Knobs (the C program's names): MBV2_ROOT, MBV2_DATA flowers|pets (both required), MBV2_LR
(required, > 0: no silent default for a real run), MBV2_SCHEME full|last2, MBV2_SEED,
MBV2_EPOCHS (55 = 5 warm-up + 50 cosine epochs, as upstream), MBV2_WARMUP_EPOCHS (5),
MBV2_BATCH (64), MBV2_MICROBATCH (rows per forward/backward, must divide the batch; default the
batch), MBV2_DROPOUT (0), MBV2_WEIGHTS (default MBV2_ROOT/weights/<classes>), MBV2_ARCH
(default <weights>/arch.txt), MBV2_OUT, MBV2_ARM (float32 only), MBV2_STEP_TRACE=1 or
--step-trace (MBV2_OUT/step_losses.npy, float32, one batch-mean loss per update). --device cuda
runs on the GPU. Output: MBV2_OUT/pytorch.json in the log schema of examples/_shared/log_schema.py.

Every loss it writes is limited as C's (see logged_losses). The gradients and the divergence check use
the unlimited cross-entropy. As in C, an epoch whose monitor loss is not finite also ends the run as diverged.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from examples._shared.log_schema import RunLog, dump_log  # noqa: E402
from examples.mbv2_finetune.mbv2_twin import SCHEMES, MbV2, load_params, read_arch  # noqa: E402
from examples.mbv2_finetune.prepare_data import normalize  # noqa: E402

DATASETS = ("flowers", "pets")
DEFAULT_EPOCHS = 55
DEFAULT_WARMUP_EPOCHS = 5
DEFAULT_BATCH = 64
MOMENTUM = 0.9  # upstream transfer.yaml: torch SGD, no dampening, no Nesterov (C: s = mu*s + g)
WEIGHT_DECAY = 0.0
EVAL_EVERY = 10  # full test split at epochs 10, 20, ... and the last one (upstream)
MONITOR_ROWS = 256  # the per-epoch val_* monitor: the first rows of the eval split
EVAL_CHUNK = 256
MIN_LOGGED_P = float(np.float32(1e-7))  # crossEntropyForwardFloat's lower limit of a probability


def upstream_lr(t: int, warmup: int, length: int, base: float) -> float:
    """tiny-training's CosineLRwithWarmup at update t: linear from 0 over `warmup` updates, then a
    cosine over `length` updates (warm-up not subtracted). Formed in float64 from float32(base)
    and rounded once to float32, the value C's scheduler holds."""
    b = float(np.float32(base))
    if t < warmup:
        lr = b * t / warmup
    else:
        lr = 0.5 * b * (1.0 + math.cos(math.pi * (t - warmup) / length))
    return float(np.float32(lr))


@dataclass(frozen=True)
class Config:
    """One run, checked on construction (ValueError), so read_config and a caller that builds a
    Config itself share one entry. data_dir holds the train streams and <eval_split>.npy."""
    data_dir: Path
    eval_split: str
    weights_dir: Path | None  # None = <root>/weights/<classes>
    arch_path: Path | None  # None = <weights>/arch.txt
    root: Path
    dataset: str
    scheme: str
    seed: int
    lr: float
    epochs: int
    warmup_epochs: int
    batch: int
    micro_batch: int
    dropout: float
    out_dir: Path
    step_trace: bool
    device: str
    # Rows of the eval split scored every epoch as val_*: its first MONITOR_ROWS (C's monitor on
    # the shuffled test split), or None for the whole split.
    monitor_rows: int | None = MONITOR_ROWS

    def __post_init__(self) -> None:
        if not (math.isfinite(self.lr) and self.lr > 0.0):
            raise ValueError(f"lr={self.lr} must be > 0 (the base LR of the schedule)")
        if self.warmup_epochs >= self.epochs:
            raise ValueError(f"warmup_epochs={self.warmup_epochs} must be below epochs={self.epochs}: "
                             "the cosine runs over the epochs after the warm-up")
        if self.micro_batch < 1 or self.batch % self.micro_batch != 0:
            raise ValueError(f"micro_batch={self.micro_batch} must divide batch={self.batch}")


def _env(name: str) -> str:
    return os.environ.get(name, "")


def _env_int(name: str, default: int, lo: int, hi: int) -> int:
    v = _env(name)
    if v == "":
        return default
    if not v.isdigit() or not lo <= int(v) <= hi:
        raise SystemExit(f"ERROR: {name}={v}: expected a whole number in [{lo}, {hi}]")
    return int(v)


def _env_float(name: str, lo: float, hi: float) -> float | None:
    """None when unset; a set value must be a finite number in [lo, hi)."""
    v = _env(name)
    if v == "":
        return None
    try:
        x = float(v)
    except ValueError:
        x = math.nan
    if not (math.isfinite(x) and lo <= x < hi):
        raise SystemExit(f"ERROR: {name}={v}: expected a number in [{lo}, {hi})")
    return x


def _env_choice(name: str, choices: tuple[str, ...]) -> str:
    v = _env(name) or choices[0]
    if v not in choices:
        raise SystemExit(f"ERROR: {name}={v}: expected one of {', '.join(choices)}")
    return v


def read_config(step_trace_flag: bool, device: str) -> Config:
    root = _env("MBV2_ROOT")
    if root == "":
        raise SystemExit("ERROR: MBV2_ROOT is required (holds data/<dataset>/ and weights/)")
    if _env("MBV2_DATA") == "":
        raise SystemExit("ERROR: MBV2_DATA is required (flowers or pets)")
    dataset = _env_choice("MBV2_DATA", DATASETS)
    if _env_choice("MBV2_ARM", ("float32", "sym8", "asym8a", "bfp")) != "float32":
        raise SystemExit(f"ERROR: MBV2_ARM={_env('MBV2_ARM')}: the twin trains float32 only")
    lr = _env_float("MBV2_LR", 0.0, 10.0)
    if lr is None:
        raise SystemExit("ERROR: MBV2_LR is required (the base LR of the schedule)")
    batch = _env_int("MBV2_BATCH", DEFAULT_BATCH, 1, 4096)
    trace = _env_int("MBV2_STEP_TRACE", 0, 0, 1) == 1 or step_trace_flag
    return Config(
        data_dir=Path(root) / "data" / dataset,
        eval_split="test",
        weights_dir=Path(_env("MBV2_WEIGHTS")) if _env("MBV2_WEIGHTS") else None,
        arch_path=Path(_env("MBV2_ARCH")) if _env("MBV2_ARCH") else None,
        root=Path(root),
        dataset=dataset,
        scheme=_env_choice("MBV2_SCHEME", SCHEMES),
        seed=_env_int("MBV2_SEED", 0, 0, 1_000_000),
        lr=lr,
        epochs=_env_int("MBV2_EPOCHS", DEFAULT_EPOCHS, 1, 100_000),
        warmup_epochs=_env_int("MBV2_WARMUP_EPOCHS", DEFAULT_WARMUP_EPOCHS, 0, 100_000),
        batch=batch,
        micro_batch=_env_int("MBV2_MICROBATCH", batch, 1, 4096),
        dropout=_env_float("MBV2_DROPOUT", 0.0, 1.0) or 0.0,
        out_dir=Path(_env("MBV2_OUT") or "examples/mbv2_finetune/logs"),
        step_trace=trace,
        device=device,
    )


def load_split(x_path: Path) -> tuple[np.ndarray, np.ndarray, int]:
    """uint8 [N, 3, H, H] images, their int64 class indices and the class count, from <stem>.npy
    and the one-hot <stem>_y.npy."""
    x = np.load(x_path, allow_pickle=False)
    y = np.load(x_path.with_name(x_path.stem + "_y.npy"), allow_pickle=False)
    if (x.dtype != np.uint8 or x.ndim != 4 or x.shape[1] != 3 or x.shape[2] != x.shape[3]
            or y.dtype != np.float32 or y.ndim != 2 or len(y) != len(x)):
        raise SystemExit(f"ERROR: {x_path}: expected uint8 [N, 3, H, H] and float32 one-hot [N, classes], "
                         f"got {x.dtype} {x.shape} and {y.dtype} {y.shape}")
    return x, y.argmax(axis=1).astype(np.int64), y.shape[1]


def logged_losses(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Cross-entropy per sample as C logs it: -log(max(p, 1e-7)) with p from the softmax, so at most
    16.1. For logs only: above the limit it has no gradient. NaN stays NaN."""
    p = torch.softmax(logits.detach(), dim=1).gather(1, y[:, None]).squeeze(1)
    return -torch.log(p.clamp(min=MIN_LOGGED_P))


def evaluate(model: MbV2, x: np.ndarray, y: np.ndarray, device: str) -> tuple[float, float]:
    """Mean logged loss and top-1 over every row (no row dropped), eval mode."""
    model.eval()
    total, correct = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(x), EVAL_CHUNK):
            logits = model(torch.from_numpy(normalize(x[i:i + EVAL_CHUNK])).to(device))
            yb = torch.from_numpy(y[i:i + EVAL_CHUNK]).to(device)
            total += logged_losses(logits, yb).sum().item()
            correct += (logits.argmax(dim=1) == yb).sum().item()
    return total / len(x), correct / len(x)


def train_step(model: MbV2, optimizer: torch.optim.Optimizer, xb: torch.Tensor, yb: torch.Tensor,
               micro_batch: int) -> tuple[float, float]:
    """One optimizer update over a batch, forward/backward in chunks of micro_batch rows. Returns the
    batch-mean loss (the mean of the chunk means, as C's step trace) twice: as logged, and the raw
    one that was trained on, which tells a divergence."""
    optimizer.zero_grad()
    chunks = xb.shape[0] // micro_batch
    logged, raw = 0.0, 0.0
    for first in range(0, xb.shape[0], micro_batch):
        logits, y = model(xb[first:first + micro_batch]), yb[first:first + micro_batch]
        loss = F.cross_entropy(logits, y)
        (loss / chunks).backward()
        logged += logged_losses(logits, y).mean().item()
        raw += loss.item()
    optimizer.step()
    return logged / chunks, raw / chunks


def run(cfg: Config) -> RunLog:
    """Train, write <out>/pytorch.json (and step_losses.npy when tracing), return the log. The
    caller guarantees a valid cfg (read_config checks the environment's)."""
    # One thread per run, so several twins can run side by side, like the C binaries.
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.manual_seed(cfg.seed)
    eval_x, eval_y, classes = load_split(cfg.data_dir / f"{cfg.eval_split}.npy")
    weights = cfg.weights_dir or cfg.root / "weights" / str(classes)
    arch = read_arch(cfg.arch_path or weights / "arch.txt")
    model = MbV2(arch, classes, cfg.scheme, cfg.dropout)
    load_params(model, weights / "backbone", weights / f"head_seed{cfg.seed}")
    model.to(cfg.device)
    params = [p for p in model.parameters() if p.requires_grad]

    def epoch_file(epoch: int) -> tuple[np.ndarray, np.ndarray]:
        x, y, c = load_split(cfg.data_dir / f"train_s{cfg.seed}_e{epoch:02d}.npy")
        if c != classes or x.shape[1:] != eval_x.shape[1:]:
            raise SystemExit(f"ERROR: epoch {epoch} file: {x.shape[1:]} x {c} classes, but the "
                             f"{cfg.eval_split} split is {eval_x.shape[1:]} x {classes}")
        return x, y

    train_x, train_y = epoch_file(0)
    # Every file of a seed holds the whole split, so epoch 0's row count fixes the schedule.
    rows_per_epoch = len(train_x)
    per_epoch = rows_per_epoch // cfg.batch
    if per_epoch == 0:
        raise SystemExit(f"ERROR: the train split holds {len(train_x)} rows, fewer than one batch")
    warmup = cfg.warmup_epochs * per_epoch
    length = (cfg.epochs - cfg.warmup_epochs) * per_epoch
    # SGD at lr 1 with a lambda that returns the LR itself: the update then uses exactly
    # upstream_lr's float32 value, not base * (upstream_lr / base) re-rounded.
    optimizer = torch.optim.SGD(params, lr=1.0, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda t: upstream_lr(t, warmup, length, cfg.lr))
    num_params = sum(p.numel() for p in params)
    monitor_rows = len(eval_x) if cfg.monitor_rows is None else min(cfg.monitor_rows, len(eval_x))
    monitor = slice(0, monitor_rows)
    print(f"data {cfg.dataset}: train {len(train_x)} ({per_epoch} updates/epoch), "
          f"{cfg.eval_split} {len(eval_x)}, {classes} classes; trainable parameters {num_params}; "
          f"epochs={cfg.epochs} warmup={cfg.warmup_epochs} lr={cfg.lr} batch={cfg.batch} "
          f"micro_batch={cfg.micro_batch} scheme={cfg.scheme} seed={cfg.seed} device={cfg.device}",
          flush=True)

    records: list[dict] = []
    step_losses: list[float] = []
    diverged = False
    run_t0 = time.time()
    for epoch in range(cfg.epochs):
        t0 = time.time()
        if epoch > 0:
            train_x, train_y = epoch_file(epoch)
            if len(train_x) != rows_per_epoch:
                raise SystemExit(
                    f"ERROR: {cfg.data_dir}/train_s{cfg.seed}_e{epoch:02d}.npy holds "
                    f"{len(train_x)} rows, epoch 0's file {rows_per_epoch}: "
                    "the LR schedule needs the same count")
        lr = optimizer.param_groups[0]["lr"]
        model.train()
        losses = []
        for i in range(len(train_x) // cfg.batch):
            rows = slice(i * cfg.batch, (i + 1) * cfg.batch)
            xb = torch.from_numpy(normalize(train_x[rows])).to(cfg.device)
            yb = torch.from_numpy(train_y[rows]).to(cfg.device)
            logged, raw = train_step(model, optimizer, xb, yb, cfg.micro_batch)
            losses.append(logged)
            scheduler.step()
            if not math.isfinite(raw):
                diverged = True
                break
        if cfg.step_trace:
            step_losses += losses
        val_loss, val_acc = evaluate(model, eval_x[monitor], eval_y[monitor], cfg.device)
        # C's stop rule: an epoch whose training or monitor loss is not finite is the last one.
        diverged = diverged or not math.isfinite(val_loss)
        rec = {"epoch": epoch, "step_losses": [], "train_loss": float(np.mean(losses)),
               "val_loss": val_loss, "val_acc": val_acc, "lr": lr, "batch_size": cfg.batch,
               "parameter_updates": len(losses)}
        last = epoch == cfg.epochs - 1 or diverged
        if (epoch + 1) % EVAL_EVERY == 0 or last:
            rec["test_loss"], rec["test_acc"] = evaluate(model, eval_x, eval_y, cfg.device)
        rec["wall_s"] = time.time() - t0
        records.append(rec)
        print(f"epoch {epoch}: lr={lr:.6g} train_loss={rec['train_loss']:.4f} "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
              + (f" test_acc={rec['test_acc']:.4f}" if "test_acc" in rec else "")
              + f" wall_s={rec['wall_s']:.2f}", flush=True)
        if diverged:
            break

    log: RunLog = {
        "impl": "pytorch",
        "example": "mbv2_finetune",
        "config": {
            "epochs": cfg.epochs, "batch": cfg.batch, "lr": cfg.lr, "momentum": MOMENTUM,
            "seed": cfg.seed, "lr_schedule": "warmup_cosine", "warmup_epochs": cfg.warmup_epochs,
            "optimizer": "sgd", "weight_decay": WEIGHT_DECAY, "micro_batch": cfg.micro_batch,
            "num_params": num_params, "arm": "float32", "scheme": cfg.scheme,
            "dataset": cfg.dataset,
        },
        "epochs": records,  # type: ignore[typeddict-item]
        "final": {"test_loss": records[-1]["test_loss"], "test_acc": records[-1]["test_acc"],
                  "test_auc": None, "diverged": int(diverged), "epochs_completed": len(records)},
    }
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    dump_log(cfg.out_dir / "pytorch.json", log)
    if cfg.step_trace:
        np.save(cfg.out_dir / "step_losses.npy", np.asarray(step_losses, dtype=np.float32))
    print(f"FINAL test_loss={log['final']['test_loss']:.4f} test_acc={log['final']['test_acc']:.4f} "
          f"diverged={int(diverged)} wall_s={time.time() - run_t0:.1f}", flush=True)
    return log


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cpu", help="cpu (default) or cuda")
    parser.add_argument("--step-trace", action="store_true",
                        help="write MBV2_OUT/step_losses.npy (as MBV2_STEP_TRACE=1)")
    args = parser.parse_args()
    try:
        cfg = read_config(args.step_trace, args.device)
    except ValueError as e:
        raise SystemExit(f"ERROR: {e}") from None
    run(cfg)


if __name__ == "__main__":
    main()
