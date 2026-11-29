"""PyTorch twin of KWT-1, the Keyword Transformer (Berg et al., Interspeech 2021).

Written from the paper and its reference code (ARM-software/keyword-transformer,
kws_streaming/models/transformer_utils.py and train/train.py), not from the C program; only the
run interface follows the C side. Input: MFCC [40, 98] from examples/kws_mfcc/prepare_data.py,
transposed to the paper's [98 frames, 40 coefficients] after SpecAugment. Knobs: KWS_DATA_DIR
(required), KWT_SEED, KWT_MICROBATCH, KWT_STEPS, KWT_OUT, KWT_SPECAUG, KWT_DEVICE. Output:
KWT_OUT/pytorch.json in the schema of examples/_shared/log_schema.py.

`--export-init DIR` writes the initial parameters in the C layouts and exits; `--check` asserts
the parameter count and the LR at updates 0, 720 and 23039, then exits.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

# cuBLAS is deterministic only with a fixed workspace; it must be set before CUDA initialises.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from examples._shared.keyed_sampler import KeyedShuffleSampler  # noqa: E402
from examples._shared.log_schema import RunLog, dump_log  # noqa: E402
from examples._shared.seeds import SEED  # noqa: E402
from examples._shared.spec_augment import ROW  # noqa: E402

IN_CHANNELS = 40
FRAMES = 98
D_MODEL = 64
HEADS = 1
MLP_DIM = 256
LAYERS = 12
LN_EPS = 1e-6
TRUNC_STD = 0.02
BATCH = 512
BASE_LR = 1e-3
WEIGHT_DECAY = 0.1
ADAM_BETAS = (0.9, 0.999)
ADAM_EPS = 1e-7
LABEL_SMOOTHING = 0.1
WARMUP_EPOCHS = 10
EPOCHS = 320
DATA_A_TRAIN = 36_923
EXPECTED_PARAMS = 607_308


def _trunc_normal(t: torch.Tensor) -> torch.Tensor:
    """Keras TruncatedNormal(0, 0.02): redraws outside 2 sigma (trunc_normal_ takes the bounds
    in absolute units)."""
    return nn.init.trunc_normal_(t, mean=0.0, std=TRUNC_STD, a=-2 * TRUNC_STD, b=2 * TRUNC_STD)


def _dense(cin: int, cout: int, bias: bool = True) -> nn.Linear:
    layer = nn.Linear(cin, cout, bias=bias)
    _trunc_normal(layer.weight)
    if bias:
        nn.init.zeros_(layer.bias)
    return layer


class SelfAttention(nn.Module):
    """The reference's MultiHeadSelfAttention: bias-free Q/K/V, an output projection with bias,
    scores scaled by 1/sqrt(head dim). nn.MultiheadAttention would tie the Q/K/V bias to the
    output bias and initialise with Xavier, so it is not used."""

    def __init__(self, d: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.query = _dense(d, d, bias=False)
        self.key = _dense(d, d, bias=False)
        self.value = _dense(d, d, bias=False)
        self.out = _dense(d, d)

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        n, t, d = x.shape
        return x.view(n, t, self.heads, d // self.heads).transpose(1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, k, v = self._split(self.query(x)), self._split(self.key(x)), self._split(self.value(x))
        scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
        context = torch.softmax(scores, dim=-1) @ v
        return self.out(context.transpose(1, 2).reshape(x.shape))


class Block(nn.Module):
    """Post-norm encoder block (the reference's default, prenorm False)."""

    def __init__(self, d: int, heads: int, mlp: int) -> None:
        super().__init__()
        self.att = SelfAttention(d, heads)
        self.ln1 = nn.LayerNorm(d, eps=LN_EPS)
        self.ffn1 = _dense(d, mlp)
        self.ffn2 = _dense(mlp, d)
        self.ln2 = nn.LayerNorm(d, eps=LN_EPS)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.ln1(x + self.att(x))
        return self.ln2(x + self.ffn2(F.gelu(self.ffn1(x))))


class Kwt(nn.Module):
    """[N, 98, 40] -> logits [N, classes]; the softmax lives in the loss."""

    def __init__(self, classes: int) -> None:
        super().__init__()
        self.proj = _dense(IN_CHANNELS, D_MODEL)
        self.class_emb = nn.Parameter(_trunc_normal(torch.empty(1, 1, D_MODEL)))
        self.pos_emb = nn.Parameter(_trunc_normal(torch.empty(1, FRAMES + 1, D_MODEL)))
        self.blocks = nn.Sequential(*(Block(D_MODEL, HEADS, MLP_DIM) for _ in range(LAYERS)))
        self.head = _dense(D_MODEL, classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.proj(x)
        cls = self.class_emb.expand(len(x), -1, -1)
        h = self.blocks(torch.cat([cls, tokens], dim=1) + self.pos_emb)
        return self.head(h[:, 0])


def param_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def make_optimizer(model: Kwt) -> torch.optim.AdamW:
    """Two groups: decay on the matrix weights; none on biases, LayerNorm scale/shift, the class
    token and the position embedding (the reference's exclude list)."""
    norm_ids = {id(p) for m in model.modules() if isinstance(m, nn.LayerNorm) for p in m.parameters()}
    decayed, no_decay = [], []
    for name, p in model.named_parameters():
        skip = name.endswith("bias") or name in ("class_emb", "pos_emb") or id(p) in norm_ids
        (no_decay if skip else decayed).append(p)
    return torch.optim.AdamW(
        [{"params": decayed, "weight_decay": WEIGHT_DECAY}, {"params": no_decay, "weight_decay": 0.0}],
        lr=BASE_LR, betas=ADAM_BETAS, eps=ADAM_EPS)


def schedule_steps(train_size: int) -> tuple[int, int]:
    """(warm-up updates, total updates): 10 and 320 epochs of whole batches."""
    iters = train_size // BATCH
    return WARMUP_EPOCHS * iters, EPOCHS * iters


def make_scheduler(optimizer: torch.optim.Optimizer, warmup: int,
                   total: int) -> torch.optim.lr_scheduler.LambdaLR:
    """Warm-up x cosine per update: step it after every optimizer step, so update j (0-based)
    runs at lr(j) and update 0 at LR 0, as the C scheduler does."""
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda j: min(1.0, j / warmup) * (math.cos(math.pi * j / total) + 1) / 2)


def lr_at_updates(updates: tuple[int, ...], train_size: int = DATA_A_TRAIN) -> list[float]:
    """The LR the optimizer holds when it runs each given update, read by stepping the real
    optimizer and scheduler (no gradients, so the parameters stay put)."""
    optimizer = make_optimizer(Kwt(12))
    scheduler = make_scheduler(optimizer, *schedule_steps(train_size))
    lrs, wanted = [], set(updates)
    for j in range(max(updates) + 1):
        if j in wanted:
            lrs.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    return [lrs[sorted(wanted).index(u)] for u in updates]


def run_check() -> None:
    count = param_count(Kwt(12))
    assert count == EXPECTED_PARAMS, f"KWT-1 has {count} parameters, expected {EXPECTED_PARAMS}"
    lr0, lr720, lr_last = lr_at_updates((0, 720, 23039))
    assert lr0 == 0.0, lr0
    assert math.isclose(lr720, 9.975923633360985e-04, rel_tol=1e-12), lr720
    assert math.isclose(lr_last, 4.648092966075268e-12, rel_tol=1e-6), lr_last
    print(f"check ok: {count} parameters; LR at updates 0/720/23039 = {lr0} {lr720:.10g} "
          f"{lr_last:.10g}")


def c_layout(model: Kwt, of=lambda p: p) -> list[tuple[str, torch.Tensor]]:
    """(export name, tensor) per parameter in the C program's walk order and layouts, where
    of(p) maps each torch parameter to the tensor to lay out (the parameter itself, or a
    same-shaped optimizer buffer). proj.weight is the Conv1d k1 weight [64, 40, 1]; attention
    weights act as y = x @ W, so block<i>.att.wQkv is [D, 3D] with columns Q | K | V and
    block<i>.att.wOut is [D, D] (both the transposes of torch's [out, in]); the FFN and head
    Linears keep torch's [out, in], the C Linear layout. class_token is [D], pos_emb [99, D]."""
    out = [("proj.weight", of(model.proj.weight).unsqueeze(-1)), ("proj.bias", of(model.proj.bias)),
           ("embed.class_token", of(model.class_emb).reshape(-1)),
           ("embed.pos_emb", of(model.pos_emb).reshape(FRAMES + 1, D_MODEL))]
    for i, b in enumerate(model.blocks):
        p = f"block{i:02d}"
        out += [(f"{p}.att.wQkv", torch.cat([of(b.att.query.weight).T, of(b.att.key.weight).T,
                                             of(b.att.value.weight).T], dim=1)),
                (f"{p}.att.wOut", of(b.att.out.weight).T), (f"{p}.att.bOut", of(b.att.out.bias))]
        for name in ("ln1", "ffn1", "ffn2", "ln2"):
            layer = getattr(b, name)
            out += [(f"{p}.{name}.weight", of(layer.weight)), (f"{p}.{name}.bias", of(layer.bias))]
    return out + [("head.weight", of(model.head.weight)), ("head.bias", of(model.head.bias))]


def export_init(model: Kwt, out_dir: Path) -> None:
    """The parameters as float32 .npy, one <name>.npy per c_layout entry: the start the C
    program's KWT_SAME_START loads."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, t in c_layout(model):
        # C order: np.save writes a transposed view as fortran_order, which the C loader refuses
        np.save(out_dir / f"{name}.npy",
                np.ascontiguousarray(t.detach().cpu().numpy(), dtype=np.float32))


def mask_batch(xb: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """apply_masks over a whole [B, F, T] batch at once (rows: [B, 8] on xb's device); the
    stripes become +0.0 like apply_masks writes them. A per-sample loop costs ~12M Python calls
    per run."""
    t = torch.arange(xb.shape[-1], device=xb.device)
    f = torch.arange(xb.shape[-2], device=xb.device)

    def stripe(idx: torch.Tensor, start: torch.Tensor, width: torch.Tensor) -> torch.Tensor:
        return (idx >= start[:, None]) & (idx < (start + width)[:, None])

    time_mask = stripe(t, rows[:, 0], rows[:, 1]) | stripe(t, rows[:, 2], rows[:, 3])
    freq_mask = stripe(f, rows[:, 4], rows[:, 5]) | stripe(f, rows[:, 6], rows[:, 7])
    return xb.masked_fill(time_mask[:, None, :] | freq_mask[:, :, None], 0.0)


def spec_aug_path(spec_aug_dir: Path, seed: int) -> Path:
    return spec_aug_dir / f"masks_seed{seed}.npy"


def open_spec_aug(path: Path, min_epochs: int, n: int) -> np.ndarray:
    """The memory-mapped [epochs, n, 8] stream; a stream of another split or a shorter run would
    mask the wrong samples silently."""
    if not path.exists():
        raise SystemExit(f"ERROR: KWT_SPECAUG: cannot open {path}")
    masks = np.load(path, mmap_mode="r")
    if masks.dtype != np.dtype("<i4") or masks.ndim != 3 or masks.shape[2] != ROW:
        raise SystemExit(f"ERROR: KWT_SPECAUG: {path} is not an '<i4' [epochs, n, {ROW}] mask stream")
    if masks.shape[0] < min_epochs or masks.shape[1] != n:
        raise SystemExit(f"ERROR: KWT_SPECAUG: {path} holds {masks.shape[0]} epochs of "
                         f"{masks.shape[1]} samples; the run needs >= {min_epochs} epochs of {n}")
    return masks


def train_step(model: Kwt, optimizer: torch.optim.Optimizer, xb: torch.Tensor, yb: torch.Tensor,
               micro_batch: int) -> torch.Tensor:
    """One update over a [B, 98, 40] batch in chunks of micro_batch rows; returns the batch-mean
    smoothed loss on the device (no host sync per step)."""
    optimizer.zero_grad(set_to_none=True)
    total = torch.zeros((), device=xb.device)
    for first in range(0, len(xb), micro_batch):
        loss = F.cross_entropy(model(xb[first:first + micro_batch]), yb[first:first + micro_batch],
                               label_smoothing=LABEL_SMOOTHING)
        (loss * (micro_batch / len(xb))).backward()
        total += loss.detach() * (micro_batch / len(xb))
    optimizer.step()
    return total


def evaluate(model: Kwt, x: torch.Tensor, y: torch.Tensor) -> tuple[float, float]:
    """Plain cross-entropy (no smoothing) and accuracy over [N, 40, 98] inputs."""
    model.eval()
    total_loss, correct = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(x), BATCH):
            logits = model(x[i:i + BATCH].transpose(1, 2))
            total_loss += F.cross_entropy(logits, y[i:i + BATCH], reduction="sum").item()
            correct += (logits.argmax(dim=1) == y[i:i + BATCH]).sum().item()
    model.train()
    return total_loss / len(x), correct / len(x)


def load_split(data_dir: Path, split: str) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.from_numpy(np.load(data_dir / f"{split}_x.npy").astype(np.float32, copy=False))
    y = torch.from_numpy(np.load(data_dir / f"{split}_y.npy").astype(np.int64))
    if x.ndim != 3 or tuple(x.shape[1:]) != (IN_CHANNELS, FRAMES) or len(x) != len(y):
        raise SystemExit(f"ERROR: {data_dir}/{split}: expected [N, {IN_CHANNELS}, {FRAMES}] items "
                         "and N labels")
    return x, y


def same_start_model(classes: int, seed: int,
                     dtype: torch.dtype = torch.float32) -> tuple[Kwt, torch.optim.AdamW]:
    """The seeded start every same-start run shares (the training run's own init). Built and
    initialised in float32 and only then cast, so a float64 twin starts from exactly the values
    export_init writes."""
    torch.manual_seed(seed)
    model = Kwt(classes).to(dtype)
    return model, make_optimizer(model)


def same_start_train(model: Kwt, optimizer: torch.optim.Optimizer, x: torch.Tensor,
                     y: torch.Tensor, seed: int, steps: int, mask_rows: np.ndarray | None = None,
                     *, micro_batch: int) -> np.ndarray:
    """The first `steps` updates of the training run's epoch 0 at the optimizer's constant LR
    (no schedule), on the CPU; returns each update's loss. x: [N, 40, 98] float32; mask_rows:
    epoch 0 of a SpecAugment stream, or None. Batches are masked in float32, then cast to the
    model's dtype."""
    dtype = next(model.parameters()).dtype
    iters = len(x) // BATCH
    if iters < steps:
        raise SystemExit(f"ERROR: epoch 0 holds only {iters} of the {steps} same-start steps")
    order = torch.tensor(list(iter(KeyedShuffleSampler(len(x), seed, reshuffle=True))))
    rows = None if mask_rows is None else torch.from_numpy(np.asarray(mask_rows))
    model.train()
    losses = []
    for b in range(steps):
        ids = order[b * BATCH:(b + 1) * BATCH]
        xb = x[ids] if rows is None else mask_batch(x[ids], rows[ids])
        losses.append(train_step(model, optimizer, xb.transpose(1, 2).to(dtype), y[ids],
                                 micro_batch).item())
    return np.asarray(losses, dtype=np.float64)


def training_state(model: Kwt, optimizer: torch.optim.AdamW) -> dict[str, list[np.ndarray]]:
    """param, adam_m (exp_avg) and adam_v (exp_avg_sq) as flat float64 arrays in the C program's
    walk order and layouts, the order its same-start state files take. Call after at least one
    step (AdamW creates its moments on the first)."""
    return {kind: [t.detach().double().numpy().ravel() for _, t in c_layout(model, of)]
            for kind, of in (("param", lambda p: p),
                             ("adam_m", lambda p: optimizer.state[p]["exp_avg"]),
                             ("adam_v", lambda p: optimizer.state[p]["exp_avg_sq"]))}


def eval_probs(model: Kwt, x: torch.Tensor) -> np.ndarray:
    """Eval-mode softmax over [N, 40, 98] inputs, as float64 [N, classes]."""
    model.eval()
    with torch.no_grad():
        logits = model(x.transpose(1, 2).to(next(model.parameters()).dtype))
    model.train()
    return torch.softmax(logits, dim=1).double().numpy()


def _env_int(name: str, default: int, lo: int, hi: int) -> int:
    v = os.environ.get(name, "")
    if v == "":
        return default
    if not v.isdigit() or not lo <= int(v) <= hi:
        raise SystemExit(f"ERROR: {name}={v}: expected a whole number in [{lo}, {hi}]")
    return int(v)


def read_config() -> dict:
    data_dir = os.environ.get("KWS_DATA_DIR", "")
    if data_dir == "":
        raise SystemExit("ERROR: KWS_DATA_DIR is required (a directory with {train,val,test}_{x,y}.npy)")
    micro = _env_int("KWT_MICROBATCH", BATCH, 1, BATCH)
    if BATCH % micro != 0:
        raise SystemExit(f"ERROR: KWT_MICROBATCH={micro}: the micro-batch must divide the batch of {BATCH}")
    device = os.environ.get("KWT_DEVICE", "") or ("cuda" if torch.cuda.is_available() else "cpu")
    if device not in ("cuda", "cpu"):
        raise SystemExit(f"ERROR: KWT_DEVICE={device}: expected cuda or cpu")
    return {
        "data_dir": Path(data_dir),
        "seed": _env_int("KWT_SEED", SEED, 0, 2**32 - 1),
        "micro_batch": micro,
        "steps": _env_int("KWT_STEPS", 0, 1, 10**9),
        "out_dir": Path(os.environ.get("KWT_OUT", "") or "examples/kws_kwt/logs"),
        "spec_aug_dir": Path(os.environ["KWT_SPECAUG"]) if os.environ.get("KWT_SPECAUG") else None,
        "device": torch.device(device),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--export-init", type=Path, metavar="DIR",
                        help="write the initial parameters in the C layouts, then exit")
    parser.add_argument("--check", action="store_true",
                        help="assert the parameter count and the LR schedule, then exit")
    args = parser.parse_args()
    if args.check:
        run_check()
        return
    cfg = read_config()
    device = cfg["device"]
    if device.type == "cpu":
        torch.set_num_threads(1)  # several runs side by side, like the C binaries
    # FLOAT32 on both sides: no TF32 in the GPU matmuls
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.manual_seed(cfg["seed"])

    train_x, train_y = load_split(cfg["data_dir"], "train")
    if len(train_x) < BATCH:
        raise SystemExit(f"ERROR: train holds {len(train_x)} samples, fewer than one batch of {BATCH}")
    classes = int(train_y.max()) + 1
    model = Kwt(classes)  # initialised on the CPU, so the start does not depend on the device
    if args.export_init is not None:
        export_init(model, args.export_init)
        return
    warmup, total = schedule_steps(len(train_x))
    steps = cfg["steps"] or total
    if steps > total:
        raise SystemExit(f"ERROR: KWT_STEPS={steps}: the schedule ends after {total} updates")
    iters = len(train_x) // BATCH
    epochs = math.ceil(steps / iters)
    masks = None
    if cfg["spec_aug_dir"] is not None:
        masks = open_spec_aug(spec_aug_path(cfg["spec_aug_dir"], cfg["seed"]), epochs, len(train_x))
    val_x, val_y = load_split(cfg["data_dir"], "val")
    test_x, test_y = load_split(cfg["data_dir"], "test")
    num_params = param_count(model)

    model = model.to(device)
    train_x, train_y = train_x.to(device), train_y.to(device)
    val_x, val_y, test_x, test_y = (t.to(device) for t in (val_x, val_y, test_x, test_y))
    optimizer = make_optimizer(model)
    scheduler = make_scheduler(optimizer, warmup, total)
    sampler = KeyedShuffleSampler(len(train_x), cfg["seed"], reshuffle=True)
    print(f"data: train {len(train_x)}, val {len(val_x)}, test {len(test_x)}, "
          f"[{IN_CHANNELS}, {FRAMES}], {classes} classes; parameters: {num_params}; "
          f"steps={steps} of {total} warmup={warmup} micro_batch={cfg['micro_batch']} "
          f"seed={cfg['seed']} device={device} spec_augment={int(masks is not None)}", flush=True)

    records = []
    diverged = False
    done = 0
    run_t0 = time.time()
    model.train()
    for epoch in range(epochs):
        t0 = time.time()
        lr = optimizer.param_groups[0]["lr"]
        order = torch.tensor(list(iter(sampler)), dtype=torch.int64, device=device)
        rows = None if masks is None else torch.from_numpy(np.array(masks[epoch])).to(device)
        losses = []
        for b in range(min(iters, steps - done)):
            ids = order[b * BATCH:(b + 1) * BATCH]
            xb = train_x[ids]
            if rows is not None:
                xb = mask_batch(xb, rows[ids])
            losses.append(train_step(model, optimizer, xb.transpose(1, 2), train_y[ids],
                                     cfg["micro_batch"]))
            scheduler.step()
        done += len(losses)
        train_loss = torch.stack(losses).mean().item()
        val_loss, val_acc = evaluate(model, val_x, val_y)
        records.append({
            "epoch": epoch, "step_losses": [], "train_loss": train_loss, "val_loss": val_loss,
            "val_acc": val_acc, "wall_s": time.time() - t0, "lr": lr, "batch_size": BATCH,
            "parameter_updates": len(losses),
        })
        print(f"epoch {epoch}: lr={lr:.6g} train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
              f"val_acc={val_acc:.4f} wall_s={time.time() - t0:.2f}", flush=True)
        if not (math.isfinite(train_loss) and math.isfinite(val_loss)):
            diverged = True
            break

    test_loss, test_acc = evaluate(model, test_x, test_y)
    log: RunLog = {
        "impl": "pytorch",
        "example": "kws_kwt",
        "config": {
            "epochs": len(records), "batch": BATCH, "lr": BASE_LR, "seed": cfg["seed"],
            "lr_schedule": "warmup_cosine", "total_steps": total, "warmup_steps": warmup,
            "optimizer": "adamw", "weight_decay": WEIGHT_DECAY, "adam_beta1": ADAM_BETAS[0],
            "adam_beta2": ADAM_BETAS[1], "adam_eps": ADAM_EPS, "label_smoothing": LABEL_SMOOTHING,
            "reshuffle": 1, "micro_batch": cfg["micro_batch"], "num_params": num_params,
            "spec_augment": int(masks is not None),
        },
        "epochs": records,  # type: ignore[typeddict-item]
        "final": {"test_loss": test_loss, "test_acc": test_acc, "test_auc": None,
                  "diverged": int(diverged), "epochs_completed": len(records)},
    }
    cfg["out_dir"].mkdir(parents=True, exist_ok=True)
    dump_log(cfg["out_dir"] / "pytorch.json", log)
    print(f"FINAL test_loss={test_loss:.4f} test_acc={test_acc:.4f} updates={done} "
          f"wall_s={time.time() - run_t0:.1f}", flush=True)


if __name__ == "__main__":
    main()
