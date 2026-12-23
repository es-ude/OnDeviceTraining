"""PyTorch twin of the dilated residual TCN on UCI HAR (Bai, Kolter, Koltun 2018).

Written from the reference code (locuslab/TCN: TCN/tcn.py TemporalBlock, TCN/mnist_pixel/model.py),
not from train_c.c; only the run interface, c_layout and the relu_layers names follow the C
program. Input: [9, 128] windows from examples/har_classifier/prepare_data.py, not normalized.
Model: 5 levels at dilation 2^i, each (causal Conv1d k3 to 32 channels [-> norm] -> ReLU ->
Dropout) twice, a 1x1 conv shortcut where the width changes (level 0), ReLU(out + res); then the
last time step -> Linear(32 -> 6). The convs' receptive field is 125 of the 128 samples, so in
none and wn the last step sees those 125; in gln it depends on all 128 (GroupNorm's statistics
span the whole window).

Recipe (the reference's sequence-classification defaults, pmnist_test.py): AdamW with weight
decay 0 (= Adam), LR 2e-3, betas (0.9, 0.999), eps 1e-8, LR x 0.1 every 10 epochs (StepLR stepped
per epoch), 20 epochs, batch 64 with the last partial batch dropped, Dropout 0.05, no gradient
clipping; the sample order is the C trainer's keyed per-epoch reshuffle. CPU, one thread,
deterministic algorithms.

Departures from the reference:
- the causal conv left-pads d*(k-1) zeros (F.pad) and drops no output, where the reference pads
  both sides and chomps the right; the outputs are the same;
- weight norm (dim 0, on the two convs of each level, never on the shortcut) only in the wn arm;
  none and gln are variants this example adds;
- gln: global LayerNorm = GroupNorm(1, 32) after each of the two convs, before its ReLU. Its
  statistics span the whole window, future samples included, so the gln arm is not causal;
- init: PyTorch's default for every layer (not the reference's N(0, 0.01)); in wn, v takes that
  draw and g = ||v||, so the starting w equals v.

Knobs: TCN_DATA_DIR (default examples/har_classifier/data), TCN_NORM none|wn|gln (default none),
TCN_SEED (default 0; seeds the init, the Dropout draws and the sample order), TCN_EPOCHS (default
20), TCN_DROPOUT (default 0.05), TCN_OUT (default examples/har_tcn/logs). Output:
TCN_OUT/pytorch.json in the schema of examples/_shared/log_schema.py.

`--export-init DIR` writes the initial parameters in the C walk order and layouts (c_layout) and
exits; `--check` asserts the parameter count and the LR per epoch, then exits. same_start_model,
same_start_train, training_state and eval_probs run the twin's side of a same-start run, the one the
C program runs with TCN_SAME_START.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import parametrizations, parametrize

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from examples._shared.keyed_sampler import KeyedShuffleSampler  # noqa: E402
from examples._shared.log_schema import RunLog, dump_log  # noqa: E402
from examples.kws_tcresnet8.train_pytorch import Relu  # noqa: E402

IN_CHANNELS = 9
IN_LEN = 128
NUM_CLASSES = 6
BATCH = 64
BASE_LR = 2e-3
ADAM_BETAS = (0.9, 0.999)
ADAM_EPS = 1e-8
WEIGHT_DECAY = 0.0
STEP_SIZE = 10
LR_GAMMA = 0.1
EPOCHS = 20
DROPOUT_P = 0.05
NORMS = ("none", "wn", "gln")
NUM_PARAMS = {"none": 29_350, "wn": 29_670, "gln": 29_990}


class TemporalBlock(nn.Module):
    """The reference's residual block at dilation d: (causal conv [-> GroupNorm(1, C)] -> ReLU ->
    Dropout) twice; shortcut: a 1x1 conv where the width changes, else the identity;
    ReLU(out + res)."""

    def __init__(self, cin: int, channels: int, kernel: int, dilation: int, norm: str,
                 dropout: float) -> None:
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv1 = nn.Conv1d(cin, channels, kernel, dilation=dilation)
        self.gn1 = nn.GroupNorm(1, channels) if norm == "gln" else None
        self.relu1 = Relu()
        self.dropout1 = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(channels, channels, kernel, dilation=dilation)
        self.gn2 = nn.GroupNorm(1, channels) if norm == "gln" else None
        self.relu2 = Relu()
        self.dropout2 = nn.Dropout(dropout)
        self.down = nn.Conv1d(cin, channels, 1) if cin != channels else None
        self.relu = Relu()
        if norm == "wn":
            # after the default init: v takes its draw, g = ||v||
            for conv in (self.conv1, self.conv2):
                parametrizations.weight_norm(conv, name="weight", dim=0)

    def _branch(self, x: torch.Tensor, conv: nn.Conv1d, gn: nn.GroupNorm | None, relu: Relu,
                dropout: nn.Dropout) -> torch.Tensor:
        h = conv(F.pad(x, (self.pad, 0)))
        if gn is not None:
            h = gn(h)
        return dropout(relu(h))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self._branch(x, self.conv1, self.gn1, self.relu1, self.dropout1)
        out = self._branch(out, self.conv2, self.gn2, self.relu2, self.dropout2)
        res = x if self.down is None else self.down(x)
        return self.relu(out + res)


class Tcn(nn.Module):
    """[N, in_channels, T] -> logits [N, classes] (the softmax lives in the loss). norm: none, wn
    (weight norm on the two convs of each level) or gln (GroupNorm(1, channels) after them)."""

    def __init__(self, norm: str, *, in_channels: int = IN_CHANNELS, channels: int = 32,
                 levels: int = 5, kernel: int = 3, classes: int = NUM_CLASSES,
                 dropout: float = DROPOUT_P) -> None:
        super().__init__()
        if norm not in NORMS:
            raise ValueError(f"norm={norm!r}: expected one of {NORMS}")
        self.levels = nn.ModuleList(
            TemporalBlock(in_channels if i == 0 else channels, channels, kernel, 2**i, norm, dropout)
            for i in range(levels))
        self.head = nn.Linear(channels, classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for level in self.levels:
            x = level(x)
        return self.head(x[:, :, -1])  # the last time step

    def relu_layers(self) -> list[tuple[str, Relu]]:
        """The ReLUs in the C graph's node order, under the C program's node names."""
        return [(f"level{i}.{name}", getattr(level, name))
                for i, level in enumerate(self.levels) for name in ("relu1", "relu2", "relu")]


def param_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _conv_layout(prefix: str, conv: nn.Conv1d, of) -> list[tuple[str, torch.Tensor]]:
    if not parametrize.is_parametrized(conv, "weight"):
        return [(f"{prefix}.weight", of(conv.weight)), (f"{prefix}.bias", of(conv.bias))]
    v = of(conv.parametrizations.weight.original1)
    g = of(conv.parametrizations.weight.original0)
    assert v.dim() == 3 and tuple(g.shape) == (conv.out_channels, 1, 1), (
        f"{prefix}: weight norm's v {tuple(v.shape)} and g {tuple(g.shape)} are not "
        "[Cout, Cin, K] and [Cout, 1, 1]")
    return [(f"{prefix}.v", v), (f"{prefix}.g", g.reshape(conv.out_channels)),
            (f"{prefix}.bias", of(conv.bias))]


def c_layout(model: Tcn, of=lambda p: p) -> list[tuple[str, torch.Tensor]]:
    """(name, tensor) per trained tensor in the C program's parameter-walk order and layouts, where
    of(p) maps each torch parameter to the tensor to lay out (the parameter itself, its grad or a
    same-shaped optimizer buffer). The walk visits the C nodes in creation order: per level conv1,
    [gn1], conv2, [gn2], then the 1x1 shortcut (level 0 only); then the head. A plain conv gives
    weight [Cout, Cin, K] and bias; a weight-normed one v [Cout, Cin, K], g [Cout] and bias;
    GroupNorm gamma (weight) and beta (bias) [C]; the head Linear weight [out, in] and bias."""
    out = []
    for i, level in enumerate(model.levels):
        for name in ("conv1", "gn1", "conv2", "gn2", "down"):
            layer = getattr(level, name)
            if layer is None:
                continue
            prefix = f"level{i}.{name}"
            if isinstance(layer, nn.GroupNorm):
                out += [(f"{prefix}.weight", of(layer.weight)), (f"{prefix}.bias", of(layer.bias))]
            else:
                out += _conv_layout(prefix, layer, of)
    return out + [("head.weight", of(model.head.weight)), ("head.bias", of(model.head.bias))]


def export_init(model: Tcn, out_dir: Path) -> None:
    """The parameters as float32 .npy, one <name>.npy per c_layout entry: the start the C program
    loads with TCN_SAME_START."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, t in c_layout(model):
        # C order: np.save writes a transposed view as fortran_order, which the C loader refuses
        np.save(out_dir / f"{name}.npy",
                np.ascontiguousarray(t.detach().cpu().numpy(), dtype=np.float32))


def build_model(cfg: dict) -> Tcn:
    """The seeded start: export_init and train build the same model for one seed."""
    torch.manual_seed(cfg["seed"])
    return Tcn(cfg["norm"], dropout=cfg["dropout"])


def make_optimizer(model: Tcn) -> torch.optim.AdamW:
    return torch.optim.AdamW(model.parameters(), lr=BASE_LR, betas=ADAM_BETAS, eps=ADAM_EPS,
                             weight_decay=WEIGHT_DECAY)


def make_scheduler(optimizer: torch.optim.Optimizer) -> torch.optim.lr_scheduler.StepLR:
    """Step it once after each epoch."""
    return torch.optim.lr_scheduler.StepLR(optimizer, step_size=STEP_SIZE, gamma=LR_GAMMA)


def epoch_lrs(epochs: int) -> list[float]:
    """The LR each epoch trains with, read by stepping a real optimizer and scheduler as train()
    steps them (no gradients, so the parameters stay put)."""
    optimizer = make_optimizer(Tcn("none"))
    scheduler = make_scheduler(optimizer)
    lrs = []
    for _ in range(epochs):
        lrs.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    return lrs


def run_check(cfg: dict) -> None:
    count = param_count(Tcn(cfg["norm"], dropout=cfg["dropout"]))
    assert count == NUM_PARAMS[cfg["norm"]], \
        f"norm {cfg['norm']}: {count} parameters, expected {NUM_PARAMS[cfg['norm']]}"
    lrs = epoch_lrs(cfg["epochs"])
    expected = [BASE_LR * LR_GAMMA ** (e // STEP_SIZE) for e in range(cfg["epochs"])]
    assert all(math.isclose(a, b, rel_tol=1e-12) for a, b in zip(lrs, expected)), lrs
    print(f"check ok: norm={cfg['norm']} params={count}; LR per epoch: "
          + " ".join(f"{lr:.6g}" for lr in lrs))


def evaluate(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> tuple[float, float]:
    model.eval()
    total_loss, correct = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(x), BATCH):
            logits = model(x[i:i + BATCH])
            total_loss += F.cross_entropy(logits, y[i:i + BATCH], reduction="sum").item()
            correct += (logits.argmax(dim=1) == y[i:i + BATCH]).sum().item()
    return total_loss / len(x), correct / len(x)


def load_split(data_dir: Path, split: str) -> tuple[torch.Tensor, torch.Tensor]:
    x_path, y_path = data_dir / f"{split}_x.npy", data_dir / f"{split}_y.npy"
    for path in (x_path, y_path):
        if not path.exists():
            raise SystemExit(f"ERROR: {path} not found; run uv run examples/har_classifier/prepare_data.py")
    x = torch.from_numpy(np.load(x_path).astype(np.float32, copy=False))
    y = torch.from_numpy(np.load(y_path).astype(np.int64))
    if x.ndim != 3 or tuple(x.shape[1:]) != (IN_CHANNELS, IN_LEN):
        raise SystemExit(f"ERROR: {x_path}: expected [N, {IN_CHANNELS}, {IN_LEN}], got {list(x.shape)}")
    if y.shape != (len(x),) or not bool(((y >= 0) & (y < NUM_CLASSES)).all()):
        raise SystemExit(f"ERROR: {y_path}: expected {len(x)} labels in 0..{NUM_CLASSES - 1}")
    return x, y


def same_start_model(norm: str, seed: int,
                     dtype: torch.dtype = torch.float32) -> tuple[Tcn, torch.optim.AdamW]:
    """The training run's seeded start (build_model's draw) with Dropout off, and the recipe's
    AdamW. Built and initialised in float32 and only then cast, so a float64 twin starts from
    exactly the values export_init writes."""
    torch.manual_seed(seed)
    model = Tcn(norm, dropout=0.0).to(dtype)
    return model, make_optimizer(model)


def same_start_train(model: Tcn, optimizer: torch.optim.Optimizer, x: torch.Tensor,
                     y: torch.Tensor, seed: int, steps: int, *,
                     relu_masks: list[np.ndarray] | None = None) -> np.ndarray:
    """The first `steps` updates of the training run's epoch 0 (its keyed order, batch 64, the
    epoch-0 LR of the optimizer), each as train() runs it: one forward and backward over the whole
    batch; returns each update's loss. x: [N, 9, 128] float32, cast to the model's dtype.
    relu_masks: one bool array per ReLU of relu_layers(), forced as that ReLU's backward on/off
    decisions (forward values stay the model's own); only for a one-update run."""
    if relu_masks is not None and steps != 1:
        raise ValueError(f"relu_masks hold the decisions of one update, not of {steps}")
    iters = len(x) // BATCH
    if iters < steps:
        raise SystemExit(f"ERROR: epoch 0 holds only {iters} of the {steps} same-start updates")
    dtype = next(model.parameters()).dtype
    order = torch.tensor(list(iter(KeyedShuffleSampler(len(x), seed, reshuffle=True))))
    relus = [r for _, r in model.relu_layers()]
    for r, on in zip(relus, relu_masks or [None] * len(relus), strict=True):
        r.forced = None if on is None else torch.from_numpy(on)
    model.train()
    losses = []
    for b in range(steps):
        ids = order[b * BATCH:(b + 1) * BATCH]
        optimizer.zero_grad()
        loss = F.cross_entropy(model(x[ids].to(dtype)), y[ids])
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    for r in relus:
        r.forced = None
    return np.asarray(losses, dtype=np.float64)


def training_state(model: Tcn, optimizer: torch.optim.AdamW) -> dict[str, list[np.ndarray]]:
    """param, adam_m (exp_avg) and adam_v (exp_avg_sq) as flat float64 arrays in c_layout's order
    and layouts (wn: v, g and their moments), the order of the C program's same-start state
    files. Call after at least one update (AdamW creates its moments on the first)."""
    return {kind: [t.detach().double().numpy().ravel() for _, t in c_layout(model, of)]
            for kind, of in (("param", lambda p: p),
                             ("adam_m", lambda p: optimizer.state[p]["exp_avg"]),
                             ("adam_v", lambda p: optimizer.state[p]["exp_avg_sq"]))}


def eval_probs(model: Tcn, x: torch.Tensor) -> np.ndarray:
    """Eval-mode softmax over [N, 9, 128] inputs, as float64 [N, classes]."""
    model.eval()
    with torch.no_grad():
        logits = model(x.to(next(model.parameters()).dtype))
    model.train()
    return torch.softmax(logits, dim=1).double().numpy()


def _env_int(name: str, default: int, lo: int, hi: int) -> int:
    v = os.environ.get(name, "")
    if v == "":
        return default
    if not v.isdigit() or not lo <= int(v) <= hi:
        raise SystemExit(f"ERROR: {name}={v}: expected a whole number in [{lo}, {hi}]")
    return int(v)


def _env_dropout() -> float:
    v = os.environ.get("TCN_DROPOUT", "")
    if v == "":
        return DROPOUT_P
    try:
        p = float(v)
    except ValueError:
        p = math.nan
    if not 0.0 <= p < 1.0:
        raise SystemExit(f"ERROR: TCN_DROPOUT={v}: expected a number in [0, 1)")
    return p


def read_config() -> dict:
    norm = os.environ.get("TCN_NORM", "") or "none"
    if norm == "bn":
        raise SystemExit("ERROR: TCN_NORM=bn: the BatchNorm arm is not built yet")
    if norm not in NORMS:
        raise SystemExit(f"ERROR: TCN_NORM={norm}: expected none, wn or gln")
    return {
        "data_dir": Path(os.environ.get("TCN_DATA_DIR", "")
                         or REPO_ROOT / "examples" / "har_classifier" / "data"),
        "norm": norm,
        "seed": _env_int("TCN_SEED", 0, 0, 2**32 - 1),
        "epochs": _env_int("TCN_EPOCHS", EPOCHS, 1, 1000),
        "dropout": _env_dropout(),
        "out_dir": Path(os.environ.get("TCN_OUT", "") or REPO_ROOT / "examples" / "har_tcn" / "logs"),
    }


def train(cfg: dict) -> RunLog:
    """One run of the recipe; writes cfg["out_dir"]/pytorch.json and returns the log. The
    process-wide torch settings (one thread, deterministic algorithms) are main()'s."""
    train_x, train_y = load_split(cfg["data_dir"], "train")
    if len(train_x) < BATCH:
        raise SystemExit(f"ERROR: train holds {len(train_x)} samples, fewer than one batch of {BATCH}")
    val_x, val_y = load_split(cfg["data_dir"], "val")
    test_x, test_y = load_split(cfg["data_dir"], "test")
    model = build_model(cfg)
    num_params = param_count(model)
    optimizer = make_optimizer(model)
    scheduler = make_scheduler(optimizer)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(train_x, train_y), batch_size=BATCH, drop_last=True,
        sampler=KeyedShuffleSampler(len(train_x), cfg["seed"], reshuffle=True))
    print(f"data: train {len(train_x)}, val {len(val_x)}, test {len(test_x)}; norm={cfg['norm']} "
          f"parameters={num_params} epochs={cfg['epochs']} dropout={cfg['dropout']} "
          f"seed={cfg['seed']}", flush=True)

    records = []
    diverged = False
    run_t0 = time.time()
    for epoch in range(cfg["epochs"]):
        t0 = time.time()
        lr = optimizer.param_groups[0]["lr"]
        model.train()
        losses = []
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        train_loss = float(np.mean(losses))
        val_loss, val_acc = evaluate(model, val_x, val_y)
        wall_s = time.time() - t0
        records.append({
            "epoch": epoch, "step_losses": [], "train_loss": train_loss, "val_loss": val_loss,
            "val_acc": val_acc, "wall_s": wall_s, "lr": lr, "batch_size": BATCH,
            "parameter_updates": len(losses),
        })
        print(f"epoch {epoch}: lr={lr:.6g} train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
              f"val_acc={val_acc:.4f} wall_s={wall_s:.2f}", flush=True)
        if not (math.isfinite(train_loss) and math.isfinite(val_loss)):
            diverged = True
            break
        scheduler.step()

    test_loss, test_acc = evaluate(model, test_x, test_y)
    log: RunLog = {
        "impl": "pytorch",
        "example": "har_tcn",
        "config": {
            "epochs": cfg["epochs"], "batch": BATCH, "lr": BASE_LR, "seed": cfg["seed"],
            "optimizer": "adamw", "weight_decay": WEIGHT_DECAY, "lr_schedule": "step",
            "step_size": STEP_SIZE, "gamma": LR_GAMMA, "adam_beta1": ADAM_BETAS[0],
            "adam_beta2": ADAM_BETAS[1], "adam_eps": ADAM_EPS, "norm": cfg["norm"],
            "dropout": cfg["dropout"], "num_params": num_params,
        },
        "epochs": records,  # type: ignore[typeddict-item]
        "final": {"test_loss": test_loss, "test_acc": test_acc, "test_auc": None,
                  "diverged": int(diverged), "epochs_completed": len(records)},
    }
    cfg["out_dir"].mkdir(parents=True, exist_ok=True)
    dump_log(cfg["out_dir"] / "pytorch.json", log)
    print(f"FINAL test_loss={test_loss:.4f} test_acc={test_acc:.4f} wall_s={time.time() - run_t0:.1f}",
          flush=True)
    return log


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--export-init", type=Path, metavar="DIR",
                        help="write the initial parameters in the C walk order and layouts, then exit")
    parser.add_argument("--check", action="store_true",
                        help="assert the parameter count and the LR per epoch, then exit")
    args = parser.parse_args()
    cfg = read_config()
    if args.check:
        run_check(cfg)
        return
    # One thread per run, like the C binaries, so several runs can share a machine.
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.export_init is not None:
        export_init(build_model(cfg), args.export_init)
        return
    train(cfg)


if __name__ == "__main__":
    main()
