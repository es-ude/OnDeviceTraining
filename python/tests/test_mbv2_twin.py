"""The PyTorch twin trainer of the MobileNetV2 fine-tuning: its per-update LR schedule and one
mini run over the per-epoch streams."""
import math
import os
import subprocess
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from tests.fixtures_mbv2 import (
    MINI,
    MINI_CLASSES,
    REPO_ROOT,
    normalize,
    twin_logits,
    write_constant_head,
    write_data,
    write_train,
    write_weights,
)

from examples._shared.log_schema import load_log  # noqa: E402  (path set by the fixtures)
from examples.mbv2_finetune.mbv2_twin import MbV2, load_params  # noqa: E402
from examples.mbv2_finetune import train_pytorch  # noqa: E402
from examples.mbv2_finetune.train_pytorch import Config, train_step, upstream_lr  # noqa: E402

TWIN = REPO_ROOT / "examples" / "mbv2_finetune" / "train_pytorch.py"


def _reference_lr(t: int, warmup: int, length: int, base: float) -> np.float32:
    """tiny-training's CosineLRwithWarmup in float64 from float32(base), cast once."""
    b = float(np.float32(base))
    warmup_lr, final_lr = 0.0, 0.0
    if t < warmup:
        lr = warmup_lr + (b - warmup_lr) * t / warmup
    else:
        lr = final_lr + 0.5 * (b - final_lr) * (1.0 + math.cos(math.pi * (t - warmup) / length))
    return np.float32(lr)


@pytest.mark.parametrize("base", [0.0025, 0.025])
def test_upstream_lr_matches_the_formula(base):
    bpe = 31  # Flowers: 2040 // 64
    warmup, length = 5 * bpe, 50 * bpe
    # Both sides of the hand-over, late cosine, the last update of the 55 epochs.
    for t in (0, 1, warmup - 1, warmup, warmup + 1, 50 * bpe - 1, 55 * bpe - 1):
        got = upstream_lr(t, warmup, length, base)
        assert np.float32(got) == got, f"t={t}: {got!r} is not a float32 value"
        assert got == _reference_lr(t, warmup, length, base), f"t={t}"
    assert upstream_lr(0, warmup, length, base) == 0.0
    assert upstream_lr(warmup, warmup, length, base) == np.float32(base)


def _run_twin(tmp_path, **env: str) -> subprocess.CompletedProcess:
    full = {k: v for k, v in os.environ.items() if not k.startswith("MBV2_")}
    full.update(MBV2_ROOT=str(tmp_path), MBV2_DATA="flowers",
                MBV2_WEIGHTS=str(tmp_path / "weights"), MBV2_OUT=str(tmp_path / "out"))
    full.update(env)
    return subprocess.run([sys.executable, str(TWIN), "--step-trace"], env=full,
                          capture_output=True, text=True, timeout=600)


# N = 13 rows at batch 4: drop_last leaves 3 updates per epoch and skips row 12. One warm-up
# epoch, so epoch 0 runs at LR 0 -> base * 2/3 and epoch 1 is on the cosine.
def test_twin_log_is_valid_and_drop_last_bites(tmp_path):
    write_weights(tmp_path / "weights")
    write_data(tmp_path, n=16)
    for epoch in range(2):
        write_train(tmp_path, n=13, epoch=epoch)
    r = _run_twin(tmp_path, MBV2_EPOCHS="2", MBV2_BATCH="4", MBV2_WARMUP_EPOCHS="1",
                  MBV2_LR="0.01", MBV2_SCHEME="last2")
    assert r.returncode == 0, r.stderr

    log = load_log(tmp_path / "out" / "pytorch.json")
    cfg = log["config"]
    assert (cfg["epochs"], cfg["batch"], cfg["momentum"], cfg["weight_decay"]) == (2, 4, 0.9, 0.0)
    assert (cfg["scheme"], cfg["dataset"], cfg["arm"]) == ("last2", "flowers", "float32")
    assert [e["parameter_updates"] for e in log["epochs"]] == [3, 3]
    frozen_model = MbV2(MINI, MINI_CLASSES, "last2")
    assert cfg["num_params"] == sum(p.numel() for p in frozen_model.parameters() if p.requires_grad)
    # The LR an epoch starts with is the schedule at its first update: stepped per update.
    bpe, warmup, length = 3, 3, 3
    assert [e["lr"] for e in log["epochs"]] == [upstream_lr(t, warmup, length, 0.01)
                                                for t in (0, bpe)]
    # The last epoch scores the whole test split (no drop), the monitor every epoch.
    assert "test_acc" in log["epochs"][-1]
    assert log["final"]["test_acc"] == log["epochs"][-1]["test_acc"]
    assert log["final"]["diverged"] == 0

    losses = np.load(tmp_path / "out" / "step_losses.npy")
    assert losses.dtype == np.float32 and losses.shape == (6,)
    assert np.all(np.isfinite(losses))


def test_twin_reads_each_epochs_own_file(tmp_path):
    """At an LR that moves no weight, every update's loss is the plain forward of its own rows."""
    weights = write_weights(tmp_path / "weights")
    write_data(tmp_path, n=16)
    want = []
    for epoch in range(2):
        write_train(tmp_path, n=13, epoch=epoch)
        d = tmp_path / "data" / "flowers"
        logits = torch.from_numpy(twin_logits(weights, np.load(d / f"train_s0_e{epoch:02d}.npy")))
        y = torch.from_numpy(np.load(d / f"train_s0_e{epoch:02d}_y.npy").argmax(axis=1))
        want += [F.cross_entropy(logits[i:i + 4], y[i:i + 4]).item() for i in (0, 4, 8)]
    r = _run_twin(tmp_path, MBV2_EPOCHS="2", MBV2_BATCH="4", MBV2_WARMUP_EPOCHS="1",
                  MBV2_LR="1e-12")
    assert r.returncode == 0, r.stderr
    np.testing.assert_allclose(np.load(tmp_path / "out" / "step_losses.npy"), want, rtol=1e-5)


# Epoch 0's row count fixes the LR schedule.
@pytest.mark.parametrize("rows", [9, 17])
def test_twin_refuses_an_epoch_file_with_another_row_count(tmp_path, rows):
    write_weights(tmp_path / "weights")
    write_data(tmp_path, n=16)
    write_train(tmp_path, n=13, epoch=0)
    write_train(tmp_path, n=rows, epoch=1)
    r = _run_twin(tmp_path, MBV2_EPOCHS="2", MBV2_BATCH="4", MBV2_WARMUP_EPOCHS="1",
                  MBV2_LR="0.01")
    assert r.returncode == 1
    assert f"train_s0_e01.npy holds {rows} rows, epoch 0's file 13" in r.stderr


def test_twin_first_updates_match_a_hand_rolled_sgd_momentum(tmp_path):
    """Updates 0-2 of epoch 0 (warm-up 1 epoch = 3 updates, batch 4), recomputed here from the
    exported files: update 0 at LR 0 only fills the momentum buffer with g0, update 1 moves the
    weights by upstream_lr(1)·(0.9·g0 + g1), both gradients at the initial weights."""
    weights = write_weights(tmp_path / "weights")
    write_data(tmp_path, n=16)
    for epoch in range(2):
        write_train(tmp_path, n=13, epoch=epoch)
    r = _run_twin(tmp_path, MBV2_EPOCHS="2", MBV2_BATCH="4", MBV2_WARMUP_EPOCHS="1",
                  MBV2_LR="0.01")
    assert r.returncode == 0, r.stderr
    got = np.load(tmp_path / "out" / "step_losses.npy")

    d = tmp_path / "data" / "flowers"
    x = torch.from_numpy(normalize(np.load(d / "train_s0_e00.npy")))
    y = torch.from_numpy(np.load(d / "train_s0_e00_y.npy").argmax(axis=1))
    model = MbV2(MINI, MINI_CLASSES)
    load_params(model, weights / "backbone", weights / "head_seed0")
    params = list(model.parameters())

    def loss_and_grads(rows: slice) -> tuple[float, list[torch.Tensor]]:
        loss = F.cross_entropy(model(x[rows]), y[rows])
        return loss.item(), torch.autograd.grad(loss, params)

    loss0, g0 = loss_and_grads(slice(0, 4))
    loss1, g1 = loss_and_grads(slice(4, 8))
    lr1 = upstream_lr(1, 3, 3, 0.01)
    with torch.no_grad():
        for p, a, b in zip(params, g0, g1):
            p -= lr1 * (0.9 * a + b)
    loss2 = F.cross_entropy(model(x[8:12]), y[8:12]).item()

    np.testing.assert_allclose(got[:3], [loss0, loss1, loss2], rtol=1e-5)


# C's loss of a sample whose label has no probability left: p is limited to 1e-7 from below.
FLOOR = -math.log(np.float32(1e-7))


def test_train_step_logs_the_floored_loss_and_trains_on_the_raw_one():
    """Four samples, one micro-batch: the first two are far above C's limit, the others below it. A
    floored loss in the backward would leave the first two without a gradient."""
    logits = torch.tensor([[0., 60., 0.], [0., 0., 30.], [1., 2., 0.], [3., 0., 1.]])
    y = torch.tensor([0, 1, 0, 0])
    model = torch.nn.Linear(4, 3, bias=False)
    with torch.no_grad():
        model.weight.copy_(logits.T)
    x = torch.eye(4)
    raw_loss = F.cross_entropy(model(x), y)
    raw_grad, = torch.autograd.grad(raw_loss, model.weight)
    per_sample = F.cross_entropy(logits, y, reduction="none")
    assert (per_sample > FLOOR).tolist() == [True, True, False, False]

    logged, raw = train_step(model, torch.optim.SGD(model.parameters(), lr=0.0), x, y, 4)

    assert logged == pytest.approx((2 * FLOOR + per_sample[2:].sum().item()) / 4, rel=1e-6)
    assert raw == pytest.approx(raw_loss.item(), rel=1e-6)
    assert torch.equal(model.weight.grad, raw_grad)


def test_twin_diverges_on_the_raw_loss(tmp_path):
    """Finite logits whose distance overflows float32: the raw loss is infinite, the logged one is
    not."""
    weights = write_weights(tmp_path / "weights")
    write_constant_head(weights, [3e38] + [-3e38] * (MINI_CLASSES - 1))
    write_data(tmp_path, n=16)
    for epoch in range(2):
        write_train(tmp_path, n=13, epoch=epoch)
    r = _run_twin(tmp_path, MBV2_EPOCHS="2", MBV2_BATCH="4", MBV2_WARMUP_EPOCHS="1",
                  MBV2_LR="0.01")
    assert r.returncode == 0, r.stderr
    log = load_log(tmp_path / "out" / "pytorch.json")
    assert (log["final"]["diverged"], log["final"]["epochs_completed"]) == (1, 1)
    losses = np.load(tmp_path / "out" / "step_losses.npy")
    assert losses.shape == (1,) and 0 < losses[0] <= np.float32(FLOOR)


def test_twin_diverges_on_a_non_finite_monitor_loss(tmp_path, monkeypatch):
    """C's rule: an epoch whose training or monitor loss is not finite is the last one. Every update
    loss stays finite here; only the monitor's loss is replaced by NaN."""
    weights = write_weights(tmp_path / "weights")
    write_data(tmp_path, n=16)
    for epoch in range(2):
        write_train(tmp_path, n=13, epoch=epoch)
    evaluate = train_pytorch.evaluate
    monkeypatch.setattr(train_pytorch, "evaluate", lambda *a: (math.nan, evaluate(*a)[1]))
    cfg = Config(data_dir=tmp_path / "data" / "flowers", eval_split="test", weights_dir=weights,
                 arch_path=None, root=tmp_path, dataset="flowers", scheme="full", seed=0, lr=0.01,
                 epochs=2, warmup_epochs=1, batch=4, micro_batch=4, dropout=0.0,
                 out_dir=tmp_path / "out", step_trace=False, device="cpu")
    log = train_pytorch.run(cfg)
    assert all(math.isfinite(e["train_loss"]) for e in log["epochs"])
    assert (log["final"]["diverged"], log["final"]["epochs_completed"]) == (1, 1)
