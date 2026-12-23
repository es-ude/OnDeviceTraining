"""train_c_mbv2's training mode on the mini-arch: the log, the per-update schedule, the epoch files,
the step trace, the eval epochs and the refusals."""
import math
import re
import shutil

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from tests.fixtures_mbv2 import (  # noqa: F401  (c_binary is a fixture)
    MINI,
    MINI_CLASSES,
    c_binary,
    run_c,
    twin_logits,
    write_data,
    write_train,
    write_weights,
)

from examples._shared.log_schema import load_log  # noqa: E402  (path set by the fixtures)
from examples.mbv2_finetune.mbv2_twin import MbV2  # noqa: E402
from examples.mbv2_finetune.train_pytorch import upstream_lr  # noqa: E402

BATCH = 4
ROWS = 13  # 3 updates per epoch; row 12 is dropped
UPDATES = ROWS // BATCH
HASH_RE = re.compile(r"^epoch_file (\d+) (\S+) fnv1a64=([0-9a-f]{16})$", re.M)

# An LR that leaves every weight at its exported value (far below half a float32 ulp), so each
# loss of a run has a reference that needs no training: the PyTorch forward at those weights.
FROZEN_LR = "1e-12"


def prepare(root, epochs: int, test_rows: int = 16):
    write_data(root, n=test_rows)
    for epoch in range(epochs):
        write_train(root, n=ROWS, epoch=epoch)
    return write_weights(root / "weights")


def train(binary, root, epochs: int, out: str = "out", ok: bool = True, **env: str):
    knobs = {"MBV2_LR": "0.01", "MBV2_EPOCHS": str(epochs), "MBV2_WARMUP_EPOCHS": "1",
             "MBV2_BATCH": str(BATCH)}
    r = run_c(binary, root, root / "weights", root / out, **(knobs | env))
    if ok:
        assert r.returncode == 0, r.stderr
    return r


def split(root, stem: str) -> tuple[np.ndarray, np.ndarray]:
    d = root / "data" / "flowers"
    return np.load(d / f"{stem}.npy"), np.load(d / f"{stem}_y.npy").argmax(axis=1)


def loss_and_acc(root, x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """PyTorch's mean cross-entropy and top-1 at the exported weights."""
    logits = torch.from_numpy(twin_logits(root / "weights", x))
    return F.cross_entropy(logits, torch.from_numpy(y)).item(), \
        float(np.mean(logits.argmax(dim=1).numpy() == y))


def fnv1a64(data: bytes) -> str:
    h = 0xCBF29CE484222325
    for byte in data:
        h = ((h ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


def test_log_is_complete_and_valid(c_binary, tmp_path):
    prepare(tmp_path, epochs=3)
    train(c_binary, tmp_path, 3, MBV2_MICROBATCH="2")
    log = load_log(tmp_path / "out" / "c.json")
    assert (log["impl"], log["example"]) == ("c", "mbv2_finetune")
    cfg = log["config"]
    cfg.pop("toolchain")
    # The twin's config keys and values; `lr` is the double the twin parses from MBV2_LR.
    assert cfg == {
        "epochs": 3, "batch": BATCH, "lr": 0.01, "momentum": 0.9, "seed": 0,
        "lr_schedule": "warmup_cosine", "warmup_epochs": 1, "optimizer": "sgd",
        "weight_decay": 0.0, "micro_batch": 2, "arm": "float32", "scheme": "full",
        "dataset": "flowers",
        "num_params": sum(p.numel() for p in MbV2(MINI, MINI_CLASSES).parameters()),
    }
    epochs = log["epochs"]
    assert [e["epoch"] for e in epochs] == [0, 1, 2]
    assert [e["batch_size"] for e in epochs] == [BATCH] * 3
    assert [e["parameter_updates"] for e in epochs] == [UPDATES] * 3
    assert all(math.isfinite(e[k]) for e in epochs for k in ("train_loss", "val_loss", "wall_s"))
    # Three epochs hold no 10th, so only the last one scores the full test split.
    assert ["test_acc" in e for e in epochs] == [False, False, True]
    assert ["test_loss" in e for e in epochs] == [False, False, True]
    assert log["final"] == {"test_loss": epochs[2]["test_loss"], "test_acc": epochs[2]["test_acc"],
                            "test_auc": None, "diverged": 0, "epochs_completed": 3}


# The LR an epoch starts with is the schedule at its first update. Pins the per-update stepping,
# W and D, and that the cosine captured the base LR before the warm-up wrote 0.
@pytest.mark.parametrize("warmup", [0, 1, 2])
def test_lr_follows_the_upstream_schedule(c_binary, tmp_path, warmup):
    epochs = 4
    prepare(tmp_path, epochs)
    train(c_binary, tmp_path, epochs, MBV2_WARMUP_EPOCHS=str(warmup), MBV2_SCHEME="last2")
    log = load_log(tmp_path / "out" / "c.json")
    w, d = warmup * UPDATES, (epochs - warmup) * UPDATES
    assert [np.float32(e["lr"]) for e in log["epochs"]] == [
        np.float32(upstream_lr(e * UPDATES, w, d, 0.01)) for e in range(epochs)]
    trained = [p for p in MbV2(MINI, MINI_CLASSES, "last2").parameters() if p.requires_grad]
    assert log["config"]["num_params"] == sum(p.numel() for p in trained)
    assert log["config"]["scheme"] == "last2"


def test_full_test_split_is_scored_every_10th_epoch_and_at_the_last(c_binary, tmp_path):
    prepare(tmp_path, epochs=12)
    train(c_binary, tmp_path, 12)
    log = load_log(tmp_path / "out" / "c.json")
    assert [e["epoch"] for e in log["epochs"] if "test_acc" in e] == [9, 11]


# 301 test rows: val_* covers the first 256, test_* all of them (no batch size but 1 divides 301
# without a remainder that drop_last would lose).
def test_monitor_is_the_first_256_rows_and_test_is_all(c_binary, tmp_path):
    prepare(tmp_path, epochs=1, test_rows=301)
    train(c_binary, tmp_path, 1, MBV2_LR=FROZEN_LR, MBV2_WARMUP_EPOCHS="0")
    e = load_log(tmp_path / "out" / "c.json")["epochs"][0]
    x, y = split(tmp_path, "test")
    val_loss, val_acc = loss_and_acc(tmp_path, x[:256], y[:256])
    test_loss, test_acc = loss_and_acc(tmp_path, x, y)
    assert val_loss != pytest.approx(test_loss, rel=1e-3)  # the two row sets are told apart
    assert e["val_loss"] == pytest.approx(val_loss, rel=1e-5)
    assert e["test_loss"] == pytest.approx(test_loss, rel=1e-5)
    assert (e["val_acc"], e["test_acc"]) == pytest.approx((val_acc, test_acc), abs=1e-6)


# At frozen weights update u of epoch e must score rows [4u, 4u + 4) of epoch e's own file. The
# printed hash names the file's content, so a log shows which stream a run trained on.
def test_epoch_files_are_swapped(c_binary, tmp_path):
    prepare(tmp_path, epochs=3)
    r = train(c_binary, tmp_path, 3, MBV2_LR=FROZEN_LR, MBV2_MICROBATCH="2", MBV2_STEP_TRACE="1")
    want = []
    for epoch in range(3):
        x, y = split(tmp_path, f"train_s0_e{epoch:02d}")
        want += [loss_and_acc(tmp_path, x[i:i + BATCH], y[i:i + BATCH])[0]
                 for i in range(0, UPDATES * BATCH, BATCH)]
    np.testing.assert_allclose(np.load(tmp_path / "out" / "step_losses.npy"), want, rtol=1e-5)

    names = [f"train_s0_e{epoch:02d}.npy" for epoch in range(3)]
    assert HASH_RE.findall(r.stdout) == [
        (str(epoch), name, fnv1a64((tmp_path / "data" / "flowers" / name).read_bytes()))
        for epoch, name in enumerate(names)]


# Micro-batch 2 makes two grads calls per update: 12 calls, 6 losses.
def test_step_trace_has_one_loss_per_update(c_binary, tmp_path):
    prepare(tmp_path, epochs=2)
    train(c_binary, tmp_path, 2, MBV2_MICROBATCH="2", MBV2_STEP_TRACE="1")
    losses = np.load(tmp_path / "out" / "step_losses.npy")
    assert losses.dtype == np.float32 and losses.shape == (2 * UPDATES,)
    log = load_log(tmp_path / "out" / "c.json")
    np.testing.assert_allclose(losses.reshape(2, UPDATES).mean(axis=1),
                               [e["train_loss"] for e in log["epochs"]], rtol=1e-6)


def test_no_step_trace_unless_asked(c_binary, tmp_path):
    prepare(tmp_path, epochs=2)
    train(c_binary, tmp_path, 2)
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["c.json"]


# Both epoch files hold the same rows, so a loss that moves between the epochs comes from the
# weights alone.
@pytest.mark.parametrize("arm", ["sym8", "asym8a", "bfp"])
def test_quantized_arm_trains(c_binary, tmp_path, arm):
    prepare(tmp_path, epochs=1)
    d = tmp_path / "data" / "flowers"
    for tail in (".npy", "_y.npy"):
        shutil.copy(d / f"train_s0_e00{tail}", d / f"train_s0_e01{tail}")
    train(c_binary, tmp_path, 2, MBV2_ARM=arm, MBV2_STEP_TRACE="1")
    log = load_log(tmp_path / "out" / "c.json")
    assert (log["config"]["arm"], log["config"]["micro_batch"]) == (arm, 1)
    assert log["final"]["diverged"] == 0
    losses = np.load(tmp_path / "out" / "step_losses.npy").reshape(2, UPDATES)
    assert np.all(np.isfinite(losses))
    assert np.all(losses[0] != losses[1])


# The stochastic rounding draws under MBV2_SEED: seed 1 gets a copy of seed 0's files and head, so
# only the draws differ.
def test_seed_keys_the_stochastic_rounding(c_binary, tmp_path):
    weights = prepare(tmp_path, epochs=2)
    shutil.copytree(weights / "head_seed0", weights / "head_seed1")
    d = tmp_path / "data" / "flowers"
    for path in list(d.glob("train_s0_*")):
        shutil.copy(path, d / path.name.replace("_s0_", "_s1_"))
    traces = []
    for run, seed in enumerate(("0", "0", "1")):
        train(c_binary, tmp_path, 2, out=f"out{run}", MBV2_ARM="sym8", MBV2_SEED=seed,
              MBV2_STEP_TRACE="1")
        traces.append(np.load(tmp_path / f"out{run}" / "step_losses.npy"))
    np.testing.assert_array_equal(traces[0], traces[1])
    assert np.any(traces[0] != traces[2])


def overflow_head(weights, factor=1e38) -> None:
    """Scales the head. At 1e38 the logits overflow float32 and the first loss is non-finite."""
    head = next((weights / "head_seed0").glob("*.weight.npy"))
    np.save(head, np.load(head) * np.float32(factor))


# FLOAT32 carries a non-finite loss through the epoch. That epoch is recorded as the last one, with
# its test score, and the trace ends at the first non-finite loss, as the twin's.
def test_divergence_is_recorded(c_binary, tmp_path):
    weights = prepare(tmp_path, epochs=3)
    overflow_head(weights)
    train(c_binary, tmp_path, 3, MBV2_STEP_TRACE="1")
    log = load_log(tmp_path / "out" / "c.json")
    assert len(log["epochs"]) == 1
    assert not math.isfinite(log["epochs"][0]["train_loss"])
    assert "test_acc" in log["epochs"][0]
    assert (log["final"]["diverged"], log["final"]["epochs_completed"]) == (1, 1)
    losses = np.load(tmp_path / "out" / "step_losses.npy")
    assert losses.shape == (1,) and not np.isfinite(losses[0])


# A quantized arm cannot carry a NaN gradient: the library stops in the backward, before the epoch
# is logged. The error text (on stdout) names the cause; the NaN's bits and sign differ between
# CPUs, so they are not part of it. sym8 and asym8a stop without a non-finite loss when a scale
# leaves the float range first (the 1e25 head).
CE_LINE = "crossEntropyForward: non-finite softmax output"


@pytest.mark.parametrize("arm, head_factor, messages", [
    ("sym8", 1e38, [CE_LINE, "are not a positive normal float"]),
    ("asym8a", 1e38, [CE_LINE, "are not a positive normal float"]),
    ("bfp", 1e38, [CE_LINE, "convertFloatTensorToBfpTensor: non-finite input value"]),
    ("sym8", 1e25, ["DYADIC_SCALE", "is outside the admissible range"]),
    ("asym8a", 1e25, ["DYADIC_SCALE", "is outside the admissible range"]),
])
def test_diverged_quantized_arm_stops_in_the_library(c_binary, tmp_path, arm, head_factor,
                                                     messages):
    weights = prepare(tmp_path, epochs=2)
    overflow_head(weights, head_factor)
    r = train(c_binary, tmp_path, 2, ok=False, MBV2_ARM=arm)
    assert r.returncode == 1
    for message in messages:
        assert message in r.stdout
    with pytest.raises(ValueError):  # json.JSONDecodeError: the log is cut off
        load_log(tmp_path / "out" / "c.json")


# batch 4 is divisible by 4, so only the arm rule can refuse.
@pytest.mark.parametrize("arm", ["sym8", "asym8a", "bfp"])
def test_quantized_arm_runs_at_microbatch_1_only(c_binary, tmp_path, arm):
    prepare(tmp_path, epochs=2)
    r = train(c_binary, tmp_path, 2, ok=False, MBV2_ARM=arm, MBV2_MICROBATCH="4")
    assert r.returncode == 1
    assert "MBV2_MICROBATCH=4" in r.stderr and "micro-batch 1" in r.stderr


@pytest.mark.parametrize("env, message", [
    ({"MBV2_LR": ""}, "MBV2_LR is required"),
    ({"MBV2_LR": "0"}, "MBV2_LR=0: must be > 0"),
    ({"MBV2_WARMUP_EPOCHS": "2"}, "MBV2_WARMUP_EPOCHS=2 must be below MBV2_EPOCHS=2"),
    ({"MBV2_MICROBATCH": "3"}, "MBV2_MICROBATCH=3 must divide MBV2_BATCH=4"),
    ({"MBV2_BATCH": "14"}, "fewer than one batch"),
])
def test_refuses(c_binary, tmp_path, env, message):
    prepare(tmp_path, epochs=2)
    r = train(c_binary, tmp_path, 2, ok=False, **env)
    assert r.returncode == 1
    assert message in r.stderr


# Epoch 0's row count fixes the LR schedule and the loader's index array, so a later file must match
# it. 9 rows would still train (2 updates), with the schedule lagging; 17 would read past the array.
@pytest.mark.parametrize("rows", [ROWS - BATCH, ROWS + BATCH])
def test_refuses_an_epoch_file_with_another_row_count(c_binary, tmp_path, rows):
    prepare(tmp_path, epochs=2)
    write_train(tmp_path, n=rows, epoch=1)
    r = train(c_binary, tmp_path, 2, ok=False)
    assert r.returncode == 1
    assert f"train_s0_e01.npy holds {rows} rows, epoch 0's file {ROWS}" in r.stderr
