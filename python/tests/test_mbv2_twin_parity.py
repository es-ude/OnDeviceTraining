"""The C trainer and its PyTorch twin run the same training: one LR schedule, and the same loss at
every update of a mini run. Neither side is the reference; a gap means that one of them drifted."""
import importlib.util
import math
import os
import subprocess
import sys

import numpy as np
import pytest

from tests.fixtures_mbv2 import (  # noqa: F401  (c_binary is a fixture)
    REPO_ROOT,
    c_binary,
    run_c,
    write_constant_head,
    write_data,
    write_train,
    write_weights,
)

from examples._shared.log_schema import load_log  # noqa: E402  (path set by the fixtures)
from examples.mbv2_finetune.train_pytorch import upstream_lr  # noqa: E402

TWIN = REPO_ROOT / "examples" / "mbv2_finetune" / "train_pytorch.py"

EPOCHS = 3
ROWS = 13  # at batch 4: 3 updates per epoch, row 12 is dropped
BATCH = 4
UPDATES = EPOCHS * (ROWS // BATCH)


def test_lambda_lr_matches_c_golds():
    """The twin's schedule at the steps UnitTestLrScheduler pins for C, against the same golds."""
    path = REPO_ROOT / "test/unit/optimizer/generate_expected_lr_scheduler.py"
    spec = importlib.util.spec_from_file_location("generate_expected_lr_scheduler", path)
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    got = [upstream_lr(t, gen.UPSTREAM_W, gen.UPSTREAM_D, gen.UPSTREAM_BASE)
           for t in gen.UPSTREAM_STEPS]
    assert got == gen.upstream_warmup_cosine_golds()


def train_both(binary, root, weights, **env: str) -> None:
    """C into root/c and the twin into root/twin, on the same files; env overrides the knobs."""
    # The micro-batch default differs between the two, so it is set.
    knobs = {"MBV2_LR": "0.01", "MBV2_EPOCHS": str(EPOCHS), "MBV2_WARMUP_EPOCHS": "1",
             "MBV2_BATCH": str(BATCH), "MBV2_MICROBATCH": str(BATCH), "MBV2_DROPOUT": "0",
             "MBV2_ARM": "float32", "MBV2_STEP_TRACE": "1"} | env
    c = run_c(binary, root, weights, root / "c", **knobs)
    assert c.returncode == 0, c.stderr
    env = {k: v for k, v in os.environ.items() if not k.startswith("MBV2_")}
    env.update(knobs, MBV2_ROOT=str(root), MBV2_DATA="flowers", MBV2_WEIGHTS=str(weights),
               MBV2_OUT=str(root / "twin"))
    twin = subprocess.run([sys.executable, str(TWIN)], env=env, capture_output=True, text=True,
                          timeout=600)
    assert twin.returncode == 0, twin.stderr


def step_losses(binary, root, scheme: str) -> tuple[np.ndarray, np.ndarray]:
    """The per-update losses of C and of the twin, on the same files."""
    write_data(root)
    for epoch in range(EPOCHS):
        write_train(root, n=ROWS, epoch=epoch)
    train_both(binary, root, write_weights(root / "weights"), MBV2_SCHEME=scheme)
    return np.load(root / "c" / "step_losses.npy"), np.load(root / "twin" / "step_losses.npy")


# Epoch 0 ramps the LR from 0, epochs 1 and 2 follow the cosine, so each update has its own LR.
@pytest.mark.parametrize("scheme", ["full", "last2"])
def test_c_and_twin_losses_match_on_mini_run(c_binary, tmp_path, scheme):
    c, twin = step_losses(c_binary, tmp_path, scheme)
    assert c.shape == twin.shape == (UPDATES,)
    assert np.all(np.isfinite(c)) and np.all(np.isfinite(twin))
    gap = np.abs(c - twin) / np.abs(twin)
    bad = np.flatnonzero(gap > 1e-4)
    assert bad.size == 0, f"first gap at update {bad[0]}; relative gaps {gap}"


def test_a_confident_wrong_prediction_has_the_same_logged_loss(c_binary, tmp_path):
    """The head gives every image the logits [50, 45, 0, 0, 0], at an LR that moves no weight. A
    sample of class 0 or 1 has an ordinary loss; one of classes 2 to 4 has p = 2e-22, a raw loss of
    50, and is logged at the limit -log(1e-7) on both sides: in every batch, and in the scores of
    the monitor rows and of the test split."""
    write_data(tmp_path)
    write_train(tmp_path, n=ROWS)
    weights = write_weights(tmp_path / "weights")
    write_constant_head(weights, [50, 45, 0, 0, 0])
    train_both(c_binary, tmp_path, weights, MBV2_LR="1e-12", MBV2_EPOCHS="1",
               MBV2_WARMUP_EPOCHS="0", MBV2_SCHEME="full")

    floor = -math.log(np.float32(1e-7))
    of_class = np.array([math.log1p(math.exp(-5)), 5 + math.log1p(math.exp(-5)), floor, floor, floor])
    d = tmp_path / "data" / "flowers"
    train = of_class[np.load(d / "train_s0_e00_y.npy").argmax(axis=1)]
    test = of_class[np.load(d / "test_y.npy").argmax(axis=1)]
    batches = train[:ROWS // BATCH * BATCH].reshape(-1, BATCH)
    assert np.any((batches == floor).any(axis=1) & (batches != floor).any(axis=1))
    for side, name in (("c", "c.json"), ("twin", "pytorch.json")):
        losses = np.load(tmp_path / side / "step_losses.npy")
        np.testing.assert_allclose(losses, batches.mean(axis=1), rtol=1e-5, err_msg=side)
        epoch = load_log(tmp_path / side / name)["epochs"][0]
        assert (epoch["train_loss"], epoch["val_loss"], epoch["test_loss"]) == pytest.approx(
            (batches.mean(), test.mean(), test.mean()), rel=1e-5), side
