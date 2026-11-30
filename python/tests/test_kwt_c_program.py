"""The KWT-1 C program (examples/kws_kwt/train_c.c) on a tiny fixture: its log follows the shared
schema, and its same-start mode is the one examples/kws_kwt/same_start.py relies on.

Runs the binary of the `examples` preset (or $ODT_KWT_C_BINARY); build it first, since a stale
binary tests old code. Skipped when it is absent: the Python CI job does not build the examples.
The full same-start check is same_start.py, on real data."""
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

BINARY = Path(os.environ.get(
    "ODT_KWT_C_BINARY", REPO_ROOT / "build/examples/examples/kws_kwt/train_c_kws_kwt"))
pytestmark = pytest.mark.skipif(not BINARY.exists(), reason=f"{BINARY} not built")

SEED = 3
F, T = 40, 98
CLASSES = 12  # the program asserts KWT-1's 607,308 parameters at 12 classes
TRAIN = 512  # one batch, so one update per epoch
VAL = 200  # the eval rows the same-start mode writes
KNOBS = ("KWT_SEED", "KWT_MICROBATCH", "KWT_STEPS", "KWT_OUT", "KWT_SPECAUG", "KWT_RECOMPUTE_PROBS",
         "KWT_SAME_START", "KWT_SAME_START_STEPS", "KWT_SAME_START_TRACE")


@pytest.fixture(scope="module")
def data(tmp_path_factory) -> Path:
    from examples._shared.spec_augment import write_mask_stream
    from examples.kws_kwt.train_pytorch import export_init, same_start_model

    d = tmp_path_factory.mktemp("kwt_c")
    rng = np.random.default_rng(0)
    for split, rows in (("train", TRAIN), ("val", VAL), ("test", VAL)):
        np.save(d / f"{split}_x.npy", rng.standard_normal((rows, F, T)).astype(np.float32))
        np.save(d / f"{split}_y.npy", (np.arange(rows) % CLASSES).astype(np.int32))
    write_mask_stream(SEED, 2, TRAIN, T, F, d / f"masks_seed{SEED}.npy")
    model, _ = same_start_model(CLASSES, SEED)
    export_init(model, d / "init")
    return d


def _run(data: Path, out: Path, **knobs: str) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k not in KNOBS}
    env.update(KWS_DATA_DIR=str(data), KWT_SEED=str(SEED), KWT_OUT=str(out), **knobs)
    return subprocess.run([str(BINARY)], env=env, cwd=REPO_ROOT, capture_output=True, text=True)


def test_the_training_log_follows_the_shared_schema(data, tmp_path):
    from examples._shared.log_schema import EpochLog, FinalLog, TrainConfig, load_log

    r = _run(data, tmp_path, KWT_STEPS="1", KWT_SPECAUG=str(data))
    assert r.returncode == 0, r.stderr
    log = load_log(tmp_path / "c.json")
    assert (log["impl"], log["example"]) == ("c", "kws_kwt")
    for part, schema in ((log["config"], TrainConfig), (log["final"], FinalLog),
                         *((e, EpochLog) for e in log["epochs"])):
        assert set(part) <= set(schema.__annotations__), set(part) - set(schema.__annotations__)
        assert schema.__required_keys__ <= set(part), schema.__required_keys__ - set(part)
    iters = TRAIN // 512
    c = log["config"]
    assert c["num_params"] == 607_308
    assert (c["total_steps"], c["warmup_steps"]) == (320 * iters, 10 * iters)
    assert (c["batch"], c["optimizer"], c["lr_schedule"], c["spec_augment"]) == (
        512, "adamw", "warmup_cosine", 1)
    assert (c["weight_decay"], c["adam_eps"], c["label_smoothing"]) == (0.1, 1e-7, 0.1)
    assert [e["parameter_updates"] for e in log["epochs"]] == [1]
    assert log["final"]["epochs_completed"] == len(log["epochs"]) == 1


def test_evaluation_follows_the_training_micro_batch(data, tmp_path):
    # The memory runs at micro-batch 1 must measure micro-batch-1 memory: no layer may be sized
    # for a larger evaluation stack.
    r = _run(data, tmp_path, KWT_STEPS="1", KWT_MICROBATCH="1")
    assert r.returncode == 0, r.stderr
    assert "micro_batch=1 eval_micro_batch=1 " in r.stdout


def test_same_start_refuses_to_run_without_masks(data, tmp_path):
    # the check must cover the mask path the sweep trains on
    r = _run(data, tmp_path, KWT_SAME_START=str(data / "init"), KWT_SAME_START_STEPS="1")
    assert r.returncode != 0
    assert "KWT_SPECAUG" in r.stderr


def test_same_start_without_a_step_count_runs_what_epoch_0_holds(data, tmp_path):
    # The default is 100 updates or, when epoch 0 is shorter (72 on data A, 1 here), all of it.
    r = _run(data, tmp_path, KWT_SAME_START=str(data / "init"), KWT_SPECAUG=str(data),
             KWT_MICROBATCH="64")
    assert r.returncode == 0, r.stderr
    assert np.load(tmp_path / "step_losses.npy").shape == (TRAIN // 512,)


def _same_start(data: Path, out: Path, trace: bool) -> subprocess.CompletedProcess:
    return _run(data, out, KWT_SAME_START=str(data / "init"), KWT_SAME_START_STEPS="1",
                KWT_SPECAUG=str(data), KWT_MICROBATCH="64", KWT_SAME_START_TRACE="1" if trace else "0")


def test_traced_and_untraced_one_update_are_bit_equal_and_in_the_twins_layout(data, tmp_path):
    from examples.kws_kwt.same_start import c_output_files, load_c_state, traced_check
    from examples.kws_kwt.train_pytorch import c_layout, same_start_model

    plain = _same_start(data, tmp_path / "plain", trace=False)
    assert plain.returncode == 0, plain.stderr
    traced = _same_start(data, tmp_path / "traced", trace=True)
    assert traced.returncode == 0, traced.stderr
    assert not (tmp_path / "plain" / "trace").exists()
    assert any((tmp_path / "traced" / "trace").iterdir())

    check = traced_check(c_output_files(tmp_path / "plain"), c_output_files(tmp_path / "traced"))
    assert check["pass"], check

    # the state files sit on the twin's tensors one to one: one update at LR 1e-3 moves each
    # parameter by about the LR (Adam), so a tensor read against the wrong twin tensor stands out
    model, _ = same_start_model(CLASSES, SEED)
    start = [t.detach().numpy().ravel() for _, t in c_layout(model)]
    c_state = load_c_state(tmp_path / "plain" / "state", [t.size for t in start])
    assert all(np.abs(c - s).max() < 3e-3 for c, s in zip(c_state["param"], start, strict=True))
