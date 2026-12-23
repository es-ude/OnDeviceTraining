"""The dilated TCN C program (examples/har_tcn/train_c.c): its graph, counts, plan and training run.

Runs the binary of the `examples` preset (or $ODT_TCN_C_BINARY); build it first, since a stale
binary tests old code. Skipped when it is absent: the Python CI job does not build the examples.
DRY_PLAN needs no data; the training runs read a tiny random data dir. The memory tests run the
`examples_memprofile` binary and skip without it."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from examples._shared.log_schema import EpochLog, FinalLog, TrainConfig, load_log  # noqa: E402
from examples.har_tcn import train_pytorch as twin  # noqa: E402
from examples.kws_tcresnet8.same_start import (  # noqa: E402
    c_output_files, load_c_decisions, match_decisions, traced_check)

BINARY = Path(os.environ.get(
    "ODT_TCN_C_BINARY", REPO_ROOT / "build/examples/examples/har_tcn/train_c_har_tcn"))
MEM_BINARY = REPO_ROOT / "build/examples_memprofile/examples/har_tcn/train_c_har_tcn"
pytestmark = pytest.mark.skipif(not BINARY.exists(), reason=f"{BINARY} not built")

KNOBS = ("TCN_ARM", "TCN_NORM", "TCN_MICROBATCH", "TCN_SEED", "TCN_EPOCHS", "TCN_DROPOUT",
         "TCN_OUT", "TCN_DATA_DIR", "TCN_SAME_START", "TCN_SAME_START_STEPS",
         "TCN_SAME_START_TRACE", "REMAT_STORAGE", "REMAT_PLAN", "REMAT_BUDGET_B", "DRY_PLAN",
         "DUMP_PROBLEM")
PREPARE = "uv run examples/har_classifier/prepare_data.py"
MEMORY_KEYS = {"dataset_b", "loader_index_b", "heap_peak_b", "train_heap_peak_b", "params_b",
               "grads_b", "optstate_analytic_b", "activations_peak_b", "wires_peak_b", "arena_b",
               "scratch_b"}


def _run(binary: Path = BINARY, **knobs: str) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k not in KNOBS}
    env.update(knobs)
    return subprocess.run([str(binary)], env=env, cwd=REPO_ROOT, capture_output=True, text=True)


def _write_data(d: Path, train_len: int = 128, rows: tuple[int, int, int] = (128, 64, 64)) -> Path:
    """Random windows: [rows[0], 9, train_len] train, [rows[1], 9, 128] val, [rows[2], 9, 128]
    test, int32 labels 0..5."""
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for split, n, length in zip(("train", "val", "test"), rows, (train_len, 128, 128)):
        np.save(d / f"{split}_x.npy", rng.standard_normal((n, 9, length)).astype(np.float32))
        np.save(d / f"{split}_y.npy", rng.integers(0, 6, n).astype(np.int32))
    return d


@pytest.fixture(scope="module")
def data(tmp_path_factory) -> Path:
    return _write_data(tmp_path_factory.mktemp("har_tcn_c"))


def _train(data: Path, out: Path, binary: Path = BINARY,
           **knobs: str) -> subprocess.CompletedProcess:
    return _run(binary, TCN_DATA_DIR=str(data), TCN_OUT=str(out), **knobs)


@pytest.mark.parametrize(("norm", "arm", "params", "layers"), [
    ("none", "fp32", 29350, 44),
    ("gln", "fp32", 29990, 54),
    ("none", "sym8", 29350, 44),
    ("wn", "sym8", 29670, 44),
    ("gln", "bfp8", 29990, 55),
])
def test_dry_plan_reports_the_model(norm, arm, params, layers):
    r = _run(DRY_PLAN="1", REMAT_STORAGE="arena", REMAT_PLAN="liveness", TCN_MICROBATCH="1",
             TCN_NORM=norm, TCN_ARM=arm)
    assert r.returncode == 0, r.stderr
    lines = r.stdout.splitlines()
    assert f"MODEL example=har_tcn norm={norm} arm={arm} params={params} layers={layers}" in lines
    assert any(line.startswith("DRY_PLAN example=har_tcn") for line in lines), r.stdout


def test_training_an_8bit_arm_exits():
    r = _run(TCN_ARM="sym8")
    assert r.returncode == 1
    assert "TCN_ARM=sym8: 8-bit training is not supported yet; only DRY_PLAN runs" in r.stderr


def test_norm_bn_is_refused():
    r = _run(TCN_NORM="bn")
    assert r.returncode == 1
    assert "TCN_NORM=bn: the BatchNorm arm needs quantized BatchNorm1d" in r.stderr


@pytest.mark.parametrize("norm", ["none", "wn", "gln"])
def test_one_epoch_writes_a_complete_log(data, tmp_path, norm):
    r = _train(data, tmp_path, TCN_NORM=norm, TCN_EPOCHS="1", TCN_MICROBATCH="64")
    assert r.returncode == 0, r.stderr
    log = load_log(tmp_path / "c.json")
    assert (log["impl"], log["example"]) == ("c", "har_tcn")
    for part, schema in ((log["config"], TrainConfig), (log["final"], FinalLog),
                         *((e, EpochLog) for e in log["epochs"])):
        assert set(part) <= set(schema.__annotations__), set(part) - set(schema.__annotations__)
        assert schema.__required_keys__ <= set(part), schema.__required_keys__ - set(part)
    # the twin's recipe, as the twin logs it, plus the C program's own keys
    twin_config = {
        "epochs": 1, "batch": twin.BATCH, "lr": twin.BASE_LR, "seed": 0, "optimizer": "adamw",
        "weight_decay": twin.WEIGHT_DECAY, "lr_schedule": "step", "step_size": twin.STEP_SIZE,
        "gamma": twin.LR_GAMMA, "adam_beta1": twin.ADAM_BETAS[0], "adam_beta2": twin.ADAM_BETAS[1],
        "adam_eps": twin.ADAM_EPS, "norm": norm, "dropout": twin.DROPOUT_P,
        "num_params": twin.NUM_PARAMS[norm]}
    config = dict(log["config"])
    assert config.pop("toolchain")
    assert config == {**twin_config, "arm": "fp32", "micro_batch": 64}
    assert len(log["epochs"]) == 1
    assert log["epochs"][0]["parameter_updates"] == 2
    assert 0 <= log["final"]["test_acc"] <= 1


def test_missing_data_names_the_prepare_command(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    r = _train(empty, tmp_path / "out", TCN_EPOCHS="1")
    assert r.returncode == 1
    assert "train_x.npy" in r.stderr and PREPARE in r.stderr, r.stderr


def test_wrong_sample_shape_is_refused(tmp_path):
    r = _train(_write_data(tmp_path / "data", train_len=64), tmp_path / "out", TCN_EPOCHS="1")
    assert r.returncode == 1
    assert "expected [N, 9, 128]" in r.stderr, r.stderr


def test_micro_batch_must_divide_the_batch(data, tmp_path):
    r = _train(data, tmp_path, TCN_EPOCHS="1", TCN_MICROBATCH="48")
    assert r.returncode == 1
    assert "TCN_MICROBATCH=48: the micro-batch must divide the batch of 64" in r.stderr


@pytest.fixture(scope="module")
def same_start(tmp_path_factory) -> tuple[Path, Path]:
    """One training batch, the 200 val rows the same-start mode evaluates, and a wn start."""
    d = _write_data(tmp_path_factory.mktemp("har_tcn_same_start"), rows=(64, 200, 64))
    torch.manual_seed(0)
    twin.export_init(twin.Tcn("wn", dropout=0.0), d / "init")
    return d, d / "init"


def _same_start(data: Path, init: Path, out: Path, **knobs: str) -> subprocess.CompletedProcess:
    return _train(data, out, TCN_NORM="wn", TCN_SAME_START=str(init), **knobs)


def test_same_start_one_update_runs(same_start, tmp_path):
    data, init = same_start
    r = _same_start(data, init, tmp_path, TCN_SAME_START_STEPS="1")
    assert r.returncode == 0, r.stderr
    layout = twin.c_layout(twin.Tcn("wn"))
    state = tmp_path / "state"
    for prefix in ("param", "exp_avg", "exp_avg_sq"):
        files = sorted(state.glob(f"{prefix}[0-9]*.npy"))
        assert [f.name for f in files] == [f"{prefix}{i:02d}.npy" for i in range(len(layout))]
        assert [np.load(f).size for f in files] == [t.numel() for _, t in layout], prefix
    # Adam's first update moves each value by at most the LR: every tensor sits that close to the
    # file it was loaded from (one left at C's own init would not), and the update did happen
    moved = []
    for i, (name, _) in enumerate(layout):
        start = np.load(init / f"{name}.npy").ravel()
        delta = np.abs(np.load(state / f"param{i:02d}.npy") - start).max()
        assert delta <= twin.BASE_LR + 1e-6, (name, delta)
        moved.append(delta > 0)
    assert all(moved)
    # the update's loss is the twin's from the same start: same batch, Dropout off
    model, opt = twin.same_start_model("wn", 0)
    x, y = twin.load_split(data, "train")
    loss_t32 = twin.same_start_train(model, opt, x, y, 0, 1)[0]
    loss_c = np.load(tmp_path / "step_losses.npy")
    assert loss_c.shape == (1,)
    assert abs(loss_c[0] - loss_t32) <= 1e-4 * loss_t32, (loss_c[0], loss_t32)
    assert np.load(tmp_path / "val_probs.npy").shape == (200, twin.NUM_CLASSES)


def test_same_start_reports_a_missing_file(same_start, tmp_path):
    data, init = same_start
    partial = tmp_path / "init"
    shutil.copytree(init, partial)
    (partial / "level0.conv1.g.npy").unlink()
    r = _same_start(data, partial, tmp_path / "out", TCN_SAME_START_STEPS="1")
    assert r.returncode == 1
    assert str(partial / "level0.conv1.g.npy") in r.stderr, r.stderr


def test_same_start_trace_writes_the_relu_decisions(same_start, tmp_path):
    """The traced run writes every ReLU's output under the twin's ReLU names and shapes, and its
    other outputs are bit-equal to the untraced run's."""
    data, init = same_start
    for name, trace in (("plain", "0"), ("traced", "1")):
        r = _same_start(data, init, tmp_path / name, TCN_SAME_START_STEPS="1",
                        TCN_SAME_START_TRACE=trace)
        assert r.returncode == 0, r.stderr
    assert not (tmp_path / "plain" / "relu").exists()
    relus = twin.Tcn("wn").relu_layers()
    on = match_decisions(load_c_decisions(tmp_path / "traced" / "relu"), [n for n, _ in relus],
                         [(64, 32, 128)] * len(relus))
    assert len(on) == 15
    check = traced_check(c_output_files(tmp_path / "plain"), c_output_files(tmp_path / "traced"))
    assert check["pass"], check


@pytest.mark.parametrize(("knobs", "message"), [
    ({"TCN_MICROBATCH": "32"}, "TCN_MICROBATCH=32: a same-start run needs micro-batch = batch = 64"),
    ({"TCN_SAME_START_TRACE": "1"}, "TCN_SAME_START_TRACE=1 traces the one update"),
])
def test_same_start_refuses_knobs_it_cannot_honour(same_start, tmp_path, knobs, message):
    data, init = same_start
    r = _same_start(data, init, tmp_path, **knobs)
    assert r.returncode == 1
    assert message in r.stderr, r.stderr


@pytest.mark.skipif(not MEM_BINARY.exists(), reason=f"{MEM_BINARY} not built")
@pytest.mark.parametrize(("norm", "params_b", "optstate_b"), [
    ("none", 117_400, 234_800),  # 29,350 FLOAT32 parameters; Adam's m and v
    ("wn", 232_728, 237_360),  # (29,670 + the 28,512 values of w) x 4; m and v of the 29,670
])
def test_memory_keys(data, tmp_path, norm, params_b, optstate_b):
    r = _train(data, tmp_path, MEM_BINARY, TCN_NORM=norm, REMAT_STORAGE="arena",
               REMAT_PLAN="store_all", TCN_MICROBATCH="1", TCN_EPOCHS="1")
    assert r.returncode == 0, r.stderr
    memory = load_log(tmp_path / "c.json")["memory"]
    assert set(memory) == MEMORY_KEYS
    assert (memory["params_b"], memory["grads_b"], memory["optstate_analytic_b"]) == (
        params_b, params_b, optstate_b)


@pytest.mark.skipif(not MEM_BINARY.exists(), reason=f"{MEM_BINARY} not built")
def test_training_memory_does_not_grow_with_the_dataset(data, tmp_path):
    """train_heap_peak_b is the training memory, which leaves out everything dataset-proportional:
    more samples in every split must leave it unchanged."""
    bigger = _write_data(tmp_path / "bigger", rows=(192, 96, 96))
    peaks = []
    for d in (data, bigger):
        out = tmp_path / "out" / d.name
        r = _train(d, out, MEM_BINARY, REMAT_STORAGE="arena", REMAT_PLAN="store_all",
                   TCN_MICROBATCH="1", TCN_EPOCHS="1")
        assert r.returncode == 0, r.stderr
        peaks.append(load_log(out / "c.json")["memory"]["train_heap_peak_b"])
    assert peaks[0] == peaks[1]
