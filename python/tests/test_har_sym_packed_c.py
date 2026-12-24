"""The packed SYM/ASYM HAR trainer (examples/har_classifier/train_c_sym_packed.c): its env
contract, gates, CONFIG line, JSON log and memory report.

Runs the binary of the `examples` preset; build it first, since a stale binary tests old code.
Skipped when it is absent: the Python CI job does not build the examples. The memory test runs the
`examples_memprofile` binary and skips without it. Every run reads a tiny random data dir through
an absolute HAR_DATA_DIR and runs with cwd = a tmp dir, so nothing is written into the repository.
"""
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from examples._shared.log_schema import load_log  # noqa: E402

BINARY = REPO_ROOT / "build/examples/examples/har_classifier/train_c_sym_packed"
MEM_BINARY = REPO_ROOT / "build/examples_memprofile/examples/har_classifier/train_c_sym_packed"
pytestmark = pytest.mark.skipif(not BINARY.exists(), reason=f"{BINARY} not built")

# The CONFIG line is machine-read: its keys and their order are a contract.
CONFIG_KEYS = ["pack_dtype", "sym_bits", "group_mode", "pack_a", "pack_g", "pack_s",
               "sym_rounding", "epochs", "seed", "lr", "momentum", "train_rows",
               "steps_per_epoch", "test_rows"]
GATES = ("PARAM", "GRAD", "STATE", "WIRE", "INITIAL_LOSS")
# Train 200 rows at batch 64 = 3 steps per epoch (the loader drops the last partial batch).
ROWS = {"train": 200, "val": 64, "test": 64}
PACKINGS = {"pAGS": {"PACK_A": "1", "PACK_G": "1", "PACK_S": "1"},
            "pA": {"PACK_A": "1", "PACK_G": "0", "PACK_S": "0"}}


def _write_data(d: Path) -> Path:
    """Inputs scaled by 0.1 keep the untrained model near-uniform, so the initial-loss gate (loss
    near ln 6) holds."""
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for split, n in ROWS.items():
        np.save(d / f"{split}_x.npy", (0.1 * rng.standard_normal((n, 9, 128))).astype(np.float32))
        np.save(d / f"{split}_y.npy", rng.integers(0, 6, n).astype(np.int32))
    return d


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory) -> Path:
    return _write_data(tmp_path_factory.mktemp("har_sym_packed") / "data")


def _run(cwd: Path, data: Path, binary: Path = BINARY, **knobs: str) -> subprocess.CompletedProcess:
    """Only PATH survives from the caller's environment: a knob exported in the shell would
    otherwise change the run."""
    env = {"PATH": os.environ.get("PATH", ""), "HAR_DATA_DIR": str(data), "EPOCHS": "1",
           "LOG_PATH": str(cwd / "run.json")}
    env.update(knobs)
    return subprocess.run([str(binary)], env=env, cwd=cwd, capture_output=True, text=True,
                          timeout=600)


def _config_line(stdout: str) -> list[tuple[str, str]]:
    lines = [line for line in stdout.splitlines() if line.startswith("CONFIG ")]
    assert len(lines) == 1, lines
    return [tuple(token.split("=", 1)) for token in lines[0].split()[1:]]


def _gate_line(stdout: str, gate: str) -> str:
    lines = [line for line in stdout.splitlines() if line.startswith(f"GATES PASS: {gate} ")]
    assert len(lines) == 1, (gate, stdout)
    return lines[0]


@pytest.mark.parametrize("rounding", ["sr", "det", "half_even"])
@pytest.mark.parametrize("packing", PACKINGS)
@pytest.mark.parametrize("dtype", ["sym", "asym"])
def test_packed_configs_pass_gates(dtype, packing, rounding, data_dir, tmp_path):
    knobs = {"PACK_DTYPE": dtype, "SYM_BITS": "8", "SYM_ROUNDING": rounding, "EPOCHS": "2",
             "LOG_CODE_MOVEMENT": "1", **PACKINGS[packing]}
    r = _run(tmp_path, data_dir, **knobs)
    assert r.returncode == 0, r.stdout + r.stderr
    for gate in GATES:
        _gate_line(r.stdout, gate)
    stored = f"{dtype}@8 per-tensor"
    grads = stored if knobs["PACK_G"] == "1" else "FLOAT32"
    state = stored if knobs["PACK_S"] == "1" else "FLOAT32"
    assert f"grads={grads} " in _gate_line(r.stdout, "GRAD")
    assert f"state={state} " in _gate_line(r.stdout, "STATE")

    pairs = _config_line(r.stdout)
    assert [k for k, _ in pairs] == CONFIG_KEYS
    config = dict(pairs)
    assert (config["pack_dtype"], config["sym_bits"], config["group_mode"]) == (dtype, "8",
                                                                               "channel")
    assert (config["pack_a"], config["pack_g"], config["pack_s"]) == (
        knobs["PACK_A"], knobs["PACK_G"], knobs["PACK_S"])
    assert config["sym_rounding"] == rounding
    assert (config["train_rows"], config["steps_per_epoch"], config["test_rows"]) == (
        "200", "3", "64")
    assert re.fullmatch(r"\d+\.\d{6}", config["lr"])
    assert re.fullmatch(r"\d+\.\d{6}", config["momentum"])

    log = load_log(tmp_path / "run.json")
    assert log["impl"] == "c-sym-packed"
    logged = log["config"]
    assert (logged["pack_dtype"], logged["sym_bits"], logged["group_mode"]) == (dtype, 8,
                                                                               "channel")
    assert (logged["pack_a"], logged["pack_g"], logged["pack_s"]) == tuple(
        int(knobs[k]) for k in ("PACK_A", "PACK_G", "PACK_S"))
    assert logged["sym_rounding"] == rounding and logged["batch"] == 64
    assert (logged["train_rows"], logged["steps_per_epoch"], logged["test_rows"]) == (200, 3, 64)
    assert logged["no_val"] == 0
    assert [e["epoch"] for e in log["epochs"]] == [0, 1]
    assert log["epochs"][0]["codes_changed_frac"] == -1.0
    assert 0.0 <= log["epochs"][1]["codes_changed_frac"] <= 1.0
    assert all(math.isfinite(e["val_loss"]) for e in log["epochs"])
    assert 0.0 <= log["final"]["test_acc"] <= 1.0
    assert log["final"]["test_auc"] is None


def test_pack_s_without_pack_g_runs(data_dir, tmp_path):
    """A packed momentum state on FLOAT32 grads is a valid runtime combination (the two-op SGD
    path), so the env must not reject it."""
    r = _run(tmp_path, data_dir, PACK_DTYPE="sym", PACK_A="1", PACK_G="0", PACK_S="1")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "grads=FLOAT32 " in _gate_line(r.stdout, "GRAD")
    assert "state=sym@8 per-tensor " in _gate_line(r.stdout, "STATE")


# (PACK_DTYPE, SYM_BITS): each edge of the accepted range plus the widths in between.
EDGES = [("sym", "2"), ("sym", "6"), ("sym", "10"), ("sym", "12"),
         ("asym", "1"), ("asym", "2"), ("asym", "6"), ("asym", "10"), ("asym", "12")]
# The edges the env rejects with a reason, because the runtime cannot run them: the grouped
# SYM_INT32 GEMM kernels check per-channel ASYM weights with the SYM grid rule (2 bits and up).
EDGE_REJECTIONS: dict[tuple[str, str, str], str] = {
    ("asym", "1", pack_a): "per-channel ASYM weights" for pack_a in ("0", "1")}


@pytest.mark.parametrize("pack_a", ["1", "0"])
@pytest.mark.parametrize("dtype,bits", EDGES)
def test_sym_bits_edges(dtype, bits, pack_a, data_dir, tmp_path):
    r = _run(tmp_path, data_dir, PACK_DTYPE=dtype, SYM_BITS=bits, PACK_A=pack_a)
    reason = EDGE_REJECTIONS.get((dtype, bits, pack_a))
    if reason is None:
        assert r.returncode == 0, r.stdout + r.stderr
        assert dict(_config_line(r.stdout))["sym_bits"] == bits
        for gate in GATES:
            _gate_line(r.stdout, gate)
    else:
        assert r.returncode == 1, r.stdout + r.stderr
        assert reason in r.stderr


@pytest.mark.parametrize("val_files", ["missing", "garbage"])
def test_no_val_never_touches_val_files(val_files, data_dir, tmp_path):
    """Garbage val files would stop any loader that opened them, so a clean exit proves NO_VAL
    never opens them."""
    data = tmp_path / "data"
    shutil.copytree(data_dir, data)
    for xy in ("x", "y"):
        path = data / f"val_{xy}.npy"
        path.unlink()
        if val_files == "garbage":
            path.write_bytes(b"not an npy file")
    r = _run(tmp_path, data, NO_VAL="1", EPOCHS="2", LOG_CODE_MOVEMENT="1")
    assert r.returncode == 0, r.stdout + r.stderr
    _gate_line(r.stdout, "INITIAL_LOSS")
    log = load_log(tmp_path / "run.json")
    assert log["config"]["no_val"] == 1
    assert len(log["epochs"]) == 2
    assert all(e["val_loss"] is None and e["val_acc"] is None for e in log["epochs"])
    assert "val_loss=" not in r.stdout


@pytest.mark.parametrize("knob,value", [
    ("PACK_DTYPE", "int8"),
    ("SYM_BITS", "13"),
    ("SYM_BITS", "1"),  # sym (the default dtype) has no 1-bit grid
    ("SYM_BITS", "8x"),
    ("GROUP_MODE", "tensor"),
    ("PACK_A", "2"),
    ("PACK_G", "yes"),
    ("PACK_S", "-1"),
    ("SYM_ROUNDING", "up"),
    ("BATCH_SIZE", "32"),
    ("MICRO_BATCH", "2"),
    ("RESHUFFLE", "1"),
    ("LR_SCHEDULE", "cosine"),
    ("MOMENTUM", "0"),
    ("MOMENTUM", "nan"),
    ("LR", "abc"),
    ("LR", "0.01x"),
    ("LR", "-0.01"),
    ("SEED", "-1"),
    ("EPOCHS", "-1"),
    ("LOG_CODE_MOVEMENT", "2"),
    ("MFOLD", "a"),
])
def test_env_fails_closed(knob, value, data_dir, tmp_path):
    r = _run(tmp_path, data_dir, **{knob: value})
    assert r.returncode == 1, r.stdout + r.stderr
    assert knob in r.stderr, r.stderr
    assert not (tmp_path / "run.json").exists(), "a rejected run must not start a log"


def test_fixed_and_foreign_knobs(data_dir, tmp_path):
    """The fixed knobs at their fixed value run; train_c_sym's own knobs are ignored with a WARN
    instead of silently changing nothing."""
    foreign = ("WEIGHT_DTYPE", "SYM_WIRES", "SYM_BWD", "GROUP_SIZE", "ODTS_ROUNDTRIP", "LR_MIN")
    r = _run(tmp_path, data_dir, BATCH_SIZE="64", MICRO_BATCH="1", RESHUFFLE="0",
             LR_SCHEDULE="none", **{k: "1" for k in foreign})
    assert r.returncode == 0, r.stdout + r.stderr
    for knob in foreign:
        assert f"WARN: {knob} is ignored by train_c_sym_packed" in r.stderr


def test_zero_epochs_trains_nothing(data_dir, tmp_path):
    """EPOCHS=0 is accepted: the build-time gates still run, no step runs (so no WIRE gate), and
    the log is complete with an empty epoch list."""
    r = _run(tmp_path, data_dir, EPOCHS="0")
    assert r.returncode == 0, r.stdout + r.stderr
    for gate in ("PARAM", "GRAD", "STATE", "INITIAL_LOSS"):
        _gate_line(r.stdout, gate)
    assert "GATES PASS: WIRE" not in r.stdout
    log = load_log(tmp_path / "run.json")
    assert log["epochs"] == [] and 0.0 <= log["final"]["test_acc"] <= 1.0


def test_divergence_fails_loud(data_dir, tmp_path):
    """A diverging run stops with a non-zero exit and a named reason (a scale outside the dyadic
    range or a non-finite loss), never a signal and never a clean exit."""
    r = _run(tmp_path, data_dir, LR="1e30", EPOCHS="2")
    assert r.returncode > 0, r.stdout + r.stderr
    assert re.search(r"odtScale|underflow|non-finite", r.stdout + r.stderr), r.stdout + r.stderr


@pytest.mark.skipif(not MEM_BINARY.exists(), reason=f"{MEM_BINARY} not built")
@pytest.mark.parametrize("dtype,packing", [("sym", "pAGS"), ("asym", "pAGS"), ("sym", "pA")])
def test_memory_block_keys(dtype, packing, data_dir, tmp_path):
    r = _run(tmp_path, data_dir, binary=MEM_BINARY, PACK_DTYPE=dtype, **PACKINGS[packing])
    assert r.returncode == 0, r.stdout + r.stderr
    memory = json.loads((tmp_path / "run.json").read_text())["memory"]
    for key in ("optstate_b", "optstate_analytic_b", "grad_overhead_b", "optstate_overhead_b",
                "group_overhead_b", "stack_peak_b", "sym_bits", "storage_dtype"):
        assert key in memory, key
    assert (memory["storage_dtype"], memory["sym_bits"]) == (dtype, 8)
    assert memory["group_overhead_b"] > 0
    if packing == "pAGS":
        assert memory["grad_overhead_b"] > 0 and memory["optstate_overhead_b"] > 0
    else:
        assert memory["grad_overhead_b"] == 0 and memory["optstate_overhead_b"] == 0


# MFOLD=b: the momentum lives in the grad buffer, the state is freed (PACK_S=0 required).
FOLDED_STATE = "GATES PASS: STATE state=folded (no momentum state) "


def _freed_state_bytes(stdout: str) -> int:
    lines = [line for line in stdout.splitlines() if line.startswith("MFOLD=b freed_state_bytes=")]
    assert len(lines) == 1, stdout
    return int(lines[0].split("=")[-1])


@pytest.mark.parametrize("rounding", ["sr", "det"])
@pytest.mark.parametrize("dtype", ["sym", "asym"])
def test_mfold_b_packed_grads(dtype, rounding, data_dir, tmp_path):
    r = _run(tmp_path, data_dir, PACK_DTYPE=dtype, SYM_BITS="8", PACK_A="1", PACK_G="1",
             PACK_S="0", MFOLD="b", SYM_ROUNDING=rounding, EPOCHS="2")
    assert r.returncode == 0, r.stdout + r.stderr
    for gate in GATES:
        _gate_line(r.stdout, gate)
    assert _gate_line(r.stdout, "STATE").startswith(FOLDED_STATE + f"write_back={rounding}")
    assert f"grads={dtype}@8 per-tensor " in _gate_line(r.stdout, "GRAD")
    assert _freed_state_bytes(r.stdout) > 0
    pairs = _config_line(r.stdout)
    assert [k for k, _ in pairs] == CONFIG_KEYS + ["mfold"]
    assert dict(pairs)["mfold"] == "b"
    log = load_log(tmp_path / "run.json")
    assert log["config"]["mfold"] == "b"
    assert len(log["epochs"]) == 2
    assert all(math.isfinite(e["train_loss"]) for e in log["epochs"])
    assert math.isfinite(log["final"]["test_loss"])


def test_mfold_b_float_grads(data_dir, tmp_path):
    """PACK_G=0 keeps FLOAT32 grads, which fold too."""
    r = _run(tmp_path, data_dir, PACK_G="0", PACK_S="0", MFOLD="b")
    assert r.returncode == 0, r.stdout + r.stderr
    assert _gate_line(r.stdout, "STATE").startswith(FOLDED_STATE)
    assert "grads=FLOAT32 " in _gate_line(r.stdout, "GRAD")


@pytest.mark.parametrize("pack_s", [{"PACK_S": "1"}, {}], ids=["given", "default"])
def test_mfold_b_rejects_pack_s(pack_s, data_dir, tmp_path):
    """A packed momentum state does not exist under MFOLD=b; PACK_S defaults to 1, so MFOLD=b
    alone stops too."""
    r = _run(tmp_path, data_dir, MFOLD="b", **pack_s)
    assert r.returncode == 1, r.stdout + r.stderr
    assert "MFOLD" in r.stderr and "PACK_S" in r.stderr, r.stderr
    assert not (tmp_path / "run.json").exists(), "a rejected run must not start a log"


@pytest.mark.skipif(not MEM_BINARY.exists(), reason=f"{MEM_BINARY} not built")
def test_mfold_b_frees_the_state_in_the_memory_report(data_dir, tmp_path):
    knobs = {"PACK_A": "1", "PACK_G": "1", "PACK_S": "0"}
    r = _run(tmp_path, data_dir, binary=MEM_BINARY, MFOLD="b", **knobs)
    assert r.returncode == 0, r.stdout + r.stderr
    folded = load_log(tmp_path / "run.json")["memory"]
    r = _run(tmp_path, data_dir, binary=MEM_BINARY, **knobs)
    assert r.returncode == 0, r.stdout + r.stderr
    unfolded = load_log(tmp_path / "run.json")["memory"]
    assert folded["optstate_analytic_b"] == 0
    assert unfolded["optstate_analytic_b"] > 0
    assert folded["optstate_b"] < unfolded["optstate_b"]


@pytest.mark.skipif(not MEM_BINARY.exists(), reason=f"{MEM_BINARY} not built")
def test_mfold_b_zero_epochs_still_measures_the_step(data_dir, tmp_path):
    """The memory build's stack probe steps once after training; with EPOCHS=0 no batch has set
    the folded step's divisor, and the probe must still finish and close the log."""
    r = _run(tmp_path, data_dir, binary=MEM_BINARY, MFOLD="b", EPOCHS="0", PACK_G="1",
             PACK_S="0")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr
    memory = load_log(tmp_path / "run.json")["memory"]
    assert memory["optstate_analytic_b"] == 0
    assert memory["stack_peak_b"] > 0
