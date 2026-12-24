"""The MFOLD knob (momentum folding, optimizerSetMomentumFold) of train_c, train_c_bfp and
train_c_sym (train_c_sym_packed's cases live in test_har_sym_packed_c.py).

Runs the `examples` binary (and the `examples_memprofile` one for the memory test); build them
first, since a stale binary tests old code. Skipped when absent: the Python CI job does not build
the examples. Every run reads a tiny random data dir through an absolute HAR_DATA_DIR and runs with
cwd = a tmp dir, so nothing is written into the repository."""
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from examples._shared.log_schema import load_log  # noqa: E402

BINARY = REPO_ROOT / "build/examples/examples/har_classifier/train_c_har_classifier"
MEM_BINARY = REPO_ROOT / "build/examples_memprofile/examples/har_classifier/train_c_har_classifier"
BFP_BINARY = REPO_ROOT / "build/examples/examples/har_classifier/train_c_har_classifier_bfp"
BFP_MEM_BINARY = (REPO_ROOT
                  / "build/examples_memprofile/examples/har_classifier/train_c_har_classifier_bfp")
# BFP grads with FLOAT32 params' head: the configuration MFOLD=b folds (BFP_STATE stays 0).
BFP_FOLD = {"BFP_HEAD": "float", "BFP_GRADS": "1"}
# Train 200 rows at batch 64 = 3 steps (the loader drops the last partial batch).
ROWS = {"train": 200, "val": 64, "test": 64}

pytestmark = pytest.mark.skipif(not BINARY.exists(), reason=f"{BINARY} not built")


@pytest.fixture
def run_dir(tmp_path) -> Path:
    (tmp_path / "examples/har_classifier/outputs").mkdir(parents=True)
    d = tmp_path / "data"
    d.mkdir()
    rng = np.random.default_rng(0)
    for split, n in ROWS.items():
        np.save(d / f"{split}_x.npy", (0.1 * rng.standard_normal((n, 9, 128))).astype(np.float32))
        np.save(d / f"{split}_y.npy", rng.integers(0, 6, n).astype(np.int32))
    return tmp_path


def _run(run_dir: Path, binary: Path = BINARY, **knobs: str) -> subprocess.CompletedProcess:
    """Only PATH survives from the caller's environment: a knob exported in the shell would
    otherwise change the run."""
    env = {"PATH": os.environ.get("PATH", ""), "HAR_DATA_DIR": str(run_dir / "data"),
           "EPOCHS": "1", "LOG_PATH": str(run_dir / "c.json")}
    env.update(knobs)
    return subprocess.run([str(binary)], env=env, cwd=run_dir, capture_output=True, text=True,
                          timeout=600)


def _config_line(stdout: str) -> str:
    lines = [line for line in stdout.splitlines() if line.startswith("CONFIG ")]
    assert len(lines) == 1, lines
    return lines[0]


def test_train_c_mfold_b_runs(run_dir):
    r = _run(run_dir, MFOLD="b")
    assert r.returncode == 0, r.stderr
    assert _config_line(r.stdout).endswith(" mfold=b")
    freed = [line for line in r.stdout.splitlines() if line.startswith("MFOLD=b freed_state_bytes=")]
    assert len(freed) == 1, r.stdout
    assert int(freed[0].split("=")[-1]) > 0
    log = load_log(run_dir / "c.json")
    assert log["config"]["mfold"] == "b"
    assert len(log["epochs"]) == 1
    assert math.isfinite(log["epochs"][0]["train_loss"])


def test_train_c_mfold_off_is_echoed_and_frees_nothing(run_dir):
    r = _run(run_dir, MFOLD="off")
    assert r.returncode == 0, r.stderr
    assert _config_line(r.stdout).endswith(" mfold=off")
    assert "MFOLD=off freed_state_bytes=0" in r.stdout.splitlines()
    assert load_log(run_dir / "c.json")["config"]["mfold"] == "off"


def test_train_c_mfold_unset_adds_nothing(run_dir):
    r = _run(run_dir)
    assert r.returncode == 0, r.stderr
    assert "mfold" not in _config_line(r.stdout)
    assert "MFOLD=" not in r.stdout
    assert "mfold" not in load_log(run_dir / "c.json")["config"]


@pytest.mark.parametrize("knobs, named", [
    ({"MFOLD": "a"}, ["MFOLD"]),
    ({"MFOLD": "B"}, ["MFOLD"]),
    ({"MFOLD": "b", "BS_SCHEDULE": "step"}, ["MFOLD", "BS_SCHEDULE"]),
])
def test_train_c_mfold_rejects_bad(run_dir, knobs, named):
    r = _run(run_dir, **knobs)
    assert r.returncode == 1, (r.returncode, r.stderr)
    assert all(name in r.stderr for name in named), r.stderr
    assert not (run_dir / "c.json").exists(), "a rejected run must not start a log"


@pytest.mark.skipif(not MEM_BINARY.exists(), reason=f"{MEM_BINARY} not built")
def test_train_c_mfold_b_frees_the_state_in_the_memory_report(run_dir):
    r = _run(run_dir, binary=MEM_BINARY, MFOLD="b")
    assert r.returncode == 0, r.stderr
    folded = load_log(run_dir / "c.json")["memory"]
    r = _run(run_dir, binary=MEM_BINARY)
    assert r.returncode == 0, r.stderr
    unfolded = load_log(run_dir / "c.json")["memory"]
    assert folded["optstate_analytic_b"] == 0
    assert unfolded["optstate_analytic_b"] > 0
    # The heap-measured window loses at least the freed payload (plus the state tensors' headers).
    assert unfolded["optstate_b"] - folded["optstate_b"] >= unfolded["optstate_analytic_b"]


@pytest.mark.skipif(not BFP_BINARY.exists(), reason=f"{BFP_BINARY} not built")
def test_bfp_mfold_b_runs(run_dir):
    r = _run(run_dir, BFP_BINARY, MFOLD="b", EPOCHS="2", **BFP_FOLD)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "STATE GATE PASS: state=folded (no momentum state)" in r.stdout.splitlines()
    assert "grads=BFP per-tensor" in r.stdout
    assert _config_line(r.stdout).endswith(" mfold=b")
    freed = [line for line in r.stdout.splitlines() if line.startswith("MFOLD=b freed_state_bytes=")]
    assert len(freed) == 1 and int(freed[0].split("=")[-1]) > 0, r.stdout
    log = load_log(run_dir / "c.json")
    assert log["config"]["mfold"] == "b"
    assert len(log["epochs"]) == 2
    assert all(math.isfinite(e["train_loss"]) for e in log["epochs"])
    assert math.isfinite(log["final"]["test_loss"])


@pytest.mark.skipif(not BFP_BINARY.exists(), reason=f"{BFP_BINARY} not built")
def test_bfp_mfold_b_rejects_bfp_state(run_dir):
    r = _run(run_dir, BFP_BINARY, MFOLD="b", BFP_STATE="1", **BFP_FOLD)
    assert r.returncode == 1, (r.returncode, r.stderr)
    assert "MFOLD" in r.stderr and "BFP_STATE" in r.stderr, r.stderr
    assert not (run_dir / "c.json").exists(), "a rejected run must not start a log"


@pytest.mark.skipif(not BFP_MEM_BINARY.exists(), reason=f"{BFP_MEM_BINARY} not built")
def test_bfp_mfold_b_frees_the_state_in_the_memory_report(run_dir):
    r = _run(run_dir, binary=BFP_MEM_BINARY, MFOLD="b", **BFP_FOLD)
    assert r.returncode == 0, r.stdout + r.stderr
    folded = load_log(run_dir / "c.json")["memory"]
    r = _run(run_dir, binary=BFP_MEM_BINARY, **BFP_FOLD)
    assert r.returncode == 0, r.stdout + r.stderr
    unfolded = load_log(run_dir / "c.json")["memory"]
    assert folded["optstate_analytic_b"] == 0
    assert unfolded["optstate_analytic_b"] > 0
    assert folded["optstate_b"] < unfolded["optstate_b"]


@pytest.mark.parametrize("binary, knobs", [(MEM_BINARY, {}), (BFP_MEM_BINARY, BFP_FOLD)],
                         ids=["train_c", "train_c_bfp"])
def test_mfold_b_zero_epochs_still_measures_the_step(run_dir, binary, knobs):
    """The memory build's stack probe steps once after training; with EPOCHS=0 no batch has set
    the folded step's divisor, and the probe must still finish and close the log."""
    if not binary.exists():
        pytest.skip(f"{binary} not built")
    r = _run(run_dir, binary=binary, MFOLD="b", EPOCHS="0", **knobs)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr
    memory = load_log(run_dir / "c.json")["memory"]
    assert memory["optstate_analytic_b"] == 0
    assert memory["stack_peak_b"] > 0


SYM_BINARY = REPO_ROOT / "build/examples/examples/har_classifier/train_c_har_classifier_sym"


@pytest.mark.skipif(not SYM_BINARY.exists(), reason=f"{SYM_BINARY} not built")
@pytest.mark.parametrize("value", ["b", "garbage"])
def test_sym_rejects_mfold_it_cannot_honour(run_dir, value):
    """train_c_sym keeps its FLOAT32 momentum state: a requested fold stops the run instead of
    training unfolded under a folded run's name."""
    r = _run(run_dir, SYM_BINARY, MFOLD=value)
    assert r.returncode == 1, (r.returncode, r.stderr)
    assert "MFOLD" in r.stderr, r.stderr
    assert not (run_dir / "c.json").exists(), "a rejected run must not start a log"


@pytest.mark.skipif(not SYM_BINARY.exists(), reason=f"{SYM_BINARY} not built")
def test_sym_mfold_off_is_echoed(run_dir):
    r = _run(run_dir, SYM_BINARY, MFOLD="off")
    assert r.returncode == 0, r.stderr
    assert _config_line(r.stdout).endswith(" mfold=off")
    assert load_log(run_dir / "c.json")["config"]["mfold"] == "off"
    r = _run(run_dir, SYM_BINARY)
    assert r.returncode == 0, r.stderr
    assert "mfold" not in _config_line(r.stdout)
    assert "mfold" not in load_log(run_dir / "c.json")["config"]
