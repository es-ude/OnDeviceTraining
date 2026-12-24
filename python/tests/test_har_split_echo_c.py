"""The HAR SGD trainers' split knobs (NO_VAL, HAR_DATA_DIR), their CONFIG split echo and their split
checks (bad .npy splits, --write-bfp-data, mismatched .odta pairs).

Runs the binaries of the `examples` preset; build them first, since a stale binary tests old code.
Skipped when they are absent: the Python CI job does not build the examples. Every run reads a
tiny random data dir through an absolute HAR_DATA_DIR and runs with cwd = a tmp dir, so nothing is
written into the repository."""
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from examples._shared.log_schema import load_log  # noqa: E402

BIN_DIR = REPO_ROOT / "build/examples/examples/har_classifier"
TRAINERS = {
    "c": "train_c_har_classifier",
    "sym": "train_c_har_classifier_sym",
    "bfp": "train_c_har_classifier_bfp",
}
# The HAR trainers that honour HAR_DATA_DIR and check their splits with harRequireSplit
# (har_env.h); the split checks below run all of them.
BINARIES = {**TRAINERS, "sym_packed": "train_c_sym_packed"}
# The CONFIG keys of each trainer, in order: the line is machine-read, so its key set is a contract.
CONFIG_KEYS = {
    "c": ["lr", "momentum", "batch_size", "reshuffle", "epochs", "seed", "train_rows",
          "steps_per_epoch", "test_rows"],
    "sym": ["sym_bits", "sym_wires", "sym_bwd", "lr", "momentum", "epochs", "seed", "group_mode",
            "group_size", "weight_dtype", "sym_rounding", "train_rows", "steps_per_epoch",
            "test_rows"],
    "bfp": ["mantissa_bits", "exponent_bits", "weight_block", "wire_block", "bfp_math",
            "bfp_grads", "bfp_state", "bfp_rounding", "bfp_head", "lr", "momentum", "epochs",
            "seed", "train_rows", "steps_per_epoch", "test_rows"],
}
# Train 200 rows at batch 64 = 3 steps (the loaders drop the last partial batch); val and test
# 64 rows each.
ROWS = {"train": 200, "val": 64, "test": 64}

pytestmark = pytest.mark.skipif(
    not all((BIN_DIR / name).exists() for name in TRAINERS.values()),
    reason=f"HAR trainers not built under {BIN_DIR}")


def _write_data(d: Path) -> Path:
    """Inputs scaled by 0.1 keep the untrained model near-uniform, so the trainers' initial-loss
    gate (loss near ln 6) holds."""
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for split, n in ROWS.items():
        np.save(d / f"{split}_x.npy", (0.1 * rng.standard_normal((n, 9, 128))).astype(np.float32))
        np.save(d / f"{split}_y.npy", rng.integers(0, 6, n).astype(np.int32))
    return d


@pytest.fixture
def run_dir(tmp_path) -> Path:
    (tmp_path / "examples/har_classifier/outputs").mkdir(parents=True)
    _write_data(tmp_path / "data")
    return tmp_path


def _run(trainer: str, run_dir: Path, **knobs: str) -> subprocess.CompletedProcess:
    """Only PATH survives from the caller's environment: a knob exported in the shell would
    otherwise change the run."""
    env = {"PATH": os.environ.get("PATH", ""), "HAR_DATA_DIR": str(run_dir / "data"),
           "EPOCHS": "1", "LOG_PATH": str(run_dir / f"{trainer}.json")}
    if trainer == "bfp":
        env["BFP_HEAD"] = "float"
    env.update(knobs)
    return subprocess.run([str(BIN_DIR / BINARIES[trainer])], env=env, cwd=run_dir,
                          capture_output=True, text=True, timeout=600)


def _config_line(stdout: str) -> dict[str, str]:
    lines = [line for line in stdout.splitlines() if line.startswith("CONFIG ")]
    assert len(lines) == 1, lines
    pairs = [token.split("=", 1) for token in lines[0].split()[1:]]
    keys = [k for k, _ in pairs]
    assert len(keys) == len(set(keys)), keys
    return dict(pairs)


@pytest.mark.parametrize("trainer", TRAINERS)
def test_config_line_has_split_keys(trainer, run_dir):
    r = _run(trainer, run_dir)
    assert r.returncode == 0, r.stderr
    lines = [line for line in r.stdout.splitlines() if line.startswith("CONFIG ")]
    assert len(lines) == 1, lines
    assert [t.split("=", 1)[0] for t in lines[0].split()[1:]] == CONFIG_KEYS[trainer]
    config = _config_line(r.stdout)
    for key in ("lr", "momentum"):
        assert re.fullmatch(r"\d+\.\d{6}", config[key]), (key, config[key])
    assert (config["train_rows"], config["steps_per_epoch"], config["test_rows"]) == (
        "200", "3", "64")
    logged = load_log(run_dir / f"{trainer}.json")["config"]
    assert (logged["train_rows"], logged["steps_per_epoch"], logged["test_rows"]) == (200, 3, 64)
    assert logged["no_val"] == 0


@pytest.mark.parametrize("val_files", ["missing", "garbage"])
@pytest.mark.parametrize("trainer", TRAINERS)
def test_no_val_never_reads_val_files(trainer, val_files, run_dir):
    """Garbage val files would stop any loader that opened them, so a clean exit proves NO_VAL
    never opens them."""
    for xy in ("x", "y"):
        path = run_dir / "data" / f"val_{xy}.npy"
        path.unlink()
        if val_files == "garbage":
            path.write_bytes(b"not an npy file")
    r = _run(trainer, run_dir, NO_VAL="1")
    assert r.returncode == 0, r.stderr
    log = load_log(run_dir / f"{trainer}.json")
    assert log["config"]["no_val"] == 1
    assert (log["config"]["train_rows"], log["config"]["test_rows"]) == (200, 64)
    assert len(log["epochs"]) == 1
    assert all(e["val_loss"] is None and e["val_acc"] is None for e in log["epochs"])
    assert "val_loss=" not in r.stdout


@pytest.mark.parametrize("trainer", TRAINERS)
def test_no_val_rejects_bad_value(trainer, run_dir):
    r = _run(trainer, run_dir, NO_VAL="yes")
    assert r.returncode != 0
    assert "NO_VAL" in r.stderr
    assert not (run_dir / f"{trainer}.json").exists(), "a rejected run must not start a log"


def test_data_dir_truncation_fails_loud(run_dir):
    """A HAR_DATA_DIR past the path buffers must stop with a named error, never open a shortened
    path (which could name another file)."""
    r = _run("bfp", run_dir, HAR_DATA_DIR=str(run_dir / ("d" * 1100)))
    assert r.returncode > 0, r.returncode
    assert "HAR_DATA_DIR" in r.stderr and "too long" in r.stderr, r.stderr


def test_no_val_takes_no_snapshot(run_dir):
    """The best-val snapshot needs a finite val loss; without a val split there is none, so the
    best-val keys stay null and no FINAL@best-val line is printed."""
    r = _run("c", run_dir, NO_VAL="1")
    assert r.returncode == 0, r.stderr
    final = load_log(run_dir / "c.json")["final"]
    for key in ("best_val_epoch", "best_val_loss", "best_val_acc", "test_loss_at_best_val",
                "test_acc_at_best_val"):
        assert final[key] is None, key
    assert "FINAL@best-val" not in r.stdout


# The BFP trainer's full-integer path, the one that trains on --write-bfp-data's output.
FULL_INTEGER = {"BFP_WEIGHT_BLOCK": "channel", "BFP_WIRE_BLOCK": "16", "BFP_MATH": "native",
                "BFP_MANTISSA_BITS": "8", "BFP_EXPONENT_BITS": "8", "BFP_GRADS": "1",
                "BFP_STATE": "1"}


def test_no_val_full_integer_path_writes_and_reads_no_val_split(run_dir):
    """The BFP full-integer path trains on pre-converted data: under NO_VAL --write-bfp-data
    converts no val split (and prints no CONFIG, it trains nothing), and training ignores a stale
    val_*.odta left by an earlier write."""
    full = {**FULL_INTEGER, "NO_VAL": "1"}
    env = {"PATH": os.environ.get("PATH", ""), "HAR_DATA_DIR": str(run_dir / "data"),
           "BFP_HEAD": "float", **full}
    w = subprocess.run([str(BIN_DIR / TRAINERS["bfp"]), "--write-bfp-data"], env=env,
                       cwd=run_dir, capture_output=True, text=True, timeout=600)
    assert w.returncode == 0, w.stderr
    assert not [line for line in w.stdout.splitlines() if line.startswith("CONFIG ")]
    odta_dir = run_dir / "data/bfp_m8_e8_w16"
    assert sorted(p.name for p in odta_dir.iterdir()) == [
        "test_x.odta", "test_y.odta", "train_x.odta", "train_y.odta"]

    for xy in ("x", "y"):
        (odta_dir / f"val_{xy}.odta").write_bytes(b"stale")
    r = _run("bfp", run_dir, **full)
    assert r.returncode == 0, r.stdout + r.stderr
    assert _config_line(r.stdout)["train_rows"] == "200"
    log = load_log(run_dir / "bfp.json")
    assert log["config"]["no_val"] == 1
    assert all(e["val_loss"] is None for e in log["epochs"])


# defect -> (split, how its y file breaks, the error naming the split). Each split is checked at
# its own load, so every split carries a defect. A short y file would make the loader read past
# the label array; a label outside [0, 6) would train on an all-zero one-hot target; a float y file
# would be read as int32 bit patterns.
SPLIT_DEFECTS = {
    "train_short_y": ("train", "short", "train_x.npy has 200 samples but train_y.npy has 199"),
    "val_label_6": ("val", 6, "label 6 of sample 5 is outside [0, 6)"),
    "test_label_-1": ("test", -1, "label -1 of sample 5 is outside [0, 6)"),
    "train_float_y": ("train", "float32", "sample 0 of train_y.npy is not one INT32 label"),
}


def _break_split(data: Path, defect: str) -> None:
    split, how, _ = SPLIT_DEFECTS[defect]
    y = np.load(data / f"{split}_y.npy")
    if how == "short":
        y = y[:-1]
    elif how == "float32":
        y = y.astype(np.float32)
    else:
        y[5] = how
    np.save(data / f"{split}_y.npy", y)


@pytest.mark.parametrize("defect", SPLIT_DEFECTS)
@pytest.mark.parametrize("trainer", BINARIES)
def test_bad_split_stops_with_its_name(trainer, defect, run_dir):
    if not (BIN_DIR / BINARIES[trainer]).exists():
        pytest.skip(f"{BINARIES[trainer]} not built")
    _break_split(run_dir / "data", defect)
    r = _run(trainer, run_dir)
    split, _, message = SPLIT_DEFECTS[defect]
    assert r.returncode == 1, r.stdout + r.stderr
    assert f"HAR split {split}: {message}" in r.stderr, r.stderr


def _write_bfp_data(data: Path) -> subprocess.CompletedProcess:
    env = {"PATH": os.environ.get("PATH", ""), "HAR_DATA_DIR": str(data), "BFP_HEAD": "float",
           **FULL_INTEGER}
    return subprocess.run([str(BIN_DIR / TRAINERS["bfp"]), "--write-bfp-data"], env=env,
                          cwd=data.parent, capture_output=True, text=True, timeout=600)


@pytest.mark.parametrize("defect", SPLIT_DEFECTS)
def test_bad_split_stops_bfp_data_write(defect, run_dir):
    """--write-bfp-data reads the same x/y pairs and must stop before writing any .odta file: a
    bad val or test split must not leave fresh train files next to stale ones from an earlier
    write, since training reads whatever .odta files it finds."""
    _break_split(run_dir / "data", defect)
    w = _write_bfp_data(run_dir / "data")
    split, _, message = SPLIT_DEFECTS[defect]
    assert w.returncode == 1, w.stdout + w.stderr
    assert f"HAR split {split}: {message}" in w.stderr, w.stderr
    assert not list((run_dir / "data").glob("bfp_*/*.odta"))


def test_full_integer_path_stops_on_mismatched_odta_pair(run_dir):
    """The full-integer path reads x and y .odta files separately and nothing ties their counts,
    so the FULL gate stops (exit 2, before training) on a pair whose sample counts differ (the
    loader fetches item and label by one index) and names both counts."""
    w = _write_bfp_data(run_dir / "data")
    assert w.returncode == 0, w.stderr
    short = run_dir / "short"
    _write_data(short)
    for xy in ("x", "y"):
        np.save(short / f"train_{xy}.npy", np.load(short / f"train_{xy}.npy")[:-1])
    w = _write_bfp_data(short)
    assert w.returncode == 0, w.stderr
    odta = "bfp_m8_e8_w16/train_y.odta"
    (run_dir / "data" / odta).write_bytes((short / odta).read_bytes())
    r = _run("bfp", run_dir, **FULL_INTEGER)
    assert r.returncode == 2, r.stdout + r.stderr
    assert "dataset train: train_x.odta has 200 samples but train_y.odta has 199" in r.stderr, (
        r.stderr)
