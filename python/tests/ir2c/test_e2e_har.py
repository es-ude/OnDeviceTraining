"""End to end: the HAR program written with odt.builder (examples/ir2c/har_build.py), generated
by odt.ir2c and compiled with examples/ir2c/har_main.c, against the hand-written trainer and
PyTorch.

Opt-in, because it configures and builds the ``examples`` preset and trains HAR twice for two
epochs (minutes): set ODT_IR2C_E2E=1 and HAR_DATA_DIR to the directory of the
``{train,val,test}_{x,y}.npy`` splits. The prediction check also reads train_pytorch.py's
outputs, which sit next to the data directory as in examples/har_classifier/:
``<HAR_DATA_DIR>/../weights/*.npy`` and ``<HAR_DATA_DIR>/../outputs/pytorch_predictions.npy``.
Every test regenerates build/ir2c/har/, so the program left there is the last test's."""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from .programs import REPO_ROOT

DATA_DIR = Path(os.environ.get("HAR_DATA_DIR", "")).resolve()
pytestmark = [
    pytest.mark.skipif(
        os.environ.get("ODT_IR2C_E2E") != "1" or not os.environ.get("HAR_DATA_DIR"),
        reason="set ODT_IR2C_E2E=1 and HAR_DATA_DIR to run the HAR end-to-end test",
    ),
    pytest.mark.skipif(shutil.which("cmake") is None, reason="no cmake on PATH"),
]

BIN_DIR = REPO_ROOT / "build/examples/examples"
GENERATED = REPO_ROOT / "build/ir2c"
EPOCH_LINE = re.compile(r"^epoch (\d+): train_loss=(\S+) val_loss=(\S+) val_acc=(\S+)", re.M)
FINAL_LINE = re.compile(r"^FINAL test_loss=(\S+) test_acc=(\S+)$", re.M)
RUN_TIMEOUT_S = 3600


def _run(*cmd: str | Path) -> None:
    result = subprocess.run([str(c) for c in cmd], cwd=REPO_ROOT, capture_output=True, text=True)
    assert result.returncode == 0, f"{cmd}:\n{result.stdout}\n{result.stderr}"


def _generate_and_build(tmp_path: Path, *build_args: str) -> None:
    """har_build.py -> odt.ir2c -> build/ir2c/har/, then the harness and the reference trainer
    from the same build, so both carry the same compiler and flags."""
    ir = tmp_path / "har.ir.json"
    _run(sys.executable, REPO_ROOT / "examples/ir2c/har_build.py", *build_args, "--out", ir)
    _run(sys.executable, "-m", "odt.ir2c", ir, "--out", GENERATED)
    _run("cmake", "--preset", "examples")
    _run("cmake", "--build", "--preset", "examples", "--target", "ir2c_har",
         "train_c_har_classifier")


def _start(binary: Path, cwd: Path, data_dir: Path, **knobs: str) -> subprocess.Popen:
    """Only PATH survives from the caller's environment: an exported knob would change the run."""
    cwd.mkdir(parents=True, exist_ok=True)
    env = {"PATH": os.environ.get("PATH", ""), "HAR_DATA_DIR": str(data_dir), **knobs}
    return subprocess.Popen([str(binary)], cwd=cwd, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)


def _finish(process: subprocess.Popen) -> str:
    out, err = process.communicate(timeout=RUN_TIMEOUT_S)
    assert process.returncode == 0, f"{process.args}:\n{out}\n{err}"
    return out


def test_init_program_prints_the_numbers_of_train_c(tmp_path: Path) -> None:
    _generate_and_build(tmp_path, "--weights", "init", "--epochs", "2")
    # train_c.c writes its logs and predictions under examples/har_classifier/ of its cwd
    ref_dir = tmp_path / "reference"
    (ref_dir / "examples/har_classifier/outputs").mkdir(parents=True)
    reference = _start(BIN_DIR / "har_classifier/train_c_har_classifier", ref_dir, DATA_DIR,
                       EPOCHS="2", LOG_PATH=str(ref_dir / "c.json"))
    gen_predictions = tmp_path / "generated.npy"
    generated = _start(BIN_DIR / "ir2c/ir2c_har", tmp_path / "generated", DATA_DIR,
                       PREDICT_OUT=str(gen_predictions))
    ref_out, gen_out = _finish(reference), _finish(generated)

    gen_epochs = EPOCH_LINE.findall(gen_out)
    assert [e[0] for e in gen_epochs] == ["0", "1"]
    assert gen_epochs == EPOCH_LINE.findall(ref_out)
    assert FINAL_LINE.findall(gen_out) == FINAL_LINE.findall(ref_out) != []
    # the printed numbers round to 4 places; the trained models must also predict alike
    ref_predictions = np.load(ref_dir / "examples/har_classifier/outputs/c_predictions.npy")
    np.testing.assert_array_equal(np.load(gen_predictions), ref_predictions)


def test_keep_program_predicts_as_pytorch(tmp_path: Path) -> None:
    har_dir = DATA_DIR.parent
    expected_path = har_dir / "outputs/pytorch_predictions.npy"
    if not (har_dir / "weights").is_dir() or not expected_path.exists():
        pytest.skip(f"no train_pytorch.py outputs next to {DATA_DIR}")
    _generate_and_build(tmp_path, "--weights", "keep", "--weights-dir", har_dir / "weights")
    predictions = tmp_path / "predictions.npy"
    _finish(_start(BIN_DIR / "ir2c/ir2c_har", tmp_path, DATA_DIR, HAR_TRAIN="0",
                   PREDICT_OUT=str(predictions)))

    got, expected = np.load(predictions), np.load(expected_path)
    assert got.dtype == np.int32 and got.shape == expected.shape
    assert int((got == expected).sum()) == expected.size


def test_init_refuses_a_label_outside_the_classes(tmp_path: Path) -> None:
    _generate_and_build(tmp_path, "--weights", "init", "--epochs", "1")
    data = tmp_path / "data"
    data.mkdir()
    rng = np.random.default_rng(0)
    for split, n in {"train": 8, "val": 4, "test": 4}.items():
        np.save(data / f"{split}_x.npy", rng.standard_normal((n, 9, 128)).astype(np.float32))
        np.save(data / f"{split}_y.npy", np.arange(n, dtype=np.int32) % 6)
    np.save(data / "val_y.npy", np.array([0, 1, 6, 2], dtype=np.int32))
    process = _start(BIN_DIR / "ir2c/ir2c_har", tmp_path, data, HAR_TRAIN="0")
    out, err = process.communicate(timeout=60)

    assert process.returncode == 1
    assert "harInit: label 2 of split val is 6, outside [0, 6)" in err
