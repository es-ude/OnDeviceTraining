"""End to end: the HAR programs written with odt.builder (examples/ir2c/har_build.py), generated
by odt.ir2c and compiled with the harnesses in examples/ir2c/, against the hand-written trainers
(train_c.c, train_c_residual.c, train_c_finetune.c, train_c_sym.c) and PyTorch; then two programs
in one binary and two instances of one program trained in alternation.

Opt-in, because it configures and builds the ``examples`` preset and trains HAR for minutes:
set ODT_IR2C_E2E=1 and HAR_DATA_DIR to the directory of the ``{train,val,test}_{x,y}.npy``
splits. The prediction checks also read the PyTorch scripts' outputs, which sit next to the data
directory as in examples/har_classifier/: ``<HAR_DATA_DIR>/../weights/*.npy`` and
``outputs/pytorch_predictions.npy`` (train_pytorch.py), ``weights_residual/*.npy`` and
``outputs/pytorch_residual_predictions.npy`` (train_pytorch_residual.py); a check whose outputs
are missing skips. Every test regenerates the programs it builds under build/ir2c/, so the
programs left there are the last test's. The tests share build/ir2c/har/ and the examples build
tree, so they must not run in parallel."""

import math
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
HAR_DIR = DATA_DIR.parent  # the PyTorch scripts' outputs sit next to the data
pytestmark = [
    pytest.mark.skipif(
        os.environ.get("ODT_IR2C_E2E") != "1" or not os.environ.get("HAR_DATA_DIR"),
        reason="set ODT_IR2C_E2E=1 and HAR_DATA_DIR to run the HAR end-to-end test",
    ),
    pytest.mark.skipif(shutil.which("cmake") is None, reason="no cmake on PATH"),
]

BIN_DIR = REPO_ROOT / "build/examples/examples"
GENERATED = REPO_ROOT / "build/ir2c"
TRAIN_C = BIN_DIR / "har_classifier/train_c_har_classifier"
TRAIN_C_RESIDUAL = BIN_DIR / "har_classifier/train_c_har_residual"
TRAIN_C_FINETUNE = BIN_DIR / "har_classifier/train_c_har_classifier_finetune"
TRAIN_C_SYM = BIN_DIR / "har_classifier/train_c_har_classifier_sym"
EPOCH_LINE = re.compile(r"^epoch (\d+): train_loss=(\S+) val_loss=(\S+) val_acc=(\S+)", re.M)
FINAL_LINE = re.compile(r"^FINAL test_loss=(\S+) test_acc=(\S+)$", re.M)
# train_c_finetune.c's lines; the hand-written one ends in " wall_s=..."
STAGE_EPOCH_LINE = re.compile(
    r"^stage(\d) epoch (\d+): train_loss=(\S+) val_loss=(\S+) val_acc=(\S+)", re.M
)
STAGE_LINE = re.compile(r"^STAGE(\d) test_loss=(\S+) test_acc=(\S+)$", re.M)
RUN_TIMEOUT_S = 3600


def _run(*cmd: str | Path) -> None:
    result = subprocess.run([str(c) for c in cmd], cwd=REPO_ROOT, capture_output=True, text=True)
    assert result.returncode == 0, f"{cmd}:\n{result.stdout}\n{result.stderr}"


def _generate(tmp_path: Path, program: str, *build_args: str) -> None:
    """har_build.py -> odt.ir2c -> build/ir2c/<program>/."""
    ir = tmp_path / f"{program}.ir.json"
    _run(sys.executable, REPO_ROOT / "examples/ir2c/har_build.py", "--program", program,
         *build_args, "--out", ir)
    _run(sys.executable, "-m", "odt.ir2c", ir, "--out", GENERATED)


def _build(*targets: str) -> None:
    """The harnesses and the reference trainers from one build, so all carry the same compiler
    and flags."""
    _run("cmake", "--preset", "examples")
    _run("cmake", "--build", "--preset", "examples", "--target", *targets)


def _generate_and_build(tmp_path: Path, *build_args: str) -> None:
    _generate(tmp_path, "har", *build_args)
    _build("ir2c_har", "train_c_har_classifier")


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


def _residual_cwd(tmp_path: Path) -> Path:
    """A cwd for train_c_residual.c (or train_c_finetune.c), which reads
    examples/har_classifier/data/ and weights_residual/ below its cwd (not HAR_DATA_DIR) and
    writes logs/ and outputs/ there."""
    cwd = tmp_path / "reference"
    har = cwd / "examples/har_classifier"
    har.mkdir(parents=True)
    (har / "data").symlink_to(DATA_DIR)
    if (HAR_DIR / "weights_residual").is_dir():
        (har / "weights_residual").symlink_to(HAR_DIR / "weights_residual")
    return cwd


def test_init_program_prints_the_numbers_of_train_c(tmp_path: Path) -> None:
    _generate_and_build(tmp_path, "--weights", "init", "--epochs", "2")
    # train_c.c writes its logs and predictions under examples/har_classifier/ of its cwd
    ref_dir = tmp_path / "reference"
    (ref_dir / "examples/har_classifier/outputs").mkdir(parents=True)
    reference = _start(TRAIN_C, ref_dir, DATA_DIR, EPOCHS="2", LOG_PATH=str(ref_dir / "c.json"))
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
    expected_path = HAR_DIR / "outputs/pytorch_predictions.npy"
    if not (HAR_DIR / "weights").is_dir() or not expected_path.exists():
        pytest.skip(f"no train_pytorch.py outputs next to {DATA_DIR}")
    _generate_and_build(tmp_path, "--weights", "keep", "--weights-dir", HAR_DIR / "weights")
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


def test_residual_init_program_prints_the_numbers_of_train_c_residual(tmp_path: Path) -> None:
    # the DAG's wiring order and init keys: any slip changes the numbers
    _generate(tmp_path, "harRes", "--weights", "init", "--epochs", "2")
    _build("ir2c_harRes", "train_c_har_residual")
    ref_dir = _residual_cwd(tmp_path)
    reference = _start(TRAIN_C_RESIDUAL, ref_dir, DATA_DIR, EPOCHS="2",
                       LOG_PATH=str(ref_dir / "c.json"))
    gen_predictions = tmp_path / "generated.npy"
    generated = _start(BIN_DIR / "ir2c/ir2c_harRes", tmp_path / "generated", DATA_DIR,
                       PREDICT_OUT=str(gen_predictions))
    ref_out, gen_out = _finish(reference), _finish(generated)

    gen_epochs = EPOCH_LINE.findall(gen_out)
    assert [e[0] for e in gen_epochs] == ["0", "1"]
    assert gen_epochs == EPOCH_LINE.findall(ref_out)
    assert FINAL_LINE.findall(gen_out) == FINAL_LINE.findall(ref_out) != []
    ref_predictions = np.load(
        ref_dir / "examples/har_classifier/outputs/c_residual_predictions.npy"
    )
    np.testing.assert_array_equal(np.load(gen_predictions), ref_predictions)


def test_residual_keep_program_predicts_as_pytorch(tmp_path: Path) -> None:
    weights = HAR_DIR / "weights_residual"
    expected_path = HAR_DIR / "outputs/pytorch_residual_predictions.npy"
    if not weights.is_dir() or not expected_path.exists():
        pytest.skip(f"no train_pytorch_residual.py outputs next to {DATA_DIR}")
    _generate(tmp_path, "harRes", "--weights", "keep", "--weights-dir", str(weights))
    _build("ir2c_harRes", "train_c_har_residual")
    # the hand-written trainer's BIT_PARITY run loads the same weights and predicts the test split
    ref_dir = _residual_cwd(tmp_path)
    reference = _start(TRAIN_C_RESIDUAL, ref_dir, DATA_DIR, BIT_PARITY="1")
    predictions = tmp_path / "predictions.npy"
    generated = _start(BIN_DIR / "ir2c/ir2c_harRes", tmp_path / "generated", DATA_DIR,
                       HAR_TRAIN="0", PREDICT_OUT=str(predictions))
    _finish(reference)
    _finish(generated)

    got, expected = np.load(predictions), np.load(expected_path)
    hand_written = np.load(ref_dir / "examples/har_classifier/outputs/c_residual_predictions.npy")
    assert got.dtype == np.int32 and got.shape == expected.shape
    np.testing.assert_array_equal(got, hand_written)
    assert int((got == expected).sum()) == expected.size


def _lines(out: str, label: str) -> list[str]:
    return [line for line in out.splitlines() if line.startswith(f"{label} ")]


def test_two_instances_trained_in_alternation_print_their_solo_runs(tmp_path: Path) -> None:
    # an instance keeps its state in its own har_t, so interleaving two instances' harTrain
    # calls changes nothing; a and b train on different splits and so must differ
    _generate(tmp_path, "har", "--weights", "init", "--epochs", "1")
    _build("ir2c_alt")
    alt = BIN_DIR / "ir2c/ir2c_alt"
    outs = {}
    processes = {}
    for run in ("a", "b", "ab"):
        knobs = {"ALT_RUN": run}
        for label in run:
            outs[run, label] = tmp_path / f"{run}_{label}.npy"
            knobs[f"PREDICT_OUT_{label.upper()}"] = str(outs[run, label])
        processes[run] = _start(alt, tmp_path / run, DATA_DIR, **knobs)
    printed = {run: _finish(p) for run, p in processes.items()}

    for label in ("a", "b"):
        solo = _lines(printed[label], label)
        epochs = [line for line in solo if " epoch " in line]
        assert len(epochs) == 2 and epochs[0] != epochs[1], solo  # the second call trained on
        assert any("test_loss_exact=" in line for line in solo)
        assert _lines(printed["ab"], label) == solo
        np.testing.assert_array_equal(np.load(outs["ab", label]), np.load(outs[label, label]))
    assert [line[2:] for line in _lines(printed["a"], "a")] != [
        line[2:] for line in _lines(printed["b"], "b")
    ]


def test_two_programs_run_in_one_binary(tmp_path: Path) -> None:
    # har and harRes link into one executable (no clashing symbol) and both train to the end
    _generate(tmp_path, "har", "--weights", "init", "--epochs", "1")
    _generate(tmp_path, "harRes", "--weights", "init", "--epochs", "1")
    _build("ir2c_two")
    out = _finish(_start(BIN_DIR / "ir2c/ir2c_two", tmp_path, DATA_DIR))
    for label in ("har", "harRes"):
        lines = _lines(out, label)
        assert len(lines) == 2 and lines[0].startswith(f"{label} epoch 0: "), out
        assert re.fullmatch(rf"{label} FINAL test_loss=\d+\.\d+ test_acc=\d+\.\d+", lines[1])


def test_finetune_program_prints_the_numbers_of_train_c_finetune(tmp_path: Path) -> None:
    # stage 2 starts from the weights stage 1 trained, moved in memory where train_c_finetune
    # goes through an ODTS file; same frozen convs, init keys, rng and loaders
    _generate(tmp_path, "harFt", "--weights", "init", "--epochs", "2")
    _build("ir2c_harFt", "train_c_har_classifier_finetune")
    ref_dir = _residual_cwd(tmp_path)
    reference = _start(TRAIN_C_FINETUNE, ref_dir, DATA_DIR, STAGE1_EPOCHS="2",
                       STAGE2_EPOCHS="2", LOG_PATH=str(ref_dir / "c.json"))
    gen_predictions = tmp_path / "generated.npy"
    generated = _start(BIN_DIR / "ir2c/ir2c_harFt", tmp_path / "generated", DATA_DIR,
                       PREDICT_OUT=str(gen_predictions))
    ref_out, gen_out = _finish(reference), _finish(generated)

    gen_epochs = STAGE_EPOCH_LINE.findall(gen_out)
    assert [e[:2] for e in gen_epochs] == [("1", "0"), ("1", "1"), ("2", "0"), ("2", "1")]
    assert gen_epochs == STAGE_EPOCH_LINE.findall(ref_out)
    gen_stages = STAGE_LINE.findall(gen_out)
    assert [s[0] for s in gen_stages] == ["1", "2"]
    assert gen_stages == STAGE_LINE.findall(ref_out)
    ref_predictions = np.load(
        ref_dir / "examples/har_classifier/outputs/c_predictions_finetune.npy"
    )
    np.testing.assert_array_equal(np.load(gen_predictions), ref_predictions)


def test_finetune_harness_reports_a_stop_in_stage_1(tmp_path: Path) -> None:
    # a NaN item makes stage 1's first epoch loss non-finite, so harFtTrain returns before
    # stage 2: what the model holds then is no stage-2 result to print or predict with
    _generate(tmp_path, "harFt", "--weights", "init", "--epochs", "2")
    _build("ir2c_harFt")
    data = tmp_path / "data"
    data.mkdir()
    rng = np.random.default_rng(0)
    for split, n in {"train": 64, "val": 4, "test": 4}.items():  # one train batch of 64
        items = rng.standard_normal((n, 9, 128)).astype(np.float32)
        if split == "train":
            items[0, 0, 0] = np.nan
        np.save(data / f"{split}_x.npy", items)
        np.save(data / f"{split}_y.npy", np.arange(n, dtype=np.int32) % 6)
    predictions = tmp_path / "predictions.npy"
    process = _start(BIN_DIR / "ir2c/ir2c_harFt", tmp_path, data, PREDICT_OUT=str(predictions))
    out, err = process.communicate(timeout=60)

    assert process.returncode == 1, f"{out}\n{err}"
    assert "harFtTrain stopped in stage 1 on a non-finite loss" in err
    assert [e[:2] for e in STAGE_EPOCH_LINE.findall(out)] == [("1", "0")]
    assert STAGE_LINE.findall(out) == []
    assert not predictions.exists()


def test_sym_conv2_program_trains_to_a_finite_loss(tmp_path: Path) -> None:
    # conv2 alone at SYM 8 (no hand-written trainer quantizes one layer)
    _generate(tmp_path, "har", "--weights", "init", "--epochs", "2", "--quantize", "conv2")
    _build("ir2c_har")
    out = _finish(_start(BIN_DIR / "ir2c/ir2c_har", tmp_path, DATA_DIR))

    epochs = EPOCH_LINE.findall(out)
    assert [e[0] for e in epochs] == ["0", "1"], out
    for _, *numbers in epochs:
        assert all(math.isfinite(float(n)) for n in numbers), out
    (final,) = FINAL_LINE.findall(out)
    assert all(math.isfinite(float(n)) for n in final), out


def test_sym_program_prints_the_numbers_of_train_c_sym(tmp_path: Path) -> None:
    # train_c_sym.c quantizes every GEMM layer at once (it has no per-layer knob): conv1..conv3
    # and fc at SYM_BITS, its default packed-SYM weights with FLOAT32 wires and backward, the
    # train split shuffled once; SEED=42 is the IR program's seed. It writes no predictions,
    # so the printed lines are what compares
    _generate(tmp_path, "har", "--weights", "init", "--epochs", "2", "--quantize", "conv1",
              "conv2", "conv3", "fc", "--sym-bits", "8", "--no-reshuffle")
    _build("ir2c_har", "train_c_har_classifier_sym")
    reference = _start(TRAIN_C_SYM, tmp_path / "reference", DATA_DIR, EPOCHS="2", SEED="42",
                       SYM_BITS="8")
    generated = _start(BIN_DIR / "ir2c/ir2c_har", tmp_path / "generated", DATA_DIR)
    ref_out, gen_out = _finish(reference), _finish(generated)

    assert "GATES PASS: weights+bias=sym@8" in ref_out
    gen_epochs = EPOCH_LINE.findall(gen_out)
    assert [e[0] for e in gen_epochs] == ["0", "1"]
    assert gen_epochs == EPOCH_LINE.findall(ref_out)
    assert FINAL_LINE.findall(gen_out) == FINAL_LINE.findall(ref_out) != []
