"""TCR_SPECAUG in the C program (examples/kws_tcresnet8/train_c.c), run on a tiny fixture.

Runs the binary of the `examples` preset (or $ODT_TCR_C_BINARY); build it first, since a stale
binary tests old code. Skipped when it is absent: the Python CI job does not build the examples.
The C-vs-twin agreement under masks is same_start.py --specaug, on real data."""
import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from examples._shared.spec_augment import mask_rows  # noqa: E402

BINARY = Path(os.environ.get(
    "ODT_TCR_C_BINARY",
    REPO_ROOT / "build/examples/examples/kws_tcresnet8/train_c_kws_tcresnet8"))
pytestmark = pytest.mark.skipif(not BINARY.exists(), reason=f"{BINARY} not built")

SEED = 3
F, T = 40, 32
TRAIN = 100  # one batch
VAL = 150  # val and test: more rows than the stream holds, so masking one would leave it
EPOCHS = 2


@pytest.fixture(scope="module")
def data(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("tcr_specaug")
    rng = np.random.default_rng(0)
    for split, rows in (("train", TRAIN), ("val", VAL), ("test", VAL)):
        np.save(d / f"{split}_x.npy", rng.standard_normal((rows, F, T)).astype(np.float32))
        np.save(d / f"{split}_y.npy", (np.arange(rows) % 6).astype(np.int32))
    return d


def _stream(path: Path, rows: np.ndarray) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    np.save(path / f"masks_seed{SEED}.npy", rows.astype("<i4"))
    return path


def _run(data: Path, out: Path, spec_aug: Path | None) -> subprocess.CompletedProcess:
    env = dict(os.environ, KWS_DATA_DIR=str(data), TCR_WIDTH="half", TCR_SEED=str(SEED),
               TCR_EPOCHS=str(EPOCHS), TCR_OUT=str(out))
    for name in ("TCR_SPECAUG", "TCR_SAME_START", "TCR_MICROBATCH"):
        env.pop(name, None)
    if spec_aug is not None:
        env["TCR_SPECAUG"] = str(spec_aug)
    return subprocess.run([str(BINARY)], env=env, cwd=REPO_ROOT, capture_output=True, text=True)


def _epochs(out: Path) -> list[dict]:
    return json.loads((out / "c.json").read_text())["epochs"]


def test_masks_follow_the_epoch_and_leave_evaluation_alone(data, tmp_path):
    # Epoch 0's rows are empty, so epoch 0 must train exactly as the unmasked run (and its
    # validation, 150 samples against a 100-sample stream, must not be masked at all); epoch 1's
    # rows are real, so a C side that never loads epoch 1 trains it unmasked too.
    rows = np.zeros((EPOCHS, TRAIN, 8), dtype=np.int32)
    rows[1] = mask_rows(SEED, 1, np.arange(TRAIN), T, F)
    assert rows[1][:, 1::2].sum() > 0
    plain = _run(data, tmp_path / "plain", None)
    assert plain.returncode == 0, plain.stderr
    masked = _run(data, tmp_path / "masked", _stream(tmp_path / "masks", rows))
    assert masked.returncode == 0, masked.stderr
    p, m = _epochs(tmp_path / "plain"), _epochs(tmp_path / "masked")
    assert m[0]["train_loss"] == p[0]["train_loss"]
    assert m[0]["val_loss"] == p[0]["val_loss"]
    assert m[1]["train_loss"] != p[1]["train_loss"]
    assert json.loads((tmp_path / "masked" / "c.json").read_text())["config"]["spec_augment"] == 1


@pytest.mark.parametrize(("epochs", "n", "message"), [
    (EPOCHS - 1, TRAIN, "holds 1 epochs of 100 samples; the run needs >= 2 epochs of 100"),
    (EPOCHS, TRAIN - 1, "holds 2 epochs of 99 samples; the run needs >= 2 epochs of 100"),
])
def test_a_stream_of_another_run_fails_before_training(data, tmp_path, epochs, n, message):
    masks = _stream(tmp_path / "masks", np.zeros((epochs, n, 8), dtype=np.int32))
    r = _run(data, tmp_path / "out", masks)
    assert r.returncode != 0
    assert message in r.stderr
    assert not (tmp_path / "out" / "c.json").exists()


def test_a_directory_without_the_seed_file_fails(data, tmp_path):
    empty = tmp_path / "masks"
    empty.mkdir()
    r = _run(data, tmp_path / "out", empty)
    assert r.returncode != 0
    assert f"masks_seed{SEED}.npy" in r.stderr
