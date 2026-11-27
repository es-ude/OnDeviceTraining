"""Test the SpecAugment mask stream of examples/_shared/spec_augment.{py,c}.

Python draws the masks and writes the stream; the C trainer and the PyTorch twin
both read it and apply it. The C side is compared with the Python applier on a
fixture through examples/_shared/verify_spec_augment.c, compiled here as the
keyed-RNG harness is, and that binary's own self-checks run here too."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from examples._shared import spec_augment  # noqa: E402
from examples._shared.keyed_rng import UINT32_MAX, next_bounded, xorshift32_next  # noqa: E402
from examples._shared.spec_augment import (  # noqa: E402
    FREQ_MASK_MAX,
    TIME_MASK_MAX,
    apply_masks,
    mask_row_scalar,
    mask_rows,
    write_mask_stream,
)

F, T = 40, 98
SEED = 42
TRAIN_N = 36923  # data A's training split


@pytest.fixture(scope="module")
def verify(tmp_path_factory) -> Path:
    binary = tmp_path_factory.mktemp("spec_augment") / "verify"
    src = REPO_ROOT / "src"
    shared = REPO_ROOT / "examples" / "_shared"
    subprocess.run(
        [
            "cc", "-std=c11", "-O0", "-DDEBUG_MODE_ERROR=true",
            f"-I{shared}",
            f"-I{src / 'common' / 'include'}",
            f"-I{src / 'data_loader' / 'include'}",
            f"-I{src / 'tensor' / 'include'}",
            f"-I{src / 'arithmetic' / 'include'}",
            f"-I{src / 'rng' / 'include'}",
            f"-I{src / 'userApi' / 'include'}",
            str(shared / "verify_spec_augment.c"),
            str(shared / "spec_augment.c"),
            str(shared / "npy_writer.c"),
            str(src / "data_loader" / "NPYLoader.c"),
            str(src / "userApi" / "StorageApi.c"),
            "-o", str(binary),
        ],
        check=True,
    )
    return binary


def test_c_and_python_masks_are_identical(verify, tmp_path):
    """3 samples x 2 epochs, bitwise. The fixture holds negative values, so a side
    that multiplied by 0 (-0.0) instead of writing +0.0 would differ."""
    n, epochs = 3, 2
    stream = tmp_path / "masks.npy"
    write_mask_stream(SEED, epochs, n, T, F, stream)
    rows = np.load(stream)
    x = np.random.default_rng(0).standard_normal((n, F, T)).astype(np.float32)
    np.save(tmp_path / "x.npy", x)

    subprocess.run([str(verify), "apply", str(stream), str(tmp_path / "x.npy"),
                    str(tmp_path / "out.npy"), str(epochs)], check=True)
    c_out = np.load(tmp_path / "out.npy")

    assert c_out.shape == (epochs, n, F, T)
    assert not np.array_equal(rows[0], rows[1]), "epoch 1 must read other rows than epoch 0"
    for e in range(epochs):
        for i in range(n):
            py = apply_masks(torch.from_numpy(x[i]), rows[e, i]).numpy()
            assert py.tobytes() == c_out[e, i].tobytes(), (e, i)
            assert not np.array_equal(py, x[i]), f"epoch {e} sample {i} masked nothing"
    masked = c_out != x[None]
    assert (x[None].repeat(epochs, 0)[masked] < 0).any()


def test_mask_widths_stay_in_range():
    """The reference's draws (tf.random.uniform, upper bound excluded): width in
    [0, max), and the zeroed stripe ends `start` cells before the axis end with
    start in [0, dim - width), so a stripe begins in [1, dim - width]. Every bound
    is reached over one epoch, so an off-by-one in either direction fails."""
    rows = mask_rows(SEED, 0, np.arange(TRAIN_N), T, F)
    assert rows.dtype == np.int32 and rows.shape == (TRAIN_N, 8)
    for col, dim, max_width in ((0, T, TIME_MASK_MAX), (2, T, TIME_MASK_MAX),
                                (4, F, FREQ_MASK_MAX), (6, F, FREQ_MASK_MAX)):
        start, width = rows[:, col].astype(np.int64), rows[:, col + 1].astype(np.int64)
        assert width.min() == 0 and width.max() == max_width - 1, col
        assert (start >= 1).all() and (start + width <= dim).all(), col
        assert start.min() == 1 and (start + width == dim).any(), col


def test_vectorised_rows_match_the_scalar_keyed_rng():
    """The vectorised writer is the scalar keyed_rng draws, which
    test_keyed_rng.py pins against the C RNG."""
    for epoch in (0, 1, 319):
        ids = np.array([0, 1, 2, 17, TRAIN_N - 1])
        rows = mask_rows(SEED, epoch, ids, T, F)
        for row, sample_id in zip(rows, ids):
            assert tuple(int(v) for v in row) == mask_row_scalar(SEED, epoch, int(sample_id), T,
                                                                 F), (epoch, sample_id)


def test_vectorised_bounded_draw_redraws_as_next_bounded():
    """Mask bounds (<= 98) almost never hit the rejection branch, so this pins it
    with a bound near 2**31 where about half the draws are redrawn."""
    bound = (1 << 31) + 1
    states = np.array([xorshift32_next(s) for s in range(1, 2001)], dtype=np.uint32)
    got_states, got_values = spec_augment.next_bounded_vec(states.copy(), bound)
    redrawn = 0
    for s, gs, gv in zip(states, got_states, got_values):
        want_state, want_value = next_bounded(int(s), bound)
        assert (int(gs), int(gv)) == (want_state, want_value)
        redrawn += xorshift32_next(int(s)) >= UINT32_MAX - UINT32_MAX % bound
    assert redrawn > 100


def test_stream_file_is_the_epoch_rows(tmp_path):
    out = tmp_path / "masks.npy"
    write_mask_stream(7, 3, 50, T, F, out)
    rows = np.load(out)
    assert rows.dtype == np.dtype("<i4") and rows.shape == (3, 50, 8)
    for e in range(3):
        assert np.array_equal(rows[e], mask_rows(7, e, np.arange(50), T, F))


def test_c_rejects_a_stream_for_another_training_split(verify, tmp_path):
    write_mask_stream(SEED, 2, 3, T, F, tmp_path / "masks.npy")
    np.save(tmp_path / "x.npy", np.zeros((4, F, T), np.float32))
    result = subprocess.run([str(verify), "apply", str(tmp_path / "masks.npy"),
                             str(tmp_path / "x.npy"), str(tmp_path / "out.npy"), "2"],
                            capture_output=True, text=True)
    assert result.returncode != 0
    assert "specAugOpen" in result.stderr + result.stdout


def test_c_rejects_a_mask_outside_the_sample(verify, tmp_path):
    rows = np.zeros((1, 1, 8), np.int32)
    rows[0, 0, :2] = (T - 3, 4)  # a time stripe running one frame past the end
    np.save(tmp_path / "masks.npy", rows)
    np.save(tmp_path / "x.npy", np.zeros((1, F, T), np.float32))
    result = subprocess.run([str(verify), "apply", str(tmp_path / "masks.npy"),
                             str(tmp_path / "x.npy"), str(tmp_path / "out.npy"), "1"],
                            capture_output=True, text=True)
    assert result.returncode != 0
    assert "specAugApply" in result.stderr + result.stdout


def test_c_self_checks_pass(verify, tmp_path):
    result = subprocess.run([str(verify), "selfcheck", str(tmp_path)], capture_output=True,
                            text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    for name in ("testMaskFollowsSampleIdNotPosition",
                 "testMaskedSamplesSurviveAWholeMacroBatch"):
        assert f"PASS {name}" in result.stdout
