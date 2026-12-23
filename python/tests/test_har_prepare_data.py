"""examples/har_classifier/prepare_data.py: the default split and the --no-val split.

The download and the raw-text parsing are replaced by small synthetic partitions, so these tests
pin only what the script writes: which rows land in which file, in which order."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "examples/har_classifier/prepare_data.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("har_prepare_data", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _partition(n: int, offset: float) -> tuple[np.ndarray, np.ndarray]:
    """Rows numbered by their position (offset apart per partition), so every row is traceable."""
    x = (np.arange(n, dtype=np.float32)[:, None, None] + offset) * np.ones((1, 9, 128), np.float32)
    y = (np.arange(n) % 6).astype(np.int32)
    return x, y


TRAIN = _partition(50, 0.0)
TEST = _partition(20, 1000.0)


@pytest.fixture
def script(monkeypatch):
    module = _load_script()
    monkeypatch.setattr(module, "_download_if_missing", lambda: None)
    monkeypatch.setattr(module, "_load_partition",
                        lambda partition: {"train": TRAIN, "test": TEST}[partition])
    return module


def _saved(out: Path, name: str) -> np.ndarray:
    return np.load(out / f"{name}.npy")


def test_default_split_unchanged(script, tmp_path):
    script.main(["--out-dir", str(tmp_path)])
    perm = np.random.default_rng(script.SPLIT_SEED).permutation(len(TRAIN[0]))
    n_val = len(TRAIN[0]) // 10
    np.testing.assert_array_equal(_saved(tmp_path, "val_x"), TRAIN[0][perm[:n_val]])
    np.testing.assert_array_equal(_saved(tmp_path, "val_y"), TRAIN[1][perm[:n_val]])
    np.testing.assert_array_equal(_saved(tmp_path, "train_x"), TRAIN[0][perm[n_val:]])
    np.testing.assert_array_equal(_saved(tmp_path, "train_y"), TRAIN[1][perm[n_val:]])
    np.testing.assert_array_equal(_saved(tmp_path, "test_x"), TEST[0])
    np.testing.assert_array_equal(_saved(tmp_path, "test_y"), TEST[1])


def test_no_val_writes_full_train_in_file_order(script, tmp_path):
    script.main(["--no-val", "--out-dir", str(tmp_path)])
    np.testing.assert_array_equal(_saved(tmp_path, "train_x"), TRAIN[0])
    np.testing.assert_array_equal(_saved(tmp_path, "train_y"), TRAIN[1])
    np.testing.assert_array_equal(_saved(tmp_path, "test_x"), TEST[0])
    np.testing.assert_array_equal(_saved(tmp_path, "test_y"), TEST[1])
    assert not list(tmp_path.glob("val_*"))


def test_no_val_refuses_stale_val_files(script, tmp_path):
    """A val split left next to a no-val train split would be read by any run without NO_VAL,
    silently evaluating on rows it trained on."""
    np.save(tmp_path / "val_x.npy", np.zeros(1, np.float32))
    with pytest.raises(SystemExit) as stop:
        script.main(["--no-val", "--out-dir", str(tmp_path)])
    assert stop.value.code not in (0, None)
    assert not (tmp_path / "train_x.npy").exists()


def test_no_val_defaults_to_its_own_dir(script):
    """Without --out-dir the no-val split goes to data_noval/, never over the default split."""
    assert script.out_dir_for(no_val=True, out_dir=None) == script.HERE / "data_noval"
    assert script.out_dir_for(no_val=False, out_dir=None) == script.DATA_DIR
