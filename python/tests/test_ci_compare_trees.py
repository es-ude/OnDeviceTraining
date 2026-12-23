"""A full CI run byte-compares the cached PyTorch references with a fresh run's."""
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "tools" / "ci" / "compare_trees.py"


def write(root: Path, rel: str, data: bytes) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def compare(fresh: Path, cached: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPT), str(fresh), str(cached)], capture_output=True, text=True)


def two_trees(tmp_path: Path) -> tuple[Path, Path]:
    fresh, cached = tmp_path / "fresh", tmp_path / "cached"
    for root in (fresh, cached):
        write(root, "outputs/pytorch_predictions.npy", b"\x93NUMPY\x01\x02")
        write(root, "weights/fc.weight.npy", b"\x00\x01\x02\x03")
    return fresh, cached


def test_identical_trees_pass(tmp_path):
    result = compare(*two_trees(tmp_path))
    assert result.returncode == 0, result.stdout + result.stderr


def test_one_changed_byte_fails_and_names_the_file(tmp_path):
    fresh, cached = two_trees(tmp_path)
    write(cached, "weights/fc.weight.npy", b"\x00\x01\x02\x04")
    result = compare(fresh, cached)
    assert result.returncode == 1
    assert "weights/fc.weight.npy" in result.stdout
    assert "pytorch_predictions.npy" not in result.stdout


def test_a_file_on_one_side_only_fails(tmp_path):
    fresh, cached = two_trees(tmp_path)
    write(fresh, "weights/fc.bias.npy", b"\x05")
    write(cached, "outputs/extra.npy", b"\x06")
    result = compare(fresh, cached)
    assert result.returncode == 1
    assert "weights/fc.bias.npy" in result.stdout
    assert "outputs/extra.npy" in result.stdout


def test_a_missing_directory_is_an_error_not_a_difference(tmp_path):
    # Exit 1 means "the trees differ"; a wrong argument must not read as that verdict.
    fresh, _ = two_trees(tmp_path)
    result = compare(fresh, tmp_path / "missing")
    assert result.returncode == 2
    assert "missing" in result.stderr
