"""Full CI mode sets the cached references aside before training and checks them after."""
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "tools" / "ci" / "full_refs.py"

FILES = {
    "har": ["examples/har/outputs/pytorch_predictions.npy", "examples/har/weights/fc.weight.npy"],
    "ecg": ["examples/ecg/outputs/pytorch_reconstructions.npy"],
}


def run(workspace: Path, *args: str, stdin: str = "") -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args], cwd=workspace, input=stdin, capture_output=True, text=True
    )


def write_outputs(workspace: Path, example: str, data: bytes) -> None:
    for rel in FILES[example]:
        path = workspace / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def stash(workspace: Path, state: Path, example: str) -> None:
    result = run(workspace, "stash", "--state", str(state), "--example", example, stdin="\n".join(FILES[example]) + "\n")
    assert result.returncode == 0, result.stdout + result.stderr


def test_stash_moves_the_cached_files_out_of_the_trainers_way(tmp_path):
    workspace, state = tmp_path / "ws", tmp_path / "state"
    write_outputs(workspace, "har", b"cached")
    stash(workspace, state, "har")
    assert not any((workspace / rel).exists() for rel in FILES["har"])


def test_check_passes_when_the_fresh_run_reproduces_the_cache(tmp_path):
    workspace, state = tmp_path / "ws", tmp_path / "state"
    write_outputs(workspace, "har", b"same")
    stash(workspace, state, "har")
    write_outputs(workspace, "har", b"same")
    result = run(workspace, "check", "--state", str(state))
    assert result.returncode == 0, result.stdout + result.stderr
    assert all((workspace / rel).read_bytes() == b"same" for rel in FILES["har"])


def test_check_reports_every_stale_example_and_keeps_the_fresh_files(tmp_path):
    workspace, state = tmp_path / "ws", tmp_path / "state"
    for example in FILES:
        write_outputs(workspace, example, b"cached")
        stash(workspace, state, example)
        write_outputs(workspace, example, b"fresh")
    result = run(workspace, "check", "--state", str(state))
    assert result.returncode == 1
    for example in FILES:
        assert (
            f"::error::cached PyTorch references for {example} differ from a fresh run: "
            "bump REF_CACHE_EPOCH (docs/conventions/ci.md)"
        ) in result.stdout
    assert all((workspace / rel).read_bytes() == b"fresh" for files in FILES.values() for rel in files)


def test_check_skips_an_example_whose_cache_missed(tmp_path):
    # No cache entry yet (the first full run after a key change): nothing was stashed for
    # the example, so the fresh run is saved, never compared.
    workspace, state = tmp_path / "ws", tmp_path / "state"
    write_outputs(workspace, "har", b"cached")
    stash(workspace, state, "har")
    write_outputs(workspace, "har", b"cached")
    write_outputs(workspace, "ecg", b"fresh, no cache")
    result = run(workspace, "check", "--state", str(state))
    assert result.returncode == 0, result.stdout + result.stderr
    assert "ecg" not in result.stdout
