"""CI installs CPU-only torch at the locked versions and skips the CUDA packages the lock adds on Linux."""
import sys
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools" / "ci"))

from locked_version import cuda_only_packages, locked_version  # noqa: E402

LOCK = REPO_ROOT / "uv.lock"


def lock_packages() -> list[dict]:
    with LOCK.open("rb") as f:
        return tomllib.load(f)["package"]


def test_locked_version_is_the_lock_entry_version():
    entries = [p for p in lock_packages() if p["name"] == "torch"]
    assert len(entries) == 1
    assert locked_version("torch", LOCK) == entries[0]["version"]


def test_cuda_only_packages_cover_every_cuda_wheel_and_nothing_cpu_torch_needs():
    # A CUDA package left out would be installed next to CPU torch; a package CPU torch
    # imports (sympy, filelock, ...) left in would be missing at run time.
    names = {p["name"] for p in lock_packages()}
    cuda = {n for n in names if n.startswith(("nvidia-", "cuda-")) or n == "triton"}
    assert cuda, "the lock lists no CUDA packages"
    assert cuda_only_packages(LOCK) == cuda


def test_no_ci_job_syncs_the_locked_torch():
    # A plain `uv sync` installs the locked CUDA torch; jobs go through python-deps-cpu.
    workflow = (REPO_ROOT / ".github/workflows/ci.yml").read_text()
    syncs = [line for line in workflow.splitlines() if "uv sync" in line and not line.lstrip().startswith("#")]
    assert not syncs, syncs
