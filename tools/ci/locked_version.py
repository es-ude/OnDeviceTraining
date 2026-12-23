#!/usr/bin/env python3
"""Reads uv.lock for the CI step that installs CPU-only torch (.github/actions/python-deps-cpu).

`locked_version.py <package>` prints the package's locked version, so CI installs the CPU
build of exactly the locked torch. `locked_version.py --cuda-only` prints, one per line,
the packages the lock installs only through a Linux-only dependency of torch, torchaudio
or torchvision (the CUDA runtime wheels and triton); CI passes them to
`uv sync --no-install-package`. Both read the lock, so a torch bump needs no CI edit.
Stdlib only; run from the repository root.
"""
import sys
import tomllib
from pathlib import Path

TORCH_FAMILY = ("torch", "torchaudio", "torchvision")
LINUX_ONLY = "sys_platform == 'linux'"


def _packages(lock: Path) -> list[dict]:
    with lock.open("rb") as f:
        return tomllib.load(f)["package"]


def locked_version(name: str, lock: Path = Path("uv.lock")) -> str:
    entries = [p for p in _packages(lock) if p["name"] == name]
    if len(entries) != 1:
        raise SystemExit(f"uv.lock has {len(entries)} entries for {name!r}, expected exactly one")
    return entries[0]["version"]


def cuda_only_packages(lock: Path = Path("uv.lock")) -> set[str]:
    """Every package that becomes unreachable when the torch family drops its Linux-only deps."""
    packages = {p["name"]: p for p in _packages(lock)}

    # The project itself: `uv sync` installs its dependencies and dev groups. Its extras
    # count too, so a package any of them needs is never skipped.
    roots = {n for n, p in packages.items() if "editable" in p["source"] or "virtual" in p["source"]}

    def reachable(keep_linux_torch_deps: bool) -> set[str]:
        seen: set[str] = set()
        stack = list(roots)
        while stack:
            name = stack.pop()
            if name in seen:
                continue
            seen.add(name)
            package = packages[name]
            deps = list(package.get("dependencies", []))
            if name in roots:
                for groups in ("dev-dependencies", "optional-dependencies"):
                    for group in package.get(groups, {}).values():
                        deps += group
            for dep in deps:
                if not keep_linux_torch_deps and name in TORCH_FAMILY and LINUX_ONLY in dep.get("marker", ""):
                    continue
                stack.append(dep["name"])
                for extra in dep.get("extra", []):
                    stack += [d["name"] for d in packages[dep["name"]].get("optional-dependencies", {}).get(extra, [])]
        return seen

    return reachable(True) - reachable(False)


if __name__ == "__main__":
    if sys.argv[1:] == ["--cuda-only"]:
        print("\n".join(sorted(cuda_only_packages())))
    elif len(sys.argv) == 2:
        print(locked_version(sys.argv[1]))
    else:
        raise SystemExit("usage: locked_version.py <package> | --cuda-only")
