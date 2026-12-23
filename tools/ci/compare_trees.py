#!/usr/bin/env python3
"""Byte-compares two directory trees: exit 0 when identical, else exit 1 and list each
differing path (changed content, or present on one side only). Exit 2 when an argument
is not a directory. Stdlib only."""
import argparse
import sys
from pathlib import Path


def differing_paths(fresh: Path, cached: Path) -> list[str]:
    """Relative paths whose bytes differ between the trees, or that exist in only one."""
    files = {
        path.relative_to(root).as_posix()
        for root in (fresh, cached)
        if root.is_dir()
        for path in root.rglob("*")
        if path.is_file()
    }
    return sorted(
        rel
        for rel in files
        if not ((fresh / rel).is_file() and (cached / rel).is_file())
        or (fresh / rel).read_bytes() != (cached / rel).read_bytes()
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fresh", type=Path)
    parser.add_argument("cached", type=Path)
    args = parser.parse_args(argv)
    for root in (args.fresh, args.cached):
        if not root.is_dir():
            parser.error(f"not a directory: {root}")
    differing = differing_paths(args.fresh, args.cached)
    for rel in differing:
        side = "" if (args.fresh / rel).is_file() and (args.cached / rel).is_file() else " (one side only)"
        print(f"differs: {rel}{side}")
    return 1 if differing else 0


if __name__ == "__main__":
    sys.exit(main())
