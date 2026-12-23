#!/usr/bin/env python3
"""Full CI mode: checks that the cached PyTorch references equal a fresh run's outputs.

`stash` runs after an example's reference cache hit and before its training: it moves the
restored files (repo-relative paths on stdin) out of the trainer's way, into the state
directory. `check` runs after every training: it byte-compares each stashed example with
the fresh files in the workspace, reports every example that differs, and only then fails.
The fresh files stay in place for the C bit-parity steps. An example whose cache missed
was never stashed, so it is never compared. Stdlib only; run from the repository root.
"""
import argparse
import shutil
import sys
from pathlib import Path

from compare_trees import differing_paths

STALE = "::error::cached PyTorch references for {example} differ from a fresh run: bump REF_CACHE_EPOCH (docs/conventions/ci.md)"


def stash(state: Path, example: str, files: list[str]) -> None:
    (state / "lists").mkdir(parents=True, exist_ok=True)
    (state / "lists" / example).write_text("".join(f"{rel}\n" for rel in files))
    for rel in files:
        if Path(rel).is_file():
            target = state / "cached" / example / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(rel, target)


def check(state: Path) -> int:
    lists = sorted((state / "lists").glob("*")) if (state / "lists").is_dir() else []
    stale = 0
    for listing in lists:
        example = listing.name
        fresh = state / "fresh" / example
        for rel in listing.read_text().splitlines():
            if Path(rel).is_file():
                (fresh / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(rel, fresh / rel)
        differing = differing_paths(fresh, state / "cached" / example)
        if differing:
            stale = 1
            print(STALE.format(example=example))
            for rel in differing:
                print(f"  differs: {rel}")
        else:
            print(f"{example}: cached references equal the fresh run")
    return stale


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    stash_cmd = sub.add_parser("stash", help="move one example's restored files aside (paths on stdin)")
    stash_cmd.add_argument("--state", type=Path, required=True)
    stash_cmd.add_argument("--example", required=True)
    check_cmd = sub.add_parser("check", help="compare every stashed example with the fresh files")
    check_cmd.add_argument("--state", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "stash":
        stash(args.state, args.example, [line.strip() for line in sys.stdin if line.strip()])
        return 0
    return check(args.state)


if __name__ == "__main__":
    sys.exit(main())
