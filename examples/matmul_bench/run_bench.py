"""Build bench_matmul at one or two revisions and write the benchmark-rule table.

Each revision is checked out into its own jj workspace next to the repo and built
into a fresh build dir (deleted first). bench_matmul then runs pinned to one CPU.
The table gives, per shape, the current kernel's GMAC/s, the ratio vs the
previous revision's kernel (with --prev) and the ratio vs the naive reference
measured in the same run, plus the geometric means and the K5 gate line.
--prev-preset compares one revision under two presets.

Run it inside the dev shell on the timing machine:

    uv run examples/matmul_bench/run_bench.py --cur <rev> [--prev <rev>] --out <dir>
"""

import argparse
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path


def run(cmd: list[str], cwd: Path | None = None) -> str:
    print("+", " ".join(cmd), file=sys.stderr, flush=True)
    return subprocess.run(cmd, cwd=cwd, check=True, text=True, stdout=subprocess.PIPE).stdout


def checkout(repo: Path, work_root: Path, commit: str) -> Path:
    """Puts a jj workspace of its own, named after the commit id, on `commit`.

    Takes a commit id, never a revset: inside another workspace `@` names that
    workspace's own working copy."""
    ws = work_root / f"odt-bench-{commit}"
    if ws.exists():
        run(["jj", "new", commit], cwd=ws)
    else:
        work_root.mkdir(parents=True, exist_ok=True)
        run(["jj", "workspace", "add", "--name", f"bench-{commit}", "-r", commit, str(ws)], cwd=repo)
    return ws


def build_and_run(ws: Path, preset: str, args: argparse.Namespace, json_out: Path) -> dict:
    shutil.rmtree(ws / "build" / preset, ignore_errors=True)
    run(["cmake", "--preset", preset, f"-DCMAKE_C_COMPILER={args.cc}"], cwd=ws)
    run(["cmake", "--build", "--preset", preset, "--target", "bench_matmul"], cwd=ws)
    binary = ws / "build" / preset / "examples" / "matmul_bench" / "bench_matmul"
    cmd = [str(binary), "--shapes", args.shapes, "--reps", str(args.reps), "--json", str(json_out)]
    if args.cpu >= 0:
        cmd = ["taskset", "-c", str(args.cpu)] + cmd
    print(run(cmd, cwd=ws), file=sys.stderr)
    return json.loads(json_out.read_text())


def geomean(values: list[float]) -> float:
    return math.exp(sum(math.log(v) for v in values) / len(values))


def table(cur: dict, prev: dict | None, cur_id: str, prev_id: str | None) -> str:
    lines = [f"cur: {cur_id} ({cur['compiler']})"]
    if prev is not None:
        lines.append(f"prev: {prev_id} ({prev['compiler']})")
    lines += ["", "| shape | M×K×N | aT | bT | GMAC/s | vs prev | vs naive | bits = naive | rel err |"]
    lines.append("|---|---|---|---|---|---|---|---|---|")
    prev_by_name = {s["name"]: s for s in prev["shapes"]} if prev is not None else {}
    vs_prev, vs_naive = [], []
    for s in cur["shapes"]:
        gmacs = s["current"]["gmacs"]
        naive = gmacs / s["reference"]["gmacs"]
        vs_naive.append(naive)
        prev_cell = "-"
        if s["name"] in prev_by_name:
            ratio = gmacs / prev_by_name[s["name"]]["current"]["gmacs"]
            vs_prev.append(ratio)
            prev_cell = f"{ratio:.3f}"
        lines.append(
            f"| {s['name']} | {s['m']}×{s['k']}×{s['n']} | {'T' if s['aTransposed'] else 'N'} "
            f"| {'T' if s['bTransposed'] else 'N'} | {gmacs:.4f} | {prev_cell} | {naive:.3f} "
            f"| {'yes' if s['bitIdentical'] else 'NO'} | {s.get('maxRelError', 0.0):.1e} |"
        )
    prev_geo = f"{geomean(vs_prev):.3f}" if vs_prev else "-"
    lines.append(f"| **geomean** | | | | | {prev_geo} | {geomean(vs_naive):.3f} | | |")
    if vs_prev:
        lines += ["", f"K5: geomean vs prev {prev_geo}, worst shape {min(vs_prev):.3f} (gate: >= 0.95)"]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cur", required=True, help="jj revision under test")
    parser.add_argument("--prev", help="jj revision of the previous kernel")
    parser.add_argument("--repo", type=Path, default=Path.cwd(), help="jj repo to add workspaces from")
    parser.add_argument("--work-root", type=Path, help="parent of the per-revision workspaces (default: repo's parent)")
    parser.add_argument("--fetch", metavar="REMOTE", help="jj git fetch from this remote first")
    parser.add_argument("--preset", default="examples_release")
    parser.add_argument("--prev-preset", help="preset of the previous revision (default: --preset)")
    parser.add_argument("--cc", default="gcc", help="C compiler (the dev shell exports CC=clang; timings use gcc)")
    parser.add_argument("--shapes", default="kwt")
    parser.add_argument("--reps", type=int, default=10)
    parser.add_argument("--cpu", type=int, default=2, help="CPU to pin with taskset; -1 runs unpinned")
    parser.add_argument("--out", type=Path, required=True, help="directory for the JSONs and table.md")
    args = parser.parse_args()

    repo = args.repo.resolve()
    work_root = (args.work_root or repo.parent).resolve()
    # the bench writes its JSON from the workspace's cwd, this script reads it from its own
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.fetch:
        run(["jj", "git", "fetch", "--remote", args.fetch], cwd=repo)

    results, ids = {}, {}
    prev_preset = args.prev_preset or args.preset
    for role, rev, preset in (("prev", args.prev, prev_preset), ("cur", args.cur, args.preset)):
        if rev is None:
            continue
        ids[role] = run(["jj", "log", "--no-graph", "-r", rev, "-T", "commit_id.short(12)"], cwd=repo).strip()
        ws = checkout(repo, work_root, ids[role])
        results[role] = build_and_run(ws, preset, args, args.out / f"{role}-{ids[role]}.json")

    text = table(results["cur"], results.get("prev"), ids["cur"], ids.get("prev"))
    text += f"\npreset {args.preset} (prev {prev_preset}), shapes {args.shapes}, reps {args.reps}, cpu {args.cpu}\n"
    (args.out / "table.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
