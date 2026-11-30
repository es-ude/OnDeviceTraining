"""KWT-1 sweep: every C and PyTorch run that compare.py reads, several at a time.

The grid, all on data A with the recipe of README.md (320 epochs = 23,040 updates):
- kwt_c_s<seed>: the C program, micro-batch 64, SpecAugment (data A's mask streams);
- kwt_twin_r1_s<seed>: the twin with the same SpecAugment (rung R1, the H1 partner);
- kwt_twin_r0_s<seed>: the twin without augmentation (rung R0, the twin-side pair to TC-ResNet8);
- mem_<m>_<store|recompute>: one-epoch C runs on the ODT_MEM_PROFILE build at micro-batch
  m in {1, 64}, attention probabilities stored or recomputed, with SpecAugment like kwt_c (its
  ring and mask rows are training memory of that arm);
- tcr_mem_100: not KWT, the TC-ResNet8 C program (A / full, its own recipe) for one epoch on the
  ODT_MEM_PROFILE build at micro-batch 100 with the same SpecAugment, so compare.py's cost table
  sets two heaps side by side that both hold the ring and mask rows. The TC-ResNet8 sweep's own
  memory runs train without augmentation; this one is logged here, beside the KWT runs.
Seeds 0-9: the mask streams exist for those only.

C runs use optimized builds, `examples_release` for training and `examples_release_memprofile`
for the memory runs, both configured and built here before any run, so a stale binary is never
timed. Every C run is single-threaded, so --jobs is the number of cores the sweep claims; more
than 30 is refused. The twin runs on the GPU when there is one, where runs side by side are
slower than one after the other: run them apart with `--only 'kwt_twin_*' --jobs 1`. The twin
directories are named as the rung runs (R0_s<seed>, R1_s<seed>), so those logs can be copied in.

A run whose log is complete (it loads, and its final.epochs_completed is the run's epoch count,
or it recorded a divergence) is skipped, so a killed sweep resumes where it stopped; a partial log
is rerun. config.epochs is not read: the C program writes the planned count there.

    uv run examples/kws_kwt/run_sweep.py --dry-run
    uv run examples/kws_kwt/run_sweep.py --jobs 10 [--only 'kwt_c_*']
    uv run examples/kws_kwt/run_sweep.py --time-one --jobs 10
"""
from __future__ import annotations

import argparse
import fnmatch
import heapq
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT))
from examples._shared.log_schema import load_log  # noqa: E402

DATA_A = REPO_ROOT / "examples/kws_mfcc/data/12class_paper"
# Data A's training split and the recipe's batch, as constants so the grid needs no data files.
BATCH = 512
ITERS = 36_923 // BATCH  # 72 updates per epoch
RUN_EPOCHS = 320
SEEDS = tuple(range(10))
C_MICRO_BATCH = 64
MEM_MICRO_BATCHES = (1, 64)
TCR_MEM_MICRO_BATCH = 100  # the TC-ResNet8 sweep's micro-batch, its whole batch
MAX_JOBS = 30
TIMING_EPOCHS = 3

KINDS = ("c", "twin_r1", "twin_r0", "mem", "tcr_mem")
TRAIN_PRESET = "examples_release"
MEM_PRESET = "examples_release_memprofile"
C_TARGET = "train_c_kws_kwt"
TCR_TARGET = "train_c_kws_tcresnet8"
TWIN = HERE / "train_pytorch.py"
DEFAULT_LOGS = HERE / "logs" / "sweep"
TIMING_LOGS = HERE / "logs" / "timing"
# knobs a run sets itself; any exported value is dropped first
KNOBS = ("KWT_SEED", "KWT_MICROBATCH", "KWT_STEPS", "KWT_OUT", "KWT_SPECAUG",
         "KWT_RECOMPUTE_PROBS", "KWT_SAME_START", "KWT_SAME_START_STEPS", "KWT_SAME_START_TRACE")


def c_binary(preset: str, target: str = C_TARGET) -> Path:
    example = "kws_tcresnet8" if target == TCR_TARGET else "kws_kwt"
    return REPO_ROOT / "build" / preset / "examples" / example / target


@dataclass(frozen=True)
class Run:
    kind: str  # one of KINDS
    seed: int
    micro_batch: int = C_MICRO_BATCH  # C only; the twin keeps its default (512)
    recompute: bool = False  # C only: KWT_RECOMPUTE_PROBS
    epochs: int | None = None  # None: the recipe's 320, or 1 for a memory run

    @property
    def impl(self) -> str:
        return "pytorch" if self.kind.startswith("twin") else "c"

    @property
    def name(self) -> str:
        if self.kind == "mem":
            return f"mem_{self.micro_batch}_{'recompute' if self.recompute else 'store'}"
        if self.kind == "tcr_mem":
            return f"tcr_mem_{self.micro_batch}"
        return f"kwt_{self.kind}_s{self.seed}"

    def out_dir(self, root: Path) -> Path:
        if self.kind.startswith("twin"):
            return root / f"R{self.kind[-1]}_s{self.seed}"
        return root / self.name

    def log_path(self, root: Path) -> Path:
        return self.out_dir(root) / f"{self.impl}.json"

    def expected_epochs(self) -> int:
        if self.epochs is not None:
            return self.epochs
        return 1 if self.kind in ("mem", "tcr_mem") else RUN_EPOCHS

    @property
    def build(self) -> tuple[str, str]:
        """The (preset, target) of a C run's binary."""
        if self.kind == "tcr_mem":
            return MEM_PRESET, TCR_TARGET
        return (MEM_PRESET if self.kind == "mem" else TRAIN_PRESET), C_TARGET

    def command(self) -> list[str]:
        if self.impl == "pytorch":
            return ["uv", "run", str(TWIN)]
        return [str(c_binary(*self.build))]

    def env(self, root: Path) -> dict[str, str]:
        if self.kind == "tcr_mem":
            return self._tcr_env(root)
        env = {k: v for k, v in os.environ.items() if k not in KNOBS}
        env.update(KWS_DATA_DIR=str(DATA_A), KWT_SEED=str(self.seed),
                   KWT_OUT=str(self.out_dir(root)), OMP_NUM_THREADS="1")
        if self.kind != "twin_r0":
            env["KWT_SPECAUG"] = str(DATA_A)
        if self.impl == "c":
            env["KWT_MICROBATCH"] = str(self.micro_batch)
            if self.recompute:
                env["KWT_RECOMPUTE_PROBS"] = "1"
        if self.expected_epochs() != RUN_EPOCHS:
            env["KWT_STEPS"] = str(self.expected_epochs() * ITERS)
        return env

    def _tcr_env(self, root: Path) -> dict[str, str]:
        """The TC-ResNet8 sweep's own knobs for this run, but logged under this sweep's root: that
        sweep's Run gives an augmented memory run the plain one's folder, so there they would mix."""
        from examples.kws_tcresnet8.run_sweep import Run as TcrRun

        tcr = TcrRun("A", "full", "c", self.micro_batch, self.seed, memory=True,
                     epochs=self.expected_epochs(), spec_aug=True)
        env = {k: v for k, v in tcr.env(root).items() if k not in KNOBS}
        env["TCR_OUT"] = str(self.out_dir(root))
        return env


def sweep_grid() -> list[Run]:
    runs = [Run(kind, s) for kind in ("c", "twin_r1", "twin_r0") for s in SEEDS]
    runs += [Run("mem", 0, micro_batch=m, recompute=r)
             for m in MEM_MICRO_BATCHES for r in (False, True)]
    runs.append(Run("tcr_mem", 0, micro_batch=TCR_MEM_MICRO_BATCH))
    return runs


def is_complete(run: Run, root: Path) -> bool:
    path = run.log_path(root)
    if not path.exists():
        return False
    try:
        log = load_log(path)
    except (ValueError, KeyError):
        return False  # a run killed mid-way leaves C's incrementally written log unparseable
    final = log.get("final")
    if final is None:
        return False
    # a run stopped on a non-finite loss is a recorded result, not one to rerun
    return final.get("diverged", 0) == 1 or final.get("epochs_completed") == run.expected_epochs()


def select(runs: list[Run], only: str | None) -> list[Run]:
    if not only:
        return runs
    patterns = [p for p in only.split(",") if p]
    return [r for r in runs if any(fnmatch.fnmatchcase(r.name, p) for p in patterns)]


def c_builds(runs: list[Run]) -> set[tuple[str, str]]:
    return {r.build for r in runs if r.impl == "c"}


def build_c(builds: set[tuple[str, str]]) -> None:
    for preset, target in sorted(builds):
        if not (REPO_ROOT / "build" / preset / "CMakeCache.txt").exists():
            subprocess.run(["cmake", "--preset", preset], cwd=REPO_ROOT, check=True)
        subprocess.run(["cmake", "--build", "--preset", preset, "--target", target],
                       cwd=REPO_ROOT, check=True)


def execute(run: Run, root: Path) -> tuple[Run, int, float]:
    out = run.out_dir(root)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    with open(out / f"{run.impl}.txt", "w") as console:
        rc = subprocess.run(run.command(), env=run.env(root), cwd=REPO_ROOT, stdout=console,
                            stderr=subprocess.STDOUT).returncode
    (out / "wall.json").write_text(json.dumps({"process_wall_s": time.monotonic() - t0}))
    return run, rc, time.monotonic() - t0


def run_all(runs: list[Run], root: Path, jobs: int) -> list[tuple[Run, int, float]]:
    build_c(c_builds(runs))
    results = []
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(execute, r, root) for r in runs]
        for fut in as_completed(futures):
            run, rc, wall = fut.result()
            status = "ok" if rc == 0 and is_complete(run, root) else f"FAILED rc={rc}"
            if status == "ok" and load_log(run.log_path(root))["final"].get("diverged", 0):
                status = "ok (diverged, recorded)"
            print(f"[{len(results) + 1}/{len(runs)}] {run.name}: {status} ({wall:.0f} s)",
                  flush=True)
            results.append((run, rc, wall))
    return results


def lpt_makespan(durations: list[float], workers: int) -> float:
    """Wall time of longest-first greedy scheduling on `workers` slots (what run_all does)."""
    slots = [0.0] * workers
    for d in sorted(durations, reverse=True):
        heapq.heapreplace(slots, slots[0] + d)
    return max(slots)


def time_one(jobs: int) -> int:
    """Time the C arm under the sweep's load and project the C sweep (10 x kwt_c).

    `jobs` copies of a kwt_c probe (TIMING_EPOCHS epochs, seeds cycling over 0-9) run side by
    side, as the sweep will run them; --jobs 1 gives the solo number. s/epoch is a probe's fastest
    logged epoch (epoch 0 carries warm-up; on macOS CLOCK_MONOTONIC also counts host sleep), the
    projection takes the slowest probe. Probes live under jobs<N>/, so a solo number and a
    loaded one never mix; a probe with a complete log is reused, so delete logs/timing after a
    rebuild that changes speed."""
    probes = [(TIMING_LOGS / f"jobs{jobs}" / f"slot{i}", Run("c", SEEDS[i % len(SEEDS)], epochs=TIMING_EPOCHS))
              for i in range(jobs)]
    pending = [(root, p) for root, p in probes if not is_complete(p, root)]
    if pending:
        build_c({(TRAIN_PRESET, C_TARGET)})
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            for run, rc, _ in pool.map(lambda rp: execute(rp[1], rp[0]), pending):
                if rc != 0:
                    print(f"{run.name}: FAILED rc={rc}")
                    return 1
    rows = []
    for root, probe in probes:
        if not is_complete(probe, root):
            print(f"{root.name}/{probe.name}: incomplete log, see {probe.out_dir(root)}")
            return 1
        wall = json.loads((probe.out_dir(root) / "wall.json").read_text())["process_wall_s"]
        epoch_s = [e["wall_s"] for e in load_log(probe.log_path(root))["epochs"]]
        per_epoch = float(min(epoch_s))
        overhead = max(wall - len(epoch_s) * per_epoch, 0.0)
        rows.append((per_epoch, overhead))
        print(f"{root.name} seed {probe.seed}: wall {wall:.1f} s for {len(epoch_s)} epochs "
              f"(logged {', '.join(f'{s:.1f}' for s in epoch_s)} s), {per_epoch:.1f} s/epoch, "
              f"load+test {overhead:.1f} s", flush=True)
    per_epoch, overhead = max(rows)
    per_run = overhead + RUN_EPOCHS * per_epoch
    c_runs = [r for r in sweep_grid() if r.kind == "c"]
    sweep = lpt_makespan([per_run] * len(c_runs), jobs)
    print(f"\nprojection (slowest probe, {jobs} side by side): {per_epoch:.1f} s/epoch, one run "
          f"{per_run / 3600:.1f} h, the C sweep ({len(c_runs)} runs on {jobs} slots) "
          f"{sweep / 3600:.1f} h = {sweep / 86400:.2f} d")
    if per_run > 4 * 86400 or sweep > 5 * 86400:
        print("K4: above 4 days per run or 5 days per sweep -> stop, report to Leo")
    elif per_run <= 48 * 3600 and sweep <= 3 * 86400:
        print("within the targets (run <= 48 h, sweep <= 3 d) -> proceed")
    else:
        print("between the targets and the K4 limits -> report, proceed only on Leo's word")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--jobs", type=int, default=10,
                        help=f"runs side by side, 1 to {MAX_JOBS} (each C run takes one core)")
    parser.add_argument("--only", help="comma-separated globs over run names, e.g. 'kwt_c_*'")
    parser.add_argument("--logs", type=Path, default=DEFAULT_LOGS)
    parser.add_argument("--time-one", action="store_true",
                        help=f"time {TIMING_EPOCHS} epochs of --jobs C probes side by side into "
                             f"{TIMING_LOGS.relative_to(REPO_ROOT)} and project the C sweep; "
                             "runs nothing else")
    parser.add_argument("--dry-run", action="store_true", help="list the pending runs")
    args = parser.parse_args(argv)
    if not 1 <= args.jobs <= MAX_JOBS:
        parser.error(f"--jobs must be in [1, {MAX_JOBS}]")
    args.logs = args.logs.resolve()  # the runs work from the repo root

    if args.time_one:
        return time_one(args.jobs)

    runs = select(sweep_grid(), args.only)
    pending = sorted((r for r in runs if not is_complete(r, args.logs)),
                     key=Run.expected_epochs, reverse=True)
    print(f"{len(runs)} runs selected, {len(runs) - len(pending)} complete, "
          f"{len(pending)} to run with {args.jobs} jobs into {args.logs}")
    if args.dry_run:
        for r in pending:
            print(f"  {r.name}")
        return 0
    results = run_all(pending, args.logs, args.jobs)
    failed = [r.name for r, rc, _ in results if rc != 0 or not is_complete(r, args.logs)]
    if failed:
        print(f"{len(failed)} runs failed: {', '.join(sorted(failed))}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
