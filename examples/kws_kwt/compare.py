"""Compare the KWT-1 sweep (run_sweep.py): C against the twin, KWT-1 against TC-ResNet8.

- H1 (gate K3): C (kwt_c) against the twin with the same SpecAugment (rung R1) over 10 seeds.
  K3 fires when |mean(C) - mean(twin)| >= 1 pooled standard deviation, or when C is worse than
  the twin on >= 8 seeds (paired by seed, over the seeds both sides finished), or when a seed
  both sides ran diverged on one side only (a seed one side has not run yet is missing, not
  divergence), or divergence leaves a side with fewer than two finished seeds.
- H2 (reported, not gated): mean(KWT-1 C) - mean(TC-ResNet8 C), both with the same SpecAugment
  stream, with a Welch 95 % confidence interval; the TC-ResNet8 side is its sweep's
  A_full_specaug arm (--tcr-logs).
- The twin-side pair without augmentation, labelled "twin": KWT-1 rung R0 against the TC-ResNet8
  twin on A / full (its sweep's logs when present, else the 96.18 % aggregate).
- Cost columns per model: parameters, training MACs per sample, training heap (both models with
  SpecAugment: mem_64_store and this sweep's tcr_mem_100), training wall time per run (the sum of
  the logged epoch times: load and test excluded; workstation runs only).
- The memory table: the training heap (heap peak minus the dataset and the loader index) of the
  mem_* runs, with the remat plan each run logged, next to an analytic split (analytic_memory)
  and the residual. The split's activation part counts every node output (the STORE_ALL set):
  under LIVENESS it is an upper bound, the measured heap is the real number, and the residual
  can be negative.
- Loss and validation curves, mean over seeds.

Diverged seeds are listed and kept out of every statistic. Only complete logs count.

    uv run examples/kws_kwt/compare.py [--logs DIR] [--tcr-logs DIR] [--plots DIR]

Exits 1 when K3 fires.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT))
from examples._shared.log_schema import RunLog, load_log  # noqa: E402
from examples.kws_kwt import run_sweep  # noqa: E402
from examples.kws_kwt.run_sweep import MEM_MICRO_BATCHES, SEEDS, Run, is_complete  # noqa: E402

TCR_LOGS = REPO_ROOT / "examples/kws_tcresnet8/logs/sweep"
# The TC-ResNet8 twin on data A, full width, no augmentation (10 seeds, mean and std in %), as
# the KWT design spec quotes it (section 2, the odt-531 sweep's aggregation): printed only when
# its sweep's logs are not at hand. The later workstation sweep in kws_tcresnet8/README.md has
# 96.30 +- 0.19.
TCR_TWIN_A_FULL = (96.18, 0.16, 10)
# Training MACs per sample (forward + input gradient + weight gradient), design estimates.
KWT_TRAIN_MACS = 221e6
TCR_TRAIN_MACS = 4.6e6
K3_WORSE_SEEDS = 8  # of 10

# KWT-1 geometry for the analytic memory split (train_c.c)
KWT_PARAMS = 607_308
TOKENS, D_MODEL, MLP_DIM, BLOCKS, FRAMES, MFCC = 99, 64, 256, 12, 98, 40
CLASSES = 12
F32 = 4


def pooled_std(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    dof = len(a) + len(b) - 2
    return float(np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / dof))


def welch_ci(a: np.ndarray, b: np.ndarray, level: float = 0.95) -> tuple[float, float, float]:
    """mean(a) - mean(b) and its Welch confidence interval (unequal variances,
    Welch-Satterthwaite degrees of freedom). Both sets need at least two values."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = math.sqrt(va + vb)
    dof = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    half = float(stats.t.ppf(0.5 + level / 2, dof)) * se
    diff = float(a.mean() - b.mean())
    return diff, diff - half, diff + half


def is_diverged(log: RunLog) -> bool:
    return bool(log["final"].get("diverged", 0))


def load_kind(root: Path, kind: str) -> tuple[dict[int, RunLog], list[int]]:
    """The kind's complete logs by seed (diverged ones included), and the missing seeds."""
    logs, missing = {}, []
    for seed in SEEDS:
        run = Run(kind, seed)
        if is_complete(run, root):
            logs[seed] = load_log(run.log_path(root))
        else:
            missing.append(seed)
    return logs, missing


def finished(logs: dict[int, RunLog]) -> dict[int, float]:
    """Test accuracy by seed of the runs that trained to the end; a diverged run's accuracy is
    not a sample of the trained model."""
    return {s: float(log["final"]["test_acc"]) for s, log in logs.items() if not is_diverged(log)}


def h1_verdict(c: dict[int, float], c_div: list[int], twin: dict[int, float],
               twin_div: list[int]) -> dict:
    """H1 on accuracies by seed. k3 is None when a side has fewer than two finished seeds and no
    seed diverged; divergence that leaves no verdict is K3, never "nothing to compare yet"."""
    out = {"k3": None, "reasons": [], "gap": None, "pooled": None, "worse": None, "paired": 0}
    ran_both = (set(c) | set(c_div)) & (set(twin) | set(twin_div))
    one_sided = (set(c_div) ^ set(twin_div)) & ran_both
    if one_sided:
        out["k3"] = True
        out["reasons"].append(f"diverged on one side only on seeds {sorted(one_sided)} (C "
                              f"{sorted(c_div)}, twin {sorted(twin_div)})")
    if len(c) < 2 or len(twin) < 2:
        if c_div or twin_div:
            out["k3"] = True
            out["reasons"].append("diverged seeds leave fewer than two finished seeds on a side")
        return out
    a, b = np.array(list(c.values())), np.array(list(twin.values()))
    out["gap"], out["pooled"] = float(a.mean() - b.mean()), pooled_std(a, b)
    paired = sorted(set(c) & set(twin))
    out["paired"] = len(paired)
    out["worse"] = sum(c[s] < twin[s] for s in paired)
    if abs(out["gap"]) >= out["pooled"]:
        out["reasons"].append("gap >= 1 pooled SD")
    # an absolute count, as the rule reads: on fewer pairs it cannot fire
    if out["worse"] >= K3_WORSE_SEEDS:
        out["reasons"].append(f"C worse on {out['worse']}/{len(paired)} seeds")
    out["k3"] = bool(out["reasons"])
    return out


def fmt_acc(accs: dict[int, float] | np.ndarray, diverged: list[int] = ()) -> str:
    a = np.array(list(accs.values()) if isinstance(accs, dict) else accs, dtype=float)
    div = f", {len(diverged)} div" if diverged else ""
    if len(a) == 0:
        return f"- (n=0{div})"
    std = f"{100 * a.std(ddof=1):.2f}" if len(a) > 1 else "n/a"
    return f"{100 * a.mean():.2f} +- {std} (n={len(a)}{div})"


def h1_report(root: Path) -> dict:
    c_logs, c_missing = load_kind(root, "c")
    t_logs, t_missing = load_kind(root, "twin_r1")
    c, t = finished(c_logs), finished(t_logs)
    c_div = sorted(set(c_logs) - set(c))
    t_div = sorted(set(t_logs) - set(t))
    v = h1_verdict(c, c_div, t, t_div)
    print("H1, C against the twin (both SpecAugment, rung R1); final-step test accuracy [%], mean "
          "+- std over the finished seeds:")
    for label, missing, div in (("C", c_missing, c_div), ("twin R1", t_missing, t_div)):
        if missing or div:
            print(f"  note {label}: missing seeds {missing}, diverged seeds {div}")
    print(f"  C       {fmt_acc(c, c_div)}")
    print(f"  twin R1 {fmt_acc(t, t_div)}")
    if v["gap"] is not None:
        print(f"  C - twin {100 * v['gap']:+.2f}, pooled SD {100 * v['pooled']:.2f}, C worse on "
              f"{v['worse']}/{v['paired']} paired seeds (the seed rule fires at "
              f">= {K3_WORSE_SEEDS})")
    verdict = {None: "n/a", True: "K3 FIRES: " + "; ".join(v["reasons"]), False: "pass"}
    print(f"  verdict: {verdict[v['k3']]}")
    v["k3"] = bool(v["k3"])
    v["c"], v["twin"] = c, t
    return v


def tcr_arm(tcr_root: Path, side: str, spec_aug: bool) -> dict[int, float]:
    """TC-ResNet8 A / full at micro-batch 100, finished seeds only."""
    from examples.kws_tcresnet8.run_sweep import Run as TcrRun
    from examples.kws_tcresnet8.run_sweep import is_complete as tcr_complete

    out = {}
    for seed in SEEDS:
        run = TcrRun("A", "full", side, 100, seed, spec_aug=spec_aug)
        if tcr_complete(run, tcr_root):
            log = load_log(run.log_path(tcr_root))
            if not is_diverged(log):
                out[seed] = float(log["final"]["test_acc"])
    return out


def fmt_welch(a: dict[int, float], b: dict[int, float]) -> str:
    if len(a) < 2 or len(b) < 2:
        return "n/a (fewer than two seeds on a side)"
    diff, lo, hi = welch_ci(np.array(list(a.values())), np.array(list(b.values())))
    return f"{100 * diff:+.2f} pp, Welch 95 % CI [{100 * lo:+.2f}, {100 * hi:+.2f}]"


def h2_report(kwt_c: dict[int, float], tcr_root: Path) -> None:
    tcr = tcr_arm(tcr_root, "c", spec_aug=True)
    print("\nH2, KWT-1 against TC-ResNet8, both C with the same SpecAugment stream (reported, not "
          "gated):")
    print(f"  KWT-1 C      {fmt_acc(kwt_c)}")
    print(f"  TC-ResNet8 C {fmt_acc(tcr)}  ({tcr_root}, A_full_specaug)")
    print(f"  KWT-1 - TC-ResNet8: {fmt_welch(kwt_c, tcr)}")


def twin_pair_report(root: Path, tcr_root: Path) -> None:
    r0 = finished(load_kind(root, "twin_r0")[0])
    tcr = tcr_arm(tcr_root, "pytorch", spec_aug=False)
    print("\ntwin: KWT-1 rung R0 against the TC-ResNet8 twin, both PyTorch, no augmentation:")
    print(f"  KWT-1 twin R0      {fmt_acc(r0)}")
    if tcr:
        print(f"  TC-ResNet8 twin    {fmt_acc(tcr)}  ({tcr_root})")
        print(f"  KWT-1 - TC-ResNet8: {fmt_welch(r0, tcr)}")
    else:
        mean, std, n = TCR_TWIN_A_FULL
        print(f"  TC-ResNet8 twin    {mean:.2f} +- {std:.2f} (n={n}, quoted from the KWT "
              f"design spec section 2, odt-531 sweep aggregation: no logs in {tcr_root})")
        if r0:
            print(f"  KWT-1 - TC-ResNet8: {100 * np.mean(list(r0.values())) - mean:+.2f} pp")


def train_heap(path: Path) -> int | None:
    try:
        return int(load_log(path)["memory"]["train_heap_peak_b"])
    except (OSError, ValueError, KeyError):
        return None


def training_wall_s(logs: list[RunLog]) -> float | None:
    """Mean training wall time per run over the runs that did not diverge."""
    kept = [log for log in logs if not is_diverged(log)]
    if not kept:
        return None
    return float(np.mean([sum(e["wall_s"] for e in log["epochs"]) for log in kept]))


def cost_report(root: Path, tcr_root: Path) -> None:
    from examples.kws_tcresnet8.run_sweep import Run as TcrRun
    from examples.kws_tcresnet8.run_sweep import is_complete as tcr_complete

    kwt_logs = list(load_kind(root, "c")[0].values())
    tcr_runs = [TcrRun("A", "full", "c", 100, s, spec_aug=True) for s in SEEDS]
    tcr_logs = [load_log(r.log_path(tcr_root)) for r in tcr_runs if tcr_complete(r, tcr_root)]
    # Both heaps from this sweep's memory runs: the TC-ResNet8 sweep's own memory runs train
    # without SpecAugment, so their heap lacks the ring and mask rows the KWT heap holds.
    kwt_heap = train_heap(Run("mem", 0, micro_batch=64).log_path(root))
    tcr_heap = train_heap(Run("tcr_mem", 0, micro_batch=run_sweep.TCR_MEM_MICRO_BATCH).log_path(root))

    def cell(v, fmt):
        return "-" if v is None else fmt(v)

    print("\nCost (MACs: design estimates; heap: ODT_MEM_PROFILE training heap at the sweep's "
          "micro-batch, both with SpecAugment's ring and mask rows; wall: mean over seeds of the "
          "logged epoch times, workstation runs):")
    print(f"{'model':<14} {'params':>9} {'train MACs':>11} {'heap MiB':>9} {'m':>4} "
          f"{'wall h/run':>11}")
    for name, logs, macs, heap, m in (("KWT-1 C", kwt_logs, KWT_TRAIN_MACS, kwt_heap, 64),
                                      ("TC-ResNet8 C", tcr_logs, TCR_TRAIN_MACS, tcr_heap, 100)):
        params = logs[0]["config"].get("num_params") if logs else None
        print(f"{name:<14} {cell(params, lambda v: f'{v:,}'):>9} {macs / 1e6:>10.1f}M "
              f"{cell(heap, lambda v: f'{v / 2**20:.2f}'):>9} {m:>4} "
              f"{cell(training_wall_s(logs), lambda v: f'{v / 3600:.2f}'):>11}")


def analytic_memory(micro_batch: int, recompute: bool, spec_aug: bool = True) -> dict[str, int]:
    """The C program's training memory in bytes, FLOAT32, by part. Fine for checking the measured
    heap's order and the store/recompute difference; it is not exact: graph metadata, LayerNorm
    statistics, gradient wires and the evaluation plan are not modelled (the residual).

    - params, grads, m+v: 1, 1, 2 values per parameter;
    - saved activations: every node output for the micro-batch (the STORE_ALL plan; the program
      trains under LIVENESS, which frees some of them early, so this part is an upper bound and
      the residual can be negative), plus each attention layer's qkv and context for the
      micro-batch (evaluation runs in chunks of the training micro-batch, so nothing is sized for
      more rows);
    - score matrix: the attention probabilities, m x T x T per layer when stored, one T x T slab
      when recomputed;
    - scratch: each attention layer's backward buffers dQkv, dContext, dScores;
    - SpecAugment: the 512-sample masked ring and one epoch of mask rows."""
    rows = micro_batch
    t, d = TOKENS, D_MODEL
    node_outputs = (D_MODEL * FRAMES + t * d  # projection, tokens
                    + BLOCKS * (6 * t * d + 2 * t * MLP_DIM)  # att add ln ffn2 add ln; ffn1 gelu
                    + d + 2 * CLASSES)  # select, head, softmax
    parts = {
        "params": KWT_PARAMS * F32,
        "grads": KWT_PARAMS * F32,
        "m+v": 2 * KWT_PARAMS * F32,
        "saved act (store_all)": (micro_batch * node_outputs + BLOCKS * rows * t * 4 * d) * F32,
        "scores": BLOCKS * (1 if recompute else rows) * t * t * F32,
        "scratch": BLOCKS * (rows * t * 4 * d + t * t) * F32,
    }
    if spec_aug:
        parts["specaug"] = (run_sweep.BATCH * MFCC * FRAMES + 36_923 * 8) * F32
    return parts


def remat_plan(path: Path) -> str:
    try:
        return str(load_log(path)["config"].get("remat_plan", "-"))
    except (OSError, ValueError, KeyError):
        return "-"


def memory_report(root: Path) -> None:
    print("\nTraining heap (ODT_MEM_PROFILE: heap peak minus the dataset and the loader index; "
          "SpecAugment on, as kwt_c) next to the analytic split [MiB]; residual = measured - "
          "analytic sum; scores share = scores / (saved act + scores). m is the training "
          "micro-batch, and evaluation runs in chunks of m too, so each row is the memory of "
          "training at m:")
    print("'saved act (store_all)' counts every node output: an upper bound under the liveness "
          "plan, which frees outputs early; there the measured heap is the real number, the "
          "residual can be negative and 'scores %' is a lower bound.")
    cols = list(analytic_memory(1, False))
    widths = [max(9, len(c)) for c in cols]
    print(f"{'m':>3} {'probs':<9} {'plan':<10} {'measured':>9} "
          + " ".join(f"{c:>{w}}" for c, w in zip(cols, widths))
          + f" {'residual':>9} {'scores %':>9}")
    for m in MEM_MICRO_BATCHES:
        for recompute in (False, True):
            parts = analytic_memory(m, recompute)
            path = Run("mem", 0, micro_batch=m, recompute=recompute).log_path(root)
            measured = train_heap(path)
            mib = lambda b: f"{b / 2**20:>9.2f}"  # noqa: E731
            residual = "-" if measured is None else mib(measured - sum(parts.values()))
            share = 100 * parts["scores"] / (parts["saved act (store_all)"] + parts["scores"])
            print(f"{m:>3} {'recompute' if recompute else 'store':<9} {remat_plan(path):<10} "
                  f"{'-' if measured is None else mib(measured):>9} "
                  + " ".join(f"{parts[c] / 2**20:>{w}.2f}" for c, w in zip(cols, widths))
                  + f" {residual:>9} {share:>9.1f}")


def plot_curves(out_path: Path, root: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    styles = {"c": ("C (SpecAugment)", "#1f77b4"), "twin_r1": ("twin R1 (SpecAugment)", "#ff7f0e"),
              "twin_r0": ("twin R0 (none)", "#2ca02c")}
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 4.5))
    for kind, (label, color) in styles.items():
        logs = [log for log in load_kind(root, kind)[0].values() if not is_diverged(log)]
        if not logs:
            continue
        n = min(len(log["epochs"]) for log in logs)
        for key, ls in (("train_loss", "-"), ("val_loss", "--")):
            curves = np.array([[e[key] for e in log["epochs"][:n]] for log in logs])
            ax_loss.plot(curves.mean(axis=0), ls, color=color,
                         label=f"{label} {key.split('_')[0]} (n={len(logs)})")
        acc = np.array([[e["val_acc"] for e in log["epochs"][:n]] for log in logs])
        mean, std = acc.mean(axis=0), acc.std(axis=0)
        ax_acc.plot(mean, color=color, label=f"{label} (n={len(logs)})")
        ax_acc.fill_between(range(n), mean - std, mean + std, color=color, alpha=0.15)
    ax_loss.set(title="loss (train solid, val dashed)", xlabel="epoch", ylabel="loss",
                yscale="log")
    ax_acc.set(title="validation accuracy (+-1 std)", xlabel="epoch", ylabel="accuracy")
    for ax in (ax_loss, ax_acc):
        ax.grid(True, alpha=0.3)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=7)
    fig.suptitle("KWT-1 on data A: mean over seeds")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--logs", type=Path, default=run_sweep.DEFAULT_LOGS)
    parser.add_argument("--tcr-logs", type=Path, default=TCR_LOGS,
                        help="the TC-ResNet8 sweep's logs (H2, the twin pair, the cost row)")
    parser.add_argument("--plots", type=Path, default=HERE / "plots" / "sweep")
    args = parser.parse_args(argv)

    h1 = h1_report(args.logs)
    h2_report(h1["c"], args.tcr_logs)
    twin_pair_report(args.logs, args.tcr_logs)
    cost_report(args.logs, args.tcr_logs)
    memory_report(args.logs)
    args.plots.mkdir(parents=True, exist_ok=True)
    plot_curves(args.plots / "curves.png", args.logs)
    print(f"\ncurves: {args.plots / 'curves.png'}")
    return 1 if h1["k3"] else 0


if __name__ == "__main__":
    sys.exit(main())
