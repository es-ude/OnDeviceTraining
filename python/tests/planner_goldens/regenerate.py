"""Rewrites the planner's C reference outputs (goldens) from the built example trainers.

Run after `cmake --build --preset examples`, with the HAR and mnist_cnn data prepared (the
trainers load their dataset before they dump or plan; they run from the repository root).
kws_tcresnet8 needs no data: it dumps and plans from PLAN_MODE_VARIABLES alone.

    uv run python -B python/tests/planner_goldens/regenerate.py

Writes, per model, `<model>.problem.json` (the trainer's stdout under DUMP_PROBLEM=1),
`<model>.problem.hash` (its stderr line) and `<model>.dry_plan.txt` (one DRY_PLAN line per
plan of a fixed sample and of the planner's frontier, REMAT_STORAGE=arena). These files are
C output: never edit them by hand. A trainer that refuses a plan stops the run with its
message, so every frontier plan in the goldens is one C accepts.
"""
import json
import os
import random
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BUILD = ROOT / "build/examples/examples"
TRAINERS = {
    "har": BUILD / "har_classifier/train_c_har_classifier",
    "har_finetune": BUILD / "har_classifier/train_c_har_classifier_finetune",
    "mnist_cnn": BUILD / "mnist_cnn/train_c_mnist_cnn",
    "har_residual": BUILD / "har_classifier/train_c_har_residual",
    "kws_tcresnet8": BUILD / "kws_tcresnet8/train_c_kws_tcresnet8",
}
# Every run of the model gets these: the TC-ResNet8 trainer's data-free plan mode (setup A's
# input length and class count) at the batch of 1 the problem is written at.
PLAN_MODE_VARIABLES = {
    "kws_tcresnet8": {"TCR_INPUT_LEN": "98", "TCR_NUM_CLASSES": "12", "TCR_MICROBATCH": "1"},
}


def run_trainer(model: str, variables: dict[str, str]) -> subprocess.CompletedProcess:
    """One trainer run with only PATH, HOME, KWS_DATA_DIR (when set), the model's plan-mode
    variables and the given variables set."""
    env = {"PATH": os.environ.get("PATH", ""), "HOME": os.environ.get("HOME", "")}
    if "KWS_DATA_DIR" in os.environ:
        env["KWS_DATA_DIR"] = os.environ["KWS_DATA_DIR"]
    env.update(PLAN_MODE_VARIABLES.get(model, {}))
    env.update(variables)
    done = subprocess.run([str(TRAINERS[model])], cwd=ROOT, env=env, capture_output=True,
                          timeout=600)
    if done.returncode != 0:
        # C's error macros print to stdout.
        said = (done.stdout + done.stderr).decode(errors="replace").strip()
        sys.exit(f"regenerate: {model} {variables} exited {done.returncode}: {said}")
    return done


def write_problem(model: str) -> None:
    done = run_trainer(model, {"DUMP_PROBLEM": "1"})
    (HERE / f"{model}.problem.json").write_bytes(done.stdout)
    (HERE / f"{model}.problem.hash").write_bytes(done.stderr)


def forced_acts(doc: dict) -> set[int]:
    """The ACTs every plan C runs keeps, read off the dumped problem: ACT n, every ACT j < n
    whose readers are not exactly node j (C refuses a retain list that drops one), and every
    output of a tracked, unfrozen BatchNorm1d (its forward must not run twice)."""
    layers = doc["layers"]
    n = len(layers)
    readers = {j: set() for j in range(n + 1)}
    for node, layer in enumerate(layers):
        for b in layer.get("inputs", [node]):
            readers[b].add(node)
    forced = {j for j in range(1, n) if readers[j] != {j}}
    forced |= {j + 1 for j, layer in enumerate(layers) if layer["type"] == "BATCHNORM1D"
               and layer["trackRunningStats"] and not layer["frozen"]}
    return forced | {n}


def sample_plans(model: str, doc: dict) -> list[str]:
    """Per in-place setting (a DAG has none: C refuses in-place dx on one): keep all, keep
    only the forced ACTs, each other inner ACT kept with them, and 32 seeded random masks
    (the forced ACTs always kept)."""
    n = len(doc["layers"])
    forced = forced_acts(doc)
    dag = any("inputs" in layer for layer in doc["layers"])
    plans = []
    for suffix in ("",) if dag else ("", "+inplace"):
        rng = random.Random(f"{model}{suffix}")
        masks = [set(range(1, n + 1)), forced] + [{j} | forced for j in range(1, n)]
        masks += [{j for j in range(1, n) if rng.random() < 0.5} | forced for _ in range(32)]
        for kept in masks:
            plan = "retain:" + ",".join(map(str, sorted(kept))) + suffix
            if plan not in plans:
                plans.append(plan)
    return plans


def write_dry_plans(model: str, plans: list[str]) -> None:
    lines = []
    for plan in plans:
        done = run_trainer(model, {"REMAT_STORAGE": "arena", "REMAT_PLAN": plan, "DRY_PLAN": "1"})
        line = done.stdout.decode()
        if not line.startswith("DRY_PLAN ") or line.count("\n") != 1:
            sys.exit(f"regenerate: {model} {plan}: expected one DRY_PLAN line, got {line!r}")
        lines.append(line)
    (HERE / f"{model}.dry_plan.txt").write_text("".join(lines))


def frontier_plans(model: str) -> list[str]:
    """Every frontier plan the planner computes from the problem just written, with and without
    in-place dx (a DAG's space has no in-place setting, so both give one frontier): the parity
    tests need C's line for each. The planner chooses these plans itself; the FRONTIER table in
    test_planner_frontier.py, pinned from a second derivation, is what keeps that honest, so
    never replace it with this function's output."""
    sys.path.insert(0, str(ROOT / "python"))
    from odt.planner import PlanSpace, load_problem
    from odt.planner.frontier import frontier

    problem = load_problem(HERE / f"{model}.problem.json")
    return [point.plan.to_remat_plan() for allow in (True, False)
            for point in frontier(PlanSpace.build(problem, 1, allow))]


def main() -> None:
    for model in TRAINERS:
        write_problem(model)
        doc = json.loads((HERE / f"{model}.problem.json").read_bytes())
        plans = sample_plans(model, doc)
        plans += [p for p in dict.fromkeys(frontier_plans(model)) if p not in plans]
        write_dry_plans(model, plans)
        print(f"regenerate: {model}: problem and {len(plans)} DRY_PLAN lines written")


if __name__ == "__main__":
    main()
