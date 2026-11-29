"""Same-start check: the C program and the PyTorch twin from one initial state.

The twin exports its initial weights and BN buffers, the C program loads them (TCR_SAME_START),
and both train the first steps of epoch 0 in the same keyed sample order with Dropout off and
micro-batch = batch = 100. Passes (exit 0) only when all five checks hold:

1. step 1: |C - PyTorch fp32| / |PyTorch fp32| <= 1e-4 on the first step's loss;
2. one update: per kind (param, momentum, running_mean, running_var),
   d(X) = max over tensors of max|X - t64| / max|t64| against a float64 twin (t64) of the same
   step, and d(C) <= 10 * max(d(t32), 1e-6); a non-finite distance fails. Both twins (t32, t64)
   take C's ReLU on/off decisions in their backward (forward values stay their own), so a ReLU
   input near 0 that rounds to the other side in one implementation cannot fail the check;
3. the decisions: where C's decision differs from the plain float64 twin's, that twin's
   pre-activation is at most 1e-5 in magnitude (a tie, not a wrong sign);
4. traced = untraced: C writes its decisions from a separate traced run (tracedGrads), whose
   state, step loss and eval output must be bit-equal to the untraced run's, the path training
   takes and the one checks 1-3 and 5 read;
5. eval: after that update, C's probabilities are finite, both sides hold exactly the first 200
   validation samples, and C and PyTorch fp32 agree on the argmax of >= 199 of them (running BN
   statistics, no Dropout).

Checks 1 and 5 compare with the plain twin. Check 2 against the plain twins is printed for
information. The 100-step loss curve is printed and saved for information only: float32 rounding
at near-zero ReLU inputs and in BN's batch sums makes any two float32 implementations part within
a few steps.

`--specaug DIR` runs the same check with SpecAugment on both sides (TCR_SPECAUG=DIR): both mask
every training sample with its epoch-0 row of DIR/masks_seed<seed>.npy, and the eval rows stay
unmasked. The files exist for seeds 0-9 only, so pick --seed among them.

    uv run examples/kws_tcresnet8/same_start.py --data A --width full [--specaug DIR --seed 0]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT))
from examples._shared.seeds import SEED  # noqa: E402
from examples.kws_tcresnet8.train_pytorch import (  # noqa: E402
    eval_probs, export_init, load_split, open_spec_aug, paper_step_size_epochs, same_start_model,
    same_start_train, spec_aug_path, training_state)

KINDS = ("param", "momentum", "running_mean", "running_var")
STEP1_REL_TOL = 1e-4
STATE_FACTOR = 10.0
# ~8 float32 ulp: t32 can sit 1 ulp from t64, where a pure 10x bound would be sub-ulp.
STATE_FLOOR = 1e-6
# |t64 pre-activation| up to which C may decide a ReLU element the other way (observed tie: 1.9e-6)
DISPUTE_LIMIT = 1e-5
EVAL_ROWS = 200
EVAL_MIN_AGREE = 199
CURVE_STEPS = 100
CURVE_REL_TOL = 1e-4
DATA = {"A": REPO_ROOT / "examples/kws_mfcc/data/12class_paper",
        "B": REPO_ROOT / "examples/kws_mfcc/data/6class"}
C_BINARY = REPO_ROOT / "build/examples/examples/kws_tcresnet8/train_c_kws_tcresnet8"


def kind_distance(x: list[np.ndarray], ref: list[np.ndarray]) -> float:
    """max over tensors of max|x - ref| / max|ref|: each tensor is scaled by its own largest
    value, since an element-wise relative error is dominated by values near 0. NaN propagates
    (from x, or 0/0 from an all-zero ref), so the caller must reject a non-finite distance."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return float(np.max([np.abs(a - r).max() / np.abs(r).max()
                             for a, r in zip(x, ref, strict=True)]))


def state_check(state_c: dict, state_t32: dict, state_t64: dict) -> dict:
    """Check 2 per kind. state_*: kind -> list of tensors in one order on all three sides."""
    state = {}
    for k in KINDS:
        d_c = kind_distance(state_c[k], state_t64[k])
        d_t32 = kind_distance(state_t32[k], state_t64[k])
        bound = STATE_FACTOR * max(d_t32, STATE_FLOOR)
        state[k] = {"d_c": d_c, "d_t32": d_t32, "bound": bound, "ratio": d_c / bound,
                    "pass": bool(np.isfinite(d_c) and np.isfinite(d_t32) and d_c <= bound)}
    return state


def match_decisions(c_decisions: list[tuple[str, np.ndarray]], twin_names: list[str],
                    twin_shapes: list[tuple[int, ...]]) -> list[np.ndarray]:
    """C's per-ReLU on/off arrays (node order, C node names) as the twin's ReLUs take them, by
    position and name. Exits on a count, name or shape mismatch: a decision applied to the wrong
    layer would make check 2 meaningless."""
    c_names = [n for n, _ in c_decisions]
    if c_names != list(twin_names):
        raise SystemExit(f"ERROR: C's ReLU layers {c_names} do not match the twin's {list(twin_names)}")
    for (name, on), shape in zip(c_decisions, twin_shapes, strict=True):
        if on.shape != tuple(shape):
            raise SystemExit(f"ERROR: C's ReLU {name} holds {on.shape}, the twin's {tuple(shape)}")
    return [on for _, on in c_decisions]


def dispute_report(c_on: list[np.ndarray], pre_t64: list[np.ndarray], names: list[str]) -> dict:
    """Check 3: the elements where C's decision differs from the plain float64 twin's (pre > 0),
    per layer with the largest |pre| among them; passes when no |pre| exceeds DISPUTE_LIMIT."""
    per_layer = []
    for i, (on, pre, name) in enumerate(zip(c_on, pre_t64, names, strict=True)):
        disputed = on != (pre > 0)
        if disputed.any():
            per_layer.append({"layer": i, "name": name, "count": int(disputed.sum()),
                              "max_abs_pre": float(np.abs(pre[disputed]).max())})
    worst = max((d["max_abs_pre"] for d in per_layer), default=0.0)
    return {"count": sum(d["count"] for d in per_layer), "per_layer": per_layer,
            "max_abs_pre": worst, "limit": DISPUTE_LIMIT, "pass": bool(worst <= DISPUTE_LIMIT)}


def traced_check(untraced: dict[str, bytes], traced: dict[str, bytes]) -> dict:
    """Check 4 over the two C runs' output files (name -> bytes): bit-equal, the same names."""
    missing = sorted(set(untraced) ^ set(traced))
    mismatched = sorted(k for k in set(untraced) & set(traced) if untraced[k] != traced[k])
    return {"mismatched": mismatched, "missing": missing, "pass": not missing and not mismatched}


def same_start_verdict(step1_c: float, step1_t32: float, state_c: dict, state_t32: dict,
                       state_t64: dict, probs_c: np.ndarray, probs_t32: np.ndarray, *,
                       disputes: dict, traced: dict) -> dict:
    """The rule of the module docstring. state_t32/state_t64: the twins that took C's ReLU
    decisions; probs_*: [EVAL_ROWS, classes], any other shape fails the eval check;
    disputes/traced: the results of dispute_report and traced_check."""
    step1_rel = float(abs(step1_c - step1_t32) / abs(step1_t32))
    state = state_check(state_c, state_t32, state_t64)
    shape_ok = probs_c.shape == probs_t32.shape and probs_c.ndim == 2 and len(probs_c) == EVAL_ROWS
    agree = int((probs_c.argmax(axis=1) == probs_t32.argmax(axis=1)).sum()) if shape_ok else 0
    probs_finite = bool(np.isfinite(probs_c).all())
    verdict = {
        "step1": {"c": float(step1_c), "t32": float(step1_t32), "rel": step1_rel, "tol": STEP1_REL_TOL,
                  "pass": bool(step1_rel <= STEP1_REL_TOL)},
        "state": state,
        "disputes": disputes,
        "traced": traced,
        "eval": {"agree": agree, "rows": EVAL_ROWS, "min_agree": EVAL_MIN_AGREE,
                 "shape_c": list(probs_c.shape), "shape_t32": list(probs_t32.shape),
                 "shape_ok": shape_ok, "finite": probs_finite,
                 "pass": shape_ok and probs_finite and agree >= EVAL_MIN_AGREE},
    }
    verdict["pass"] = (verdict["step1"]["pass"] and all(s["pass"] for s in state.values())
                       and disputes["pass"] and traced["pass"] and verdict["eval"]["pass"])
    return verdict


def run_c(binary: Path, data_dir: Path, width: str, seed: int, init_dir: Path, steps: int,
          out: Path, spec_aug_dir: Path | None, trace: bool = False) -> None:
    env = dict(os.environ, KWS_DATA_DIR=str(data_dir), TCR_WIDTH=width, TCR_SEED=str(seed),
               TCR_MICROBATCH="100", TCR_OUT=str(out), TCR_SAME_START=str(init_dir),
               TCR_SAME_START_STEPS=str(steps), TCR_SAME_START_TRACE="1" if trace else "0")
    # an exported TCR_SPECAUG must not mask the unmasked check
    env.pop("TCR_SPECAUG", None)
    if spec_aug_dir is not None:
        env["TCR_SPECAUG"] = str(spec_aug_dir)
    subprocess.run([str(binary)], env=env, check=True, cwd=REPO_ROOT)


def load_c_state(state_dir: Path, like: dict) -> dict:
    """The C program's state files, as many per kind as the twin holds."""
    return {k: [np.load(state_dir / f"{k}{i:02d}.npy").astype(np.float64).ravel()
                for i in range(len(like[k]))] for k in KINDS}


def load_c_decisions(relu_dir: Path) -> list[tuple[str, np.ndarray]]:
    """C's ReLU forward outputs of the traced step, <NN>.<node name>.npy with NN the node index,
    as (node name, output > 0) in node order. output > 0 is C's on-decision: its backward zeroes
    the gradient where the input is <= 0, as PyTorch's does."""
    files = sorted(relu_dir.glob("*.npy"), key=lambda f: int(f.name.split(".")[0]))
    return [(f.name.split(".", 1)[1].removesuffix(".npy"), np.load(f) > 0) for f in files]


def c_output_files(run_dir: Path) -> dict[str, bytes]:
    """The bytes of a C one-step run's outputs that checks 1, 2 and 5 read."""
    paths = [run_dir / "step_losses.npy", run_dir / "val_probs.npy",
             *sorted((run_dir / "state").glob("*.npy"))]
    return {str(f.relative_to(run_dir)): f.read_bytes() for f in paths}


def print_state(state: dict) -> None:
    print(f"   {'kind':<13} {'d(C)':>9} {'d(t32)':>9} {'bound':>9} {'d(C)/bound':>10}")
    for k, s in state.items():
        print(f"   {k:<13} {s['d_c']:9.2e} {s['d_t32']:9.2e} {s['bound']:9.2e} {s['ratio']:10.3f}"
              f"  {'PASS' if s['pass'] else 'FAIL'}")


def print_verdict(v: dict) -> None:
    s1 = v["step1"]
    print(f"1. step-1 loss: pytorch {s1['t32']:.7f}  c {s1['c']:.7f}  rel {s1['rel']:.2e} "
          f"(tol {s1['tol']:g})  {'PASS' if s1['pass'] else 'FAIL'}")
    print("2. one-update state vs float64 twin, both twins on C's ReLU decisions:")
    print_state(v["state"])
    d = v["disputes"]
    print(f"3. ReLU decisions: {d['count']} differ from the plain float64 twin, largest |t64 pre| "
          f"{d['max_abs_pre']:.3e} (limit {d['limit']:g})  {'PASS' if d['pass'] else 'FAIL'}")
    for layer in d["per_layer"]:
        print(f"   node-order ReLU {layer['layer']} ({layer['name']}): {layer['count']}, "
              f"largest |pre| {layer['max_abs_pre']:.3e}")
    t = v["traced"]
    detail = "" if t["pass"] else f": differ {t['mismatched']}, on one side only {t['missing']}"
    print(f"4. traced = untraced C run, bit for bit{detail}  {'PASS' if t['pass'] else 'FAIL'}")
    e = v["eval"]
    finite = "" if e["finite"] else ", C probabilities not finite"
    shape = "" if e["shape_ok"] else (f", shapes C {e['shape_c']} / PyTorch {e['shape_t32']} "
                                      f"(need [{e['rows']}, classes] on both)")
    print(f"5. eval argmax: {e['agree']}/{e['rows']} agree (need {e['min_agree']}){finite}{shape}  "
          f"{'PASS' if e['pass'] else 'FAIL'}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """The command line with --out and --c-binary absolute: the C child runs from the repo root,
    so a relative path would name a different directory there."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", choices=sorted(DATA), required=True)
    parser.add_argument("--width", choices=("full", "half"), required=True)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--c-binary", type=Path, default=C_BINARY)
    parser.add_argument("--specaug", type=Path, metavar="DIR",
                        help="SpecAugment on both sides from DIR/masks_seed<seed>.npy")
    parser.add_argument("--out", type=Path,
                        help="default: examples/kws_tcresnet8/logs/same_start_<data>_<width>[_specaug]")
    args = parser.parse_args(argv)
    suffix = "_specaug" if args.specaug is not None else ""
    args.out = (args.out or HERE / "logs" / f"same_start_{args.data}_{args.width}{suffix}").resolve()
    args.c_binary = args.c_binary.resolve()
    if args.specaug is not None:
        args.specaug = args.specaug.resolve()
    return args


def main() -> int:
    args = parse_args()
    out = args.out
    init_dir = out / "init"
    data_dir = DATA[args.data]

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True, warn_only=True)
    x, y = load_split(data_dir, "train")
    val_x, _ = load_split(data_dir, "val")
    val_x = val_x[:EVAL_ROWS]
    classes = int(y.max()) + 1
    rows = None
    if args.specaug is not None:
        # the C program opens the stream for its whole run, so the twin checks the same length
        masks = open_spec_aug(spec_aug_path(args.specaug, args.seed),
                              3 * paper_step_size_epochs(len(x)), len(x))
        rows = np.asarray(masks[0])

    model, opt = same_start_model(args.width, classes, args.seed)
    export_init(model, init_dir)
    curve_py = same_start_train(model, opt, x, y, args.seed, CURVE_STEPS, rows)
    plain = {}
    for name, dtype in (("t32", torch.float32), ("t64", torch.float64)):
        model, opt = same_start_model(args.width, classes, args.seed, dtype)
        relus = model.relu_layers()
        for _, r in relus:
            r.keep_input = True
        loss = same_start_train(model, opt, x, y, args.seed, 1, rows)[0]
        pre = [r.last_input.double().numpy() for _, r in relus]
        plain[name] = (loss, training_state(model, opt), eval_probs(model, val_x), pre)
    names = [n for n, _ in relus]

    run_c(args.c_binary, data_dir, args.width, args.seed, init_dir, 1, out / "one_step",
          args.specaug)
    run_c(args.c_binary, data_dir, args.width, args.seed, init_dir, 1, out / "one_step_traced",
          args.specaug, trace=True)
    run_c(args.c_binary, data_dir, args.width, args.seed, init_dir, CURVE_STEPS, out / "curve",
          args.specaug)
    c_loss = float(np.load(out / "one_step" / "step_losses.npy")[0])
    c_state = load_c_state(out / "one_step" / "state", plain["t32"][1])
    c_probs = np.load(out / "one_step" / "val_probs.npy").astype(np.float64)
    curve_c = np.load(out / "curve" / "step_losses.npy").astype(np.float64)
    c_on = match_decisions(load_c_decisions(out / "one_step_traced" / "relu"), names,
                           [p.shape for p in plain["t64"][3]])

    forced = {}
    for name, dtype in (("t32", torch.float32), ("t64", torch.float64)):
        model, opt = same_start_model(args.width, classes, args.seed, dtype)
        for (_, r), on in zip(model.relu_layers(), c_on, strict=True):
            r.forced = torch.from_numpy(on)
        same_start_train(model, opt, x, y, args.seed, 1, rows)
        forced[name] = training_state(model, opt)

    rel = np.abs(curve_c - curve_py) / np.abs(curve_py)
    for step in range(CURVE_STEPS):
        print(f"step {step + 1:3d}: pytorch {curve_py[step]:.7f}  c {curve_c[step]:.7f}  rel {rel[step]:.2e}")
    departed = np.flatnonzero(rel > CURVE_REL_TOL)
    first_departure = int(departed[0]) + 1 if departed.size else None
    print(f"curve (information only): first step with rel > {CURVE_REL_TOL:g}: {first_departure}; "
          f"max rel {rel.max():.3e} at step {rel.argmax() + 1}")

    verdict = same_start_verdict(
        c_loss, plain["t32"][0], c_state, forced["t32"], forced["t64"], c_probs, plain["t32"][2],
        disputes=dispute_report(c_on, plain["t64"][3], names),
        traced=traced_check(c_output_files(out / "one_step"),
                            c_output_files(out / "one_step_traced")))
    print_verdict(verdict)
    verdict["state_plain_twins"] = state_check(c_state, plain["t32"][1], plain["t64"][1])
    print("information: check 2 against the plain twins (their own ReLU decisions):")
    print_state(verdict["state_plain_twins"])
    verdict["curve"] = {"steps": CURVE_STEPS, "rel_tol": CURVE_REL_TOL,
                        "first_departure_step": first_departure, "max_rel": float(rel.max()),
                        "argmax_step": int(rel.argmax()) + 1,
                        "pytorch": curve_py.tolist(), "c": curve_c.tolist()}
    summary = {"data": args.data, "width": args.width, "seed": args.seed,
               "specaug": args.specaug is not None, **verdict}
    (out / "same_start.json").write_text(json.dumps(summary, indent=2))
    print("PASS" if verdict["pass"] else "FAIL")
    return 0 if verdict["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
