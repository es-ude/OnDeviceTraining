"""Same-start check: the KWT-1 C program and the PyTorch twin from one initial state.

The twin exports its initial parameters, the C program loads them (KWT_SAME_START), and both
train the first updates of epoch 0 in the same keyed sample order, with the same SpecAugment
masks (epoch 0 of DIR/masks_seed<seed>.npy), micro-batch 64 and the constant LR 1e-3 (the
warm-up's update 0 runs at LR 0, which would leave nothing to compare). Passes (exit 0) only when
all four checks hold:

1. step 1: |C - PyTorch fp32| / |PyTorch fp32| <= 1e-4 on the first update's loss;
2. one update: per kind (param, adam_m, adam_v: AdamW's first and second moments),
   d(X) = max over tensors of max|X - t64| / max|t64| against a float64 twin (t64) of the same
   update, and d(C) <= 10 * max(d(t32), 1e-6); a non-finite distance fails. Adam's first update
   moves each parameter by about the LR whatever its gradient, so param alone says little; the
   moments carry the gradients;
3. traced = untraced: a second C run sends the update's first micro-batch through tracedGrads
   (KWT_SAME_START_TRACE=1); its state, step loss and eval output must be bit-equal to the
   untraced run's, the path training takes and the one checks 1, 2 and 4 read;
4. eval: after that update, C's probabilities are finite, both sides hold exactly the first 200
   validation samples (unmasked), and C and PyTorch fp32 agree on the argmax of >= 199 of them.

KWT has GELU and no ReLU, so there are no on/off decisions to force (unlike kws_tcresnet8's
check). The loss curve over the first 100 updates (all 72 of epoch 0 on data A) is printed and
saved for information only.

The mask stream exists for seeds 0-9 only, so pick --seed among them.

    uv run examples/kws_kwt/same_start.py --data-dir DIR --specaug DIR --seed 0 [--c-binary PATH]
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
from examples.kws_kwt.train_pytorch import (  # noqa: E402
    BATCH, c_layout, eval_probs, export_init, load_split, open_spec_aug, same_start_model,
    same_start_train, spec_aug_path, training_state)

KINDS = ("param", "adam_m", "adam_v")
# the C state file prefix of each kind (torch's AdamW names)
C_FILES = {"param": "param", "adam_m": "exp_avg", "adam_v": "exp_avg_sq"}
STEP1_REL_TOL = 1e-4
STATE_FACTOR = 10.0
# ~8 float32 ulp: t32 can sit 1 ulp from t64, where a pure 10x bound would be sub-ulp.
STATE_FLOOR = 1e-6
EVAL_ROWS = 200
EVAL_MIN_AGREE = 199
MICRO_BATCH = 64  # the sweep's; both sides sum the batch mean over the same 8 chunks
CURVE_MAX_STEPS = 100
CURVE_REL_TOL = 1e-4
C_BINARY = REPO_ROOT / "build/examples/examples/kws_kwt/train_c_kws_kwt"


def curve_steps(train_size: int) -> int:
    """The curve's length: 100 updates, or all of epoch 0 when it is shorter (72 on data A); a
    same-start never runs past epoch 0, on either side."""
    return min(CURVE_MAX_STEPS, train_size // BATCH)


def tensor_distances(x: list[np.ndarray], ref: list[np.ndarray]) -> np.ndarray:
    """max|x - ref| / max|ref| per tensor: each tensor is scaled by its own largest value, since
    an element-wise relative error is dominated by values near 0. NaN propagates (from x, or 0/0
    from an all-zero ref), so the caller must reject a non-finite distance."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.array([np.abs(a - r).max() / np.abs(r).max()
                         for a, r in zip(x, ref, strict=True)])


def state_check(state_c: dict, state_t32: dict, state_t64: dict, names: list[str]) -> dict:
    """Check 2 per kind. state_*: kind -> list of tensors in one order on all three sides; names:
    that order's tensor names, to report the tensor that sets each distance."""
    state = {}
    for k in KINDS:
        per_c = tensor_distances(state_c[k], state_t64[k])
        per_t32 = tensor_distances(state_t32[k], state_t64[k])
        # np.max propagates a NaN wherever it sits
        d_c, d_t32 = float(np.max(per_c)), float(np.max(per_t32))
        bound = STATE_FACTOR * max(d_t32, STATE_FLOOR)
        state[k] = {"d_c": d_c, "d_t32": d_t32, "bound": bound, "ratio": d_c / bound,
                    "worst_c": names[int(np.nanargmax(per_c))] if np.isfinite(per_c).any() else None,
                    "pass": bool(np.isfinite(d_c) and np.isfinite(d_t32) and d_c <= bound)}
    return state


def traced_check(untraced: dict[str, bytes], traced: dict[str, bytes]) -> dict:
    """Check 3 over the two C runs' output files (name -> bytes): bit-equal, the same names."""
    missing = sorted(set(untraced) ^ set(traced))
    mismatched = sorted(k for k in set(untraced) & set(traced) if untraced[k] != traced[k])
    return {"mismatched": mismatched, "missing": missing, "pass": not missing and not mismatched}


def same_start_verdict(step1_c: float, step1_t32: float, state_c: dict, state_t32: dict,
                       state_t64: dict, names: list[str], probs_c: np.ndarray,
                       probs_t32: np.ndarray, *, traced: dict) -> dict:
    """The rule of the module docstring. probs_*: [EVAL_ROWS, classes], any other shape fails the
    eval check; traced: the result of traced_check."""
    step1_rel = float(abs(step1_c - step1_t32) / abs(step1_t32))
    state = state_check(state_c, state_t32, state_t64, names)
    shape_ok = probs_c.shape == probs_t32.shape and probs_c.ndim == 2 and len(probs_c) == EVAL_ROWS
    agree = int((probs_c.argmax(axis=1) == probs_t32.argmax(axis=1)).sum()) if shape_ok else 0
    probs_finite = bool(np.isfinite(probs_c).all())
    verdict = {
        "step1": {"c": float(step1_c), "t32": float(step1_t32), "rel": step1_rel, "tol": STEP1_REL_TOL,
                  "pass": bool(step1_rel <= STEP1_REL_TOL)},
        "state": state,
        "traced": traced,
        "eval": {"agree": agree, "rows": EVAL_ROWS, "min_agree": EVAL_MIN_AGREE,
                 "shape_c": list(probs_c.shape), "shape_t32": list(probs_t32.shape),
                 "shape_ok": shape_ok, "finite": probs_finite,
                 "pass": shape_ok and probs_finite and agree >= EVAL_MIN_AGREE},
    }
    verdict["pass"] = (verdict["step1"]["pass"] and all(s["pass"] for s in state.values())
                       and traced["pass"] and verdict["eval"]["pass"])
    return verdict


def run_c(binary: Path, data_dir: Path, spec_aug_dir: Path, seed: int, init_dir: Path,
          steps: int, out: Path, trace: bool = False) -> None:
    env = dict(os.environ, KWS_DATA_DIR=str(data_dir), KWT_SEED=str(seed),
               KWT_MICROBATCH=str(MICRO_BATCH), KWT_OUT=str(out), KWT_SAME_START=str(init_dir),
               KWT_SAME_START_STEPS=str(steps), KWT_SAME_START_TRACE="1" if trace else "0",
               KWT_SPECAUG=str(spec_aug_dir))
    env.pop("KWT_RECOMPUTE_PROBS", None)
    subprocess.run([str(binary)], env=env, check=True, cwd=REPO_ROOT)


def load_c_state(state_dir: Path, sizes: list[int]) -> dict:
    """The C program's state files as flat float64 arrays, one per twin tensor of the given
    sizes. Exits unless each kind has exactly that many files with those element counts: a file
    read against the wrong twin tensor would make check 2 meaningless."""
    state = {}
    for k in KINDS:
        files = sorted(state_dir.glob(f"{C_FILES[k]}[0-9]*.npy"))
        if len(files) != len(sizes):
            raise SystemExit(f"ERROR: {state_dir} holds {len(files)} {C_FILES[k]} files, the twin "
                             f"{len(sizes)} tensors")
        state[k] = [np.load(state_dir / f"{C_FILES[k]}{i:02d}.npy").astype(np.float64).ravel()
                    for i in range(len(sizes))]
        wrong = [i for i, (a, n) in enumerate(zip(state[k], sizes, strict=True)) if a.size != n]
        if wrong:
            raise SystemExit(f"ERROR: {C_FILES[k]} files {wrong} do not hold the twin's sizes")
    return state


def c_output_files(run_dir: Path) -> dict[str, bytes]:
    """The bytes of a C one-update run's outputs that checks 1, 2 and 4 read."""
    paths = [run_dir / "step_losses.npy", run_dir / "val_probs.npy",
             *sorted((run_dir / "state").glob("*.npy"))]
    return {str(f.relative_to(run_dir)): f.read_bytes() for f in paths}


def print_verdict(v: dict) -> None:
    s1 = v["step1"]
    print(f"1. step-1 loss: pytorch {s1['t32']:.7f}  c {s1['c']:.7f}  rel {s1['rel']:.2e} "
          f"(tol {s1['tol']:g})  {'PASS' if s1['pass'] else 'FAIL'}")
    print("2. one-update state vs float64 twin:")
    print(f"   {'kind':<7} {'d(C)':>9} {'d(t32)':>9} {'bound':>9} {'d(C)/bound':>10}  worst C tensor")
    for k, s in v["state"].items():
        print(f"   {k:<7} {s['d_c']:9.2e} {s['d_t32']:9.2e} {s['bound']:9.2e} {s['ratio']:10.3f}"
              f"  {s['worst_c']}  {'PASS' if s['pass'] else 'FAIL'}")
    t = v["traced"]
    detail = "" if t["pass"] else f": differ {t['mismatched']}, on one side only {t['missing']}"
    print(f"3. traced = untraced C run, bit for bit{detail}  {'PASS' if t['pass'] else 'FAIL'}")
    e = v["eval"]
    finite = "" if e["finite"] else ", C probabilities not finite"
    shape = "" if e["shape_ok"] else (f", shapes C {e['shape_c']} / PyTorch {e['shape_t32']} "
                                      f"(need [{e['rows']}, classes] on both)")
    print(f"4. eval argmax: {e['agree']}/{e['rows']} agree (need {e['min_agree']}){finite}{shape}  "
          f"{'PASS' if e['pass'] else 'FAIL'}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """The command line with every path absolute: the C child runs from the repo root, so a
    relative path would name a different directory there."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, required=True,
                        help="data A: {train,val,test}_{x,y}.npy")
    parser.add_argument("--specaug", type=Path, required=True, metavar="DIR",
                        help="holds masks_seed<seed>.npy")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--c-binary", type=Path, default=C_BINARY)
    parser.add_argument("--out", type=Path, help="default: examples/kws_kwt/logs/same_start_s<seed>")
    args = parser.parse_args(argv)
    args.out = (args.out or HERE / "logs" / f"same_start_s{args.seed}").resolve()
    for name in ("data_dir", "specaug", "c_binary"):
        setattr(args, name, getattr(args, name).resolve())
    return args


def main() -> int:
    args = parse_args()
    out = args.out
    init_dir = out / "init"

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True, warn_only=True)
    x, y = load_split(args.data_dir, "train")
    val_x, _ = load_split(args.data_dir, "val")
    val_x = val_x[:EVAL_ROWS]
    classes = int(y.max()) + 1
    # the C program opens one epoch of the stream in same-start mode
    rows = np.array(open_spec_aug(spec_aug_path(args.specaug, args.seed), 1, len(x))[0])

    def twin(dtype: torch.dtype, steps: int):
        model, opt = same_start_model(classes, args.seed, dtype)
        losses = same_start_train(model, opt, x, y, args.seed, steps, rows, micro_batch=MICRO_BATCH)
        return model, opt, losses

    model, _ = same_start_model(classes, args.seed)
    export_init(model, init_dir)
    names = [n for n, _ in c_layout(model)]
    one = {}
    for name, dtype in (("t32", torch.float32), ("t64", torch.float64)):
        model, opt, losses = twin(dtype, 1)
        one[name] = (losses[0], training_state(model, opt), eval_probs(model, val_x))
    steps = curve_steps(len(x))
    curve_py = twin(torch.float32, steps)[2]

    run_c(args.c_binary, args.data_dir, args.specaug, args.seed, init_dir, 1, out / "one_step")
    run_c(args.c_binary, args.data_dir, args.specaug, args.seed, init_dir, 1,
          out / "one_step_traced", trace=True)
    run_c(args.c_binary, args.data_dir, args.specaug, args.seed, init_dir, steps, out / "curve")
    c_loss = float(np.load(out / "one_step" / "step_losses.npy")[0])
    c_state = load_c_state(out / "one_step" / "state", [a.size for a in one["t32"][1]["param"]])
    c_probs = np.load(out / "one_step" / "val_probs.npy").astype(np.float64)
    curve_c = np.load(out / "curve" / "step_losses.npy").astype(np.float64)

    rel = np.abs(curve_c - curve_py) / np.abs(curve_py)
    for step in range(steps):
        print(f"step {step + 1:3d}: pytorch {curve_py[step]:.7f}  c {curve_c[step]:.7f}  rel {rel[step]:.2e}")
    departed = np.flatnonzero(rel > CURVE_REL_TOL)
    first_departure = int(departed[0]) + 1 if departed.size else None
    print(f"curve (information only): first step with rel > {CURVE_REL_TOL:g}: {first_departure}; "
          f"max rel {rel.max():.3e} at step {rel.argmax() + 1}")

    verdict = same_start_verdict(
        c_loss, one["t32"][0], c_state, one["t32"][1], one["t64"][1], names, c_probs, one["t32"][2],
        traced=traced_check(c_output_files(out / "one_step"),
                            c_output_files(out / "one_step_traced")))
    print_verdict(verdict)
    verdict["curve"] = {"steps": steps, "rel_tol": CURVE_REL_TOL,
                        "first_departure_step": first_departure, "max_rel": float(rel.max()),
                        "argmax_step": int(rel.argmax()) + 1,
                        "pytorch": curve_py.tolist(), "c": curve_c.tolist()}
    summary = {"data_dir": str(args.data_dir), "seed": args.seed, "micro_batch": MICRO_BATCH,
               "c_binary": str(args.c_binary), **verdict}
    (out / "same_start.json").write_text(json.dumps(summary, indent=2))
    print("PASS" if verdict["pass"] else "FAIL")
    return 0 if verdict["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
