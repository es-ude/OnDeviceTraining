"""Reading a C trainer's one-step outputs next to its PyTorch twin.

Used by twin tests that run a C trainer for one step (traced and untraced) and line its
ReLU on/off decisions and output files up with the twin's.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def c_output_files(run_dir: Path) -> dict[str, bytes]:
    """The bytes of a C one-step run's outputs (step losses, val probabilities, state)."""
    paths = [run_dir / "step_losses.npy", run_dir / "val_probs.npy",
             *sorted((run_dir / "state").glob("*.npy"))]
    return {str(f.relative_to(run_dir)): f.read_bytes() for f in paths}


def traced_check(untraced: dict[str, bytes], traced: dict[str, bytes]) -> dict:
    """Whether two C runs' output files (name -> bytes) are bit-equal with the same names.
    Tracing must not change what the run computes."""
    missing = sorted(set(untraced) ^ set(traced))
    mismatched = sorted(k for k in set(untraced) & set(traced) if untraced[k] != traced[k])
    return {"mismatched": mismatched, "missing": missing, "pass": not missing and not mismatched}


def load_c_decisions(relu_dir: Path) -> list[tuple[str, np.ndarray]]:
    """C's ReLU forward outputs of the traced step, <NN>.<node name>.npy with NN the node index,
    as (node name, output > 0) in node order. output > 0 is C's on-decision: its backward zeroes
    the gradient where the input is <= 0, as PyTorch's does."""
    files = sorted(relu_dir.glob("*.npy"), key=lambda f: int(f.name.split(".")[0]))
    return [(f.name.split(".", 1)[1].removesuffix(".npy"), np.load(f) > 0) for f in files]


def match_decisions(c_decisions: list[tuple[str, np.ndarray]], twin_names: list[str],
                    twin_shapes: list[tuple[int, ...]]) -> list[np.ndarray]:
    """C's per-ReLU on/off arrays (node order, C node names) as the twin's ReLUs take them, by
    position and name. Exits on a count, name or shape mismatch: a decision applied to the wrong
    layer would make any comparison built on it meaningless."""
    c_names = [n for n, _ in c_decisions]
    if c_names != list(twin_names):
        raise SystemExit(f"ERROR: C's ReLU layers {c_names} do not match the twin's {list(twin_names)}")
    for (name, on), shape in zip(c_decisions, twin_shapes, strict=True):
        if on.shape != tuple(shape):
            raise SystemExit(f"ERROR: C's ReLU {name} holds {on.shape}, the twin's {tuple(shape)}")
    return [on for _, on in c_decisions]
