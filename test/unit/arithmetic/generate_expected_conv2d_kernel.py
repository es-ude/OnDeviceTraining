#!/usr/bin/env python3
"""Generate expected_conv2d_kernel.h for UnitTestConv2dKernel.

Every fixture emits its inputs (x, w, b, a fixed random dy) and the float64
PyTorch reference of the forward y and the three gradients dx, dW, db as
float32 literals, plus a fixture table the C test loops over. Run via
`uv run` (CMake wires this automatically).

The C kernels build SAME by applying the TF-minimal split per axis
(SlidingWindow1d: left = total // 2, right = the rest); PyTorch's
padding="same" rejects stride > 1. SAME fixtures are therefore padded
explicitly with F.pad and run as VALID convolutions.
"""
import argparse
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F


def _format_float_literal(v: float) -> str:
    s = repr(v)
    if s in ("inf", "-inf", "nan"):
        raise ValueError(f"non-finite gold value: {v!r}")
    return s + "f"


def emit_float_array(name: str, tensor: torch.Tensor) -> str:
    flat = tensor.detach().to(torch.float32).flatten().tolist()
    body = ", ".join(_format_float_literal(v) for v in flat)
    return f"static const float {name}[] = {{ {body} }};\n"


@dataclass
class Fixture:
    name: str
    x_shape: tuple
    w_shape: tuple
    groups: int
    stride: tuple  # (strideH, strideW)
    padding: str  # "VALID" | "SAME" | "EXPLICIT"
    pad: tuple  # (padH, padW), EXPLICIT only
    has_bias: bool
    seed: int


FIXTURES = [
    Fixture("F_DENSE_SAME", (2, 3, 7, 5), (4, 3, 3, 3), 1, (1, 1), "SAME", (0, 0), True, 11),
    Fixture("F_MBV2_S2", (1, 3, 8, 6), (5, 3, 3, 3), 1, (2, 2), "EXPLICIT", (1, 1), True, 12),
    # Same x / w / b as F_MBV2_S2 (same seed): only the padding rule differs.
    Fixture("F_SAME_S2", (1, 3, 8, 6), (5, 3, 3, 3), 1, (2, 2), "SAME", (0, 0), True, 12),
    Fixture("F_DW", (1, 4, 6, 5), (4, 1, 3, 3), 4, (2, 2), "EXPLICIT", (1, 1), True, 13),
    Fixture("F_PW", (2, 6, 5, 3), (4, 6, 1, 1), 1, (1, 1), "VALID", (0, 0), False, 14),
    Fixture("F_K5", (1, 2, 7, 6), (3, 2, 5, 5), 1, (1, 1), "EXPLICIT", (2, 2), True, 15),
    Fixture("F_K7", (1, 2, 9, 8), (2, 2, 7, 7), 1, (2, 2), "SAME", (0, 0), True, 16),
    Fixture("F_VALID_REM", (1, 2, 6, 8), (3, 2, 3, 3), 1, (2, 2), "VALID", (0, 0), True, 17),
    Fixture("F_GROUPS2", (1, 4, 5, 6), (6, 2, 3, 3), 2, (1, 1), "SAME", (0, 0), True, 18),
    # Non-square kernel and a different stride per axis: kH/kW or strideH/strideW
    # mix-ups stay invisible on every square fixture above.
    Fixture("F_RECT", (1, 2, 7, 9), (3, 2, 3, 5), 1, (1, 2), "SAME", (0, 0), True, 19),
]


def same_pads(length: int, k: int, s: int) -> tuple:
    out = -(-length // s)
    total = max(0, (out - 1) * s + k - length)
    return total // 2, total - total // 2


def pad_input(x: torch.Tensor, f: Fixture) -> torch.Tensor:
    kh, kw = f.w_shape[2], f.w_shape[3]
    if f.padding == "SAME":
        top, bottom = same_pads(f.x_shape[2], kh, f.stride[0])
        left, right = same_pads(f.x_shape[3], kw, f.stride[1])
    elif f.padding == "EXPLICIT":
        top = bottom = f.pad[0]
        left = right = f.pad[1]
    else:
        top = bottom = left = right = 0
    # F.pad lists the last dimension first: (wLeft, wRight, hTop, hBottom).
    return F.pad(x, (left, right, top, bottom))


def conv(x, w, b, f: Fixture):
    return F.conv2d(pad_input(x, f), w, b, stride=f.stride, groups=f.groups)


def make_inputs(f: Fixture):
    g = torch.Generator().manual_seed(f.seed)
    x = torch.randn(f.x_shape, generator=g)
    w = torch.randn(f.w_shape, generator=g) * 0.5
    b = torch.randn(f.w_shape[0], generator=g) if f.has_bias else None
    return x, w, b


def reference(f: Fixture):
    x32, w32, b32 = make_inputs(f)
    x = x32.double().requires_grad_(True)
    w = w32.double().requires_grad_(True)
    b = b32.double().requires_grad_(True) if b32 is not None else None
    y = conv(x, w, b, f)

    g = torch.Generator().manual_seed(1000 + f.seed)
    dy32 = torch.randn(y.shape, generator=g)
    y.backward(dy32.double())
    db = dy32.double().sum(dim=(0, 2, 3))
    if b is not None:
        assert torch.allclose(b.grad, db)

    # Self-check: the float32 torch path agrees with the float64 reference.
    xs = x32.clone().requires_grad_(True)
    ws = w32.clone().requires_grad_(True)
    y32 = conv(xs, ws, b32, f)
    y32.backward(dy32)
    for name, lo, hi in (("y", y32, y), ("dx", xs.grad, x.grad), ("dW", ws.grad, w.grad)):
        assert torch.allclose(lo.double(), hi.detach(), rtol=1e-4, atol=1e-5), (f.name, name)

    return {
        "x": x32, "w": w32, "b": b32, "dy": dy32,
        "y": y.detach(), "dx": x.grad, "dw": w.grad, "db": db,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    refs = {f.name: reference(f) for f in FIXTURES}

    # Vacuity: the two padding rules read different pixels on an even input.
    diff = (refs["F_SAME_S2"]["y"] - refs["F_MBV2_S2"]["y"]).abs().max().item()
    assert diff > 1e-2, f"F_SAME_S2 equals F_MBV2_S2 (max diff {diff})"
    # The VALID stride remainder: input row 5 and column 7 are never read.
    dx_rem = refs["F_VALID_REM"]["dx"]
    assert torch.all(dx_rem[:, :, 5, :] == 0) and torch.all(dx_rem[:, :, :, 7] == 0)
    assert torch.any(dx_rem[:, :, 4, :] != 0) and torch.any(dx_rem[:, :, :, 6] != 0)

    parts = [
        "// AUTOGENERATED by generate_expected_conv2d_kernel.py — DO NOT EDIT\n",
        "#ifndef ODT_EXPECTED_CONV2D_KERNEL_H\n",
        "#define ODT_EXPECTED_CONV2D_KERNEL_H\n",
        "#include <stdbool.h>\n#include <stdlib.h>\n\n#include \"Kernel.h\"\n\n",
        "typedef struct conv2dGold {\n"
        "    const char *name;\n"
        "    size_t x[4], w[4], y[4];\n"
        "    size_t groups, strideH, strideW, padH, padW;\n"
        "    paddingType_t padding;\n"
        "    const float *xData, *wData, *bData, *dyData;\n"
        "    const float *yRef, *dxRef, *dwRef, *dbRef;\n"
        "} conv2dGold_t;\n\n",
    ]
    rows = []
    for f in FIXTURES:
        r = refs[f.name]
        for key in ("x", "w", "dy", "y", "dx", "dw", "db"):
            parts.append(emit_float_array(f"{f.name}_{key}", r[key]))
        if r["b"] is not None:
            parts.append(emit_float_array(f"{f.name}_b", r["b"]))
        dims = lambda s: "{" + ", ".join(str(d) for d in s) + "}"
        rows.append(
            f"    {{\"{f.name}\", {dims(f.x_shape)}, {dims(f.w_shape)}, "
            f"{dims(tuple(r['y'].shape))}, {f.groups}, {f.stride[0]}, {f.stride[1]}, "
            f"{f.pad[0]}, {f.pad[1]}, {f.padding}, "
            f"{f.name}_x, {f.name}_w, {f.name + '_b' if f.has_bias else 'NULL'}, "
            f"{f.name}_dy, {f.name}_y, {f.name}_dx, {f.name}_dw, {f.name}_db}},\n"
        )
        parts.append(f"#define {f.name}_IDX {len(rows) - 1}\n\n")
    parts.append("static const conv2dGold_t conv2dGolds[] = {\n" + "".join(rows) + "};\n")
    parts.append(f"#define CONV2D_GOLD_COUNT {len(rows)}\n")
    parts.append("\n#endif // ODT_EXPECTED_CONV2D_KERNEL_H\n")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(parts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
