#!/usr/bin/env python3
"""Generate expected_conv2d_sym.h for UnitTestConv2dKernel's SYM_INT32 tests.

Per-tensor fixtures (F_MBV2_S2, F_DW, F_PW, F_VALID_REM, and F_RECT, whose
3x5 kernel and per-axis stride catch a kH/kW mix-up; the geometry of
generate_expected_conv2d_kernel.py) carry integer codes. Forward, dx and dW
codes are the exact integer convolution: float64 torch on integer tensors,
asserted integral. The forward adds the bias seed, rescaled onto the product
scale by rescale_f32 (the C kernel's float primitive); scales come from
product_scale. Raw qMaxBits golds mirror symAccumResultBits from the operand
ranges, independent of the C code.

Grouped fixtures (the weight per quantization group, HALF_AWAY):
  PC     F_MBV2_S2, groupSize 27 = Cin*kH*kW: one group per output channel
         (the channel-aligned loops), forward and dx, fold path.
  G9     F_DENSE_SAME, groupSize 9: one group per (oc, ic) 3x3 window, so the
         group boundaries fall inside each output's reduction (the segment
         walk), forward and dx, fold path.
  R9     F_RECT, groupSize 9: pieces straddle the kW = 5 sub-rows (segment
         walk on a non-square kernel), forward and dx, fold path.
  G9W    G9's operands with the input (forward) and loss (dx) declared 20 bits
         wide: the legacy float path (the cursor loops).
  PCW    PC's operands declared 20 bits wide: the legacy channel-aligned loop.
Fold golds come from sym_gold.conv2d_grouped_fold_ref /
conv2d_dx_grouped_fold_ref, legacy golds from conv2d_grouped_ref /
convT2d_grouped_ref.

Vacuity asserts: a bias seed differs from its code (skipping the rescale
changes the forward gold); the G9 fixture has several group exponents, a
combine that rounds, and a gold that differs from one combine per output.

Run via `uv run` (CMake wires this automatically).
"""
import argparse
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "goldgen"))
sys.path.insert(0, str(HERE))

import sym_gold  # noqa: E402
from dyadic_scale import NEAREST, canon, decompose, product_scale  # noqa: E402
from generate_expected_conv2d_kernel import FIXTURES, pad_input  # noqa: E402
from sym_gold import (conv2d_dx_geometry, conv2d_dx_grouped_fold_ref,  # noqa: E402
                      conv2d_grouped_fold_ref, conv2d_grouped_ref, convT2d_grouped_ref,
                      fold_result_bits, rescale_f32, side_bound, width_for_range)

X_BITS, W_BITS, GY_BITS, WIDE_BITS = 8, 8, 8, 20
X_SCALE = canon(0.037)
W_SCALE = canon(0.0113)
B_SCALE = canon(0.00071)
GY_SCALE = canon(0.021)
W_MIN, W_MAX = -(1 << (W_BITS - 1)), (1 << (W_BITS - 1)) - 1
INT32_MAX = 2 ** 31 - 1
BY_NAME = {f.name: f for f in FIXTURES}


def lit(v: float) -> str:
    return repr(float(v)) + "f"


def ints(name, values):
    body = ", ".join(str(int(v)) for v in values)
    return f"static const int32_t {name}[] = {{ {body} }};\n"


def floats(name, values):
    body = ", ".join(lit(v) for v in values)
    return f"static const float {name}[] = {{ {body} }};\n"


def width_bits(n, a_bits, b_bits, seeds):
    """symAccumResultBits of a site over two declared widths and the seeds."""
    a_min, a_max = -(1 << (a_bits - 1)), (1 << (a_bits - 1)) - 1
    b_min, b_max = -(1 << (b_bits - 1)), (1 << (b_bits - 1)) - 1
    corners = [a_min * b_min, a_min * b_max, a_max * b_min, a_max * b_max]
    t_pos, t_neg = max(max(corners), 0), max(-min(corners), 0)
    lo, hi = (min(seeds), max(seeds)) if seeds else (0, 0)
    assert n * max(t_pos, t_neg) + max(abs(lo), abs(hi)) <= INT32_MAX, "site not proven"
    return width_for_range(side_bound(n, t_pos, hi), side_bound(n, t_neg, -lo))


def codes(rng, n, r):
    return [rng.randint(-r, r) for _ in range(n)]


def numel(shape):
    out = 1
    for d in shape:
        out *= d
    return out


def exact_conv(f, x, w, gy):
    """(y, dx, dW) of the integer codes, float64 torch, asserted integral."""
    xt = torch.tensor(x, dtype=torch.float64).reshape(f.x_shape).requires_grad_(True)
    wt = torch.tensor(w, dtype=torch.float64).reshape(f.w_shape).requires_grad_(True)
    y = F.conv2d(pad_input(xt, f), wt, None, stride=f.stride, groups=f.groups)
    y.backward(torch.tensor(gy, dtype=torch.float64).reshape(y.shape))
    out = []
    for t in (y.detach(), xt.grad, wt.grad):
        flat = t.flatten()
        assert torch.all(flat == flat.round()) and flat.abs().max() < 2 ** 31
        out.append([int(v) for v in flat.tolist()])
    return out[0], out[1], out[2], tuple(y.shape)


def per_tensor(f, seed):
    rng = random.Random(seed)
    cin_g, kh, kw = f.w_shape[1], f.w_shape[2], f.w_shape[3]
    x = codes(rng, numel(f.x_shape), 127)
    w = codes(rng, numel(f.w_shape), 127)
    b = codes(rng, f.w_shape[0], 3000) if f.has_bias else None
    y_probe = F.conv2d(pad_input(torch.zeros(f.x_shape), f), torch.zeros(f.w_shape),
                       stride=f.stride, groups=f.groups)
    gy = codes(rng, y_probe.numel(), 127)
    y, dx, dw, y_shape = exact_conv(f, x, w, gy)

    y_scale = product_scale(X_SCALE, W_SCALE, NEAREST)
    seeds = [rescale_f32(v, B_SCALE, y_scale) for v in b] if b else []
    if b:
        assert any(s != v for s, v in zip(seeds, b)), f"{f.name}: the bias rescale is invisible"
    plane = y_shape[2] * y_shape[3]
    if seeds:
        y = [v + seeds[(i // plane) % y_shape[1]] for i, v in enumerate(y)]
    cout_g = f.w_shape[0] // f.groups
    db = [sum(gy[(bb * y_shape[1] + oc) * plane + p] for bb in range(y_shape[0])
              for p in range(plane)) for oc in range(y_shape[1])]
    return {
        "x": x, "w": w, "b": b, "gy": gy, "y": y, "dx": dx, "dw": dw, "db": db,
        "y_shape": y_shape, "y_scale": y_scale,
        "y_bits": width_bits(cin_g * kh * kw, X_BITS, W_BITS, seeds),
        "dx_scale": product_scale(GY_SCALE, W_SCALE, NEAREST),
        "dx_bits": width_bits(cout_g * kh * kw, GY_BITS, W_BITS, []),
        "dw_scale": product_scale(X_SCALE, GY_SCALE, NEAREST),
    }


def grouped_scales(rng, n):
    return [canon(rng.uniform(0.002, 0.09)) for _ in range(n)]


def grouped_case(fname, group_size, seed, wide):
    f = BY_NAME[fname]
    rng = random.Random(seed)
    batch, cin, in_h, in_w = f.x_shape
    cout, cin_g, kh, kw = f.w_shape
    x = codes(rng, numel(f.x_shape), 127)
    x[1] = 0
    w = codes(rng, numel(f.w_shape), 127)
    b = codes(rng, cout, 3000)
    scales = grouped_scales(rng, numel(f.w_shape) // group_size)
    pad_h, pad_w, out_h, out_w = conv2d_dx_geometry(in_h, in_w, kh, kw, f.stride, f.padding,
                                                    f.pad)
    gy = codes(rng, batch * cout * out_h * out_w, 127)
    gy[2] = 0
    geom = dict(stride=f.stride, padding_type=f.padding, padding=f.pad, conv_groups=f.groups)
    if wide:
        y, y_scale, _, _ = conv2d_grouped_ref(x, X_SCALE, w, scales, group_size, batch, cin, cout,
                                              kh, kw, in_h, in_w, bias_mantissas=b,
                                              bias_scale=B_SCALE, **geom)
        dx, dx_scale = convT2d_grouped_ref(gy, GY_SCALE, w, scales, group_size, batch, cout, cin,
                                           kh, kw, out_h, out_w, f.stride, (pad_h, pad_w), in_h,
                                           in_w, f.groups)
        y_bits = dx_bits = 32  # the wide sites are not proven: the checked loops ran
    else:
        fwd = conv2d_grouped_fold_ref(x, X_SCALE, X_BITS, w, scales, group_size, W_MIN, W_MAX,
                                      batch, cin, cout, kh, kw, in_h, in_w, bias_mantissas=b,
                                      bias_scale=B_SCALE, **geom)
        bwd = conv2d_dx_grouped_fold_ref(gy, GY_SCALE, GY_BITS, w, scales, group_size, W_MIN,
                                         W_MAX, batch, cin, cout, kh, kw, in_h, in_w, **geom)
        y, y_scale, dx, dx_scale = fwd["out"], fwd["acc_scale"], bwd["out"], bwd["acc_scale"]
        y_bits = fold_result_bits(X_BITS, fwd["frac_bits"], cin_g * kh * kw, W_MIN, W_MAX,
                                  fwd["seeds"])
        dx_bits = fold_result_bits(GY_BITS, bwd["frac_bits"], (cout // f.groups) * kh * kw,
                                   W_MIN, W_MAX, [])
    return {"f": f, "group_size": group_size, "scales": scales, "x": x, "w": w, "b": b,
            "gy": gy, "y": y, "y_scale": y_scale, "y_bits": y_bits, "dx": dx,
            "dx_scale": dx_scale, "dx_bits": dx_bits, "out_hw": (out_h, out_w),
            "x_bits": WIDE_BITS if wide else X_BITS, "gy_bits": WIDE_BITS if wide else GY_BITS}


def assert_g9_not_vacuous(c):
    """Several exponents, a rounding combine, and group boundaries inside the
    reduction: a fold once per output changes the gold."""
    f = c["f"]
    batch, cin, in_h, in_w = f.x_shape
    cout, _, kh, kw = f.w_shape
    assert len({decompose(s)[1] for s in c["scales"]}) > 1, "G9: one group exponent only"
    args = (c["x"], X_SCALE, X_BITS, c["w"], c["scales"])
    tail = (W_MIN, W_MAX, batch, cin, cout, kh, kw, in_h, in_w)
    kw_geom = dict(stride=f.stride, padding_type=f.padding, padding=f.pad, conv_groups=f.groups)
    rounded = []

    def trunc(v, m, s):
        rounded.append(bool(abs(v * m) & ((1 << s) - 1)))
        q = abs(v * m) >> s
        return q if v * m >= 0 else -q

    saved = sym_gold.mul_shift_round_half_away
    sym_gold.mul_shift_round_half_away = trunc
    try:
        truncated = conv2d_grouped_fold_ref(*args, c["group_size"], *tail, self_check=False,
                                            **kw_geom)["out"]
    finally:
        sym_gold.mul_shift_round_half_away = saved
    assert any(rounded) and truncated != c["y"], "G9: no combine rounds"
    # One fold per output: a single group per (oc) row, i.e. groupSize = Cin*kH*kW with
    # the row's first scale. The gold must differ from it.
    row = cin * kh * kw
    row_scales = [c["scales"][oc * row // c["group_size"]] for oc in range(cout)]
    once = conv2d_grouped_fold_ref(*args[:4], row_scales, row, *tail, self_check=False,
                                   **kw_geom)["out"]
    assert once != c["y"], "G9: folding once per output leaves the gold unchanged"


def emit_case(parts, prefix, c):
    parts.append(ints(f"{prefix}_x", c["x"]))
    parts.append(ints(f"{prefix}_w", c["w"]))
    parts.append(ints(f"{prefix}_b", c["b"]))
    parts.append(ints(f"{prefix}_gy", c["gy"]))
    parts.append(ints(f"{prefix}_y", c["y"]))
    parts.append(ints(f"{prefix}_dx", c["dx"]))
    parts.append(floats(f"{prefix}_scales", c["scales"]))
    f = c["f"]
    return (f"    {{\"{prefix}\", {f.name}_IDX, {c['group_size']}, {len(c['scales'])}, "
            f"{c['x_bits']}, {c['gy_bits']}, {prefix}_x, {prefix}_w, {prefix}_b, {prefix}_gy, "
            f"{prefix}_scales, {prefix}_y, {lit(c['y_scale'])}, {c['y_bits']}, {prefix}_dx, "
            f"{lit(c['dx_scale'])}, {c['dx_bits']}}},\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    parts = [
        "// AUTOGENERATED by generate_expected_conv2d_sym.py — DO NOT EDIT\n",
        "#ifndef ODT_EXPECTED_CONV2D_SYM_H\n#define ODT_EXPECTED_CONV2D_SYM_H\n",
        "#include <stddef.h>\n#include <stdint.h>\n\n#include \"expected_conv2d_kernel.h\"\n\n",
        f"#define CONV2D_SYM_X_BITS {X_BITS}\n#define CONV2D_SYM_W_BITS {W_BITS}\n",
        f"#define CONV2D_SYM_GY_BITS {GY_BITS}\n",
        f"#define CONV2D_SYM_X_SCALE {lit(X_SCALE)}\n#define CONV2D_SYM_W_SCALE {lit(W_SCALE)}\n",
        f"#define CONV2D_SYM_B_SCALE {lit(B_SCALE)}\n#define CONV2D_SYM_GY_SCALE {lit(GY_SCALE)}\n\n",
        "/* Per-tensor fixture: the geometry is conv2dGolds[gold]. */\n"
        "typedef struct conv2dSymGold {\n"
        "    const char *name;\n    size_t gold;\n"
        "    const int32_t *x, *w, *b, *gy;\n"
        "    const int32_t *y;\n    float yScale;\n    uint8_t yBits;\n"
        "    const int32_t *dx;\n    float dxScale;\n    uint8_t dxBits;\n"
        "    const int32_t *dw;\n    float dwScale;\n    const int32_t *db;\n"
        "} conv2dSymGold_t;\n\n",
        "/* Grouped-weight fixture (biased; dx has no bias). */\n"
        "typedef struct conv2dSymGroupedGold {\n"
        "    const char *name;\n    size_t gold, groupSize, numGroups;\n"
        "    uint8_t xBits, gyBits;\n"
        "    const int32_t *x, *w, *b, *gy;\n    const float *scales;\n"
        "    const int32_t *y;\n    float yScale;\n    uint8_t yBits;\n"
        "    const int32_t *dx;\n    float dxScale;\n    uint8_t dxBits;\n"
        "} conv2dSymGroupedGold_t;\n\n",
    ]

    rows = []
    for i, name in enumerate(("F_MBV2_S2", "F_DW", "F_PW", "F_VALID_REM", "F_RECT")):
        r = per_tensor(BY_NAME[name], 4100 + i)
        p = f"S_{name}"
        for key in ("x", "w", "gy", "y", "dx", "dw", "db"):
            parts.append(ints(f"{p}_{key}", r[key]))
        if r["b"] is not None:
            parts.append(ints(f"{p}_b", r["b"]))
        rows.append(
            f"    {{\"{name}\", {name}_IDX, {p}_x, {p}_w, {p + '_b' if r['b'] else 'NULL'}, "
            f"{p}_gy, {p}_y, {lit(r['y_scale'])}, {r['y_bits']}, {p}_dx, {lit(r['dx_scale'])}, "
            f"{r['dx_bits']}, {p}_dw, {lit(r['dw_scale'])}, {p}_db}},\n")
        parts.append(f"#define S_{name}_IDX {i}\n\n")
    parts.append("static const conv2dSymGold_t conv2dSymGolds[] = {\n" + "".join(rows) + "};\n")
    parts.append(f"#define CONV2D_SYM_GOLD_COUNT {len(rows)}\n\n")

    pc = grouped_case("F_MBV2_S2", 27, 4200, wide=False)
    g9 = grouped_case("F_DENSE_SAME", 9, 4201, wide=False)
    r9 = grouped_case("F_RECT", 9, 4202, wide=False)
    g9w = grouped_case("F_DENSE_SAME", 9, 4201, wide=True)
    pcw = grouped_case("F_MBV2_S2", 27, 4200, wide=True)
    assert_g9_not_vacuous(g9)
    cases = (("G_PC", pc), ("G_G9", g9), ("G_R9", r9), ("G_G9W", g9w), ("G_PCW", pcw))
    grows = [emit_case(parts, n, c) for n, c in cases]
    parts.append("static const conv2dSymGroupedGold_t conv2dSymGroupedGolds[] = {\n" +
                 "".join(grows) + "};\n")
    parts.append("".join(f"#define {n}_IDX {i}\n" for i, (n, _) in enumerate(cases)))
    parts.append("\n#endif // ODT_EXPECTED_CONV2D_SYM_H\n")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(parts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
