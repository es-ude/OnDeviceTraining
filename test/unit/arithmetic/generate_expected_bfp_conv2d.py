#!/usr/bin/env python3
"""Generate expected_bfp_conv2d.h for the Conv2d BFP kernel and layer tests.

One geometry with H != W, kH != kW and a per-axis stride (a kh/kw or h/w
swap changes every gold): x [2, 2, 5, 6], weight [3, 2, 3, 2], stride (1, 2),
EXPLICIT padding (1, 1) -> y [2, 3, 5, 4], groups 1. Two operand sets:

  PT  every operand per tensor, every raw per tensor. The bias exponent sits
      below the product top, so every forward partial is an exact left shift
      (asserted): the forward gold is the exact integer convolution.
  BL  blocked: input and loss groupSize 8 on the 5x6 / 5x4 maps (blocks
      straddle rows, channels and the batch), weight groupSize 9 (blocks
      straddle the kW sub-rows), bias groupSize 1; forward and dx raws in
      groups of 8, the weight-grad raw in groups of 9 (straddling the
      output-channel rows of 12). The loss of batch 1 sits ~10 binades above
      batch 0, so the dx rows of the two batches take different E_acc and
      the dx raw group 7 straddles them.

Golds (sym_gold, integer refs from the definition, arithmetic-bfp.md
sections 13/14): the forward BFP_RAW (conv2d_bfp_raw_ref), the dx BFP_RAW
(conv2d_bfp_dx_ref), the weight-grad float bridge and BFP_RAW
(conv2d_bfp_weight_grad_ref + bfp_raw_from_rows_ref), the bias grad float
fold (conv_bfp_bias_grad_ref) and BFP_RAW (conv_bfp_bias_grad_raw_ref).

Self-checks: PyTorch float64 on the dequantized operands agrees with every
integer gold within its section-14 bound (forward: the fold bound; dx: N/2 *
2^E_acc + 1/2 * 2^E_t; weight grad: N/2 * 2^E_acc); the PT forward is exact;
BL tells the gold from two mutants (a forward whose segments ignore the
input's groups, a dx that aligns every product to E_t instead of re-gridding
the finished sums) and its weight grad rounds.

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

from sym_gold import (bfp_raw_from_rows_ref,  # noqa: E402
                      conv2d_bfp_dx_ref, conv2d_bfp_raw_ref, conv2d_bfp_weight_grad_ref,
                      conv_bfp_bias_grad_raw_ref, conv_bfp_bias_grad_ref)

B, CIN, H, W = 2, 2, 5, 6
COUT, KH, KW = 3, 3, 2
STRIDE = (1, 2)
PAD = (1, 1)
OH, OW = 5, 4
M, E = 8, 8
EXP_BIAS = 127
X_N, W_N, Y_N = B * CIN * H * W, COUT * CIN * KH * KW, B * COUT * OH * OW
WG_RAW_GS = 9


def qc(group_size):
    return {"mantissa_bits": M, "exponent_bits": E, "group_size": group_size}


def codes(rng, n):
    return [0 if rng.random() < 0.1 else rng.randint(-128, 127) for _ in range(n)]


def exps(rng, n, lo, hi):
    return [EXP_BIAS + rng.randint(lo, hi) for _ in range(n)]


def make_sets():
    rng = random.Random(2026_11_27)
    pt = {"name": "PT",
          "x": codes(rng, X_N), "xE": [EXP_BIAS - 6], "xGs": 0,
          "w": codes(rng, W_N), "wE": [EXP_BIAS - 7], "wGs": 0,
          "b": codes(rng, COUT), "bE": [EXP_BIAS - 20], "bGs": 0,
          "gy": codes(rng, Y_N), "gyE": [EXP_BIAS - 5], "gyGs": 0,
          "yRawGs": 0, "dxRawGs": 0}
    gy_e = exps(rng, Y_N // 8, -14, -10)
    for gi in range((Y_N // 2) // 8 + 1, Y_N // 8):  # the groups wholly in batch 1
        gy_e[gi] += 10
    bl = {"name": "BL",
          "x": codes(rng, X_N), "xE": exps(rng, X_N // 8, -10, -2), "xGs": 8,
          "w": codes(rng, W_N), "wE": exps(rng, W_N // 9, -9, -4), "wGs": 9,
          "b": codes(rng, COUT), "bE": exps(rng, COUT, -22, -15), "bGs": 1,
          "gy": codes(rng, Y_N), "gyE": gy_e, "gyGs": 8,
          "yRawGs": 8, "dxRawGs": 8}
    return pt, bl


def dequant(c, e, gs):
    return [v * 2.0 ** (e[0 if gs == 0 else i // gs] - EXP_BIAS) for i, v in enumerate(c)]


def torch_exact(s):
    """float64 PyTorch forward / dx / dW / db on the dequantized operands."""
    x = torch.tensor(dequant(s["x"], s["xE"], s["xGs"]), dtype=torch.float64)
    w = torch.tensor(dequant(s["w"], s["wE"], s["wGs"]), dtype=torch.float64)
    b = torch.tensor(dequant(s["b"], s["bE"], s["bGs"]), dtype=torch.float64)
    gy = torch.tensor(dequant(s["gy"], s["gyE"], s["gyGs"]), dtype=torch.float64)
    x = x.reshape(B, CIN, H, W).requires_grad_(True)
    w = w.reshape(COUT, CIN, KH, KW).requires_grad_(True)
    b = b.requires_grad_(True)
    y = F.conv2d(x, w, b, stride=STRIDE, padding=PAD)
    assert tuple(y.shape) == (B, COUT, OH, OW)
    y.backward(gy.reshape(y.shape))
    return [t.detach().flatten().tolist() for t in (y, x.grad, w.grad, b.grad)]


def geometry():
    return dict(batch=B, in_channels=CIN, out_channels=COUT, kh=KH, kw=KW, in_h=H, in_w=W,
                stride=STRIDE, padding_type="EXPLICIT", padding=PAD)


def golds(s):
    g = geometry()
    xq, wq, bq, gq = qc(s["xGs"]), qc(s["wGs"]), qc(s["bGs"]), qc(s["gyGs"])
    fwd = conv2d_bfp_raw_ref(s["x"], s["xE"], xq, s["w"], s["wE"], wq, s["b"], s["bE"], bq,
                             raw_group_size=s["yRawGs"], **g)
    dx = conv2d_bfp_dx_ref(s["gy"], s["gyE"], gq, s["w"], s["wE"], wq,
                           raw_group_size=s["dxRawGs"], **g)
    wg = conv2d_bfp_weight_grad_ref(s["x"], s["xE"], xq, s["gy"], s["gyE"], gq, **g)
    wg_mant, wg_exps = bfp_raw_from_rows_ref(wg["sums"], wg["e_acc"], WG_RAW_GS)
    db = conv_bfp_bias_grad_ref(s["gy"], s["gyE"], gq, B, COUT, OH * OW,
                                self_check=s["gyGs"] != 0)
    dbr = conv_bfp_bias_grad_raw_ref(s["gy"], s["gyE"], gq, B, COUT, OH * OW)
    db_mant, db_exps = bfp_raw_from_rows_ref(dbr["sums"], dbr["e_acc"], 0)
    return dict(fwd=fwd, dx=dx, wg=wg, wg_mant=wg_mant, wg_exps=wg_exps, db=db,
                db_mant=db_mant, db_exps=db_exps)


def check_against_torch(s, gd):
    y_ref, dx_ref, dw_ref, db_ref = torch_exact(s)
    fwd = gd["fwd"]
    gsz = Y_N if s["yRawGs"] == 0 else s["yRawGs"]
    for i, ref in enumerate(y_ref):
        got = fwd["mant"][i] * 2.0 ** fwd["exps"][i // gsz]
        assert abs(got - ref) <= fwd["bound"][i], f"{s['name']} y[{i}] vs torch"
    dx = gd["dx"]
    n_dx = (COUT * 3 * 1)  # Cout/g * overlap_h (k3 s1) * overlap_w (k2 s2)
    gsz = X_N if s["dxRawGs"] == 0 else s["dxRawGs"]
    plane = H * W
    for i, ref in enumerate(dx_ref):
        e_row = dx["e_acc_rows"][i // (CIN * plane)]
        e_t = dx["exps"][i // gsz]
        got = dx["mant"][i] * 2.0 ** e_t
        assert abs(got - ref) <= n_dx / 2 * 2.0 ** e_row + 0.5 * 2.0 ** e_t, (
            f"{s['name']} dx[{i}] vs torch")
    wg = gd["wg"]
    for i, ref in enumerate(dw_ref):
        got = wg["sums"][i] * 2.0 ** wg["e_acc"][i]
        assert abs(got - ref) <= wg["n_terms"] / 2 * 2.0 ** wg["e_acc"][i], (
            f"{s['name']} dW[{i}] vs torch")
    for oc, ref in enumerate(db_ref):
        assert abs(gd["db"][oc] - ref) <= 1e-6 * abs(ref) + 1e-30, f"{s['name']} db vs torch"
    return y_ref, dw_ref


def check_vacuity(pt, bl, gd_pt, gd_bl):
    y_ref = torch_exact(pt)[0]
    fwd = gd_pt["fwd"]
    assert all(fwd["mant"][i] * 2.0 ** fwd["exps"][0] == y_ref[i] for i in range(Y_N)), (
        "PT forward is not exact")
    assert fwd["mant"] != [0] * Y_N

    g = geometry()
    xq, wq, bq, gq = qc(bl["xGs"]), qc(bl["wGs"]), qc(bl["bGs"]), qc(bl["gyGs"])
    blind = conv2d_bfp_raw_ref(bl["x"], bl["xE"], xq, bl["w"], bl["wE"], wq, bl["b"], bl["bE"],
                               bq, raw_group_size=bl["yRawGs"], track_input_groups=False, **g)
    assert blind["mant"] != gd_bl["fwd"]["mant"], "BL forward blind to the input's groups"

    dx = gd_bl["dx"]
    assert dx["e_acc_rows"][0] != dx["e_acc_rows"][1], "BL dx rows share one E_acc"
    mutant = conv2d_bfp_dx_ref(bl["gy"], bl["gyE"], gq, bl["w"], bl["wE"], wq,
                               raw_group_size=bl["dxRawGs"], regrid_products=True, **g)
    assert mutant["mant"] != dx["mant"], "BL dx: aligning products to E_t changes nothing"

    dw_ref = torch_exact(bl)[2]
    wg = gd_bl["wg"]
    assert any(s * 2.0 ** e != r for s, e, r in zip(wg["sums"], wg["e_acc"], dw_ref)), (
        "BL weight grad never rounds")


def c_ints(name, ctype, values):
    body = ", ".join(str(int(v)) for v in values)
    return f"static const {ctype} {name}[] = {{ {body} }};\n"


def c_floats(name, values):
    body = ", ".join(repr(float(v)) + "f" for v in values)
    return f"static const float {name}[] = {{ {body} }};\n"


def emit_set(s, gd):
    p = "kBfp2d" + s["name"]
    out = []
    for key, ctype in (("x", "int32_t"), ("w", "int32_t"), ("b", "int32_t"), ("gy", "int32_t")):
        out.append(c_ints(f"{p}_{key}", ctype, s[key]))
        out.append(c_ints(f"{p}_{key}E", "uint8_t", s[key + "E"]))
    out.append(c_ints(f"{p}_yMant", "int32_t", gd["fwd"]["mant"]))
    out.append(c_ints(f"{p}_yExps", "int16_t", gd["fwd"]["exps"]))
    out.append(c_ints(f"{p}_dxMant", "int32_t", gd["dx"]["mant"]))
    out.append(c_ints(f"{p}_dxExps", "int16_t", gd["dx"]["exps"]))
    out.append(c_floats(f"{p}_dwBridge", gd["wg"]["bridge"]))
    out.append(c_ints(f"{p}_dwMant", "int32_t", gd["wg_mant"]))
    out.append(c_ints(f"{p}_dwExps", "int16_t", gd["wg_exps"]))
    out.append(c_floats(f"{p}_db", gd["db"]))
    out.append(c_ints(f"{p}_dbMant", "int32_t", gd["db_mant"]))
    out.append(c_ints(f"{p}_dbExps", "int16_t", gd["db_exps"]))
    fields = [f'"{s["name"]}"']
    for key in ("x", "w", "b", "gy"):
        fields.append(f"{{{p}_{key}, {p}_{key}E, {len(s[key + 'E'])}, {s[key + 'Gs']}}}")
    fields += [str(s["yRawGs"]), str(len(gd["fwd"]["exps"])), f"{p}_yMant", f"{p}_yExps"]
    fields += [str(s["dxRawGs"]), str(len(gd["dx"]["exps"])), f"{p}_dxMant", f"{p}_dxExps"]
    fields += [f"{p}_dwBridge", f"{p}_dwMant", f"{p}_dwExps", f"{p}_db", f"{p}_dbMant",
               f"{p}_dbExps"]
    return "".join(out), "    {" + ", ".join(fields) + "},\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    pt, bl = make_sets()
    gd_pt, gd_bl = golds(pt), golds(bl)
    check_against_torch(pt, gd_pt)
    check_against_torch(bl, gd_bl)
    check_vacuity(pt, bl, gd_pt, gd_bl)

    arrays_pt, row_pt = emit_set(pt, gd_pt)
    arrays_bl, row_bl = emit_set(bl, gd_bl)
    parts = [
        "// AUTOGENERATED by generate_expected_bfp_conv2d.py — DO NOT EDIT\n",
        "#ifndef ODT_EXPECTED_BFP_CONV2D_H\n#define ODT_EXPECTED_BFP_CONV2D_H\n\n",
        "#include <stddef.h>\n#include <stdint.h>\n\n",
        f"enum {{ BFP2D_B = {B}, BFP2D_CIN = {CIN}, BFP2D_H = {H}, BFP2D_W = {W},\n",
        f"       BFP2D_COUT = {COUT}, BFP2D_KH = {KH}, BFP2D_KW = {KW},\n",
        f"       BFP2D_STRIDE_H = {STRIDE[0]}, BFP2D_STRIDE_W = {STRIDE[1]},\n",
        f"       BFP2D_PAD_H = {PAD[0]}, BFP2D_PAD_W = {PAD[1]}, BFP2D_OH = {OH},\n",
        f"       BFP2D_OW = {OW}, BFP2D_M = {M}, BFP2D_E = {E},\n",
        f"       BFP2D_X_N = {X_N}, BFP2D_W_N = {W_N}, BFP2D_Y_N = {Y_N},\n",
        f"       BFP2D_DW_RAW_GS = {WG_RAW_GS}, BFP2D_DW_RAW_GROUPS = {W_N // WG_RAW_GS} }};\n\n",
        arrays_pt,
        arrays_bl,
        "\ntypedef struct bfpConv2dOperand {\n"
        "    const int32_t *codes;\n    const uint8_t *exps;\n"
        "    size_t numGroups, groupSize;\n} bfpConv2dOperand_t;\n\n",
        "typedef struct bfpConv2dGold {\n"
        "    const char *name;\n"
        "    bfpConv2dOperand_t x, w, b, gy;\n"
        "    size_t yRawGs, yRawGroups;\n    const int32_t *yMant;\n    const int16_t *yExps;\n"
        "    size_t dxRawGs, dxRawGroups;\n    const int32_t *dxMant;\n"
        "    const int16_t *dxExps;\n"
        "    const float *dwBridge;\n    const int32_t *dwMant;\n    const int16_t *dwExps;\n"
        "    const float *db;\n    const int32_t *dbMant;\n    const int16_t *dbExps;\n"
        "} bfpConv2dGold_t;\n\n",
        "enum { BFP2D_PT_IDX = 0, BFP2D_BL_IDX = 1, BFP2D_GOLD_COUNT = 2 };\n",
        "static const bfpConv2dGold_t bfpConv2dGolds[BFP2D_GOLD_COUNT] = {\n",
        row_pt,
        row_bl,
        "};\n\n#endif /* ODT_EXPECTED_BFP_CONV2D_H */\n",
    ]
    args.out.write_text("".join(parts))
    return 0


if __name__ == "__main__":
    sys.exit(main())
