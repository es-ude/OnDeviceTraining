#!/usr/bin/env python3
"""Generate expected_mha.h for UnitTestMultiHeadAttention (FLOAT32 forward + backward).

The C layer keeps wQkv [D, 3D] (columns Q | K | V) and wOut [D, D], both used as y = x . W;
the gold is torch nn.MultiheadAttention (batch_first, float64) with in_proj_weight = wQkv^T
[3D, D] and out_proj.weight = wOut^T. N = 2, T = 5, D = 8, two fixtures:
  - MHA_KWT: 1 head, no Q/K/V bias (in_proj_bias held at 0, its grad not emitted), out bias;
  - MHA_2H:  2 heads, Q/K/V bias and out bias.
Inputs (x, weights, biases, an upstream dy) are seeded randn rounded to float32; the reference
runs in float64 on those float32 values. Emitted: y [N, T, D], dWqkv [D, 3D], dbQkv [3D] (2H
only), dWout [D, D], dbOut [D], dx [N, T, D].

Self-checks:
  - the explicit y = x . W form of the twin (examples/kws_kwt), autograd in float64, agrees
    with nn.MultiheadAttention to 1e-10 on every emitted tensor;
  - vacuity, each asserted > 1e-2: the two samples' attention probabilities differ (so a
    per-sample offset slip moves the grads); swapping the Q and K column blocks of wQkv moves
    the output; using wQkv's rows for Q|K|V (the [3D, D] layout read as [D, 3D] would) moves
    the output.

Literals: repr(v)+"f". Run via `uv run` (CMake wires this automatically).
"""
import argparse
import math
import sys
from pathlib import Path

import torch

N, T, D = 2, 5, 8


def _format_float_literal(v: float) -> str:
    s = repr(v)
    if s in ("inf", "-inf", "nan"):
        raise ValueError(f"non-finite gold value: {v!r}")
    return s + "f"


def emit_float_array(name: str, tensor: torch.Tensor) -> str:
    flat = tensor.detach().flatten().tolist()
    body = ", ".join(_format_float_literal(v) for v in flat)
    return (
        f"static const float {name}[] = {{ {body} }};\n"
        f"static const size_t {name}_len = {len(flat)};\n"
    )


def explicit(x, w_qkv, b_qkv, w_out, b_out, heads):
    """The twin's form: fused projection, per-head softmax(Q K^T / sqrt(dh)) V, out projection."""
    dh = D // heads
    qkv = x @ w_qkv + (b_qkv if b_qkv is not None else 0.0)
    q, k, v = qkv.split(D, dim=-1)

    def split(t):
        return t.view(N, T, heads, dh).transpose(1, 2)

    q, k, v = split(q), split(k), split(v)
    probs = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(dh), dim=-1)
    context = (probs @ v).transpose(1, 2).reshape(N, T, D)
    return context @ w_out + b_out, probs


def fixture(prefix: str, cname: str, heads: int, qkv_bias: bool, seed: int) -> str:
    g = torch.Generator().manual_seed(seed)

    def randn(*shape, scale=1.0):
        return (torch.randn(*shape, generator=g) * scale).to(torch.float32)

    x32 = randn(N, T, D)
    w_qkv32 = randn(D, 3 * D, scale=0.4)
    b_qkv32 = randn(3 * D, scale=0.2) if qkv_bias else None
    w_out32 = randn(D, D, scale=0.4)
    b_out32 = randn(D, scale=0.2)
    dy32 = randn(N, T, D)

    f64 = torch.float64
    mha = torch.nn.MultiheadAttention(D, heads, bias=True, batch_first=True, dtype=f64)
    with torch.no_grad():
        mha.in_proj_weight.copy_(w_qkv32.to(f64).T)
        if qkv_bias:
            mha.in_proj_bias.copy_(b_qkv32.to(f64))
        else:
            mha.in_proj_bias.zero_()
        mha.out_proj.weight.copy_(w_out32.to(f64).T)
        mha.out_proj.bias.copy_(b_out32.to(f64))
    x = x32.to(f64).requires_grad_(True)
    y, _ = mha(x, x, x, need_weights=False)
    y.backward(dy32.to(f64))
    gold = {
        "Y": y.detach(),
        "DWQKV": mha.in_proj_weight.grad.T,
        "DWOUT": mha.out_proj.weight.grad.T,
        "DBOUT": mha.out_proj.bias.grad,
        "DX": x.grad,
    }
    if qkv_bias:
        gold["DBQKV"] = mha.in_proj_bias.grad

    xe = x32.to(f64).requires_grad_(True)
    we = w_qkv32.to(f64).requires_grad_(True)
    be = b_qkv32.to(f64).requires_grad_(True) if qkv_bias else None
    wo = w_out32.to(f64).requires_grad_(True)
    bo = b_out32.to(f64).requires_grad_(True)
    ye, probs = explicit(xe, we, be, wo, bo, heads)
    ye.backward(dy32.to(f64))
    check = {"Y": ye.detach(), "DWQKV": we.grad, "DWOUT": wo.grad, "DBOUT": bo.grad,
             "DX": xe.grad}
    if qkv_bias:
        check["DBQKV"] = be.grad
    for key, ref in check.items():
        assert torch.allclose(gold[key], ref, atol=1e-10, rtol=0), (prefix, key)

    with torch.no_grad():
        assert (probs[0] - probs[1]).abs().max() > 1e-2, prefix
        swapped = torch.cat([we[:, D:2 * D], we[:, :D], we[:, 2 * D:]], dim=1)
        ys, _ = explicit(xe, swapped, be, wo, bo, heads)
        assert (ys - ye).abs().max() > 1e-2, prefix
        rows = we.T.reshape(D, 3 * D)  # a [3D, D] buffer read as [D, 3D]
        yr, _ = explicit(xe, rows, be, wo, bo, heads)
        assert (yr - ye).abs().max() > 1e-2, prefix

    parts = [
        emit_float_array(f"{cname}X", x32),
        emit_float_array(f"{cname}Wqkv", w_qkv32),
    ]
    if qkv_bias:
        parts.append(emit_float_array(f"{cname}Bqkv", b_qkv32))
    parts += [
        emit_float_array(f"{cname}Wout", w_out32),
        emit_float_array(f"{cname}Bout", b_out32),
        emit_float_array(f"{cname}Dy", dy32),
    ]
    for key in ("Y", "DWQKV", "DBQKV", "DWOUT", "DBOUT", "DX"):
        if key in gold:
            name = {"Y": "ExpectedY", "DWQKV": "ExpectedDwqkv", "DBQKV": "ExpectedDbqkv",
                    "DWOUT": "ExpectedDwout", "DBOUT": "ExpectedDbout", "DX": "ExpectedDx"}[key]
            parts.append(emit_float_array(f"{cname}{name}", gold[key]))
    return f"#define {prefix}_HEADS {heads}u\n" + "".join(parts) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    parts = [
        "/* Generated by generate_expected_mha.py. Do not edit. */\n",
        "#ifndef ODT_EXPECTED_MHA_H\n#define ODT_EXPECTED_MHA_H\n\n",
        "#include <stddef.h>\n\n",
        f"#define MHA_N {N}u\n#define MHA_T {T}u\n#define MHA_D {D}u\n\n",
        fixture("MHA_KWT", "mhaKwt", heads=1, qkv_bias=False, seed=1),
        fixture("MHA_2H", "mha2h", heads=2, qkv_bias=True, seed=2),
        "#endif // ODT_EXPECTED_MHA_H\n",
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(parts))
    return 0


if __name__ == "__main__":
    sys.exit(main())
