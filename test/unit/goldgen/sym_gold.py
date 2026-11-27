#!/usr/bin/env python3
"""Shared SYM_INT32 gold-value helpers for unit-test gold generators (#192 D7).

Extracted verbatim from test/unit/layer/generate_expected_layernorm_sym_bwd.py
(the LayerNorm generators keep their private copies for now and migrate
opportunistically — do NOT import this module from them yet).

Rounding: the framework's roundByMode(HALF_AWAY) is C round() =
half-away-from-zero — emulate with sign(x)*floor(|x|+0.5), NEVER torch.round
(true half-to-even, silently diverges on ties).

Generators import via a sys.path bootstrap relative to the script:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "goldgen"))
"""
import math
from fractions import Fraction

import numpy as np
import torch

from dyadic_scale import (CEIL, NEAREST, canon, decompose, fit_scale,  # noqa: F401
                          fit_scale_from_codes, product_scale)

QMAX = 32767.0
QMIN = -32768.0


def round_half_away(x: torch.Tensor) -> torch.Tensor:
    """Match the C kernel: roundByMode(HALF_AWAY) is C round() = half-away-from-zero
    (Rounding.c)."""
    return torch.sign(x) * torch.floor(torch.abs(x) + 0.5)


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


def emit_int32_array(name: str, tensor: torch.Tensor) -> str:
    flat = [int(v) for v in tensor.detach().flatten().tolist()]
    body = ", ".join(str(v) for v in flat)
    return (
        f"static const int32_t {name}[] = {{ {body} }};\n"
        f"static const size_t {name}_len = {len(flat)};\n"
    )


def emit_float_scalar(name: str, v: float) -> str:
    return f"static const float {name} = {_format_float_literal(float(v))};\n"


def emit_int32_scalar(name: str, v: int) -> str:
    return f"static const int32_t {name} = {int(v)};\n"


def emit_uint8_array(name: str, values) -> str:
    vals = [int(v) for v in values]
    assert all(0 <= v <= 255 for v in vals), f"{name}: value outside uint8 range"
    body = ", ".join(str(v) for v in vals)
    return (
        f"static const uint8_t {name}[] = {{ {body} }};\n"
        f"static const size_t {name}_len = {len(vals)};\n"
    )


def emit_int16_array(name: str, values) -> str:
    vals = [int(v) for v in values]
    assert all(-32768 <= v <= 32767 for v in vals), f"{name}: value outside int16 range"
    body = ", ".join(str(v) for v in vals)
    return (
        f"static const int16_t {name}[] = {{ {body} }};\n"
        f"static const size_t {name}_len = {len(vals)};\n"
    )


def emit_double_array(name: str, values) -> str:
    """float64 literals (repr round-trips exactly); for exact references
    that a test compares against within a stated bound."""
    vals = [float(v) for v in values]
    for v in vals:
        if v != v or v in (float("inf"), float("-inf")):
            raise ValueError(f"{name}: non-finite gold value {v!r}")
    body = ", ".join(repr(v) for v in vals)
    return (
        f"static const double {name}[] = {{ {body} }};\n"
        f"static const size_t {name}_len = {len(vals)};\n"
    )


def check_exact_roundtrip(name, values, codes, exps, qc):
    """Exact-float-regime pin: code * 2^(stored - bias) must reproduce the
    input float bit-for-bit (float32 multiply by a power of two is exact)."""
    bias = 2 ** (qc["exponent_bits"] - 1) - 1
    gsz = len(values) if qc["group_size"] == 0 else qc["group_size"]
    for i, v in enumerate(values):
        scale = np.float32(np.ldexp(np.float32(1.0), np.int32(exps[i // gsz] - bias)))
        deq = float(np.float32(np.float32(codes[i]) * scale))
        assert deq == v, (
            f"{name}: element {i} dequantizes to {deq}, not {v} -- fixture left "
            "the exact float regime; pick grid-exact values")


def quantize_sym(x: torch.Tensor):
    """convertFloatTensorToSymInt32Tensor: absmax -> scale (1.0 if absmax==0),
    round-clamp with the C rounding (half-away-from-zero)."""
    absmax = x.abs().max().item()
    scale = fit_scale(absmax, QMAX)
    q = round_half_away(torch.clamp(x / scale, QMIN, QMAX))
    return q.to(torch.int32), scale


def stable_dequant(x: torch.Tensor):
    """Quantize once; return (mantissas, scale, dequantized float32 fixture).
    The EMITTED float32 fixture is asserted ROUND-TRIP STABLE so the C side's
    tensorFillFromFloatBuffer lands on exactly these mantissas."""
    q, s = quantize_sym(x.to(torch.float64))
    deq32 = (q.to(torch.float64) * s).to(torch.float32)
    q2, _ = quantize_sym(deq32.to(torch.float64))
    assert torch.equal(q, q2), "fixture is not dequantization round-trip stable"
    return q, s, deq32


# ---- Group-quant PR2: per-group (storage-order) symmetric quantization,
# mirroring packFloatBufferAsSym's grouped path (group of element i =
# i // group_size, groups are group_size consecutive elements). ----


def quantize_sym_grouped(values, q_bits: int, group_size: int):
    """Per-group absmax symmetric quantization, storage-order groups.
    Mirrors packFloatBufferAsSym's grouped path: absMax_g -> scale_g =
    absMax_g/qMax (1.0 if absMax_g == 0), round-half-away, per group.
    `values` is any array-like (list or tensor); returns (codes, scales) as
    plain Python lists (codes: int, scales: float)."""
    x = torch.as_tensor(values, dtype=torch.float64).flatten()
    n = x.numel()
    assert n % group_size == 0, (
        f"quantize_sym_grouped: n={n} not divisible by group_size={group_size}")
    q_max = 2.0 ** (q_bits - 1) - 1
    codes, scales = [], []
    for g0 in range(0, n, group_size):
        grp = x[g0:g0 + group_size]
        abs_max = grp.abs().max().item()
        scale = fit_scale(abs_max, q_max)
        scales.append(scale)
        q = round_half_away(grp / scale)
        codes.extend(int(v) for v in q.tolist())
    assert all(abs(c) <= q_max for c in codes), (
        "quantize_sym_grouped: code out of range")
    return codes, scales


def stable_dequant_grouped(values, q_bits: int, group_size: int):
    """Grouped variant of stable_dequant: quantize per-group once, return
    (codes, scales, dequantized float64 list) with a round-trip stability
    assertion so the C side's tensorFillFromFloatBuffer lands on exactly
    these codes under the SAME per-group grid it was quantized from."""
    codes, scales = quantize_sym_grouped(values, q_bits, group_size)
    n = len(codes)
    deq = [0.0] * n
    for gi, g0 in enumerate(range(0, n, group_size)):
        for i in range(group_size):
            deq[g0 + i] = float(codes[g0 + i]) * scales[gi]
    codes2, scales2 = quantize_sym_grouped(deq, q_bits, group_size)
    assert codes2 == codes, "grouped fixture is not dequantization round-trip stable (codes)"
    assert scales2 == scales, (
        "grouped fixture is not dequantization round-trip stable (scales)")
    return codes, scales, deq


# ---- Group-quant PR2 Task 3: grouped-weight GEMM reference (GGUF rescale-
# combine pattern), matmulSymInt32TensorsGroupedWeight's kernel emulation. ----


def rescale_f32(param_q: int, param_scale: float, accumulator_scale: float) -> int:
    """Mirrors rescaleIntoAccumulatorScale(..., HALF_AWAY) (Rounding.c):
    float rescaled = (float)paramQ * paramScale / accumulatorScale;
    return roundByMode(rescaled, HALF_AWAY); -- every intermediate stays in
    float32 (torch.float32 tensors), matching the C `float` arithmetic
    left-to-right (multiply THEN divide), not a float64 shortcut."""
    pq = torch.tensor(float(param_q), dtype=torch.float32)
    ps = torch.tensor(param_scale, dtype=torch.float32)
    acc_s = torch.tensor(accumulator_scale, dtype=torch.float32)
    rescaled = pq * ps / acc_s
    return int(round_half_away(rescaled).item())


def combine_quotient_f32(param_q: int, param_scale: float, accumulator_scale: float) -> float:
    """The float32 quotient BEFORE rounding (rescale_f32's `rescaled`) -- used
    by generators to self-check that a fixture actually exercises a rounding
    decision (|frac| >= 0.5, where round-half-away and truncate-toward-zero
    diverge), not just to compute the final int."""
    pq = torch.tensor(float(param_q), dtype=torch.float32)
    ps = torch.tensor(param_scale, dtype=torch.float32)
    acc_s = torch.tensor(accumulator_scale, dtype=torch.float32)
    return (pq * ps / acc_s).item()


def matmul_grouped_ref(a_mantissas, a_scale: float, w_mantissas, w_scales, group_size: int,
                       out_rows: int, out_cols: int, reduce_len: int,
                       bias_mantissas=None, bias_scale=None, bias_rounding_mode="HALF_AWAY"):
    """Emulates matmulSymInt32TensorsGroupedWeight/matmulIntCoreGrouped exactly:
    python-int MACs per group (exact, arbitrary precision), a rescale-combine
    at every group boundary AND at the end of the reduction (`rescale_f32`),
    bias seeded via the same rescale primitive. `w_mantissas` is `b`'s
    STORAGE-order flat array (row `c` of length `reduce_len` = output channel
    c's weights, contiguous -- the GEMM-weight wiring Linear.c always
    produces via transposeTensor(w,0,1)); `w_idx = c * reduce_len + k` is
    therefore the SAME physical index matmulIntCoreGrouped derives via
    calcElementIndexByIndices. `a_mantissas` is `a`'s row-major [out_rows,
    reduce_len] flat array. Only HALF_AWAY is emulated (bias_rounding_mode is
    accepted for signature symmetry with the C bias seed's own roundingMode
    field but must be "HALF_AWAY" -- SR_HALF_AWAY needs the C RNG stream and
    is exercised in C directly, see testMatmulGroupedHonorsOpRoundingMode).
    Returns (out_mantissas flat list [out_rows*out_cols], s_acc)."""
    assert bias_rounding_mode == "HALF_AWAY", "matmul_grouped_ref only emulates HALF_AWAY"
    max_scale = max(w_scales)
    # stored sAcc: the canonical product, CEIL (keeps every group factor <= 1)
    s_acc = product_scale(a_scale, max_scale, CEIL)

    out = []
    for r in range(out_rows):
        for c in range(out_cols):
            acc = 0
            if bias_mantissas is not None:
                acc = rescale_f32(bias_mantissas[c], bias_scale, s_acc)
            partial = 0
            current_group = None
            for k in range(reduce_len):
                w_idx = c * reduce_len + k
                g = w_idx // group_size
                if g != current_group:
                    if current_group is not None:
                        param_scale = (torch.tensor(a_scale, dtype=torch.float32) *
                                      torch.tensor(w_scales[current_group],
                                                   dtype=torch.float32)).item()
                        acc += rescale_f32(partial, param_scale, s_acc)
                    partial = 0
                    current_group = g
                a_val = a_mantissas[r * reduce_len + k]
                w_val = w_mantissas[w_idx]
                partial += a_val * w_val
            param_scale = (torch.tensor(a_scale, dtype=torch.float32) *
                          torch.tensor(w_scales[current_group], dtype=torch.float32)).item()
            acc += rescale_f32(partial, param_scale, s_acc)
            out.append(acc)
    return out, s_acc


def matmul_grouped_dx_ref(a_mantissas, a_scale: float, w_mantissas, w_scales, group_size: int,
                          out_rows: int, out_cols: int, reduce_len: int):
    """Group-quant PR3 Task 1: emulates matmulSymInt32TensorsGroupedWeight on
    the Linear dx (propLoss) orientation: out[r][k] = sum_o a[r][o] * W[o][k]
    with `a` the loss ([out_rows(=batch), reduce_len(=outFeatures)] row-major
    flat) and W passed in its RAW [reduce_len(=outFeatures),
    out_cols(=inFeatures)] storage order -- Linear dx hands the weight over
    UNtransposed, so the visited weight storage index at reduction step o for
    output column k is `w_idx = o * out_cols + k`: STRIDED by out_cols, not
    contiguous like matmul_grouped_ref's forward orientation. Groups still
    bind to flat storage (`g = w_idx // group_size`), so consecutive
    reduction steps hop groups; the emulation folds the running int partial
    via rescale_f32 EVERY time the visited element's group changes (for
    per-channel weights that is EVERY step -- one rescale per term) plus the
    final tail combine: the exact sequence the unified per-element C core
    (matmulIntCoreGrouped) produces. dx has no bias operand. Only HALF_AWAY
    is emulated (see matmul_grouped_ref's docstring for why SR is excluded).
    Returns (out_mantissas flat list [out_rows*out_cols], s_acc)."""
    max_scale = max(w_scales)
    # stored sAcc: the canonical product, CEIL (keeps every group factor <= 1)
    s_acc = product_scale(a_scale, max_scale, CEIL)

    out = []
    for r in range(out_rows):
        for k in range(out_cols):
            acc = 0
            partial = 0
            current_group = None
            for o in range(reduce_len):
                w_idx = o * out_cols + k
                g = w_idx // group_size
                if g != current_group:
                    if current_group is not None:
                        param_scale = (torch.tensor(a_scale, dtype=torch.float32) *
                                      torch.tensor(w_scales[current_group],
                                                   dtype=torch.float32)).item()
                        acc += rescale_f32(partial, param_scale, s_acc)
                    partial = 0
                    current_group = g
                a_val = a_mantissas[r * reduce_len + o]
                w_val = w_mantissas[w_idx]
                partial += a_val * w_val
            param_scale = (torch.tensor(a_scale, dtype=torch.float32) *
                          torch.tensor(w_scales[current_group], dtype=torch.float32)).item()
            acc += rescale_f32(partial, param_scale, s_acc)
            out.append(acc)
    return out, s_acc


# ---- int12 operand helpers (#227 operand flip; default quantizationInitSymInt32
# tensors carry qMaxBits = ODT_SYM_OPERAND_QMAXBITS = 12). Additive: existing
# int16-era users above keep their semantics; pool/conv generators use these. ----

QMAX_I12 = 2047.0
QMIN_I12 = -2048.0


def quantize_sym_i12(x: torch.Tensor):
    """convertFloatTensorToSymInt32Tensor into an int12 config (qMaxBits=12):
    absmax -> canonical CEIL fit_scale(absmax, 2047) (1.0 if absmax==0),
    round-clamp half-away."""
    absmax = x.abs().max().item()
    scale = fit_scale(absmax, QMAX_I12)
    q = round_half_away(torch.clamp(x / scale, QMIN_I12, QMAX_I12))
    return q.to(torch.int32), scale


def stable_dequant_i12(x: torch.Tensor):
    """int12 variant of stable_dequant: quantize once, assert the emitted
    float32 fixture is dequantization round-trip stable."""
    q, s = quantize_sym_i12(x.to(torch.float64))
    deq32 = (q.to(torch.float64) * s).to(torch.float32)
    q2, _ = quantize_sym_i12(deq32.to(torch.float64))
    assert torch.equal(q, q2), "int12 fixture not dequant round-trip stable"
    return q, s, deq32


def f32_scale_i12(deq32: torch.Tensor) -> float:
    """int12 scale the C runtime derives from the EMITTED float32 fixture:
    float32(absmax)/2047 computed in float32 (convertFloatTensorToSymInt32Tensor)."""
    absmax = deq32.abs().max().to(torch.float32)
    return fit_scale(absmax.item(), QMAX_I12)


def requant_absmax_i12_f32(mantissas: torch.Tensor, in_scale: float):
    """executeOp OUT_WRITE epilogue for a SYM_INT32 target: the conversionMatrix
    diagonal (requantSymInt32Tensor, TensorConversion.c) at the target's declared
    qMaxBits=12. Returns (restored int32 mantissas, restored scale)."""
    # the grid is fitted from the exact absMax max|code| * in_scale (integer
    # route, canonFitScaleFromCodes); the codes still go through the float32
    # quotient code * (in_scale / scale) exactly like the C pass B
    max_abs = int(mantissas.to(torch.int64).abs().max().item())
    if max_abs == 0:
        return torch.zeros_like(mantissas, dtype=torch.int32), 1.0
    in_s = canon(in_scale)
    scale = fit_scale_from_codes(in_s, max_abs, int(QMAX_I12))
    ratio = torch.tensor(in_s, dtype=torch.float32) / torch.tensor(scale, dtype=torch.float32)
    q = round_half_away(torch.clamp(mantissas.to(torch.float32) * ratio, QMIN_I12, QMAX_I12))
    return q.to(torch.int32), scale


def assert_rounding_canary():
    """Fires if round_half_away is ever a half-even rounder — per-fixture
    tolerances cannot catch this on non-tie fixtures (Conv1d goldgen precedent)."""
    c = round_half_away(torch.tensor([0.5, -0.5], dtype=torch.float32))
    assert c.tolist() == [1.0, -1.0], \
        "round_half_away is not half-away-from-zero — rounding mode wrong"


# ---- 1D sliding-window geometry emulation (SlidingWindow1d.c) for pool/conv
# generators that emulate C kernels in the mantissa domain. All divisions below
# operate on non-negative operands, so Python floor-division matches C
# truncation exactly. ----


def window_geometry_1d(input_length, kernel_size, stride, dilation, padding_type,
                       padding=0):
    """Mirror windowGeometry1dCalc: returns dict with pad_left and out_len."""
    eff_k = dilation * (kernel_size - 1) + 1
    if padding_type == "VALID":
        pad_left = 0
        out_len = (input_length - eff_k) // stride + 1 if input_length >= eff_k else 0
    elif padding_type == "SAME":
        out_len = (input_length + stride - 1) // stride
        needed = eff_k + (out_len - 1) * stride
        total = needed - input_length if needed > input_length else 0
        pad_left = total // 2
    elif padding_type == "EXPLICIT":
        pad_left = padding
        padded = input_length + 2 * padding
        out_len = (padded - eff_k) // stride + 1 if padded >= eff_k else 0
    else:
        raise ValueError(padding_type)
    return dict(input_length=input_length, kernel_size=kernel_size, stride=stride,
                dilation=dilation, pad_left=pad_left, out_len=out_len)


def window_slice_1d(geom, out_pos):
    """Mirror windowSlice1dAt: returns (first_valid_input_idx, valid_count)."""
    input_start = out_pos * geom["stride"] - geom["pad_left"]
    length = geom["input_length"]
    if input_start >= length:
        return 0, 0
    d = geom["dilation"]
    first_k = 0 if input_start >= 0 else (-input_start + d - 1) // d
    last_k = geom["kernel_size"] - 1
    max_k = (length - 1 - input_start) // d
    if max_k < last_k:
        last_k = max_k
    if first_k > last_k:
        return 0, 0
    return input_start + first_k * d, last_k - first_k + 1


def window_slice_1d_full(geom, out_pos):
    """Full windowSlice1dAt mirror: returns (first_valid_input_idx,
    first_valid_kernel_offset, valid_count) -- the same three fields as the C
    windowSlice1d_t struct. window_slice_1d (above) only returns the first two
    of these collapsed into one value, which is enough for pool/conv
    generators that only ever read AT the returned input index; a grouped-
    weight reduction needs the actual kernel tap index (firstValidKernelOffset
    + i) to bind each visited weight element to its STORAGE index, so this
    variant exposes it directly instead of assuming it is always 0 (true only
    for VALID padding, where every window is fully in-bounds)."""
    input_start = out_pos * geom["stride"] - geom["pad_left"]
    length = geom["input_length"]
    if input_start >= length:
        return 0, 0, 0
    d = geom["dilation"]
    first_k = 0 if input_start >= 0 else (-input_start + d - 1) // d
    last_k = geom["kernel_size"] - 1
    max_k = (length - 1 - input_start) // d
    if max_k < last_k:
        last_k = max_k
    if first_k > last_k:
        return 0, 0, 0
    return input_start + first_k * d, first_k, last_k - first_k + 1


# ---- Group-quant PR2 Task 4: grouped-weight Conv1d gather-core reference
# (GGUF rescale-combine pattern), conv1dKernelSymInt32Grouped's kernel
# emulation. Mirrors matmul_grouped_ref's running-partial idiom exactly, but
# walks the (icOffset, kernelIdx) reduction via sliding-window geometry
# instead of a flat dot product. ----


def conv1d_grouped_ref(x_mantissas, in_scale: float, w_mantissas, w_scales, group_size: int,
                       batch: int, in_channels: int, out_channels: int, kernel_size: int,
                       input_length: int, stride: int = 1, dilation: int = 1,
                       padding_type: str = "VALID", padding: int = 0,
                       bias_mantissas=None, bias_scale=None, conv_groups: int = 1):
    """Emulates conv1dKernelSymInt32Grouped exactly: python-int MACs per group
    (exact), a rescale-combine (rescale_f32, HALF_AWAY) at every group
    boundary AND at the end of EACH (batch, outChannel, outPos) reduction.
    `w_mantissas` is [out_channels, in_channels/conv_groups, kernel_size]
    row-major flat (weight storage index for (oc, icOffset, k) is
    (oc*inChPerGroup + icOffset)*kernel_size + k -- the SAME index
    conv1dKernelSymInt32Grouped computes for its weight reads, since the
    (icOffset, kernelIdx) nested-loop order visits it monotonically
    increasing). `x_mantissas` is [batch, in_channels, input_length]
    row-major flat.

    PR3 Task 3 extensions (closing PR2's two disclosed emulation gaps):
    - Partial windows (SAME/EXPLICIT padding, or VALID with a too-short tail)
      are emulated exactly like the C kernel: the (first_valid_k, valid_count)
      walk from window_slice_1d_full skips out-of-bounds taps, so visited
      weight storage indices can have GAPS -- the per-element group division
      below (g = w_idx // group_size, never a precomputed run) binds each
      visited element to its true group across those gaps, mirroring the C
      kernel's gap-robust per-element division.
    - conv_groups > 1: channel grouping (the kernel's `groups` param),
      INDEPENDENT of the quantization groups. oc's conv group is
      oc // (out_channels/conv_groups); its reduction covers icOffset in
      [0, in_channels/conv_groups) at actual input channel
      convG*inChPerGroup + icOffset -- iteration (global oc ascending) visits
      the same (b, oc, outPos) cells in the same flat order as the C kernel's
      (g, ocOffset) nesting, and each cell's reduction order is identical.
    Returns (out_mantissas flat [batch*out_channels*out_len], s_acc, out_len).
    """
    assert in_channels % conv_groups == 0 and out_channels % conv_groups == 0, (
        "conv1d_grouped_ref: conv_groups must divide in_channels and out_channels")
    in_ch_per_group = in_channels // conv_groups
    out_ch_per_group = out_channels // conv_groups
    geom = window_geometry_1d(input_length, kernel_size, stride, dilation, padding_type, padding)
    out_len = geom["out_len"]
    max_scale = max(w_scales)
    # stored sAcc: the canonical product, CEIL (keeps every group factor <= 1)
    s_acc = product_scale(in_scale, max_scale, CEIL)

    out = []
    for b in range(batch):
        for oc in range(out_channels):
            conv_g = oc // out_ch_per_group
            in_lo = conv_g * in_ch_per_group
            w_base = oc * in_ch_per_group * kernel_size
            seed = 0
            if bias_mantissas is not None:
                seed = rescale_f32(bias_mantissas[oc], bias_scale, s_acc)
            for out_pos in range(out_len):
                first_valid_idx, first_valid_k, valid_count = window_slice_1d_full(geom, out_pos)
                acc = seed
                partial = 0
                current_group = None
                for ic_offset in range(in_ch_per_group):
                    ic = in_lo + ic_offset
                    for i in range(valid_count):
                        kernel_idx = first_valid_k + i
                        w_idx = w_base + ic_offset * kernel_size + kernel_idx
                        g = w_idx // group_size
                        if g != current_group:
                            if current_group is not None:
                                param_scale = (torch.tensor(in_scale, dtype=torch.float32) *
                                              torch.tensor(w_scales[current_group],
                                                           dtype=torch.float32)).item()
                                acc += rescale_f32(partial, param_scale, s_acc)
                            partial = 0
                            current_group = g
                        input_idx = first_valid_idx + i * dilation
                        x_val = x_mantissas[(b * in_channels + ic) * input_length + input_idx]
                        w_val = w_mantissas[w_idx]
                        partial += x_val * w_val
                if current_group is not None:
                    param_scale = (torch.tensor(in_scale, dtype=torch.float32) *
                                  torch.tensor(w_scales[current_group],
                                               dtype=torch.float32)).item()
                    acc += rescale_f32(partial, param_scale, s_acc)
                out.append(acc)
    return out, s_acc, out_len


# ---- Group-quant PR3 Task 2: grouped-weight ConvT1d SCATTER-core reference
# (per-PRODUCT rescale-combine), convTranspose1dKernelSymInt32Grouped's kernel
# emulation. Deliberately NOT the running-partial idiom of matmul_grouped_ref/
# conv1d_grouped_ref: a scatter's consecutive products land in DIFFERENT
# output elements (outIdx = inPos*stride + k*dilation moves with k), so there
# is no per-(target, group) run across which a raw int partial could be
# carried -- each product is folded into the accumulator scale immediately.
# Error consequence: every contributing product rounds independently (<= 0.5
# quanta of s_acc each), so an output element that C products scatter into
# carries |err| <= 0.5*C*s_acc worst case vs exact arithmetic. ----


def convT1d_grouped_ref(x_mantissas, in_scale: float, w_mantissas, w_scales, group_size: int,
                        batch: int, in_channels: int, out_channels: int, kernel_size: int,
                        input_length: int, stride: int = 1, dilation: int = 1,
                        output_padding: int = 0, bias_mantissas=None, bias_scale=None):
    """Emulates convTranspose1dKernelSymInt32Grouped exactly: python-int
    products (exact), ONE rescale_f32 (HALF_AWAY) per product into s_acc =
    float32(in_scale) * float32(max(w_scales)), accumulated (exact int adds)
    into the scattered output element; bias AFTER the scatter, per the C pass
    order (rescale_f32(bias[oc], bias_scale, s_acc) added to every (b, oc, l)).

    VALID-only geometry (Phase-1 ConvT1d forward contract, and the only
    padding these fixtures use): pad_left = 0, out_len = (input_length-1)*
    stride + dilation*(kernel_size-1) + output_padding + 1.

    `w_mantissas` is ConvT1d's [in_channels, out_channels, kernel_size]
    row-major flat storage (conv-groups == 1 here -- quantization groups
    only, mirroring conv1d_grouped_ref's scope): the weight index for
    (ic, oc, k) is (ic*out_channels + oc)*kernel_size + k -- the SAME flat
    index convTranspose1dKernelSymInt32Grouped reads at (:235's wArr[...]),
    so the per-product group is g = w_idx // group_size directly.

    NOTE on "per-channel" in THIS layout: a contiguous storage group only
    ever spans consecutive flat indices, and ConvT1d storage interleaves
    output channels INSIDE each input-channel slab -- so groupSize =
    out_channels*kernel_size ("per-channel" fixture) means one group per
    INPUT channel (one ic-slab), NOT per output channel. A per-OUTPUT-channel
    grouping is not expressible as contiguous groups in this layout at all.

    `x_mantissas` is [batch, in_channels, input_length] row-major flat.
    Returns (out flat [batch*out_channels*out_len], s_acc, out_len)."""
    out_len = (input_length - 1) * stride + dilation * (kernel_size - 1) + output_padding + 1
    max_scale = max(w_scales)
    # stored sAcc: the canonical product, CEIL (keeps every group factor <= 1)
    s_acc = product_scale(in_scale, max_scale, CEIL)
    # Per-group product scale, float32-mirrored exactly like the C kernel's
    # inScale * weightGroups->scales[g] (both float32 operands, float32 mul).
    param_scales = [(torch.tensor(in_scale, dtype=torch.float32) *
                    torch.tensor(s, dtype=torch.float32)).item() for s in w_scales]

    out = [0] * (batch * out_channels * out_len)
    for b in range(batch):
        for ic in range(in_channels):
            for in_pos in range(input_length):
                x_val = x_mantissas[(b * in_channels + ic) * input_length + in_pos]
                for oc in range(out_channels):
                    for k in range(kernel_size):
                        out_idx = in_pos * stride + k * dilation
                        w_idx = (ic * out_channels + oc) * kernel_size + k
                        g = w_idx // group_size
                        out[(b * out_channels + oc) * out_len + out_idx] += rescale_f32(
                            x_val * w_mantissas[w_idx], param_scales[g], s_acc)

    if bias_mantissas is not None:
        for oc in range(out_channels):
            seed = rescale_f32(bias_mantissas[oc], bias_scale, s_acc)
            for b in range(batch):
                for l in range(out_len):
                    out[(b * out_channels + oc) * out_len + l] += seed
    return out, s_acc, out_len


# ---- The grouped ConvT scatter's per-group integer fold
# (SymGroupFold.h, convTranspose1dKernelSymInt32Grouped's fold path). Python
# ints only, independent of the C code: E, F, A and every fold are derived
# here from the canonical (m, e) of each scale. ----

FOLD_FRAC_BITS_MIN = 1
FOLD_FRAC_BITS_MAX = 8
FOLD_MAX_X_BITS = 16
_INT32_MAX = 2 ** 31 - 1
_SCALE_E_MIN = -140
_SCALE_E_MAX = 113


# The group fold's seed-rescale guard limit (ODT_GROUP_FOLD_SEED_LIMIT, SymGroupFold.h)
FOLD_SEED_LIMIT = _INT32_MAX - 32768 * 32767


def fold_seed_at(seed_at_max: int, frac: int) -> int:
    """symGroupFoldInit's seed bound at F from the bound at F = 8: the ceil of
    a 2^(8-F) coarser grid, plus ceil(seed * 2^-22) + 1 of float/rounding
    slack (0 stays 0; past the seed guard no slack is added)."""
    k = FOLD_FRAC_BITS_MAX - frac
    seed = -(-seed_at_max // (1 << k))
    if seed == 0 or seed > FOLD_SEED_LIMIT:
        return seed
    return seed + -(-seed // (1 << 22)) + 1


def fold_frac_bits(x_bits: int, n_max: int, w_min: int, w_max: int, in_e: int, e_max: int,
                   seed_at_max: int = 0):
    """The fold's F, or None where the kernel keeps its legacy float path.

    F is the largest value in [1, 8] for which n_max terms of
    (x widened to [x_min*2^F - 1, x_max*2^F + 1]) * [w_min, w_max], plus the
    seed bound fold_seed_at(seed_at_max, F), provably fit int32
    (n_max * max|corner| + seed <= INT32_MAX), that seed passes the
    seed-rescale guard (<= FOLD_SEED_LIMIT), and A's exponent
    in_e + e_max + 15 - F is canonical. Inputs wider than 16 bits always take
    the legacy path."""
    if x_bits > FOLD_MAX_X_BITS:
        return None
    x_min, x_max = -(1 << (x_bits - 1)), (1 << (x_bits - 1)) - 1
    for frac in range(FOLD_FRAC_BITS_MAX, FOLD_FRAC_BITS_MIN - 1, -1):
        lo, hi = x_min * 2 ** frac - 1, x_max * 2 ** frac + 1
        corners = [lo * w_min, lo * w_max, hi * w_min, hi * w_max]
        term = max(max(corners), -min(corners), 0)
        seed = fold_seed_at(seed_at_max, frac)
        if seed > FOLD_SEED_LIMIT:
            continue
        if term > _INT32_MAX or n_max * term + seed > _INT32_MAX:
            continue
        acc_e = in_e + e_max + 15 - frac
        return frac if _SCALE_E_MIN <= acc_e <= _SCALE_E_MAX else None
    return None


def width_for_range(max_pos: int, max_neg_mag: int) -> int:
    """symAccumWidthForRange: the smallest two's-complement width in [1, 32]."""
    w = 1
    while w < 32 and (max_pos > (1 << (w - 1)) - 1 or max_neg_mag > (1 << (w - 1))):
        w += 1
    return w


def side_bound(n: int, term: int, seed_shift: int) -> int:
    """symAccumSideBound on a non-rescaled site."""
    bound = n * term
    return bound + seed_shift if seed_shift >= 0 else max(bound + seed_shift, 0)


def fold_result_bits(x_bits, frac, n, w_min, w_max, seeds):
    """symAccumResultBits of the fold path's site: x widened by F, the seed
    range [min(seeds), max(seeds)] ([0, 0] without bias)."""
    x_min, x_max = -(1 << (x_bits - 1)), (1 << (x_bits - 1)) - 1
    lo, hi = x_min * 2 ** frac - 1, x_max * 2 ** frac + 1
    corners = [lo * w_min, lo * w_max, hi * w_min, hi * w_max]
    t_pos, t_neg = max(max(corners), 0), max(-min(corners), 0)
    seed_min, seed_max = (min(seeds), max(seeds)) if seeds else (0, 0)
    max_abs_seed = max(abs(seed_min), abs(seed_max))
    assert n * max(t_pos, t_neg) + max_abs_seed <= _INT32_MAX, "fixture is not proven safe"
    return width_for_range(side_bound(n, t_pos, seed_max), side_bound(n, t_neg, -seed_min))


def fold_bias_seed_at_max(bias_mantissas, bias_scale, in_m: int, in_e: int, e_max: int) -> int:
    """The bias seed bound at the finest A (F = 8), exact: ceil(max|b| * bs / A8);
    0 without bias (symGroupFoldBiasSeedAtFracMax)."""
    if bias_mantissas is None:
        return 0
    a8 = Fraction(in_m) * Fraction(2) ** (in_e + e_max + 15 - FOLD_FRAC_BITS_MAX)
    q = max(abs(b) for b in bias_mantissas) * Fraction(bias_scale) / a8
    return -(-q.numerator // q.denominator)


def mul_shift_round_half_away(v: int, m: int, s: int) -> int:
    """round(v * m * 2^-s), half away from zero, exact (symMulShiftRound HALF_AWAY)."""
    q = v * m
    if s == 0:
        return q
    r = (abs(q) + (1 << (s - 1))) >> s
    return r if q >= 0 else -r


def convt_grouped_fold_ref(x_mantissas, in_scale: float, x_bits: int, w_mantissas, w_scales,
                           group_size: int, w_min: int, w_max: int, batch: int,
                           in_channels: int, out_channels: int, kernel_size: int,
                           input_length: int, stride: int = 1, dilation: int = 1,
                           output_padding: int = 0, pad_left: int = 0, out_len=None,
                           bias_mantissas=None, bias_scale=None, self_check: bool = True,
                           conv_groups: int = 1):
    """The grouped ConvT scatter's fold path, HALF_AWAY, in Python ints.

    E = max_g e_g; F = fold_frac_bits(x_bits, (in_channels/conv_groups)*kernel_size, ...);
    A = {in.m, in.e + E + 15 - F}. Each input code x meeting group g is folded
    once, x_g = round(x * m_g * 2^-(E - e_g + 15 - F)), and x_g * w accumulates
    exactly at A. Zero rule: x == 0 contributes nothing and is never folded.
    Bias (optional) is seeded after the scatter at float(A) through the C
    kernel's float primitive (rescale_f32), like the legacy pass.

    Geometry: the weight is ConvT's [in, out/conv_groups, K] storage; input
    channel ic belongs to conv group cg = ic // (in/conv_groups) and reaches
    oc = cg*outPer + ocOffset through w_idx = (ic*outPer + ocOffset)*K + k
    (outPer = out/conv_groups); quantization group = w_idx // group_size. Output
    position in_pos*stride + k*dilation - pad_left, skipped outside
    [0, out_len) (out_len defaults to the VALID length; pass it with pad_left).

    self_check: the scatter (before bias) is within 0.5*A*sum|w| of the exact
    rational dx at every element (sum over that element's contributing
    products) -- the fold's error bound.

    Returns a dict: out (flat [batch, out_channels, out_len]), acc_scale
    (float(A)), acc_m, acc_e, frac_bits, out_len, w_abs_sum (per element)."""
    if out_len is None:
        assert pad_left == 0, "convt_grouped_fold_ref: pass out_len with pad_left"
        out_len = (input_length - 1) * stride + dilation * (kernel_size - 1) + output_padding + 1
    in_m, in_e = decompose(in_scale)
    ws = [decompose(s) for s in w_scales]
    e_max = max(e for _, e in ws)
    assert in_channels % conv_groups == 0 and out_channels % conv_groups == 0
    in_per, out_per = in_channels // conv_groups, out_channels // conv_groups
    seed_at_max = fold_bias_seed_at_max(bias_mantissas, bias_scale, in_m, in_e, e_max)
    frac = fold_frac_bits(x_bits, in_per * kernel_size, w_min, w_max, in_e, e_max, seed_at_max)
    assert frac is not None, "convt_grouped_fold_ref: fixture lands on the legacy path"
    acc_e = in_e + e_max + 15 - frac
    acc = Fraction(in_m) * Fraction(2) ** acc_e

    n_out = batch * out_channels * out_len
    out = [0] * n_out
    exact = [Fraction(0)] * n_out
    w_abs_sum = [0] * n_out
    for b in range(batch):
        for ic in range(in_channels):
            for in_pos in range(input_length):
                x = x_mantissas[(b * in_channels + ic) * input_length + in_pos]
                if x == 0:
                    continue
                for oc_off in range(out_per):
                    oc = (ic // in_per) * out_per + oc_off
                    for k in range(kernel_size):
                        o = in_pos * stride + k * dilation - pad_left
                        if o < 0 or o >= out_len:
                            continue
                        w_idx = (ic * out_per + oc_off) * kernel_size + k
                        m_g, e_g = ws[w_idx // group_size]
                        x_g = mul_shift_round_half_away(x, m_g, e_max - e_g + 15 - frac)
                        w = w_mantissas[w_idx]
                        flat = (b * out_channels + oc) * out_len + o
                        out[flat] += x_g * w
                        assert abs(out[flat]) <= _INT32_MAX
                        exact[flat] += (Fraction(x * w * in_m * m_g) *
                                        Fraction(2) ** (in_e + e_g))
                        w_abs_sum[flat] += abs(w)

    if self_check:
        for i in range(n_out):
            err = abs(out[i] * acc - exact[i])
            assert err <= Fraction(w_abs_sum[i], 2) * acc, (
                f"convt_grouped_fold_ref: element {i} misses the 0.5*A*sum|w| bound "
                f"({float(err)} > {float(Fraction(w_abs_sum[i], 2) * acc)})")

    acc_float = float(acc)
    if bias_mantissas is not None:
        for oc in range(out_channels):
            seed = rescale_f32(bias_mantissas[oc], bias_scale, acc_float)
            for b in range(batch):
                for l in range(out_len):
                    out[(b * out_channels + oc) * out_len + l] += seed
    return {"out": out, "acc_scale": acc_float, "acc_m": in_m, "acc_e": acc_e,
            "frac_bits": frac, "out_len": out_len, "w_abs_sum": w_abs_sum}


def conv1d_dx_grouped_fold_ref(loss_mantissas, loss_scale: float, loss_bits: int, w_mantissas,
                               w_scales, group_size: int, w_min: int, w_max: int, batch: int,
                               in_channels: int, out_channels: int, kernel_size: int,
                               input_length: int, stride: int = 1, dilation: int = 1):
    """Conv1d dx through the grouped ConvT scatter's fold path. The adjoint of
    a VALID forward Conv1d is a scatter of lossGrad [batch, out_channels,
    fwd_out_len] into dx [batch, in_channels, input_length] through the SAME
    weight: the scatter reads w at (ic'*outC' + oc')*K + k with ic' over
    Conv1d's out_channels and oc' over its in_channels, i.e. exactly Conv1d's
    own [out, in, K] storage index, so w_mantissas is passed in that order and
    g = w_idx // group_size binds unchanged. VALID, conv groups 1, no bias.
    Returns convt_grouped_fold_ref's dict."""
    eff_k = dilation * (kernel_size - 1) + 1
    assert input_length >= eff_k, "conv1d_dx_grouped_fold_ref: forward geometry is empty"
    forward_out_len = (input_length - eff_k) // stride + 1
    assert (forward_out_len - 1) * stride + eff_k == input_length, (
        "conv1d_dx_grouped_fold_ref: VALID forward geometry does not invert exactly")
    r = convt_grouped_fold_ref(loss_mantissas, loss_scale, loss_bits, w_mantissas, w_scales,
                               group_size, w_min, w_max, batch, out_channels, in_channels,
                               kernel_size, forward_out_len, stride, dilation, 0)
    assert r["out_len"] == input_length
    return r


# ---- The grouped Conv1d gather's integer combine
# (conv1dKernelSymInt32Grouped's fold path). Python ints only, E/F/A derived
# here from the canonical (m, e) of each scale, independent of the C code. ----


def conv1d_grouped_fold_ref(x_mantissas, in_scale: float, x_bits: int, w_mantissas, w_scales,
                            group_size: int, w_min: int, w_max: int, batch: int,
                            in_channels: int, out_channels: int, kernel_size: int,
                            input_length: int, stride: int = 1, dilation: int = 1,
                            padding_type: str = "VALID", padding: int = 0,
                            bias_mantissas=None, bias_scale=None, conv_groups: int = 1,
                            self_check: bool = True):
    """The grouped Conv1d gather's fold path, HALF_AWAY, in Python ints.

    E = max_g e_g; F = fold_frac_bits(x_bits, (in_channels/conv_groups)*K, w range,
    seed bound of the bias at the finest A); A = {in.m, in.e + E + 15 - F}. Per
    (b, oc, outPos) the reduction walks the visited weight indices exactly like
    conv1d_grouped_ref; each group RUN's raw int partial is combined ONCE,
        acc += round(partial * m_g * 2^-(E - e_g + 15 - F)),
    starting from the bias seed rescaled onto float(A) by the C kernel's float
    primitive (rescale_f32). A window with no valid tap combines nothing (its
    output is the seed alone).

    self_check: per element |(out - seed)*A - exact| <= 0.5*A*combines (the
    fold's error bound; exact = the rational bias-free conv), every combine
    term |t| <= |partial|*2^F, and every running acc fits int32.

    Returns a dict: out (flat [batch, out_channels, out_len]), acc_scale
    (float(A)), acc_m, acc_e, frac_bits, out_len, combines (per element),
    seeds (per oc)."""
    assert in_channels % conv_groups == 0 and out_channels % conv_groups == 0
    in_per, out_per = in_channels // conv_groups, out_channels // conv_groups
    geom = window_geometry_1d(input_length, kernel_size, stride, dilation, padding_type, padding)
    out_len = geom["out_len"]
    in_m, in_e = decompose(in_scale)
    ws = [decompose(s) for s in w_scales]
    e_max = max(e for _, e in ws)
    seed_at_max = fold_bias_seed_at_max(bias_mantissas, bias_scale, in_m, in_e, e_max)
    frac = fold_frac_bits(x_bits, in_per * kernel_size, w_min, w_max, in_e, e_max, seed_at_max)
    assert frac is not None, "conv1d_grouped_fold_ref: fixture lands on the legacy path"
    acc_e = in_e + e_max + 15 - frac
    acc = Fraction(in_m) * Fraction(2) ** acc_e
    acc_float = float(acc)
    seeds = [0] * out_channels
    if bias_mantissas is not None:
        seeds = [rescale_f32(b, bias_scale, acc_float) for b in bias_mantissas]

    out, combines = [], []
    for b in range(batch):
        for oc in range(out_channels):
            in_lo = (oc // out_per) * in_per
            w_base = oc * in_per * kernel_size
            for out_pos in range(out_len):
                fvi, fvk, vc = window_slice_1d_full(geom, out_pos)
                total = seeds[oc]
                exact = Fraction(0)
                partial, current, n_comb = 0, None, 0

                def combine():
                    m_g, e_g = ws[current]
                    t = mul_shift_round_half_away(partial, m_g, e_max - e_g + 15 - frac)
                    assert abs(t) <= abs(partial) * 2 ** frac
                    return t

                for ic_off in range(in_per):
                    ic = in_lo + ic_off
                    for i in range(vc):
                        w_idx = w_base + ic_off * kernel_size + fvk + i
                        g = w_idx // group_size
                        if g != current:
                            if current is not None:
                                total += combine()
                                n_comb += 1
                                assert abs(total) <= _INT32_MAX
                            partial, current = 0, g
                        x = x_mantissas[(b * in_channels + ic) * input_length + fvi + i * dilation]
                        w = w_mantissas[w_idx]
                        partial += x * w
                        m_g, e_g = ws[g]
                        exact += Fraction(x * w * in_m * m_g) * Fraction(2) ** (in_e + e_g)
                if current is not None:
                    total += combine()
                    n_comb += 1
                    assert abs(total) <= _INT32_MAX
                if self_check:
                    err = abs((total - seeds[oc]) * acc - exact)
                    assert err <= Fraction(n_comb, 2) * acc, (
                        f"conv1d_grouped_fold_ref: ({b}, {oc}, {out_pos}) misses the "
                        f"0.5*A*combines bound ({float(err)} > {float(Fraction(n_comb, 2) * acc)})")
                out.append(total)
                combines.append(n_comb)
    return {"out": out, "acc_scale": acc_float, "acc_m": in_m, "acc_e": acc_e,
            "frac_bits": frac, "out_len": out_len, "combines": combines, "seeds": seeds}


# ---- dx-orientation reference for the ConvT1d adjoint (the Conv1d one is
# conv1d_dx_grouped_fold_ref above). A pure PARAMETER REMAPPING of the forward emulations above -- the flat
# weight STORAGE index each core computes in the adjoint role is identical to
# the layer's own storage index, so the group binding (g = w_idx // group_size)
# carries over unchanged. VALID-only (the dx fixtures' scope; the C kernels
# additionally handle the SAME/EXPLICIT adjoint, exercised by the FORWARD SAME
# fixture instead). ----


def convT1d_dx_grouped_fold_ref(loss_mantissas, loss_scale: float, loss_bits: int, w_mantissas,
                                w_scales, group_size: int, w_min: int, w_max: int, batch: int,
                                in_channels: int, out_channels: int, kernel_size: int,
                                input_length: int, stride: int = 1, dilation: int = 1,
                                output_padding: int = 0):
    """ConvT1d dx (propLoss) with a grouped weight: the adjoint of a VALID
    forward ConvT1d is a GATHER (correlation) of lossGrad with the SAME
    weight -- conv1dTransposedBackward routes it to conv1dKernelSymInt32Grouped
    (running group-partial, one integer combine per group run), so this ref delegates to conv1d_grouped_fold_ref with the roles
    swapped: the gather's "input" is lossGrad [batch, out_channels, out_len]
    and its "output" is dx [batch, in_channels, input_length]. Parameters are
    named from the FORWARD ConvT1d's perspective (in_channels/out_channels/
    input_length = x's channels/Lin).

    Weight-index identity: conv1d_grouped_fold_ref reads w at
    (oc_ref*inC_ref + ic_ref)*K + k with oc_ref over ITS out-channels
    (= ConvT1d's in_channels) and ic_ref over ITS in-channels (= ConvT1d's
    out_channels) -- i.e. (ic_convT*out_channels + oc_convT)*K + k, exactly
    ConvT1d's [in_channels, out_channels, K] flat storage index, so
    `w_mantissas` is passed in ConvT1d's OWN storage order and the group
    binding carries over unchanged. outputPadding only pads trailing zeros of
    the forward output; the adjoint gather walks the padded length, whose
    tail windows the geometry then clips -- fixtures here use 0.
    conv-groups==1 only. No bias. Returns conv1d_grouped_fold_ref's dict."""
    out_len = ((input_length - 1) * stride + dilation * (kernel_size - 1) +
               output_padding + 1)
    r = conv1d_grouped_fold_ref(loss_mantissas, loss_scale, loss_bits, w_mantissas, w_scales,
                                group_size, w_min, w_max, batch, out_channels, in_channels,
                                kernel_size, out_len, stride, dilation, "VALID", 0)
    assert r["out_len"] == input_length, (
        f"convT1d_dx_grouped_fold_ref: adjoint gather length {r['out_len']} != forward "
        f"input length {input_length}")
    return r


# ---- Conv2d grouped references. Each is its 1D twin with the length walk
# split into (h, then w) and the tap walk into (kh, then kw): the weight index
# ((oc*inPer + icOffset)*kH + kh)*kW + kw is visited in increasing order, so
# the group binding g = w_idx // group_size and the combine points carry over
# from the 1D refs unchanged. Tensors are NCHW contiguous, flat lists. ----


def _conv2d_geometry(in_h, in_w, kh, kw, stride, padding_type, padding):
    """Per-axis window_geometry_1d (dilation 1), as windowGeometry2dCalc."""
    return (window_geometry_1d(in_h, kh, stride[0], 1, padding_type, padding[0]),
            window_geometry_1d(in_w, kw, stride[1], 1, padding_type, padding[1]))


def _conv2d_gather_walk(geom_h, geom_w, w_base, kh, kw, in_per, x_base, in_h, in_w, oh, ow):
    """The visited (w_idx, x_idx) pairs of one output, in the kernel's order."""
    fh, fkh, vh = window_slice_1d_full(geom_h, oh)
    fw, fkw, vw = window_slice_1d_full(geom_w, ow)
    for ic_off in range(in_per):
        for i in range(vh):
            for j in range(vw):
                w_idx = w_base + (ic_off * kh + fkh + i) * kw + fkw + j
                x_idx = x_base + (ic_off * in_h + fh + i) * in_w + fw + j
                yield w_idx, x_idx


def conv2d_grouped_ref(x_mantissas, in_scale: float, w_mantissas, w_scales, group_size: int,
                       batch: int, in_channels: int, out_channels: int, kh: int, kw: int,
                       in_h: int, in_w: int, stride=(1, 1), padding_type: str = "VALID",
                       padding=(0, 0), bias_mantissas=None, bias_scale=None,
                       conv_groups: int = 1):
    """conv2dKernelSymInt32Grouped's legacy float path (conv1d_grouped_ref in
    2D): exact int partials per group run, a rescale_f32 (HALF_AWAY) combine
    into s_acc = product_scale(in_scale, max(w_scales), CEIL) at every group
    change and at the end of each reduction; bias seeded at s_acc.
    Returns (out flat [batch, out_channels, out_h, out_w], s_acc, out_h, out_w)."""
    in_per, out_per = in_channels // conv_groups, out_channels // conv_groups
    geom_h, geom_w = _conv2d_geometry(in_h, in_w, kh, kw, stride, padding_type, padding)
    s_acc = product_scale(in_scale, max(w_scales), CEIL)
    param_scales = [(torch.tensor(in_scale, dtype=torch.float32) *
                     torch.tensor(s, dtype=torch.float32)).item() for s in w_scales]
    out = []
    for b in range(batch):
        for oc in range(out_channels):
            x_base = (b * in_channels + (oc // out_per) * in_per) * in_h * in_w
            w_base = oc * in_per * kh * kw
            seed = 0 if bias_mantissas is None else rescale_f32(bias_mantissas[oc], bias_scale,
                                                                s_acc)
            for oh in range(geom_h["out_len"]):
                for ow in range(geom_w["out_len"]):
                    acc, partial, current = seed, 0, None
                    for w_idx, x_idx in _conv2d_gather_walk(geom_h, geom_w, w_base, kh, kw,
                                                            in_per, x_base, in_h, in_w, oh, ow):
                        g = w_idx // group_size
                        if g != current:
                            if current is not None:
                                acc += rescale_f32(partial, param_scales[current], s_acc)
                            partial, current = 0, g
                        partial += x_mantissas[x_idx] * w_mantissas[w_idx]
                    if current is not None:
                        acc += rescale_f32(partial, param_scales[current], s_acc)
                    out.append(acc)
    return out, s_acc, geom_h["out_len"], geom_w["out_len"]


def conv2d_grouped_fold_ref(x_mantissas, in_scale: float, x_bits: int, w_mantissas, w_scales,
                            group_size: int, w_min: int, w_max: int, batch: int,
                            in_channels: int, out_channels: int, kh: int, kw: int, in_h: int,
                            in_w: int, stride=(1, 1), padding_type: str = "VALID",
                            padding=(0, 0), bias_mantissas=None, bias_scale=None,
                            conv_groups: int = 1, self_check: bool = True):
    """conv2dKernelSymInt32Grouped's fold path (conv1d_grouped_fold_ref in 2D),
    HALF_AWAY, Python ints: F = fold_frac_bits(x_bits, (Cin/g)*kH*kW, ...),
    A = {in.m, in.e + E + 15 - F}, one integer combine per group run.
    self_check: |(out - seed)*A - exact| <= 0.5*A*combines per element.
    Returns conv1d_grouped_fold_ref's dict with out_h/out_w for out_len."""
    in_per, out_per = in_channels // conv_groups, out_channels // conv_groups
    geom_h, geom_w = _conv2d_geometry(in_h, in_w, kh, kw, stride, padding_type, padding)
    in_m, in_e = decompose(in_scale)
    ws = [decompose(s) for s in w_scales]
    e_max = max(e for _, e in ws)
    seed_at_max = fold_bias_seed_at_max(bias_mantissas, bias_scale, in_m, in_e, e_max)
    frac = fold_frac_bits(x_bits, in_per * kh * kw, w_min, w_max, in_e, e_max, seed_at_max)
    assert frac is not None, "conv2d_grouped_fold_ref: fixture lands on the legacy path"
    acc_e = in_e + e_max + 15 - frac
    acc = Fraction(in_m) * Fraction(2) ** acc_e
    acc_float = float(acc)
    seeds = [0] * out_channels
    if bias_mantissas is not None:
        seeds = [rescale_f32(b, bias_scale, acc_float) for b in bias_mantissas]

    def combine(partial, g):
        m_g, e_g = ws[g]
        t = mul_shift_round_half_away(partial, m_g, e_max - e_g + 15 - frac)
        assert abs(t) <= abs(partial) * 2 ** frac
        return t

    out, combines = [], []
    for b in range(batch):
        for oc in range(out_channels):
            x_base = (b * in_channels + (oc // out_per) * in_per) * in_h * in_w
            w_base = oc * in_per * kh * kw
            for oh in range(geom_h["out_len"]):
                for ow in range(geom_w["out_len"]):
                    total, exact = seeds[oc], Fraction(0)
                    partial, current, n_comb = 0, None, 0
                    for w_idx, x_idx in _conv2d_gather_walk(geom_h, geom_w, w_base, kh, kw,
                                                            in_per, x_base, in_h, in_w, oh, ow):
                        g = w_idx // group_size
                        if g != current:
                            if current is not None:
                                total += combine(partial, current)
                                n_comb += 1
                                assert abs(total) <= _INT32_MAX
                            partial, current = 0, g
                        x, w = x_mantissas[x_idx], w_mantissas[w_idx]
                        partial += x * w
                        m_g, e_g = ws[g]
                        exact += Fraction(x * w * in_m * m_g) * Fraction(2) ** (in_e + e_g)
                    if current is not None:
                        total += combine(partial, current)
                        n_comb += 1
                        assert abs(total) <= _INT32_MAX
                    if self_check:
                        err = abs((total - seeds[oc]) * acc - exact)
                        assert err <= Fraction(n_comb, 2) * acc, (
                            f"conv2d_grouped_fold_ref: ({b}, {oc}, {oh}, {ow}) misses the "
                            f"0.5*A*combines bound")
                    out.append(total)
                    combines.append(n_comb)
    return {"out": out, "acc_scale": acc_float, "acc_m": in_m, "acc_e": acc_e,
            "frac_bits": frac, "out_h": geom_h["out_len"], "out_w": geom_w["out_len"],
            "combines": combines, "seeds": seeds}


def _convt2d_scatter_walk(x_mantissas, batch, in_channels, out_channels, kh, kw, in_h, in_w,
                          stride, pad, out_h, out_w, conv_groups):
    """Every (x, w_idx, flat out index) product of the 2D transposed-conv
    scatter: x [batch, in, in_h, in_w], weight [in, out/g, kh, kw], output
    position i*stride + k - pad per axis, clipped to [0, out)."""
    in_per, out_per = in_channels // conv_groups, out_channels // conv_groups
    for b in range(batch):
        for ic in range(in_channels):
            for ih in range(in_h):
                for iw in range(in_w):
                    x = x_mantissas[((b * in_channels + ic) * in_h + ih) * in_w + iw]
                    for oc_off in range(out_per):
                        oc = (ic // in_per) * out_per + oc_off
                        for a in range(kh):
                            oh = ih * stride[0] + a - pad[0]
                            if oh < 0 or oh >= out_h:
                                continue
                            for c in range(kw):
                                ow = iw * stride[1] + c - pad[1]
                                if ow < 0 or ow >= out_w:
                                    continue
                                w_idx = ((ic * out_per + oc_off) * kh + a) * kw + c
                                yield x, w_idx, ((b * out_channels + oc) * out_h + oh) * out_w + ow


def convT2d_grouped_ref(x_mantissas, in_scale: float, w_mantissas, w_scales, group_size: int,
                        batch: int, in_channels: int, out_channels: int, kh: int, kw: int,
                        in_h: int, in_w: int, stride=(1, 1), pad=(0, 0), out_h=None,
                        out_w=None, conv_groups: int = 1):
    """The grouped 2D scatter's legacy float path (convT1d_grouped_ref in 2D):
    one rescale_f32 (HALF_AWAY) per product into s_acc =
    product_scale(in_scale, max(w_scales), CEIL). No bias (the Conv2d dx role).
    Returns (out flat [batch, out_channels, out_h, out_w], s_acc)."""
    s_acc = product_scale(in_scale, max(w_scales), CEIL)
    param_scales = [(torch.tensor(in_scale, dtype=torch.float32) *
                     torch.tensor(s, dtype=torch.float32)).item() for s in w_scales]
    out = [0] * (batch * out_channels * out_h * out_w)
    for x, w_idx, o in _convt2d_scatter_walk(x_mantissas, batch, in_channels, out_channels, kh,
                                             kw, in_h, in_w, stride, pad, out_h, out_w,
                                             conv_groups):
        out[o] += rescale_f32(x * w_mantissas[w_idx], param_scales[w_idx // group_size], s_acc)
    return out, s_acc


def convt2d_grouped_fold_ref(x_mantissas, in_scale: float, x_bits: int, w_mantissas, w_scales,
                             group_size: int, w_min: int, w_max: int, batch: int,
                             in_channels: int, out_channels: int, kh: int, kw: int, in_h: int,
                             in_w: int, stride=(1, 1), pad=(0, 0), out_h=None, out_w=None,
                             conv_groups: int = 1, self_check: bool = True):
    """The grouped 2D scatter's fold path (convt_grouped_fold_ref in 2D),
    HALF_AWAY, no bias: F = fold_frac_bits(x_bits, (in/g)*kh*kw, ...), each
    input code folded per group, x_g * w accumulated exactly at A.
    self_check: within 0.5*A*sum|w| of the exact rational result.
    Returns a dict: out, acc_scale, acc_m, acc_e, frac_bits."""
    in_m, in_e = decompose(in_scale)
    ws = [decompose(s) for s in w_scales]
    e_max = max(e for _, e in ws)
    frac = fold_frac_bits(x_bits, (in_channels // conv_groups) * kh * kw, w_min, w_max, in_e,
                          e_max)
    assert frac is not None, "convt2d_grouped_fold_ref: fixture lands on the legacy path"
    acc_e = in_e + e_max + 15 - frac
    acc = Fraction(in_m) * Fraction(2) ** acc_e
    n_out = batch * out_channels * out_h * out_w
    out = [0] * n_out
    exact = [Fraction(0)] * n_out
    w_abs_sum = [0] * n_out
    for x, w_idx, o in _convt2d_scatter_walk(x_mantissas, batch, in_channels, out_channels, kh,
                                             kw, in_h, in_w, stride, pad, out_h, out_w,
                                             conv_groups):
        if x == 0:
            continue
        m_g, e_g = ws[w_idx // group_size]
        w = w_mantissas[w_idx]
        out[o] += mul_shift_round_half_away(x, m_g, e_max - e_g + 15 - frac) * w
        assert abs(out[o]) <= _INT32_MAX
        exact[o] += Fraction(x * w * in_m * m_g) * Fraction(2) ** (in_e + e_g)
        w_abs_sum[o] += abs(w)
    if self_check:
        for i in range(n_out):
            assert abs(out[i] * acc - exact[i]) <= Fraction(w_abs_sum[i], 2) * acc, (
                f"convt2d_grouped_fold_ref: element {i} misses the 0.5*A*sum|w| bound")
    return {"out": out, "acc_scale": float(acc), "acc_m": in_m, "acc_e": acc_e,
            "frac_bits": frac}


def conv2d_dx_geometry(in_h, in_w, kh, kw, stride, padding_type, padding):
    """(pad_top, pad_left, out_h, out_w) of the forward Conv2d whose dx is taken."""
    geom_h, geom_w = _conv2d_geometry(in_h, in_w, kh, kw, stride, padding_type, padding)
    return geom_h["pad_left"], geom_w["pad_left"], geom_h["out_len"], geom_w["out_len"]


def conv2d_dx_grouped_fold_ref(loss_mantissas, loss_scale: float, loss_bits: int, w_mantissas,
                               w_scales, group_size: int, w_min: int, w_max: int, batch: int,
                               in_channels: int, out_channels: int, kh: int, kw: int, in_h: int,
                               in_w: int, stride=(1, 1), padding_type: str = "VALID",
                               padding=(0, 0), conv_groups: int = 1):
    """Conv2d dx through the grouped 2D scatter's fold path
    (conv1d_dx_grouped_fold_ref in 2D): lossGrad [batch, out_channels, Ho, Wo]
    scattered into dx [batch, in_channels, in_h, in_w] through the forward
    padding. The scatter's weight index is Conv2d's own [out, in/g, kh, kw]
    storage index, so w_mantissas go in that order. No bias."""
    pad_h, pad_w, out_h, out_w = conv2d_dx_geometry(in_h, in_w, kh, kw, stride, padding_type,
                                                    padding)
    return convt2d_grouped_fold_ref(loss_mantissas, loss_scale, loss_bits, w_mantissas,
                                    w_scales, group_size, w_min, w_max, batch, out_channels,
                                    in_channels, kh, kw, out_h, out_w, stride, (pad_h, pad_w),
                                    in_h, in_w, conv_groups)


# ---- Group-quant PR3 Task 4: optimizer enablement on grouped params. The
# update opSpecs declare the param's groupedSymOperandPos, so the existing
# funnel machinery does the requant -- no new C-side conversion code, just
# these two float32-precise primitives (mirroring the FLOAT32-arithmetic
# prologue's dequant and the OUT_WRITE epilogue's requant bit-for-bit) plus
# the SGD momentum==0 update they compose into. ----


def dequant_sym_grouped_f32(mantissas, scales, group_size: int) -> torch.Tensor:
    """float32 mirror of convertSymTensorToFloat32Tensor's grouped path
    (TensorConversion.c): out[i] = (float)mant[i] * scales[g], g = i //
    group_size -- EVERY intermediate stays float32 (never float64, unlike
    stable_dequant_grouped's fixture-construction helper above), matching the
    C `float` arithmetic exactly. Returns a torch.float32 tensor."""
    mant = torch.as_tensor(mantissas, dtype=torch.int32).flatten()
    n = mant.numel()
    assert n % group_size == 0, (
        f"dequant_sym_grouped_f32: n={n} not divisible by group_size={group_size}")
    scales_t = torch.as_tensor(scales, dtype=torch.float32)
    num_groups = n // group_size
    assert scales_t.numel() == num_groups, (
        f"dequant_sym_grouped_f32: {scales_t.numel()} scales for {num_groups} groups")
    per_elem_scale = scales_t.repeat_interleave(group_size)
    return mant.to(torch.float32) * per_elem_scale


def requant_absmax_grouped_f32(values, q_bits: int, group_size: int):
    """float32 mirror of packFloatBufferAsSym's grouped path
    (TensorConversion.c): per-group absMax -> scale = absMax/qMax (1.0 if
    absMax == 0), codes = round_half_away(clamp(value/scale)) -- EVERY
    intermediate stays float32 (the C kernel's `float` arithmetic; never
    float64). group_size == len(values) emulates the whole-tensor (numGroups
    == 1) requant -- used by generators as the "group collapse" mutation
    reference, not a real per-tensor path. Returns (codes: list[int],
    scales: list[float])."""
    x = torch.as_tensor(values, dtype=torch.float32).flatten()
    n = x.numel()
    assert n % group_size == 0, (
        f"requant_absmax_grouped_f32: n={n} not divisible by group_size={group_size}")
    num_groups = n // group_size
    q_max = torch.tensor(2.0 ** (q_bits - 1) - 1, dtype=torch.float32)
    q_min = torch.tensor(-(2.0 ** (q_bits - 1)), dtype=torch.float32)
    codes = []
    scales = []
    for g in range(num_groups):
        grp = x[g * group_size:(g + 1) * group_size]
        abs_max = grp.abs().max()
        scale = torch.tensor(fit_scale(abs_max.item(), q_max.item()), dtype=torch.float32)
        scales.append(scale.item())
        q = round_half_away(grp / scale)
        q = torch.clamp(q, q_min, q_max)
        codes.extend(int(v) for v in q.tolist())
    return codes, scales


# ---- Group-quant PR4 Task 1: nudged code-domain ASYM affine (TFLite-standard),
# deriveAsymGridFromMinMax + emitAsymChunk's per-tensor emulation. DELIBERATE
# numerics change vs the old value-domain int32-zeroPoint grid (group-quant D6):
# the band is nudged to include 0 (mn=min(mn,0), mx=max(mx,0)), which (a)
# makes 0.0 exactly representable (code == zp decodes to exactly 0.0) and
# (b) bounds zpReal into [0, 2^b-1] BY CONSTRUCTION, so the code-domain
# zeroPoint fits uint16 for qBits <= 16. Encode rounds the value quotient
# FIRST and adds the integer zp AFTER (round(v/scale) + zp), unlike the old
# single-round round(v/scale - zp_old) -- ties on negative values land
# differently (HALF_AWAY's "away" flips with the shift), so old pins
# re-derive through here, never by sign-flipping the old codes. ----


def quantize_asym_nudged(values, q_bits: int):
    """float32 mirror of the nudged code-domain ASYM quantizer
    (deriveAsymGridFromMinMax + emitAsymChunk, TensorConversion.c): EVERY
    intermediate stays float32, matching the C `float` arithmetic exactly.
      mn = min(min(values), 0); mx = max(max(values), 0)
      scale = (mx - mn)/(2^b - 1)   (mn == mx only for the all-zero buffer
                                     -> scale = 1.0, the adapted constant-band
                                     fallback)
      zp    = clamp(round_half_away(-mn/scale), 0, 2^b - 1)   [uint16 domain]
      code  = clamp(round_half_away(v/scale) + zp, 0, 2^b - 1)
      deq   = (code - zp) * scale
    Self-checks: zp in [0, 2^b-1]; any 0.0 input decodes to EXACTLY 0.0;
    every in-band value round-trips within 0.5*scale (+1 ulp headroom).
    Returns (codes: list[int], scale: float, zp: int)."""
    assert 1 <= q_bits <= 16, f"quantize_asym_nudged: qBits {q_bits} outside [1, 16]"
    x = torch.as_tensor(values, dtype=torch.float32).flatten()
    assert x.numel() > 0, "quantize_asym_nudged: empty buffer has no grid (n==0 is a C no-op)"
    q_max = 2 ** q_bits - 1
    zero = torch.tensor(0.0, dtype=torch.float32)
    mn = torch.minimum(x.min(), zero)
    mx = torch.maximum(x.max(), zero)
    if mn.item() == mx.item():
        # post-nudge mn == mx only when the whole buffer is 0.0
        assert mn.item() == 0.0
        scale = torch.tensor(1.0, dtype=torch.float32)
    else:
        # the canonical grid FIRST (CEIL of the float32 quotient's bits),
        # zp and codes derive from it
        span = (mx - mn) / torch.tensor(float(q_max), dtype=torch.float32)
        scale = torch.tensor(canon(span.item(), CEIL), dtype=torch.float32)
    zp_real = (-mn) / scale
    zp = int(round_half_away(zp_real).item())
    zp = max(0, min(q_max, zp))
    codes = []
    for v in x.tolist():
        q = int(round_half_away(torch.as_tensor(v, dtype=torch.float32) / scale).item()) + zp
        codes.append(max(0, min(q_max, q)))
    # -- self-checks (generator aborts rather than emit a self-contradiction) --
    assert 0 <= zp <= q_max, f"quantize_asym_nudged: zp {zp} outside [0, {q_max}]"
    s = scale.item()
    for c, v in zip(codes, x.tolist()):
        deq = float((torch.tensor(float(c - zp), dtype=torch.float32) *
                     scale).item())
        if v == 0.0:
            assert deq == 0.0, (
                f"quantize_asym_nudged: 0.0 decodes to {deq}, not exactly 0.0")
        # 0.5*scale is the exact rounding bound; the additive term covers the
        # float32 v/scale division drift (<= ~1 ulp of the quotient, i.e.
        # ~|v|*2^-23 in value space, doubled for headroom) which matters when
        # a band-edge quotient crosses a tie and the encode clamp folds the
        # overshoot back (e.g. v == mx rounding up).
        assert abs(deq - v) <= 0.5 * s + (abs(v) + s) * 2.0 ** -20, (
            f"quantize_asym_nudged: value {v} round-trips to {deq} "
            f"(err {abs(deq - v)} > scale/2 = {0.5 * s} + drift)")
    return codes, s, zp


def quantize_asym_old_value_domain(values, q_bits: int):
    """The PRE-PR4 value-domain grid (un-nudged, int32 zeroPoint), kept ONLY
    as the generators' old!=new self-check reference: scale = (mx-mn)/(2^b-1)
    on the RAW band, zp_old = round_half_away(mn/scale), code =
    clamp(round_half_away(v/scale - zp_old), 0, 2^b-1) -- the single-round
    encode the old emitAsymChunk used. Returns (codes, scale, zp_old)."""
    x = torch.as_tensor(values, dtype=torch.float32).flatten()
    q_max = 2 ** q_bits - 1
    mn = x.min()
    mx = x.max()
    if mn.item() == mx.item():
        scale = torch.tensor(1.0 if mn.item() == 0.0 else abs(mn.item()),
                             dtype=torch.float32)
    else:
        scale = (mx - mn) / torch.tensor(float(q_max), dtype=torch.float32)
    zp_old = int(round_half_away(mn / scale).item())
    codes = []
    for v in x.tolist():
        q = int(round_half_away(
            torch.as_tensor(v, dtype=torch.float32) / scale -
            torch.tensor(float(zp_old), dtype=torch.float32)).item())
        codes.append(max(0, min(q_max, q)))
    return codes, scale.item(), zp_old


# ---- Group-quant PR4 Task 2: per-group (storage-order) nudged code-domain
# ASYM quantization, quantizeFloatToAsym's grouped path (group of element i =
# i // group_size, exactly the SYM grouped grammar) -- each group derives its
# OWN nudged grid via quantize_asym_nudged over the group slice, so all of
# that helper's self-checks (zp bounds, exact-zero decode, round-trip bound)
# run per group. ----


def quantize_asym_grouped(values, q_bits: int, group_size: int):
    """Per-group nudged code-domain ASYM quantization, storage-order groups.
    Mirrors quantizeFloatToAsym's grouped path (TensorConversion.c): phase-1
    per-group min/max + nudge -> scales[g]/zps[g], phase-2 encode each element
    against ITS group's grid (round_half_away(v/scale) + zp, clamped to
    [0, 2^b-1]) -- float32 intermediates throughout (via quantize_asym_nudged).
    Returns (codes: list[int], scales: list[float], zps: list[int])."""
    x = torch.as_tensor(values, dtype=torch.float32).flatten()
    n = x.numel()
    assert n % group_size == 0, (
        f"quantize_asym_grouped: n={n} not divisible by group_size={group_size}")
    codes, scales, zps = [], [], []
    for g0 in range(0, n, group_size):
        c, s, z = quantize_asym_nudged(x[g0:g0 + group_size].tolist(), q_bits)
        codes.extend(c)
        scales.append(s)
        zps.append(z)
    return codes, scales, zps


def dequant_asym_grouped(codes, scales, zps, group_size: int):
    """float32 mirror of convertAsymTensorToFloatTensor's grouped path
    (TensorConversion.c): out[i] = (float)(code[i] - zps[g]) * scales[g],
    g = i // group_size -- the integer subtract is exact (both operands
    <= 2^16-1), the multiply is a single float32 op, matching the C `float`
    arithmetic exactly. Returns a plain list of floats."""
    n = len(codes)
    assert n % group_size == 0, (
        f"dequant_asym_grouped: n={n} not divisible by group_size={group_size}")
    out = []
    for i, c in enumerate(codes):
        g = i // group_size
        out.append(float((torch.tensor(float(c - zps[g]), dtype=torch.float32) *
                          torch.tensor(scales[g], dtype=torch.float32)).item()))
    return out


def sgd_grouped_step_ref(param_mantissas, param_scales, group_size: int, q_bits: int, grad,
                         lr: float, weight_decay: float = 0.0):
    """Group-quant PR3 Task 4: SGD momentum==0 update on a grouped-SYM param
    (sgdStepM's single-op fast path, sgdUpdateKernel {param, grad} -> the
    funnel's declared groupedSymOperandPos==1). Mirrors the executeOp funnel
    exactly:
      prologue: paramDeq = dequant_sym_grouped_f32(param) (float32, per-group)
      kernel:   g = grad + wd*paramDeq;  new = paramDeq - lr*g  (float32,
                same left-to-right op order as sgdUpdateKernel, Sgd.c)
      epilogue: per-group absmax requant (packFloatBufferAsSym's grouped
                path), HALF_AWAY -- holds only if the optimizer's
                writeBackRounding is HALF_AWAY (the fixture must call
                optimizerSetWriteBackRounding(optim, HALF_AWAY); factories
                default to seeded SR_HALF_AWAY, #279).
    `grad` is per-tensor FLOAT32 (the gradInit default -- no dequant/prologue
    conversion needed for it). Returns (new_mantissas: list[int],
    new_scales: list[float])."""
    param_deq = dequant_sym_grouped_f32(param_mantissas, param_scales, group_size)
    g = torch.as_tensor(grad, dtype=torch.float32)
    lr_t = torch.tensor(lr, dtype=torch.float32)
    wd_t = torch.tensor(weight_decay, dtype=torch.float32)
    combined = g + wd_t * param_deq
    new_param = param_deq - lr_t * combined
    return requant_absmax_grouped_f32(new_param, q_bits, group_size)


# ---- BFP epic PR2 Task 3: block-floating-point emulation, matmulBfpTensors'
# kernel reference (docs/conventions/arithmetic-bfp.md §5).
# The fold arithmetic mirrors the C kernel in np.float32 (never float64): one
# int partial per (a-group, b-group) segment, folded via float32 ldexp into a
# float32 accumulator whenever EITHER operand's group changes, plus a tail
# fold. The int partial itself is exact Python arithmetic guarded by an
# INT32-range assert -- the C kernel guarantees that bound via
# bfpValidateBlockHeadroom, never via int64 (int32 partials only). ----

_INT32_MAX = 2 ** 31 - 1


def bfp_derive_stored_exponent(abs_max, q_max, bias, max_stored):
    """Mirror C deriveBfpStoredExponent (TensorConversion.c): frexp snap-up,
    clamp [0, min(max_stored, bias + 127)] -- the high cap keeps the scale a
    FINITE float32 power of two (2^127); only exponentBits=8 can reach it.
    The quotient is computed in float32 first (the C divides absMax / qMax in
    float32 before frexpf); frexp of that exact float32 value in double
    preserves frac/exponent bit-for-bit."""
    if abs_max == 0.0:
        return bias
    frac, e = math.frexp(float(np.float32(abs_max) / np.float32(q_max)))
    E = e - 1 if frac == 0.5 else e
    return max(0, min(min(max_stored, bias + 127), E + bias))


def bfp_quantize_grouped(values, mantissa_bits, exponent_bits, group_size):
    """HALF_AWAY only (SR is exercised in C). Mirrors
    quantizeFloatBufferToBfpCodes (TensorConversion.c): per-group float32
    absmax -> bfp_derive_stored_exponent -> round_half_away(v / scale), clamp
    to [-2^(m-1), 2^(m-1)-1]; scale = 2^(stored - bias) exactly. group_size
    == 0 is the per-tensor sentinel (one group spanning all n). Returns
    (codes int32 list, stored exponents list)."""
    x = torch.as_tensor(values, dtype=torch.float32).flatten()
    n = x.numel()
    gsz = n if group_size == 0 else group_size
    assert n % gsz == 0, f"bfp_quantize_grouped: n={n} not divisible by group_size={gsz}"
    q_max = 2 ** (mantissa_bits - 1) - 1
    q_min = -(2 ** (mantissa_bits - 1))
    bias = 2 ** (exponent_bits - 1) - 1
    max_stored = 2 ** exponent_bits - 1
    codes, exps = [], []
    for g0 in range(0, n, gsz):
        grp = x[g0:g0 + gsz]
        abs_max = grp.abs().max().item()
        stored = bfp_derive_stored_exponent(abs_max, float(q_max), bias, max_stored)
        exps.append(stored)
        scale = torch.tensor(math.ldexp(1.0, stored - bias), dtype=torch.float32)
        q = torch.clamp(round_half_away(grp / scale), float(q_min), float(q_max))
        codes.extend(int(v) for v in q.tolist())
    return codes, exps


def _bfp_group_of(idx, group_size):
    """bfpGroupOf's twin (BfpKernelSupport.h): 0 for the per-tensor sentinel."""
    return 0 if group_size == 0 else idx // group_size


def matmul_bfp_ref(a_codes, a_exp, a_qc, b_codes, b_exp, b_qc, bias_codes, bias_exp, bias_qc,
                   rows, cols, K, b_transposed, a_transposed=False, self_check=True):
    """Mirror the C fold order exactly: int partial (assert |partial| <=
    2**31-1 -- the C kernel guarantees this via bfpValidateBlockHeadroom),
    np.float32 acc, np.ldexp folds, bias seeds acc first. Each *_qc is a dict
    with keys mantissa_bits / exponent_bits / group_size; codes are storage-
    order flat, exponents are stored (biased) per-group bytes. b's storage is
    [cols, K] when b_transposed (the GEMM-weight bOrder {1,0} view: b_idx =
    c*K + k), else [K, cols] (b_idx = k*cols + c). a's storage is [K, rows]
    when a_transposed (the loss^T view Linear weightGrad uses: a_idx =
    k*rows + r), else [rows, K] (a_idx = r*K + k). Self-checks (skipped on
    the collapse rerun): (i) >= 2 groups crossed on EACH operand somewhere,
    (ii) >= 1 fold with a NONZERO partial whose float conversion is exact
    (regression anchor), (iii) result differs from an all-per-tensor run
    (group structure matters), (iv) >= 1 reduction step where a's group
    changes while b's does NOT (pins the EITHER-operand fold clause: a
    fixture whose a-boundaries all coincide with b-boundaries cannot tell a
    b-only fold condition from the correct either-operand one). Returns the
    float32 outputs as Python floats, row-major [rows*cols]."""
    a_bias = 2 ** (a_qc["exponent_bits"] - 1) - 1
    b_bias = 2 ** (b_qc["exponent_bits"] - 1) - 1
    out = []
    fold_partials = []
    max_a_groups_crossed = 0
    max_b_groups_crossed = 0
    a_only_boundaries = 0
    for r in range(rows):
        for c in range(cols):
            acc = np.float32(0.0)
            if bias_codes is not None:
                bg = _bfp_group_of(c, bias_qc["group_size"])
                bias_bias = 2 ** (bias_qc["exponent_bits"] - 1) - 1
                scale = np.float32(math.ldexp(1.0, bias_exp[bg] - bias_bias))
                acc = np.float32(np.float32(bias_codes[c]) * scale)
            partial = 0
            cur_ga, cur_gb = 0, 0
            a_groups_seen, b_groups_seen = set(), set()
            for k in range(K):
                # a_transposed: logical a[r][k] reads storage [K, rows] row-
                # major -- the loss^T view Linear weightGrad uses. Storage is
                # loss [batch, outF] and the logical matrix is [outF, batch],
                # so rows == outF, K == batch: a_idx = k*outF + r == k*rows + r.
                a_idx = (k * rows + r) if a_transposed else (r * K + k)
                b_idx = c * K + k if b_transposed else k * cols + c
                ga = _bfp_group_of(a_idx, a_qc["group_size"])
                gb = _bfp_group_of(b_idx, b_qc["group_size"])
                a_groups_seen.add(ga)
                b_groups_seen.add(gb)
                if k == 0:
                    cur_ga, cur_gb = ga, gb
                elif ga != cur_ga or gb != cur_gb:
                    if ga != cur_ga and gb == cur_gb:
                        a_only_boundaries += 1
                    shift = (a_exp[cur_ga] - a_bias) + (b_exp[cur_gb] - b_bias)
                    fold_partials.append(partial)
                    acc = np.float32(acc + np.ldexp(np.float32(partial), np.int32(shift)))
                    partial = 0
                    cur_ga, cur_gb = ga, gb
                partial += a_codes[a_idx] * b_codes[b_idx]
                assert abs(partial) <= _INT32_MAX, (
                    f"matmul_bfp_ref: partial {partial} exceeds int32 -- fixture violates "
                    "the bfpValidateBlockHeadroom bound the C kernel enforces")
            if K > 0:
                shift = (a_exp[cur_ga] - a_bias) + (b_exp[cur_gb] - b_bias)
                fold_partials.append(partial)
                acc = np.float32(acc + np.ldexp(np.float32(partial), np.int32(shift)))
            max_a_groups_crossed = max(max_a_groups_crossed, len(a_groups_seen))
            max_b_groups_crossed = max(max_b_groups_crossed, len(b_groups_seen))
            out.append(float(acc))

    if self_check:
        # (i) group tracking is exercised on BOTH operands.
        assert max_a_groups_crossed >= 2, (
            "matmul_bfp_ref: no reduction crosses >= 2 a-groups -- a's group "
            "tracking is unexercised")
        assert max_b_groups_crossed >= 2, (
            "matmul_bfp_ref: no reduction crosses >= 2 b-groups -- b's group "
            "tracking is unexercised")
        # (ii) regression anchor: >= 1 fold whose (float)partial conversion is
        # exact AND nonzero (a zero partial is vacuously exact).
        assert any(p != 0 and float(np.float32(p)) == float(p) for p in fold_partials), (
            "matmul_bfp_ref: no fold has a nonzero exactly-float-convertible "
            "partial -- fixture lost its exact-regime anchor")
        # (iv) EITHER-operand fold clause: >= 1 step where a's group changes
        # while b's does not -- a-boundaries must not all hide behind
        # b-boundaries, or a b-only fold condition is indistinguishable.
        assert a_only_boundaries >= 1, (
            "matmul_bfp_ref: every a-group boundary coincides with a b-group "
            "boundary -- the either-operand fold clause is unexercised")
        # (iii) group structure matters: collapsing both operands to per-tensor
        # (exponents[0] everywhere) must change the result.
        collapsed = matmul_bfp_ref(
            a_codes, [a_exp[0]], {**a_qc, "group_size": 0},
            b_codes, [b_exp[0]], {**b_qc, "group_size": 0},
            bias_codes, bias_exp, bias_qc, rows, cols, K, b_transposed,
            a_transposed=a_transposed, self_check=False)
        assert collapsed != out, (
            "matmul_bfp_ref: per-tensor collapse is indistinguishable from the "
            "grouped run -- fixture is vacuous against group-structure bugs")
    return out


def matmul_bfp_bias_grad_ref(codes, exps, qc, rows, cols, self_check=True):
    """BFP epic PR3: bias-grad reference -- db[f] = sum_n loss[n][f] on BFP loss
    codes (int mantissas, per-element group lookup). Fold rule: int partial per
    same-group VISITED segment (the walk strides by `cols`, so groups can change
    every step), fold acc += ldexp(float32(partial), E) on group change + tail.
    Sum headroom: |partial| <= segment_len * (2^(m-1)) asserted <= 2^31-1."""
    bias = 2 ** (qc["exponent_bits"] - 1) - 1
    gsz = qc["group_size"] if qc["group_size"] else rows * cols
    out = []
    crossings = 0
    for f in range(cols):
        acc = np.float32(0.0)
        partial = 0
        cur_g = None
        for n in range(rows):
            idx = n * cols + f
            g = idx // gsz
            if cur_g is None:
                cur_g = g
            elif g != cur_g:
                assert abs(partial) <= _INT32_MAX
                acc = np.float32(acc + np.ldexp(np.float32(partial),
                                                np.int32(exps[cur_g] - bias)))
                partial = 0
                cur_g = g
                crossings += 1
            partial += codes[idx]
        if cur_g is not None:
            assert abs(partial) <= _INT32_MAX
            acc = np.float32(acc + np.ldexp(np.float32(partial),
                                            np.int32(exps[cur_g] - bias)))
        out.append(float(acc))
    if self_check:
        assert crossings >= 1, "bias-grad fixture never crosses a loss group -- vacuous"
        collapse = matmul_bfp_bias_grad_ref(
            codes, [exps[0]] * len(exps), qc, rows, cols, self_check=False)
        assert collapse != out, "per-tensor collapse identical -- exponent binding unobservable"
    return out


def conv1d_bfp_ref(x_codes, x_exp, x_qc, w_codes, w_exp, w_qc, bias_codes, bias_exp, bias_qc,
                   batch, in_channels, out_channels, kernel_size, input_length,
                   stride=1, dilation=1, padding_type="VALID", padding=0, conv_groups=1,
                   self_check=True):
    """BFP epic PR2 Task 4: conv1dKernelBfp's kernel emulation. The fold rule
    is matmul_bfp_ref's, transplanted onto conv1d_grouped_ref's sliding-window
    walk: per (b, oc, out_pos) ONE int partial (assert |partial| <= 2**31-1 --
    the C kernel guarantees this via bfpValidateBlockHeadroom); each visited
    tap maps BOTH operands' STORAGE indices to group ids (_bfp_group_of --
    per-element division, gap-robust across the index gaps that clipped
    windows create); when EITHER id changes, the finished segment folds via
    np.float32 acc += np.ldexp((float32)partial, Ein + Ew - biasIn - biasW)
    and the partial resets; tail fold after the walk (guarded on >= 1 visited
    tap, mirroring the C kernel's empty-window branch). Bias is a value-seed
    dequantized to float32 BEFORE the reduction. `w_codes` is
    [out_channels, in_channels/conv_groups, kernel_size] row-major flat,
    `x_codes` is [batch, in_channels, input_length] row-major flat.

    Self-checks (skipped on the collapse rerun):
      (i)  >= 2 groups crossed on EACH operand within a single reduction;
      (ii) >= 1 fold with a NONZERO exactly-float-convertible partial;
      (iii) result differs from an all-per-tensor (exponents[0]) collapse;
      (iv) >= 1 output element whose tap window is CLIPPED (0 < valid_count
           < kernel_size -- pins the gap-robust per-element group lookup);
      plus the disjoint-boundary pins (both directions):
      >= 1 step where ONLY the input's group changes and >= 1 step where ONLY
      the weight's group changes -- a fixture whose boundaries always
      coincide cannot tell a one-operand fold condition from the correct
      either-operand one.
    Returns the float32 outputs as Python floats, row-major
    [batch*out_channels*out_len]."""
    assert in_channels % conv_groups == 0 and out_channels % conv_groups == 0, (
        "conv1d_bfp_ref: conv_groups must divide in_channels and out_channels")
    in_ch_per_group = in_channels // conv_groups
    out_ch_per_group = out_channels // conv_groups
    geom = window_geometry_1d(input_length, kernel_size, stride, dilation, padding_type, padding)
    out_len = geom["out_len"]
    x_bias = 2 ** (x_qc["exponent_bits"] - 1) - 1
    w_bias = 2 ** (w_qc["exponent_bits"] - 1) - 1

    out = []
    fold_partials = []
    max_x_groups_crossed = 0
    max_w_groups_crossed = 0
    x_only_boundaries = 0
    w_only_boundaries = 0
    clipped_windows = 0
    for b in range(batch):
        for oc in range(out_channels):
            conv_g = oc // out_ch_per_group
            in_lo = conv_g * in_ch_per_group
            w_base = oc * in_ch_per_group * kernel_size
            for out_pos in range(out_len):
                first_valid_idx, first_valid_k, valid_count = window_slice_1d_full(geom, out_pos)
                if 0 < valid_count < kernel_size:
                    clipped_windows += 1
                acc = np.float32(0.0)
                if bias_codes is not None:
                    bg = _bfp_group_of(oc, bias_qc["group_size"])
                    bias_bias = 2 ** (bias_qc["exponent_bits"] - 1) - 1
                    scale = np.float32(math.ldexp(1.0, bias_exp[bg] - bias_bias))
                    acc = np.float32(np.float32(bias_codes[oc]) * scale)
                partial = 0
                cur_gx, cur_gw = None, None
                x_groups_seen, w_groups_seen = set(), set()
                for ic_offset in range(in_ch_per_group):
                    ic = in_lo + ic_offset
                    for i in range(valid_count):
                        kernel_idx = first_valid_k + i
                        w_idx = w_base + ic_offset * kernel_size + kernel_idx
                        input_idx = first_valid_idx + i * dilation
                        x_idx = (b * in_channels + ic) * input_length + input_idx
                        gx = _bfp_group_of(x_idx, x_qc["group_size"])
                        gw = _bfp_group_of(w_idx, w_qc["group_size"])
                        x_groups_seen.add(gx)
                        w_groups_seen.add(gw)
                        if cur_gw is None:
                            cur_gx, cur_gw = gx, gw
                        elif gx != cur_gx or gw != cur_gw:
                            if gx != cur_gx and gw == cur_gw:
                                x_only_boundaries += 1
                            if gw != cur_gw and gx == cur_gx:
                                w_only_boundaries += 1
                            shift = (x_exp[cur_gx] - x_bias) + (w_exp[cur_gw] - w_bias)
                            fold_partials.append(partial)
                            acc = np.float32(acc + np.ldexp(np.float32(partial), np.int32(shift)))
                            partial = 0
                            cur_gx, cur_gw = gx, gw
                        partial += x_codes[x_idx] * w_codes[w_idx]
                        assert abs(partial) <= _INT32_MAX, (
                            f"conv1d_bfp_ref: partial {partial} exceeds int32 -- fixture "
                            "violates the bfpValidateBlockHeadroom bound the C kernel enforces")
                if cur_gw is not None:
                    shift = (x_exp[cur_gx] - x_bias) + (w_exp[cur_gw] - w_bias)
                    fold_partials.append(partial)
                    acc = np.float32(acc + np.ldexp(np.float32(partial), np.int32(shift)))
                max_x_groups_crossed = max(max_x_groups_crossed, len(x_groups_seen))
                max_w_groups_crossed = max(max_w_groups_crossed, len(w_groups_seen))
                out.append(float(acc))

    if self_check:
        # (i) group tracking is exercised on BOTH operands.
        assert max_x_groups_crossed >= 2, (
            "conv1d_bfp_ref: no reduction crosses >= 2 input groups -- the "
            "input's group tracking is unexercised")
        assert max_w_groups_crossed >= 2, (
            "conv1d_bfp_ref: no reduction crosses >= 2 weight groups -- the "
            "weight's group tracking is unexercised")
        # (ii) regression anchor: >= 1 fold whose (float)partial conversion is
        # exact AND nonzero (a zero partial is vacuously exact).
        assert any(p != 0 and float(np.float32(p)) == float(p) for p in fold_partials), (
            "conv1d_bfp_ref: no fold has a nonzero exactly-float-convertible "
            "partial -- fixture lost its exact-regime anchor")
        # (iv) clipped-window pin: the gap-robust per-element lookup is only
        # under test if some window actually skips taps.
        assert clipped_windows >= 1, (
            "conv1d_bfp_ref: no output element has a clipped tap window -- "
            "the gap-robust group lookup is unexercised")
        # Disjoint-boundary pins (both directions).
        assert x_only_boundaries >= 1, (
            "conv1d_bfp_ref: every input-group boundary coincides with a "
            "weight-group boundary -- the either-operand fold clause is "
            "unexercised on the input side")
        assert w_only_boundaries >= 1, (
            "conv1d_bfp_ref: every weight-group boundary coincides with an "
            "input-group boundary -- the either-operand fold clause is "
            "unexercised on the weight side")
        # (iii) group structure matters: collapsing both operands to
        # per-tensor (exponents[0] everywhere) must change the result.
        collapsed = conv1d_bfp_ref(
            x_codes, [x_exp[0]], {**x_qc, "group_size": 0},
            w_codes, [w_exp[0]], {**w_qc, "group_size": 0},
            bias_codes, bias_exp, bias_qc,
            batch, in_channels, out_channels, kernel_size, input_length,
            stride, dilation, padding_type, padding, conv_groups,
            self_check=False)
        assert collapsed != out, (
            "conv1d_bfp_ref: per-tensor collapse is indistinguishable from the "
            "grouped run -- fixture is vacuous against group-structure bugs")
    return out


# ---- Integer-only BFP forward: conv1dKernelBfpRaw's kernel emulation
# (docs/conventions/arithmetic-bfp.md section 13, "The integer fold"). The
# SAME walk as conv1d_bfp_ref; only the arithmetic of the fold changes: one
# int32 accumulator per output in units of 2^E_acc, E_acc per TARGET group of
# the raw (the output wire's blocking), partials aligned by a two-sided shift
# (left = exact, right = HALF_AWAY), bias as one more aligned segment,
# same-exponent runs split at bfpSegmentLimit. ----

_INT32_MIN = -(2 ** 31)


def bfp_segment_limit(ma, mb):
    """bfpSegmentLimit(ma, mb) = INT32_MAX >> (ma+mb-2); 1 when the shift
    reaches 31 (two 2^30 products already overflow int32)."""
    shift = ma + mb - 2
    return 1 if shift >= 31 else (_INT32_MAX >> shift)


def bfp_fold_guard_bits(n_terms, ma, mb, m_bias):
    """The fold guard from its definition (arithmetic-bfp section 13 item 3),
    not from the C search: the smallest integer g in [-30, 31] with
    (N * 2^(ma+mb-2) + 2^(m_bias-1)) * 2^(-g) + (N + 1) <= INT32_MAX, each
    candidate evaluated exactly in rationals. m_bias == 0: no bias segment."""
    total = n_terms * 2 ** (ma + mb - 2) + (2 ** (m_bias - 1) if m_bias else 0)
    for g in range(-30, 32):
        if Fraction(total) * Fraction(2) ** (-g) + (n_terms + 1) <= _INT32_MAX:
            return g
    raise AssertionError("bfp_fold_guard_bits: reduction too long for an int32 fold")


def bfp_shr_half_away(v, k):
    """v * 2^-k rounded half away from zero, k >= 0, as integer division of
    the magnitude plus a remainder test (dropped fraction >= 1/2 iff
    2 * rem >= 2^k) -- the definition, not the C bit form. Any k: a value
    below one half rounds to zero, the exact half rounds away."""
    assert k >= 0
    if k == 0:
        return v
    q, rem = divmod(abs(v), 2 ** k)
    if 2 * rem >= 2 ** k:
        q += 1
    return -q if v < 0 else q


def bfp_align_partial(v, k):
    """Mirror bfpAlignPartial: k < 0 is an exact left shift (the headroom
    proof guarantees it fits int32), k >= 0 is bfp_shr_half_away."""
    if k < 0:
        r = v << (-k)
        assert _INT32_MIN <= r <= _INT32_MAX, "bfp_align_partial: left shift left int32"
        return r
    return bfp_shr_half_away(v, k)


def _bfp_row_group_max(codes, exps, bias, group_size, start, count):
    """Max unbiased exponent over the NONZERO codes of a flat row
    [start, start+count) (group_size 0 = the per-tensor sentinel, group 0
    only); None when the row holds no nonzero code (zero groups never set
    E_acc, section 13)."""
    es = [exps[0 if group_size == 0 else i // group_size] - bias
          for i in range(start, start + count) if codes[i] != 0]
    return max(es) if es else None


def conv1d_bfp_raw_ref(x_codes, x_exp, x_qc, w_codes, w_exp, w_qc, bias_codes, bias_exp,
                       bias_qc, batch, in_channels, out_channels, kernel_size, input_length,
                       stride=1, dilation=1, padding_type="VALID", padding=0, conv_groups=1,
                       raw_group_size=0):
    """conv1dKernelBfpRaw's emulation. Returns a dict with the int32
    mantissas (`mant`, row-major [batch*out_channels*out_len]), the UNBIASED
    raw exponent per target group (`exps`, numGroups = n / raw_group_size, or
    1 for the per-tensor sentinel 0), the exact float64 values (`exact`), the
    fold guard `g`, and per output the absolute fold-error bound
    1/2 * (S + 1) * 2^E_acc (`bound`, S = segments folded incl. the bias).

    Rule (section 13): E_top(row (b, oc)) = max over the conv group's input
    rows of their group-max exponent + the weight row's group-max exponent,
    max'ed with the bias exponent of oc -- every maximum over the NONZERO
    codes (a zero bias code sets nothing); E_acc(target group) = max E_top
    over the output rows the group covers (none set: 0) + g, with g from bfp_fold_guard_bits
    (N = in_channels/conv_groups * kernel_size). Per output: acc = align(bias
    code, E_acc - E_bias); the walk of conv1d_bfp_ref with one int partial
    per same-exponent segment, folded on EITHER operand's group change AND
    when the segment holds bfp_segment_limit products: acc += align(partial,
    E_acc - (E_x + E_w)); tail fold. Rounding is HALF_AWAY at every right
    shift, never SR (SR belongs to the re-block)."""
    assert in_channels % conv_groups == 0 and out_channels % conv_groups == 0
    in_ch_per_group = in_channels // conv_groups
    out_ch_per_group = out_channels // conv_groups
    geom = window_geometry_1d(input_length, kernel_size, stride, dilation, padding_type, padding)
    out_len = geom["out_len"]
    x_bias = 2 ** (x_qc["exponent_bits"] - 1) - 1
    w_bias = 2 ** (w_qc["exponent_bits"] - 1) - 1
    n_terms = in_ch_per_group * kernel_size
    limit = bfp_segment_limit(x_qc["mantissa_bits"], w_qc["mantissa_bits"])
    g = bfp_fold_guard_bits(n_terms, x_qc["mantissa_bits"], w_qc["mantissa_bits"],
                            bias_qc["mantissa_bits"] if bias_codes is not None else 0)

    # Pre-pass: row-wise exponent maxima (O(groups)).
    in_row_max = [[_bfp_row_group_max(x_codes, x_exp, x_bias, x_qc["group_size"],
                                      (b * in_channels + ic) * input_length, input_length)
                   for ic in range(in_channels)] for b in range(batch)]
    w_row_max = [_bfp_row_group_max(w_codes, w_exp, w_bias, w_qc["group_size"], oc * n_terms,
                                    n_terms)
                 for oc in range(out_channels)]
    bias_e = None
    if bias_codes is not None:
        bb = 2 ** (bias_qc["exponent_bits"] - 1) - 1
        bias_e = [bias_exp[_bfp_group_of(oc, bias_qc["group_size"])] - bb
                  for oc in range(out_channels)]

    def row_top(row):
        b, oc = divmod(row, out_channels)
        cg = oc // out_ch_per_group
        ins = [in_row_max[b][cg * in_ch_per_group + i] for i in range(in_ch_per_group)]
        ins = [e for e in ins if e is not None]
        e = None if not ins or w_row_max[oc] is None else max(ins) + w_row_max[oc]
        if bias_e is not None and bias_codes[oc] != 0 and (e is None or bias_e[oc] > e):
            e = bias_e[oc]
        return e

    n_out = batch * out_channels * out_len
    gsz = n_out if raw_group_size == 0 else raw_group_size
    if n_out == 0:
        return dict(mant=[], exps=[0], exact=[], g=g, bound=[])
    assert n_out % gsz == 0, "conv1d_bfp_raw_ref: raw_group_size must divide the output"
    num_groups = n_out // gsz
    exps = []
    for t in range(num_groups):
        rows = range((t * gsz) // out_len, ((t + 1) * gsz - 1) // out_len + 1)
        tops = [e for e in (row_top(r) for r in rows) if e is not None]
        exps.append((max(tops) if tops else 0) + g)

    mant, exact, bound = [], [], []
    for b in range(batch):
        for oc in range(out_channels):
            conv_g = oc // out_ch_per_group
            in_lo = conv_g * in_ch_per_group
            w_base = oc * in_ch_per_group * kernel_size
            for out_pos in range(out_len):
                out_idx = (b * out_channels + oc) * out_len + out_pos
                e_acc = exps[out_idx // gsz]
                first_valid_idx, first_valid_k, valid_count = window_slice_1d_full(geom, out_pos)
                acc = 0
                ex = 0.0
                segments = 0
                if bias_codes is not None:
                    acc = bfp_align_partial(bias_codes[oc], e_acc - bias_e[oc])
                    ex = bias_codes[oc] * (2.0 ** bias_e[oc])
                    segments = 1
                partial = 0
                seg_count = 0
                cur_gx, cur_gw = None, None
                for ic_offset in range(in_ch_per_group):
                    ic = in_lo + ic_offset
                    for i in range(valid_count):
                        kernel_idx = first_valid_k + i
                        w_idx = w_base + ic_offset * kernel_size + kernel_idx
                        input_idx = first_valid_idx + i * dilation
                        x_idx = (b * in_channels + ic) * input_length + input_idx
                        gx = _bfp_group_of(x_idx, x_qc["group_size"])
                        gw = _bfp_group_of(w_idx, w_qc["group_size"])
                        if cur_gw is None:
                            cur_gx, cur_gw = gx, gw
                        elif gx != cur_gx or gw != cur_gw or seg_count == limit:
                            e_seg = (x_exp[cur_gx] - x_bias) + (w_exp[cur_gw] - w_bias)
                            acc += bfp_align_partial(partial, e_acc - e_seg)
                            segments += 1
                            partial = 0
                            seg_count = 0
                            cur_gx, cur_gw = gx, gw
                        prod = x_codes[x_idx] * w_codes[w_idx]
                        partial += prod
                        seg_count += 1
                        assert abs(partial) <= _INT32_MAX, "conv1d_bfp_raw_ref: partial left int32"
                        ex += prod * (2.0 ** ((x_exp[gx] - x_bias) + (w_exp[gw] - w_bias)))
                if cur_gw is not None:
                    e_seg = (x_exp[cur_gx] - x_bias) + (w_exp[cur_gw] - w_bias)
                    acc += bfp_align_partial(partial, e_acc - e_seg)
                    segments += 1
                assert _INT32_MIN <= acc <= _INT32_MAX, "conv1d_bfp_raw_ref: acc left int32"
                mant.append(acc)
                exact.append(ex)
                bound.append(0.5 * (segments + 1) * (2.0 ** e_acc))
    for v, e_acc, ex, bd in zip(mant, (exps[i // gsz] for i in range(n_out)), exact, bound):
        assert abs(v * (2.0 ** e_acc) - ex) <= bd, "conv1d_bfp_raw_ref: fold error above its bound"
    return dict(mant=mant, exps=exps, exact=exact, g=g, bound=bound)


def bfp_raw_dequant_f32(mant, exps, raw_group_size):
    """Mirror convertBfpRawTensorToFloat32Tensor: ldexpf((float)mant, E) per
    element -- (float)mant rounds to nearest-even above 2^24, the power-of-two
    scaling is exact. Returns Python floats of the float32 results."""
    n = len(mant)
    gsz = n if raw_group_size == 0 else raw_group_size
    return [float(np.ldexp(np.float32(v), np.int32(exps[i // gsz]))) for i, v in enumerate(mant)]


def linear_bfp_raw_ref(x_codes, x_exp, x_qc, w_codes, w_exp, w_qc, bias_codes, bias_exp,
                       bias_qc, batch, out_features, in_features, raw_group_size=0):
    """matmulBfpRawTensors' emulation for the Linear forward y = x W^T + b
    (x row-major [batch, in_features], W STORED [out_features, in_features]).
    Same return dict as conv1d_bfp_raw_ref.

    Rule (section 13, Linear): E_top(b, o) = group-max exponent of input row b
    + group-max exponent of weight row o, max'ed with the bias exponent of o;
    E_acc(target group) = max E_top over the outputs it covers + g (N =
    in_features). Per output (row-major): acc = align(bias, E_acc - E_bias);
    one int partial per same-exponent segment along i, folded on EITHER
    operand's group change AND at bfp_segment_limit products; tail fold.
    HALF_AWAY at every right shift, never SR."""
    x_bias = 2 ** (x_qc["exponent_bits"] - 1) - 1
    w_bias = 2 ** (w_qc["exponent_bits"] - 1) - 1
    limit = bfp_segment_limit(x_qc["mantissa_bits"], w_qc["mantissa_bits"])
    g = bfp_fold_guard_bits(in_features, x_qc["mantissa_bits"], w_qc["mantissa_bits"],
                            bias_qc["mantissa_bits"] if bias_codes is not None else 0)
    x_row_max = [_bfp_row_group_max(x_codes, x_exp, x_bias, x_qc["group_size"],
                                    b * in_features, in_features) for b in range(batch)]
    w_row_max = [_bfp_row_group_max(w_codes, w_exp, w_bias, w_qc["group_size"],
                                    o * in_features, in_features) for o in range(out_features)]
    bias_e = None
    if bias_codes is not None:
        bb = 2 ** (bias_qc["exponent_bits"] - 1) - 1
        bias_e = [bias_exp[_bfp_group_of(o, bias_qc["group_size"])] - bb
                  for o in range(out_features)]

    def top(b, o):
        # zero rows / a zero bias code set nothing (section 13); None = nothing
        e = None if x_row_max[b] is None or w_row_max[o] is None else x_row_max[b] + w_row_max[o]
        if bias_e is not None and bias_codes[o] != 0 and (e is None or bias_e[o] > e):
            e = bias_e[o]
        return e

    n_out = batch * out_features
    gsz = n_out if raw_group_size == 0 else raw_group_size
    if n_out == 0:
        return dict(mant=[], exps=[0], exact=[], g=g, bound=[])
    assert n_out % gsz == 0, "linear_bfp_raw_ref: raw_group_size must divide the output"
    exps = []
    for t in range(n_out // gsz):
        tops = [e for e in (top(*divmod(o, out_features)) for o in range(t * gsz, (t + 1) * gsz))
                if e is not None]
        exps.append((max(tops) if tops else 0) + g)

    mant, exact, bound = [], [], []
    for b in range(batch):
        for o in range(out_features):
            e_acc = exps[(b * out_features + o) // gsz]
            acc, ex, segments = 0, 0.0, 0
            if bias_codes is not None:
                acc = bfp_align_partial(bias_codes[o], e_acc - bias_e[o])
                ex = bias_codes[o] * (2.0 ** bias_e[o])
                segments = 1
            partial, seg_count, cur = 0, 0, None
            for i in range(in_features):
                x_idx, w_idx = b * in_features + i, o * in_features + i
                key = (_bfp_group_of(x_idx, x_qc["group_size"]),
                       _bfp_group_of(w_idx, w_qc["group_size"]))
                if cur is not None and (key != cur or seg_count == limit):
                    e_seg = (x_exp[cur[0]] - x_bias) + (w_exp[cur[1]] - w_bias)
                    acc += bfp_align_partial(partial, e_acc - e_seg)
                    segments += 1
                    partial, seg_count = 0, 0
                cur = key
                prod = x_codes[x_idx] * w_codes[w_idx]
                partial += prod
                seg_count += 1
                assert abs(partial) <= _INT32_MAX, "linear_bfp_raw_ref: partial left int32"
                ex += prod * (2.0 ** ((x_exp[key[0]] - x_bias) + (w_exp[key[1]] - w_bias)))
            if cur is not None:
                e_seg = (x_exp[cur[0]] - x_bias) + (w_exp[cur[1]] - w_bias)
                acc += bfp_align_partial(partial, e_acc - e_seg)
                segments += 1
            assert _INT32_MIN <= acc <= _INT32_MAX, "linear_bfp_raw_ref: acc left int32"
            mant.append(acc)
            exact.append(ex)
            bound.append(0.5 * (segments + 1) * (2.0 ** e_acc))
    for v, e_acc, ex, bd in zip(mant, (exps[i // gsz] for i in range(n_out)), exact, bound):
        assert abs(v * (2.0 ** e_acc) - ex) <= bd, "linear_bfp_raw_ref: fold error above its bound"
    return dict(mant=mant, exps=exps, exact=exact, g=g, bound=bound)


# ---- BFP epic PR2 Task 5: gather-formulated ConvT1d BFP reference (D9),
# convTranspose1dKernelBfpGather's kernel emulation. Output-centric: every
# output element is ONE dot product over its contributors (convT1d_taps_at),
# restoring the int32 block-partial contract the scatter formulation cannot
# offer (a scatter's consecutive products land in DIFFERENT output elements).
# The SYM scatter core stays untouched -- this ref pins the NEW gather walk. ----


def convT1d_taps_at(out_pos, input_length, kernel_size, stride, dilation, pad_left):
    """Mirror convTranspose1dTapsAt (SlidingWindow1d.c): the contributors of
    ConvT1d output position out_pos -- kernel taps k with
    (out_pos + pad_left - k*dilation) % stride == 0 and
    in_pos = (out_pos + pad_left - k*dilation) // stride in [0, input_length),
    emitted in ascending k order. Returns a list of (in_pos, k) pairs."""
    taps = []
    p = out_pos + pad_left
    for k in range(kernel_size):
        kd = k * dilation
        if kd > p:
            break  # k*dilation grows monotonically; later taps reach even further left
        rem = p - kd
        if rem % stride != 0:
            continue
        in_pos = rem // stride
        if in_pos >= input_length:
            continue
        taps.append((in_pos, k))
    return taps


def convT1d_bfp_gather_ref(x_codes, x_exp, x_qc, w_codes, w_exp, w_qc,
                           bias_codes, bias_exp, bias_qc,
                           batch, in_channels, out_channels, kernel_size, input_length,
                           stride=1, dilation=1, output_padding=0, conv_groups=1,
                           self_check=True):
    """Mirror the C gather kernel's fold order exactly: per (b, conv-group, oc,
    out_pos) ONE int partial (assert |partial| <= 2**31-1 -- the C kernel
    guarantees this via bfpValidateBlockHeadroom over inChPerGroup*kernelSize);
    the reduction walks taps OUTER, ic_offset INNER (the brief's normative
    order -- NOT conv1d_bfp_ref's ic-outer order); each visited step maps BOTH
    operands' storage indices to group ids (_bfp_group_of, per-element -- tap
    hops make both index sequences non-contiguous); when EITHER id changes the
    finished segment folds via np.float32 acc += np.ldexp((float32)partial,
    Ein + Ew - biasIn - biasW) and resets; tail fold after the walk (guarded
    on >= 1 visited step -- outputPadding tail positions have ZERO taps and
    stay at the bias seed). Bias is a value-seed dequantized to float32 BEFORE
    the reduction. VALID-only geometry (pad_left = 0; the C kernel's
    SAME/EXPLICIT adjoint branch is exercised in C directly via the geometry
    parity test): out_len = (input_length-1)*stride + dilation*(kernel_size-1)
    + output_padding + 1.

    `w_codes` is ConvT1d's [in_channels, out_channels/conv_groups, kernel_size]
    row-major flat storage: the weight index for (ic, oc_offset, k) is
    (ic*out_ch_per_group + oc_offset)*kernel_size + k -- the SAME flat index
    every ConvTranspose1dKernel.c core reads. `x_codes` is
    [batch, in_channels, input_length] row-major flat.

    Self-checks (skipped on the collapse rerun):
      (i)   >= 2 groups crossed on EACH operand within a single reduction;
      (ii)  >= 1 fold with a NONZERO exactly-float-convertible partial;
      (iii) result differs from an all-per-tensor (exponents[0]) collapse;
      plus the disjoint-boundary pins (both directions): >= 1 step where ONLY
      the input's group changes and >= 1 step where ONLY the weight's group
      changes; >= 1 (b, oc, out_pos) with ZERO taps (the outputPadding tail --
      pins the bias-seed-only path); and the SCATTER CROSS-CHECK: a float32
      scatter reference (convTranspose1dKernelFloat32's loop structure) on the
      DEQUANTIZED values must equal the gather output bit-for-bit -- valid
      because the fixture lives in the exact float regime, where add order
      cannot matter.
    Returns the float32 outputs as Python floats, row-major
    [batch*out_channels*out_len]."""
    assert in_channels % conv_groups == 0 and out_channels % conv_groups == 0, (
        "convT1d_bfp_gather_ref: conv_groups must divide in_channels and out_channels")
    in_ch_per_group = in_channels // conv_groups
    out_ch_per_group = out_channels // conv_groups
    out_len = (input_length - 1) * stride + dilation * (kernel_size - 1) + output_padding + 1
    x_bias = 2 ** (x_qc["exponent_bits"] - 1) - 1
    w_bias = 2 ** (w_qc["exponent_bits"] - 1) - 1

    out = []
    fold_partials = []
    max_x_groups_crossed = 0
    max_w_groups_crossed = 0
    x_only_boundaries = 0
    w_only_boundaries = 0
    tap_free_positions = 0
    for b in range(batch):
        for oc in range(out_channels):
            conv_g = oc // out_ch_per_group
            in_lo = conv_g * in_ch_per_group
            oc_offset = oc % out_ch_per_group
            for out_pos in range(out_len):
                taps = convT1d_taps_at(out_pos, input_length, kernel_size, stride, dilation, 0)
                if not taps:
                    tap_free_positions += 1
                acc = np.float32(0.0)
                if bias_codes is not None:
                    bg = _bfp_group_of(oc, bias_qc["group_size"])
                    bias_bias = 2 ** (bias_qc["exponent_bits"] - 1) - 1
                    scale = np.float32(math.ldexp(1.0, bias_exp[bg] - bias_bias))
                    acc = np.float32(np.float32(bias_codes[oc]) * scale)
                partial = 0
                cur_gx, cur_gw = None, None
                x_groups_seen, w_groups_seen = set(), set()
                for in_pos, k in taps:
                    for ic_offset in range(in_ch_per_group):
                        ic = in_lo + ic_offset
                        x_idx = (b * in_channels + ic) * input_length + in_pos
                        w_idx = (ic * out_ch_per_group + oc_offset) * kernel_size + k
                        gx = _bfp_group_of(x_idx, x_qc["group_size"])
                        gw = _bfp_group_of(w_idx, w_qc["group_size"])
                        x_groups_seen.add(gx)
                        w_groups_seen.add(gw)
                        if cur_gw is None:
                            cur_gx, cur_gw = gx, gw
                        elif gx != cur_gx or gw != cur_gw:
                            if gx != cur_gx and gw == cur_gw:
                                x_only_boundaries += 1
                            if gw != cur_gw and gx == cur_gx:
                                w_only_boundaries += 1
                            shift = (x_exp[cur_gx] - x_bias) + (w_exp[cur_gw] - w_bias)
                            fold_partials.append(partial)
                            acc = np.float32(acc + np.ldexp(np.float32(partial), np.int32(shift)))
                            partial = 0
                            cur_gx, cur_gw = gx, gw
                        partial += x_codes[x_idx] * w_codes[w_idx]
                        assert abs(partial) <= _INT32_MAX, (
                            f"convT1d_bfp_gather_ref: partial {partial} exceeds int32 -- fixture "
                            "violates the bfpValidateBlockHeadroom bound the C kernel enforces")
                if cur_gw is not None:
                    shift = (x_exp[cur_gx] - x_bias) + (w_exp[cur_gw] - w_bias)
                    fold_partials.append(partial)
                    acc = np.float32(acc + np.ldexp(np.float32(partial), np.int32(shift)))
                max_x_groups_crossed = max(max_x_groups_crossed, len(x_groups_seen))
                max_w_groups_crossed = max(max_w_groups_crossed, len(w_groups_seen))
                out.append(float(acc))

    if self_check:
        # (i) group tracking is exercised on BOTH operands.
        assert max_x_groups_crossed >= 2, (
            "convT1d_bfp_gather_ref: no reduction crosses >= 2 input groups -- "
            "the input's group tracking is unexercised")
        assert max_w_groups_crossed >= 2, (
            "convT1d_bfp_gather_ref: no reduction crosses >= 2 weight groups -- "
            "the weight's group tracking is unexercised")
        # (ii) regression anchor: >= 1 fold whose (float)partial conversion is
        # exact AND nonzero (a zero partial is vacuously exact).
        assert any(p != 0 and float(np.float32(p)) == float(p) for p in fold_partials), (
            "convT1d_bfp_gather_ref: no fold has a nonzero exactly-float-"
            "convertible partial -- fixture lost its exact-regime anchor")
        # Disjoint-boundary pins (both directions).
        assert x_only_boundaries >= 1, (
            "convT1d_bfp_gather_ref: every input-group boundary coincides with "
            "a weight-group boundary -- the either-operand fold clause is "
            "unexercised on the input side")
        assert w_only_boundaries >= 1, (
            "convT1d_bfp_gather_ref: every weight-group boundary coincides "
            "with an input-group boundary -- the either-operand fold clause is "
            "unexercised on the weight side")
        # outputPadding tail pin: >= 1 output position with ZERO taps, whose
        # value is the bias seed alone (the gather's empty-tap branch).
        assert tap_free_positions >= 1, (
            "convT1d_bfp_gather_ref: no output position is tap-free -- the "
            "outputPadding/bias-seed-only branch is unexercised")
        # Scatter cross-check (BFP D9): a float32 scatter on the DEQUANTIZED values
        # must reproduce the gather bit-for-bit in the exact regime -- pins the
        # gather's tap set AND index mapping against the shipped scatter form.
        def _deq(codes, exps, qc, n):
            bias_ = 2 ** (qc["exponent_bits"] - 1) - 1
            return [np.float32(np.float32(codes[i]) *
                               np.float32(math.ldexp(1.0, exps[_bfp_group_of(
                                   i, qc["group_size"])] - bias_)))
                    for i in range(n)]
        deq_x = _deq(x_codes, x_exp, x_qc, batch * in_channels * input_length)
        deq_w = _deq(w_codes, w_exp, w_qc,
                     in_channels * out_ch_per_group * kernel_size)
        scatter = [np.float32(0.0)] * (batch * out_channels * out_len)
        for b in range(batch):
            for conv_g in range(conv_groups):
                for ic_offset in range(in_ch_per_group):
                    ic = conv_g * in_ch_per_group + ic_offset
                    for in_pos in range(input_length):
                        xv = deq_x[(b * in_channels + ic) * input_length + in_pos]
                        for oc_offset in range(out_ch_per_group):
                            oc = conv_g * out_ch_per_group + oc_offset
                            for k in range(kernel_size):
                                out_idx = in_pos * stride + k * dilation
                                if out_idx >= out_len:
                                    continue
                                wv = deq_w[(ic * out_ch_per_group + oc_offset) *
                                           kernel_size + k]
                                flat = (b * out_channels + oc) * out_len + out_idx
                                scatter[flat] = np.float32(scatter[flat] +
                                                           np.float32(xv * wv))
        if bias_codes is not None:
            deq_b = _deq(bias_codes, bias_exp, bias_qc, out_channels)
            for b in range(batch):
                for oc in range(out_channels):
                    for l in range(out_len):
                        flat = (b * out_channels + oc) * out_len + l
                        scatter[flat] = np.float32(scatter[flat] + deq_b[oc])
        assert [float(v) for v in scatter] == out, (
            "convT1d_bfp_gather_ref: gather output diverges from the float "
            "scatter reference on dequantized values -- either the tap "
            "enumeration mirror or the fixture's exact-regime claim is broken")
        # (iii) group structure matters: collapsing both operands to
        # per-tensor (exponents[0] everywhere) must change the result.
        collapsed = convT1d_bfp_gather_ref(
            x_codes, [x_exp[0]], {**x_qc, "group_size": 0},
            w_codes, [w_exp[0]], {**w_qc, "group_size": 0},
            bias_codes, bias_exp, bias_qc,
            batch, in_channels, out_channels, kernel_size, input_length,
            stride, dilation, output_padding, conv_groups,
            self_check=False)
        assert collapsed != out, (
            "convT1d_bfp_gather_ref: per-tensor collapse is indistinguishable "
            "from the grouped run -- fixture is vacuous against group-structure "
            "bugs")
    return out


# ---- BFP epic PR3 Task 3: Conv1d backward references. weightGrad is a NEW
# output-centric core (one gw element per reduction, contributors walked
# b outer / outPos inner -- the NORMATIVE order the C kernel mirrors);
# biasGrad is the single-operand segment fold shared by Conv1d and ConvT1d;
# dx delegates to the BFP D9 gather ref with the adjoint role swap. ----


def conv1d_bfp_weight_grad_ref(x_codes, x_exp, x_qc, gy_codes, gy_exp, gy_qc,
                               batch, in_channels, out_channels, kernel_size, input_length,
                               stride=1, dilation=1, padding_type="VALID", padding=0,
                               conv_groups=1, group_offset_shift=0, self_check=True):
    """Conv1d weight grad on BFP operands, output-centric: per gw element
    (oc, ic_offset, k) ONE int partial over its contributors -- the
    (b, out_pos) pairs whose window visits tap k -- walked b OUTER, out_pos
    INNER (the normative order the C kernel mirrors). Per contributor
    window_slice_1d_full(geom, out_pos) -> (first_in, first_k, valid);
    contribute iff first_k <= k < first_k + valid with in_idx_local =
    first_in + (k - first_k) * dilation; storage indices
    x_idx = (b*in_channels + ic)*input_length + in_idx_local and
    gy_idx = (b*out_channels + oc)*output_length + out_pos map to group ids
    per step (_bfp_group_of, per-element); when EITHER id changes the
    finished segment folds via np.float32 acc += np.ldexp((float32)partial,
    Ex + Egy - biasX - biasGy) and resets; tail fold guarded on >= 1 visited
    contributor (a (oc, k) whose windows never reach tap k -- extreme
    padding -- emits 0.0).

    CONV GROUPS (#420 C1): the outer nest mirrors the C kernel
    operation-for-operation -- `for g` derives `in_lo = g*in_ch_per_group`
    and `out_lo = g*out_ch_per_group`, `oc = out_lo + oc_offset`,
    `ic = in_lo + ic_offset`, and the result cell is the WEIGHT storage
    index `(oc*in_ch_per_group + ic_offset)*kernel_size + k` (weight shape
    [Cout, Cin/groups, K]). Each cell is assigned exactly once (asserted) --
    the C twin has no memset for the same reason. `group_offset_shift` is a
    SELF-CHECK knob, not a modelling parameter: a nonzero value rotates the
    input-channel base by that many groups (`in_lo` only), reproducing the
    "group arithmetic is inert / off by one group" mutant so the generator
    can prove the fixture observes it. Leave it 0 for gold emission.

    Self-checks (skipped on the collapse/shift reruns, mirroring
    conv1d_bfp_ref's):
      (i)   >= 2 groups crossed on EACH operand within a single reduction;
      (ii)  >= 1 fold with a NONZERO exactly-float-convertible partial;
      (iii) result differs from an all-per-tensor (exponents[0]) collapse;
      plus the disjoint-boundary pins (both directions): >= 1 step where
      ONLY x's group changes and >= 1 step where ONLY gy's group changes.
    Grouped/padded fixtures (#420 C1) additionally pin, whenever the
    geometry offers them, that the group arithmetic and both padding
    branches are load-bearing:
      (iv)  conv_groups > 1: shifting `in_lo` by one group changes >= 1 cell
            (a kernel whose `in_lo`/`out_lo` derivation is inert would be
            indistinguishable);
      (v)   padded geometries: >= 1 (out_pos, k) pair takes the
            tap-membership skip on a tap that DOES contribute elsewhere
            (the partially-clipped window the `continue` exists for);
      (vi)  padded geometries: >= 1 cell has NO contributor at all and
            therefore lands on exactly 0.0 through the unvisited-contributor
            branch (the guarded tail fold).
    (v)/(vi) are asserted only when `padding` is nonzero -- a VALID fixture
    cannot clip a window at all, which is why the pre-#420 fixtures leave
    both branches dead.

    Returns the float32 grads as Python floats, row-major
    [out_channels*(in_channels//conv_groups)*kernel_size]."""
    assert in_channels % conv_groups == 0 and out_channels % conv_groups == 0, (
        "conv1d_bfp_weight_grad_ref: conv_groups must divide both channel counts")
    in_ch_per_group = in_channels // conv_groups
    out_ch_per_group = out_channels // conv_groups
    geom = window_geometry_1d(input_length, kernel_size, stride, dilation, padding_type, padding)
    output_length = geom["out_len"]
    x_bias = 2 ** (x_qc["exponent_bits"] - 1) - 1
    gy_bias = 2 ** (gy_qc["exponent_bits"] - 1) - 1

    out = [None] * (out_channels * in_ch_per_group * kernel_size)
    fold_partials = []
    max_x_groups_crossed = 0
    max_gy_groups_crossed = 0
    x_only_boundaries = 0
    gy_only_boundaries = 0
    clipped_skips = 0      # (v): skip on a tap that contributes somewhere else
    unvisited_cells = 0    # (vi): cell with no contributor at all
    for g in range(conv_groups):
        in_lo = ((g + group_offset_shift) % conv_groups) * in_ch_per_group
        out_lo = g * out_ch_per_group
        for oc_offset in range(out_ch_per_group):
            oc = out_lo + oc_offset
            for ic_offset in range(in_ch_per_group):
                ic = in_lo + ic_offset
                for k in range(kernel_size):
                    acc = np.float32(0.0)
                    partial = 0
                    cur_gx, cur_ggy = None, None
                    x_groups_seen, gy_groups_seen = set(), set()
                    skipped_here = 0
                    for b in range(batch):
                        for out_pos in range(output_length):
                            first_in, first_k, valid = window_slice_1d_full(geom, out_pos)
                            if not (first_k <= k < first_k + valid):
                                skipped_here += 1
                                continue
                            in_idx_local = first_in + (k - first_k) * dilation
                            x_idx = (b * in_channels + ic) * input_length + in_idx_local
                            gy_idx = (b * out_channels + oc) * output_length + out_pos
                            gx = _bfp_group_of(x_idx, x_qc["group_size"])
                            ggy = _bfp_group_of(gy_idx, gy_qc["group_size"])
                            x_groups_seen.add(gx)
                            gy_groups_seen.add(ggy)
                            if cur_ggy is None:
                                cur_gx, cur_ggy = gx, ggy
                            elif gx != cur_gx or ggy != cur_ggy:
                                if gx != cur_gx and ggy == cur_ggy:
                                    x_only_boundaries += 1
                                if ggy != cur_ggy and gx == cur_gx:
                                    gy_only_boundaries += 1
                                shift = (x_exp[cur_gx] - x_bias) + (gy_exp[cur_ggy] - gy_bias)
                                fold_partials.append(partial)
                                acc = np.float32(
                                    acc + np.ldexp(np.float32(partial), np.int32(shift)))
                                partial = 0
                                cur_gx, cur_ggy = gx, ggy
                            partial += x_codes[x_idx] * gy_codes[gy_idx]
                            assert abs(partial) <= _INT32_MAX, (
                                f"conv1d_bfp_weight_grad_ref: partial {partial} exceeds int32 -- "
                                "fixture violates the bfpValidateBlockHeadroom bound the C kernel "
                                "enforces")
                    if cur_ggy is not None:
                        shift = (x_exp[cur_gx] - x_bias) + (gy_exp[cur_ggy] - gy_bias)
                        fold_partials.append(partial)
                        acc = np.float32(acc + np.ldexp(np.float32(partial), np.int32(shift)))
                        if skipped_here:
                            clipped_skips += skipped_here
                    else:
                        unvisited_cells += 1
                    max_x_groups_crossed = max(max_x_groups_crossed, len(x_groups_seen))
                    max_gy_groups_crossed = max(max_gy_groups_crossed, len(gy_groups_seen))
                    cell = (oc * in_ch_per_group + ic_offset) * kernel_size + k
                    assert out[cell] is None, (
                        "conv1d_bfp_weight_grad_ref: weight-grad cell written twice -- the "
                        "output-centric walk must visit each cell exactly once")
                    out[cell] = float(acc)
    assert all(v is not None for v in out), (
        "conv1d_bfp_weight_grad_ref: weight-grad cell never written -- the group nest does "
        "not cover the weight tensor")

    if self_check:
        assert max_x_groups_crossed >= 2, (
            "conv1d_bfp_weight_grad_ref: no reduction crosses >= 2 input groups "
            "-- the input's group tracking is unexercised")
        assert max_gy_groups_crossed >= 2, (
            "conv1d_bfp_weight_grad_ref: no reduction crosses >= 2 loss groups "
            "-- the loss's group tracking is unexercised")
        assert any(p != 0 and float(np.float32(p)) == float(p) for p in fold_partials), (
            "conv1d_bfp_weight_grad_ref: no fold has a nonzero exactly-float-"
            "convertible partial -- fixture lost its exact-regime anchor")
        assert x_only_boundaries >= 1, (
            "conv1d_bfp_weight_grad_ref: every input-group boundary coincides "
            "with a loss-group boundary -- the either-operand fold clause is "
            "unexercised on the input side")
        assert gy_only_boundaries >= 1, (
            "conv1d_bfp_weight_grad_ref: every loss-group boundary coincides "
            "with an input-group boundary -- the either-operand fold clause is "
            "unexercised on the loss side")
        collapsed = conv1d_bfp_weight_grad_ref(
            x_codes, [x_exp[0]], {**x_qc, "group_size": 0},
            gy_codes, [gy_exp[0]], {**gy_qc, "group_size": 0},
            batch, in_channels, out_channels, kernel_size, input_length,
            stride, dilation, padding_type, padding, conv_groups, self_check=False)
        assert collapsed != out, (
            "conv1d_bfp_weight_grad_ref: per-tensor collapse is "
            "indistinguishable from the grouped run -- fixture is vacuous "
            "against group-structure bugs")
        if conv_groups > 1:
            shifted = conv1d_bfp_weight_grad_ref(
                x_codes, x_exp, x_qc, gy_codes, gy_exp, gy_qc,
                batch, in_channels, out_channels, kernel_size, input_length,
                stride, dilation, padding_type, padding, conv_groups,
                group_offset_shift=1, self_check=False)
            assert shifted != out, (
                "conv1d_bfp_weight_grad_ref: rotating the input-channel group base by one "
                "group leaves every cell unchanged -- the kernel's in_lo/out_lo derivation "
                "is unobservable; pick channel data that differs across groups")
        if padding:
            assert clipped_skips >= 1, (
                "conv1d_bfp_weight_grad_ref: no contributing tap is ever clipped away at "
                "some out_pos -- the tap-membership skip is dead code under this geometry")
            assert unvisited_cells >= 1, (
                "conv1d_bfp_weight_grad_ref: every weight cell has a contributor -- the "
                "unvisited-contributor 0.0 branch is dead code under this geometry")
    return out


def conv_bfp_bias_grad_ref(gy_codes, gy_exp, gy_qc, batch, out_channels, output_length,
                           self_check=True):
    """Conv-family bias grad on BFP loss codes -- db[oc] = sum over (b,
    out_pos) of gy[b][oc][out_pos], walked b OUTER / out_pos INNER over
    gy_idx = (b*out_channels + oc)*output_length + out_pos. Fold rule and
    self-checks are matmul_bfp_bias_grad_ref's, on the conv walk (the walk
    hops by output_length at each b step, so groups can change every step).
    Shared by Conv1d and ConvT1d (identical [B, C, L] loss layout), hence
    the generic name."""
    bias = 2 ** (gy_qc["exponent_bits"] - 1) - 1
    out = []
    crossings = 0
    for oc in range(out_channels):
        acc = np.float32(0.0)
        partial = 0
        cur_g = None
        for b in range(batch):
            for out_pos in range(output_length):
                idx = (b * out_channels + oc) * output_length + out_pos
                g = _bfp_group_of(idx, gy_qc["group_size"])
                if cur_g is None:
                    cur_g = g
                elif g != cur_g:
                    assert abs(partial) <= _INT32_MAX
                    acc = np.float32(acc + np.ldexp(np.float32(partial),
                                                    np.int32(gy_exp[cur_g] - bias)))
                    partial = 0
                    cur_g = g
                    crossings += 1
                partial += gy_codes[idx]
        if cur_g is not None:
            assert abs(partial) <= _INT32_MAX
            acc = np.float32(acc + np.ldexp(np.float32(partial),
                                            np.int32(gy_exp[cur_g] - bias)))
        out.append(float(acc))
    if self_check:
        assert crossings >= 1, (
            "conv_bfp_bias_grad_ref: bias-grad fixture never crosses a loss "
            "group -- vacuous")
        collapse = conv_bfp_bias_grad_ref(
            gy_codes, [gy_exp[0]] * len(gy_exp), gy_qc, batch, out_channels,
            output_length, self_check=False)
        assert collapse != out, (
            "conv_bfp_bias_grad_ref: per-tensor collapse identical -- exponent "
            "binding unobservable")
    return out


def conv1d_bfp_dx_ref(loss_codes, loss_exp, loss_qc, w_codes, w_exp, w_qc,
                      batch, in_channels, out_channels, kernel_size, input_length,
                      stride=1, dilation=1, conv_groups=1, self_check=True):
    """Conv1d dx (propLoss) on BFP operands: the adjoint of a VALID forward
    Conv1d, computed GATHER-formulated (BFP D9) -- conv1dBackward routes it to
    convTranspose1dKernelBfpGather, so this ref delegates to
    convT1d_bfp_gather_ref with the roles swapped: the gather's "input" is
    lossGrad [batch, out_channels, forward_out_len] and its "output" is dx
    [batch, in_channels, input_length]. Parameters are named from the FORWARD
    Conv1d's perspective (in_channels/out_channels/input_length = x's
    channels/L; loss length is derived). bias is None (dx never has one),
    output_padding 0.

    Weight-index identity (why no re-layout is needed): convT1d_bfp_gather_ref
    reads w at (ic_ref*outChPerGroup_ref + oc_offset_ref)*K + k with ic_ref
    over ITS in-channels (= Conv1d's out_channels) and oc_offset_ref over ITS
    per-group out-channels (= Conv1d's per-group in_channels) -- i.e.
    (oc_conv*inChPerGroup + ic_offset_conv)*K + k, exactly Conv1d's
    [out_channels, in_channels/conv_groups, K] flat storage index (the same
    index ConvTranspose1dKernel.c computes at its wArr read in the adjoint
    role). `w_codes` is therefore passed in Conv1d's OWN storage order, and
    the per-element group binding carries over unchanged. conv_groups passes
    through (#416: the gather's conv-group of its oc IS the conv's group of
    that in-channel). `self_check` passes through to the gather ref's
    built-ins; layer-wiring fixtures whose 2-channel gather walk cannot
    satisfy the disjoint-boundary pins structurally call with False and pin
    layer-relevant properties in the generator instead. Returns the float32
    dx as Python floats, row-major [batch*in_channels*input_length]."""
    eff_k = dilation * (kernel_size - 1) + 1
    assert input_length >= eff_k, "conv1d_bfp_dx_ref: forward geometry is empty"
    forward_out_len = (input_length - eff_k) // stride + 1
    assert (forward_out_len - 1) * stride + eff_k == input_length, (
        "conv1d_bfp_dx_ref: VALID forward geometry does not invert exactly "
        "(stride leaves a remainder) -- pick L with (L - effK) % stride == 0")
    out = convT1d_bfp_gather_ref(
        loss_codes, loss_exp, loss_qc, w_codes, w_exp, w_qc,
        None, None, None, batch, out_channels, in_channels, kernel_size,
        forward_out_len, stride, dilation, 0, conv_groups, self_check=self_check)
    assert len(out) == batch * in_channels * input_length
    return out


# ---- Conv2d BFP integer references (arithmetic-bfp.md sections 13/14): the
# Conv1d rules per axis. conv2d_bfp_raw_ref is conv1d_bfp_raw_ref's fold on
# the 2D walk; the dx and weight-grad refs follow the integer scatter rule
# (E_acc per destination row group, every product aligned on its own), each
# destination enumerating its own contributors. Dilation is 1. ----


def _bfp_exp_at(exps, qc, idx):
    """Unbiased exponent of the group holding flat index idx."""
    return exps[_bfp_group_of(idx, qc["group_size"])] - (2 ** (qc["exponent_bits"] - 1) - 1)


def _bfp_max_tap_overlap_1d(kernel_size, stride):
    """convT1dMaxTapOverlap at dilation 1: the most taps k' that meet tap k
    on one dx position ((k - k') a multiple of stride)."""
    return max(sum(1 for j in range(kernel_size) if (k - j) % stride == 0)
               for k in range(kernel_size))


def _bfp_max_tap_reach_1d(geom):
    """The most output positions one tap reaches (windowTapOutputRange1d)."""
    best = 0
    for k in range(geom["kernel_size"]):
        n = sum(1 for t in range(geom["out_len"])
                if 0 <= t * geom["stride"] + k - geom["pad_left"] < geom["input_length"])
        best = max(best, n)
    return best


def conv2d_bfp_raw_ref(x_codes, x_exp, x_qc, w_codes, w_exp, w_qc, bias_codes, bias_exp,
                       bias_qc, batch, in_channels, out_channels, kh, kw, in_h, in_w,
                       stride=(1, 1), padding_type="VALID", padding=(0, 0), conv_groups=1,
                       raw_group_size=0, track_input_groups=True):
    """conv2dKernelBfpRaw's emulation: conv1d_bfp_raw_ref with the output row
    (b, oc) spanning Ho*Wo positions, the input row (b, ic) H*W and the
    weight row (Cin/g)*kH*kW taps, walked ic, kh, kw per output. N of the
    guard = (Cin/g)*kH*kW. Returns mant, exps (unbiased, per raw target
    group), exact (float64), g and bound like the 1D ref.
    track_input_groups=False is a mutant knob for the generator's vacuity
    check: segments close only on the weight's group change."""
    in_per, out_per = in_channels // conv_groups, out_channels // conv_groups
    geom_h, geom_w = _conv2d_geometry(in_h, in_w, kh, kw, stride, padding_type, padding)
    out_h, out_w = geom_h["out_len"], geom_w["out_len"]
    plane, out_plane = in_h * in_w, out_h * out_w
    n_terms = in_per * kh * kw
    limit = bfp_segment_limit(x_qc["mantissa_bits"], w_qc["mantissa_bits"])
    g = bfp_fold_guard_bits(n_terms, x_qc["mantissa_bits"], w_qc["mantissa_bits"],
                            bias_qc["mantissa_bits"] if bias_codes is not None else 0)
    x_bias = 2 ** (x_qc["exponent_bits"] - 1) - 1
    w_bias = 2 ** (w_qc["exponent_bits"] - 1) - 1
    in_row_max = [[_bfp_row_group_max(x_codes, x_exp, x_bias, x_qc["group_size"],
                                      (b * in_channels + ic) * plane, plane)
                   for ic in range(in_channels)] for b in range(batch)]
    w_row_max = [_bfp_row_group_max(w_codes, w_exp, w_bias, w_qc["group_size"], oc * n_terms,
                                    n_terms) for oc in range(out_channels)]
    bias_e = None
    if bias_codes is not None:
        bias_e = [_bfp_exp_at(bias_exp, bias_qc, oc) for oc in range(out_channels)]

    def row_top(row):
        b, oc = divmod(row, out_channels)
        cg = oc // out_per
        ins = [e for e in (in_row_max[b][cg * in_per + i] for i in range(in_per)) if e is not None]
        e = None if not ins or w_row_max[oc] is None else max(ins) + w_row_max[oc]
        if bias_e is not None and bias_codes[oc] != 0 and (e is None or bias_e[oc] > e):
            e = bias_e[oc]
        return e

    n_out = batch * out_channels * out_plane
    gsz = n_out if raw_group_size == 0 else raw_group_size
    assert n_out > 0 and n_out % gsz == 0
    exps = []
    for t in range(n_out // gsz):
        rows = range((t * gsz) // out_plane, ((t + 1) * gsz - 1) // out_plane + 1)
        tops = [e for e in (row_top(r) for r in rows) if e is not None]
        exps.append((max(tops) if tops else 0) + g)

    mant, exact, bound = [], [], []
    for b in range(batch):
        for oc in range(out_channels):
            in_lo = (oc // out_per) * in_per
            w_base = oc * n_terms
            for oh in range(out_h):
                fh, fkh, vh = window_slice_1d_full(geom_h, oh)
                for ow in range(out_w):
                    fw, fkw, vw = window_slice_1d_full(geom_w, ow)
                    out_idx = ((b * out_channels + oc) * out_h + oh) * out_w + ow
                    e_acc = exps[out_idx // gsz]
                    acc, ex, segments = 0, 0.0, 0
                    if bias_codes is not None:
                        acc = bfp_align_partial(bias_codes[oc], e_acc - bias_e[oc])
                        ex = bias_codes[oc] * 2.0 ** bias_e[oc]
                        segments = 1
                    partial, seg_count, cur = 0, 0, None
                    for ic_off in range(in_per):
                        x_plane = (b * in_channels + in_lo + ic_off) * plane
                        for i in range(vh):
                            for j in range(vw):
                                w_idx = w_base + (ic_off * kh + fkh + i) * kw + fkw + j
                                x_idx = x_plane + (fh + i) * in_w + fw + j
                                gx = _bfp_group_of(x_idx, x_qc["group_size"])
                                gw = _bfp_group_of(w_idx, w_qc["group_size"])
                                if cur is None:
                                    cur = (gx, gw)
                                elif ((track_input_groups and gx != cur[0]) or gw != cur[1]
                                      or seg_count == limit):
                                    e_seg = (x_exp[cur[0]] - x_bias) + (w_exp[cur[1]] - w_bias)
                                    acc += bfp_align_partial(partial, e_acc - e_seg)
                                    segments += 1
                                    partial, seg_count, cur = 0, 0, (gx, gw)
                                prod = x_codes[x_idx] * w_codes[w_idx]
                                partial += prod
                                seg_count += 1
                                assert abs(partial) <= _INT32_MAX
                                ex += prod * 2.0 ** ((x_exp[gx] - x_bias) + (w_exp[gw] - w_bias))
                    if cur is not None:
                        e_seg = (x_exp[cur[0]] - x_bias) + (w_exp[cur[1]] - w_bias)
                        acc += bfp_align_partial(partial, e_acc - e_seg)
                        segments += 1
                    assert _INT32_MIN <= acc <= _INT32_MAX, "conv2d_bfp_raw_ref: acc left int32"
                    mant.append(acc)
                    exact.append(ex)
                    bound.append(0.5 * (segments + 1) * 2.0 ** e_acc)
    if track_input_groups:
        for i, (v, ex, bd) in enumerate(zip(mant, exact, bound)):
            assert abs(v * 2.0 ** exps[i // gsz] - ex) <= bd, "conv2d_bfp_raw_ref: above bound"
    return dict(mant=mant, exps=exps, exact=exact, g=g, bound=bound, out_h=out_h, out_w=out_w)


def conv2d_bfp_dx_ref(loss_codes, loss_exp, loss_qc, w_codes, w_exp, w_qc, batch, in_channels,
                      out_channels, kh, kw, in_h, in_w, stride=(1, 1), padding_type="VALID",
                      padding=(0, 0), conv_groups=1, raw_group_size=0, regrid_products=False):
    """conv2dDxKernelBfpRaw's integer scatter, from the definition: per
    (batch, conv group) E_acc = max over the group's loss channels of
    (loss-row max over Ho*Wo + weight-row max over (Cin/g)*kH*kW), each over
    nonzero codes, + g with g = bfp_fold_guard_bits(N, m_loss, m_w, 0),
    N = Cout/g * (overlap_h * overlap_w), the most taps meeting on one dx
    position. Each product enters as align(product, E_acc - E_product). The
    raw: per target group E_t = max E_acc over its live dx rows (none: g);
    each finished sum is re-gridded align(sum, E_t - E_acc). Returns mant,
    exps (unbiased), sums, e_acc_rows ([batch*groups], None = no product), g.
    regrid_products=True is the generator's mutant: every product aligned to
    E_t directly, no post-pass."""
    in_per, out_per = in_channels // conv_groups, out_channels // conv_groups
    geom_h, geom_w = _conv2d_geometry(in_h, in_w, kh, kw, stride, padding_type, padding)
    out_h, out_w = geom_h["out_len"], geom_w["out_len"]
    pad_t, pad_l = geom_h["pad_left"], geom_w["pad_left"]
    plane, out_plane, w_row = in_h * in_w, out_h * out_w, in_per * kh * kw
    n_terms = out_per * _bfp_max_tap_overlap_1d(kh, stride[0]) * _bfp_max_tap_overlap_1d(
        kw, stride[1])
    g = bfp_fold_guard_bits(n_terms, loss_qc["mantissa_bits"], w_qc["mantissa_bits"], 0)
    gy_bias = 2 ** (loss_qc["exponent_bits"] - 1) - 1
    w_bias = 2 ** (w_qc["exponent_bits"] - 1) - 1
    e_acc_rows = []
    for b in range(batch):
        for cg in range(conv_groups):
            tops = []
            for ocl in range(out_per):
                oc = cg * out_per + ocl
                ey = _bfp_row_group_max(loss_codes, loss_exp, gy_bias, loss_qc["group_size"],
                                        (b * out_channels + oc) * out_plane, out_plane)
                ew = _bfp_row_group_max(w_codes, w_exp, w_bias, w_qc["group_size"], oc * w_row,
                                        w_row)
                if ey is not None and ew is not None:
                    tops.append(ey + ew)
            e_acc_rows.append(max(tops) + g if tops else None)

    n = batch * in_channels * plane
    gsz = n if raw_group_size == 0 else raw_group_size
    assert n > 0 and n % gsz == 0

    def row_e(idx):
        b, rest = divmod(idx, in_channels * plane)
        return e_acc_rows[b * conv_groups + (rest // plane) // in_per]

    exps = []
    for t in range(n // gsz):
        live = [e for e in (row_e(i) for i in range(t * gsz, (t + 1) * gsz)) if e is not None]
        exps.append(max(live) if live else g)

    sums, mant = [], []
    for b in range(batch):
        for ic in range(in_channels):
            cg, icl = divmod(ic, in_per)
            for ih in range(in_h):
                for iw in range(in_w):
                    idx = ((b * in_channels + ic) * in_h + ih) * in_w + iw
                    e_row = row_e(idx)
                    e_grid = exps[idx // gsz] if regrid_products else e_row
                    acc = 0
                    for ocl in range(out_per):
                        oc = cg * out_per + ocl
                        for a in range(kh):
                            num_h = ih + pad_t - a
                            if num_h < 0 or num_h % stride[0] or num_h // stride[0] >= out_h:
                                continue
                            for c in range(kw):
                                num_w = iw + pad_l - c
                                if num_w < 0 or num_w % stride[1] or num_w // stride[1] >= out_w:
                                    continue
                                gi = ((b * out_channels + oc) * out_h + num_h // stride[0]) \
                                    * out_w + num_w // stride[1]
                                wi = ((oc * in_per + icl) * kh + a) * kw + c
                                p = loss_codes[gi] * w_codes[wi]
                                if p != 0:
                                    acc += bfp_align_partial(
                                        p, e_grid - (_bfp_exp_at(loss_exp, loss_qc, gi) +
                                                     _bfp_exp_at(w_exp, w_qc, wi)))
                    assert _INT32_MIN <= acc <= _INT32_MAX, "conv2d_bfp_dx_ref: sum left int32"
                    sums.append(acc)
                    if regrid_products or e_row is None:
                        mant.append(acc)
                    else:
                        mant.append(bfp_align_partial(acc, exps[idx // gsz] - e_row))
    return dict(mant=mant, exps=exps, sums=sums, e_acc_rows=e_acc_rows, g=g)


def conv2d_bfp_weight_grad_ref(x_codes, x_exp, x_qc, gy_codes, gy_exp, gy_qc, batch,
                               in_channels, out_channels, kh, kw, in_h, in_w, stride=(1, 1),
                               padding_type="VALID", padding=(0, 0), conv_groups=1):
    """The integer weight-grad scatter of conv2dWeightGradKernelBfp(Raw), from
    the definition: per output channel E_acc = max over the batch of (the
    conv group's input rows' max over H*W + the loss row's max over Ho*Wo),
    each over nonzero codes (nothing: 0), + g with g = bfp_fold_guard_bits(N,
    m_x, m_gy, 0), N = batch * reach_h * reach_w (the most output positions one
    tap reaches per axis; equal to B*Ho*Wo when some tap reaches every output
    on each axis -- an even kernel has no centre tap).
    Each product enters as align(x*gy, E_acc - E_x - E_gy). Returns sums
    (row-major [Cout, Cin/g, kH, kW]), e_acc (per element), g, n_terms and
    bridge (the FLOAT32-raw kernel's float32(sum) * 2^E_acc)."""
    in_per, out_per = in_channels // conv_groups, out_channels // conv_groups
    geom_h, geom_w = _conv2d_geometry(in_h, in_w, kh, kw, stride, padding_type, padding)
    out_h, out_w = geom_h["out_len"], geom_w["out_len"]
    pad_t, pad_l = geom_h["pad_left"], geom_w["pad_left"]
    plane, out_plane = in_h * in_w, out_h * out_w
    n_terms = batch * _bfp_max_tap_reach_1d(geom_h) * _bfp_max_tap_reach_1d(geom_w)
    g = bfp_fold_guard_bits(n_terms, x_qc["mantissa_bits"], gy_qc["mantissa_bits"], 0)
    x_bias = 2 ** (x_qc["exponent_bits"] - 1) - 1
    gy_bias = 2 ** (gy_qc["exponent_bits"] - 1) - 1
    sums, e_acc = [], []
    for oc in range(out_channels):
        cg = oc // out_per
        tops = []
        for b in range(batch):
            ex = _bfp_row_group_max(x_codes, x_exp, x_bias, x_qc["group_size"],
                                    (b * in_channels + cg * in_per) * plane, in_per * plane)
            ey = _bfp_row_group_max(gy_codes, gy_exp, gy_bias, gy_qc["group_size"],
                                    (b * out_channels + oc) * out_plane, out_plane)
            if ex is not None and ey is not None:
                tops.append(ex + ey)
        e = (max(tops) if tops else 0) + g
        for icl in range(in_per):
            ic = cg * in_per + icl
            for a in range(kh):
                for c in range(kw):
                    acc = 0
                    for b in range(batch):
                        for oh in range(out_h):
                            ih = oh * stride[0] + a - pad_t
                            if not 0 <= ih < in_h:
                                continue
                            for ow in range(out_w):
                                iw = ow * stride[1] + c - pad_l
                                if not 0 <= iw < in_w:
                                    continue
                                xi = ((b * in_channels + ic) * in_h + ih) * in_w + iw
                                gi = ((b * out_channels + oc) * out_h + oh) * out_w + ow
                                p = x_codes[xi] * gy_codes[gi]
                                if p != 0:
                                    acc += bfp_align_partial(
                                        p, e - (_bfp_exp_at(x_exp, x_qc, xi) +
                                                _bfp_exp_at(gy_exp, gy_qc, gi)))
                    assert _INT32_MIN <= acc <= _INT32_MAX, "conv2d_bfp_weight_grad_ref: left int32"
                    sums.append(acc)
                    e_acc.append(e)
    bridge = [float(np.ldexp(np.float32(s), np.int32(e))) for s, e in zip(sums, e_acc)]
    return dict(sums=sums, e_acc=e_acc, g=g, n_terms=n_terms, bridge=bridge)


def conv_bfp_bias_grad_raw_ref(gy_codes, gy_exp, gy_qc, batch, out_channels, output_length):
    """The integer bias-grad fold (biasGradKernelBfpRaw, any conv rank:
    output_length = the flattened spatial size): conv_bfp_bias_grad_ref's
    walk and segments, each segment's exact code sum entering an int32
    destination as align(partial, E_acc - E_segment), E_acc per channel =
    max over the batch of the loss row's max exponent over its nonzero codes
    (none: 0) + g, g = the pure-sum guard bfp_fold_guard_bits(N, m, 1, 0) over
    N = batch * output_length codes. Returns sums and e_acc per channel."""
    bias = 2 ** (gy_qc["exponent_bits"] - 1) - 1
    g = bfp_fold_guard_bits(batch * output_length, gy_qc["mantissa_bits"], 1, 0)
    sums, e_acc = [], []
    for oc in range(out_channels):
        tops = [e for e in (_bfp_row_group_max(gy_codes, gy_exp, bias, gy_qc["group_size"],
                                               (b * out_channels + oc) * output_length,
                                               output_length) for b in range(batch))
                if e is not None]
        e = (max(tops) if tops else 0) + g
        acc, partial, cur = 0, 0, None
        for b in range(batch):
            for t in range(output_length):
                idx = (b * out_channels + oc) * output_length + t
                grp = _bfp_group_of(idx, gy_qc["group_size"])
                if cur is not None and grp != cur:
                    acc += bfp_align_partial(partial, e - (gy_exp[cur] - bias))
                    partial = 0
                cur = grp
                partial += gy_codes[idx]
        if cur is not None:
            acc += bfp_align_partial(partial, e - (gy_exp[cur] - bias))
        assert _INT32_MIN <= acc <= _INT32_MAX
        sums.append(acc)
        e_acc.append(e)
    return dict(sums=sums, e_acc=e_acc, g=g)


def bfp_raw_from_rows_ref(sums, e_acc, raw_group_size):
    """bfpRawEmitFromRows from its definition: per raw target group E_t = max
    over the group's nonzero sums of e_acc + bitlen(|sum|), minus 31 (all
    zero: 0); every nonzero sum re-gridded align(sum, E_t - e_acc). e_acc is
    per element. Returns (mant, exps)."""
    n = len(sums)
    gsz = n if raw_group_size == 0 else raw_group_size
    assert n % gsz == 0
    mant, exps = [], []
    for t in range(n // gsz):
        idx = range(t * gsz, (t + 1) * gsz)
        tops = [e_acc[i] + abs(sums[i]).bit_length() for i in idx if sums[i] != 0]
        e_t = max(tops) - 31 if tops else 0
        exps.append(e_t)
        mant.extend(bfp_align_partial(sums[i], e_t - e_acc[i]) if sums[i] != 0 else 0 for i in idx)
    return mant, exps


# ---- BFP epic PR3 Task 4: ConvT1d backward references. weightGrad is the
# ConvT twin of conv1d_bfp_weight_grad_ref -- output-centric with the ConvT
# AFFINE contributor map (out_idx = in_pos*stride + k*dilation; no window
# geometry); biasGrad reuses conv_bfp_bias_grad_ref (identical [B, C, L]
# loss walk, see its docstring); dx delegates to conv1d_bfp_ref with the
# adjoint role swap (the SYM convT1d_dx_grouped_ref pattern). ----


def convT1d_bfp_weight_grad_ref(x_codes, x_exp, x_qc, gy_codes, gy_exp, gy_qc,
                                batch, in_channels, out_channels, kernel_size, input_length,
                                stride=1, dilation=1, output_padding=0, conv_groups=1,
                                group_offset_shift=0, self_check=True):
    """ConvT1d weight grad on BFP operands, output-centric: per gw element
    (ic, oc_offset, k) -- ConvT weight [Cin, Cout/groups, K] storage order --
    ONE int partial over its contributors, walked b OUTER, in_pos INNER (the
    normative order the C kernel mirrors). Per contributor
    out_idx = in_pos * stride + k * dilation; contribute iff
    out_idx < output_length with output_length = (input_length-1)*stride +
    dilation*(kernel_size-1) + output_padding + 1 (the clip is DEFENSIVE
    under this forward-shaped geometry: max out_idx = output_length -
    output_padding - 1, so every (b, in_pos) pair contributes -- outputPadding
    tail positions of gy are simply never read). Storage indices
    x_idx = (b*in_channels + ic)*input_length + in_pos and
    gy_idx = (b*out_channels + oc)*output_length + out_idx map to group ids
    per step (_bfp_group_of, per-element); when EITHER id changes the
    finished segment folds via np.float32 acc += np.ldexp((float32)partial,
    Ex + Egy - biasX - biasGy) and resets; tail fold guarded on >= 1 visited
    contributor.

    CONV GROUPS (#420 C1): the outer nest mirrors the C kernel
    operation-for-operation -- `for g` derives `in_lo = g*in_ch_per_group`
    and `out_lo = g*out_ch_per_group`, with ic_offset OUTER and oc_offset
    INNER (the reverse of Conv1d's nest, matching Conv1dTransposed.c), and
    the result cell is the WEIGHT storage index
    `(ic*out_ch_per_group + oc_offset)*kernel_size + k`. Each cell is
    assigned exactly once (asserted) -- the C twin has no memset for the
    same reason. `group_offset_shift` is a SELF-CHECK knob, not a modelling
    parameter: a nonzero value rotates the OUTPUT-channel base by that many
    groups (`out_lo` only -- the ConvT write index is keyed off the global
    `ic`, so rotating `in_lo` would only permute cells rather than mispair
    operands), reproducing the "group arithmetic is inert / off by one
    group" mutant. Leave it 0 for gold emission.

    UNLIKE Conv1d, this kernel has NO reachable tap-membership skip and no
    reachable unvisited-contributor branch: Conv1dTransposed rejects any
    paddingType other than VALID at layer init (Phase-1 contract,
    Conv1dTransposed.c), so the contributor map is the unconditional affine
    out_idx = in_pos*stride + k*dilation whose maximum is
    output_length - output_padding - 1. `output_padding` is therefore the
    ConvT analogue of Conv1d's padding for fixture purposes: it lengthens gy
    (shifting every gy group binding) and leaves tail positions that only
    biasGrad reads.

    Self-checks (skipped on the collapse/shift reruns,
    conv1d_bfp_weight_grad_ref's suite):
      (i)   >= 2 groups crossed on EACH operand within a single reduction;
      (ii)  >= 1 fold with a NONZERO exactly-float-convertible partial;
      (iii) result differs from an all-per-tensor (exponents[0]) collapse;
      plus the disjoint-boundary pins (both directions): >= 1 step where
      ONLY x's group changes and >= 1 step where ONLY gy's group changes;
      plus, for conv_groups > 1, (iv) rotating the output-channel group base
      by one group changes >= 1 cell.
    Returns the float32 grads as Python floats, row-major
    [in_channels*(out_channels//conv_groups)*kernel_size]."""
    assert in_channels % conv_groups == 0 and out_channels % conv_groups == 0, (
        "convT1d_bfp_weight_grad_ref: conv_groups must divide both channel counts")
    in_ch_per_group = in_channels // conv_groups
    out_ch_per_group = out_channels // conv_groups
    output_length = (input_length - 1) * stride + dilation * (kernel_size - 1) \
        + output_padding + 1
    x_bias = 2 ** (x_qc["exponent_bits"] - 1) - 1
    gy_bias = 2 ** (gy_qc["exponent_bits"] - 1) - 1

    out = [None] * (in_channels * out_ch_per_group * kernel_size)
    fold_partials = []
    max_x_groups_crossed = 0
    max_gy_groups_crossed = 0
    x_only_boundaries = 0
    gy_only_boundaries = 0
    for g in range(conv_groups):
        in_lo = g * in_ch_per_group
        out_lo = ((g + group_offset_shift) % conv_groups) * out_ch_per_group
        for ic_offset in range(in_ch_per_group):
            ic = in_lo + ic_offset
            for oc_offset in range(out_ch_per_group):
                oc = out_lo + oc_offset
                for k in range(kernel_size):
                    acc = np.float32(0.0)
                    partial = 0
                    cur_gx, cur_ggy = None, None
                    x_groups_seen, gy_groups_seen = set(), set()
                    for b in range(batch):
                        for in_pos in range(input_length):
                            out_idx = in_pos * stride + k * dilation
                            if out_idx >= output_length:
                                continue
                            x_idx = (b * in_channels + ic) * input_length + in_pos
                            gy_idx = (b * out_channels + oc) * output_length + out_idx
                            gx = _bfp_group_of(x_idx, x_qc["group_size"])
                            ggy = _bfp_group_of(gy_idx, gy_qc["group_size"])
                            x_groups_seen.add(gx)
                            gy_groups_seen.add(ggy)
                            if cur_ggy is None:
                                cur_gx, cur_ggy = gx, ggy
                            elif gx != cur_gx or ggy != cur_ggy:
                                if gx != cur_gx and ggy == cur_ggy:
                                    x_only_boundaries += 1
                                if ggy != cur_ggy and gx == cur_gx:
                                    gy_only_boundaries += 1
                                shift = (x_exp[cur_gx] - x_bias) + (gy_exp[cur_ggy] - gy_bias)
                                fold_partials.append(partial)
                                acc = np.float32(
                                    acc + np.ldexp(np.float32(partial), np.int32(shift)))
                                partial = 0
                                cur_gx, cur_ggy = gx, ggy
                            partial += x_codes[x_idx] * gy_codes[gy_idx]
                            assert abs(partial) <= _INT32_MAX, (
                                f"convT1d_bfp_weight_grad_ref: partial {partial} exceeds int32 "
                                "-- fixture violates the bfpValidateBlockHeadroom bound the C "
                                "kernel enforces")
                    if cur_ggy is not None:
                        shift = (x_exp[cur_gx] - x_bias) + (gy_exp[cur_ggy] - gy_bias)
                        fold_partials.append(partial)
                        acc = np.float32(acc + np.ldexp(np.float32(partial), np.int32(shift)))
                    max_x_groups_crossed = max(max_x_groups_crossed, len(x_groups_seen))
                    max_gy_groups_crossed = max(max_gy_groups_crossed, len(gy_groups_seen))
                    cell = (ic * out_ch_per_group + oc_offset) * kernel_size + k
                    assert out[cell] is None, (
                        "convT1d_bfp_weight_grad_ref: weight-grad cell written twice -- the "
                        "output-centric walk must visit each cell exactly once")
                    out[cell] = float(acc)
    assert all(v is not None for v in out), (
        "convT1d_bfp_weight_grad_ref: weight-grad cell never written -- the group nest does "
        "not cover the weight tensor")

    if self_check:
        assert max_x_groups_crossed >= 2, (
            "convT1d_bfp_weight_grad_ref: no reduction crosses >= 2 input groups "
            "-- the input's group tracking is unexercised")
        assert max_gy_groups_crossed >= 2, (
            "convT1d_bfp_weight_grad_ref: no reduction crosses >= 2 loss groups "
            "-- the loss's group tracking is unexercised")
        assert any(p != 0 and float(np.float32(p)) == float(p) for p in fold_partials), (
            "convT1d_bfp_weight_grad_ref: no fold has a nonzero exactly-float-"
            "convertible partial -- fixture lost its exact-regime anchor")
        assert x_only_boundaries >= 1, (
            "convT1d_bfp_weight_grad_ref: every input-group boundary coincides "
            "with a loss-group boundary -- the either-operand fold clause is "
            "unexercised on the input side")
        assert gy_only_boundaries >= 1, (
            "convT1d_bfp_weight_grad_ref: every loss-group boundary coincides "
            "with an input-group boundary -- the either-operand fold clause is "
            "unexercised on the loss side")
        collapsed = convT1d_bfp_weight_grad_ref(
            x_codes, [x_exp[0]], {**x_qc, "group_size": 0},
            gy_codes, [gy_exp[0]], {**gy_qc, "group_size": 0},
            batch, in_channels, out_channels, kernel_size, input_length,
            stride, dilation, output_padding, conv_groups, self_check=False)
        assert collapsed != out, (
            "convT1d_bfp_weight_grad_ref: per-tensor collapse is "
            "indistinguishable from the grouped run -- fixture is vacuous "
            "against group-structure bugs")
        if conv_groups > 1:
            shifted = convT1d_bfp_weight_grad_ref(
                x_codes, x_exp, x_qc, gy_codes, gy_exp, gy_qc,
                batch, in_channels, out_channels, kernel_size, input_length,
                stride, dilation, output_padding, conv_groups,
                group_offset_shift=1, self_check=False)
            assert shifted != out, (
                "convT1d_bfp_weight_grad_ref: rotating the output-channel group base by one "
                "group leaves every cell unchanged -- the kernel's in_lo/out_lo derivation "
                "is unobservable; pick channel data that differs across groups")
    return out


def convT1d_bfp_dx_ref(loss_codes, loss_exp, loss_qc, w_codes, w_exp, w_qc,
                       batch, in_channels, out_channels, kernel_size, input_length,
                       stride=1, dilation=1, output_padding=0, conv_groups=1,
                       self_check=True):
    """ConvT1d dx (propLoss) on BFP operands: the adjoint of a VALID forward
    ConvT1d is a GATHER (correlation) of lossGrad with the SAME weight --
    conv1dTransposedBackward routes it to conv1dKernelBfp, so this ref
    delegates to conv1d_bfp_ref with the roles swapped (the SYM
    convT1d_dx_grouped_ref pattern): the gather's "input" is lossGrad
    [batch, out_channels, out_len] and its "output" is dx
    [batch, in_channels, input_length]. Parameters are named from the FORWARD
    ConvT1d's perspective (in_channels/out_channels/input_length = x's
    channels/Lin). VALID-only, no bias (dx never has one); outputPadding only
    pads trailing zeros of the forward output, whose tail positions the
    adjoint gather's VALID windows never reach.

    Weight-index identity (why no re-layout is needed): conv1d_bfp_ref reads
    w at (oc_ref*inChPerGroup_ref + ic_offset_ref)*K + k with oc_ref over ITS
    out-channels (= ConvT1d's in_channels) and ic_offset_ref over ITS
    per-group in-channels (= ConvT1d's per-group out_channels) -- i.e.
    (ic_convT*outChPerGroup + oc_offset_convT)*K + k, exactly ConvT1d's
    [in_channels, out_channels/conv_groups, K] flat storage index (the same
    index Conv1dKernel.c computes at its wArr read in the adjoint role), so
    `w_codes` is passed in ConvT1d's OWN storage order and the per-element
    group binding carries over unchanged. conv_groups passes through (#416:
    the gather's conv-group of its oc IS the ConvT group of that in-channel).

    `self_check` passes through to the delegate's built-ins. Every dx
    delegation here must run with False -- NOT because of the
    disjoint-boundary pins (the delegate walks ic outer / taps inner with
    unit weight-index steps, so quiet steps exist on both operands), but
    because conv1d_bfp_ref's clipped-window pin (iv) requires a window with
    0 < valid_count < kernel_size and the ConvT dx adjoint is VALID-only
    (Phase-1 contract), where no window is ever clipped. Generators pin
    layer-relevant replacements instead (per-operand collapse-differs,
    >= 1 nonzero). Returns the float32 dx as Python floats, row-major
    [batch*in_channels*input_length]."""
    out_len = (input_length - 1) * stride + dilation * (kernel_size - 1) \
        + output_padding + 1
    out = conv1d_bfp_ref(
        loss_codes, loss_exp, loss_qc, w_codes, w_exp, w_qc,
        None, None, None, batch, out_channels, in_channels, kernel_size,
        out_len, stride, dilation, "VALID", 0, conv_groups, self_check=self_check)
    assert len(out) == batch * in_channels * input_length, (
        f"convT1d_bfp_dx_ref: adjoint gather length {len(out) // (batch * in_channels)} != "
        f"forward input length {input_length} -- outputPadding >= stride does not invert")
    return out


# ---- BFP epic PR3 Task 7: SGD momentum step with BFP param AND BFP momentum
# state (per-tensor storage; the optimizer machinery itself is unchanged --
# this mirrors the funnel's dequant/kernel/repack sequence around the two
# Sgd.c momentum ops). ----


def bfp_dequant_f32(codes, exps, qc):
    """Exact float32 dequant, dequantChunkToFloat's BFP arm: code *
    2^(stored - bias) -- a float32 multiply by a power of two is exact.
    Returns a torch.float32 tensor."""
    bias = 2 ** (qc["exponent_bits"] - 1) - 1
    gsz = qc["group_size"]
    vals = []
    for i, c in enumerate(codes):
        g = _bfp_group_of(i, gsz)
        scale = np.float32(math.ldexp(1.0, exps[g] - bias))
        vals.append(float(np.float32(np.float32(c) * scale)))
    return torch.tensor(vals, dtype=torch.float32)


def sgd_bfp_step_ref(param_codes, param_exps, param_qc, grad, lr, momentum,
                     state_codes, state_exps, state_qc, weight_decay=0.0):
    """One sgdStepM momentum step (momentumFactor > 0, Sgd.c:147-185) with a
    per-tensor BFP param AND a per-tensor BFP momentum state, mirroring the
    executeOp funnel bit-for-bit:

      op1 sgdMStateKernel {state, grad, param}: the FLOAT32 prologue dequants
          state and param EXACTLY (code * 2^(E-bias)); float32 kernel
          g = grad + wd*paramDeq; newState = momentum*stateDeq + g (same
          left-to-right op order as the C); the OUT_WRITE epilogue re-packs
          the state tensor per-tensor BFP (packFloatBufferAsBfp: fresh absmax
          exponent + HALF_AWAY codes -- holds only under the #279
          writeBackRounding opt-out, optimizerSetWriteBackRounding /
          .writeBackRounding = HALF_AWAY).
      op2 sgdMParamKernel {param, state}: paramDeq is RE-derived from the
          UNTOUCHED param codes (op1 never wrote param); the state operand is
          dequanted from its FRESHLY REQUANTIZED codes -- NOT op1's raw float
          result (this ordering is what makes the state repack load-bearing);
          newParam = paramDeq - lr*stateReq; per-tensor BFP repack of param.

    Self-checks (abort rather than emit a vacuous fixture):
      (i)   canonical inputs: requantizing the exact dequant of each input
            reproduces its codes AND exponents bit-for-bit (a non-canonical
            fixture would leave the exact-float regime and hide
            exponent-derivation bugs);
      (ii)  the param exponent MOVES across the step (an implementation that
            forgets to re-derive the shared exponent on write-back is
            observable);
      (iii) BOTH repacks change values (the BFP quantization is load-bearing
            on each write-back -- the raw float update alone cannot
            reproduce the gold).

    Codes/exps are lists (exps: stored/biased, per-group; per-tensor = one
    entry); each qc is the mantissa_bits/exponent_bits/group_size dict the
    other BFP refs use. Returns (new_param_codes, new_param_exps,
    new_state_codes, new_state_exps)."""
    param_deq = bfp_dequant_f32(param_codes, param_exps, param_qc)
    state_deq = bfp_dequant_f32(state_codes, state_exps, state_qc)

    # (i) canonical-input roundtrip.
    for name, deq, codes, exps, qc in (
            ("param", param_deq, param_codes, param_exps, param_qc),
            ("state", state_deq, state_codes, state_exps, state_qc)):
        rq_codes, rq_exps = bfp_quantize_grouped(deq, qc["mantissa_bits"],
                                                 qc["exponent_bits"], qc["group_size"])
        assert rq_codes == list(codes) and rq_exps == list(exps), (
            f"sgd_bfp_step_ref: {name} input is not canonical -- requantizing its exact "
            f"dequant gives codes {rq_codes} exps {rq_exps}, not the fixture's; pick "
            "grid-exact values whose absmax code sits in (qMax/2, qMax]")

    g = torch.as_tensor(grad, dtype=torch.float32)
    wd_t = torch.tensor(weight_decay, dtype=torch.float32)
    momentum_t = torch.tensor(momentum, dtype=torch.float32)
    lr_t = torch.tensor(lr, dtype=torch.float32)

    # op1 sgdMStateKernel: g = grad + wd*paramDeq; newState = momentum*stateDeq + g.
    combined = g + wd_t * param_deq
    new_state_float = momentum_t * state_deq + combined
    new_state_codes, new_state_exps = bfp_quantize_grouped(
        new_state_float, state_qc["mantissa_bits"], state_qc["exponent_bits"],
        state_qc["group_size"])

    # op2 sgdMParamKernel reads the REQUANTIZED state, never op1's raw floats.
    state_req_deq = bfp_dequant_f32(new_state_codes, new_state_exps, state_qc)
    new_param_float = param_deq - lr_t * state_req_deq
    new_param_codes, new_param_exps = bfp_quantize_grouped(
        new_param_float, param_qc["mantissa_bits"], param_qc["exponent_bits"],
        param_qc["group_size"])

    # (ii) param exponent moves.
    assert new_param_exps != list(param_exps), (
        "sgd_bfp_step_ref: param exponent did not move -- fixture cannot observe a "
        "write-back that forgets to re-derive the shared exponent; scale the update "
        "so the param absmax crosses a binade")
    # (iii) both repacks change values.
    assert not torch.equal(state_req_deq, new_state_float), (
        "sgd_bfp_step_ref: state repack is value-neutral -- fixture cannot tell the "
        "requantized state from op1's raw float result")
    param_req_deq = bfp_dequant_f32(new_param_codes, new_param_exps, param_qc)
    assert not torch.equal(param_req_deq, new_param_float), (
        "sgd_bfp_step_ref: param repack is value-neutral -- the BFP quantization is "
        "not load-bearing on the param write-back")

    return new_param_codes, new_param_exps, new_state_codes, new_state_exps


# ---- BFP epic PR4 (R-P3): Dropout's float bridge on packed BFP storage. ----


def bfp_mask_scale_repack_ref(codes, exps, qc, keep_mask, factor, self_check=True):
    """Mirror the C two-pass walk (Dropout.c dropoutMaskScaleBfp, which is
    scaleBfpTensorInPlace's skeleton with the BOOL mask fused in): dequantize
    exactly (code * 2^(E-bias)), apply the keep mask and the 1/(1-p) factor in
    float32 (C order: (float)mant * srcScale * factor), then re-derive EVERY
    group's exponent from the NEW absmax and requantize HALF_AWAY.

    Re-deriving here is NOT double quantization: the multiply changed the
    values, so the fresh exponents quantize NEW numbers (BFP D8 forbids
    re-blocking UNCHANGED values).

    Self-checks (abort rather than emit a vacuous fixture):
      (i)   the mask both keeps and drops (it is load-bearing);
      (ii)  >= 1 group's exponent MOVES, so a Relu-style verbatim exponent
            copy is observable;
      (iii) the codes differ from the verbatim-exponent mutant (same values
            requantized onto the OLD grid) -- the fresh derive is observable
            element-wise, not only in the exponent bytes.
    Returns (codes, stored exponents) for the destination wire."""
    deq = bfp_dequant_f32(codes, exps, qc)
    f = np.float32(factor)
    vals = torch.tensor(
        [float(np.float32(np.float32(deq[i].item()) * f)) if keep_mask[i] else 0.0
         for i in range(len(codes))], dtype=torch.float32)
    new_codes, new_exps = bfp_quantize_grouped(
        vals, qc["mantissa_bits"], qc["exponent_bits"], qc["group_size"])
    if self_check:
        assert any(keep_mask) and not all(keep_mask), (
            "bfp_mask_scale_repack_ref: mask keeps everything or nothing -- vacuous")
        assert new_exps != list(exps), (
            "bfp_mask_scale_repack_ref: no group exponent moved -- a verbatim exponent "
            "copy would be indistinguishable; pick values whose masked absmax crosses "
            "a binade")
        gsz = len(codes) if qc["group_size"] == 0 else qc["group_size"]
        bias = 2 ** (qc["exponent_bits"] - 1) - 1
        q_max = 2 ** (qc["mantissa_bits"] - 1) - 1
        q_min = -(2 ** (qc["mantissa_bits"] - 1))
        mutant = []
        for i in range(len(codes)):
            scale = torch.tensor(math.ldexp(1.0, exps[i // gsz] - bias), dtype=torch.float32)
            v = torch.tensor([float(vals[i])], dtype=torch.float32)
            mutant.append(int(torch.clamp(round_half_away(v / scale),
                                          float(q_min), float(q_max))[0]))
        assert mutant != new_codes, (
            "bfp_mask_scale_repack_ref: verbatim-exponent codes equal the fresh-derive "
            "codes -- the re-derivation is unobservable in this fixture")
    return new_codes, new_exps


# ---- BFP epic PR4 (R-P4): pooling kernels. ----


def bfp_window_sum_ref(codes, exps, qc, indices):
    """Shared BFP pooling window-sum core (AvgPool1d / AdaptiveAvgPool1d
    forward kernels): ONE int32 partial per same-group visited segment of the
    STORAGE indices `indices`, folded into a float32 accumulator with np.ldexp
    on every group change and at the tail -- the C kernels' bfpGroupOf/ldexpf
    walk, element for element. Per-ELEMENT group lookup, never a run
    precompute: dilated/strided windows skip storage indices, so a run-based
    shortcut would bind the wrong exponent (the PR3 precedent). Asserts the
    int32 bound bfpValidateSumHeadroom guarantees in C.
    Returns (np.float32 accumulator, number of group crossings)."""
    bias = 2 ** (qc["exponent_bits"] - 1) - 1
    acc = np.float32(0.0)
    partial = 0
    cur_g = None
    crossings = 0
    for j, idx in enumerate(indices):
        g = _bfp_group_of(idx, qc["group_size"])
        if j == 0:
            cur_g = g
        elif g != cur_g:
            assert abs(partial) <= _INT32_MAX, (
                "bfp_window_sum_ref: partial exceeds int32 -- fixture violates the "
                "bfpValidateSumHeadroom bound the C kernel enforces")
            acc = np.float32(acc + np.ldexp(np.float32(partial), np.int32(exps[cur_g] - bias)))
            partial = 0
            cur_g = g
            crossings += 1
        partial += codes[idx]
    if cur_g is not None:
        assert abs(partial) <= _INT32_MAX
        acc = np.float32(acc + np.ldexp(np.float32(partial), np.int32(exps[cur_g] - bias)))
    return acc, crossings


def _bfp_sum_guard_bits(n_terms, m):
    """The AvgPool sum guard from its definition (arithmetic-bfp section 13):
    the smallest integer g in [-30, 31] with
    n_terms * 2^(m-1) * 2^(-g) + (n_terms + 1) <= INT32_MAX, exact rationals."""
    for g in range(-30, 32):
        if Fraction(n_terms * 2 ** (m - 1)) * Fraction(2) ** (-g) + (n_terms + 1) <= _INT32_MAX:
            return g
    raise AssertionError("_bfp_sum_guard_bits: window too long for an int32 fold")


def avgpool1d_bfp_raw_ref(codes, exps, qc, batch, channels, geom, raw_group_size=0,
                          self_check=True):
    """AvgPool1d integer-only forward (avgPool1dForwardKernelBfpRaw), from the
    rule in arithmetic-bfp section 13, not from the C: E_acc of a raw target
    group = max over the input rows its outputs read of the row's group-max
    exponent, + g (the sum guard, K terms); per window one integer partial per
    same-group segment of the visited storage indices, aligned into the
    accumulator by bfp_align_partial (left exact, right HALF_AWAY); then
    -log2 K moves into the raw exponent. BFP math takes a power-of-two K
    only (ruling R1, arithmetic-bfp section 14): any other K raises.
    count_include_pad=True: the divisor is always K. Returns dict(mant, exps) -- mantissas row-major
    [batch*channels*out_len], one UNBIASED exponent per raw group.

    Self-checks (abort rather than emit a vacuous fixture): >= 1 window
    crosses a group boundary; the geometry is strided or dilated (per-element
    group lookup is load-bearing); collapsing the input to per-tensor changes
    the result; >= 1 nonzero output."""
    m = qc["mantissa_bits"]
    bias = 2 ** (qc["exponent_bits"] - 1) - 1
    k = geom["kernel_size"]
    L = geom["input_length"]
    out_len = geom["out_len"]
    n_out = batch * channels * out_len
    g = _bfp_sum_guard_bits(k, m)
    if k & (k - 1) != 0:
        raise ValueError(f"avgpool1d_bfp_raw_ref: BFP math needs a power-of-two K, got {k}")
    log2k = k.bit_length() - 1
    gsz = n_out if raw_group_size == 0 else raw_group_size
    assert n_out % gsz == 0
    rows = batch * channels
    row_top = [_bfp_row_group_max(codes, exps, bias, qc["group_size"], r * L, L)
               for r in range(rows)]
    e_acc = []
    for t in range(n_out // gsz):
        covered = range((t * gsz) // out_len, ((t + 1) * gsz - 1) // out_len + 1)
        tops = [row_top[r] for r in covered if row_top[r] is not None]
        e_acc.append((max(tops) if tops else 0) + g)

    mant = []
    crossings = 0
    for r in range(rows):
        for o in range(out_len):
            j = r * out_len + o
            ea = e_acc[j // gsz]
            first, count = window_slice_1d(geom, o)
            acc, partial, cur = 0, 0, None
            for i in range(count):
                idx = r * L + first + i * geom["dilation"]
                grp = _bfp_group_of(idx, qc["group_size"])
                if cur is not None and grp != cur:
                    acc += bfp_align_partial(partial, ea - (exps[cur] - bias))
                    partial = 0
                    crossings += 1
                cur = grp
                partial += codes[idx]
                assert abs(partial) <= _INT32_MAX
            if cur is not None:
                acc += bfp_align_partial(partial, ea - (exps[cur] - bias))
            assert _INT32_MIN <= acc <= _INT32_MAX, "avgpool1d_bfp_raw_ref: acc left int32"
            mant.append(acc)
    out_exps = [e - log2k for e in e_acc]
    if self_check:
        assert crossings >= 1, "avgpool1d_bfp_raw_ref: no window crosses a group boundary"
        assert geom["dilation"] > 1 or geom["stride"] > 1, (
            "avgpool1d_bfp_raw_ref: consecutive windows cannot tell a per-element group "
            "lookup from a run precompute -- use stride or dilation")
        collapsed = avgpool1d_bfp_raw_ref(codes, [exps[0]], {**qc, "group_size": 0}, batch,
                                          channels, geom, raw_group_size, self_check=False)
        assert (collapsed["mant"], collapsed["exps"]) != (mant, out_exps), (
            "avgpool1d_bfp_raw_ref: per-tensor collapse is indistinguishable")
        assert any(v != 0 for v in mant), "avgpool1d_bfp_raw_ref: all-zero output"
    return dict(mant=mant, exps=out_exps)


def bfp_reblock_raw_half_away_ref(mant, raw_exps, raw_group_size, mantissa_bits, exponent_bits):
    """conversionMatrix[BFP_RAW][BFP] under HALF_AWAY, from the section 13 rule
    (exact rationals, not the C bit form): per group the smallest integer s
    with absmax <= qMax * 2^s, stored = rawE + s + bias clamped (D6) to
    [0, min(2^e - 1, bias + 127)], zero group -> stored = bias and codes 0;
    codes = half-away(mant * 2^-(stored - bias - rawE)) clamped to
    [-2^(m-1), qMax]. Returns (codes, stored exponents)."""
    q_max = 2 ** (mantissa_bits - 1) - 1
    bias = 2 ** (exponent_bits - 1) - 1
    cap = min(2 ** exponent_bits - 1, bias + 127)
    n = len(mant)
    gsz = n if raw_group_size == 0 else raw_group_size
    codes, stored_all = [], []
    for t in range(n // gsz):
        block = mant[t * gsz:(t + 1) * gsz]
        a = max(abs(v) for v in block)
        if a == 0:
            stored_all.append(bias)
            codes.extend([0] * gsz)
            continue
        s = -64
        while Fraction(a) > Fraction(q_max) * Fraction(2) ** s:
            s += 1
        stored = min(max(raw_exps[t] + s + bias, 0), cap)
        stored_all.append(stored)
        k = stored - bias - raw_exps[t]
        for v in block:
            x = Fraction(v) * Fraction(2) ** (-k)
            q = math.floor(abs(x) + Fraction(1, 2))
            c = -q if v < 0 else q
            codes.append(min(max(c, -(q_max + 1)), q_max))
    return codes, stored_all


def avgpool1d_bfp_backward_ref(gy_codes, gy_exps, gy_qc, batch, channels, geom,
                               self_check=True):
    """AvgPool1d ARITH_BFP dx reference (R-P4 backward): each output cell's
    contribution is its EXACT dequant (code * 2^(E-bias), a lossless float32
    multiply by a power of two) divided by K in float32, then scattered `+=`
    into every valid window member. Contributions accumulate DIRECTLY in the
    FLOAT32 raw -- there are no int32 partial sums across scattered writes, so
    the backward carries NO sum-headroom guard (unlike the forward). The C
    kernel memsets the funnel's uninitialized Phase-2 scratch first; this
    reference starts from zeros for the same reason. Loop order (b, c, outPos,
    then window members) mirrors the C exactly, because float32 addition is
    not associative. Returns [batch*channels*input_length] floats."""
    bias = 2 ** (gy_qc["exponent_bits"] - 1) - 1
    length = geom["input_length"]
    k = np.float32(geom["kernel_size"])
    gx = [np.float32(0.0)] * (batch * channels * length)
    hits = [0] * (batch * channels * length)
    for b in range(batch):
        for c in range(channels):
            base = (b * channels + c) * length
            for o in range(geom["out_len"]):
                first, count = window_slice_1d(geom, o)
                out_idx = (b * channels + c) * geom["out_len"] + o
                g = _bfp_group_of(out_idx, gy_qc["group_size"])
                contribution = np.float32(
                    np.float32(np.ldexp(np.float32(gy_codes[out_idx]),
                                        np.int32(gy_exps[g] - bias))) / k)
                for i in range(count):
                    idx = base + first + i * geom["dilation"]
                    gx[idx] = np.float32(gx[idx] + contribution)
                    hits[idx] += 1
    collisions = sum(1 for h in hits if h >= 2)
    out = [float(v) for v in gx]
    if self_check:
        assert collisions >= 1, (
            "avgpool1d_bfp_backward_ref: no input cell receives >= 2 contributions -- "
            "the memset + accumulating scatter is unexercised")
        assert any(v != 0.0 for v in out), "avgpool1d_bfp_backward_ref: all-zero dx"
        collapsed = avgpool1d_bfp_backward_ref(gy_codes, [gy_exps[0]],
                                               {**gy_qc, "group_size": 0}, batch, channels,
                                               geom, self_check=False)
        assert collapsed != out, (
            "avgpool1d_bfp_backward_ref: per-tensor collapse is indistinguishable -- "
            "fixture is vacuous against group-structure bugs")
    return out


def adaptive_window_1d(input_length, output_length, out_pos):
    """adaptiveWindow1dAt's twin (AdaptiveWindow1d.c): start = floor(o*L/O),
    end = ceil((o+1)*L/O), count = end - start (>= 1 for o < O)."""
    start = (out_pos * input_length) // output_length
    end = ((out_pos + 1) * input_length + output_length - 1) // output_length
    return start, end - start


def adaptiveavgpool1d_bfp_forward_ref(codes, exps, qc, batch, channels, input_length,
                                      output_length, self_check=True):
    """AdaptiveAvgPool1d ARITH_BFP forward reference: bfp_window_sum_ref over
    each adaptive window, then a float32 divide by THAT window's own count.
    The SYM arm's rounded integer division (roundedDivHalfAwayInt32) has no
    role here -- the BFP raw intermediate is FLOAT32 (BFP D7), so the exact float
    divide is both simpler and more accurate. Self-checks: >= 2 DIFFERENT
    window counts (the per-window divide is load-bearing), >= 1 group
    crossing, per-tensor collapse differs, >= 1 nonzero output."""
    out = []
    counts = set()
    crossings_total = 0
    for b in range(batch):
        for c in range(channels):
            base = (b * channels + c) * input_length
            for o in range(output_length):
                start, count = adaptive_window_1d(input_length, output_length, o)
                counts.add(count)
                idxs = [base + start + i for i in range(count)]
                acc, crossings = bfp_window_sum_ref(codes, exps, qc, idxs)
                crossings_total += crossings
                out.append(float(np.float32(acc / np.float32(count))))
    if self_check:
        assert len(counts) >= 2, (
            "adaptiveavgpool1d_bfp_forward_ref: every window has the same count -- the "
            "per-window divide is indistinguishable from a constant K; pick L % O != 0")
        assert crossings_total >= 1, (
            "adaptiveavgpool1d_bfp_forward_ref: no window crosses a group boundary")
        collapsed = adaptiveavgpool1d_bfp_forward_ref(codes, [exps[0]],
                                                      {**qc, "group_size": 0}, batch,
                                                      channels, input_length, output_length,
                                                      self_check=False)
        assert collapsed != out, (
            "adaptiveavgpool1d_bfp_forward_ref: per-tensor collapse is indistinguishable")
        assert any(v != 0.0 for v in out), "adaptiveavgpool1d_bfp_forward_ref: all-zero output"
    return out


def adaptiveavgpool1d_bfp_backward_ref(gy_codes, gy_exps, gy_qc, batch, channels,
                                       input_length, output_length, self_check=True):
    """AdaptiveAvgPool1d ARITH_BFP dx reference: contribution = exact dequant
    of the output cell divided by ITS window's count (float32), scattered `+=`
    into every window member. Same no-int32-partials / no-headroom-guard
    argument as avgpool1d_bfp_backward_ref."""
    bias = 2 ** (gy_qc["exponent_bits"] - 1) - 1
    gx = [np.float32(0.0)] * (batch * channels * input_length)
    hits = [0] * (batch * channels * input_length)
    for b in range(batch):
        for c in range(channels):
            base = (b * channels + c) * input_length
            for o in range(output_length):
                start, count = adaptive_window_1d(input_length, output_length, o)
                out_idx = (b * channels + c) * output_length + o
                g = _bfp_group_of(out_idx, gy_qc["group_size"])
                contribution = np.float32(
                    np.float32(np.ldexp(np.float32(gy_codes[out_idx]),
                                        np.int32(gy_exps[g] - bias))) / np.float32(count))
                for i in range(count):
                    gx[base + start + i] = np.float32(gx[base + start + i] + contribution)
                    hits[base + start + i] += 1
    out = [float(v) for v in gx]
    if self_check:
        assert any(h >= 2 for h in hits), (
            "adaptiveavgpool1d_bfp_backward_ref: no input cell receives >= 2 contributions")
        assert any(v != 0.0 for v in out), "adaptiveavgpool1d_bfp_backward_ref: all-zero dx"
        collapsed = adaptiveavgpool1d_bfp_backward_ref(gy_codes, [gy_exps[0]],
                                                       {**gy_qc, "group_size": 0}, batch,
                                                       channels, input_length, output_length,
                                                       self_check=False)
        assert collapsed != out, (
            "adaptiveavgpool1d_bfp_backward_ref: per-tensor collapse is indistinguishable")
    return out


def maxpool1d_bfp_forward_ref(codes, exps, qc, batch, channels, geom, self_check=True):
    """MaxPool1d ARITH_BFP forward reference (R-P4): candidates are compared as
    DEQUANTIZED float32 values -- ldexp(mantissa, E - bias), which is exact --
    because raw mantissas are NOT comparable across groups: a smaller code in a
    larger-exponent block can be the true maximum. The argmax auxOut keeps its
    own INT32 storage (the funnel NEVER converts auxOut) and the -1 empty-window
    sentinel. Tie-break matches the FLOAT32 arm exactly: strict >, seeded at
    -inf, first occurrence wins. No headroom guard: there is no summation.
    The integer kernel aligns winners to (max nonzero winner E) - 15 in a
    per-tensor raw, so the exact winner values below are ITS result only while
    every nonzero winner sits within 15 binades of the top -- asserted here.
    Returns (values, argmax_input_indices)."""
    bias = 2 ** (qc["exponent_bits"] - 1) - 1
    values, argmax = [], []
    value_vs_mantissa_disagreements = 0
    max_groups_crossed = 0
    for b in range(batch):
        for c in range(channels):
            base = (b * channels + c) * geom["input_length"]
            for o in range(geom["out_len"]):
                first, count = window_slice_1d(geom, o)
                best_val = np.float32(-np.inf)
                best_idx = -1
                best_mant, best_mant_idx = None, -1
                groups = set()
                for i in range(count):
                    in_idx = first + i * geom["dilation"]
                    storage = base + in_idx
                    g = _bfp_group_of(storage, qc["group_size"])
                    groups.add(g)
                    v = np.float32(np.ldexp(np.float32(codes[storage]),
                                            np.int32(exps[g] - bias)))
                    if v > best_val:
                        best_val = v
                        best_idx = in_idx
                    if best_mant is None or codes[storage] > best_mant:
                        best_mant = codes[storage]
                        best_mant_idx = in_idx
                max_groups_crossed = max(max_groups_crossed, len(groups))
                if best_idx != best_mant_idx:
                    value_vs_mantissa_disagreements += 1
                if count > 0:
                    values.append(float(best_val))
                    argmax.append(int(best_idx))
                else:
                    values.append(0.0)
                    argmax.append(-1)
    win_exps = [math.frexp(v)[1] for v in values if v != 0.0]
    assert not win_exps or max(win_exps) - min(win_exps) <= 15 - qc["mantissa_bits"], (
        "maxpool1d_bfp_forward_ref: nonzero winners spread beyond 15 binades -- the "
        "integer kernel rounds the low ones; use an integer mirror for such a fixture")
    if self_check:
        assert value_vs_mantissa_disagreements >= 1, (
            "maxpool1d_bfp_forward_ref: the dequant-value winner never differs from the "
            "raw-mantissa winner -- a kernel that compares MANTISSAS (the SYM arm's free "
            "ride) would be indistinguishable; give one group a much larger exponent and "
            "put a small code there against a big code in a small-exponent group")
        assert max_groups_crossed >= 2, (
            "maxpool1d_bfp_forward_ref: no window spans >= 2 groups -- exponent-aware "
            "comparison is unexercised")
        coll_v, coll_a = maxpool1d_bfp_forward_ref(codes, [exps[0]], {**qc, "group_size": 0},
                                                   batch, channels, geom, self_check=False)
        assert (coll_v, coll_a) != (values, argmax), (
            "maxpool1d_bfp_forward_ref: per-tensor collapse is indistinguishable")
        assert any(v != 0.0 for v in values), "maxpool1d_bfp_forward_ref: all-zero output"
    return values, argmax


def maxpool1d_bfp_backward_ref(gy_codes, gy_exps, gy_qc, argmax, batch, channels,
                               input_length, output_length, self_check=True):
    """MaxPool1d ARITH_BFP dx reference (R-P4 backward): route each output
    cell's EXACT dequant to the input position the forward recorded in argmax,
    accumulating `+=` in float32 (an input cell can be the argmax of several
    overlapping windows). No divide (unlike AvgPool) and no int32 partials, so
    no sum-headroom guard. The -1 sentinel means "empty window, no gradient
    flows" and is skipped. `argmax` is the forward gold's array, so the two
    fixtures cannot drift apart."""
    bias = 2 ** (gy_qc["exponent_bits"] - 1) - 1
    gx = [np.float32(0.0)] * (batch * channels * input_length)
    hits = [0] * (batch * channels * input_length)
    for b in range(batch):
        for c in range(channels):
            base = (b * channels + c) * input_length
            for o in range(output_length):
                out_idx = (b * channels + c) * output_length + o
                in_idx = argmax[out_idx]
                if in_idx < 0:
                    continue
                g = _bfp_group_of(out_idx, gy_qc["group_size"])
                contribution = np.float32(np.ldexp(np.float32(gy_codes[out_idx]),
                                                   np.int32(gy_exps[g] - bias)))
                gx[base + in_idx] = np.float32(gx[base + in_idx] + contribution)
                hits[base + in_idx] += 1
    out = [float(v) for v in gx]
    if self_check:
        assert any(h >= 2 for h in hits), (
            "maxpool1d_bfp_backward_ref: no input cell is the argmax of >= 2 windows -- "
            "the memset + accumulating scatter is unexercised; use overlapping windows")
        assert any(v == 0.0 for v in out), (
            "maxpool1d_bfp_backward_ref: every input cell receives gradient -- the "
            "SELECT semantics (only argmax positions get gradient) are unobservable")
        assert any(v != 0.0 for v in out), "maxpool1d_bfp_backward_ref: all-zero dx"
        collapsed = maxpool1d_bfp_backward_ref(gy_codes, [gy_exps[0]],
                                               {**gy_qc, "group_size": 0}, argmax, batch,
                                               channels, input_length, output_length,
                                               self_check=False)
        assert collapsed != out, (
            "maxpool1d_bfp_backward_ref: per-tensor collapse is indistinguishable")
    return out
