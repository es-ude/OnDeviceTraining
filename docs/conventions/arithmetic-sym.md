# Arithmetic & SYM_INT32 kernels

Conventions for the integer-math path: `src/arithmetic/**` and the SYM kernels of
`src/layer/{Conv1d,Conv1dTransposed,Linear,LayerNorm}*`.

## SYM_INT32 seed-rescale + the #189 guard

A SYM_INT32 parameter that must enter an integer accumulator at a *different*
scale — the forward bias seed (Matmul today; Conv when #45 lands) and the
LayerNorm affine beta seed — is converted via `rescaleIntoAccumulatorScale`
(`src/arithmetic/Rounding.c`): `seed = round(param_q * param_scale /
accumulator_scale)`. The `float -> int32` cast is data-dependent and is UB on
overflow (#189); the helper guards it NaN-robustly (`!(x <= T)`, reserving one
worst-case int16 product `32768*32767` of headroom) in every build. All seed-rescale sites route through this one helper.

This refold is deliberate, not a wart: it holds the real-valued bias **constant**
under ODT's dynamic per-input activation scaling. A fixed integer added raw
(`seed = b_int`, ignoring the bias scale) would apply the bias at
`s_acc / s_bias` of its value (≈0.01-0.05% on real layers — effectively deleting
it) and make it co-scale with input magnitude; the refold recomputes the seed
each forward (`∝ 1/s_acc`) so the bias stays a constant offset. The bias stays
SYM_INT32 (never a float master — the optimizer is single-dtype); a wide
raw-integer bias (qMaxBits=32, scale=1) would need a structurally different
scheme and is out of scope.

## Rounding modes, the SYM_INT32 grid, encode and requant

**Rounding modes** (`src/arithmetic/include/Rounding.h`, `roundByMode`; the BFP doc
uses the same three). `HALF_AWAY` is `roundHalfAway` = C `round()` on the float:
nearest integer, an exact `.5` goes away from zero (`round(-2.5) = -3`), result
converted to `int32_t`. `SR_HALF_AWAY` is stochastic rounding (Connolly, Higham & Mary, SIAM J. Sci.
Comput. 43(1), 2021) with ONE law, stated here and in `Rounding.h`: **lift iff
`u < frac`**. `t = (int32_t)input` (truncation), `f = input - t` (exact), then
`f < 0 ? t - (u < -f) : t + (u < f)`, float32 only, `u` on the `2^-24` grid.
The up-probability is the fractional part, as for `floor(x + u)`, for
`|x| >= 0.5`; below that it differs from `floor(x + u)` by at most one draw
(`2^-24`). The sum `x + u` is never formed (a float32 add would round up across
the next integer for `u > 1 - ulp/2`, `2^-14` at 2047, `1/2` on `[2^23, 2^24)`,
a magnitude-growing upward bias), so an exact integer (`f == 0`) never moves.
It is odd per draw: `SR(-x) = -SR(x)` for the same `u`.
The implementation decides in integers on the float's bits: with `k` = the top
24 bits of the op stream's next `rngNextU32` draw, `u = k / 2^24`, so
`u < |f|` holds exactly iff `k < ceil(|f| * 2^24)`; that ceiling is computed
from the mantissa (uint32, no int64), and a negative `x` gives `-(|t| + lift)`.
The result is bit-identical to the float form above, with no float operation
(on M0+ soft-float this removes the six library calls of the float form:
`ui2f`, `fmul`, `f2iz`, `i2f`, `fsub`, `fcmplt`). Exactly one draw per call,
whatever `x` is; the domain is finite `x` in `[-2^31, 2^31)`. `u` is in
`[0, 1 - 2^-24]` (never 1, `0` possible). An `input` that is already an integer `k`
rounds to `k` for every `u`, for `k` of either sign (#510). Consequently an
exactly representable saturated value (`qMax` or `qMin` after the float clamp)
never moves under SR; the integer clamps after SR emit sites are defensive
there and remain needed where the float grid bound is inexact (wide SYM grids,
`q >= 25`). `SR_HALF_AWAY` without a stream aborts.
`HALF_EVEN` is `roundHalfEven`, round half to even (IEEE 754 roundTiesToEven): nearest
integer, an exact `.5` goes to the even neighbour (`2.5 -> 2`, `-1.5 -> -2`), decided on the
float's bits like SR (no FP environment, no double, same `[-2^31, 2^31)` domain). It never
draws and takes a NULL stream. The integer paths (`symMulShiftRound`, `bfpQrRound`, the
`BFP_RAW` re-block) apply the same rule to the exact remainder, so a tail below the visible
fraction bits breaks a tie in its own direction. Wire tag 2 (0 and 1 are unchanged).

**Grid.** A SYM_INT32 tensor of width `b = qMaxBits` holds int32 codes on the
full two's-complement grid `[qMin, qMax] = [-2^(b-1), 2^(b-1) - 1]` (2047 and
-2048 at int12), `value ≈ code · scale`. Every SYM_INT32 requant clamps to that
grid (`clampInt32(..., qMin, qMax)`).

- *Dynamic absmax encode* (`convertFloatTensorToSymInt32Tensor`, and the
  dynamic requant `requantSymInt32Tensor` behind
  `conversionMatrix[SYM_INT32][SYM_INT32]`): `scale = CEIL15(absMax / qMax)`
  (the canonical fit, see "Stored scales are canonical dyadic values" below;
  the requant fits it from the integer codes, `CEIL15(inScale · max|code| /
  qMax)`), `code = clampInt32(roundByMode(x / scale), qMin, qMax)`; requant
  evaluates `(float)code · (inScale / scale)` instead of `x / scale`. An
  all-zero tensor (`absMax == 0`) gets `scale = 1.0`; under `HALF_AWAY` its
  codes are all zero. Under `SR_HALF_AWAY` it is zero too (`f == 0` never
  lifts). Because the CEIL scale is at least `absMax / qMax`, `|x / scale|` is
  at most `qMax` (up to a float32 ulp). The CEIL raises the scale by less than
  `2^-14` relative (the 15-bit mantissa is `>= 2^14`), so `absMax / scale` sits
  less than `qMax · 2^-14` codes below `qMax`, i.e. less than `2^(b-15)` for
  `b = qMaxBits`. Under `HALF_AWAY` the absmax element therefore lands
  exactly on `qMax` only for `qMaxBits <= 14` (shortfall `< 0.5` code). From 15
  bits on it lands in `[qMax - 2^(b-15), qMax]`: up to 1 code short at 15 bits,
  2 at 16 (`qMaxBits = 16`, `x = 1.0` gives `32766`), 32 at 20. The relative
  error of the absmax stays below `2^-14` at every width, and every overflow
  argument needs only `<= qMax`. Under `SR_HALF_AWAY` the absmax lands on
  `floor` or `ceil` of `absMax / scale`, unbiased: for `qMaxBits <= 14` that is
  `qMax` with probability `frac(absMax / scale)` (< 1; e.g. about 0.88 for
  `1/2047`), else `qMax - 1`; wider grids reach down to `qMax - 2^(b-15)`.
  Pinned by `testConversionFloatSymInt32AbsMaxHitsQMaxUpTo14Bits` and
  `testConversionFloatSymInt32AbsMaxShortfallOnWideGrids`. `HALF_AWAY` never
  produces `qMin`; under `SR_HALF_AWAY` the result is `floor(x)` or `ceil(x)`, so `qMin`
  appears only if `x / scale` overshoots `-qMax` by that float32 ulp and
  `u` is smaller than the overshoot. Likewise an `x / scale` that overshoots
  `qMax` by an ulp can round up to `qMax + 1`; that real overshoot (not an
  artifact of the add) is what the integer clamp covers on the top side.
- *Fixed-scale requant* (`requantSymInt32TensorToScale`, #192 D1 "requant into
  a preset target scale"): the output scale must already be set and `> 0`
  (else `exit(1)`) and is stored as `NEAREST15(targetScale)` (a user-given
  scale; a canonical target is unchanged); each element is `clampInt32(roundByMode(clamp((float)code ·
  inScale / targetScale, qMin, qMax)), qMin, qMax)`, so out-of-grid values
  **saturate** to the two's-complement grid, and this is how `qMin` becomes
  reachable under `HALF_AWAY`. The float-domain clamp bounds the value fed to
  the rounding; the integer clamp after it (as at every other SYM_INT32 emit
  site) is the grid itself. Its bounds come from `symGridBoundsOrExit`
  (`SymGridBounds.h`, int32 domain, #515): from `qMaxBits = 26` on the float
  image of `2^(q-1) - 1` rounds up to `2^(q-1)`, one code past the grid, so the
  float clamp alone would let that code through. Under exact SR the integer
  clamp never moves an exactly representable `qMin`/`qMax` (#511: the old
  `round(x + u - 0.5)` formula gave `qMin - 1` at `u == 0`). The primitive is
  called directly; it is not a `conversionMatrix` cell.
- The `OUT_ACC_FIXED_SCALE` epilogue (`rescaleIntoAccumulatorScale`) does not
  clamp at all (see "Quantized gradient accumulation").

**Stored scales are canonical dyadic values** (LINQ S2). Every stored SYM,
SYM_INT32 and ASYM scale is an exact 15-bit dyadic value `m · 2^e`,
`16384 <= m <= 32767` (`DyadicScale.h`). Since LINQ S3 the fields are
`odtScale_t` (`symInt32QConfig_t.scale`, `symQConfig_t.scales`,
`asymQConfig_t.scales`); the rules below still compute in float on canonical
values, which is exact, and convert once at the field. Each site rounds ONCE
from the exact value it derives, and the codes are computed on the same value
that is stored (`ScaleCanon.h`):

| Site class | Stored scale |
|---|---|
| grid fitted to float data (absmax encode, ASYM range `(max - min) / qMax`, norm `sNorm` / `dxScale`, rsqrt) | `CEIL15(absMax / qMax)`: the float32 quotient first, then its bits rounded up to 15 |
| grid fitted to integer codes (requant diagonal, ASYM→SYM, SYM_INT32→SYM) | `CEIL15(inScale · max|code| / qMax)`, exact rational |
| product of two stored scales (GEMM / conv raw wire, Mul, weight-grad raw, norm `sNorm · gamma`) | `NEAREST15(s_a · s_b)` of the exact mantissa product (never the float product rounded again); the bias seed is refolded onto this stored value |
| grouped rescaled accumulator `sAcc` | `CEIL15(aScale · maxScale)`, so every group factor stays `<= 1` (the guard's proof) |
| stored scale over an integer (optimizer mean `1/B`, avg-pool `1/K`) | `NEAREST15(s · 1 / n)`, exact ratio |
| stored scale times a coefficient (Dropout `1/(1-p)`, optimizer factor) | `NEAREST15(s · NEAREST15(c))`; `p = 0` gives exactly `s` |
| quotient of two stored scales (Div) | `NEAREST15(s_a / s_b)`, exact |
| raw-int tensor | exactly `1.0` |
| user-given or fixed-target scale | `NEAREST15(x)` (identity on a canonical value) |
| deserialized scale | taken exactly; a non-canonical value is rejected (fail-fast), never snapped |
| copy | unchanged |

`CEIL15` / `NEAREST15` round a positive rational to 15 significant bits
(NEAREST: half up). A NEAREST15 scale is therefore within `2^-15` relative of
the exact value it rounds; a CEIL15 fit is within `2^-14` (one full 15-bit
unit, always upward). `ODT_SCALE_STRICT` (preset `unit_test_scale_strict`)
asserts canonicality at every store.

Field access goes only through the accessors: `loadCanonScale(&qc->scale)`
(latched once per op into a float local), `storeCanonScale(&qc->scale, v)`,
`odtScaleStore` / `odtScaleLoad` for an exact `odtScale_t` value such as
`ODT_SCALE_ONE`, and `copyCanonScales` for a verbatim array copy. The CI gate
`tools/check-scale-access.sh` (a step of the `c-build-and-test` job) rejects
any other read, write, alias or whole-config copy outside its allow-list
(`tools/check-scale-access.allow`, ownership sites only). The serialized
format is v9: a scale is `u16 m`, `i16 e` (little-endian); the reader accepts
only canonical values (`deserializeScale` in `Deserialize.c`).

**Staging a FLOAT32 operand under `ARITH_SYM_INT32`** (`executeOp` prologue,
`src/arithmetic/ExecuteOp.c`). Each storage type has its own route into stack
scratch, and every route declares the width of the codes it actually writes
(that declared `qMaxBits` is what the accumulator guard below sizes its proof
from):

| Stored as | Route | Scratch scale | Declared `qMaxBits` |
|---|---|---|---|
| FLOAT32 | dynamic absmax encode above, **per tensor** (one scale for the whole operand, not per sample or row), rounded by the op's `arithmetic.roundingMode` | `CEIL15(absMax / qMax)` | `ODT_SYM_OPERAND_QMAXBITS` (the `initSymInt32QConfig` default, 12) |
| SYM, per-tensor | sign-extend the packed codes (`convertSymTensorToSymInt32Tensor`) | copied | `qBits` |
| ASYM, per-tensor | `code − zp` (`convertAsymTensorToSymInt32Tensor`) | copied | `qBits + 1` (the difference spans `±(2^qBits − 1)`) |
| INT32 | raw copy, unclamped (the funnel's file-static `stageInt32Raw`, not the public cell) | 1 | 32 (full two's-complement range) — the same declaration a raw SYM kernel output carries when its static bound exceeds int32 (next paragraph); 32 is an operand / requant-source width, never a target's. The public cell `convertInt32TensorToSymInt32Tensor` instead keeps the destination's declared width (validated in [1, 31]) and aborts on any code outside `[-2^(q-1), 2^(q-1)-1]`, so a user tensor never understates its codes |
| SYM_INT32 | used in place | its own | its own |
| SYM / ASYM, grouped | unpacked in the prologue (ASYM: `code − zp[g]`); consumed by the group-aware kernels, per-group scales via their own ctx | poisoned to 1 | `qBits` (poisoned alongside the scale: the kernels take the weight's range from the ctx's code domain instead — SYM `[-2^(qBits-1), 2^(qBits-1) − 1]`, the ASYM image `±(2^qBits − 1)`; `SymGroupedWeight.h`) |

A BFP-stored operand is denied under `ARITH_SYM_INT32`.

**Raw outputs declare their width (#516).** The public SYM_INT32 producers of
raw accumulator or product codes overwrite the output's `qMaxBits` with the
*static* range of those codes, declared **exactly**: the smallest
two's-complement `w` holding `[−maxNegMag, maxPos]`, i.e. `maxPos <= 2^(w−1) − 1`
and `maxNegMag <= 2^(w−1)` (`symAccumWidthForRange`; no wasted bit — the memory
planner sizes wires from it), 32 when the range leaves 31 bits — the raw int32
range, which the guard already treats as unprovable. The two sides differ
because the codes of a declared width `q` span `[−2^(q−1), 2^(q−1) − 1]`:

- a product's positive corner `(−2^(qa−1))·(−2^(qb−1)) = 2^(qa−1)·2^(qb−1)` is
  reachable (fixed-scale requant saturation clamps to `qMin`) and one past the
  negative corner `−2^(qa−1)·(2^(qb−1) − 1)`, so a product site keeps the
  corner's bit (int12 × int12, one term → 24);
- a **value sum** adds the codes themselves — `N·(2^(q−1) − 1)` positive,
  `N·2^(q−1)` negative — not a product with a one-bit code, so the sum of one
  int12 code declares 12, of two 13;
- `N` terms multiply each side; a rescaled (grouped) site applies the slack of
  `the rescaled symAccumSiteTermLimit` on each side; the **seed's sign** picks the side it
  widens (`seedMax` on the positive, `seedMin` on the negative: a bias that only
  subtracts costs no bit on the positive side), from the kernel's actual seed
  array (`symAccumSiteSetSeeds`); the magnitude-only `symAccumSiteInit` reads
  the seed as `[−M, +M]`.

Both sides stay within the one-sided bound the guard proves, so a provable site
never declares more than 32. The sites: the matmul family and the Conv1d /
ConvT kernels (the rescaled site for the grouped twins, the bias-pass seeds for
ConvT; `symAccumResultBits`), the loss wire's value sum for the public Linear
bias-grad sum `linearCalcBiasGradsSymInt32` (the Linear weight grad and dx are
stamped by the matmul they call), one product for `mulSymInt32Tensors` (+ in
place, `symAccumCornerRange`) and `[−(2^(qa−1) + 2^(qb−1)), (2^(qa−1) − 1) +
(2^(qb−1) − 1)]` for the equal-scale branch of `addSymInt32Tensors` (int12 +
int12 → 13; these two have no accumulator and run unguarded — the stamp is a
declaration, and an elementwise product with `qa + qb > 32` is signed-overflow
undefined behaviour, documented rather than guarded). A consumer that reads the raw wire as an
operand therefore proves its own budget from the real width, not from the
operand default — the silent-wrap chain of #516. The Conv1d / ConvT
weight-grad scatter and bias-grad sum are file-static funnel kernels: their
raw wire is seen only by the ACC epilogue, which reads the intermediate's
scale and the target's width and never the raw width, so they set `scale`
only and the scratch keeps its init width. The `<= 31` ceiling is a
requant-**target** / clone rule, not a wire rule: `symGridBoundsOrExit`
enforces it at every `TensorConversion.c` SYM target site and
`initSymInt32QConfigWithQMaxBits` (under `getQLike`) at the clone, while a
32-wide raw wire is a valid operand and requant *source* (a requant reads only
the source's scale and the target's width). Requantize a raw output into a
`<= 31`-bit tensor before cloning it or requantizing into it.

## Conv1d / Conv1dTransposed SYM_INT32 (#45)

Two integer sliding-window cores live in `src/arithmetic/`, siblings of the
FLOAT kernels with identical loop nest + `SlidingWindow1d` geometry:

- `conv1dKernelSymInt32` — gather forward; Conv1d forward, and Conv1dTransposed's
  `dx` adjoint in PR3.
- `convTranspose1dKernelSymInt32` — scatter forward; Conv1d's `dx` adjoint, and
  Conv1dTransposed's forward in PR3.

Both emit **raw accumulator-range int32 mantissas** at output scale `s_in·s_w`
(NOT range-restored) and declare the static accumulator width in `qMaxBits`
("Raw outputs declare their width" above) — that's the *kernel's* contract. The
`executeOp` epilogue
restores operand width at the **producer**, on every migrated path (forward
AND backward: Linear/Conv1d/Conv1dTransposed/LayerNorm forward; the dx wire;
the Quantization layer itself — `OUT_WRITE` routes SYM→SYM through the
conversionMatrix diagonal). A chained Quantization layer after a SYM producer
is therefore **optional**, not required (`validateModelQuantization`'s old
"next layer must be QUANTIZATION" rule is retired, PR1b.2 D3) — but
"optional" does not mean "harmless to add anyway". The precise anti-pattern:
**a Quant node with an IDENTICAL config directly consuming a funnel-restored
producer wire** repeats the exact restoration the producer epilogue just
did — under HALF_AWAY this is a redundant no-op computation; under SR it
re-draws stochastic jitter, i.e. pure noise. Three uses of a following
Quant/requant node stay legitimate single-requants, not double-requants:
(a) **width change** `@W1 -> @W2` — though when the target width is known at
the producer, prefer declaring it directly in `outputQ` and letting the
`OUT_WRITE` epilogue requant straight to `@W2`, skipping the Quant node
entirely; (b) **same-width re-normalization after a scale-transparent
segment** (Relu/Dropout/Flatten forward are NOT funnel-routed by design —
element-wise scale-transparent ops that copy/fold the input's scale rather
than deriving a fresh one, PR1b.2 D2 —
so they can leave a tensor underfilled, e.g. Relu zeroing the absmax element;
a Quant node there is the *first* requant of that value, not a second one);
(c) **dtype changes** (SYM -> FLOAT32 etc.). There is no runtime "was this wire already
restored?" check — raw vs. restored isn't reliably detectable from the tensor
alone, and requant legitimately re-normalizes underfilled tensors, so this is
a design discipline for model authors, not an enforced invariant. Per-output-
channel bias is refolded into the product scale via `rescaleIntoAccumulatorScale`
(the #189 guarded helper); never raw-added.

Conv1d backward declares **per-op arithmetic** (`weightGradMath`, `biasGradMath`,
`propLossMath`, by-value `arithmetic_t`), like `linearBackward`, and — like
forward (above) — routes all three through the `executeOp` funnel:

- **weightGrad (SYM)** = strategy A: integer gather into the funnel's Phase-2
  intermediate (the raw row `executeOp` takes from the call's scratch region,
  below) at scale `s_loss·s_in`, then the `OUT_ACC_DYNAMIC_RESCALE`
  epilogue's `addSymInt32TensorsInplace` into the SYM grad accumulator (fresh
  absmax scale).
- **biasGrad (SYM)** = an int32 `(batch × outputLength)` accumulator per output
  channel at `s_loss`, then the accumulate epilogue: by default
  `OUT_ACC_DYNAMIC_RESCALE` (fresh absmax scale, as the weight grad); under an
  explicit `OUT_ACC_FIXED_SCALE`,
  `rescaleIntoAccumulatorScale(sum, s_loss, s_bg, mode)` at the bias-grad's
  fixed scale (the #218 scheme).
- **dx / propLoss (SYM)** = `convTranspose1dKernelSymInt32(lossGrad, weights)`
  emits the raw `s_loss·s_w` mantissa into the funnel intermediate; the
  `OUT_WRITE` epilogue then width-restores it at the producer through the
  conversionMatrix diagonal — the dx wire gets the same treatment as every
  other producer wire (above). The old #187 dtype fail-fast (produced propLoss
  tensor must be SYM) is retired: superseded by the funnel's own
  prologue/epilogue and a confirmed tautology post-#221 (zero test coverage
  exercised it).

### Operand bit-width: int12, not int16 (int32-accumulator soundness)

SYM kernels accumulate **products** of operands in an **int32** accumulator (no
int64 — hard rule). For symmetric `b`-bit operands each product is ≤ 2^(2b−2),
so an int32 accumulator (~2^31) holds only ~2^(33−2b) worst-case product terms
before signed overflow (UB):

| operand width | max product | int32 term at which overflow first occurs (two's-complement worst case) |
|---|---|---|
| int16 (qMaxBits=16) | 2^30 | 2 |
| int12 (qMaxBits=12) | 2^22 | 512 |
| int8  (qMaxBits=8)  | 2^14 | 131072 |

The number of worst-case terms that still **fit** is one less: int16 survives 1,
int12 survives **511**, int8 survives 131071 — i.e. int12 is provably sound for
reductions of length **N ≤ 511** (`512·2^22 = 2^31 > INT32_MAX`). The table uses
the full two's-complement magnitude `2^(b−1)`: the code `−2^(b−1)` IS reachable
(fixed-scale requant saturation clamps to `qMin`). When **both** operands are
absmax-encoded (`|code| ≤ 2^(b−1)−1`, e.g. every operand the funnel's absmax
requant produces) the budget is **512** int12 terms (`512·2047² < INT32_MAX`,
513 wraps).

int16×int16→int32 is **unsound for product-accumulation** (forward, dx,
weightGrad) — it overflows after ~2 full-scale terms; it is sound only for
*value* sums (biasGrad). Conv SYM therefore uses **int12 operands**
(`quantizationInitSymInt32WithBits(rm, 12)`): products ≤ 2047² ≈ 4.2e6, ~512-term
int32 headroom — ample for the batch=1 MCU regime ODT targets, matching the
low-bit×low-bit→int32 arithmetic of the Deutel FQT paper (arXiv:2407.10734) /
TFLite. The **grad accumulators stay int16** (wider accumulator, free since SYM
stores int32 regardless of qMaxBits). The **kernels are bit-width-agnostic** —
only the quantization configs change; the int32 accumulator (no int64) is kept.

**Realized framework-wide int12 default (PR-A, #227):**

- The SYM_INT32 **operand** default is int12 via the compile-time knob
  `ODT_SYM_OPERAND_QMAXBITS` (=12), set in `initSymInt32QConfig`
  (`src/tensor/include/Quantization.h`). Override per-build with
  `-DODT_SYM_OPERAND_QMAXBITS=N` (e.g. =8 for layers wider than 511).
- `matmulIntCore` (Linear forward / propLoss / weightGrad) and the LayerNorm
  **affine product** run on int12 operands by default. The product kernels
  (Matmul, Conv1d, ConvTranspose1d, both grouped twins) do **not** reject wider
  operands: they accept any declared width and the accumulator guard below
  decides per op (proven safe, exact on the checked path, or abort). LayerNorm / GroupNorm
  (`layerNormRequireSymWidth`, `groupNormRequireSymWidth`) still reject
  `qMaxBits > ODT_SYM_OPERAND_QMAXBITS`: their affine product `q·gamma_q` has no
  guarded accumulator, so the cap is its overflow argument. The Reduce / pool
  value-sum caps (`qMaxBits ≤ 16`) are untouched.
- **Grad accumulators stay int16** via `ODT_SYM_GRAD_QMAXBITS` (=16), pinned
  in `gradInitSymInt32` (`getQLike` preserves the source width). biasGrad is a
  value-sum; weightGrad is a sum of products (int32 accumulate → requantize).
  Whether grads should be stored SYM_INT32 at all is under redesign — #261.
- **SYM int32 accumulator guard (shipped).** int12 is provably sound only for
  reductions **N ≤ 511**, and every SYM int32 *product* accumulator now enforces
  it at run time (`src/arithmetic/include/SymAccumGuard.h`), in every build:
  1. *Static proof, per op:* safe iff `N_max · 2^(qa−1) · 2^(qb−1) + max|seed|
     ≤ INT32_MAX`, with `qa`/`qb` the operands' actual widths (input
     `qMaxBits`, weight `qMaxBits` or `weightGroups->qBits`) and `max|seed|` the
     op's actual bias-seed array (`INT32_MIN` counts as 2^31). The bound is
     evaluated in 64-bit with a division, so neither it nor a huge `N` wraps; a
     bound that cannot admit even one term (widths summing past 31 bits) proves
     only `N == 0`. If the proof holds the kernel runs its original loop,
     instruction for instruction.
  2. *Otherwise the same loop body runs checked:* each accumulate is a
     `__builtin_add_overflow`, and the product also goes through
     `__builtin_mul_overflow` when either width exceeds 16 (the only case where
     a single product can leave int32). A reduction the proof cannot cover but
     whose values fit (small or mixed-sign codes) returns the exact result; the
     first real overflow aborts.
  3. *Abort:* `exit(1)` with a banner naming the op, N, both operand widths,
     `max|seed|` and the remedies "narrow `ODT_SYM_OPERAND_QMAXBITS` (one lever)
     or run this op under `ARITH_FLOAT32`".
  *Grouped weights carry their exact code range.* The three grouped kernels take
  the weight as a `symGroupedWeight_t` ctx (`SymGroupedWeight.h`): the group
  config plus the weight's code domain. A stored grouped SYM weight unpacks to
  two's-complement `qBits` codes, `[-2^(qBits−1), 2^(qBits−1) − 1]`; a stored
  grouped ASYM weight unpacks to the image `code − zp[g]`, `±(2^qBits − 1)` — one
  code wider on each side. The guard's proof and the declared output width both
  use that exact range (`symAccumSiteInitRanges`: a product's term range is the
  larger of its four corners, the proof reads the larger side's magnitude), so a
  true SYM weight never pays a bit it cannot use and the ASYM image is covered
  exactly; the abort banner reports each range's holding width (the image's is
  `qBits + 1`). The domain is a tag, not a per-group zero point: a declared
  width never drifts with the data a requant writes.
  *Rescaled accumulators carry float slack.* The grouped kernels add
  `round((p · s_g) / s_acc)` terms. The scale ratio is ≤ 1, but the float32
  evaluation (two roundings) can land one ulp (2^-23 relative) above `|p|`, and a
  stochastic round adds up to 1. Those accumulators (grouped Matmul / Conv1d
  rescaled accumulator, grouped ConvT scatter) therefore use the slacked bound
  `N · (mp + 1) + N · mp / 2^22 + max|seed| ≤ INT32_MAX` (`mp = 2^(qa−1) ·
  2^(qb−1)`, `the rescaled symAccumSiteTermLimit`); the raw group partials stay on the
  exact bound.
  Assumption: stored codes obey their declared width (`qMaxBits`/`qBits` is
  metadata and is not re-checked per code). Every funnel staging route declares
  the true width of the codes it writes (table above), every public raw
  producer declares the static width of the accumulator it was written under
  (the exact two's-complement width of its range, 32 = raw int32 range — "Raw
  outputs declare their width" above;
  the file-static Conv1d / ConvT grad kernels keep the scratch width, which no
  proof reads), and the requant cells clamp to the target width, so only a
  hand-built tensor whose codes exceed its own declared width can defeat the
  proof.
  Sites: `matmulIntCore` (`N = aColumns`) and `matmulIntCoreGrouped` (raw group
  partial, bounded by `min(groupSize, N)` terms, **and** the int32 accumulator of
  rescaled partials, bounded by `N` terms plus the seed), `conv1dKernelSymInt32`
  and its grouped twin (`N = inChPerGroup·K`, both accumulators),
  `convTranspose1dKernelSymInt32` and its grouped twin (`N = inChPerGroup·K`
  contributors per output element; the post-scatter bias add is always checked),
  the Conv1d / Conv1dTransposed SYM weight-grad scatters (`N = batch ·
  outputLength` / `batch · inputLength` contributors per weight-grad element),
  and the three SYM **bias-grad value sums** (`symAccumSiteInitSum`: the same
  site with a one-bit second factor, so the proof is `N · 2^(q−1) ≤ INT32_MAX`
  over the LOSS wire's declared `qMaxBits`; Linear `N = batch`, Conv1d /
  Conv1dTransposed `N = batch · outputLength` via `checkedMulSize`). A 16-bit
  loss wire proves `N ≤ 65535`; beyond that the checked twin runs and returns
  the exact sum or aborts on the first real overflow. The checked path aborts
  on an **intermediate** overflow even when the final sum would have fit
  (`a, a, a, -a, -a` on a 31-bit wire): it checks every partial, it does not
  reason about the order. The value-sum banner names the wire width (`value
  sum of q-bit codes`) and does not advise `ODT_SYM_OPERAND_QMAXBITS`, which
  clamps operands, not a stored wire. **Not covered:** the other value-sum
  accumulators. Reduce (`reduceValidateSymOperand`, which the norm layers' sums
  go through) and the pools (`poolValidateSymValueSum`) still check `N <
  2^(32−q)` themselves. BFP kernels have their own headroom guards.
- Note: a weightGrad product's two operands are the forward input and the
  lossGrad (dx) wire, each at its own tensor's `qMaxBits` (the weight-grad
  guard reads exactly those two widths). By default both are int12: a FLOAT32
  wire is staged at `ODT_SYM_OPERAND_QMAXBITS`, and a SYM_INT32 wire carries
  the width its `outputQ`/`propLossQ` declares, int12 unless the caller asks
  for more). int16
  appears only as the width of the grad *accumulator* target
  (`ODT_SYM_GRAD_QMAXBITS`, above) or when a caller declares a 16-bit wire;
  then the static bound above shrinks (int12 x int16 proves only `N <= 31`) and
  an unprovable reduction runs checked. The accumulation scheme of the weight
  grad itself is governed by #218/#45.
- The unit-test gold suite validates the **default** int12/int16 contract
  (`ODT_SYM_OPERAND_QMAXBITS=12`, `ODT_SYM_GRAD_QMAXBITS=16`); building with a
  knob override (e.g. `-DODT_SYM_OPERAND_QMAXBITS=8`) diverges from those gold
  fixtures, which is expected and intentional.

The training loop's wire table (`src/userApi/training_loop/remat/RematWireTable.c`)
configures each dx wire (GRAD) from the **producing layer's declared backward config**
(`backwardWireQ`: reads `propLossQ` storage uniformly for every layer type —
Linear/Conv/pools/Relu/Softmax/Dropout/LayerNorm/Quantization all resolve
through the same field; Flatten and the loss seed pass through the upstream
dtype) — #221.
Uniform chains behave exactly as before. The Conv→Quant→…→MSE chain
wiring + FLOAT32-twin convergence check is PR3.

### Conv2d SYM_INT32

Conv2d has the same contract as Conv1d. It ships one kernel per op in
`Conv2dKernel.h` and `Conv2dGradKernel.h`, and the weight-grad and bias-grad
kernels are exported too. Each kernel is its Conv1d twin's loop nest with
every length loop split into (h, then w) and every tap loop split into
(kh, then kw), so at H = 1, kH = 1 the outputs, grads, scales, widths and SR
draws are Conv1d's bit for bit (`testConv2dMatchesConv1dWhenHeightIsOneSymInt32`).

The ops and their guard terms N:

- **forward**: a gather. N = (Cin/g)·kH·kW, plus the bias seed refolded onto
  `s_in·s_w`.
- **dx**: a scatter through the forward windows. N = (Cout/g)·kH·kW and there
  is no seed.
- **weightGrad**: an exact scatter at `s_in·s_loss`. N = B·Ho·Wo, at site
  `conv2dCalcWeightGradsSymInt32 (batch*outH*outW)`. This count is far larger
  than any 1D length (4096 at 64×64), so with int12 operands real feature maps
  run the checked loop.
- **biasGrad**: a value sum over `checkedMulSize(B, Ho·Wo)` codes at the loss
  scale, followed by the fixed-scale epilogue.

Grouped weights (both directions) bind to the flat
`((oc·Cin/g + ic)·kH + kh)·kW + kw` storage, which the walk visits in
increasing order. The combine and fold rules and the legacy float path for
operands wider than 16 bits are the 1D grouped kernels' (see "Grouped
backward & update" below). When the groups do not line up with a weight row,
the segment walk treats the row as (Cin/g)·kH sub-rows of kW taps. A sub-row
whose kh misses the window's valid rows contributes no tap, and a piece with
no tap takes no SR draw. The FLOAT32 and SYM_INT32 arms of the forward and
dx descriptors carry a static `groupedOperand = 2` (the weight is
`inputs[1]`); the funnel reads it only for a grouped SYM or ASYM weight, so it
is inert for an ungrouped one.

### Conv1dTransposed SYM_INT32 (PR3)

Conv1dTransposed is Conv1d's adjoint with roles swapped, so it reuses BOTH PR2
cores — no new kernels:

- **forward** = `convTranspose1dKernelSymInt32` (the scatter core; its internal
  per-channel bias-seed refold gives ConvT bias for free). Pass `outputPadding`.
- **dx / propLoss** = `conv1dKernelSymInt32` (the gather core, the VALID adjoint);
  the `OUT_WRITE` epilogue width-restores the raw mantissa at the producer,
  same as Conv1d's dx wire above — the old #187 dtype fail-fast is retired
  (superseded by the funnel, PR1b.2).
- **weightGrad** = strategy A: a scatter-style integer gather (ConvT weight layout
  `[Cin, Cout/groups, K]`, index `(ic·outChPerGroup + ocOffset)·K + k`) into the
  funnel's Phase-2 intermediate (the raw row in the call's scratch region) at scale
  `s_in·s_loss`, then the `OUT_ACC_DYNAMIC_RESCALE` epilogue's
  `addSymInt32TensorsInplace` into the SYM grad accumulator.
- **biasGrad** = the same fixed-scale refold as Conv1d (`rescaleIntoAccumulatorScale`
  over the `batch × outputLength` int32 sum).

Backward declares per-op arithmetic (`weightGradMath`/`biasGradMath`/
`propLossMath`, by-value `arithmetic_t`), like `conv1dBackward`/`linearBackward`. Operands are int12, grad
accumulators int16, accumulators int32 — no int64. Conv1dTransposed is VALID-only
(Phase 1), so the adjoint never hits a SAME/EXPLICIT padLeft.

### Arithmetic vs. storage field roles — the executeConvert funnel

As of PR1b (executeOp) and this design split, layer configs carry two conceptual
roles for their quantization fields: **arithmetic** (by-value `arithmetic_t`,
declares the compute representation `forwardMath`/`{weightGradMath, biasGradMath, propLossMath}`)
and **storage** (pointer `quantization_t *`, specifies the dtype/scale/qMaxBits of
produced wires: `outputQ`/`propLossQ`). A layer or loss op reaches the funnel through
its static `opDesc_t` (one kernel arm per arithmetic) and an `opBind_t` passed to
`executeOpDesc`, which resolves the arm into an `opSpec_t` for `executeOp`; the
optimizer, PPCA and the funnel tests build `opSpec_t` directly. The `executeOp` funnel
reads arithmetic to dispatch float vs. SYM kernels and configure intermediate scratch; it then routes
the result through `OUT_WRITE` or `OUT_ACC_*` epilogues that honor the storage config's
dtype and qMaxBits on the produced wire. When input and output dtypes differ, a
kernel-less form `executeConvert(input, target, rs)` performs the storage-to-storage
conversion for any populated `conversionMatrix` cell — including previously-aborting
paths (ASYM, BOOL, SYM width-restore), unifying the Quantization layer into a pure
conversion node (#266). This separation keeps arithmetic orthogonal to storage,
enabling per-op compute-dtype divergence (#218 knobs) without ownership complexity.

**Where the funnel's transient rows live, and how a layer's size is derived.**
- `opBind_t.scratch` (from the call's `layerExec_t.scratch`) names the region; it becomes
  `opSpec_t.scratch`. The op takes `executeOpScratchBytes` in one take before it stages
  anything (a short region exits there, naming `executeOp`), nests the ACC epilogue's rows on top
  and releases all of it before it returns. `NULL` keeps the rows on the stack, where they grow
  with the tensor (the optimizer, PPCA and direct layer calls). Who reserves a region:
  [allocation.md](allocation.md) "Scratch regions".
- `opArm_t.kernelScratch` states the bytes the arm's kernel takes from its ctx's region (the
  LayerNorm stats inside its kernels); `NULL` means none. The kernel releases its take before it
  returns, so `executeOpDescScratchBytes` = the funnel's take + max(`kernelScratch`, the ACC
  epilogue's rows). It reads shapes and configs only.
- Every layer type and loss has two hand-written sizing functions (`opForwardScratchFn_t` /
  `opBackwardScratchFn_t` in `OpTable.h`, the loss slots in `LossFunction.h`; the contract is
  their header comment): pure, headers only, exact, callable at any time, also on a layer no
  scheduler has placed. A function is built from `executeOpDescScratchBytes` on the binds its
  walk builds, from the same `opDesc_t`: the max over ops in sequence, plus any take the layer
  body holds open across them.
- The measured-vs-formula harness (`test/unit/support/ScratchCase.h`) checks each function: it
  runs real layers over a recording region across a cross product of arms and shapes, and
  asserts that the recorded peak equals the function and that sizing touched nothing.
- `opFunctions_t.measurable` marks a direction whose walk is pure (headers, views and keys
  around `executeOpDesc`, nothing else). Such a walk can be sized by running it on a measuring
  region (`odtScratchInitMeasure`: `executeOpDesc` only raises the peak and returns); a
  scheduler does that under `rematPlanSpec_t.measureScratch`, and the harness does it on every
  measurable leg. A walk that reads data or writes state outside the funnel keeps its bit clear
  and is always sized by its function; the bits are in `OpTable.c`.

**`OUT_WRITE` epilogue rounding is operation-owned (#282).** The funnel's
`OUT_WRITE` requant into a quantized target rounds by the op's
`arithmetic.roundingMode`, not the target's storage qConfig. The storage
qConfig's `roundingMode` remains as the DEFAULT the op's rounding derives from
(`arithmeticFromQuantization` copies it), so every layer that derives its
declared math from a quantization behaves exactly as before — the two modes
coincide there. Ops that need a rounding of their own overwrite the field
after deriving; the in-tree case is the optimizer (#279): a deterministic
`HALF_AWAY` write-back silently freezes any parameter whose per-step update is
sub-ULP at its fixed scale (the dead-zone; catastrophic at coarse widths —
sweep: sym4 HALF_AWAY = random-guessing from step 0), so the step functions
set `arithmetic.roundingMode = optim->writeBackRounding` on every param/state
write-back. Factories default the knob to seeded `SR_HALF_AWAY`;
`optimizerSetWriteBackRounding(optim, HALF_AWAY)` is the explicit opt-out.
The storage qConfig stays authoritative everywhere else: storage, inference
and serialization encodes, bare conversions (`executeConvert`/`convertTensor`
— a conversion node's rounding IS a storage encode), and the `OUT_ACC_*`
epilogues (accumulate is a read-modify-write under the accumulator's own
storage grid, whose rounding is part of the grid discipline like scale, PR1b.2 D4 —
grad-ACC callers also derive their declared math from the backward WIRE
quantization, not the grad-storage config, so operation-owning ACC would
silently re-route existing grad rounding). The tensor's own qConfig is never
left mutated by an op.

### Validator retirement (PR1b.2)

`ModelValidationApi.c`'s `isAccumulatorRangeSymProducer` + `validateModelQuantization`'s
"a SYM accumulator-range producer (LINEAR/LAYERNORM/CONV1D/CONV1D_TRANSPOSED) not in
the last position must be followed by a QUANTIZATION layer" rule is **retired**: once
every producer's forward restores width at its own wire (above), there is nothing left
for that rule to catch — a following Quant layer is optional, and forcing one directly
after a producer is the double-requant anti-pattern, not a requirement. `validateModelQuantization`
stays as the model-wide validation entry point for future rules; today it only guards
the model array shape (non-NULL model/elements).

### SYM training chains

The training loop allocates each dx-wire buffer from the **producing layer's
declared backward config** (`backwardWireQ`: `propLossQ` storage uniformly for
every layer type — Linear/Conv/pools/Relu/Softmax/Dropout/LayerNorm/Quantization
all resolve through the same field; Flatten and the loss seed pass through the
upstream dtype) — #221. Uniform chains behave exactly as before: a
uniformly-SYM chain (every layer's `forwardMath` declaring `ARITH_SYM_INT32`)
keeps every layer's `propLossQ` match consistent — each producer's
`OUT_WRITE` epilogue (above) width-restores its own dx wire independently,
so the chain stays consistent without the retired #187 cross-layer guard.
As of PR1c, grad *tensor* dtype is decoupled from this: the factory's
grad-storage default is `FLOAT32` regardless of how uniformly SYM the
chain's forward/propLoss path is; a uniform-SYM chain only gets `SYM_INT32`
parameter grads if each layer's `weightGradStorage`/`biasGradStorage` knob is
set explicitly. SYM-trainable conv layers are built via the low-level
`initConv1dTransposedConfigWithWeightsAndBias` with SYM `parameter_t`s (the
high-level factory's KAIMING/uniform init still requires FLOAT32-native
weight/bias storage; grad storage there is a hard-pinned FLOAT32 default too,
overridable by the same knob, #261).
`Conv1dTransposed → Quant → MSE` trains under
`calculateGradsSequential` + `sgdStepM(SYM_INT32)`.

## Pooling SYM_INT32 (#205)

All three pooling layers (MaxPool1d / AvgPool1d / AdaptiveAvgPool1d) carry
funnel-routed `ARITH_SYM_INT32` arms, forward AND backward (dx via `OUT_WRITE`,
Conv1d-dx precedent). The kernels are **integer-exact** — no products, so the
no-int64 rule is trivially satisfied — and differ only in how the divisor is
handled:

- **MaxPool1d** — pure mantissa select: argmax over int32 mantissas IS argmax
  over values (scale > 0 preserves order); the scale is copied to the raw
  intermediate (ReLU idiom). Tie-break matches the FLOAT32 arm (strict `>`,
  first occurrence wins), but ties live in the QUANTIZED domain: inputs that
  quantize to the same mantissa tie here even when their float values differ,
  so the recorded argmax may deviate from float argmax within quantization
  noise — documented semantics, pinned by an argmax-gold tie fixture.
  Backward scatters loss-grad mantissas to the argmax positions (scale copy).
- **AvgPool1d** — constant divisor K: exact scale fold `s_out = s_in / K`
  (Dropout idiom), mantissas carry the raw window sum. Zero kernel rounding;
  `count_include_pad=true` falls out for free (padded positions add 0 to the
  sum, the fold keeps the divisor at K). Backward is the transpose with the
  same fold (`s_dx = s_gy / K`). The raw wire is accumulator-range (bounded
  by K·qMax — plain sums, no headroom concern for realistic K).
- **AdaptiveAvgPool1d** — per-window element count varies, so no single fold
  exists: rounded INTEGER division of the mantissa sum
  (`roundedDivHalfAwayInt32`, half-away-from-zero = `roundByMode(HALF_AWAY)`
  semantics without leaving the integer domain), scale unchanged. At most
  0.5 LSB error per element — standard fixed-point practice, not homegrown
  numerics. Backward divides the loss-grad mantissa per window and scatters.

Every arm's producer output is width-restored by the `OUT_WRITE` epilogue
(SYM→SYM conversionMatrix diagonal) like all funnel SYM paths. Gold values are
emulated bit-exactly in the pool generators (`generate_expected_*_pool_1d.py`,
shared int12 helpers + `windowSlice1dAt` emulation in
`test/unit/goldgen/sym_gold.py`); the only C-vs-emulation tolerance is the
restore's float32 expression-order ULP (mantissa ±1, scale rel 1e-4).

The summing arms carry the same **value-sum guard** as every other value-sum
path in-tree (`poolValidateSymValueSum`, per-file like the Reduce/LayerNorm
validators): operand `qMaxBits` in [1,16] AND worst-case summed terms
`< 2^(32-qMaxBits)`, checked against K (AvgPool forward), `ceil(L/O)+1`
(AdaptiveAvgPool forward), and the covering-window count `(effK-1)/stride+1`
resp. `ceil(O/L)+1` for the backward scatters (MaxPool's scatter shares the
AvgPool bound: an argmax hit implies window membership). At the int12 operand
default these bounds are unreachable; they exist for the legal wider-wire
configs (`quantizationInitSymInt32WithBits` allows up to 31 bits, where even a
2-term window sum overflows int32). Death-tested per call site.

## ReLU6 SYM_INT32: the ceiling on the input grid

`RELU6` stays outside the funnel like Relu and keeps the input scale, but its
ceiling is not scale-free: the value 6 has to become a code on the input's
grid. Once per call, from the forward input's run-time scale `s`:
`c6 = min(roundHalfAway(6 / s), INT32_MAX)`. The quotient saturates in float
before the int32 conversion, so a tiny `s` cannot overflow it. The float
division runs once per call, never per element.

- **Forward:** `clamp(code, 0, c6)`; the output keeps the scale `s`.
- **Backward:** dy codes pass iff `0 < x_code < c6` (zero at both edges, as
  PyTorch's `hardtanh_backward`); dx takes dy's scale. `c6` comes from the
  forward input's scale, never from dy's.

This is fake-quant ReLU6 on the input grid. When 6 is off the grid, the
effective ceiling is `c6·s`, within `s/2` of 6 (`s = 0.3125`: `c6 = 19`,
ceiling 5.9375). When `c6` exceeds the wire's qMax, the ceiling never fires and
the layer acts as Relu. It copies codes verbatim, so it joins the
transparent-copy width rule (`requireTransparentCopyWidth`, named "Relu6").

## Packed SYM and ASYM wires in the out-of-funnel layers

Relu, ReLU6, Dropout and Flatten stay outside the funnel on packed wires too.
Under `ARITH_SYM_INT32` they read the whole SYM class (SYM_INT32, packed SYM,
ASYM) as codes, chunk by chunk (`ODT_CONVERSION_CHUNK_ELEMS`, through
`CodeWire.h`: `unpackSignExtend` / `unpackZeroExtend` in, `byteConversion`
out), so a packed wire needs no element-sized scratch and costs its packed
width. Every wire is per-tensor. Value 0 is code `z`: the ASYM zero point, 0
for SYM_INT32 and SYM.

- **SYM (packed):** the SYM_INT32 rule, code for code, scale copied. A
  SYM_INT32 wire and a packed SYM wire pair freely (both have `z = 0`).
- **ASYM:** codes keep their zero point, so an ASYM wire pairs only with an
  ASYM wire (refused per call, and at setup by `requireTransparentCopyWidth`).
  - Relu clamps at `z`; its backward passes dy iff `x_code > z_x`.
  - ReLU6 clamps to `[z, z + c6]`, `c6 = roundHalfAway(6/s)` as above, and
    `z + c6` saturates at the top code `2^qBits - 1` (then the ceiling never
    fires). The backward passes dy iff `0 < x_code - z_x < c6`, on the
    *forward input's* codes, so the top code passes when the ceiling is above
    the range.
  - Dropout writes `z` for a dropped element and keeps the kept codes; the
    `1/(1-p)` factor folds into the scale exactly as the SYM_INT32 path
    (`canonCoeffScale`); the zero point is unchanged.
  - A masked gradient element is dy's own zero code, not 0 and not the forward
    input's `z`; dx takes dy's scale and zero point.
- **Flatten** copies bytes: both wires need one dtype, a packed pair one width.
- **Width:** a packed write keeps the low `qBits`, so the destination must be
  declared at least as wide as the source; `requireTransparentCopyWidth`
  compares SYM_INT32 `qMaxBits` and SYM / ASYM `qBits` at setup.
- **Arithmetic slot:** `arithmeticFromQuantization` maps SYM / ASYM to
  `ARITH_FLOAT32`, which reads FLOAT32 wires only. The Dropout, Relu and
  ReLU6 factories map a slot whose wire is packed to `ARITH_SYM_INT32`
  themselves (Relu and ReLU6 per slot: `forwardMath` from `outputQ`,
  `propLossMath` from `propLossQ`).
- **dx carries dy's config** in all four layers (remat D63): the backward
  ignores `propLossMath`; Relu and ReLU6 read the mask from the forward input
  in its own dtype and write dy (or dy's zero) in dy's dtype, Dropout masks
  and scales in dy's dtype, Flatten copies. So packed activations train with
  FLOAT32 gradients, and a FLOAT32 head behind a packed backbone passes a
  FLOAT32 gradient through the Flatten.

## ADD SYM_INT32: both inputs on one power-of-two scale

The residual merge (`addSymInt32Kernel`, `AddLayer.c`) sums two codes with
different scales in int32 only.

- **Fold:** `F = ODT_GROUP_FOLD_FRAC_BITS_MAX` (8) and
  `A = 2^(⌈log2 max(s0, s1)⌉ − F)`, a canonical power of two. Each code folds
  once, `x_i' = symMulShiftRound(x_i, m_i, ⌈log2 max⌉ − F − e_i, mode, rs)`,
  which is `x_i · s_i / A` rounded by the op's mode. `s_i <= 2^⌈log2 max⌉` makes
  `|x_i'| <= |x_i| · 2^F`, and the shift is at least `14 − F > 0`.
- **Raw:** `x0' + x1'` at scale `A`, `qMaxBits = max(b0, b1) + F + 1`. The
  `OUT_WRITE` epilogue requantizes it onto the declared wire.
- **Limits:** an input wider than 16 bits, or an `A` outside the canonical
  exponent range, exits. Under SR each input draws once per element, input 0
  first.
- **Error:** each fold rounds by at most `A / 2` (HALF_AWAY), so the raw is
  off by at most `A <= 2^(1−F) · max(s0, s1)`, i.e. 1/128 of one code of the
  coarser input, before the epilogue's own requant. Fine-input codes that fold
  below `A / 2` vanish: the coarse input dominates the sum.
- **Anchor:** TFLite's integer ADD (`tensorflow/lite/kernels/add.cc`,
  `reference/add.h`): both inputs rescaled onto one shared scale derived from
  `2 · max(s0, s1)`, added in int32, requantized once. The multiplier form is
  `M = M0 · 2^-n` of Jacob et al., CVPR 2018, Eq. (6), the one
  `SymGroupFold.h` already uses.
- **Deviation (research, intentional):** TFLite shifts every input left by a
  fixed 20 bits (15 for int16) and applies a fixed-point multiplier
  (`MultiplyByQuantizedMultiplierSmallerThanOneExp`); it then requantizes with
  its own output multiplier. ODT uses `F = 8` extra bits and a power-of-two
  shared scale, so the fold is one `symMulShiftRound` per code and stays in
  int32 without a wide high multiply, and the output requant is the funnel's
  usual dynamic `OUT_WRITE`.

## Grouped backward & update — error analysis and path choice

Group-quantized weights (group-quant epic PR2/PR3; decision register in
`docs/conventions/tensor.md`) keep raw int32 MACs *within* a group and fold partials into the common accumulator
scale `s_acc = s_in · max_g(scales[g])` via `rescaleIntoAccumulatorScale`
(factors `scales[g]/s_wmax ≤ 1`, so combines never grow mantissas). Every
combine is one rounding of ≤ 0.5·ulp(s_acc). Per output element with C
combine-roundings: worst case |err| ≤ 0.5·C·s_acc; under the
independent-rounding assumption RMS ≈ 0.5·√C·s_acc. This entire analysis
applies UNCHANGED to grouped **ASYM** weights (PR4): the funnel's per-group
zp shift (`mantissa = code − zp[g]`) is exact, so an ASYM grouped operand
presents the identical signed-mantissa image at the identical per-group
scales — the kernels, s_acc, and every bound below are dtype-blind (group-quant D5).
C by path:

| path | structure | C per output element |
|---|---|---|
| forward gather, Linear | running group-partial, float rescale into s_acc | groups crossed by the reduction; per-channel = **1** |
| forward gather, Conv1d (and ConvT1d dx, the same kernel in the adjoint role) | running group-partial; each run's raw int32 partial combined once by an integer multiply-shift, `round(partial·m_g·2^-(E−e_g+15−F))`, at the exact accumulator scale `A = {in.m, in.e+E+15−F}` (`SymGroupFold.h`; the bias seed takes part in the F proof); inputs wider than 16 bits, no provable F ≥ 1, or A outside the canonical exponent range keep the legacy float rescale into s_acc | C = group runs per reduction (per-channel = **1**); fold: \|err\| ≤ 0.5·C·A (A ≈ s_acc·2^(1−F)); legacy: 0.5·C·s_acc |
| dx gather, Linear | running group-partial, strided orientation, float rescale | distinct groups crossed; per-channel Linear dx = **outFeatures** |
| scatter (ConvT1d forward, Conv1d dx) | per-group integer fold (scatter targets change per product — no running partial exists): each input code is folded once per group run, `x_g = round(x·m_g·2^-(E−e_g+15−F))`, then plain int32 MACs at the exact accumulator scale `A = {in.m, in.e+E+15−F}` (`SymGroupFold.h`); inputs wider than 16 bits, no provable F ≥ 1, or A outside the canonical exponent range keep the legacy per-product float rescale into s_acc | fold: \|err\| ≤ 0.5·A·Σ\|w\| over the contributing products (each fold off by ≤ 0.5 code; A ≈ s_acc·2^(1−F)); legacy: C = contributing products = (scatter-input channels)·K — ConvT1d fwd: Cin·K, Conv1d dx: **Cout**·K |

The RELATIVE error stays in the single-quantization-step class: the signal is
itself a sum of C-many O(qMax²·s_acc) terms, so √C rounding noise rides on a
√C-growing signal. This is a deliberate, documented deviation with no
literature precedent for per-group *backward* (TFLite/CMSIS have no backward;
Deutel arXiv:2407.10734 is per-tensor) — per the research-deviation rule.
When the noise matters (coarse groups, deep chains), `propLossMath =
ARITH_FLOAT32` is the exact alternative: the funnel prologue dequantizes the
grouped weight per-group (exact per element) and computes in float. The
integer path exists per group-quant D2.

**Optimizer updates on grouped params** (SGD/AdamW, PR3): the value-space
update dequantizes the param per-group in the FLOAT32 prologue, updates in
float, and the OUT_WRITE epilogue re-derives **fresh per-group absmax scales**
on every write-back (grouped `packFloatBufferAsSym`). This is Deutel's
dynamic scale re-derivation (Sec. IV-E, weights every SGD update) generalized
per-group — scales track the data every step, consistent with the dynamic
Strategy-A discipline below. A fixed-grid per-group write-back (scale held
constant, mantissa-only update) is future work if the PR5 sweep shows
scale-churn artifacts.

## Quantized gradient accumulation — known precision Open Problem

As of the quantized-gradient prerequisite (`gradInit`, 2026-06-05) a trainable
layer's parameter gradient can be stored in `param->grad->quantization`'s dtype
(grad-storage axis); the three per-op fields `weightGradMath`/`biasGradMath`/
`propLossMath` are the declared backward *arithmetic*.
Accumulation is the `OUT_ACC_DYNAMIC_RESCALE` epilogue mode of `executeOp` (no
longer inside kernels). For SYM_INT32 grads, the per-microbatch accumulation
delegates to the funnel's rescaling epilogue, which dequantizes both the running
grad and the new microbatch grad to float, adds, and re-quantizes the running sum
to a new absmax-derived scale **on every microbatch**.

This is functionally correct end-to-end today, but **not** numerically ideal:

- Quantization noise compounds with the number of microbatches M.
- The running-sum absmax is pinned by the heaviest microbatch, coarsening the
  LSB for the accumulated small-gradient mass.

Preliminary characterization (internal simulation, M=100, N=64, σ=1e-3 with a
10% ×50 heavy tail — *problem characterization only, not a basis for a chosen
solution*):

| Strategy | Final rel. error vs float64 | Float-free? |
|---|---|---|
| A — dynamic-rescale (current) | ~1.5e-4, **grows with M** (2.0e-5 @ step1 → 1.7e-4 @ step100) | No |
| B — fixed-scale integer accum | ~9.9e-5 | Yes |
| C — float accum, quantize-at-read | ~2.2e-5 | No |

We deliberately ship strategy A now and do **not** adopt B/C or any homegrown
numerical scheme. The resolution path is a literature review (stochastic-rounding
accumulators, error-feedback / residual accumulation, higher-precision master
grads, block/group scaling, …) → implement or improve a **published** technique.
Tracked as a separate research task (#218). This note is intentionally public
(not buried in a private spec) so contributors hitting accuracy issues in
quantized training know this is a known, expected limitation rather than a bug.

### Three accumulation schemes in-tree (all intentional)

- **Strategy A (dynamic-rescale)** — Linear SYM weight grads and LayerNorm
  gamma/beta grads: per-microbatch `addSymInt32TensorsInplace` (dequantize
  both operands with their own scales, float-add, requantize the running sum
  to a fresh absmax scale). Not float-free.
- **Fixed-scale integer accumulation** — opt-in per layer
  (`biasGradAccMode = OUT_ACC_FIXED_SCALE`) for Linear/Conv SYM bias grads
  (`linearCalcBiasGradsSymInt32`). Every factory and config init defaults the
  bias to Strategy A instead. Under the opt-in, increments are rescaled into
  the running grad's EXISTING scale and added in integer arithmetic; the scale is never
  re-derived during accumulation. The coarser resolution (LSB pinned by the
  running scale, which inits to 1.0) is inherent to the scheme.
- **Merge accumulate** — a quantized gradient wire that a fan-out adds into
  (ADD's ACC slot, the remat SUM step; `addAccumulate`): the ADD fold above on
  `{target, src}`, integer, `OUT_WRITE` into the target, whose scale the
  dynamic requant re-fits. Always HALF_AWAY and without an RNG key, so every
  remat plan produces the same bits. It is not an epilogue mode.

The first two schemes are now the named funnel epilogue modes chosen per call in layer
code: `OUT_ACC_DYNAMIC_RESCALE` (Strategy A) and `OUT_ACC_FIXED_SCALE` (Linear
SYM bias). On FLOAT32 targets, both collapse to the exact float add (no
quantization). A SYM_INT32 raw increment is dequantized as
`out[i] += (float)raw[i] * s_raw` (`dequantChunkToFloat`, via
`accumulateTensorIntoFloat32Inplace`), with `s_raw` the scale the kernel stored
on the raw intermediate (`s_in·s_w` / `s_loss·s_in` as one float32 product,
`s_loss` for a bias grad): the int-to-float cast rounds only above `2^24`, the
multiply rounds once, and the add into a zeroed grad is exact.

  **Attribution note:** this fixed-scale integer bias-GRADIENT accumulation is
  ODT's own construction and is NOT prescribed by Deutel et al.
  (arXiv:2407.10734). The paper's quantization is *dynamic*: scales are
  re-derived from observed data — weights every SGD update (Eqs. 6-7) — and the
  method is framed throughout as "dynamic adaptation of the zero-point and
  scale parameters" (Sec. IV-E). The paper has a forward bias (int32 bias on
  the int32 MAC accumulator, Fig. 2) but describes no bias-*gradient*
  accumulation, and it nowhere states that any scale is held static *during
  training* (the only static/PTQ mention is post-training, at deployment) — so
  absent evidence to the contrary, assume its scales are dynamic. ODT's
  fixed-scale bias-grad scheme, which never re-derives the scale during
  accumulation, therefore DEVIATES from the paper's dynamic scaling; the ODT
  scheme that corresponds to Deutel is Strategy A (dynamic-rescale, above).
  What ODT also follows from Deutel: per-layer error requant (~Eq. 4) and the
  float-space SGD step (~Eqs. 5-7). Scheme choice + the init-scale resolution
  limit: #218.

This is a research framework: deliberate scheme differences like this one
MUST be documented here, so experimental design stays separable from
accidental inconsistency. LayerNorm uses strategy A for BOTH gamma and beta
by design (LayerNorm epic, #148).



## Decision register

Code comments cite the design decisions behind the funnel and the
arithmetic/storage split by family and ID. The design documents are not
published; every cited ID is stated here. (Group-quant IDs: see
`docs/conventions/tensor.md`; BFP IDs: `docs/conventions/arithmetic-bfp.md`
§12.)

**`#192` — SYM program requant (2026-06-11), cited as `#192 D<n>`.**

| ID | Decision | Applied in |
|---|---|---|
| D1 | Requant primitives in `TensorConversion.c`: a dynamic one (dequant → absmax → fresh scale, wired as `conversionMatrix[SYM_INT32][SYM_INT32]`) and a fixed-scale one (requant into a preset target scale). `convertTensor`'s same-type copy semantics stay untouched. | `TensorConversion.c`, `UnitTestTensorConversion.c` |
| D3 | The Quantization layer is a generic conversion node over the conversion matrix. Dynamic targets only: forward requant maps absmax to at most qMax (exactly onto qMax under HALF_AWAY for qMaxBits <= 14, at most `2^(qMaxBits-15)` codes below it on wider grids; the canonical CEIL grid, "Stored scales are canonical dyadic values"), so it never saturates and backward is a value-identical pass-through (no STE clipping mask). | `QuantizationLayer.c` |
| D7 | Test/gold strategy: shared Python gold helpers in `test/unit/goldgen/` (`sym_gold.py`) plus a C test-helper library. | `test/unit/goldgen/` |

**Arithmetic-type split (2026-07-02), cited as `arithmetic-type-split D<n>`.**

| ID | Decision | Applied in |
|---|---|---|
| D1 | Arithmetic is a value type, `arithmetic_t {type, roundingMode}`, stored by value in layer configs (no ownership, no teardown). | `ArithmeticType.h` |
| D3 | `outputQ`/`propLossQ` (the produced forward and dx wires) are the only config-level quantization pointers; `ownsQuantizations` covers exactly these two, and the wire allocators honour their declared widths. | layer configs, `LayerConfigAccess.c` |
| D4 | The Quantization layer is a pure conversion node: no arithmetic fields; it runs the kernel-less `executeConvert`. | `QuantizationLayer.c`, `LayerConfigAccess.c` |
| D5 | `layerQuant_t` = 4 by-value arithmetic fields + 6 storage pointers; `layerQuantInitUniform` derives `ARITH_*` from FLOAT32/SYM_INT32 profiles and `ARITH_FLOAT32` for storage-only dtypes (ASYM/SYM/BOOL/INT32) — the "float bridge". BFP epic PR2 retired that bridge for BFP, which now derives `ARITH_BFP`. | `LayerQuant.h`, `ArithmeticType.c` |

**PR1b.2 — forward funnel (2026-07-03), cited as `PR1b.2 D<n>`.**

| ID | Decision | Applied in |
|---|---|---|
| D1 | The `opSpec_t` descriptor API (kernel, ctx, inputs, arithmetic, mode) with `auxOut` for kernel-written secondary outputs (e.g. MaxPool's argmax). Amended: layers and losses now build it through a static `opDesc_t` + `opBind_t` and `executeOpDesc`; `opSpec_t` stays the low-level form (optimizer, PPCA, funnel tests). | `ExecuteOp.h`, `MaxPool1d.c` |
| D2 | Every forward migrates into the funnel except the scale-transparent trio Relu/Dropout/Flatten, whose input-scale copy/fold the OUT_WRITE requant would corrupt; Conv1d/ConvT1d backward paths migrate too. | all layers' forwards |
| D3 | Double requant is eliminated structurally: producers restore width at their wire, so a Quant node with an identical config directly after a restored wire is an anti-pattern; width changes, underfilled wires and dtype changes remain legitimate single requants. | §"Conv1d / Conv1dTransposed SYM_INT32", §"Validator retirement", `ModelValidationApi.c`, `mixed_width_mlp` |
| D4 | `OUT_ACC_FIXED_SCALE` rescales by the TARGET's `roundingMode` via `rescaleIntoAccumulatorScale` (accumulate rounding belongs to the accumulator's grid). | `ExecuteOp.c`, `Conv1d.c`, `Conv1dTransposed.c` |
| D5 | Acceptance is re-gold with derivation: tests pinning raw unrestored wires were re-derived for the restored wire instead of demanding zero expectation changes. | `UnitTestConv1d.c`, `UnitTestConv1dTransposed.c` |

**Packed grad storage (2026-07-03, #269/#276), cited as `packed-grad D<n>`.**

| ID | Decision | Applied in |
|---|---|---|
| D1 | Both accumulate modes get honest semantics on packed targets (`OUT_ACC_FIXED_SCALE` = fit-preserving, carries the existing grid; `OUT_ACC_DYNAMIC_RESCALE` = requant onto a fresh grid), configurable per layer via `weightGradAccMode`/`biasGradAccMode`. | `LayerQuant.h`, layer configs, `TensorConversion.c` |
| D2 | A fit-preserving accumulate that outgrows its qBits grid aborts (`#227`-style); renorm vs. saturate is left to later evidence. | `TensorConversion.c` |
| D4 | ASYM grad storage is requant-only: `OUT_ACC_DYNAMIC_RESCALE` (fresh affine grid per store); `OUT_ACC_FIXED_SCALE` on an ASYM target aborts — no fit-preserving affine pack exists. | `TensorConversion.c`, `ExecuteOp.c` |
