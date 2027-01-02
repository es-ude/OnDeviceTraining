#ifndef TENSOR_CONVERSION_H
#define TENSOR_CONVERSION_H

#include "Tensor.h"

/* Pointer-only use: the identical typedef lives in RNG.h (C11 allows the
 * repetition), so this header needs no RNG include path. */
typedef struct rngStream rngStream_t;

/* rs: handed to the cell's rounding calls; a cell that never rounds ignores it. */
typedef void (*conversionFunction_t)(tensor_t *inputTensor, tensor_t *outputTensor,
                                     rngStream_t *rs);

void convertTensor(tensor_t *inputTensor, tensor_t *outputTensor, rngStream_t *rs);

#define ODT_CONVERSION_CHUNK_ELEMS 256
/* Streams `count` elements of src (FLOAT32/SYM_INT32/SYM/ASYM/BFP) starting at
 * element `elemOffset` into out[] as dequantized floats. Caller guarantees:
 * count <= ODT_CONVERSION_CHUNK_ELEMS, elemOffset % 8 == 0 (packed-width
 * byte alignment), the range lies inside src, and SYM/ASYM sources are
 * per-tensor (only scales[0]/zeroPoints[0] are read); BFP may be grouped. */
void dequantChunkToFloat(const tensor_t *src, size_t elemOffset, size_t count, float *out);

/*! @brief SYM_INT32 -> SYM_INT32 requantization with a FRESH dynamic scale.
 *
 * Pass A (reads only): absMax = max_i |mantissa_i * inScale|.
 * scale = (absMax == 0) ? 1.0f : CEIL15(absMax / qMax), with qMax =
 * 2^(qMaxBits-1)-1 and qMin = -2^(qMaxBits-1) taken from the OUTPUT tensor's
 * symInt32QConfig_t. Pass B: out_i = roundByMode(clamp((mantissa_i *
 * inScale) / scale, qMin, qMax), outQConfig->roundingMode). Writes the fresh
 * scale to the output qConfig. Never saturates by construction: absMax maps
 * to at most qMax (exactly onto qMax under HALF_AWAY only for qMaxBits <= 14,
 * see docs/conventions/arithmetic-sym.md "Dynamic absmax encode"). (Deutel, IEEE TCAD 44(4) 2025,
 * Eqs. 5-7 idiom: observe range -> fresh scale -> requantize.)
 *
 * IN-PLACE CAPABLE: inputTensor == outputTensor is allowed. Pass A only
 * reads; pass B is a same-index read-then-write over int32 storage on both
 * sides. When aliased, the single qConfig carries the input scale on entry
 * and the fresh scale on exit.
 *
 * Elements are processed in flat storage order; orderOfDimensions is ignored
 * (matches every converter in this file). Shape/sparsity are not touched.
 * Wired into conversionMatrix[SYM_INT32][SYM_INT32]; convertTensor's
 * same-type branch short-circuits BEFORE the matrix, so this is reachable
 * only via direct matrix dispatch. */
void requantSymInt32Tensor(tensor_t *inputTensor, tensor_t *outputTensor, rngStream_t *rs);
/*! @brief SYM_INT32 -> SYM_INT32 requantization into a PRE-SET target scale.
 *
 * The target scale is the OUTPUT tensor's symInt32QConfig_t->scale and must
 * be set by the caller BEFORE the call (storeCanonScale); it is never modified.
 * Guard: an unset (zero) or non-canonical stored target scale fails fast in
 * odtScaleToFloat (exit(1)).
 * out_i = roundByMode(clamp((mantissa_i * inScale) / targetScale, qMin,
 * qMax), outQConfig->roundingMode) with qMin/qMax from the output qConfig.
 *
 * SATURATES BY DESIGN: values outside the representable range clamp to
 * qMin/qMax — this is the Deutel (IEEE TCAD 44(4) 2025) Eq. 4 analog
 * (layer-epilogue requant of errors/activations into a known target scale);
 * clamping IS the intended semantics, not an error.
 *
 * IN-PLACE CAPABLE via a shared data buffer (two tensor_t views with their
 * own qConfigs): single same-index read-then-write pass over int32 storage.
 * Flat storage order; orderOfDimensions is ignored; shape/sparsity are not
 * touched. NOT wired into conversionMatrix (the dynamic variant owns the
 * diagonal). */
void requantSymInt32TensorToScale(tensor_t *inputTensor, tensor_t *outputTensor, rngStream_t *rs);
/*! @brief BFP -> BFP requantization onto the TARGET's geometry/widths.
 *
 * Two-pass value-domain repack: pass 1 streams the source through
 * dequantChunkToFloat (the source's OWN group scales apply per element) and
 * derives one FRESH stored exponent per TARGET group (absmax -> smallest E
 * with absmax/2^E <= qMax, clamped at the stored-range ends); pass 2
 * re-streams and packs mantissas at the target's mantissaBits with the
 * TARGET config's roundingMode. A source element that DECODES to a
 * non-finite value fails fast. Decoded values can overflow even when the
 * stored scale is finite.
 * Source exponents are never copied. This one cell covers the OUT_WRITE
 * width-restore, mantissa/exponent-width changes, and re-blocking (any
 * source geometry -> any target geometry). n == 0 writes zero-state
 * exponents (= bias) and no payload.
 *
 * Not in-place (unlike requantSymInt32Tensor): the caller passes distinct
 * tensors, because pass 2 re-reads the
 * source under its original exponents. Flat storage order; orderOfDimensions
 * is ignored; shape/sparsity are not touched. Wired into
 * conversionMatrix[BFP][BFP]; convertTensor's same-type branch (verbatim
 * copy between IDENTICAL configs) short-circuits BEFORE the matrix, so this
 * is reachable only via direct matrix dispatch (executeConvert / the
 * OUT_WRITE epilogue). */
void requantBfpTensor(tensor_t *inputTensor, tensor_t *outputTensor, rngStream_t *rs);
/* The single BFP exponent authority (frexpf snap-up, clamped at both ends of
   the stored range); every BFP quantizer, accumulate engine and the scale arm
   derive exponents through it. A NON-FINITE absMax (an overflowed product in
   a caller's pass 1) saturates at the cap: the block's mantissas then clamp
   to the code range under the largest FINITE scale, instead of frexpf's
   unspecified result leaking an arbitrary exponent. Op-local re-blocking
   never happens (docs/conventions/arithmetic-bfp.md §9), except LastStep's
   integer re-block (the BFP D8 deviation, §5.7), whose pick changes the grid. */
void deriveBfpStoredExponent(float absMax, float qMax, int32_t bias, uint8_t maxStored,
                             uint8_t *storedOut);
/* deriveBfpStoredExponent's rule in integer form, for the integer re-blocks (no float): the
   smallest E with absMax * 2^rawE <= qMax * 2^E (qMax = 2^(mantissaBits-1) - 1), as a stored
   exponent E + bias clamped to [0, cap]; absMax == 0 is the zero state (bias). The caller passes
   the float authority's cap, min(2^exponentBits - 1, bias + 127). The emit shift
   stored - bias - rawE differs from the unclamped one exactly when a clamp fired. */
uint8_t deriveBfpRawStoredExponent(uint32_t absMax, int rawE, uint8_t mantissaBits, int32_t bias,
                                   int cap);
/* Quantize a float buffer into UNPACKED int32 BFP mantissa codes (no payload
   packing). Two passes per group: absmax -> deriveBfpStoredExponent into
   outQC->exponents[g], then round/clamp codes. outQC supplies
   geometry/widths/roundingMode; its exponents array must have numGroups
   entries and is overwritten. Its group shape must satisfy the
   exact-division invariant (numGroups * groupSize == n, or the per-tensor
   {1,0} sentinel) -- validated at entry, because a short
   numGroups * groupSize would otherwise leave the codesOut TAIL
   uninitialized. codesOut is caller-owned, n entries; this function
   allocates nothing.
   Value-domain: saturates, never aborts on a FINITE value -- and the
   saturating clamp runs in the FLOAT domain before the round, since at a
   narrow exponentBits the capped scale can push values / scale out of
   int32 range for entirely finite inputs. A NON-FINITE input value
   is the one hard failure (as for the accumulate engines' increment):
   BFP has no NaN/inf code, so dropping the value or saturating it would
   lose or invent data. Reachable in practice -- a diverged step's NaN loss
   arrives here through the funnel's FLOAT32-operand staging. */
void quantizeFloatBufferToBfpCodes(const float *values, size_t n, bfpQConfig_t *outQC,
                                   int32_t *codesOut, rngStream_t *rs);
/* Exits 1 on a non-finite value fed into a BFP pack or accumulate, naming the caller (what), the
   value's role and its element index. A BFP grid has no NaN/inf code: mapping the value to 0
   would drop the caller's data, saturating it to +-qMax would invent data. FLOAT32 storage keeps
   propagating NaN because it can represent it. Non-finite INTERMEDIATES from finite inputs (a
   grid at the exponent cap) are not checked; they saturate. Call it in the pass that first reads
   each element, so a violation in the first chunk aborts before any write; a later one aborts
   after earlier chunks are written, like packChunkGuarded's mid-walk exit(1). */
void requireFiniteBfpSource(float value, size_t index, const char *what, const char *role);
/* The funnel's ASYM grid for one group, fitted to the group's min mn and max mx and returned, not
   stored: the band nudged to include 0, the canonical CEIL scale (mx - mn) / (2^qBits - 1) (1 for
   the all-zero band), and the zero point -mn / scale rounded under rm from rs (one draw under SR)
   and clamped to [0, 2^qBits - 1]. For callers that must store the grid later than they fit it;
   quantizeFloatToAsym fits through it and stores at once. */
void asymGroupGrid(float mn, float mx, uint8_t qBits, roundingMode_t rm, rngStream_t *rs,
                   float *scaleOut, uint16_t *zeroPointOut);
char *quantTypeToString(qtype_t t);
/*! SYM_INT32 -> SYM with NO rescale: carry the input scale, pack mantissas
 *  verbatim. Exits if any mantissa exceeds the target qBits. The no-rescale
 *  partner of convertSymTensorToSymInt32Tensor. Not a conversionMatrix
 *  cell (the rescale variant owns [SYM_INT32][SYM]); call directly. */
void repackSymInt32ToSymNoRescale(tensor_t *inputTensor, tensor_t *outputTensor);

/* Widens n packed srcBits-wide codes to int32 and sign-extends the
 * two's-complement payload ((v ^ signBit) - signBit). srcStartBit is the BIT
 * position of the first code within src, so DeltaSym-style decoders can
 * sign-extend a segment that starts mid-byte; byte-aligned callers pass 0.
 * Direct-call helper behind every SYM -> * conversionMatrix cell (see
 * docs/conventions/tensor.md, "Sign-extend on unpack"). srcBits must be > 0;
 * srcBits >= 32 emits the low 32 bits unextended (full-width codes). */
void unpackSignExtend(const uint8_t *src, size_t srcBits, size_t srcStartBit, int32_t *dst,
                      size_t n);

/* Unsigned twin of unpackSignExtend for ASYM codes (no sign bit): widens n
 * packed srcBits-wide codes, LSB-first from bit srcStartBit, to int32 with
 * the high bits zero. srcBits must be > 0 (ASYM: 1..16); n == 0 returns
 * before touching src. */
void unpackZeroExtend(const uint8_t *src, size_t srcBits, size_t srcStartBit, int32_t *dst,
                      size_t n);

/* Grad-accumulate primitives, called directly by executeOp's accumulateOut (not
 * conversionMatrix cells). Callers guarantee: n (or the increment's element
 * count) equals the target's, the increment does not share the target's data,
 * and the target is per-tensor. FixedGrid keeps the target's scale (a fresh
 * all-zero target derives it from the increment) and aborts on grid overflow;
 * Rescale derives a fresh absmax (SYM) or affine grid (ASYM) on every store. */
void accumulateFloatIntoSymTensorFixedGrid(tensor_t *target, const float *inc, size_t n,
                                           rngStream_t *rs);
void accumulateFloatIntoSymTensorRescale(tensor_t *target, const float *inc, size_t n,
                                         rngStream_t *rs);
void accumulateFloatIntoAsymTensorRescale(tensor_t *target, const float *inc, size_t n,
                                          rngStream_t *rs);

/* Tensor-typed twins: stream the increment chunk-wise through
 * dequantChunkToFloat, so no O(n) scratch. accumulateSymInt32IntoSymInt32Rescale
 * dequantizes both sides, adds in float and requantizes with a fresh absmax in
 * the target's rounding mode. */
void accumulateTensorIntoSymFixedGrid(tensor_t *target, const tensor_t *increment, rngStream_t *rs);
void accumulateTensorIntoSymRescale(tensor_t *target, const tensor_t *increment, rngStream_t *rs);
void accumulateTensorIntoAsymRescale(tensor_t *target, const tensor_t *increment, rngStream_t *rs);
void accumulateTensorIntoFloat32Inplace(tensor_t *target, const tensor_t *increment,
                                        rngStream_t *rs);
void accumulateSymInt32IntoSymInt32Rescale(tensor_t *target, const tensor_t *increment,
                                           rngStream_t *rs);

/* BFP grad-accumulate twins. FixedGrid = fit-preserving: carries the target's
 * per-group exponents (a fresh ALL-ZERO-code accumulator first derives them
 * from the increment, per group) and ABORTS on mantissa overflow (no clamp).
 * Rescale = requant: re-derives every group's exponent from the
 * decoded-plus-increment absmax (value-domain, saturates; the same walker
 * scaleBfpTensorInPlace runs, with factor = 1.f). Grouped targets are fine.
 * Same caller guarantees as the SYM/ASYM primitives otherwise.
 * Both modes fail fast on a non-finite value in the increment (PRINT_ERROR +
 * exit(1)): a BFP grid has no NaN/inf code, so dropping the value or
 * saturating it would either lose or invent data -- unlike the FLOAT32 grad
 * path, which keeps propagating NaN because it can represent it. Non-finite
 * INTERMEDIATES from finite inputs (a grid at the exponent cap) saturate.
 * Both modes leave an EMPTY target (n == 0) in the canonical zero state
 * (every group's stored exponent = bias), never with its previous grid. */
void accumulateFloatIntoBfpTensorFixedGrid(tensor_t *target, const float *inc, size_t n,
                                           rngStream_t *rs);
void accumulateFloatIntoBfpTensorRescale(tensor_t *target, const float *inc, size_t n,
                                         rngStream_t *rs);
void accumulateTensorIntoBfpFixedGrid(tensor_t *target, const tensor_t *increment, rngStream_t *rs);
void accumulateTensorIntoBfpRescale(tensor_t *target, const tensor_t *increment, rngStream_t *rs);

/* In-place value-domain scale of a BFP tensor by an arbitrary float factor
 * (scaleOptimizerGradients's BFP arm: REDUCTION_MEAN mean-scale, clip
 * coefficients). BFP has no O(1) scale fold -- a general factor moves every
 * group's absmax off its 2^E grid -- so this is an O(n) two-pass repack, the
 * DYNAMIC_RESCALE accumulate walker with a NULL increment source: pass 1
 * re-derives every group's exponent from the scaled absmax while the config
 * still holds the old grid; pass 2 requantizes with the config's OWN storage
 * roundingMode (storage requantization, not an op), one roundByMode per
 * element in element order, clamped (value-domain saturation). A
 * power-of-two factor is exact: exponents shift, codes bit-unchanged --
 * except where the derived exponent saturates at 0 or the cap, where codes
 * shift instead. An all-zero
 * group re-derives the zero state (stored = bias). A group already sitting
 * at the exponent cap has no headroom left, so even a finite factor can
 * overflow its scaled values to +-inf: those saturate to the code range
 * (the clamp runs in the float domain, before the round). An EMPTY tensor
 * (n == 0) is left in the canonical zero state (every group's stored
 * exponent = bias), never with its previous grid. Grouped-capable;
 * direct-call only, not a conversionMatrix cell.
 * `factor` MUST be finite: a non-finite factor fail-fasts (PRINT_ERROR +
 * exit(1)) because a BFP grid has no NaN/inf code -- unlike the FLOAT32/
 * SYM/ASYM scale arms, there is nothing here to propagate it into. */
void scaleBfpTensorInPlace(tensor_t *t, float factor, rngStream_t *rs);

/*! @brief The INTEGER dynamic-rescale grad accumulate: target (BFP) +=
 * increment (BFP_RAW, int32 mantissas + one unbiased exponent per TARGET
 * group), shifts and integer rounding only -- no float, no division, no int64
 * (arithmetic-bfp.md §15; the integer twin of accumulateTensorIntoBfpRescale).
 *
 * Per target group: a working grid 2^E_c from the actual old and raw absmax
 * (every aligned term below 2^30, so the int32 sum cannot overflow -- the
 * bound is re-derived on every call); the exact sum in quotient/remainder
 * form (the bits an alignment drops are carried to the final rounding, so a
 * small increment is never erased before SR); the fresh exponent from the SUM
 * (cancellation included) by the integer exponent rule, floored at E_c (a sum
 * cancelled below the working grid's top m - 1 bits keeps E_c), then the
 * exponent-saturation clamp; ONE rounding per element by the target config's roundingMode
 * (HALF_AWAY; HALF_EVEN, exact on the whole remainder; or SR "lift iff u < frac" on a 32-bit
 * fraction: exact for a remainder of up to 32 bits, below 2^-32 of a code step the probability
 * is truncated -- the documented cutoff), clamped to [-2^(m-1), qMax]. Under SR
 * exactly one draw per element in element order on every path (zero, exact,
 * saturated). An all-zero sum is the zero state (stored = bias); n == 0
 * leaves the zero state too. A raw so large that it exceeds the
 * exponent cap by 2^30 code steps saturates its element exactly.
 *
 * In place, alias-safe: the old exponents are published only after the last
 * read of their group (the bfpRescaleWalk window rule). The caller (the
 * executeOp epilogue) guarantees a BFP target and a BFP_RAW increment of the
 * same element count that carries the target's {numGroups, groupSize}. Fails
 * fast on an increment whose storage overlaps the target's and on SR without
 * a stream. Direct-call only, not a conversionMatrix cell. */
void accumulateBfpRawIntoBfpRescale(tensor_t *target, const tensor_t *increment, rngStream_t *rs);

/* bfpScalar_t (BfpKernelSupport.h); a declaration may take it incomplete,
 * callers include BfpKernelSupport.h to build one. */
struct bfpScalar;

/*! @brief The INTEGER in-place scale of a BFP tensor by a scalar s = q * 2^e
 * in (0, 1] -- the macro-batch mean scale (s = bfpScalarFromCount(B)); no
 * float, no division, no int64 (arithmetic-bfp.md §15.6, the integer twin of
 * scaleBfpTensorInPlace for factors <= 1).
 *
 * Per group: A = the absmax code; A == 0 is the zero state (stored = bias),
 * no draws. Otherwise code * q (exact in int32) is a raw mantissa on the grid
 * 2^(E + e), and the fresh exponent comes from q * A by the integer exponent
 * rule (the float walker's rule: smallest exponent with q * A <= qMax on it),
 * floored at stored 0; the emit shift d = fresh - E - e is >= 0 (q >= 2^14
 * gives q * A at least 15 bits). A power-of-two s on a group whose grid stays
 * tight and above the floor (q == 2^14, d == 14) is exact by the exponent
 * alone: codes are not touched and nothing is drawn. Every other group --
 * a non-power-of-two s, a renormalizing or floored grid -- re-emits each
 * code as round(code * q / 2^d) by the config's roundingMode (bfpQrRound:
 * the remainder carried to the rounding, so a code driven below one step at
 * the floor still lifts with its exact probability), clamped to the code
 * range; under SR one draw per element of such a group, in element order.
 * The cap is unreachable for s <= 1 except through the code bound itself
 * (clamped). Old exponents stay readable until each group's last element is
 * consumed (the rescale engines' one-group window, fixed stack).
 * Fails fast: non-BFP tensor, s outside (0, 1] or not normalized
 * (2^14 <= q <= 2^15 - 1), SR without a stream. n == 0 -> zero state. */
void scaleBfpTensorByScalarInPlace(tensor_t *t, struct bfpScalar s, rngStream_t *rs);

/*! @brief The INTEGER SGD momentum store v' = mu * v + g, in place on a BFP
 * state v, from a BFP gradient g and a scalar mu = q * 2^e in [0, 1] -- no
 * float, no division, no int64 (arithmetic-bfp.md §15.7; the integer twin of
 * the float update op state = momentum * state + grad).
 *
 * Per destination group, each operand under its OWN exponent: the term
 * v_i * q (exact in int32) on 2^(E_v + e) and g_i on 2^E_g. A working grid
 * 2^E_c from the actual absmax of both terms (E_c = max(top) - 30, so each
 * aligned term stays below 2^30 and their sum fits int32; re-derived on every
 * call), capped at the state's top exponent; the exact sum in
 * quotient/remainder form (the term that sets E_c is exact, so at most one
 * operand carries a tail -- bfpQrAdd checks it); the fresh exponent from the
 * SUM (cancellation included) by the integer exponent rule, floored at E_c,
 * then the exponent-saturation clamp; ONE rounding per element by `rm` -- the
 * operation's write-back mode, not the state's storage mode -- with
 * the discarded tail carried to it (SR "lift iff u < frac" on a 32-bit
 * fraction; below 2^-32 of a code step truncated, the §15 cutoff), clamped
 * to [-2^(m-1), qMax]. Under SR exactly one draw per element in element
 * order on every path (zero, exact, saturated): the draw count of the float
 * op's OUT_WRITE re-pack. A gradient so far above the state's exponent cap
 * that its term reaches 2^30 on the capped grid saturates its element
 * exactly. An all-zero sum is the zero state (stored = bias); n == 0 too.
 *
 * In place, alias-safe: the state's old exponents are published only after
 * the last read of their group (the rescale engines' one-group window, two
 * fixed rings and two fixed chunk buffers: bounded stack, no VLA). The
 * gradient is read only; it is per-tensor or in the state's geometry (its
 * exponent per state group: its own group, or its only one). The caller
 * guarantees BFP state and gradient of one element count. Fails fast: any
 * other gradient geometry, mantissa width > 16, a gradient sharing the
 * state's data, mu not normalized or outside [0, 1], SR without a stream. */
void momentumStoreBfpInPlace(tensor_t *state, const tensor_t *grad, struct bfpScalar mu,
                             roundingMode_t rm, rngStream_t *rs);

/*! @brief The INTEGER SGD parameter update w' = w - lr * u, in place on a BFP
 * parameter w, from a BFP update u -- the STORED new momentum (after its own
 * rounding), or the gradient on the stateless path -- and a scalar lr = q *
 * 2^e (any sign and binade, normalized) -- no float, no division, no int64
 * (arithmetic-bfp.md §15.7; the integer twin of the float update op param =
 * param - lr * state). The same engine as momentumStoreBfpInPlace with the
 * roles swapped: the parameter is the narrow term (its codes on 2^E_w), the
 * update the wide one (u_i * q, exact in int32, on 2^(E_u + e)).
 *
 * Per PARAMETER group (the parameter's own BFP geometry: per-channel weights
 * keep one exponent per channel), each operand under its OWN exponent; the
 * update is per-tensor or in the parameter's geometry. Working grid E_c =
 * max(E_w + bitlen(A_w), E_u + e + bitlen(q * A_u)) - 30, capped at the
 * parameter's top exponent; the exact difference in quotient/remainder form;
 * the fresh exponent from the RESULT (cancellation included) by the integer
 * exponent rule, floored at E_c, then the exponent-saturation clamp; ONE
 * rounding per element by `rm` (the optimizer's write-back mode) with the discarded
 * tail carried to it -- an update far below one code step still moves the
 * code with its exact probability (SR "lift iff u < frac" on a 32-bit
 * fraction; below 2^-32 of a step truncated, the §15 cutoff) -- clamped to
 * [-2^(m-1), qMax]. Under SR exactly one draw per element in element order
 * on every path (zero, exact, saturated): the draw count of the float op's
 * OUT_WRITE re-pack. An update so far above the parameter's exponent cap that
 * its term reaches 2^30 on the capped grid saturates the element with the
 * sign of -lr * u. lr = 0 re-grids w exactly; an all-zero result is the zero
 * state (stored = bias); n == 0 too.
 *
 * In place, alias-safe (the parameter's old exponents are published only
 * after the last read of their group; fixed rings and chunk buffers, no VLA).
 * The update is read only. The caller guarantees BFP parameter and update of
 * one element count. Fails fast: an update geometry other than per-tensor or
 * the parameter's, mantissa width > 16, an update sharing the parameter's
 * data, lr not normalized, SR without a stream. */
void paramUpdateBfpInPlace(tensor_t *param, const tensor_t *update, struct bfpScalar lr,
                           roundingMode_t rm, rngStream_t *rs);

/*! @brief BFP_RAW -> BFP: the integer re-block of the funnel's forward raw
 * (int32 mantissas + one UNBIASED int16 exponent per TARGET group) onto the
 * target's grid -- shifts and integer rounding only, no float.
 *
 * Per target group: uint32 absmax of the mantissas; stored exponent by the
 * SAME rule as deriveBfpStoredExponent in integer form (smallest E with
 * absmax <= qMax * 2^E, from one bit length plus one correcting compare,
 * then the exponent-saturation clamp to [0, min(2^e - 1, bias + 127)]; an all-zero group
 * is the zero state, stored = bias); then ONE two-sided shift per group,
 * k = stored - bias - rawE: k in [1, 31] rounds by the target config's
 * roundingMode -- HALF_AWAY or HALF_EVEN on the magnitude, or SR in integer form (lift
 * iff u < rem, u = the draw's top k bits, rem = the k dropped bits: the
 * shipped "lift iff u < frac" law on a k-bit grid); k >= 32 flushes to 0;
 * k <= 0 is an exact left shift that saturates. Codes clamp to
 * [-2^(m-1), qMax] (the cap regime). Under SR exactly ONE draw is consumed
 * per element in element order whatever k is, like roundByMode -- the same
 * stream and order as the float re-pack it replaces, so pinned draws and
 * Python mirrors keep their positions. Raw and target geometry must be
 * identical (fail-fast); n == 0 writes zero-state exponents and no payload.
 * Packed through packChunkGuarded (byte/halfword fast path at m = 8/16).
 * Wired into conversionMatrix[BFP_RAW][BFP]; the OUT_WRITE epilogue reaches
 * it through convertTensor with the operation's rounding swapped in. */
void reblockBfpRawTensor(tensor_t *inputTensor, tensor_t *outputTensor, rngStream_t *rs);
/*! @brief BFP_RAW -> FLOAT32: the loss-facing dequant, value = ldexpf((float)
 * mantissa, rawE[g]) per element (exact where representable; a zero mantissa
 * under an out-of-range exponent stays 0). One of the two permitted float
 * boundaries of the integer-only forward. Wired into
 * conversionMatrix[BFP_RAW][FLOAT32]. */
void convertBfpRawTensorToFloat32Tensor(tensor_t *inputTensor, tensor_t *outputTensor,
                                        rngStream_t *rs);

extern conversionFunction_t conversionMatrix[8][8];

#endif // TENSOR_CONVERSION_H
