#define SOURCE_FILE "UNIT_TEST_DROPOUT"

#include <math.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

#include "Bernoulli.h"
#include "DeathTest.h"
#include "Dropout.h"
#include "DropoutApi.h"
#include "DyadicScale.h"
#include "KeyedDrawCheck.h"
#include "Layer.h"
#include "LayerExec.h"
#include "PackedWire.h"
#include "Quantization.h"
#include "QuantizationApi.h"
#include "Rounding.h"
#include "StorageApi.h"
#include "Tensor.h"
#include "TensorApi.h"
#include "TensorConversion.h"
#include "TestScale.h"
#include "expected_bfp_dropout.h"
#include "unity.h"

void setUp(void) {}
void tearDown(void) {}

/* ---- shared builders ---- */

static tensor_t *buildFloatTensor(size_t n, const float *vals) {
    size_t *dims = reserveMemory(sizeof(size_t));
    dims[0] = n;
    size_t *order = reserveMemory(sizeof(size_t));
    setOrderOfDimsForNewTensor(1, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, dims, 1, order);
    tensor_t *t = initTensor(shape, quantizationInitFloat(), NULL);
    if (vals != NULL) {
        tensorFillFromFloatBuffer(t, (float *)vals, n);
    }
    return t;
}

static tensor_t *buildWire1D(size_t n, quantization_t *q) {
    size_t *dims = reserveMemory(sizeof(size_t));
    dims[0] = n;
    size_t *order = reserveMemory(sizeof(size_t));
    setOrderOfDimsForNewTensor(1, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, dims, 1, order);
    return initTensor(shape, q, NULL);
}

static tensor_t *buildBoolMask(size_t n) {
    size_t *dims = reserveMemory(sizeof(size_t));
    dims[0] = n;
    size_t *order = reserveMemory(sizeof(size_t));
    setOrderOfDimsForNewTensor(1, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, dims, 1, order);
    return initTensor(shape, quantizationInitBool(), NULL);
}

/* Wraps a dropoutConfig in a stack layer_t for direct forward/backward calls. */
static layer_t makeDropoutLayer(dropoutConfig_t *dcfg, layerConfig_t *lcfg) {
    lcfg->dropout = dcfg;
    layer_t layer = {.type = DROPOUT, .config = lcfg};
    return layer;
}

/* BFP epic PR4: build a BFP wire with EXACT codes and per-group exponents —
 * writing the packed payload directly keeps the fixture independent of the
 * quantizer (local copy of Task 1's helper, the per-file test-helper idiom). */
static tensor_t *buildBfpWireWithCodes(size_t const *dims, size_t numDims, uint8_t mantissaBits,
                                       uint8_t exponentBits, size_t numGroups, size_t groupSize,
                                       int32_t *codes, uint8_t const *exponents) {
    size_t *ownedDims = reserveMemory(numDims * sizeof(size_t));
    memcpy(ownedDims, dims, numDims * sizeof(size_t));
    size_t *order = reserveMemory(numDims * sizeof(size_t));
    setOrderOfDimsForNewTensor(numDims, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, ownedDims, numDims, order);
    quantization_t *q = numGroups > 1 ? quantizationInitBfpGrouped(mantissaBits, exponentBits,
                                                                   HALF_AWAY, numGroups, groupSize)
                                      : quantizationInitBfp(mantissaBits, exponentBits, HALF_AWAY);
    tensor_t *t = initTensor(shape, q, NULL);
    size_t n = calcNumberOfElementsByTensor(t);
    if (codes != NULL) {
        byteConversion((uint8_t *)codes, 32, t->data, mantissaBits, n);
    }
    bfpQConfig_t *qc = q->qConfig;
    if (exponents != NULL) {
        memcpy(qc->exponents, exponents, numGroups);
    }
    return t;
}

void testForwardEvalIdentityFloat(void) {
    size_t n = 4;
    float in[] = {1.f, -2.f, 3.f, -4.f};
    tensor_t *input = buildFloatTensor(n, in);
    tensor_t *output = buildFloatTensor(n, NULL);
    tensor_t *mask = buildBoolMask(n);

    quantization_t *fq = quantizationInitFloat();
    quantization_t *bq = quantizationInitFloat();
    dropoutConfig_t dcfg;
    initDropoutConfig(&dcfg, 0.5f, mask, fq, bq); // training defaults to false
    layerConfig_t lcfg;
    layer_t layer = makeDropoutLayer(&dcfg, &lcfg);

    dropoutForward(&layer, input, output, NULL);

    float captured[4];
    for (size_t i = 0; i < n; i++) {
        captured[i] = ((float *)output->data)[i];
    }

    freeQuantization(bq);
    freeQuantization(fq);
    freeTensor(mask);
    freeTensor(output);
    freeTensor(input);

    TEST_ASSERT_EQUAL_FLOAT_ARRAY(in, captured, n);
}

void testForwardEvalIdentitySymInt32(void) {
    size_t n = 4;

    size_t *dims = reserveMemory(sizeof(size_t));
    dims[0] = n;
    size_t *order = reserveMemory(sizeof(size_t));
    setOrderOfDimsForNewTensor(1, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, dims, 1, order);
    tensor_t *symIn = initTensor(shape, quantizationInitSymInt32(HALF_AWAY), NULL);
    int32_t inInts[] = {10, -20, 30, -40};
    for (size_t i = 0; i < n; i++) {
        ((int32_t *)symIn->data)[i] = inInts[i];
    }
    ((symInt32QConfig_t *)symIn->quantization->qConfig)->scale = odtTestScale(0.125f);

    size_t *odims = reserveMemory(sizeof(size_t));
    odims[0] = n;
    size_t *oorder = reserveMemory(sizeof(size_t));
    setOrderOfDimsForNewTensor(1, oorder);
    shape_t *oshape = reserveMemory(sizeof(shape_t));
    setShape(oshape, odims, 1, oorder);
    tensor_t *symOut = initTensor(oshape, quantizationInitSymInt32(HALF_AWAY), NULL);

    tensor_t *mask = buildBoolMask(n);
    quantization_t *fq = quantizationInitSymInt32(HALF_AWAY);
    quantization_t *bq = quantizationInitSymInt32(HALF_AWAY);
    dropoutConfig_t dcfg;
    initDropoutConfig(&dcfg, 0.5f, mask, fq, bq); // eval mode
    layerConfig_t lcfg;
    layer_t layer = makeDropoutLayer(&dcfg, &lcfg);

    dropoutForward(&layer, symIn, symOut, NULL);

    int32_t capturedInts[4];
    for (size_t i = 0; i < n; i++) {
        capturedInts[i] = ((int32_t *)symOut->data)[i];
    }
    float outScale = odtScaleToFloat(((symInt32QConfig_t *)symOut->quantization->qConfig)->scale);

    freeQuantization(bq);
    freeQuantization(fq);
    freeTensor(mask);
    freeTensor(symOut);
    freeTensor(symIn);

    TEST_ASSERT_EQUAL_INT32_ARRAY(inInts, capturedInts, n);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, 0.125f, outScale);
}

/* Stub sampler: keep even indices (bit 1), drop odd (bit 0). Ignores probTrue. */
static void stubKeepEven(tensor_t *mask, float probTrue, rngStream_t *rs) {
    (void)probTrue;
    (void)rs;
    size_t n = calcNumberOfElementsByTensor(mask);
    for (size_t i = 0; i < n; i++) {
        tensorBoolSet(mask, i, (i % 2) == 0);
    }
}

/* The stream the forward hands the sampler. Python, tags as numbers
 * (FORWARD 4, DROPOUT_MASK 13):
 *   uv run python -c "from examples._shared.keyed_rng import (fold, key_from_seed as kfs,
 *   open_stream as o); print(hex(o(fold(fold(kfs(0x1a7e), 4, 0), 13, 0))))" */
#define DROPOUT_EXEC_TEST_SEED 0x1a7eu
#define DROPOUT_MASK_STREAM_STATE 0x86a64e58u

static bool recordedMaskHasStream;
static uint32_t recordedMaskState;

static void recordingKeepEven(tensor_t *mask, float probTrue, rngStream_t *rs) {
    recordedMaskHasStream = rs != NULL;
    recordedMaskState = (rs != NULL) ? rs->state : 0u;
    stubKeepEven(mask, probTrue, rs);
}

static void runTrainingForwardRecordingTheMaskStream(const layerExec_t *exec) {
    tensor_t *input = buildFloatTensor(4, (float[]){1.f, 2.f, 3.f, 4.f});
    tensor_t *output = buildFloatTensor(4, NULL);
    tensor_t *mask = buildBoolMask(4);
    quantization_t *fq = quantizationInitFloat();
    quantization_t *bq = quantizationInitFloat();
    dropoutConfig_t dcfg;
    initDropoutConfig(&dcfg, 0.5f, mask, fq, bq);
    dcfg.training = true;
    layerConfig_t lcfg;
    layer_t layer = makeDropoutLayer(&dcfg, &lcfg);
    bernoulliFillMaskFn_t saved = bernoulliGetFillMaskFn();
    bernoulliSetFillMaskFn(recordingKeepEven);
    recordedMaskHasStream = false;
    recordedMaskState = 0u;

    dropoutForward(&layer, input, output, exec);

    bernoulliSetFillMaskFn(saved);
    freeQuantization(bq);
    freeQuantization(fq);
    freeTensor(mask);
    freeTensor(output);
    freeTensor(input);
}

/* The mask fill draws from the forward's DROPOUT_MASK stream. */
void testDropoutForwardDrawsTheMaskFromItsMaskStream(void) {
    layerExec_t exec = {.key = rngKeyFromSeed(DROPOUT_EXEC_TEST_SEED)};
    rngKey_t phase;

    runTrainingForwardRecordingTheMaskStream(&exec);

    TEST_ASSERT_TRUE(recordedMaskHasStream);
    rngKey_t maskKey =
        rngFold(*layerExecPhaseKey(&exec, RNG_TAG_FORWARD, &phase), RNG_TAG_DROPOUT_MASK, 0u);
    TEST_ASSERT_EQUAL_HEX32(rngOpen(maskKey).state, recordedMaskState);
    TEST_ASSERT_EQUAL_HEX32(DROPOUT_MASK_STREAM_STATE, recordedMaskState);
}

/* Without a context the sampler gets no stream. */
void testDropoutForwardWithoutAContextGivesTheSamplerNoStream(void) {
    runTrainingForwardRecordingTheMaskStream(NULL);

    TEST_ASSERT_FALSE(recordedMaskHasStream);
}

#define DROPOUT_PURITY_N 16
#define DROPOUT_PURITY_BYTES 160

static size_t appendBytes(uint8_t *out, size_t used, const void *src, size_t n) {
    TEST_ASSERT_TRUE(used + n <= DROPOUT_PURITY_BYTES);
    memcpy(out + used, src, n);
    return used + n;
}

/* One training forward (p = 0.25, the reference sampler) under the key of
 * `seed`; out = the output bytes, then (BFP) its exponents, then the mask.
 * The BFP arm's output rounds SR: the bridge's 4/3 rescale leaves codes
 * between two grid points. */
static size_t dropoutTrainingForwardUnder(bool bfpSr, uint64_t seed,
                                          uint8_t out[DROPOUT_PURITY_BYTES]) {
    size_t dims[] = {1, DROPOUT_PURITY_N};
    int32_t codes[DROPOUT_PURITY_N];
    float values[DROPOUT_PURITY_N];
    for (size_t i = 0; i < DROPOUT_PURITY_N; i++) {
        codes[i] = (i % 2 == 0) ? (int32_t)(3 * i + 1) : -(int32_t)(3 * i + 1);
        values[i] = (float)codes[i];
    }
    uint8_t exponents[2] = {127, 127};
    tensor_t *input;
    tensor_t *output;
    quantization_t *fq;
    quantization_t *bq;
    if (bfpSr) {
        input = buildBfpWireWithCodes(dims, 2, 8, 8, 2, 8, codes, exponents);
        output = buildBfpWireWithCodes(dims, 2, 8, 8, 2, 8, NULL, exponents);
        ((bfpQConfig_t *)output->quantization->qConfig)->roundingMode = SR_HALF_AWAY;
        fq = quantizationInitBfpGrouped(8, 8, SR_HALF_AWAY, 2, 8);
        bq = quantizationInitBfpGrouped(8, 8, SR_HALF_AWAY, 2, 8);
    } else {
        input = buildFloatTensor(DROPOUT_PURITY_N, values);
        output = buildFloatTensor(DROPOUT_PURITY_N, NULL);
        fq = quantizationInitFloat();
        bq = quantizationInitFloat();
    }
    tensor_t *mask = buildBoolMask(DROPOUT_PURITY_N);
    dropoutConfig_t dcfg;
    initDropoutConfig(&dcfg, 0.25f, mask, fq, bq);
    dcfg.training = true;
    layerConfig_t lcfg;
    layer_t layer = makeDropoutLayer(&dcfg, &lcfg);
    const layerExec_t exec = {.key = rngKeyFromSeed(seed)};

    dropoutForward(&layer, input, output, &exec);

    size_t used = appendBytes(out, 0, output->data, calcBytesPerTensor(output));
    if (bfpSr) {
        used =
            appendBytes(out, used, ((bfpQConfig_t *)output->quantization->qConfig)->exponents, 2);
    }
    used = appendBytes(out, used, mask->data, calcBytesPerTensor(mask));
    freeQuantization(bq);
    freeQuantization(fq);
    freeTensor(mask);
    freeTensor(output);
    freeTensor(input);
    return used;
}

/* The same key gives the same output, exponents and mask; another key gives
 * another output. */
static void assertDropoutTrainingForwardIsAPureFunctionOfItsKey(bool bfpSr) {
    uint8_t first[DROPOUT_PURITY_BYTES];
    uint8_t again[DROPOUT_PURITY_BYTES];
    uint8_t other[DROPOUT_PURITY_BYTES];

    size_t n = dropoutTrainingForwardUnder(bfpSr, 0xd0d0u, first);
    size_t againBytes = dropoutTrainingForwardUnder(bfpSr, 0xd0d0u, again);
    dropoutTrainingForwardUnder(bfpSr, 0xd0d1u, other);

    TEST_ASSERT_EQUAL_size_t(n, againBytes);
    TEST_ASSERT_EQUAL_MEMORY_MESSAGE(first, again, n, "the same key repeats the forward");
    TEST_ASSERT_FALSE_MESSAGE(memcmp(first, other, n) == 0, "another key draws another forward");
}

void testDropoutFloatTrainingForwardIsAPureFunctionOfItsKey(void) {
    assertDropoutTrainingForwardIsAPureFunctionOfItsKey(false);
}

void testDropoutBfpSrTrainingForwardIsAPureFunctionOfItsKey(void) {
    assertDropoutTrainingForwardIsAPureFunctionOfItsKey(true);
}

void testForwardTrainingFloatScalesAndDrops(void) {
    size_t n = 4;
    float in[] = {1.f, 2.f, 3.f, 4.f};
    tensor_t *input = buildFloatTensor(n, in);
    tensor_t *output = buildFloatTensor(n, NULL);
    tensor_t *mask = buildBoolMask(n);

    quantization_t *fq = quantizationInitFloat();
    quantization_t *bq = quantizationInitFloat();
    dropoutConfig_t dcfg;
    initDropoutConfig(&dcfg, 0.5f, mask, fq, bq);
    dcfg.training = true;
    layerConfig_t lcfg;
    layer_t layer = makeDropoutLayer(&dcfg, &lcfg);

    bernoulliFillMaskFn_t saved = bernoulliGetFillMaskFn();
    bernoulliSetFillMaskFn(stubKeepEven);
    dropoutForward(&layer, input, output, NULL);
    bernoulliSetFillMaskFn(saved);

    float captured[4];
    for (size_t i = 0; i < n; i++) {
        captured[i] = ((float *)output->data)[i];
    }

    freeQuantization(bq);
    freeQuantization(fq);
    freeTensor(mask);
    freeTensor(output);
    freeTensor(input);

    // s = 1/(1-0.5) = 2; keep even idx (×2), drop odd (→0).
    float expected[] = {2.f, 0.f, 6.f, 0.f};
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(expected, captured, n);
}

void testForwardTrainingSymInt32ScaleFold(void) {
    size_t n = 4;
    size_t *dims = reserveMemory(sizeof(size_t));
    dims[0] = n;
    size_t *order = reserveMemory(sizeof(size_t));
    setOrderOfDimsForNewTensor(1, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, dims, 1, order);
    tensor_t *symIn = initTensor(shape, quantizationInitSymInt32(HALF_AWAY), NULL);
    int32_t inInts[] = {10, -20, 30, 40};
    for (size_t i = 0; i < n; i++) {
        ((int32_t *)symIn->data)[i] = inInts[i];
    }
    ((symInt32QConfig_t *)symIn->quantization->qConfig)->scale = odtTestScale(0.125f);

    size_t *odims = reserveMemory(sizeof(size_t));
    odims[0] = n;
    size_t *oorder = reserveMemory(sizeof(size_t));
    setOrderOfDimsForNewTensor(1, oorder);
    shape_t *oshape = reserveMemory(sizeof(shape_t));
    setShape(oshape, odims, 1, oorder);
    tensor_t *symOut = initTensor(oshape, quantizationInitSymInt32(HALF_AWAY), NULL);

    tensor_t *mask = buildBoolMask(n);
    quantization_t *fq = quantizationInitSymInt32(HALF_AWAY);
    quantization_t *bq = quantizationInitSymInt32(HALF_AWAY);
    dropoutConfig_t dcfg;
    initDropoutConfig(&dcfg, 0.5f, mask, fq, bq);
    dcfg.training = true;
    layerConfig_t lcfg;
    layer_t layer = makeDropoutLayer(&dcfg, &lcfg);

    bernoulliFillMaskFn_t saved = bernoulliGetFillMaskFn();
    bernoulliSetFillMaskFn(stubKeepEven);
    dropoutForward(&layer, symIn, symOut, NULL);
    bernoulliSetFillMaskFn(saved);

    int32_t capturedInts[4];
    for (size_t i = 0; i < n; i++) {
        capturedInts[i] = ((int32_t *)symOut->data)[i];
    }
    float outScale = odtScaleToFloat(((symInt32QConfig_t *)symOut->quantization->qConfig)->scale);

    freeQuantization(bq);
    freeQuantization(fq);
    freeTensor(mask);
    freeTensor(symOut);
    freeTensor(symIn);

    // keep even idx → int copied, drop odd → 0; scale folded ×2 (s=1/(1-0.5)).
    int32_t expectedInts[] = {10, 0, 30, 0};
    TEST_ASSERT_EQUAL_INT32_ARRAY(expectedInts, capturedInts, n);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, 0.25f, outScale);
}

/* BFP epic PR4 (R-P3, BFP D4 + deviations register 5): Dropout is NON-NATIVE by
 * decision -- 1/(1-p) is not a power of two, so unlike SYM there is no single
 * scale to fold it into. The BFP arm is a float bridge that re-derives every
 * group's exponent. Gold from generate_expected_bfp_dropout.py; the mask is
 * the deterministic stubKeepEven, so no RNG enters the assertion. */
void testDropoutForwardTrainingBfpBridgeRepacksWithFreshExponents(void) {
    size_t dims[] = {1, kBfpDropoutInCodes_len};
    int32_t inCodes[8];
    for (size_t i = 0; i < kBfpDropoutInCodes_len; i++) {
        inCodes[i] = kBfpDropoutInCodes[i];
    }
    int32_t sentinel[8] = {-9, -9, -9, -9, -9, -9, -9, -9};
    uint8_t zeroState[2] = {127, 127};
    tensor_t *input = buildBfpWireWithCodes(
        dims, 2, (uint8_t)kBfpDropoutMantissaBits, (uint8_t)kBfpDropoutExponentBits,
        (size_t)kBfpDropoutNumGroups, (size_t)kBfpDropoutGroupSize, inCodes, kBfpDropoutInExps);
    tensor_t *output = buildBfpWireWithCodes(
        dims, 2, (uint8_t)kBfpDropoutMantissaBits, (uint8_t)kBfpDropoutExponentBits,
        (size_t)kBfpDropoutNumGroups, (size_t)kBfpDropoutGroupSize, sentinel, zeroState);
    tensor_t *mask = buildBoolMask(kBfpDropoutInCodes_len);

    quantization_t *fq = quantizationInitBfpGrouped(
        (uint8_t)kBfpDropoutMantissaBits, (uint8_t)kBfpDropoutExponentBits, HALF_AWAY,
        (size_t)kBfpDropoutNumGroups, (size_t)kBfpDropoutGroupSize);
    quantization_t *bq = quantizationInitBfpGrouped(
        (uint8_t)kBfpDropoutMantissaBits, (uint8_t)kBfpDropoutExponentBits, HALF_AWAY,
        (size_t)kBfpDropoutNumGroups, (size_t)kBfpDropoutGroupSize);
    dropoutConfig_t dcfg;
    initDropoutConfig(&dcfg, 0.5f, mask, fq, bq);
    dcfg.training = true;
    layerConfig_t lcfg;
    layer_t layer = makeDropoutLayer(&dcfg, &lcfg);

    bernoulliFillMaskFn_t saved = bernoulliGetFillMaskFn();
    bernoulliSetFillMaskFn(stubKeepEven);
    dropoutForward(&layer, input, output, NULL);
    bernoulliSetFillMaskFn(saved);

    int32_t got[8];
    unpackSignExtend(output->data, (uint8_t)kBfpDropoutMantissaBits, 0, got,
                     kBfpDropoutOutCodes_len);
    TEST_ASSERT_EQUAL_INT32_ARRAY_MESSAGE(kBfpDropoutOutCodes, got, kBfpDropoutOutCodes_len,
                                          "masked+scaled codes must match the goldgen");
    bfpQConfig_t *outQC = output->quantization->qConfig;
    TEST_ASSERT_EQUAL_UINT8_MESSAGE(kBfpDropoutOutExps[0], outQC->exponents[0],
                                    "group 0 exponent must be RE-DERIVED, not copied");
    TEST_ASSERT_EQUAL_UINT8_MESSAGE(kBfpDropoutOutExps[1], outQC->exponents[1],
                                    "group 1 exponent must be RE-DERIVED, not copied");

    freeQuantization(bq);
    freeQuantization(fq);
    freeTensor(mask);
    freeTensor(output);
    freeTensor(input);
}

/* PR4 adversarial gate: the BFP D6 exponent-cap regime, where the bridge's
 * pass-2 quotient leaves int32 range for entirely finite, in-contract inputs.
 *
 * Hand-derived, no goldgen. exponentBits = 2 -> bias = 1, maxStored = 3, so the
 * LARGEST representable scale is 2^(3-1) = 4 and the source already sits on it.
 * mantissaBits = 16 -> qMax = 32767, and p = 1 - 2^-17 makes 1/(1-p) exactly
 * 2^17 (both operands are exact binary fractions, so the subtraction and the
 * reciprocal are exact). Pass 1 then sees absmax = 32767 * 4 * 2^17 =
 * 32767 * 2^19; 32767 * 2^19 / qMax = 2^19 needs E = 19, i.e. stored 20 -- far
 * past the cap, so BFP D6 saturates the destination exponent at 3 and its scale
 * stays 4. Pass 2's quotient for element 0 is therefore 32767 * 2^19 / 4 =
 * 32767 * 2^17 = 4294836224, which is more than INT32_MAX: rounding it FIRST
 * hands roundByMode a value no int32 can hold (C17 6.3.1.4 undefined). Clamped
 * in the float domain first, it saturates to qMax, which is exactly what BFP D6
 * promises. stubKeepEven keeps 0 and 2 (2 is a zero mantissa), drops 1 and 3.
 *
 * On arm64 the value assertions alone do NOT separate the two orders -- an
 * out-of-range fcvtzs saturates to INT32_MAX and clampInt32 then lands on the
 * same 32767 -- so the pre-clamp's RED lives in the ubsan preset
 * (float-cast-overflow). The assertions still pin the BFP D6 contract on every
 * host, and on x86-64 the unclamped cast returns INT32_MIN, which would flip
 * the sign and redden them on a plain build too. */
void testDropoutForwardTrainingBfpSaturatesAtTheExponentCap(void) {
    size_t dims[] = {1, 4};
    int32_t inCodes[4] = {32767, 5, 0, 7};
    uint8_t inExps[1] = {3}; /* the largest stored exponent at exponentBits = 2 */
    int32_t sentinel[4] = {-9, -9, -9, -9};
    uint8_t zeroState[1] = {0};
    tensor_t *input = buildBfpWireWithCodes(dims, 2, 16, 2, 1, 0, inCodes, inExps);
    tensor_t *output = buildBfpWireWithCodes(dims, 2, 16, 2, 1, 0, sentinel, zeroState);
    tensor_t *mask = buildBoolMask(4);

    quantization_t *fq = quantizationInitBfp(16, 2, HALF_AWAY);
    quantization_t *bq = quantizationInitBfp(16, 2, HALF_AWAY);
    dropoutConfig_t dcfg;
    initDropoutConfig(&dcfg, 0.99999237060546875f, mask, fq, bq); /* 1 - 2^-17 */
    dcfg.training = true;
    layerConfig_t lcfg;
    layer_t layer = makeDropoutLayer(&dcfg, &lcfg);

    bernoulliFillMaskFn_t saved = bernoulliGetFillMaskFn();
    bernoulliSetFillMaskFn(stubKeepEven);
    dropoutForward(&layer, input, output, NULL);
    bernoulliSetFillMaskFn(saved);

    int32_t got[4];
    unpackSignExtend(output->data, 16, 0, got, 4);
    int32_t expected[4] = {32767, 0, 0, 0};
    TEST_ASSERT_EQUAL_INT32_ARRAY_MESSAGE(expected, got, 4,
                                          "past the exponent cap the mantissa must SATURATE at "
                                          "qMax (BFP D6), never wrap or round out of int32 range");
    bfpQConfig_t *outQC = output->quantization->qConfig;
    TEST_ASSERT_EQUAL_UINT8_MESSAGE(3, outQC->exponents[0],
                                    "the derived exponent must clamp to the cap, not exceed it");

    freeQuantization(bq);
    freeQuantization(fq);
    freeTensor(mask);
    freeTensor(output);
    freeTensor(input);
}

/* Eval mode is the exponent-verbatim copy of R-P2's Relu forward: no mask, no
 * factor, so nothing is re-derived. */
void testDropoutForwardEvalIdentityBfp(void) {
    size_t dims[] = {1, kBfpDropoutInCodes_len};
    int32_t inCodes[8];
    for (size_t i = 0; i < kBfpDropoutInCodes_len; i++) {
        inCodes[i] = kBfpDropoutInCodes[i];
    }
    int32_t sentinel[8] = {-9, -9, -9, -9, -9, -9, -9, -9};
    uint8_t zeroState[2] = {127, 127};
    tensor_t *input = buildBfpWireWithCodes(
        dims, 2, (uint8_t)kBfpDropoutMantissaBits, (uint8_t)kBfpDropoutExponentBits,
        (size_t)kBfpDropoutNumGroups, (size_t)kBfpDropoutGroupSize, inCodes, kBfpDropoutInExps);
    tensor_t *output = buildBfpWireWithCodes(
        dims, 2, (uint8_t)kBfpDropoutMantissaBits, (uint8_t)kBfpDropoutExponentBits,
        (size_t)kBfpDropoutNumGroups, (size_t)kBfpDropoutGroupSize, sentinel, zeroState);
    tensor_t *mask = buildBoolMask(kBfpDropoutInCodes_len);

    quantization_t *fq = quantizationInitBfpGrouped(
        (uint8_t)kBfpDropoutMantissaBits, (uint8_t)kBfpDropoutExponentBits, HALF_AWAY,
        (size_t)kBfpDropoutNumGroups, (size_t)kBfpDropoutGroupSize);
    quantization_t *bq = quantizationInitBfpGrouped(
        (uint8_t)kBfpDropoutMantissaBits, (uint8_t)kBfpDropoutExponentBits, HALF_AWAY,
        (size_t)kBfpDropoutNumGroups, (size_t)kBfpDropoutGroupSize);
    dropoutConfig_t dcfg;
    initDropoutConfig(&dcfg, 0.5f, mask, fq, bq);
    dcfg.training = false;
    layerConfig_t lcfg;
    layer_t layer = makeDropoutLayer(&dcfg, &lcfg);

    dropoutForward(&layer, input, output, NULL);

    int32_t got[8];
    unpackSignExtend(output->data, (uint8_t)kBfpDropoutMantissaBits, 0, got,
                     kBfpDropoutInCodes_len);
    TEST_ASSERT_EQUAL_INT32_ARRAY_MESSAGE(kBfpDropoutInCodes, got, kBfpDropoutInCodes_len,
                                          "eval mode must copy the codes verbatim");
    bfpQConfig_t *outQC = output->quantization->qConfig;
    TEST_ASSERT_EQUAL_UINT8_MESSAGE(kBfpDropoutInExps[0], outQC->exponents[0],
                                    "eval mode must copy the exponents verbatim");
    TEST_ASSERT_EQUAL_UINT8_MESSAGE(kBfpDropoutInExps[1], outQC->exponents[1],
                                    "eval mode must copy the exponents verbatim");

    freeQuantization(bq);
    freeQuantization(fq);
    freeTensor(mask);
    freeTensor(output);
    freeTensor(input);
}

/* BFP epic PR4: eval-mode Dropout IN PLACE — the same wire
 * passed as input and output. It is constructible through the public entry
 * (requireBfpPairForArm compares a wire's geometry with its own and admits it),
 * so the verbatim carry must handle it: identity, no diagnostic, and above all
 * no memcpy(p, p, n), whose restrict-qualified parameters make the self-copy
 * formally undefined. This pins the CONTRACT (admitted + identity), not the UB:
 * a future implementer who copies the bridge's alias REJECT into the verbatim
 * path would turn a legal call into an exit(1), and this test is what stops
 * that. */
void testDropoutForwardEvalInPlaceBfpIsIdentity(void) {
    size_t dims[] = {1, kBfpDropoutInCodes_len};
    int32_t inCodes[8];
    for (size_t i = 0; i < kBfpDropoutInCodes_len; i++) {
        inCodes[i] = kBfpDropoutInCodes[i];
    }
    tensor_t *wire = buildBfpWireWithCodes(
        dims, 2, (uint8_t)kBfpDropoutMantissaBits, (uint8_t)kBfpDropoutExponentBits,
        (size_t)kBfpDropoutNumGroups, (size_t)kBfpDropoutGroupSize, inCodes, kBfpDropoutInExps);
    tensor_t *mask = buildBoolMask(kBfpDropoutInCodes_len);

    quantization_t *fq = quantizationInitBfpGrouped(
        (uint8_t)kBfpDropoutMantissaBits, (uint8_t)kBfpDropoutExponentBits, HALF_AWAY,
        (size_t)kBfpDropoutNumGroups, (size_t)kBfpDropoutGroupSize);
    dropoutConfig_t dcfg;
    initDropoutConfig(&dcfg, 0.5f, mask, fq, fq);
    dcfg.training = false;
    layerConfig_t lcfg;
    layer_t layer = makeDropoutLayer(&dcfg, &lcfg);

    dropoutForward(&layer, wire, wire, NULL);

    int32_t got[8];
    unpackSignExtend(wire->data, (uint8_t)kBfpDropoutMantissaBits, 0, got, kBfpDropoutInCodes_len);
    TEST_ASSERT_EQUAL_INT32_ARRAY_MESSAGE(kBfpDropoutInCodes, got, kBfpDropoutInCodes_len,
                                          "in-place eval must leave the codes untouched");
    bfpQConfig_t *qc = wire->quantization->qConfig;
    TEST_ASSERT_EQUAL_UINT8_MESSAGE(kBfpDropoutInExps[0], qc->exponents[0],
                                    "in-place eval must leave the exponents untouched");
    TEST_ASSERT_EQUAL_UINT8_MESSAGE(kBfpDropoutInExps[1], qc->exponents[1],
                                    "in-place eval must leave the exponents untouched");

    freeQuantization(fq);
    freeTensor(mask);
    freeTensor(wire);
}

static void fillMaskKeepEven(tensor_t *mask) {
    size_t n = calcNumberOfElementsByTensor(mask);
    for (size_t i = 0; i < n; i++) {
        tensorBoolSet(mask, i, (i % 2) == 0);
    }
}

void testBackwardFloatUsesMaskAndScale(void) {
    size_t n = 4;
    tensor_t *forwardInput = buildFloatTensor(n, (float[]){1.f, 1.f, 1.f, 1.f});
    float grad[] = {1.f, 2.f, 3.f, 4.f};
    tensor_t *loss = buildFloatTensor(n, grad);
    tensor_t *propLoss = buildFloatTensor(n, NULL);
    tensor_t *mask = buildBoolMask(n);
    fillMaskKeepEven(mask); // simulate the mask the forward pass produced

    quantization_t *fq = quantizationInitFloat();
    quantization_t *bq = quantizationInitFloat();
    dropoutConfig_t dcfg;
    initDropoutConfig(&dcfg, 0.5f, mask, fq, bq);
    dcfg.training = true;
    layerConfig_t lcfg;
    layer_t layer = makeDropoutLayer(&dcfg, &lcfg);

    dropoutBackward(&layer, forwardInput, loss, propLoss, NULL);

    float captured[4];
    for (size_t i = 0; i < n; i++) {
        captured[i] = ((float *)propLoss->data)[i];
    }

    freeQuantization(bq);
    freeQuantization(fq);
    freeTensor(mask);
    freeTensor(propLoss);
    freeTensor(loss);
    freeTensor(forwardInput);

    // s=2; kept idx: grad×2, dropped idx: 0.
    float expected[] = {2.f, 0.f, 6.f, 0.f};
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(expected, captured, n);
}

void testBackwardSymInt32UsesMaskAndScaleFold(void) {
    size_t n = 4;

    size_t *ldims = reserveMemory(sizeof(size_t));
    ldims[0] = n;
    size_t *lorder = reserveMemory(sizeof(size_t));
    setOrderOfDimsForNewTensor(1, lorder);
    shape_t *lshape = reserveMemory(sizeof(shape_t));
    setShape(lshape, ldims, 1, lorder);
    tensor_t *loss = initTensor(lshape, quantizationInitSymInt32(HALF_AWAY), NULL);
    int32_t gradInts[] = {5, 6, 7, 8};
    for (size_t i = 0; i < n; i++) {
        ((int32_t *)loss->data)[i] = gradInts[i];
    }
    ((symInt32QConfig_t *)loss->quantization->qConfig)->scale = odtTestScale(0.25f);

    size_t *pdims = reserveMemory(sizeof(size_t));
    pdims[0] = n;
    size_t *porder = reserveMemory(sizeof(size_t));
    setOrderOfDimsForNewTensor(1, porder);
    shape_t *pshape = reserveMemory(sizeof(shape_t));
    setShape(pshape, pdims, 1, porder);
    tensor_t *propLoss = initTensor(pshape, quantizationInitSymInt32(HALF_AWAY), NULL);

    tensor_t *mask = buildBoolMask(n);
    fillMaskKeepEven(mask);

    quantization_t *fq = quantizationInitSymInt32(HALF_AWAY);
    quantization_t *bq = quantizationInitSymInt32(HALF_AWAY);
    dropoutConfig_t dcfg;
    initDropoutConfig(&dcfg, 0.5f, mask, fq, bq);
    dcfg.training = true;
    layerConfig_t lcfg;
    layer_t layer = makeDropoutLayer(&dcfg, &lcfg);

    dropoutBackward(&layer, NULL, loss, propLoss, NULL);

    int32_t capturedInts[4];
    for (size_t i = 0; i < n; i++) {
        capturedInts[i] = ((int32_t *)propLoss->data)[i];
    }
    float outScale = odtScaleToFloat(((symInt32QConfig_t *)propLoss->quantization->qConfig)->scale);

    freeQuantization(bq);
    freeQuantization(fq);
    freeTensor(mask);
    freeTensor(propLoss);
    freeTensor(loss);

    int32_t expectedInts[] = {5, 0, 7, 0};
    TEST_ASSERT_EQUAL_INT32_ARRAY(expectedInts, capturedInts, n);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, 0.5f, outScale); // 0.25 × 2
}

void testCalcOutputShapeIsIdentity(void) {
    size_t *dims = reserveMemory(2 * sizeof(size_t));
    dims[0] = 2;
    dims[1] = 5;
    size_t *order = reserveMemory(2 * sizeof(size_t));
    setOrderOfDimsForNewTensor(2, order);
    shape_t *inShape = reserveMemory(sizeof(shape_t));
    setShape(inShape, dims, 2, order);

    size_t *odims = reserveMemory(2 * sizeof(size_t));
    size_t *oorder = reserveMemory(2 * sizeof(size_t));
    shape_t *outShape = reserveMemory(sizeof(shape_t));
    outShape->dimensions = odims;
    outShape->orderOfDimensions = oorder;
    outShape->numberOfDimensions = 0;

    tensor_t *mask = buildBoolMask(10);
    quantization_t *fq = quantizationInitFloat();
    quantization_t *bq = quantizationInitFloat();
    dropoutConfig_t dcfg;
    initDropoutConfig(&dcfg, 0.5f, mask, fq, bq);
    layerConfig_t lcfg;
    layer_t layer = makeDropoutLayer(&dcfg, &lcfg);

    dropoutCalcOutputShape(&layer, inShape, outShape);

    size_t nd = outShape->numberOfDimensions;
    size_t d0 = outShape->dimensions[0];
    size_t d1 = outShape->dimensions[1];

    freeQuantization(bq);
    freeQuantization(fq);
    freeTensor(mask);
    freeReservedMemory(outShape);
    freeReservedMemory(oorder);
    freeReservedMemory(odims);
    freeReservedMemory(inShape);
    freeReservedMemory(order);
    freeReservedMemory(dims);

    TEST_ASSERT_EQUAL_UINT(2, nd);
    TEST_ASSERT_EQUAL_UINT(2, d0);
    TEST_ASSERT_EQUAL_UINT(5, d1);
}

void testFactoryBuildsAndForwards(void) {
    size_t n = 3;
    float in[] = {4.f, 5.f, 6.f};
    tensor_t *input = buildFloatTensor(n, in);
    tensor_t *output = buildFloatTensor(n, NULL);
    tensor_t *mask = buildBoolMask(n);
    quantization_t *fq = quantizationInitFloat();
    quantization_t *bq = quantizationInitFloat();

    layer_t *layer = dropoutLayerInit(0.5f, mask, fq, bq);
    bool typeOk = (layer->type == DROPOUT);
    float pOk = layer->config->dropout->p;
    bool trainingDefaultFalse = (layer->config->dropout->training == false);

    layerFunctions[DROPOUT].forward(layer, input, output, NULL); // eval → identity
    float captured[3];
    for (size_t i = 0; i < n; i++) {
        captured[i] = ((float *)output->data)[i];
    }

    freeDropoutLayer(layer);
    freeQuantization(bq);
    freeQuantization(fq);
    freeTensor(mask);
    freeTensor(output);
    freeTensor(input);

    TEST_ASSERT_TRUE(typeOk);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, 0.5f, pOk);
    TEST_ASSERT_TRUE(trainingDefaultFalse);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(in, captured, n);
}

void testForwardTrainingP0KeepsAllNoScale(void) {
    size_t n = 4;
    float in[] = {1.f, 2.f, 3.f, 4.f};
    tensor_t *input = buildFloatTensor(n, in);
    tensor_t *output = buildFloatTensor(n, NULL);
    tensor_t *mask = buildBoolMask(n);

    quantization_t *fq = quantizationInitFloat();
    quantization_t *bq = quantizationInitFloat();
    dropoutConfig_t dcfg;
    initDropoutConfig(&dcfg, 0.0f, mask, fq, bq);
    dcfg.training = true;
    layerConfig_t lcfg;
    layer_t layer = makeDropoutLayer(&dcfg, &lcfg);

    // p=0 → reference sampler fills probTrue=1.0 → all keep; scale=1/(1-0)=1 → identity.
    // The sampler still draws once per element, so the layer needs a key.
    layerExec_t exec = {.key = rngKeyFromSeed(DROPOUT_EXEC_TEST_SEED)};
    bernoulliFillMaskFn_t saved = bernoulliGetFillMaskFn();
    bernoulliSetFillMaskFn(bernoulliFillMaskReference);
    dropoutForward(&layer, input, output, &exec);
    bernoulliSetFillMaskFn(saved);

    float captured[4];
    for (size_t i = 0; i < n; i++) {
        captured[i] = ((float *)output->data)[i];
    }
    freeQuantization(bq);
    freeQuantization(fq);
    freeTensor(mask);
    freeTensor(output);
    freeTensor(input);

    TEST_ASSERT_EQUAL_FLOAT_ARRAY(in, captured, n);
}

void testForwardTrainingFloatP025Scale(void) {
    size_t n = 4;
    float in[] = {4.f, 8.f, 12.f, 16.f};
    tensor_t *input = buildFloatTensor(n, in);
    tensor_t *output = buildFloatTensor(n, NULL);
    tensor_t *mask = buildBoolMask(n);

    quantization_t *fq = quantizationInitFloat();
    quantization_t *bq = quantizationInitFloat();
    dropoutConfig_t dcfg;
    initDropoutConfig(&dcfg, 0.25f, mask, fq, bq);
    dcfg.training = true;
    layerConfig_t lcfg;
    layer_t layer = makeDropoutLayer(&dcfg, &lcfg);

    bernoulliFillMaskFn_t saved = bernoulliGetFillMaskFn();
    bernoulliSetFillMaskFn(stubKeepEven);
    dropoutForward(&layer, input, output, NULL);
    bernoulliSetFillMaskFn(saved);

    float captured[4];
    for (size_t i = 0; i < n; i++) {
        captured[i] = ((float *)output->data)[i];
    }
    freeQuantization(bq);
    freeQuantization(fq);
    freeTensor(mask);
    freeTensor(output);
    freeTensor(input);

    // s = 1/(1-0.25) = 1.33333; keep even idx (×s), drop odd → 0.
    float expected[] = {5.33333f, 0.f, 16.0f, 0.f};
    for (size_t i = 0; i < n; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-3f, expected[i], captured[i]);
    }
}

/* The backward's dx carries its dy's config (remat D63), so the copy follows dy's dtype, not
 * propLossMath: a FLOAT32-declared Dropout fed SYM_INT32 wires masks codes and folds 1/(1-p)
 * into the scale; a SYM_INT32-declared one fed FLOAT32 wires masks and scales floats. */
void testDropoutBackwardFollowsTheGradientsDtype(void) {
    tensor_t *mask = buildBoolMask(4);
    fillMaskKeepEven(mask);
    quantization_t *floatQ = quantizationInitFloat();
    quantization_t *symQ = quantizationInitSymInt32(HALF_AWAY);
    layerConfig_t lcfg;
    dropoutConfig_t dcfg;

    initDropoutConfig(&dcfg, 0.5f, mask, floatQ, floatQ);
    dcfg.training = true;
    layer_t layer = makeDropoutLayer(&dcfg, &lcfg);
    tensor_t *dyCodes = buildWire1D(4, quantizationInitSymInt32(HALF_AWAY));
    tensor_t *dxCodes = buildWire1D(4, quantizationInitSymInt32(HALF_AWAY));
    memcpy(dyCodes->data, (int32_t[]){5, 6, 7, 8}, sizeof(int32_t[4]));
    ((symInt32QConfig_t *)dyCodes->quantization->qConfig)->scale = odtTestScale(0.25f);
    dropoutBackward(&layer, NULL, dyCodes, dxCodes, NULL);
    TEST_ASSERT_EQUAL_INT32_ARRAY(((int32_t[]){5, 0, 7, 0}), (int32_t *)dxCodes->data, 4);
    TEST_ASSERT_EQUAL_FLOAT(
        0.5f, odtScaleToFloat(((symInt32QConfig_t *)dxCodes->quantization->qConfig)->scale));

    initDropoutConfig(&dcfg, 0.5f, mask, symQ, symQ);
    dcfg.training = true;
    layer = makeDropoutLayer(&dcfg, &lcfg);
    tensor_t *dy = buildFloatTensor(4, (float[]){1.f, 2.f, 3.f, 4.f});
    tensor_t *dx = buildFloatTensor(4, NULL);
    dropoutBackward(&layer, NULL, dy, dx, NULL);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(((float[]){2.f, 0.f, 6.f, 0.f}), (float *)dx->data, 4);

    freeTensor(dx);
    freeTensor(dy);
    freeTensor(dxCodes);
    freeTensor(dyCodes);
    freeQuantization(symQ);
    freeQuantization(floatQ);
    freeTensor(mask);
}

/* dy and dx of different dtypes cannot be one masked copy: the backward exits. */
void testDropoutBackwardExitsOnAGradientPairOfTwoDtypes(void) {
    tensor_t *mask = buildBoolMask(4);
    fillMaskKeepEven(mask);
    quantization_t *floatQ = quantizationInitFloat();
    dropoutConfig_t dcfg;
    initDropoutConfig(&dcfg, 0.5f, mask, floatQ, floatQ);
    dcfg.training = true;
    layerConfig_t lcfg;
    layer_t layer = makeDropoutLayer(&dcfg, &lcfg);
    tensor_t *dy = buildFloatTensor(4, (float[]){1.f, 2.f, 3.f, 4.f});
    tensor_t *dx = buildWire1D(4, quantizationInitSymInt32(HALF_AWAY));
    ASSERT_EXITS_WITH_OUTPUT(1, "Dropout backward: dy and dx must share a dtype",
                             dropoutBackward(&layer, NULL, dy, dx, NULL));
    freeTensor(dx);
    freeTensor(dy);
    freeQuantization(floatQ);
    freeTensor(mask);
}

/* The backward's BFP arm is the forward's bridge on the loss wire, so it reuses the forward's gold:
 * same mask (pre-filled, since the backward never draws), same factor, same fresh per-group
 * derive. */
void testDropoutBackwardBfpArmDispatchesThroughDropoutBackward(void) {
    size_t dims[] = {1, kBfpDropoutInCodes_len};
    int32_t lossCodes[8];
    for (size_t i = 0; i < kBfpDropoutInCodes_len; i++) {
        lossCodes[i] = kBfpDropoutInCodes[i];
    }
    int32_t sentinel[8] = {-9, -9, -9, -9, -9, -9, -9, -9};
    uint8_t zeroState[2] = {127, 127};
    tensor_t *loss = buildBfpWireWithCodes(
        dims, 2, (uint8_t)kBfpDropoutMantissaBits, (uint8_t)kBfpDropoutExponentBits,
        (size_t)kBfpDropoutNumGroups, (size_t)kBfpDropoutGroupSize, lossCodes, kBfpDropoutInExps);
    tensor_t *propLoss = buildBfpWireWithCodes(
        dims, 2, (uint8_t)kBfpDropoutMantissaBits, (uint8_t)kBfpDropoutExponentBits,
        (size_t)kBfpDropoutNumGroups, (size_t)kBfpDropoutGroupSize, sentinel, zeroState);
    tensor_t *mask = buildBoolMask(kBfpDropoutInCodes_len);
    fillMaskKeepEven(mask); /* the pattern the forward would have produced */

    quantization_t *fq = quantizationInitBfpGrouped(
        (uint8_t)kBfpDropoutMantissaBits, (uint8_t)kBfpDropoutExponentBits, HALF_AWAY,
        (size_t)kBfpDropoutNumGroups, (size_t)kBfpDropoutGroupSize);
    quantization_t *bq = quantizationInitBfpGrouped(
        (uint8_t)kBfpDropoutMantissaBits, (uint8_t)kBfpDropoutExponentBits, HALF_AWAY,
        (size_t)kBfpDropoutNumGroups, (size_t)kBfpDropoutGroupSize);
    dropoutConfig_t dcfg;
    initDropoutConfig(&dcfg, 0.5f, mask, fq, bq);
    dcfg.training = true;
    layerConfig_t lcfg;
    layer_t layer = makeDropoutLayer(&dcfg, &lcfg);

    dropoutBackward(&layer, NULL, loss, propLoss, NULL);

    int32_t got[8];
    unpackSignExtend(propLoss->data, (uint8_t)kBfpDropoutMantissaBits, 0, got,
                     kBfpDropoutOutCodes_len);
    TEST_ASSERT_EQUAL_INT32_ARRAY_MESSAGE(kBfpDropoutOutCodes, got, kBfpDropoutOutCodes_len,
                                          "masked+scaled grad codes must match the goldgen");
    bfpQConfig_t *propQC = propLoss->quantization->qConfig;
    TEST_ASSERT_EQUAL_UINT8_MESSAGE(kBfpDropoutOutExps[0], propQC->exponents[0],
                                    "group 0 exponent must be RE-DERIVED, not copied");
    TEST_ASSERT_EQUAL_UINT8_MESSAGE(kBfpDropoutOutExps[1], propQC->exponents[1],
                                    "group 1 exponent must be RE-DERIVED, not copied");

    freeQuantization(bq);
    freeQuantization(fq);
    freeTensor(mask);
    freeTensor(propLoss);
    freeTensor(loss);
}

/* Each arm raw-views its own storage dtype: the FLOAT32 arm rejects a BFP or SYM_INT32 wire, and
 * the ARITH_BFP arm a non-BFP wire and a differing block grid. */
void testDropoutRejectsWiresOutsideTheArmDtype(void) {
    size_t dims[] = {1, 8};
    tensor_t *bfpA = buildBfpWireWithCodes(dims, 2, 6, 8, 2, 4, NULL, NULL);
    tensor_t *otherGrid = buildBfpWireWithCodes(dims, 2, 6, 8, 4, 2, NULL, NULL);
    tensor_t *floatWire = buildFloatTensor(8, NULL);
    tensor_t *mask = buildBoolMask(8);
    quantization_t *fq = quantizationInitFloat();
    dropoutConfig_t floatCfg;
    initDropoutConfig(&floatCfg, 0.5f, mask, fq, fq);
    layerConfig_t floatLc;
    layer_t floatLayer = makeDropoutLayer(&floatCfg, &floatLc);

    ASSERT_EXITS_WITH_FAILURE(dropoutForward(&floatLayer, bfpA, floatWire, NULL));
    ASSERT_EXITS_WITH_FAILURE(dropoutBackward(&floatLayer, NULL, bfpA, floatWire, NULL));
    size_t *symDims = reserveMemory(sizeof(size_t));
    symDims[0] = 8;
    size_t *symOrder = reserveMemory(sizeof(size_t));
    setOrderOfDimsForNewTensor(1, symOrder);
    shape_t *symShape = reserveMemory(sizeof(shape_t));
    setShape(symShape, symDims, 1, symOrder);
    tensor_t *symWire = initTensor(symShape, quantizationInitSymInt32(HALF_AWAY), NULL);
    ASSERT_EXITS_WITH_OUTPUT(1, "Dropout forward: arithmetic 0 requires dtype",
                             dropoutForward(&floatLayer, symWire, floatWire, NULL));
    freeTensor(symWire);

    quantization_t *bq = quantizationInitBfpGrouped(6, 8, HALF_AWAY, 2, 4);
    dropoutConfig_t bfpCfg;
    initDropoutConfig(&bfpCfg, 0.5f, mask, bq, bq);
    layerConfig_t bfpLc;
    layer_t bfpLayer = makeDropoutLayer(&bfpCfg, &bfpLc);

    ASSERT_EXITS_WITH_FAILURE(dropoutForward(&bfpLayer, floatWire, bfpA, NULL));
    ASSERT_EXITS_WITH_FAILURE(dropoutForward(&bfpLayer, bfpA, otherGrid, NULL));
    ASSERT_EXITS_WITH_FAILURE(dropoutBackward(&bfpLayer, NULL, bfpA, otherGrid, NULL));

    freeQuantization(bq);
    freeQuantization(fq);
    freeTensor(mask);
    freeTensor(floatWire);
    freeTensor(otherGrid);
    freeTensor(bfpA);
}

/* Unequal element counts under two per-tensor {1, 0} grids, which compare equal field for field:
 * only the count gate sees them. */
void testDropoutBfpRejectsUnequalCounts(void) {
    size_t longDims[] = {1, 8};
    size_t shortDims[] = {1, 4};
    tensor_t *longWire = buildBfpWireWithCodes(longDims, 2, 6, 8, 1, 0, NULL, NULL);
    tensor_t *shortWire = buildBfpWireWithCodes(shortDims, 2, 6, 8, 1, 0, NULL, NULL);
    tensor_t *mask = buildBoolMask(8);
    quantization_t *perTensorQ = quantizationInitBfp(6, 8, HALF_AWAY);
    dropoutConfig_t cfg;
    initDropoutConfig(&cfg, 0.5f, mask, perTensorQ, perTensorQ);
    layerConfig_t lc;
    layer_t layer = makeDropoutLayer(&cfg, &lc);

    ASSERT_EXITS_WITH_OUTPUT(1, "Dropout forward: BFP wires must hold the same number",
                             dropoutForward(&layer, longWire, shortWire, NULL));
    ASSERT_EXITS_WITH_OUTPUT(1, "Dropout backward: BFP wires must hold the same number",
                             dropoutBackward(&layer, NULL, longWire, shortWire, NULL));

    freeQuantization(perTensorQ);
    freeTensor(mask);
    freeTensor(shortWire);
    freeTensor(longWire);
}

/* ---- keyed draws: the BFP bridge of each phase ---- */

/* The states from the Python mirror, tags as numbers (FORWARD 4, BACKWARD 5,
 * DROPOUT_BRIDGE 14):
 *   uv run python -c "from examples._shared.keyed_rng import fold, key_from_seed as kfs,
 *   open_stream as o; print(hex(o(fold(fold(kfs(0xd0b1), 4, 0), 14, 0))),
 *   hex(o(fold(fold(kfs(0xd0b2), 5, 0), 14, 0))))" */
#define BRIDGE_FORWARD_SEED 0xd0b1u
#define BRIDGE_FORWARD_STATE 0xaa106a14u
#define BRIDGE_BACKWARD_SEED 0xd0b2u
#define BRIDGE_BACKWARD_STATE 0xd4a51fc5u
#define BRIDGE_N 16

/* No code is a multiple of 3: the 4/3 rescale (p = 0.25) leaves every value
 * between two codes of the fresh grid, so each element goes up or down with
 * its own draw. Two groups of 8. */
static int32_t kBridgeCodes[BRIDGE_N] = {95, -94, 91, -89, 88, -86, 85, -83,
                                         82, -80, 79, -77, 76, -74, 73, -71};

static void stubKeepAll(tensor_t *mask, float probTrue, rngStream_t *rs) {
    (void)probTrue;
    (void)rs;
    for (size_t i = 0; i < calcNumberOfElementsByTensor(mask); i++) {
        tensorBoolSet(mask, i, true);
    }
}

/* One SR bridge (p = 0.25, every element kept) under the key of seed: the
 * training forward (its mask stubbed to keep all) or the backward. got = the
 * output codes; expected = roundByMode on the documented bridge stream of that
 * phase, applied to each element's value on the source grid divided by the
 * scale of the output's fresh group exponent. */
static void runBfpBridge(bool backward, uint64_t seed, int32_t got[BRIDGE_N],
                         int32_t expected[BRIDGE_N]) {
    size_t dims[] = {1, BRIDGE_N};
    uint8_t exponents[2] = {127, 127};
    tensor_t *src = buildBfpWireWithCodes(dims, 2, 8, 8, 2, 8, kBridgeCodes, exponents);
    tensor_t *dst = buildBfpWireWithCodes(dims, 2, 8, 8, 2, 8, NULL, exponents);
    bfpQConfig_t *dstQC = dst->quantization->qConfig;
    dstQC->roundingMode = SR_HALF_AWAY;
    tensor_t *mask = buildBoolMask(BRIDGE_N);
    stubKeepAll(mask, 1.f, NULL);
    quantization_t *fq = quantizationInitBfpGrouped(8, 8, HALF_AWAY, 2, 8);
    quantization_t *bq = quantizationInitBfpGrouped(8, 8, HALF_AWAY, 2, 8);
    dropoutConfig_t dcfg;
    initDropoutConfig(&dcfg, 0.25f, mask, fq, bq);
    dcfg.training = true;
    layerConfig_t lcfg;
    layer_t layer = makeDropoutLayer(&dcfg, &lcfg);
    const layerExec_t exec = {.key = rngKeyFromSeed(seed)};

    if (backward) {
        dropoutBackward(&layer, NULL, src, dst, &exec);
    } else {
        bernoulliFillMaskFn_t saved = bernoulliGetFillMaskFn();
        bernoulliSetFillMaskFn(stubKeepAll);
        dropoutForward(&layer, src, dst, &exec);
        bernoulliSetFillMaskFn(saved);
    }

    unpackSignExtend(dst->data, 8, 0, got, BRIDGE_N);
    rngStream_t bridge = keyedPurposeStream(seed, backward ? RNG_TAG_BACKWARD : RNG_TAG_FORWARD,
                                            RNG_TAG_DROPOUT_BRIDGE);
    const float factor = 1.0f / (1.0f - 0.25f);
    for (size_t i = 0; i < BRIDGE_N; i++) {
        const float v = (float)kBridgeCodes[i] * ldexpf(1.f, 127 - bfpExponentBias(dstQC)) * factor;
        expected[i] = roundByMode(v / bfpGroupScale(dstQC, i / 8), SR_HALF_AWAY, &bridge);
    }
    freeQuantization(bq);
    freeQuantization(fq);
    freeTensor(mask);
    freeTensor(dst);
    freeTensor(src);
}

/* The training forward's BFP bridge draws from the DROPOUT_BRIDGE stream of
 * the FORWARD phase. */
void testDropoutBfpForwardBridgeRoundsWithItsForwardBridgeStream(void) {
    int32_t got[BRIDGE_N];
    int32_t expected[BRIDGE_N];

    runBfpBridge(false, BRIDGE_FORWARD_SEED, got, expected);

    TEST_ASSERT_EQUAL_HEX32(
        BRIDGE_FORWARD_STATE,
        keyedPurposeStream(BRIDGE_FORWARD_SEED, RNG_TAG_FORWARD, RNG_TAG_DROPOUT_BRIDGE).state);
    TEST_ASSERT_EQUAL_INT32_ARRAY(expected, got, BRIDGE_N);
}

/* The backward's BFP bridge draws from the DROPOUT_BRIDGE stream of the
 * BACKWARD phase. */
void testDropoutBfpBackwardBridgeRoundsWithItsBackwardBridgeStream(void) {
    int32_t got[BRIDGE_N];
    int32_t expected[BRIDGE_N];

    runBfpBridge(true, BRIDGE_BACKWARD_SEED, got, expected);

    TEST_ASSERT_EQUAL_HEX32(
        BRIDGE_BACKWARD_STATE,
        keyedPurposeStream(BRIDGE_BACKWARD_SEED, RNG_TAG_BACKWARD, RNG_TAG_DROPOUT_BRIDGE).state);
    TEST_ASSERT_EQUAL_INT32_ARRAY(expected, got, BRIDGE_N);
}

/* Two headers over one block: loss and propLoss keep their own tensor_t, shape
 * and quantization but share `block`, as an in-place dx plan binds a
 * backward's gradIn and gradOut. */
static void initTwoHeadersOverOneBlock(void *block, shape_t *lossShape, quantization_t *lossQ,
                                       shape_t *propLossShape, quantization_t *propLossQ,
                                       tensor_t *loss, tensor_t *propLoss) {
    setTensorValues(loss, (uint8_t *)block, lossShape, lossQ, NULL);
    setTensorValues(propLoss, (uint8_t *)block, propLossShape, propLossQ, NULL);
}

/* The FLOAT32 backward reads and writes index by index, so propLoss may share
 * loss's bytes: the aliased run leaves exactly the bytes the disjoint run
 * writes (the values of testBackwardFloatUsesMaskAndScale). */
void testDropoutBackwardFloatAliasedMatchesDisjoint(void) {
    size_t dims[] = {4};
    size_t order[] = {0};
    shape_t lossShape = {.numberOfDimensions = 1, .dimensions = dims, .orderOfDimensions = order};
    shape_t propLossShape = lossShape;
    quantization_t lossQ;
    quantization_t propLossQ;
    initFloat32Quantization(&lossQ);
    initFloat32Quantization(&propLossQ);
    tensor_t *mask = buildBoolMask(4);
    fillMaskKeepEven(mask);
    quantization_t *fq = quantizationInitFloat();
    quantization_t *bq = quantizationInitFloat();
    dropoutConfig_t dcfg;
    initDropoutConfig(&dcfg, 0.5f, mask, fq, bq);
    dcfg.training = true;
    layerConfig_t lcfg;
    layer_t layer = makeDropoutLayer(&dcfg, &lcfg);

    float lossData[4] = {1.f, 2.f, 3.f, 4.f};
    float disjointData[4] = {0};
    tensor_t loss;
    tensor_t propLoss;
    setTensorValues(&loss, (uint8_t *)lossData, &lossShape, &lossQ, NULL);
    setTensorValues(&propLoss, (uint8_t *)disjointData, &propLossShape, &propLossQ, NULL);
    dropoutBackward(&layer, NULL, &loss, &propLoss, NULL);

    float block[4] = {1.f, 2.f, 3.f, 4.f};
    tensor_t aliasLoss;
    tensor_t aliasPropLoss;
    initTwoHeadersOverOneBlock(block, &lossShape, &lossQ, &propLossShape, &propLossQ, &aliasLoss,
                               &aliasPropLoss);
    dropoutBackward(&layer, NULL, &aliasLoss, &aliasPropLoss, NULL);

    freeQuantization(bq);
    freeQuantization(fq);
    freeTensor(mask);

    float expected[4] = {2.f, 0.f, 6.f, 0.f};
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(expected, disjointData, 4);
    TEST_ASSERT_EQUAL_MEMORY(disjointData, block, sizeof block);
}

/* The SYM_INT32 backward copies codes index by index and folds the 1/(1-p)
 * factor into propLoss's own scale. Aliased, the codes equal the disjoint
 * run's, the propLoss scale is bit-equal to it, and the loss header's scale is
 * unchanged. */
void testDropoutBackwardSymInt32AliasedMatchesDisjoint(void) {
    const float lossScale = 0.25f;
    size_t dims[] = {4};
    size_t order[] = {0};
    shape_t lossShape = {.numberOfDimensions = 1, .dimensions = dims, .orderOfDimensions = order};
    shape_t propLossShape = lossShape;
    symInt32QConfig_t qc[4];
    quantization_t q[4]; /* loss, propLoss, aliased loss, aliased propLoss */
    for (size_t i = 0; i < 4; i++) {
        initSymInt32QConfig(HALF_AWAY, &qc[i]);
        qc[i].scale = odtTestScale(1.f);
        initSymInt32Quantization(&qc[i], &q[i]);
    }
    qc[0].scale = odtTestScale(lossScale);
    qc[2].scale = odtTestScale(lossScale);
    tensor_t *mask = buildBoolMask(4);
    fillMaskKeepEven(mask);
    quantization_t *fq = quantizationInitSymInt32(HALF_AWAY);
    quantization_t *bq = quantizationInitSymInt32(HALF_AWAY);
    dropoutConfig_t dcfg;
    initDropoutConfig(&dcfg, 0.5f, mask, fq, bq);
    dcfg.training = true;
    layerConfig_t lcfg;
    layer_t layer = makeDropoutLayer(&dcfg, &lcfg);

    int32_t lossCodes[4] = {5, 6, 7, 8};
    int32_t disjointCodes[4] = {0};
    tensor_t loss;
    tensor_t propLoss;
    setTensorValues(&loss, (uint8_t *)lossCodes, &lossShape, &q[0], NULL);
    setTensorValues(&propLoss, (uint8_t *)disjointCodes, &propLossShape, &q[1], NULL);
    dropoutBackward(&layer, NULL, &loss, &propLoss, NULL);

    int32_t block[4] = {5, 6, 7, 8};
    tensor_t aliasLoss;
    tensor_t aliasPropLoss;
    initTwoHeadersOverOneBlock(block, &lossShape, &q[2], &propLossShape, &q[3], &aliasLoss,
                               &aliasPropLoss);
    dropoutBackward(&layer, NULL, &aliasLoss, &aliasPropLoss, NULL);

    freeQuantization(bq);
    freeQuantization(fq);
    freeTensor(mask);

    int32_t expected[4] = {5, 0, 7, 0};
    TEST_ASSERT_EQUAL_INT32_ARRAY(expected, disjointCodes, 4);
    TEST_ASSERT_EQUAL_MEMORY(disjointCodes, block, sizeof block);
    TEST_ASSERT_EQUAL_MEMORY(&qc[1].scale, &qc[3].scale, sizeof(odtScale_t));
    TEST_ASSERT_EQUAL_MEMORY(&lossScale, &(float){odtScaleToFloat(qc[2].scale)}, sizeof(float));
}

static tensor_t *buildSymInt32Tensor(size_t n) {
    size_t *dims = reserveMemory(sizeof(size_t));
    dims[0] = n;
    size_t *order = reserveMemory(sizeof(size_t));
    setOrderOfDimsForNewTensor(1, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, dims, 1, order);
    return initTensor(shape, quantizationInitSymInt32(HALF_AWAY), NULL);
}

/* Coefficient class: the 1/(1-p) fold is canonicalized NEAREST and multiplied
 * into the canonical wire scale with odtScaleMul (one rounding each). p = 0 is
 * a valid probability: its factor is exactly one, so the scale carries over
 * unchanged. Forward and backward fold the same way. */
static void assertSymInt32FoldFor(float p) {
    const odtScale_t inS = {.m = 24561, .e = -20};
    const float inScale = odtScaleToFloat(inS);
    const float expected = odtScaleToFloat(odtScaleMul(
        inS, odtScaleFromFloat(1.0f / (1.0f - p), ODT_SCALE_NEAREST), ODT_SCALE_NEAREST));

    size_t n = 4;
    tensor_t *in = buildSymInt32Tensor(n);
    tensor_t *out = buildSymInt32Tensor(n);
    for (size_t i = 0; i < n; i++) {
        ((int32_t *)in->data)[i] = (int32_t)(i * 7) - 9;
    }
    ((symInt32QConfig_t *)in->quantization->qConfig)->scale = odtTestScale(inScale);

    tensor_t *mask = buildBoolMask(n);
    quantization_t *fq = quantizationInitSymInt32(HALF_AWAY);
    quantization_t *bq = quantizationInitSymInt32(HALF_AWAY);
    dropoutConfig_t dcfg;
    initDropoutConfig(&dcfg, p, mask, fq, bq);
    dcfg.training = true;
    layerConfig_t lcfg;
    layer_t layer = makeDropoutLayer(&dcfg, &lcfg);

    bernoulliFillMaskFn_t saved = bernoulliGetFillMaskFn();
    bernoulliSetFillMaskFn(stubKeepEven);
    dropoutForward(&layer, in, out, NULL);
    bernoulliSetFillMaskFn(saved);
    float fwdScale = odtScaleToFloat(((symInt32QConfig_t *)out->quantization->qConfig)->scale);

    dropoutBackward(&layer, NULL, in, out, NULL);
    float bwdScale = odtScaleToFloat(((symInt32QConfig_t *)out->quantization->qConfig)->scale);

    freeQuantization(bq);
    freeQuantization(fq);
    freeTensor(mask);
    freeTensor(out);
    freeTensor(in);

    TEST_ASSERT_EQUAL_MEMORY(&expected, &fwdScale, sizeof(float));
    TEST_ASSERT_EQUAL_MEMORY(&expected, &bwdScale, sizeof(float));
}

void testSymInt32ScaleFoldIsCanonicalNearest(void) {
    assertSymInt32FoldFor(0.0f);
    assertSymInt32FoldFor(0.3f);
}

/* The mask accessors trust a BOOL mask, so the entry rejects any other dtype. */
void testDropoutLayerInitRejectsANonBoolMask(void) {
    tensor_t *floatMask = buildFloatTensor(4, NULL);
    ASSERT_EXITS_WITH_OUTPUT(
        1, "Dropout: mask must be a caller-allocated BOOL tensor",
        dropoutLayerInit(0.5f, floatMask, quantizationInitFloat(), quantizationInitFloat()));
    freeTensor(floatMask);
}

/* The mask is walked over the wire's count, and construction does not know the runtime input, so
 * each direction checks the lengths; the forward checks before the mask is filled. */
void testDropoutRejectsAMaskOfOtherLength(void) {
    tensor_t *wireA = buildFloatTensor(8, NULL);
    tensor_t *wireB = buildFloatTensor(8, NULL);
    tensor_t *mask = buildBoolMask(4);
    quantization_t *q = quantizationInitFloat();
    dropoutConfig_t cfg;
    initDropoutConfig(&cfg, 0.5f, mask, q, q);
    cfg.training = true;
    layerConfig_t lc;
    layer_t layer = makeDropoutLayer(&cfg, &lc);

    ASSERT_EXITS_WITH_OUTPUT(1, "Dropout forward: mask element count (4) does not match",
                             dropoutForward(&layer, wireA, wireB, NULL));
    ASSERT_EXITS_WITH_OUTPUT(1, "Dropout backward: mask element count (4) does not match",
                             dropoutBackward(&layer, NULL, wireA, wireB, NULL));

    freeQuantization(q);
    freeTensor(mask);
    freeTensor(wireB);
    freeTensor(wireA);
}

/* The scale 1/(1-p) needs p in [0, 1); NaN fails the same predicate. */
void testDropoutLayerInitRejectsAnOutOfRangeP(void) {
    tensor_t *mask = buildBoolMask(4);
    quantization_t *q = quantizationInitFloat();
    const float bad[] = {1.0f, -0.25f, NAN};
    for (size_t i = 0; i < 3; i++) {
        ASSERT_EXITS_WITH_OUTPUT(1, "Dropout: p must be in [0, 1)",
                                 dropoutLayerInit(bad[i], mask, q, q));
    }
    freeQuantization(q);
    freeTensor(mask);
}

/* ---- packed SYM / ASYM wires (code domain) ---- */

/* An ASYM wire's 0 is its zero point: a dropped element holds z (12 forward, dy's 20 backward),
 * the kept codes stay and 1/(1-p) folds into the scale, as the SYM_INT32 arm folds it. The
 * factory maps an ASYM template to the code-domain arithmetic. */
void testDropoutPackedAsymDroppedElementsHoldTheZeroPoint(void) {
    tensor_t *mask = buildBoolMask(4);
    quantization_t *q = quantizationInitAsym(8, HALF_AWAY);
    dropoutConfig_t dcfg;
    initDropoutConfig(&dcfg, 0.5f, mask, q, q);
    TEST_ASSERT_EQUAL_INT(ARITH_SYM_INT32, dcfg.forwardMath.type);
    TEST_ASSERT_EQUAL_INT(ARITH_SYM_INT32, dcfg.propLossMath.type);
    dcfg.training = true;
    layerConfig_t lcfg;
    layer_t layer = makeDropoutLayer(&dcfg, &lcfg);
    packedWire_t inW;
    packedWire_t outW;
    tensor_t *in = packedWireInit(&inW, ASYM, 8, (int32_t[]){30, 5, 40, 200}, 4, 0.25f, 12);
    tensor_t *out = packedWireInit(&outW, ASYM, 8, (int32_t[]){0, 0, 0, 0}, 4, 1.f, 0);

    bernoulliFillMaskFn_t saved = bernoulliGetFillMaskFn();
    bernoulliSetFillMaskFn(stubKeepEven);
    dropoutForward(&layer, in, out, NULL);
    bernoulliSetFillMaskFn(saved);

    int32_t got[4];
    packedWireCodes(&outW, got);
    TEST_ASSERT_EQUAL_INT32_ARRAY(((int32_t[]){30, 12, 40, 12}), got, 4);
    TEST_ASSERT_EQUAL_FLOAT(0.5f, packedWireScale(&outW));
    TEST_ASSERT_EQUAL_UINT16(12, outW.zeroPoint);

    packedWire_t dyW;
    packedWire_t dxW;
    tensor_t *dy = packedWireInit(&dyW, ASYM, 8, (int32_t[]){1, 2, 3, 4}, 4, 0.125f, 20);
    tensor_t *dx = packedWireInit(&dxW, ASYM, 8, (int32_t[]){0, 0, 0, 0}, 4, 1.f, 0);
    dropoutBackward(&layer, NULL, dy, dx, NULL);
    packedWireCodes(&dxW, got);
    TEST_ASSERT_EQUAL_INT32_ARRAY(((int32_t[]){1, 20, 3, 20}), got, 4);
    TEST_ASSERT_EQUAL_FLOAT(0.25f, packedWireScale(&dxW));
    TEST_ASSERT_EQUAL_UINT16(20, dxW.zeroPoint);

    freeQuantization(q);
    freeTensor(mask);
}

/* Packed SYM 4: dropped codes are 0, the kept ones and the folded scale match the SYM_INT32 arm.
 * Eval copies codes and scale. */
void testDropoutPackedSymFoldsTheScaleAndEvalCopies(void) {
    tensor_t *mask = buildBoolMask(4);
    quantization_t *q = quantizationInitSym(4, HALF_AWAY);
    dropoutConfig_t dcfg;
    initDropoutConfig(&dcfg, 0.5f, mask, q, q);
    layerConfig_t lcfg;
    layer_t layer = makeDropoutLayer(&dcfg, &lcfg);
    packedWire_t inW;
    packedWire_t outW;
    tensor_t *in = packedWireInit(&inW, SYM, 4, (int32_t[]){-8, 7, -1, 3}, 4, 0.5f, 0);
    tensor_t *out = packedWireInit(&outW, SYM, 4, (int32_t[]){0, 0, 0, 0}, 4, 1.f, 0);
    int32_t got[4];

    dropoutForward(&layer, in, out, NULL);
    packedWireCodes(&outW, got);
    TEST_ASSERT_EQUAL_INT32_ARRAY(((int32_t[]){-8, 7, -1, 3}), got, 4);
    TEST_ASSERT_EQUAL_FLOAT(0.5f, packedWireScale(&outW));

    dcfg.training = true;
    bernoulliFillMaskFn_t saved = bernoulliGetFillMaskFn();
    bernoulliSetFillMaskFn(stubKeepEven);
    dropoutForward(&layer, in, out, NULL);
    bernoulliSetFillMaskFn(saved);
    packedWireCodes(&outW, got);
    TEST_ASSERT_EQUAL_INT32_ARRAY(((int32_t[]){-8, 0, -1, 0}), got, 4);
    TEST_ASSERT_EQUAL_FLOAT(1.f, packedWireScale(&outW));

    freeQuantization(q);
    freeTensor(mask);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(testDropoutLayerInitRejectsANonBoolMask);
    RUN_TEST(testDropoutLayerInitRejectsAnOutOfRangeP);
    RUN_TEST(testForwardEvalIdentityFloat);
    RUN_TEST(testForwardEvalIdentitySymInt32);
    RUN_TEST(testForwardTrainingFloatScalesAndDrops);
    RUN_TEST(testDropoutForwardDrawsTheMaskFromItsMaskStream);
    RUN_TEST(testDropoutForwardWithoutAContextGivesTheSamplerNoStream);
    RUN_TEST(testDropoutFloatTrainingForwardIsAPureFunctionOfItsKey);
    RUN_TEST(testDropoutBfpSrTrainingForwardIsAPureFunctionOfItsKey);
    RUN_TEST(testForwardTrainingSymInt32ScaleFold);
    RUN_TEST(testBackwardFloatUsesMaskAndScale);
    RUN_TEST(testBackwardSymInt32UsesMaskAndScaleFold);
    RUN_TEST(testSymInt32ScaleFoldIsCanonicalNearest);
    RUN_TEST(testDropoutBackwardFloatAliasedMatchesDisjoint);
    RUN_TEST(testDropoutBackwardSymInt32AliasedMatchesDisjoint);
    RUN_TEST(testDropoutBackwardFollowsTheGradientsDtype);
    RUN_TEST(testDropoutBackwardExitsOnAGradientPairOfTwoDtypes);
    RUN_TEST(testDropoutForwardTrainingBfpBridgeRepacksWithFreshExponents);
    RUN_TEST(testDropoutForwardTrainingBfpSaturatesAtTheExponentCap);
    RUN_TEST(testDropoutForwardEvalIdentityBfp);
    RUN_TEST(testDropoutForwardEvalInPlaceBfpIsIdentity);
    RUN_TEST(testDropoutBackwardBfpArmDispatchesThroughDropoutBackward);
    RUN_TEST(testDropoutRejectsWiresOutsideTheArmDtype);
    RUN_TEST(testDropoutBfpRejectsUnequalCounts);
    RUN_TEST(testDropoutRejectsAMaskOfOtherLength);
    RUN_TEST(testCalcOutputShapeIsIdentity);
    RUN_TEST(testFactoryBuildsAndForwards);
    RUN_TEST(testForwardTrainingP0KeepsAllNoScale);
    RUN_TEST(testForwardTrainingFloatP025Scale);
    RUN_TEST(testDropoutBfpForwardBridgeRoundsWithItsForwardBridgeStream);
    RUN_TEST(testDropoutBfpBackwardBridgeRoundsWithItsBackwardBridgeStream);
    RUN_TEST(testDropoutPackedAsymDroppedElementsHoldTheZeroPoint);
    RUN_TEST(testDropoutPackedSymFoldsTheScaleAndEvalCopies);
    return UNITY_END();
}
