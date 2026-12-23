#define SOURCE_FILE "UNIT_TEST_LAST_STEP"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "DeathTest.h"
#include "KeyedDrawCheck.h"
#include "LastStep.h"
#include "LastStepApi.h"
#include "Layer.h"
#include "LayerExec.h"
#include "LayerQuant.h"
#include "PackedWire.h"
#include "Quantization.h"
#include "QuantizationApi.h"
#include "RNG.h"
#include "Tensor.h"
#include "TensorApi.h"
#include "TensorConversion.h"
#include "TestScale.h"
#include "unity.h"

void setUp(void) {}
void tearDown(void) {}

/* exponentBits 8: bias 2^7 - 1, the stored exponent of E = 0. */
#define BFP8_BIAS 127u

static tensor_t *makeFloatTensor(const size_t *dims, size_t rank, const float *vals) {
    tensor_t *t = initTensor(buildOwnedShape(dims, rank), quantizationInitFloat(), NULL);
    if (vals != NULL) {
        tensorFillFromFloatBuffer(t, vals, calcNumberOfElementsByTensor(t));
    }
    return t;
}

static layer_t *makeFloatLastStep(quantization_t *q) {
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    return lastStepLayerInit(&lq);
}

/* Borrows both templates: they must outlive the layer. */
static layer_t *makeLastStep(quantization_t *outputQ, quantization_t *propLossQ) {
    return lastStepLayerInit(&(layerQuant_t){.outputQ = outputQ, .propLossQ = propLossQ});
}

/* A dense SYM_INT32 (16-bit) wire holding codes at scale s (canonical). */
static tensor_t *makeSymInt32Wire(const size_t *dims, size_t rank, const int32_t *codes, float s) {
    tensor_t *t = initTensor(buildOwnedShape(dims, rank),
                             quantizationInitSymInt32WithBits(HALF_AWAY, 16), NULL);
    memcpy(t->data, codes, calcNumberOfElementsByTensor(t) * sizeof(int32_t));
    ((symInt32QConfig_t *)t->quantization->qConfig)->scale = odtTestScale(s);
    return t;
}

#define BFP_WIRE_MAX 320u

/* A dense BFP wire (mantissa width m, exponent width e, rounding rm) of at most BFP_WIRE_MAX
 * elements: numGroups groups of groupSize (1 and 0: per tensor), the codes packed and the stored
 * exponents written as given. */
static tensor_t *makeBfpWire(uint8_t m, uint8_t e, roundingMode_t rm, const size_t *dims,
                             size_t rank, size_t numGroups, size_t groupSize, const int32_t *codes,
                             const uint8_t *exponents) {
    quantization_t *q = numGroups > 1 ? quantizationInitBfpGrouped(m, e, rm, numGroups, groupSize)
                                      : quantizationInitBfp(m, e, rm);
    tensor_t *t = initTensor(buildOwnedShape(dims, rank), q, NULL);
    size_t n = calcNumberOfElementsByTensor(t);
    TEST_ASSERT_TRUE(n <= BFP_WIRE_MAX);
    int32_t copy[BFP_WIRE_MAX];
    memcpy(copy, codes, n * sizeof(int32_t));
    byteConversion((uint8_t *)copy, 32, t->data, m, n);
    memcpy(((bfpQConfig_t *)q->qConfig)->exponents, exponents, numGroups);
    return t;
}

static tensor_t *makeBfp8Wire(const size_t *dims, size_t rank, size_t numGroups, size_t groupSize,
                              const int32_t *codes, const uint8_t *exponents) {
    return makeBfpWire(8, 8, HALF_AWAY, dims, rank, numGroups, groupSize, codes, exponents);
}

/* The layer key of the SR tests' exec context. */
#define SR_SEED 0x1a57u

/* code * 2^-shift (shift in [0, 31]) rounded SR with draw u: the magnitude lifts iff the draw's
 * top shift bits fall below the shift dropped bits (the BFP re-block's integer "lift iff u <
 * frac" law); the sign is applied after. */
static int32_t srShiftedCode(int32_t code, unsigned shift, uint32_t u) {
    if (shift == 0u) {
        return code;
    }
    uint32_t mag = code < 0 ? 0u - (uint32_t)code : (uint32_t)code;
    uint32_t t = (mag >> shift) + ((u >> (32u - shift)) < (mag & ((1u << shift) - 1u)));
    return code < 0 ? -(int32_t)t : (int32_t)t;
}

/* The picks rounded SR in pick order, one draw each from the convert stream of phaseTag under
 * the layer key rngKeyFromSeed(SR_SEED). */
static void srReplay(uint32_t phaseTag, const int32_t *codes, const unsigned *shifts, size_t n,
                     int32_t *out) {
    rngStream_t s = keyedPurposeStream(SR_SEED, phaseTag, RNG_TAG_CONVERT);
    for (size_t i = 0; i < n; i++) {
        out[i] = srShiftedCode(codes[i], shifts[i], rngNextU32(&s));
    }
}

/* x[n][c][t] = 12n + 4c + t: every value distinct, so a wrong step, channel or batch stride
 * shows. A copy is bit-exact. */
void testLastStepForwardPicksTheLastColumn(void) {
    quantization_t *q = quantizationInitFloat();
    layer_t *layer = makeFloatLastStep(q);
    float xs[24];
    for (size_t i = 0; i < 24; i++) {
        xs[i] = (float)i;
    }
    tensor_t *x = makeFloatTensor((size_t[]){2, 3, 4}, 3, xs);
    size_t outDims[2];
    size_t outOrder[2];
    shape_t outShape = {.dimensions = outDims, .orderOfDimensions = outOrder};
    lastStepCalcOutputShape(layer, x->shape, &outShape);
    TEST_ASSERT_EQUAL_size_t(2, outShape.numberOfDimensions);
    TEST_ASSERT_EQUAL_size_t(2, outDims[0]);
    TEST_ASSERT_EQUAL_size_t(3, outDims[1]);
    tensor_t *y = makeFloatTensor(outDims, 2, NULL);

    lastStepForward(layer, x, y, NULL);

    static const float expected[] = {3.0f, 7.0f, 11.0f, 15.0f, 19.0f, 23.0f};
    TEST_ASSERT_EQUAL_MEMORY(expected, y->data, sizeof expected);
    freeTensor(y);
    freeTensor(x);
    freeLastStepLayer(layer);
    freeQuantization(q);
}

/* dx starts as NaN, as a reused activation buffer may hold anything: every element is written,
 * dy into the last step and zero elsewhere. The forward input is never read, so it is NULL here,
 * as the remat plan may leave it. */
void testLastStepBackwardWritesDyIntoTheLastColumnAndZerosElsewhere(void) {
    quantization_t *q = quantizationInitFloat();
    layer_t *layer = makeFloatLastStep(q);
    tensor_t *dy =
        makeFloatTensor((size_t[]){2, 3}, 2, (const float[]){1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    float nans[24];
    for (size_t i = 0; i < 24; i++) {
        nans[i] = NAN;
    }
    tensor_t *dx = makeFloatTensor((size_t[]){2, 3, 4}, 3, nans);

    lastStepBackward(layer, NULL, dy, dx, NULL);

    static const float expected[] = {0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 2.0f,
                                     0.0f, 0.0f, 0.0f, 3.0f, 0.0f, 0.0f, 0.0f, 4.0f,
                                     0.0f, 0.0f, 0.0f, 5.0f, 0.0f, 0.0f, 0.0f, 6.0f};
    TEST_ASSERT_EQUAL_MEMORY(expected, dx->data, sizeof expected);
    freeTensor(dx);
    freeTensor(dy);
    freeLastStepLayer(layer);
    freeQuantization(q);
}

/* T = 1: the last step is the only one, so [N, C, 1] -> [N, C] keeps every value. */
void testLastStepOnOneTimeStepCopiesTheInput(void) {
    quantization_t *q = quantizationInitFloat();
    layer_t *layer = makeFloatLastStep(q);
    static const float xs[] = {0.5f, -1.5f, 2.5f, -3.5f, 4.5f, -5.5f};
    tensor_t *x = makeFloatTensor((size_t[]){2, 3, 1}, 3, xs);
    tensor_t *y = makeFloatTensor((size_t[]){2, 3}, 2, NULL);

    lastStepForward(layer, x, y, NULL);

    TEST_ASSERT_EQUAL_MEMORY(xs, y->data, sizeof xs);
    freeTensor(y);
    freeTensor(x);
    freeLastStepLayer(layer);
    freeQuantization(q);
}

/* A rank-2 [N, C] input has no time axis to pick from. */
void testLastStepShapeExitsOnARank2Input(void) {
    quantization_t *q = quantizationInitFloat();
    layer_t *layer = makeFloatLastStep(q);
    size_t inDims[2] = {2, 3};
    size_t inOrder[2] = {0, 1};
    shape_t in = {.numberOfDimensions = 2, .dimensions = inDims, .orderOfDimensions = inOrder};
    size_t outDims[2];
    size_t outOrder[2];
    shape_t out = {.dimensions = outDims, .orderOfDimensions = outOrder};

    ASSERT_EXITS_WITH_OUTPUT(1, "LastStep: input must be rank 3 [N, C, T]",
                             lastStepCalcOutputShape(layer, &in, &out));
    freeLastStepLayer(layer);
    freeQuantization(q);
}

/* T = 0 has no last step: the copy's source stride would be 0, and its span divides by it. */
void testLastStepShapeExitsOnAnEmptyTimeAxis(void) {
    quantization_t *q = quantizationInitFloat();
    layer_t *layer = makeFloatLastStep(q);
    size_t inDims[3] = {2, 3, 0};
    size_t inOrder[3] = {0, 1, 2};
    shape_t in = {.numberOfDimensions = 3, .dimensions = inDims, .orderOfDimensions = inOrder};
    size_t outDims[2];
    size_t outOrder[2];
    shape_t out = {.dimensions = outDims, .orderOfDimensions = outOrder};

    ASSERT_EXITS_WITH_OUTPUT(1, "LastStep: input [N, C, T] has no time step",
                             lastStepCalcOutputShape(layer, &in, &out));
    freeLastStepLayer(layer);
    freeQuantization(q);
}

/* ---- SYM-class wires: codes copied, the grid carried ---- */

/* The packed SYM wire's codes are their own indices, so a wrong step, channel or batch stride
 * shows; the scale is carried bit-exact. */
void testLastStepSym8ForwardCopiesCodesAndScale(void) {
    int32_t codes[24];
    for (size_t i = 0; i < 24; i++) {
        codes[i] = (int32_t)i;
    }
    packedWire_t xw;
    packedWire_t yw;
    tensor_t *x = packedWireInit(&xw, SYM, 8, codes, 24, 0.375f, 0);
    packedWireView(&xw, (const size_t[]){2, 3, 4}, 3);
    tensor_t *y =
        packedWireInit(&yw, SYM, 8, (const int32_t[]){-1, -1, -1, -1, -1, -1}, 6, 1.0f, 0);
    packedWireView(&yw, (const size_t[]){2, 3}, 2);
    layer_t *layer = makeLastStep(&yw.q, &xw.q);

    lastStepForward(layer, x, y, NULL);

    int32_t got[6];
    packedWireCodes(&yw, got);
    TEST_ASSERT_EQUAL_INT32_ARRAY(((const int32_t[]){3, 7, 11, 15, 19, 23}), got, 6);
    TEST_ASSERT_EQUAL_MEMORY(&xw.scale, &yw.scale, sizeof(odtScale_t));
    freeLastStepLayer(layer);
}

/* At 4 bits every last step starts mid-byte (bit 12, 28, ...); the picks span both ends of the
 * code range, so a lost sign extension shows, and every other code is -1. */
void testLastStepPackedSym4ForwardReadsMidByteCodes(void) {
    int32_t codes[24];
    for (size_t i = 0; i < 24; i++) {
        codes[i] = -1;
    }
    static const int32_t picked[6] = {-8, -3, 0, 2, 5, 7};
    for (size_t r = 0; r < 6; r++) {
        codes[4 * r + 3] = picked[r];
    }
    packedWire_t xw;
    packedWire_t yw;
    tensor_t *x = packedWireInit(&xw, SYM, 4, codes, 24, 0.375f, 0);
    packedWireView(&xw, (const size_t[]){2, 3, 4}, 3);
    tensor_t *y = packedWireInit(&yw, SYM, 4, (const int32_t[]){1, 1, 1, 1, 1, 1}, 6, 1.0f, 0);
    packedWireView(&yw, (const size_t[]){2, 3}, 2);
    layer_t *layer = makeLastStep(&yw.q, &xw.q);

    lastStepForward(layer, x, y, NULL);

    int32_t got[6];
    packedWireCodes(&yw, got);
    TEST_ASSERT_EQUAL_INT32_ARRAY(picked, got, 6);
    freeLastStepLayer(layer);
}

/* dx starts as garbage: every code is written, dy's into the last step and 0 elsewhere. */
void testLastStepSymInt32BackwardCopiesCodes(void) {
    tensor_t *dy =
        makeSymInt32Wire((const size_t[]){2, 3}, 2, (const int32_t[]){1, 2, 3, 4, 5, 6}, 0.25f);
    int32_t garbage[24];
    for (size_t i = 0; i < 24; i++) {
        garbage[i] = -7;
    }
    tensor_t *dx = makeSymInt32Wire((const size_t[]){2, 3, 4}, 3, garbage, 1.0f);
    layer_t *layer = makeLastStep(dy->quantization, dx->quantization);

    lastStepBackward(layer, NULL, dy, dx, NULL);

    static const int32_t expected[24] = {0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 3,
                                         0, 0, 0, 4, 0, 0, 0, 5, 0, 0, 0, 6};
    TEST_ASSERT_EQUAL_INT32_ARRAY(expected, (const int32_t *)dx->data, 24);
    const symInt32QConfig_t *dyQc = dy->quantization->qConfig;
    const symInt32QConfig_t *dxQc = dx->quantization->qConfig;
    TEST_ASSERT_EQUAL_MEMORY(&dyQc->scale, &dxQc->scale, sizeof(odtScale_t));
    freeLastStepLayer(layer);
    freeTensor(dx);
    freeTensor(dy);
}

/* An ASYM wire's 0 is its zero point: the steps dy does not reach hold dy's zero point 10, which
 * dx takes over with the scale. */
void testLastStepAsymBackwardFillsTheZeroPoint(void) {
    packedWire_t dyw;
    packedWire_t dxw;
    tensor_t *dy =
        packedWireInit(&dyw, ASYM, 8, (const int32_t[]){11, 12, 13, 14, 15, 16}, 6, 0.5f, 10);
    packedWireView(&dyw, (const size_t[]){2, 3}, 2);
    int32_t garbage[24];
    for (size_t i = 0; i < 24; i++) {
        garbage[i] = 255;
    }
    tensor_t *dx = packedWireInit(&dxw, ASYM, 8, garbage, 24, 1.0f, 0);
    packedWireView(&dxw, (const size_t[]){2, 3, 4}, 3);
    layer_t *layer = makeLastStep(&dyw.q, &dxw.q);

    lastStepBackward(layer, NULL, dy, dx, NULL);

    int32_t got[24];
    packedWireCodes(&dxw, got);
    static const int32_t expected[24] = {10, 10, 10, 11, 10, 10, 10, 12, 10, 10, 10, 13,
                                         10, 10, 10, 14, 10, 10, 10, 15, 10, 10, 10, 16};
    TEST_ASSERT_EQUAL_INT32_ARRAY(expected, got, 24);
    TEST_ASSERT_EQUAL_MEMORY(&dyw.scale, &dxw.scale, sizeof(odtScale_t));
    TEST_ASSERT_EQUAL_UINT16(10, dxw.zeroPoint);
    freeLastStepLayer(layer);
}

/* ---- BFP wires: re-blocked onto the destination's groups ---- */

/* x [1, 2, 16], one group per channel: group 0 at E = 0 picks 100, group 1 at E = -3 picks 37,
 * i.e. 4.625. The steps not picked hold -128 in group 0, so an exponent taken over the whole
 * input (absMax 128 -> E = 1) would show. The one output group has absMax 100 -> E = 0: the codes
 * are 100 and round(4.625) = 5. */
void testLastStepBfpForwardReblocks(void) {
    int32_t codes[32];
    for (size_t i = 0; i < 16; i++) {
        codes[i] = -128;
        codes[16 + i] = 127;
    }
    codes[15] = 100;
    codes[31] = 37;
    tensor_t *x = makeBfp8Wire((const size_t[]){1, 2, 16}, 3, 2, 16, codes,
                               (const uint8_t[]){BFP8_BIAS, BFP8_BIAS - 3});
    tensor_t *y = makeBfp8Wire((const size_t[]){1, 2}, 2, 1, 0, (const int32_t[]){-1, -1},
                               (const uint8_t[]){0});
    layer_t *layer = makeLastStep(y->quantization, x->quantization);

    lastStepForward(layer, x, y, NULL);

    int32_t got[2];
    unpackSignExtend(y->data, 8, 0, got, 2);
    TEST_ASSERT_EQUAL_INT32_ARRAY(((const int32_t[]){100, 5}), got, 2);
    TEST_ASSERT_EQUAL_UINT8(BFP8_BIAS,
                            ((const bfpQConfig_t *)y->quantization->qConfig)->exponents[0]);
    freeLastStepLayer(layer);
    freeTensor(y);
    freeTensor(x);
}

/* dy {100, 5} at E = 0 lands in two groups of 16: group 0 keeps 100 at E = 0, group 1 re-derives
 * E = -4 from absMax 5 and holds 5 * 2^4 = 80. dx starts as garbage, codes and exponents. */
void testLastStepBfpBackwardReblocks(void) {
    tensor_t *dy = makeBfp8Wire((const size_t[]){1, 2}, 2, 1, 0, (const int32_t[]){100, 5},
                                (const uint8_t[]){BFP8_BIAS});
    int32_t garbage[32];
    for (size_t i = 0; i < 32; i++) {
        garbage[i] = 85;
    }
    tensor_t *dx =
        makeBfp8Wire((const size_t[]){1, 2, 16}, 3, 2, 16, garbage, (const uint8_t[]){3, 3});
    layer_t *layer = makeLastStep(dy->quantization, dx->quantization);

    lastStepBackward(layer, NULL, dy, dx, NULL);

    int32_t expected[32] = {0};
    expected[15] = 100;
    expected[31] = 80;
    int32_t got[32];
    unpackSignExtend(dx->data, 8, 0, got, 32);
    TEST_ASSERT_EQUAL_INT32_ARRAY(expected, got, 32);
    const bfpQConfig_t *dxQc = dx->quantization->qConfig;
    TEST_ASSERT_EQUAL_UINT8(BFP8_BIAS, dxQc->exponents[0]);
    TEST_ASSERT_EQUAL_UINT8(BFP8_BIAS - 4, dxQc->exponents[1]);
    freeLastStepLayer(layer);
    freeTensor(dx);
    freeTensor(dy);
}

/* The TCN's case: T = 160 against groups of 16, so only every tenth dx group holds a last step,
 * and dx (320 codes) spans two conversion chunks. dy {5, 100} lands at 159 (group 9: E = -4,
 * code 80) and at 319 (group 19, the second chunk: E = 0, code 100); the 18 groups no step
 * reaches hold the zero state (E = 0, codes 0). */
void testLastStepBfpBackwardZeroesTheGroupsNoStepReaches(void) {
    tensor_t *dy = makeBfp8Wire((const size_t[]){1, 2}, 2, 1, 0, (const int32_t[]){5, 100},
                                (const uint8_t[]){BFP8_BIAS});
    int32_t garbage[320];
    for (size_t i = 0; i < 320; i++) {
        garbage[i] = 85;
    }
    uint8_t garbageExps[20];
    memset(garbageExps, 3, sizeof garbageExps);
    tensor_t *dx = makeBfp8Wire((const size_t[]){1, 2, 160}, 3, 20, 16, garbage, garbageExps);
    layer_t *layer = makeLastStep(dy->quantization, dx->quantization);

    lastStepBackward(layer, NULL, dy, dx, NULL);

    int32_t expected[320] = {0};
    expected[159] = 80;
    expected[319] = 100;
    int32_t got[320];
    unpackSignExtend(dx->data, 8, 0, got, 320);
    TEST_ASSERT_EQUAL_INT32_ARRAY(expected, got, 320);
    uint8_t expectedExps[20];
    memset(expectedExps, BFP8_BIAS, sizeof expectedExps);
    expectedExps[9] = BFP8_BIAS - 4;
    TEST_ASSERT_EQUAL_UINT8_ARRAY(expectedExps,
                                  ((const bfpQConfig_t *)dx->quantization->qConfig)->exponents, 20);
    freeLastStepLayer(layer);
    freeTensor(dx);
    freeTensor(dy);
}

/* The output (m6 e5: bias 15, stored range [0, 31]) differs from the input (m8 e8: bias 127) in
 * both widths, and each side keeps its own. y [1, 4] in two groups of 2. Group 0 takes 100 (E 0)
 * and 37 * 2^-3 = 4.625: absMax 100 needs E 2 on a 6-bit grid (qMax 31), stored 2 + 15, codes 25
 * and round(1.15625) = 1. Group 1 takes 100 * 2^45 and -128 * 2^45, far above the cap E 16: the
 * codes saturate at 31 and -32 (an unguarded left shift by 29 would wrap int32). */
void testLastStepBfpReblocksAcrossMantissaAndExponentWidths(void) {
    int32_t codes[64] = {0};
    codes[15] = 100;
    codes[31] = 37;
    codes[47] = 100;
    codes[63] = -128;
    tensor_t *x =
        makeBfp8Wire((const size_t[]){1, 4, 16}, 3, 4, 16, codes,
                     (const uint8_t[]){BFP8_BIAS, BFP8_BIAS - 3, BFP8_BIAS + 45, BFP8_BIAS + 45});
    tensor_t *y = makeBfpWire(6, 5, HALF_AWAY, (const size_t[]){1, 4}, 2, 2, 2,
                              (const int32_t[]){7, 7, 7, 7}, (const uint8_t[]){3, 3});
    layer_t *layer = makeLastStep(y->quantization, x->quantization);

    lastStepForward(layer, x, y, NULL);

    int32_t got[4];
    unpackSignExtend(y->data, 6, 0, got, 4);
    TEST_ASSERT_EQUAL_INT32_ARRAY(((const int32_t[]){25, 1, 31, -32}), got, 4);
    TEST_ASSERT_EQUAL_UINT8_ARRAY(((const uint8_t[]){15 + 2, 31}),
                                  ((const bfpQConfig_t *)y->quantization->qConfig)->exponents, 2);
    freeLastStepLayer(layer);
    freeTensor(y);
    freeTensor(x);
}

/* SR output, HALF_AWAY input (the rounding is the destination's). y [1, 8] per tensor at E 0
 * takes 100 (E 0, exact) and seven picks at E -3 whose fraction is one half, each rounded by its
 * own draw of the (FORWARD, CONVERT) stream in pick order. The seed is one where the result
 * differs both from HALF_AWAY and from the backward stream's replay. */
void testLastStepBfpSrForwardRoundsEachPickByItsForwardConvertDraw(void) {
    static const int32_t picked[8] = {100, 36, 44, -36, 20, 52, -12, 28};
    static const unsigned shifts[8] = {0, 3, 3, 3, 3, 3, 3, 3};
    int32_t codes[32] = {0};
    uint8_t exps[8];
    for (size_t c = 0; c < 8; c++) {
        codes[4 * c + 3] = picked[c];
        exps[c] = c == 0 ? BFP8_BIAS : BFP8_BIAS - 3;
    }
    tensor_t *x = makeBfp8Wire((const size_t[]){1, 8, 4}, 3, 8, 4, codes, exps);
    tensor_t *y = makeBfpWire(8, 8, SR_HALF_AWAY, (const size_t[]){1, 8}, 2, 1, 0, codes,
                              (const uint8_t[]){0});
    layer_t *layer = makeLastStep(y->quantization, x->quantization);
    const layerExec_t exec = {.key = rngKeyFromSeed(SR_SEED)};

    lastStepForward(layer, x, y, &exec);

    int32_t expected[8];
    srReplay(RNG_TAG_FORWARD, picked, shifts, 8, expected);
    int32_t got[8];
    unpackSignExtend(y->data, 8, 0, got, 8);
    TEST_ASSERT_EQUAL_INT32_ARRAY(expected, got, 8);
    TEST_ASSERT_EQUAL_UINT8(BFP8_BIAS,
                            ((const bfpQConfig_t *)y->quantization->qConfig)->exponents[0]);
    static const int32_t halfAway[8] = {100, 5, 6, -5, 3, 7, -2, 4};
    int32_t backward[8];
    srReplay(RNG_TAG_BACKWARD, picked, shifts, 8, backward);
    TEST_ASSERT_FALSE(memcmp(expected, halfAway, sizeof expected) == 0);
    TEST_ASSERT_FALSE(memcmp(expected, backward, sizeof expected) == 0);
    freeLastStepLayer(layer);
    freeTensor(y);
    freeTensor(x);
}

/* dy [2, 4] (m8, E 0) into dx [2, 4, 4] (m6, SR) in two groups of 16: four picks share each
 * group, whose absMax (100, 90) needs E 2, so every pick shifts right by 2 and all but the exact
 * 100 and 0 have the fraction one half. One draw of the (BACKWARD, CONVERT) stream per pick in
 * pick order, the zero dy pick included, and none for the 24 zeros between them. */
void testLastStepBfpSrBackwardDrawsOncePerPickAndNoneForTheZeros(void) {
    static const int32_t picked[8] = {100, 0, -46, 22, 90, -26, 50, 14};
    static const unsigned shifts[8] = {2, 2, 2, 2, 2, 2, 2, 2};
    tensor_t *dy =
        makeBfp8Wire((const size_t[]){2, 4}, 2, 1, 0, picked, (const uint8_t[]){BFP8_BIAS});
    int32_t garbage[32];
    for (size_t i = 0; i < 32; i++) {
        garbage[i] = 21;
    }
    tensor_t *dx = makeBfpWire(6, 8, SR_HALF_AWAY, (const size_t[]){2, 4, 4}, 3, 2, 16, garbage,
                               (const uint8_t[]){3, 3});
    layer_t *layer = makeLastStep(dy->quantization, dx->quantization);
    const layerExec_t exec = {.key = rngKeyFromSeed(SR_SEED)};

    lastStepBackward(layer, NULL, dy, dx, &exec);

    int32_t rounded[8];
    srReplay(RNG_TAG_BACKWARD, picked, shifts, 8, rounded);
    int32_t expected[32] = {0};
    for (size_t r = 0; r < 8; r++) {
        expected[4 * r + 3] = rounded[r];
    }
    int32_t got[32];
    unpackSignExtend(dx->data, 6, 0, got, 32);
    TEST_ASSERT_EQUAL_INT32_ARRAY(expected, got, 32);
    TEST_ASSERT_EQUAL_UINT8_ARRAY(((const uint8_t[]){BFP8_BIAS + 2, BFP8_BIAS + 2}),
                                  ((const bfpQConfig_t *)dx->quantization->qConfig)->exponents, 2);
    static const int32_t halfAway[8] = {25, 0, -12, 6, 23, -7, 13, 4};
    int32_t forward[8];
    srReplay(RNG_TAG_FORWARD, picked, shifts, 8, forward);
    TEST_ASSERT_FALSE(memcmp(rounded, halfAway, sizeof rounded) == 0);
    TEST_ASSERT_FALSE(memcmp(rounded, forward, sizeof rounded) == 0);
    freeLastStepLayer(layer);
    freeTensor(dx);
    freeTensor(dy);
}

/* A SYM code read under a BFP grid would be garbage: the two wires must be of one class. */
void testLastStepMixedDtypeClassesExit(void) {
    int32_t codes[24] = {0};
    packedWire_t xw;
    tensor_t *x = packedWireInit(&xw, SYM, 8, codes, 24, 1.0f, 0);
    packedWireView(&xw, (const size_t[]){2, 3, 4}, 3);
    tensor_t *y = makeBfp8Wire((const size_t[]){2, 3}, 2, 1, 0, codes, (const uint8_t[]){0});
    layer_t *layer = makeLastStep(y->quantization, &xw.q);

    ASSERT_EXITS_WITH_OUTPUT(1, "LastStep: input and output wires must share a dtype class",
                             lastStepForward(layer, x, y, NULL));
    freeLastStepLayer(layer);
    freeTensor(y);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(testLastStepForwardPicksTheLastColumn);
    RUN_TEST(testLastStepBackwardWritesDyIntoTheLastColumnAndZerosElsewhere);
    RUN_TEST(testLastStepOnOneTimeStepCopiesTheInput);
    RUN_TEST(testLastStepShapeExitsOnARank2Input);
    RUN_TEST(testLastStepShapeExitsOnAnEmptyTimeAxis);
    RUN_TEST(testLastStepSym8ForwardCopiesCodesAndScale);
    RUN_TEST(testLastStepPackedSym4ForwardReadsMidByteCodes);
    RUN_TEST(testLastStepSymInt32BackwardCopiesCodes);
    RUN_TEST(testLastStepAsymBackwardFillsTheZeroPoint);
    RUN_TEST(testLastStepBfpForwardReblocks);
    RUN_TEST(testLastStepBfpBackwardReblocks);
    RUN_TEST(testLastStepBfpBackwardZeroesTheGroupsNoStepReaches);
    RUN_TEST(testLastStepBfpReblocksAcrossMantissaAndExponentWidths);
    RUN_TEST(testLastStepBfpSrForwardRoundsEachPickByItsForwardConvertDraw);
    RUN_TEST(testLastStepBfpSrBackwardDrawsOncePerPickAndNoneForTheZeros);
    RUN_TEST(testLastStepMixedDtypeClassesExit);
    return UNITY_END();
}
