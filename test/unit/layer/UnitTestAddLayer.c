#define SOURCE_FILE "UNIT_TEST_ADD_LAYER"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "AddLayer.h"
#include "DeathTest.h"
#include "DyadicScale.h"
#include "ExecuteOp.h"
#include "Layer.h"
#include "OpTable.h"
#include "Quantization.h"
#include "QuantizationApi.h"
#include "ScaleCanon.h"
#include "StorageApi.h"
#include "Tensor.h"
#include "TensorApi.h"
#include "TensorConversion.h"
#include "unity.h"

#include "BfpRawFixture.h"

void setUp(void) {}
void tearDown(void) {}

/* The op table stores these without casts. */
static const opForwardFn_t addForwardAsOp = addForward;
static const opShapeFn_t addShapeAsOp = addShape;
static const opBackwardFn_t addBackwardAsOp = addBackward;

static tensor_t *floatTensor(const float *data) {
    size_t *dims = reserveMemory(2 * sizeof(size_t));
    dims[0] = 1;
    dims[1] = 3;
    size_t *order = reserveMemory(2 * sizeof(size_t));
    setOrderOfDimsForNewTensor(2, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, dims, 2, order);
    tensor_t *t = initTensor(shape, quantizationInitFloat(), NULL);
    tensorFillFromFloatBuffer(t, data, 3);
    return t;
}

void testAddForwardSumsElementwise(void) {
    addConfig_t cfg = {.forwardMath = {ARITH_FLOAT32, HALF_AWAY}};
    layerConfig_t lc = {.add = &cfg};
    layer_t add = {.type = ADD, .config = &lc};
    tensor_t *a = floatTensor((float[]){1, 2, 3});
    tensor_t *b = floatTensor((float[]){10, 20, 30});
    tensor_t *out = floatTensor((float[]){-1, -1, -1});
    addForwardAsOp(&add, (tensor_t *const[]){a, b}, 2, out, NULL);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(((float[]){11, 22, 33}), (float *)out->data, 3);
}

void testAddShapeCopiesTheCommonShape(void) {
    layer_t add = {.type = ADD};
    size_t aDims[] = {1, 3}, bDims[] = {1, 3}, order[] = {0, 1};
    size_t outDims[2] = {0}, outOrder[2] = {0};
    shape_t a = {2, aDims, order}, b = {2, bDims, order};
    shape_t out = {0, outDims, outOrder};
    addShapeAsOp(&add, (const shape_t *const[]){&a, &b}, 2, &out);
    TEST_ASSERT_EQUAL_size_t(2, out.numberOfDimensions);
    TEST_ASSERT_EQUAL_size_t(1, out.dimensions[0]);
    TEST_ASSERT_EQUAL_size_t(3, out.dimensions[1]);
    TEST_ASSERT_EQUAL_size_t(0, out.orderOfDimensions[0]);
    TEST_ASSERT_EQUAL_size_t(1, out.orderOfDimensions[1]);
}

void testAddShapeRefusesToBroadcast(void) {
    layer_t add = {.type = ADD};
    size_t aDims[] = {1, 3}, bDims[] = {1, 4}, order[] = {0, 1};
    size_t outDims[2] = {0}, outOrder[2] = {0};
    shape_t a = {2, aDims, order}, b = {2, bDims, order};
    shape_t out = {0, outDims, outOrder};
    const shape_t *const ins[] = {&a, &b};
    ASSERT_EXITS_WITH_OUTPUT(1, "ADD does not broadcast", addShape(&add, ins, 2, &out));

    /* Equal on the first input's rank: only the rank compare tells them apart. */
    size_t rowDims[] = {3}, colDims[] = {3, 1};
    shape_t row = {1, rowDims, order}, col = {2, colDims, order};
    const shape_t *const rankIns[] = {&row, &col};
    ASSERT_EXITS_WITH_OUTPUT(1, "[3] vs [3, 1]; ADD does not broadcast",
                             addShape(&add, rankIns, 2, &out));
}

static addConfig_t g_floatCfg = {.forwardMath = {ARITH_FLOAT32, HALF_AWAY},
                                 .propLossMath = {ARITH_FLOAT32, HALF_AWAY}};
static layerConfig_t g_floatLc = {.add = &g_floatCfg};

void testAddBackwardWritesAccumulatesAndSkips(void) {
    layer_t add = {.type = ADD, .config = &g_floatLc};
    tensor_t *dy = floatTensor((float[]){1, 2, 3});
    tensor_t *d0 = floatTensor((float[]){9, 9, 9});
    tensor_t *d1 = floatTensor((float[]){10, 10, 10});
    addBackwardAsOp(&add, NULL, 2, dy, (tensor_t *const[]){d0, d1},
                    (uint8_t[]){OP_MODE_WRITE, OP_MODE_ACC}, NULL);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(((float[]){1, 2, 3}), (float *)d0->data, 3);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(((float[]){11, 12, 13}), (float *)d1->data, 3);

    tensor_t *d2 = floatTensor((float[]){5, 5, 5});
    addBackwardAsOp(&add, NULL, 2, dy, (tensor_t *const[]){NULL, d2},
                    (uint8_t[]){OP_MODE_WRITE, OP_MODE_WRITE}, NULL);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(((float[]){1, 2, 3}), (float *)d2->data, 3);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(((float[]){1, 2, 3}), (float *)dy->data, 3);
}

/* ADD(y, y): both slots route to one buffer, opened by slot 0 and added into by slot 1. */
void testAddBackwardOnTheSameBufferTwiceDoublesDy(void) {
    layer_t add = {.type = ADD, .config = &g_floatLc};
    tensor_t *dy = floatTensor((float[]){1, 2, 3});
    tensor_t *g = floatTensor((float[]){-7, -7, -7});
    addBackwardAsOp(&add, NULL, 2, dy, (tensor_t *const[]){g, g},
                    (uint8_t[]){OP_MODE_WRITE, OP_MODE_ACC}, NULL);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(((float[]){2, 4, 6}), (float *)g->data, 3);
}

/* ---- SYM_INT32 kernel ---------------------------------------------------------------------- */

/* One rank-1 SYM_INT32 operand in the funnel's scratch form; `codes` is borrowed. */
typedef struct symOperand {
    tensor_t t;
    shape_t shape;
    size_t dims[1];
    size_t order[1];
    symInt32QConfig_t qc;
    quantization_t q;
} symOperand_t;

static void symOperandInit(symOperand_t *o, int32_t *codes, size_t n, odtScale_t scale,
                           uint8_t bits) {
    o->dims[0] = n;
    o->order[0] = 0;
    setShape(&o->shape, o->dims, 1, o->order);
    initSymInt32QConfigWithQMaxBits(HALF_AWAY, &o->qc, bits);
    odtScaleStore(&o->qc.scale, scale);
    initSymInt32Quantization(&o->qc, &o->q);
    setTensorValues(&o->t, (uint8_t *)codes, &o->shape, &o->q, NULL);
}

#define SCALE_HALF ((odtScale_t){.m = 16384, .e = -15})
#define SCALE_ONE ((odtScale_t){.m = 16384, .e = -14})

/* Runs the kernel under HALF_AWAY on a and b (n elements) into raw; raw keeps the kernel's scale
 * and width. */
static void runSymKernel(symOperand_t *a, symOperand_t *b, symOperand_t *raw, int32_t *rawCodes,
                         size_t n) {
    symOperandInit(raw, rawCodes, n, SCALE_ONE, 12);
    addSymInt32Kernel((tensor_t *[]){&a->t, &b->t}, 2, &raw->t, NULL, NULL, NULL);
}

static void assertRawScale(const symOperand_t *raw, uint16_t m, int16_t e, uint8_t bits) {
    odtScale_t s = odtScaleLoad(&raw->qc.scale);
    TEST_ASSERT_EQUAL_UINT16(m, s.m);
    TEST_ASSERT_EQUAL_INT16(e, s.e);
    TEST_ASSERT_EQUAL_UINT8(bits, raw->qc.qMaxBits);
}

/* s0 = s1 = 0.5: A = 2^-9 = 0.5 / 2^8, so every code folds by the exact factor 2^8. */
void testAddSymEqualScalesSumsExactly(void) {
    int32_t x0[] = {3, -4, 127, -128}, x1[] = {1, 2, -1, -128}, out[4];
    symOperand_t a, b, raw;
    symOperandInit(&a, x0, 4, SCALE_HALF, 8);
    symOperandInit(&b, x1, 4, SCALE_HALF, 8);
    runSymKernel(&a, &b, &raw, out, 4);
    for (size_t i = 0; i < 4; i++) {
        TEST_ASSERT_EQUAL_FLOAT(0.5f * (float)x0[i] + 0.5f * (float)x1[i],
                                (float)out[i] * odtScaleToFloat(odtScaleLoad(&raw.qc.scale)));
    }
    TEST_ASSERT_EQUAL_INT32_ARRAY(((int32_t[]){1024, -512, 32256, -65536}), out, 4);
    assertRawScale(&raw, 16384, -9 - 14, 8 + 8 + 1);
}

/* s1 = 32767/32768 sits just below s0 = 1.0, so A = 2^-8 and x1 folds by 255.99: +-1 round half
 * away to +-256 (a floor would give 255 for +1), while x0 = 3 folds exactly to 768. */
void testAddSymFineInputRoundsHalfAwayOntoTheShared2PowGrid(void) {
    int32_t x0[] = {3, 3}, x1[] = {1, -1}, out[2];
    symOperand_t a, b, raw;
    symOperandInit(&a, x0, 2, SCALE_ONE, 8);
    symOperandInit(&b, x1, 2, (odtScale_t){.m = 32767, .e = -15}, 8);
    runSymKernel(&a, &b, &raw, out, 2);
    TEST_ASSERT_EQUAL_INT32_ARRAY(((int32_t[]){768 + 256, 768 - 256}), out, 2);
    assertRawScale(&raw, 16384, -8 - 14, 17);
}

void testAddSymExtremeCodesFitTheRawWidth(void) {
    int32_t x0[] = {-128}, x1[] = {-128}, out[1];
    symOperand_t a, b, raw;
    symOperandInit(&a, x0, 1, SCALE_ONE, 8);
    symOperandInit(&b, x1, 1, SCALE_ONE, 8);
    runSymKernel(&a, &b, &raw, out, 1);
    TEST_ASSERT_EQUAL_INT32(-(1 << 16), out[0]);
    TEST_ASSERT_EQUAL_UINT8(17, raw.qc.qMaxBits);
}

/* s1 = s0 * 2^-20: A follows the coarse input (2^-8), so x1 folds by 2^-12 and rounds to 0, and
 * x0 keeps its exact 2^8 fold. An A taken from the fine input has no valid shift for x0. */
void testAddSymTinyScaleInputVanishesWithoutOverflow(void) {
    int32_t x0[] = {127, -128, 5}, x1[] = {100, -100, 100}, out[3];
    symOperand_t a, b, raw;
    symOperandInit(&a, x0, 3, SCALE_ONE, 8);
    symOperandInit(&b, x1, 3, (odtScale_t){.m = 16384, .e = -34}, 8);
    runSymKernel(&a, &b, &raw, out, 3);
    TEST_ASSERT_EQUAL_INT32_ARRAY(((int32_t[]){127 * 256, -128 * 256, 5 * 256}), out, 3);
    assertRawScale(&raw, 16384, -8 - 14, 17);
}

void testAddSymRejectsAnInputWiderThan16Bits(void) {
    int32_t x0[] = {1}, x1[] = {1}, out[1];
    symOperand_t a, b, raw;
    symOperandInit(&a, x0, 1, SCALE_ONE, 8);
    symOperandInit(&b, x1, 1, SCALE_ONE, 17);
    symOperandInit(&raw, out, 1, SCALE_ONE, 12);
    ASSERT_EXITS_WITH_OUTPUT(
        1, "addSymInt32Kernel: input 1 is 17 bits wide",
        addSymInt32Kernel((tensor_t *[]){&a.t, &b.t}, 2, &raw.t, NULL, NULL, NULL));
}

/* ---- BFP kernel ---------------------------------------------------------------------------- */

#define BFP_BIAS8 127 /* exponentBits 8 */

static void runBfpKernel(bfpScratchFixture_t *a, bfpScratchFixture_t *b, bfpRawFixture_t *raw,
                         size_t n, size_t numGroups, size_t groupSize) {
    bfpRawInit(raw, 1, (size_t[]){n}, numGroups, groupSize);
    addBfpRawKernel((tensor_t *[]){&a->tensor, &b->tensor}, 2, &raw->tensor, NULL, NULL, NULL);
}

/* E_a = E_b = 0, m = 8: E_t = 0 - (30 - 8) = -22, both codes enter as exact 2^22 shifts. Raw
 * group 2 holds only zeros, so its E_top is 0 and its exponent -22 too. */
void testAddBfpSameExponentSumsMantissasExactly(void) {
    int32_t a[] = {3, -4, 127, -128, 0, 0}, b[] = {1, 2, -1, -128, 0, 0};
    bfpScratchFixture_t fa, fb;
    bfpScratchInit(&fa, 1, (size_t[]){6}, a, (uint8_t[]){BFP_BIAS8}, 1, 0, 8, 8);
    bfpScratchInit(&fb, 1, (size_t[]){6}, b, (uint8_t[]){BFP_BIAS8}, 1, 0, 8, 8);
    bfpRawFixture_t raw;
    runBfpKernel(&fa, &fb, &raw, 6, 3, 2);
    assertRawEquals(&raw, (int32_t[]){4 << 22, -2 * (1 << 22), 126 << 22, -(1 << 30), 0, 0}, 6,
                    (int16_t[]){-22, -22, -22}, 3);
}

/* E_a = 2, E_b = 0, m = 8: E_t = 2 - 22, so a shifts left by 22 and b by 20, both exact. */
void testAddBfpSmallExponentGapIsExact(void) {
    int32_t a[] = {5, -7, 127, -128}, b[] = {3, 127, -128, -1};
    bfpScratchFixture_t fa, fb;
    bfpScratchInit(&fa, 1, (size_t[]){4}, a, (uint8_t[]){BFP_BIAS8 + 2}, 1, 0, 8, 8);
    bfpScratchInit(&fb, 1, (size_t[]){4}, b, (uint8_t[]){BFP_BIAS8}, 1, 0, 8, 8);
    bfpRawFixture_t raw;
    runBfpKernel(&fa, &fb, &raw, 4, 1, 0);
    int32_t expected[4];
    for (size_t i = 0; i < 4; i++) {
        expected[i] = a[i] * (1 << 22) + b[i] * (1 << 20);
    }
    assertRawEquals(&raw, expected, 4, (int16_t[]){-20}, 1);
}

/* E_a = 24, E_b = 0, m = 8: E_t = 2 > E_b, so b's codes {1, 2, 3, -2, 6} enter as
 * half-away(b / 4) = {0, 1, 1, -1, 2}. */
void testAddBfpLargeExponentGapRoundsHalfAway(void) {
    int32_t a[] = {1, -1, 0, 2, -3}, b[] = {1, 2, 3, -2, 6};
    bfpScratchFixture_t fa, fb;
    bfpScratchInit(&fa, 1, (size_t[]){5}, a, (uint8_t[]){BFP_BIAS8 + 24}, 1, 0, 8, 8);
    bfpScratchInit(&fb, 1, (size_t[]){5}, b, (uint8_t[]){BFP_BIAS8}, 1, 0, 8, 8);
    bfpRawFixture_t raw;
    runBfpKernel(&fa, &fb, &raw, 5, 1, 0);
    assertRawEquals(
        &raw,
        (int32_t[]){(1 << 22) + 0, -(1 << 22) + 1, 0 + 1, 2 * (1 << 22) - 1, -3 * (1 << 22) + 2}, 5,
        (int16_t[]){2}, 1);
}

/* ---- accumulate and BFP backward ----------------------------------------------------------- */

static tensor_t *tensorOf(quantization_t *q, const float *data, size_t n) {
    size_t *dims = reserveMemory(sizeof(size_t));
    dims[0] = n;
    size_t *order = reserveMemory(sizeof(size_t));
    setOrderOfDimsForNewTensor(1, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, dims, 1, order);
    tensor_t *t = initTensor(shape, q, NULL);
    tensorFillFromFloatBuffer(t, data, n);
    return t;
}

static layer_t addOf(addConfig_t *cfg, layerConfig_t *lc, arithmeticType_t math) {
    *cfg = (addConfig_t){.forwardMath = {math, HALF_AWAY}, .propLossMath = {math, HALF_AWAY}};
    lc->add = cfg;
    return (layer_t){.type = ADD, .config = lc};
}

static const float kTarget[6] = {0.75f, -1.5f, 3.25f, -0.125f, 2.0f, 0.0f};
static const float kSrc[6] = {-0.3f, 0.9f, 10.0f, -7.7f, 0.01f, 1.0f};

/* The accumulate is the forward rule on (target, src) under HALF_AWAY: same codes, same scale. */
void testAddAccumulateSymEqualsTheForwardRule(void) {
    tensor_t *target = tensorOf(quantizationInitSymInt32WithBits(HALF_AWAY, 8), kTarget, 6);
    tensor_t *src = tensorOf(quantizationInitSymInt32WithBits(HALF_AWAY, 10), kSrc, 6);
    tensor_t *out = tensorOf(quantizationInitSymInt32WithBits(HALF_AWAY, 8), kTarget, 6);
    addConfig_t cfg;
    layerConfig_t lc;
    layer_t add = addOf(&cfg, &lc, ARITH_SYM_INT32);
    addForward(&add, (tensor_t *const[]){target, src}, 2, out, NULL);
    addAccumulate(src, target);
    TEST_ASSERT_EQUAL_INT32_ARRAY((int32_t *)out->data, (int32_t *)target->data, 6);
    const symInt32QConfig_t *oq = out->quantization->qConfig, *tq = target->quantization->qConfig;
    TEST_ASSERT_EQUAL_MEMORY(&oq->scale, &tq->scale, sizeof(odtScale_t));
    freeTensor(target);
    freeTensor(src);
    freeTensor(out);
}

/* The BFP target is input 0 of its own accumulate: the codes and group exponents still match a
 * forward into a separate wire of the target's config. */
void testAddAccumulateBfpEqualsTheForwardRuleAndAliasesSafely(void) {
    tensor_t *target = tensorOf(quantizationInitBfpGrouped(8, 8, HALF_AWAY, 2, 3), kTarget, 6);
    tensor_t *src = tensorOf(quantizationInitBfp(8, 8, HALF_AWAY), kSrc, 6);
    tensor_t *out = tensorOf(quantizationInitBfpGrouped(8, 8, HALF_AWAY, 2, 3), kTarget, 6);
    addConfig_t cfg;
    layerConfig_t lc;
    layer_t add = addOf(&cfg, &lc, ARITH_BFP);
    addForward(&add, (tensor_t *const[]){target, src}, 2, out, NULL);
    addAccumulate(src, target);
    TEST_ASSERT_EQUAL_MEMORY(out->data, target->data, 6);
    const bfpQConfig_t *oq = out->quantization->qConfig, *tq = target->quantization->qConfig;
    TEST_ASSERT_EQUAL_UINT8_ARRAY(oq->exponents, tq->exponents, 2);
    freeTensor(target);
    freeTensor(src);
    freeTensor(out);
}

/* dy is grouped in two blocks; dx is one per-tensor block. The WRITE lands dy's values on dx's
 * grid exactly as a storage conversion would (both HALF_AWAY). */
void testAddBackwardBfpWriteCopiesDyOntoTheDxGrid(void) {
    const float dyData[6] = {0.0625f, -0.4f, 0.3f, 12.0f, -100.0f, 7.5f};
    tensor_t *dy = tensorOf(quantizationInitBfpGrouped(8, 8, HALF_AWAY, 2, 3), dyData, 6);
    tensor_t *dx = tensorOf(quantizationInitBfp(8, 8, HALF_AWAY), kTarget, 6);
    tensor_t *expected = tensorOf(quantizationInitBfp(8, 8, HALF_AWAY), kTarget, 6);
    executeConvert(dy, expected, NULL);
    addConfig_t cfg;
    layerConfig_t lc;
    layer_t add = addOf(&cfg, &lc, ARITH_BFP);
    addBackward(&add, NULL, 2, dy, (tensor_t *const[]){dx, NULL},
                (uint8_t[]){OP_MODE_WRITE, OP_MODE_WRITE}, NULL);
    TEST_ASSERT_EQUAL_MEMORY(expected->data, dx->data, 6);
    TEST_ASSERT_EQUAL_UINT8(((bfpQConfig_t *)expected->quantization->qConfig)->exponents[0],
                            ((bfpQConfig_t *)dx->quantization->qConfig)->exponents[0]);
    freeTensor(dy);
    freeTensor(dx);
    freeTensor(expected);
}

/* ---- packed SYM / ASYM wires ---------------------------------------------------------------- */

/* ASYM 8 inputs and output under ARITH_SYM_INT32: the prologue unpacks code - z, the fold and the
 * OUT_WRITE requant run as for SYM_INT32. Each output is within half an output step of the float
 * sum of the dequantized inputs, plus the fold's own rounding (half a step of
 * A = 2^(ceil(log2 max s) - 8) per input, at most max(s) / 128 for both together). An ASYM
 * accumulate target runs the same rule: same codes, scale and zero point. */
void testAddSymKernelAcceptsAsymInputs(void) {
    tensor_t *a = tensorOf(quantizationInitAsym(8, HALF_AWAY), kTarget, 6);
    tensor_t *b = tensorOf(quantizationInitAsym(8, HALF_AWAY), kSrc, 6);
    tensor_t *out = tensorOf(quantizationInitAsym(8, HALF_AWAY), kTarget, 6);
    addConfig_t cfg;
    layerConfig_t lc;
    layer_t add = addOf(&cfg, &lc, ARITH_SYM_INT32);
    addForward(&add, (tensor_t *const[]){a, b}, 2, out, NULL);

    float av[6], bv[6], ov[6];
    dequantChunkToFloat(a, 0, 6, av);
    dequantChunkToFloat(b, 0, 6, bv);
    dequantChunkToFloat(out, 0, 6, ov);
    const asymQConfig_t *aq = a->quantization->qConfig, *bq = b->quantization->qConfig;
    const asymQConfig_t *oq = out->quantization->qConfig;
    float sMax = fmaxf(loadCanonScale(&aq->scales[0]), loadCanonScale(&bq->scales[0]));
    float bound = 0.5f * loadCanonScale(&oq->scales[0]) + sMax / 128.0f;
    for (size_t i = 0; i < 6; i++) {
        TEST_ASSERT_FLOAT_WITHIN(bound, av[i] + bv[i], ov[i]);
    }

    addAccumulate(b, a);
    const asymQConfig_t *tq = a->quantization->qConfig;
    TEST_ASSERT_EQUAL_MEMORY(out->data, a->data, 6);
    TEST_ASSERT_EQUAL_MEMORY(&oq->scales[0], &tq->scales[0], sizeof(odtScale_t));
    TEST_ASSERT_EQUAL_UINT16(oq->zeroPoints[0], tq->zeroPoints[0]);
    freeTensor(a);
    freeTensor(b);
    freeTensor(out);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(testAddForwardSumsElementwise);
    RUN_TEST(testAddShapeCopiesTheCommonShape);
    RUN_TEST(testAddShapeRefusesToBroadcast);
    RUN_TEST(testAddBackwardWritesAccumulatesAndSkips);
    RUN_TEST(testAddBackwardOnTheSameBufferTwiceDoublesDy);
    RUN_TEST(testAddSymEqualScalesSumsExactly);
    RUN_TEST(testAddSymFineInputRoundsHalfAwayOntoTheShared2PowGrid);
    RUN_TEST(testAddSymExtremeCodesFitTheRawWidth);
    RUN_TEST(testAddSymTinyScaleInputVanishesWithoutOverflow);
    RUN_TEST(testAddSymRejectsAnInputWiderThan16Bits);
    RUN_TEST(testAddBfpSameExponentSumsMantissasExactly);
    RUN_TEST(testAddBfpSmallExponentGapIsExact);
    RUN_TEST(testAddBfpLargeExponentGapRoundsHalfAway);
    RUN_TEST(testAddAccumulateSymEqualsTheForwardRule);
    RUN_TEST(testAddAccumulateBfpEqualsTheForwardRuleAndAliasesSafely);
    RUN_TEST(testAddBackwardBfpWriteCopiesDyOntoTheDxGrid);
    RUN_TEST(testAddSymKernelAcceptsAsymInputs);
    return UNITY_END();
}
