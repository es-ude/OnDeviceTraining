#define SOURCE_FILE "UNIT_TEST_ADD_LAYER"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "AddLayer.h"
#include "DeathTest.h"
#include "DyadicScale.h"
#include "ExecuteOp.h"
#include "KeyedDrawCheck.h"
#include "Layer.h"
#include "OpTable.h"
#include "Quantization.h"
#include "QuantizationApi.h"
#include "ScaleCanon.h"
#include "Scratch.h"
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
    addAccumulate(src, target, NULL);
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
    addAccumulate(src, target, NULL);
    TEST_ASSERT_EQUAL_MEMORY(out->data, target->data, 6);
    const bfpQConfig_t *oq = out->quantization->qConfig, *tq = target->quantization->qConfig;
    TEST_ASSERT_EQUAL_UINT8_ARRAY(oq->exponents, tq->exponents, 2);
    freeTensor(target);
    freeTensor(src);
    freeTensor(out);
}

static quantization_t *accFloatQ(void) {
    return quantizationInitFloat();
}
static quantization_t *accBfpGroupedQ(void) {
    return quantizationInitBfpGrouped(8, 8, HALF_AWAY, 2, 3);
}
static quantization_t *accSym8Q(void) {
    return quantizationInitSymInt32WithBits(HALF_AWAY, 8);
}
static quantization_t *accSym10Q(void) {
    return quantizationInitSymInt32WithBits(HALF_AWAY, 10);
}

/* One accumulate per branch with a region: the stored bytes and the grid (SYM scale, BFP
 * exponents) equal the stack run's, and every branch stages in the region and hands it back. */
void testAddAccumulateWithScratchMatchesStackRun(void) {
    static _Alignas(ODT_SCRATCH_ALIGN) uint8_t region[4096];
    const struct {
        const char *name;
        quantization_t *(*targetQ)(void);
        quantization_t *(*srcQ)(void);
    } cases[] = {
        {"FLOAT32", accFloatQ, accFloatQ},
        {"BFP", accBfpGroupedQ, accFloatQ},
        {"SYM", accSym8Q, accSym10Q},
    };
    for (size_t c = 0; c < sizeof cases / sizeof cases[0]; c++) {
        tensor_t *onStack = tensorOf(cases[c].targetQ(), kTarget, 6);
        tensor_t *inRegion = tensorOf(cases[c].targetQ(), kTarget, 6);
        tensor_t *src = tensorOf(cases[c].srcQ(), kSrc, 6);
        odtScratch_t s;
        odtScratchInit(&s, region, sizeof region);

        addAccumulate(src, onStack, NULL);
        addAccumulate(src, inRegion, &s);

        TEST_ASSERT_EQUAL_MEMORY_MESSAGE(onStack->data, inRegion->data,
                                         calcNumberOfBytesForData(onStack->quantization, 6),
                                         cases[c].name);
        if (onStack->quantization->type == SYM_INT32) {
            const symInt32QConfig_t *a = onStack->quantization->qConfig;
            const symInt32QConfig_t *b = inRegion->quantization->qConfig;
            TEST_ASSERT_EQUAL_MEMORY_MESSAGE(&a->scale, &b->scale, sizeof a->scale, cases[c].name);
        }
        if (onStack->quantization->type == BFP) {
            const bfpQConfig_t *a = onStack->quantization->qConfig;
            const bfpQConfig_t *b = inRegion->quantization->qConfig;
            TEST_ASSERT_EQUAL_UINT8_ARRAY_MESSAGE(a->exponents, b->exponents, 2, cases[c].name);
        }
        TEST_ASSERT_EQUAL_size_t_MESSAGE(0, s.top, cases[c].name);
        TEST_ASSERT_TRUE_MESSAGE(s.peak > 0, cases[c].name);
        freeTensor(onStack);
        freeTensor(inRegion);
        freeTensor(src);
    }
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

    addAccumulate(b, a, NULL);
    const asymQConfig_t *tq = a->quantization->qConfig;
    TEST_ASSERT_EQUAL_MEMORY(out->data, a->data, 6);
    TEST_ASSERT_EQUAL_MEMORY(&oq->scales[0], &tq->scales[0], sizeof(odtScale_t));
    TEST_ASSERT_EQUAL_UINT16(oq->zeroPoints[0], tq->zeroPoints[0]);
    freeTensor(a);
    freeTensor(b);
    freeTensor(out);
}

/* ---- keyed stochastic rounding (characterization of today's op keys) ------------------------ */

#define ADD_KEYED_N 16

/* Off-grid values, read from tables: a computed fixture could be contracted into an FMA on one
 * host and not on another. dy grows by about a binade per group of 4, so BFP groups differ. */
static const float kAddKeyedA[ADD_KEYED_N] = {1.37f,  -2.91f, 0.55f,  2.03f, -0.82f, 1.66f,
                                              -1.19f, 2.71f,  -2.38f, 0.13f, 1.94f,  -0.47f,
                                              2.29f,  -1.73f, 0.91f,  -2.62f};
static const float kAddKeyedB[ADD_KEYED_N] = {-0.61f, 1.08f,  -1.87f, 0.34f,  2.46f, -2.15f,
                                              0.79f,  -0.28f, 1.51f,  -1.42f, 2.88f, -0.96f,
                                              0.17f,  1.23f,  -2.74f, 0.66f};
static const float kAddKeyedDy[ADD_KEYED_N] = {0.137f, -0.291f, 0.055f, 0.203f, -1.82f, 1.66f,
                                               -1.19f, 2.71f,   -23.8f, 10.3f,  19.4f,  -4.7f,
                                               229.f,  -173.f,  91.f,   -262.f};

/* Appends the codes and the scale of a SYM_INT32 tensor to out at *used. */
static void addKeyedAppendSym(tensor_t *t, uint8_t *out, size_t *used) {
    size_t n = calcNumberOfElementsByTensor(t);
    TEST_ASSERT_TRUE(*used + n * sizeof(int32_t) + sizeof(odtScale_t) <= KEYED_DRAW_MAX_BYTES);
    memcpy(out + *used, t->data, n * sizeof(int32_t));
    *used += n * sizeof(int32_t);
    memcpy(out + *used, &((symInt32QConfig_t *)t->quantization->qConfig)->scale,
           sizeof(odtScale_t));
    *used += sizeof(odtScale_t);
}

/* SR and HALF_AWAY differ: the draws, not the key alone, move the result. */
static void assertAddRunDraws(keyedRun_t run, void *ctx, uint64_t seed) {
    uint8_t sr[KEYED_DRAW_MAX_BYTES];
    uint8_t ha[KEYED_DRAW_MAX_BYTES];
    size_t n = run(ctx, seed, true, sr);
    run(ctx, seed, false, ha);
    TEST_ASSERT_FALSE_MESSAGE(memcmp(sr, ha, n) == 0, "SR rounds otherwise than HALF_AWAY");
}

typedef struct {
    tensor_t *a;
    tensor_t *b;
} addKeyedForward_t;

/* A keyedRun_t: one SYM_INT32 forward of a + b into a fresh 8-bit SYM_INT32 output. */
static size_t addKeyedForwardRun(void *ctx, uint64_t seed, bool stochastic,
                                 uint8_t out[KEYED_DRAW_MAX_BYTES]) {
    addKeyedForward_t *f = ctx;
    const roundingMode_t mode = stochastic ? SR_HALF_AWAY : HALF_AWAY;
    float zeros[ADD_KEYED_N] = {0};
    tensor_t *sum = tensorOf(quantizationInitSymInt32WithBits(HALF_AWAY, 8), zeros, ADD_KEYED_N);
    addConfig_t cfg;
    layerConfig_t lc;
    layer_t add = addOf(&cfg, &lc, ARITH_SYM_INT32);
    cfg.forwardMath.roundingMode = mode;
    const layerExec_t exec = {.key = rngKeyFromSeed(seed)};
    addForward(&add, (tensor_t *const[]){f->a, f->b}, 2, sum, &exec);
    size_t used = 0;
    addKeyedAppendSym(sum, out, &used);
    freeTensor(sum);
    return used;
}

/* The SR forward rounds in the OUT_WRITE epilogue of its forward op: OP 0 under the FORWARD
 * phase of the layer key. The state from the Python mirror, tags as numbers (FORWARD 4, OP 7,
 * OUT 10):
 *   uv run python -c "from examples._shared.keyed_rng import fold, key_from_seed as kfs,
 *   open_stream as o; print(hex(o(fold(fold(fold(kfs(0xadd0), 4, 0), 7, 0), 10, 0))))" */
#define ADD_KEYED_FORWARD_SEED 0xadd0u
#define ADD_KEYED_FORWARD_OUT_STATE 0x55010c07u

/* Two 8-bit SYM_INT32 inputs of 16 elements: the 17-bit raw sum is rounded SR into an 8-bit
 * output, one draw per element. */
void testAddSrForwardDrawsFromItsOpKey(void) {
    addKeyedForward_t f = {
        .a = tensorOf(quantizationInitSymInt32WithBits(HALF_AWAY, 8), kAddKeyedA, ADD_KEYED_N),
        .b = tensorOf(quantizationInitSymInt32WithBits(HALF_AWAY, 8), kAddKeyedB, ADD_KEYED_N)};
    uint8_t bytes[KEYED_DRAW_MAX_BYTES];

    keyedCellInstall(SYM_INT32, SYM_INT32);
    addKeyedForwardRun(&f, ADD_KEYED_FORWARD_SEED, true, bytes);
    keyedCellRestore();

    assertKeyedCellSawOneStream(keyedOpOutState(ADD_KEYED_FORWARD_SEED, RNG_TAG_FORWARD, 0u),
                                ADD_KEYED_FORWARD_OUT_STATE);
    assertKeyedRunIsPure(addKeyedForwardRun, &f, ADD_KEYED_FORWARD_SEED);
    assertAddRunDraws(addKeyedForwardRun, &f, ADD_KEYED_FORWARD_SEED);
    freeTensor(f.a);
    freeTensor(f.b);
}

/* A keyedRun_t: one SYM_INT32 backward of a 12-bit dy into two fresh 8-bit dx, both written. */
static size_t addKeyedBackwardRun(void *ctx, uint64_t seed, bool stochastic,
                                  uint8_t out[KEYED_DRAW_MAX_BYTES]) {
    tensor_t *dy = ctx;
    const roundingMode_t mode = stochastic ? SR_HALF_AWAY : HALF_AWAY;
    float zeros[ADD_KEYED_N] = {0};
    tensor_t *d0 = tensorOf(quantizationInitSymInt32WithBits(HALF_AWAY, 8), zeros, ADD_KEYED_N);
    tensor_t *d1 = tensorOf(quantizationInitSymInt32WithBits(HALF_AWAY, 8), zeros, ADD_KEYED_N);
    addConfig_t cfg;
    layerConfig_t lc;
    layer_t add = addOf(&cfg, &lc, ARITH_SYM_INT32);
    cfg.propLossMath.roundingMode = mode;
    const layerExec_t exec = {.key = rngKeyFromSeed(seed)};
    addBackward(&add, NULL, 2, dy, (tensor_t *const[]){d0, d1},
                (uint8_t[]){OP_MODE_WRITE, OP_MODE_WRITE}, &exec);
    size_t used = 0;
    addKeyedAppendSym(d0, out, &used);
    addKeyedAppendSym(d1, out, &used);
    freeTensor(d0);
    freeTensor(d1);
    return used;
}

/* Every written dx rounds in the OUT_WRITE epilogue of the one dx op: OP 1 under the BACKWARD
 * phase of the layer key, opened afresh per dx. The state from the Python mirror (BACKWARD 5,
 * OP 7, OUT 10):
 *   uv run python -c "from examples._shared.keyed_rng import fold, key_from_seed as kfs,
 *   open_stream as o; print(hex(o(fold(fold(fold(kfs(0xadd1), 5, 0), 7, 1), 10, 0))))" */
#define ADD_KEYED_BACKWARD_SEED 0xadd1u
#define ADD_KEYED_BACKWARD_OUT_STATE 0xa6516905u

void testAddSrBackwardWritesEveryDxFromTheOneDxOpKey(void) {
    tensor_t *dy =
        tensorOf(quantizationInitSymInt32WithBits(HALF_AWAY, 12), kAddKeyedDy, ADD_KEYED_N);
    uint8_t bytes[KEYED_DRAW_MAX_BYTES];

    keyedCellInstall(SYM_INT32, SYM_INT32);
    size_t n = addKeyedBackwardRun(dy, ADD_KEYED_BACKWARD_SEED, true, bytes);
    keyedCellRestore();

    const keyedCellRecord_t *r = keyedCellRecord();
    TEST_ASSERT_EQUAL_size_t_MESSAGE(2, r->calls, "the cell runs once per dx");
    TEST_ASSERT_TRUE_MESSAGE(r->hasStream, "the cell gets a stream");
    const uint32_t chain = keyedOpOutState(ADD_KEYED_BACKWARD_SEED, RNG_TAG_BACKWARD, 1u);
    TEST_ASSERT_EQUAL_HEX32_MESSAGE(ADD_KEYED_BACKWARD_OUT_STATE, chain,
                                    "the chain matches the mirror");
    TEST_ASSERT_EQUAL_HEX32_MESSAGE(chain, r->state, "the cell gets the documented stream");
    TEST_ASSERT_EQUAL_MEMORY_MESSAGE(bytes, bytes + n / 2, n / 2, "both dx draw the same stream");
    assertKeyedRunIsPure(addKeyedBackwardRun, dy, ADD_KEYED_BACKWARD_SEED);
    assertAddRunDraws(addKeyedBackwardRun, dy, ADD_KEYED_BACKWARD_SEED);
    freeTensor(dy);
}

#define ADD_KEYED_BFP_SEED 0xadd2u

/* Recorded once from this code: the characterization of the keyed SR prologue. */
static const int32_t kAddKeyedBfpCodes[ADD_KEYED_N] = {17,  -37, 7,  26, -29, 27,  -19, 43,
                                                       -47, 20,  38, -9, 29,  -21, 11,  -33};
static const uint8_t kAddKeyedBfpExponents[4] = {120, 123, 126, 130};
static const float kAddKeyedFloatDx[ADD_KEYED_N] = {0.f,   -0.25f, 0.f,  0.25f, -1.75f, 1.75f,
                                                    -1.f,  2.75f,  0.f,  0.f,   0.f,    0.f,
                                                    224.f, -160.f, 96.f, -256.f};

typedef struct {
    int32_t bfpCodes[ADD_KEYED_N];
    uint8_t bfpExponents[4];
    float floatDx[ADD_KEYED_N];
} addKeyedBfpDx_t;

/* One ARITH_BFP backward of a FLOAT32 dy into a BFP dx (m 7, four groups of 4) and a FLOAT32 dx
 * (staged at propLossQ's m 5, two groups of 8). Both dx stage dy with the STAGE 0 stream of the
 * one dx op; their grids differ, so does each result. */
static void addKeyedBfpBackward(roundingMode_t mode, uint64_t seed, addKeyedBfpDx_t *got) {
    tensor_t *dy = tensorOf(quantizationInitFloat(), kAddKeyedDy, ADD_KEYED_N);
    float zeros[ADD_KEYED_N] = {0};
    tensor_t *d0 = tensorOf(quantizationInitBfpGrouped(7, 8, HALF_AWAY, 4, 4), zeros, ADD_KEYED_N);
    tensor_t *d1 = tensorOf(quantizationInitFloat(), zeros, ADD_KEYED_N);
    quantization_t *propLossQ = quantizationInitBfpGrouped(5, 8, HALF_AWAY, 2, 8);
    addConfig_t cfg;
    layerConfig_t lc;
    layer_t add = addOf(&cfg, &lc, ARITH_BFP);
    cfg.propLossMath.roundingMode = mode;
    cfg.propLossQ = propLossQ;
    const layerExec_t exec = {.key = rngKeyFromSeed(seed)};
    addBackward(&add, NULL, 2, dy, (tensor_t *const[]){d0, d1},
                (uint8_t[]){OP_MODE_WRITE, OP_MODE_WRITE}, &exec);
    unpackSignExtend(d0->data, 7, 0, got->bfpCodes, ADD_KEYED_N);
    memcpy(got->bfpExponents, ((bfpQConfig_t *)d0->quantization->qConfig)->exponents, 4);
    memcpy(got->floatDx, d1->data, sizeof(got->floatDx));
    freeQuantization(propLossQ);
    freeTensor(dy);
    freeTensor(d0);
    freeTensor(d1);
}

void testAddBfpSrBackwardStagesFloatDyOnTheDxGrid(void) {
    addKeyedBfpDx_t sr;
    addKeyedBfpDx_t ha;
    addKeyedBfpBackward(SR_HALF_AWAY, ADD_KEYED_BFP_SEED, &sr);
    addKeyedBfpBackward(HALF_AWAY, ADD_KEYED_BFP_SEED, &ha);
    TEST_ASSERT_EQUAL_INT32_ARRAY(kAddKeyedBfpCodes, sr.bfpCodes, ADD_KEYED_N);
    TEST_ASSERT_EQUAL_UINT8_ARRAY(kAddKeyedBfpExponents, sr.bfpExponents, 4);
    TEST_ASSERT_EQUAL_MEMORY(kAddKeyedFloatDx, sr.floatDx, sizeof sr.floatDx);
    TEST_ASSERT_FALSE_MESSAGE(memcmp(sr.bfpCodes, ha.bfpCodes, sizeof sr.bfpCodes) == 0,
                              "SR stages the BFP dx otherwise than HALF_AWAY");
    TEST_ASSERT_FALSE_MESSAGE(memcmp(sr.floatDx, ha.floatDx, sizeof sr.floatDx) == 0,
                              "SR stages the FLOAT32 dx otherwise than HALF_AWAY");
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
    RUN_TEST(testAddAccumulateWithScratchMatchesStackRun);
    RUN_TEST(testAddBackwardBfpWriteCopiesDyOntoTheDxGrid);
    RUN_TEST(testAddSymKernelAcceptsAsymInputs);
    RUN_TEST(testAddSrForwardDrawsFromItsOpKey);
    RUN_TEST(testAddSrBackwardWritesEveryDxFromTheOneDxOpKey);
    RUN_TEST(testAddBfpSrBackwardStagesFloatDyOnTheDxGrid);
    return UNITY_END();
}
