#define SOURCE_FILE "UNIT_TEST_ADAPTIVE_AVG_POOL_1D"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "AdaptiveAvgPool1d.h"
#include "DeathTest.h"
#include "KeyedDrawCheck.h"
#include "Layer.h"
#include "Quantization.h"
#include "QuantizationApi.h"
#include "StorageApi.h"
#include "TensorApi.h"
#include "TensorConversion.h"
#include "expected_adaptive_avg_pool_1d.h"
#include "unity.h"

#include "PackedWire.h"

void setUp(void) {}
void tearDown(void) {}

typedef struct adaptivePoolRun {
    layer_t *layer;
    tensor_t *input;
    tensor_t *output;
    quantization_t *q;
} adaptivePoolRun_t;

static tensor_t *makeFloatTensor(size_t const *dims, size_t numDims, float const *data) {
    size_t *ownedDims = reserveMemory(numDims * sizeof(size_t));
    memcpy(ownedDims, dims, numDims * sizeof(size_t));
    size_t *order = reserveMemory(numDims * sizeof(size_t));
    setOrderOfDimsForNewTensor(numDims, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, ownedDims, numDims, order);
    tensor_t *t = initTensor(shape, quantizationInitFloat(), NULL);
    if (data != NULL) {
        tensorFillFromFloatBuffer(t, data, calcNumberOfElementsByTensor(t));
    }
    return t;
}

static adaptivePoolRun_t build(float const *inputData, size_t const *inputDims, size_t outputSize,
                               float *outputBuf, size_t const *outputDims) {
    static adaptiveAvgPool1dConfig_t cfgStore;
    static layer_t layerStore;
    static layerConfig_t lcStore;

    quantization_t *q = quantizationInitFloat();
    initAdaptiveAvgPool1dConfig(&cfgStore, outputSize, q, q);

    lcStore.adaptiveAvgPool1d = &cfgStore;
    layerStore.config = &lcStore;

    adaptivePoolRun_t r = {0};
    r.layer = &layerStore;
    r.input = makeFloatTensor(inputDims, 3, inputData);
    r.output = makeFloatTensor(outputDims, 3, NULL);
    (void)outputBuf;
    r.q = q;
    return r;
}

void testForwardBasic(void) {
    size_t inDims[] = {1, 1, 4};
    size_t outDims[] = {1, 1, 2};
    float outData[1 * 1 * 2] = {0};
    adaptivePoolRun_t r = build(input_adaptiveAvgPool1d_basic, inDims, 2, outData, outDims);

    adaptiveAvgPool1dForward(r.layer, r.input, r.output, NULL);

    for (size_t i = 0; i < expectedForward_adaptiveAvgPool1d_basic_len; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-5f, expectedForward_adaptiveAvgPool1d_basic[i],
                                 ((float *)r.output->data)[i]);
    }
}

void testForwardMultiChannelOverlap(void) {
    size_t inDims[] = {1, 3, 5};
    size_t outDims[] = {1, 3, 2};
    float outData[1 * 3 * 2] = {0};
    adaptivePoolRun_t r = build(input_adaptiveAvgPool1d_multiChannel, inDims, 2, outData, outDims);

    adaptiveAvgPool1dForward(r.layer, r.input, r.output, NULL);

    for (size_t i = 0; i < expectedForward_adaptiveAvgPool1d_multiChannel_len; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-5f, expectedForward_adaptiveAvgPool1d_multiChannel[i],
                                 ((float *)r.output->data)[i]);
    }
}

void testForwardMultiBatch(void) {
    size_t inDims[] = {4, 2, 6};
    size_t outDims[] = {4, 2, 4};
    float outData[4 * 2 * 4] = {0};
    adaptivePoolRun_t r = build(input_adaptiveAvgPool1d_multiBatch, inDims, 4, outData, outDims);

    adaptiveAvgPool1dForward(r.layer, r.input, r.output, NULL);

    for (size_t i = 0; i < expectedForward_adaptiveAvgPool1d_multiBatch_len; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-5f, expectedForward_adaptiveAvgPool1d_multiBatch[i],
                                 ((float *)r.output->data)[i]);
    }
}

void testForwardGlobal(void) {
    size_t inDims[] = {1, 2, 7};
    size_t outDims[] = {1, 2, 1};
    float outData[1 * 2 * 1] = {0};
    adaptivePoolRun_t r = build(input_adaptiveAvgPool1d_global, inDims, 1, outData, outDims);

    adaptiveAvgPool1dForward(r.layer, r.input, r.output, NULL);

    for (size_t i = 0; i < expectedForward_adaptiveAvgPool1d_global_len; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-5f, expectedForward_adaptiveAvgPool1d_global[i],
                                 ((float *)r.output->data)[i]);
    }
}

void testForwardIdentity(void) {
    size_t inDims[] = {1, 1, 4};
    size_t outDims[] = {1, 1, 4};
    float outData[1 * 1 * 4] = {0};
    adaptivePoolRun_t r = build(input_adaptiveAvgPool1d_identity, inDims, 4, outData, outDims);

    adaptiveAvgPool1dForward(r.layer, r.input, r.output, NULL);

    for (size_t i = 0; i < expectedForward_adaptiveAvgPool1d_identity_len; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-5f, expectedForward_adaptiveAvgPool1d_identity[i],
                                 ((float *)r.output->data)[i]);
    }
}

void testForwardUpsample(void) {
    size_t inDims[] = {1, 1, 3};
    size_t outDims[] = {1, 1, 5};
    float outData[1 * 1 * 5] = {0};
    adaptivePoolRun_t r = build(input_adaptiveAvgPool1d_upsample, inDims, 5, outData, outDims);

    adaptiveAvgPool1dForward(r.layer, r.input, r.output, NULL);

    for (size_t i = 0; i < expectedForward_adaptiveAvgPool1d_upsample_len; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-5f, expectedForward_adaptiveAvgPool1d_upsample[i],
                                 ((float *)r.output->data)[i]);
    }
}

void testBackwardBasic(void) {
    size_t inDims[] = {1, 1, 4};
    size_t outDims[] = {1, 1, 2};
    float outData[1 * 1 * 2] = {0};
    adaptivePoolRun_t r = build(input_adaptiveAvgPool1d_basic, inDims, 2, outData, outDims);
    adaptiveAvgPool1dForward(r.layer, r.input, r.output, NULL);

    float gyData[1 * 1 * 2] = {1.0f, 1.0f};
    tensor_t *lossGrad = makeFloatTensor(outDims, 3, gyData);
    tensor_t *propLoss = makeFloatTensor(inDims, 3, NULL);

    adaptiveAvgPool1dBackward(r.layer, r.input, lossGrad, propLoss, NULL);

    for (size_t i = 0; i < expectedPropLoss_adaptiveAvgPool1d_basic_len; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-5f, expectedPropLoss_adaptiveAvgPool1d_basic[i],
                                 ((float *)propLoss->data)[i]);
    }
}

void testBackwardMultiChannelOverlap(void) {
    size_t inDims[] = {1, 3, 5};
    size_t outDims[] = {1, 3, 2};
    float outData[1 * 3 * 2] = {0};
    adaptivePoolRun_t r = build(input_adaptiveAvgPool1d_multiChannel, inDims, 2, outData, outDims);
    adaptiveAvgPool1dForward(r.layer, r.input, r.output, NULL);

    tensor_t *lossGrad = makeFloatTensor(outDims, 3, lossGrad_adaptiveAvgPool1d_multiChannel);
    tensor_t *propLoss = makeFloatTensor(inDims, 3, NULL);

    adaptiveAvgPool1dBackward(r.layer, r.input, lossGrad, propLoss, NULL);

    for (size_t i = 0; i < expectedPropLoss_adaptiveAvgPool1d_multiChannel_len; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-5f, expectedPropLoss_adaptiveAvgPool1d_multiChannel[i],
                                 ((float *)propLoss->data)[i]);
    }
}

void testBackwardMultiBatch(void) {
    size_t inDims[] = {4, 2, 6};
    size_t outDims[] = {4, 2, 4};
    float outData[4 * 2 * 4] = {0};
    adaptivePoolRun_t r = build(input_adaptiveAvgPool1d_multiBatch, inDims, 4, outData, outDims);
    adaptiveAvgPool1dForward(r.layer, r.input, r.output, NULL);

    tensor_t *lossGrad = makeFloatTensor(outDims, 3, lossGrad_adaptiveAvgPool1d_multiBatch);
    tensor_t *propLoss = makeFloatTensor(inDims, 3, NULL);

    adaptiveAvgPool1dBackward(r.layer, r.input, lossGrad, propLoss, NULL);

    for (size_t i = 0; i < expectedPropLoss_adaptiveAvgPool1d_multiBatch_len; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-5f, expectedPropLoss_adaptiveAvgPool1d_multiBatch[i],
                                 ((float *)propLoss->data)[i]);
    }
}

void testBackwardGlobal(void) {
    size_t inDims[] = {1, 2, 7};
    size_t outDims[] = {1, 2, 1};
    float outData[1 * 2 * 1] = {0};
    adaptivePoolRun_t r = build(input_adaptiveAvgPool1d_global, inDims, 1, outData, outDims);
    adaptiveAvgPool1dForward(r.layer, r.input, r.output, NULL);

    float gyData[1 * 2 * 1] = {1.0f, 1.0f};
    tensor_t *lossGrad = makeFloatTensor(outDims, 3, gyData);
    tensor_t *propLoss = makeFloatTensor(inDims, 3, NULL);

    adaptiveAvgPool1dBackward(r.layer, r.input, lossGrad, propLoss, NULL);

    for (size_t i = 0; i < expectedPropLoss_adaptiveAvgPool1d_global_len; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-5f, expectedPropLoss_adaptiveAvgPool1d_global[i],
                                 ((float *)propLoss->data)[i]);
    }
}

void testBackwardUpsample(void) {
    size_t inDims[] = {1, 1, 3};
    size_t outDims[] = {1, 1, 5};
    float outData[1 * 1 * 5] = {0};
    adaptivePoolRun_t r = build(input_adaptiveAvgPool1d_upsample, inDims, 5, outData, outDims);
    adaptiveAvgPool1dForward(r.layer, r.input, r.output, NULL);

    tensor_t *lossGrad = makeFloatTensor(outDims, 3, lossGrad_adaptiveAvgPool1d_upsample);
    tensor_t *propLoss = makeFloatTensor(inDims, 3, NULL);

    adaptiveAvgPool1dBackward(r.layer, r.input, lossGrad, propLoss, NULL);

    for (size_t i = 0; i < expectedPropLoss_adaptiveAvgPool1d_upsample_len; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-5f, expectedPropLoss_adaptiveAvgPool1d_upsample[i],
                                 ((float *)propLoss->data)[i]);
    }
}

/* The FLOAT32 dx arm must OUT_WRITE propLoss -- the remat arena
 * hands it bytes a previous step left behind. Adaptive windows tile the whole
 * input, and 0xA5A5A5A5 read as a float is -2.87e-16, which `+=` of an O(1)
 * gradient absorbs exactly, so the first call exposes stale bytes only where
 * every contribution is exactly zero. L=6 -> 4 gives windows [0,2) [1,3)
 * [3,5) [4,6) (1 and 4 twice); each (b, c) row zeroes one window whose cell no
 * other window touches (idx 0, 2, 3, 5 in turn). The second call catches an
 * accumulating arm on every touched cell. All values are dyadic, so the
 * compare is bit-exact. */
void testAdaptiveAvgPool1dBackwardFloatOverwritesStalePropLoss(void) {
    size_t inDims[] = {2, 2, 6};
    size_t outDims[] = {2, 2, 4};
    float const gyData[2 * 2 * 4] = {
        0.0f,  1.0f,  -2.0f, 0.5f,  // b0c0: idx 0 gets no gradient
        3.0f,  0.0f,  1.0f,  -1.0f, // b0c1: idx 2 gets no gradient
        -1.0f, 2.0f,  0.0f,  4.0f,  // b1c0: idx 3 gets no gradient
        0.25f, -0.5f, 1.5f,  0.0f,  // b1c1: idx 5 gets no gradient
    };
    float const expectedDx[2 * 2 * 6] = {
        0.0f,   0.5f,    0.5f,   -1.0f, -0.75f, 0.25f, // b0c0
        1.5f,   1.5f,    0.0f,   0.5f,  0.0f,   -0.5f, // b0c1
        -0.5f,  0.5f,    1.0f,   0.0f,  2.0f,   2.0f,  // b1c0
        0.125f, -0.125f, -0.25f, 0.75f, 0.75f,  0.0f,  // b1c1
    };

    adaptivePoolRun_t r = build(NULL, inDims, 4, NULL, outDims);
    tensor_t *lossGrad = makeFloatTensor(outDims, 3, gyData);
    tensor_t *propLoss = makeFloatTensor(inDims, 3, NULL);
    size_t propLossElements = calcNumberOfElementsByTensor(propLoss);
    float firstDx[2 * 2 * 6];
    float secondDx[2 * 2 * 6];

    memset(propLoss->data, 0xA5, propLossElements * sizeof(float));
    adaptiveAvgPool1dBackward(r.layer, r.input, lossGrad, propLoss, NULL);
    memcpy(firstDx, propLoss->data, sizeof(firstDx));
    adaptiveAvgPool1dBackward(r.layer, r.input, lossGrad, propLoss, NULL);
    memcpy(secondDx, propLoss->data, sizeof(secondDx));

    freeTensor(propLoss);
    freeTensor(lossGrad);
    freeTensor(r.output);
    freeTensor(r.input);
    freeQuantization(r.q);

    TEST_ASSERT_EQUAL_size_t_MESSAGE(2 * 2 * 6, propLossElements, "fixture: propLoss size");
    TEST_ASSERT_EQUAL_MEMORY_MESSAGE(expectedDx, firstDx, sizeof(expectedDx),
                                     "dx must not keep the prefilled 0xA5 bytes");
    TEST_ASSERT_EQUAL_MEMORY_MESSAGE(expectedDx, secondDx, sizeof(expectedDx),
                                     "a repeated backward must reproduce dx (OUT_WRITE)");
}

void testCalcOutputShapeFixedRegardlessOfInput(void) {
    static adaptiveAvgPool1dConfig_t cfgStore;
    static layer_t layerStore;
    static layerConfig_t lcStore;
    quantization_t *q = quantizationInitFloat();
    initAdaptiveAvgPool1dConfig(&cfgStore, 3, q, q);
    lcStore.adaptiveAvgPool1d = &cfgStore;
    layerStore.config = &lcStore;

    size_t inDims[3] = {1, 5, 20};
    size_t inOrder[3];
    setOrderOfDimsForNewTensor(3, inOrder);
    shape_t inShape;
    setShape(&inShape, inDims, 3, inOrder);

    size_t outDims[3] = {0, 0, 0};
    size_t outOrder[3] = {0, 0, 0};
    shape_t outShape;
    outShape.dimensions = outDims;
    outShape.numberOfDimensions = 3;
    outShape.orderOfDimensions = outOrder;

    adaptiveAvgPool1dCalcOutputShape(&layerStore, &inShape, &outShape);

    TEST_ASSERT_EQUAL_UINT(3, outShape.numberOfDimensions);
    TEST_ASSERT_EQUAL_UINT(1, outShape.dimensions[0]);
    TEST_ASSERT_EQUAL_UINT(5, outShape.dimensions[1]);
    TEST_ASSERT_EQUAL_UINT(3, outShape.dimensions[2]);
    freeQuantization(q);
}

// forwardMath stays FLOAT32, but a SYM_INT32 producer tensor must be
// dequantized by the executeOp prologue rather than reinterpreted as
// raw float bits. absMax(1,2,3,4)=4.0 -> scale=4/2047; per-element error
// <= 0.5*scale ~ 9.8e-4 -> 5e-3 leaves a >5x margin.
void testAdaptiveAvgPool1dForwardWithSymInt32Input(void) {
    size_t inDims[] = {1, 1, 4};
    size_t outDims[] = {1, 1, 2};

    static adaptiveAvgPool1dConfig_t cfgStore;
    static layer_t layerStore;
    static layerConfig_t lcStore;

    quantization_t *floatQ = quantizationInitFloat();
    initAdaptiveAvgPool1dConfig(&cfgStore, 2, floatQ, floatQ);
    lcStore.adaptiveAvgPool1d = &cfgStore;
    layerStore.config = &lcStore;

    size_t *ownedDims = reserveMemory(3 * sizeof(size_t));
    memcpy(ownedDims, inDims, 3 * sizeof(size_t));
    size_t *order = reserveMemory(3 * sizeof(size_t));
    setOrderOfDimsForNewTensor(3, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, ownedDims, 3, order);
    tensor_t *symInput = initTensor(shape, quantizationInitSymInt32WithBits(HALF_AWAY, 12), NULL);
    tensorFillFromFloatBuffer(symInput, input_adaptiveAvgPool1d_basic,
                              calcNumberOfElementsByTensor(symInput));

    tensor_t *output = makeFloatTensor(outDims, 3, NULL);

    adaptiveAvgPool1dForward(&layerStore, symInput, output, NULL);

    for (size_t i = 0; i < expectedForward_adaptiveAvgPool1d_basic_len; i++) {
        TEST_ASSERT_FLOAT_WITHIN(5e-3f, expectedForward_adaptiveAvgPool1d_basic[i],
                                 ((float *)output->data)[i]);
    }
}

/* ---- SYM_INT32 arm ---- */

/* Build a SYM_INT32 (HALF_AWAY, qMaxBits=12) tensor from a float fixture;
 * fixtures are dequant-round-trip-stable
 * (sym_gold.stable_dequant_i12) so the C side lands on exactly the gold
 * mantissas+scale. NULL vals -> zero mantissas, scale 1.0. */
static tensor_t *buildSymTensor(size_t const *dims, size_t numDims, float const *vals) {
    size_t *ownedDims = reserveMemory(numDims * sizeof(size_t));
    memcpy(ownedDims, dims, numDims * sizeof(size_t));
    size_t *order = reserveMemory(numDims * sizeof(size_t));
    setOrderOfDimsForNewTensor(numDims, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, ownedDims, numDims, order);
    tensor_t *t = initTensor(shape, quantizationInitSymInt32WithBits(HALF_AWAY, 12), NULL);
    if (vals != NULL) {
        tensorFillFromFloatBuffer(t, vals, calcNumberOfElementsByTensor(t));
    }
    return t;
}

static void assertSymTensorMatchesGold(tensor_t *t, int32_t const *mantissas, size_t len,
                                       float expectedScale, int32_t mantissaTol, float scaleTol,
                                       float const *dequant, float dequantTol) {
    int32_t const *m = (int32_t const *)t->data;
    float scale = odtScaleToFloat(((symInt32QConfig_t *)t->quantization->qConfig)->scale);
    TEST_ASSERT_FLOAT_WITHIN(expectedScale * scaleTol, expectedScale, scale);
    for (size_t i = 0; i < len; i++) {
        TEST_ASSERT_INT_WITHIN(mantissaTol, mantissas[i], m[i]);
        TEST_ASSERT_FLOAT_WITHIN(dequantTol, dequant[i], (float)m[i] * scale);
    }
}

#define ASSERT_SYM_FORWARD_GOLD(t, fix)                                                            \
    assertSymTensorMatchesGold(                                                                    \
        t, expectedForwardMantissas_adaptiveAvgPool1dSym_##fix,                                    \
        expectedForwardMantissas_adaptiveAvgPool1dSym_##fix##_len,                                 \
        expectedForwardScale_adaptiveAvgPool1dSym_##fix, mantissaTol_adaptiveAvgPool1dSym_##fix,   \
        scaleTol_adaptiveAvgPool1dSym_##fix, expectedForwardDequant_adaptiveAvgPool1dSym_##fix,    \
        forwardDequantTol_adaptiveAvgPool1dSym_##fix)

#define ASSERT_SYM_PROPLOSS_GOLD(t, fix)                                                           \
    assertSymTensorMatchesGold(                                                                    \
        t, expectedPropLossMantissas_adaptiveAvgPool1dSym_##fix,                                   \
        expectedPropLossMantissas_adaptiveAvgPool1dSym_##fix##_len,                                \
        expectedPropLossScale_adaptiveAvgPool1dSym_##fix, mantissaTol_adaptiveAvgPool1dSym_##fix,  \
        scaleTol_adaptiveAvgPool1dSym_##fix, expectedPropLossDequant_adaptiveAvgPool1dSym_##fix,   \
        propLossDequantTol_adaptiveAvgPool1dSym_##fix)

/* Mirrors build() but on SYM_INT32 wires: forwardQ/propLossQ declare
 * ARITH_SYM_INT32 compute via arithmeticFromQuantizationOrDefault. */
static adaptivePoolRun_t buildSym(float const *inputData, size_t const *inputDims,
                                  size_t outputSize, size_t const *outputDims) {
    static adaptiveAvgPool1dConfig_t cfgStore;
    static layer_t layerStore;
    static layerConfig_t lcStore;

    quantization_t *q = quantizationInitSymInt32(HALF_AWAY);
    initAdaptiveAvgPool1dConfig(&cfgStore, outputSize, q, q);

    lcStore.adaptiveAvgPool1d = &cfgStore;
    layerStore.config = &lcStore;

    adaptivePoolRun_t r = {0};
    r.layer = &layerStore;
    r.input = buildSymTensor(inputDims, 3, inputData);
    r.output = buildSymTensor(outputDims, 3, NULL);
    r.q = q;
    return r;
}

void testForwardBackwardSymUneven(void) {
    size_t inDims[] = {1, 1, 5};
    size_t outDims[] = {1, 1, 3};

    // L=5 -> O=3: window counts 2/3/2 with overlaps — varying divisor is the
    // core adaptive case; the symUneven gold set contains an exact .5-tie
    // (sum 981, count 2), pinning half-away-from-zero integer division.
    adaptivePoolRun_t r = buildSym(input_adaptiveAvgPool1dSym_symUneven, inDims, 3, outDims);

    adaptiveAvgPool1dForward(r.layer, r.input, r.output, NULL);
    ASSERT_SYM_FORWARD_GOLD(r.output, symUneven);

    tensor_t *lossGrad = buildSymTensor(outDims, 3, lossGrad_adaptiveAvgPool1dSym_symUneven);
    tensor_t *propLoss = buildSymTensor(inDims, 3, NULL);

    adaptiveAvgPool1dBackward(r.layer, r.input, lossGrad, propLoss, NULL);
    ASSERT_SYM_PROPLOSS_GOLD(propLoss, symUneven);
}

void testForwardBackwardSymGlobal(void) {
    size_t inDims[] = {1, 2, 6};
    size_t outDims[] = {1, 2, 1};

    // Global average: count = L, the largest divisor.
    adaptivePoolRun_t r = buildSym(input_adaptiveAvgPool1dSym_symGlobal, inDims, 1, outDims);

    adaptiveAvgPool1dForward(r.layer, r.input, r.output, NULL);
    ASSERT_SYM_FORWARD_GOLD(r.output, symGlobal);

    tensor_t *lossGrad = buildSymTensor(outDims, 3, lossGrad_adaptiveAvgPool1dSym_symGlobal);
    tensor_t *propLoss = buildSymTensor(inDims, 3, NULL);

    adaptiveAvgPool1dBackward(r.layer, r.input, lossGrad, propLoss, NULL);
    ASSERT_SYM_PROPLOSS_GOLD(propLoss, symGlobal);
}

static tensor_t *buildSymTensorWithBits(size_t const *dims, size_t numDims, uint8_t qMaxBits) {
    size_t *ownedDims = reserveMemory(numDims * sizeof(size_t));
    memcpy(ownedDims, dims, numDims * sizeof(size_t));
    size_t *order = reserveMemory(numDims * sizeof(size_t));
    setOrderOfDimsForNewTensor(numDims, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, ownedDims, numDims, order);
    return initTensor(shape, quantizationInitSymInt32WithBits(HALF_AWAY, qMaxBits), NULL);
}

/* Value-sum guard, N branch: the global-pool window (outputSize=1) sums
 * inputLength terms — at qMaxBits=16 the bound is 2^(32-16) = 65536, so
 * L=65536 must fail fast instead of silently overflowing the int32 sum. */
void testForwardSymRejectsTermsOverBound(void) {
    size_t inDims[] = {1, 1, 65536};
    size_t outDims[] = {1, 1, 1};

    adaptivePoolRun_t r = buildSym(NULL, inDims, 1, outDims);
    r.input = buildSymTensorWithBits(inDims, 3, 16);

    ASSERT_EXITS_WITH_FAILURE(adaptiveAvgPool1dForward(r.layer, r.input, r.output, NULL));
}

/* Value-sum guard, width branch: a 31-bit loss-grad mantissa can overflow the
 * int32 scatter accumulator after 2 covering windows — the backward kernel
 * must fail fast on qMaxBits > 16. */
void testBackwardSymRejectsWideLossGrad(void) {
    size_t inDims[] = {1, 1, 5};
    size_t outDims[] = {1, 1, 3};

    adaptivePoolRun_t r = buildSym(input_adaptiveAvgPool1dSym_symUneven, inDims, 3, outDims);

    tensor_t *lossGrad = buildSymTensorWithBits(outDims, 3, 31);
    tensor_t *propLoss = buildSymTensor(inDims, 3, NULL);

    ASSERT_EXITS_WITH_FAILURE(
        adaptiveAvgPool1dBackward(r.layer, r.input, lossGrad, propLoss, NULL));
}

/* ---- native ARITH_BFP arms ---- */

/* Build a BFP wire with EXACT codes and per-group exponents.
 * Writing the packed payload directly (byteConversion) instead of quantizing
 * keeps the fixture independent of the quantizer and lets the test pin the
 * borrowed exponents the kernel folds with. */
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

/* Pools have no weight operand, so the width anchor for
 * staging is the layer's OWN produced-wire config — outputQ for the forward,
 * propLossQ for the backward. initAdaptiveAvgPool1dConfig derives both math
 * slots from it, so passing a BFP wireQ selects the native arms. */
static layer_t *adaptiveBuildBfpLayer(adaptiveAvgPool1dConfig_t *cfgStore, layerConfig_t *lcStore,
                                      layer_t *layerStore, size_t outputSize,
                                      quantization_t *wireQ) {
    initAdaptiveAvgPool1dConfig(cfgStore, outputSize, wireQ, wireQ);
    layerStore->type = ADAPTIVE_AVGPOOL1D;
    lcStore->adaptiveAvgPool1d = cfgStore;
    layerStore->config = lcStore;
    return layerStore;
}

/* Borrowed BFP-stored grouped input (never re-blocked): the kernel folds
 * same-group segments with ldexpf into the FLOAT32 raw and divides by
 * EACH window's own count there — L=8, O=3 gives counts 3/4/3, so a constant
 * divisor is observably wrong. A FLOAT32 output wire makes the OUT_WRITE
 * epilogue a memmove, so the comparison is bit-exact. */
void testAdaptiveAvgPool1dForwardBfpBorrowedGroupedInput(void) {
    size_t inputDims[] = {1, 2, 8};
    size_t outputDims[] = {1, 2, 3};
    int32_t inCodes[16];
    for (size_t i = 0; i < kBfpAdaptiveInCodes_len; i++) {
        inCodes[i] = kBfpAdaptiveInCodes[i];
    }
    tensor_t *input =
        buildBfpWireWithCodes(inputDims, 3, (uint8_t)kBfpAdaptiveMantissaBits,
                              (uint8_t)kBfpAdaptiveExponentBits, (size_t)kBfpAdaptiveInNumGroups,
                              (size_t)kBfpAdaptiveInGroupSize, inCodes, kBfpAdaptiveInExps);
    tensor_t *output = makeFloatTensor(outputDims, 3, NULL);
    quantization_t *wireQ = quantizationInitBfpGrouped(
        (uint8_t)kBfpAdaptiveMantissaBits, (uint8_t)kBfpAdaptiveExponentBits, HALF_AWAY,
        (size_t)kBfpAdaptiveInNumGroups, (size_t)kBfpAdaptiveInGroupSize);
    adaptiveAvgPool1dConfig_t cfg;
    layerConfig_t lc;
    layer_t layer;
    adaptiveBuildBfpLayer(&cfg, &lc, &layer, (size_t)kBfpAdaptiveOutputSize, wireQ);

    adaptiveAvgPool1dForward(&layer, input, output, NULL);

    TEST_ASSERT_EQUAL_MEMORY_MESSAGE(kBfpAdaptiveExpectedForward, output->data,
                                     kBfpAdaptiveExpectedForward_len * sizeof(float),
                                     "each adaptive window divides by ITS OWN count in float32");
    freeQuantization(wireQ);
    freeTensor(output);
    freeTensor(input);
}

void testAdaptiveAvgPool1dBackwardBfpScattersIntoFloat32Raw(void) {
    size_t inputDims[] = {1, 2, 8};
    size_t outputDims[] = {1, 2, 3};
    int32_t gyCodes[6];
    for (size_t i = 0; i < kBfpAdaptiveGyCodes_len; i++) {
        gyCodes[i] = kBfpAdaptiveGyCodes[i];
    }
    tensor_t *lossGrad =
        buildBfpWireWithCodes(outputDims, 3, (uint8_t)kBfpAdaptiveMantissaBits,
                              (uint8_t)kBfpAdaptiveExponentBits, (size_t)kBfpAdaptiveGyNumGroups,
                              (size_t)kBfpAdaptiveGyGroupSize, gyCodes, kBfpAdaptiveGyExps);
    tensor_t *propLoss = makeFloatTensor(inputDims, 3, NULL);
    quantization_t *wireQ = quantizationInitBfpGrouped(
        (uint8_t)kBfpAdaptiveMantissaBits, (uint8_t)kBfpAdaptiveExponentBits, HALF_AWAY,
        (size_t)kBfpAdaptiveGyNumGroups, (size_t)kBfpAdaptiveGyGroupSize);
    adaptiveAvgPool1dConfig_t cfg;
    layerConfig_t lc;
    layer_t layer;
    adaptiveBuildBfpLayer(&cfg, &lc, &layer, (size_t)kBfpAdaptiveOutputSize, wireQ);

    /* Called TWICE on purpose: dx is OUT_WRITE, so a repeated backward must
     * reproduce the same numbers — that contract is what this test pins. The
     * second call is also the best available observability for the kernel's
     * memset of the funnel's uninitialized Phase-2 scratch: that stack VLA can
     * read as zero (it holds whatever the prologue's callee frames left at
     * this stack depth), so a single call may not notice a missing memset;
     * whether it does depends on the stack layout. */
    adaptiveAvgPool1dBackward(&layer, NULL, lossGrad, propLoss, NULL);
    adaptiveAvgPool1dBackward(&layer, NULL, lossGrad, propLoss, NULL);

    TEST_ASSERT_EQUAL_MEMORY_MESSAGE(kBfpAdaptiveExpectedBackward, propLoss->data,
                                     kBfpAdaptiveExpectedBackward_len * sizeof(float),
                                     "dx spreads each output cell by 1/count into the float raw");
    freeQuantization(wireQ);
    freeTensor(propLoss);
    freeTensor(lossGrad);
}

/* The FLOAT32 backward casts both wires to float, so a BFP wire must die. */
void testAdaptiveAvgPool1dBackwardFloatRejectsBfpWires(void) {
    size_t inputDims[] = {1, 2, 8};
    size_t outputDims[] = {1, 2, 3};
    tensor_t *bfpLossGrad = buildBfpWireWithCodes(
        outputDims, 3, (uint8_t)kBfpAdaptiveMantissaBits, (uint8_t)kBfpAdaptiveExponentBits,
        (size_t)kBfpAdaptiveGyNumGroups, (size_t)kBfpAdaptiveGyGroupSize, NULL, NULL);
    tensor_t *floatLossGrad = makeFloatTensor(outputDims, 3, NULL);
    tensor_t *floatPropLoss = makeFloatTensor(inputDims, 3, NULL);
    tensor_t *bfpPropLoss = buildBfpWireWithCodes(
        inputDims, 3, (uint8_t)kBfpAdaptiveMantissaBits, (uint8_t)kBfpAdaptiveExponentBits,
        (size_t)kBfpAdaptiveInNumGroups, (size_t)kBfpAdaptiveInGroupSize, NULL, NULL);

    quantization_t *floatQ = quantizationInitFloat();
    adaptiveAvgPool1dConfig_t floatCfg;
    layerConfig_t floatLc;
    layer_t floatLayer;
    adaptiveBuildBfpLayer(&floatCfg, &floatLc, &floatLayer, (size_t)kBfpAdaptiveOutputSize, floatQ);
    ASSERT_EXITS_WITH_OUTPUT(
        1, "AdaptiveAvgPool1d backward (lossGrad): no BFP semantics",
        adaptiveAvgPool1dBackward(&floatLayer, NULL, bfpLossGrad, floatPropLoss, NULL));
    ASSERT_EXITS_WITH_OUTPUT(
        1, "AdaptiveAvgPool1d backward (propLoss): no BFP semantics",
        adaptiveAvgPool1dBackward(&floatLayer, NULL, floatLossGrad, bfpPropLoss, NULL));

    freeQuantization(floatQ);
    freeTensor(bfpPropLoss);
    freeTensor(floatPropLoss);
    freeTensor(floatLossGrad);
    freeTensor(bfpLossGrad);
}

/* The forward writes [B, C, outputSize] output cells from the input's dims, so
 * an input of the wrong rank or an output of another shape must die first. */
void testAdaptiveAvgPool1dForwardRejectsMismatchedShapes(void) {
    size_t inDims[] = {2, 2, 6};
    size_t outDims[] = {2, 2, 4};
    size_t rank2Dims[] = {2, 12};
    size_t smallBatch[] = {1, 2, 4};
    size_t fewerChannels[] = {2, 1, 4};
    size_t shorter[] = {2, 2, 3};
    adaptivePoolRun_t r = build(NULL, inDims, 4, NULL, outDims);
    tensor_t *rank2Input = makeFloatTensor(rank2Dims, 2, NULL);
    tensor_t *batchOut = makeFloatTensor(smallBatch, 3, NULL);
    tensor_t *channelOut = makeFloatTensor(fewerChannels, 3, NULL);
    tensor_t *lengthOut = makeFloatTensor(shorter, 3, NULL);

    ASSERT_EXITS_WITH_OUTPUT(1,
                             "AdaptiveAvgPool1d expects 3D input [batch, channel, length], got 2D",
                             adaptiveAvgPool1dForward(r.layer, rank2Input, r.output, NULL));
    ASSERT_EXITS_WITH_OUTPUT(1, "AdaptiveAvgPool1d forward: output dim 0 must be 2, got 1",
                             adaptiveAvgPool1dForward(r.layer, r.input, batchOut, NULL));
    ASSERT_EXITS_WITH_OUTPUT(1, "AdaptiveAvgPool1d forward: output dim 1 must be 2, got 1",
                             adaptiveAvgPool1dForward(r.layer, r.input, channelOut, NULL));
    ASSERT_EXITS_WITH_OUTPUT(1, "AdaptiveAvgPool1d forward: output dim 2 must be 4, got 3",
                             adaptiveAvgPool1dForward(r.layer, r.input, lengthOut, NULL));

    freeTensor(lengthOut);
    freeTensor(channelOut);
    freeTensor(batchOut);
    freeTensor(rank2Input);
    freeTensor(r.output);
    freeTensor(r.input);
    freeQuantization(r.q);
}

/* An empty input has no window to average. The input is stack-built: the
 * check fires before any data is read. */
void testAdaptiveAvgPool1dForwardRejectsEmptyInput(void) {
    size_t inDims[] = {1, 1, 4};
    size_t outDims[] = {1, 1, 2};
    adaptivePoolRun_t r = build(NULL, inDims, 2, NULL, outDims);
    float dummy[1] = {0.0f};
    size_t emptyDims[3] = {1, 1, 0};
    size_t order[3] = {0, 1, 2};
    shape_t emptyShape = {
        .numberOfDimensions = 3, .dimensions = emptyDims, .orderOfDimensions = order};
    tensor_t emptyInput = {
        .data = (uint8_t *)dummy, .shape = &emptyShape, .quantization = r.input->quantization};

    ASSERT_EXITS_WITH_OUTPUT(1, "AdaptiveAvgPool1d: input length must be > 0",
                             adaptiveAvgPool1dForward(r.layer, &emptyInput, r.output, NULL));

    freeTensor(r.output);
    freeTensor(r.input);
    freeQuantization(r.q);
}

/* The backward reads lossGrad as [B, C, outputSize] of propLoss's shape and
 * scatters into propLoss, so a propLoss of the wrong rank or a loss of another
 * shape must die first. */
void testAdaptiveAvgPool1dBackwardRejectsMismatchedShapes(void) {
    size_t inDims[] = {2, 2, 6};
    size_t outDims[] = {2, 2, 4};
    size_t rank2Dims[] = {2, 12};
    size_t smallBatch[] = {1, 2, 4};
    size_t fewerChannels[] = {2, 1, 4};
    size_t shorter[] = {2, 2, 3};
    adaptivePoolRun_t r = build(NULL, inDims, 4, NULL, outDims);
    tensor_t *lossGrad = makeFloatTensor(outDims, 3, NULL);
    tensor_t *propLoss = makeFloatTensor(inDims, 3, NULL);
    tensor_t *rank2PropLoss = makeFloatTensor(rank2Dims, 2, NULL);
    tensor_t *batchLoss = makeFloatTensor(smallBatch, 3, NULL);
    tensor_t *channelLoss = makeFloatTensor(fewerChannels, 3, NULL);
    tensor_t *lengthLoss = makeFloatTensor(shorter, 3, NULL);

    ASSERT_EXITS_WITH_OUTPUT(
        1, "AdaptiveAvgPool1d expects 3D input [batch, channel, length], got 2D",
        adaptiveAvgPool1dBackward(r.layer, NULL, lossGrad, rank2PropLoss, NULL));
    ASSERT_EXITS_WITH_OUTPUT(1, "AdaptiveAvgPool1d backward: loss dim 0 must be 2, got 1",
                             adaptiveAvgPool1dBackward(r.layer, NULL, batchLoss, propLoss, NULL));
    ASSERT_EXITS_WITH_OUTPUT(1, "AdaptiveAvgPool1d backward: loss dim 1 must be 2, got 1",
                             adaptiveAvgPool1dBackward(r.layer, NULL, channelLoss, propLoss, NULL));
    ASSERT_EXITS_WITH_OUTPUT(1, "AdaptiveAvgPool1d backward: loss dim 2 must be 4, got 3",
                             adaptiveAvgPool1dBackward(r.layer, NULL, lengthLoss, propLoss, NULL));

    freeTensor(lengthLoss);
    freeTensor(channelLoss);
    freeTensor(batchLoss);
    freeTensor(rank2PropLoss);
    freeTensor(propLoss);
    freeTensor(lossGrad);
    freeTensor(r.output);
    freeTensor(r.input);
    freeQuantization(r.q);
}

/* The SR forward rounds in the OUT_WRITE epilogue of its forward op: OP 0
 * under the FORWARD phase of the layer key. The state from the Python mirror,
 * tags as numbers (FORWARD 4, OP 7, OUT 10):
 *   uv run python -c "from examples._shared.keyed_rng import fold, key_from_seed as kfs,
 *   open_stream as o; print(hex(o(fold(fold(fold(kfs(0xa003), 4, 0), 7, 0), 10, 0))))" */
#define ADAPTIVE_KEYED_SEED 0xa003u
#define ADAPTIVE_KEYED_OUT_STATE 0x13cb30fau

/* AdaptiveAvgPool1d(4) over 4 channels of length 6: 16 outputs, each rounded
 * SR into an 8-bit SYM_INT32 output by its own draw. */
void testAdaptiveAvgPool1dSrForwardIsAPureFunctionOfItsForwardOpKey(void) {
    size_t inputDims[] = {1, 4, 6};
    quantization_t *q = quantizationInitFloat();
    adaptiveAvgPool1dConfig_t cfg;
    initAdaptiveAvgPool1dConfig(&cfg, 4, q, q);
    layerConfig_t lc = {.adaptiveAvgPool1d = &cfg};
    layer_t layer = {.type = ADAPTIVE_AVGPOOL1D, .config = &lc};
    float values[24];
    for (size_t i = 0; i < 24; i++) {
        values[i] = 0.37f * (float)((i * 7) % 24) - 3.1f;
    }
    tensor_t *input = makeFloatTensor(inputDims, 3, values);
    keyedSymForward_t f = {.layer = &layer,
                           .input = input,
                           .outDims = {1, 4, 4},
                           .outRank = 3,
                           .forwardRounding = &cfg.forwardMath.roundingMode};

    assertKeyedSymForwardDrawsFrom(&f, ADAPTIVE_KEYED_SEED,
                                   keyedOpOutState(ADAPTIVE_KEYED_SEED, RNG_TAG_FORWARD, 0u),
                                   ADAPTIVE_KEYED_OUT_STATE);

    freeTensor(input);
    freeQuantization(q);
}

void testAdaptiveAvgPool1dInitConfigClearsOwnsQuantizations(void) {
    adaptiveAvgPool1dConfig_t cfg;
    memset(&cfg, 0xFF, sizeof cfg);
    initAdaptiveAvgPool1dConfig(&cfg, 2, NULL, NULL);
    TEST_ASSERT_EQUAL_UINT8(0, *(const unsigned char *)&cfg.ownsQuantizations);
}

/* A packed SYM 8 dy (5, -3 at scale 1/16) into a packed ASYM 8 dx under FLOAT32 math: the
 * backward converts both wires instead of reading their bytes as floats, and writes no byte past
 * the dx's four. One ASYM 8 step of the dx's [-3, 5] range is 8 / 255, so half of it bounds each
 * decoded value's error. */
#define POOL_PACKED_DX_TOL (0.5f * 8.0f / 255.0f + 1e-6f)

static void poolPackedWires(packedWire_t *dy, packedWire_t *dx) {
    static const size_t dyDims[3] = {1, 1, 2};
    static const size_t dxDims[3] = {1, 1, 4};
    (void)packedWireInit(dy, SYM, 8, (const int32_t[]){80, -48}, 2, 0.0625f, 0);
    packedWireView(dy, dyDims, 3);
    (void)packedWireInit(dx, ASYM, 8, (const int32_t[]){0, 0, 0, 0}, 4, 1.0f, 0);
    packedWireView(dx, dxDims, 3);
    memset(dx->bytes + 4, 0xEE, sizeof dx->bytes - 4);
}

static void assertPoolPackedDx(const packedWire_t *dx, const float *expected) {
    for (size_t i = 4; i < sizeof dx->bytes; i++) {
        TEST_ASSERT_EQUAL_HEX8_MESSAGE(0xEE, dx->bytes[i], "the backward wrote past the dx wire");
    }
    float got[4];
    packedWireValues(dx, got);
    for (size_t i = 0; i < 4; i++) {
        TEST_ASSERT_FLOAT_WITHIN(POOL_PACKED_DX_TOL, expected[i], got[i]);
    }
}
void testAdaptiveAvgPool1dFloatBackwardConvertsPackedWires(void) {
    adaptivePoolRun_t r = build(NULL, (size_t[]){1, 1, 4}, 2, NULL, (size_t[]){1, 1, 2});
    packedWire_t dy;
    packedWire_t dx;
    poolPackedWires(&dy, &dx);
    adaptiveAvgPool1dBackward(r.layer, NULL, &dy.t, &dx.t, NULL);
    assertPoolPackedDx(&dx, (const float[]){2.5f, 2.5f, -1.5f, -1.5f});
    freeTensor(r.output);
    freeTensor(r.input);
    freeQuantization(r.q);
}

/* ---- keyed stochastic rounding of the backward and the BFP staging -------------------------- */

/* Off-grid values, read from tables: a computed fixture could be contracted into an FMA on one
 * host and not on another. */
static const float kAdaptiveKeyedDy[16] = {1.37f,  -2.91f, 0.55f,  2.03f, -0.82f, 1.66f,
                                           -1.19f, 2.71f,  -2.38f, 0.13f, 1.94f,  -0.47f,
                                           2.29f,  -1.73f, 0.91f,  -2.62f};
static const float kAdaptiveKeyedX[28] = {-0.61f, 1.08f, -1.87f, 0.34f,  2.46f,  -2.15f, 0.79f,
                                          -0.28f, 1.51f, -1.42f, 2.88f,  -0.96f, 0.17f,  1.23f,
                                          -2.74f, 0.66f, 1.12f,  -0.39f, -2.07f, 2.57f,  -1.31f,
                                          0.48f,  1.79f, -2.44f, 0.93f,  -1.64f, 2.22f,  -0.71f};

static tensor_t *adaptiveKeyedWire(const size_t *dims, quantization_t *q) {
    size_t *ownedDims = reserveMemory(3 * sizeof(size_t));
    memcpy(ownedDims, dims, 3 * sizeof(size_t));
    size_t *order = reserveMemory(3 * sizeof(size_t));
    setOrderOfDimsForNewTensor(3, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, ownedDims, 3, order);
    return initTensor(shape, q, NULL);
}

/* A keyedRun_t: one SYM_INT32 backward of a FLOAT32 dy [1, 4, 4] into a fresh 8-bit SYM_INT32
 * dx [1, 4, 7]; out = the dx codes, then the scale. */
static size_t adaptiveKeyedBackwardRun(void *ctx, uint64_t seed, bool stochastic,
                                       uint8_t out[KEYED_DRAW_MAX_BYTES]) {
    tensor_t *dy = ctx;
    const roundingMode_t mode = stochastic ? SR_HALF_AWAY : HALF_AWAY;
    adaptiveAvgPool1dConfig_t cfg;
    initAdaptiveAvgPool1dConfig(&cfg, 4, NULL, NULL);
    cfg.propLossMath = (arithmetic_t){ARITH_SYM_INT32, mode};
    layerConfig_t lc = {.adaptiveAvgPool1d = &cfg};
    layer_t layer = {.type = ADAPTIVE_AVGPOOL1D, .config = &lc};
    tensor_t *dx =
        adaptiveKeyedWire((size_t[]){1, 4, 7}, quantizationInitSymInt32WithBits(HALF_AWAY, 8));
    const layerExec_t exec = {.key = rngKeyFromSeed(seed)};

    adaptiveAvgPool1dBackward(&layer, NULL, dy, dx, &exec);

    memcpy(out, dx->data, 28 * sizeof(int32_t));
    memcpy(out + 28 * sizeof(int32_t), &((symInt32QConfig_t *)dx->quantization->qConfig)->scale,
           sizeof(odtScale_t));
    freeTensor(dx);
    return 28 * sizeof(int32_t) + sizeof(odtScale_t);
}

/* The SR backward rounds in the OUT_WRITE epilogue of its dx op: OP 1 under the BACKWARD phase
 * of the layer key. The state from the Python mirror (BACKWARD 5, OP 7, OUT 10):
 *   uv run python -c "from examples._shared.keyed_rng import fold, key_from_seed as kfs,
 *   open_stream as o; print(hex(o(fold(fold(fold(kfs(0xa004), 5, 0), 7, 1), 10, 0))))" */
#define ADAPTIVE_KEYED_BACKWARD_SEED 0xa004u
#define ADAPTIVE_KEYED_BACKWARD_OUT_STATE 0xcee4b7e3u

/* AdaptiveAvgPool1d(4) backward onto length 7: windows of 2 and 3 overlap, 28 dx elements, each
 * rounded SR into 8 bits by its own draw. */
void testAdaptiveAvgPool1dSrBackwardDrawsFromItsOpKey(void) {
    tensor_t *dy = makeFloatTensor((size_t[]){1, 4, 4}, 3, kAdaptiveKeyedDy);
    uint8_t sr[KEYED_DRAW_MAX_BYTES];
    uint8_t ha[KEYED_DRAW_MAX_BYTES];

    keyedCellInstall(SYM_INT32, SYM_INT32);
    size_t n = adaptiveKeyedBackwardRun(dy, ADAPTIVE_KEYED_BACKWARD_SEED, true, sr);
    keyedCellRestore();

    assertKeyedCellSawOneStream(keyedOpOutState(ADAPTIVE_KEYED_BACKWARD_SEED, RNG_TAG_BACKWARD, 1u),
                                ADAPTIVE_KEYED_BACKWARD_OUT_STATE);
    assertKeyedRunIsPure(adaptiveKeyedBackwardRun, dy, ADAPTIVE_KEYED_BACKWARD_SEED);
    adaptiveKeyedBackwardRun(dy, ADAPTIVE_KEYED_BACKWARD_SEED, false, ha);
    TEST_ASSERT_FALSE_MESSAGE(memcmp(sr, ha, n) == 0, "SR rounds otherwise than HALF_AWAY");
    freeTensor(dy);
}

#define ADAPTIVE_KEYED_BFP_SEED 0xa005u

/* Recorded once from this code: the characterization of the keyed SR prologue and epilogue. */
static const int32_t kAdaptiveKeyedYCodes[16] = {8,   -16, 11, -40, 20, 34, 24, 24,
                                                 -32, 13,  -3, 16,  36, 3,  16, 24};
static const uint8_t kAdaptiveKeyedYExponents[4] = {121, 122, 122, 122};
static const int32_t kAdaptiveKeyedDxCodes[28] = {44,  -17, -62, -50, 10,  78,  68,  -24, 11, 35,
                                                  8,   -26, 62,  88,  -76, -73, 3,   42,  40, 28,
                                                  -12, 72,  34,  -38, -18, 19,  -66, -84};
static const uint8_t kAdaptiveKeyedDxExponents[4] = {121, 121, 121, 121};

typedef struct {
    int32_t yCodes[16];
    uint8_t yExponents[4];
    int32_t dxCodes[28];
    uint8_t dxExponents[4];
} adaptiveKeyedBfp_t;

/* ARITH_BFP forward and backward over FLOAT32 x and dy. Each stages per tensor at its anchor's
 * width (outputQ m 5, propLossQ m 6), not at its wire's (y m 7, dx m 8), and rounds its float
 * raw onto the wire's groups in the OUT_WRITE epilogue. Windows of 3 make that raw inexact on the
 * wire grid, so both streams of each op draw. */
static void adaptiveKeyedBfpRun(roundingMode_t mode, adaptiveKeyedBfp_t *got) {
    quantization_t *outputQ = quantizationInitBfp(5, 8, HALF_AWAY);
    quantization_t *propLossQ = quantizationInitBfp(6, 8, HALF_AWAY);
    adaptiveAvgPool1dConfig_t cfg;
    initAdaptiveAvgPool1dConfig(&cfg, 4, outputQ, propLossQ);
    cfg.forwardMath = (arithmetic_t){ARITH_BFP, mode};
    cfg.propLossMath = (arithmetic_t){ARITH_BFP, mode};
    layerConfig_t lc = {.adaptiveAvgPool1d = &cfg};
    layer_t layer = {.type = ADAPTIVE_AVGPOOL1D, .config = &lc};
    tensor_t *x = makeFloatTensor((size_t[]){1, 4, 7}, 3, kAdaptiveKeyedX);
    tensor_t *dy = makeFloatTensor((size_t[]){1, 4, 4}, 3, kAdaptiveKeyedDy);
    tensor_t *y =
        adaptiveKeyedWire((size_t[]){1, 4, 4}, quantizationInitBfpGrouped(7, 8, HALF_AWAY, 4, 4));
    tensor_t *dx =
        adaptiveKeyedWire((size_t[]){1, 4, 7}, quantizationInitBfpGrouped(8, 8, HALF_AWAY, 4, 7));
    const layerExec_t exec = {.key = rngKeyFromSeed(ADAPTIVE_KEYED_BFP_SEED)};

    adaptiveAvgPool1dForward(&layer, x, y, &exec);
    adaptiveAvgPool1dBackward(&layer, NULL, dy, dx, &exec);

    unpackSignExtend(y->data, 7, 0, got->yCodes, 16);
    memcpy(got->yExponents, ((bfpQConfig_t *)y->quantization->qConfig)->exponents, 4);
    unpackSignExtend(dx->data, 8, 0, got->dxCodes, 28);
    memcpy(got->dxExponents, ((bfpQConfig_t *)dx->quantization->qConfig)->exponents, 4);
    freeTensor(dx);
    freeTensor(y);
    freeTensor(dy);
    freeTensor(x);
    freeQuantization(propLossQ);
    freeQuantization(outputQ);
}

void testAdaptiveAvgPool1dBfpSrStagesFloatWiresAtTheWireAnchor(void) {
    adaptiveKeyedBfp_t sr;
    adaptiveKeyedBfp_t ha;
    adaptiveKeyedBfpRun(SR_HALF_AWAY, &sr);
    adaptiveKeyedBfpRun(HALF_AWAY, &ha);
    TEST_ASSERT_EQUAL_INT32_ARRAY(kAdaptiveKeyedYCodes, sr.yCodes, 16);
    TEST_ASSERT_EQUAL_UINT8_ARRAY(kAdaptiveKeyedYExponents, sr.yExponents, 4);
    TEST_ASSERT_EQUAL_INT32_ARRAY(kAdaptiveKeyedDxCodes, sr.dxCodes, 28);
    TEST_ASSERT_EQUAL_UINT8_ARRAY(kAdaptiveKeyedDxExponents, sr.dxExponents, 4);
    TEST_ASSERT_FALSE_MESSAGE(memcmp(sr.yCodes, ha.yCodes, sizeof sr.yCodes) == 0,
                              "SR rounds the forward otherwise than HALF_AWAY");
    TEST_ASSERT_FALSE_MESSAGE(memcmp(sr.dxCodes, ha.dxCodes, sizeof sr.dxCodes) == 0,
                              "SR rounds the backward otherwise than HALF_AWAY");
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(testForwardBasic);
    RUN_TEST(testForwardMultiChannelOverlap);
    RUN_TEST(testForwardMultiBatch);
    RUN_TEST(testForwardGlobal);
    RUN_TEST(testForwardIdentity);
    RUN_TEST(testForwardUpsample);
    RUN_TEST(testCalcOutputShapeFixedRegardlessOfInput);
    RUN_TEST(testBackwardBasic);
    RUN_TEST(testBackwardMultiChannelOverlap);
    RUN_TEST(testBackwardMultiBatch);
    RUN_TEST(testBackwardGlobal);
    RUN_TEST(testBackwardUpsample);
    RUN_TEST(testAdaptiveAvgPool1dBackwardFloatOverwritesStalePropLoss);
    RUN_TEST(testAdaptiveAvgPool1dForwardWithSymInt32Input);
    RUN_TEST(testForwardBackwardSymUneven);
    RUN_TEST(testForwardBackwardSymGlobal);
    RUN_TEST(testForwardSymRejectsTermsOverBound);
    RUN_TEST(testBackwardSymRejectsWideLossGrad);
    RUN_TEST(testAdaptiveAvgPool1dForwardBfpBorrowedGroupedInput);
    RUN_TEST(testAdaptiveAvgPool1dBackwardBfpScattersIntoFloat32Raw);
    RUN_TEST(testAdaptiveAvgPool1dBackwardFloatRejectsBfpWires);
    RUN_TEST(testAdaptiveAvgPool1dForwardRejectsMismatchedShapes);
    RUN_TEST(testAdaptiveAvgPool1dForwardRejectsEmptyInput);
    RUN_TEST(testAdaptiveAvgPool1dBackwardRejectsMismatchedShapes);
    RUN_TEST(testAdaptiveAvgPool1dSrForwardIsAPureFunctionOfItsForwardOpKey);
    RUN_TEST(testAdaptiveAvgPool1dInitConfigClearsOwnsQuantizations);
    RUN_TEST(testAdaptiveAvgPool1dFloatBackwardConvertsPackedWires);
    RUN_TEST(testAdaptiveAvgPool1dSrBackwardDrawsFromItsOpKey);
    RUN_TEST(testAdaptiveAvgPool1dBfpSrStagesFloatWiresAtTheWireAnchor);
    return UNITY_END();
}
