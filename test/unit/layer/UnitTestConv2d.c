#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "BorrowedLayer.h"
#include "Conv1d.h"
#include "Conv2d.h"
#include "Conv2dApi.h"
#include "DeathTest.h"
#include "Kernel.h"
#include "Layer.h"
#include "LayerCommon.h"
#include "LayerQuant.h"
#include "LayerWeightsApi.h"
#include "QuantizationApi.h"
#include "RNG.h"
#include "StorageApi.h"
#include "Tensor.h"
#include "TensorApi.h"
#include "expected_conv2d_kernel.h"
#include "unity.h"

void setUp(void) {}
void tearDown(void) {}

static tensor_t *makeFloatTensor(size_t const *dims, size_t rank, float const *data) {
    size_t *ownedDims = reserveMemory(rank * sizeof(size_t));
    memcpy(ownedDims, dims, rank * sizeof(size_t));
    size_t *order = reserveMemory(rank * sizeof(size_t));
    setOrderOfDimsForNewTensor(rank, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, ownedDims, rank, order);
    tensor_t *t = initTensor(shape, quantizationInitFloat(), NULL);
    if (data != NULL) {
        tensorFillFromFloatBuffer(t, data, calcNumberOfElementsByTensor(t));
    }
    return t;
}

static parameter_t *makeFloatParam(size_t const *dims, size_t rank, float const *data) {
    tensor_t *p = makeFloatTensor(dims, rank, data);
    return parameterInit(p, gradInitFloat(p, NULL));
}

/* Deterministic values in (-1, 1) with no structure a swapped axis could hide behind. */
static void fillPattern(float *buf, size_t n, uint32_t seed) {
    uint32_t s = seed;
    for (size_t i = 0; i < n; i++) {
        s = s * 1664525u + 1013904223u;
        buf[i] = (float)(s >> 8) / 8388608.0f - 1.0f;
    }
}

static size_t elems4(size_t const dims[4]) {
    return dims[0] * dims[1] * dims[2] * dims[3];
}

/* The Task-level tolerance of the kernel golds (UnitTestConv2dKernel.c). */
static void assertClose(const char *what, const float *ref, const float *got, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (!(fabsf(ref[i] - got[i]) <= 1e-5f + 1e-4f * fabsf(ref[i]))) {
            char msg[128];
            snprintf(msg, sizeof msg, "%s[%zu]: ref %.9g got %.9g", what, i, (double)ref[i],
                     (double)got[i]);
            TEST_FAIL_MESSAGE(msg);
        }
    }
}

/* F_MBV2_S2 through the public factory: 3 -> 5 channels, k3, stride 2, EXPLICIT pad 1. */
static layer_t *buildMbv2Layer(layerQuant_t *lq, trainable_t trainable) {
    const conv2dGold_t *f = &conv2dGolds[F_MBV2_S2_IDX];
    const rngKey_t key = rngFold(rngKeyFromSeed(7u), RNG_TAG_INIT, 0u);
    layer_t *layer = conv2dLayerInit(&(conv2dInit_t){.inChannels = f->w[1],
                                                     .outChannels = f->w[0],
                                                     .kernelSize = f->w[2],
                                                     .stride = f->strideH,
                                                     .padding = EXPLICIT,
                                                     .paddingAmount = f->padH,
                                                     .trainable = trainable,
                                                     .weightInit.key = &key},
                                     lq);
    layerLoadWeights(layer, (float *)f->wData, (float *)f->bData);
    return layer;
}

void testConv2dLayerForwardBackwardFloat32MatchesKernelGolds(void) {
    const conv2dGold_t *f = &conv2dGolds[F_MBV2_S2_IDX];
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    layer_t *layer = buildMbv2Layer(&lq, TRAINABLE_DEFAULT);
    conv2dConfig_t *cfg = layer->config->conv2d;

    tensor_t *x = makeFloatTensor(f->x, 4, f->xData);
    tensor_t *y = makeFloatTensor(f->y, 4, NULL);
    tensor_t *dy = makeFloatTensor(f->y, 4, f->dyData);
    tensor_t *dx = makeFloatTensor(f->x, 4, NULL);

    conv2dForward(layer, x, y, NULL);
    conv2dBackward(layer, x, dy, dx, NULL);

    assertClose("y", f->yRef, (const float *)y->data, elems4(f->y));
    assertClose("dW", f->dwRef, (const float *)cfg->weights->grad->data, elems4(f->w));
    assertClose("db", f->dbRef, (const float *)cfg->bias->grad->data, f->w[0]);
    assertClose("dx", f->dxRef, (const float *)dx->data, elems4(f->x));

    freeConv2dLayer(layer);
    freeQuantization(q);
}

/* H = 1, kH = 1 must visit Conv1d's products in Conv1d's order, so every output
 * is bit-identical. Grouped, biased, SAME and strided, so no geometry branch
 * is left at a trivial value. */
void testConv2dMatchesConv1dWhenHeightIsOneFloat32(void) {
    enum { B = 2, CIN = 4, COUT = 6, G = 2, L = 9, K = 3, LOUT = 5 };
    float xData[B * CIN * L], wData[COUT * (CIN / G) * K], bData[COUT], dyData[B * COUT * LOUT];
    fillPattern(xData, sizeof xData / sizeof xData[0], 1u);
    fillPattern(wData, sizeof wData / sizeof wData[0], 2u);
    fillPattern(bData, sizeof bData / sizeof bData[0], 3u);
    fillPattern(dyData, sizeof dyData / sizeof dyData[0], 4u);

    quantization_t *q = quantizationInitFloat();
    kernel_t k1;
    initKernel(&k1, K, SAME, 1, 2);
    parameter_t *w1 = makeFloatParam((size_t[]){COUT, CIN / G, K}, 3, wData);
    parameter_t *b1 = makeFloatParam((size_t[]){COUT}, 1, bData);
    layer_t *conv1 = buildBorrowedConv1dLayerGrouped(w1, b1, &k1, G, q);

    kernel2d_t k2 = {.h = {.size = 1, .paddingType = VALID, .stride = 1, .dilation = 1},
                     .w = {.size = K, .paddingType = SAME, .stride = 2, .dilation = 1}};
    parameter_t *w2 = makeFloatParam((size_t[]){COUT, CIN / G, 1, K}, 4, wData);
    parameter_t *b2 = makeFloatParam((size_t[]){COUT}, 1, bData);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    lq.weightGradAccMode = conv1->config->conv1d->weightGradAccMode;
    lq.biasGradAccMode = conv1->config->conv1d->biasGradAccMode;
    layer_t *conv2 = buildBorrowedConv2dLayer(w2, b2, &k2, G, &lq);

    tensor_t *x1 = makeFloatTensor((size_t[]){B, CIN, L}, 3, xData);
    tensor_t *y1 = makeFloatTensor((size_t[]){B, COUT, LOUT}, 3, NULL);
    tensor_t *dy1 = makeFloatTensor((size_t[]){B, COUT, LOUT}, 3, dyData);
    tensor_t *dx1 = makeFloatTensor((size_t[]){B, CIN, L}, 3, NULL);
    tensor_t *x2 = makeFloatTensor((size_t[]){B, CIN, 1, L}, 4, xData);
    tensor_t *y2 = makeFloatTensor((size_t[]){B, COUT, 1, LOUT}, 4, NULL);
    tensor_t *dy2 = makeFloatTensor((size_t[]){B, COUT, 1, LOUT}, 4, dyData);
    tensor_t *dx2 = makeFloatTensor((size_t[]){B, CIN, 1, L}, 4, NULL);

    conv1dForward(conv1, x1, y1, NULL);
    conv1dBackward(conv1, x1, dy1, dx1, NULL);
    conv2dForward(conv2, x2, y2, NULL);
    conv2dBackward(conv2, x2, dy2, dx2, NULL);

    TEST_ASSERT_EQUAL_MEMORY_MESSAGE(y1->data, y2->data, sizeof(float) * B * COUT * LOUT, "y");
    TEST_ASSERT_EQUAL_MEMORY_MESSAGE(w1->grad->data, w2->grad->data, sizeof wData, "dW");
    TEST_ASSERT_EQUAL_MEMORY_MESSAGE(b1->grad->data, b2->grad->data, sizeof bData, "db");
    TEST_ASSERT_EQUAL_MEMORY_MESSAGE(dx1->data, dx2->data, sizeof xData, "dx");
    freeQuantization(q);
}

/* A factory-frozen layer has no grad buffers and must not touch them, yet its
 * dx is the trainable twin's, byte for byte. */
void testConv2dBackwardFrozenTwinPropLossIdenticalGradsNull(void) {
    const conv2dGold_t *f = &conv2dGolds[F_MBV2_S2_IDX];
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    layer_t *trainable = buildMbv2Layer(&lq, TRAINABLE_DEFAULT);
    layer_t *frozen = buildMbv2Layer(&lq, TRAINABLE_FALSE);

    tensor_t *x = makeFloatTensor(f->x, 4, f->xData);
    tensor_t *dy = makeFloatTensor(f->y, 4, f->dyData);
    tensor_t *dxTrainable = makeFloatTensor(f->x, 4, NULL);
    tensor_t *dxFrozen = makeFloatTensor(f->x, 4, NULL);

    conv2dBackward(trainable, x, dy, dxTrainable, NULL);
    conv2dBackward(frozen, x, dy, dxFrozen, NULL);

    TEST_ASSERT_TRUE(layerIsFrozen(frozen));
    TEST_ASSERT_NULL(frozen->config->conv2d->weights->grad);
    TEST_ASSERT_NULL(frozen->config->conv2d->bias->grad);
    TEST_ASSERT_EQUAL_MEMORY(dxTrainable->data, dxFrozen->data, sizeof(float) * elems4(f->x));
    assertClose("dx", f->dxRef, (const float *)dxFrozen->data, elems4(f->x));

    freeConv2dLayer(frozen);
    freeConv2dLayer(trainable);
    freeQuantization(q);
}

/* propLoss == NULL is a grads-only call: the grads equal those of a call with a
 * real dx buffer. */
void testConv2dBackwardNullPropLossComputesGradsOnly(void) {
    const conv2dGold_t *f = &conv2dGolds[F_MBV2_S2_IDX];
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    layer_t *withDx = buildMbv2Layer(&lq, TRAINABLE_DEFAULT);
    layer_t *gradsOnly = buildMbv2Layer(&lq, TRAINABLE_DEFAULT);

    tensor_t *x = makeFloatTensor(f->x, 4, f->xData);
    tensor_t *dy = makeFloatTensor(f->y, 4, f->dyData);
    tensor_t *dx = makeFloatTensor(f->x, 4, NULL);

    conv2dBackward(withDx, x, dy, dx, NULL);
    conv2dBackward(gradsOnly, x, dy, NULL, NULL);

    TEST_ASSERT_EQUAL_MEMORY(withDx->config->conv2d->weights->grad->data,
                             gradsOnly->config->conv2d->weights->grad->data,
                             sizeof(float) * elems4(f->w));
    TEST_ASSERT_EQUAL_MEMORY(withDx->config->conv2d->bias->grad->data,
                             gradsOnly->config->conv2d->bias->grad->data, sizeof(float) * f->w[0]);
    assertClose("dW", f->dwRef, (const float *)gradsOnly->config->conv2d->weights->grad->data,
                elems4(f->w));

    freeConv2dLayer(gradsOnly);
    freeConv2dLayer(withDx);
    freeQuantization(q);
}

static layer_t *g_shapeLayer;
static void calcShapeOfRank3Input(void) {
    size_t dims[3] = {1, 3, 8}, order[3] = {0, 1, 2}, outDims[4], outOrder[4];
    shape_t in = {.numberOfDimensions = 3, .dimensions = dims, .orderOfDimensions = order};
    shape_t out = {.dimensions = outDims, .orderOfDimensions = outOrder};
    conv2dCalcOutputShape(g_shapeLayer, &in, &out);
}

void testConv2dCalcOutputShapeRejectsRank3Input(void) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    g_shapeLayer = buildMbv2Layer(&lq, TRAINABLE_DEFAULT);
    ASSERT_EXITS_WITH_OUTPUT(1, "Conv2d expects 4D input [batch, channel, height, width]",
                             calcShapeOfRank3Input());
    freeConv2dLayer(g_shapeLayer);
    freeQuantization(q);
}

/* The kernels trust the output geometry, so the layer guards it: a wire one
 * column short would be written past its end. */
static void forwardIntoAShortOutput(void) {
    const conv2dGold_t *f = &conv2dGolds[F_MBV2_S2_IDX];
    tensor_t *x = makeFloatTensor(f->x, 4, f->xData);
    tensor_t *y = makeFloatTensor((size_t[]){f->y[0], f->y[1], f->y[2], f->y[3] - 1}, 4, NULL);
    conv2dForward(g_shapeLayer, x, y, NULL);
}

void testConv2dForwardRejectsAnOutputOffTheGeometry(void) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    g_shapeLayer = buildMbv2Layer(&lq, TRAINABLE_DEFAULT);
    ASSERT_EXITS_WITH_OUTPUT(1, "Conv2d forward: output dim 3", forwardIntoAShortOutput());
    freeConv2dLayer(g_shapeLayer);
    freeQuantization(q);
}

static void backwardIntoAShortPropLoss(void) {
    const conv2dGold_t *f = &conv2dGolds[F_MBV2_S2_IDX];
    tensor_t *x = makeFloatTensor(f->x, 4, f->xData);
    tensor_t *dy = makeFloatTensor(f->y, 4, f->dyData);
    tensor_t *dx = makeFloatTensor((size_t[]){f->x[0], f->x[1], f->x[2] - 1, f->x[3]}, 4, NULL);
    conv2dBackward(g_shapeLayer, x, dy, dx, NULL);
}

void testConv2dBackwardRejectsAPropLossOffTheInputShape(void) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    g_shapeLayer = buildMbv2Layer(&lq, TRAINABLE_DEFAULT);
    ASSERT_EXITS_WITH_OUTPUT(1, "Conv2d backward: propLoss dim 2", backwardIntoAShortPropLoss());
    freeConv2dLayer(g_shapeLayer);
    freeQuantization(q);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(testConv2dLayerForwardBackwardFloat32MatchesKernelGolds);
    RUN_TEST(testConv2dMatchesConv1dWhenHeightIsOneFloat32);
    RUN_TEST(testConv2dBackwardFrozenTwinPropLossIdenticalGradsNull);
    RUN_TEST(testConv2dBackwardNullPropLossComputesGradsOnly);
    RUN_TEST(testConv2dCalcOutputShapeRejectsRank3Input);
    RUN_TEST(testConv2dForwardRejectsAnOutputOffTheGeometry);
    RUN_TEST(testConv2dBackwardRejectsAPropLossOffTheInputShape);
    return UNITY_END();
}
