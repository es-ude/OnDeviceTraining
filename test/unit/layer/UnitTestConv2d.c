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
#include "LayerExec.h"
#include "LayerQuant.h"
#include "LayerWeightsApi.h"
#include "QuantizationApi.h"
#include "RNG.h"
#include "StorageApi.h"
#include "Tensor.h"
#include "TensorApi.h"
#include "TestScale.h"
#include "expected_conv2d_kernel.h"
#include "expected_conv2d_sym.h"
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

/* ---- SYM_INT32 ------------------------------------------------------------ */

/* A tensor of quantization q (taken over) filled from floats through q. */
static tensor_t *makeQTensor(size_t const *dims, size_t rank, quantization_t *q,
                             float const *data) {
    size_t *ownedDims = reserveMemory(rank * sizeof(size_t));
    memcpy(ownedDims, dims, rank * sizeof(size_t));
    size_t *order = reserveMemory(rank * sizeof(size_t));
    setOrderOfDimsForNewTensor(rank, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, ownedDims, rank, order);
    tensor_t *t = initTensor(shape, q, NULL);
    if (data != NULL) {
        tensorFillFromFloatBuffer(t, data, calcNumberOfElementsByTensor(t));
    }
    return t;
}

/* Same codes (or floats) and, for a SYM_INT32 tensor, the same scale and width. */
static void assertSameTensor(const char *what, tensor_t *a, tensor_t *b) {
    size_t n = calcNumberOfElementsByTensor(a);
    TEST_ASSERT_EQUAL_MEMORY_MESSAGE(a->data, b->data, n * sizeof(int32_t), what);
    if (a->quantization->type != SYM_INT32) {
        return;
    }
    const symInt32QConfig_t *qa = a->quantization->qConfig;
    const symInt32QConfig_t *qb = b->quantization->qConfig;
    TEST_ASSERT_EQUAL_MEMORY_MESSAGE(&qa->scale, &qb->scale, sizeof qa->scale, what);
    TEST_ASSERT_EQUAL_UINT8_MESSAGE(qa->qMaxBits, qb->qMaxBits, what);
}

/* GROUPED: groupSize 3, which splits each (Cin/g)*K = 6 row (the segment
 * walk); CHANNEL: groupSize 6, one group per output channel (the aligned fold
 * loops in forward and dx). */
typedef enum { H1_WEIGHT_PER_TENSOR, H1_WEIGHT_GROUPED, H1_WEIGHT_CHANNEL } h1Weight_t;

static quantization_t *h1WeightQ(h1Weight_t kind, size_t elems) {
    switch (kind) {
    case H1_WEIGHT_GROUPED:
        return quantizationInitSymGrouped(8, HALF_AWAY, elems / 3, 3);
    case H1_WEIGHT_CHANNEL:
        return quantizationInitSymGrouped(8, HALF_AWAY, elems / 6, 6);
    default:
        return quantizationInitSymInt32WithBits(HALF_AWAY, 8);
    }
}

static quantization_t *h1InputQ(bool asymInput) {
    return asymInput ? quantizationInitAsym(8, HALF_AWAY) : quantizationInitSymInt32(HALF_AWAY);
}

/* A raw-exact wire: FLOAT32 dequantizes the raw accumulator exactly, so the
 * compare sees every raw code; a SYM_INT32 wire adds the epilogue's keyed
 * requant (which can hide a +-1 raw difference). */
static quantization_t *h1WireQ(bool floatWires, roundingMode_t mode) {
    return floatWires ? quantizationInitFloat() : quantizationInitSymInt32(mode);
}

static tensor_t *h1Grad(tensor_t *param, bool floatWires, roundingMode_t mode) {
    return floatWires ? gradInitFloat(param, NULL) : gradInitSymInt32(param, mode, NULL);
}

/* testConv2dMatchesConv1dWhenHeightIsOneFloat32's geometry under SYM_INT32
 * arithmetic for all four ops, one op key for both layers. FLOAT32 wires and
 * grads take the dynamic-rescale bias accumulate (the fixed-scale one needs a
 * SYM grad). */
static void runH1SymCase(h1Weight_t weightKind, bool asymInput, bool floatWires,
                         roundingMode_t mode) {
    enum { B = 2, CIN = 4, COUT = 6, G = 2, L = 9, K = 3, LOUT = 5 };
    enum { W_ELEMS = COUT * (CIN / G) * K };
    float xData[B * CIN * L], wData[W_ELEMS], bData[COUT], dyData[B * COUT * LOUT];
    fillPattern(xData, sizeof xData / sizeof xData[0], 11u);
    fillPattern(wData, sizeof wData / sizeof wData[0], 12u);
    fillPattern(bData, sizeof bData / sizeof bData[0], 13u);
    fillPattern(dyData, sizeof dyData / sizeof dyData[0], 14u);

    quantization_t *q = quantizationInitSymInt32(mode);
    kernel_t k1;
    initKernel(&k1, K, SAME, 1, 2);
    tensor_t *wT1 =
        makeQTensor((size_t[]){COUT, CIN / G, K}, 3, h1WeightQ(weightKind, W_ELEMS), wData);
    tensor_t *bT1 = makeQTensor((size_t[]){COUT}, 1, quantizationInitSymInt32(HALF_AWAY), bData);
    parameter_t *w1 = parameterInit(wT1, h1Grad(wT1, floatWires, mode));
    parameter_t *b1 = parameterInit(bT1, h1Grad(bT1, floatWires, mode));
    layer_t *conv1 = buildBorrowedConv1dLayerGrouped(w1, b1, &k1, G, q);
    if (floatWires) {
        conv1->config->conv1d->biasGradAccMode = OUT_ACC_DYNAMIC_RESCALE;
    }

    kernel2d_t k2 = {.h = {.size = 1, .paddingType = VALID, .stride = 1, .dilation = 1},
                     .w = {.size = K, .paddingType = SAME, .stride = 2, .dilation = 1}};
    tensor_t *wT2 =
        makeQTensor((size_t[]){COUT, CIN / G, 1, K}, 4, h1WeightQ(weightKind, W_ELEMS), wData);
    tensor_t *bT2 = makeQTensor((size_t[]){COUT}, 1, quantizationInitSymInt32(HALF_AWAY), bData);
    parameter_t *w2 = parameterInit(wT2, h1Grad(wT2, floatWires, mode));
    parameter_t *b2 = parameterInit(bT2, h1Grad(bT2, floatWires, mode));
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    lq.weightGradAccMode = conv1->config->conv1d->weightGradAccMode;
    lq.biasGradAccMode = conv1->config->conv1d->biasGradAccMode;
    layer_t *conv2 = buildBorrowedConv2dLayer(w2, b2, &k2, G, &lq);

    tensor_t *x1 = makeQTensor((size_t[]){B, CIN, L}, 3, h1InputQ(asymInput), xData);
    tensor_t *y1 = makeQTensor((size_t[]){B, COUT, LOUT}, 3, h1WireQ(floatWires, mode), NULL);
    tensor_t *dy1 =
        makeQTensor((size_t[]){B, COUT, LOUT}, 3, quantizationInitSymInt32(HALF_AWAY), dyData);
    tensor_t *dx1 = makeQTensor((size_t[]){B, CIN, L}, 3, h1WireQ(floatWires, mode), NULL);
    tensor_t *x2 = makeQTensor((size_t[]){B, CIN, 1, L}, 4, h1InputQ(asymInput), xData);
    tensor_t *y2 = makeQTensor((size_t[]){B, COUT, 1, LOUT}, 4, h1WireQ(floatWires, mode), NULL);
    tensor_t *dy2 =
        makeQTensor((size_t[]){B, COUT, 1, LOUT}, 4, quantizationInitSymInt32(HALF_AWAY), dyData);
    tensor_t *dx2 = makeQTensor((size_t[]){B, CIN, 1, L}, 4, h1WireQ(floatWires, mode), NULL);

    const layerExec_t exec = {.key = rngKeyFromSeed(0xC2D1u)};
    conv1dForward(conv1, x1, y1, &exec);
    conv1dBackward(conv1, x1, dy1, dx1, &exec);
    conv2dForward(conv2, x2, y2, &exec);
    conv2dBackward(conv2, x2, dy2, dx2, &exec);

    assertSameTensor("y", y1, y2);
    assertSameTensor("dW", w1->grad, w2->grad);
    assertSameTensor("db", b1->grad, b2->grad);
    assertSameTensor("dx", dx1, dx2);
    freeQuantization(q);
}

/* H = 1, kH = 1 under SYM_INT32: outputs, grads, scales, widths and every SR
 * draw coincide with Conv1d's, for per-tensor and grouped weights (groupSize 3,
 * the segment walk; groupSize 6, the channel-aligned loops) and for an ASYM
 * 8-bit input wire, on raw-exact and on requantizing wires. */
void testConv2dMatchesConv1dWhenHeightIsOneSymInt32(void) {
    const roundingMode_t modes[] = {HALF_AWAY, SR_HALF_AWAY};
    for (size_t m = 0; m < 2; m++) {
        for (int floatWires = 0; floatWires < 2; floatWires++) {
            runH1SymCase(H1_WEIGHT_PER_TENSOR, false, floatWires, modes[m]);
            runH1SymCase(H1_WEIGHT_GROUPED, false, floatWires, modes[m]);
            runH1SymCase(H1_WEIGHT_PER_TENSOR, true, floatWires, modes[m]);
            runH1SymCase(H1_WEIGHT_GROUPED, true, floatWires, modes[m]);
            runH1SymCase(H1_WEIGHT_CHANNEL, false, floatWires, modes[m]);
        }
    }
}

static tensor_t *makeSymCodesTensor(size_t const *dims, size_t rank, const int32_t *codes,
                                    float scale, uint8_t bits) {
    tensor_t *t = makeQTensor(dims, rank, quantizationInitSymInt32WithBits(HALF_AWAY, bits), NULL);
    memcpy(t->data, codes, calcNumberOfElementsByTensor(t) * sizeof(int32_t));
    ((symInt32QConfig_t *)t->quantization->qConfig)->scale = odtTestScale(scale);
    return t;
}

/* The G_PC kernel fixture as a frozen layer: an 8-bit SYM-stored weight with
 * one quantization group per output channel. */
static layer_t *buildGroupedMbv2Layer(void) {
    const conv2dSymGroupedGold_t *g = &conv2dSymGroupedGolds[G_PC_IDX];
    const conv2dGold_t *f = &conv2dGolds[g->gold];
    size_t wElems = elems4(f->w);
    tensor_t *wT = makeQTensor(
        f->w, 4, quantizationInitSymGrouped(8, HALF_AWAY, g->numGroups, g->groupSize), NULL);
    byteConversion((uint8_t *)g->w, 32, wT->data, 8, wElems);
    symQConfig_t *wQC = wT->quantization->qConfig;
    for (size_t i = 0; i < g->numGroups; i++) {
        wQC->scales[i] = odtTestScale(g->scales[i]);
    }
    tensor_t *bT = makeSymCodesTensor(&f->w[0], 1, g->b, CONV2D_SYM_B_SCALE, 16);
    kernel2d_t *k = reserveMemory(sizeof(kernel2d_t));
    kernel_t axis = {.size = f->w[2],
                     .paddingType = EXPLICIT,
                     .stride = f->strideH,
                     .dilation = 1,
                     .padding = f->padH};
    *k = (kernel2d_t){.h = axis, .w = axis};
    quantization_t *q = quantizationInitSymInt32(HALF_AWAY);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    layer_t *layer = buildBorrowedConv2dLayer(parameterInit(wT, NULL), parameterInit(bT, NULL), k,
                                              f->groups, &lq);
    layer->config->conv2d->frozen = true;
    return layer;
}

/* A grouped SYM-stored weight reaches the grouped kernels through the funnel
 * (groupedSymOperandPos) in forward and dx. The FLOAT32 wires dequantize the
 * raw result exactly, so the compare sees the kernel gold's codes and scale. */
void testConv2dGroupedSymStoredWeightRunsForwardAndDx(void) {
    const conv2dSymGroupedGold_t *g = &conv2dSymGroupedGolds[G_PC_IDX];
    const conv2dGold_t *f = &conv2dGolds[g->gold];
    layer_t *layer = buildGroupedMbv2Layer();
    tensor_t *x = makeSymCodesTensor(f->x, 4, g->x, CONV2D_SYM_X_SCALE, g->xBits);
    tensor_t *y = makeFloatTensor(f->y, 4, NULL);
    tensor_t *gy = makeSymCodesTensor(f->y, 4, g->gy, CONV2D_SYM_GY_SCALE, g->gyBits);
    tensor_t *dx = makeFloatTensor(f->x, 4, NULL);

    conv2dForward(layer, x, y, NULL);
    conv2dBackward(layer, x, gy, dx, NULL);

    /* the SYM_INT32 -> FLOAT32 cell is one (float)code * scale per element:
     * the same float product here, so the bits must match */
    for (size_t i = 0; i < elems4(f->y); i++) {
        float expected = (float)g->y[i] * g->yScale;
        TEST_ASSERT_EQUAL_MEMORY(&expected, &((float *)y->data)[i], sizeof(float));
    }
    for (size_t i = 0; i < elems4(f->x); i++) {
        float expected = (float)g->dx[i] * g->dxScale;
        TEST_ASSERT_EQUAL_MEMORY(&expected, &((float *)dx->data)[i], sizeof(float));
    }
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
    RUN_TEST(testConv2dMatchesConv1dWhenHeightIsOneSymInt32);
    RUN_TEST(testConv2dGroupedSymStoredWeightRunsForwardAndDx);
    return UNITY_END();
}
