#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "BfpAccumulateRef.h"
#include "BorrowedLayer.h"
#include "Conv1d.h"
#include "Conv2d.h"
#include "Conv2dApi.h"
#include "Conv2dGradKernel.h"
#include "DeathTest.h"
#include "Kernel.h"
#include "Layer.h"
#include "LayerCommon.h"
#include "LayerExec.h"
#include "LayerQuant.h"
#include "LayerWeightsApi.h"
#include "QuantizationApi.h"
#include "RNG.h"
#include "ScaleCanon.h"
#include "Scratch.h"
#include "StorageApi.h"
#include "Tensor.h"
#include "TensorApi.h"
#include "TensorConversion.h"
#include "TestScale.h"
#include "expected_bfp_conv2d.h"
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
 * grads take the dynamic-rescale bias accumulate; SYM grads pin the
 * fixed-scale one (it needs a SYM grad). */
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
    conv1->config->conv1d->biasGradAccMode =
        floatWires ? OUT_ACC_DYNAMIC_RESCALE : OUT_ACC_FIXED_SCALE;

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

/* A depthwise 3x3 conv on packed SYM 8 wires with a per-channel 8-bit weight, under SYM_INT32
 * arithmetic, FLOAT32 grads. */
enum { DW_C = 4, DW_H = 6, DW_K = 3, DW_X = DW_C * DW_H * DW_H, DW_W = DW_C * DW_K * DW_K };

typedef struct dwRun {
    layer_t *layer;
    tensor_t *x, *y, *dy, *dx;
} dwRun_t;

static void dwBuild(dwRun_t *r, kernel2d_t *k, layerQuant_t *lq) {
    float xData[DW_X], wData[DW_W], bData[DW_C];
    fillPattern(xData, DW_X, 21u);
    fillPattern(wData, DW_W, 22u);
    fillPattern(bData, DW_C, 23u);
    tensor_t *wT = makeQTensor((size_t[]){DW_C, 1, DW_K, DW_K}, 4,
                               quantizationInitSymGrouped(8, HALF_AWAY, DW_C, DW_K * DW_K), wData);
    tensor_t *bT =
        makeQTensor((size_t[]){DW_C}, 1, quantizationInitSymInt32WithBits(HALF_AWAY, 16), bData);
    r->layer = buildBorrowedConv2dLayer(parameterInit(wT, gradInitFloat(wT, NULL)),
                                        parameterInit(bT, gradInitFloat(bT, NULL)), k, DW_C, lq);
    const size_t dims[4] = {1, DW_C, DW_H, DW_H};
    r->x = makeQTensor(dims, 4, quantizationInitSym(8, HALF_AWAY), xData);
    fillPattern(xData, DW_X, 24u);
    r->dy = makeQTensor(dims, 4, quantizationInitSym(8, HALF_AWAY), xData);
    r->y = makeQTensor(dims, 4, quantizationInitSym(8, HALF_AWAY), NULL);
    r->dx = makeQTensor(dims, 4, quantizationInitSym(8, HALF_AWAY), NULL);
}

/* The borrowed layer's kernel is the caller's stack object, so freeConv2dLayer (which frees it)
 * does not apply: free the parameters, the shells and the wires. */
static void dwFree(dwRun_t *r) {
    conv2dConfig_t *cfg = r->layer->config->conv2d;
    freeParameter(cfg->weights);
    freeParameter(cfg->bias);
    freeReservedMemory(cfg);
    freeReservedMemory(r->layer->config);
    freeReservedMemory(r->layer);
    freeTensor(r->x);
    freeTensor(r->y);
    freeTensor(r->dy);
    freeTensor(r->dx);
}

/* Same packed bytes and per-tensor scale. */
static void assertSameSym8(const char *what, tensor_t *a, tensor_t *b) {
    TEST_ASSERT_EQUAL_MEMORY_MESSAGE(a->data, b->data, DW_X, what);
    const symQConfig_t *qa = a->quantization->qConfig;
    const symQConfig_t *qb = b->quantization->qConfig;
    TEST_ASSERT_EQUAL_MEMORY_MESSAGE(qa->scales, qb->scales, sizeof(odtScale_t), what);
}

/* With a region in a keyless context the conv stages its packed operands and raws there: the
 * outputs, the dx and both grads are the stack run's bytes, and the region is handed back. */
void testConv2dSym8WithScratchExecMatchesStackRun(void) {
    static _Alignas(ODT_SCRATCH_ALIGN) uint8_t region[1u << 20];
    size_t live = memProfileCurrentBytes();
    kernel_t axis = {.size = DW_K, .paddingType = SAME, .stride = 1, .dilation = 1};
    kernel2d_t k = {.h = axis, .w = axis};
    quantization_t *math = quantizationInitSymInt32(HALF_AWAY);
    quantization_t *wire = quantizationInitSym(8, HALF_AWAY);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, math);
    lq.outputQ = wire;
    lq.propLossQ = wire;
    dwRun_t onStack;
    dwRun_t inRegion;
    dwBuild(&onStack, &k, &lq);
    dwBuild(&inRegion, &k, &lq);
    odtScratch_t s;
    odtScratchInit(&s, region, sizeof region);
    const layerExec_t exec = {.keyless = true, .scratch = &s};

    conv2dForward(onStack.layer, onStack.x, onStack.y, NULL);
    conv2dBackward(onStack.layer, onStack.x, onStack.dy, onStack.dx, NULL);
    conv2dForward(inRegion.layer, inRegion.x, inRegion.y, &exec);
    conv2dBackward(inRegion.layer, inRegion.x, inRegion.dy, inRegion.dx, &exec);

    assertSameSym8("y", onStack.y, inRegion.y);
    assertSameSym8("dx", onStack.dx, inRegion.dx);
    const conv2dConfig_t *a = onStack.layer->config->conv2d;
    const conv2dConfig_t *b = inRegion.layer->config->conv2d;
    TEST_ASSERT_EQUAL_MEMORY_MESSAGE(a->weights->grad->data, b->weights->grad->data,
                                     DW_W * sizeof(float), "dW");
    TEST_ASSERT_EQUAL_MEMORY_MESSAGE(a->bias->grad->data, b->bias->grad->data, DW_C * sizeof(float),
                                     "db");
    TEST_ASSERT_EQUAL_size_t(0, s.top);
    TEST_ASSERT_TRUE(s.peak > 0);
    dwFree(&onStack);
    dwFree(&inRegion);
    freeQuantization(wire);
    freeQuantization(math);
    TEST_ASSERT_EQUAL_size_t(live, memProfileCurrentBytes());
}

/* ---- BFP ------------------------------------------------------------------ */

/* e = 8 BFP template of m-bit mantissas: per tensor at groupSize 0, else n / groupSize groups. */
static quantization_t *bfpQm(size_t n, size_t groupSize, roundingMode_t mode, uint8_t m) {
    return groupSize == 0 ? quantizationInitBfp(m, 8, mode)
                          : quantizationInitBfpGrouped(m, 8, mode, n / groupSize, groupSize);
}

static quantization_t *bfpQ(size_t n, size_t groupSize, roundingMode_t mode) {
    return bfpQm(n, groupSize, mode, 8);
}

/* A BFP-stored tensor rounded HALF_AWAY from floats. */
static tensor_t *makeBfpFromFloats(size_t const *dims, size_t rank, size_t groupSize,
                                   float const *data) {
    tensor_t *t = makeFloatTensor(dims, rank, data);
    quantization_t *q = bfpQ(calcNumberOfElementsByTensor(t), groupSize, HALF_AWAY);
    requantizeTensorInPlace(t, q);
    freeQuantization(q);
    return t;
}

/* A BFP-stored tensor from gold codes (packed to the storage width) and stored exponents. */
static tensor_t *makeBfpFromCodes(size_t const *dims, size_t rank, const bfpConv2dOperand_t *o) {
    size_t n = 1;
    for (size_t i = 0; i < rank; i++) {
        n *= dims[i];
    }
    tensor_t *t = makeQTensor(dims, rank, bfpQ(n, o->groupSize, HALF_AWAY), NULL);
    byteConversion((uint8_t *)o->codes, 32, t->data, BFP2D_M, n);
    memcpy(((bfpQConfig_t *)t->quantization->qConfig)->exponents, o->exps, o->numGroups);
    return t;
}

/* An m-bit BFP grad on the zero state (codes 0, every stored exponent at the bias). */
static tensor_t *makeBfpGradM(tensor_t *param, size_t groupSize, roundingMode_t mode, uint8_t m) {
    tensor_t *g = initTensor(getShapeLike(param->shape),
                             bfpQm(calcNumberOfElementsByTensor(param), groupSize, mode, m), NULL);
    bfpQConfig_t *qc = g->quantization->qConfig;
    memset(g->data, 0, calcNumberOfBytesForData(g->quantization, calcNumberOfElementsByTensor(g)));
    memset(qc->exponents, 127, qc->numGroups);
    return g;
}

static tensor_t *makeBfpGrad(tensor_t *param, size_t groupSize, roundingMode_t mode) {
    return makeBfpGradM(param, groupSize, mode, 8);
}

/* Same FLOAT32 values, or for BFP the same packed codes and stored exponents. */
static void assertSameFloatOrBfp(const char *what, tensor_t *a, tensor_t *b) {
    size_t n = calcNumberOfElementsByTensor(a);
    TEST_ASSERT_EQUAL_INT_MESSAGE(a->quantization->type, b->quantization->type, what);
    TEST_ASSERT_EQUAL_MEMORY_MESSAGE(a->data, b->data, calcNumberOfBytesForData(a->quantization, n),
                                     what);
    if (a->quantization->type == BFP) {
        const bfpQConfig_t *qa = a->quantization->qConfig;
        const bfpQConfig_t *qb = b->quantization->qConfig;
        TEST_ASSERT_EQUAL_size_t_MESSAGE(qa->numGroups, qb->numGroups, what);
        TEST_ASSERT_EQUAL_UINT8_ARRAY_MESSAGE(qa->exponents, qb->exponents, qa->numGroups, what);
    }
}

static layer_t *g_bfpFloatWeightLayer;
static tensor_t *g_bfpX;
static tensor_t *g_bfpY;
static void forwardBfpWithFloat32Weights(void) {
    conv2dForward(g_bfpFloatWeightLayer, g_bfpX, g_bfpY, NULL);
}

/* The BFP-stored weight is the width anchor of every ARITH_BFP op; a FLOAT32
 * weight is refused before any staging. */
void testConv2dForwardBfpRejectsFloat32Weights(void) {
    const size_t xDims[4] = {BFP2D_B, BFP2D_CIN, BFP2D_H, BFP2D_W};
    const size_t wDims[4] = {BFP2D_COUT, BFP2D_CIN, BFP2D_KH, BFP2D_KW};
    const size_t yDims[4] = {BFP2D_B, BFP2D_COUT, BFP2D_OH, BFP2D_OW};
    float wData[BFP2D_W_N];
    fillPattern(wData, BFP2D_W_N, 21u);
    kernel2d_t *k = reserveMemory(sizeof(kernel2d_t));
    *k = (kernel2d_t){
        .h = {.size = BFP2D_KH, .paddingType = EXPLICIT, .stride = 1, .dilation = 1, .padding = 1},
        .w = {.size = BFP2D_KW, .paddingType = EXPLICIT, .stride = 2, .dilation = 1, .padding = 1}};
    quantization_t *q = quantizationInitBfp(8, 8, HALF_AWAY);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    g_bfpFloatWeightLayer = buildBorrowedConv2dLayer(
        parameterInit(makeFloatTensor(wDims, 4, wData), NULL), NULL, k, 1, &lq);
    g_bfpX = makeBfpFromCodes(xDims, 4, &bfpConv2dGolds[BFP2D_PT_IDX].x);
    g_bfpY = makeFloatTensor(yDims, 4, NULL);

    ASSERT_EXITS_WITH_OUTPUT(1, "Conv2d: ARITH_BFP forward requires BFP-stored weights",
                             forwardBfpWithFloat32Weights());
    freeQuantization(q);
}

/* The kernel's view of a BFP-stored operand: unpacked int32 codes under its
 * own config (what the funnel hands an ARITH_BFP kernel). */
static tensor_t *bfpScratchOf(tensor_t *stored) {
    size_t n = calcNumberOfElementsByTensor(stored);
    bfpQConfig_t *qc = stored->quantization->qConfig;
    int32_t *codes = reserveMemory(n * sizeof(int32_t));
    unpackSignExtend(stored->data, qc->mantissaBits, 0, codes, n);
    tensor_t *t = reserveMemory(sizeof(tensor_t));
    setTensorValues(t, (uint8_t *)codes, stored->shape, stored->quantization, NULL);
    return t;
}

/* The shape and quantization stay with the stored tensor: never freeTensor a scratch view. */
static void freeBfpScratch(tensor_t *scratch) {
    freeReservedMemory(scratch->data);
    freeReservedMemory(scratch);
}

/* Random positive 8-bit codes in [64, 127] and stored exponents spread over 4
 * binades: every product has one sign and sits near the top, so the sums
 * reach the guard's 2^30 with live low bits. */
static tensor_t *makeRandomBfp(size_t const *dims, size_t groupSize, uint32_t *s) {
    size_t n = dims[0] * dims[1] * dims[2] * dims[3];
    tensor_t *t = makeQTensor(dims, 4, bfpQ(n, groupSize, HALF_AWAY), NULL);
    int32_t *codes = reserveMemory(n * sizeof(int32_t));
    for (size_t i = 0; i < n; i++) {
        *s = *s * 1664525u + 1013904223u;
        codes[i] = 64 + (int32_t)((*s >> 8) % 64u);
    }
    byteConversion((uint8_t *)codes, 32, t->data, 8, n);
    freeReservedMemory(codes);
    bfpQConfig_t *qc = t->quantization->qConfig;
    for (size_t g = 0; g < qc->numGroups; g++) {
        *s = *s * 1664525u + 1013904223u;
        qc->exponents[g] = (uint8_t)(127 - 2 + (int)((*s >> 8) % 5u));
    }
    return t;
}

/* The integer path, not the float bridge: on 16-bit grads the bridge's float
 * cast of a sum above 2^24 pre-rounds it before the grad's own rounding. Such
 * a double rounding moves a code about once per 500 lossy sums; the seed is
 * one where it does within these two calls of 576 sums near 2^27, so the
 * bridge fails here. Reference: the kernel's raw (pinned against the gold by
 * testConv2dWeightGradBfpRawMatchesGold) through the integer reference
 * accumulate. */
static void runWgIntegerAccumulate(void) {
    enum { C = 8, S = 16, N = C * C * 9, GS = 9, GM = 16 };
    const size_t xDims[4] = {1, C, S, S}, wDims[4] = {C, C, 3, 3};
    kernel_t axis = {.size = 3, .paddingType = SAME, .stride = 1, .dilation = 1};
    kernel2d_t *k = reserveMemory(sizeof(kernel2d_t));
    *k = (kernel2d_t){.h = axis, .w = axis};
    uint32_t s = 1u;
    tensor_t *wT = makeRandomBfp(wDims, 0, &s);
    parameter_t *w = parameterInit(wT, makeBfpGradM(wT, GS, HALF_AWAY, GM));
    quantization_t *q = quantizationInitBfp(8, 8, HALF_AWAY);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    lq.weightGradAccMode = OUT_ACC_DYNAMIC_RESCALE;
    layer_t *layer = buildBorrowedConv2dLayer(w, NULL, k, 1, &lq);

    static int32_t ref[N], got[N], rawMant[N];
    int16_t rawE[N / GS];
    uint8_t refE[N / GS];
    memset(ref, 0, sizeof ref);
    memset(refE, 127, sizeof refE);
    for (int call = 0; call < 2; call++) {
        tensor_t *x = makeRandomBfp(xDims, 16, &s);
        tensor_t *gy = makeRandomBfp(xDims, 16, &s);
        conv2dBackward(layer, x, gy, NULL, NULL);

        bfpRawQConfig_t rawQC = {.exponents = rawE, .numGroups = N / GS, .groupSize = GS};
        quantization_t rawQ;
        initBfpRawQuantization(&rawQC, &rawQ);
        tensor_t raw;
        setTensorValues(&raw, (uint8_t *)rawMant, wT->shape, &rawQ, NULL);
        tensor_t *xCodes = bfpScratchOf(x);
        tensor_t *gyCodes = bfpScratchOf(gy);
        conv2dWeightGradKernelBfpRaw(xCodes, gyCodes, k, 1, &raw);
        bfpAccRefAccumulate(ref, refE, rawMant, rawE, N, GS, GM, 8, HALF_AWAY, NULL);
        freeBfpScratch(gyCodes);
        freeBfpScratch(xCodes);
        freeTensor(gy);
        freeTensor(x);
    }
    unpackSignExtend(w->grad->data, GM, 0, got, N);
    TEST_ASSERT_EQUAL_INT32_ARRAY(ref, got, N);
    TEST_ASSERT_EQUAL_UINT8_ARRAY(refE, ((bfpQConfig_t *)w->grad->quantization->qConfig)->exponents,
                                  N / GS);
    freeConv2dLayer(layer);
    freeQuantization(q);
}

/* Two backward calls (the blocked operands, then the per-tensor ones) into BFP
 * grads under DYNAMIC_RESCALE: each call's grads leave the kernel as the
 * integer BFP_RAW of the gold (weight grad on groups of 9, bias per tensor)
 * and the integer engine adds them to the stored grads. After every call the
 * grads equal the reference chain over the gold raws. The seed-picked second
 * part (runWgIntegerAccumulate) catches a fall-back to the float bridge. */
void testConv2dWeightGradBfpIntoBfpGradAccumulatesTwoCallsInIntegers(void) {
    enum { GM = 16 };
    const size_t xDims[4] = {BFP2D_B, BFP2D_CIN, BFP2D_H, BFP2D_W};
    const size_t wDims[4] = {BFP2D_COUT, BFP2D_CIN, BFP2D_KH, BFP2D_KW};
    const size_t yDims[4] = {BFP2D_B, BFP2D_COUT, BFP2D_OH, BFP2D_OW};
    const size_t bDims[1] = {BFP2D_COUT};
    const bfpConv2dGold_t *w0 = &bfpConv2dGolds[BFP2D_BL_IDX];
    tensor_t *wT = makeBfpFromCodes(wDims, 4, &w0->w);
    tensor_t *bT = makeBfpFromCodes(bDims, 1, &w0->b);
    parameter_t *w = parameterInit(wT, makeBfpGradM(wT, BFP2D_DW_RAW_GS, HALF_AWAY, GM));
    parameter_t *b = parameterInit(bT, makeBfpGradM(bT, 0, HALF_AWAY, GM));
    kernel2d_t *k = reserveMemory(sizeof(kernel2d_t));
    *k = (kernel2d_t){.h = {.size = BFP2D_KH,
                            .paddingType = EXPLICIT,
                            .stride = BFP2D_STRIDE_H,
                            .dilation = 1,
                            .padding = BFP2D_PAD_H},
                      .w = {.size = BFP2D_KW,
                            .paddingType = EXPLICIT,
                            .stride = BFP2D_STRIDE_W,
                            .dilation = 1,
                            .padding = BFP2D_PAD_W}};
    quantization_t *q = quantizationInitBfp(8, 8, HALF_AWAY);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    lq.weightGradAccMode = OUT_ACC_DYNAMIC_RESCALE;
    lq.biasGradAccMode = OUT_ACC_DYNAMIC_RESCALE;
    layer_t *layer = buildBorrowedConv2dLayer(w, b, k, 1, &lq);

    int32_t wRef[BFP2D_W_N] = {0}, bRef[BFP2D_COUT] = {0};
    uint8_t wRefE[BFP2D_DW_RAW_GROUPS], bRefE[1] = {127};
    memset(wRefE, 127, sizeof wRefE);
    int32_t got[BFP2D_W_N];
    const size_t calls[2] = {BFP2D_BL_IDX, BFP2D_PT_IDX};
    for (size_t c = 0; c < 2; c++) {
        const bfpConv2dGold_t *g = &bfpConv2dGolds[calls[c]];
        tensor_t *x = makeBfpFromCodes(xDims, 4, &g->x);
        tensor_t *gy = makeBfpFromCodes(yDims, 4, &g->gy);
        conv2dBackward(layer, x, gy, NULL, NULL);

        bfpAccRefAccumulate(wRef, wRefE, g->dwMant, g->dwExps, BFP2D_W_N, BFP2D_DW_RAW_GS, GM, 8,
                            HALF_AWAY, NULL);
        bfpAccRefAccumulate(bRef, bRefE, g->dbMant, g->dbExps, BFP2D_COUT, 0, GM, 8, HALF_AWAY,
                            NULL);
        unpackSignExtend(w->grad->data, GM, 0, got, BFP2D_W_N);
        TEST_ASSERT_EQUAL_INT32_ARRAY_MESSAGE(wRef, got, BFP2D_W_N, g->name);
        TEST_ASSERT_EQUAL_UINT8_ARRAY_MESSAGE(
            wRefE, ((bfpQConfig_t *)w->grad->quantization->qConfig)->exponents, BFP2D_DW_RAW_GROUPS,
            g->name);
        unpackSignExtend(b->grad->data, GM, 0, got, BFP2D_COUT);
        TEST_ASSERT_EQUAL_INT32_ARRAY_MESSAGE(bRef, got, BFP2D_COUT, g->name);
        TEST_ASSERT_EQUAL_UINT8_MESSAGE(
            bRefE[0], ((bfpQConfig_t *)b->grad->quantization->qConfig)->exponents[0], g->name);
        freeTensor(gy);
        freeTensor(x);
    }
    freeConv2dLayer(layer);
    freeQuantization(q);
    runWgIntegerAccumulate();
}

/* The length axis of one H = 1 case; the loss rows of batch 1 sit
 * log2(lossGap) binades above batch 0's. */
typedef struct h1BfpGeom {
    size_t length, kernelSize, outLength;
    paddingType_t padding;
    size_t paddingAmount;
    float lossGap;
} h1BfpGeom_t;

/* The SAME k3 stride-2 geometry of testConv2dMatchesConv1dWhenHeightIsOneFloat32. */
static const h1BfpGeom_t kH1Same = {9, 3, 5, SAME, 0, 1024.0f};
/* k2 stride 2 EXPLICIT pad 1 on L = 14: each tap reaches 7 of the 8 outputs, so
 * the weight-grad guard counts 2 * 7 = 14 terms (g = -13 at m = 8) where
 * batch * outLength = 16 would give g = -12; the batch-0 products sit about 14
 * binades down, where that bit decides their rounding (seen on the FLOAT32
 * bridge). */
static const h1BfpGeom_t kH1Clipped = {14, 2, 8, EXPLICIT, 1, 16384.0f};

/* An H = 1 geometry under ARITH_BFP for all four ops, one op key for both
 * layers. BFP wires and grads take the integer raws end to end (re-block and
 * accumulate by `mode`); FLOAT32 wires and grads take the {1,0} raw and the
 * weight/bias float bridges. */
static void runH1BfpCase(const h1BfpGeom_t *geo, size_t groupSize, bool bfpWires,
                         roundingMode_t mode) {
    enum { B = 2, CIN = 4, COUT = 6, G = 2, MAX_L = 16, MAX_K = 3, MAX_LOUT = 9 };
    const size_t L = geo->length, K = geo->kernelSize, LOUT = geo->outLength;
    size_t biasGs = groupSize == 0 ? 0 : 2;
    float xData[B * CIN * MAX_L], wData[COUT * (CIN / G) * MAX_K], bData[COUT];
    float dyData[B * COUT * MAX_LOUT];
    fillPattern(xData, B * CIN * L, 31u);
    fillPattern(wData, COUT * (CIN / G) * K, 32u);
    fillPattern(bData, COUT, 33u);
    fillPattern(dyData, B * COUT * LOUT, 34u);
    for (size_t i = B * COUT * LOUT / 2; i < B * COUT * LOUT; i++) {
        dyData[i] *= geo->lossGap;
    }

    quantization_t *q = quantizationInitBfp(8, 8, mode);
    kernel_t k1;
    if (geo->padding == EXPLICIT) {
        initKernelExplicit(&k1, K, geo->paddingAmount, 1, 2);
    } else {
        initKernel(&k1, K, geo->padding, 1, 2);
    }
    tensor_t *wT1 = makeBfpFromFloats((size_t[]){COUT, CIN / G, K}, 3, groupSize, wData);
    tensor_t *bT1 = makeBfpFromFloats((size_t[]){COUT}, 1, biasGs, bData);
    tensor_t *wT2 = makeBfpFromFloats((size_t[]){COUT, CIN / G, 1, K}, 4, groupSize, wData);
    tensor_t *bT2 = makeBfpFromFloats((size_t[]){COUT}, 1, biasGs, bData);
    parameter_t *w1, *b1, *w2, *b2;
    if (bfpWires) {
        w1 = parameterInit(wT1, makeBfpGrad(wT1, groupSize, mode));
        b1 = parameterInit(bT1, makeBfpGrad(bT1, biasGs, mode));
        w2 = parameterInit(wT2, makeBfpGrad(wT2, groupSize, mode));
        b2 = parameterInit(bT2, makeBfpGrad(bT2, biasGs, mode));
    } else {
        w1 = parameterInit(wT1, gradInitFloat(wT1, NULL));
        b1 = parameterInit(bT1, gradInitFloat(bT1, NULL));
        w2 = parameterInit(wT2, gradInitFloat(wT2, NULL));
        b2 = parameterInit(bT2, gradInitFloat(bT2, NULL));
    }
    layer_t *conv1 = buildBorrowedConv1dLayerGrouped(w1, b1, &k1, G, q);
    if (bfpWires) {
        conv1->config->conv1d->biasGradAccMode = OUT_ACC_DYNAMIC_RESCALE;
    }

    kernel2d_t k2 = {.h = {.size = 1, .paddingType = VALID, .stride = 1, .dilation = 1},
                     .w = {.size = K,
                           .paddingType = geo->padding,
                           .stride = 2,
                           .dilation = 1,
                           .padding = geo->paddingAmount}};
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    lq.weightGradAccMode = conv1->config->conv1d->weightGradAccMode;
    lq.biasGradAccMode = conv1->config->conv1d->biasGradAccMode;
    layer_t *conv2 = buildBorrowedConv2dLayer(w2, b2, &k2, G, &lq);

    tensor_t *x1 = makeBfpFromFloats((size_t[]){B, CIN, L}, 3, groupSize, xData);
    tensor_t *dy1 = makeBfpFromFloats((size_t[]){B, COUT, LOUT}, 3, groupSize, dyData);
    tensor_t *x2 = makeBfpFromFloats((size_t[]){B, CIN, 1, L}, 4, groupSize, xData);
    tensor_t *dy2 = makeBfpFromFloats((size_t[]){B, COUT, 1, LOUT}, 4, groupSize, dyData);
    size_t const yDims1[3] = {B, COUT, LOUT}, yDims2[4] = {B, COUT, 1, LOUT};
    size_t const xDims1[3] = {B, CIN, L}, xDims2[4] = {B, CIN, 1, L};
    tensor_t *y1, *y2, *dx1, *dx2;
    if (bfpWires) {
        y1 = makeQTensor(yDims1, 3, bfpQ(B * COUT * LOUT, groupSize, mode), NULL);
        y2 = makeQTensor(yDims2, 4, bfpQ(B * COUT * LOUT, groupSize, mode), NULL);
        dx1 = makeQTensor(xDims1, 3, bfpQ(B * CIN * L, groupSize, mode), NULL);
        dx2 = makeQTensor(xDims2, 4, bfpQ(B * CIN * L, groupSize, mode), NULL);
    } else {
        y1 = makeFloatTensor(yDims1, 3, NULL);
        y2 = makeFloatTensor(yDims2, 4, NULL);
        dx1 = makeFloatTensor(xDims1, 3, NULL);
        dx2 = makeFloatTensor(xDims2, 4, NULL);
    }

    const layerExec_t exec = {.key = rngKeyFromSeed(0xB2D1u)};
    for (int step = 0; step < 2; step++) { /* the second step accumulates onto the first */
        conv1dForward(conv1, x1, y1, &exec);
        conv1dBackward(conv1, x1, dy1, dx1, &exec);
        conv2dForward(conv2, x2, y2, &exec);
        conv2dBackward(conv2, x2, dy2, dx2, &exec);
    }

    assertSameFloatOrBfp("y", y1, y2);
    assertSameFloatOrBfp("dW", w1->grad, w2->grad);
    assertSameFloatOrBfp("db", b1->grad, b2->grad);
    assertSameFloatOrBfp("dx", dx1, dx2);
    freeQuantization(q);
}

/* H = 1, kH = 1 under ARITH_BFP: outputs, grads, exponents and every SR draw
 * coincide with Conv1d's, per tensor and blocked (groupSize 4: blocks straddle
 * rows, channels and the batch), on FLOAT32 and on BFP wires and grads, on a
 * SAME geometry and on a clipped one whose taps miss an output. */
void testConv2dMatchesConv1dWhenHeightIsOneBfp(void) {
    const roundingMode_t modes[] = {HALF_AWAY, SR_HALF_AWAY};
    const h1BfpGeom_t *geoms[] = {&kH1Same, &kH1Clipped};
    for (size_t gi = 0; gi < 2; gi++) {
        for (size_t m = 0; m < 2; m++) {
            for (int bfpWires = 0; bfpWires < 2; bfpWires++) {
                runH1BfpCase(geoms[gi], 0, bfpWires, modes[m]);
                runH1BfpCase(geoms[gi], 4, bfpWires, modes[m]);
            }
        }
    }
}

/* ---- packed ASYM wires through the funnel ---------------------------------------------------- */

/* The values of an ASYM tensor, as a FLOAT32 tensor of its shape. */
static tensor_t *dequantizedCopy(tensor_t *t) {
    tensor_t *f = makeFloatTensor(t->shape->dimensions, t->shape->numberOfDimensions, NULL);
    convertTensor(t, f, NULL);
    return f;
}

/* Every element of got (ASYM) within half its step of ref. */
static void assertWithinHalfStep(const char *what, tensor_t *ref, tensor_t *got) {
    size_t n = calcNumberOfElementsByTensor(ref);
    tensor_t *g = dequantizedCopy(got);
    const asymQConfig_t *qc = got->quantization->qConfig;
    float half = 0.5f * loadCanonScale(&qc->scales[0]);
    const float *r = (const float *)ref->data;
    const float *v = (const float *)g->data;
    for (size_t i = 0; i < n; i++) {
        if (!(fabsf(r[i] - v[i]) <= half * (1.0f + 1e-5f))) {
            char msg[128];
            snprintf(msg, sizeof msg, "%s[%zu]: ref %.9g got %.9g, half step %.9g", what, i,
                     (double)r[i], (double)v[i], (double)half);
            TEST_FAIL_MESSAGE(msg);
        }
    }
    freeTensor(g);
}

/* FLOAT32 math on ASYM 8 wires: the prologue dequantizes x and dy, and the OUT_WRITE epilogue
 * requantizes y and dx onto fresh ASYM grids. Against the FLOAT32-wire run on the same values,
 * each output is off by its own storage rounding only: at most half an ASYM step. */
void testConv2dReadsAndWritesAsymWires(void) {
    const conv2dGold_t *f = &conv2dGolds[F_MBV2_S2_IDX];
    quantization_t *floatQ = quantizationInitFloat();
    quantization_t *asymQ = quantizationInitAsym(8, HALF_AWAY);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    layer_t *floatLayer = buildMbv2Layer(&lq, TRAINABLE_DEFAULT);
    lq.outputQ = asymQ;
    lq.propLossQ = asymQ;
    layer_t *asymLayer = buildMbv2Layer(&lq, TRAINABLE_DEFAULT);

    tensor_t *x = makeQTensor(f->x, 4, quantizationInitAsym(8, HALF_AWAY), f->xData);
    tensor_t *dy = makeQTensor(f->y, 4, quantizationInitAsym(8, HALF_AWAY), f->dyData);
    tensor_t *y = makeQTensor(f->y, 4, quantizationInitAsym(8, HALF_AWAY), NULL);
    tensor_t *dx = makeQTensor(f->x, 4, quantizationInitAsym(8, HALF_AWAY), NULL);
    tensor_t *xf = dequantizedCopy(x);
    tensor_t *dyf = dequantizedCopy(dy);
    tensor_t *yf = makeFloatTensor(f->y, 4, NULL);
    tensor_t *dxf = makeFloatTensor(f->x, 4, NULL);

    conv2dForward(asymLayer, x, y, NULL);
    conv2dBackward(asymLayer, x, dy, dx, NULL);
    conv2dForward(floatLayer, xf, yf, NULL);
    conv2dBackward(floatLayer, xf, dyf, dxf, NULL);

    assertWithinHalfStep("y", yf, y);
    assertWithinHalfStep("dx", dxf, dx);
    freeTensor(dxf);
    freeTensor(yf);
    freeTensor(dyf);
    freeTensor(xf);
    freeTensor(dx);
    freeTensor(y);
    freeTensor(dy);
    freeTensor(x);
    freeConv2dLayer(asymLayer);
    freeConv2dLayer(floatLayer);
    freeQuantization(asymQ);
    freeQuantization(floatQ);
}

/* Both grad accumulators re-fit their scale per add unless a caller opts the bias into
 * OUT_ACC_FIXED_SCALE: the hand-built config must match layerQuantInitUniform. */
void testConv2dConfigInitDefaultsBothGradAccModesToDynamicRescale(void) {
    kernel2d_t kernel = {.h = {.size = 1, .paddingType = VALID, .stride = 1, .dilation = 1},
                         .w = {.size = 2, .paddingType = VALID, .stride = 1, .dilation = 1}};
    conv2dConfig_t cfg;
    initConv2dConfigWithWeightsAndBias(
        &cfg, &kernel, makeFloatParam((size_t[]){1, 1, 1, 2}, 4, NULL),
        makeFloatParam((size_t[]){1}, 1, NULL), 1, NULL, NULL, NULL, NULL);
    TEST_ASSERT_EQUAL_INT(OUT_ACC_DYNAMIC_RESCALE, cfg.weightGradAccMode);
    TEST_ASSERT_EQUAL_INT(OUT_ACC_DYNAMIC_RESCALE, cfg.biasGradAccMode);
    freeParameter(cfg.bias);
    freeParameter(cfg.weights);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(testConv2dConfigInitDefaultsBothGradAccModesToDynamicRescale);
    RUN_TEST(testConv2dLayerForwardBackwardFloat32MatchesKernelGolds);
    RUN_TEST(testConv2dMatchesConv1dWhenHeightIsOneFloat32);
    RUN_TEST(testConv2dBackwardFrozenTwinPropLossIdenticalGradsNull);
    RUN_TEST(testConv2dBackwardNullPropLossComputesGradsOnly);
    RUN_TEST(testConv2dCalcOutputShapeRejectsRank3Input);
    RUN_TEST(testConv2dForwardRejectsAnOutputOffTheGeometry);
    RUN_TEST(testConv2dBackwardRejectsAPropLossOffTheInputShape);
    RUN_TEST(testConv2dMatchesConv1dWhenHeightIsOneSymInt32);
    RUN_TEST(testConv2dGroupedSymStoredWeightRunsForwardAndDx);
    RUN_TEST(testConv2dSym8WithScratchExecMatchesStackRun);
    RUN_TEST(testConv2dForwardBfpRejectsFloat32Weights);
    RUN_TEST(testConv2dWeightGradBfpIntoBfpGradAccumulatesTwoCallsInIntegers);
    RUN_TEST(testConv2dMatchesConv1dWhenHeightIsOneBfp);
    RUN_TEST(testConv2dReadsAndWritesAsymWires);
    return UNITY_END();
}
