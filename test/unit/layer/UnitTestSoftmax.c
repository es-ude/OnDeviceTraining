#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ArithmeticType.h"
#include "BfpRawFixture.h"
#include "BfpScatterRef.h"
#include "DeathTest.h"
#include "KeyedDrawCheck.h"
#include "LayerExec.h"
#include "LayerQuant.h"
#include "MemProfile.h"
#include "Quantization.h"
#include "QuantizationApi.h"
#include "RNG.h"
#include "Scratch.h"
#include "Softmax.h"
#include "SoftmaxApi.h"
#include "StackGrowth.h"
#include "StorageApi.h"
#include "Tensor.h"
#include "TensorApi.h"
#include "TensorConversion.h"
#include "expected_bfp_softmax.h"
#include "expected_softmax.h"
#include "unity.h"

void unitTestSoftmaxForwardFloat() {
    size_t inputSize = 6;

    /* 1. Build heap input tensor (shape 2x3). */
    size_t *inputDims = reserveMemory(2 * sizeof(size_t));
    inputDims[0] = 2;
    inputDims[1] = 3;
    size_t *inputOrder = reserveMemory(2 * sizeof(size_t));
    setOrderOfDimsForNewTensor(2, inputOrder);
    shape_t *inputShape = reserveMemory(sizeof(shape_t));
    setShape(inputShape, inputDims, 2, inputOrder);
    tensor_t *input = initTensor(inputShape, quantizationInitFloat(), NULL);
    tensorFillFromFloatBuffer(input, softmaxForwardX, softmaxForwardX_len);

    /* 2. Build heap output tensor (shape 2x3). */
    size_t *outputDims = reserveMemory(2 * sizeof(size_t));
    outputDims[0] = 2;
    outputDims[1] = 3;
    size_t *outputOrder = reserveMemory(2 * sizeof(size_t));
    setOrderOfDimsForNewTensor(2, outputOrder);
    shape_t *outputShape = reserveMemory(sizeof(shape_t));
    setShape(outputShape, outputDims, 2, outputOrder);
    tensor_t *output = initTensor(outputShape, quantizationInitFloat(), NULL);

    /* 3. Build the layer with shared float quantization. */
    quantization_t *floatQ = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    layer_t *softmaxLayer = softmaxLayerInit(&lq);
    layerFunctions_t softmaxFns = layerFunctions[SOFTMAX];
    softmaxFns.forward(softmaxLayer, input, output, NULL);

    /* 4. CAPTURE. */
    float captured[6];
    for (size_t i = 0; i < inputSize; i++) {
        captured[i] = ((float *)output->data)[i];
    }

    /* 5. FREE. */
    freeSoftmaxLayer(softmaxLayer);
    freeTensor(output);
    freeTensor(input);
    freeQuantization(floatQ);

    /* 6. ASSERT: per-row gold (#152, generate_expected_softmax.py section 0)
     * -- each row of the [2,3] input normalizes over its own 3 logits. */
    for (size_t i = 0; i < inputSize; i++) {
        TEST_ASSERT_FLOAT_WITHIN(0.0001f, softmaxForwardExpected[i], captured[i]);
    }
}

void unitTestSoftmaxForwardSymInt32() {
    size_t inputSize = 6;

    /* 1. Build heap input tensor (SymInt32, shape 2x3). */
    size_t *inputDims = reserveMemory(2 * sizeof(size_t));
    inputDims[0] = 2;
    inputDims[1] = 3;
    size_t *inputOrder = reserveMemory(2 * sizeof(size_t));
    setOrderOfDimsForNewTensor(2, inputOrder);
    shape_t *inputShape = reserveMemory(sizeof(shape_t));
    setShape(inputShape, inputDims, 2, inputOrder);
    tensor_t *input = initTensor(inputShape, quantizationInitSymInt32(HALF_AWAY), NULL);
    tensorFillFromFloatBuffer(input, softmaxForwardX, softmaxForwardX_len);

    /* 2. Build heap output tensor (SymInt32, shape 2x3). */
    size_t *outputDims = reserveMemory(2 * sizeof(size_t));
    outputDims[0] = 2;
    outputDims[1] = 3;
    size_t *outputOrder = reserveMemory(2 * sizeof(size_t));
    setOrderOfDimsForNewTensor(2, outputOrder);
    shape_t *outputShape = reserveMemory(sizeof(shape_t));
    setShape(outputShape, outputDims, 2, outputOrder);
    tensor_t *output = initTensor(outputShape, quantizationInitSymInt32(HALF_AWAY), NULL);

    /* 3. Shared SymInt32 quantization for the layer. */
    quantization_t *symIntQ = quantizationInitSymInt32(HALF_AWAY);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, symIntQ);
    layer_t *softmaxLayer = softmaxLayerInit(&lq);
    layerFunctions_t softmaxFns = layerFunctions[SOFTMAX];
    softmaxFns.forward(softmaxLayer, input, output, NULL);

    /* 4. Convert SymInt32 output back to Float for comparison. */
    size_t *outFloatDims = reserveMemory(2 * sizeof(size_t));
    outFloatDims[0] = 2;
    outFloatDims[1] = 3;
    size_t *outFloatOrder = reserveMemory(2 * sizeof(size_t));
    setOrderOfDimsForNewTensor(2, outFloatOrder);
    shape_t *outFloatShape = reserveMemory(sizeof(shape_t));
    setShape(outFloatShape, outFloatDims, 2, outFloatOrder);
    tensor_t *outputFloat = initTensor(outFloatShape, quantizationInitFloat(), NULL);
    convertTensor(output, outputFloat, NULL);

    /* 5. CAPTURE. */
    float captured[6];
    for (size_t i = 0; i < inputSize; i++) {
        captured[i] = ((float *)outputFloat->data)[i];
    }

    /* 6. FREE. */
    freeTensor(outputFloat);
    freeSoftmaxLayer(softmaxLayer);
    freeTensor(output);
    freeTensor(input);
    freeQuantization(symIntQ);

    /* 7. ASSERT: the same per-row gold (#152) at 0.01, the SYM backward
     * twin's tolerance. The int12 in/out quantization error stays below
     * 1e-3; 0.01 lets four of the six elements (not just two, as at the old
     * 0.1) catch a whole-tensor partition sum. */
    for (size_t i = 0; i < inputSize; i++) {
        TEST_ASSERT_FLOAT_WITHIN(0.01f, softmaxForwardExpected[i], captured[i]);
    }
}

/* P6-1 root fix: backward consumes LOGITS -- see docs/conventions/
 * arithmetic-bfp.md §5.9/§11 (Correction 1, P6-1). Fixture X/DLDS/EXPECTED_DX
 * are goldgen'd per row (#152: each row of the [2,3] input is its own softmax;
 * generate_expected_softmax.py section 1, self-checked against torch.autograd
 * on the per-row softmax with upstream grad DLDS). */
void unitTestSoftmaxBackwardFloat() {
    size_t inputSize = 6;

    /* 1. Build heap input tensor. */
    size_t *inputDims = reserveMemory(2 * sizeof(size_t));
    inputDims[0] = 2;
    inputDims[1] = 3;
    size_t *inputOrder = reserveMemory(2 * sizeof(size_t));
    setOrderOfDimsForNewTensor(2, inputOrder);
    shape_t *inputShape = reserveMemory(sizeof(shape_t));
    setShape(inputShape, inputDims, 2, inputOrder);
    tensor_t *input = initTensor(inputShape, quantizationInitFloat(), NULL);
    tensorFillFromFloatBuffer(input, (float *)softmaxBackwardX, softmaxBackwardX_len);

    /* 2. Build heap loss tensor. */
    size_t *lossDims = reserveMemory(2 * sizeof(size_t));
    lossDims[0] = 2;
    lossDims[1] = 3;
    size_t *lossOrder = reserveMemory(2 * sizeof(size_t));
    setOrderOfDimsForNewTensor(2, lossOrder);
    shape_t *lossShape = reserveMemory(sizeof(shape_t));
    setShape(lossShape, lossDims, 2, lossOrder);
    tensor_t *loss = initTensor(lossShape, quantizationInitFloat(), NULL);
    tensorFillFromFloatBuffer(loss, (float *)softmaxBackwardDLds, softmaxBackwardDLds_len);

    /* 3. Build heap propLoss tensor. */
    size_t *propLossDims = reserveMemory(2 * sizeof(size_t));
    propLossDims[0] = 2;
    propLossDims[1] = 3;
    size_t *propLossOrder = reserveMemory(2 * sizeof(size_t));
    setOrderOfDimsForNewTensor(2, propLossOrder);
    shape_t *propLossShape = reserveMemory(sizeof(shape_t));
    setShape(propLossShape, propLossDims, 2, propLossOrder);
    tensor_t *propLoss = initTensor(propLossShape, quantizationInitFloat(), NULL);

    /* 4. Build layer. */
    quantization_t *floatQ = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    layer_t *softmaxLayer = softmaxLayerInit(&lq);
    layerFunctions_t softmaxFns = layerFunctions[SOFTMAX];
    softmaxFns.backward(softmaxLayer, input, loss, propLoss, NULL);

    /* 5. CAPTURE. */
    float captured[6];
    for (size_t i = 0; i < inputSize; i++) {
        captured[i] = ((float *)propLoss->data)[i];
    }

    /* 6. FREE. */
    freeSoftmaxLayer(softmaxLayer);
    freeTensor(propLoss);
    freeTensor(loss);
    freeTensor(input);
    freeQuantization(floatQ);

    /* 7. ASSERT. */
    for (size_t i = 0; i < inputSize; i++) {
        TEST_ASSERT_FLOAT_WITHIN(0.0001f, softmaxBackwardExpectedDx[i], captured[i]);
    }
}

/* P6-1 SYM_INT32 arm: same X/DLDS as unitTestSoftmaxBackwardFloat, but
 * quantized through the layer's SymInt32 wires. softmaxBackwardSymExpectedDx
 * is goldgen'd from X requantized/dequantized at the fixture's int12
 * per-tensor absmax grid (the SAME grid tensorFillFromFloatBuffer derives
 * here), then the same per-row (#152) float Jacobian formula -- the (loose)
 * tolerance below absorbs the rest of the quantization noise (DLDS and
 * propLoss also round-trip through SymInt32). */
void unitTestSoftmaxBackwardSymInt32() {
    size_t inputSize = 6;

    /* 1. Build heap input tensor (SymInt32). */
    size_t *inputDims = reserveMemory(2 * sizeof(size_t));
    inputDims[0] = 2;
    inputDims[1] = 3;
    size_t *inputOrder = reserveMemory(2 * sizeof(size_t));
    setOrderOfDimsForNewTensor(2, inputOrder);
    shape_t *inputShape = reserveMemory(sizeof(shape_t));
    setShape(inputShape, inputDims, 2, inputOrder);
    tensor_t *input = initTensor(inputShape, quantizationInitSymInt32(HALF_AWAY), NULL);
    tensorFillFromFloatBuffer(input, (float *)softmaxBackwardX, softmaxBackwardX_len);

    /* 2. Build heap loss tensor (SymInt32). */
    size_t *lossDims = reserveMemory(2 * sizeof(size_t));
    lossDims[0] = 2;
    lossDims[1] = 3;
    size_t *lossOrder = reserveMemory(2 * sizeof(size_t));
    setOrderOfDimsForNewTensor(2, lossOrder);
    shape_t *lossShape = reserveMemory(sizeof(shape_t));
    setShape(lossShape, lossDims, 2, lossOrder);
    tensor_t *loss = initTensor(lossShape, quantizationInitSymInt32(HALF_AWAY), NULL);
    tensorFillFromFloatBuffer(loss, (float *)softmaxBackwardDLds, softmaxBackwardDLds_len);

    /* 3. Build heap propLoss tensor (SymInt32). */
    size_t *propLossDims = reserveMemory(2 * sizeof(size_t));
    propLossDims[0] = 2;
    propLossDims[1] = 3;
    size_t *propLossOrder = reserveMemory(2 * sizeof(size_t));
    setOrderOfDimsForNewTensor(2, propLossOrder);
    shape_t *propLossShape = reserveMemory(sizeof(shape_t));
    setShape(propLossShape, propLossDims, 2, propLossOrder);
    tensor_t *propLoss = initTensor(propLossShape, quantizationInitSymInt32(HALF_AWAY), NULL);

    /* 4. Build layer. */
    quantization_t *symIntQ = quantizationInitSymInt32(HALF_AWAY);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, symIntQ);
    layer_t *softmaxLayer = softmaxLayerInit(&lq);
    layerFunctions_t softmaxFns = layerFunctions[SOFTMAX];
    softmaxFns.backward(softmaxLayer, input, loss, propLoss, NULL);

    /* 5. Convert SymInt32 propLoss back to Float for comparison. */
    size_t *propLossFloatDims = reserveMemory(2 * sizeof(size_t));
    propLossFloatDims[0] = 2;
    propLossFloatDims[1] = 3;
    size_t *propLossFloatOrder = reserveMemory(2 * sizeof(size_t));
    setOrderOfDimsForNewTensor(2, propLossFloatOrder);
    shape_t *propLossFloatShape = reserveMemory(sizeof(shape_t));
    setShape(propLossFloatShape, propLossFloatDims, 2, propLossFloatOrder);
    tensor_t *propLossFloat = initTensor(propLossFloatShape, quantizationInitFloat(), NULL);
    convertTensor(propLoss, propLossFloat, NULL);

    /* 6. CAPTURE. */
    float captured[6];
    for (size_t i = 0; i < inputSize; i++) {
        captured[i] = ((float *)propLossFloat->data)[i];
    }

    /* 7. FREE. */
    freeTensor(propLossFloat);
    freeSoftmaxLayer(softmaxLayer);
    freeTensor(propLoss);
    freeTensor(loss);
    freeTensor(input);
    freeQuantization(symIntQ);

    /* 8. ASSERT. */
    for (size_t i = 0; i < inputSize; i++) {
        TEST_ASSERT_FLOAT_WITHIN(0.01f, softmaxBackwardSymExpectedDx[i], captured[i]);
    }
}

/* Large-logit regression fixture (#201 closure residual, folded into #206):
 * pins the shared funnel kernel's max-subtraction. UnitTestSoftmax's other
 * fixtures keep logits in [-6, 5], where deleting the stabilization still
 * passes every assertion; at logits ~90 an unstabilized expf(90) overflows to
 * inf and the outputs collapse to NaN — the WITHIN asserts below fail on NaN.
 * Analytic reference: max=90 -> exps [1, e^-1, e^-89], p = [0.73106, 0.26894,
 * ~1.6e-39]. */
void testSoftmaxForwardLargeLogitsStaysFinite(void) {
    size_t *inputDims = reserveMemory(2 * sizeof(size_t));
    inputDims[0] = 1;
    inputDims[1] = 3;
    size_t *inputOrder = reserveMemory(2 * sizeof(size_t));
    setOrderOfDimsForNewTensor(2, inputOrder);
    shape_t *inputShape = reserveMemory(sizeof(shape_t));
    setShape(inputShape, inputDims, 2, inputOrder);
    tensor_t *input = initTensor(inputShape, quantizationInitFloat(), NULL);
    tensorFillFromFloatBuffer(input, (float[]){90.f, 89.f, 1.f}, 3);

    size_t *outputDims = reserveMemory(2 * sizeof(size_t));
    outputDims[0] = 1;
    outputDims[1] = 3;
    size_t *outputOrder = reserveMemory(2 * sizeof(size_t));
    setOrderOfDimsForNewTensor(2, outputOrder);
    shape_t *outputShape = reserveMemory(sizeof(shape_t));
    setShape(outputShape, outputDims, 2, outputOrder);
    tensor_t *output = initTensor(outputShape, quantizationInitFloat(), NULL);

    quantization_t *floatQ = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    layer_t *softmaxLayer = softmaxLayerInit(&lq);
    layerFunctions[SOFTMAX].forward(softmaxLayer, input, output, NULL);

    float captured[3];
    for (size_t i = 0; i < 3; i++) {
        captured[i] = ((float *)output->data)[i];
    }

    freeSoftmaxLayer(softmaxLayer);
    freeTensor(output);
    freeTensor(input);
    freeQuantization(floatQ);

    float expected[] = {0.73106f, 0.26894f, 0.0f};
    for (size_t i = 0; i < 3; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-4f, expected[i], captured[i]);
    }
}

/* SYM_INT32 twin: the int12 scale (90/2047 ~ 0.044) accommodates the logit;
 * the funnel prologue dequantizes, the stabilized kernel runs, the epilogue
 * requantizes. Tolerance 0.02 covers the input-quantization shift of the
 * logit gap (<= ~0.009 on p0) — an unstabilized kernel still lands at
 * NaN/garbage, far outside it. */
void testSoftmaxForwardSymLargeLogitsStaysFinite(void) {
    size_t *inputDims = reserveMemory(2 * sizeof(size_t));
    inputDims[0] = 1;
    inputDims[1] = 3;
    size_t *inputOrder = reserveMemory(2 * sizeof(size_t));
    setOrderOfDimsForNewTensor(2, inputOrder);
    shape_t *inputShape = reserveMemory(sizeof(shape_t));
    setShape(inputShape, inputDims, 2, inputOrder);
    tensor_t *input = initTensor(inputShape, quantizationInitSymInt32(HALF_AWAY), NULL);
    tensorFillFromFloatBuffer(input, (float[]){90.f, 89.f, 1.f}, 3);

    size_t *outputDims = reserveMemory(2 * sizeof(size_t));
    outputDims[0] = 1;
    outputDims[1] = 3;
    size_t *outputOrder = reserveMemory(2 * sizeof(size_t));
    setOrderOfDimsForNewTensor(2, outputOrder);
    shape_t *outputShape = reserveMemory(sizeof(shape_t));
    setShape(outputShape, outputDims, 2, outputOrder);
    tensor_t *output = initTensor(outputShape, quantizationInitSymInt32(HALF_AWAY), NULL);

    quantization_t *symIntQ = quantizationInitSymInt32(HALF_AWAY);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, symIntQ);
    layer_t *softmaxLayer = softmaxLayerInit(&lq);
    layerFunctions[SOFTMAX].forward(softmaxLayer, input, output, NULL);

    size_t *outFloatDims = reserveMemory(2 * sizeof(size_t));
    outFloatDims[0] = 1;
    outFloatDims[1] = 3;
    size_t *outFloatOrder = reserveMemory(2 * sizeof(size_t));
    setOrderOfDimsForNewTensor(2, outFloatOrder);
    shape_t *outFloatShape = reserveMemory(sizeof(shape_t));
    setShape(outFloatShape, outFloatDims, 2, outFloatOrder);
    tensor_t *outputFloat = initTensor(outFloatShape, quantizationInitFloat(), NULL);
    convertTensor(output, outputFloat, NULL);

    float captured[3];
    for (size_t i = 0; i < 3; i++) {
        captured[i] = ((float *)outputFloat->data)[i];
    }

    freeTensor(outputFloat);
    freeSoftmaxLayer(softmaxLayer);
    freeTensor(output);
    freeTensor(input);
    freeQuantization(symIntQ);

    float expected[] = {0.73106f, 0.26894f, 0.0f};
    for (size_t i = 0; i < 3; i++) {
        TEST_ASSERT_FLOAT_WITHIN(0.02f, expected[i], captured[i]);
    }
}

void testSoftmaxLayerInitBorrowingStoresLqPointers(void) {
    quantization_t *qFwd = quantizationInitFloat();
    quantization_t *qBwd = quantizationInitFloat();
    layerQuant_t lq = {
        .forwardMath = arithmeticFromQuantization(qFwd),
        .propLossMath = arithmeticFromQuantization(qBwd),
        .outputQ = qFwd,
        .propLossQ = qBwd,
    };

    layer_t *layer = softmaxLayerInit(&lq);

    TEST_ASSERT_NOT_NULL(layer);
    TEST_ASSERT_EQUAL_INT(SOFTMAX, layer->type);

    softmaxConfig_t *cfg = layer->config->softmax;
    TEST_ASSERT_EQUAL_PTR(qFwd, cfg->outputQ);
    TEST_ASSERT_EQUAL_PTR(qBwd, cfg->propLossQ);
    TEST_ASSERT_EQUAL_INT(ARITH_FLOAT32, cfg->forwardMath.type);
    TEST_ASSERT_EQUAL_INT(ARITH_FLOAT32, cfg->propLossMath.type);
    TEST_ASSERT_FALSE(cfg->ownsQuantizations);
    /* P6-2: the shift-rounding knob is an ORTHOGONAL config field (never
     * derived from any roundingMode_t) and factories default it to TRUNC. */
    TEST_ASSERT_EQUAL_INT(BFP_SHIFT_TRUNC, cfg->bfpExpShiftRounding);

    freeSoftmaxLayer(layer);
    freeQuantization(qFwd);
    freeQuantization(qBwd);
}

void testSoftmaxLayerInitOwningDeepCopiesLqPointers(void) {
    quantization_t *qFwd = quantizationInitFloat();
    quantization_t *qBwd = quantizationInitFloat();
    layerQuant_t lq = {
        .forwardMath = arithmeticFromQuantization(qFwd),
        .propLossMath = arithmeticFromQuantization(qBwd),
        .outputQ = qFwd,
        .propLossQ = qBwd,
    };

    layer_t *layer = softmaxLayerInitOwning(&lq);

    softmaxConfig_t *cfg = layer->config->softmax;
    TEST_ASSERT_NOT_EQUAL(qFwd, cfg->outputQ);
    TEST_ASSERT_NOT_EQUAL(qBwd, cfg->propLossQ);
    TEST_ASSERT_EQUAL_INT(qFwd->type, cfg->outputQ->type);
    TEST_ASSERT_EQUAL_INT(ARITH_FLOAT32, cfg->forwardMath.type);
    TEST_ASSERT_TRUE(cfg->ownsQuantizations);
    TEST_ASSERT_EQUAL_INT(BFP_SHIFT_TRUNC, cfg->bfpExpShiftRounding);

    freeSoftmaxLayer(layer);
    freeQuantization(qFwd);
    freeQuantization(qBwd);
}

/* An ARITH_BFP slot takes its staging widths from its produced-wire config, so a non-BFP one is
 * rejected at construction; the vtable switches have no default arm for an unknown arithmetic. */
void testSoftmaxLayerInitRejectsIncoherentArithmetic(void) {
    quantization_t *floatQ = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    lq.forwardMath.type = ARITH_BFP;
    ASSERT_EXITS_WITH_OUTPUT(1, "softmaxLayerInit: ARITH_BFP forwardMath requires a BFP-typed",
                             softmaxLayerInit(&lq));
    layerQuantInitUniform(&lq, floatQ);
    lq.propLossMath.type = ARITH_BFP;
    ASSERT_EXITS_WITH_OUTPUT(1,
                             "softmaxLayerInitOwning: ARITH_BFP propLossMath requires a BFP-typed",
                             softmaxLayerInitOwning(&lq));
    layerQuantInitUniform(&lq, floatQ);
    lq.forwardMath.type = (arithmeticType_t)7;
    ASSERT_EXITS_WITH_OUTPUT(1, "softmaxLayerInit: forwardMath and propLossMath must be",
                             softmaxLayerInit(&lq));
    layerQuantInitUniform(&lq, floatQ);
    lq.propLossMath.type = (arithmeticType_t)7;
    ASSERT_EXITS_WITH_OUTPUT(1, "softmaxLayerInit: forwardMath and propLossMath must be",
                             softmaxLayerInit(&lq));
    freeQuantization(floatQ);
}

void testSoftmaxSetBfpExpShiftRoundingRejectsAnUnknownMode(void) {
    quantization_t *floatQ = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    layer_t *layer = softmaxLayerInit(&lq);
    ASSERT_EXITS_WITH_OUTPUT(1, "softmaxSetBfpExpShiftRounding: unknown mode",
                             softmaxSetBfpExpShiftRounding(layer, (bfpShiftRounding_t)3));
    freeSoftmaxLayer(layer);
    freeQuantization(floatQ);
}

void setUp() {}
void tearDown() {}

/* 1-D wire builder for the BFP fixtures (n elements, caller-chosen storage).
 * The PR2-Task-8 blanket "no BFP wires on softmaxBackward" guard this file
 * once pinned is RETIRED with PR6 Task 5: the backward now carries a native
 * ARITH_BFP funnel arm; the FLOAT32/SYM arms keep per-arm guards (the
 * funnel's PR2-Decision-11 twin -- see softmaxBackward). */
static tensor_t *buildSoftmaxWire1D(size_t n, quantization_t *q) {
    size_t *dims = reserveMemory(sizeof(size_t));
    dims[0] = n;
    size_t *order = reserveMemory(sizeof(size_t));
    setOrderOfDimsForNewTensor(1, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, dims, 1, order);
    return initTensor(shape, q, NULL);
}

/* N-d wire builder for the per-row (#152) fixtures: identity order, dims
 * copied from the caller, takes ownership of `q`, filled from `values` when
 * non-NULL. */
static tensor_t *buildSoftmaxWireNdQ(const size_t *dimsIn, size_t rank, const float *values,
                                     quantization_t *q) {
    size_t *dims = reserveMemory(rank * sizeof(size_t));
    memcpy(dims, dimsIn, rank * sizeof(size_t));
    size_t *order = reserveMemory(rank * sizeof(size_t));
    setOrderOfDimsForNewTensor(rank, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, dims, rank, order);
    tensor_t *t = initTensor(shape, q, NULL);
    if (values != NULL) {
        tensorFillFromFloatBuffer(t, values, calcNumberOfElementsByTensor(t));
    }
    return t;
}

static tensor_t *buildSoftmaxWireNd(const size_t *dimsIn, size_t rank, const float *values) {
    return buildSoftmaxWireNdQ(dimsIn, rank, values, quantizationInitFloat());
}

/* #152 invariant: every row of a multi-row input is its own distribution. A
 * whole-tensor partition sum makes the rows share one denominator, so no row
 * sums to 1. The rows are deliberately unlike each other: a wide spread, a
 * uniform row, a dominant large logit, a small-magnitude row. */
void testSoftmaxForwardRowsEachSumToOne(void) {
    const size_t dims[2] = {4, 5};
    const float x[20] = {3.1f,   -2.4f, 0.7f, 8.9f,  -5.5f, 0.0f, 0.0f,  0.0f,    0.0f, 0.0f,
                         -30.0f, 25.0f, 1.0f, -1.0f, 12.0f, 0.5f, 0.25f, -0.125f, 2.0f, -4.0f};
    tensor_t *input = buildSoftmaxWireNd(dims, 2, x);
    tensor_t *output = buildSoftmaxWireNd(dims, 2, NULL);
    quantization_t *floatQ = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    layer_t *softmaxLayer = softmaxLayerInit(&lq);

    layerFunctions[SOFTMAX].forward(softmaxLayer, input, output, NULL);

    float rowSums[4];
    for (size_t r = 0; r < 4; r++) {
        rowSums[r] = 0.0f;
        for (size_t i = 0; i < 5; i++) {
            rowSums[r] += ((float *)output->data)[r * 5 + i];
        }
    }

    freeSoftmaxLayer(softmaxLayer);
    freeTensor(output);
    freeTensor(input);
    freeQuantization(floatQ);

    for (size_t r = 0; r < 4; r++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-5f, 1.0f, rowSums[r]);
    }
}

/* A rank-1 input is ONE row (#152): the whole vector normalizes together,
 * exactly the pre-#152 behaviour (softmaxForwardRank1Expected is the old
 * whole-vector gold). Pins that the row geometry never reads a rank-1 dims[0]
 * as a row count, which would make six one-element rows (every output 1.0). */
void testSoftmaxForwardRank1IsOneRow(void) {
    const size_t dims[1] = {6};
    tensor_t *input = buildSoftmaxWireNd(dims, 1, softmaxForwardX);
    tensor_t *output = buildSoftmaxWireNd(dims, 1, NULL);
    quantization_t *floatQ = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    layer_t *softmaxLayer = softmaxLayerInit(&lq);

    layerFunctions[SOFTMAX].forward(softmaxLayer, input, output, NULL);

    float captured[6];
    for (size_t i = 0; i < 6; i++) {
        captured[i] = ((float *)output->data)[i];
    }

    freeSoftmaxLayer(softmaxLayer);
    freeTensor(output);
    freeTensor(input);
    freeQuantization(floatQ);

    for (size_t i = 0; i < 6; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-4f, softmaxForwardRank1Expected[i], captured[i]);
    }
}

/* A rank-0 input (an (N,) dataset loads as rank-0 samples) is one one-element row. */
void testSoftmaxForwardRank0IsOne(void) {
    const size_t unusedDims[1] = {0};
    tensor_t *input = buildSoftmaxWireNd(unusedDims, 0, (float[]){3.5f});
    tensor_t *output = buildSoftmaxWireNd(unusedDims, 0, NULL);
    quantization_t *floatQ = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    layer_t *softmaxLayer = softmaxLayerInit(&lq);

    layerFunctions[SOFTMAX].forward(softmaxLayer, input, output, NULL);
    float captured = ((float *)output->data)[0];

    freeSoftmaxLayer(softmaxLayer);
    freeTensor(output);
    freeTensor(input);
    freeQuantization(floatQ);

    TEST_ASSERT_EQUAL_FLOAT(1.0f, captured);
}

/* Rank 3 [2,2,3]: a row is EVERYTHING after axis 0 (6 elements), not the last
 * axis -- PyTorch's softmax(dim=-1) would normalize each 3-element vector.
 * The generator asserts the two differ, so this pins the row geometry. */
void testSoftmaxForwardRank3RowSpansTrailingAxes(void) {
    const size_t dims[3] = {2, 2, 3};
    tensor_t *input = buildSoftmaxWireNd(dims, 3, softmaxRank3X);
    tensor_t *output = buildSoftmaxWireNd(dims, 3, NULL);
    quantization_t *floatQ = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    layer_t *softmaxLayer = softmaxLayerInit(&lq);

    layerFunctions[SOFTMAX].forward(softmaxLayer, input, output, NULL);

    float captured[12];
    for (size_t i = 0; i < 12; i++) {
        captured[i] = ((float *)output->data)[i];
    }

    freeSoftmaxLayer(softmaxLayer);
    freeTensor(output);
    freeTensor(input);
    freeQuantization(floatQ);

    for (size_t i = 0; i < 12; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-4f, softmaxRank3ExpectedS[i], captured[i]);
    }
}

/* Rows at very different logit scales ([120, 119, 1] next to [-1, 0, 1]):
 * each row subtracts ITS OWN max. One shared max (120) underflows every exp
 * of row 1 to 0 in float32, and its 0/0 divide yields NaN, which fails the
 * WITHIN asserts. */
void testSoftmaxForwardMixedScaleRowsStayFinite(void) {
    const size_t dims[2] = {2, 3};
    tensor_t *input = buildSoftmaxWireNd(dims, 2, softmaxMixedScaleX);
    tensor_t *output = buildSoftmaxWireNd(dims, 2, NULL);
    quantization_t *floatQ = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    layer_t *softmaxLayer = softmaxLayerInit(&lq);

    layerFunctions[SOFTMAX].forward(softmaxLayer, input, output, NULL);

    float captured[6];
    for (size_t i = 0; i < 6; i++) {
        captured[i] = ((float *)output->data)[i];
    }

    freeSoftmaxLayer(softmaxLayer);
    freeTensor(output);
    freeTensor(input);
    freeQuantization(floatQ);

    for (size_t i = 0; i < 6; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-6f, softmaxMixedScaleExpected[i], captured[i]);
    }
}

/* A zero-copy transposed view (transposeTensor swaps orderOfDimensions only)
 * with more than one STORAGE row: physical [2, 3] transposed is logically
 * [3, 2], but the per-row walk runs over physical storage, so it would
 * normalize a partition that is not the logical rows. Fail fast instead
 * (GroupNorm.c:67's identity-order rule). */
void testSoftmaxForwardRejectsTransposedMultiRow(void) {
    const size_t dims[2] = {2, 3};
    tensor_t *input = buildSoftmaxWireNd(dims, 2, softmaxForwardX);
    tensor_t *output = buildSoftmaxWireNd(dims, 2, NULL);
    transposeTensor(input, 0, 1);
    quantization_t *floatQ = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    layer_t *softmaxLayer = softmaxLayerInit(&lq);

    ASSERT_EXITS_WITH_FAILURE(layerFunctions[SOFTMAX].forward(softmaxLayer, input, output, NULL));

    freeSoftmaxLayer(softmaxLayer);
    freeTensor(output);
    freeTensor(input);
    freeQuantization(floatQ);
}

/* The row count is the STORAGE dims[0] (the field crossEntropyForwardFloat's
 * MEAN rule reads), not the logical axis 0: physical [1, 6] transposed is
 * logically [6, 1], yet it has ONE storage row, so the whole six-element
 * vector normalizes together (the whole-vector gold), exactly as before
 * #152 and as CE's MEAN divisor counts it. Pins that the identity-order rule
 * binds only when storage dims[0] > 1. */
void testSoftmaxForwardTransposedSingleRowIsOneRow(void) {
    const size_t dims[2] = {1, 6};
    tensor_t *input = buildSoftmaxWireNd(dims, 2, softmaxForwardX);
    tensor_t *output = buildSoftmaxWireNd(dims, 2, NULL);
    transposeTensor(input, 0, 1);
    quantization_t *floatQ = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    layer_t *softmaxLayer = softmaxLayerInit(&lq);

    layerFunctions[SOFTMAX].forward(softmaxLayer, input, output, NULL);

    float captured[6];
    for (size_t i = 0; i < 6; i++) {
        captured[i] = ((float *)output->data)[i];
    }

    freeSoftmaxLayer(softmaxLayer);
    freeTensor(output);
    freeTensor(input);
    freeQuantization(floatQ);

    for (size_t i = 0; i < 6; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-4f, softmaxForwardRank1Expected[i], captured[i]);
    }
}

/* Empty rows ([2, 0]: two rows of zero elements) are a no-op -- no max read
 * from an empty row. The RED of this pin is sanitizer-only: under
 * unit_test_asan the unguarded kernel's x[0] read is a heap-buffer-overflow;
 * the plain presets read a stray float and carry on. */
void testSoftmaxForwardEmptyRowsAreNoOp(void) {
    const size_t dims[2] = {2, 0};
    tensor_t *input = buildSoftmaxWireNd(dims, 2, NULL);
    tensor_t *output = buildSoftmaxWireNd(dims, 2, NULL);
    quantization_t *floatQ = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    layer_t *softmaxLayer = softmaxLayerInit(&lq);

    layerFunctions[SOFTMAX].forward(softmaxLayer, input, output, NULL);
    size_t capturedCount = calcNumberOfElementsByTensor(output);

    freeSoftmaxLayer(softmaxLayer);
    freeTensor(output);
    freeTensor(input);
    freeQuantization(floatQ);

    TEST_ASSERT_EQUAL_size_t(0, capturedCount);
}

/* Backward twin of testSoftmaxForwardRank1IsOneRow: a rank-1 input is ONE row,
 * so the dx is the whole-vector Jacobian-VJP -- softmaxBackwardRank1ExpectedDx
 * is byte-identical to the pre-#152 softmaxBackwardExpectedDx gold. */
void testSoftmaxBackwardRank1IsOneRow(void) {
    const size_t dims[1] = {6};
    tensor_t *input = buildSoftmaxWireNd(dims, 1, softmaxBackwardX);
    tensor_t *loss = buildSoftmaxWireNd(dims, 1, softmaxBackwardDLds);
    tensor_t *propLoss = buildSoftmaxWireNd(dims, 1, NULL);
    quantization_t *floatQ = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    layer_t *softmaxLayer = softmaxLayerInit(&lq);

    layerFunctions[SOFTMAX].backward(softmaxLayer, input, loss, propLoss, NULL);

    float captured[6];
    for (size_t i = 0; i < 6; i++) {
        captured[i] = ((float *)propLoss->data)[i];
    }

    freeSoftmaxLayer(softmaxLayer);
    freeTensor(propLoss);
    freeTensor(loss);
    freeTensor(input);
    freeQuantization(floatQ);

    for (size_t i = 0; i < 6; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-4f, softmaxBackwardRank1ExpectedDx[i], captured[i]);
    }
}

/* Backward twin of testSoftmaxForwardRank3RowSpansTrailingAxes: the Jacobian
 * is block-diagonal over the 2 rows of 6 trailing elements -- each row
 * recomputes its own s and takes its own dot. */
void testSoftmaxBackwardRank3RowSpansTrailingAxes(void) {
    const size_t dims[3] = {2, 2, 3};
    tensor_t *input = buildSoftmaxWireNd(dims, 3, softmaxRank3X);
    tensor_t *loss = buildSoftmaxWireNd(dims, 3, softmaxRank3DLds);
    tensor_t *propLoss = buildSoftmaxWireNd(dims, 3, NULL);
    quantization_t *floatQ = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    layer_t *softmaxLayer = softmaxLayerInit(&lq);

    layerFunctions[SOFTMAX].backward(softmaxLayer, input, loss, propLoss, NULL);

    float captured[12];
    for (size_t i = 0; i < 12; i++) {
        captured[i] = ((float *)propLoss->data)[i];
    }

    freeSoftmaxLayer(softmaxLayer);
    freeTensor(propLoss);
    freeTensor(loss);
    freeTensor(input);
    freeQuantization(floatQ);

    for (size_t i = 0; i < 12; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-4f, softmaxRank3ExpectedDx[i], captured[i]);
    }
}

/* Backward twin of testSoftmaxForwardRejectsTransposedMultiRow. */
void testSoftmaxBackwardRejectsTransposedMultiRow(void) {
    const size_t dims[2] = {2, 3};
    tensor_t *input = buildSoftmaxWireNd(dims, 2, softmaxBackwardX);
    tensor_t *loss = buildSoftmaxWireNd(dims, 2, softmaxBackwardDLds);
    tensor_t *propLoss = buildSoftmaxWireNd(dims, 2, NULL);
    transposeTensor(input, 0, 1);
    quantization_t *floatQ = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    layer_t *softmaxLayer = softmaxLayerInit(&lq);

    ASSERT_EXITS_WITH_FAILURE(
        layerFunctions[SOFTMAX].backward(softmaxLayer, input, loss, propLoss, NULL));

    freeSoftmaxLayer(softmaxLayer);
    freeTensor(propLoss);
    freeTensor(loss);
    freeTensor(input);
    freeQuantization(floatQ);
}

/* Backward twin of testSoftmaxForwardEmptyRowsAreNoOp on the FLOAT32 arm: no
 * max read from an empty row and no zero-length VLA. Sanitizer-only RED
 * (unit_test_asan: UBSan vla-bound on the unguarded row scratch). */
void testSoftmaxBackwardEmptyRowsAreNoOp(void) {
    const size_t dims[2] = {2, 0};
    tensor_t *input = buildSoftmaxWireNd(dims, 2, NULL);
    tensor_t *loss = buildSoftmaxWireNd(dims, 2, NULL);
    tensor_t *propLoss = buildSoftmaxWireNd(dims, 2, NULL);
    quantization_t *floatQ = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    layer_t *softmaxLayer = softmaxLayerInit(&lq);

    layerFunctions[SOFTMAX].backward(softmaxLayer, input, loss, propLoss, NULL);
    size_t capturedCount = calcNumberOfElementsByTensor(propLoss);

    freeSoftmaxLayer(softmaxLayer);
    freeTensor(propLoss);
    freeTensor(loss);
    freeTensor(input);
    freeQuantization(floatQ);

    TEST_ASSERT_EQUAL_size_t(0, capturedCount);
}

/* SYM_INT32 twin of testSoftmaxBackwardEmptyRowsAreNoOp (#457 a): the SYM
 * arm's three float scratch VLAs are sized from the input count, so an empty
 * input must return before declaring them. [0, 3] pins that the return keys
 * on the element count, not on rowLen. Sanitizer-only RED (unit_test_asan:
 * UBSan vla-bound). */
void testSoftmaxBackwardSymEmptyRowsAreNoOp(void) {
    const size_t shapes[2][2] = {{2, 0}, {0, 3}};
    quantization_t *symQ = quantizationInitSymInt32(HALF_AWAY);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, symQ);
    layer_t *softmaxLayer = softmaxLayerInit(&lq);
    TEST_ASSERT_EQUAL_INT(ARITH_SYM_INT32, softmaxLayer->config->softmax->propLossMath.type);

    for (size_t s = 0; s < 2; s++) {
        tensor_t *input =
            buildSoftmaxWireNdQ(shapes[s], 2, NULL, quantizationInitSymInt32(HALF_AWAY));
        tensor_t *loss =
            buildSoftmaxWireNdQ(shapes[s], 2, NULL, quantizationInitSymInt32(HALF_AWAY));
        tensor_t *propLoss =
            buildSoftmaxWireNdQ(shapes[s], 2, NULL, quantizationInitSymInt32(HALF_AWAY));

        layerFunctions[SOFTMAX].backward(softmaxLayer, input, loss, propLoss, NULL);
        size_t capturedCount = calcNumberOfElementsByTensor(propLoss);

        freeTensor(propLoss);
        freeTensor(loss);
        freeTensor(input);
        TEST_ASSERT_EQUAL_size_t(0, capturedCount);
    }

    freeSoftmaxLayer(softmaxLayer);
    freeQuantization(symQ);
}

/* Both non-BFP arms walk loss/propLoss at the input's flat offsets, so each wire must carry the
 * input's dims: a shorter wire is an OOB read/write (FLOAT32 raw casts), a longer one overflows
 * the SYM arm's input-sized scratch. A [2, 3] input meets each bad wire. */
static quantization_t *softmaxWireQ(bool sym) {
    return sym ? quantizationInitSymInt32(HALF_AWAY) : quantizationInitFloat();
}

static void assertSoftmaxBackwardRejectsWire(bool sym, const size_t *lossDims,
                                             const size_t *propLossDims) {
    const size_t inputDims[2] = {2, 3};
    quantization_t *layerQ = softmaxWireQ(sym);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, layerQ);
    layer_t *softmaxLayer = softmaxLayerInit(&lq);
    tensor_t *input = buildSoftmaxWireNdQ(inputDims, 2, softmaxBackwardX, softmaxWireQ(sym));
    tensor_t *loss = buildSoftmaxWireNdQ(lossDims, 2, NULL, softmaxWireQ(sym));
    tensor_t *propLoss = buildSoftmaxWireNdQ(propLossDims, 2, NULL, softmaxWireQ(sym));

    ASSERT_EXITS_WITH_OUTPUT(
        1, "must have the input's rank and dims",
        layerFunctions[SOFTMAX].backward(softmaxLayer, input, loss, propLoss, NULL));

    freeTensor(propLoss);
    freeTensor(loss);
    freeTensor(input);
    freeSoftmaxLayer(softmaxLayer);
    freeQuantization(layerQ);
}

void testSoftmaxBackwardRejectsShortOrLongLoss(void) {
    assertSoftmaxBackwardRejectsWire(false, (const size_t[]){2, 2}, (const size_t[]){2, 3});
    assertSoftmaxBackwardRejectsWire(true, (const size_t[]){2, 4}, (const size_t[]){2, 3});
}

void testSoftmaxBackwardRejectsShortOrLongPropLoss(void) {
    assertSoftmaxBackwardRejectsWire(false, (const size_t[]){2, 3}, (const size_t[]){2, 2});
    assertSoftmaxBackwardRejectsWire(true, (const size_t[]){2, 3}, (const size_t[]){2, 4});
}

/* A count-equal reshape passes a count gate, but its rows no longer line up with the input's. */
void testSoftmaxBackwardFloatRejectsReshapedLoss(void) {
    assertSoftmaxBackwardRejectsWire(false, (const size_t[]){3, 2}, (const size_t[]){2, 3});
}

void testSoftmaxBackwardSymRejectsReshapedPropLoss(void) {
    assertSoftmaxBackwardRejectsWire(true, (const size_t[]){2, 3}, (const size_t[]){3, 2});
}

/* #457: a count-equal but permuted multi-row loss/propLoss would be walked in
 * storage order at the input's offsets -- a silent mis-placement the count
 * gate cannot see. The fixture is square so transposeTensor leaves the raw
 * dims alone and only the order differs. */
void testSoftmaxBackwardRejectsTransposedMultiRowGrads(void) {
    const size_t dims[2] = {3, 3};
    const float x[9] = {0.5f, -1.0f, 2.0f, 0.0f, 1.5f, -0.5f, 3.0f, 0.25f, -2.0f};
    quantization_t *floatQ = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    layer_t *softmaxLayer = softmaxLayerInit(&lq);
    tensor_t *input = buildSoftmaxWireNd(dims, 2, x);
    tensor_t *loss = buildSoftmaxWireNd(dims, 2, x);
    tensor_t *propLoss = buildSoftmaxWireNd(dims, 2, NULL);

    transposeTensor(loss, 0, 1);
    ASSERT_EXITS_WITH_FAILURE(
        layerFunctions[SOFTMAX].backward(softmaxLayer, input, loss, propLoss, NULL));
    transposeTensor(loss, 0, 1);

    transposeTensor(propLoss, 0, 1);
    ASSERT_EXITS_WITH_FAILURE(
        layerFunctions[SOFTMAX].backward(softmaxLayer, input, loss, propLoss, NULL));

    freeTensor(propLoss);
    freeTensor(loss);
    freeTensor(input);
    freeSoftmaxLayer(softmaxLayer);
    freeQuantization(floatQ);
}

/* #436: the forward kernels write y flat at the input's row offsets into a
 * rawOut sized from the output, so the output wire needs the input's dims and,
 * when multi-row, identity order. The gate sits before the arm switch; the BFP
 * case proves it is not confined to the FLOAT32/SYM arm. */
void testSoftmaxForwardFloatRejectsWiderOutput(void) {
    const size_t inDims[2] = {2, 3};
    const size_t outDims[2] = {3, 3};
    tensor_t *input = buildSoftmaxWireNd(inDims, 2, softmaxForwardX);
    tensor_t *output = buildSoftmaxWireNd(outDims, 2, NULL);
    quantization_t *floatQ = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    layer_t *softmaxLayer = softmaxLayerInit(&lq);

    ASSERT_EXITS_WITH_OUTPUT(1, "Softmax forward: output must have the input's rank and dims",
                             layerFunctions[SOFTMAX].forward(softmaxLayer, input, output, NULL));

    freeSoftmaxLayer(softmaxLayer);
    freeTensor(output);
    freeTensor(input);
    freeQuantization(floatQ);
}

void testSoftmaxForwardBfpRejectsWiderOutput(void) {
    const size_t inDims[2] = {1, 4};
    const size_t outDims[2] = {1, 5};
    const float x[4] = {0.5f, -1.0f, 2.0f, 0.25f};
    tensor_t *input = buildSoftmaxWireNd(inDims, 2, x);
    tensor_t *output = buildSoftmaxWireNdQ(outDims, 2, NULL, quantizationInitBfp(8, 8, HALF_AWAY));
    layerQuant_t lq;
    layerQuantInitUniform(&lq, output->quantization);
    layer_t *softmaxLayer = softmaxLayerInit(&lq);
    TEST_ASSERT_EQUAL_INT(ARITH_BFP, softmaxLayer->config->softmax->forwardMath.type);

    ASSERT_EXITS_WITH_OUTPUT(1, "Softmax forward: output must have the input's rank and dims",
                             layerFunctions[SOFTMAX].forward(softmaxLayer, input, output, NULL));

    freeSoftmaxLayer(softmaxLayer);
    freeTensor(output);
    freeTensor(input);
}

/* Physical [2, 3] with order {1, 0}: the raw dims still match the input, so
 * only the identity-order clause can catch the transposed placement. */
void testSoftmaxForwardRejectsTransposedMultiRowOutput(void) {
    const size_t dims[2] = {2, 3};
    tensor_t *input = buildSoftmaxWireNd(dims, 2, softmaxForwardX);
    tensor_t *output = buildSoftmaxWireNd(dims, 2, NULL);
    transposeTensor(output, 0, 1);
    quantization_t *floatQ = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    layer_t *softmaxLayer = softmaxLayerInit(&lq);

    ASSERT_EXITS_WITH_OUTPUT(1, "a wire with 2 storage rows must be identity-order",
                             layerFunctions[SOFTMAX].forward(softmaxLayer, input, output, NULL));

    freeSoftmaxLayer(softmaxLayer);
    freeTensor(output);
    freeTensor(input);
    freeQuantization(floatQ);
}

/* ---- BFP epic PR6 Task 4: native ARITH_BFP forward (P6-2..P6-5) ----
 *
 * Gold: expected_bfp_softmax.h (generate_expected_bfp_softmax.py mirrors the
 * arithmetic-bfp.md §5.9 R-S2 steps 1-5 bit-exactly; the script asserts the TRUNC and
 * HALF_AWAY wires differ, so the two knob tests double as the knob
 * discriminator). Every gold test asserts the ARITH_BFP derivation through
 * the ordinary config path before running. */

/* Packed BFP wire from explicit codes + per-group exponents (the sanctioned
 * fixture route, mirrored from UnitTestLayerNorm.c's buildBfpWireWithCodesLn:
 * byteConversion pack + exponent memcpy, arithmetic-bfp.md §5.7 inventory).
 * Writing the payload directly keeps the fixture independent of the quantizer
 * and pins the exponents the kernel borrows. */
static tensor_t *buildSmBfpWireWithCodes(size_t n, uint8_t mantissaBits, uint8_t exponentBits,
                                         size_t numGroups, size_t groupSize, int32_t const *codes,
                                         uint8_t const *exponents) {
    quantization_t *q = (groupSize == 0)
                            ? quantizationInitBfp(mantissaBits, exponentBits, HALF_AWAY)
                            : quantizationInitBfpGrouped(mantissaBits, exponentBits, HALF_AWAY,
                                                         numGroups, groupSize);
    size_t *dims = reserveMemory(sizeof(size_t));
    dims[0] = n;
    size_t *order = reserveMemory(sizeof(size_t));
    setOrderOfDimsForNewTensor(1, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, dims, 1, order);
    tensor_t *t = initTensor(shape, q, NULL);
    int32_t packSrc[n]; /* byteConversion takes a mutable source */
    memcpy(packSrc, codes, n * sizeof(int32_t));
    byteConversion((uint8_t *)packSrc, 32, t->data, mantissaBits, n);
    bfpQConfig_t *qc = t->quantization->qConfig;
    memcpy(qc->exponents, exponents, qc->numGroups);
    return t;
}

/* SM-A's input wire (grouped {2, 4}, two DIFFERENT stored exponents, so the
 * block-B alignment shift is 4 bits with nonzero remainders). */
static tensor_t *buildSmBfpAInput(void) {
    return buildSmBfpWireWithCodes(8, (uint8_t)kSmBfpXMantissaBits, (uint8_t)kSmBfpXExponentBits,
                                   (size_t)kSmBfpXNumGroups, (size_t)kSmBfpXGroupSize, kSmBfpXCodes,
                                   kSmBfpXExponents);
}

/* A freshly zero-seeded produced wire (all-zero codes, all-bias exponents),
 * so every emitted code/exponent comes from the OUT_WRITE epilogue. */
static tensor_t *buildSmBfpOutputWire(uint8_t mantissaBits) {
    return buildSmBfpWireWithCodes(8, mantissaBits, (uint8_t)kSmBfpOutExponentBits,
                                   (size_t)kSmBfpOutNumGroups, (size_t)kSmBfpOutGroupSize,
                                   kSmBfpOutZeroCodes, kSmBfpOutZeroExponents);
}

/* The primary oracle at the default knob (TRUNC, I-BERT-faithful): BFP-stored
 * input borrowed zero-copy, integer alignment + i-exp on the block mantissas,
 * float boundary, OUT_WRITE pack at the grouped {2, 4} m=8 outputQ. */
void unitTestSoftmaxForwardBfpNativeTrunc(void) {
    tensor_t *in = buildSmBfpAInput();
    tensor_t *out = buildSmBfpOutputWire((uint8_t)kSmBfpOutMantissaBits);

    layerQuant_t lq;
    layerQuantInitUniform(&lq, out->quantization);
    layer_t *softmaxLayer = softmaxLayerInit(&lq);
    /* Derived through the ordinary config path -- pins that the flip holds. */
    TEST_ASSERT_EQUAL_INT(ARITH_BFP, softmaxLayer->config->softmax->forwardMath.type);

    layerFunctions[SOFTMAX].forward(softmaxLayer, in, out, NULL);

    /* 8 = kSmBfpN, 2 = kSmBfpOutNumGroups (literal sizes: a static-const
     * bound would make these VLAs). */
    int32_t got[8];
    uint8_t gotExps[2];
    bfpQConfig_t *outQC = out->quantization->qConfig;
    unpackSignExtend(out->data, outQC->mantissaBits, 0, got, 8);
    memcpy(gotExps, outQC->exponents, outQC->numGroups);

    freeSoftmaxLayer(softmaxLayer);
    freeTensor(out);
    freeTensor(in);

    TEST_ASSERT_EQUAL_INT32_ARRAY(kSmBfpOutCodesTrunc, got, 8);
    TEST_ASSERT_EQUAL_UINT8_ARRAY(kSmBfpOutExponentsTrunc, gotExps, 2);
}

/* Same fixture through the knob's other deterministic position -- the gold
 * wires differ (script-asserted), so PASSING BOTH tests proves the knob
 * actually reaches the kernel's shift sites. */
void unitTestSoftmaxForwardBfpNativeHalfAway(void) {
    tensor_t *in = buildSmBfpAInput();
    tensor_t *out = buildSmBfpOutputWire((uint8_t)kSmBfpOutMantissaBits);

    layerQuant_t lq;
    layerQuantInitUniform(&lq, out->quantization);
    layer_t *softmaxLayer = softmaxLayerInit(&lq);
    TEST_ASSERT_EQUAL_INT(ARITH_BFP, softmaxLayer->config->softmax->forwardMath.type);
    softmaxSetBfpExpShiftRounding(softmaxLayer, BFP_SHIFT_HALF_AWAY);

    layerFunctions[SOFTMAX].forward(softmaxLayer, in, out, NULL);

    int32_t got[8];
    uint8_t gotExps[2];
    bfpQConfig_t *outQC = out->quantization->qConfig;
    unpackSignExtend(out->data, outQC->mantissaBits, 0, got, 8);
    memcpy(gotExps, outQC->exponents, outQC->numGroups);

    freeSoftmaxLayer(softmaxLayer);
    freeTensor(out);
    freeTensor(in);

    TEST_ASSERT_EQUAL_INT32_ARRAY(kSmBfpOutCodesHalfAway, got, 8);
    TEST_ASSERT_EQUAL_UINT8_ARRAY(kSmBfpOutExponentsHalfAway, gotExps, 2);
}

static void decodeSmWire(tensor_t *t, float out[8]) {
    tensor_t view;
    quantization_t floatQ;
    initFloat32Quantization(&floatQ);
    uint8_t bytes[8 * sizeof(float)];
    setTensorValuesForConversion(bytes, &floatQ, t, &view);
    convertTensor(t, &view, NULL);
    memcpy(out, view.data, sizeof(bytes));
}

/* The backward recomputes s from the BFP-stored x with the forward's shift
 * draws (its FORWARD-phase SOFTMAX_SHIFT stream), so under SR shifts its dx is
 * s * (dL - <s, dL>) of the very s the forward produced. Both produced wires
 * are per-tensor 16-bit BFP, fine enough to read s and dx back. */
void testSoftmaxBfpBackwardRecomputesTheForwardsSoftmaxUnderSrShifts(void) {
    const int32_t zeros[8] = {0};
    const int32_t lossCodes[8] = {1200, -800, 300, 2500, -1700, 900, -400, 1500};
    tensor_t *in = buildSmBfpAInput();
    tensor_t *out = buildSmBfpWireWithCodes(8, 16, 8, 1, 0, zeros, (uint8_t[]){127});
    tensor_t *loss = buildSmBfpWireWithCodes(8, 16, 8, 1, 0, lossCodes, (uint8_t[]){115});
    tensor_t *propLoss = buildSmBfpWireWithCodes(8, 16, 8, 1, 0, zeros, (uint8_t[]){127});
    layerQuant_t lq;
    layerQuantInitUniform(&lq, out->quantization);
    layer_t *softmaxLayer = softmaxLayerInit(&lq);
    softmaxSetBfpExpShiftRounding(softmaxLayer, BFP_SHIFT_SR);
    const layerExec_t exec = {.key = rngKeyFromSeed(0x5f7au)};

    layerFunctions[SOFTMAX].forward(softmaxLayer, in, out, &exec);
    layerFunctions[SOFTMAX].backward(softmaxLayer, in, loss, propLoss, &exec);

    float s[8];
    float dL[8];
    float dx[8];
    decodeSmWire(out, s);
    decodeSmWire(loss, dL);
    decodeSmWire(propLoss, dx);
    freeSoftmaxLayer(softmaxLayer);
    freeTensor(propLoss);
    freeTensor(loss);
    freeTensor(out);
    freeTensor(in);

    float dot = 0.0f;
    for (size_t i = 0; i < 8; i++) {
        dot += s[i] * dL[i];
    }
    /* s and dx are read back through 16-bit grids (step 2^-16 at s = 0.51): 5e-5
     * covers that read-back; s from other shift draws misses by up to 7e-4. */
    for (size_t i = 0; i < 8; i++) {
        TEST_ASSERT_FLOAT_WITHIN(5e-5f, s[i] * (dL[i] - dot), dx[i]);
    }
}

/* InferenceApi.h promises a named error, not a NULL read, when a key-less
 * forward reaches an SR shift. */
void testSoftmaxBfpSrShiftWithoutAKeyExits(void) {
    const int32_t zeros[8] = {0};
    tensor_t *in = buildSmBfpAInput();
    tensor_t *out = buildSmBfpWireWithCodes(8, 16, 8, 1, 0, zeros, (uint8_t[]){127});
    layerQuant_t lq;
    layerQuantInitUniform(&lq, out->quantization);
    layer_t *softmaxLayer = softmaxLayerInit(&lq);
    softmaxSetBfpExpShiftRounding(softmaxLayer, BFP_SHIFT_SR);

    ASSERT_EXITS_WITH_OUTPUT(1, "Softmax: BFP_SHIFT_SR needs a key",
                             layerFunctions[SOFTMAX].forward(softmaxLayer, in, out, NULL));

    freeSoftmaxLayer(softmaxLayer);
    freeTensor(out);
    freeTensor(in);
}

/* R-S2 step 2 (arithmetic-bfp.md §5.9): the coarse-negative-block regime. Block
 * A holds the SIGNED max (2.0 at E=-5); block B {-100, -80, +1.0, -50} is
 * negative-dominated, so its absmax-minimal grid (E=0) is legitimately
 * COARSER than the argmax block's -- E_i > EMax, the case the old kernel's
 * uint32-wrap/clamp-31 path got wrong by tens of percent (the +1.0 element
 * received ~exp(-x_max) mass instead of ~exp(1-2)/sum ~ 0.2). The amended
 * kernel takes an EXACT saturating left shift; the -100/-80/-50 elements
 * pack to code 0 exactly. Runs BOTH knob positions against per-knob gold --
 * the alignment here is exact, so only bfpIExpQ's >>z differs between them. */
void unitTestSoftmaxForwardBfpCoarseNegativeBlock(void) {
    tensor_t *in = buildSmBfpWireWithCodes(
        8, (uint8_t)kSmBfpXMantissaBits, (uint8_t)kSmBfpXExponentBits, (size_t)kSmBfpXNumGroups,
        (size_t)kSmBfpXGroupSize, kSmBfpCnXCodes, kSmBfpCnXExponents);
    tensor_t *outTrunc = buildSmBfpOutputWire((uint8_t)kSmBfpOutMantissaBits);
    tensor_t *outHalfAway = buildSmBfpOutputWire((uint8_t)kSmBfpOutMantissaBits);

    layerQuant_t lq;
    layerQuantInitUniform(&lq, outTrunc->quantization);
    layer_t *softmaxLayer = softmaxLayerInit(&lq);
    TEST_ASSERT_EQUAL_INT(ARITH_BFP, softmaxLayer->config->softmax->forwardMath.type);

    layerFunctions[SOFTMAX].forward(softmaxLayer, in, outTrunc, NULL);
    softmaxSetBfpExpShiftRounding(softmaxLayer, BFP_SHIFT_HALF_AWAY);
    layerFunctions[SOFTMAX].forward(softmaxLayer, in, outHalfAway, NULL);

    int32_t gotTrunc[8];
    uint8_t gotTruncExps[2];
    bfpQConfig_t *truncQC = outTrunc->quantization->qConfig;
    unpackSignExtend(outTrunc->data, truncQC->mantissaBits, 0, gotTrunc, 8);
    memcpy(gotTruncExps, truncQC->exponents, truncQC->numGroups);
    int32_t gotHalfAway[8];
    uint8_t gotHalfAwayExps[2];
    bfpQConfig_t *haQC = outHalfAway->quantization->qConfig;
    unpackSignExtend(outHalfAway->data, haQC->mantissaBits, 0, gotHalfAway, 8);
    memcpy(gotHalfAwayExps, haQC->exponents, haQC->numGroups);

    freeSoftmaxLayer(softmaxLayer);
    freeTensor(outHalfAway);
    freeTensor(outTrunc);
    freeTensor(in);

    TEST_ASSERT_EQUAL_INT32_ARRAY(kSmBfpCnOutCodesTrunc, gotTrunc, 8);
    TEST_ASSERT_EQUAL_UINT8_ARRAY(kSmBfpCnOutExponentsTrunc, gotTruncExps, 2);
    TEST_ASSERT_EQUAL_INT32_ARRAY(kSmBfpCnOutCodesHalfAway, gotHalfAway, 8);
    TEST_ASSERT_EQUAL_UINT8_ARRAY(kSmBfpCnOutExponentsHalfAway, gotHalfAwayExps, 2);
}

/* The saturation sub-branches and the zero-code up>=31 clause.
 * Grouped {4, 2}: g1 (up=24) saturates code -128 via the MAGNITUDE disjunct
 * (|m| > INT32_MAX >> 24), g2 (up=32) via the up>=31 disjunct; each coarse
 * block also holds a ZERO code -- g2's reaches the kernel's up>=31 clause,
 * whose absence is formal UB (0 << 32, C11 6.5.7p3). Masked shifts return
 * the correct 0 on real targets, so there is NO behavioral RED for the
 * zero clause on this preset -- the pin is behavioral-under-sanitizer (the
 * unit_test_asan and unit_test_ubsan presets both abort on the unfixed
 * kernel) and the gold vector equality is the oracle: the saturated elements
 * pack to 0 while the zero-code elements KEEP their true mass
 * exp(-x_max)/sum (nonzero codes, script-asserted), which any corrupted
 * alignment would move. */
void unitTestSoftmaxForwardBfpCoarseSaturation(void) {
    tensor_t *in = buildSmBfpWireWithCodes(
        8, (uint8_t)kSmBfpXMantissaBits, (uint8_t)kSmBfpXExponentBits, (size_t)kSmBfpCsXNumGroups,
        (size_t)kSmBfpCsXGroupSize, kSmBfpCsXCodes, kSmBfpCsXExponents);
    tensor_t *out = buildSmBfpOutputWire((uint8_t)kSmBfpOutMantissaBits);

    layerQuant_t lq;
    layerQuantInitUniform(&lq, out->quantization);
    layer_t *softmaxLayer = softmaxLayerInit(&lq);
    TEST_ASSERT_EQUAL_INT(ARITH_BFP, softmaxLayer->config->softmax->forwardMath.type);

    layerFunctions[SOFTMAX].forward(softmaxLayer, in, out, NULL);

    int32_t got[8];
    uint8_t gotExps[2];
    bfpQConfig_t *outQC = out->quantization->qConfig;
    unpackSignExtend(out->data, outQC->mantissaBits, 0, got, 8);
    memcpy(gotExps, outQC->exponents, outQC->numGroups);

    freeSoftmaxLayer(softmaxLayer);
    freeTensor(out);
    freeTensor(in);

    TEST_ASSERT_EQUAL_INT32_ARRAY(kSmBfpCsOutCodesTrunc, got, 8);
    TEST_ASSERT_EQUAL_UINT8_ARRAY(kSmBfpCsOutExponentsTrunc, gotExps, 2);
}

/* The integer forward's anchor is a BFP produced wire, so a FLOAT32-stored
 * input never reaches R-N1's staging any more: the funnel rejects float in a
 * forward into a BFP wire (the model input goes through a Quantization
 * layer). */
static void softmaxForwardBfpFloat32InputBody(void) {
    tensor_t *in = buildSoftmaxWire1D(8, quantizationInitFloat());
    tensorFillFromFloatBuffer(in, (float *)kSmBfpBXValues, kSmBfpBXValues_len);
    tensor_t *out = buildSmBfpOutputWire((uint8_t)kSmBfpBOutMantissaBits);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, out->quantization);
    layer_t *softmaxLayer = softmaxLayerInit(&lq);
    layerFunctions[SOFTMAX].forward(softmaxLayer, in, out, NULL);
}

void unitTestSoftmaxForwardBfpRejectsAFloat32Input(void) {
    ASSERT_EXITS_WITH_FAILURE(softmaxForwardBfpFloat32InputBody());
}

/* ---- Zero-group liveness of the max grid (arithmetic-bfp.md section 13) ----
 * The max compare is value-exact, but the winner's exponent becomes the
 * alignment grid. An all-zero group stores the zero state (E = 0), an
 * exponent unrelated to any data: when its 0 is the maximum (every live value
 * negative) it must not set the grid, or the live logits 6 binades lower
 * align onto 2^0 and lose every fraction bit. The grid is then the top live
 * group's (no left shifts). */
static void smZeroGroupRun(const int32_t *codes, const uint8_t *exps, double *p) {
    size_t dims[1] = {8};
    bfpScratchFixture_t in;
    bfpScratchInit(&in, 1, dims, codes, exps, 2, 4, 8, 8);
    bfpRawFixture_t raw;
    bfpRawInit(&raw, 1, dims, 1, 0);
    softmaxForwardBfpRaw(&in.tensor, BFP_SHIFT_TRUNC, NULL, &raw.tensor);
    for (size_t i = 0; i < 8; i++) {
        p[i] = ldexp((double)raw.mant[i], raw.exps[0]);
    }
}

void testSoftmaxForwardBfpAZeroGroupDoesNotSetTheMaxGrid(void) {
    const int32_t codes[8] = {0, 0, 0, 0, -10, -25, -40, -60};
    const uint8_t exps[2] = {127, 121}; /* zero state E = 0; live E = -6 */
    double p[8];
    smZeroGroupRun(codes, exps, p);
    double x[8], sum = 0.0;
    for (size_t i = 0; i < 8; i++) {
        x[i] = i < 4 ? 0.0 : ldexp((double)codes[i], -6);
        sum += exp(x[i]);
    }
    for (size_t i = 0; i < 8; i++) {
        TEST_ASSERT_TRUE(fabs(exp(x[i]) / sum - p[i]) <= 3e-3);
    }
    /* the zero group AFTER the live one: the same values (order-free) */
    const int32_t swapped[8] = {-10, -25, -40, -60, 0, 0, 0, 0};
    const uint8_t swappedExps[2] = {121, 127};
    double q[8];
    smZeroGroupRun(swapped, swappedExps, q);
    for (size_t i = 0; i < 4; i++) {
        TEST_ASSERT_TRUE(p[i + 4] == q[i]);
        TEST_ASSERT_TRUE(p[i] == q[i + 4]);
    }
}

/* ---- Integer VJP of the standalone Softmax backward (arithmetic-bfp.md section 14) ----
 * dx_i = p_i (g_i - d), d = sum_j p_j g_j, in integers. The reference below
 * is written from the documented definition in int64: p_i = the integer
 * forward's raw (Q30, softmaxForwardBfpRaw), p'_i = p_i >> 15 half away; E_top
 * = the max exponent over g's NONZERO codes; G = the guard of n + 1 terms of
 * 17-bit x m_g-bit products; E_d = E_top - 15 + G; d = sum of p'_j g_j aligned
 * from E_gj - 15 to E_d (left exact, right half away); D_i = g_i aligned to E_d
 * minus d; per raw target group the two factors are reduced to 15 bits (s_p,
 * s_D = bitlen(group max) - 15, half away) and multiplied; raw exponent =
 * E_d + s_D + s_p - 30. */
static int smBitLen(uint64_t v) {
    int b = 0;
    while (v != 0) {
        b++;
        v >>= 1;
    }
    return b;
}

static int64_t smShrHalfAway(int64_t v, int k) {
    if (k <= 0) {
        return v;
    }
    int64_t mag = v < 0 ? -v : v;
    int64_t r = (mag + ((int64_t)1 << (k - 1))) >> k;
    return v < 0 ? -r : r;
}

static int64_t smAlign(int64_t v, int k) {
    if (v == 0) {
        return 0;
    }
    if (k <= 0) {
        return v * ((int64_t)1 << -k);
    }
    return k >= 62 ? 0 : smShrHalfAway(v, k);
}

static int smGuard(size_t n, unsigned ma, unsigned mb) {
    double total = ldexp((double)n, (int)(ma + mb - 2u));
    double room = (double)INT32_MAX - (double)n - 1.0;
    for (int g = -30; g <= 31; g++) {
        if (ldexp(total, -g) <= room) {
            return g;
        }
    }
    return 99;
}

static void refSoftmaxVjpRaw(const int32_t *pQ30, const int32_t *g, const int *eG, size_t n,
                             uint8_t mg, size_t rawGroupSize, int32_t *mant, int16_t *rawE) {
    size_t gsz = rawGroupSize == 0 ? n : rawGroupSize;
    int top = INT32_MIN;
    for (size_t i = 0; i < n; i++) {
        if (g[i] != 0 && eG[i] > top) {
            top = eG[i];
        }
    }
    if (top == INT32_MIN) {
        for (size_t i = 0; i < n; i++) {
            mant[i] = 0;
        }
        for (size_t t = 0; t < n / gsz; t++) {
            rawE[t] = 0;
        }
        return;
    }
    int eD = top - 15 + smGuard(n + 1, 17, mg);
    int64_t d = 0;
    for (size_t i = 0; i < n; i++) {
        d += smAlign(smShrHalfAway(pQ30[i], 15) * g[i], eD - (eG[i] - 15));
    }
    for (size_t t = 0; t < n / gsz; t++) {
        uint64_t mp = 0, md = 0;
        for (size_t i = t * gsz; i < (t + 1) * gsz; i++) {
            int64_t D = smAlign(g[i], eD - eG[i]) - d;
            TEST_ASSERT_TRUE(D >= INT32_MIN && D <= INT32_MAX);
            uint64_t a = (uint64_t)(D < 0 ? -D : D);
            md = a > md ? a : md;
            mp = (uint64_t)pQ30[i] > mp ? (uint64_t)pQ30[i] : mp;
        }
        if (mp == 0 || md == 0) {
            rawE[t] = 0;
            for (size_t i = t * gsz; i < (t + 1) * gsz; i++) {
                mant[i] = 0;
            }
            continue;
        }
        int sp = smBitLen(mp) > 15 ? smBitLen(mp) - 15 : 0;
        int sD = smBitLen(md) > 15 ? smBitLen(md) - 15 : 0;
        rawE[t] = (int16_t)(eD + sD + sp - 30);
        for (size_t i = t * gsz; i < (t + 1) * gsz; i++) {
            int64_t D = smAlign(g[i], eD - eG[i]) - d;
            int64_t prod = smShrHalfAway(pQ30[i], sp) * smShrHalfAway(D, sD);
            TEST_ASSERT_TRUE(prod >= INT32_MIN && prod <= INT32_MAX);
            mant[i] = (int32_t)prod;
        }
    }
}

/* Runs softmaxBackward (ARITH_BFP) on x = SM-A's logits and a grouped dLds,
 * into a propLoss wire of the given geometry (FLOAT32 when pm == 0), and
 * compares with the reference raw (re-blocked by bfpRefReblockRaw for a BFP
 * wire, dequantized ldexpf((float)mant, E) for FLOAT32). Also bounds the
 * values against the float64 VJP of the same p. */
static void smVjpCase(const int32_t *gCodes, const uint8_t *gExps, size_t gGroups, size_t gGs,
                      uint8_t mg, uint8_t pm, size_t pGroups, size_t pGs) {
    tensor_t *in = buildSmBfpAInput();
    tensor_t *loss = buildSmBfpWireWithCodes(8, mg, 8, gGroups, gGs, gCodes, gExps);
    quantization_t *anchor = quantizationInitBfpGrouped(8, 8, HALF_AWAY, 2, 4);
    tensor_t *propLoss;
    if (pm == 0) {
        size_t *dims = reserveMemory(sizeof(size_t));
        dims[0] = 8;
        size_t *order = reserveMemory(sizeof(size_t));
        setOrderOfDimsForNewTensor(1, order);
        shape_t *shape = reserveMemory(sizeof(shape_t));
        setShape(shape, dims, 1, order);
        propLoss = initTensor(shape, quantizationInitFloat(), NULL);
    } else {
        int32_t zeros[8] = {0};
        uint8_t zexp[8] = {127, 127, 127, 127, 127, 127, 127, 127};
        propLoss = buildSmBfpWireWithCodes(8, pm, 8, pGroups, pGs, zeros, zexp);
    }
    layerQuant_t lq;
    layerQuantInitUniform(&lq, anchor);
    layer_t *layer = softmaxLayerInit(&lq);
    layerFunctions[SOFTMAX].backward(layer, in, loss, propLoss, NULL);

    /* reference */
    size_t dims[1] = {8};
    bfpScratchFixture_t xs;
    bfpScratchInit(&xs, 1, dims, kSmBfpXCodes, kSmBfpXExponents, (size_t)kSmBfpXNumGroups,
                   (size_t)kSmBfpXGroupSize, (uint8_t)kSmBfpXMantissaBits, 8);
    bfpRawFixture_t pr;
    bfpRawInit(&pr, 1, dims, 1, 0);
    softmaxForwardBfpRaw(&xs.tensor, BFP_SHIFT_TRUNC, NULL, &pr.tensor);
    TEST_ASSERT_EQUAL_INT16(-30, pr.exps[0]);
    int eG[8];
    for (size_t i = 0; i < 8; i++) {
        eG[i] = (int)gExps[gGs == 0 ? 0 : i / gGs] - 127;
    }
    size_t rawGs = pm == 0 ? 0 : pGs;
    int32_t mant[8];
    int16_t rawE[8];
    refSoftmaxVjpRaw(pr.mant, gCodes, eG, 8, mg, rawGs, mant, rawE);
    double dot = 0.0;
    for (size_t i = 0; i < 8; i++) {
        dot += ldexp((double)pr.mant[i], -30) * ldexp((double)gCodes[i], eG[i]);
    }
    if (pm == 0) {
        const float *got = (const float *)propLoss->data;
        for (size_t i = 0; i < 8; i++) {
            TEST_ASSERT_EQUAL_FLOAT(ldexpf((float)mant[i], rawE[0]), got[i]);
            double want = ldexp((double)pr.mant[i], -30) * (ldexp((double)gCodes[i], eG[i]) - dot);
            TEST_ASSERT_TRUE(fabs(want - (double)got[i]) <= ldexp(1.0, rawE[0] + 17));
        }
    } else {
        int32_t codes[8], refCodes[8];
        uint8_t refStored[8];
        bfpRefReblockRaw(mant, rawE, 8, pGs, pm, 8, NULL, refCodes, refStored);
        unpackSignExtend(propLoss->data, pm, 0, codes, 8);
        TEST_ASSERT_EQUAL_INT32_ARRAY(refCodes, codes, 8);
        TEST_ASSERT_EQUAL_UINT8_ARRAY(
            refStored, ((bfpQConfig_t *)propLoss->quantization->qConfig)->exponents, pGroups);
    }
    freeSoftmaxLayer(layer);
    freeQuantization(anchor);
    freeTensor(propLoss);
    freeTensor(loss);
    freeTensor(in);
}

void testSoftmaxBackwardBfpIsTheIntegerVjp(void) {
    const int32_t g8[8] = {40, -25, 60, 10, -80, 33, -5, 90};
    const uint8_t gExps[2] = {119, 112};    /* two groups 7 binades apart */
    smVjpCase(g8, gExps, 2, 4, 8, 0, 1, 0); /* into FLOAT32: the {1, 0} raw */
    smVjpCase(g8, gExps, 2, 4, 8, 8, 2, 4); /* into the grouped m 8 wire */
    smVjpCase(g8, gExps, 2, 4, 8, 6, 1, 0); /* per-tensor m 6 wire */
    const int32_t g16[8] = {-32768, 12345, 32767, -1, 0, 20000, -30000, 7};
    smVjpCase(g16, gExps, 2, 4, 16, 0, 1, 0);  /* m 16: the 15-bit reductions round */
    smVjpCase(g16, gExps, 2, 4, 16, 16, 4, 2); /* into m 16 groups of 2 */
    const int32_t z[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    smVjpCase(z, gExps, 2, 4, 8, 0, 1, 0); /* a zero gradient is dx = 0 */
}

/* ---- BFP epic PR6 Task 5: native ARITH_BFP backward (P6-6) ----
 *
 * ONE funnel op: OUT_WRITE of dx into the propLoss wire, anchored on
 * propLossQ. The kernel recomputes s from the LOGITS via the forward
 * pipeline (same knob), dequantizes dLds exactly, dots in float32 index
 * order, and emits raw = s * (dLds - dot); the epilogue packs at propLossQ.
 * Gold: kSmBfpBwd* (generate_expected_bfp_softmax.py mirrors the kernel
 * statement for statement). */

/* The primary backward oracle: x = SM-A's logits, dLds a per-tensor {1, 0}
 * m=8/e=8 wire on its OWN grid with NON-uniform values (script-asserted
 * dot != 0, so the -dot term is load-bearing -- the uniform-lossGrad
 * lesson), dx packed at the grouped {2, 4} m=8 propLossQ. Knob TRUNC. */
void unitTestSoftmaxBackwardBfpNative(void) {
    tensor_t *in = buildSmBfpAInput();
    tensor_t *loss =
        buildSmBfpWireWithCodes(8, (uint8_t)kSmBfpXMantissaBits, (uint8_t)kSmBfpXExponentBits, 1, 0,
                                kSmBfpBwdDLdsCodes, kSmBfpBwdDLdsExponents);
    tensor_t *propLoss = buildSmBfpOutputWire((uint8_t)kSmBfpOutMantissaBits);

    layerQuant_t lq;
    layerQuantInitUniform(&lq, propLoss->quantization);
    layer_t *softmaxLayer = softmaxLayerInit(&lq);
    /* Derived through the ordinary config path -- pins that the flip holds. */
    TEST_ASSERT_EQUAL_INT(ARITH_BFP, softmaxLayer->config->softmax->propLossMath.type);

    layerFunctions[SOFTMAX].backward(softmaxLayer, in, loss, propLoss, NULL);

    int32_t got[8];
    uint8_t gotExps[2];
    bfpQConfig_t *plQC = propLoss->quantization->qConfig;
    unpackSignExtend(propLoss->data, plQC->mantissaBits, 0, got, 8);
    memcpy(gotExps, plQC->exponents, plQC->numGroups);

    freeSoftmaxLayer(softmaxLayer);
    freeTensor(propLoss);
    freeTensor(loss);
    freeTensor(in);

    TEST_ASSERT_EQUAL_INT32_ARRAY(kSmBfpBwdOutCodes, got, 8);
    TEST_ASSERT_EQUAL_UINT8_ARRAY(kSmBfpBwdOutExponents, gotExps, 2);
}

/* The loss-side .bfpStage entry: a FLOAT32-stored dLds is staged per-tensor
 * at the ANCHOR widths (propLossQ, m=8/e=8) with the op's storage-derived
 * rounding. The generator asserts the staging is LOSSY (skipping it moves
 * the packed wire) and that this gold differs from the native one, so the
 * test pins the staging step itself, not just the funnel plumbing. */
void unitTestSoftmaxBackwardBfpStagedLoss(void) {
    tensor_t *in = buildSmBfpAInput();
    tensor_t *loss = buildSoftmaxWire1D(8, quantizationInitFloat());
    tensorFillFromFloatBuffer(loss, (float *)kSmBfpBwdStagedDLdsValues,
                              kSmBfpBwdStagedDLdsValues_len);
    tensor_t *propLoss = buildSmBfpOutputWire((uint8_t)kSmBfpOutMantissaBits);

    layerQuant_t lq;
    layerQuantInitUniform(&lq, propLoss->quantization);
    layer_t *softmaxLayer = softmaxLayerInit(&lq);
    TEST_ASSERT_EQUAL_INT(ARITH_BFP, softmaxLayer->config->softmax->propLossMath.type);

    layerFunctions[SOFTMAX].backward(softmaxLayer, in, loss, propLoss, NULL);

    int32_t got[8];
    uint8_t gotExps[2];
    bfpQConfig_t *plQC = propLoss->quantization->qConfig;
    unpackSignExtend(propLoss->data, plQC->mantissaBits, 0, got, 8);
    memcpy(gotExps, plQC->exponents, plQC->numGroups);

    freeSoftmaxLayer(softmaxLayer);
    freeTensor(propLoss);
    freeTensor(loss);
    freeTensor(in);

    TEST_ASSERT_EQUAL_INT32_ARRAY(kSmBfpBwdStagedOutCodes, got, 8);
    TEST_ASSERT_EQUAL_UINT8_ARRAY(kSmBfpBwdStagedOutExponents, gotExps, 2);
}

/* The BFP arm's walks run x's flat count over the loss and the raw out, and a per-tensor {1, 0}
 * grid matches any count, so only the entry count gate catches a short wire: without it the walk
 * reads or writes past its scratch. */
static void assertSoftmaxBackwardBfpRejectsShortWire(bool shortLoss) {
    static const int32_t xCodes[8] = {10, 20, -30, 40, 5, -6, 7, 8};
    static const int32_t lossCodes[4] = {1, 2, 3, -4};
    static const uint8_t perTensorExp[1] = {127}; /* E = 0 */
    tensor_t *in = buildSmBfpWireWithCodes(
        8, (uint8_t)kSmBfpXMantissaBits, (uint8_t)kSmBfpXExponentBits, 1, 0, xCodes, perTensorExp);
    tensor_t *loss = buildSmBfpWireWithCodes(shortLoss ? 4 : 8, (uint8_t)kSmBfpXMantissaBits,
                                             (uint8_t)kSmBfpXExponentBits, 1, 0,
                                             shortLoss ? lossCodes : xCodes, perTensorExp);
    tensor_t *propLoss = shortLoss ? buildSmBfpOutputWire((uint8_t)kSmBfpOutMantissaBits)
                                   : buildSmBfpWireWithCodes(4, (uint8_t)kSmBfpOutMantissaBits,
                                                             (uint8_t)kSmBfpOutExponentBits, 1, 0,
                                                             lossCodes, perTensorExp);

    layerQuant_t lq;
    layerQuantInitUniform(&lq, propLoss->quantization);
    layer_t *softmaxLayer = softmaxLayerInit(&lq);

    ASSERT_EXITS_WITH_OUTPUT(
        1,
        shortLoss ? "Softmax backward BFP: loss holds 4 elements"
                  : "Softmax backward BFP: propLoss holds 4 elements",
        layerFunctions[SOFTMAX].backward(softmaxLayer, in, loss, propLoss, NULL));

    freeSoftmaxLayer(softmaxLayer);
    freeTensor(propLoss);
    freeTensor(loss);
    freeTensor(in);
}

void testSoftmaxBackwardBfpRejectsCountMismatchLoss(void) {
    assertSoftmaxBackwardBfpRejectsShortWire(true);
}

void testSoftmaxBackwardBfpRejectsCountMismatchPropLoss(void) {
    assertSoftmaxBackwardBfpRejectsShortWire(false);
}

/* Softmax has no param grads, so a NULL propLoss under ARITH_BFP runs no op; the input and loss
 * wires come back untouched. */
void unitTestSoftmaxBackwardBfpNullPropLossIsNoOp(void) {
    quantization_t *bfpQ = quantizationInitBfp(8, 8, HALF_AWAY);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, bfpQ);
    layer_t *softmaxLayer = softmaxLayerInit(&lq);

    tensor_t *in = buildSmBfpAInput();
    tensor_t *loss =
        buildSmBfpWireWithCodes(8, (uint8_t)kSmBfpXMantissaBits, (uint8_t)kSmBfpXExponentBits, 1, 0,
                                kSmBfpBwdDLdsCodes, kSmBfpBwdDLdsExponents);

    layerFunctions[SOFTMAX].backward(softmaxLayer, in, loss, NULL, NULL);

    int32_t gotIn[8];
    int32_t gotLoss[8];
    unpackSignExtend(in->data, (uint8_t)kSmBfpXMantissaBits, 0, gotIn, 8);
    unpackSignExtend(loss->data, (uint8_t)kSmBfpXMantissaBits, 0, gotLoss, 8);

    freeTensor(loss);
    freeTensor(in);
    freeSoftmaxLayer(softmaxLayer);
    freeQuantization(bfpQ);

    TEST_ASSERT_EQUAL_INT32_ARRAY(kSmBfpXCodes, gotIn, 8);
    TEST_ASSERT_EQUAL_INT32_ARRAY(kSmBfpBwdDLdsCodes, gotLoss, 8);
}

/* Per-arm guard pins (restoring the coverage the deleted blanket-guard
 * test carried): a BFP wire under DECLARED FLOAT32 math must
 * die at the arm's bfpRequireNoBfpWire, on every position -- the FLOAT32
 * arm raw-casts all three wires to float* (a ~4x heap over-read on
 * input/loss, an over-write into the packed propLoss buffer), so a missing
 * guard is silent memory corruption, not garbage values. */
void testSoftmaxBackwardFloatArmRejectsBfpWire(void) {
    quantization_t *floatQ = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    layer_t *softmaxLayer = softmaxLayerInit(&lq);
    TEST_ASSERT_EQUAL_INT(ARITH_FLOAT32, softmaxLayer->config->softmax->propLossMath.type);

    /* propLoss BFP: the DESTINATION of the raw float* writes -- 6 packed
     * bytes receiving 24 bytes of float. */
    tensor_t *input = buildSoftmaxWire1D(6, quantizationInitFloat());
    tensor_t *loss = buildSoftmaxWire1D(6, quantizationInitFloat());
    tensor_t *bfpPropLoss = buildSoftmaxWire1D(6, quantizationInitBfp(8, 8, HALF_AWAY));
    ASSERT_EXITS_WITH_FAILURE(
        layerFunctions[SOFTMAX].backward(softmaxLayer, input, loss, bfpPropLoss, NULL));

    /* input BFP: the logits the recompute reads. */
    tensor_t *bfpInput = buildSoftmaxWire1D(6, quantizationInitBfp(8, 8, HALF_AWAY));
    tensor_t *propLoss = buildSoftmaxWire1D(6, quantizationInitFloat());
    ASSERT_EXITS_WITH_FAILURE(
        layerFunctions[SOFTMAX].backward(softmaxLayer, bfpInput, loss, propLoss, NULL));

    /* loss BFP: the incoming gradient. */
    tensor_t *bfpLoss = buildSoftmaxWire1D(6, quantizationInitBfp(8, 8, HALF_AWAY));
    ASSERT_EXITS_WITH_FAILURE(
        layerFunctions[SOFTMAX].backward(softmaxLayer, input, bfpLoss, propLoss, NULL));

    freeTensor(bfpLoss);
    freeTensor(propLoss);
    freeTensor(bfpInput);
    freeTensor(bfpPropLoss);
    freeTensor(loss);
    freeTensor(input);
    freeSoftmaxLayer(softmaxLayer);
    freeQuantization(floatQ);
}

/* The SYM arm's guards -- never exercised before this pin. These are NOT
 * memory-safety guards: convertTensor's BFP->FLOAT32 cell exists, so the
 * arm would silently "work". They are the outside-funnel twin of the
 * funnel's PR2-Decision-11 deny (legal BFP-storage arithmetics are FLOAT32
 * fake-quant and BFP native only), so the pin is on POLICY. propLossMath
 * is overridden after construction to reach the SYM arm with FLOAT32 wires. */
void testSoftmaxBackwardSymArmRejectsBfpWire(void) {
    quantization_t *floatQ = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    layer_t *softmaxLayer = softmaxLayerInit(&lq);
    softmaxLayer->config->softmax->propLossMath =
        (arithmetic_t){.type = ARITH_SYM_INT32, .roundingMode = HALF_AWAY};

    tensor_t *input = buildSoftmaxWire1D(6, quantizationInitFloat());
    tensor_t *loss = buildSoftmaxWire1D(6, quantizationInitFloat());
    tensor_t *bfpPropLoss = buildSoftmaxWire1D(6, quantizationInitBfp(8, 8, HALF_AWAY));
    ASSERT_EXITS_WITH_FAILURE(
        layerFunctions[SOFTMAX].backward(softmaxLayer, input, loss, bfpPropLoss, NULL));

    tensor_t *bfpInput = buildSoftmaxWire1D(6, quantizationInitBfp(8, 8, HALF_AWAY));
    tensor_t *propLoss = buildSoftmaxWire1D(6, quantizationInitFloat());
    ASSERT_EXITS_WITH_FAILURE(
        layerFunctions[SOFTMAX].backward(softmaxLayer, bfpInput, loss, propLoss, NULL));

    tensor_t *bfpLoss = buildSoftmaxWire1D(6, quantizationInitBfp(8, 8, HALF_AWAY));
    ASSERT_EXITS_WITH_FAILURE(
        layerFunctions[SOFTMAX].backward(softmaxLayer, input, bfpLoss, propLoss, NULL));

    freeTensor(bfpLoss);
    freeTensor(propLoss);
    freeTensor(bfpInput);
    freeTensor(bfpPropLoss);
    freeTensor(loss);
    freeTensor(input);
    freeSoftmaxLayer(softmaxLayer);
    freeQuantization(floatQ);
}

/* ---- #152: the BFP arms stay single-row ----
 *
 * The native BFP pipeline runs ONE max/alignment grid and ONE partition sum
 * over the whole wire, so a multi-row BFP call must fail fast (per-row BFP is
 * out of scope, #152) while a single row -- rank 1 [N] or rank 2 [1, N] --
 * runs bit-identically to the rank-1 gold. */

/* Re-views a rank-1 fixture wire as [d0, d1] over the same storage (d0 * d1
 * must equal its element count). The dims/order blocks are swapped for
 * reserveMemory'd rank-2 ones, so freeTensor's cascade stays valid. */
static void softmaxWireAs2D(tensor_t *t, size_t d0, size_t d1) {
    freeReservedMemory(t->shape->dimensions);
    freeReservedMemory(t->shape->orderOfDimensions);
    size_t *dims = reserveMemory(2 * sizeof(size_t));
    dims[0] = d0;
    dims[1] = d1;
    size_t *order = reserveMemory(2 * sizeof(size_t));
    setOrderOfDimsForNewTensor(2, order);
    setShape(t->shape, dims, 2, order);
}

void testSoftmaxForwardBfpRejectsMultiRow(void) {
    tensor_t *in = buildSmBfpAInput();
    tensor_t *out = buildSmBfpOutputWire((uint8_t)kSmBfpOutMantissaBits);
    softmaxWireAs2D(in, 2, 4);
    softmaxWireAs2D(out, 2, 4);

    layerQuant_t lq;
    layerQuantInitUniform(&lq, out->quantization);
    layer_t *softmaxLayer = softmaxLayerInit(&lq);
    TEST_ASSERT_EQUAL_INT(ARITH_BFP, softmaxLayer->config->softmax->forwardMath.type);

    ASSERT_EXITS_WITH_FAILURE(layerFunctions[SOFTMAX].forward(softmaxLayer, in, out, NULL));

    freeSoftmaxLayer(softmaxLayer);
    freeTensor(out);
    freeTensor(in);
}

void testSoftmaxBackwardBfpRejectsMultiRow(void) {
    tensor_t *in = buildSmBfpAInput();
    tensor_t *loss =
        buildSmBfpWireWithCodes(8, (uint8_t)kSmBfpXMantissaBits, (uint8_t)kSmBfpXExponentBits, 1, 0,
                                kSmBfpBwdDLdsCodes, kSmBfpBwdDLdsExponents);
    tensor_t *propLoss = buildSmBfpOutputWire((uint8_t)kSmBfpOutMantissaBits);
    softmaxWireAs2D(in, 2, 4);
    softmaxWireAs2D(loss, 2, 4);
    softmaxWireAs2D(propLoss, 2, 4);

    layerQuant_t lq;
    layerQuantInitUniform(&lq, propLoss->quantization);
    layer_t *softmaxLayer = softmaxLayerInit(&lq);
    TEST_ASSERT_EQUAL_INT(ARITH_BFP, softmaxLayer->config->softmax->propLossMath.type);

    ASSERT_EXITS_WITH_FAILURE(
        layerFunctions[SOFTMAX].backward(softmaxLayer, in, loss, propLoss, NULL));

    freeSoftmaxLayer(softmaxLayer);
    freeTensor(propLoss);
    freeTensor(loss);
    freeTensor(in);
}

/* A rank-2 SINGLE row [1, 8] is still one row: the native forward must emit
 * exactly the rank-1 TRUNC gold. Pins that the guard keys on the row count,
 * not on the rank (the HAR BFP trainer feeds its softmax [1, 6]). */
void unitTestSoftmaxForwardBfpSingleRowRank2MatchesRank1(void) {
    tensor_t *in = buildSmBfpAInput();
    tensor_t *out = buildSmBfpOutputWire((uint8_t)kSmBfpOutMantissaBits);
    softmaxWireAs2D(in, 1, 8);
    softmaxWireAs2D(out, 1, 8);

    layerQuant_t lq;
    layerQuantInitUniform(&lq, out->quantization);
    layer_t *softmaxLayer = softmaxLayerInit(&lq);
    TEST_ASSERT_EQUAL_INT(ARITH_BFP, softmaxLayer->config->softmax->forwardMath.type);

    layerFunctions[SOFTMAX].forward(softmaxLayer, in, out, NULL);

    int32_t got[8];
    uint8_t gotExps[2];
    bfpQConfig_t *outQC = out->quantization->qConfig;
    unpackSignExtend(out->data, outQC->mantissaBits, 0, got, 8);
    memcpy(gotExps, outQC->exponents, outQC->numGroups);

    freeSoftmaxLayer(softmaxLayer);
    freeTensor(out);
    freeTensor(in);

    TEST_ASSERT_EQUAL_INT32_ARRAY(kSmBfpOutCodesTrunc, got, 8);
    TEST_ASSERT_EQUAL_UINT8_ARRAY(kSmBfpOutExponentsTrunc, gotExps, 2);
}

/* Backward twin: [1, 8] logits/loss/propLoss reproduce the rank-1 native
 * backward gold (unitTestSoftmaxBackwardBfpNative's fixture). */
void unitTestSoftmaxBackwardBfpSingleRowRank2MatchesRank1(void) {
    tensor_t *in = buildSmBfpAInput();
    tensor_t *loss =
        buildSmBfpWireWithCodes(8, (uint8_t)kSmBfpXMantissaBits, (uint8_t)kSmBfpXExponentBits, 1, 0,
                                kSmBfpBwdDLdsCodes, kSmBfpBwdDLdsExponents);
    tensor_t *propLoss = buildSmBfpOutputWire((uint8_t)kSmBfpOutMantissaBits);
    softmaxWireAs2D(in, 1, 8);
    softmaxWireAs2D(loss, 1, 8);
    softmaxWireAs2D(propLoss, 1, 8);

    layerQuant_t lq;
    layerQuantInitUniform(&lq, propLoss->quantization);
    layer_t *softmaxLayer = softmaxLayerInit(&lq);
    TEST_ASSERT_EQUAL_INT(ARITH_BFP, softmaxLayer->config->softmax->propLossMath.type);

    layerFunctions[SOFTMAX].backward(softmaxLayer, in, loss, propLoss, NULL);

    int32_t got[8];
    uint8_t gotExps[2];
    bfpQConfig_t *plQC = propLoss->quantization->qConfig;
    unpackSignExtend(propLoss->data, plQC->mantissaBits, 0, got, 8);
    memcpy(gotExps, plQC->exponents, plQC->numGroups);

    freeSoftmaxLayer(softmaxLayer);
    freeTensor(propLoss);
    freeTensor(loss);
    freeTensor(in);

    TEST_ASSERT_EQUAL_INT32_ARRAY(kSmBfpBwdOutCodes, got, 8);
    TEST_ASSERT_EQUAL_UINT8_ARRAY(kSmBfpBwdOutExponents, gotExps, 2);
}

/* ---- keyed draws: the BFP pack, the BFP shifts and the SYM dx convert ---- */

/* The states from the Python mirror, tags as numbers (FORWARD 4, BACKWARD 5,
 * OP 7, OUT 10, CONVERT 12, SOFTMAX_SHIFT 15):
 *   uv run python -c "from examples._shared.keyed_rng import fold, key_from_seed as kfs,
 *   open_stream as o; print(hex(o(fold(fold(fold(kfs(0x5f01), 4, 0), 7, 0), 10, 0))),
 *   hex(o(fold(fold(kfs(0x5f02), 4, 0), 15, 0))), hex(o(fold(fold(kfs(0x5f03), 5, 0), 12, 0))))" */
#define SM_KEYED_PACK_SEED 0x5f01u
#define SM_KEYED_PACK_OUT_STATE 0x9e2670f7u
#define SM_KEYED_SHIFT_SEED 0x5f02u
#define SM_KEYED_SHIFT_STATE 0x0ce9eb21u
#define SM_KEYED_CONVERT_SEED 0x5f03u
#define SM_KEYED_CONVERT_STATE 0x67798201u
#define SM_KEYED_N 16
/* One per-tensor block at stored exponent 110: x = m * 2^-17, so the work grid
 * 2^-14 sits 3 bits above the storage grid and every element's alignment
 * shift is a 3-bit rounded shift. */
#define SM_KEYED_EXPONENT 110
#define SM_KEYED_EMAX (-17)

static const int32_t kSmKeyedCodes[SM_KEYED_N] = {12001, -3407,  25603, 801,   -17005, 9999,
                                                  30017, -22221, 4711,  18183, -8191,  27001,
                                                  1234,  -29999, 15555, 6006};

static tensor_t *buildSmKeyedInput(void) {
    return buildSmBfpWireWithCodes(SM_KEYED_N, 16, 8, 1, 0, kSmKeyedCodes,
                                   (uint8_t[]){SM_KEYED_EXPONENT});
}

typedef struct {
    layer_t *layer;
    tensor_t *input;
    tensor_t *loss; /* backward runs only */
} smKeyedFixture_t;

/* A keyedRun_t: one BFP forward into a fresh per-tensor 8-bit BFP output whose
 * pack rounds SR (stochastic) or half away; out = the codes, then the
 * exponent. */
static size_t smBfpPackRun(void *ctx, uint64_t seed, bool stochastic,
                           uint8_t out[KEYED_DRAW_MAX_BYTES]) {
    smKeyedFixture_t *f = ctx;
    const int32_t zeros[SM_KEYED_N] = {0};
    tensor_t *output = buildSmBfpWireWithCodes(SM_KEYED_N, 8, 8, 1, 0, zeros, (uint8_t[]){127});
    f->layer->config->softmax->forwardMath.roundingMode = stochastic ? SR_HALF_AWAY : HALF_AWAY;
    const layerExec_t exec = {.key = rngKeyFromSeed(seed)};

    layerFunctions[SOFTMAX].forward(f->layer, f->input, output, &exec);

    size_t n = calcBytesPerTensor(output);
    memcpy(out, output->data, n);
    out[n] = ((bfpQConfig_t *)output->quantization->qConfig)->exponents[0];
    freeTensor(output);
    return n + 1;
}

/* The BFP forward re-blocks its integer raw softmax into the BFP output in the
 * OUT_WRITE epilogue of its forward op (OP 0 under FORWARD, the [BFP_RAW][BFP]
 * cell): 16 codes, each rounded SR by its own draw. */
void testSoftmaxBfpSrPackIsAPureFunctionOfItsForwardOpKey(void) {
    tensor_t *input = buildSmKeyedInput();
    quantization_t *wireQ = quantizationInitBfp(8, 8, HALF_AWAY);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, wireQ);
    smKeyedFixture_t f = {.layer = softmaxLayerInit(&lq), .input = input};
    uint8_t bytes[KEYED_DRAW_MAX_BYTES];

    keyedCellInstall(BFP_RAW, BFP);
    smBfpPackRun(&f, SM_KEYED_PACK_SEED, true, bytes);
    keyedCellRestore();
    assertKeyedCellSawOneStream(keyedOpOutState(SM_KEYED_PACK_SEED, RNG_TAG_FORWARD, 0u),
                                SM_KEYED_PACK_OUT_STATE);
    assertKeyedRunIsPure(smBfpPackRun, &f, SM_KEYED_PACK_SEED);

    freeSoftmaxLayer(f.layer);
    freeQuantization(wireQ);
    freeTensor(input);
}

/* The forward softmax of the fixture (one block, sigma < 0) rebuilt from the
 * public shift primitives on `shift`: the argmax's shift, then per element its
 * alignment shift and the exp core's shift, in that order; then the integer
 * normalisation by its definition (smRawRefNormalise) and the loss-facing
 * dequant of the -30 raw. */
static void smRawRefNormalise(const int64_t *qe, size_t n, int32_t *mant);
static void smReferenceUnderSrShifts(rngStream_t *shift, float s[SM_KEYED_N]) {
    const int32_t sigma = SM_KEYED_EMAX + BFP_SOFTMAX_EXP_FRAC_BITS;
    TEST_ASSERT_TRUE(sigma < 0);
    const uint32_t down = (uint32_t)(-sigma);
    int32_t mMax = kSmKeyedCodes[0];
    for (size_t i = 1; i < SM_KEYED_N; i++) {
        if (kSmKeyedCodes[i] > mMax) {
            mMax = kSmKeyedCodes[i];
        }
    }
    const int32_t mMaxW = bfpShiftRightRounded(mMax, down, BFP_SHIFT_SR, shift);
    int64_t qe[SM_KEYED_N];
    for (size_t i = 0; i < SM_KEYED_N; i++) {
        int32_t qT = bfpShiftRightRounded(kSmKeyedCodes[i], down, BFP_SHIFT_SR, shift) - mMaxW;
        if (qT > 0) {
            qT = 0;
        }
        qe[i] = bfpIExpQ(qT, BFP_SHIFT_SR, shift);
    }
    int32_t mant[SM_KEYED_N];
    smRawRefNormalise(qe, SM_KEYED_N, mant);
    for (size_t i = 0; i < SM_KEYED_N; i++) {
        s[i] = ldexpf((float)mant[i], -30);
    }
}

/* A keyedRun_t: one BFP forward into a FLOAT32 output (the dequantized raw
 * softmax) with SR shifts (stochastic) or truncating ones; out = the 16
 * floats. */
static size_t smBfpShiftRun(void *ctx, uint64_t seed, bool stochastic,
                            uint8_t out[KEYED_DRAW_MAX_BYTES]) {
    smKeyedFixture_t *f = ctx;
    tensor_t *output = buildSoftmaxWire1D(SM_KEYED_N, quantizationInitFloat());
    softmaxSetBfpExpShiftRounding(f->layer, stochastic ? BFP_SHIFT_SR : BFP_SHIFT_TRUNC);
    const layerExec_t exec = {.key = rngKeyFromSeed(seed)};

    layerFunctions[SOFTMAX].forward(f->layer, f->input, output, &exec);

    memcpy(out, output->data, SM_KEYED_N * sizeof(float));
    freeTensor(output);
    return SM_KEYED_N * sizeof(float);
}

/* Under SR shifts the BFP forward draws every shift from the SOFTMAX_SHIFT
 * stream of the FORWARD phase: its softmax equals the one rebuilt from the
 * public shift primitives on that stream, and it is a pure function of the
 * layer key. */
void testSoftmaxBfpSrShiftsDrawFromTheForwardShiftStream(void) {
    tensor_t *input = buildSmKeyedInput();
    quantization_t *wireQ = quantizationInitBfp(16, 8, HALF_AWAY);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, wireQ);
    smKeyedFixture_t f = {.layer = softmaxLayerInit(&lq), .input = input};
    uint8_t bytes[KEYED_DRAW_MAX_BYTES];
    float got[SM_KEYED_N];

    smBfpShiftRun(&f, SM_KEYED_SHIFT_SEED, true, bytes);
    memcpy(got, bytes, sizeof(got));

    rngStream_t s = keyedPurposeStream(SM_KEYED_SHIFT_SEED, RNG_TAG_FORWARD, RNG_TAG_SOFTMAX_SHIFT);
    TEST_ASSERT_EQUAL_HEX32(SM_KEYED_SHIFT_STATE, s.state);
    float expected[SM_KEYED_N];
    smReferenceUnderSrShifts(&s, expected);
    TEST_ASSERT_EQUAL_MEMORY_MESSAGE(expected, got, sizeof(got),
                                     "the forward's shifts are the shift stream's");
    assertKeyedRunIsPure(smBfpShiftRun, &f, SM_KEYED_SHIFT_SEED);

    freeSoftmaxLayer(f.layer);
    freeQuantization(wireQ);
    freeTensor(input);
}

/* A keyedRun_t: one SYM backward into a fresh 8-bit SYM_INT32 dx that rounds
 * SR (stochastic) or half away; out = the codes, then the scale. */
static size_t smSymBackwardRun(void *ctx, uint64_t seed, bool stochastic,
                               uint8_t out[KEYED_DRAW_MAX_BYTES]) {
    smKeyedFixture_t *f = ctx;
    tensor_t *propLoss = buildSoftmaxWire1D(
        SM_KEYED_N, quantizationInitSymInt32WithBits(stochastic ? SR_HALF_AWAY : HALF_AWAY, 8));
    const layerExec_t exec = {.key = rngKeyFromSeed(seed)};

    layerFunctions[SOFTMAX].backward(f->layer, f->input, f->loss, propLoss, &exec);

    memcpy(out, propLoss->data, SM_KEYED_N * sizeof(int32_t));
    memcpy(out + SM_KEYED_N * sizeof(int32_t),
           &((symInt32QConfig_t *)propLoss->quantization->qConfig)->scale, sizeof(odtScale_t));
    freeTensor(propLoss);
    return SM_KEYED_N * sizeof(int32_t) + sizeof(odtScale_t);
}

/* The SYM backward requantizes its float dx through [FLOAT32][SYM_INT32] with
 * the CONVERT stream of the BACKWARD phase: 16 elements, each rounded SR by
 * its own draw. */
void testSoftmaxSymBackwardConvertsWithItsBackwardConvertStream(void) {
    float inValues[SM_KEYED_N];
    float lossValues[SM_KEYED_N];
    for (size_t i = 0; i < SM_KEYED_N; i++) {
        inValues[i] = 0.29f * (float)((i * 5) % SM_KEYED_N) - 2.3f;
        lossValues[i] = 0.37f * (float)((i * 7) % SM_KEYED_N) - 3.1f;
    }
    tensor_t *input = buildSoftmaxWire1D(SM_KEYED_N, quantizationInitSymInt32(HALF_AWAY));
    tensorFillFromFloatBuffer(input, inValues, SM_KEYED_N);
    tensor_t *loss = buildSoftmaxWire1D(SM_KEYED_N, quantizationInitSymInt32(HALF_AWAY));
    tensorFillFromFloatBuffer(loss, lossValues, SM_KEYED_N);
    quantization_t *symQ = quantizationInitSymInt32(HALF_AWAY);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, symQ);
    smKeyedFixture_t f = {.layer = softmaxLayerInit(&lq), .input = input, .loss = loss};
    uint8_t bytes[KEYED_DRAW_MAX_BYTES];

    keyedCellInstall(FLOAT32, SYM_INT32);
    smSymBackwardRun(&f, SM_KEYED_CONVERT_SEED, true, bytes);
    keyedCellRestore();
    assertKeyedCellSawOneStream(
        keyedPurposeStream(SM_KEYED_CONVERT_SEED, RNG_TAG_BACKWARD, RNG_TAG_CONVERT).state,
        SM_KEYED_CONVERT_STATE);
    assertKeyedRunIsPure(smSymBackwardRun, &f, SM_KEYED_CONVERT_SEED);

    freeSoftmaxLayer(f.layer);
    freeQuantization(symQ);
    freeTensor(loss);
    freeTensor(input);
}

/* #440: see testLinearInitConfigClearsOwnsQuantizations. */
void testSoftmaxInitConfigClearsOwnsQuantizations(void) {
    softmaxConfig_t cfg;
    memset(&cfg, 0xFF, sizeof cfg);
    softmaxInitConfig(&cfg, NULL, NULL);
    TEST_ASSERT_EQUAL_UINT8(0, *(const unsigned char *)&cfg.ownsQuantizations);
}

/* ---- Integer-only forward (arithmetic-bfp.md §5.9 step 5, §13) ---------------
 *
 * softmaxForwardBfpRaw normalises in integers: with qe_i the i-exp codes
 * (steps 1-4), p the smallest p >= 0 with n * QE_MAX <= INT32_MAX * 2^p,
 * S = round(sum qe / 2^p) and mant_i = round(qe_i * 2^(30-p) / S) at raw
 * exponent -30 in EVERY raw group. The references below compute that in
 * int64 from the definition, for inputs whose qe are known without the i-exp
 * (equal logits -> every qe = QE_MAX; a gap past the underflow floor -> 0). */

#define SM_RAW_QE_MAX ((int64_t)BFP_SOFTMAX_QB * BFP_SOFTMAX_QB + BFP_SOFTMAX_QC)

static int smRawPreShift(size_t n) {
    int p = 0;
    while ((int64_t)n * SM_RAW_QE_MAX > (int64_t)INT32_MAX * ((int64_t)1 << p)) {
        p++;
    }
    return p;
}

/* round-half-up(qe 2^(30-p) / S) and S = round-half-up(T / 2^p), qe >= 0. */
static void smRawRefNormalise(const int64_t *qe, size_t n, int32_t *mant) {
    int p = smRawPreShift(n);
    int64_t t = 0;
    for (size_t i = 0; i < n; i++) {
        t += qe[i];
    }
    int64_t s = p == 0 ? t : (t + ((int64_t)1 << (p - 1))) >> p;
    for (size_t i = 0; i < n; i++) {
        int64_t num = qe[i] * ((int64_t)1 << (31 - p)) + s;
        mant[i] = (int32_t)(num / (2 * s));
    }
}

static void smRawRun(const int32_t *codes, size_t n, const uint8_t *exps, size_t numGroups,
                     size_t groupSize, size_t rawGroups, size_t rawGs, bfpShiftRounding_t mode,
                     bfpRawFixture_t *out) {
    bfpScratchFixture_t in;
    size_t dims[] = {n};
    bfpScratchInit(&in, 1, dims, codes, exps, numGroups, groupSize, 8, 8);
    bfpRawInit(out, 1, dims, rawGroups, rawGs);
    softmaxForwardBfpRaw(&in.tensor, mode, NULL, &out->tensor);
}

/* Equal logits: every qe is QE_MAX, so s_i = 1/n; n = 1 is exactly 2^30, and
 * n spans the pre-shift p = 0 .. 5. Raw groups of 2 get -30 each. */
void testSoftmaxBfpRawUniformLogitsNormaliseByTheDefinition(void) {
    static const size_t ns[] = {1, 2, 3, 6, 12, 23, 64};
    int32_t codes[64];
    int64_t qe[64];
    int32_t expected[64];
    int16_t exps[16];
    uint8_t inExp[] = {127 - 3};
    for (size_t i = 0; i < 64; i++) {
        codes[i] = 37;
        qe[i] = SM_RAW_QE_MAX;
    }
    for (size_t k = 0; k < sizeof(ns) / sizeof(ns[0]); k++) {
        size_t n = ns[k];
        bfpRawFixture_t out;
        smRawRun(codes, n, inExp, 1, 0, 1, 0, BFP_SHIFT_TRUNC, &out);
        smRawRefNormalise(qe, n, expected);
        exps[0] = -30;
        assertRawEquals(&out, expected, n, exps, 1);
    }
    TEST_ASSERT_EQUAL_INT(5, smRawPreShift(64));
    bfpRawFixture_t one;
    smRawRun(codes, 1, inExp, 1, 0, 1, 0, BFP_SHIFT_TRUNC, &one);
    TEST_ASSERT_EQUAL_INT32(1 << 30, one.mant[0]);

    bfpRawFixture_t grouped;
    smRawRun(codes, 6, inExp, 1, 0, 3, 2, BFP_SHIFT_TRUNC, &grouped);
    smRawRefNormalise(qe, 6, expected);
    for (size_t g = 0; g < 3; g++) {
        exps[g] = -30;
    }
    assertRawEquals(&grouped, expected, 6, exps, 3);
}

/* A logit gap of 255 at E = 0 is far past the exp underflow floor: only the
 * argmax keeps mass (qe = QE_MAX, the rest exactly 0), at n = 64 (p = 5). */
void testSoftmaxBfpRawOnlyTheArgmaxSurvivesALargeGap(void) {
    int32_t codes[64];
    int64_t qe[64];
    int32_t expected[64];
    for (size_t i = 0; i < 64; i++) {
        codes[i] = -128;
        qe[i] = 0;
    }
    codes[5] = 127;
    qe[5] = SM_RAW_QE_MAX;
    uint8_t inExp[] = {127};
    bfpRawFixture_t out;
    smRawRun(codes, 64, inExp, 1, 0, 1, 0, BFP_SHIFT_HALF_AWAY, &out);
    smRawRefNormalise(qe, 64, expected);
    int16_t exps[] = {-30};
    assertRawEquals(&out, expected, 64, exps, 1);
    TEST_ASSERT_INT32_WITHIN(64, 1 << 30, out.mant[5]);
}

/* Step 1 is the exact (code, E) compare with first-strict-greater: 4 * 2^1
 * and 8 * 2^0 tie across blocks. First the E=1 block: E_max = 1, so the E=0
 * element's code 1 truncates to 0 on the coarser grid and the output equals
 * the one with code 0 there. Blocks swapped: E_max = 0, the code-1 element is
 * exact and the two outputs differ. A last-wins compare flips both. */
void testSoftmaxBfpRawTiesAcrossBlocksKeepTheFirst(void) {
    static const int32_t coarseFirst[] = {4, -3, 8, 1};
    static const int32_t coarseFirstZero[] = {4, -3, 8, 0};
    static const uint8_t coarseFirstExps[] = {128, 127};
    static const int32_t fineFirst[] = {8, 1, 4, -3};
    static const int32_t fineFirstZero[] = {8, 0, 4, -3};
    static const uint8_t fineFirstExps[] = {127, 128};
    bfpRawFixture_t a, b;
    smRawRun(coarseFirst, 4, coarseFirstExps, 2, 2, 1, 0, BFP_SHIFT_TRUNC, &a);
    smRawRun(coarseFirstZero, 4, coarseFirstExps, 2, 2, 1, 0, BFP_SHIFT_TRUNC, &b);
    TEST_ASSERT_EQUAL_INT32_ARRAY(a.mant, b.mant, 4);

    smRawRun(fineFirst, 4, fineFirstExps, 2, 2, 1, 0, BFP_SHIFT_TRUNC, &a);
    smRawRun(fineFirstZero, 4, fineFirstExps, 2, 2, 1, 0, BFP_SHIFT_TRUNC, &b);
    TEST_ASSERT_FALSE(memcmp(a.mant, b.mant, 4 * sizeof(int32_t)) == 0);
    TEST_ASSERT_EQUAL_INT32(a.mant[0], a.mant[2]); /* the tied maxima share their mass */
}

/* The outputs sum to 1 within the normalisation bound: each mant rounds by
 * <= 1/2 and S by <= 1/2 of 2^p against a sum >= QE_MAX / 2, so
 * |sum mant - 2^30| <= n/2 + 2^p + 1. Mixed codes over several blocks. */
void testSoftmaxBfpRawSumsToOneWithinTheNormalisationBound(void) {
    static const size_t ns[] = {3, 6, 23, 64};
    int32_t codes[64];
    uint8_t exps[16];
    uint32_t lcg = 12345u;
    for (size_t i = 0; i < 64; i++) {
        lcg = lcg * 1664525u + 1013904223u;
        codes[i] = (int32_t)(lcg >> 24) - 128;
    }
    for (size_t g = 0; g < 16; g++) {
        exps[g] = (uint8_t)(120 + (g * 5) % 9);
    }
    for (size_t k = 0; k < sizeof(ns) / sizeof(ns[0]); k++) {
        size_t n = ns[k];
        size_t gs = (n % 4 == 0) ? 4 : 0;
        bfpRawFixture_t out;
        smRawRun(codes, n, exps, gs == 0 ? 1 : n / gs, gs, 1, 0, BFP_SHIFT_HALF_AWAY, &out);
        int64_t sum = 0;
        for (size_t i = 0; i < n; i++) {
            TEST_ASSERT_TRUE(out.mant[i] >= 0);
            sum += out.mant[i];
        }
        int64_t slack = (int64_t)n / 2 + ((int64_t)1 << smRawPreShift(n)) + 1;
        TEST_ASSERT_TRUE_MESSAGE(llabs(sum - ((int64_t)1 << 30)) <= slack,
                                 "softmax raw does not sum to 1 within the bound");
        TEST_ASSERT_EQUAL_INT16(-30, out.exps[0]);
    }
}

/* The raw of the native fixtures against the goldgen, whose step 5 is the
 * definition in exact rationals (not the C restoring division), on the
 * produced wire's grouped {2, 4} geometry: every group at -30. */
void testSoftmaxBfpRawMatchesTheGoldOnTheNativeFixtures(void) {
    static const int16_t exps[] = {-30, -30};
    bfpRawFixture_t out;
    smRawRun(kSmBfpXCodes, 8, kSmBfpXExponents, (size_t)kSmBfpXNumGroups, (size_t)kSmBfpXGroupSize,
             2, 4, BFP_SHIFT_TRUNC, &out);
    assertRawEquals(&out, kSmBfpRawMantTrunc, 8, exps, 2);
    smRawRun(kSmBfpXCodes, 8, kSmBfpXExponents, (size_t)kSmBfpXNumGroups, (size_t)kSmBfpXGroupSize,
             2, 4, BFP_SHIFT_HALF_AWAY, &out);
    assertRawEquals(&out, kSmBfpRawMantHalfAway, 8, exps, 2);
    smRawRun(kSmBfpCnXCodes, 8, kSmBfpCnXExponents, (size_t)kSmBfpXNumGroups,
             (size_t)kSmBfpXGroupSize, 2, 4, BFP_SHIFT_TRUNC, &out);
    assertRawEquals(&out, kSmBfpCnRawMantTrunc, 8, exps, 2);
    smRawRun(kSmBfpCsXCodes, 8, kSmBfpCsXExponents, (size_t)kSmBfpCsXNumGroups,
             (size_t)kSmBfpCsXGroupSize, 2, 4, BFP_SHIFT_TRUNC, &out);
    assertRawEquals(&out, kSmBfpCsRawMantTrunc, 8, exps, 2);
}

static void smRawBadGeometryBody(void) {
    static const int32_t codes[] = {1, 2};
    static const uint8_t unit[] = {127};
    bfpRawFixture_t out;
    smRawRun(codes, 2, unit, 1, 0, 3, 1, BFP_SHIFT_TRUNC, &out);
}
static void smRawWideCodesBody(void) {
    static const int32_t codes[] = {1, 2};
    static const uint8_t unit[] = {127};
    bfpScratchFixture_t in;
    size_t dims[] = {2};
    bfpScratchInit(&in, 1, dims, codes, unit, 1, 0, 17, 8);
    bfpRawFixture_t out;
    bfpRawInit(&out, 1, dims, 1, 0);
    softmaxForwardBfpRaw(&in.tensor, BFP_SHIFT_TRUNC, NULL, &out.tensor);
}

void testSoftmaxBfpRawRejectsBadGeometryAndWideCodes(void) {
    ASSERT_EXITS_WITH_FAILURE(smRawBadGeometryBody());
    ASSERT_EXITS_WITH_FAILURE(smRawWideCodesBody());
}

/* The FLOAT32 backward reads and writes floats, so every wire it touches must store FLOAT32: a
 * packed SYM 8 dx (a uniform packed profile under MSE derives FLOAT32 math) would take 4 B per
 * element into its 1 B. Each wire in turn exits, naming it. */
void testSoftmaxFloat32BackwardRefusesAPackedWire(void) {
    layerQuant_t lq;
    quantization_t *floatQ = quantizationInitFloat();
    layerQuantInitUniform(&lq, floatQ);
    layer_t *softmaxLayer = softmaxLayerInit(&lq);
    const char *names[3] = {"input", "loss", "propLoss"};
    for (size_t w = 0; w < 3; w++) {
        tensor_t *wires[3];
        for (size_t k = 0; k < 3; k++) {
            wires[k] = buildSoftmaxWire1D(4, k == w ? quantizationInitSym(8, HALF_AWAY)
                                                    : quantizationInitFloat());
        }
        char expected[96];
        snprintf(expected, sizeof expected,
                 "Softmax backward: ARITH_FLOAT32 reads FLOAT32 wires, %s has dtype 3", names[w]);
        ASSERT_EXITS_WITH_OUTPUT(
            1, expected,
            layerFunctions[SOFTMAX].backward(softmaxLayer, wires[0], wires[1], wires[2], NULL));
        for (size_t k = 0; k < 3; k++) {
            freeTensor(wires[k]);
        }
    }
    freeSoftmaxLayer(softmaxLayer);
    freeQuantization(floatQ);
}

/* ---- scratch region ------------------------------------------------------------------------ */

/* Rank 4 [2, 2, 2, n]: two rows of rowLen 4 n, each row a ramp of logits and loss grads. */
typedef struct smScratchCase {
    layer_t *layer;
    quantization_t *q;
    tensor_t *input, *loss, *propLoss;
    size_t count;
    size_t rowLen;
    odtScratch_t *region;
} smScratchCase_t;

static void smScratchBuild(smScratchCase_t *c, bool sym, size_t n, odtScratch_t *region) {
    const size_t dims[4] = {2, 2, 2, n};
    c->count = 8 * n;
    c->rowLen = 4 * n;
    c->region = region;
    float *x = reserveMemory(c->count * sizeof(float));
    float *g = reserveMemory(c->count * sizeof(float));
    for (size_t i = 0; i < c->count; i++) {
        x[i] = 0.013f * (float)((i * 37) % 211) - 1.3f;
        g[i] = 0.021f * (float)((i * 53) % 101) - 1.05f;
    }
    c->q = sym ? quantizationInitSymInt32(HALF_AWAY) : quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, c->q);
    c->layer = softmaxLayerInit(&lq);
    c->input = buildSoftmaxWireNdQ(
        dims, 4, x, sym ? quantizationInitSymInt32(HALF_AWAY) : quantizationInitFloat());
    c->loss = buildSoftmaxWireNdQ(
        dims, 4, g, sym ? quantizationInitSymInt32(HALF_AWAY) : quantizationInitFloat());
    c->propLoss = buildSoftmaxWireNdQ(
        dims, 4, NULL, sym ? quantizationInitSymInt32(HALF_AWAY) : quantizationInitFloat());
    freeReservedMemory(x);
    freeReservedMemory(g);
}

static void smScratchFree(smScratchCase_t *c) {
    freeSoftmaxLayer(c->layer);
    freeQuantization(c->q);
    freeTensor(c->propLoss);
    freeTensor(c->loss);
    freeTensor(c->input);
}

/* Runs on measurePeakStackBytes's thread too: no Unity assert here. */
static void smScratchBackward(void *arg) {
    smScratchCase_t *c = arg;
    const layerExec_t exec = {.keyless = true, .scratch = c->region};
    layerFunctions[SOFTMAX].backward(c->layer, c->input, c->loss, c->propLoss,
                                     c->region != NULL ? &exec : NULL);
}

static _Alignas(ODT_SCRATCH_ALIGN) uint8_t g_smRegion[1u << 19];

/* The stack and the region run give the same dx bytes and scale; the region ends where it began
 * and peaked at the rows the arm holds at once. */
static void smAssertScratchMatchesStack(bool sym, size_t peakBytes) {
    odtScratch_t s;
    odtScratchInit(&s, g_smRegion, sizeof g_smRegion);
    smScratchCase_t onStack;
    smScratchCase_t inRegion;
    smScratchBuild(&onStack, sym, 3, NULL);
    smScratchBuild(&inRegion, sym, 3, &s);

    smScratchBackward(&onStack);
    smScratchBackward(&inRegion);

    TEST_ASSERT_EQUAL_MEMORY(onStack.propLoss->data, inRegion.propLoss->data, onStack.count * 4);
    if (sym) {
        const symInt32QConfig_t *a = onStack.propLoss->quantization->qConfig;
        const symInt32QConfig_t *b = inRegion.propLoss->quantization->qConfig;
        TEST_ASSERT_EQUAL_MEMORY(&a->scale, &b->scale, sizeof a->scale);
    }
    TEST_ASSERT_EQUAL_size_t(0, s.top);
    TEST_ASSERT_EQUAL_size_t(peakBytes, s.peak);
    smScratchFree(&onStack);
    smScratchFree(&inRegion);
    odtScratchDeinit(&s);
}

/* SYM_INT32 wires: the input, loss and dx rows dequantize into the region, and the s row of the
 * VJP nests on top of them. */
void testSoftmaxFakeQuantBackwardWithScratchMatchesStackRun(void) {
    const size_t row = odtScratchRound(24 * sizeof(float));
    smAssertScratchMatchesStack(true, 3 * row + odtScratchRound(12 * sizeof(float)));
}

/* FLOAT32 wires: only the VJP's s row (one row of the rank-4 input) takes the region. */
void testSoftmaxFloatBackwardWithScratchMatchesStackRun(void) {
    smAssertScratchMatchesStack(false, odtScratchRound(12 * sizeof(float)));
}

/* With a region the backward's frame does not grow with the row: rowLen 64 vs 16 384, under
 * FLOAT32 and SYM_INT32 wires. */
void testSoftmaxBackwardStackDoesNotGrowWithTheRowLength(void) {
    const size_t quarterRow[2] = {16, 4096};
    size_t peak[2][2];
    for (int sym = 0; sym < 2; sym++) {
        for (size_t k = 0; k < 2; k++) {
            odtScratch_t s;
            odtScratchInit(&s, g_smRegion, sizeof g_smRegion);
            smScratchCase_t c;
            smScratchBuild(&c, sym, quarterRow[k], &s);
            peak[sym][k] = measurePeakStackBytes(smScratchBackward, &c, 1u << 20);
            TEST_ASSERT_EQUAL_size_t(0, s.top);
            smScratchFree(&c);
            odtScratchDeinit(&s);
        }
    }
    ODT_SKIP_STACK_GROWTH_UNDER_ASAN();
    for (int sym = 0; sym < 2; sym++) {
        TEST_ASSERT_INT_WITHIN_MESSAGE(64, 0, (int)peak[sym][1] - (int)peak[sym][0],
                                       sym ? "SYM_INT32" : "FLOAT32");
    }
}

int main() {
    UNITY_BEGIN();
    RUN_TEST(unitTestSoftmaxForwardFloat);
    RUN_TEST(unitTestSoftmaxForwardSymInt32);

    RUN_TEST(unitTestSoftmaxBackwardFloat);
    RUN_TEST(unitTestSoftmaxBackwardSymInt32);

    RUN_TEST(testSoftmaxForwardLargeLogitsStaysFinite);
    RUN_TEST(testSoftmaxForwardSymLargeLogitsStaysFinite);

    RUN_TEST(testSoftmaxForwardRowsEachSumToOne);
    RUN_TEST(testSoftmaxForwardRank1IsOneRow);
    RUN_TEST(testSoftmaxForwardRank0IsOne);
    RUN_TEST(testSoftmaxForwardRank3RowSpansTrailingAxes);
    RUN_TEST(testSoftmaxForwardMixedScaleRowsStayFinite);
    RUN_TEST(testSoftmaxForwardRejectsTransposedMultiRow);
    RUN_TEST(testSoftmaxForwardTransposedSingleRowIsOneRow);
    RUN_TEST(testSoftmaxForwardEmptyRowsAreNoOp);
    RUN_TEST(testSoftmaxBackwardRank1IsOneRow);
    RUN_TEST(testSoftmaxBackwardRank3RowSpansTrailingAxes);
    RUN_TEST(testSoftmaxBackwardRejectsTransposedMultiRow);
    RUN_TEST(testSoftmaxBackwardEmptyRowsAreNoOp);
    RUN_TEST(testSoftmaxBackwardSymEmptyRowsAreNoOp);
    RUN_TEST(testSoftmaxFakeQuantBackwardWithScratchMatchesStackRun);
    RUN_TEST(testSoftmaxFloatBackwardWithScratchMatchesStackRun);
    RUN_TEST(testSoftmaxBackwardStackDoesNotGrowWithTheRowLength);
    RUN_TEST(testSoftmaxBackwardRejectsShortOrLongLoss);
    RUN_TEST(testSoftmaxBackwardRejectsShortOrLongPropLoss);
    RUN_TEST(testSoftmaxBackwardFloatRejectsReshapedLoss);
    RUN_TEST(testSoftmaxBackwardSymRejectsReshapedPropLoss);
    RUN_TEST(testSoftmaxBackwardRejectsTransposedMultiRowGrads);
    RUN_TEST(testSoftmaxForwardFloatRejectsWiderOutput);
    RUN_TEST(testSoftmaxForwardBfpRejectsWiderOutput);
    RUN_TEST(testSoftmaxForwardRejectsTransposedMultiRowOutput);

    RUN_TEST(unitTestSoftmaxForwardBfpNativeTrunc);
    RUN_TEST(unitTestSoftmaxForwardBfpNativeHalfAway);
    RUN_TEST(testSoftmaxBfpBackwardRecomputesTheForwardsSoftmaxUnderSrShifts);
    RUN_TEST(testSoftmaxBfpSrShiftWithoutAKeyExits);
    RUN_TEST(unitTestSoftmaxForwardBfpCoarseNegativeBlock);
    RUN_TEST(unitTestSoftmaxForwardBfpCoarseSaturation);
    RUN_TEST(unitTestSoftmaxForwardBfpRejectsAFloat32Input);

    RUN_TEST(testSoftmaxForwardBfpAZeroGroupDoesNotSetTheMaxGrid);
    RUN_TEST(testSoftmaxBackwardBfpIsTheIntegerVjp);
    RUN_TEST(unitTestSoftmaxBackwardBfpNative);
    RUN_TEST(unitTestSoftmaxBackwardBfpStagedLoss);
    RUN_TEST(testSoftmaxBackwardBfpRejectsCountMismatchLoss);
    RUN_TEST(testSoftmaxBackwardBfpRejectsCountMismatchPropLoss);
    RUN_TEST(unitTestSoftmaxBackwardBfpNullPropLossIsNoOp);
    RUN_TEST(testSoftmaxBackwardFloatArmRejectsBfpWire);
    RUN_TEST(testSoftmaxBackwardSymArmRejectsBfpWire);
    RUN_TEST(testSoftmaxForwardBfpRejectsMultiRow);
    RUN_TEST(testSoftmaxBackwardBfpRejectsMultiRow);
    RUN_TEST(unitTestSoftmaxForwardBfpSingleRowRank2MatchesRank1);
    RUN_TEST(unitTestSoftmaxBackwardBfpSingleRowRank2MatchesRank1);

    RUN_TEST(testSoftmaxLayerInitBorrowingStoresLqPointers);
    RUN_TEST(testSoftmaxLayerInitOwningDeepCopiesLqPointers);
    RUN_TEST(testSoftmaxLayerInitRejectsIncoherentArithmetic);
    RUN_TEST(testSoftmaxSetBfpExpShiftRoundingRejectsAnUnknownMode);
    RUN_TEST(testSoftmaxBfpSrPackIsAPureFunctionOfItsForwardOpKey);
    RUN_TEST(testSoftmaxBfpSrShiftsDrawFromTheForwardShiftStream);
    RUN_TEST(testSoftmaxSymBackwardConvertsWithItsBackwardConvertStream);
    RUN_TEST(testSoftmaxInitConfigClearsOwnsQuantizations);
    RUN_TEST(testSoftmaxBfpRawUniformLogitsNormaliseByTheDefinition);
    RUN_TEST(testSoftmaxBfpRawOnlyTheArgmaxSurvivesALargeGap);
    RUN_TEST(testSoftmaxBfpRawTiesAcrossBlocksKeepTheFirst);
    RUN_TEST(testSoftmaxBfpRawSumsToOneWithinTheNormalisationBound);
    RUN_TEST(testSoftmaxBfpRawMatchesTheGoldOnTheNativeFixtures);
    RUN_TEST(testSoftmaxBfpRawRejectsBadGeometryAndWideCodes);
    RUN_TEST(testSoftmaxFloat32BackwardRefusesAPackedWire);
    return UNITY_END();
}
