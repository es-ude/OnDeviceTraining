#include <string.h>

#include "ArithmeticType.h"
#include "BfpKernelSupport.h"
#include "DTypes.h"
#include "DeathTest.h"
#include "LayerQuant.h"
#include "PackedWire.h"
#include "Quantization.h"
#include "QuantizationApi.h"
#include "Relu.h"
#include "ReluApi.h"
#include "ScaleCanon.h"
#include "StorageApi.h"
#include "Tensor.h"
#include "TensorApi.h"
#include "TensorConversion.h"
#include "TestScale.h"
#include "unity.h"

void testReluForwardFloat() {
    size_t numberOfElements = 6;

    /* 1. Build heap input tensor (shape 2x3). */
    size_t *inputDims = reserveMemory(2 * sizeof(size_t));
    inputDims[0] = 2;
    inputDims[1] = 3;
    size_t *inputOrder = reserveMemory(2 * sizeof(size_t));
    setOrderOfDimsForNewTensor(2, inputOrder);
    shape_t *inputShape = reserveMemory(sizeof(shape_t));
    setShape(inputShape, inputDims, 2, inputOrder);
    tensor_t *input = initTensor(inputShape, quantizationInitFloat(), NULL);
    tensorFillFromFloatBuffer(input, (float[]){-1.f, 0.f, 1.f, 2.f, 5.f, -6.f}, 6);

    /* 2. Build heap output tensor (shape 2x3). */
    size_t *outputDims = reserveMemory(2 * sizeof(size_t));
    outputDims[0] = 2;
    outputDims[1] = 3;
    size_t *outputOrder = reserveMemory(2 * sizeof(size_t));
    setOrderOfDimsForNewTensor(2, outputOrder);
    shape_t *outputShape = reserveMemory(sizeof(shape_t));
    setShape(outputShape, outputDims, 2, outputOrder);
    tensor_t *output = initTensor(outputShape, quantizationInitFloat(), NULL);

    /* 3. Build shared float quantization for the layer. */
    quantization_t *floatQ = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    layer_t *reluLayer = reluLayerInit(&lq);

    /* 4. Exercise. */
    reluForward(reluLayer, input, output, NULL);

    /* 5. CAPTURE assertion values. */
    float captured[6];
    readBytesAsFloatArray(numberOfElements, output->data, captured);

    /* 6. FREE in reverse-init order. freeReluLayer releases only the layer
     *    config wrapper; the shared floatQ is freed exactly once at the end. */
    freeReluLayer(reluLayer);
    freeTensor(output);
    freeTensor(input);
    freeQuantization(floatQ);

    /* 7. ASSERT on captured. */
    float expected[] = {0.f, 0.f, 1.f, 2.f, 5.f, 0.f};
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(expected, captured, numberOfElements);
}

void testReluForwardSymInt32() {
    size_t numberOfValues = 6;

    /* 1. Build heap input tensor (SymInt32, shape 2x3). */
    size_t *inputDims = reserveMemory(2 * sizeof(size_t));
    inputDims[0] = 2;
    inputDims[1] = 3;
    size_t *inputOrder = reserveMemory(2 * sizeof(size_t));
    setOrderOfDimsForNewTensor(2, inputOrder);
    shape_t *inputShape = reserveMemory(sizeof(shape_t));
    setShape(inputShape, inputDims, 2, inputOrder);
    tensor_t *input = initTensor(inputShape, quantizationInitSymInt32(HALF_AWAY), NULL);
    tensorFillFromFloatBuffer(input, (float[]){-1.f, 0.f, 1.f, 2.f, 5.f, -6.f}, 6);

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
    layer_t *reluLayer = reluLayerInit(&lq);
    layerFunctions_t reluFns = layerFunctions[RELU];
    reluFns.forward(reluLayer, input, output, NULL);

    /* 4. Convert SymInt32 output back to Float for comparison; output buffer
     *    is heap-allocated to keep us in the heap-tier idiom. */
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
    for (size_t i = 0; i < numberOfValues; i++) {
        captured[i] = ((float *)outputFloat->data)[i];
    }

    /* 6. FREE. */
    freeTensor(outputFloat);
    freeReluLayer(reluLayer);
    freeTensor(output);
    freeTensor(input);
    freeQuantization(symIntQ);

    /* 7. ASSERT. */
    float expected[] = {0, 0, 1, 2, 5, 0};
    for (size_t i = 0; i < numberOfValues; i++) {
        TEST_ASSERT_FLOAT_WITHIN(0.1f, expected[i], captured[i]);
    }
}

void testReluBackwardFloat() {
    size_t numberOfElements = 6;

    /* 1. Build heap forwardInput tensor. */
    size_t *fwdDims = reserveMemory(1 * sizeof(size_t));
    fwdDims[0] = numberOfElements;
    size_t *fwdOrder = reserveMemory(1 * sizeof(size_t));
    setOrderOfDimsForNewTensor(1, fwdOrder);
    shape_t *fwdShape = reserveMemory(sizeof(shape_t));
    setShape(fwdShape, fwdDims, 1, fwdOrder);
    tensor_t *forwardInput = initTensor(fwdShape, quantizationInitFloat(), NULL);
    tensorFillFromFloatBuffer(forwardInput, (float[]){-1.f, 0.f, 1.f, 2.f, 5.f, -6.f}, 6);

    /* 2. Build heap loss tensor. */
    size_t *lossDims = reserveMemory(1 * sizeof(size_t));
    lossDims[0] = numberOfElements;
    size_t *lossOrder = reserveMemory(1 * sizeof(size_t));
    setOrderOfDimsForNewTensor(1, lossOrder);
    shape_t *lossShape = reserveMemory(sizeof(shape_t));
    setShape(lossShape, lossDims, 1, lossOrder);
    tensor_t *loss = initTensor(lossShape, quantizationInitFloat(), NULL);
    tensorFillFromFloatBuffer(loss, (float[]){0.f, 2.f, -4.f, 6.f, 3.f, 2.f}, 6);

    /* 3. Build heap propLoss tensor (output of backward). */
    size_t *propLossDims = reserveMemory(1 * sizeof(size_t));
    propLossDims[0] = numberOfElements;
    size_t *propLossOrder = reserveMemory(1 * sizeof(size_t));
    setOrderOfDimsForNewTensor(1, propLossOrder);
    shape_t *propLossShape = reserveMemory(sizeof(shape_t));
    setShape(propLossShape, propLossDims, 1, propLossOrder);
    tensor_t *propLoss = initTensor(propLossShape, quantizationInitFloat(), NULL);

    /* 4. Build the layer with shared float quantization. */
    quantization_t *floatQ = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    layer_t *reluLayer = reluLayerInit(&lq);
    layerFunctions_t reluFns = layerFunctions[RELU];
    reluFns.backward(reluLayer, forwardInput, loss, propLoss, NULL);

    /* 5. CAPTURE. */
    float captured[6];
    for (size_t i = 0; i < numberOfElements; i++) {
        captured[i] = ((float *)propLoss->data)[i];
    }

    /* 6. FREE. */
    freeReluLayer(reluLayer);
    freeTensor(propLoss);
    freeTensor(loss);
    freeTensor(forwardInput);
    freeQuantization(floatQ);

    /* 7. ASSERT. */
    float expected[] = {0.f, 0.f, -4.f, 6.f, 3.f, 0.f};
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(expected, captured, numberOfElements);
}

void testReluBackwardSymInt32() {
    size_t numberOfValues = 6;

    /* 1. Build heap forwardInput tensor (SymInt32). */
    size_t *fwdDims = reserveMemory(1 * sizeof(size_t));
    fwdDims[0] = numberOfValues;
    size_t *fwdOrder = reserveMemory(1 * sizeof(size_t));
    setOrderOfDimsForNewTensor(1, fwdOrder);
    shape_t *fwdShape = reserveMemory(sizeof(shape_t));
    setShape(fwdShape, fwdDims, 1, fwdOrder);
    tensor_t *forwardInput = initTensor(fwdShape, quantizationInitSymInt32(HALF_AWAY), NULL);
    tensorFillFromFloatBuffer(forwardInput, (float[]){-1.f, 0.f, 1.f, 2.f, 5.f, -6.f}, 6);

    /* 2. Build heap loss tensor (SymInt32). */
    size_t *lossDims = reserveMemory(1 * sizeof(size_t));
    lossDims[0] = numberOfValues;
    size_t *lossOrder = reserveMemory(1 * sizeof(size_t));
    setOrderOfDimsForNewTensor(1, lossOrder);
    shape_t *lossShape = reserveMemory(sizeof(shape_t));
    setShape(lossShape, lossDims, 1, lossOrder);
    tensor_t *loss = initTensor(lossShape, quantizationInitSymInt32(HALF_AWAY), NULL);
    tensorFillFromFloatBuffer(loss, (float[]){0.f, 2.f, -4.f, 6.f, 3.f, 2.f}, 6);

    /* 3. Build heap propLoss tensor (SymInt32). */
    size_t *propLossDims = reserveMemory(1 * sizeof(size_t));
    propLossDims[0] = numberOfValues;
    size_t *propLossOrder = reserveMemory(1 * sizeof(size_t));
    setOrderOfDimsForNewTensor(1, propLossOrder);
    shape_t *propLossShape = reserveMemory(sizeof(shape_t));
    setShape(propLossShape, propLossDims, 1, propLossOrder);
    tensor_t *propLoss = initTensor(propLossShape, quantizationInitSymInt32(HALF_AWAY), NULL);

    /* 4. Build layer with shared SymInt32 quantization. */
    quantization_t *symIntQ = quantizationInitSymInt32(HALF_AWAY);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, symIntQ);
    layer_t *reluLayer = reluLayerInit(&lq);
    layerFunctions_t reluFns = layerFunctions[RELU];
    reluFns.backward(reluLayer, forwardInput, loss, propLoss, NULL);

    /* 5. Convert SymInt32 propLoss back to Float for comparison. */
    size_t *propLossFloatDims = reserveMemory(1 * sizeof(size_t));
    propLossFloatDims[0] = numberOfValues;
    size_t *propLossFloatOrder = reserveMemory(1 * sizeof(size_t));
    setOrderOfDimsForNewTensor(1, propLossFloatOrder);
    shape_t *propLossFloatShape = reserveMemory(sizeof(shape_t));
    setShape(propLossFloatShape, propLossFloatDims, 1, propLossFloatOrder);
    tensor_t *propLossFloat = initTensor(propLossFloatShape, quantizationInitFloat(), NULL);
    convertTensor(propLoss, propLossFloat, NULL);

    /* 6. CAPTURE. */
    float captured[6];
    for (size_t i = 0; i < numberOfValues; i++) {
        captured[i] = ((float *)propLossFloat->data)[i];
    }

    /* 7. FREE. */
    freeTensor(propLossFloat);
    freeReluLayer(reluLayer);
    freeTensor(propLoss);
    freeTensor(loss);
    freeTensor(forwardInput);
    freeQuantization(symIntQ);

    /* 8. ASSERT. */
    float expected[] = {0, 0, -4, 6, 3, 0};
    for (size_t i = 0; i < numberOfValues; i++) {
        TEST_ASSERT_FLOAT_WITHIN(0.1f, expected[i], captured[i]);
    }
}

void testReluLayerInitBorrowingStoresLqPointers(void) {
    quantization_t *qFwd = quantizationInitFloat();
    quantization_t *qBwd = quantizationInitFloat();
    layerQuant_t lq = {
        .forwardMath = arithmeticFromQuantization(qFwd),
        .propLossMath = arithmeticFromQuantization(qBwd),
        .outputQ = qFwd,
        .propLossQ = qBwd,
        /* weightStorage / biasStorage ignored by ReLU */
    };

    layer_t *layer = reluLayerInit(&lq);

    TEST_ASSERT_NOT_NULL(layer);
    TEST_ASSERT_EQUAL_INT(RELU, layer->type);

    reluConfig_t *cfg = layer->config->relu;
    TEST_ASSERT_EQUAL_PTR(qFwd, cfg->outputQ);
    TEST_ASSERT_EQUAL_PTR(qBwd, cfg->propLossQ);
    TEST_ASSERT_EQUAL_INT(ARITH_FLOAT32, cfg->forwardMath.type);
    TEST_ASSERT_EQUAL_INT(ARITH_FLOAT32, cfg->propLossMath.type);
    TEST_ASSERT_FALSE(cfg->ownsQuantizations);

    freeReluLayer(layer);
}

void testReluLayerInitOwningDeepCopiesLqPointers(void) {
    quantization_t *qFwd = quantizationInitFloat();
    quantization_t *qBwd = quantizationInitFloat();
    layerQuant_t lq = {
        .forwardMath = arithmeticFromQuantization(qFwd),
        .propLossMath = arithmeticFromQuantization(qBwd),
        .outputQ = qFwd,
        .propLossQ = qBwd,
    };

    layer_t *layer = reluLayerInitOwning(&lq);

    reluConfig_t *cfg = layer->config->relu;
    TEST_ASSERT_NOT_EQUAL(qFwd, cfg->outputQ);
    TEST_ASSERT_NOT_EQUAL(qBwd, cfg->propLossQ);
    TEST_ASSERT_EQUAL_INT(qFwd->type, cfg->outputQ->type);
    TEST_ASSERT_EQUAL_INT(ARITH_FLOAT32, cfg->forwardMath.type);
    TEST_ASSERT_TRUE(cfg->ownsQuantizations);

    freeReluLayer(layer);
}

/* The vtable switches have no default arm: the factories are where an out-of-range arithmetic
 * is caught. */
void testReluLayerInitRejectsUnsupportedArithmetic(void) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    lq.forwardMath.type = (arithmeticType_t)7;
    ASSERT_EXITS_WITH_OUTPUT(1, "reluLayerInit: forwardMath and propLossMath must be",
                             reluLayerInit(&lq));
    layerQuantInitUniform(&lq, q);
    lq.propLossMath.type = (arithmeticType_t)7;
    ASSERT_EXITS_WITH_OUTPUT(1, "reluLayerInitOwning: forwardMath and propLossMath must be",
                             reluLayerInitOwning(&lq));
    freeQuantization(q);
}

void setUp() {}
void tearDown() {}

/* BFP epic PR2 Task 8: heap BFP wire, per-tensor {1,0}, 8-bit mantissas. The
 * guards under test read only ->quantization->type, so the payload content is
 * irrelevant — what matters is that the buffer is BFP-SIZED (n bytes, not
 * n floats): an unguarded float* read/write would run past it. */
static tensor_t *buildBfpTensor1D(size_t n) {
    size_t *dims = reserveMemory(sizeof(size_t));
    dims[0] = n;
    size_t *order = reserveMemory(sizeof(size_t));
    setOrderOfDimsForNewTensor(1, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, dims, 1, order);
    return initTensor(shape, quantizationInitBfp(8, 8, HALF_AWAY), NULL);
}

/* BFP epic PR4: build a BFP wire with EXACT codes and per-group exponents.
 * Writing the packed payload directly (byteConversion) instead of quantizing
 * keeps the fixture independent of the quantizer and lets the test pin the
 * verbatim exponent carry with two DIFFERENT group exponents. */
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

static tensor_t *buildWire1D(size_t n, quantization_t *q) {
    size_t *dims = reserveMemory(sizeof(size_t));
    dims[0] = n;
    size_t *order = reserveMemory(sizeof(size_t));
    setOrderOfDimsForNewTensor(1, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, dims, 1, order);
    return initTensor(shape, q, NULL);
}

static tensor_t *buildFloatTensor1D(size_t n) {
    return buildWire1D(n, quantizationInitFloat());
}

/* ReLU on packed BFP is a pure code clamp -- negatives to code 0 -- with the group exponents
 * copied verbatim. Two groups with different exponents (130 / 126) so a dropped or zero-state
 * exponent copy is observable; the output codes are pre-filled with a -9 sentinel so a kernel
 * that skips positives is observable too. */
void testReluForwardBfpArmDispatchesThroughReluForward(void) {
    reluConfig_t cfg = {0};
    cfg.forwardMath = (arithmetic_t){.type = ARITH_BFP, .roundingMode = HALF_AWAY};
    layerConfig_t lc = {.relu = &cfg};
    layer_t layer = {.type = RELU, .config = &lc};
    size_t dims[] = {1, 8};
    int32_t inCodes[8] = {12, -7, 0, 31, -32, 5, -1, 20};
    uint8_t inExps[2] = {130, 126};
    int32_t outCodes[8] = {-9, -9, -9, -9, -9, -9, -9, -9};
    uint8_t outExps[2] = {127, 127};
    tensor_t *input = buildBfpWireWithCodes(dims, 2, 6, 8, 2, 4, inCodes, inExps);
    tensor_t *output = buildBfpWireWithCodes(dims, 2, 6, 8, 2, 4, outCodes, outExps);

    reluForward(&layer, input, output, NULL);

    int32_t got[8];
    unpackSignExtend(output->data, 6, 0, got, 8);
    int32_t expected[8] = {12, 0, 0, 31, 0, 5, 0, 20};
    TEST_ASSERT_EQUAL_INT32_ARRAY(expected, got, 8);
    bfpQConfig_t *outQC = output->quantization->qConfig;
    TEST_ASSERT_EQUAL_UINT8_MESSAGE(130, outQC->exponents[0],
                                    "group 0 exponent must be carried verbatim");
    TEST_ASSERT_EQUAL_UINT8_MESSAGE(126, outQC->exponents[1],
                                    "group 1 exponent must be carried verbatim");

    int32_t inAfter[8];
    unpackSignExtend(input->data, 6, 0, inAfter, 8);
    int32_t inUnchanged[8] = {12, -7, 0, 31, -32, 5, -1, 20};
    TEST_ASSERT_EQUAL_INT32_ARRAY_MESSAGE(inUnchanged, inAfter, 8,
                                          "the input wire must not be modified");
    freeTensor(output);
    freeTensor(input);
}

/* The backward mask is the sign of forwardInput's packed codes (code <= 0 iff value <= 0, as in
 * the FLOAT32/SYM arms). Kept positions copy the loss code, dropped ones write 0, and loss's group
 * exponents are carried onto propLoss. forwardInput deliberately carries a different grid
 * (per-tensor, m=8): it is read sign-only. */
void testReluBackwardBfpArmDispatchesThroughReluBackward(void) {
    reluConfig_t cfg = {0};
    cfg.propLossMath = (arithmetic_t){.type = ARITH_BFP, .roundingMode = HALF_AWAY};
    layerConfig_t lc = {.relu = &cfg};
    layer_t layer = {.type = RELU, .config = &lc};
    size_t dims[] = {1, 8};
    int32_t fwdCodes[8] = {5, -3, 0, 40, -1, 17, 9, -80};
    uint8_t fwdExps[1] = {129};
    int32_t lossCodes[8] = {11, -6, 30, -12, 4, -20, 7, 25};
    uint8_t lossExps[2] = {131, 124};
    int32_t propCodes[8] = {-9, -9, -9, -9, -9, -9, -9, -9};
    uint8_t propExps[2] = {127, 127};
    tensor_t *forwardInput = buildBfpWireWithCodes(dims, 2, 8, 8, 1, 0, fwdCodes, fwdExps);
    tensor_t *loss = buildBfpWireWithCodes(dims, 2, 6, 8, 2, 4, lossCodes, lossExps);
    tensor_t *propLoss = buildBfpWireWithCodes(dims, 2, 6, 8, 2, 4, propCodes, propExps);

    reluBackward(&layer, forwardInput, loss, propLoss, NULL);

    int32_t got[8];
    unpackSignExtend(propLoss->data, 6, 0, got, 8);
    int32_t expected[8] = {11, 0, 0, -12, 0, -20, 7, 0};
    TEST_ASSERT_EQUAL_INT32_ARRAY(expected, got, 8);
    bfpQConfig_t *propQC = propLoss->quantization->qConfig;
    TEST_ASSERT_EQUAL_UINT8_MESSAGE(131, propQC->exponents[0],
                                    "loss group 0 exponent must be carried verbatim");
    TEST_ASSERT_EQUAL_UINT8_MESSAGE(124, propQC->exponents[1],
                                    "loss group 1 exponent must be carried verbatim");
    freeTensor(propLoss);
    freeTensor(loss);
    freeTensor(forwardInput);
}

/* R-P7 asks for a "BFP wire under a pinned ARITH_FLOAT32" fake-quant test
 * mirroring testAvgPool1dForwardWithSymInt32Input. For the POOLS that test
 * exists (Task 5's testAvgPool1dForwardBfpWireUnderPinnedFloat32) because
 * their forwards run INSIDE executeOp, whose ARITH_FLOAT32 prologue dequants
 * any storage dtype. ReLU has no such bridge BY CONSTRUCTION: it never enters
 * the funnel and its FLOAT32 arm raw-casts ->data, so a BFP wire under a
 * pinned ARITH_FLOAT32 is not fake-quant, it is heap corruption. The honest
 * mirror is therefore this death test — the same fixture, the opposite
 * expectation. */

/* The FLOAT32 arm raw-casts float*, so any other wire dtype dies: a BFP wire (packed bytes) and a
 * SYM_INT32 one (mantissas read as floats). */
void testReluForwardFloat32ArmRejectsNonFloat32Wire(void) {
    reluConfig_t cfg = {0};
    cfg.forwardMath = (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY};
    layerConfig_t lc = {.relu = &cfg};
    layer_t layer = {.type = RELU, .config = &lc};
    size_t dims[] = {1, 8};
    tensor_t *bfpWire = buildBfpWireWithCodes(dims, 2, 6, 8, 2, 4, NULL, NULL);
    tensor_t *floatWire = buildFloatTensor1D(8);

    tensor_t *symWire = buildWire1D(8, quantizationInitSymInt32(HALF_AWAY));

    ASSERT_EXITS_WITH_FAILURE(reluForward(&layer, bfpWire, floatWire, NULL));
    ASSERT_EXITS_WITH_FAILURE(reluForward(&layer, floatWire, bfpWire, NULL));
    ASSERT_EXITS_WITH_OUTPUT(1, "ReLU forward: arithmetic 0 requires dtype",
                             reluForward(&layer, symWire, floatWire, NULL));

    freeTensor(symWire);
    freeTensor(floatWire);
    freeTensor(bfpWire);
}

void testReluForwardBfpArmRejectsNonBfpWireAndGeometryMismatch(void) {
    reluConfig_t cfg = {0};
    cfg.forwardMath = (arithmetic_t){.type = ARITH_BFP, .roundingMode = HALF_AWAY};
    layerConfig_t lc = {.relu = &cfg};
    layer_t layer = {.type = RELU, .config = &lc};
    size_t dims[] = {1, 8};
    tensor_t *bfpWire = buildBfpWireWithCodes(dims, 2, 6, 8, 2, 4, NULL, NULL);
    tensor_t *floatWire = buildFloatTensor1D(8);
    tensor_t *otherGrid = buildBfpWireWithCodes(dims, 2, 6, 8, 4, 2, NULL, NULL);

    ASSERT_EXITS_WITH_FAILURE(reluForward(&layer, floatWire, bfpWire, NULL));
    ASSERT_EXITS_WITH_FAILURE(reluForward(&layer, bfpWire, floatWire, NULL));
    ASSERT_EXITS_WITH_FAILURE(reluForward(&layer, bfpWire, otherGrid, NULL));

    freeTensor(otherGrid);
    freeTensor(floatWire);
    freeTensor(bfpWire);
}

/* BFP epic PR4: the length half of the gate, and the ONLY case the grid check
 * cannot see. Both wires carry the per-tensor sentinel {numGroups=1,
 * groupSize=0}, which validateBfpQConfigShape accepts for ANY element count
 * and which compares field-for-field EQUAL between the two — so before the
 * count check this pair sailed through and gteBfpZero unpacked 8 elements out
 * of a 4-element buffer and packed 8 into it. Both directions are asserted:
 * a short destination over-writes, a short source over-reads. */
void testReluForwardBfpArmRejectsUnequalElementCounts(void) {
    reluConfig_t cfg = {0};
    cfg.forwardMath = (arithmetic_t){.type = ARITH_BFP, .roundingMode = HALF_AWAY};
    layerConfig_t lc = {.relu = &cfg};
    layer_t layer = {.type = RELU, .config = &lc};
    size_t longDims[] = {1, 8};
    size_t shortDims[] = {1, 4};
    tensor_t *longWire = buildBfpWireWithCodes(longDims, 2, 6, 8, 1, 0, NULL, NULL);
    tensor_t *shortWire = buildBfpWireWithCodes(shortDims, 2, 6, 8, 1, 0, NULL, NULL);

    ASSERT_EXITS_WITH_FAILURE(reluForward(&layer, longWire, shortWire, NULL));
    ASSERT_EXITS_WITH_FAILURE(reluForward(&layer, shortWire, longWire, NULL));

    freeTensor(shortWire);
    freeTensor(longWire);
}

/* The masked copy runs in dy's dtype, so a BFP dy pairs only with a BFP dx; the forward input
 * may be FLOAT32 (the mask reads it in its own dtype). */
void testReluBackwardRefusesAMixedBfpGradientPair(void) {
    reluConfig_t cfg = {0};
    cfg.propLossMath = (arithmetic_t){.type = ARITH_BFP, .roundingMode = HALF_AWAY};
    layerConfig_t lc = {.relu = &cfg};
    layer_t layer = {.type = RELU, .config = &lc};
    size_t dims[] = {1, 8};
    tensor_t *bfpWire = buildBfpWireWithCodes(dims, 2, 6, 8, 2, 4, NULL, NULL);
    tensor_t *otherBfp = buildBfpWireWithCodes(dims, 2, 6, 8, 2, 4, NULL, NULL);
    tensor_t *floatWire = buildFloatTensor1D(8);

    ASSERT_EXITS_WITH_FAILURE(reluBackward(&layer, bfpWire, floatWire, otherBfp, NULL));
    ASSERT_EXITS_WITH_FAILURE(reluBackward(&layer, bfpWire, otherBfp, floatWire, NULL));

    freeTensor(floatWire);
    freeTensor(otherBfp);
    freeTensor(bfpWire);
}

/* BFP epic PR4: the length gate on ALL THREE wires. Every tensor carries the
 * per-tensor sentinel {1, 0} and identical widths, so the grid comparison is
 * field-for-field equal and only the explicit count check separates them. One
 * assertion per wire, so a gate that covers just the loss/propLoss pair (and
 * lets a short forwardInput through) still fails this test. */
void testReluBackwardBfpArmRejectsUnequalElementCounts(void) {
    reluConfig_t cfg = {0};
    cfg.propLossMath = (arithmetic_t){.type = ARITH_BFP, .roundingMode = HALF_AWAY};
    layerConfig_t lc = {.relu = &cfg};
    layer_t layer = {.type = RELU, .config = &lc};
    size_t longDims[] = {1, 8};
    size_t shortDims[] = {1, 4};
    tensor_t *longA = buildBfpWireWithCodes(longDims, 2, 6, 8, 1, 0, NULL, NULL);
    tensor_t *longB = buildBfpWireWithCodes(longDims, 2, 6, 8, 1, 0, NULL, NULL);
    tensor_t *longC = buildBfpWireWithCodes(longDims, 2, 6, 8, 1, 0, NULL, NULL);
    tensor_t *shortWire = buildBfpWireWithCodes(shortDims, 2, 6, 8, 1, 0, NULL, NULL);

    ASSERT_EXITS_WITH_FAILURE(reluBackward(&layer, shortWire, longB, longC, NULL));
    ASSERT_EXITS_WITH_FAILURE(reluBackward(&layer, longA, shortWire, longC, NULL));
    ASSERT_EXITS_WITH_FAILURE(reluBackward(&layer, longA, longB, shortWire, NULL));

    freeTensor(shortWire);
    freeTensor(longC);
    freeTensor(longB);
    freeTensor(longA);
}

/* The backward reads each wire in its ACTUAL dtype, never as the declared propLossMath: a
 * FLOAT32-declared layer fed SYM_INT32 wires masks codes (no floats read from int bits), and a
 * gradient pair of two dtypes exits. */
void testReluBackwardReadsEachWireInItsOwnDtype(void) {
    symInt32QConfig_t qc;
    initSymInt32QConfig(HALF_AWAY, &qc);
    qc.scale = odtTestScale(1.f);
    quantization_t symQ;
    initSymInt32Quantization(&qc, &symQ);

    size_t dims[] = {6};
    size_t order[] = {0};
    shape_t shape = {.dimensions = dims, .numberOfDimensions = 1, .orderOfDimensions = order};

    int32_t fwdData[] = {-1, 0, 1, 2, 5, -6};
    tensor_t forwardInput;
    setTensorValues(&forwardInput, (uint8_t *)fwdData, &shape, &symQ, NULL);

    int32_t lossData[] = {0, 2, -4, 6, 3, 2};
    tensor_t loss;
    setTensorValues(&loss, (uint8_t *)lossData, &shape, &symQ, NULL);

    int32_t propLossData[6] = {0};
    tensor_t propLoss;
    setTensorValues(&propLoss, (uint8_t *)propLossData, &shape, &symQ, NULL);

    /* FLOAT32-declared layer (propLossMath = ARITH_FLOAT32) fed SYM_INT32 wires. */
    quantization_t *floatQ = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    layer_t *reluLayer = reluLayerInit(&lq);
    layerFunctions_t reluFns = layerFunctions[RELU];

    reluFns.backward(reluLayer, &forwardInput, &loss, &propLoss, NULL);
    TEST_ASSERT_EQUAL_INT32_ARRAY(((int32_t[]){0, 0, -4, 6, 3, 0}), propLossData, 6);

    tensor_t *bfpWire = buildBfpTensor1D(6);
    tensor_t *floatWire = buildFloatTensor1D(6);
    ASSERT_EXITS_WITH_FAILURE(reluFns.backward(reluLayer, floatWire, floatWire, bfpWire, NULL));

    freeTensor(floatWire);
    freeTensor(bfpWire);
    freeReluLayer(reluLayer);
    freeQuantization(floatQ);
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
 * writes (the values of testReluBackwardFloat). */
void testReluBackwardFloatAliasedMatchesDisjoint(void) {
    size_t dims[] = {6};
    size_t order[] = {0};
    shape_t fwdShape = {.numberOfDimensions = 1, .dimensions = dims, .orderOfDimensions = order};
    shape_t lossShape = fwdShape;
    shape_t propLossShape = fwdShape;
    quantization_t fwdQ;
    quantization_t lossQ;
    quantization_t propLossQ;
    initFloat32Quantization(&fwdQ);
    initFloat32Quantization(&lossQ);
    initFloat32Quantization(&propLossQ);
    reluConfig_t cfg = {0};
    cfg.propLossMath = (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY};
    layerConfig_t lc = {.relu = &cfg};
    layer_t layer = {.type = RELU, .config = &lc};
    float fwdData[6] = {-1.f, 0.f, 1.f, 2.f, 5.f, -6.f};
    tensor_t forwardInput;
    setTensorValues(&forwardInput, (uint8_t *)fwdData, &fwdShape, &fwdQ, NULL);

    float lossData[6] = {0.f, 2.f, -4.f, 6.f, 3.f, 2.f};
    float disjointData[6] = {0};
    tensor_t loss;
    tensor_t propLoss;
    setTensorValues(&loss, (uint8_t *)lossData, &lossShape, &lossQ, NULL);
    setTensorValues(&propLoss, (uint8_t *)disjointData, &propLossShape, &propLossQ, NULL);
    reluBackward(&layer, &forwardInput, &loss, &propLoss, NULL);

    float block[6] = {0.f, 2.f, -4.f, 6.f, 3.f, 2.f};
    tensor_t aliasLoss;
    tensor_t aliasPropLoss;
    initTwoHeadersOverOneBlock(block, &lossShape, &lossQ, &propLossShape, &propLossQ, &aliasLoss,
                               &aliasPropLoss);
    reluBackward(&layer, &forwardInput, &aliasLoss, &aliasPropLoss, NULL);

    float expected[6] = {0.f, 0.f, -4.f, 6.f, 3.f, 0.f};
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(expected, disjointData, 6);
    TEST_ASSERT_EQUAL_MEMORY(disjointData, block, sizeof block);
}

/* The SYM_INT32 backward copies codes index by index and the scale from loss's
 * qConfig into propLoss's. Aliased, the codes equal the disjoint run's, the
 * propLoss scale is bit-equal to it, and the loss header's scale is unchanged. */
void testReluBackwardSymInt32AliasedMatchesDisjoint(void) {
    const float lossScale = 0.25f;
    size_t dims[] = {6};
    size_t order[] = {0};
    shape_t fwdShape = {.numberOfDimensions = 1, .dimensions = dims, .orderOfDimensions = order};
    shape_t lossShape = fwdShape;
    shape_t propLossShape = fwdShape;
    symInt32QConfig_t qc[5];
    quantization_t q[5]; /* forwardInput, loss, propLoss, aliased loss, aliased propLoss */
    for (size_t i = 0; i < 5; i++) {
        initSymInt32QConfig(HALF_AWAY, &qc[i]);
        qc[i].scale = odtTestScale(1.f);
        initSymInt32Quantization(&qc[i], &q[i]);
    }
    qc[1].scale = odtTestScale(lossScale);
    qc[3].scale = odtTestScale(lossScale);
    reluConfig_t cfg = {0};
    cfg.propLossMath = (arithmetic_t){.type = ARITH_SYM_INT32, .roundingMode = HALF_AWAY};
    layerConfig_t lc = {.relu = &cfg};
    layer_t layer = {.type = RELU, .config = &lc};
    int32_t fwdCodes[6] = {-1, 0, 1, 2, 5, -6};
    tensor_t forwardInput;
    setTensorValues(&forwardInput, (uint8_t *)fwdCodes, &fwdShape, &q[0], NULL);

    int32_t lossCodes[6] = {0, 2, -4, 6, 3, 2};
    int32_t disjointCodes[6] = {0};
    tensor_t loss;
    tensor_t propLoss;
    setTensorValues(&loss, (uint8_t *)lossCodes, &lossShape, &q[1], NULL);
    setTensorValues(&propLoss, (uint8_t *)disjointCodes, &propLossShape, &q[2], NULL);
    reluBackward(&layer, &forwardInput, &loss, &propLoss, NULL);

    int32_t block[6] = {0, 2, -4, 6, 3, 2};
    tensor_t aliasLoss;
    tensor_t aliasPropLoss;
    initTwoHeadersOverOneBlock(block, &lossShape, &q[3], &propLossShape, &q[4], &aliasLoss,
                               &aliasPropLoss);
    reluBackward(&layer, &forwardInput, &aliasLoss, &aliasPropLoss, NULL);

    int32_t expected[6] = {0, 0, -4, 6, 3, 0};
    TEST_ASSERT_EQUAL_INT32_ARRAY(expected, disjointCodes, 6);
    TEST_ASSERT_EQUAL_MEMORY(disjointCodes, block, sizeof block);
    TEST_ASSERT_EQUAL_MEMORY(&qc[2].scale, &qc[4].scale, sizeof(odtScale_t));
    TEST_ASSERT_EQUAL_MEMORY(&lossScale, &(float){odtScaleToFloat(qc[3].scale)}, sizeof(float));
}

/* ---- RELU6 ------------------------------------------------------------------------------- */

typedef struct {
    size_t dims[1];
    size_t order[1];
    shape_t shape;
    symInt32QConfig_t qc;
    quantization_t q;
    tensor_t t;
} symWire_t;

/* A rank-1 SYM_INT32 wire over caller codes, at a stored scale and declared width. */
static tensor_t *symWireInit(symWire_t *w, int32_t *codes, size_t n, odtScale_t scale,
                             uint8_t qMaxBits) {
    w->dims[0] = n;
    w->order[0] = 0;
    w->shape =
        (shape_t){.dimensions = w->dims, .numberOfDimensions = 1, .orderOfDimensions = w->order};
    initSymInt32QConfig(HALF_AWAY, &w->qc);
    w->qc.scale = scale;
    w->qc.qMaxBits = qMaxBits;
    initSymInt32Quantization(&w->qc, &w->q);
    setTensorValues(&w->t, (uint8_t *)codes, &w->shape, &w->q, NULL);
    return &w->t;
}

/* Runs the SYM_INT32 forward of a RELU6 on codes at scale s; returns the output's stored scale. */
static float relu6ForwardSym(int32_t *in, int32_t *out, size_t n, odtScale_t s, uint8_t bits) {
    reluConfig_t cfg = {0};
    cfg.forwardMath = (arithmetic_t){.type = ARITH_SYM_INT32, .roundingMode = HALF_AWAY};
    layerConfig_t lc = {.relu = &cfg};
    layer_t layer = {.type = RELU6, .config = &lc};
    symWire_t inW;
    symWire_t outW;
    tensor_t *input = symWireInit(&inW, in, n, s, bits);
    tensor_t *output = symWireInit(&outW, out, n, odtTestScale(1.f), bits);
    layerFunctions[RELU6].forward(&layer, input, output, NULL);
    return odtScaleToFloat(outW.qc.scale);
}

void testRelu6ForwardFloat32ClampsToZeroAndSix(void) {
    quantization_t *floatQ = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    layer_t *layer = relu6LayerInit(&lq);
    TEST_ASSERT_EQUAL_INT(RELU6, layer->type);
    tensor_t *input = buildFloatTensor1D(6);
    tensor_t *output = buildFloatTensor1D(6);
    tensorFillFromFloatBuffer(input, (float[]){-1.f, 0.f, 0.5f, 5.999f, 6.f, 7.5f}, 6);

    layerFunctions[RELU6].forward(layer, input, output, NULL);

    float expected[6] = {0.f, 0.f, 0.5f, 5.999f, 6.f, 6.f};
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(expected, (float *)output->data, 6);
    freeTensor(output);
    freeTensor(input);
    freeReluLayer(layer);
    freeQuantization(floatQ);
}

/* PyTorch's hardtanh_backward: dy passes only strictly inside (0, 6), so both edges get 0. */
void testRelu6BackwardFloat32PassesOnlyStrictlyInside(void) {
    quantization_t *floatQ = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    layer_t *layer = relu6LayerInitOwning(&lq);
    tensor_t *x = buildFloatTensor1D(6);
    tensor_t *dy = buildFloatTensor1D(6);
    tensor_t *dx = buildFloatTensor1D(6);
    tensorFillFromFloatBuffer(x, (float[]){-1.f, 0.f, 0.5f, 5.999f, 6.f, 7.5f}, 6);
    tensorFillFromFloatBuffer(dy, (float[]){1.f, 1.f, 1.f, 1.f, 1.f, 1.f}, 6);

    layerFunctions[RELU6].backward(layer, x, dy, dx, NULL);

    float expected[6] = {0.f, 0.f, 1.f, 1.f, 0.f, 0.f};
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(expected, (float *)dx->data, 6);
    freeTensor(dx);
    freeTensor(dy);
    freeTensor(x);
    freeReluLayer(layer);
    freeQuantization(floatQ);
}

/* At s = 0.25 the value 6 is code 24 exactly; the output keeps the input's grid. */
void testRelu6ForwardSymInt32ClampsAtTheCodeOfSix(void) {
    int32_t in[7] = {-3, 0, 5, 23, 24, 25, 100};
    int32_t out[7] = {-9, -9, -9, -9, -9, -9, -9};
    float outScale = relu6ForwardSym(in, out, 7, odtTestScale(0.25f), 16);
    int32_t expected[7] = {0, 0, 5, 23, 24, 24, 24};
    TEST_ASSERT_EQUAL_INT32_ARRAY(expected, out, 7);
    TEST_ASSERT_EQUAL_FLOAT(0.25f, outScale);
}

/* 6 / 0.3125 = 19.2: the ceiling is the nearest code, 19 (value 5.9375). */
void testRelu6ForwardSymInt32OffGridCeilingRoundsToNearestCode(void) {
    int32_t in[4] = {18, 19, 20, 25};
    int32_t out[4] = {0};
    relu6ForwardSym(in, out, 4, odtTestScale(0.3125f), 16);
    int32_t expected[4] = {18, 19, 19, 19};
    TEST_ASSERT_EQUAL_INT32_ARRAY(expected, out, 4);
}

/* 6 / 4 = 1.5 exactly: half away from zero gives 2, truncation would give 1. */
void testRelu6ForwardSymInt32HalfWayCeilingRoundsAway(void) {
    int32_t in[3] = {1, 2, 3};
    int32_t out[3] = {0};
    relu6ForwardSym(in, out, 3, odtTestScale(4.f), 16);
    int32_t expected[3] = {1, 2, 2};
    TEST_ASSERT_EQUAL_INT32_ARRAY(expected, out, 3);
}

/* 6 / 0.01 = 600 > 127: on an 8-bit grid the ceiling never fires, only the floor does. */
void testRelu6ForwardSymInt32CeilingAboveRangeNeverClamps(void) {
    int32_t in[2] = {-5, 127};
    int32_t out[2] = {0};
    odtScale_t s = odtScaleFromFloat(canonFixedScale(0.01f), ODT_SCALE_NEAREST);
    relu6ForwardSym(in, out, 2, s, 8);
    int32_t expected[2] = {0, 127};
    TEST_ASSERT_EQUAL_INT32_ARRAY(expected, out, 2);
}

/* The ceiling comes from the forward input's scale (0.25 -> c6 = 24); dy sits on another grid
 * (0.5, whose c6 would be 12), so a ceiling built from dy's scale shows. dx takes dy's scale. */
void testRelu6BackwardSymInt32PassesOnlyInsideTheCodeRange(void) {
    reluConfig_t cfg = {0};
    cfg.propLossMath = (arithmetic_t){.type = ARITH_SYM_INT32, .roundingMode = HALF_AWAY};
    layerConfig_t lc = {.relu = &cfg};
    layer_t layer = {.type = RELU6, .config = &lc};
    int32_t xCodes[5] = {0, 1, 23, 24, 25};
    int32_t dyCodes[5] = {5, 6, 7, 8, 9};
    int32_t dxCodes[5] = {-9, -9, -9, -9, -9};
    symWire_t xW;
    symWire_t dyW;
    symWire_t dxW;
    tensor_t *x = symWireInit(&xW, xCodes, 5, odtTestScale(0.25f), 16);
    tensor_t *dy = symWireInit(&dyW, dyCodes, 5, odtTestScale(0.5f), 16);
    tensor_t *dx = symWireInit(&dxW, dxCodes, 5, odtTestScale(1.f), 16);

    layerFunctions[RELU6].backward(&layer, x, dy, dx, NULL);

    int32_t expected[5] = {0, 6, 7, 0, 0};
    TEST_ASSERT_EQUAL_INT32_ARRAY(expected, dxCodes, 5);
    TEST_ASSERT_EQUAL_FLOAT(0.5f, odtScaleToFloat(dxW.qc.scale));
}

/* Biased exponents (bias 127): 125 is E = -2, so c6 = 6 * 2^2 = 24; 128 is E = 1, so c6 = 3.
 * Each block clamps at its own ceiling and both exponents are copied. */
void testRelu6ForwardBfpClampsPerBlockCeiling(void) {
    reluConfig_t cfg = {0};
    cfg.forwardMath = (arithmetic_t){.type = ARITH_BFP, .roundingMode = HALF_AWAY};
    layerConfig_t lc = {.relu = &cfg};
    layer_t layer = {.type = RELU6, .config = &lc};
    size_t dims[] = {1, 8};
    int32_t inCodes[8] = {-1, 10, 24, 30, 2, 3, 4, -5};
    uint8_t inExps[2] = {125, 128};
    int32_t outCodes[8] = {-9, -9, -9, -9, -9, -9, -9, -9};
    uint8_t outExps[2] = {127, 127};
    tensor_t *input = buildBfpWireWithCodes(dims, 2, 8, 8, 2, 4, inCodes, inExps);
    tensor_t *output = buildBfpWireWithCodes(dims, 2, 8, 8, 2, 4, outCodes, outExps);

    layerFunctions[RELU6].forward(&layer, input, output, NULL);

    int32_t got[8];
    unpackSignExtend(output->data, 8, 0, got, 8);
    int32_t expected[8] = {0, 10, 24, 24, 2, 3, 3, 0};
    TEST_ASSERT_EQUAL_INT32_ARRAY(expected, got, 8);
    bfpQConfig_t *outQC = output->quantization->qConfig;
    TEST_ASSERT_EQUAL_UINT8(125, outQC->exponents[0]);
    TEST_ASSERT_EQUAL_UINT8(128, outQC->exponents[1]);
    freeTensor(output);
    freeTensor(input);
}

/* E = 2 (stored 129): 6 * 2^-2 = 1.5 rounds half away to code 2; a plain right shift gives 1. */
void testRelu6ForwardBfpPositiveExponentCeilingRoundsAway(void) {
    reluConfig_t cfg = {0};
    cfg.forwardMath = (arithmetic_t){.type = ARITH_BFP, .roundingMode = HALF_AWAY};
    layerConfig_t lc = {.relu = &cfg};
    layer_t layer = {.type = RELU6, .config = &lc};
    size_t dims[] = {1, 3};
    int32_t inCodes[3] = {1, 2, 3};
    uint8_t inExps[1] = {129};
    tensor_t *input = buildBfpWireWithCodes(dims, 2, 8, 8, 1, 0, inCodes, inExps);
    tensor_t *output = buildBfpWireWithCodes(dims, 2, 8, 8, 1, 0, NULL, NULL);

    layerFunctions[RELU6].forward(&layer, input, output, NULL);

    int32_t got[3];
    unpackSignExtend(output->data, 8, 0, got, 3);
    int32_t expected[3] = {1, 2, 2};
    TEST_ASSERT_EQUAL_INT32_ARRAY(expected, got, 3);
    freeTensor(output);
    freeTensor(input);
}

/* The mask uses the forward input's block ceilings (E = -2 -> 24, E = 1 -> 3). dy carries other
 * exponents on the same blocks (E = 0 -> 6, E = -3 -> 48), so a ceiling built from dy's exponent
 * keeps or drops different positions. dx takes dy's exponents. */
void testRelu6BackwardBfpUsesTheForwardInputBlockCeiling(void) {
    reluConfig_t cfg = {0};
    cfg.propLossMath = (arithmetic_t){.type = ARITH_BFP, .roundingMode = HALF_AWAY};
    layerConfig_t lc = {.relu = &cfg};
    layer_t layer = {.type = RELU6, .config = &lc};
    size_t dims[] = {1, 8};
    int32_t xCodes[8] = {0, 10, 24, 30, 2, 3, 4, -5};
    uint8_t xExps[2] = {125, 128};
    int32_t dyCodes[8] = {7, -8, 9, 10, 11, -12, 13, 14};
    uint8_t dyExps[2] = {127, 124};
    int32_t dxCodes[8] = {-9, -9, -9, -9, -9, -9, -9, -9};
    uint8_t dxExps[2] = {127, 127};
    tensor_t *x = buildBfpWireWithCodes(dims, 2, 8, 8, 2, 4, xCodes, xExps);
    tensor_t *dy = buildBfpWireWithCodes(dims, 2, 8, 8, 2, 4, dyCodes, dyExps);
    tensor_t *dx = buildBfpWireWithCodes(dims, 2, 8, 8, 2, 4, dxCodes, dxExps);

    layerFunctions[RELU6].backward(&layer, x, dy, dx, NULL);

    int32_t got[8];
    unpackSignExtend(dx->data, 8, 0, got, 8);
    int32_t expected[8] = {0, -8, 0, 0, 11, 0, 0, 0};
    TEST_ASSERT_EQUAL_INT32_ARRAY(expected, got, 8);
    bfpQConfig_t *dxQC = dx->quantization->qConfig;
    TEST_ASSERT_EQUAL_UINT8(127, dxQC->exponents[0]);
    TEST_ASSERT_EQUAL_UINT8(124, dxQC->exponents[1]);
    freeTensor(dx);
    freeTensor(dy);
    freeTensor(x);
}

/* An in-place dx plan binds RELU6's dy and dx to one block (two headers, own qConfigs): the
 * aliased run leaves the disjoint run's codes, and dx's header takes dy's scale. */
void testRelu6BackwardSymInt32AliasedMatchesDisjoint(void) {
    reluConfig_t cfg = {0};
    cfg.propLossMath = (arithmetic_t){.type = ARITH_SYM_INT32, .roundingMode = HALF_AWAY};
    layerConfig_t lc = {.relu = &cfg};
    layer_t layer = {.type = RELU6, .config = &lc};
    int32_t xCodes[5] = {0, 1, 23, 24, 25};
    int32_t block[5] = {5, 6, 7, 8, 9};
    symWire_t xW;
    symWire_t dyW;
    symWire_t dxW;
    tensor_t *x = symWireInit(&xW, xCodes, 5, odtTestScale(0.25f), 16);
    tensor_t *dy = symWireInit(&dyW, block, 5, odtTestScale(0.5f), 16);
    tensor_t *dx = symWireInit(&dxW, block, 5, odtTestScale(1.f), 16);

    layerFunctions[RELU6].backward(&layer, x, dy, dx, NULL);

    int32_t expected[5] = {0, 6, 7, 0, 0};
    TEST_ASSERT_EQUAL_INT32_ARRAY(expected, block, 5);
    TEST_ASSERT_EQUAL_FLOAT(0.5f, odtScaleToFloat(dxW.qc.scale));
    TEST_ASSERT_EQUAL_FLOAT(0.5f, odtScaleToFloat(dyW.qc.scale));
}

/* Runs the BFP backward of a RELU6 over one per-tensor block of four codes (m = 8, bias 127) at
 * the forward input's stored exponent, dy = 5 everywhere, and writes dx's codes into got. */
static void relu6BackwardBfpBlock(int32_t *xCodes, uint8_t xExp, int32_t *got) {
    reluConfig_t cfg = {0};
    cfg.propLossMath = (arithmetic_t){.type = ARITH_BFP, .roundingMode = HALF_AWAY};
    layerConfig_t lc = {.relu = &cfg};
    layer_t layer = {.type = RELU6, .config = &lc};
    size_t dims[] = {1, 4};
    int32_t dyCodes[4] = {5, 5, 5, 5};
    uint8_t dyExp[1] = {127};
    tensor_t *x = buildBfpWireWithCodes(dims, 2, 8, 8, 1, 0, xCodes, &xExp);
    tensor_t *dy = buildBfpWireWithCodes(dims, 2, 8, 8, 1, 0, dyCodes, dyExp);
    tensor_t *dx = buildBfpWireWithCodes(dims, 2, 8, 8, 1, 0, NULL, NULL);
    layerFunctions[RELU6].backward(&layer, x, dy, dx, NULL);
    unpackSignExtend(dx->data, 8, 0, got, 4);
    freeTensor(dx);
    freeTensor(dy);
    freeTensor(x);
}

/* E = -5 (stored 122): 6 is code 192, above qMax 127, so every code of the block lies below 6.
 * The block maximum 127 (about 3.97) must keep its gradient like any other positive code. */
void testRelu6BackwardBfpKeepsTheBlockMaximumWhenSixIsAboveTheRange(void) {
    int32_t got[4];
    relu6BackwardBfpBlock((int32_t[]){127, 126, 1, 0}, 122, got);
    int32_t expected[4] = {5, 5, 5, 0};
    TEST_ASSERT_EQUAL_INT32_ARRAY(expected, got, 4);
}

/* E = -4 (stored 123): 6 is code 96, inside the range, so x == 6 gets 0 (strict <, as PyTorch),
 * and so does anything above it. */
void testRelu6BackwardBfpDropsTheCodeOfSixWhenSixIsInRange(void) {
    int32_t got[4];
    relu6BackwardBfpBlock((int32_t[]){95, 96, 127, 0}, 123, got);
    int32_t expected[4] = {5, 0, 0, 0};
    TEST_ASSERT_EQUAL_INT32_ARRAY(expected, got, 4);
}

/* ---- packed SYM / ASYM wires (code domain, ARITH_SYM_INT32) ------------------------------ */

static layer_t symCodeLayer(layerType_t type, reluConfig_t *cfg, layerConfig_t *lc) {
    *cfg = (reluConfig_t){0};
    cfg->forwardMath = (arithmetic_t){.type = ARITH_SYM_INT32, .roundingMode = HALF_AWAY};
    cfg->propLossMath = cfg->forwardMath;
    lc->relu = cfg;
    return (layer_t){.type = type, .config = lc};
}

/* ASYM value 0 is code z: Relu clamps there, and the output keeps the input's scale and z. */
void testReluForwardAsymClampsAtTheZeroPoint(void) {
    reluConfig_t cfg;
    layerConfig_t lc;
    layer_t layer = symCodeLayer(RELU, &cfg, &lc);
    packedWire_t inW;
    packedWire_t outW;
    tensor_t *in = packedWireInit(&inW, ASYM, 8, (int32_t[]){3, 10, 11, 200}, 4, 0.5f, 10);
    tensor_t *out = packedWireInit(&outW, ASYM, 8, (int32_t[]){7, 7, 7, 7}, 4, 1.f, 0);

    reluForward(&layer, in, out, NULL);

    int32_t got[4];
    packedWireCodes(&outW, got);
    TEST_ASSERT_EQUAL_INT32_ARRAY(((int32_t[]){10, 10, 11, 200}), got, 4);
    TEST_ASSERT_EQUAL_FLOAT(0.5f, packedWireScale(&outW));
    TEST_ASSERT_EQUAL_UINT16(10, outW.zeroPoint);
}

/* Packed SYM 8 follows the SYM_INT32 @8 rule code for code, the scale copied. */
void testReluForwardPackedSymMatchesSymInt32Path(void) {
    reluConfig_t cfg;
    layerConfig_t lc;
    layer_t layer = symCodeLayer(RELU, &cfg, &lc);
    int32_t codes[6] = {-128, -1, 0, 1, 64, 127};
    packedWire_t inW;
    packedWire_t outW;
    tensor_t *in = packedWireInit(&inW, SYM, 8, codes, 6, 0.125f, 0);
    tensor_t *out = packedWireInit(&outW, SYM, 8, (int32_t[]){5, 5, 5, 5, 5, 5}, 6, 1.f, 0);
    reluForward(&layer, in, out, NULL);

    int32_t symIn[6];
    int32_t symOut[6] = {9, 9, 9, 9, 9, 9};
    memcpy(symIn, codes, sizeof symIn);
    symWire_t inS;
    symWire_t outS;
    reluForward(&layer, symWireInit(&inS, symIn, 6, odtTestScale(0.125f), 8),
                symWireInit(&outS, symOut, 6, odtTestScale(1.f), 8), NULL);

    int32_t got[6];
    packedWireCodes(&outW, got);
    TEST_ASSERT_EQUAL_INT32_ARRAY(symOut, got, 6);
    TEST_ASSERT_EQUAL_FLOAT(odtScaleToFloat(outS.qc.scale), packedWireScale(&outW));
}

/* s = 0.25 puts 6 at c6 = 24 codes above z = 10, so the ceiling is code 34. */
void testRelu6ForwardAsymClampsToZeroPointPlusCeiling(void) {
    reluConfig_t cfg;
    layerConfig_t lc;
    layer_t layer = symCodeLayer(RELU6, &cfg, &lc);
    packedWire_t inW;
    packedWire_t outW;
    tensor_t *in = packedWireInit(&inW, ASYM, 8, (int32_t[]){3, 33, 34, 40}, 4, 0.25f, 10);
    tensor_t *out = packedWireInit(&outW, ASYM, 8, (int32_t[]){0, 0, 0, 0}, 4, 1.f, 0);

    relu6Forward(&layer, in, out, NULL);

    int32_t got[4];
    packedWireCodes(&outW, got);
    TEST_ASSERT_EQUAL_INT32_ARRAY(((int32_t[]){10, 33, 34, 34}), got, 4);
    TEST_ASSERT_EQUAL_FLOAT(0.25f, packedWireScale(&outW));
    TEST_ASSERT_EQUAL_UINT16(10, outW.zeroPoint);
}

/* At s = 0.03125 the code of 6 is 192 above z = 100, past the 8-bit top 255: the ceiling never
 * fires forward, and backward keeps the top code (its value is below 6). */
void testRelu6AsymCeilingAboveTheCodeRangeNeverFires(void) {
    reluConfig_t cfg;
    layerConfig_t lc;
    layer_t layer = symCodeLayer(RELU6, &cfg, &lc);
    packedWire_t inW;
    packedWire_t outW;
    tensor_t *in = packedWireInit(&inW, ASYM, 8, (int32_t[]){99, 254, 255}, 3, 0.03125f, 100);
    tensor_t *out = packedWireInit(&outW, ASYM, 8, (int32_t[]){0, 0, 0}, 3, 1.f, 0);
    relu6Forward(&layer, in, out, NULL);
    int32_t got[3];
    packedWireCodes(&outW, got);
    TEST_ASSERT_EQUAL_INT32_ARRAY(((int32_t[]){100, 254, 255}), got, 3);

    packedWire_t dyW;
    packedWire_t dxW;
    tensor_t *dy = packedWireInit(&dyW, SYM, 8, (int32_t[]){5, 6, 7}, 3, 0.5f, 0);
    tensor_t *dx = packedWireInit(&dxW, SYM, 8, (int32_t[]){9, 9, 9}, 3, 1.f, 0);
    relu6Backward(&layer, in, dy, dx, NULL);
    packedWireCodes(&dxW, got);
    TEST_ASSERT_EQUAL_INT32_ARRAY(((int32_t[]){0, 6, 7}), got, 3);
}

/* The mask is z < x < z + c6 on the forward input's codes (z = 10, c6 = 24); dy and dx are
 * packed SYM gradients on their own grid, and dx takes dy's scale. */
void testRelu6BackwardAsymMasksStrictlyInside(void) {
    reluConfig_t cfg;
    layerConfig_t lc;
    layer_t layer = symCodeLayer(RELU6, &cfg, &lc);
    packedWire_t xW;
    packedWire_t dyW;
    packedWire_t dxW;
    tensor_t *x = packedWireInit(&xW, ASYM, 8, (int32_t[]){10, 11, 33, 34}, 4, 0.25f, 10);
    tensor_t *dy = packedWireInit(&dyW, SYM, 8, (int32_t[]){5, 6, 7, 8}, 4, 0.5f, 0);
    tensor_t *dx = packedWireInit(&dxW, SYM, 8, (int32_t[]){9, 9, 9, 9}, 4, 1.f, 0);

    relu6Backward(&layer, x, dy, dx, NULL);

    int32_t got[4];
    packedWireCodes(&dxW, got);
    TEST_ASSERT_EQUAL_INT32_ARRAY(((int32_t[]){0, 6, 7, 0}), got, 4);
    TEST_ASSERT_EQUAL_FLOAT(0.5f, packedWireScale(&dxW));
}

/* An ASYM gradient's 0 is its own zero point: a masked element of dx holds dy's z (20), not 0
 * and not the forward input's z (10); dx takes dy's scale and z. */
void testReluBackwardAsymGradMasksToTheGradsZeroPoint(void) {
    reluConfig_t cfg;
    layerConfig_t lc;
    layer_t layer = symCodeLayer(RELU, &cfg, &lc);
    packedWire_t xW;
    packedWire_t dyW;
    packedWire_t dxW;
    tensor_t *x = packedWireInit(&xW, ASYM, 8, (int32_t[]){9, 10, 11, 60}, 4, 0.25f, 10);
    tensor_t *dy = packedWireInit(&dyW, ASYM, 8, (int32_t[]){1, 2, 3, 40}, 4, 0.5f, 20);
    tensor_t *dx = packedWireInit(&dxW, ASYM, 8, (int32_t[]){99, 99, 99, 99}, 4, 1.f, 0);

    reluBackward(&layer, x, dy, dx, NULL);

    int32_t got[4];
    packedWireCodes(&dxW, got);
    TEST_ASSERT_EQUAL_INT32_ARRAY(((int32_t[]){20, 20, 3, 40}), got, 4);
    TEST_ASSERT_EQUAL_FLOAT(0.5f, packedWireScale(&dxW));
    TEST_ASSERT_EQUAL_UINT16(20, dxW.zeroPoint);
}

/* A SYM_INT32 dy into a packed SYM dx keeps codes and scale: the in-place-ineligible pair the
 * remat table gives its own bytes. */
void testReluBackwardSymInt32DyIntoPackedSymDx(void) {
    reluConfig_t cfg;
    layerConfig_t lc;
    layer_t layer = symCodeLayer(RELU, &cfg, &lc);
    int32_t xCodes[4] = {-3, 0, 2, 7};
    int32_t dyCodes[4] = {-100, 50, -7, 127};
    symWire_t xW;
    symWire_t dyW;
    packedWire_t dxW;
    tensor_t *x = symWireInit(&xW, xCodes, 4, odtTestScale(0.5f), 8);
    tensor_t *dy = symWireInit(&dyW, dyCodes, 4, odtTestScale(0.0625f), 8);
    tensor_t *dx = packedWireInit(&dxW, SYM, 8, (int32_t[]){1, 1, 1, 1}, 4, 1.f, 0);

    reluBackward(&layer, x, dy, dx, NULL);

    int32_t got[4];
    packedWireCodes(&dxW, got);
    TEST_ASSERT_EQUAL_INT32_ARRAY(((int32_t[]){0, 0, -7, 127}), got, 4);
    TEST_ASSERT_EQUAL_FLOAT(0.0625f, packedWireScale(&dxW));
}

/* ASYM codes carry a zero point a code copy cannot drop: an ASYM wire next to a SYM one dies. */
void testReluForwardRefusesAnAsymToSymPair(void) {
    reluConfig_t cfg;
    layerConfig_t lc;
    layer_t layer = symCodeLayer(RELU, &cfg, &lc);
    packedWire_t inW;
    packedWire_t outW;
    tensor_t *in = packedWireInit(&inW, ASYM, 8, (int32_t[]){3, 10}, 2, 0.5f, 10);
    tensor_t *out = packedWireInit(&outW, SYM, 8, (int32_t[]){0, 0}, 2, 1.f, 0);
    ASSERT_EXITS_WITH_OUTPUT(1, "ReLU forward: an ASYM wire pairs only with an ASYM wire",
                             reluForward(&layer, in, out, NULL));
}

/* A uniform packed profile derives FLOAT32 math (arithmeticFromQuantization); the factories run
 * a packed wire in the code domain instead, as Dropout does, so a Relu and a ReLU6 built from
 * the same lq as their neighbours run their first forward. */
static void assertFactoryRunsPackedForward(layerType_t type, qtype_t dtype) {
    quantization_t *q =
        dtype == SYM ? quantizationInitSym(8, HALF_AWAY) : quantizationInitAsym(8, HALF_AWAY);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    layer_t *layer = type == RELU ? reluLayerInit(&lq) : relu6LayerInit(&lq);
    TEST_ASSERT_EQUAL_INT(ARITH_SYM_INT32, layer->config->relu->forwardMath.type);
    TEST_ASSERT_EQUAL_INT(ARITH_SYM_INT32, layer->config->relu->propLossMath.type);
    packedWire_t inW;
    packedWire_t outW;
    uint16_t z = dtype == ASYM ? 10u : 0u;
    tensor_t *in =
        packedWireInit(&inW, dtype, 8, (int32_t[]){(int32_t)z - 3, (int32_t)z + 5}, 2, 0.5f, z);
    tensor_t *out = packedWireInit(&outW, dtype, 8, (int32_t[]){0, 0}, 2, 1.f, 0);
    layerFunctions[type].forward(layer, in, out, NULL);
    int32_t got[2];
    packedWireCodes(&outW, got);
    TEST_ASSERT_EQUAL_INT32_ARRAY(((int32_t[]){(int32_t)z, (int32_t)z + 5}), got, 2);
    freeReluLayer(layer);
    freeQuantization(q);
}

void testReluFactoriesRunAPackedProfileInTheCodeDomain(void) {
    assertFactoryRunsPackedForward(RELU, SYM);
    assertFactoryRunsPackedForward(RELU, ASYM);
    assertFactoryRunsPackedForward(RELU6, SYM);
    assertFactoryRunsPackedForward(RELU6, ASYM);
}

/* The backward's dx carries its dy's config (remat D63); the mask reads the forward input in its
 * own dtype. Packed ASYM codes (z = 10) mask a FLOAT32 gradient under either declared math. */
void testReluFamilyMasksAFloat32GradientWithPackedCodes(void) {
    reluConfig_t cfg;
    layerConfig_t lc;
    layer_t relu = symCodeLayer(RELU, &cfg, &lc);
    packedWire_t xW;
    tensor_t *x = packedWireInit(&xW, ASYM, 8, (int32_t[]){9, 10, 11, 200}, 4, 0.25f, 10);
    tensor_t *dy = buildFloatTensor1D(4);
    tensor_t *dx = buildFloatTensor1D(4);
    memcpy(dy->data, (float[]){1.f, 2.f, 3.f, 4.f}, sizeof(float[4]));
    reluBackward(&relu, x, dy, dx, NULL);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(((float[]){0.f, 0.f, 3.f, 4.f}), (float *)dx->data, 4);

    /* s = 0.25: the ceiling code 6 / s = 24 above z, so above-z codes 1 and 23 pass, 24 not. */
    layer_t relu6 = symCodeLayer(RELU6, &cfg, &lc);
    cfg.propLossMath = (arithmetic_t){ARITH_FLOAT32, HALF_AWAY};
    (void)packedWireInit(&xW, ASYM, 8, (int32_t[]){10, 11, 33, 34}, 4, 0.25f, 10);
    relu6Backward(&relu6, x, dy, dx, NULL);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(((float[]){0.f, 2.f, 3.f, 0.f}), (float *)dx->data, 4);
    freeTensor(dx);
    freeTensor(dy);
}

/* The other direction: FLOAT32 activations mask packed SYM gradient codes (masked: dy's zero). */
void testReluMasksPackedGradientCodesWithFloat32Activations(void) {
    reluConfig_t cfg = {0};
    cfg.forwardMath = (arithmetic_t){ARITH_FLOAT32, HALF_AWAY};
    cfg.propLossMath = cfg.forwardMath;
    layerConfig_t lc = {.relu = &cfg};
    layer_t relu = {.type = RELU, .config = &lc};
    tensor_t *x = buildFloatTensor1D(4);
    memcpy(x->data, (float[]){-1.f, 2.f, 0.5f, 0.f}, sizeof(float[4]));
    packedWire_t dyW;
    packedWire_t dxW;
    tensor_t *dy = packedWireInit(&dyW, SYM, 8, (int32_t[]){5, 6, -7, 8}, 4, 0.5f, 0);
    tensor_t *dx = packedWireInit(&dxW, SYM, 8, (int32_t[]){1, 1, 1, 1}, 4, 1.f, 0);
    reluBackward(&relu, x, dy, dx, NULL);
    int32_t got[4];
    packedWireCodes(&dxW, got);
    TEST_ASSERT_EQUAL_INT32_ARRAY(((int32_t[]){0, 6, -7, 0}), got, 4);
    TEST_ASSERT_EQUAL_FLOAT(0.5f, packedWireScale(&dxW));
    freeTensor(x);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(testRelu6ForwardFloat32ClampsToZeroAndSix);
    RUN_TEST(testRelu6BackwardFloat32PassesOnlyStrictlyInside);
    RUN_TEST(testRelu6ForwardSymInt32ClampsAtTheCodeOfSix);
    RUN_TEST(testRelu6ForwardSymInt32OffGridCeilingRoundsToNearestCode);
    RUN_TEST(testRelu6ForwardSymInt32HalfWayCeilingRoundsAway);
    RUN_TEST(testRelu6ForwardSymInt32CeilingAboveRangeNeverClamps);
    RUN_TEST(testRelu6BackwardSymInt32PassesOnlyInsideTheCodeRange);
    RUN_TEST(testRelu6ForwardBfpClampsPerBlockCeiling);
    RUN_TEST(testRelu6ForwardBfpPositiveExponentCeilingRoundsAway);
    RUN_TEST(testRelu6BackwardBfpUsesTheForwardInputBlockCeiling);
    RUN_TEST(testRelu6BackwardSymInt32AliasedMatchesDisjoint);
    RUN_TEST(testRelu6BackwardBfpKeepsTheBlockMaximumWhenSixIsAboveTheRange);
    RUN_TEST(testRelu6BackwardBfpDropsTheCodeOfSixWhenSixIsInRange);
    RUN_TEST(testReluForwardFloat);
    RUN_TEST(testReluForwardSymInt32);

    RUN_TEST(testReluBackwardFloat);
    RUN_TEST(testReluBackwardSymInt32);
    RUN_TEST(testReluBackwardFloatAliasedMatchesDisjoint);
    RUN_TEST(testReluBackwardSymInt32AliasedMatchesDisjoint);
    RUN_TEST(testReluBackwardReadsEachWireInItsOwnDtype);
    RUN_TEST(testReluForwardBfpArmDispatchesThroughReluForward);
    RUN_TEST(testReluForwardFloat32ArmRejectsNonFloat32Wire);
    RUN_TEST(testReluForwardBfpArmRejectsNonBfpWireAndGeometryMismatch);
    RUN_TEST(testReluForwardBfpArmRejectsUnequalElementCounts);
    RUN_TEST(testReluBackwardBfpArmDispatchesThroughReluBackward);
    RUN_TEST(testReluBackwardRefusesAMixedBfpGradientPair);
    RUN_TEST(testReluBackwardBfpArmRejectsUnequalElementCounts);

    RUN_TEST(testReluLayerInitBorrowingStoresLqPointers);
    RUN_TEST(testReluLayerInitOwningDeepCopiesLqPointers);
    RUN_TEST(testReluLayerInitRejectsUnsupportedArithmetic);
    RUN_TEST(testReluForwardAsymClampsAtTheZeroPoint);
    RUN_TEST(testReluForwardPackedSymMatchesSymInt32Path);
    RUN_TEST(testRelu6ForwardAsymClampsToZeroPointPlusCeiling);
    RUN_TEST(testRelu6AsymCeilingAboveTheCodeRangeNeverFires);
    RUN_TEST(testRelu6BackwardAsymMasksStrictlyInside);
    RUN_TEST(testReluBackwardAsymGradMasksToTheGradsZeroPoint);
    RUN_TEST(testReluBackwardSymInt32DyIntoPackedSymDx);
    RUN_TEST(testReluForwardRefusesAnAsymToSymPair);
    RUN_TEST(testReluFactoriesRunAPackedProfileInTheCodeDomain);
    RUN_TEST(testReluFamilyMasksAFloat32GradientWithPackedCodes);
    RUN_TEST(testReluMasksPackedGradientCodesWithFloat32Activations);
    return UNITY_END();
}
