#define SOURCE_FILE "UNIT_TEST_LAYER_CONFIG_ACCESS"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "AdaptiveAvgPool1d.h"
#include "AdaptivePool1dApi.h"
#include "ArithmeticType.h"
#include "AvgPool1d.h"
#include "BatchNorm1d.h"
#include "Conv1d.h"
#include "Conv1dApi.h"
#include "Conv1dTransposed.h"
#include "Conv1dTransposedApi.h"
#include "Conv2d.h"
#include "DeathTest.h"
#include "Dropout.h"
#include "DropoutApi.h"
#include "FlattenApi.h"
#include "GroupNorm.h"
#include "GroupNormApi.h"
#include "LastStep.h"
#include "LastStepApi.h"
#include "Layer.h"
#include "LayerConfigAccess.h"
#include "LayerNorm.h"
#include "LayerNormApi.h"
#include "LayerQuant.h"
#include "Linear.h"
#include "LinearApi.h"
#include "MaxPool1d.h"
#include "MultiHeadAttention.h"
#include "Pool1dApi.h"
#include "QuantLayerApi.h"
#include "QuantizationApi.h"
#include "RNG.h"
#include "Relu.h"
#include "ReluApi.h"
#include "SelectToken.h"
#include "SelectTokenApi.h"
#include "Softmax.h"
#include "SoftmaxApi.h"
#include "StorageApi.h"
#include "Tensor.h"
#include "TensorApi.h"
#include "unity.h"

void setUp(void) {}
void tearDown(void) {}

/* Default arithmetic for layers with no consumed arithmetic (Flatten,
 * Quantization — arithmetic-type-split D4) and the shared arithmetic every uniform-FLOAT32-config
 * layer below derives (all uniform-profile fixtures in this file — every
 * fixture but LINEAR, which uses a divergent SYM_INT32 profile to make the
 * accessors discriminating, see testLinearAccessorsMatchConfig — use a
 * single float quantization_t, so forwardMath is always this same value for
 * real arithmetic-bearing layers too). */
static void assertUniformArithmetic(arithmetic_t a) {
    TEST_ASSERT_EQUAL(ARITH_FLOAT32, a.type);
    TEST_ASSERT_EQUAL(HALF_AWAY, a.roundingMode);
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

/* Discriminating fixture (mirrors #221's testDxWireHonorsProducerPropLossQ in
 * UnitTestCalculateGradsSequential.c): forwardMath (-> outputQ) and
 * backwardMath (-> propLossQ) are two DISTINCT SYM_INT32 objects, so this
 * test only passes if layerOutputQ/backwardWireQ each read their own arm —
 * every other fixture below shares one quantization_t across both arms and
 * would pass even if the LINEAR case of one accessor returned the other's
 * config. */
void testLinearAccessorsMatchConfig(void) {
    /* weightStorage/biasStorage stay FLOAT32: initWeightTensor/initBiasTensor
     * (PyTorch-parity random init, called unconditionally by linearLayerInit)
     * currently require FLOAT32 storage (LAYER_COMMON: requireFloat32) — a
     * pre-existing constraint orthogonal to what this fixture exercises
     * (outputQ/propLossQ pointer routing), so weight/bias storage is kept
     * real but out of the way of the forwardMath/backwardMath divergence. */
    quantization_t *qStorage = quantizationInitFloat();
    quantization_t *qA = quantizationInitSymInt32(HALF_AWAY);
    quantization_t *qB = quantizationInitSymInt32(SR_HALF_AWAY);
    layerQuant_t lq = {
        .forwardMath = arithmeticFromQuantization(qA),
        .weightGradMath = arithmeticFromQuantization(qB),
        .biasGradMath = arithmeticFromQuantization(qB),
        .propLossMath = arithmeticFromQuantization(qB),
        .outputQ = qA,
        .propLossQ = qB,
        .weightStorage = qStorage,
        .biasStorage = qStorage,
        .weightGradAccMode = OUT_ACC_DYNAMIC_RESCALE,
        .biasGradAccMode = OUT_ACC_DYNAMIC_RESCALE,
    };
    const rngKey_t initKey = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    layer_t *layer = linearLayerInit(
        &(linearInit_t){.inFeatures = 1, .outFeatures = 1, .weightInit.key = &initKey}, &lq);

    linearConfig_t *cfg = layer->config->linear;
    TEST_ASSERT_EQUAL_PTR(cfg->outputQ, layerOutputQ(layer));
    TEST_ASSERT_EQUAL_PTR(cfg->propLossQ, backwardWireQ(layer));
    TEST_ASSERT_EQUAL_PTR(qA, layerOutputQ(layer));
    TEST_ASSERT_EQUAL_PTR(qB, backwardWireQ(layer));
    arithmetic_t fm = layerForwardMath(layer);
    TEST_ASSERT_EQUAL(ARITH_SYM_INT32, fm.type);
    TEST_ASSERT_EQUAL(HALF_AWAY, fm.roundingMode);

    freeLinearLayer(layer);
    freeQuantization(qStorage);
    freeQuantization(qA);
    freeQuantization(qB);
}

void testReluAccessorsMatchConfig(void) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    layer_t *layer = reluLayerInit(&lq);

    reluConfig_t *cfg = layer->config->relu;
    TEST_ASSERT_EQUAL_PTR(cfg->outputQ, layerOutputQ(layer));
    TEST_ASSERT_EQUAL_PTR(cfg->propLossQ, backwardWireQ(layer));
    assertUniformArithmetic(layerForwardMath(layer));

    freeReluLayer(layer);
    freeQuantization(q);
}

void testConv1dAccessorsMatchConfig(void) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    const rngKey_t initKey = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    layer_t *layer = conv1dLayerInit(
        &(conv1dInit_t){
            .inChannels = 1, .outChannels = 1, .kernelSize = 1, .weightInit.key = &initKey},
        &lq);

    conv1dConfig_t *cfg = layer->config->conv1d;
    TEST_ASSERT_EQUAL_PTR(cfg->outputQ, layerOutputQ(layer));
    TEST_ASSERT_EQUAL_PTR(cfg->propLossQ, backwardWireQ(layer));
    assertUniformArithmetic(layerForwardMath(layer));

    freeConv1dLayer(layer);
    freeQuantization(q);
}

void testConv1dTransposedAccessorsMatchConfig(void) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    const rngKey_t initKey = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    layer_t *layer =
        conv1dTransposedLayerInit(&(conv1dTransposedInit_t){.inChannels = 1,
                                                            .outChannels = 1,
                                                            .kernelSize = 1,
                                                            .stride = 1,
                                                            .weightInit.key = &initKey},
                                  &lq);

    conv1dTransposedConfig_t *cfg = layer->config->conv1dTransposed;
    TEST_ASSERT_EQUAL_PTR(cfg->outputQ, layerOutputQ(layer));
    TEST_ASSERT_EQUAL_PTR(cfg->propLossQ, backwardWireQ(layer));
    assertUniformArithmetic(layerForwardMath(layer));

    freeConv1dTransposedLayer(layer);
    freeQuantization(q);
}

void testMaxPool1dAccessorsMatchConfig(void) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    layer_t *layer = maxPool1dLayerInit(
        &(maxPool1dInit_t){.kernelSize = 1, .inputChannels = 1, .inputLength = 1}, &lq);

    maxPool1dConfig_t *cfg = layer->config->maxPool1d;
    TEST_ASSERT_EQUAL_PTR(cfg->outputQ, layerOutputQ(layer));
    TEST_ASSERT_EQUAL_PTR(cfg->propLossQ, backwardWireQ(layer));
    assertUniformArithmetic(layerForwardMath(layer));

    freeMaxPool1dLayer(layer);
    freeQuantization(q);
}

void testAvgPool1dAccessorsMatchConfig(void) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    layer_t *layer = avgPool1dLayerInit(&(avgPool1dInit_t){.kernelSize = 1}, &lq);

    avgPool1dConfig_t *cfg = layer->config->avgPool1d;
    TEST_ASSERT_EQUAL_PTR(cfg->outputQ, layerOutputQ(layer));
    TEST_ASSERT_EQUAL_PTR(cfg->propLossQ, backwardWireQ(layer));
    assertUniformArithmetic(layerForwardMath(layer));

    freeAvgPool1dLayer(layer);
    freeQuantization(q);
}

void testAdaptiveAvgPool1dAccessorsMatchConfig(void) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    layer_t *layer = adaptiveAvgPool1dLayerInit(&(adaptiveAvgPool1dInit_t){.outputSize = 1}, &lq);

    adaptiveAvgPool1dConfig_t *cfg = layer->config->adaptiveAvgPool1d;
    TEST_ASSERT_EQUAL_PTR(cfg->outputQ, layerOutputQ(layer));
    TEST_ASSERT_EQUAL_PTR(cfg->propLossQ, backwardWireQ(layer));
    assertUniformArithmetic(layerForwardMath(layer));

    freeAdaptiveAvgPool1dLayer(layer);
    freeQuantization(q);
}

void testSoftmaxAccessorsMatchConfig(void) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    layer_t *layer = softmaxLayerInit(&lq);

    softmaxConfig_t *cfg = layer->config->softmax;
    TEST_ASSERT_EQUAL_PTR(cfg->outputQ, layerOutputQ(layer));
    TEST_ASSERT_EQUAL_PTR(cfg->propLossQ, backwardWireQ(layer));
    assertUniformArithmetic(layerForwardMath(layer));

    freeSoftmaxLayer(layer);
    freeQuantization(q);
}

void testDropoutAccessorsMatchConfig(void) {
    quantization_t *q = quantizationInitFloat();
    tensor_t *mask = buildBoolMask(4);
    layer_t *layer = dropoutLayerInit(0.5f, mask, q, q);

    dropoutConfig_t *cfg = layer->config->dropout;
    TEST_ASSERT_EQUAL_PTR(cfg->outputQ, layerOutputQ(layer));
    TEST_ASSERT_EQUAL_PTR(cfg->propLossQ, backwardWireQ(layer));
    assertUniformArithmetic(layerForwardMath(layer));

    freeDropoutLayer(layer);
    freeTensor(mask);
    freeQuantization(q);
}

void testLayerNormAccessorsMatchConfig(void) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    layer_t *layer = layerNormLayerInit(
        &(layerNormInit_t){.normalizedShape = (size_t[]){1}, .numNormDims = 1}, &lq);

    layerNormConfig_t *cfg = layer->config->layerNorm;
    TEST_ASSERT_EQUAL_PTR(cfg->outputQ, layerOutputQ(layer));
    TEST_ASSERT_EQUAL_PTR(cfg->propLossQ, backwardWireQ(layer));
    assertUniformArithmetic(layerForwardMath(layer));

    freeLayerNormLayer(layer);
    freeQuantization(q);
}

void testQuantizationAccessorsMatchConfig(void) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    layer_t *layer = quantLayerInit(&lq);

    quantizationConfig_t *cfg = layer->config->quantization;
    TEST_ASSERT_EQUAL_PTR(cfg->outputQ, layerOutputQ(layer));
    TEST_ASSERT_EQUAL_PTR(cfg->propLossQ, backwardWireQ(layer));
    /* Quantization: pure conversion node (arithmetic-type-split D4), no consumed arithmetic. */
    assertUniformArithmetic(layerForwardMath(layer));

    freeQuantLayer(layer);
    freeQuantization(q);
}

void testFlattenAccessorsAreNullAndDefaultArithmetic(void) {
    layer_t *layer = flattenLayerInit();

    TEST_ASSERT_NULL(layerOutputQ(layer));
    TEST_ASSERT_NULL(backwardWireQ(layer));
    assertUniformArithmetic(layerForwardMath(layer));

    freeFlattenLayer(layer);
}

/* ---- #152 PR3b: FLOAT32-only gate for stacked training ---- */

_Static_assert(_Generic(&layerIsFloat32Only, bool (*)(layer_t *): 1, default: 0),
               "layerIsFloat32Only must be bool (layer_t *layer) (#152)");
_Static_assert(_Generic(&layerNonFloat32Field, const char *(*)(layer_t *): 1, default: 0),
               "layerNonFloat32Field must be const char *(layer_t *layer) (#152)");
_Static_assert(_Generic(&layerForwardNonFloat32Field, const char *(*)(layer_t *): 1, default: 0),
               "layerForwardNonFloat32Field must be const char *(layer_t *layer) (#468)");

/* The accessor the capture helpers query: layerNonFloat32Field (training
 * gate) by default; the #468 tests switch it to the forward-only variant. */
static const char *(*g_fieldFn)(layer_t *) = layerNonFloat32Field;

/* The gate's field capture helpers flip ONE slot, record what the gate names,
 * and restore the slot before anything else runs -- capture only, assertions
 * after teardown (testing.md Rule 3). The returned names are string literals,
 * valid after every free. */
static void captureMathFlips(layer_t *layer, arithmetic_t *const *slots, size_t n,
                             arithmeticType_t flipTo, const char **got) {
    for (size_t i = 0; i < n; i++) {
        arithmeticType_t saved = slots[i]->type;
        slots[i]->type = flipTo;
        got[i] = g_fieldFn(layer);
        slots[i]->type = saved;
    }
}

static void captureWireFlips(layer_t *layer, quantization_t **const *slots, size_t n,
                             quantization_t *nonFloatQ, const char **got) {
    for (size_t i = 0; i < n; i++) {
        quantization_t *saved = *slots[i];
        *slots[i] = nonFloatQ;
        got[i] = g_fieldFn(layer);
        *slots[i] = saved;
    }
}

/* got[0] = param storage flipped, got[1] = grad storage flipped. The dtype
 * TAG is flipped in place (FLOAT32 carries no qConfig, so nothing else is
 * read) and restored before any teardown touches the tensor. */
static void captureParamFlips(layer_t *layer, parameter_t *p, const char **got) {
    qtype_t saved = p->param->quantization->type;
    p->param->quantization->type = SYM_INT32;
    got[0] = g_fieldFn(layer);
    p->param->quantization->type = saved;
    saved = p->grad->quantization->type;
    p->grad->quantization->type = SYM_INT32;
    got[1] = g_fieldFn(layer);
    p->grad->quantization->type = saved;
}

static void assertFieldNames(const char *const *expected, const char *const *got, size_t n) {
    for (size_t i = 0; i < n; i++) {
        TEST_ASSERT_NOT_NULL_MESSAGE(got[i], expected[i]);
        TEST_ASSERT_EQUAL_STRING(expected[i], got[i]);
    }
}

static void assertFieldNamesOrNull(const char *const *expected, const char *const *got, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (expected[i] == NULL) {
            TEST_ASSERT_NULL_MESSAGE(got[i], "backward-only field must not gate the forward");
        } else {
            TEST_ASSERT_NOT_NULL_MESSAGE(got[i], expected[i]);
            TEST_ASSERT_EQUAL_STRING(expected[i], got[i]);
        }
    }
}

static const char *const GEMM_FIELDS[10] = {
    "forwardMath", "weightGradMath", "biasGradMath", "propLossMath", "outputQ",
    "propLossQ",   "weights.param",  "weights.grad", "bias.param",   "bias.grad"};

static const char *const NORM_FIELDS[8] = {"forwardMath", "propLossMath", "outputQ",
                                           "propLossQ",   "gamma.param",  "gamma.grad",
                                           "beta.param",  "beta.grad"};

static const char *const WIRE_FIELDS[4] = {"forwardMath", "propLossMath", "outputQ", "propLossQ"};

void testLayerIsFloat32OnlyAcceptsEveryUniformFloat32LayerType(void) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    tensor_t *mask = buildBoolMask(4);
    const rngKey_t initKey0 = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    const rngKey_t initKey1 = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 1u);
    const rngKey_t initKey2 = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 2u);
    layer_t *layers[12] = {
        linearLayerInit(
            &(linearInit_t){.inFeatures = 2, .outFeatures = 2, .weightInit.key = &initKey0}, &lq),
        conv1dLayerInit(
            &(conv1dInit_t){
                .inChannels = 1, .outChannels = 1, .kernelSize = 1, .weightInit.key = &initKey1},
            &lq),
        conv1dTransposedLayerInit(
            &(conv1dTransposedInit_t){
                .inChannels = 1, .outChannels = 1, .kernelSize = 1, .weightInit.key = &initKey2},
            &lq),
        layerNormLayerInit(&(layerNormInit_t){.normalizedShape = (size_t[]){2}, .numNormDims = 1},
                           &lq),
        groupNormLayerInit(&(groupNormInit_t){.numGroups = 1, .numChannels = 2}, &lq),
        reluLayerInit(&lq),
        softmaxLayerInit(&lq),
        maxPool1dLayerInit(
            &(maxPool1dInit_t){.kernelSize = 1, .inputChannels = 1, .inputLength = 1}, &lq),
        avgPool1dLayerInit(&(avgPool1dInit_t){.kernelSize = 1}, &lq),
        adaptiveAvgPool1dLayerInit(&(adaptiveAvgPool1dInit_t){.outputSize = 1}, &lq),
        dropoutLayerInit(0.5f, mask, q, q),
        flattenLayerInit()};
    bool accepted[12];
    const char *field[12];
    for (size_t i = 0; i < 12; i++) {
        accepted[i] = layerIsFloat32Only(layers[i]);
        field[i] = layerNonFloat32Field(layers[i]);
    }

    freeFlattenLayer(layers[11]);
    freeDropoutLayer(layers[10]);
    freeAdaptiveAvgPool1dLayer(layers[9]);
    freeAvgPool1dLayer(layers[8]);
    freeMaxPool1dLayer(layers[7]);
    freeSoftmaxLayer(layers[6]);
    freeReluLayer(layers[5]);
    freeGroupNormLayer(layers[4]);
    freeLayerNormLayer(layers[3]);
    freeConv1dTransposedLayer(layers[2]);
    freeConv1dLayer(layers[1]);
    freeLinearLayer(layers[0]);
    freeTensor(mask);
    freeQuantization(q);

    for (size_t i = 0; i < 12; i++) {
        TEST_ASSERT_TRUE_MESSAGE(accepted[i], "uniform FLOAT32 layer must pass the gate");
        TEST_ASSERT_NULL(field[i]);
    }
}

void testLayerIsFloat32OnlyRejectsQuantizationLayer(void) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    layer_t *layer = quantLayerInit(&lq);
    bool accepted = layerIsFloat32Only(layer);
    const char *field = layerNonFloat32Field(layer);
    freeQuantLayer(layer);
    freeQuantization(q);
    TEST_ASSERT_FALSE(accepted);
    TEST_ASSERT_NOT_NULL(field);
    TEST_ASSERT_NOT_NULL_MESSAGE(strstr(field, "QUANTIZATION"),
                                 "the field must name the layer type");
}

void testLayerNonFloat32FieldNamesEveryGemmFamilyField(void) {
    quantization_t *q = quantizationInitFloat();
    quantization_t *symQ = quantizationInitSymInt32(HALF_AWAY);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    const rngKey_t initKey0 = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    const rngKey_t initKey1 = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 1u);
    const rngKey_t initKey2 = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 2u);
    layer_t *layers[3] = {
        linearLayerInit(
            &(linearInit_t){.inFeatures = 2, .outFeatures = 2, .weightInit.key = &initKey0}, &lq),
        conv1dLayerInit(
            &(conv1dInit_t){
                .inChannels = 1, .outChannels = 1, .kernelSize = 1, .weightInit.key = &initKey1},
            &lq),
        conv1dTransposedLayerInit(
            &(conv1dTransposedInit_t){
                .inChannels = 1, .outChannels = 1, .kernelSize = 1, .weightInit.key = &initKey2},
            &lq)};
    const char *got[3][10];

    linearConfig_t *lin = layers[0]->config->linear;
    captureMathFlips(layers[0],
                     (arithmetic_t *const[]){&lin->forwardMath, &lin->weightGradMath,
                                             &lin->biasGradMath, &lin->propLossMath},
                     4, ARITH_SYM_INT32, got[0]);
    captureWireFlips(layers[0], (quantization_t * *const[]){&lin->outputQ, &lin->propLossQ}, 2,
                     symQ, got[0] + 4);
    captureParamFlips(layers[0], lin->weights, got[0] + 6);
    captureParamFlips(layers[0], lin->bias, got[0] + 8);

    conv1dConfig_t *conv = layers[1]->config->conv1d;
    captureMathFlips(layers[1],
                     (arithmetic_t *const[]){&conv->forwardMath, &conv->weightGradMath,
                                             &conv->biasGradMath, &conv->propLossMath},
                     4, ARITH_SYM_INT32, got[1]);
    captureWireFlips(layers[1], (quantization_t * *const[]){&conv->outputQ, &conv->propLossQ}, 2,
                     symQ, got[1] + 4);
    captureParamFlips(layers[1], conv->weights, got[1] + 6);
    captureParamFlips(layers[1], conv->bias, got[1] + 8);

    conv1dTransposedConfig_t *convT = layers[2]->config->conv1dTransposed;
    captureMathFlips(layers[2],
                     (arithmetic_t *const[]){&convT->forwardMath, &convT->weightGradMath,
                                             &convT->biasGradMath, &convT->propLossMath},
                     4, ARITH_SYM_INT32, got[2]);
    captureWireFlips(layers[2], (quantization_t * *const[]){&convT->outputQ, &convT->propLossQ}, 2,
                     symQ, got[2] + 4);
    captureParamFlips(layers[2], convT->weights, got[2] + 6);
    captureParamFlips(layers[2], convT->bias, got[2] + 8);

    freeConv1dTransposedLayer(layers[2]);
    freeConv1dLayer(layers[1]);
    freeLinearLayer(layers[0]);
    freeQuantization(symQ);
    freeQuantization(q);

    for (size_t l = 0; l < 3; l++) {
        assertFieldNames(GEMM_FIELDS, got[l], 10);
    }
}

void testLayerNonFloat32FieldNamesEveryNormField(void) {
    quantization_t *q = quantizationInitFloat();
    quantization_t *symQ = quantizationInitSymInt32(HALF_AWAY);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    layer_t *ln = layerNormLayerInit(
        &(layerNormInit_t){.normalizedShape = (size_t[]){2}, .numNormDims = 1}, &lq);
    layer_t *gn = groupNormLayerInit(&(groupNormInit_t){.numGroups = 1, .numChannels = 2}, &lq);
    const char *got[2][8];

    layerNormConfig_t *lc = ln->config->layerNorm;
    captureMathFlips(ln, (arithmetic_t *const[]){&lc->forwardMath, &lc->propLossMath}, 2,
                     ARITH_SYM_INT32, got[0]);
    captureWireFlips(ln, (quantization_t * *const[]){&lc->outputQ, &lc->propLossQ}, 2, symQ,
                     got[0] + 2);
    captureParamFlips(ln, lc->gamma, got[0] + 4);
    captureParamFlips(ln, lc->beta, got[0] + 6);

    groupNormConfig_t *gc = gn->config->groupNorm;
    captureMathFlips(gn, (arithmetic_t *const[]){&gc->forwardMath, &gc->propLossMath}, 2,
                     ARITH_SYM_INT32, got[1]);
    captureWireFlips(gn, (quantization_t * *const[]){&gc->outputQ, &gc->propLossQ}, 2, symQ,
                     got[1] + 2);
    captureParamFlips(gn, gc->gamma, got[1] + 4);
    captureParamFlips(gn, gc->beta, got[1] + 6);

    freeGroupNormLayer(gn);
    freeLayerNormLayer(ln);
    freeQuantization(symQ);
    freeQuantization(q);

    assertFieldNames(NORM_FIELDS, got[0], 8);
    assertFieldNames(NORM_FIELDS, got[1], 8);
}

void testLayerNonFloat32FieldNamesEveryWireOnlyLayerField(void) {
    quantization_t *q = quantizationInitFloat();
    quantization_t *symQ = quantizationInitSymInt32(HALF_AWAY);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    tensor_t *mask = buildBoolMask(4);
    layer_t *relu = reluLayerInit(&lq);
    layer_t *softmax = softmaxLayerInit(&lq);
    layer_t *maxPool = maxPool1dLayerInit(
        &(maxPool1dInit_t){.kernelSize = 1, .inputChannels = 1, .inputLength = 1}, &lq);
    layer_t *avgPool = avgPool1dLayerInit(&(avgPool1dInit_t){.kernelSize = 1}, &lq);
    layer_t *adaptive =
        adaptiveAvgPool1dLayerInit(&(adaptiveAvgPool1dInit_t){.outputSize = 1}, &lq);
    layer_t *dropout = dropoutLayerInit(0.5f, mask, q, q);
    const char *got[6][4];

    reluConfig_t *rc = relu->config->relu;
    captureMathFlips(relu, (arithmetic_t *const[]){&rc->forwardMath, &rc->propLossMath}, 2,
                     ARITH_SYM_INT32, got[0]);
    captureWireFlips(relu, (quantization_t * *const[]){&rc->outputQ, &rc->propLossQ}, 2, symQ,
                     got[0] + 2);
    softmaxConfig_t *sc = softmax->config->softmax;
    captureMathFlips(softmax, (arithmetic_t *const[]){&sc->forwardMath, &sc->propLossMath}, 2,
                     ARITH_SYM_INT32, got[1]);
    captureWireFlips(softmax, (quantization_t * *const[]){&sc->outputQ, &sc->propLossQ}, 2, symQ,
                     got[1] + 2);
    maxPool1dConfig_t *mc = maxPool->config->maxPool1d;
    captureMathFlips(maxPool, (arithmetic_t *const[]){&mc->forwardMath, &mc->propLossMath}, 2,
                     ARITH_SYM_INT32, got[2]);
    captureWireFlips(maxPool, (quantization_t * *const[]){&mc->outputQ, &mc->propLossQ}, 2, symQ,
                     got[2] + 2);
    avgPool1dConfig_t *ac = avgPool->config->avgPool1d;
    captureMathFlips(avgPool, (arithmetic_t *const[]){&ac->forwardMath, &ac->propLossMath}, 2,
                     ARITH_SYM_INT32, got[3]);
    captureWireFlips(avgPool, (quantization_t * *const[]){&ac->outputQ, &ac->propLossQ}, 2, symQ,
                     got[3] + 2);
    adaptiveAvgPool1dConfig_t *dc = adaptive->config->adaptiveAvgPool1d;
    captureMathFlips(adaptive, (arithmetic_t *const[]){&dc->forwardMath, &dc->propLossMath}, 2,
                     ARITH_SYM_INT32, got[4]);
    captureWireFlips(adaptive, (quantization_t * *const[]){&dc->outputQ, &dc->propLossQ}, 2, symQ,
                     got[4] + 2);
    dropoutConfig_t *pc = dropout->config->dropout;
    captureMathFlips(dropout, (arithmetic_t *const[]){&pc->forwardMath, &pc->propLossMath}, 2,
                     ARITH_SYM_INT32, got[5]);
    captureWireFlips(dropout, (quantization_t * *const[]){&pc->outputQ, &pc->propLossQ}, 2, symQ,
                     got[5] + 2);

    freeDropoutLayer(dropout);
    freeAdaptiveAvgPool1dLayer(adaptive);
    freeAvgPool1dLayer(avgPool);
    freeMaxPool1dLayer(maxPool);
    freeSoftmaxLayer(softmax);
    freeReluLayer(relu);
    freeTensor(mask);
    freeQuantization(symQ);
    freeQuantization(q);

    for (size_t l = 0; l < 6; l++) {
        assertFieldNames(WIRE_FIELDS, got[l], 4);
    }
}

void testLayerIsFloat32OnlyRejectsBfpNotJustSym(void) {
    /* The gate is "== FLOAT32", not "!= SYM_INT32": BFP math and a BFP wire
     * are rejected too (#152). */
    quantization_t *q = quantizationInitFloat();
    quantization_t *bfpQ = quantizationInitBfp(8, 8, HALF_AWAY);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    layer_t *relu = reluLayerInit(&lq);
    reluConfig_t *rc = relu->config->relu;
    const char *gotMath[1];
    const char *gotWire[1];
    captureMathFlips(relu, (arithmetic_t *const[]){&rc->forwardMath}, 1, ARITH_BFP, gotMath);
    captureWireFlips(relu, (quantization_t * *const[]){&rc->outputQ}, 1, bfpQ, gotWire);
    rc->forwardMath.type = ARITH_BFP;
    bool accepted = layerIsFloat32Only(relu);
    rc->forwardMath.type = ARITH_FLOAT32;

    freeReluLayer(relu);
    freeQuantization(bfpQ);
    freeQuantization(q);

    TEST_ASSERT_EQUAL_STRING("forwardMath", gotMath[0]);
    TEST_ASSERT_EQUAL_STRING("outputQ", gotWire[0]);
    TEST_ASSERT_FALSE(accepted);
}

void testLayerIsFloat32OnlyAcceptsFrozenBiaslessAndPassthroughLayers(void) {
    /* Absent storage is not non-FLOAT32 storage: a frozen layer carries no
     * grad tensors (#380), a bias-less conv no bias parameter, and a NULL
     * wire config is the upstream-dtype passthrough (the remat wire table). */
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    const rngKey_t initKey = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    layer_t *frozen = linearLayerInit(&(linearInit_t){.inFeatures = 2,
                                                      .outFeatures = 2,
                                                      .trainable = TRAINABLE_FALSE,
                                                      .weightInit.key = &initKey},
                                      &lq);
    layer_t *biasless = conv1dLayerInit(&(conv1dInit_t){.inChannels = 1,
                                                        .outChannels = 1,
                                                        .kernelSize = 1,
                                                        .bias = BIAS_FALSE,
                                                        .weightInit.key = &initKey},
                                        &lq);
    layer_t *relu = reluLayerInit(&lq);
    relu->config->relu->outputQ = NULL;
    bool frozenGradIsNull = frozen->config->linear->weights->grad == NULL;
    bool biasIsNull = biasless->config->conv1d->bias == NULL;
    bool acceptedFrozen = layerIsFloat32Only(frozen);
    bool acceptedBiasless = layerIsFloat32Only(biasless);
    bool acceptedPassthrough = layerIsFloat32Only(relu);
    relu->config->relu->outputQ = q;

    freeReluLayer(relu);
    freeConv1dLayer(biasless);
    freeLinearLayer(frozen);
    freeQuantization(q);

    TEST_ASSERT_TRUE(frozenGradIsNull);
    TEST_ASSERT_TRUE(biasIsNull);
    TEST_ASSERT_TRUE(acceptedFrozen);
    TEST_ASSERT_TRUE(acceptedBiasless);
    TEST_ASSERT_TRUE(acceptedPassthrough);
}

/* A weight-normed Conv1d's weights are the derived w, FLOAT32 whatever the layer's settings; v,
 * the drawn weight with the configured grad storage, and g are what its forward reads and its
 * optimizer trains, so the gate reads them as well. */
static layer_t *weightNormedConv1d(layerQuant_t *lq, const rngKey_t *initKey) {
    return conv1dLayerInit(&(conv1dInit_t){.inChannels = 2,
                                           .outChannels = 2,
                                           .kernelSize = 3,
                                           .weightNorm = true,
                                           .weightInit.key = initKey},
                           lq);
}

void testLayerNonFloat32FieldNamesTheGradStorageOfWeightNormV(void) {
    quantization_t *q = quantizationInitFloat();
    quantization_t *sym8 = quantizationInitSym(8, HALF_AWAY);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    lq.weightGradStorage = sym8;
    const rngKey_t initKey = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    layer_t *layer = weightNormedConv1d(&lq, &initKey);
    bool accepted = layerIsFloat32Only(layer);
    const char *field = layerNonFloat32Field(layer);
    const char *forwardField = layerForwardNonFloat32Field(layer);

    freeConv1dLayer(layer);
    freeQuantization(sym8);
    freeQuantization(q);

    TEST_ASSERT_FALSE(accepted);
    TEST_ASSERT_EQUAL_STRING("weightNorm.v.grad", field);
    TEST_ASSERT_NULL_MESSAGE(forwardField, "grad storage must not gate the forward");
}

void testLayerIsFloat32OnlyAcceptsAFloat32WeightNormedConv1dAndNamesG(void) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    const rngKey_t initKey = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    layer_t *layer = weightNormedConv1d(&lq, &initKey);
    bool accepted = layerIsFloat32Only(layer);
    const char *forwardField = layerForwardNonFloat32Field(layer);
    const char *gotG[2];
    captureParamFlips(layer, layer->config->conv1d->weightNorm->g, gotG);

    freeConv1dLayer(layer);
    freeQuantization(q);

    TEST_ASSERT_TRUE(accepted);
    TEST_ASSERT_NULL(forwardField);
    assertFieldNames((const char *const[]){"weightNorm.g.param", "weightNorm.g.grad"}, gotG, 2);
}

void testLayerForwardNonFloat32FieldNamesARequantizedWeightNormV(void) {
    quantization_t *q = quantizationInitFloat();
    quantization_t *sym8 = quantizationInitSym(8, HALF_AWAY);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    const rngKey_t initKey = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    layer_t *layer = weightNormedConv1d(&lq, &initKey);
    requantizeTensorInPlace(layer->config->conv1d->weightNorm->v->param, sym8);
    const char *forwardField = layerForwardNonFloat32Field(layer);
    const char *field = layerNonFloat32Field(layer);

    freeConv1dLayer(layer);
    freeQuantization(sym8);
    freeQuantization(q);

    TEST_ASSERT_EQUAL_STRING("weightNorm.v.param", forwardField);
    TEST_ASSERT_EQUAL_STRING("weightNorm.v.param", field);
}

/* #4 PR0 (remat): the read-set truth table. The rule reads only
 * the type and, for the six param layers, `frozen`; each row is a
 * stack-built layer, and the eight param-free rows keep config == NULL. */
static void assertReadsInput(bool expected, layerType_t type, layerConfig_t *config,
                             const char *row) {
    layer_t layer = {.type = type, .config = config};
    TEST_ASSERT_EQUAL_INT_MESSAGE(expected, layerBackwardReadsInput(&layer), row);
}

void testLayerBackwardReadsInputTruthTable(void) {
    linearConfig_t linearTrainable = {.frozen = false};
    linearConfig_t linearFrozen = {.frozen = true};
    conv1dConfig_t convTrainable = {.frozen = false};
    conv1dConfig_t convFrozen = {.frozen = true};
    conv1dTransposedConfig_t convTTrainable = {.frozen = false};
    conv1dTransposedConfig_t convTFrozen = {.frozen = true};
    layerNormConfig_t layerNormTrainable = {.frozen = false};
    layerNormConfig_t layerNormFrozen = {.frozen = true};
    groupNormConfig_t groupNormTrainable = {.frozen = false};
    groupNormConfig_t groupNormFrozen = {.frozen = true};
    batchNorm1dConfig_t batchNormTrainable = {.frozen = false};
    batchNorm1dConfig_t batchNormFrozen = {.frozen = true};

    /* GEMM family: x feeds only the weight grad, which a frozen layer skips. */
    assertReadsInput(true, LINEAR, &(layerConfig_t){.linear = &linearTrainable}, "LINEAR");
    assertReadsInput(false, LINEAR, &(layerConfig_t){.linear = &linearFrozen}, "frozen LINEAR");
    assertReadsInput(true, CONV1D, &(layerConfig_t){.conv1d = &convTrainable}, "CONV1D");
    assertReadsInput(false, CONV1D, &(layerConfig_t){.conv1d = &convFrozen}, "frozen CONV1D");
    assertReadsInput(true, CONV1D_TRANSPOSED, &(layerConfig_t){.conv1dTransposed = &convTTrainable},
                     "CONV1D_TRANSPOSED");
    assertReadsInput(false, CONV1D_TRANSPOSED, &(layerConfig_t){.conv1dTransposed = &convTFrozen},
                     "frozen CONV1D_TRANSPOSED");
    /* Norms read x in every arm, frozen or not. */
    assertReadsInput(true, LAYERNORM, &(layerConfig_t){.layerNorm = &layerNormTrainable},
                     "LAYERNORM");
    assertReadsInput(true, LAYERNORM, &(layerConfig_t){.layerNorm = &layerNormFrozen},
                     "frozen LAYERNORM");
    assertReadsInput(true, GROUPNORM, &(layerConfig_t){.groupNorm = &groupNormTrainable},
                     "GROUPNORM");
    assertReadsInput(true, GROUPNORM, &(layerConfig_t){.groupNorm = &groupNormFrozen},
                     "frozen GROUPNORM");
    /* BatchNorm1d recomputes x-hat from x in both batch-stat and
     * running-stat mode, frozen or not -- same rule as LayerNorm/GroupNorm. */
    assertReadsInput(true, BATCHNORM1D, &(layerConfig_t){.batchNorm1d = &batchNormTrainable},
                     "BATCHNORM1D");
    assertReadsInput(true, BATCHNORM1D, &(layerConfig_t){.batchNorm1d = &batchNormFrozen},
                     "frozen BATCHNORM1D");
    assertReadsInput(true, RELU, NULL, "RELU");
    assertReadsInput(true, RELU6, NULL, "RELU6");
    assertReadsInput(true, SOFTMAX, NULL, "SOFTMAX");
    assertReadsInput(true, GELU, NULL, "GELU");
    /* dWqkv = x^T dQkv reads x, frozen or not (the saved qkv is not x). */
    assertReadsInput(true, MULTI_HEAD_ATTENTION, NULL, "MULTI_HEAD_ATTENTION");
    assertReadsInput(false, MAXPOOL1D, NULL, "MAXPOOL1D");
    assertReadsInput(false, AVGPOOL1D, NULL, "AVGPOOL1D");
    assertReadsInput(false, ADAPTIVE_AVGPOOL1D, NULL, "ADAPTIVE_AVGPOOL1D");
    assertReadsInput(false, GLOBAL_AVGPOOL2D, NULL, "GLOBAL_AVGPOOL2D");
    assertReadsInput(false, CLS_POS_EMBED, NULL, "CLS_POS_EMBED");
    assertReadsInput(false, SELECT_TOKEN, NULL, "SELECT_TOKEN");
    assertReadsInput(false, LAST_STEP, NULL, "LAST_STEP");
    assertReadsInput(false, FLATTEN, NULL, "FLATTEN");
    assertReadsInput(false, QUANTIZATION, NULL, "QUANTIZATION");
    assertReadsInput(false, DROPOUT, NULL, "DROPOUT");
}

/* #4 (remat): the recompute rule's truth table. Only BatchNorm1d's
 * trackRunningStats and frozen decide; its momentary training flag never does
 * (plans are built outside a training call). The thirteen other rows keep
 * config == NULL: the rule must not read their configs. */
static void assertUpdatesState(bool expected, layerType_t type, layerConfig_t *config,
                               const char *row) {
    layer_t layer = {.type = type, .config = config};
    TEST_ASSERT_EQUAL_INT_MESSAGE(expected, layerForwardUpdatesState(&layer), row);
}

void testLayerForwardUpdatesStateTruthTable(void) {
    batchNorm1dConfig_t tracked = {.trackRunningStats = true};
    batchNorm1dConfig_t trackedTraining = {.trackRunningStats = true, .training = true};
    batchNorm1dConfig_t trackedFrozen = {.trackRunningStats = true, .frozen = true};
    batchNorm1dConfig_t untracked = {.trackRunningStats = false};
    batchNorm1dConfig_t untrackedTraining = {.trackRunningStats = false, .training = true};

    assertUpdatesState(true, BATCHNORM1D, &(layerConfig_t){.batchNorm1d = &tracked},
                       "tracked BATCHNORM1D");
    assertUpdatesState(true, BATCHNORM1D, &(layerConfig_t){.batchNorm1d = &trackedTraining},
                       "tracked BATCHNORM1D in training mode");
    assertUpdatesState(false, BATCHNORM1D, &(layerConfig_t){.batchNorm1d = &trackedFrozen},
                       "frozen tracked BATCHNORM1D");
    assertUpdatesState(false, BATCHNORM1D, &(layerConfig_t){.batchNorm1d = &untracked},
                       "untracked BATCHNORM1D");
    assertUpdatesState(false, BATCHNORM1D, &(layerConfig_t){.batchNorm1d = &untrackedTraining},
                       "untracked BATCHNORM1D in training mode");
    /* Dropout's mask and MaxPool's argmax are rewritten with the same values
     * by a forward with the same input and key. */
    assertUpdatesState(false, LINEAR, NULL, "LINEAR");
    assertUpdatesState(false, CONV1D, NULL, "CONV1D");
    assertUpdatesState(false, CONV1D_TRANSPOSED, NULL, "CONV1D_TRANSPOSED");
    assertUpdatesState(false, LAYERNORM, NULL, "LAYERNORM");
    assertUpdatesState(false, GROUPNORM, NULL, "GROUPNORM");
    assertUpdatesState(false, RELU, NULL, "RELU");
    assertUpdatesState(false, RELU6, NULL, "RELU6");
    assertUpdatesState(false, SOFTMAX, NULL, "SOFTMAX");
    assertUpdatesState(false, GELU, NULL, "GELU");
    assertUpdatesState(false, CLS_POS_EMBED, NULL, "CLS_POS_EMBED");
    assertUpdatesState(false, SELECT_TOKEN, NULL, "SELECT_TOKEN");
    assertUpdatesState(false, LAST_STEP, NULL, "LAST_STEP");
    /* A second forward on the same input rewrites the saved qkv, probs and context with the same
     * values. */
    assertUpdatesState(false, MULTI_HEAD_ATTENTION, NULL, "MULTI_HEAD_ATTENTION");
    assertUpdatesState(false, MAXPOOL1D, NULL, "MAXPOOL1D");
    assertUpdatesState(false, AVGPOOL1D, NULL, "AVGPOOL1D");
    assertUpdatesState(false, ADAPTIVE_AVGPOOL1D, NULL, "ADAPTIVE_AVGPOOL1D");
    assertUpdatesState(false, GLOBAL_AVGPOOL2D, NULL, "GLOBAL_AVGPOOL2D");
    assertUpdatesState(false, FLATTEN, NULL, "FLATTEN");
    assertUpdatesState(false, QUANTIZATION, NULL, "QUANTIZATION");
    assertUpdatesState(false, DROPOUT, NULL, "DROPOUT");
}

/* #4 (remat): the forward-cost classes, one row per type, on 7 input and 6
 * output elements, so a swapped operand shows. The weights carry only a shape:
 * Linear [outF 3, inF 5], Conv1d [Cout 4, Cin/groups 3, K 5], Conv1dTransposed
 * [Cin 4, Cout/groups 2, K 3]; both pools a window of 4. The other rows keep
 * config == NULL: their class must not read a config. */
static size_t forwardCostOf(layerType_t type, layerConfig_t *config, size_t in, size_t out) {
    layer_t layer = {.type = type, .config = config};
    return layerForwardCost(&layer, in, out);
}

void testLayerForwardCostTruthTable(void) {
    size_t linearDims[2] = {3, 5};
    size_t convDims[3] = {4, 3, 5};
    size_t convTDims[3] = {4, 2, 3};
    shape_t linearShape = {.numberOfDimensions = 2, .dimensions = linearDims};
    shape_t convShape = {.numberOfDimensions = 3, .dimensions = convDims};
    shape_t convTShape = {.numberOfDimensions = 3, .dimensions = convTDims};
    tensor_t linearW = {.shape = &linearShape};
    tensor_t convW = {.shape = &convShape};
    tensor_t convTW = {.shape = &convTShape};
    parameter_t linearP = {.param = &linearW};
    parameter_t convP = {.param = &convW};
    parameter_t convTP = {.param = &convTW};
    linearConfig_t linear = {.weights = &linearP};
    conv1dConfig_t conv = {.weights = &convP};
    conv1dTransposedConfig_t convT = {.weights = &convTP};
    kernel_t window = {.size = 4};
    maxPool1dConfig_t maxPool = {.kernel = &window};
    avgPool1dConfig_t avgPool = {.kernel = &window};

    /* GEMM: one multiply-accumulate per weight an output (transposed: an
     * input) element reads. */
    TEST_ASSERT_EQUAL_size_t_MESSAGE(
        6u * 5u, forwardCostOf(LINEAR, &(layerConfig_t){.linear = &linear}, 7u, 6u), "LINEAR");
    TEST_ASSERT_EQUAL_size_t_MESSAGE(
        6u * 3u * 5u, forwardCostOf(CONV1D, &(layerConfig_t){.conv1d = &conv}, 7u, 6u), "CONV1D");
    TEST_ASSERT_EQUAL_size_t_MESSAGE(
        7u * 2u * 3u,
        forwardCostOf(CONV1D_TRANSPOSED, &(layerConfig_t){.conv1dTransposed = &convT}, 7u, 6u),
        "CONV1D_TRANSPOSED");
    /* Pools: the window per output; the adaptive pool's windows cover the input. */
    TEST_ASSERT_EQUAL_size_t_MESSAGE(
        6u * 4u, forwardCostOf(MAXPOOL1D, &(layerConfig_t){.maxPool1d = &maxPool}, 7u, 6u),
        "MAXPOOL1D");
    TEST_ASSERT_EQUAL_size_t_MESSAGE(
        6u * 4u, forwardCostOf(AVGPOOL1D, &(layerConfig_t){.avgPool1d = &avgPool}, 7u, 6u),
        "AVGPOOL1D");
    TEST_ASSERT_EQUAL_size_t_MESSAGE(7u, forwardCostOf(ADAPTIVE_AVGPOOL1D, NULL, 7u, 6u),
                                     "ADAPTIVE_AVGPOOL1D");
    TEST_ASSERT_EQUAL_size_t_MESSAGE(7u, forwardCostOf(GLOBAL_AVGPOOL2D, NULL, 7u, 6u),
                                     "GLOBAL_AVGPOOL2D");
    /* One unit per output element. */
    TEST_ASSERT_EQUAL_size_t_MESSAGE(6u, forwardCostOf(LAYERNORM, NULL, 7u, 6u), "LAYERNORM");
    TEST_ASSERT_EQUAL_size_t_MESSAGE(6u, forwardCostOf(GROUPNORM, NULL, 7u, 6u), "GROUPNORM");
    TEST_ASSERT_EQUAL_size_t_MESSAGE(6u, forwardCostOf(BATCHNORM1D, NULL, 7u, 6u), "BATCHNORM1D");
    TEST_ASSERT_EQUAL_size_t_MESSAGE(6u, forwardCostOf(SOFTMAX, NULL, 7u, 6u), "SOFTMAX");
    TEST_ASSERT_EQUAL_size_t_MESSAGE(6u, forwardCostOf(RELU, NULL, 7u, 6u), "RELU");
    TEST_ASSERT_EQUAL_size_t_MESSAGE(6u, forwardCostOf(RELU6, NULL, 7u, 6u), "RELU6");
    TEST_ASSERT_EQUAL_size_t_MESSAGE(6u, forwardCostOf(GELU, NULL, 7u, 6u), "GELU");
    /* One add per output element: (T + 1) D per sample. */
    TEST_ASSERT_EQUAL_size_t_MESSAGE(6u, forwardCostOf(CLS_POS_EMBED, NULL, 7u, 6u),
                                     "CLS_POS_EMBED");
    /* One copy per output element: N D. */
    TEST_ASSERT_EQUAL_size_t_MESSAGE(6u, forwardCostOf(SELECT_TOKEN, NULL, 7u, 6u), "SELECT_TOKEN");
    /* One copy per output element: N C. */
    TEST_ASSERT_EQUAL_size_t_MESSAGE(6u, forwardCostOf(LAST_STEP, NULL, 7u, 6u), "LAST_STEP");
    /* D = 4, T = 3, 24 input elements = R = 6 rows of N = 2 samples: the Q/K/V projection R D 3D
     * = 288, the scores and the context 2 T T D per sample = 144, the out projection R D D = 96. */
    mhaConfig_t mha = {.numHeads = 2, .embedDim = 4, .seqLen = 3};
    TEST_ASSERT_EQUAL_size_t_MESSAGE(
        288u + 144u + 96u,
        forwardCostOf(MULTI_HEAD_ATTENTION, &(layerConfig_t){.mha = &mha}, 24u, 24u),
        "MULTI_HEAD_ATTENTION");
    TEST_ASSERT_EQUAL_size_t_MESSAGE(6u, forwardCostOf(DROPOUT, NULL, 7u, 6u), "DROPOUT");
    TEST_ASSERT_EQUAL_size_t_MESSAGE(6u, forwardCostOf(QUANTIZATION, NULL, 7u, 6u), "QUANTIZATION");
    /* A reshape computes nothing. */
    TEST_ASSERT_EQUAL_size_t_MESSAGE(0u, forwardCostOf(FLATTEN, NULL, 7u, 6u), "FLATTEN");
}

/* Conv2d weights [Cout, Cin/groups, kH, kW]: (Cin/groups) * kH * kW multiply-accumulates per
 * output element. F_DW (4 channels, depthwise, k3) has Cin/groups = 1, so 9 per output element;
 * kH = 3 and kW = 5 here keep a dropped axis visible. */
void testLayerForwardCostConv2dCountsCinPerGroupTimesKhKw(void) {
    size_t dwDims[4] = {4, 1, 3, 3};
    size_t rectDims[4] = {4, 2, 3, 5};
    shape_t dwShape = {.numberOfDimensions = 4, .dimensions = dwDims};
    shape_t rectShape = {.numberOfDimensions = 4, .dimensions = rectDims};
    tensor_t dwW = {.shape = &dwShape};
    tensor_t rectW = {.shape = &rectShape};
    parameter_t dwP = {.param = &dwW};
    parameter_t rectP = {.param = &rectW};
    conv2dConfig_t dw = {.weights = &dwP};
    conv2dConfig_t rect = {.weights = &rectP};

    TEST_ASSERT_EQUAL_size_t(36u * 1u * 9u,
                             forwardCostOf(CONV2D, &(layerConfig_t){.conv2d = &dw}, 120u, 36u));
    TEST_ASSERT_EQUAL_size_t(6u * 2u * 3u * 5u,
                             forwardCostOf(CONV2D, &(layerConfig_t){.conv2d = &rect}, 7u, 6u));
}

void testLayerBackwardReadsInputConv2dIsFalseWhenFrozen(void) {
    conv2dConfig_t trainable = {.frozen = false};
    conv2dConfig_t frozen = {.frozen = true};
    assertReadsInput(true, CONV2D, &(layerConfig_t){.conv2d = &trainable}, "CONV2D");
    assertReadsInput(false, CONV2D, &(layerConfig_t){.conv2d = &frozen}, "frozen CONV2D");
}

/* SIZE_MAX outputs times an input width of 2 cannot be represented: the cost
 * exits by name instead of wrapping to a small number. */
static void costOfAnOverflowingLinear(void) {
    size_t dims[2] = {1, 2};
    shape_t shape = {.numberOfDimensions = 2, .dimensions = dims};
    tensor_t w = {.shape = &shape};
    parameter_t p = {.param = &w};
    linearConfig_t linear = {.weights = &p};
    (void)forwardCostOf(LINEAR, &(layerConfig_t){.linear = &linear}, 2u, SIZE_MAX);
}

void testLayerForwardCostExitsOnAnOverflow(void) {
    ASSERT_EXITS_WITH_OUTPUT(1,
                             "layerForwardCost: the forward cost of layerType_t 0 overflows "
                             "size_t",
                             costOfAnOverflowingLinear());
}

/* The convolutions multiply twice. A middle weight dimension of 1 keeps the
 * first product at SIZE_MAX, so only the second product (times a kernel of 2)
 * overflows: an unchecked second product would wrap instead of exiting. */
static void costOfAnOverflowingConv1d(void) {
    size_t dims[3] = {1, 1, 2};
    shape_t shape = {.numberOfDimensions = 3, .dimensions = dims};
    tensor_t w = {.shape = &shape};
    parameter_t p = {.param = &w};
    conv1dConfig_t conv = {.weights = &p};
    (void)forwardCostOf(CONV1D, &(layerConfig_t){.conv1d = &conv}, 1u, SIZE_MAX);
}

void testLayerForwardCostExitsOnAConv1dOverflow(void) {
    ASSERT_EXITS_WITH_OUTPUT(1,
                             "layerForwardCost: the forward cost of layerType_t 2 overflows "
                             "size_t",
                             costOfAnOverflowingConv1d());
}

/* The transposed convolution counts input elements, so the input is SIZE_MAX. */
static void costOfAnOverflowingConv1dTransposed(void) {
    size_t dims[3] = {1, 1, 2};
    shape_t shape = {.numberOfDimensions = 3, .dimensions = dims};
    tensor_t w = {.shape = &shape};
    parameter_t p = {.param = &w};
    conv1dTransposedConfig_t convT = {.weights = &p};
    (void)forwardCostOf(CONV1D_TRANSPOSED, &(layerConfig_t){.conv1dTransposed = &convT}, SIZE_MAX,
                        1u);
}

void testLayerForwardCostExitsOnAConv1dTransposedOverflow(void) {
    ASSERT_EXITS_WITH_OUTPUT(1,
                             "layerForwardCost: the forward cost of layerType_t 3 overflows "
                             "size_t",
                             costOfAnOverflowingConv1dTransposed());
}

/* A middle weight dimension of 2 makes the first product overflow, and a
 * kernel of 1 keeps the second one harmless: an unchecked first product would
 * wrap to SIZE_MAX - 1 and pass the second check. */
static void costOfAConv1dFirstProductOverflow(void) {
    size_t dims[3] = {1, 2, 1};
    shape_t shape = {.numberOfDimensions = 3, .dimensions = dims};
    tensor_t w = {.shape = &shape};
    parameter_t p = {.param = &w};
    conv1dConfig_t conv = {.weights = &p};
    (void)forwardCostOf(CONV1D, &(layerConfig_t){.conv1d = &conv}, 1u, SIZE_MAX);
}

void testLayerForwardCostExitsOnAConv1dFirstProductOverflow(void) {
    ASSERT_EXITS_WITH_OUTPUT(1,
                             "layerForwardCost: the forward cost of layerType_t 2 overflows "
                             "size_t",
                             costOfAConv1dFirstProductOverflow());
}

static void costOfAConv1dTransposedFirstProductOverflow(void) {
    size_t dims[3] = {1, 2, 1};
    shape_t shape = {.numberOfDimensions = 3, .dimensions = dims};
    tensor_t w = {.shape = &shape};
    parameter_t p = {.param = &w};
    conv1dTransposedConfig_t convT = {.weights = &p};
    (void)forwardCostOf(CONV1D_TRANSPOSED, &(layerConfig_t){.conv1dTransposed = &convT}, SIZE_MAX,
                        1u);
}

void testLayerForwardCostExitsOnAConv1dTransposedFirstProductOverflow(void) {
    ASSERT_EXITS_WITH_OUTPUT(1,
                             "layerForwardCost: the forward cost of layerType_t 3 overflows "
                             "size_t",
                             costOfAConv1dTransposedFirstProductOverflow());
}

/* #468: stacked evaluation only runs forwards -- backward arithmetic,
 * the prop-loss wire and grad storage must not reject a layer. Slot order
 * matches GEMM_FIELDS / NORM_FIELDS / WIRE_FIELDS. */
static const char *const GEMM_FORWARD_FIELDS[10] = {
    "forwardMath", NULL, NULL, NULL, "outputQ", NULL, "weights.param", NULL, "bias.param", NULL};
static const char *const NORM_FORWARD_FIELDS[8] = {"forwardMath", NULL, "outputQ",    NULL,
                                                   "gamma.param", NULL, "beta.param", NULL};
static const char *const WIRE_FORWARD_FIELDS[4] = {"forwardMath", NULL, "outputQ", NULL};

void testLayerForwardNonFloat32FieldIgnoresBackwardOnlyFields(void) {
    quantization_t *q = quantizationInitFloat();
    quantization_t *symQ = quantizationInitSymInt32(HALF_AWAY);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    const rngKey_t initKey = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    layer_t *lin = linearLayerInit(
        &(linearInit_t){.inFeatures = 2, .outFeatures = 2, .weightInit.key = &initKey}, &lq);
    layer_t *ln = layerNormLayerInit(
        &(layerNormInit_t){.normalizedShape = (size_t[]){2}, .numNormDims = 1}, &lq);
    layer_t *relu = reluLayerInit(&lq);
    const char *gotLin[10];
    const char *gotLn[8];
    const char *gotRelu[4];
    const char *gotUniform[3];

    g_fieldFn = layerForwardNonFloat32Field;
    linearConfig_t *lc = lin->config->linear;
    captureMathFlips(lin,
                     (arithmetic_t *const[]){&lc->forwardMath, &lc->weightGradMath,
                                             &lc->biasGradMath, &lc->propLossMath},
                     4, ARITH_SYM_INT32, gotLin);
    captureWireFlips(lin, (quantization_t * *const[]){&lc->outputQ, &lc->propLossQ}, 2, symQ,
                     gotLin + 4);
    captureParamFlips(lin, lc->weights, gotLin + 6);
    captureParamFlips(lin, lc->bias, gotLin + 8);
    layerNormConfig_t *nc = ln->config->layerNorm;
    captureMathFlips(ln, (arithmetic_t *const[]){&nc->forwardMath, &nc->propLossMath}, 2,
                     ARITH_SYM_INT32, gotLn);
    captureWireFlips(ln, (quantization_t * *const[]){&nc->outputQ, &nc->propLossQ}, 2, symQ,
                     gotLn + 2);
    captureParamFlips(ln, nc->gamma, gotLn + 4);
    captureParamFlips(ln, nc->beta, gotLn + 6);
    reluConfig_t *rc = relu->config->relu;
    captureMathFlips(relu, (arithmetic_t *const[]){&rc->forwardMath, &rc->propLossMath}, 2,
                     ARITH_SYM_INT32, gotRelu);
    captureWireFlips(relu, (quantization_t * *const[]){&rc->outputQ, &rc->propLossQ}, 2, symQ,
                     gotRelu + 2);
    gotUniform[0] = layerForwardNonFloat32Field(lin);
    gotUniform[1] = layerForwardNonFloat32Field(ln);
    gotUniform[2] = layerForwardNonFloat32Field(relu);
    g_fieldFn = layerNonFloat32Field;

    freeReluLayer(relu);
    freeLayerNormLayer(ln);
    freeLinearLayer(lin);
    freeQuantization(symQ);
    freeQuantization(q);

    assertFieldNamesOrNull(GEMM_FORWARD_FIELDS, gotLin, 10);
    assertFieldNamesOrNull(NORM_FORWARD_FIELDS, gotLn, 8);
    assertFieldNamesOrNull(WIRE_FORWARD_FIELDS, gotRelu, 4);
    for (size_t i = 0; i < 3; i++) {
        TEST_ASSERT_NULL(gotUniform[i]);
    }
}

/* RELU6 shares RELU's config: every accessor reads the relu union member. */
void testRelu6AccessorsMatchConfig(void) {
    quantization_t *q = quantizationInitFloat();
    quantization_t *symQ = quantizationInitSymInt32(HALF_AWAY);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    lq.propLossQ = symQ;
    layer_t *layer = relu6LayerInit(&lq);

    reluConfig_t *cfg = layer->config->relu;
    TEST_ASSERT_EQUAL_PTR(cfg->outputQ, layerOutputQ(layer));
    TEST_ASSERT_EQUAL_PTR(cfg->propLossQ, backwardWireQ(layer));
    assertUniformArithmetic(layerForwardMath(layer));
    TEST_ASSERT_NULL(layerForwardNonFloat32Field(layer));
    TEST_ASSERT_EQUAL_STRING("propLossQ", layerNonFloat32Field(layer));

    freeReluLayer(layer);
    freeQuantization(symQ);
    freeQuantization(q);
}

/* RELU6 copies codes verbatim, as RELU does, so a narrower SYM_INT32 destination dies and the
 * message names the layer. */
void testRequireTransparentCopyWidthNamesRelu6(void) {
    quantization_t *wide = quantizationInitSymInt32(HALF_AWAY);
    quantization_t *narrow = quantizationInitSymInt32(HALF_AWAY);
    ((symInt32QConfig_t *)wide->qConfig)->qMaxBits = 16;
    ((symInt32QConfig_t *)narrow->qConfig)->qMaxBits = 8;
    layer_t layer = {.type = RELU6, .config = NULL};
    ASSERT_EXITS_WITH_OUTPUT(1, "layer 3 (Relu6) forward",
                             requireTransparentCopyWidth(&layer, 3, "forward", wide, narrow));
    freeQuantization(narrow);
    freeQuantization(wide);
}

/* SelectToken has no arithmetic slots: its forward math is the float bridge, and the FLOAT32
 * gate checks only its two wire configs. */
void testSelectTokenAccessorsMatchConfig(void) {
    quantization_t *q = quantizationInitFloat();
    quantization_t *symQ = quantizationInitSymInt32(HALF_AWAY);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    lq.propLossQ = symQ;
    layer_t *layer = selectTokenLayerInit(0, &lq);

    selectTokenConfig_t *cfg = layer->config->selectToken;
    TEST_ASSERT_EQUAL_PTR(cfg->outputQ, layerOutputQ(layer));
    TEST_ASSERT_EQUAL_PTR(cfg->propLossQ, backwardWireQ(layer));
    assertUniformArithmetic(layerForwardMath(layer));
    TEST_ASSERT_NULL(layerForwardNonFloat32Field(layer));
    TEST_ASSERT_EQUAL_STRING("propLossQ", layerNonFloat32Field(layer));

    freeSelectTokenLayer(layer);
    freeQuantization(symQ);
    freeQuantization(q);
}

/* SelectToken copies a row's codes verbatim, so a narrower SYM_INT32 destination dies and the
 * message names the layer. */
void testRequireTransparentCopyWidthNamesSelectToken(void) {
    quantization_t *wide = quantizationInitSymInt32(HALF_AWAY);
    quantization_t *narrow = quantizationInitSymInt32(HALF_AWAY);
    ((symInt32QConfig_t *)wide->qConfig)->qMaxBits = 16;
    ((symInt32QConfig_t *)narrow->qConfig)->qMaxBits = 8;
    layer_t layer = {.type = SELECT_TOKEN, .config = NULL};
    ASSERT_EXITS_WITH_OUTPUT(1, "layer 3 (SelectToken) forward",
                             requireTransparentCopyWidth(&layer, 3, "forward", wide, narrow));
    freeQuantization(narrow);
    freeQuantization(wide);
}

/* LastStep has no arithmetic slots: its forward math is the float bridge, and the FLOAT32 gate
 * checks only its two wire configs. */
void testLastStepAccessorsMatchConfig(void) {
    quantization_t *q = quantizationInitFloat();
    quantization_t *symQ = quantizationInitSymInt32(HALF_AWAY);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    lq.propLossQ = symQ;
    layer_t *layer = lastStepLayerInit(&lq);

    lastStepConfig_t *cfg = layer->config->lastStep;
    TEST_ASSERT_EQUAL_PTR(cfg->outputQ, layerOutputQ(layer));
    TEST_ASSERT_EQUAL_PTR(cfg->propLossQ, backwardWireQ(layer));
    assertUniformArithmetic(layerForwardMath(layer));
    TEST_ASSERT_NULL(layerForwardNonFloat32Field(layer));
    TEST_ASSERT_EQUAL_STRING("propLossQ", layerNonFloat32Field(layer));

    freeLastStepLayer(layer);
    freeQuantization(symQ);
    freeQuantization(q);
}

/* LastStep copies one time step's codes verbatim, so a narrower SYM_INT32 destination dies and
 * the message names the layer. */
void testRequireTransparentCopyWidthNamesLastStep(void) {
    quantization_t *wide = quantizationInitSymInt32(HALF_AWAY);
    quantization_t *narrow = quantizationInitSymInt32(HALF_AWAY);
    ((symInt32QConfig_t *)wide->qConfig)->qMaxBits = 16;
    ((symInt32QConfig_t *)narrow->qConfig)->qMaxBits = 8;
    layer_t layer = {.type = LAST_STEP, .config = NULL};
    ASSERT_EXITS_WITH_OUTPUT(1,
                             "layer 0 (LastStep) forward: its destination wire is declared "
                             "SYM_INT32 qMaxBits 8, narrower than its source wire's 16",
                             requireTransparentCopyWidth(&layer, 0, "forward", wide, narrow));
    freeQuantization(narrow);
    freeQuantization(wide);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(testLinearAccessorsMatchConfig);
    RUN_TEST(testReluAccessorsMatchConfig);
    RUN_TEST(testRelu6AccessorsMatchConfig);
    RUN_TEST(testRequireTransparentCopyWidthNamesRelu6);
    RUN_TEST(testSelectTokenAccessorsMatchConfig);
    RUN_TEST(testRequireTransparentCopyWidthNamesSelectToken);
    RUN_TEST(testLastStepAccessorsMatchConfig);
    RUN_TEST(testRequireTransparentCopyWidthNamesLastStep);
    RUN_TEST(testConv1dAccessorsMatchConfig);
    RUN_TEST(testConv1dTransposedAccessorsMatchConfig);
    RUN_TEST(testMaxPool1dAccessorsMatchConfig);
    RUN_TEST(testAvgPool1dAccessorsMatchConfig);
    RUN_TEST(testAdaptiveAvgPool1dAccessorsMatchConfig);
    RUN_TEST(testSoftmaxAccessorsMatchConfig);
    RUN_TEST(testDropoutAccessorsMatchConfig);
    RUN_TEST(testLayerNormAccessorsMatchConfig);
    RUN_TEST(testQuantizationAccessorsMatchConfig);
    RUN_TEST(testFlattenAccessorsAreNullAndDefaultArithmetic);
    RUN_TEST(testLayerIsFloat32OnlyAcceptsEveryUniformFloat32LayerType);
    RUN_TEST(testLayerIsFloat32OnlyRejectsQuantizationLayer);
    RUN_TEST(testLayerNonFloat32FieldNamesEveryGemmFamilyField);
    RUN_TEST(testLayerNonFloat32FieldNamesEveryNormField);
    RUN_TEST(testLayerNonFloat32FieldNamesEveryWireOnlyLayerField);
    RUN_TEST(testLayerIsFloat32OnlyRejectsBfpNotJustSym);
    RUN_TEST(testLayerIsFloat32OnlyAcceptsFrozenBiaslessAndPassthroughLayers);
    RUN_TEST(testLayerNonFloat32FieldNamesTheGradStorageOfWeightNormV);
    RUN_TEST(testLayerIsFloat32OnlyAcceptsAFloat32WeightNormedConv1dAndNamesG);
    RUN_TEST(testLayerForwardNonFloat32FieldNamesARequantizedWeightNormV);
    RUN_TEST(testLayerBackwardReadsInputTruthTable);
    RUN_TEST(testLayerForwardUpdatesStateTruthTable);
    RUN_TEST(testLayerForwardCostTruthTable);
    RUN_TEST(testLayerForwardCostConv2dCountsCinPerGroupTimesKhKw);
    RUN_TEST(testLayerBackwardReadsInputConv2dIsFalseWhenFrozen);
    RUN_TEST(testLayerForwardCostExitsOnAnOverflow);
    RUN_TEST(testLayerForwardCostExitsOnAConv1dOverflow);
    RUN_TEST(testLayerForwardCostExitsOnAConv1dTransposedOverflow);
    RUN_TEST(testLayerForwardCostExitsOnAConv1dFirstProductOverflow);
    RUN_TEST(testLayerForwardCostExitsOnAConv1dTransposedFirstProductOverflow);
    RUN_TEST(testLayerForwardNonFloat32FieldIgnoresBackwardOnlyFields);
    return UNITY_END();
}
