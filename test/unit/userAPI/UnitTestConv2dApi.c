#define SOURCE_FILE "UNIT_TEST_CONV2D_API"

#include <math.h>

#include "ArithmeticType.h"
#include "Conv2d.h"
#include "Conv2dApi.h"
#include "DeathTest.h"
#include "Kernel.h"
#include "Layer.h"
#include "LayerCommon.h"
#include "LayerQuant.h"
#include "Model.h"
#include "OdtAssert.h"
#include "Optimizer.h"
#include "OptimizerApi.h"
#include "QuantizationApi.h"
#include "RNG.h"
#include "Tensor.h"
#include "TensorApi.h"
#include "unity.h"

void setUp() {}
void tearDown() {}

static float maxAbsFloat(const tensor_t *t) {
    const float *vals = (const float *)t->data;
    size_t n = calcNumberOfElementsByTensor((tensor_t *)t);
    float m = 0.0f;
    for (size_t i = 0; i < n; i++) {
        m = fabsf(vals[i]) > m ? fabsf(vals[i]) : m;
    }
    return m;
}

static const rngKey_t *initKey(void) {
    static rngKey_t key;
    key = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    return &key;
}

void testConv2dLayerInitDepthwiseWeightShapeIsCx1xKxK(void) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);

    layer_t *layer = conv2dLayerInit(&(conv2dInit_t){.inChannels = 8,
                                                     .outChannels = 8,
                                                     .kernelSize = 3,
                                                     .groups = 8,
                                                     .weightInit.key = initKey()},
                                     &lq);

    const shape_t *w = layer->config->conv2d->weights->param->shape;
    TEST_ASSERT_EQUAL_size_t(4, w->numberOfDimensions);
    ODT_ASSERT_EQUAL_size_t_ARRAY(((size_t[]){8, 1, 3, 3}), w->dimensions, 4);
    TEST_ASSERT_EQUAL_size_t(8, layer->config->conv2d->groups);

    freeConv2dLayer(layer);
    freeQuantization(q);
}

/* PyTorch's default Conv2d init: weight and bias ~ U(+-1/sqrt(fan_in)) with
 * fan_in = Cin/groups * kH * kW = 27 here. */
void testConv2dLayerInitDefaultWeightsWithinPyTorchBound(void) {
    const float bound = 1.0f / sqrtf(27.0f);
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);

    layer_t *layer = conv2dLayerInit(
        &(conv2dInit_t){
            .inChannels = 3, .outChannels = 16, .kernelSize = 3, .weightInit.key = initKey()},
        &lq);
    float weightMaxAbs = maxAbsFloat(layer->config->conv2d->weights->param);
    float biasMaxAbs = maxAbsFloat(layer->config->conv2d->bias->param);
    freeConv2dLayer(layer);
    freeQuantization(q);

    TEST_ASSERT_TRUE_MESSAGE(weightMaxAbs <= bound * 1.001f, "weights exceed 1/sqrt(fan_in)");
    TEST_ASSERT_TRUE_MESSAGE(weightMaxAbs >= bound * 0.85f, "weights far below 1/sqrt(fan_in)");
    TEST_ASSERT_TRUE_MESSAGE(biasMaxAbs > 0.0f, "bias is not drawn");
    TEST_ASSERT_TRUE_MESSAGE(biasMaxAbs <= bound * 1.001f, "bias exceeds 1/sqrt(fan_in)");
}

/* The truncated-normal scheme sets the bias to 0 (no draw), as in every other factory. */
void testConv2dInitTruncNormalZeroesTheBias(void) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);

    layer_t *layer =
        conv2dLayerInit(&(conv2dInit_t){.inChannels = 3,
                                        .outChannels = 16,
                                        .kernelSize = 3,
                                        .bias = BIAS_TRUE,
                                        .weightInit = {INIT_TRUNC_NORMAL, .key = initKey()}},
                        &lq);
    float weightMaxAbs = maxAbsFloat(layer->config->conv2d->weights->param);
    float biasMaxAbs = maxAbsFloat(layer->config->conv2d->bias->param);
    freeConv2dLayer(layer);
    freeQuantization(q);

    TEST_ASSERT_EQUAL_FLOAT_MESSAGE(0.0f, biasMaxAbs, "trunc-normal bias must be 0");
    TEST_ASSERT_TRUE_MESSAGE(weightMaxAbs > 0.0f, "weights are not drawn");
}

void testConv2dLayerInitPaddingDefaultIsValid(void) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);

    layer_t *layer = conv2dLayerInit(
        &(conv2dInit_t){
            .inChannels = 1, .outChannels = 1, .kernelSize = 3, .weightInit.key = initKey()},
        &lq);

    const conv2dConfig_t *cfg = layer->config->conv2d;
    const kernel_t *axes[2] = {&cfg->kernel->h, &cfg->kernel->w};
    for (size_t a = 0; a < 2; a++) {
        TEST_ASSERT_EQUAL_INT(VALID, axes[a]->paddingType);
        TEST_ASSERT_EQUAL_size_t(3, axes[a]->size);
        TEST_ASSERT_EQUAL_size_t(1, axes[a]->stride);
        TEST_ASSERT_EQUAL_size_t(1, axes[a]->dilation);
    }
    TEST_ASSERT_EQUAL_size_t(1, cfg->groups);
    TEST_ASSERT_NOT_NULL(cfg->bias);

    freeConv2dLayer(layer);
    freeQuantization(q);
}

void testConv2dLayerInitRejectsGroupsNotDividingChannels(void) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);

    ASSERT_EXITS_WITH_OUTPUT(1, "conv2dLayerInit: inChannels (6) must be divisible by groups (4)",
                             (void)conv2dLayerInit(&(conv2dInit_t){.inChannels = 6,
                                                                   .outChannels = 8,
                                                                   .kernelSize = 3,
                                                                   .groups = 4,
                                                                   .weightInit.key = initKey()},
                                                   &lq));
    ASSERT_EXITS_WITH_OUTPUT(1, "conv2dLayerInit: outChannels (6) must be divisible by groups (4)",
                             (void)conv2dLayerInit(&(conv2dInit_t){.inChannels = 8,
                                                                   .outChannels = 6,
                                                                   .kernelSize = 3,
                                                                   .groups = 4,
                                                                   .weightInit.key = initKey()},
                                                   &lq));
    freeQuantization(q);
}

void testConv2dLayerInitRejectsCausalPadding(void) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    ASSERT_EXITS_WITH_OUTPUT(1, "conv2dLayerInit: CAUSAL padding is Conv1d only",
                             (void)conv2dLayerInit(&(conv2dInit_t){.inChannels = 2,
                                                                   .outChannels = 2,
                                                                   .kernelSize = 3,
                                                                   .padding = CAUSAL,
                                                                   .weightInit.key = initKey()},
                                                   &lq));
    freeQuantization(q);
}

void testConv2dLayerInitOwningFreesAllAllocationsWithoutLeak(void) {
    for (int i = 0; i < 5; i++) {
        quantization_t *q = quantizationInitFloat();
        layerQuant_t lq;
        layerQuantInitUniform(&lq, q);

        layer_t *layer = conv2dLayerInitOwning(&(conv2dInit_t){.inChannels = 8,
                                                               .outChannels = 4,
                                                               .kernelSize = 3,
                                                               .bias = BIAS_TRUE,
                                                               .weightInit.key = initKey()},
                                               &lq);
        conv2dConfig_t *cfg = layer->config->conv2d;
        TEST_ASSERT_TRUE(cfg->ownsQuantizations);
        TEST_ASSERT_NOT_EQUAL(q, cfg->outputQ);

        freeQuantization(q);
        freeConv2dLayer(layer);
    }
}

/* The optimizer's state count and its parameter walk agree on CONV2D: weight
 * and bias when trainable, the weight alone when bias-less, nothing when
 * frozen. */
void testSgdCollectsConv2dWeightAndBiasAndSkipsFrozen(void) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    conv2dInit_t init = {
        .inChannels = 2, .outChannels = 4, .kernelSize = 3, .weightInit.key = initKey()};
    layer_t *trainable = conv2dLayerInit(&init, &lq);
    init.trainable = TRAINABLE_FALSE;
    layer_t *frozen = conv2dLayerInit(&init, &lq);
    init.trainable = TRAINABLE_DEFAULT;
    init.bias = BIAS_FALSE;
    layer_t *biasless = conv2dLayerInit(&init, &lq);

    layer_t *model[] = {trainable, frozen, biasless};
    TEST_ASSERT_EQUAL_size_t(2, calcTotalNumberOfStates(&MODEL_CHAIN(model, 1)));
    TEST_ASSERT_EQUAL_size_t(0, calcTotalNumberOfStates(&MODEL_CHAIN(&model[1], 1)));
    TEST_ASSERT_EQUAL_size_t(1, calcTotalNumberOfStates(&MODEL_CHAIN(&model[2], 1)));

    parameter_t *slots[3] = {NULL, NULL, NULL};
    TEST_ASSERT_EQUAL_size_t(3, calcTotalNumberOfStates(&MODEL_CHAIN(model, 3)));
    collectTrainableParameters(&MODEL_CHAIN(model, 3), slots);
    TEST_ASSERT_EQUAL_PTR(trainable->config->conv2d->weights, slots[0]);
    TEST_ASSERT_EQUAL_PTR(trainable->config->conv2d->bias, slots[1]);
    TEST_ASSERT_EQUAL_PTR(biasless->config->conv2d->weights, slots[2]);

    freeConv2dLayer(biasless);
    freeConv2dLayer(frozen);
    freeConv2dLayer(trainable);
    freeQuantization(q);
}

/* PyTorch's Xavier fans come from the weight shape alone ([Cout, Cin/groups, k, k]: fan_in =
 * Cin/groups*k*k, fan_out = Cout*k*k), so a grouped conv draws exactly what the ungrouped conv
 * with the same weight shape draws from the same key. */
static layer_t *xavierConv2d(size_t inChannels, size_t groups, quantization_t *q) {
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    layer_t *layer = conv2dLayerInit(
        &(conv2dInit_t){.inChannels = inChannels,
                        .outChannels = 8,
                        .kernelSize = 3,
                        .groups = groups,
                        .bias = BIAS_FALSE,
                        .weightInit = {.scheme = INIT_XAVIER_UNIFORM, .key = initKey()}},
        &lq);
    return layer;
}

void testConv2dGroupedXavierFanOutCountsAllOutputChannels(void) {
    quantization_t *q = quantizationInitFloat();
    const size_t groupings[2] = {4, 8};
    for (size_t i = 0; i < 2; i++) {
        size_t groups = groupings[i];
        layer_t *grouped = xavierConv2d(8, groups, q);
        layer_t *ungrouped = xavierConv2d(8 / groups, 1, q);
        const tensor_t *wg = grouped->config->conv2d->weights->param;
        const tensor_t *wu = ungrouped->config->conv2d->weights->param;
        size_t n = calcNumberOfElementsByTensor((tensor_t *)wg);
        /* torch bound: sqrt(6 / (fan_in + fan_out)), fan_in = 8/groups*9, fan_out = 8*9. */
        float torchBound = sqrtf(6.0f / (float)((8 / groups) * 9 + 72));
        float maxAbs = maxAbsFloat(wg);
        TEST_ASSERT_EQUAL_size_t(calcNumberOfElementsByTensor((tensor_t *)wu), n);
        TEST_ASSERT_EQUAL_MEMORY(wu->data, wg->data, n * sizeof(float));
        TEST_ASSERT_TRUE_MESSAGE(maxAbs <= torchBound * 1.001f, "exceeds the torch Xavier bound");
        freeConv2dLayer(ungrouped);
        freeConv2dLayer(grouped);
    }
    freeQuantization(q);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(testConv2dLayerInitDepthwiseWeightShapeIsCx1xKxK);
    RUN_TEST(testConv2dLayerInitDefaultWeightsWithinPyTorchBound);
    RUN_TEST(testConv2dInitTruncNormalZeroesTheBias);
    RUN_TEST(testConv2dLayerInitPaddingDefaultIsValid);
    RUN_TEST(testConv2dLayerInitRejectsGroupsNotDividingChannels);
    RUN_TEST(testConv2dLayerInitRejectsCausalPadding);
    RUN_TEST(testConv2dLayerInitOwningFreesAllAllocationsWithoutLeak);
    RUN_TEST(testSgdCollectsConv2dWeightAndBiasAndSkipsFrozen);
    RUN_TEST(testConv2dGroupedXavierFanOutCountsAllOutputChannels);
    return UNITY_END();
}
