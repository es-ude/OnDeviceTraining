#define SOURCE_FILE "UNIT_TEST_CONV1D_API"

#include <math.h>

#include "ArithmeticType.h"
#include "Conv1d.h"
#include "Conv1dApi.h"
#include "DeathTest.h"
#include "Kernel.h"
#include "Layer.h"
#include "LayerCommon.h"
#include "LayerQuant.h"
#include "QuantizationApi.h"
#include "RNG.h"
#include "Tensor.h"
#include "TensorApi.h"
#include "unity.h"

void setUp() {}
void tearDown() {}

/*! Returns the max |value| over a FLOAT32 tensor's data buffer. */
static float maxAbsFloat(const tensor_t *t) {
    const float *vals = (const float *)t->data;
    size_t n = t->shape->dimensions[0];
    for (size_t d = 1; d < t->shape->numberOfDimensions; d++) {
        n *= t->shape->dimensions[d];
    }
    float m = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float a = fabsf(vals[i]);
        if (a > m) {
            m = a;
        }
    }
    return m;
}

void testConv1dLayerInitBorrowingBuildsLayerWithCorrectShape(void) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);

    const rngKey_t initKey = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    layer_t *layer = conv1dLayerInit(
        &(conv1dInit_t){
            .inChannels = 3,
            .outChannels = 4,
            .kernelSize = 5,
            .padding = VALID,
            .stride = 1,
            .dilation = 1,
            .groups = 1,
            .bias = BIAS_TRUE,
            .weightInit.key = &initKey,
        },
        &lq);

    TEST_ASSERT_NOT_NULL(layer);
    TEST_ASSERT_EQUAL_INT(CONV1D, layer->type);

    conv1dConfig_t *cfg = layer->config->conv1d;
    TEST_ASSERT_NOT_NULL(cfg);
    TEST_ASSERT_FALSE(cfg->ownsQuantizations);

    /* Borrowing variant stores the storage pointer verbatim; the arithmetic
     * slots are by-value derivations of q's type. */
    TEST_ASSERT_EQUAL_PTR(q, cfg->outputQ);
    TEST_ASSERT_EQUAL_INT(ARITH_FLOAT32, cfg->weightGradMath.type);
    TEST_ASSERT_EQUAL_INT(ARITH_FLOAT32, cfg->biasGradMath.type);
    TEST_ASSERT_EQUAL_PTR(q, cfg->propLossQ);

    /* Weights allocated with shape [outChannels, inChannels/groups, kernelSize] */
    TEST_ASSERT_NOT_NULL(cfg->weights);
    tensor_t *weightTensor = cfg->weights->param;
    TEST_ASSERT_NOT_NULL(weightTensor);
    TEST_ASSERT_EQUAL_UINT(3, weightTensor->shape->numberOfDimensions);
    TEST_ASSERT_EQUAL_UINT(4, weightTensor->shape->dimensions[0]); /* outChannels */
    TEST_ASSERT_EQUAL_UINT(3, weightTensor->shape->dimensions[1]); /* inChannels / groups */
    TEST_ASSERT_EQUAL_UINT(5, weightTensor->shape->dimensions[2]); /* kernelSize */

    /* Bias allocated with shape [outChannels] */
    TEST_ASSERT_NOT_NULL(cfg->bias);
    tensor_t *biasTensor = cfg->bias->param;
    TEST_ASSERT_NOT_NULL(biasTensor);
    TEST_ASSERT_EQUAL_UINT(1, biasTensor->shape->numberOfDimensions);
    TEST_ASSERT_EQUAL_UINT(4, biasTensor->shape->dimensions[0]);

    /* Kernel populated from init struct */
    TEST_ASSERT_NOT_NULL(cfg->kernel);
    TEST_ASSERT_EQUAL_UINT(5, cfg->kernel->size);
    TEST_ASSERT_EQUAL_INT(VALID, cfg->kernel->paddingType);
    TEST_ASSERT_EQUAL_UINT(1, cfg->kernel->stride);
    TEST_ASSERT_EQUAL_UINT(1, cfg->kernel->dilation);

    /* groups defaulted to 1 explicitly via init */
    TEST_ASSERT_EQUAL_UINT(1, cfg->groups);

    freeConv1dLayer(layer);
    freeQuantization(q);
}

void testConv1dLayerInitBorrowingBiasDefaultResolvesToTrue(void) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);

    const rngKey_t initKey = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    layer_t *layer = conv1dLayerInit(
        &(conv1dInit_t){
            .inChannels = 1,
            .outChannels = 2,
            .kernelSize = 3,
            /* .bias omitted → BIAS_DEFAULT (0) → resolves to true */
            .weightInit.key = &initKey,
        },
        &lq);

    conv1dConfig_t *cfg = layer->config->conv1d;
    TEST_ASSERT_NOT_NULL(cfg->bias);

    freeConv1dLayer(layer);
    freeQuantization(q);
}

void testConv1dLayerInitBorrowingBiasFalseLeavesBiasNull(void) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);

    const rngKey_t initKey = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    layer_t *layer = conv1dLayerInit(
        &(conv1dInit_t){
            .inChannels = 1,
            .outChannels = 2,
            .kernelSize = 3,
            .bias = BIAS_FALSE,
            .weightInit.key = &initKey,
        },
        &lq);

    conv1dConfig_t *cfg = layer->config->conv1d;
    TEST_ASSERT_NULL(cfg->bias);

    freeConv1dLayer(layer);
    freeQuantization(q);
}

void testConv1dLayerInitBorrowingPaddingDefaultIsValid(void) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);

    const rngKey_t initKey = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    layer_t *layer = conv1dLayerInit(
        &(conv1dInit_t){
            .inChannels = 1,
            .outChannels = 1,
            .kernelSize = 3,
            /* .padding omitted → VALID (enum value 0) */
            /* .stride, .dilation, .groups omitted → 1 (resolved from 0) */
            .weightInit.key = &initKey,
        },
        &lq);

    conv1dConfig_t *cfg = layer->config->conv1d;
    TEST_ASSERT_EQUAL_INT(VALID, cfg->kernel->paddingType);
    TEST_ASSERT_EQUAL_UINT(1, cfg->kernel->stride);
    TEST_ASSERT_EQUAL_UINT(1, cfg->kernel->dilation);
    TEST_ASSERT_EQUAL_UINT(1, cfg->groups);

    freeConv1dLayer(layer);
    freeQuantization(q);
}

/* The factory hands CAUSAL to the kernel: L_out = L, and output t sees only
 * inputs <= t (an impulse at the last step leaves every earlier output at the
 * bias). */
void testConv1dLayerInitCausalKeepsLengthAndSeesOnlyThePast(void) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    const rngKey_t initKey = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    layer_t *layer = conv1dLayerInit(&(conv1dInit_t){.inChannels = 1,
                                                     .outChannels = 1,
                                                     .kernelSize = 3,
                                                     .dilation = 2,
                                                     .padding = CAUSAL,
                                                     .weightInit.key = &initKey},
                                     &lq);
    size_t dims[] = {1, 1, 8};
    tensor_t *input = initTensor(buildOwnedShape(dims, 3), quantizationInitFloat(), NULL);
    ((float *)input->data)[7] = 1.0f;
    tensor_t *output = initTensor(buildOwnedShape(dims, 3), quantizationInitFloat(), NULL);

    conv1dForward(layer, input, output, NULL);

    float bias = ((float *)layer->config->conv1d->bias->param->data)[0];
    float lastTap = ((float *)layer->config->conv1d->weights->param->data)[2];
    for (size_t t = 0; t < 7; t++) {
        TEST_ASSERT_EQUAL_FLOAT(bias, ((float *)output->data)[t]);
    }
    TEST_ASSERT_EQUAL_FLOAT(bias + lastTap, ((float *)output->data)[7]);

    freeTensor(output);
    freeTensor(input);
    freeConv1dLayer(layer);
    freeQuantization(q);
}

void testConv1dLayerInitOwningDeepCopiesQuantizations(void) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);

    const rngKey_t initKey = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    layer_t *layer = conv1dLayerInitOwning(
        &(conv1dInit_t){
            .inChannels = 3,
            .outChannels = 4,
            .kernelSize = 5,
            .bias = BIAS_TRUE,
            .weightInit.key = &initKey,
        },
        &lq);

    conv1dConfig_t *cfg = layer->config->conv1d;

    /* Owning variant: cfg->outputQ is a fresh allocation, NOT the original q */
    TEST_ASSERT_NOT_EQUAL(q, cfg->outputQ);
    TEST_ASSERT_EQUAL_INT(ARITH_FLOAT32, cfg->weightGradMath.type);
    TEST_ASSERT_EQUAL_INT(ARITH_FLOAT32, cfg->biasGradMath.type);
    TEST_ASSERT_NOT_EQUAL(q, cfg->propLossQ);

    /* But the copy has equal type to the original */
    TEST_ASSERT_EQUAL_INT(q->type, cfg->outputQ->type);

    /* ownsQuantizations flag is set */
    TEST_ASSERT_TRUE(cfg->ownsQuantizations);

    freeConv1dLayer(layer);
    freeQuantization(q);
}

void testConv1dLayerInitOwningFreesAllAllocationsWithoutLeak(void) {
    /* Build + free 5 layers — if anything leaks, LSan catches it in CI. */
    for (int i = 0; i < 5; i++) {
        quantization_t *q = quantizationInitFloat();
        layerQuant_t lq;
        layerQuantInitUniform(&lq, q);

        const rngKey_t initKey = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
        layer_t *layer = conv1dLayerInitOwning(
            &(conv1dInit_t){
                .inChannels = 8,
                .outChannels = 4,
                .kernelSize = 3,
                .bias = BIAS_TRUE,
                .weightInit.key = &initKey,
            },
            &lq);

        freeConv1dLayer(layer);
        freeQuantization(q);
    }
    TEST_PASS();
}

void testConv1dLayerInitKeepsFloat32GradEvenWithSymInt32BackwardMath(void) {
    /* Gradient storage defaults to FLOAT32 regardless of the gradient
     * arithmetic. */
    quantization_t *fwd = quantizationInitFloat();
    quantization_t *bwd = quantizationInitSymInt32(HALF_AWAY);
    layerQuant_t lq = {
        .forwardMath = arithmeticFromQuantization(fwd),
        .weightGradMath = arithmeticFromQuantization(bwd),
        .biasGradMath = arithmeticFromQuantization(bwd),
        .propLossMath = arithmeticFromQuantization(bwd),
        .outputQ = fwd,
        .propLossQ = bwd,
        .weightStorage = fwd,
        .biasStorage = fwd,
        .weightGradAccMode = OUT_ACC_DYNAMIC_RESCALE,
        .biasGradAccMode = OUT_ACC_DYNAMIC_RESCALE,
    };

    const rngKey_t initKey = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    layer_t *layer = conv1dLayerInit(
        &(conv1dInit_t){
            .inChannels = 2,
            .outChannels = 4,
            .kernelSize = 3,
            .bias = BIAS_TRUE,
            .weightInit.key = &initKey,
        },
        &lq);

    conv1dConfig_t *cfg = layer->config->conv1d;
    int weightGradType = cfg->weights->grad->quantization->type;
    int biasGradType = cfg->bias->grad->quantization->type;

    freeConv1dLayer(layer);
    freeQuantization(bwd);
    freeQuantization(fwd);

    TEST_ASSERT_EQUAL_INT_MESSAGE(FLOAT32, weightGradType, "Conv1d weight grad must stay FLOAT32");
    TEST_ASSERT_EQUAL_INT_MESSAGE(FLOAT32, biasGradType, "Conv1d bias grad must stay FLOAT32");
}

void testConv1dLayerInitOwningWeightGradStorageKnobOverridesFloatDefault(void) {
    /* Grad storage defaults to FLOAT32 when the knob is NULL; a non-NULL
     * weightGradStorage config must override that default end-to-end, through
     * the getQLike path gradInit uses. */
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    quantization_t *gradKnob = quantizationInitSymInt32WithBits(HALF_AWAY, 16);
    lq.weightGradStorage = gradKnob;

    const rngKey_t initKey = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    layer_t *layer = conv1dLayerInitOwning(
        &(conv1dInit_t){
            .inChannels = 3,
            .outChannels = 4,
            .kernelSize = 5,
            .bias = BIAS_TRUE,
            .weightInit.key = &initKey,
        },
        &lq);

    conv1dConfig_t *cfg = layer->config->conv1d;
    tensor_t *wGrad = getGradFromParameter(cfg->weights);
    int gradType = wGrad->quantization->type;
    /* Guard the qConfig dereference: a wrong-type grad (e.g. the knob silently
     * ignored) has qConfig == NULL for FLOAT32 — asserting gradType first
     * keeps that failure a clean assertion, not a NULL-deref crash. */
    uint8_t gradBits =
        (gradType == SYM_INT32) ? ((symInt32QConfig_t *)wGrad->quantization->qConfig)->qMaxBits : 0;

    freeConv1dLayer(layer);
    freeQuantization(gradKnob);
    freeQuantization(q);

    TEST_ASSERT_EQUAL_INT_MESSAGE(SYM_INT32, gradType,
                                  "weightGradStorage knob must override the FLOAT32 default");
    TEST_ASSERT_EQUAL_UINT8(16, gradBits);
}

void testConv1dLayerInitDefaultWeightsWithinPyTorchBound(void) {
    /* PyTorch default Conv1d init: weight ~ U(-1/sqrt(fan_in), +1/sqrt(fan_in)),
     * bias ~ U(-1/sqrt(fan_in), +1/sqrt(fan_in)); fan_in = inPerGroup*kernelSize.
     * Today the factory uses gain=sqrt(2) (He) -> bound sqrt(6)/sqrt(fan_in),
     * ~2.45x too wide, and bias is zero. Both must fail here pre-fix. */
    const size_t inChannels = 16, outChannels = 64, kernelSize = 8;
    const size_t fanIn = inChannels * kernelSize; /* groups=1 */
    const float bound = 1.0f / sqrtf((float)fanIn);

    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);

    const rngKey_t initKey = rngFold(rngKeyFromSeed(123u), RNG_TAG_INIT, 0u);
    layer_t *layer = conv1dLayerInit(
        &(conv1dInit_t){
            .inChannels = inChannels,
            .outChannels = outChannels,
            .kernelSize = kernelSize,
            .bias = BIAS_TRUE,
            .weightInit.key = &initKey,
        },
        &lq);

    conv1dConfig_t *cfg = layer->config->conv1d;
    float weightMaxAbs = maxAbsFloat(cfg->weights->param);
    float biasMaxAbs = maxAbsFloat(cfg->bias->param);

    freeConv1dLayer(layer);
    freeQuantization(q);

    /* Weights must lie inside the PyTorch bound (with float slack). */
    TEST_ASSERT_TRUE_MESSAGE(weightMaxAbs <= bound * 1.001f,
                             "Conv1d default weights exceed PyTorch bound 1/sqrt(fan_in)");
    /* And nearly reach it (a uniform of 8192 samples gets very close). */
    TEST_ASSERT_TRUE_MESSAGE(weightMaxAbs >= bound * 0.85f,
                             "Conv1d default weights far below PyTorch bound -> wrong scale");
    /* Bias must be drawn from the same uniform: nonzero and within bound. */
    TEST_ASSERT_TRUE_MESSAGE(biasMaxAbs > 0.0f,
                             "Conv1d default bias is zero (PyTorch draws it from a uniform)");
    TEST_ASSERT_TRUE_MESSAGE(biasMaxAbs <= bound * 1.001f,
                             "Conv1d default bias exceeds PyTorch bound 1/sqrt(fan_in)");
}

void testConv1dLayerInitKaimingUniformOverrideUsesHeBound(void) {
    /* Explicit weightInit = {INIT_KAIMING_UNIFORM} -> He init, default gain
     * sqrt(2): kaimingUniform(sqrt(2), fan_in) = uniform(+/- sqrt(6)/sqrt(fan_in)).
     * Must be wider than the PyTorch default bound (proves the override took
     * effect) yet within the He bound. */
    const size_t inChannels = 16, outChannels = 64, kernelSize = 8;
    const size_t fanIn = inChannels * kernelSize; /* groups=1 */
    const float defaultBound = 1.0f / sqrtf((float)fanIn);
    const float heBound = sqrtf(6.0f) / sqrtf((float)fanIn);

    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);

    const rngKey_t initKey = rngFold(rngKeyFromSeed(123u), RNG_TAG_INIT, 0u);
    layer_t *layer = conv1dLayerInit(
        &(conv1dInit_t){
            .inChannels = inChannels,
            .outChannels = outChannels,
            .kernelSize = kernelSize,
            .bias = BIAS_TRUE,
            .weightInit = {INIT_KAIMING_UNIFORM, .key = &initKey},
        },
        &lq);

    conv1dConfig_t *cfg = layer->config->conv1d;
    float weightMaxAbs = maxAbsFloat(cfg->weights->param);
    /* Bias is ALWAYS the PyTorch default uniform(+/- 1/sqrt(fan_in)),
     * independent of the weight scheme. */
    float biasMaxAbs = maxAbsFloat(cfg->bias->param);

    freeConv1dLayer(layer);
    freeQuantization(q);

    TEST_ASSERT_TRUE_MESSAGE(weightMaxAbs > defaultBound,
                             "He override did not widen weights beyond the PyTorch default bound");
    TEST_ASSERT_TRUE_MESSAGE(weightMaxAbs <= heBound * 1.001f,
                             "He weights exceed the sqrt(6)/sqrt(fan_in) bound");
    TEST_ASSERT_TRUE_MESSAGE(biasMaxAbs <= defaultBound * 1.001f,
                             "Bias must stay PyTorch default uniform regardless of weight scheme");
}

void testConv1dLayerInitRejectsInvalidWeightGradAccMode(void) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    lq.weightGradAccMode = OUT_WRITE;

    const rngKey_t initKey = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    ASSERT_EXITS_WITH_OUTPUT(
        1, "conv1dLayerInit: layerQuant.weightGradAccMode: not a valid grad accumulate mode",
        (void)conv1dLayerInit(
            &(conv1dInit_t){
                .inChannels = 1, .outChannels = 2, .kernelSize = 3, .weightInit.key = &initKey},
            &lq));
    freeQuantization(q);
}

/* The scheme is checked at the factory entry, before any parameter is allocated. */
void testConv1dLayerInitRejectsAnUnknownInitScheme(void) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);

    const rngKey_t initKey = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    ASSERT_EXITS_WITH_OUTPUT(
        1, "conv1dLayerInit: invalid weightInit.scheme (got 9)",
        (void)conv1dLayerInit(
            &(conv1dInit_t){.inChannels = 1,
                            .outChannels = 2,
                            .kernelSize = 3,
                            .weightInit = {.scheme = (initScheme_t)9, .key = &initKey}},
            &lq));
    freeQuantization(q);
}

/* PyTorch's Xavier fans come from the weight shape alone ([Cout, Cin/groups, k]: fan_in =
 * Cin/groups*k, fan_out = Cout*k), so a grouped conv draws exactly what the ungrouped conv with
 * the same weight shape draws from the same key. */
static layer_t *xavierConv1d(size_t inChannels, size_t groups, quantization_t *q) {
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    const rngKey_t initKey = rngFold(rngKeyFromSeed(7u), RNG_TAG_INIT, 0u);
    return conv1dLayerInit(&(conv1dInit_t){.inChannels = inChannels,
                                           .outChannels = 8,
                                           .kernelSize = 3,
                                           .groups = groups,
                                           .bias = BIAS_FALSE,
                                           .weightInit = {INIT_XAVIER_UNIFORM, .key = &initKey}},
                           &lq);
}

void testConv1dGroupedXavierFanOutCountsAllOutputChannels(void) {
    quantization_t *q = quantizationInitFloat();
    const size_t groupings[2] = {4, 8};
    for (size_t i = 0; i < 2; i++) {
        size_t groups = groupings[i];
        layer_t *grouped = xavierConv1d(8, groups, q);
        layer_t *ungrouped = xavierConv1d(8 / groups, 1, q);
        const tensor_t *wg = grouped->config->conv1d->weights->param;
        const tensor_t *wu = ungrouped->config->conv1d->weights->param;
        size_t n = 8 * (8 / groups) * 3;
        /* torch bound: sqrt(6 / (fan_in + fan_out)), fan_in = 8/groups*3, fan_out = 8*3. */
        float torchBound = sqrtf(6.0f / (float)((8 / groups) * 3 + 24));
        float maxAbs = maxAbsFloat(wg);
        TEST_ASSERT_EQUAL_MEMORY(wu->data, wg->data, n * sizeof(float));
        TEST_ASSERT_TRUE_MESSAGE(maxAbs <= torchBound * 1.001f, "exceeds the torch Xavier bound");
        freeConv1dLayer(ungrouped);
        freeConv1dLayer(grouped);
    }
    freeQuantization(q);
}

/* Sample std of a FLOAT32 tensor, accumulated in double. */
static double sampleStdFloat(tensor_t *t) {
    const float *vals = (const float *)t->data;
    size_t n = calcNumberOfElementsByTensor(t);
    double sum = 0.0, sumSq = 0.0;
    for (size_t i = 0; i < n; i++) {
        sum += vals[i];
        sumSq += (double)vals[i] * vals[i];
    }
    double mean = sum / (double)n;
    return sqrt(sumSq / (double)n - mean * mean);
}

static double truncNormalConv1dWeightStd(size_t inChannels, size_t outChannels, uint32_t seed) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    const rngKey_t initKey = rngFold(rngKeyFromSeed(seed), RNG_TAG_INIT, 0u);
    layer_t *layer =
        conv1dLayerInit(&(conv1dInit_t){.inChannels = inChannels,
                                        .outChannels = outChannels,
                                        .kernelSize = 10,
                                        .weightInit = {INIT_TRUNC_NORMAL, .key = &initKey}},
                        &lq);
    double std = sampleStdFloat(layer->config->conv1d->weights->param);
    freeConv1dLayer(layer);
    freeQuantization(q);
    return std;
}

/* Trunc-normal's std is a fixed number (std 0 -> 0.02), not a fan-in rule: fan-in 40
 * and 400 both give 0.02 * 0.8796 (the std of N(0, 0.02) cut at +/-2 std). The default
 * scheme would give 1/sqrt(3 fan_in): 0.091 vs 0.029. 20000 weights each put the sample
 * std's relative standard error under 0.5 %, so 3 % is over 6 of them. */
void testConv1dInitTruncNormalUsesStdNotFanIn(void) {
    const float want = 0.02f * 0.8796f;
    const float fanIn40 = (float)truncNormalConv1dWeightStd(4, 500, 3u);
    const float fanIn400 = (float)truncNormalConv1dWeightStd(40, 50, 4u);
    TEST_ASSERT_FLOAT_WITHIN(0.03f * want, want, fanIn40);
    TEST_ASSERT_FLOAT_WITHIN(0.03f * want, want, fanIn400);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(testConv1dLayerInitBorrowingBuildsLayerWithCorrectShape);
    RUN_TEST(testConv1dLayerInitBorrowingBiasDefaultResolvesToTrue);
    RUN_TEST(testConv1dLayerInitBorrowingBiasFalseLeavesBiasNull);
    RUN_TEST(testConv1dLayerInitBorrowingPaddingDefaultIsValid);
    RUN_TEST(testConv1dLayerInitCausalKeepsLengthAndSeesOnlyThePast);
    RUN_TEST(testConv1dLayerInitOwningDeepCopiesQuantizations);
    RUN_TEST(testConv1dLayerInitOwningFreesAllAllocationsWithoutLeak);
    RUN_TEST(testConv1dLayerInitKeepsFloat32GradEvenWithSymInt32BackwardMath);
    RUN_TEST(testConv1dLayerInitOwningWeightGradStorageKnobOverridesFloatDefault);
    RUN_TEST(testConv1dLayerInitDefaultWeightsWithinPyTorchBound);
    RUN_TEST(testConv1dLayerInitKaimingUniformOverrideUsesHeBound);
    RUN_TEST(testConv1dInitTruncNormalUsesStdNotFanIn);
    RUN_TEST(testConv1dLayerInitRejectsInvalidWeightGradAccMode);
    RUN_TEST(testConv1dLayerInitRejectsAnUnknownInitScheme);
    RUN_TEST(testConv1dGroupedXavierFanOutCountsAllOutputChannels);
    return UNITY_END();
}
