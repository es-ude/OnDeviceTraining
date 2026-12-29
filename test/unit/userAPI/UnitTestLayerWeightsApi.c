#define SOURCE_FILE "UNIT_TEST_LAYER_WEIGHTS_API"

#include <string.h>

#include "BorrowedLayer.h"
#include "Conv1d.h"
#include "Conv1dApi.h"
#include "Conv1dTransposed.h"
#include "Conv1dTransposedApi.h"
#include "DeathTest.h"
#include "DyadicScale.h"
#include "LayerCommon.h"
#include "LayerNorm.h"
#include "LayerNormApi.h"
#include "LayerQuant.h"
#include "LayerWeightsApi.h"
#include "Linear.h"
#include "LinearApi.h"
#include "QuantizationApi.h"
#include "RNG.h"
#include "ReluApi.h"
#include "StorageApi.h"
#include "Tensor.h"
#include "TensorApi.h"
#include "TensorConversion.h"
#include "unity.h"

void setUp() {}
void tearDown() {}

void testLayerLoadWeightsLinearOverwritesWeightAndBiasTensors(void) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);

    const rngKey_t initKey = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    layer_t *layer = linearLayerInit(
        &(linearInit_t){
            .inFeatures = 3,
            .outFeatures = 2,
            .bias = BIAS_TRUE,
            .weightInit.key = &initKey,
        },
        &lq);

    float weightData[6] = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f};
    float biasData[2] = {-1.f, -2.f};

    layerLoadWeights(layer, weightData, biasData);

    linearConfig_t *cfg = layer->config->linear;
    float *loadedWeights = (float *)cfg->weights->param->data;
    float *loadedBias = (float *)cfg->bias->param->data;

    TEST_ASSERT_EQUAL_FLOAT_ARRAY(weightData, loadedWeights, 6);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(biasData, loadedBias, 2);

    freeLinearLayer(layer);
}

void testLayerLoadWeightsLinearNoBiasAcceptsNullBiasData(void) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);

    const rngKey_t initKey = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    layer_t *layer = linearLayerInit(
        &(linearInit_t){
            .inFeatures = 3,
            .outFeatures = 2,
            .bias = BIAS_FALSE,
            .weightInit.key = &initKey,
        },
        &lq);

    float weightData[6] = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f};
    layerLoadWeights(layer, weightData, NULL);

    linearConfig_t *cfg = layer->config->linear;
    float *loadedWeights = (float *)cfg->weights->param->data;
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(weightData, loadedWeights, 6);
    TEST_ASSERT_NULL(cfg->bias);

    freeLinearLayer(layer);
}

void testLayerLoadWeightsLinearQuantizesForSymStorage(void) {
    /* linearLayerInit's KAIMING/uniform init requires FLOAT32-native weight
     * storage (LayerCommon.c requireFloat32, by design — #270), so the
     * SYM_INT32-native Linear layer is built via the shared
     * buildBorrowedLinearLayer helper rather than through the factory. This
     * exercises the LINEAR arm of layerLoadWeights on non-FLOAT32 storage —
     * only the LAYERNORM arm had an equivalent SYM-storage test (above); the
     * Task-9 memcpy -> tensorFillFromFloatBuffer fix was otherwise untested
     * here. */
    size_t *weightDims = reserveMemory(2 * sizeof(size_t));
    weightDims[0] = 2;
    weightDims[1] = 3;
    size_t *weightOrder = reserveMemory(2 * sizeof(size_t));
    setOrderOfDimsForNewTensor(2, weightOrder);
    shape_t *weightShape = reserveMemory(sizeof(shape_t));
    setShape(weightShape, weightDims, 2, weightOrder);
    tensor_t *weightParam = initTensor(weightShape, quantizationInitSymInt32(HALF_AWAY), NULL);
    parameter_t *weights = parameterInit(weightParam, NULL);

    size_t *biasDims = reserveMemory(1 * sizeof(size_t));
    biasDims[0] = 2;
    size_t *biasOrder = reserveMemory(1 * sizeof(size_t));
    setOrderOfDimsForNewTensor(1, biasOrder);
    shape_t *biasShape = reserveMemory(sizeof(shape_t));
    setShape(biasShape, biasDims, 1, biasOrder);
    tensor_t *biasParam = initTensor(biasShape, quantizationInitSymInt32(HALF_AWAY), NULL);
    parameter_t *bias = parameterInit(biasParam, NULL);

    layer_t *layer = buildBorrowedLinearLayer(weights, bias, weightParam->quantization);

    float weightData[6] = {-1.f, 2.f, -3.f, 4.f, 5.f, -6.f};
    float biasData[2] = {-1.f, 3.f};
    layerLoadWeights(layer, weightData, biasData);

    int32_t loadedWeightMantissas[6];
    memcpy(loadedWeightMantissas, weightParam->data, sizeof(loadedWeightMantissas));
    float loadedWeightScale =
        odtScaleToFloat(((symInt32QConfig_t *)weightParam->quantization->qConfig)->scale);
    int32_t loadedBiasMantissas[2];
    memcpy(loadedBiasMantissas, biasParam->data, sizeof(loadedBiasMantissas));
    float loadedBiasScale =
        odtScaleToFloat(((symInt32QConfig_t *)biasParam->quantization->qConfig)->scale);

    /* Gold: convertTensor directly on the same float source, independent of
     * layerLoadWeights's own dispatch (a reverted memcpy would reinterpret
     * weightData's float bit patterns as int32 mantissas — nowhere near
     * these absmax-derived golds). */
    quantization_t floatQ;
    initFloat32Quantization(&floatQ);

    tensor_t *weightGold =
        initTensor(getShapeLike(weightParam->shape), quantizationInitSymInt32(HALF_AWAY), NULL);
    tensor_t weightSrcView;
    setTensorValues(&weightSrcView, (uint8_t *)weightData, weightGold->shape, &floatQ, NULL);
    convertTensor(&weightSrcView, weightGold, NULL);
    int32_t goldWeightMantissas[6];
    memcpy(goldWeightMantissas, weightGold->data, sizeof(goldWeightMantissas));
    float goldWeightScale =
        odtScaleToFloat(((symInt32QConfig_t *)weightGold->quantization->qConfig)->scale);

    tensor_t *biasGold =
        initTensor(getShapeLike(biasParam->shape), quantizationInitSymInt32(HALF_AWAY), NULL);
    tensor_t biasSrcView;
    setTensorValues(&biasSrcView, (uint8_t *)biasData, biasGold->shape, &floatQ, NULL);
    convertTensor(&biasSrcView, biasGold, NULL);
    int32_t goldBiasMantissas[2];
    memcpy(goldBiasMantissas, biasGold->data, sizeof(goldBiasMantissas));
    float goldBiasScale =
        odtScaleToFloat(((symInt32QConfig_t *)biasGold->quantization->qConfig)->scale);

    freeLinearLayer(layer);
    freeTensor(weightGold);
    freeTensor(biasGold);

    TEST_ASSERT_EQUAL_INT32_ARRAY(goldWeightMantissas, loadedWeightMantissas, 6);
    TEST_ASSERT_EQUAL_FLOAT(goldWeightScale, loadedWeightScale);
    TEST_ASSERT_EQUAL_INT32_ARRAY(goldBiasMantissas, loadedBiasMantissas, 2);
    TEST_ASSERT_EQUAL_FLOAT(goldBiasScale, loadedBiasScale);
}

void testLayerLoadWeightsConv1dOverwritesWeightAndBiasTensors(void) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);

    const rngKey_t initKey = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    layer_t *layer = conv1dLayerInit(
        &(conv1dInit_t){
            .inChannels = 2,
            .outChannels = 3,
            .kernelSize = 4,
            .bias = BIAS_TRUE,
            .weightInit.key = &initKey,
        },
        &lq);

    /* Weight tensor: [outChannels=3, inChannels/groups=2, K=4] → 24 elems
     * Bias tensor:   [outChannels=3] → 3 elems */
    float weightData[24] = {
        1.f,  2.f,  3.f,  4.f,  5.f,  6.f,  7.f,  8.f,  9.f,  10.f, 11.f, 12.f,
        13.f, 14.f, 15.f, 16.f, 17.f, 18.f, 19.f, 20.f, 21.f, 22.f, 23.f, 24.f,
    };
    float biasData[3] = {-1.f, -2.f, -3.f};

    layerLoadWeights(layer, weightData, biasData);

    conv1dConfig_t *cfg = layer->config->conv1d;
    float *loadedWeights = (float *)cfg->weights->param->data;
    float *loadedBias = (float *)cfg->bias->param->data;

    TEST_ASSERT_EQUAL_FLOAT_ARRAY(weightData, loadedWeights, 24);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(biasData, loadedBias, 3);

    freeConv1dLayer(layer);
    freeQuantization(q);
}

void testLayerLoadWeightsConv1dNoBiasAcceptsNullBiasData(void) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);

    const rngKey_t initKey = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    layer_t *layer = conv1dLayerInit(
        &(conv1dInit_t){
            .inChannels = 1,
            .outChannels = 1,
            .kernelSize = 3,
            .bias = BIAS_FALSE,
            .weightInit.key = &initKey,
        },
        &lq);

    float weightData[3] = {0.5f, 0.25f, 0.125f};
    layerLoadWeights(layer, weightData, NULL);

    conv1dConfig_t *cfg = layer->config->conv1d;
    float *loadedWeights = (float *)cfg->weights->param->data;
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(weightData, loadedWeights, 3);
    TEST_ASSERT_NULL(cfg->bias);

    freeConv1dLayer(layer);
    freeQuantization(q);
}

void testLayerLoadWeightsConv1dTransposedOverwritesWeightAndBiasTensors(void) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);

    const rngKey_t initKey = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    layer_t *layer = conv1dTransposedLayerInit(
        &(conv1dTransposedInit_t){
            .inChannels = 4,
            .outChannels = 2,
            .kernelSize = 3,
            .bias = BIAS_TRUE,
            .weightInit.key = &initKey,
        },
        &lq);

    /* Weight tensor: [inChannels=4, outChannels/groups=2, K=3] → 24 elems.
     * NOTE the SWAP relative to Conv1d. */
    float weightData[24] = {0};
    for (size_t i = 0; i < 24; i++) {
        weightData[i] = (float)(i + 100);
    }
    float biasData[2] = {-10.f, -20.f};

    layerLoadWeights(layer, weightData, biasData);

    conv1dTransposedConfig_t *cfg = layer->config->conv1dTransposed;
    float *loadedWeights = (float *)cfg->weights->param->data;
    float *loadedBias = (float *)cfg->bias->param->data;

    TEST_ASSERT_EQUAL_FLOAT_ARRAY(weightData, loadedWeights, 24);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(biasData, loadedBias, 2);

    freeConv1dTransposedLayer(layer);
    freeQuantization(q);
}

void testLayerLoadWeightsLayerNormOverwritesGammaAndBeta(void) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);

    size_t normShape[] = {3};
    layer_t *layer = layerNormLayerInit(
        &(layerNormInit_t){.normalizedShape = normShape, .numNormDims = 1, .eps = 1e-5f}, &lq);

    float gammaData[3] = {2.f, 3.f, 4.f};
    float betaData[3] = {-1.f, -2.f, -3.f};
    layerLoadWeights(layer, gammaData, betaData);

    layerNormConfig_t *cfg = layer->config->layerNorm;
    float *loadedGamma = (float *)cfg->gamma->param->data;
    float *loadedBeta = (float *)cfg->beta->param->data;

    TEST_ASSERT_EQUAL_FLOAT_ARRAY(gammaData, loadedGamma, 3);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(betaData, loadedBeta, 3);

    freeLayerNormLayer(layer);
    freeQuantization(q);
}

void testLayerLoadWeightsLayerNormQuantizesForSymStorage(void) {
    size_t normShape[] = {3};
    layerNormInit_t init = {.normalizedShape = normShape, .numNormDims = 1, .eps = 1e-5f};

    quantization_t *symQ = quantizationInitSymInt32(HALF_AWAY);
    quantization_t *bwd = quantizationInitFloat();
    layerQuant_t lq = {.forwardMath = arithmeticFromQuantization(symQ),
                       .propLossMath = arithmeticFromQuantization(bwd),
                       .outputQ = symQ,
                       .propLossQ = bwd,
                       .weightStorage = symQ,
                       .biasStorage = symQ};
    layer_t *layer = layerNormLayerInit(&init, &lq);

    float gammaData[3] = {2.f, 3.f, 4.f};
    float betaData[3] = {-1.f, -2.f, -3.f};
    layerLoadWeights(layer, gammaData, betaData);

    layerNormConfig_t *cfg = layer->config->layerNorm;
    int32_t g[3];
    int32_t b[3];
    for (size_t i = 0; i < 3; i++) {
        g[i] = ((int32_t *)cfg->gamma->param->data)[i];
        b[i] = ((int32_t *)cfg->beta->param->data)[i];
    }
    float gScale =
        odtScaleToFloat(((symInt32QConfig_t *)cfg->gamma->param->quantization->qConfig)->scale);
    float bScale =
        odtScaleToFloat(((symInt32QConfig_t *)cfg->beta->param->quantization->qConfig)->scale);

    freeLayerNormLayer(layer);
    freeQuantization(bwd);
    freeQuantization(symQ);

    /* gamma absmax 4 -> int12 scale CEIL15(4/2047) (canonical grid, a hair
     * above 4/2047); mantissas round(v/scale), the same codes as round(v*2047/4):
     * 1023.5 -> 1024 (half-away-from-zero: the framework's roundHalfAway is C
     * round() — see #188), 1535.25 -> 1535, 2047 exact. INT_WITHIN(1)
     * on the non-absmax elements (float division may land a hair off the
     * exact midpoint); exact on the absmax element. */
    TEST_ASSERT_FLOAT_WITHIN(1e-9f, odtScaleCanonFloat(4.0f / 2047.0f, ODT_SCALE_CEIL), gScale);
    TEST_ASSERT_INT_WITHIN(1, 1024, g[0]);
    TEST_ASSERT_INT_WITHIN(1, 1535, g[1]);
    TEST_ASSERT_EQUAL_INT(2047, g[2]);
    /* beta absmax 3 -> int12 scale CEIL15(3/2047); round(-682.33) = -682,
     * round(-1364.67) = -1365, -2047 exact. */
    TEST_ASSERT_FLOAT_WITHIN(1e-9f, odtScaleCanonFloat(3.0f / 2047.0f, ODT_SCALE_CEIL), bScale);
    TEST_ASSERT_INT_WITHIN(1, -682, b[0]);
    TEST_ASSERT_INT_WITHIN(1, -1365, b[1]);
    TEST_ASSERT_EQUAL_INT(-2047, b[2]);
}

static layer_t *makeLinear3x2(bias_t bias, layerQuant_t *lq) {
    const rngKey_t initKey = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    return linearLayerInit(
        &(linearInit_t){
            .inFeatures = 3, .outFeatures = 2, .bias = bias, .weightInit.key = &initKey},
        lq);
}

/* The documented misuse cases at the public entry; LayerNorm stands for the
 * layers whose beta is always required. */
void testLayerLoadWeightsRejectsBuffersThatDoNotFitTheLayer(void) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    layer_t *biased = makeLinear3x2(BIAS_TRUE, &lq);
    layer_t *biasFree = makeLinear3x2(BIAS_FALSE, &lq);
    size_t normShape[] = {2};
    layer_t *norm = layerNormLayerInit(
        &(layerNormInit_t){.normalizedShape = normShape, .numNormDims = 1, .eps = 1e-5f}, &lq);
    float w[6] = {0};
    float b[2] = {0};

    ASSERT_EXITS_WITH_OUTPUT(1, "layerLoadWeights: layer is NULL", layerLoadWeights(NULL, w, b));
    ASSERT_EXITS_WITH_OUTPUT(1, "weightData is NULL", layerLoadWeights(biased, NULL, b));
    ASSERT_EXITS_WITH_OUTPUT(1, "layer has a bias/beta but biasData is NULL",
                             layerLoadWeights(biased, w, NULL));
    ASSERT_EXITS_WITH_OUTPUT(1, "layer has a bias/beta but biasData is NULL",
                             layerLoadWeights(norm, w, NULL));
    ASSERT_EXITS_WITH_OUTPUT(1, "layer has no bias but biasData is non-NULL",
                             layerLoadWeights(biasFree, w, b));

    freeLayerNormLayer(norm);
    freeLinearLayer(biasFree);
    freeLinearLayer(biased);
    freeQuantization(q);
}

/* The pair holds the conv's w, which the next forward overwrites from v and g: the load refuses
 * the layer before it reads a buffer (NULL buffers here would fail the buffer check otherwise). */
void testLoadWeightsRefusesAWeightNormConv(void) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    const rngKey_t key = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    layer_t *layer = conv1dLayerInit(&(conv1dInit_t){.inChannels = 2,
                                                     .outChannels = 3,
                                                     .kernelSize = 3,
                                                     .weightInit.key = &key,
                                                     .weightNorm = true},
                                     &lq);

    ASSERT_EXITS_WITH_OUTPUT(
        1, "layer is a weight-normed Conv1d: load v and g through forEachTrainableParameter",
        layerLoadWeights(layer, NULL, NULL));

    freeConv1dLayer(layer);
    freeQuantization(q);
}

/* The read refuses the same layer, naming its own direction: the pair would hand out w, not the
 * trained v and g. */
void testReadWeightsRefusesAWeightNormConv(void) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    const rngKey_t key = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    layer_t *layer = conv1dLayerInit(&(conv1dInit_t){.inChannels = 2,
                                                     .outChannels = 3,
                                                     .kernelSize = 3,
                                                     .weightInit.key = &key,
                                                     .weightNorm = true},
                                     &lq);

    ASSERT_EXITS_WITH_OUTPUT(
        1, "layer is a weight-normed Conv1d: read v and g through forEachTrainableParameter",
        layerReadWeights(layer, NULL, NULL));

    freeConv1dLayer(layer);
    freeQuantization(q);
}

/* The stage switch of a generated finetune program moves trained weights into a rebuilt model
 * through this pair: what layerLoadWeights wrote must come back bit for bit. */
void testReadWeightsReturnsWhatLoadWeightsWrote(void) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    layer_t *linear = makeLinear3x2(BIAS_TRUE, &lq);
    const rngKey_t key = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    layer_t *conv = conv1dLayerInit(
        &(conv1dInit_t){.inChannels = 2, .outChannels = 3, .kernelSize = 4, .weightInit.key = &key},
        &lq);
    /* -0.0f and a subnormal: a read through float arithmetic could lose either */
    float linearWeight[6] = {1.5f, -0.0f, 3.25f, 1e-40f, -5.0f, 6.125f};
    float linearBias[2] = {-1.0f, 0.1f};
    float convWeight[24];
    for (size_t i = 0; i < 24; i++) {
        convWeight[i] = (float)i / 7.0f - 1.0f;
    }
    float convBias[3] = {0.3f, -0.0f, 2.0f};
    layerLoadWeights(linear, linearWeight, linearBias);
    layerLoadWeights(conv, convWeight, convBias);

    float linearWeightOut[6], linearBiasOut[2], convWeightOut[24], convBiasOut[3];
    layerReadWeights(linear, linearWeightOut, linearBiasOut);
    layerReadWeights(conv, convWeightOut, convBiasOut);

    TEST_ASSERT_EQUAL_MEMORY(linearWeight, linearWeightOut, sizeof(linearWeight));
    TEST_ASSERT_EQUAL_MEMORY(linearBias, linearBiasOut, sizeof(linearBias));
    TEST_ASSERT_EQUAL_MEMORY(convWeight, convWeightOut, sizeof(convWeight));
    TEST_ASSERT_EQUAL_MEMORY(convBias, convBiasOut, sizeof(convBias));

    freeConv1dLayer(conv);
    freeLinearLayer(linear);
    freeQuantization(q);
}

/* A bias-free layer reads with biasOut NULL: generated code passes NULL for it. */
void testReadWeightsOfABiasFreeLayerTakesNoBiasBuffer(void) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    layer_t *linear = makeLinear3x2(BIAS_FALSE, &lq);
    float weight[6] = {0.5f, -1.0f, 2.0f, -0.0f, 3.5f, 1e-40f};
    layerLoadWeights(linear, weight, NULL);

    float weightOut[6];
    layerReadWeights(linear, weightOut, NULL);

    TEST_ASSERT_EQUAL_MEMORY(weight, weightOut, sizeof(weight));

    freeLinearLayer(linear);
    freeQuantization(q);
}

void testReadWeightsRefusesParameterFreeLayer(void) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    layer_t *relu = reluLayerInit(&lq);
    float w[1];

    ASSERT_EXITS_WITH_OUTPUT(1, "layerReadWeights: layer type 1 has no parameters to read",
                             layerReadWeights(relu, w, NULL));

    freeReluLayer(relu);
    freeQuantization(q);
}

/* The documented misuse at the public entry: the pair must fit the layer, and only FLOAT32
 * parameters are read (no conversion). */
void testReadWeightsRejectsBuffersThatDoNotFitTheLayer(void) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    layer_t *biased = makeLinear3x2(BIAS_TRUE, &lq);
    layer_t *biasFree = makeLinear3x2(BIAS_FALSE, &lq);
    float w[6];
    float b[2];

    ASSERT_EXITS_WITH_OUTPUT(1, "layerReadWeights: layer is NULL", layerReadWeights(NULL, w, b));
    ASSERT_EXITS_WITH_OUTPUT(1, "layerReadWeights: layer type 0: weightData is NULL",
                             layerReadWeights(biased, NULL, b));
    ASSERT_EXITS_WITH_OUTPUT(1, "layer has a bias/beta but biasData is NULL",
                             layerReadWeights(biased, w, NULL));
    ASSERT_EXITS_WITH_OUTPUT(1, "layer has no bias but biasData is non-NULL",
                             layerReadWeights(biasFree, w, b));

    freeLinearLayer(biasFree);
    freeLinearLayer(biased);
    freeQuantization(q);
}

void testReadWeightsRefusesANonFloat32Parameter(void) {
    size_t *dims = reserveMemory(2 * sizeof(size_t));
    dims[0] = 2;
    dims[1] = 3;
    size_t *order = reserveMemory(2 * sizeof(size_t));
    setOrderOfDimsForNewTensor(2, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, dims, 2, order);
    tensor_t *weightParam = initTensor(shape, quantizationInitSymInt32(HALF_AWAY), NULL);
    layer_t *layer =
        buildBorrowedLinearLayer(parameterInit(weightParam, NULL), NULL, weightParam->quantization);
    float w[6];

    ASSERT_EXITS_WITH_OUTPUT(
        1, "layerReadWeights: layer type 0 parameter is SYMINT32, only FLOAT32 can be read",
        layerReadWeights(layer, w, NULL));

    freeLinearLayer(layer);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(testLayerLoadWeightsLinearOverwritesWeightAndBiasTensors);
    RUN_TEST(testLayerLoadWeightsLinearNoBiasAcceptsNullBiasData);
    RUN_TEST(testLayerLoadWeightsLinearQuantizesForSymStorage);
    RUN_TEST(testLayerLoadWeightsConv1dOverwritesWeightAndBiasTensors);
    RUN_TEST(testLayerLoadWeightsConv1dNoBiasAcceptsNullBiasData);
    RUN_TEST(testLayerLoadWeightsConv1dTransposedOverwritesWeightAndBiasTensors);
    RUN_TEST(testLayerLoadWeightsLayerNormOverwritesGammaAndBeta);
    RUN_TEST(testLayerLoadWeightsLayerNormQuantizesForSymStorage);
    RUN_TEST(testLayerLoadWeightsRejectsBuffersThatDoNotFitTheLayer);
    RUN_TEST(testLoadWeightsRefusesAWeightNormConv);
    RUN_TEST(testReadWeightsRefusesAWeightNormConv);
    RUN_TEST(testReadWeightsReturnsWhatLoadWeightsWrote);
    RUN_TEST(testReadWeightsOfABiasFreeLayerTakesNoBiasBuffer);
    RUN_TEST(testReadWeightsRefusesParameterFreeLayer);
    RUN_TEST(testReadWeightsRejectsBuffersThatDoNotFitTheLayer);
    RUN_TEST(testReadWeightsRefusesANonFloat32Parameter);
    return UNITY_END();
}
