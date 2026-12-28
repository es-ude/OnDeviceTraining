#define SOURCE_FILE "UNIT_TEST_BIASLESS_CONV_OPTIM"

#include <stdbool.h>

#include "Conv1d.h"
#include "Conv1dApi.h"
#include "Conv1dTransposed.h"
#include "Conv1dTransposedApi.h"
#include "Layer.h"
#include "LayerCommon.h"
#include "LayerQuant.h"
#include "Linear.h"
#include "LinearApi.h"
#include "Optimizer.h"
#include "OptimizerApi.h"
#include "QuantizationApi.h"
#include "RNG.h"
#include "SgdApi.h"
#include "StorageApi.h"
#include "TensorApi.h"
#include "unity.h"

void setUp(void) {}
void tearDown(void) {}

/* A bias-less Conv1d (BIAS_FALSE, header-sanctioned, cfg->bias == NULL) has
 * one trainable parameter: both the COUNT (calcTotalNumberOfStates) and the
 * COLLECTION (sgdMCreateOptim) sites must skip the missing bias
 * instead of dereferencing conv1dCfg->bias. */
void testOptimizer_OneStateForBiaslessConv1d(void) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);

    const rngKey_t initKey = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    layer_t *conv = conv1dLayerInit(
        &(conv1dInit_t){
            .inChannels = 2,
            .outChannels = 4,
            .kernelSize = 3,
            .bias = BIAS_FALSE,
            .weightInit.key = &initKey,
        },
        &lq);
    layer_t *model[1] = {conv};

    size_t numStates = calcTotalNumberOfStates(&MODEL_CHAIN(model, 1));

    quantization_t *momentumQuant = quantizationInitFloat();
    optimizer_t *optim =
        sgdMCreateOptim(0.1f, 0.0f, 0.0f, &MODEL_CHAIN(model, 1), momentumQuant,
                        (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});
    bool optimNotNull = (optim != NULL);

    freeOptim(optim);
    freeConv1dLayer(conv);
    freeQuantization(momentumQuant);
    freeQuantization(q);

    TEST_ASSERT_EQUAL_UINT(1, numStates);
    TEST_ASSERT_TRUE(optimNotNull);
}

/* Companion coverage for the WEIGHT+BIAS path (bias != NULL): a bias-present
 * Conv1d must count 2 states, and sgdMCreateOptim must build BOTH the weight and
 * bias momentum states (the collection site the bias-less test cannot exercise). */
void testOptimizer_TwoStatesForBiasedConv1d(void) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q); /* sets biasStorage so the bias tensor allocates */

    const rngKey_t initKey = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    layer_t *conv = conv1dLayerInit(
        &(conv1dInit_t){
            .inChannels = 2,
            .outChannels = 4,
            .kernelSize = 3,
            .bias = BIAS_TRUE,
            .weightInit.key = &initKey,
        },
        &lq);
    layer_t *model[1] = {conv};

    size_t numStates = calcTotalNumberOfStates(&MODEL_CHAIN(model, 1));

    quantization_t *momentumQuant = quantizationInitFloat();
    optimizer_t *optim =
        sgdMCreateOptim(0.1f, 0.0f, 0.0f, &MODEL_CHAIN(model, 1), momentumQuant,
                        (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});
    bool optimNotNull = (optim != NULL);

    freeOptim(optim);
    freeConv1dLayer(conv);
    freeQuantization(momentumQuant);
    freeQuantization(q);

    TEST_ASSERT_EQUAL_UINT(2, numStates);
    TEST_ASSERT_TRUE(optimNotNull);
}

/* Same bias-less state-count/collection guard as the Conv1d test, but for a
 * CONV1D_TRANSPOSED layer (BIAS_FALSE): calcTotalNumberOfStates must count 1,
 * and sgdMCreateOptim must collect only the weight momentum state (no NULL bias
 * deref). */
void testOptimizer_OneStateForBiaslessConv1dTransposed(void) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);

    const rngKey_t initKey = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    layer_t *convT = conv1dTransposedLayerInit(
        &(conv1dTransposedInit_t){
            .inChannels = 2,
            .outChannels = 4,
            .kernelSize = 3,
            .bias = BIAS_FALSE,
            .weightInit.key = &initKey,
        },
        &lq);
    layer_t *model[1] = {convT};

    size_t numStates = calcTotalNumberOfStates(&MODEL_CHAIN(model, 1));

    quantization_t *momentumQuant = quantizationInitFloat();
    optimizer_t *optim =
        sgdMCreateOptim(0.1f, 0.0f, 0.0f, &MODEL_CHAIN(model, 1), momentumQuant,
                        (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});
    bool optimNotNull = (optim != NULL);

    freeOptim(optim);
    freeConv1dTransposedLayer(convT);
    freeQuantization(momentumQuant);
    freeQuantization(q);

    TEST_ASSERT_EQUAL_UINT(1, numStates);
    TEST_ASSERT_TRUE(optimNotNull);
}

/* Same bias-less state-count/collection guard as the Conv1d test, but for a
 * LINEAR layer (BIAS_FALSE, header-sanctioned, cfg->bias == NULL):
 * calcTotalNumberOfStates must count 1, and sgdMCreateOptim must skip the bias
 * momentum state instead of NULL-dereferencing linearConfig->bias->param. */
void testBiaslessLinearCountsOneStateAndOptimizerSurvives(void) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);

    const rngKey_t initKey = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    layer_t *linear = linearLayerInit(
        &(linearInit_t){
            .inFeatures = 3,
            .outFeatures = 2,
            .bias = BIAS_FALSE,
            .weightInit.key = &initKey,
        },
        &lq);
    layer_t *model[1] = {linear};

    size_t numStates = calcTotalNumberOfStates(&MODEL_CHAIN(model, 1));

    quantization_t *momentumQuant = quantizationInitFloat();
    optimizer_t *optim =
        sgdMCreateOptim(0.1f, 0.0f, 0.0f, &MODEL_CHAIN(model, 1), momentumQuant,
                        (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});
    bool optimNotNull = (optim != NULL);

    freeOptim(optim);
    freeLinearLayer(linear);
    freeQuantization(momentumQuant);
    freeQuantization(q);

    TEST_ASSERT_EQUAL_UINT(1, numStates);
    TEST_ASSERT_TRUE(optimNotNull);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(testOptimizer_OneStateForBiaslessConv1d);
    RUN_TEST(testOptimizer_TwoStatesForBiasedConv1d);
    RUN_TEST(testOptimizer_OneStateForBiaslessConv1dTransposed);
    RUN_TEST(testBiaslessLinearCountsOneStateAndOptimizerSurvives);
    return UNITY_END();
}
