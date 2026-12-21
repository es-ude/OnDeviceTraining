#define SOURCE_FILE "UNIT_TEST_MULTI_HEAD_ATTENTION_API"

#include <stdbool.h>
#include <stddef.h>

#include "Layer.h"
#include "LayerQuant.h"
#include "Model.h"
#include "MultiHeadAttention.h"
#include "MultiHeadAttentionApi.h"
#include "Optimizer.h"
#include "ParameterWalk.h"
#include "QuantizationApi.h"
#include "RNG.h"
#include "StorageApi.h"
#include "TensorApi.h"
#include "unity.h"

void setUp(void) {}
void tearDown(void) {}

static layer_t *buildMhaMode(size_t maxRows, bool qkvBias, bias_t outBias, bool recomputeProbs) {
    static rngKey_t key;
    key = rngFold(rngKeyFromSeed(4u), RNG_TAG_INIT, 0u);
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    layer_t *layer = mhaLayerInitOwning(&(mhaInit_t){.embedDim = 8,
                                                     .numHeads = 2,
                                                     .seqLen = 5,
                                                     .maxRows = maxRows,
                                                     .qkvBias = qkvBias,
                                                     .outBias = outBias,
                                                     .recomputeProbs = recomputeProbs,
                                                     .weightInit.key = &key},
                                        &lq);
    freeQuantization(q);
    return layer;
}

static layer_t *buildMha(size_t maxRows, bool qkvBias, bias_t outBias) {
    return buildMhaMode(maxRows, qkvBias, outBias, false);
}

#ifdef ODT_MEM_PROFILE
/* The factory heap a layer adds per row of maxRows. */
static size_t factoryBytesPerRow(bool recomputeProbs) {
    size_t before = memProfileMark();
    layer_t *one = buildMhaMode(1, true, BIAS_DEFAULT, recomputeProbs);
    size_t withOne = memProfileMark() - before;
    freeMhaLayer(one);
    before = memProfileMark();
    layer_t *two = buildMhaMode(2, true, BIAS_DEFAULT, recomputeProbs);
    size_t withTwo = memProfileMark() - before;
    freeMhaLayer(two);
    return withTwo - withOne;
}
#endif

/* The factory heap holds only the saved state the forward leaves for the backward; the backward's
 * own buffers come from the call's scratch region, so L layers do not hold L sets. One more row
 * of maxRows adds, for T = 5, D = 8, h = 2, in FLOAT32 bytes:
 *   qkv      T * 3D * 4 = 480
 *   probs  h * T * T * 4 = 200 (store mode only)
 *   context  T * D * 4  = 160
 * = 840 in store mode, 640 in recompute mode, which keeps no probabilities at all. */
void testMhaFactoryHoldsOnlyTheSavedState(void) {
    layer_t *recompute = buildMhaMode(1, true, BIAS_DEFAULT, true);
    TEST_ASSERT_NULL(recompute->config->mha->probs);
    freeMhaLayer(recompute);
#ifdef ODT_MEM_PROFILE
    TEST_ASSERT_EQUAL_size_t(840u, factoryBytesPerRow(false));
    TEST_ASSERT_EQUAL_size_t(640u, factoryBytesPerRow(true));
#else
    TEST_IGNORE_MESSAGE("needs ODT_MEM_PROFILE");
#endif
}

typedef struct visitLog {
    size_t count;
    paramRef_t refs[8];
} visitLog_t;

static void recordVisit(const paramRef_t *ref, void *ctx) {
    visitLog_t *log = ctx;
    TEST_ASSERT_LESS_THAN_size_t(8, log->count);
    log->refs[log->count++] = *ref;
}

/* The optimizer state order (and so a checkpoint's) is the walk order: Q/K/V weight and bias,
 * then the output projection's, each bias only when the layer has it. */
void testMhaParameterWalkOrderIsQkvWeightBiasOutWeightBias(void) {
    layer_t *full = buildMha(1, true, BIAS_TRUE);
    layer_t *kwt = buildMha(1, false, BIAS_TRUE);
    layer_t *layers[] = {full, kwt};
    visitLog_t log = {0};

    forEachTrainableParameter(&MODEL_CHAIN(layers, 2), recordVisit, &log);

    const mhaConfig_t *f = full->config->mha;
    const mhaConfig_t *k = kwt->config->mha;
    const struct {
        size_t layerIndex;
        paramRole_t role;
        parameter_t *parameter;
    } expected[] = {
        {0, PARAM_ROLE_WEIGHT, f->wQkv}, {0, PARAM_ROLE_BIAS, f->bQkv},
        {0, PARAM_ROLE_WEIGHT, f->wOut}, {0, PARAM_ROLE_BIAS, f->bOut},
        {1, PARAM_ROLE_WEIGHT, k->wQkv}, {1, PARAM_ROLE_WEIGHT, k->wOut},
        {1, PARAM_ROLE_BIAS, k->bOut},
    };
    TEST_ASSERT_EQUAL_size_t(7, log.count);
    TEST_ASSERT_EQUAL_size_t(7, calcTotalNumberOfStates(&MODEL_CHAIN(layers, 2)));
    for (size_t i = 0; i < 7; i++) {
        TEST_ASSERT_EQUAL_size_t(expected[i].layerIndex, log.refs[i].layerIndex);
        TEST_ASSERT_EQUAL_INT(expected[i].role, log.refs[i].role);
        TEST_ASSERT_EQUAL_PTR(expected[i].parameter, log.refs[i].parameter);
    }
    freeMhaLayer(kwt);
    freeMhaLayer(full);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(testMhaFactoryHoldsOnlyTheSavedState);
    RUN_TEST(testMhaParameterWalkOrderIsQkvWeightBiasOutWeightBias);
    return UNITY_END();
}
