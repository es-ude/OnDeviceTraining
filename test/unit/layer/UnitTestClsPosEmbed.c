#define SOURCE_FILE "UNIT_TEST_CLS_POS_EMBED"

#include <stddef.h>

#include "ClsPosEmbed.h"
#include "ClsPosEmbedApi.h"
#include "DeathTest.h"
#include "Layer.h"
#include "LayerQuant.h"
#include "QuantizationApi.h"
#include "RNG.h"
#include "Tensor.h"
#include "TensorApi.h"
#include "expected_cls_pos_embed.h"
#include "unity.h"

void setUp(void) {}
void tearDown(void) {}

static tensor_t *makeFloatTensor(const size_t *dims, size_t rank, const float *vals) {
    tensor_t *t = initTensor(buildOwnedShape(dims, rank), quantizationInitFloat(), NULL);
    if (vals != NULL) {
        tensorFillFromFloatBuffer(t, vals, calcNumberOfElementsByTensor(t));
    }
    return t;
}

static void fillParameterTensor(tensor_t *t, float value) {
    size_t n = calcNumberOfElementsByTensor(t);
    for (size_t i = 0; i < n; i++) {
        ((float *)t->data)[i] = value;
    }
}

static layer_t *makeClsPosEmbedWithTrainable(quantization_t *q, size_t embedDim, size_t numTokens,
                                             trainable_t trainable) {
    static rngKey_t key;
    key = rngFold(rngKeyFromSeed(3u), RNG_TAG_INIT, 0u);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    return clsPosEmbedLayerInit(&(clsPosEmbedInit_t){.embedDim = embedDim,
                                                     .numTokens = numTokens,
                                                     .weightInit.key = &key,
                                                     .trainable = trainable},
                                &lq);
}

static layer_t *makeFloatClsPosEmbed(quantization_t *q, size_t embedDim, size_t numTokens) {
    return makeClsPosEmbedWithTrainable(q, embedDim, numTokens, TRAINABLE_DEFAULT);
}

/* in[n, d, t] = 12 n + 4 d + t, cls = {10, 20, 30}, pos[t][d] = 0.5 (3 t + d): row 0 is
 * cls + pos[0], row t + 1 is the input's column t (the transpose) plus pos[t + 1]. */
void testClsPosEmbedForwardTransposesAndPrepends(void) {
    quantization_t *q = quantizationInitFloat();
    layer_t *layer = makeFloatClsPosEmbed(q, 3, 4);
    const clsPosEmbedConfig_t *cfg = layer->config->clsPosEmbed;
    tensorFillFromFloatBuffer(cfg->classToken->param, (const float[]){10.0f, 20.0f, 30.0f}, 3);
    float pos[15];
    for (size_t k = 0; k < 15; k++) {
        pos[k] = 0.5f * (float)k;
    }
    tensorFillFromFloatBuffer(cfg->posEmbed->param, pos, 15);
    float in[24];
    for (size_t k = 0; k < 24; k++) {
        in[k] = (float)k;
    }
    tensor_t *x = makeFloatTensor((size_t[]){2, 3, 4}, 3, in);
    tensor_t *y = makeFloatTensor((size_t[]){2, 5, 3}, 3, NULL);

    clsPosEmbedForward(layer, x, y, NULL);

    const float expected[30] = {10.0f, 20.5f, 31.0f, 1.5f,  6.0f,  10.5f, 4.0f,  8.5f,
                                13.0f, 6.5f,  11.0f, 15.5f, 9.0f,  13.5f, 18.0f, 10.0f,
                                20.5f, 31.0f, 13.5f, 18.0f, 22.5f, 16.0f, 20.5f, 25.0f,
                                18.5f, 23.0f, 27.5f, 21.0f, 25.5f, 30.0f};
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(expected, (const float *)y->data, 30);
    freeTensor(y);
    freeTensor(x);
    freeClsPosEmbedLayer(layer);
    freeQuantization(q);
}

/* The backward reads only dy (forwardInput NULL: the remat plan may have freed it) and adds
 * into the grads, so the 0.25 already in them stays. */
void testClsPosEmbedBackwardMatchesTorch(void) {
    quantization_t *q = quantizationInitFloat();
    layer_t *layer = makeFloatClsPosEmbed(q, CPE_D, CPE_T);
    const clsPosEmbedConfig_t *cfg = layer->config->clsPosEmbed;
    fillParameterTensor(cfg->classToken->grad, 0.25f);
    fillParameterTensor(cfg->posEmbed->grad, 0.25f);
    tensor_t *dy = makeFloatTensor((size_t[]){CPE_N, CPE_T + 1, CPE_D}, 3, cpeDy);
    tensor_t *dx = makeFloatTensor((size_t[]){CPE_N, CPE_D, CPE_T}, 3, NULL);

    clsPosEmbedBackward(layer, NULL, dy, dx, NULL);

    for (size_t i = 0; i < cpeExpectedDcls_len; i++) {
        TEST_ASSERT_EQUAL_FLOAT(0.25f + cpeExpectedDcls[i],
                                ((const float *)cfg->classToken->grad->data)[i]);
    }
    for (size_t i = 0; i < cpeExpectedDpos_len; i++) {
        TEST_ASSERT_EQUAL_FLOAT(0.25f + cpeExpectedDpos[i],
                                ((const float *)cfg->posEmbed->grad->data)[i]);
    }
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(cpeExpectedDx, (const float *)dx->data, cpeExpectedDx_len);
    freeTensor(dx);
    freeTensor(dy);
    freeClsPosEmbedLayer(layer);
    freeQuantization(q);
}

/* As the deepest trainable layer it gets grads-only calls (propLoss NULL): no dx, both grads. */
void testClsPosEmbedGradsOnlyBackwardStillWritesBothGrads(void) {
    quantization_t *q = quantizationInitFloat();
    layer_t *layer = makeFloatClsPosEmbed(q, CPE_D, CPE_T);
    const clsPosEmbedConfig_t *cfg = layer->config->clsPosEmbed;
    tensor_t *dy = makeFloatTensor((size_t[]){CPE_N, CPE_T + 1, CPE_D}, 3, cpeDy);

    clsPosEmbedBackward(layer, NULL, dy, NULL, NULL);

    TEST_ASSERT_EQUAL_FLOAT_ARRAY(cpeExpectedDcls, (const float *)cfg->classToken->grad->data,
                                  cpeExpectedDcls_len);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(cpeExpectedDpos, (const float *)cfg->posEmbed->grad->data,
                                  cpeExpectedDpos_len);
    freeTensor(dy);
    freeClsPosEmbedLayer(layer);
    freeQuantization(q);
}

/* A frozen layer has no grad buffers (the walk and the optimizer skip it); its backward must
 * still pass dx down without touching them. */
void testClsPosEmbedFrozenHasNoGradsAndBackwardWritesDxOnly(void) {
    quantization_t *q = quantizationInitFloat();
    layer_t *layer = makeClsPosEmbedWithTrainable(q, CPE_D, CPE_T, TRAINABLE_FALSE);
    const clsPosEmbedConfig_t *cfg = layer->config->clsPosEmbed;
    tensor_t *dy = makeFloatTensor((size_t[]){CPE_N, CPE_T + 1, CPE_D}, 3, cpeDy);
    tensor_t *dx = makeFloatTensor((size_t[]){CPE_N, CPE_D, CPE_T}, 3, NULL);

    clsPosEmbedBackward(layer, NULL, dy, dx, NULL);

    TEST_ASSERT_TRUE(layerIsFrozen(layer));
    TEST_ASSERT_NULL(cfg->classToken->grad);
    TEST_ASSERT_NULL(cfg->posEmbed->grad);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(cpeExpectedDx, (const float *)dx->data, cpeExpectedDx_len);
    freeTensor(dx);
    freeTensor(dy);
    freeClsPosEmbedLayer(layer);
    freeQuantization(q);
}

void testClsPosEmbedRejectsWrongPosRows(void) {
    quantization_t *q = quantizationInitFloat();
    layer_t *layer = makeFloatClsPosEmbed(q, 3, 3);
    tensor_t *x = makeFloatTensor((size_t[]){1, 3, 4}, 3, NULL);
    tensor_t *y = makeFloatTensor((size_t[]){1, 5, 3}, 3, NULL);

    ASSERT_EXITS_WITH_OUTPUT(1, "posEmbed has 4 rows, expected numTokens + 1 = 5",
                             clsPosEmbedForward(layer, x, y, NULL));
    freeTensor(y);
    freeTensor(x);
    freeClsPosEmbedLayer(layer);
    freeQuantization(q);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(testClsPosEmbedForwardTransposesAndPrepends);
    RUN_TEST(testClsPosEmbedBackwardMatchesTorch);
    RUN_TEST(testClsPosEmbedGradsOnlyBackwardStillWritesBothGrads);
    RUN_TEST(testClsPosEmbedFrozenHasNoGradsAndBackwardWritesDxOnly);
    RUN_TEST(testClsPosEmbedRejectsWrongPosRows);
    return UNITY_END();
}
