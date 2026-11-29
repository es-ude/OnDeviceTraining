#define SOURCE_FILE "UNIT_TEST_CLS_POS_EMBED_API"

#include <math.h>
#include <stdbool.h>

#include "ClsPosEmbed.h"
#include "ClsPosEmbedApi.h"
#include "Layer.h"
#include "LayerQuant.h"
#include "QuantizationApi.h"
#include "RNG.h"
#include "Tensor.h"
#include "TensorApi.h"
#include "unity.h"

void setUp(void) {}
void tearDown(void) {}

/* KWT's init: N(0, 0.02) cut at 2 std, so every value sits in [-0.04, 0.04]. The two tensors
 * draw from separate streams: with one stream the class token would equal pos[0]. */
void testClsPosEmbedDefaultInitIsTruncNormal(void) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    const rngKey_t key = rngFold(rngKeyFromSeed(5u), RNG_TAG_INIT, 0u);
    layer_t *layer = clsPosEmbedLayerInit(
        &(clsPosEmbedInit_t){.embedDim = 8, .numTokens = 6, .weightInit.key = &key}, &lq);
    const clsPosEmbedConfig_t *cfg = layer->config->clsPosEmbed;
    const float *cls = (const float *)cfg->classToken->param->data;
    const float *pos = (const float *)cfg->posEmbed->param->data;

    bool anyNonZero = false;
    bool clsDiffersFromPos0 = false;
    for (size_t i = 0; i < 8; i++) {
        TEST_ASSERT_TRUE(fabsf(cls[i]) <= 0.04f);
        anyNonZero = anyNonZero || cls[i] != 0.0f;
        clsDiffersFromPos0 = clsDiffersFromPos0 || cls[i] != pos[i];
    }
    for (size_t i = 0; i < 7 * 8; i++) {
        TEST_ASSERT_TRUE(fabsf(pos[i]) <= 0.04f);
        anyNonZero = anyNonZero || pos[i] != 0.0f;
    }
    TEST_ASSERT_TRUE(anyNonZero);
    TEST_ASSERT_TRUE(clsDiffersFromPos0);
    TEST_ASSERT_EQUAL_size_t(7, cfg->posEmbed->param->shape->dimensions[0]);
    TEST_ASSERT_EQUAL_size_t(8, cfg->posEmbed->param->shape->dimensions[1]);

    freeClsPosEmbedLayer(layer);
    freeQuantization(q);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(testClsPosEmbedDefaultInitIsTruncNormal);
    return UNITY_END();
}
