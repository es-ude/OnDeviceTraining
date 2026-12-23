#define SOURCE_FILE "UNIT_TEST_CONV1D_WEIGHT_NORM"

#include <math.h>
#include <stdio.h>
#include <string.h>

#include "Conv1d.h"
#include "Conv1dApi.h"
#include "DeathTest.h"
#include "Layer.h"
#include "LayerQuant.h"
#include "QuantizationApi.h"
#include "RNG.h"
#include "Tensor.h"
#include "TensorApi.h"
#include "expected_conv1d_weight_norm.h"
#include "unity.h"

void setUp(void) {}
void tearDown(void) {}

static const size_t X_DIMS[3] = {2, 2, 6};
static const size_t Y_DIMS[3] = {2, 3, 6};

static tensor_t *floatTensor(const size_t *dims, size_t rank, const float *data) {
    tensor_t *t = initTensor(buildOwnedShape(dims, rank), quantizationInitFloat(), NULL);
    if (data != NULL) {
        tensorFillFromFloatBuffer(t, data, calcNumberOfElementsByTensor(t));
    }
    return t;
}

static void fill(tensor_t *t, const float *data, size_t n) {
    TEST_ASSERT_EQUAL_size_t(n, calcNumberOfElementsByTensor(t));
    memcpy(t->data, data, n * sizeof(float));
}

static void assertFloatsWithin(float delta, const float *expected, const tensor_t *actual, size_t n,
                               const char *what) {
    TEST_ASSERT_EQUAL_size_t(n, calcNumberOfElementsByTensor((tensor_t *)actual));
    const float *a = (const float *)actual->data;
    char msg[64];
    for (size_t i = 0; i < n; i++) {
        snprintf(msg, sizeof msg, "%s[%zu]", what, i);
        TEST_ASSERT_FLOAT_WITHIN_MESSAGE(delta, expected[i], a[i], msg);
    }
}

/* The fixture's conv (2 -> 3, k3, dilation 2, causal, bias) with v, g and the bias copied from
 * the PyTorch fixture. */
static layer_t *buildFixtureConv(void) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    const rngKey_t key = rngKeyFromSeed(3u);
    layer_t *layer = conv1dLayerInitOwning(&(conv1dInit_t){.inChannels = 2,
                                                           .outChannels = 3,
                                                           .kernelSize = 3,
                                                           .padding = CAUSAL,
                                                           .dilation = 2,
                                                           .weightInit.key = &key,
                                                           .weightNorm = true},
                                           &lq);
    freeQuantization(q);
    conv1dConfig_t *cfg = layer->config->conv1d;
    fill(cfg->weightNorm->v->param, WN_V, WN_V_len);
    fill(cfg->weightNorm->g->param, WN_G, WN_G_len);
    fill(cfg->bias->param, WN_BIAS, WN_BIAS_len);
    return layer;
}

void testWeightNormForwardMatchesPyTorch(void) {
    layer_t *layer = buildFixtureConv();
    tensor_t *x = floatTensor(X_DIMS, 3, WN_X);
    tensor_t *y = floatTensor(Y_DIMS, 3, NULL);

    conv1dForward(layer, x, y, NULL);

    assertFloatsWithin(1e-6f, WN_W, layer->config->conv1d->weights->param, WN_W_len, "w");
    assertFloatsWithin(1e-4f, WN_Y, y, WN_Y_len, "y");
    freeTensor(y);
    freeTensor(x);
    freeConv1dLayer(layer);
}

void testWeightNormBackwardMatchesPyTorch(void) {
    layer_t *layer = buildFixtureConv();
    conv1dConfig_t *cfg = layer->config->conv1d;
    tensor_t *x = floatTensor(X_DIMS, 3, WN_X);
    tensor_t *y = floatTensor(Y_DIMS, 3, NULL);
    tensor_t *dy = floatTensor(Y_DIMS, 3, WN_R);
    tensor_t *dx = floatTensor(X_DIMS, 3, NULL);

    conv1dForward(layer, x, y, NULL); /* dx reads w */
    conv1dBackward(layer, x, dy, dx, NULL);

    assertFloatsWithin(1e-4f, WN_DV, cfg->weightNorm->v->grad, WN_DV_len, "dv");
    assertFloatsWithin(1e-4f, WN_DG, cfg->weightNorm->g->grad, WN_DG_len, "dg");
    assertFloatsWithin(1e-4f, WN_DB, cfg->bias->grad, WN_DB_len, "db");
    assertFloatsWithin(1e-4f, WN_DX, dx, WN_DX_len, "dx");
    freeTensor(dx);
    freeTensor(dy);
    freeTensor(y);
    freeTensor(x);
    freeConv1dLayer(layer);
}

/* dW is written fresh by each backward and only dv and dg accumulate: two calls give twice the
 * grads. Accumulating dW as well would give 3 * DV on the second call. */
void testWeightNormGradsAccumulateOverTwoBackwardCalls(void) {
    layer_t *layer = buildFixtureConv();
    conv1dConfig_t *cfg = layer->config->conv1d;
    tensor_t *x = floatTensor(X_DIMS, 3, WN_X);
    tensor_t *y = floatTensor(Y_DIMS, 3, NULL);
    tensor_t *dy = floatTensor(Y_DIMS, 3, WN_R);
    memset(cfg->weightNorm->v->grad->data, 0, WN_V_len * sizeof(float));
    memset(cfg->weightNorm->g->grad->data, 0, WN_G_len * sizeof(float));

    conv1dForward(layer, x, y, NULL);
    conv1dBackward(layer, x, dy, NULL, NULL);
    conv1dBackward(layer, x, dy, NULL, NULL);

    float twoDv[WN_DV_len];
    float twoDg[WN_DG_len];
    for (size_t i = 0; i < WN_DV_len; i++) {
        twoDv[i] = 2.0f * WN_DV[i];
    }
    for (size_t i = 0; i < WN_DG_len; i++) {
        twoDg[i] = 2.0f * WN_DG[i];
    }
    assertFloatsWithin(2e-4f, twoDv, cfg->weightNorm->v->grad, WN_DV_len, "dv");
    assertFloatsWithin(2e-4f, twoDg, cfg->weightNorm->g->grad, WN_DG_len, "dg");
    freeTensor(dy);
    freeTensor(y);
    freeTensor(x);
    freeConv1dLayer(layer);
}

static layer_t *buildConv9To32(const rngKey_t *key, bool weightNorm) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    layer_t *layer = conv1dLayerInitOwning(&(conv1dInit_t){.inChannels = 9,
                                                           .outChannels = 32,
                                                           .kernelSize = 3,
                                                           .weightInit.key = key,
                                                           .weightNorm = weightNorm},
                                           &lq);
    freeQuantization(q);
    return layer;
}

/* v takes the plain conv's draw and g = ||v||, so w starts equal to v (PyTorch's weight_norm on
 * a freshly built conv). */
void testWeightNormFactoryStartsAtWEqualsV(void) {
    const rngKey_t key = rngFold(rngKeyFromSeed(11u), RNG_TAG_INIT, 0u);
    layer_t *plain = buildConv9To32(&key, false);
    layer_t *normed = buildConv9To32(&key, true);
    const conv1dConfig_t *cfg = normed->config->conv1d;
    const size_t rowLen = 9 * 3;
    const size_t n = 32 * rowLen;

    TEST_ASSERT_EQUAL_MEMORY(plain->config->conv1d->weights->param->data,
                             cfg->weightNorm->v->param->data, n * sizeof(float));
    const float *v = (const float *)cfg->weightNorm->v->param->data;
    const float *g = (const float *)cfg->weightNorm->g->param->data;
    TEST_ASSERT_EQUAL_size_t(32, calcNumberOfElementsByTensor(cfg->weightNorm->g->param));
    for (size_t o = 0; o < 32; o++) {
        double sum = 0.0;
        for (size_t j = 0; j < rowLen; j++) {
            sum += (double)v[o * rowLen + j] * (double)v[o * rowLen + j];
        }
        const double norm = sqrt(sum);
        TEST_ASSERT_FLOAT_WITHIN(1e-6 * norm, (float)norm, g[o]);
    }
    assertFloatsWithin(1e-6f, v, cfg->weights->param, n, "w");
    freeConv1dLayer(normed);
    freeConv1dLayer(plain);
}

void testWeightNormIsRefusedOnAFrozenConv(void) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    const rngKey_t key = rngKeyFromSeed(3u);
    ASSERT_EXITS_WITH_OUTPUT(1, "Conv1d: weightNorm needs a trainable layer",
                             conv1dLayerInit(&(conv1dInit_t){.inChannels = 2,
                                                             .outChannels = 3,
                                                             .kernelSize = 3,
                                                             .weightInit.key = &key,
                                                             .trainable = TRAINABLE_FALSE,
                                                             .weightNorm = true},
                                             &lq));
    freeQuantization(q);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(testWeightNormForwardMatchesPyTorch);
    RUN_TEST(testWeightNormBackwardMatchesPyTorch);
    RUN_TEST(testWeightNormGradsAccumulateOverTwoBackwardCalls);
    RUN_TEST(testWeightNormFactoryStartsAtWEqualsV);
    RUN_TEST(testWeightNormIsRefusedOnAFrozenConv);
    return UNITY_END();
}
