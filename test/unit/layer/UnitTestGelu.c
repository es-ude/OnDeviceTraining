#define SOURCE_FILE "UNIT_TEST_GELU"

#include <stddef.h>

#include "ArithmeticType.h"
#include "Gelu.h"
#include "GeluApi.h"
#include "Layer.h"
#include "LayerQuant.h"
#include "QuantizationApi.h"
#include "Tensor.h"
#include "TensorApi.h"
#include "expected_gelu.h"
#include "unity.h"

/* libm's erff and exp differ from torch's by an ulp or two, and in the negative tail 1 + erf
 * cancels, so the check is absolute. It sits far below the 4.7e-4 erf/tanh gap at the probe. */
#define GELU_TOL 1e-6f

void setUp(void) {}
void tearDown(void) {}

static tensor_t *makeFloatTensor(const size_t *dims, size_t rank, const float *vals) {
    tensor_t *t = initTensor(buildOwnedShape(dims, rank), quantizationInitFloat(), NULL);
    if (vals != NULL) {
        tensorFillFromFloatBuffer(t, vals, calcNumberOfElementsByTensor(t));
    }
    return t;
}

static layer_t *makeFloatGelu(quantization_t *q) {
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    return geluLayerInit(&lq);
}

/* [4, 17]: the 68 points of the gold, a rank-2 wire walked as one flat run. */
void testGeluForwardFloat32MatchesTorchExact(void) {
    TEST_ASSERT_EQUAL_size_t(68, geluX_len);
    quantization_t *q = quantizationInitFloat();
    layer_t *layer = makeFloatGelu(q);
    tensor_t *x = makeFloatTensor((size_t[]){4, 17}, 2, geluX);
    tensor_t *y = makeFloatTensor((size_t[]){4, 17}, 2, NULL);

    geluForward(layer, x, y, NULL);

    const float *out = (const float *)y->data;
    for (size_t i = 0; i < geluX_len; i++) {
        TEST_ASSERT_FLOAT_WITHIN(GELU_TOL, geluExpectedY[i], out[i]);
    }
    freeTensor(y);
    freeTensor(x);
    freeGeluLayer(layer);
    freeQuantization(q);
}

/* dx = dy (Phi(x) + x phi(x)), read off the forward input; dy is non-uniform, so a dropped
 * x phi(x) term or a dy that is not multiplied in shows. */
void testGeluBackwardFloat32MatchesTorch(void) {
    quantization_t *q = quantizationInitFloat();
    layer_t *layer = makeFloatGelu(q);
    tensor_t *x = makeFloatTensor((size_t[]){4, 17}, 2, geluX);
    tensor_t *dy = makeFloatTensor((size_t[]){4, 17}, 2, geluDy);
    tensor_t *dx = makeFloatTensor((size_t[]){4, 17}, 2, NULL);

    geluBackward(layer, x, dy, dx, NULL);

    const float *out = (const float *)dx->data;
    for (size_t i = 0; i < geluX_len; i++) {
        TEST_ASSERT_FLOAT_WITHIN(GELU_TOL, geluExpectedDx[i], out[i]);
    }
    freeTensor(dx);
    freeTensor(dy);
    freeTensor(x);
    freeGeluLayer(layer);
    freeQuantization(q);
}

/* KWT and PyTorch's nn.GELU() default use the erf form; the tanh approximation differs by
 * 4.7e-4 at the probe, far outside the tolerance. */
void testGeluIsNotTheTanhApproximation(void) {
    quantization_t *q = quantizationInitFloat();
    layer_t *layer = makeFloatGelu(q);
    tensor_t *x = makeFloatTensor((size_t[]){1}, 1, &geluTanhProbeX);
    tensor_t *y = makeFloatTensor((size_t[]){1}, 1, NULL);

    geluForward(layer, x, y, NULL);

    TEST_ASSERT_FLOAT_WITHIN(GELU_TOL, geluTanhProbeErfY, ((const float *)y->data)[0]);
    freeTensor(y);
    freeTensor(x);
    freeGeluLayer(layer);
    freeQuantization(q);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(testGeluForwardFloat32MatchesTorchExact);
    RUN_TEST(testGeluBackwardFloat32MatchesTorch);
    RUN_TEST(testGeluIsNotTheTanhApproximation);
    return UNITY_END();
}
