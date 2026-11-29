#define SOURCE_FILE "UNIT_TEST_SELECT_TOKEN"

#include <stddef.h>

#include "DeathTest.h"
#include "Layer.h"
#include "LayerQuant.h"
#include "QuantizationApi.h"
#include "SelectToken.h"
#include "SelectTokenApi.h"
#include "Tensor.h"
#include "TensorApi.h"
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

static layer_t *makeFloatSelectToken(size_t tokenIndex, quantization_t *q) {
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    return selectTokenLayerInit(tokenIndex, &lq);
}

/* x [2, 3, 2]: every value distinct, so a wrong row or a wrong batch stride shows. */
static const float X[] = {1.0f, 2.0f, 3.0f, 4.0f,  5.0f,  6.0f,
                          7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f};

/* The KWT head reads the class token, row 0 of each sample. */
void testSelectTokenForwardTakesRowZero(void) {
    quantization_t *q = quantizationInitFloat();
    layer_t *layer = makeFloatSelectToken(0, q);
    tensor_t *x = makeFloatTensor((size_t[]){2, 3, 2}, 3, X);
    tensor_t *y = makeFloatTensor((size_t[]){2, 2}, 2, NULL);

    selectTokenForward(layer, x, y, NULL);

    TEST_ASSERT_EQUAL_FLOAT_ARRAY(((const float[]){1.0f, 2.0f, 7.0f, 8.0f}), (const float *)y->data,
                                  4);
    freeTensor(y);
    freeTensor(x);
    freeSelectTokenLayer(layer);
    freeQuantization(q);
}

/* A non-zero index takes its own row of every sample. */
void testSelectTokenForwardTakesTheNamedRow(void) {
    quantization_t *q = quantizationInitFloat();
    layer_t *layer = makeFloatSelectToken(2, q);
    tensor_t *x = makeFloatTensor((size_t[]){2, 3, 2}, 3, X);
    tensor_t *y = makeFloatTensor((size_t[]){2, 2}, 2, NULL);

    selectTokenForward(layer, x, y, NULL);

    TEST_ASSERT_EQUAL_FLOAT_ARRAY(((const float[]){5.0f, 6.0f, 11.0f, 12.0f}),
                                  (const float *)y->data, 4);
    freeTensor(y);
    freeTensor(x);
    freeSelectTokenLayer(layer);
    freeQuantization(q);
}

/* Only the selected row gets a gradient; every other dx element is zero although the buffer
 * starts as garbage (a reused activation buffer). The forward input is never read, so it is
 * NULL here, as the remat plan may leave it. */
void testSelectTokenBackwardScattersIntoZeros(void) {
    quantization_t *q = quantizationInitFloat();
    layer_t *layer = makeFloatSelectToken(0, q);
    tensor_t *dy = makeFloatTensor((size_t[]){2, 2}, 2, (const float[]){0.5f, -1.5f, 2.5f, -3.5f});
    float garbage[12];
    for (size_t i = 0; i < 12; i++) {
        garbage[i] = 99.0f + (float)i;
    }
    tensor_t *dx = makeFloatTensor((size_t[]){2, 3, 2}, 3, garbage);

    selectTokenBackward(layer, NULL, dy, dx, NULL);

    TEST_ASSERT_EQUAL_FLOAT_ARRAY(
        ((const float[]){0.5f, -1.5f, 0.0f, 0.0f, 0.0f, 0.0f, 2.5f, -3.5f, 0.0f, 0.0f, 0.0f, 0.0f}),
        (const float *)dx->data, 12);
    freeTensor(dx);
    freeTensor(dy);
    freeSelectTokenLayer(layer);
    freeQuantization(q);
}

/* An index past the sequence would read past each sample's rows. */
void testSelectTokenRejectsIndexPastTheSequence(void) {
    quantization_t *q = quantizationInitFloat();
    layer_t *layer = makeFloatSelectToken(3, q);
    tensor_t *x = makeFloatTensor((size_t[]){2, 3, 2}, 3, X);
    tensor_t *y = makeFloatTensor((size_t[]){2, 2}, 2, NULL);

    ASSERT_EXITS_WITH_OUTPUT(1, "SelectToken: tokenIndex 3 is past the 3 tokens",
                             selectTokenForward(layer, x, y, NULL));
    freeTensor(y);
    freeTensor(x);
    freeSelectTokenLayer(layer);
    freeQuantization(q);
}

/* SYM_INT32 and BFP wires come with their own copy rules; until then they fail fast. */
void testSelectTokenRejectsANonFloatWire(void) {
    quantization_t *floatQ = quantizationInitFloat();
    quantization_t *symQ = quantizationInitSymInt32WithBits(HALF_AWAY, 8);
    layer_t *layer = makeFloatSelectToken(0, floatQ);
    tensor_t *x = initTensor(buildOwnedShape((size_t[]){2, 3, 2}, 3), getQLike(symQ), NULL);
    tensor_t *y = initTensor(buildOwnedShape((size_t[]){2, 2}, 2), getQLike(symQ), NULL);

    ASSERT_EXITS_WITH_OUTPUT(1, "SelectToken forward: only FLOAT32 wires",
                             selectTokenForward(layer, x, y, NULL));
    freeTensor(y);
    freeTensor(x);
    freeSelectTokenLayer(layer);
    freeQuantization(symQ);
    freeQuantization(floatQ);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(testSelectTokenForwardTakesRowZero);
    RUN_TEST(testSelectTokenForwardTakesTheNamedRow);
    RUN_TEST(testSelectTokenBackwardScattersIntoZeros);
    RUN_TEST(testSelectTokenRejectsIndexPastTheSequence);
    RUN_TEST(testSelectTokenRejectsANonFloatWire);
    return UNITY_END();
}
