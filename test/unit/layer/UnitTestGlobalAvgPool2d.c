#define SOURCE_FILE "UNIT_TEST_GLOBAL_AVG_POOL_2D"

#include <math.h>
#include <stdint.h>
#include <string.h>

#include "ArithmeticType.h"
#include "DeathTest.h"
#include "GlobalAvgPool2d.h"
#include "GlobalPool2dApi.h"
#include "Layer.h"
#include "LayerQuant.h"
#include "Quantization.h"
#include "QuantizationApi.h"
#include "ScaleCanon.h"
#include "Tensor.h"
#include "TensorApi.h"
#include "unity.h"

void setUp(void) {}
void tearDown(void) {}

static tensor_t *makeTensor(const size_t *dims, size_t rank, quantization_t *q, const float *vals) {
    tensor_t *t = initTensor(buildOwnedShape(dims, rank), q, NULL);
    if (vals != NULL) {
        tensorFillFromFloatBuffer(t, vals, calcNumberOfElementsByTensor(t));
    }
    return t;
}

static layer_t *makeLayer(quantization_t *wireQ, arithmeticType_t math) {
    layerQuant_t lq;
    layerQuantInitUniform(&lq, wireQ);
    lq.forwardMath = (arithmetic_t){.type = math, .roundingMode = HALF_AWAY};
    lq.propLossMath = lq.forwardMath;
    return globalAvgPool2dLayerInitOwning(&lq);
}

/* x[2,3,4,5] = 0..119: plane k holds 20k..20k+19, so its mean is 9.5 + 20k. */
void testGlobalAvgPool2dForwardFloat32MeansEachPlane(void) {
    float x[120];
    for (size_t i = 0; i < 120; i++) {
        x[i] = (float)i;
    }
    tensor_t *input = makeTensor((size_t[]){2, 3, 4, 5}, 4, quantizationInitFloat(), x);
    tensor_t *output = makeTensor((size_t[]){2, 3, 1, 1}, 4, quantizationInitFloat(), NULL);
    quantization_t *q = quantizationInitFloat();
    layer_t *layer = makeLayer(q, ARITH_FLOAT32);

    size_t outDims[4];
    size_t outOrder[4];
    shape_t outShape = {.dimensions = outDims, .orderOfDimensions = outOrder};
    globalAvgPool2dCalcOutputShape(layer, input->shape, &outShape);
    globalAvgPool2dForward(layer, input, output, NULL);

    TEST_ASSERT_EQUAL_size_t(4, outShape.numberOfDimensions);
    TEST_ASSERT_EQUAL_size_t_ARRAY(((size_t[]){2, 3, 1, 1}), outDims, 4);
    const float *y = (const float *)output->data;
    for (size_t k = 0; k < 6; k++) {
        TEST_ASSERT_EQUAL_FLOAT(9.5f + 20.0f * (float)k, y[k]);
    }
    freeGlobalAvgPool2dLayer(layer);
    freeQuantization(q);
    freeTensor(output);
    freeTensor(input);
}

/* d mean / d x = 1 / (H*W) for every pixel of the plane: dy = 20 over a 4x5 plane is 1.0. */
void testGlobalAvgPool2dBackwardFloat32SpreadsDyOverTheArea(void) {
    float dy[6] = {20.f, 20.f, 20.f, 20.f, 20.f, 20.f};
    tensor_t *lossGrad = makeTensor((size_t[]){2, 3, 1, 1}, 4, quantizationInitFloat(), dy);
    tensor_t *propLoss = makeTensor((size_t[]){2, 3, 4, 5}, 4, quantizationInitFloat(), NULL);
    quantization_t *q = quantizationInitFloat();
    layer_t *layer = makeLayer(q, ARITH_FLOAT32);

    globalAvgPool2dBackward(layer, NULL, lossGrad, propLoss, NULL);

    const float *dx = (const float *)propLoss->data;
    for (size_t i = 0; i < 120; i++) {
        TEST_ASSERT_EQUAL_FLOAT(1.0f, dx[i]);
    }
    freeGlobalAvgPool2dLayer(layer);
    freeQuantization(q);
    freeTensor(propLoss);
    freeTensor(lossGrad);
}

/* SYM_INT32: the window sum is exact and 1/(H*W) folds into the scale, so the only error is
 * the rounding onto the declared 8-bit output wire: at most half its LSB from the mean of the
 * dequantized input codes. */
static void assertSymMeanWithinHalfLsb(size_t n, size_t c, size_t h, size_t w) {
    size_t total = n * c * h * w;
    size_t planes = n * c;
    size_t area = h * w;
    float x[64];
    TEST_ASSERT_TRUE(total <= 64);
    for (size_t i = 0; i < total; i++) {
        x[i] = (float)((int)((i * 37u) % 23u) - 11) * 0.173f;
    }
    tensor_t *input =
        makeTensor((size_t[]){n, c, h, w}, 4, quantizationInitSymInt32WithBits(HALF_AWAY, 12), x);
    tensor_t *output =
        makeTensor((size_t[]){n, c, 1, 1}, 4, quantizationInitSymInt32WithBits(HALF_AWAY, 8), NULL);
    quantization_t *wireQ = quantizationInitSymInt32WithBits(HALF_AWAY, 8);
    layer_t *layer = makeLayer(wireQ, ARITH_SYM_INT32);

    globalAvgPool2dForward(layer, input, output, NULL);

    const int32_t *xc = (const int32_t *)input->data;
    double sIn = loadCanonScale(&((symInt32QConfig_t *)input->quantization->qConfig)->scale);
    const int32_t *yc = (const int32_t *)output->data;
    double sOut = loadCanonScale(&((symInt32QConfig_t *)output->quantization->qConfig)->scale);
    for (size_t p = 0; p < planes; p++) {
        int64_t sum = 0;
        for (size_t i = 0; i < area; i++) {
            sum += xc[p * area + i];
        }
        double mean = (double)sum * sIn / (double)area;
        double got = (double)yc[p] * sOut;
        TEST_ASSERT_TRUE_MESSAGE(fabs(got - mean) <= 0.5 * sOut * (1.0 + 1e-6),
                                 "output more than half an LSB from the plane mean");
    }
    freeGlobalAvgPool2dLayer(layer);
    freeQuantization(wireQ);
    freeTensor(output);
    freeTensor(input);
}

void testGlobalAvgPool2dSymInt32Area16DequantizesToTheMean(void) {
    assertSymMeanWithinHalfLsb(1, 3, 4, 4);
}

void testGlobalAvgPool2dSymInt32Area25DequantizesToTheMean(void) {
    assertSymMeanWithinHalfLsb(1, 2, 5, 5);
}

/* A BFP wire of [1, 2, 4, 4] codes, one exponent per channel plane (groupSize 16). */
static tensor_t *makeBfpInput(const int32_t *codes, const uint8_t *exponents) {
    quantization_t *q = quantizationInitBfpGrouped(8, 8, HALF_AWAY, 2, 16);
    tensor_t *t = initTensor(buildOwnedShape((size_t[]){1, 2, 4, 4}, 4), q, NULL);
    byteConversion((uint8_t *)codes, 32, t->data, 8, 32);
    memcpy(((bfpQConfig_t *)q->qConfig)->exponents, exponents, 2);
    return t;
}

/* BFP: the plane's mantissas sum exactly and the mean is the exponent minus log2 16 = 4, so
 * the FLOAT32 target holds sum * 2^(E - 4) bit for bit. */
void testGlobalAvgPool2dBfpArea16IsAnExactShift(void) {
    int32_t codes[32];
    for (size_t i = 0; i < 32; i++) {
        codes[i] = (int32_t)((i * 7u) % 31u) - 15;
    }
    const uint8_t exponents[2] = {126, 124}; /* 2^-1 and 2^-3 with bias 127 */
    tensor_t *input = makeBfpInput(codes, exponents);
    tensor_t *output = makeTensor((size_t[]){1, 2, 1, 1}, 4, quantizationInitFloat(), NULL);
    quantization_t *wireQ = quantizationInitBfp(8, 8, HALF_AWAY);
    layer_t *layer = makeLayer(wireQ, ARITH_BFP);

    globalAvgPool2dForward(layer, input, output, NULL);

    const float *y = (const float *)output->data;
    for (size_t c = 0; c < 2; c++) {
        int32_t sum = 0;
        for (size_t i = 0; i < 16; i++) {
            sum += codes[c * 16 + i];
        }
        TEST_ASSERT_NOT_EQUAL_MESSAGE(0, sum % 16,
                                      "vacuous: a sum divisible by 16 hides a "
                                      "rounding divide");
        float want = ldexpf((float)sum, (int)exponents[c] - 127 - 4);
        TEST_ASSERT_TRUE_MESSAGE(y[c] == want, "BFP mean must be the exact shifted sum");
    }
    freeGlobalAvgPool2dLayer(layer);
    freeQuantization(wireQ);
    freeTensor(output);
    freeTensor(input);
}

static void gapBfpArea25Forward(void) {
    tensor_t *input = makeTensor((size_t[]){1, 2, 5, 5}, 4, quantizationInitFloat(), NULL);
    tensor_t *output = makeTensor((size_t[]){1, 2, 1, 1}, 4, quantizationInitFloat(), NULL);
    quantization_t *wireQ = quantizationInitBfp(8, 8, HALF_AWAY);
    globalAvgPool2dForward(makeLayer(wireQ, ARITH_BFP), input, output, NULL);
}

static void gapBfpArea25Backward(void) {
    tensor_t *lossGrad = makeTensor((size_t[]){1, 2, 1, 1}, 4, quantizationInitFloat(), NULL);
    tensor_t *propLoss = makeTensor((size_t[]){1, 2, 5, 5}, 4, quantizationInitFloat(), NULL);
    quantization_t *wireQ = quantizationInitBfp(8, 8, HALF_AWAY);
    globalAvgPool2dBackward(makeLayer(wireQ, ARITH_BFP), NULL, lossGrad, propLoss, NULL);
}

/* BFP takes the mean as an exponent shift, so H*W must be a power of two; the error names this
 * layer (not the AvgPool1d it runs on) and the offending area. */
void testGlobalAvgPool2dBfpRejectsNonPowerOfTwoArea(void) {
    ASSERT_EXITS_WITH_OUTPUT(1, "GlobalAvgPool2d forward BFP", gapBfpArea25Forward());
    ASSERT_EXITS_WITH_OUTPUT(1, "K = 25", gapBfpArea25Forward());
    ASSERT_EXITS_WITH_OUTPUT(1, "GlobalAvgPool2d backward BFP", gapBfpArea25Backward());
}

static void gapRank3Forward(void) {
    tensor_t *input = makeTensor((size_t[]){1, 2, 16}, 3, quantizationInitFloat(), NULL);
    tensor_t *output = makeTensor((size_t[]){1, 2, 1}, 3, quantizationInitFloat(), NULL);
    quantization_t *q = quantizationInitFloat();
    globalAvgPool2dForward(makeLayer(q, ARITH_FLOAT32), input, output, NULL);
}

void testGlobalAvgPool2dRejectsRank3Input(void) {
    ASSERT_EXITS_WITH_OUTPUT(1, "GlobalAvgPool2d expects 4D input", gapRank3Forward());
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(testGlobalAvgPool2dForwardFloat32MeansEachPlane);
    RUN_TEST(testGlobalAvgPool2dBackwardFloat32SpreadsDyOverTheArea);
    RUN_TEST(testGlobalAvgPool2dSymInt32Area16DequantizesToTheMean);
    RUN_TEST(testGlobalAvgPool2dSymInt32Area25DequantizesToTheMean);
    RUN_TEST(testGlobalAvgPool2dBfpArea16IsAnExactShift);
    RUN_TEST(testGlobalAvgPool2dBfpRejectsNonPowerOfTwoArea);
    RUN_TEST(testGlobalAvgPool2dRejectsRank3Input);
    return UNITY_END();
}
