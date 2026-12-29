#define SOURCE_FILE "UNIT_TEST_IR2C_TINY_SYM"

#include <math.h>
#include <stdint.h>
#include <string.h>

#include "Conv1d.h"
#include "Ir2cSyntheticSplit.h"
#include "Linear.h"
#include "tinySym.h"
#include "unity.h"

/* The SYM golden of odt.ir2c (python/tests/ir2c/goldens/tinySym.{h,c}) run on synthetic data:
 * its conv keeps packed SYM 8 weights and runs a SYM_INT32 forward, every other layer is
 * FLOAT32. The sanitizer presets run its Init (build, load, requantize in place), training and
 * Free here. */

void setUp() {}
void tearDown() {}

#define CONV 0 /* h->layers index of conv */
#define FC 4   /* fc */

typedef struct {
    tinySym_t h;
    dataset_t train, val, test;
} fixture_t;

static void initFixture(fixture_t *f) {
    f->train = ir2cSplit(8, 0);
    f->val = ir2cSplit(4, 100);
    f->test = ir2cSplit(4, 200);
    const tinySymData_t data = {.train = &f->train, .val = &f->val, .test = &f->test};
    tinySymInit(&f->h, &data);
}

static void freeFixture(fixture_t *f) {
    tinySymFree(&f->h);
    dataset_t *splits[] = {&f->train, &f->val, &f->test};
    for (size_t i = 0; i < 3; i++) {
        freeTensorArray(splits[i]->items);
        freeTensorArray(splits[i]->labels);
    }
}

static void assertPackedSym8(const tensor_t *t) {
    TEST_ASSERT_EQUAL_INT(SYM, t->quantization->type);
    TEST_ASSERT_EQUAL_UINT8(8, ((symQConfig_t *)t->quantization->qConfig)->qBits);
}

static size_t dataBytes(const tensor_t *t) {
    return calcNumberOfBytesForData(t->quantization, calcNumberOfElementsByTensor((tensor_t *)t));
}

/* Init leaves conv's weight and bias packed SYM 8 under a SYM_INT32 forward, and fc FLOAT32:
 * the optimizer, created last, takes the formats as they are then. */
void testInitStoresOnlyConvAsPackedSym(void) {
    static fixture_t f;
    initFixture(&f);
    const conv1dConfig_t *conv = f.h.layers[CONV]->config->conv1d;
    const linearConfig_t *fc = f.h.layers[FC]->config->linear;

    assertPackedSym8(conv->weights->param);
    assertPackedSym8(conv->bias->param);
    TEST_ASSERT_EQUAL_INT(ARITH_SYM_INT32, conv->forwardMath.type);
    TEST_ASSERT_EQUAL_INT(ARITH_FLOAT32, conv->weightGradMath.type);
    TEST_ASSERT_EQUAL_INT(FLOAT32, conv->weights->grad->quantization->type);
    TEST_ASSERT_EQUAL_INT(FLOAT32, fc->weights->param->quantization->type);
    TEST_ASSERT_EQUAL_INT(ARITH_FLOAT32, fc->forwardMath.type);

    freeFixture(&f);
}

/* Training writes conv's updates back into its packed SYM 8 storage. */
void testTrainingMovesTheSymWeightsAndKeepsTheirFormat(void) {
    static fixture_t f;
    initFixture(&f);
    const tensor_t *weight = f.h.layers[CONV]->config->conv1d->weights->param;
    uint8_t before[64];
    const size_t bytes = dataBytes(weight);
    TEST_ASSERT_TRUE(bytes <= sizeof(before));
    memcpy(before, weight->data, bytes);

    trainingRunResult_t result = tinySymTrain(&f.h, NULL, NULL);

    TEST_ASSERT_EQUAL_size_t(TINYSYM_EPOCHS, result.epochsCompleted);
    TEST_ASSERT_FALSE(result.stoppedOnNonFiniteLoss);
    TEST_ASSERT_TRUE(isfinite(result.finalTrainLoss));
    weight = f.h.layers[CONV]->config->conv1d->weights->param;
    assertPackedSym8(weight);
    TEST_ASSERT_TRUE(memcmp(before, weight->data, bytes) != 0);

    freeFixture(&f);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(testInitStoresOnlyConvAsPackedSym);
    RUN_TEST(testTrainingMovesTheSymWeightsAndKeepsTheirFormat);
    return UNITY_END();
}
