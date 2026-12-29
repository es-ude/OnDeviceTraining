#define SOURCE_FILE "UNIT_TEST_IR2C_TINY_FT"

#include <stdint.h>
#include <string.h>

#include "DeathTest.h"
#include "LayerWeightsApi.h"
#include "NPYLoaderApi.h"
#include "QuantizationApi.h"
#include "StorageApi.h"
#include "Tensor.h"
#include "TensorApi.h"
#include "tinyFt.h"
#include "unity.h"

/* The finetune golden of odt.ir2c (python/tests/ir2c/goldens/tinyFt.{h,c}) run on synthetic
 * data: Init, both stages with the switch between them, Free. Its stage 2 freezes conv; the
 * sanitizer presets run the switch's free-and-rebuild here. */

void setUp() {}
void tearDown() {}

#define CONV 0 /* h->layers index of conv: weight [3, 2, 3], bias [3] */
#define FC 4   /* fc: weight [2, 3], bias [2] */

static tensor_t *floatItem(size_t seed) {
    const size_t dims[] = {2, 4};
    tensor_t *item = initTensor(buildOwnedShape(dims, 2), quantizationInitFloat(), NULL);
    float *data = (float *)item->data;
    for (size_t i = 0; i < 8; i++) {
        data[i] = (float)((seed * 5 + i * 3) % 11) / 4.0f - 1.25f;
    }
    return item;
}

static tensor_t *classLabel(int32_t cls) {
    const size_t one = 1;
    tensor_t *label = initTensor(buildOwnedShape(&one, 1), quantizationInitInt32(), NULL);
    ((int32_t *)label->data)[0] = cls;
    return label;
}

static dataset_t split(size_t size, size_t seed) {
    tensorArray_t *items = reserveMemory(sizeof(tensorArray_t));
    tensorArray_t *labels = reserveMemory(sizeof(tensorArray_t));
    items->array = reserveMemory(size * sizeof(tensor_t *));
    labels->array = reserveMemory(size * sizeof(tensor_t *));
    items->size = labels->size = size;
    for (size_t i = 0; i < size; i++) {
        items->array[i] = floatItem(seed + i);
        labels->array[i] = classLabel((int32_t)((seed + i) % 2));
    }
    return (dataset_t){.items = items, .labels = labels};
}

typedef struct {
    tinyFt_t h;
    dataset_t train, val, test;
    float afterStage1[TINYFT_CARRY_FLOATS]; /* conv's and fc's weights as stage 1 left them */
} fixture_t;

static void initFixture(fixture_t *f) {
    f->train = split(8, 0);
    f->val = split(4, 100);
    f->test = split(4, 200);
    const tinyFtData_t data = {.train = &f->train, .val = &f->val, .test = &f->test};
    tinyFtInit(&f->h, &data);
}

static void freeFixture(fixture_t *f) {
    tinyFtFree(&f->h);
    dataset_t *splits[] = {&f->train, &f->val, &f->test};
    for (size_t i = 0; i < 3; i++) {
        freeTensorArray(splits[i]->items);
        freeTensorArray(splits[i]->labels);
    }
}

static void readConvAndFc(tinyFt_t *h, float *out) {
    layerReadWeights(h->layers[CONV], out, out + 18);
    layerReadWeights(h->layers[FC], out + 21, out + 27);
}

static void snapshotAfterStage1(epochInfo_t info, epochStats_t evalStats, void *ctx) {
    (void)evalStats;
    fixture_t *f = ctx;
    if (f->h.stage == 1 && info.epoch + 1 == TINYFT_STAGE1_EPOCHS) {
        readConvAndFc(&f->h, f->afterStage1);
    }
}

/* The frozen conv leaves stage 2 bit for bit as stage 1 left it, so the in-memory carry put
 * those weights back unchanged; the head trains on, and stage 2's optimizer holds its two
 * states only. (The Python golden test pins that fc is carried from the same offsets.) */
void testStageSwitchCarriesTheWeightsAndTrainsOnlyTheHead(void) {
    static fixture_t f;
    initFixture(&f);

    trainingRunResult_t result = tinyFtTrain(&f.h, snapshotAfterStage1, &f);
    float afterStage2[TINYFT_CARRY_FLOATS];
    readConvAndFc(&f.h, afterStage2);

    TEST_ASSERT_EQUAL_size_t(TINYFT_STAGE2_EPOCHS, result.epochsCompleted);
    TEST_ASSERT_EQUAL_size_t(2, f.h.stage);
    TEST_ASSERT_EQUAL_size_t(2, f.h.optimizer->sizeStates);
    TEST_ASSERT_EQUAL_MEMORY(f.afterStage1, afterStage2, 21 * sizeof(float));
    TEST_ASSERT_TRUE(memcmp(f.afterStage1 + 21, afterStage2 + 21, 8 * sizeof(float)) != 0);

    freeFixture(&f);
}

void testTrainingTwiceExits(void) {
    static fixture_t f;
    initFixture(&f);
    tinyFtTrain(&f.h, NULL, NULL);

    ASSERT_EXITS_WITH(1, tinyFtTrain(&f.h, NULL, NULL));

    freeFixture(&f);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(testStageSwitchCarriesTheWeightsAndTrainsOnlyTheHead);
    RUN_TEST(testTrainingTwiceExits);
    return UNITY_END();
}
