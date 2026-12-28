#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>

#include "DataLoader.h"
#include "DataLoaderApi.h"
#include "Dataset.h"
#include "DeathTest.h"
#include "NPYLoaderApi.h"
#include "OdtAssert.h"
#include "QuantizationApi.h"
#include "RNG.h"
#include "StorageApi.h"
#include "Tensor.h"
#include "TensorApi.h"
#include "unity.h"

/* Compile-time contract: a loader takes no seed of its own. Its order comes
 * from the key handed to dataLoaderShuffle, so one root seed drives the
 * order, the initial values and every other draw of a run. */
_Static_assert(_Generic((&initDataLoader),
                   void (*)(dataLoader_t *, getSampleFn_t, void *, size_t, getBatchFn_t, uint16_t,
                            transformFn_t, transformFn_t, bool, size_t *, bool): 1,
                   default: 0),
               "initDataLoader takes the dataset ctx and size, no shuffle seed");
_Static_assert(_Generic((&dataLoaderInit),
                   dataLoader_t *(*)(getSampleFn_t, void *, size_t, uint16_t, transformFn_t,
                                     transformFn_t, bool, bool): 1,
                   default: 0),
               "dataLoaderInit takes the dataset ctx and size, no shuffle seed");

/* Compile-time contract: a batch fetch is handed the key of the update the
 * batch feeds, so a loader that draws (the replay wrapper) draws under it. */
_Static_assert(_Generic((getBatchFn_t)0,
                   batch_t *(*)(dataLoader_t *, size_t, const rngKey_t *): 1,
                   default: 0),
               "getBatchFn_t takes the step key");

/* Compile-time contract: a sample callback gets the loader's dataset ctx, so
 * one callback serves any number of datasets without file-scope state. */
_Static_assert(_Generic((getSampleFn_t)0, sample_t *(*)(size_t, void *): 1, default: 0),
               "getSampleFn_t takes the dataset ctx");

#define PROXY_DATASET_SIZE 4
#define PROXY_FEATURES 2

/* Per-test fixture handle. Each test calls makeProxyDataset() at the start
 * and freeProxyDataset() once it's captured every assertion value, in line
 * with docs/CONVENTIONS.md "Test memory discipline" (heap-tier idiom). */
typedef struct proxyFixture {
    tensor_t *items[PROXY_DATASET_SIZE];
    tensor_t *labels[PROXY_DATASET_SIZE];
    tensorArray_t itemsArr;
    tensorArray_t labelsArr;
    dataset_t dataset;
} proxyFixture_t;

static proxyFixture_t g_proxy;

static tensor_t *makeProxyTensor(const float *src, size_t count) {
    /* Heap-tier construction per CONVENTIONS Rule 1: shape via reserveMemory,
     * data populated by tensorFillFromFloatBuffer (caller-buffer-safe). */
    size_t *dims = reserveMemory(2 * sizeof(size_t));
    dims[0] = 1;
    dims[1] = PROXY_FEATURES;
    size_t *order = reserveMemory(2 * sizeof(size_t));
    setOrderOfDimsForNewTensor(2, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, dims, 2, order);

    tensor_t *t = initTensor(shape, quantizationInitFloat(), NULL);
    tensorFillFromFloatBuffer(t, src, count);
    return t;
}

static void makeProxyDataset(void) {
    static const float in0[] = {1.f, 2.f};
    static const float in1[] = {3.f, 4.f};
    static const float in2[] = {5.f, 6.f};
    static const float in3[] = {7.f, 8.f};
    static const float lb0[] = {0.f, 1.f};
    static const float lb1[] = {1.f, 0.f};
    static const float lb2[] = {0.f, 1.f};
    static const float lb3[] = {1.f, 0.f};

    g_proxy.items[0] = makeProxyTensor(in0, PROXY_FEATURES);
    g_proxy.items[1] = makeProxyTensor(in1, PROXY_FEATURES);
    g_proxy.items[2] = makeProxyTensor(in2, PROXY_FEATURES);
    g_proxy.items[3] = makeProxyTensor(in3, PROXY_FEATURES);

    g_proxy.labels[0] = makeProxyTensor(lb0, PROXY_FEATURES);
    g_proxy.labels[1] = makeProxyTensor(lb1, PROXY_FEATURES);
    g_proxy.labels[2] = makeProxyTensor(lb2, PROXY_FEATURES);
    g_proxy.labels[3] = makeProxyTensor(lb3, PROXY_FEATURES);

    g_proxy.itemsArr.array = g_proxy.items;
    g_proxy.itemsArr.size = PROXY_DATASET_SIZE;
    g_proxy.labelsArr.array = g_proxy.labels;
    g_proxy.labelsArr.size = PROXY_DATASET_SIZE;

    g_proxy.dataset.items = &g_proxy.itemsArr;
    g_proxy.dataset.labels = &g_proxy.labelsArr;
}

static void freeProxyDataset(void) {
    /* Release each heap proxy tensor; the tensorArray_t and dataset_t
     * containers themselves are stack/static (members of g_proxy) and
     * need no free. */
    for (size_t i = 0; i < PROXY_DATASET_SIZE; i++) {
        freeTensor(g_proxy.items[i]);
        freeTensor(g_proxy.labels[i]);
    }
}

static sample_t *getProxySample(size_t id, void *ctx) {
    (void)ctx;
    sample_t *s = reserveMemory(sizeof(sample_t));
    s->item = g_proxy.dataset.items->array[id];
    s->label = g_proxy.dataset.labels->array[id];
    return s;
}

/* NPY-backed dataset. Each test that uses it loads at start and frees with
 * freeTensorArray before exiting. */
static dataset_t g_npyDataset;

static void makeNpyDataset(char *itemsPath) {
    g_npyDataset.items = npyLoad(itemsPath);
    g_npyDataset.labels = npyLoad(PROXY_Y_PATH);
}

static void freeNpyDataset(void) {
    freeTensorArray(g_npyDataset.items);
    freeTensorArray(g_npyDataset.labels);
}

void setUp() {}

void tearDown() {}

void testGetBatch() {
    makeProxyDataset();

    size_t batchSize = 2;
    size_t numBatches = PROXY_DATASET_SIZE / batchSize;
    dataLoader_t *dl = dataLoaderInit(getProxySample, NULL, PROXY_DATASET_SIZE, batchSize, NULL,
                                      NULL, false, true);

    /* CAPTURE: walk every batch, copy each sample's data side-by-side with
     * the expected dataset values. Frees happen along the way (samples,
     * batch struct) but assertions wait until everything is freed. */
    float capturedItems[PROXY_DATASET_SIZE][PROXY_FEATURES];
    float capturedLabels[PROXY_DATASET_SIZE][PROXY_FEATURES];
    float expectedItems[PROXY_DATASET_SIZE][PROXY_FEATURES];
    float expectedLabels[PROXY_DATASET_SIZE][PROXY_FEATURES];

    for (size_t b = 0; b < numBatches; b++) {
        batch_t *batch = dl->getBatch(dl, b, NULL);

        for (size_t i = 0; i < batchSize; i++) {
            size_t k = b * batchSize + i;
            for (size_t f = 0; f < PROXY_FEATURES; f++) {
                capturedItems[k][f] = ((float *)batch->samples[i]->item->data)[f];
                capturedLabels[k][f] = ((float *)batch->samples[i]->label->data)[f];
                expectedItems[k][f] = ((float *)g_proxy.dataset.items->array[k]->data)[f];
                expectedLabels[k][f] = ((float *)g_proxy.dataset.labels->array[k]->data)[f];
            }
            freeSample(batch->samples[i]);
        }
        freeBatch(batch);
    }

    freeDataLoader(dl);
    freeProxyDataset();

    /* ASSERT on captured. */
    for (size_t k = 0; k < PROXY_DATASET_SIZE; k++) {
        TEST_ASSERT_EQUAL_FLOAT_ARRAY(expectedItems[k], capturedItems[k], PROXY_FEATURES);
        TEST_ASSERT_EQUAL_FLOAT_ARRAY(expectedLabels[k], capturedLabels[k], PROXY_FEATURES);
    }
}

void testGetBatch_NpyBackedDataset() {
    makeProxyDataset();
    makeNpyDataset(PROXY_X_PATH);

    size_t capturedNpySize = g_npyDataset.items->size;

    size_t batchSize = 2;
    size_t numBatches = PROXY_DATASET_SIZE / batchSize;
    dataLoader_t *dl = dataLoaderInit(npyDatasetSample, &g_npyDataset, g_npyDataset.items->size,
                                      batchSize, NULL, NULL, false, true);

    float capturedItems[PROXY_DATASET_SIZE][PROXY_FEATURES];
    float capturedLabels[PROXY_DATASET_SIZE][PROXY_FEATURES];
    float expectedItems[PROXY_DATASET_SIZE][PROXY_FEATURES];
    float expectedLabels[PROXY_DATASET_SIZE][PROXY_FEATURES];

    size_t itemRank[PROXY_DATASET_SIZE];
    size_t itemDims[PROXY_DATASET_SIZE][2];

    for (size_t b = 0; b < numBatches; b++) {
        batch_t *batch = dl->getBatch(dl, b, NULL);

        for (size_t i = 0; i < batchSize; i++) {
            size_t k = b * batchSize + i;
            shape_t *itemShape = batch->samples[i]->item->shape;
            itemRank[k] = itemShape->numberOfDimensions;
            itemDims[k][0] = itemShape->dimensions[0];
            itemDims[k][1] = itemShape->dimensions[1];
            for (size_t f = 0; f < PROXY_FEATURES; f++) {
                capturedItems[k][f] = ((float *)batch->samples[i]->item->data)[f];
                capturedLabels[k][f] = ((float *)batch->samples[i]->label->data)[f];
                expectedItems[k][f] = ((float *)g_proxy.dataset.items->array[k]->data)[f];
                expectedLabels[k][f] = ((float *)g_proxy.dataset.labels->array[k]->data)[f];
            }
            freeSample(batch->samples[i]);
        }
        freeBatch(batch);
    }

    freeDataLoader(dl);
    freeNpyDataset();
    freeProxyDataset();

    /* ASSERT on captured. */
    TEST_ASSERT_EQUAL((size_t)PROXY_DATASET_SIZE, capturedNpySize);
    /* proxy_x.npy is [N, C, L] = [4, 1, 2]: every sample keeps its natural [C, L]. */
    const size_t expectedDims[2] = {1, PROXY_FEATURES};
    for (size_t k = 0; k < PROXY_DATASET_SIZE; k++) {
        TEST_ASSERT_EQUAL_size_t(2, itemRank[k]);
        ODT_ASSERT_EQUAL_size_t_ARRAY(expectedDims, itemDims[k], 2);
        TEST_ASSERT_EQUAL_FLOAT_ARRAY(expectedItems[k], capturedItems[k], PROXY_FEATURES);
        TEST_ASSERT_EQUAL_FLOAT_ARRAY(expectedLabels[k], capturedLabels[k], PROXY_FEATURES);
    }
}

/* proxy_x_chw.npy is [N, C, H, W] = [4, 3, 2, 2] holding arange(48): a batch
 * serves each image in its natural [C, H, W] with its own 12 values. */
#define CHW_VALUES 12
void testGetBatch_NpyBackedImageDatasetKeepsChw() {
    makeNpyDataset(PROXY_X_CHW_PATH);
    dataLoader_t *dl = dataLoaderInit(npyDatasetSample, &g_npyDataset, g_npyDataset.items->size, 2,
                                      NULL, NULL, false, true);

    batch_t *batch = dl->getBatch(dl, 1, NULL);
    size_t rank[2];
    size_t dims[2][3];
    float values[2][CHW_VALUES];
    for (size_t i = 0; i < 2; i++) {
        tensor_t *item = batch->samples[i]->item;
        rank[i] = item->shape->numberOfDimensions;
        for (size_t d = 0; d < 3; d++) {
            dims[i][d] = item->shape->dimensions[d];
        }
        for (size_t v = 0; v < CHW_VALUES; v++) {
            values[i][v] = ((float *)item->data)[v];
        }
        freeSample(batch->samples[i]);
    }
    freeBatch(batch);
    freeDataLoader(dl);
    freeNpyDataset();

    const size_t expectedDims[3] = {3, 2, 2};
    for (size_t i = 0; i < 2; i++) {
        TEST_ASSERT_EQUAL_size_t(3, rank[i]);
        ODT_ASSERT_EQUAL_size_t_ARRAY(expectedDims, dims[i], 3);
        float expected[CHW_VALUES];
        for (size_t v = 0; v < CHW_VALUES; v++) {
            expected[v] = (float)((2 + i) * CHW_VALUES + v);
        }
        TEST_ASSERT_EQUAL_FLOAT_ARRAY(expected, values[i], CHW_VALUES);
    }
}

/* Whole-array loading must preserve all [3, 2, 4] values of proxy_w.npy
 * (arange(24)), including values beyond the first dim0 slice (i >= 8). */
void testNpyLoadFlat_LoadsFullMultiDimTensor() {
    tensor_t *w = npyLoadFlat(PROXY_W_PATH);

    /* CAPTURE shape + all data before free, per this file's memory discipline. */
    size_t capturedRank = w->shape->numberOfDimensions;
    size_t capturedDims[3] = {0, 0, 0};
    for (size_t i = 0; i < capturedRank && i < 3; i++) {
        capturedDims[i] = w->shape->dimensions[i];
    }
    size_t n = calcNumberOfElementsByTensor(w);
    float captured[24];
    for (size_t i = 0; i < n && i < 24; i++) {
        captured[i] = ((float *)w->data)[i];
    }

    freeTensor(w);

    /* ASSERT on captured. */
    TEST_ASSERT_EQUAL_size_t(3, capturedRank);
    size_t expectedDims[3] = {3, 2, 4};
    ODT_ASSERT_EQUAL_size_t_ARRAY(expectedDims, capturedDims, 3);
    TEST_ASSERT_EQUAL_size_t(24, n);
    float expected[24];
    for (size_t i = 0; i < 24; i++) {
        expected[i] = (float)i;
    }
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(expected, captured, 24);
}

/* Order-only fixtures: initDataLoader and dataLoaderShuffle touch only the
 * indices (never getSample/getBatch), so a stack-only dummy dataset (no
 * tensors, no heap) is enough. */
#define ORDER_DATASET_SIZE 8

static sample_t *orderDummyGetSample(size_t id, void *ctx) {
    (void)id;
    (void)ctx;
    return NULL; /* never invoked: these tests only exercise indices/RNG */
}

static batch_t *orderDummyGetBatch(dataLoader_t *dataLoader, size_t index,
                                   const rngKey_t *stepKey) {
    (void)dataLoader;
    (void)index;
    (void)stepKey;
    return NULL; /* never invoked */
}

void testDataLoaderInitRejectsZeroBatchSize(void) {
    /* Every consumer divides datasetSize / batchSize. */
    ASSERT_EXITS_WITH_OUTPUT(
        1, "dataLoaderInit: batchSize must be >= 1",
        dataLoaderInit(getProxySample, NULL, PROXY_DATASET_SIZE, 0, NULL, NULL, false, true));
}

/* The index array is datasetSize words: a size whose byte count wraps must stop at init, not
 * allocate a wrapped (tiny) array that the identity fill then overruns. */
void testDataLoaderInitRejectsADatasetSizeWhoseIndexBytesOverflow(void) {
    ASSERT_EXITS_WITH_OUTPUT(
        1, "dataLoaderInit: datasetSize",
        dataLoaderInit(getProxySample, NULL, SIZE_MAX / 2 + 1, 1, NULL, NULL, false, true));
}

/* ---- the keyed shuffle ---- */

/* A shuffle = true loader over the proxy dataset whose order nobody has set yet. */
static dataLoader_t *unshuffledProxyLoader(size_t batchSize) {
    return dataLoaderInit(getProxySample, NULL, PROXY_DATASET_SIZE, batchSize, NULL, NULL, true,
                          true);
}

/* Fisher-Yates from the identity order under the key: the order depends on the
 * key alone, never on the order before the call. Golds from the Python mirror,
 * tag value spelled as a number (SHUFFLE 21). From the repository root:
 *   uv run python -c "from examples._shared.keyed_rng import (fold,
 *   key_from_seed as kfs, keyed_shuffle as ks); r = kfs(42); print([ks(n,
 *   fold(r, 21, e)) for (n, e) in ((8, 0), (8, 1), (4, 0))])"
 */
void testDataLoaderShuffleIsFisherYatesFromTheIdentityUnderItsKey(void) {
    size_t indices[ORDER_DATASET_SIZE];
    dataLoader_t dl;
    initDataLoader(&dl, orderDummyGetSample, NULL, ORDER_DATASET_SIZE, orderDummyGetBatch, 1, NULL,
                   NULL, true, indices, true);
    const rngKey_t epoch0 = rngFold(rngKeyFromSeed(42u), RNG_TAG_SHUFFLE, 0u);
    const rngKey_t epoch1 = rngFold(rngKeyFromSeed(42u), RNG_TAG_SHUFFLE, 1u);

    dataLoaderShuffle(&dl, &epoch0);
    size_t first[ORDER_DATASET_SIZE];
    for (size_t i = 0; i < ORDER_DATASET_SIZE; i++) {
        first[i] = indices[i];
    }
    dataLoaderShuffle(&dl, &epoch0);
    size_t again[ORDER_DATASET_SIZE];
    for (size_t i = 0; i < ORDER_DATASET_SIZE; i++) {
        again[i] = indices[i];
    }
    dataLoaderShuffle(&dl, &epoch1);

    size_t expected0[ORDER_DATASET_SIZE] = {1, 0, 7, 3, 2, 5, 6, 4};
    size_t expected1[ORDER_DATASET_SIZE] = {4, 5, 1, 6, 3, 0, 2, 7};
    ODT_ASSERT_EQUAL_size_t_ARRAY(expected0, first, ORDER_DATASET_SIZE);
    ODT_ASSERT_EQUAL_size_t_ARRAY(expected0, again, ORDER_DATASET_SIZE);
    ODT_ASSERT_EQUAL_size_t_ARRAY(expected1, indices, ORDER_DATASET_SIZE);
}

/* The default getBatch serves the order the shuffle set: (4, 0) above is
 * [2, 1, 3, 0], and proxy sample k starts with the value 2k + 1. */
void testGetBatchServesTheOrderOfTheKeyedShuffle(void) {
    makeProxyDataset();
    dataLoader_t *dl = unshuffledProxyLoader(2);
    const rngKey_t key = rngFold(rngKeyFromSeed(42u), RNG_TAG_SHUFFLE, 0u);
    dataLoaderShuffle(dl, &key);

    float seen[PROXY_DATASET_SIZE];
    for (size_t b = 0; b < 2; b++) {
        batch_t *batch = dl->getBatch(dl, b, NULL);
        for (size_t i = 0; i < 2; i++) {
            seen[b * 2 + i] = ((float *)batch->samples[i]->item->data)[0];
            freeSample(batch->samples[i]);
        }
        freeBatch(batch);
    }
    freeDataLoader(dl);
    freeProxyDataset();

    float expected[PROXY_DATASET_SIZE] = {5.f, 3.f, 7.f, 1.f};
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(expected, seen, PROXY_DATASET_SIZE);
}

/* Only a draw needs a key: a loader with shuffle = false keeps its order, and
 * one sample is its own shuffled order. */
void testDataLoaderShuffleWithoutADrawNeedsNoKey(void) {
    size_t indices[ORDER_DATASET_SIZE];
    dataLoader_t plain;
    initDataLoader(&plain, orderDummyGetSample, NULL, ORDER_DATASET_SIZE, orderDummyGetBatch, 1,
                   NULL, NULL, false, indices, true);
    dataLoaderShuffle(&plain, NULL);

    size_t single[1];
    dataLoader_t one;
    initDataLoader(&one, orderDummyGetSample, NULL, 1, orderDummyGetBatch, 1, NULL, NULL, true,
                   single, true);
    dataLoaderShuffle(&one, NULL);

    size_t identity[ORDER_DATASET_SIZE] = {0, 1, 2, 3, 4, 5, 6, 7};
    ODT_ASSERT_EQUAL_size_t_ARRAY(identity, indices, ORDER_DATASET_SIZE);
    TEST_ASSERT_EQUAL_size_t(0, single[0]);
}

static void shuffleWithoutAKey(void) {
    size_t indices[ORDER_DATASET_SIZE];
    dataLoader_t dl;
    initDataLoader(&dl, orderDummyGetSample, NULL, ORDER_DATASET_SIZE, orderDummyGetBatch, 1, NULL,
                   NULL, true, indices, true);
    dataLoaderShuffle(&dl, NULL);
}

void testDataLoaderShuffleWithoutAKeyExits(void) {
    ASSERT_EXITS_WITH_OUTPUT(1, "dataLoaderShuffle: shuffle without a key", shuffleWithoutAKey());
}

/* ---- the dataset ctx ---- */

#define CTX_DATASET_A 4
#define CTX_DATASET_B 6

/* A dataset of one-value samples base, base + 1, ...; item and label hold the
 * same value in separate tensors. */
typedef struct valueDataset {
    tensor_t *items[CTX_DATASET_B];
    tensor_t *labels[CTX_DATASET_B];
    tensorArray_t itemsArr;
    tensorArray_t labelsArr;
    dataset_t dataset;
} valueDataset_t;

static tensor_t *makeOneValueTensor(float value) {
    size_t *dims = reserveMemory(sizeof(size_t));
    dims[0] = 1;
    size_t *order = reserveMemory(sizeof(size_t));
    setOrderOfDimsForNewTensor(1, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, dims, 1, order);

    tensor_t *t = initTensor(shape, quantizationInitFloat(), NULL);
    tensorFillFromFloatBuffer(t, &value, 1);
    return t;
}

static void makeValueDataset(valueDataset_t *v, size_t n, float base) {
    for (size_t i = 0; i < n; i++) {
        v->items[i] = makeOneValueTensor(base + (float)i);
        v->labels[i] = makeOneValueTensor(base + (float)i);
    }
    v->itemsArr = (tensorArray_t){.array = v->items, .size = n};
    v->labelsArr = (tensorArray_t){.array = v->labels, .size = n};
    v->dataset = (dataset_t){.items = &v->itemsArr, .labels = &v->labelsArr};
}

static void freeValueDataset(valueDataset_t *v) {
    for (size_t i = 0; i < v->itemsArr.size; i++) {
        freeTensor(v->items[i]);
        freeTensor(v->labels[i]);
    }
}

/* Fetches batch `index` of a batch-2 loader into out[0..3] as item, label,
 * item, label and frees what the fetch allocated. */
static void captureBatchOfTwo(dataLoader_t *dl, size_t index, float out[4]) {
    batch_t *batch = dl->getBatch(dl, index, NULL);
    for (size_t i = 0; i < 2; i++) {
        out[2 * i] = ((float *)batch->samples[i]->item->data)[0];
        out[2 * i + 1] = ((float *)batch->samples[i]->label->data)[0];
        freeSample(batch->samples[i]);
    }
    freeBatch(batch);
}

/* Two live loaders share one sample callback and differ only in ctx: fetches
 * interleaved between them each come from the loader's own dataset. */
void testTwoLoadersSharingOneSampleFnServeTheirOwnDataset(void) {
    valueDataset_t dsA;
    valueDataset_t dsB;
    makeValueDataset(&dsA, CTX_DATASET_A, 10.f);
    makeValueDataset(&dsB, CTX_DATASET_B, 20.f);
    dataLoader_t *loaderA =
        dataLoaderInit(npyDatasetSample, &dsA.dataset, CTX_DATASET_A, 2, NULL, NULL, false, true);
    dataLoader_t *loaderB =
        dataLoaderInit(npyDatasetSample, &dsB.dataset, CTX_DATASET_B, 2, NULL, NULL, false, true);

    float a0[4];
    float b0[4];
    float a1[4];
    float b2[4];
    captureBatchOfTwo(loaderA, 0, a0);
    captureBatchOfTwo(loaderB, 0, b0);
    captureBatchOfTwo(loaderA, 1, a1);
    captureBatchOfTwo(loaderB, 2, b2);
    size_t sizeA = loaderA->datasetSize;
    size_t sizeB = loaderB->datasetSize;

    freeDataLoader(loaderA);
    freeDataLoader(loaderB);
    freeValueDataset(&dsA);
    freeValueDataset(&dsB);

    const float expectedA0[4] = {10.f, 10.f, 11.f, 11.f};
    const float expectedB0[4] = {20.f, 20.f, 21.f, 21.f};
    const float expectedA1[4] = {12.f, 12.f, 13.f, 13.f};
    const float expectedB2[4] = {24.f, 24.f, 25.f, 25.f};
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(expectedA0, a0, 4);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(expectedB0, b0, 4);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(expectedA1, a1, 4);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(expectedB2, b2, 4);
    TEST_ASSERT_EQUAL_size_t(CTX_DATASET_A, sizeA);
    TEST_ASSERT_EQUAL_size_t(CTX_DATASET_B, sizeB);
}

static void *g_seenCtx;
static size_t g_sampleCalls;

static sample_t *ctxRecordingSample(size_t id, void *ctx) {
    (void)id;
    g_seenCtx = ctx;
    g_sampleCalls++;
    return reserveMemory(sizeof(sample_t));
}

/* The ctx a sample callback gets is the pointer handed to dataLoaderInit,
 * whatever it points to. */
void testSampleFnReceivesTheLoadersCtx(void) {
    int datasetMarker = 0;
    g_seenCtx = NULL;
    g_sampleCalls = 0;
    dataLoader_t *dl =
        dataLoaderInit(ctxRecordingSample, &datasetMarker, 2, 2, NULL, NULL, false, true);

    batch_t *batch = dl->getBatch(dl, 0, NULL);
    freeSample(batch->samples[0]);
    freeSample(batch->samples[1]);
    freeBatch(batch);
    freeDataLoader(dl);

    TEST_ASSERT_EQUAL_size_t(2, g_sampleCalls);
    TEST_ASSERT_EQUAL_PTR(&datasetMarker, g_seenCtx);
}

int main() {
    UNITY_BEGIN();
    RUN_TEST(testGetBatch);
    RUN_TEST(testGetBatch_NpyBackedDataset);
    RUN_TEST(testGetBatch_NpyBackedImageDatasetKeepsChw);
    RUN_TEST(testNpyLoadFlat_LoadsFullMultiDimTensor);
    RUN_TEST(testDataLoaderInitRejectsZeroBatchSize);
    RUN_TEST(testDataLoaderInitRejectsADatasetSizeWhoseIndexBytesOverflow);
    RUN_TEST(testDataLoaderShuffleIsFisherYatesFromTheIdentityUnderItsKey);
    RUN_TEST(testGetBatchServesTheOrderOfTheKeyedShuffle);
    RUN_TEST(testDataLoaderShuffleWithoutADrawNeedsNoKey);
    RUN_TEST(testDataLoaderShuffleWithoutAKeyExits);
    RUN_TEST(testTwoLoadersSharingOneSampleFnServeTheirOwnDataset);
    RUN_TEST(testSampleFnReceivesTheLoadersCtx);
    return UNITY_END();
}
