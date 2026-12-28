#define SOURCE_FILE "UNIT_TEST_NPY_LOADER_API"

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include "DeathTest.h"
#include "NPYLoader.h"
#include "NPYLoaderApi.h"
#include "StorageApi.h"
#include "Tensor.h"
#include "TensorApi.h"
#include "expected_npy_normalize.h"
#include "unity.h"

#define NPY_TEST_ALARM_SECONDS 5u

void setUp(void) {}
void tearDown(void) {}

static void writeRaw(const uint8_t *bytes, size_t n) {
    FILE *f = fopen(NPY_FIXTURE_PATH, "wb");
    TEST_ASSERT_NOT_NULL(f);
    TEST_ASSERT_EQUAL_size_t(n, fwrite(bytes, 1, n, f));
    TEST_ASSERT_EQUAL_INT(0, fclose(f));
}

/* declaredLen is written as-is while strlen(dict) bytes of dict follow, so a
 * test can declare a header length the file does not hold. */
static void writeNpy(uint8_t major, uint8_t minor, uint32_t declaredLen, const char *dict,
                     const void *payload, size_t payloadBytes) {
    FILE *f = fopen(NPY_FIXTURE_PATH, "wb");
    TEST_ASSERT_NOT_NULL(f);
    const uint8_t preamble[12] = {0x93,
                                  'N',
                                  'U',
                                  'M',
                                  'P',
                                  'Y',
                                  major,
                                  minor,
                                  (uint8_t)(declaredLen & 0xFFu),
                                  (uint8_t)((declaredLen >> 8) & 0xFFu),
                                  (uint8_t)((declaredLen >> 16) & 0xFFu),
                                  (uint8_t)((declaredLen >> 24) & 0xFFu)};
    size_t preambleBytes = (major == 1) ? 10u : 12u;
    TEST_ASSERT_EQUAL_size_t(preambleBytes, fwrite(preamble, 1, preambleBytes, f));
    size_t dictBytes = strlen(dict);
    TEST_ASSERT_EQUAL_size_t(dictBytes, fwrite(dict, 1, dictBytes, f));
    if (payloadBytes > 0) {
        TEST_ASSERT_EQUAL_size_t(payloadBytes, fwrite(payload, 1, payloadBytes, f));
    }
    TEST_ASSERT_EQUAL_INT(0, fclose(f));
}

/* Every death test loads through these so a parser that spins dies by SIGALRM
 * instead of hanging ctest. Only ever called inside a forked death-test child. */
static void loadUnderAlarm(void) {
    alarm(NPY_TEST_ALARM_SECONDS);
    (void)npyLoad(NPY_FIXTURE_PATH);
}

static void loadFlatUnderAlarm(void) {
    alarm(NPY_TEST_ALARM_SECONDS);
    (void)npyLoadFlat(NPY_FIXTURE_PATH);
}

static const char *const V2_DICT = "{'descr': '<f4', 'fortran_order': False, 'shape': (2, 3), }";
static const float SIX_FLOATS[6] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};

void testNpyRejectsBadMagic(void) {
    const uint8_t bytes[16] = {'N', 'O', 'T', 'N', 'P', 'Y', 1, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    writeRaw(bytes, sizeof(bytes));
    ASSERT_EXITS_WITH_OUTPUT(1, "is not a .npy file", loadUnderAlarm());
}

void testNpyRejectsUnsupportedVersion(void) {
    writeNpy(4, 0, (uint32_t)strlen(V2_DICT), V2_DICT, SIX_FLOATS, sizeof(SIX_FLOATS));
    ASSERT_EXITS_WITH_OUTPUT(1, "unsupported .npy version 4.0", loadUnderAlarm());
    ASSERT_EXITS_WITH_OUTPUT(1, "unsupported .npy version 4.0", loadFlatUnderAlarm());
}

void testNpyRejectsTruncatedPreamble(void) {
    const uint8_t bytes[9] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0, 0x40};
    writeRaw(bytes, sizeof(bytes));
    ASSERT_EXITS_WITH_OUTPUT(1, "truncated preamble", loadUnderAlarm());
}

void testNpyRejectsHeaderLengthAboveCap(void) {
    /* The padded dict is a valid header of exactly 10001 bytes and the payload
     * follows, so only the cap stands between this file and a clean load. */
    static char padded[10002];
    size_t dictBytes = strlen(V2_DICT);
    memcpy(padded, V2_DICT, dictBytes);
    memset(padded + dictBytes, ' ', 10000u - dictBytes);
    padded[10000] = '\n';
    padded[10001] = '\0';
    writeNpy(2, 0, 10001u, padded, SIX_FLOATS, sizeof(SIX_FLOATS));
    ASSERT_EXITS_WITH_OUTPUT(1, "exceeds the 10000-byte cap", loadUnderAlarm());
}

void testNpyRejectsHeaderLengthBeyondFile(void) {
    writeNpy(2, 0, 5000u, V2_DICT, NULL, 0);
    ASSERT_EXITS_WITH_OUTPUT(1, "runs past the end of the file", loadUnderAlarm());
    ASSERT_EXITS_WITH_OUTPUT(1, "runs past the end of the file", loadFlatUnderAlarm());
}

void testNpyLoadsV2Header(void) {
    writeNpy(2, 0, (uint32_t)strlen(V2_DICT), V2_DICT, SIX_FLOATS, sizeof(SIX_FLOATS));

    tensorArray_t *arr = npyLoad(NPY_FIXTURE_PATH);
    size_t capturedSize = arr->size;
    float captured[6] = {0};
    memcpy(&captured[0], arr->array[0]->data, 3 * sizeof(float));
    memcpy(&captured[3], arr->array[1]->data, 3 * sizeof(float));

    freeTensorArray(arr);

    TEST_ASSERT_EQUAL_size_t(2, capturedSize);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(SIX_FLOATS, captured, 6);
}

static void writeDict(const char *dict, const void *payload, size_t payloadBytes) {
    writeNpy(1, 0, (uint32_t)strlen(dict), dict, payload, payloadBytes);
}

void testNpyRejectsMissingShapeKey(void) {
    writeDict("{'descr': '<f4', 'fortran_order': False, }", SIX_FLOATS, sizeof(SIX_FLOATS));
    ASSERT_EXITS_WITH_OUTPUT(1, "no 'shape' key", loadUnderAlarm());
    ASSERT_EXITS_WITH_OUTPUT(1, "no 'shape' key", loadFlatUnderAlarm());
}

void testNpyRejectsMissingDescrKey(void) {
    writeDict("{'fortran_order': False, 'shape': (2, 3), }", SIX_FLOATS, sizeof(SIX_FLOATS));
    ASSERT_EXITS_WITH_OUTPUT(1, "no 'descr' key", loadUnderAlarm());
    ASSERT_EXITS_WITH_OUTPUT(1, "no 'descr' key", loadFlatUnderAlarm());
}

void testNpyRejectsMissingFortranOrderKey(void) {
    writeDict("{'descr': '<f4', 'shape': (2, 3), }", SIX_FLOATS, sizeof(SIX_FLOATS));
    ASSERT_EXITS_WITH_OUTPUT(1, "no 'fortran_order' key", loadUnderAlarm());
}

void testNpyRejectsKeyWithoutColon(void) {
    writeDict("{'descr': '<f4', 'fortran_order': False, 'shape' (2, 3), }", SIX_FLOATS,
              sizeof(SIX_FLOATS));
    ASSERT_EXITS_WITH_OUTPUT(1, "no ':' after 'shape'", loadUnderAlarm());
}

void testNpyRejectsUnsupportedDtype(void) {
    writeDict("{'descr': '<f8', 'fortran_order': False, 'shape': (3,), }", SIX_FLOATS,
              sizeof(SIX_FLOATS));
    ASSERT_EXITS_WITH_OUTPUT(1, "unsupported dtype (only '<f4', '<i4' and '|u1' are supported)",
                             loadUnderAlarm());
    ASSERT_EXITS_WITH_OUTPUT(1, "unsupported dtype (only '<f4', '<i4' and '|u1' are supported)",
                             loadFlatUnderAlarm());
}

void testNpyRejectsFortranOrder(void) {
    writeDict("{'descr': '<f4', 'fortran_order': True, 'shape': (2, 3), }", SIX_FLOATS,
              sizeof(SIX_FLOATS));
    ASSERT_EXITS_WITH_OUTPUT(1, "fortran_order True", loadUnderAlarm());
    ASSERT_EXITS_WITH_OUTPUT(1, "fortran_order True", loadFlatUnderAlarm());

    writeDict("{'descr': '<f4', 'fortran_order': 0, 'shape': (2, 3), }", SIX_FLOATS,
              sizeof(SIX_FLOATS));
    ASSERT_EXITS_WITH_OUTPUT(1, "fortran_order must be False", loadUnderAlarm());

    writeDict("{'descr': '<f4', 'fortran_order': Falsey, 'shape': (2, 3), }", SIX_FLOATS,
              sizeof(SIX_FLOATS));
    ASSERT_EXITS_WITH_OUTPUT(1, "fortran_order must be False", loadUnderAlarm());
}

void testNpyRejectsBadShapeChar(void) {
    writeDict("{'descr': '<f4', 'fortran_order': False, 'shape': (3, x), }", SIX_FLOATS,
              sizeof(SIX_FLOATS));
    ASSERT_EXITS_WITH_OUTPUT(1, "malformed shape tuple", loadUnderAlarm());
    ASSERT_EXITS_WITH_OUTPUT(1, "malformed shape tuple", loadFlatUnderAlarm());

    writeDict("{'descr': '<f4', 'fortran_order': False, 'shape': [6), }", SIX_FLOATS,
              sizeof(SIX_FLOATS));
    ASSERT_EXITS_WITH_OUTPUT(1, "malformed shape tuple", loadUnderAlarm());
}

void testNpyRejectsMisplacedShapeCommas(void) {
    writeDict("{'descr': '<f4', 'fortran_order': False, 'shape': (2,, 3), }", SIX_FLOATS,
              sizeof(SIX_FLOATS));
    ASSERT_EXITS_WITH_OUTPUT(1, "malformed shape tuple", loadUnderAlarm());

    writeDict("{'descr': '<f4', 'fortran_order': False, 'shape': (, 6), }", SIX_FLOATS,
              sizeof(SIX_FLOATS));
    ASSERT_EXITS_WITH_OUTPUT(1, "malformed shape tuple", loadUnderAlarm());

    writeDict("{'descr': '<f4', 'fortran_order': False, 'shape': (2 3), }", SIX_FLOATS,
              sizeof(SIX_FLOATS));
    ASSERT_EXITS_WITH_OUTPUT(1, "malformed shape tuple", loadUnderAlarm());
}

void testNpyRejectsUnclosedShape(void) {
    writeDict("{'descr': '<f4', 'fortran_order': False, 'shape': (3, 4", SIX_FLOATS,
              sizeof(SIX_FLOATS));
    ASSERT_EXITS_WITH_OUTPUT(1, "malformed shape tuple", loadUnderAlarm());
    ASSERT_EXITS_WITH_OUTPUT(1, "malformed shape tuple", loadFlatUnderAlarm());
}

void testNpyRejectsDimensionOverflow(void) {
    writeDict("{'descr': '<f4', 'fortran_order': False, 'shape': (99999999999999999999, 1), }",
              SIX_FLOATS, sizeof(SIX_FLOATS));
    ASSERT_EXITS_WITH_OUTPUT(1, "shape dimension overflows", loadUnderAlarm());
    ASSERT_EXITS_WITH_OUTPUT(1, "shape dimension overflows", loadFlatUnderAlarm());
}

void testNpyRejectsTooManyDims(void) {
    static char dict[256];
    size_t n = 0;
    const char *head = "{'descr': '<f4', 'fortran_order': False, 'shape': (";
    memcpy(dict, head, strlen(head));
    n += strlen(head);
    for (size_t i = 0; i < 33; i++) {
        memcpy(dict + n, "1, ", 3);
        n += 3;
    }
    memcpy(dict + n, "), }", 5);
    writeDict(dict, SIX_FLOATS, sizeof(float));
    ASSERT_EXITS_WITH_OUTPUT(1, "more than 32 dimensions", loadUnderAlarm());
    ASSERT_EXITS_WITH_OUTPUT(1, "more than 32 dimensions", loadFlatUnderAlarm());
}

static void assertShapeSpellingLoads(const char *dict, size_t expectedSamples) {
    writeDict(dict, SIX_FLOATS, sizeof(SIX_FLOATS));

    tensor_t *flat = npyLoadFlat(NPY_FIXTURE_PATH);
    size_t flatElements = calcNumberOfElementsByTensor(flat);
    float flatCaptured[6] = {0};
    memcpy(flatCaptured, flat->data, sizeof(flatCaptured));
    freeTensor(flat);
    TEST_ASSERT_EQUAL_size_t(6, flatElements);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(SIX_FLOATS, flatCaptured, 6);

    tensorArray_t *arr = npyLoad(NPY_FIXTURE_PATH);
    size_t samples = arr->size;
    freeTensorArray(arr);
    TEST_ASSERT_EQUAL_size_t(expectedSamples, samples);
}

void testNpyParsesShapeSpellings(void) {
    assertShapeSpellingLoads("{'descr': '<f4', 'fortran_order': False, 'shape': (2, 3), }", 2);
    assertShapeSpellingLoads("{'descr': '<f4', 'fortran_order': False, 'shape': (2,3,), }", 2);
    assertShapeSpellingLoads("{'descr': '<f4', 'fortran_order': False, 'shape': (6,), }", 6);
}

void testNpyLoadRejectsZeroDimShape(void) {
    writeDict("{'descr': '<f4', 'fortran_order': False, 'shape': (), }", SIX_FLOATS, sizeof(float));
    ASSERT_EXITS_WITH_OUTPUT(1, "leading sample dimension", loadUnderAlarm());
}

void testNpyRejectsZeroSamples(void) {
    writeDict("{'descr': '<f4', 'fortran_order': False, 'shape': (0, 4), }", NULL, 0);
    ASSERT_EXITS_WITH_OUTPUT(1, "has zero samples", loadUnderAlarm());
    ASSERT_EXITS_WITH_OUTPUT(1, "has zero elements", loadFlatUnderAlarm());

    writeDict("{'descr': '<f4', 'fortran_order': False, 'shape': (0,), }", NULL, 0);
    ASSERT_EXITS_WITH_OUTPUT(1, "has zero samples", loadUnderAlarm());
    ASSERT_EXITS_WITH_OUTPUT(1, "has zero elements", loadFlatUnderAlarm());
}

/* The 64-bit literals below would stop at "shape dimension overflows size_t" on a
 * 32-bit size_t and miss their substring. */
#if SIZE_MAX > UINT32_MAX
void testNpyRejectsZeroElementRow(void) {
    /* 2^61 samples of zero elements: without the elements check the tensor_t *
     * array reservation is 2^61 * 8 bytes, which wraps to 0. */
    writeDict("{'descr': '<f4', 'fortran_order': False, 'shape': (2305843009213693952, 0), }", NULL,
              0);
    ASSERT_EXITS_WITH_OUTPUT(1, "has zero elements", loadUnderAlarm());
}

void testNpyRejectsElementCountOverflow(void) {
    writeDict("{'descr': '<i4', 'fortran_order': False, 'shape': (4611686018427387905, 4), }",
              SIX_FLOATS, sizeof(float));
    ASSERT_EXITS_WITH_OUTPUT(1, "element count of the shape overflows", loadUnderAlarm());
    ASSERT_EXITS_WITH_OUTPUT(1, "element count of the shape overflows", loadFlatUnderAlarm());
}

void testNpyRejectsPayloadSizeOverflow(void) {
    /* 2^62 + 1 elements fit size_t; times 4 bytes they do not. */
    writeDict("{'descr': '<i4', 'fortran_order': False, 'shape': (4611686018427387905,), }",
              SIX_FLOATS, sizeof(float));
    ASSERT_EXITS_WITH_OUTPUT(1, "payload size of the shape overflows", loadUnderAlarm());
    ASSERT_EXITS_WITH_OUTPUT(1, "payload size of the shape overflows", loadFlatUnderAlarm());
}

void testNpyRejectsPayloadShorterThanShape(void) {
    writeDict("{'descr': '<i4', 'fortran_order': False, 'shape': (2305843009213693953,), }",
              SIX_FLOATS, sizeof(float));
    ASSERT_EXITS_WITH_OUTPUT(1, "shape needs", loadUnderAlarm());
    ASSERT_EXITS_WITH_OUTPUT(1, "shape needs", loadFlatUnderAlarm());
}
#endif

void testNpyRejectsTrailingBytes(void) {
    writeDict("{'descr': '<f4', 'fortran_order': False, 'shape': (2,), }", SIX_FLOATS,
              3 * sizeof(float));
    ASSERT_EXITS_WITH_OUTPUT(1, "shape needs", loadUnderAlarm());
    ASSERT_EXITS_WITH_OUTPUT(1, "shape needs", loadFlatUnderAlarm());
}

/* numpy parses the header with ast.literal_eval, where the last duplicate key
 * wins; a first-match parse would read this file as C-order while numpy reads
 * it as Fortran-order, i.e. silently transposed. */
void testNpyRejectsDuplicateFortranOrderKey(void) {
    writeDict("{'descr': '<f4', 'fortran_order': False, 'shape': (2, 3), 'fortran_order': True, }",
              SIX_FLOATS, sizeof(SIX_FLOATS));
    ASSERT_EXITS_WITH_OUTPUT(1, "duplicate 'fortran_order' key", loadUnderAlarm());
    ASSERT_EXITS_WITH_OUTPUT(1, "duplicate 'fortran_order' key", loadFlatUnderAlarm());
}

void testNpyRejectsDuplicateDescrKey(void) {
    writeDict("{'descr': '<f4', 'fortran_order': False, 'shape': (2, 3), 'descr': '<i4', }",
              SIX_FLOATS, sizeof(SIX_FLOATS));
    ASSERT_EXITS_WITH_OUTPUT(1, "duplicate 'descr' key", loadUnderAlarm());
    ASSERT_EXITS_WITH_OUTPUT(1, "duplicate 'descr' key", loadFlatUnderAlarm());
}

void testNpyRejectsDuplicateShapeKey(void) {
    writeDict("{'descr': '<f4', 'fortran_order': False, 'shape': (2, 3), 'shape': (3, 2), }",
              SIX_FLOATS, sizeof(SIX_FLOATS));
    ASSERT_EXITS_WITH_OUTPUT(1, "duplicate 'shape' key", loadUnderAlarm());
    ASSERT_EXITS_WITH_OUTPUT(1, "duplicate 'shape' key", loadFlatUnderAlarm());
}

/* proxy_x.npy is written by np.save (space padding, trailing newline), so the
 * duplicate-key check also runs on a real numpy header, not only crafted ones. */
void testNpyLoadsNumpyWrittenHeader(void) {
    tensor_t *flat = npyLoadFlat(NPY_NUMPY_WRITTEN_PATH);
    size_t elements = calcNumberOfElementsByTensor(flat);
    freeTensor(flat);
    TEST_ASSERT_EQUAL_size_t(8, elements);

    tensorArray_t *arr = npyLoad(NPY_NUMPY_WRITTEN_PATH);
    size_t samples = arr->size;
    freeTensorArray(arr);
    TEST_ASSERT_EQUAL_size_t(4, samples);
}

/* npyDatasetSample is the getSampleFn_t over a dataset_t ctx: a loader built on
 * it serves exactly what npyGetSample serves. */
void testNpyDatasetSampleMatchesNpyGetSample(void) {
    dataset_t ds = {.items = npyLoad(NPY_NUMPY_WRITTEN_PATH),
                    .labels = npyLoad(NPY_NUMPY_WRITTEN_PATH)};
    size_t n = ds.items->size;
    bool sameItem[4];
    bool sameLabel[4];
    for (size_t i = 0; i < n; i++) {
        sample_t *viaCtx = npyDatasetSample(i, &ds);
        sample_t *direct = npyGetSample(&ds, i);
        sameItem[i] = viaCtx->item == direct->item;
        sameLabel[i] = viaCtx->label == direct->label;
        freeReservedMemory(viaCtx);
        freeReservedMemory(direct);
    }
    freeTensorArray(ds.items);
    freeTensorArray(ds.labels);

    TEST_ASSERT_EQUAL_size_t(4, n);
    for (size_t i = 0; i < n; i++) {
        TEST_ASSERT_TRUE(sameItem[i]);
        TEST_ASSERT_TRUE(sameLabel[i]);
    }
}

void testNpyLoadFlatAcceptsScalar(void) {
    writeDict("{'descr': '<f4', 'fortran_order': False, 'shape': (), }", SIX_FLOATS, sizeof(float));

    tensor_t *flat = npyLoadFlat(NPY_FIXTURE_PATH);
    size_t elements = calcNumberOfElementsByTensor(flat);
    float value = ((float *)flat->data)[0];
    freeTensor(flat);

    TEST_ASSERT_EQUAL_size_t(1, elements);
    TEST_ASSERT_EQUAL_FLOAT(SIX_FLOATS[0], value);
}

#define U8_COUNTING_PATH NPY_U8_FIXTURE_DIR "/u8_counting.npy"
#define U8_COUNTING_SHORT_PATH NPY_U8_FIXTURE_DIR "/u8_counting_short.npy"
#define U8_NORMALIZE_PATH NPY_U8_FIXTURE_DIR "/u8_normalize.npy"

void testNpyReadHeaderAcceptsUint8Descr(void) {
    FILE *f = fopen(U8_COUNTING_PATH, "rb");
    TEST_ASSERT_NOT_NULL(f);
    npyHeader_t header;
    npyReadHeader(f, U8_COUNTING_PATH, &header);
    TEST_ASSERT_EQUAL_INT(0, fclose(f));

    TEST_ASSERT_EQUAL_INT(UINT_8, header.dtype);
    TEST_ASSERT_EQUAL_size_t(24, header.numberOfElements);
    TEST_ASSERT_EQUAL_size_t(header.numberOfElements, header.payloadBytes);
}

void testNpyLoadWidensUint8ToFloat32(void) {
    float expected[24];
    for (size_t i = 0; i < 24; i++) {
        expected[i] = (float)i;
    }

    tensorArray_t *arr = npyLoad(U8_COUNTING_PATH);
    size_t samples = arr->size;
    qtype_t qtypes[2] = {arr->array[0]->quantization->type, arr->array[1]->quantization->type};
    size_t dims[3] = {arr->array[1]->shape->dimensions[0], arr->array[1]->shape->dimensions[1],
                      arr->array[1]->shape->dimensions[2]};
    size_t rank = arr->array[1]->shape->numberOfDimensions;
    float captured[24];
    memcpy(&captured[0], arr->array[0]->data, 12 * sizeof(float));
    memcpy(&captured[12], arr->array[1]->data, 12 * sizeof(float));
    freeTensorArray(arr);

    TEST_ASSERT_EQUAL_size_t(2, samples);
    TEST_ASSERT_EQUAL_INT(FLOAT32, qtypes[0]);
    TEST_ASSERT_EQUAL_INT(FLOAT32, qtypes[1]);
    TEST_ASSERT_EQUAL_size_t(3, rank);
    TEST_ASSERT_EQUAL_size_t(3, dims[0]);
    TEST_ASSERT_EQUAL_size_t(2, dims[1]);
    TEST_ASSERT_EQUAL_size_t(2, dims[2]);
    TEST_ASSERT_EQUAL_MEMORY(expected, captured, sizeof(expected));

    tensor_t *flat = npyLoadFlat(U8_COUNTING_PATH);
    qtype_t flatQtype = flat->quantization->type;
    size_t flatElements = calcNumberOfElementsByTensor(flat);
    float flatCaptured[24];
    memcpy(flatCaptured, flat->data, sizeof(flatCaptured));
    freeTensor(flat);

    TEST_ASSERT_EQUAL_INT(FLOAT32, flatQtype);
    TEST_ASSERT_EQUAL_size_t(24, flatElements);
    TEST_ASSERT_EQUAL_MEMORY(expected, flatCaptured, sizeof(expected));
}

static void loadU8ShortUnderAlarm(void) {
    alarm(NPY_TEST_ALARM_SECONDS);
    (void)npyLoad(U8_COUNTING_SHORT_PATH);
}

/* The exact byte count pins the 1-byte element size: a 4-byte assumption would
 * still fail, but with "shape needs 96". */
void testNpyRejectsUint8PayloadOneByteShort(void) {
    ASSERT_EXITS_WITH_OUTPUT(1, "payload is 23 bytes, shape needs 24", loadU8ShortUnderAlarm());
}

/* Every byte value in every channel, ImageNet mean/std: C and the PyTorch twin must
 * read the same image files as the same floats, so the comparison is bitwise. */
void testNpyNormalizeChannelsIsBitIdenticalToTorchvision(void) {
    tensorArray_t *items = npyLoad(U8_NORMALIZE_PATH);
    TEST_ASSERT_EQUAL_size_t(NORM_SAMPLES, items->size);

    npyNormalizeChannels(items, NORM_DIVISOR, NORM_MEAN, NORM_STD, NORM_CHANNELS);

    static float captured[sizeof(NORM_EXPECTED) / sizeof(NORM_EXPECTED[0])];
    for (size_t s = 0; s < NORM_SAMPLES; s++) {
        memcpy(&captured[s * NORM_ELEMENTS_PER_SAMPLE], items->array[s]->data,
               NORM_ELEMENTS_PER_SAMPLE * sizeof(float));
    }
    freeTensorArray(items);

    TEST_ASSERT_EQUAL_MEMORY(NORM_EXPECTED, captured, sizeof(NORM_EXPECTED));
}

static void normalizeWithFourChannels(void) {
    tensorArray_t *items = npyLoad(U8_NORMALIZE_PATH);
    const float mean[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float std[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    npyNormalizeChannels(items, 255.0f, mean, std, 4);
}

void testNpyNormalizeChannelsRejectsChannelMismatch(void) {
    ASSERT_EXITS_WITH_OUTPUT(1, "npyNormalizeChannels: sample 0 has 3 channels, expected 4",
                             normalizeWithFourChannels());
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(testNpyRejectsBadMagic);
    RUN_TEST(testNpyRejectsUnsupportedVersion);
    RUN_TEST(testNpyRejectsTruncatedPreamble);
    RUN_TEST(testNpyRejectsHeaderLengthAboveCap);
    RUN_TEST(testNpyRejectsHeaderLengthBeyondFile);
    RUN_TEST(testNpyLoadsV2Header);
    RUN_TEST(testNpyRejectsMissingShapeKey);
    RUN_TEST(testNpyRejectsMissingDescrKey);
    RUN_TEST(testNpyRejectsMissingFortranOrderKey);
    RUN_TEST(testNpyRejectsKeyWithoutColon);
    RUN_TEST(testNpyRejectsUnsupportedDtype);
    RUN_TEST(testNpyRejectsFortranOrder);
    RUN_TEST(testNpyRejectsBadShapeChar);
    RUN_TEST(testNpyRejectsMisplacedShapeCommas);
    RUN_TEST(testNpyRejectsUnclosedShape);
    RUN_TEST(testNpyRejectsDimensionOverflow);
    RUN_TEST(testNpyRejectsTooManyDims);
    RUN_TEST(testNpyParsesShapeSpellings);
    RUN_TEST(testNpyLoadRejectsZeroDimShape);
    RUN_TEST(testNpyRejectsZeroSamples);
#if SIZE_MAX > UINT32_MAX
    RUN_TEST(testNpyRejectsZeroElementRow);
    RUN_TEST(testNpyRejectsElementCountOverflow);
    RUN_TEST(testNpyRejectsPayloadSizeOverflow);
    RUN_TEST(testNpyRejectsPayloadShorterThanShape);
#endif
    RUN_TEST(testNpyRejectsTrailingBytes);
    RUN_TEST(testNpyLoadFlatAcceptsScalar);
    RUN_TEST(testNpyRejectsDuplicateFortranOrderKey);
    RUN_TEST(testNpyRejectsDuplicateDescrKey);
    RUN_TEST(testNpyRejectsDuplicateShapeKey);
    RUN_TEST(testNpyLoadsNumpyWrittenHeader);
    RUN_TEST(testNpyDatasetSampleMatchesNpyGetSample);
    RUN_TEST(testNpyReadHeaderAcceptsUint8Descr);
    RUN_TEST(testNpyLoadWidensUint8ToFloat32);
    RUN_TEST(testNpyRejectsUint8PayloadOneByteShort);
    RUN_TEST(testNpyNormalizeChannelsIsBitIdenticalToTorchvision);
    RUN_TEST(testNpyNormalizeChannelsRejectsChannelMismatch);
    return UNITY_END();
}
