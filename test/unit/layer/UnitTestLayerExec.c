#define SOURCE_FILE "UNIT_TEST_LAYER_EXEC"

#include <stddef.h>
#include <stdint.h>

#include "DeathTest.h"
#include "LayerExec.h"
#include "Scratch.h"
#include "unity.h"

/* The expected keys come from the Python mirror, not from the C fold, with
 * the tag values spelled as numbers (FORWARD 4, BACKWARD 5). From the
 * repository root:
 *   uv run python -c "from examples._shared.keyed_rng import (fold,
 *   key_from_seed as kfs); k = kfs(0x1a7e); print([[hex(w) for w in x]
 *   for x in (k, fold(k, 4, 0), fold(k, 5, 0))])" */
#define LAYER_EXEC_TEST_SEED 0x1a7eu

void setUp(void) {}
void tearDown(void) {}

static void assertKey(uint32_t w0, uint32_t w1, rngKey_t key) {
    TEST_ASSERT_EQUAL_HEX32(w0, key.w[0]);
    TEST_ASSERT_EQUAL_HEX32(w1, key.w[1]);
}

/* A NULL context means the caller supplies no randomness: no phase key, and
 * the caller's storage is left alone. */
void testLayerExecPhaseKeyIsNullWithoutAContext(void) {
    rngKey_t storage = {{0xdeadbeefu, 0xdeadbeefu}};

    TEST_ASSERT_NULL(layerExecPhaseKey(NULL, RNG_TAG_FORWARD, &storage));
    TEST_ASSERT_NULL(layerExecPhaseKey(NULL, RNG_TAG_BACKWARD, &storage));
    assertKey(0xdeadbeefu, 0xdeadbeefu, storage);
}

/* The phase key is the layer key folded with (phase, 0), written into the
 * caller's storage; the returned pointer is that storage. */
void testLayerExecPhaseKeyFoldsTheForwardPhase(void) {
    layerExec_t exec = {.key = rngKeyFromSeed(LAYER_EXEC_TEST_SEED)};
    assertKey(0xd3d4190fu, 0x904c56a5u, exec.key);
    rngKey_t storage;

    const rngKey_t *phase = layerExecPhaseKey(&exec, RNG_TAG_FORWARD, &storage);

    TEST_ASSERT_EQUAL_PTR(&storage, phase);
    assertKey(0x94c78887u, 0x0ebfb008u, storage);
}

/* The backward folds its own phase from the same layer key, so the forward
 * and the backward of one layer never share a key. */
void testLayerExecPhaseKeyFoldsTheBackwardPhase(void) {
    layerExec_t exec = {.key = rngKeyFromSeed(LAYER_EXEC_TEST_SEED)};
    rngKey_t storage;

    const rngKey_t *phase = layerExecPhaseKey(&exec, RNG_TAG_BACKWARD, &storage);

    TEST_ASSERT_EQUAL_PTR(&storage, phase);
    assertKey(0xfc1567afu, 0xac9a7ff1u, storage);
}

/* The op key is the phase key folded with (OP, opIndex). Python, tags as
 * numbers (FORWARD 4, BACKWARD 5, OP 7):
 *   uv run python -c "from examples._shared.keyed_rng import (fold,
 *   key_from_seed as kfs); k = kfs(0x1a7e); print([[hex(w) for w in x]
 *   for x in (fold(fold(k, 4, 0), 7, 0), fold(fold(k, 5, 0), 7, 3))])" */
void testLayerExecOpKeyFoldsThePhaseThenTheOpIndex(void) {
    layerExec_t exec = {.key = rngKeyFromSeed(LAYER_EXEC_TEST_SEED)};
    rngKey_t storage;

    const rngKey_t *op = layerExecOpKey(&exec, RNG_TAG_FORWARD, 0u, &storage);
    TEST_ASSERT_EQUAL_PTR(&storage, op);
    assertKey(0x260d8a9du, 0x002d0794u, storage);

    op = layerExecOpKey(&exec, RNG_TAG_BACKWARD, 3u, &storage);
    TEST_ASSERT_EQUAL_PTR(&storage, op);
    assertKey(0x05fbab60u, 0x814d2f62u, storage);
}

void testLayerExecOpKeyIsNullWithoutAContext(void) {
    rngKey_t storage = {{0xdeadbeefu, 0xdeadbeefu}};

    TEST_ASSERT_NULL(layerExecOpKey(NULL, RNG_TAG_BACKWARD, 3u, &storage));
    assertKey(0xdeadbeefu, 0xdeadbeefu, storage);
}

/* A purpose stream is the stream of the phase key folded with (purpose, 0).
 * Python, tags as numbers (FORWARD 4, BACKWARD 5, CONVERT 12, DROPOUT_MASK 13,
 * DROPOUT_BRIDGE 14, SOFTMAX_SHIFT 15, NORM_DX 16, LOSS 17):
 *   uv run python -c "from examples._shared.keyed_rng import (fold, key_from_seed as kfs,
 *   open_stream as o); k = kfs(0x1a7e); print([hex(o(fold(fold(k, p, 0), t, 0))) for (p, t) in
 *   ((4, 12), (5, 12), (4, 13), (4, 14), (5, 14), (4, 15), (5, 16), (5, 17))])" */
void testLayerExecPurposeStreamOpensThePhaseKeyFoldedWithThePurpose(void) {
    static const struct {
        uint32_t phase;
        uint32_t purpose;
        uint32_t pythonState;
    } cases[] = {
        {RNG_TAG_FORWARD, RNG_TAG_CONVERT, 0x1ccf7b1cu},
        {RNG_TAG_BACKWARD, RNG_TAG_CONVERT, 0x143ac223u},
        {RNG_TAG_FORWARD, RNG_TAG_DROPOUT_MASK, 0x86a64e58u},
        {RNG_TAG_FORWARD, RNG_TAG_DROPOUT_BRIDGE, 0x25c63c10u},
        {RNG_TAG_BACKWARD, RNG_TAG_DROPOUT_BRIDGE, 0xa9448e71u},
        {RNG_TAG_FORWARD, RNG_TAG_SOFTMAX_SHIFT, 0xdfc1f67cu},
        {RNG_TAG_BACKWARD, RNG_TAG_NORM_DX, 0x8683620bu},
        {RNG_TAG_BACKWARD, RNG_TAG_LOSS, 0x7114be1fu},
    };
    layerExec_t exec = {.key = rngKeyFromSeed(LAYER_EXEC_TEST_SEED)};
    for (size_t c = 0; c < sizeof cases / sizeof cases[0]; c++) {
        rngStream_t storage;

        rngStream_t *stream =
            layerExecPurposeStream(&exec, cases[c].phase, cases[c].purpose, &storage);

        TEST_ASSERT_EQUAL_PTR(&storage, stream);
        TEST_ASSERT_EQUAL_HEX32(cases[c].pythonState, storage.state);
    }
}

void testLayerExecPurposeStreamIsNullWithoutAContext(void) {
    rngStream_t storage = {.state = 0xdeadbeefu};

    TEST_ASSERT_NULL(layerExecPurposeStream(NULL, RNG_TAG_BACKWARD, RNG_TAG_LOSS, &storage));
    TEST_ASSERT_EQUAL_HEX32(0xdeadbeefu, storage.state);
}

/* The context of a call's layer i is the call key folded with (LAYER, i); the
 * loss is layer n. Expected words from the Python mirror (LAYER spelled 3):
 *   uv run python -c "from examples._shared.keyed_rng import (fold,
 *   key_from_seed as kfs); print([hex(w) for w in fold(kfs(0x1a7e), 3, 2)])" */
void testLayerExecForLayerFoldsTheLayerIndex(void) {
    const rngKey_t callKey = rngKeyFromSeed(LAYER_EXEC_TEST_SEED);
    /* Stale storage from an earlier scratch-only call: every field is rewritten. */
    odtScratch_t stale;
    layerExec_t storage = {.keyless = true, .scratch = &stale};

    const layerExec_t *exec = layerExecForLayer(&callKey, 2u, NULL, &storage);

    TEST_ASSERT_EQUAL_PTR(&storage, exec);
    assertKey(0x322854b6u, 0x8b4d9779u, storage.key);
    rngKey_t phase;
    TEST_ASSERT_NOT_NULL(layerExecPhaseKey(exec, RNG_TAG_FORWARD, &phase));
    TEST_ASSERT_NULL(layerExecScratch(exec));
}

/* Without a call key and a region no layer gets a context, and the storage is left alone. */
void testExecForLayerIsNullWithoutKeyAndScratch(void) {
    layerExec_t storage = {.key = {{0xdeadbeefu, 0xdeadbeefu}}};

    TEST_ASSERT_NULL(layerExecForLayer(NULL, 2u, NULL, &storage));
    assertKey(0xdeadbeefu, 0xdeadbeefu, storage.key);
    TEST_ASSERT_NULL(layerExecScratch(NULL));
}

/* A region without a call key (an eval) still gives the layer a context, but one that draws
 * nothing: every key and stream accessor answers NULL, as for no context at all. */
void testScratchOnlyExecHasNoKeys(void) {
    odtScratch_t region;
    layerExec_t storage;

    const layerExec_t *exec = layerExecForLayer(NULL, 3u, &region, &storage);

    TEST_ASSERT_EQUAL_PTR(&storage, exec);
    TEST_ASSERT_EQUAL_PTR(&region, layerExecScratch(exec));
    rngKey_t key;
    rngStream_t stream;
    TEST_ASSERT_NULL(layerExecPhaseKey(exec, RNG_TAG_FORWARD, &key));
    TEST_ASSERT_NULL(layerExecOpKey(exec, RNG_TAG_BACKWARD, 0u, &key));
    TEST_ASSERT_NULL(layerExecPurposeStream(exec, RNG_TAG_BACKWARD, RNG_TAG_LOSS, &stream));
}

/* A {.key = k} literal stays keyed when it also carries a region: the region adds no fold, so
 * the op key is the one of the same literal without it. */
void testZeroInitKeyedExecKeepsItsKey(void) {
    odtScratch_t region;
    const layerExec_t plain = {.key = rngKeyFromSeed(LAYER_EXEC_TEST_SEED)};
    const layerExec_t withRegion = {.key = rngKeyFromSeed(LAYER_EXEC_TEST_SEED),
                                    .scratch = &region};
    rngKey_t expected;
    rngKey_t got;

    TEST_ASSERT_NOT_NULL(layerExecOpKey(&plain, RNG_TAG_BACKWARD, 3u, &expected));
    TEST_ASSERT_NOT_NULL(layerExecOpKey(&withRegion, RNG_TAG_BACKWARD, 3u, &got));
    assertKey(expected.w[0], expected.w[1], got);
    TEST_ASSERT_EQUAL_PTR(&region, layerExecScratch(&withRegion));

    const rngKey_t callKey = rngKeyFromSeed(LAYER_EXEC_TEST_SEED);
    layerExec_t storage;
    const layerExec_t *exec = layerExecForLayer(&callKey, 2u, &region, &storage);
    TEST_ASSERT_EQUAL_PTR(&region, layerExecScratch(exec));
    TEST_ASSERT_NOT_NULL(layerExecOpKey(exec, RNG_TAG_BACKWARD, 3u, &got));
}

#if SIZE_MAX > UINT32_MAX
static void forLayerPastUint32Max(void) {
    const rngKey_t callKey = rngKeyFromSeed(LAYER_EXEC_TEST_SEED);
    layerExec_t storage;
    (void)layerExecForLayer(&callKey, (size_t)UINT32_MAX + 1u, NULL, &storage);
}

/* rngFold's index is 32 bits wide: the last index still folds, the next one
 * stops the program instead of reusing layer 0's key. */
void testLayerExecForLayerExitsAboveUint32Max(void) {
    const rngKey_t callKey = rngKeyFromSeed(LAYER_EXEC_TEST_SEED);
    layerExec_t storage;
    TEST_ASSERT_NOT_NULL(layerExecForLayer(&callKey, (size_t)UINT32_MAX, NULL, &storage));
    ASSERT_EXITS_WITH_OUTPUT(1, "layerExecForLayer: layer index exceeds UINT32_MAX",
                             forLayerPastUint32Max());
}
#endif

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(testLayerExecPhaseKeyIsNullWithoutAContext);
    RUN_TEST(testLayerExecPhaseKeyFoldsTheForwardPhase);
    RUN_TEST(testLayerExecPhaseKeyFoldsTheBackwardPhase);
    RUN_TEST(testLayerExecOpKeyFoldsThePhaseThenTheOpIndex);
    RUN_TEST(testLayerExecOpKeyIsNullWithoutAContext);
    RUN_TEST(testLayerExecPurposeStreamOpensThePhaseKeyFoldedWithThePurpose);
    RUN_TEST(testLayerExecPurposeStreamIsNullWithoutAContext);
    RUN_TEST(testLayerExecForLayerFoldsTheLayerIndex);
    RUN_TEST(testExecForLayerIsNullWithoutKeyAndScratch);
    RUN_TEST(testScratchOnlyExecHasNoKeys);
    RUN_TEST(testZeroInitKeyedExecKeepsItsKey);
#if SIZE_MAX > UINT32_MAX
    RUN_TEST(testLayerExecForLayerExitsAboveUint32Max);
#endif
    return UNITY_END();
}
