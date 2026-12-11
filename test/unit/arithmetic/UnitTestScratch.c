#define SOURCE_FILE "SCRATCH-UTEST"

#include <stdint.h>

#include "AsanDeath.h"
#include "DeathTest.h"
#include "Scratch.h"
#include "unity.h"

void setUp(void) {}
void tearDown(void) {}

void testScratchTakeRoundsToAlignAndTracksPeak(void) {
    _Alignas(ODT_SCRATCH_ALIGN) uint8_t buf[32];
    odtScratch_t s;
    odtScratchInit(&s, buf, sizeof buf);

    uint8_t *first = odtScratchTake(&s, 5, "first");
    size_t mark = odtScratchMark(&s);
    uint8_t *second = odtScratchTake(&s, 4, "second");
    odtScratchRelease(&s, mark);

    TEST_ASSERT_EQUAL_PTR(buf, first);
    TEST_ASSERT_EQUAL_PTR(buf + 8, second);
    TEST_ASSERT_EQUAL_size_t(8, s.top);
    TEST_ASSERT_EQUAL_size_t(16, s.peak);
}

/* The caller owns the bytes: after deinit it may use them for anything. Under ASan the write
 * below lands on bytes the release re-poisoned, so it fails there without the deinit. */
void testScratchDeinitHandsTheWholeBlockBackToTheCaller(void) {
    _Alignas(ODT_SCRATCH_ALIGN) uint8_t buf[32];
    odtScratch_t s;
    odtScratchInit(&s, buf, sizeof buf);
    size_t mark = odtScratchMark(&s);
    (void)odtScratchTake(&s, 12, "probe-op");
    odtScratchRelease(&s, mark);
    odtScratchDeinit(&s);

    volatile uint8_t *bytes = buf;
    for (size_t i = 0; i < sizeof buf; i++) {
        bytes[i] = (uint8_t)i;
    }
    TEST_ASSERT_EQUAL_UINT8(31, bytes[31]);
}

static void takeBeyondCapacity(void) {
    _Alignas(ODT_SCRATCH_ALIGN) uint8_t buf[16];
    odtScratch_t s;
    odtScratchInit(&s, buf, sizeof buf);
    (void)odtScratchTake(&s, 17, "probe-op");
}

void testScratchTakeBeyondCapacityExitsNamingCaller(void) {
    ASSERT_EXITS_WITH_OUTPUT(1, "probe-op: scratch take", takeBeyondCapacity());
}

static void initMisaligned(void) {
    _Alignas(ODT_SCRATCH_ALIGN) uint8_t buf[24];
    odtScratch_t s;
    odtScratchInit(&s, buf + 1, 16);
}

void testScratchInitRejectsAMisalignedBase(void) {
    ASSERT_EXITS_WITH_FAILURE(initMisaligned());
}

void testMeasureStateHasNoMemoryAndStartsAtZero(void) {
    odtScratch_t s = {.base = (uint8_t *)&s, .bytes = 64, .top = 8, .peak = 16};
    odtScratchInitMeasure(&s);

    TEST_ASSERT_NULL(s.base);
    TEST_ASSERT_EQUAL_size_t(0, s.top);
    TEST_ASSERT_EQUAL_size_t(0, s.peak);
    TEST_ASSERT_TRUE(odtScratchMeasuring(&s));
    TEST_ASSERT_FALSE(odtScratchMeasuring(NULL));
}

static void takeWhileMeasuring(void) {
    odtScratch_t s;
    odtScratchInitMeasure(&s);
    (void)odtScratchTake(&s, 8, "probe-op");
}

/* Only a walk that is not pure takes outside the funnel: it dies naming itself instead of
 * reading placed data that a measuring region does not have. */
void testMeasureStateTakeExitsNamingTheCaller(void) {
    ASSERT_EXITS_WITH_OUTPUT(1, "probe-op: scratch take while measuring", takeWhileMeasuring());
}

#ifdef ODT_TEST_ASAN
static void writePastATake(void) {
    odtInstallAsanDeathExit();
    _Alignas(ODT_SCRATCH_ALIGN) uint8_t buf[16];
    odtScratch_t s;
    odtScratchInit(&s, buf, sizeof buf);
    volatile uint8_t *p = odtScratchTake(&s, 5, "probe-op");
    p[5] = 1;
}

/* The pad a take rounds up to stays poisoned, so an op that writes past what it
 * asked for is caught where it happens, not as a corrupted neighbour later. */
void testScratchWritePastATakeIsCaughtByAsan(void) {
    ASSERT_EXITS_WITH(ODT_ASAN_DEATH_EXIT, writePastATake());
}
#endif

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(testScratchTakeRoundsToAlignAndTracksPeak);
    RUN_TEST(testScratchDeinitHandsTheWholeBlockBackToTheCaller);
    RUN_TEST(testScratchTakeBeyondCapacityExitsNamingCaller);
    RUN_TEST(testScratchInitRejectsAMisalignedBase);
    RUN_TEST(testMeasureStateHasNoMemoryAndStartsAtZero);
    RUN_TEST(testMeasureStateTakeExitsNamingTheCaller);
#ifdef ODT_TEST_ASAN
    RUN_TEST(testScratchWritePastATakeIsCaughtByAsan);
#endif
    return UNITY_END();
}
