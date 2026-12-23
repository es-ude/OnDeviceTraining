#include <fenv.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "DeathTest.h"
#include "RNG.h"
#include "RngPinnedDraw.h"
#include "Rounding.h"
#include "unity.h"

void testRescaleIntoAccumulatorScale() {
    /* 100 * 4.0 / 0.5 = 800 (exact) */
    TEST_ASSERT_EQUAL_INT32(800, rescaleIntoAccumulatorScale(100, 4.0f, 0.5f, HALF_AWAY, NULL));

    /* small accumulator scale -> large seed: 1 / 2^-10 = 1024 (exact) */
    TEST_ASSERT_EQUAL_INT32(1024,
                            rescaleIntoAccumulatorScale(1, 1.0f, 0.0009765625f, HALF_AWAY, NULL));

    /* half-away rounding: 3 * 1.0 / 2.0 = 1.5 -> 2 ; -3 -> -1.5 -> -2 */
    TEST_ASSERT_EQUAL_INT32(2, rescaleIntoAccumulatorScale(3, 1.0f, 2.0f, HALF_AWAY, NULL));
    TEST_ASSERT_EQUAL_INT32(-2, rescaleIntoAccumulatorScale(-3, 1.0f, 2.0f, HALF_AWAY, NULL));

    /* identical scales -> identity (ratio exactly 1.0) */
    TEST_ASSERT_EQUAL_INT32(12345,
                            rescaleIntoAccumulatorScale(12345, 0.25f, 0.25f, HALF_AWAY, NULL));
}

void testRoundHalfAway() {
    float input = 1.7f;
    int32_t actual = roundByMode(input, HALF_AWAY, NULL);
    int32_t expected = 2;
    TEST_ASSERT_EQUAL(expected, actual);

    input = 2.3f;
    actual = roundByMode(input, HALF_AWAY, NULL);
    expected = 2;
    TEST_ASSERT_EQUAL(expected, actual);

    input = 2.5f;
    actual = roundByMode(input, HALF_AWAY, NULL);
    expected = 3;
    TEST_ASSERT_EQUAL(expected, actual);

    input = -1.7f;
    actual = roundByMode(input, HALF_AWAY, NULL);
    expected = -2;
    TEST_ASSERT_EQUAL(expected, actual);

    input = -2.3f;
    actual = roundByMode(input, HALF_AWAY, NULL);
    expected = -2;
    TEST_ASSERT_EQUAL(expected, actual);

    input = -2.5f;
    actual = roundByMode(input, HALF_AWAY, NULL);
    expected = -3;
    TEST_ASSERT_EQUAL(expected, actual);
}

static void assertMatchesDoubleRound(const float x) {
    TEST_ASSERT_EQUAL_INT32((int32_t)round((double)x), roundByMode(x, HALF_AWAY, NULL));
}

/* HALF_AWAY must give the value C round() gives on the float promoted to
 * double, over ties, their float neighbours, a strided sweep of all finite
 * floats inside int32 range, and the int32 edges. */
void testRoundHalfAwayMatchesDoubleRoundOverFloatSweep() {
    for (int32_t k = -70000; k <= 70000; k++) {
        const float tie = (float)k + 0.5f;
        assertMatchesDoubleRound(tie);
        assertMatchesDoubleRound(nextafterf(tie, -INFINITY));
        assertMatchesDoubleRound(nextafterf(tie, INFINITY));
    }

    for (uint64_t bits = 0; bits <= UINT32_MAX; bits += 4099u) {
        const uint32_t pattern = (uint32_t)bits;
        float x;
        memcpy(&x, &pattern, sizeof x);
        if (isfinite(x) && fabsf(x) < 2147483520.0f) {
            assertMatchesDoubleRound(x);
        }
    }

    const float edges[] = {0.0f,        -0.0f,         0.49999997f,    -0.49999997f,  8388607.5f,
                           -8388607.5f, 2147483520.0f, -2147483520.0f, -2147483648.0f};
    for (size_t i = 0; i < sizeof edges / sizeof edges[0]; i++) {
        assertMatchesDoubleRound(edges[i]);
    }
}

/* HALF_EVEN: an exact tie goes to the even neighbour in either sign; one float step either side
 * of a tie rounds to the nearest integer. It never draws: a NULL stream is fine and a handed
 * stream does not move. The rescale helpers pass the mode through. */
void testRoundHalfEvenTiesGoToEvenAndNeverDraw() {
    const float ties[] = {-3.5f, -2.5f, -1.5f, -0.5f,      0.5f,
                          1.5f,  2.5f,  3.5f,  8388606.5f, -8388607.5f};
    const int32_t even[] = {-4, -2, -2, 0, 0, 2, 2, 4, 8388606, -8388608};
    rngStream_t rs = rngOpen(rngKeyFromSeed(31u));
    const uint32_t untouched = rs.state;
    for (size_t i = 0; i < sizeof ties / sizeof ties[0]; i++) {
        TEST_ASSERT_EQUAL_INT32(even[i], roundByMode(ties[i], HALF_EVEN, NULL));
        TEST_ASSERT_EQUAL_INT32(even[i], roundByMode(ties[i], HALF_EVEN, &rs));
        const float up = nextafterf(ties[i], INFINITY);
        const float down = nextafterf(ties[i], -INFINITY);
        TEST_ASSERT_EQUAL_INT32((int32_t)ceilf(ties[i]), roundByMode(up, HALF_EVEN, NULL));
        TEST_ASSERT_EQUAL_INT32((int32_t)floorf(ties[i]), roundByMode(down, HALF_EVEN, NULL));
    }
    TEST_ASSERT_EQUAL_HEX32(untouched, rs.state);

    TEST_ASSERT_EQUAL_INT32(0, roundByMode(-0.0f, HALF_EVEN, NULL));
    TEST_ASSERT_EQUAL_INT32(0, roundByMode(0x1p-149f, HALF_EVEN, NULL));
    TEST_ASSERT_EQUAL_INT32(INT32_MIN, roundByMode(-2147483648.0f, HALF_EVEN, NULL));
    TEST_ASSERT_EQUAL_INT32(2147483520, roundByMode(2147483520.0f, HALF_EVEN, NULL));
    TEST_ASSERT_EQUAL_INT32(-2147483520, roundByMode(-2147483520.0f, HALF_EVEN, NULL));

    TEST_ASSERT_EQUAL_INT32(2, rescaleIntoAccumulatorScale(5, 1.0f, 2.0f, HALF_EVEN, NULL));
    TEST_ASSERT_EQUAL_INT32(-2, rescaleIntoAccumulatorScale(-5, 1.0f, 2.0f, HALF_EVEN, NULL));
    TEST_ASSERT_EQUAL_INT32(4, rescalePartialIntoAccumulatorScale(7, 1.0f, 2.0f, HALF_EVEN, NULL));
}

/* HALF_EVEN must not follow the FP rounding direction (rintf and nearbyint do): under every
 * fesetround mode the ties and non-ties below give the to-nearest-even answers. The inputs are
 * volatile so no call is folded at compile time under the default direction; the results are
 * collected first and asserted after FE_TONEAREST is back, so a failing assertion (Unity
 * longjmps) never leaves the process in another direction. */
void testRoundHalfEvenIgnoresTheFpRoundingDirection() {
    static volatile float inputs[] = {0.5f, -0.5f, 1.5f, -1.5f, 2.5f,  -2.5f,    8388607.5f,
                                      2.4f, -2.6f, 0.7f, -0.3f, 3.75f, -1000.25f};
    static const int32_t expected[] = {0, 0, 2, -2, 2, -2, 8388608, 2, -3, 1, 0, 4, -1000};
    enum { N_IN = sizeof inputs / sizeof inputs[0] };
    static const int directions[] = {FE_TONEAREST, FE_TOWARDZERO, FE_UPWARD, FE_DOWNWARD};
    enum { N_DIR = sizeof directions / sizeof directions[0] };
    int32_t got[N_DIR][N_IN];
    int setFailed[N_DIR];
    for (size_t d = 0; d < N_DIR; d++) {
        setFailed[d] = fesetround(directions[d]);
        for (size_t i = 0; i < N_IN; i++) {
            got[d][i] = roundByMode(inputs[i], HALF_EVEN, NULL);
        }
        fesetround(FE_TONEAREST);
    }
    for (size_t d = 0; d < N_DIR; d++) {
        TEST_ASSERT_EQUAL_INT_MESSAGE(0, setFailed[d], "fesetround refused a direction");
        TEST_ASSERT_EQUAL_INT32_ARRAY(expected, got[d], N_IN);
    }
}

static void assertMatchesNearbyint(const float x) {
    const int32_t expected = (int32_t)nearbyint((double)x);
    const int32_t actual = roundByMode(x, HALF_EVEN, NULL);
    if (actual != expected) {
        char msg[48];
        snprintf(msg, sizeof msg, "x=%a", (double)x);
        TEST_ASSERT_EQUAL_INT32_MESSAGE(expected, actual, msg);
    }
}

/* HALF_EVEN must give the value nearbyint() gives on the float promoted to double (the host's
 * default round-to-nearest-even), over ties, their float neighbours, a strided sweep of all
 * finite floats inside int32 range, and the int32 edges. */
void testRoundHalfEvenMatchesNearbyintOverFloatSweep() {
    for (int32_t k = -70000; k <= 70000; k++) {
        const float tie = (float)k + 0.5f;
        assertMatchesNearbyint(tie);
        assertMatchesNearbyint(nextafterf(tie, -INFINITY));
        assertMatchesNearbyint(nextafterf(tie, INFINITY));
    }
    for (int32_t e = 22; e <= 30; e++) {
        for (int32_t j = -8; j <= 8; j++) {
            const float tie = ldexpf(1.0f, e) + (float)j * ldexpf(1.0f, e - 23);
            assertMatchesNearbyint(tie);
            assertMatchesNearbyint(-tie);
        }
    }

    for (uint64_t bits = 0; bits <= UINT32_MAX; bits += 4099u) {
        const uint32_t pattern = (uint32_t)bits;
        float x;
        memcpy(&x, &pattern, sizeof x);
        if (isfinite(x) && fabsf(x) < 2147483520.0f) {
            assertMatchesNearbyint(x);
        }
    }

    const float edges[] = {0.0f,        -0.0f,         0.49999997f,    -0.49999997f,  0x1p-149f,
                           -0x1p-149f,  0x1p-126f,     8388607.5f,     -8388607.5f,   8388608.0f,
                           16777216.0f, 2147483520.0f, -2147483520.0f, -2147483648.0f};
    for (size_t i = 0; i < sizeof edges / sizeof edges[0]; i++) {
        assertMatchesNearbyint(edges[i]);
    }
}

/* SR rounding draws exactly one unit float from the stream it is handed. The
 * first draw of rngOpen(rngKeyFromSeed(31)):
 *   uv run python -c "from examples._shared.keyed_rng import (key_from_seed as kfs,
 *   open_stream as o, next_unit_float as u); print(u(o(kfs(31)))[1])"
 * prints 0.1786224... < 0.5 = frac(352.5), so SR lifts to 353 (law: Rounding.h). */
void testRoundByModeSrDrawsOneUnitFloatFromItsStream() {
    rngStream_t rs = rngOpen(rngKeyFromSeed(31u));
    rngStream_t oneStepOn = rngOpen(rngKeyFromSeed(31u));
    (void)rngNextU32(&oneStepOn);
    TEST_ASSERT_EQUAL_INT32(353, roundByMode(352.5f, SR_HALF_AWAY, &rs));
    TEST_ASSERT_EQUAL_HEX32(oneStepOn.state, rs.state);
}

/* #510: an exactly representable code (frac == 0) must come back unchanged on both
 * sides of zero (the old round(x + u - 0.5) formula sent every k <= 0 to k - 1). */
void testRoundByModeSrWithZeroDrawKeepsExactIntegers() {
    const float values[] = {0.f, -3.f, -2048.f, 3.f, -2047.f, 2047.f};
    for (size_t i = 0; i < sizeof values / sizeof values[0]; i++) {
        rngStream_t rs = rngStreamWithNextDraw(0x00000001u); /* top 24 bits 0: u == 0 */
        TEST_ASSERT_EQUAL_INT32((int32_t)values[i], roundByMode(values[i], SR_HALF_AWAY, &rs));
    }
}

/* x = -0.25, u = 0.25 == |frac|: not below it, so no lowering; the result is 0. */
void testRoundByModeSrSumOnIntegerTakesTheInteger() {
    rngStream_t rs = rngStreamWithNextDraw(0x40000000u); /* top 24 bits 0x400000: u == 0.25 */
    TEST_ASSERT_EQUAL_INT32(0, roundByMode(-0.25f, SR_HALF_AWAY, &rs));
}

/* SR must never form the float sum x + u, whose rounded value crosses the next integer
 * for u > 1 - ulp(x)/2 (a magnitude-growing upward bias). */
static int32_t srWithDraw(float x, uint32_t draw) {
    rngStream_t rs = rngStreamWithNextDraw(draw);
    return roundByMode(x, SR_HALF_AWAY, &rs);
}

/* 2047 + (1 - 2^-24) would round up to 2048 in float32; an exact integer never lifts. */
void testRoundByModeSrLargestDrawDoesNotLiftAcrossTheInteger() {
    TEST_ASSERT_EQUAL_INT32(2047, srWithDraw(2047.f, 0xFFFFFFFFu));
}

/* -2^24 + 0.75 would round to -2^24 + 1 in float32; an exact integer never moves. */
void testRoundByModeSrNegativeBinadeEdgeStaysOnTheInteger() {
    TEST_ASSERT_EQUAL_INT32(-16777216, srWithDraw(-16777216.f, 0xC0000000u));
    TEST_ASSERT_EQUAL_INT32(8388609, srWithDraw(8388609.f, 0xC0000000u));
}

/* Spacing is 0.5 on [2^22, 2^23): frac = 0.5. Lift iff u < 0.5: u = 0.25 lifts,
 * u = 0.5 does not. */
void testRoundByModeSrHalfIntegerInLargeBinadeFollowsTheFraction() {
    TEST_ASSERT_EQUAL_INT32(4194305, srWithDraw(4194304.5f, 0x40000000u));
    TEST_ASSERT_EQUAL_INT32(4194304, srWithDraw(4194304.5f, 0x80000000u));
}

/* frac = 3 * 2^-25 is far below a near-one draw: no lift. */
void testRoundByModeSrTinyPositiveWithNearOneDrawStaysZero() {
    TEST_ASSERT_EQUAL_INT32(0, srWithDraw(ldexpf(3.f, -25), 0xFFFFFE00u));
}

/* x = -2^-30: lower iff u < 2^-30, i.e. only u == 0; the smallest nonzero u (2^-24) is enough. */
void testRoundByModeSrTinyNegativeRoundsDownOnlyForZeroDraw() {
    TEST_ASSERT_EQUAL_INT32(-1, srWithDraw(ldexpf(-1.f, -30), 0x00000001u));
    TEST_ASSERT_EQUAL_INT32(0, srWithDraw(ldexpf(-1.f, -30), 0x00000100u));
}

/* Pins the law: lift iff u < frac(x) (negative x: lower iff u < -frac), u = (draw >> 8) / 2^24. */
void testRoundByModeSrLiftsIffDrawBelowFraction() {
    TEST_ASSERT_EQUAL_INT32(3, srWithDraw(2.25f, 0x1999999Au));   /* u ~ 0.1 < 0.25: lift */
    TEST_ASSERT_EQUAL_INT32(2, srWithDraw(2.25f, 0xE6666666u));   /* u ~ 0.9: stay */
    TEST_ASSERT_EQUAL_INT32(-3, srWithDraw(-2.25f, 0x1999999Au)); /* u ~ 0.1 < 0.25: lower */
    TEST_ASSERT_EQUAL_INT32(-2, srWithDraw(-2.25f, 0xE6666666u));
    TEST_ASSERT_EQUAL_INT32(2, srWithDraw(2.25f, 0xC0000000u));   /* u = 0.75: stay */
    TEST_ASSERT_EQUAL_INT32(2, srWithDraw(2.25f, 0x40000000u));   /* u = 0.25 == frac: stay */
    TEST_ASSERT_EQUAL_INT32(3, srWithDraw(2.25f, 0x3FFFFF00u));   /* u = 0.25 - 2^-24: lift */
    TEST_ASSERT_EQUAL_INT32(-2, srWithDraw(-2.25f, 0x40000000u)); /* u = 0.25 == |frac|: stay */
    TEST_ASSERT_EQUAL_INT32(-3, srWithDraw(-2.25f, 0x3FFFFF00u));
}

/* Odd per draw: SR(-x) == -SR(x) for the same u. */
void testRoundByModeSrIsOddPerDraw() {
    const float xs[] = {0.1f, 0.5f, 2.25f, 2.75f, 352.5f, 4194304.5f, 1000.999f};
    const uint32_t draws[] = {0x00000001u, 0x1999999Au, 0x40000000u,
                              0x80000000u, 0xE6666666u, 0xFFFFFFFFu};
    for (size_t i = 0; i < sizeof xs / sizeof xs[0]; i++) {
        for (size_t j = 0; j < sizeof draws / sizeof draws[0]; j++) {
            TEST_ASSERT_EQUAL_INT32(-srWithDraw(xs[i], draws[j]), srWithDraw(-xs[i], draws[j]));
        }
    }
}

/* Oracle for the SR pin: the float form of the law, lift iff u < frac. */
static int32_t srFloatOracle(const float x, rngStream_t *rs) {
    const float u = rngNextUnitFloat(rs);
    const int32_t t = (int32_t)x;
    const float f = x - (float)t;
    return f < 0.0f ? t - (u < -f) : t + (u < f);
}

/* Drives the draw to c - 1, c, c + 1 around the decision boundary c = ceil(|frac| * 2^24)
 * (random draws hit it with p ~ 2^-24) plus both extremes; the low 8 bits keep it nonzero. */
static void assertSrMatchesFloatOracle(const float x) {
    const double frac = fabs((double)x - trunc((double)x));
    const int32_t c = (int32_t)ceil(frac * 0x1p24);
    const int32_t ks[] = {c - 1, c, c + 1, 0, 0xFFFFFF};
    for (size_t i = 0; i < sizeof ks / sizeof ks[0]; i++) {
        const int32_t k = ks[i] < 0 ? 0 : (ks[i] > 0xFFFFFF ? 0xFFFFFF : ks[i]);
        const uint32_t draw = ((uint32_t)k << 8) | 0x5Au;
        rngStream_t a = rngStreamWithNextDraw(draw);
        rngStream_t b = rngStreamWithNextDraw(draw);
        const int32_t expected = srFloatOracle(x, &b);
        const int32_t actual = roundByMode(x, SR_HALF_AWAY, &a);
        if (actual != expected || a.state != b.state) {
            char msg[64];
            snprintf(msg, sizeof msg, "x=%a k=0x%06X", (double)x, (unsigned)k);
            TEST_ASSERT_EQUAL_INT32_MESSAGE(expected, actual, msg);
            TEST_ASSERT_EQUAL_HEX32_MESSAGE(b.state, a.state, msg);
        }
    }
}

/* SR rounding must give the float form's result and consume exactly its one draw, for every
 * finite x in [-2^31, 2^31), at the decision boundary of each x. */
void testRoundByModeSrIntegerDecisionMatchesFloatForm() {
    const float edges[] = {0.0f,        -0.0f,         0x1p-149f,      0x1.fffffcp-127f,
                           0x1p-25f,    0x1p-24f,      0x1.8p-24f,     0.5f,
                           -0.5f,       1.0f,          1.5f,           2.5f,
                           -2.5f,       8388607.5f,    8388608.0f,     8388609.0f,
                           16777216.0f, 2147483520.0f, -2147483520.0f, -2147483648.0f};
    for (size_t i = 0; i < sizeof edges / sizeof edges[0]; i++) {
        assertSrMatchesFloatOracle(edges[i]);
    }

    uint32_t lcg = 12345u;
    for (int32_t e = -26; e <= 30; e++) {
        for (int32_t j = 0; j < 2000; j++) {
            lcg = lcg * 1664525u + 1013904223u;
            const uint32_t bits = ((uint32_t)(e + 127) << 23) | (lcg >> 9);
            float x;
            memcpy(&x, &bits, sizeof x);
            assertSrMatchesFloatOracle(x);
            assertSrMatchesFloatOracle(-x);
        }
    }
}

static void roundSrWithoutAStream(void) {
    (void)roundByMode(352.5f, SR_HALF_AWAY, NULL);
}

/* No key, no randomness: SR rounding without a stream stops at the draw;
 * HALF_AWAY never draws and takes NULL (testRoundHalfAway). */
void testRoundByModeSrWithoutAStreamExits() {
    ASSERT_EXITS_WITH_OUTPUT(1, "roundByMode: SR rounding without a stream",
                             roundSrWithoutAStream());
}

void setUp() {}
void tearDown() {}

/* A partial near INT32_MAX is legitimate (no seed headroom reserved), but the
 * float->int32 cast must still be refused outside [-2^31, 2^31) and for NaN. */
void testRescalePartialKeepsOnlyCastSafety(void) {
    TEST_ASSERT_EQUAL_INT32(
        2147483520, rescalePartialIntoAccumulatorScale(2147483520, 1.0f, 1.0f, HALF_AWAY, NULL));
    TEST_ASSERT_EQUAL_INT32(
        INT32_MIN, rescalePartialIntoAccumulatorScale(INT32_MIN, 1.0f, 1.0f, HALF_AWAY, NULL));
    TEST_ASSERT_EQUAL_INT32(100,
                            rescalePartialIntoAccumulatorScale(100, 1.0f, 1.0f, HALF_AWAY, NULL));
    ASSERT_EXITS_WITH_OUTPUT(
        1, "outside int32",
        (void)rescalePartialIntoAccumulatorScale(INT32_MAX, 1.0f, 1.0f, HALF_AWAY, NULL));
    ASSERT_EXITS_WITH_OUTPUT(
        1, "outside int32",
        (void)rescalePartialIntoAccumulatorScale(1 << 20, 4096.0f, 1.0f, HALF_AWAY, NULL));
    ASSERT_EXITS_WITH_OUTPUT(
        1, "outside int32",
        (void)rescalePartialIntoAccumulatorScale(0, 1.0f, 0.0f, HALF_AWAY, NULL));
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(testRescalePartialKeepsOnlyCastSafety);
    RUN_TEST(testRoundHalfAway);
    RUN_TEST(testRoundHalfAwayMatchesDoubleRoundOverFloatSweep);
    RUN_TEST(testRoundHalfEvenTiesGoToEvenAndNeverDraw);
    RUN_TEST(testRoundHalfEvenMatchesNearbyintOverFloatSweep);
    RUN_TEST(testRoundHalfEvenIgnoresTheFpRoundingDirection);
    RUN_TEST(testRescaleIntoAccumulatorScale);
    RUN_TEST(testRoundByModeSrDrawsOneUnitFloatFromItsStream);
    RUN_TEST(testRoundByModeSrWithoutAStreamExits);
    RUN_TEST(testRoundByModeSrWithZeroDrawKeepsExactIntegers);
    RUN_TEST(testRoundByModeSrSumOnIntegerTakesTheInteger);
    RUN_TEST(testRoundByModeSrLargestDrawDoesNotLiftAcrossTheInteger);
    RUN_TEST(testRoundByModeSrNegativeBinadeEdgeStaysOnTheInteger);
    RUN_TEST(testRoundByModeSrHalfIntegerInLargeBinadeFollowsTheFraction);
    RUN_TEST(testRoundByModeSrTinyPositiveWithNearOneDrawStaysZero);
    RUN_TEST(testRoundByModeSrTinyNegativeRoundsDownOnlyForZeroDraw);
    RUN_TEST(testRoundByModeSrLiftsIffDrawBelowFraction);
    RUN_TEST(testRoundByModeSrIsOddPerDraw);
    RUN_TEST(testRoundByModeSrIntegerDecisionMatchesFloatForm);

    return UNITY_END();
}
