#define SOURCE_FILE "LR-SCHED-UTEST"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "ArithmeticType.h"
#include "DeathTest.h"
#include "LrScheduler.h"
#include "Optimizer.h"
#include "Sgd.h"
#include "unity.h"

#include "expected_lr_scheduler.h"

/* #327 signature contracts: init fns take (sched, optimizer, <params...>),
 * step takes the scheduler only. Compile-time pins. */
_Static_assert(_Generic(&stepLrInit,
                   void (*)(lrScheduler_t *, optimizer_t *, size_t, float): 1,
                   default: 0),
               "#327: stepLrInit must be (sched, optimizer, stepSize, gamma)");
_Static_assert(_Generic(&exponentialLrInit,
                   void (*)(lrScheduler_t *, optimizer_t *, float): 1,
                   default: 0),
               "#327: exponentialLrInit must be (sched, optimizer, gamma)");
_Static_assert(_Generic(&cosineAnnealingLrInit,
                   void (*)(lrScheduler_t *, optimizer_t *, size_t, float): 1,
                   default: 0),
               "#327: cosineAnnealingLrInit must be (sched, optimizer, tMax, etaMin)");
_Static_assert(_Generic(&lrSchedulerStep, void (*)(lrScheduler_t *): 1, default: 0),
               "#327: lrSchedulerStep must be (sched)");
_Static_assert(_Generic(&linearWarmupLrInit,
                   void (*)(lrScheduler_t *, optimizer_t *, size_t, float, lrScheduler_t *): 1,
                   default: 0),
               "#383: linearWarmupLrInit must be (sched, optimizer, warmupEpochs, startFactor, "
               "mainSched)");

void setUp() {}
void tearDown() {}

/* Hand-assembled SGD optimizer on the stack — the scheduler needs only the
 * vtable LR accessors, no parameters/states (same idiom as UnitTestSgd's
 * hand-assembly tests). */
static sgd_t g_sgd;
static optimImpl_t g_impl;

static optimizer_t makeSgdOptimizer(float lr) {
    sgdInit(&g_sgd, lr, 0.9f, 0.0f,
            (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});
    g_impl.sgd = &g_sgd;
    return (optimizer_t){
        .type = SGD_M, .impl = &g_impl, .parameter = NULL, .states = NULL, .sizeStates = 0};
}

/* Gold comparisons are EXACT (bit equality): the gold header is generated at
 * build time on this host, C computes the same double closed form and casts
 * to float at setLr — any difference is a real semantics bug, not noise. */
static void assertLrBitsEqual(float expected, float actual, size_t epoch) {
    uint32_t e, a;
    memcpy(&e, &expected, sizeof e);
    memcpy(&a, &actual, sizeof a);
    char msg[64];
    snprintf(msg, sizeof msg, "LR mismatch at epoch %zu", epoch);
    TEST_ASSERT_EQUAL_HEX32_MESSAGE(e, a, msg);
}

static void runGoldSequence(lrScheduler_t *sched, optimizer_t *optim, const float *gold,
                            size_t goldLen) {
    assertLrBitsEqual(gold[0], optimizerFunctions[optim->type].getLr(optim), 0);
    for (size_t epoch = 1; epoch < goldLen; epoch++) {
        lrSchedulerStep(sched);
        assertLrBitsEqual(gold[epoch], optimizerFunctions[optim->type].getLr(optim), epoch);
    }
}

void testStepLrMatchesTorchGold(void) {
    optimizer_t optim = makeSgdOptimizer(0.1f);
    lrScheduler_t sched;
    stepLrInit(&sched, &optim, 5, 0.5f);
    runGoldSequence(&sched, &optim, lr_gold_step_b01_s5_g05, lr_gold_step_b01_s5_g05_len);
}

void testStepLrEveryEpochMatchesTorchGold(void) {
    optimizer_t optim = makeSgdOptimizer(0.01f);
    lrScheduler_t sched;
    stepLrInit(&sched, &optim, 1, 0.9f);
    runGoldSequence(&sched, &optim, lr_gold_step_b001_s1_g09, lr_gold_step_b001_s1_g09_len);
}

void testStepLrCoarseMatchesTorchGold(void) {
    optimizer_t optim = makeSgdOptimizer(0.05f);
    lrScheduler_t sched;
    stepLrInit(&sched, &optim, 7, 0.1f);
    runGoldSequence(&sched, &optim, lr_gold_step_b005_s7_g01, lr_gold_step_b005_s7_g01_len);
}

void testExponentialLrMatchesTorchGold(void) {
    optimizer_t optim = makeSgdOptimizer(0.1f);
    lrScheduler_t sched;
    exponentialLrInit(&sched, &optim, 0.95f);
    runGoldSequence(&sched, &optim, lr_gold_exp_b01_g095, lr_gold_exp_b01_g095_len);
}

void testExponentialLrFastDecayMatchesTorchGold(void) {
    optimizer_t optim = makeSgdOptimizer(0.01f);
    lrScheduler_t sched;
    exponentialLrInit(&sched, &optim, 0.5f);
    runGoldSequence(&sched, &optim, lr_gold_exp_b001_g05, lr_gold_exp_b001_g05_len);
}

void testCosineAnnealingLrMatchesTorchGold(void) {
    optimizer_t optim = makeSgdOptimizer(0.1f);
    lrScheduler_t sched;
    cosineAnnealingLrInit(&sched, &optim, 20, 0.0f);
    runGoldSequence(&sched, &optim, lr_gold_cos_b01_t20_e0, lr_gold_cos_b01_t20_e0_len);
}

void testCosineAnnealingLrPastTMaxMatchesTorchGold(void) {
    /* 20 steps with tMax=10: the closed form is periodic and the LR comes
     * back UP after tMax — pins that C matches torch there too. */
    optimizer_t optim = makeSgdOptimizer(0.01f);
    lrScheduler_t sched;
    cosineAnnealingLrInit(&sched, &optim, 10, 0.001f);
    runGoldSequence(&sched, &optim, lr_gold_cos_b001_t10_e0001, lr_gold_cos_b001_t10_e0001_len);
}

void testCosineAnnealingLrAssociationDiscriminator(void) {
    /* The two fixtures above are bit-identical under BOTH float64
     * associations of pi*e/T_max — (pi*e)/T_max (torch's, correct) vs
     * pi*(e/T_max) (the bug fixed alongside this test) — so neither
     * actually enforces the expression order. This combo diverges at
     * epoch 13 (0.029999999329447746f vs 0.030000001192092896f); see
     * generate_expected_lr_scheduler.py and #327. */
    optimizer_t optim = makeSgdOptimizer(0.05f);
    lrScheduler_t sched;
    cosineAnnealingLrInit(&sched, &optim, 26, 0.01f);
    runGoldSequence(&sched, &optim, lr_gold_cos_discrim_b005_t26_e001,
                    lr_gold_cos_discrim_b005_t26_e001_len);
}

void testLinearWarmupLrWithCosineMainMatchesTorchGold(void) {
    optimizer_t optim = makeSgdOptimizer(0.1f);
    /* mainSched initialized FIRST, per the ordering requirement documented on
     * linearWarmupLrInit: it must capture baseLr while the optimizer's LR is
     * still pristine, before linearWarmupLrInit overwrites it below. */
    lrScheduler_t main;
    cosineAnnealingLrInit(&main, &optim, 10, 0.0f);
    lrScheduler_t warmup;
    linearWarmupLrInit(&warmup, &optim, 5, 0.3f, &main);
    runGoldSequence(&warmup, &optim, lr_gold_warmup_cos_b01_w5_sf03_t10_e0,
                    lr_gold_warmup_cos_b01_w5_sf03_t10_e0_len);
}

void testLinearWarmupLrWithCosineMainCoarseMatchesTorchGold(void) {
    optimizer_t optim = makeSgdOptimizer(0.05f);
    lrScheduler_t main;
    cosineAnnealingLrInit(&main, &optim, 15, 0.005f);
    lrScheduler_t warmup;
    linearWarmupLrInit(&warmup, &optim, 3, 0.1f, &main);
    runGoldSequence(&warmup, &optim, lr_gold_warmup_cos_b005_w3_sf01_t15_e0005,
                    lr_gold_warmup_cos_b005_w3_sf01_t15_e0005_len);
}

void testLinearWarmupLrNullMainMatchesTorchGold(void) {
    optimizer_t optim = makeSgdOptimizer(0.05f);
    lrScheduler_t warmup;
    linearWarmupLrInit(&warmup, &optim, 4, 0.2f, NULL);
    runGoldSequence(&warmup, &optim, lr_gold_warmup_null_b005_w4_sf02,
                    lr_gold_warmup_null_b005_w4_sf02_len);
}

void testLinearWarmupLrNullMainWideMatchesTorchGold(void) {
    optimizer_t optim = makeSgdOptimizer(0.2f);
    lrScheduler_t warmup;
    linearWarmupLrInit(&warmup, &optim, 6, 0.5f, NULL);
    runGoldSequence(&warmup, &optim, lr_gold_warmup_null_b02_w6_sf05,
                    lr_gold_warmup_null_b02_w6_sf05_len);
}

void testLinearWarmupLrInitTimeLrIsBaseTimesStartFactor(void) {
    /* Isolated from the full-sequence tests above so this pins EXACTLY the
     * init-time setLr write: dropping it (mutation check) fails only here,
     * not via the sequence tests (which would also fail, but less legibly). */
    optimizer_t optim = makeSgdOptimizer(0.2f);
    lrScheduler_t warmup;
    linearWarmupLrInit(&warmup, &optim, 6, 0.5f, NULL);
    assertLrBitsEqual(lr_gold_warmup_null_b02_w6_sf05[0], optimizerFunctions[SGD_M].getLr(&optim),
                      0);
}

void testLinearWarmupLrBoundarySteps(void) {
    /* W-1/W/W+1 explicitly, per the #383 brief: pins the SequentialLR
     * transition point where the ramp hands off to main's own computeLr at
     * main's local epoch 0 exactly when lastEpoch == warmupEpochs (not
     * before, not after -- an off-by-one here would desync the delegated
     * local epoch from what torch's SequentialLR produces). */
    optimizer_t optim = makeSgdOptimizer(0.1f);
    lrScheduler_t main;
    cosineAnnealingLrInit(&main, &optim, 10, 0.0f);
    lrScheduler_t warmup;
    linearWarmupLrInit(&warmup, &optim, 5, 0.3f, &main);
    for (size_t epoch = 1; epoch <= 4; epoch++) {
        lrSchedulerStep(&warmup);
    }
    assertLrBitsEqual(lr_gold_warmup_cos_b01_w5_sf03_t10_e0[4],
                      optimizerFunctions[SGD_M].getLr(&optim), 4); /* W-1 = 4: still ramping */
    lrSchedulerStep(&warmup);
    assertLrBitsEqual(lr_gold_warmup_cos_b01_w5_sf03_t10_e0[5],
                      optimizerFunctions[SGD_M].getLr(&optim), 5); /* W = 5: boundary */
    lrSchedulerStep(&warmup);
    assertLrBitsEqual(lr_gold_warmup_cos_b01_w5_sf03_t10_e0[6],
                      optimizerFunctions[SGD_M].getLr(&optim), 6); /* W+1 = 6: main's epoch 1 */
}

void testLinearWarmupStartFactorZeroWritesZeroAtInit(void) {
    optimizer_t optim = makeSgdOptimizer(0.025f);
    lrScheduler_t warmup;
    linearWarmupLrInit(&warmup, &optim, 155, 0.0f, NULL);
    assertLrBitsEqual(0.0f, optimizerFunctions[SGD_M].getLr(&optim), 0);
}

void testLinearWarmupFromZeroThenCosineMatchesCosineLRwithWarmup(void) {
    /* tiny-training's fine-tuning recipe at 31 updates per epoch: 5 warm-up epochs from LR 0,
     * then 50 cosine epochs, stepped once per optimizer step. */
    static const size_t keySteps[] = {0, 1, 154, 155, 156, 1549, 1704};
    TEST_ASSERT_EQUAL_size_t(sizeof keySteps / sizeof keySteps[0],
                             lr_gold_warmup0_cos_b0025_w155_t1550_len);
    optimizer_t optim = makeSgdOptimizer(0.025f);
    lrScheduler_t main;
    cosineAnnealingLrInit(&main, &optim, 50 * 31, 0.0f);
    lrScheduler_t warmup;
    linearWarmupLrInit(&warmup, &optim, 5 * 31, 0.0f, &main);
    size_t t = 0;
    for (size_t k = 0; k < lr_gold_warmup0_cos_b0025_w155_t1550_len; k++) {
        while (t < keySteps[k]) {
            lrSchedulerStep(&warmup);
            t++;
        }
        assertLrBitsEqual(lr_gold_warmup0_cos_b0025_w155_t1550[k],
                          optimizerFunctions[SGD_M].getLr(&optim), t);
    }
}

void testLinearWarmupLrInitRejectsZeroWarmupEpochs(void) {
    optimizer_t optim = makeSgdOptimizer(0.1f);
    lrScheduler_t sched;
    ASSERT_EXITS_WITH_FAILURE(linearWarmupLrInit(&sched, &optim, 0, 0.3f, NULL));
}

void testLinearWarmupLrInitRejectsNegativeStartFactor(void) {
    optimizer_t optim = makeSgdOptimizer(0.1f);
    lrScheduler_t sched;
    ASSERT_EXITS_WITH_FAILURE(linearWarmupLrInit(&sched, &optim, 5, -0.1f, NULL));
}

void testLinearWarmupLrInitRejectsStartFactorAboveOne(void) {
    optimizer_t optim = makeSgdOptimizer(0.1f);
    lrScheduler_t sched;
    ASSERT_EXITS_WITH_FAILURE(linearWarmupLrInit(&sched, &optim, 5, 1.5f, NULL));
}

void testLinearWarmupLrInitRejectsNonFiniteStartFactor(void) {
    optimizer_t optim = makeSgdOptimizer(0.1f);
    lrScheduler_t sched;
    ASSERT_EXITS_WITH_FAILURE(linearWarmupLrInit(&sched, &optim, 5, NAN, NULL));
}

void testLinearWarmupLrInitRejectsMainWiredToDifferentOptimizer(void) {
    optimizer_t optimA = makeSgdOptimizer(0.1f);
    optimizer_t optimB = makeSgdOptimizer(0.2f);
    lrScheduler_t main;
    cosineAnnealingLrInit(&main, &optimB, 10, 0.0f);
    lrScheduler_t sched;
    ASSERT_EXITS_WITH_FAILURE(linearWarmupLrInit(&sched, &optimA, 5, 0.3f, &main));
}

void testSchedulerOverwritesExternalLrMutationAbsolutely(void) {
    /* baseLr is captured ONCE at init; each step computes the closed form
     * from baseLr and OVERWRITES the optimizer LR. External mutation between
     * steps must not leak into subsequent values (anti-compounding pin). */
    optimizer_t optim = makeSgdOptimizer(0.1f);
    lrScheduler_t sched;
    stepLrInit(&sched, &optim, 5, 0.5f);
    lrSchedulerStep(&sched);
    optimizerFunctions[SGD_M].setLr(&optim, 0.999f); /* sabotage */
    lrSchedulerStep(&sched);
    assertLrBitsEqual(lr_gold_step_b01_s5_g05[2], optimizerFunctions[SGD_M].getLr(&optim), 2);
}

void testStepLrInitRejectsZeroStepSize(void) {
    optimizer_t optim = makeSgdOptimizer(0.1f);
    lrScheduler_t sched;
    ASSERT_EXITS_WITH_FAILURE(stepLrInit(&sched, &optim, 0, 0.5f));
}

void testCosineAnnealingLrInitRejectsZeroTMax(void) {
    optimizer_t optim = makeSgdOptimizer(0.1f);
    lrScheduler_t sched;
    ASSERT_EXITS_WITH_FAILURE(cosineAnnealingLrInit(&sched, &optim, 0, 0.0f));
}

void testExponentialLrInitRejectsNonFiniteGamma(void) {
    optimizer_t optim = makeSgdOptimizer(0.1f);
    lrScheduler_t sched;
    ASSERT_EXITS_WITH_FAILURE(exponentialLrInit(&sched, &optim, NAN));
}

void testStepLrInitRejectsNonFiniteGamma(void) {
    optimizer_t optim = makeSgdOptimizer(0.1f);
    lrScheduler_t sched;
    ASSERT_EXITS_WITH_FAILURE(stepLrInit(&sched, &optim, 5, INFINITY));
}

void testCosineAnnealingLrInitRejectsNonFiniteEtaMin(void) {
    optimizer_t optim = makeSgdOptimizer(0.1f);
    lrScheduler_t sched;
    ASSERT_EXITS_WITH_FAILURE(cosineAnnealingLrInit(&sched, &optim, 10, INFINITY));
}

void testInitRejectsNullOptimizer(void) {
    lrScheduler_t sched;
    ASSERT_EXITS_WITH_FAILURE(stepLrInit(&sched, NULL, 5, 0.5f));
}

void testWarmupCosineMatchesClosedFormAtKeySteps(void) {
    /* The KWT recipe: warm-up 720, total 23040, stepped once per optimizer
     * step. Key steps: start (lr 0), mid and end of warm-up, mid cosine, the
     * last update and one past it. */
    static const size_t keySteps[] = {0, 1, 360, 720, 11880, 23039, 23040};
    TEST_ASSERT_EQUAL_size_t(sizeof keySteps / sizeof keySteps[0],
                             lr_gold_warmup_cosine_b0001_w720_t23040_len);
    optimizer_t optim = makeSgdOptimizer(0.001f);
    lrScheduler_t sched;
    warmupCosineLrInit(&sched, &optim, 720, 23040);
    size_t j = 0;
    for (size_t k = 0; k < lr_gold_warmup_cosine_b0001_w720_t23040_len; k++) {
        while (j < keySteps[k]) {
            lrSchedulerStep(&sched);
            j++;
        }
        float actual = optimizerFunctions[SGD_M].getLr(&optim);
        if (keySteps[k] == 23039) {
            /* cos(pi*j/T) + 1 cancels near -1: a 1-ulp libm cos difference in double
             * (glibc vs macOS) moves the float32 result by up to 2 ulp. */
            uint32_t e, a;
            memcpy(&e, &lr_gold_warmup_cosine_b0001_w720_t23040[k], sizeof e);
            memcpy(&a, &actual, sizeof a);
            TEST_ASSERT_UINT32_WITHIN_MESSAGE(2, e, a, "LR beyond 2 ulp at step 23039");
        } else {
            assertLrBitsEqual(lr_gold_warmup_cosine_b0001_w720_t23040[k], actual, j);
        }
    }
}

void testWarmupCosineInitRejectsWarmupLongerThanTotal(void) {
    optimizer_t optim = makeSgdOptimizer(0.001f);
    lrScheduler_t sched;
    ASSERT_EXITS_WITH_FAILURE(warmupCosineLrInit(&sched, &optim, 11, 10));
}

void testWarmupCosineInitRejectsZeroWarmup(void) {
    optimizer_t optim = makeSgdOptimizer(0.001f);
    lrScheduler_t sched;
    ASSERT_EXITS_WITH_FAILURE(warmupCosineLrInit(&sched, &optim, 0, 10));
}

int main() {
    UNITY_BEGIN();
    RUN_TEST(testStepLrMatchesTorchGold);
    RUN_TEST(testStepLrEveryEpochMatchesTorchGold);
    RUN_TEST(testStepLrCoarseMatchesTorchGold);
    RUN_TEST(testExponentialLrMatchesTorchGold);
    RUN_TEST(testExponentialLrFastDecayMatchesTorchGold);
    RUN_TEST(testCosineAnnealingLrMatchesTorchGold);
    RUN_TEST(testCosineAnnealingLrPastTMaxMatchesTorchGold);
    RUN_TEST(testCosineAnnealingLrAssociationDiscriminator);
    RUN_TEST(testLinearWarmupLrWithCosineMainMatchesTorchGold);
    RUN_TEST(testLinearWarmupLrWithCosineMainCoarseMatchesTorchGold);
    RUN_TEST(testLinearWarmupLrNullMainMatchesTorchGold);
    RUN_TEST(testLinearWarmupLrNullMainWideMatchesTorchGold);
    RUN_TEST(testLinearWarmupLrInitTimeLrIsBaseTimesStartFactor);
    RUN_TEST(testLinearWarmupLrBoundarySteps);
    RUN_TEST(testLinearWarmupStartFactorZeroWritesZeroAtInit);
    RUN_TEST(testLinearWarmupFromZeroThenCosineMatchesCosineLRwithWarmup);
    RUN_TEST(testLinearWarmupLrInitRejectsZeroWarmupEpochs);
    RUN_TEST(testLinearWarmupLrInitRejectsNegativeStartFactor);
    RUN_TEST(testLinearWarmupLrInitRejectsStartFactorAboveOne);
    RUN_TEST(testLinearWarmupLrInitRejectsNonFiniteStartFactor);
    RUN_TEST(testLinearWarmupLrInitRejectsMainWiredToDifferentOptimizer);
    RUN_TEST(testSchedulerOverwritesExternalLrMutationAbsolutely);
    RUN_TEST(testStepLrInitRejectsZeroStepSize);
    RUN_TEST(testCosineAnnealingLrInitRejectsZeroTMax);
    RUN_TEST(testExponentialLrInitRejectsNonFiniteGamma);
    RUN_TEST(testStepLrInitRejectsNonFiniteGamma);
    RUN_TEST(testCosineAnnealingLrInitRejectsNonFiniteEtaMin);
    RUN_TEST(testInitRejectsNullOptimizer);
    RUN_TEST(testWarmupCosineMatchesClosedFormAtKeySteps);
    RUN_TEST(testWarmupCosineInitRejectsWarmupLongerThanTotal);
    RUN_TEST(testWarmupCosineInitRejectsZeroWarmup);
    return UNITY_END();
}
