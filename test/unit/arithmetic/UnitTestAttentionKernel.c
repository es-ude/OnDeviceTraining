#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

#include "AttentionKernel.h"
#include "expected_attention.h"
#include "unity.h"

void setUp() {}
void tearDown() {}

#define MAX_T 99
#define MAX_D 64
#define MAX_H 2

typedef struct {
    const char *name;
    size_t T;
    size_t D;
    size_t H;
    float scale;
    const float *qkv;
    const float *dContext;
    const float *probs;
    const float *context;
    const float *dQkv;
} attentionFixture_t;

#define FIXTURE(N)                                                                                 \
    {#N, N##_T, N##_D, N##_H, N##_scale, N##_qkv, N##_dContext, N##_probs, N##_context, N##_dQkv}

static const attentionFixture_t fixtures[] = {FIXTURE(A_1H), FIXTURE(A_2H), FIXTURE(A_KWT)};
#define NUM_FIXTURES (sizeof(fixtures) / sizeof(fixtures[0]))

static float probsBuf[MAX_H * MAX_T * MAX_T];
static float probsBuf2[MAX_H * MAX_T * MAX_T];
static float contextBuf[MAX_T * MAX_D];
static float dScoresBuf[MAX_T * MAX_T];
static float dQkvBuf[MAX_T * 3 * MAX_D];
static float dQkvBuf2[MAX_T * 3 * MAX_D];

static void assertClose(const char *fixture, const char *what, const float *ref, const float *got,
                        size_t n) {
    for (size_t i = 0; i < n; i++) {
        /* Sums of k <= 99 terms: the float32 error bound is ~k*eps (1.2e-5) of sum|terms|, the
         * typical error ~sqrt(k)*eps; the measured worst (A_KWT dQkv) is 2 % of this tolerance. */
        float tol = 1e-5f + 1e-4f * fabsf(ref[i]);
        if (!(fabsf(ref[i] - got[i]) <= tol)) { /* also fails a NaN */
            char msg[128];
            snprintf(msg, sizeof msg, "%s %s[%zu]: ref %.9g got %.9g", fixture, what, i,
                     (double)ref[i], (double)got[i]);
            TEST_FAIL_MESSAGE(msg);
        }
    }
}

void testAttentionForwardFloat32MatchesTorchOnEveryFixture(void) {
    for (size_t f = 0; f < NUM_FIXTURES; f++) {
        const attentionFixture_t *fx = &fixtures[f];
        attentionForwardFloat32(fx->qkv, fx->T, fx->D, fx->H, fx->scale, probsBuf, contextBuf);
        assertClose(fx->name, "probs", fx->probs, probsBuf, fx->H * fx->T * fx->T);
        assertClose(fx->name, "context", fx->context, contextBuf, fx->T * fx->D);
    }
}

void testAttentionBackwardFloat32MatchesTorchOnEveryFixture(void) {
    for (size_t f = 0; f < NUM_FIXTURES; f++) {
        const attentionFixture_t *fx = &fixtures[f];
        attentionForwardFloat32(fx->qkv, fx->T, fx->D, fx->H, fx->scale, probsBuf, contextBuf);
        memset(dQkvBuf, 0xFF, sizeof dQkvBuf); /* NaN: an unwritten element fails */
        attentionBackwardFloat32(fx->qkv, probsBuf, fx->dContext, fx->T, fx->D, fx->H, fx->scale,
                                 dScoresBuf, dQkvBuf);
        assertClose(fx->name, "dQkv", fx->dQkv, dQkvBuf, fx->T * 3 * fx->D);
    }
}

/* The layer's recompute mode must train exactly like its store mode on the same build. */
void testAttentionRecomputedProbsAreBitIdenticalToStored(void) {
    for (size_t f = 0; f < NUM_FIXTURES; f++) {
        const attentionFixture_t *fx = &fixtures[f];
        size_t nProbs = fx->H * fx->T * fx->T;
        size_t nQkv = fx->T * 3 * fx->D;
        attentionForwardFloat32(fx->qkv, fx->T, fx->D, fx->H, fx->scale, probsBuf, contextBuf);
        memset(probsBuf2, 0xFF, sizeof probsBuf2);
        attentionProbsFloat32(fx->qkv, fx->T, fx->D, fx->H, fx->scale, probsBuf2);
        TEST_ASSERT_EQUAL_MEMORY_MESSAGE(probsBuf, probsBuf2, nProbs * sizeof(float), fx->name);

        memset(dQkvBuf, 0xFF, sizeof dQkvBuf);
        attentionBackwardFloat32(fx->qkv, probsBuf, fx->dContext, fx->T, fx->D, fx->H, fx->scale,
                                 dScoresBuf, dQkvBuf);
        memset(dQkvBuf2, 0xFF, sizeof dQkvBuf2);
        attentionBackwardFloat32(fx->qkv, probsBuf2, fx->dContext, fx->T, fx->D, fx->H, fx->scale,
                                 dScoresBuf, dQkvBuf2);
        TEST_ASSERT_EQUAL_MEMORY_MESSAGE(dQkvBuf, dQkvBuf2, nQkv * sizeof(float), fx->name);
    }
}

void testAttentionRowsOfProbsSumToOne(void) {
    const attentionFixture_t *fx = &fixtures[2];
    TEST_ASSERT_EQUAL_STRING("A_KWT", fx->name);
    attentionProbsFloat32(fx->qkv, fx->T, fx->D, fx->H, fx->scale, probsBuf);
    for (size_t r = 0; r < fx->H * fx->T; r++) {
        double sum = 0.0;
        for (size_t c = 0; c < fx->T; c++) {
            sum += (double)probsBuf[r * fx->T + c];
        }
        TEST_ASSERT_TRUE_MESSAGE(fabs(sum - 1.0) <= 1e-6, "a probs row does not sum to 1");
    }
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(testAttentionForwardFloat32MatchesTorchOnEveryFixture);
    RUN_TEST(testAttentionBackwardFloat32MatchesTorchOnEveryFixture);
    RUN_TEST(testAttentionRecomputedProbsAreBitIdenticalToStored);
    RUN_TEST(testAttentionRowsOfProbsSumToOne);
    return UNITY_END();
}
