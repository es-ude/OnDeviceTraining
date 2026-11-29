#ifndef ODT_TEST_SUM_ERROR_BOUND_H
#define ODT_TEST_SUM_ERROR_BOUND_H

#include <math.h>
#include <stddef.h>
#include <stdio.h>

#include "unity.h"

/* Accuracy contract of the FLOAT32 reductions over n terms: relative error
 * within 2*log2(n) units of float32 roundoff against a float64 reference.
 * Pairwise summation meets it with ~10x margin at n ~ 10^4; a running float32
 * sum of n equal terms misses it by ~100x, so a reverted site fails. */
static inline void assertSumWithinLogBound(double ref, float got, size_t n) {
    double bound = 2.0 * log2((double)n) * ldexp(1.0, -24) * fabs(ref);
    double err = fabs((double)got - ref);
    char msg[96];
    snprintf(msg, sizeof msg, "error %.3g exceeds 2*log2(N)*u bound %.3g", err, bound);
    TEST_ASSERT_TRUE_MESSAGE(err <= bound, msg);
}

#endif // ODT_TEST_SUM_ERROR_BOUND_H
