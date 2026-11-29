#ifndef ODT_TEST_SUM_ERROR_BOUND_H
#define ODT_TEST_SUM_ERROR_BOUND_H

#include <math.h>
#include <stddef.h>
#include <stdio.h>

#include "unity.h"

/* Accuracy contract of the long FLOAT32 reductions (n >> PAIRWISE_SUM_BLOCK
 * = 16, same-sign terms): relative error within 2*log2(n) units of float32
 * roundoff against a float64 reference. The cascade's worst case is
 * (B - 1 + log2(n/B))*u for block size B; 2*log2(n) covers it only from
 * n = 2^11 on. Below that, and inside one block in particular, the bound is
 * too tight (1 + fifteen 2^-24 can err by 15u against 8u), so pin short sums
 * with exact values instead. Pairwise summation meets it with ~10x margin at
 * n ~ 10^4; a running float32 sum of n equal terms misses it by ~100x, so a
 * reverted site fails. */
static inline void assertSumWithinLogBound(double ref, float got, size_t n) {
    double bound = 2.0 * log2((double)n) * ldexp(1.0, -24) * fabs(ref);
    double err = fabs((double)got - ref);
    char msg[96];
    snprintf(msg, sizeof msg, "error %.3g exceeds 2*log2(N)*u bound %.3g", err, bound);
    TEST_ASSERT_TRUE_MESSAGE(err <= bound, msg);
}

#endif // ODT_TEST_SUM_ERROR_BOUND_H
