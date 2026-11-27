#ifndef ODT_SOFTMAX_ROW_FLOAT32_H
#define ODT_SOFTMAX_ROW_FLOAT32_H

#include <math.h>
#include <stddef.h>

/* The one FLOAT32 softmax row rule, shared by the Softmax layer and the attention kernels so their
 * probabilities cannot drift apart: max by strict `>` (first wins on ties), expf of the
 * max-subtracted value, float sum in index order, divide. softmaxValuesBfp is its ARITH_BFP twin.
 * Safe in place (s == x): step 2 reads x[i] before it writes s[i], and no later step reads x.
 * A partial overlap (s != x but the ranges intersect) is wrong. n >= 1. */
static inline void softmaxRowFloat32(const float *x, float *s, size_t n) {
    // 1. find max
    float max = x[0];
    for (size_t i = 1; i < n; i++) {
        if (x[i] > max) {
            max = x[i];
        }
    }

    // 2. exp and sum
    float sum = 0.f;
    for (size_t i = 0; i < n; i++) {
        float e = expf(x[i] - max);
        s[i] = e;
        sum += e;
    }

    // 3. normalize
    for (size_t i = 0; i < n; i++) {
        s[i] /= sum;
    }
}

#endif // ODT_SOFTMAX_ROW_FLOAT32_H
