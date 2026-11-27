#ifndef ODT_GEMM_FLOAT32_H
#define ODT_GEMM_FLOAT32_H

#include <stdbool.h>
#include <stddef.h>

/* A row-major matrix with leading dimension ld (floats between row starts). transposed: the
 * logical operand is the transpose of what is stored, so logical (r, c) sits at data[c * ld + r]
 * instead of data[r * ld + c]. */
typedef struct gemmOperand {
    const float *data;
    size_t ld;
    bool transposed;
} gemmOperand_t;

/* C[m x n] (row stride ldc) = seed + op(A)[m x k] . op(B)[k x n]; seed = biasSeed[col] or 0.
 * Per element the k terms are added in order 0..k-1, the naive kernel's order, so the bits match
 * it. Fine for every rank<=2 matmul and for head slices (ld > logical columns); C must not alias A
 * or B. */
void gemmFloat32(gemmOperand_t a, gemmOperand_t b, float *c, size_t ldc, size_t m, size_t n,
                 size_t k, const float *biasSeed);

#endif // ODT_GEMM_FLOAT32_H
