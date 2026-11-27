#define SOURCE_FILE "GEMM_FLOAT32"

#include "GemmFloat32.h"

#include <string.h>

/* Four floats operated on lane by lane: each lane rounds exactly like the scalar `+=` and `*`, so
 * a vector accumulator keeps the per-element bits. GNU vector extension (gcc and clang; the
 * framework already needs a GNU-compatible compiler); a target without SIMD lowers it to scalar
 * code. Plain C left gcc vectorising the k loop instead of the tile's columns. */
typedef float gemmLanes_t __attribute__((vector_size(4 * sizeof(float))));
#define GEMM_FLOAT32_VECTORS (GEMM_FLOAT32_NR / 4)
_Static_assert(GEMM_FLOAT32_NR % 4 == 0, "GEMM_FLOAT32_NR must be a multiple of the 4 lanes");

/* One MR x NR block of C, its accumulators kept in locals across the whole k loop. Each
 * accumulator starts from its seed and takes its k terms in order 0..k-1, the same order as
 * gemmEdge, so tile and edge elements carry the naive kernel's bits. Called with a literal
 * bColumnStep of 1 for a row-major B, so a B row segment is one contiguous load. */
static inline void gemmTile(const float *a, size_t aRowStep, size_t aDepthStep, const float *b,
                            size_t bDepthStep, size_t bColumnStep, float *c, size_t ldc, size_t k,
                            const float *seed) {
    gemmLanes_t acc[GEMM_FLOAT32_MR][GEMM_FLOAT32_VECTORS];
    for (size_t i = 0; i < GEMM_FLOAT32_MR; i++) {
        for (size_t v = 0; v < GEMM_FLOAT32_VECTORS; v++) {
            if (seed != NULL) {
                memcpy(&acc[i][v], seed + 4 * v, sizeof(gemmLanes_t));
            } else {
                acc[i][v] = (gemmLanes_t){0.0f, 0.0f, 0.0f, 0.0f};
            }
        }
    }
    for (size_t depth = 0; depth < k; depth++) {
        const float *bRow = b + depth * bDepthStep;
        gemmLanes_t bLanes[GEMM_FLOAT32_VECTORS];
        for (size_t v = 0; v < GEMM_FLOAT32_VECTORS; v++) {
            if (bColumnStep == 1) {
                memcpy(&bLanes[v], bRow + 4 * v, sizeof(gemmLanes_t));
            } else {
                const float *bColumns = bRow + 4 * v * bColumnStep;
                bLanes[v] = (gemmLanes_t){bColumns[0], bColumns[bColumnStep],
                                          bColumns[2 * bColumnStep], bColumns[3 * bColumnStep]};
            }
        }
        for (size_t i = 0; i < GEMM_FLOAT32_MR; i++) {
            float aValue = a[i * aRowStep + depth * aDepthStep];
            gemmLanes_t aLanes = {aValue, aValue, aValue, aValue};
            for (size_t v = 0; v < GEMM_FLOAT32_VECTORS; v++) {
                acc[i][v] += aLanes * bLanes[v];
            }
        }
    }
    for (size_t i = 0; i < GEMM_FLOAT32_MR; i++) {
        for (size_t v = 0; v < GEMM_FLOAT32_VECTORS; v++) {
            memcpy(c + i * ldc + 4 * v, &acc[i][v], sizeof(gemmLanes_t));
        }
    }
}

/* The rows [rowBegin, rowEnd) x columns [columnBegin, columnEnd) one element at a time. */
static void gemmEdge(const float *a, size_t aRowStep, size_t aDepthStep, const float *b,
                     size_t bDepthStep, size_t bColumnStep, float *c, size_t ldc, size_t rowBegin,
                     size_t rowEnd, size_t columnBegin, size_t columnEnd, size_t k,
                     const float *biasSeed) {
    for (size_t row = rowBegin; row < rowEnd; row++) {
        const float *aRow = a + row * aRowStep;
        for (size_t column = columnBegin; column < columnEnd; column++) {
            const float *bColumn = b + column * bColumnStep;
            float acc = biasSeed != NULL ? biasSeed[column] : 0.0f;
            for (size_t depth = 0; depth < k; depth++) {
                acc += aRow[depth * aDepthStep] * bColumn[depth * bDepthStep];
            }
            c[row * ldc + column] = acc;
        }
    }
}

void gemmFloat32(gemmOperand_t a, gemmOperand_t b, float *c, size_t ldc, size_t m, size_t n,
                 size_t k, const float *biasSeed) {
    size_t aRowStep = a.transposed ? 1 : a.ld;
    size_t aDepthStep = a.transposed ? a.ld : 1;
    size_t bDepthStep = b.transposed ? 1 : b.ld;
    size_t bColumnStep = b.transposed ? b.ld : 1;
    size_t mFull = m - m % GEMM_FLOAT32_MR;
    size_t nFull = n - n % GEMM_FLOAT32_NR;

    for (size_t row = 0; row < mFull; row += GEMM_FLOAT32_MR) {
        const float *aTile = a.data + row * aRowStep;
        for (size_t column = 0; column < nFull; column += GEMM_FLOAT32_NR) {
            const float *seed = biasSeed != NULL ? biasSeed + column : NULL;
            float *cTile = c + row * ldc + column;
            if (b.transposed) {
                gemmTile(aTile, aRowStep, aDepthStep, b.data + column * b.ld, 1, b.ld, cTile, ldc,
                         k, seed);
            } else {
                gemmTile(aTile, aRowStep, aDepthStep, b.data + column, b.ld, 1, cTile, ldc, k,
                         seed);
            }
        }
    }
    gemmEdge(a.data, aRowStep, aDepthStep, b.data, bDepthStep, bColumnStep, c, ldc, 0, mFull, nFull,
             n, k, biasSeed);
    gemmEdge(a.data, aRowStep, aDepthStep, b.data, bDepthStep, bColumnStep, c, ldc, mFull, m, 0, n,
             k, biasSeed);
}
