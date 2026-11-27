#define SOURCE_FILE "GEMM_FLOAT32"

#include "GemmFloat32.h"

void gemmFloat32(gemmOperand_t a, gemmOperand_t b, float *c, size_t ldc, size_t m, size_t n,
                 size_t k, const float *biasSeed) {
    size_t aRowStep = a.transposed ? 1 : a.ld;
    size_t aDepthStep = a.transposed ? a.ld : 1;
    size_t bDepthStep = b.transposed ? 1 : b.ld;
    size_t bColumnStep = b.transposed ? b.ld : 1;

    for (size_t row = 0; row < m; row++) {
        const float *aRow = a.data + row * aRowStep;
        for (size_t column = 0; column < n; column++) {
            const float *bColumn = b.data + column * bColumnStep;
            float acc = biasSeed != NULL ? biasSeed[column] : 0.0f;
            for (size_t depth = 0; depth < k; depth++) {
                acc += aRow[depth * aDepthStep] * bColumn[depth * bDepthStep];
            }
            c[row * ldc + column] = acc;
        }
    }
}
