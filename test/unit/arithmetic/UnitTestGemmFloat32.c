#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "GemmFloat32.h"
#include "Matmul.h"
#include "MatmulReference.h"
#include "StorageApi.h"
#include "Tensor.h"
#include "unity.h"

void setUp() {}
void tearDown() {}

#define LD_PAD 3
#define LDC_PAD 2

static uint32_t lcgState;

/* Fractional values with many mantissa bits, so a fused or reordered sum moves the bits. */
static float nextFraction(void) {
    lcgState = lcgState * 1664525u + 1013904223u;
    return (float)((int32_t)(lcgState >> 8) - (1 << 23)) / 1048576.0f;
}

static uint32_t nextInt(uint32_t lo, uint32_t hi) {
    lcgState = lcgState * 1664525u + 1013904223u;
    return lo + (lcgState >> 8) % (hi - lo + 1);
}

typedef struct {
    size_t dims[2];
    size_t order[2];
    shape_t shape;
    quantization_t q;
    tensor_t tensor;
} floatMatrix_t;

static void floatMatrixInit(floatMatrix_t *mat, float *data, size_t rows, size_t cols) {
    mat->dims[0] = rows;
    mat->dims[1] = cols;
    mat->order[0] = 0;
    mat->order[1] = 1;
    mat->shape = (shape_t){
        .dimensions = mat->dims, .orderOfDimensions = mat->order, .numberOfDimensions = 2};
    mat->q = (quantization_t){.type = FLOAT32};
    mat->tensor = (tensor_t){
        .data = (uint8_t *)data, .shape = &mat->shape, .quantization = &mat->q, .sparsity = NULL};
}

typedef struct {
    size_t dims[1];
    size_t order[1];
    shape_t shape;
    quantization_t q;
    tensor_t tensor;
} floatVector_t;

static void floatVectorInit(floatVector_t *vec, float *data, size_t length) {
    vec->dims[0] = length;
    vec->order[0] = 0;
    vec->shape = (shape_t){
        .dimensions = vec->dims, .orderOfDimensions = vec->order, .numberOfDimensions = 1};
    vec->q = (quantization_t){.type = FLOAT32};
    vec->tensor = (tensor_t){
        .data = (uint8_t *)data, .shape = &vec->shape, .quantization = &vec->q, .sparsity = NULL};
}

/* Stores the logical [rows x cols] matrix as a gemm operand: row-major with ld = cols + LD_PAD,
 * or (transposed) as its [cols x rows] transpose with ld = rows + LD_PAD. The padding is NaN, so
 * a wrong stride poisons the result. */
static gemmOperand_t paddedOperand(const float *logical, size_t rows, size_t cols, bool transposed,
                                   float **storage) {
    size_t physRows = transposed ? cols : rows;
    size_t physCols = transposed ? rows : cols;
    size_t ld = physCols + LD_PAD;
    float *buf = reserveMemory(physRows * ld * sizeof(float));
    TEST_ASSERT_NOT_NULL(buf);
    for (size_t i = 0; i < physRows * ld; i++) {
        buf[i] = NAN;
    }
    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            size_t index = transposed ? c * ld + r : r * ld + c;
            buf[index] = logical[r * cols + c];
        }
    }
    *storage = buf;
    return (gemmOperand_t){.data = buf, .ld = ld, .transposed = transposed};
}

static void referenceProduct(float *a, float *b, float *bias, float *out, size_t m, size_t n,
                             size_t k) {
    floatMatrix_t aMat, bMat, outMat;
    floatVector_t biasVec;
    floatMatrixInit(&aMat, a, m, k);
    floatMatrixInit(&bMat, b, k, n);
    floatMatrixInit(&outMat, out, m, n);
    floatVectorInit(&biasVec, bias, n);
    matmulFloat32Reference(&aMat.tensor, &bMat.tensor, &outMat.tensor,
                           bias != NULL ? &biasVec.tensor : NULL);
}

typedef void (*gemmKernel_t)(gemmOperand_t, gemmOperand_t, float *, size_t, size_t, size_t, size_t,
                             const float *);

static void assertKernelMatchesReference(gemmKernel_t kernel, size_t m, size_t n, size_t k,
                                         bool aTransposed, bool bTransposed, bool withBias) {
    float *a = reserveMemory(m * k * sizeof(float));
    float *b = reserveMemory(k * n * sizeof(float));
    float *bias = reserveMemory(n * sizeof(float));
    float *expected = reserveMemory(m * n * sizeof(float));
    size_t ldc = n + LDC_PAD;
    float *c = reserveMemory(m * ldc * sizeof(float));
    TEST_ASSERT_TRUE(a != NULL && b != NULL && bias != NULL && expected != NULL && c != NULL);
    for (size_t i = 0; i < m * k; i++) {
        a[i] = nextFraction();
    }
    for (size_t i = 0; i < k * n; i++) {
        b[i] = nextFraction();
    }
    for (size_t i = 0; i < n; i++) {
        bias[i] = nextFraction();
    }
    const float sentinel = -12345.5f;
    for (size_t i = 0; i < m * ldc; i++) {
        c[i] = sentinel;
    }

    float *aStorage, *bStorage;
    gemmOperand_t aOp = paddedOperand(a, m, k, aTransposed, &aStorage);
    gemmOperand_t bOp = paddedOperand(b, k, n, bTransposed, &bStorage);
    referenceProduct(a, b, withBias ? bias : NULL, expected, m, n, k);
    kernel(aOp, bOp, c, ldc, m, n, k, withBias ? bias : NULL);

    for (size_t r = 0; r < m; r++) {
        TEST_ASSERT_EQUAL_MEMORY(&expected[r * n], &c[r * ldc], n * sizeof(float));
        for (size_t p = n; p < ldc; p++) {
            TEST_ASSERT_EQUAL_FLOAT(sentinel, c[r * ldc + p]);
        }
    }
    freeReservedMemory(aStorage);
    freeReservedMemory(bStorage);
    freeReservedMemory(a);
    freeReservedMemory(b);
    freeReservedMemory(bias);
    freeReservedMemory(expected);
    freeReservedMemory(c);
}

static void assertGemmMatchesReference(size_t m, size_t n, size_t k, bool aTransposed,
                                       bool bTransposed, bool withBias) {
    assertKernelMatchesReference(gemmFloat32, m, n, k, aTransposed, bTransposed, withBias);
}

void testGemmFloat32AllTransposeCombosWithPaddedLdMatchReference() {
    const size_t sizes[][3] = {{1, 1, 1}, {5, 7, 3}, {99, 99, 64}, {13, 192, 64}};
    lcgState = 12345u;
    for (size_t s = 0; s < sizeof(sizes) / sizeof(sizes[0]); s++) {
        for (int combo = 0; combo < 4; combo++) {
            for (int withBias = 0; withBias < 2; withBias++) {
                assertGemmMatchesReference(sizes[s][0], sizes[s][1], sizes[s][2], combo & 1,
                                           (combo >> 1) & 1, withBias);
            }
        }
    }
}

/* One full register tile plus an edge row and column, so both paths are order-pinned. */
#define ORDER_M (GEMM_FLOAT32_MR + 1)
#define ORDER_N (GEMM_FLOAT32_NR + 1)
#define ORDER_K 8192

/* Products are exact integers below 2^12, so fusing a product into the add cannot move a bit;
 * the partial sums pass 2^24, where the float spacing is 2, so every add of an odd product rounds
 * and only the 0..k-1 order reproduces the reference. */
void testGemmFloat32KeepsTheNaiveSummationOrder() {
    static float a[ORDER_M * ORDER_K];
    static float b[ORDER_K * ORDER_N];
    float bias[ORDER_N];
    float expected[ORDER_M * ORDER_N];
    float c[ORDER_M * ORDER_N];
    lcgState = 777u;
    for (size_t i = 0; i < ORDER_M * ORDER_K; i++) {
        a[i] = (float)nextInt(33, 63);
    }
    for (size_t i = 0; i < ORDER_K * ORDER_N; i++) {
        b[i] = (float)nextInt(33, 63);
    }
    for (size_t i = 0; i < ORDER_N; i++) {
        bias[i] = (float)nextInt(0, 9) - 4.0f;
    }

    referenceProduct(a, b, bias, expected, ORDER_M, ORDER_N, ORDER_K);
    gemmFloat32((gemmOperand_t){.data = a, .ld = ORDER_K, .transposed = false},
                (gemmOperand_t){.data = b, .ld = ORDER_N, .transposed = false}, c, ORDER_N, ORDER_M,
                ORDER_N, ORDER_K, bias);
    TEST_ASSERT_EQUAL_MEMORY(expected, c, sizeof(c));

    bool reversedDiffers = false;
    for (size_t r = 0; r < ORDER_M; r++) {
        for (size_t col = 0; col < ORDER_N; col++) {
            volatile float reversed = bias[col];
            for (size_t p = ORDER_K; p-- > 0;) {
                reversed += a[r * ORDER_K + p] * b[p * ORDER_N + col];
            }
            reversedDiffers |= reversed != expected[r * ORDER_N + col];
        }
    }
    TEST_ASSERT_TRUE_MESSAGE(reversedDiffers, "operands too tame: a reversed sum keeps the bits");
}

/* Every split of m and n into full register tiles plus an edge row and/or column remainder. */
void testGemmFloat32EdgeTilesMatchReference() {
    lcgState = 2468u;
    for (size_t m = 1; m <= 2 * GEMM_FLOAT32_MR + 1; m++) {
        for (size_t n = 1; n <= 2 * GEMM_FLOAT32_NR + 1; n++) {
            for (int combo = 0; combo < 4; combo++) {
                for (int withBias = 0; withBias < 2; withBias++) {
                    assertGemmMatchesReference(m, n, 7, combo & 1, (combo >> 1) & 1, withBias);
                }
            }
        }
    }
}

/* k on both sides of a K-block boundary and over several blocks, n past one column block, with an
 * edge row and an edge column: every element's partial sum must carry through C from one K block
 * to the next, the bias seed only at the first. */
void testGemmFloat32AcrossKBlocksMatchesReference() {
    const size_t ks[] = {GEMM_FLOAT32_KC - 1, GEMM_FLOAT32_KC, GEMM_FLOAT32_KC + 1,
                         3 * GEMM_FLOAT32_KC + 5};
    const size_t m = 3 * GEMM_FLOAT32_MR + 1;
    const size_t n = GEMM_FLOAT32_NC + GEMM_FLOAT32_NR + 3;
    lcgState = 1357u;
    for (size_t s = 0; s < sizeof(ks) / sizeof(ks[0]); s++) {
        for (int combo = 0; combo < 4; combo++) {
            assertGemmMatchesReference(m, n, ks[s], combo & 1, (combo >> 1) & 1, true);
        }
    }
}

/* The loop every target other than a 64-bit host runs; called directly so CI pins it as well. */
void testGemmFloat32DirectMatchesReference() {
    const size_t sizes[][3] = {{1, 1, 1}, {5, 7, 3}, {99, 99, 64}, {13, 192, 64}};
    lcgState = 9753u;
    for (size_t s = 0; s < sizeof(sizes) / sizeof(sizes[0]); s++) {
        for (int combo = 0; combo < 4; combo++) {
            for (int withBias = 0; withBias < 2; withBias++) {
                assertKernelMatchesReference(gemmFloat32Direct, sizes[s][0], sizes[s][1],
                                             sizes[s][2], combo & 1, (combo >> 1) & 1, withBias);
            }
        }
    }
}

/* The 4 x 4 scalar tile an MCU build may pick instead of the direct loop: whole tiles, an edge
 * row and column, and the k lengths of the KWT products. Called directly so CI pins it. */
void testGemmFloat32Scalar4x4MatchesReference() {
    const size_t sizes[][3] = {{1, 1, 1}, {4, 4, 9}, {5, 7, 3}, {99, 99, 64}, {13, 192, 64}};
    lcgState = 3141u;
    for (size_t s = 0; s < sizeof(sizes) / sizeof(sizes[0]); s++) {
        for (int combo = 0; combo < 4; combo++) {
            for (int withBias = 0; withBias < 2; withBias++) {
                assertKernelMatchesReference(gemmFloat32Scalar4x4, sizes[s][0], sizes[s][1],
                                             sizes[s][2], combo & 1, (combo >> 1) & 1, withBias);
            }
        }
    }
}

#define DW_BATCH 37
#define DW_IN 19
#define DW_OUT 11

static void fillFractions(float *data, size_t count) {
    for (size_t i = 0; i < count; i++) {
        data[i] = nextFraction();
    }
}

/* Linear passes X [batch, in] as a {1,0} view for dW = Xᵀ · dY and W [out, in] as one for the
 * forward X · Wᵀ; a single sample arrives as a rank-1 row. */
void testMatmulFloat32TensorsRoutesTransposedViewsThroughGemm() {
    float x[DW_BATCH * DW_IN];
    float dY[DW_BATCH * DW_OUT];
    float w[DW_OUT * DW_IN];
    float expected[DW_BATCH * DW_OUT];
    float actual[DW_BATCH * DW_OUT];
    lcgState = 4242u;
    fillFractions(x, DW_BATCH * DW_IN);
    fillFractions(dY, DW_BATCH * DW_OUT);
    fillFractions(w, DW_OUT * DW_IN);

    floatMatrix_t xT, dYMat, expectedMat, actualMat;
    floatMatrixInit(&xT, x, DW_BATCH, DW_IN);
    transposeTensor(&xT.tensor, 0, 1);
    floatMatrixInit(&dYMat, dY, DW_BATCH, DW_OUT);
    floatMatrixInit(&expectedMat, expected, DW_IN, DW_OUT);
    floatMatrixInit(&actualMat, actual, DW_IN, DW_OUT);
    matmulFloat32Reference(&xT.tensor, &dYMat.tensor, &expectedMat.tensor, NULL);
    matmulFloat32Tensors(&xT.tensor, &dYMat.tensor, &actualMat.tensor);
    TEST_ASSERT_EQUAL_MEMORY(expected, actual, DW_IN * DW_OUT * sizeof(float));

    floatMatrix_t xMat, wT;
    floatMatrixInit(&xMat, x, DW_BATCH, DW_IN);
    floatMatrixInit(&wT, w, DW_OUT, DW_IN);
    transposeTensor(&wT.tensor, 0, 1);
    floatMatrixInit(&expectedMat, expected, DW_BATCH, DW_OUT);
    floatMatrixInit(&actualMat, actual, DW_BATCH, DW_OUT);
    matmulFloat32Reference(&xMat.tensor, &wT.tensor, &expectedMat.tensor, NULL);
    matmulFloat32Tensors(&xMat.tensor, &wT.tensor, &actualMat.tensor);
    TEST_ASSERT_EQUAL_MEMORY(expected, actual, DW_BATCH * DW_OUT * sizeof(float));

    floatVector_t sample, expectedVec, actualVec;
    floatVectorInit(&sample, x, DW_IN);
    floatVectorInit(&expectedVec, expected, DW_OUT);
    floatVectorInit(&actualVec, actual, DW_OUT);
    matmulFloat32Reference(&sample.tensor, &wT.tensor, &expectedVec.tensor, NULL);
    matmulFloat32Tensors(&sample.tensor, &wT.tensor, &actualVec.tensor);
    TEST_ASSERT_EQUAL_MEMORY(expected, actual, DW_OUT * sizeof(float));
}

int main() {
    UNITY_BEGIN();
    RUN_TEST(testGemmFloat32AllTransposeCombosWithPaddedLdMatchReference);
    RUN_TEST(testGemmFloat32KeepsTheNaiveSummationOrder);
    RUN_TEST(testGemmFloat32EdgeTilesMatchReference);
    RUN_TEST(testGemmFloat32AcrossKBlocksMatchesReference);
    RUN_TEST(testGemmFloat32DirectMatchesReference);
    RUN_TEST(testGemmFloat32Scalar4x4MatchesReference);
    RUN_TEST(testMatmulFloat32TensorsRoutesTransposedViewsThroughGemm);
    return UNITY_END();
}
