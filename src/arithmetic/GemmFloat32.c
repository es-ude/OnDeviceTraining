#define SOURCE_FILE "GEMM_FLOAT32"

#include "GemmFloat32.h"
#include "StorageApi.h"

#include <string.h>

void gemmFloat32Direct(gemmOperand_t a, gemmOperand_t b, float *c, size_t ldc, size_t m, size_t n,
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

/* The rows [row0, row0 + rows) x columns [col0, col0 + cols) of C by the direct loop. */
static void gemmDirectBlock(gemmOperand_t a, gemmOperand_t b, float *c, size_t ldc, size_t row0,
                            size_t rows, size_t col0, size_t cols, size_t k,
                            const float *biasSeed) {
    a.data += row0 * (a.transposed ? 1 : a.ld);
    b.data += col0 * (b.transposed ? b.ld : 1);
    gemmFloat32Direct(a, b, c + row0 * ldc + col0, ldc, rows, cols, k,
                      biasSeed != NULL ? biasSeed + col0 : NULL);
}

void gemmFloat32Scalar4x4(gemmOperand_t a, gemmOperand_t b, float *c, size_t ldc, size_t m,
                          size_t n, size_t k, const float *biasSeed) {
    size_t aRowStep = a.transposed ? 1 : a.ld;
    size_t aDepthStep = a.transposed ? a.ld : 1;
    size_t bDepthStep = b.transposed ? 1 : b.ld;
    size_t bColumnStep = b.transposed ? b.ld : 1;
    size_t mTiles = m - m % 4;
    size_t nTiles = n - n % 4;

    for (size_t row = 0; row < mTiles; row += 4) {
        for (size_t column = 0; column < nTiles; column += 4) {
            /* The unroll pragmas let gcc keep acc in 16 FP registers; without them arm-gcc 10 at
             * -O2 keeps it in memory and loads and stores it per multiply-add. */
            float acc[4][4];
#pragma GCC unroll 4
            for (size_t i = 0; i < 4; i++) {
#pragma GCC unroll 4
                for (size_t j = 0; j < 4; j++) {
                    acc[i][j] = biasSeed != NULL ? biasSeed[column + j] : 0.0f;
                }
            }
            const float *aTile = a.data + row * aRowStep;
            const float *bTile = b.data + column * bColumnStep;
            for (size_t depth = 0; depth < k; depth++) {
                const float *aDepth = aTile + depth * aDepthStep;
                const float *bDepth = bTile + depth * bDepthStep;
                float aValues[4];
                float bValues[4];
#pragma GCC unroll 4
                for (size_t i = 0; i < 4; i++) {
                    aValues[i] = aDepth[i * aRowStep];
                    bValues[i] = bDepth[i * bColumnStep];
                }
#pragma GCC unroll 4
                for (size_t i = 0; i < 4; i++) {
#pragma GCC unroll 4
                    for (size_t j = 0; j < 4; j++) {
                        acc[i][j] += aValues[i] * bValues[j];
                    }
                }
            }
#pragma GCC unroll 4
            for (size_t i = 0; i < 4; i++) {
#pragma GCC unroll 4
                for (size_t j = 0; j < 4; j++) {
                    c[(row + i) * ldc + column + j] = acc[i][j];
                }
            }
        }
        if (nTiles < n) {
            gemmDirectBlock(a, b, c, ldc, row, 4, nTiles, n - nTiles, k, biasSeed);
        }
    }
    if (mTiles < m) {
        gemmDirectBlock(a, b, c, ldc, mTiles, m - mTiles, 0, n, k, biasSeed);
    }
}

/* Packed panels, the lane broadcast and the vector tile are tuned and measured on 64-bit hosts
 * only. Every other target (MCUs: no SIMD, small RAM, no scratch) runs the 4 x 4 scalar tile or
 * the direct loop. The tile wins where its 16 accumulators fit in FP registers; without an FPU
 * each multiply-add is a library call and the tile gains next to nothing (rig numbers in
 * examples/matmul_bench/README.md). So the default is the tile on an M-profile core with a
 * single-precision FPU (__ARM_FP bit 2: M4F, M33, M7 built with an FPU; never M0+ or M3, and not
 * a soft-float build of an FPU core), else the direct loop. ODT_GEMM_TILE=1 or =0 forces either
 * one, for an A/B on the rig. */
#if !defined(ODT_GEMM_TILE)
#if defined(__arm__) && defined(__ARM_ARCH_PROFILE) && __ARM_ARCH_PROFILE == 'M' &&                \
    defined(__ARM_FP) && (__ARM_FP & 0x4)
#define ODT_GEMM_TILE 1
#else
#define ODT_GEMM_TILE 0
#endif
#endif

#if defined(__x86_64__) || defined(__aarch64__)

/* Four floats (eight under AVX2) operated on lane by lane: each lane rounds exactly like the scalar
 * `+=` and `*`, so a vector accumulator keeps the per-element bits. GNU vector extension (gcc and
 * clang; the framework already needs a GNU-compatible compiler); a target without SIMD lowers it to
 * scalar code. Plain C left gcc vectorising the k loop instead of the tile's columns. gemmLanesU_t
 * is the unaligned, aliasing view for loads and stores; memcpy kept the accumulators on the stack.
 */
#if defined(__AVX2__)
#define GEMM_FLOAT32_LANES 8
#else
#define GEMM_FLOAT32_LANES 4
#endif
typedef float gemmLanes_t __attribute__((vector_size(GEMM_FLOAT32_LANES * sizeof(float))));
typedef float gemmLanesU_t __attribute__((vector_size(GEMM_FLOAT32_LANES * sizeof(float)),
                                          aligned(sizeof(float)), may_alias));
#define GEMM_FLOAT32_VECTORS (GEMM_FLOAT32_NR / GEMM_FLOAT32_LANES)
_Static_assert(GEMM_FLOAT32_NR % GEMM_FLOAT32_LANES == 0, "NR must be a multiple of the lanes");
_Static_assert(GEMM_FLOAT32_NC % GEMM_FLOAT32_NR == 0, "a column block must be whole panels");

static size_t minSize(size_t x, size_t y) {
    return x < y ? x : y;
}

static size_t roundUp(size_t value, size_t multiple) {
    return (value + multiple - 1) / multiple * multiple;
}

/* One MR x NR block of C over kc depths of packed panels: per depth, aPanel holds MR A values each
 * already broadcast to the lanes and bPanel holds NR B values. Each accumulator starts from init
 * (row i at init + i * initRowStep, so a row step of 0 broadcasts a seed row; NULL starts from 0)
 * and takes the kc terms in depth order, so a K block continues each element's sequential sum
 * where the previous block left it in C. */
static inline void gemmTile(const float *aPanel, const float *bPanel, size_t kc, const float *init,
                            size_t initRowStep, float *c, size_t ldc) {
    gemmLanes_t acc[GEMM_FLOAT32_MR][GEMM_FLOAT32_VECTORS];
    for (size_t i = 0; i < GEMM_FLOAT32_MR; i++) {
        for (size_t v = 0; v < GEMM_FLOAT32_VECTORS; v++) {
            if (init != NULL) {
                acc[i][v] =
                    *(const gemmLanesU_t *)(init + i * initRowStep + GEMM_FLOAT32_LANES * v);
            } else {
                acc[i][v] = (gemmLanes_t){0.0f};
            }
        }
    }
#pragma GCC unroll 4
    for (size_t depth = 0; depth < kc; depth++) {
        const float *aDepth = aPanel + depth * GEMM_FLOAT32_MR * GEMM_FLOAT32_LANES;
        const float *bDepth = bPanel + depth * GEMM_FLOAT32_NR;
        gemmLanes_t bLanes[GEMM_FLOAT32_VECTORS];
        for (size_t v = 0; v < GEMM_FLOAT32_VECTORS; v++) {
            bLanes[v] = *(const gemmLanesU_t *)(bDepth + GEMM_FLOAT32_LANES * v);
        }
        for (size_t i = 0; i < GEMM_FLOAT32_MR; i++) {
            gemmLanes_t aLanes = *(const gemmLanesU_t *)(aDepth + GEMM_FLOAT32_LANES * i);
            for (size_t v = 0; v < GEMM_FLOAT32_VECTORS; v++) {
                acc[i][v] += aLanes * bLanes[v];
            }
        }
    }
    for (size_t i = 0; i < GEMM_FLOAT32_MR; i++) {
        for (size_t v = 0; v < GEMM_FLOAT32_VECTORS; v++) {
            *(gemmLanesU_t *)(c + i * ldc + GEMM_FLOAT32_LANES * v) = acc[i][v];
        }
    }
}

/* A tile cut by the edge of C: it runs on a full local tile whose rows and columns past the edge
 * start at 0 and are dropped, so the elements inside see the same terms in the same order. */
static void gemmPartialTile(const float *aPanel, const float *bPanel, size_t kc, const float *init,
                            size_t initRowStep, float *c, size_t ldc, size_t rows, size_t columns) {
    float tile[GEMM_FLOAT32_MR * GEMM_FLOAT32_NR] = {0};
    if (init != NULL) {
        for (size_t i = 0; i < rows; i++) {
            memcpy(tile + i * GEMM_FLOAT32_NR, init + i * initRowStep, columns * sizeof(float));
        }
    }
    gemmTile(aPanel, bPanel, kc, tile, GEMM_FLOAT32_NR, tile, GEMM_FLOAT32_NR);
    for (size_t i = 0; i < rows; i++) {
        memcpy(c + i * ldc, tile + i * GEMM_FLOAT32_NR, columns * sizeof(float));
    }
}

/* op(B)[k0 .. k0+kc) x [n0 .. n0+nc) as NR-column panels, each kc depths of NR floats; columns
 * past nc are 0. Packing reads a transposed B down its stored rows, so the tile never gathers. */
static void packB(gemmOperand_t b, size_t k0, size_t kc, size_t n0, size_t nc, float *packed) {
    for (size_t p = 0; p < nc; p += GEMM_FLOAT32_NR) {
        size_t width = minSize(GEMM_FLOAT32_NR, nc - p);
        float *panel = packed + p * kc;
        if (b.transposed) {
            if (width < GEMM_FLOAT32_NR) {
                memset(panel, 0, kc * GEMM_FLOAT32_NR * sizeof(float));
            }
            for (size_t j = 0; j < width; j++) {
                const float *stored = b.data + (n0 + p + j) * b.ld + k0;
                for (size_t depth = 0; depth < kc; depth++) {
                    panel[depth * GEMM_FLOAT32_NR + j] = stored[depth];
                }
            }
        } else {
            for (size_t depth = 0; depth < kc; depth++) {
                float *dst = panel + depth * GEMM_FLOAT32_NR;
                memcpy(dst, b.data + (k0 + depth) * b.ld + n0 + p, width * sizeof(float));
                memset(dst + width, 0, (GEMM_FLOAT32_NR - width) * sizeof(float));
            }
        }
    }
}

/* op(A)[row0 .. row0+rows) x [k0 .. k0+kc) as one MR-row panel: kc depths of MR values, each
 * written once per lane, so the tile loads a broadcast A value instead of shuffling one (a shuffle
 * competes with the multiplies on x86). Rows past `rows` are 0. One panel at a time stays in L1
 * while it meets every B panel; packing a block of rows first measured slower. */
static void packAPanel(gemmOperand_t a, size_t row0, size_t rows, size_t k0, size_t kc,
                       float *panel) {
    size_t rowStep = a.transposed ? 1 : a.ld;
    size_t depthStep = a.transposed ? a.ld : 1;
    const float *base = a.data + row0 * rowStep + k0 * depthStep;
    if (rows < GEMM_FLOAT32_MR) {
        memset(panel, 0, kc * GEMM_FLOAT32_MR * GEMM_FLOAT32_LANES * sizeof(float));
    }
    for (size_t depth = 0; depth < kc; depth++) {
        const float *src = base + depth * depthStep;
        float *dst = panel + depth * GEMM_FLOAT32_MR * GEMM_FLOAT32_LANES;
        for (size_t i = 0; i < rows; i++) {
            float value = src[i * rowStep];
            gemmLanes_t lanes = {0.0f};
            for (size_t l = 0; l < GEMM_FLOAT32_LANES; l++) {
                lanes[l] = value;
            }
            *(gemmLanesU_t *)(dst + GEMM_FLOAT32_LANES * i) = lanes;
        }
    }
}

void gemmFloat32(gemmOperand_t a, gemmOperand_t b, float *c, size_t ldc, size_t m, size_t n,
                 size_t k, const float *biasSeed) {
    /* Sized to this call (at most one KC x NC block of B and one A panel): a fixed block-sized
     * buffer costs a small call (an attention product) more zeroing than its multiplies. */
    size_t kcMax = minSize(GEMM_FLOAT32_KC, k);
    size_t bFloats = kcMax * roundUp(minSize(GEMM_FLOAT32_NC, n), GEMM_FLOAT32_NR);
    size_t aFloats = kcMax * GEMM_FLOAT32_MR * GEMM_FLOAT32_LANES;
    /* k = 0 needs no scratch (reserveMemory(0) may return NULL); nothing is packed then. */
    float *packedB = NULL;
    float *aPanel = NULL;
    if (bFloats + aFloats > 0) {
        packedB = reserveMemory((bFloats + aFloats) * sizeof(float));
        aPanel = packedB + bFloats;
    }

    for (size_t n0 = 0; n0 < n; n0 += GEMM_FLOAT32_NC) {
        size_t nc = minSize(GEMM_FLOAT32_NC, n - n0);
        /* K blocks run in order outside the row loop and each continues the sums in C, so every
         * element still adds its k terms in order 0..k-1. At k = 0 one empty block writes seeds. */
        for (size_t k0 = 0; k0 < k || k0 == 0; k0 += GEMM_FLOAT32_KC) {
            size_t kc = minSize(GEMM_FLOAT32_KC, k - k0);
            packB(b, k0, kc, n0, nc, packedB);
            for (size_t row = 0; row < m; row += GEMM_FLOAT32_MR) {
                size_t rows = minSize(GEMM_FLOAT32_MR, m - row);
                packAPanel(a, row, rows, k0, kc, aPanel);
                for (size_t jr = 0; jr < nc; jr += GEMM_FLOAT32_NR) {
                    size_t columns = minSize(GEMM_FLOAT32_NR, nc - jr);
                    const float *bPanel = packedB + jr * kc;
                    float *cTile = c + row * ldc + n0 + jr;
                    const float *init = cTile;
                    size_t initRowStep = ldc;
                    if (k0 == 0) {
                        init = biasSeed != NULL ? biasSeed + n0 + jr : NULL;
                        initRowStep = 0;
                    }
                    if (rows == GEMM_FLOAT32_MR && columns == GEMM_FLOAT32_NR) {
                        gemmTile(aPanel, bPanel, kc, init, initRowStep, cTile, ldc);
                    } else {
                        gemmPartialTile(aPanel, bPanel, kc, init, initRowStep, cTile, ldc, rows,
                                        columns);
                    }
                }
            }
        }
    }
    freeReservedMemory(packedB);
}

#elif ODT_GEMM_TILE

void gemmFloat32(gemmOperand_t a, gemmOperand_t b, float *c, size_t ldc, size_t m, size_t n,
                 size_t k, const float *biasSeed) {
    gemmFloat32Scalar4x4(a, b, c, ldc, m, n, k, biasSeed);
}

#else

void gemmFloat32(gemmOperand_t a, gemmOperand_t b, float *c, size_t ldc, size_t m, size_t n,
                 size_t k, const float *biasSeed) {
    gemmFloat32Direct(a, b, c, ldc, m, n, k, biasSeed);
}

#endif
