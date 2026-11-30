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

/* The register tile of gemmFloat32 on 64-bit hosts (other targets: see gemmFloat32Direct): an MR
 * x NR block of C is accumulated in locals over a K block. On packed operands 6 x 8 measured
 * fastest with gcc on x86-64 (SSE2): its 12 accumulators, 2 B vectors and a product fit the 16
 * vector registers (8 x 8 spills). It was not tuned for MCU cores. Tiles cut by the edge of C run
 * on a zero-padded local tile with the same summation order. NR is a multiple of the lanes. An
 * AVX2 build (examples_release_v3) has 8-float lanes and NR = 16: 6 x 16 takes the same 12
 * accumulators in the 16 ymm registers. */
#define GEMM_FLOAT32_MR 6
#if defined(__AVX2__)
#define GEMM_FLOAT32_NR 16
#else
#define GEMM_FLOAT32_NR 8
#endif

/* Cache blocks: per call, a KC x NC block of op(B) is packed into NR-column panels and op(A) one
 * MR-row panel at a time (4 floats per value, one per lane), in scratch from reserveMemory that
 * is sized to the call and freed before return. A k longer than KC runs in K blocks that carry
 * each element's partial sum through C. With KC = 256 an A panel (24 KiB) and a B panel (8 KiB)
 * share a 48 KiB L1; NC = 256 takes every width up to 256 in one block. On x86-64 the speed is flat
 * within 0.5 % for KC 128..512 and NC 256..512. At most 280 KiB of scratch per call. Under AVX2
 * a value takes 8 floats, so KC = 128 keeps the A panel at 24 KiB. */
#if defined(__AVX2__)
#define GEMM_FLOAT32_KC 128
#else
#define GEMM_FLOAT32_KC 256
#endif
#define GEMM_FLOAT32_NC 256

/* C[m x n] (row stride ldc) = seed + op(A)[m x k] . op(B)[k x n]; seed = biasSeed[col] or 0.
 * Per element the k terms are added in order 0..k-1, the naive kernel's order, so the bits match
 * it. Fine for every rank<=2 matmul and for head slices (ld > logical columns); C must not alias A
 * or B. */
void gemmFloat32(gemmOperand_t a, gemmOperand_t b, float *c, size_t ldc, size_t m, size_t n,
                 size_t k, const float *biasSeed);

/* The same product in 4 x 4 blocks of C held in 16 scalar accumulators, read straight from the
 * strided operands (no scratch, no vectors); edge rows and columns run the direct loop. Same
 * per-element order, so the same bits. What gemmFloat32 runs on a Cortex-M core with an FPU
 * (ODT_GEMM_TILE overrides); exported so host tests pin it. */
void gemmFloat32Scalar4x4(gemmOperand_t a, gemmOperand_t b, float *c, size_t ldc, size_t m,
                          size_t n, size_t k, const float *biasSeed);

/* The same product, one element at a time with no scratch: what gemmFloat32 runs on every target
 * other than a 64-bit host or a Cortex-M core with an FPU (ODT_GEMM_TILE overrides). Same
 * per-element order, so the same bits; exported so host tests pin the MCU path too. */
void gemmFloat32Direct(gemmOperand_t a, gemmOperand_t b, float *c, size_t ldc, size_t m, size_t n,
                       size_t k, const float *biasSeed);

#endif // ODT_GEMM_FLOAT32_H
