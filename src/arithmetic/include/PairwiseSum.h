#ifndef ENV5_RUNTIME_PAIRWISE_SUM_H
#define ENV5_RUNTIME_PAIRWISE_SUM_H

#include <limits.h>
#include <stddef.h>

/* Streaming cascade sum of float32 terms: sequential runs of PAIRWISE_SUM_BLOCK
 * terms, block sums combined as a balanced binary tree. The error grows like
 * (B + log2(N/B))*u instead of N*u for a running sum, with the same N-1
 * additions. Use it for every FLOAT32 reduction whose length grows with batch,
 * time or spatial size (statistics, bias/norm-parameter grads); a short fixed
 * window gains nothing. Integer (SYM/BFP mantissa) sums are exact and do not
 * need it.
 *
 * Feed the terms in the reduction's logical order with any indexing: the order
 * of the additions is fixed by the call sequence alone, so the result is
 * bit-reproducible across builds. A term computed inline as a product (a + b*c)
 * may still be FMA-contracted under -ffp-contract=fast, exactly as a plain
 * `acc += b*c` would; pass products from mulFloat32s where that matters.
 *
 * Block size 16: the sequential part adds at most 15 roundings to the tree's
 * log2(N/16), while a tree merge every 16 terms keeps the bookkeeping cheap on
 * an MCU (numpy's pairwise sum also runs 16 terms per lane: 128-term blocks
 * over 8 accumulators). N <= 16 is the plain running sum, so short
 * reductions keep their old values (except that a block of all -0.0f sums to
 * -0.0f, not +0.0f).
 *
 * One state per reduction, on the caller's stack: one float per bit of size_t
 * (128 bytes on a 32-bit MCU). */
#define PAIRWISE_SUM_BLOCK 16u
#define PAIRWISE_SUM_MAX_LEVELS (CHAR_BIT * sizeof(size_t))

typedef struct {
    float levels[PAIRWISE_SUM_MAX_LEVELS]; /* pending subtree sums, oldest first */
    size_t blocks;                         /* completed blocks */
    size_t depth;                          /* used levels: popcount(blocks) */
    float block;                           /* running sum of the open block */
    unsigned inBlock;                      /* terms in the open block */
} pairwiseSumFloat32_t;

static inline void pairwiseSumInitFloat32(pairwiseSumFloat32_t *s) {
    s->blocks = 0;
    s->depth = 0;
    s->block = 0.0f;
    s->inBlock = 0;
}

/* Binary-counter carry: every pair of equal-size subtrees merges, older on the left. */
static inline void pairwiseSumCloseBlockFloat32(pairwiseSumFloat32_t *s) {
    float v = s->block;
    size_t carry = ++s->blocks;
    while ((carry & 1u) == 0) {
        v = s->levels[--s->depth] + v;
        carry >>= 1;
    }
    s->levels[s->depth++] = v;
    s->inBlock = 0;
}

static inline void pairwiseSumAddFloat32(pairwiseSumFloat32_t *s, float x) {
    s->block = (s->inBlock == 0) ? x : s->block + x;
    if (++s->inBlock == PAIRWISE_SUM_BLOCK) {
        pairwiseSumCloseBlockFloat32(s);
    }
}

/* Sum of all terms added so far (0.0f for none); the state stays usable. */
static inline float pairwiseSumResultFloat32(const pairwiseSumFloat32_t *s) {
    size_t i = s->depth;
    float r;
    if (s->inBlock != 0) {
        r = s->block;
    } else if (i != 0) {
        r = s->levels[--i];
    } else {
        return 0.0f;
    }
    while (i-- > 0) {
        r = s->levels[i] + r;
    }
    return r;
}

#endif // ENV5_RUNTIME_PAIRWISE_SUM_H
