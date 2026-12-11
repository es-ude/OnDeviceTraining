#ifndef ODT_SCRATCH_H
#define ODT_SCRATCH_H

#include <stddef.h>
#include <stdint.h>

#define ODT_SCRATCH_ALIGN 8u

/* Caller-owned bump region for transient op buffers. Takes are LIFO: a taker releases to its mark
 * before returning, so nested takes stack. peak = high-water of top since init or since the owner
 * last wrote it to 0. ASan builds poison the block and unpoison exactly n bytes per take.
 * One region serves one training stream at a time; it is never shared between threads. */
typedef struct odtScratch {
    uint8_t *base;
    size_t bytes;
    size_t top;
    size_t peak;
} odtScratch_t;

/* base: ODT_SCRATCH_ALIGN-aligned, or NULL with bytes == 0; exits otherwise. */
void odtScratchInit(odtScratch_t *s, uint8_t *base, size_t bytes);

/* Up to ODT_SCRATCH_ALIGN; exits on overflow. A sizing function rounds each segment with it, so
 * its sum equals the peak its takes reach. */
size_t odtScratchRound(size_t n);

/* n == 0: returns NULL, top unchanged. Exits naming who, need, top, bytes when it does not fit. */
uint8_t *odtScratchTake(odtScratch_t *s, size_t n, const char *who);

/* Sizing ops that run one after another: each releases before the next takes, so they share the
 * region and the call needs the larger. */
static inline size_t odtScratchMax(size_t a, size_t b) {
    return a > b ? a : b;
}

size_t odtScratchMark(const odtScratch_t *s);

/* Back to a mark taken earlier by the same taker; re-poisons [mark, top) under ASan. */
void odtScratchRelease(odtScratch_t *s, size_t mark);

#endif // ODT_SCRATCH_H
