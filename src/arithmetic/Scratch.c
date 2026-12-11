#define SOURCE_FILE "SCRATCH"

#include <stdint.h>
#include <stdlib.h>

#include "Common.h"
#include "Scratch.h"

/* The runtime entry points are declared here rather than taken from
 * <sanitizer/asan_interface.h>, which the pinned devenv clang does not ship. ODT_SCRATCH_ALIGN is
 * the ASan shadow granule, so every take starts granule-aligned and an exact unpoison leaves the
 * rounding pad poisoned. */
#if defined(__SANITIZE_ADDRESS__)
#define ODT_SCRATCH_ASAN 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define ODT_SCRATCH_ASAN 1
#endif
#endif

#ifdef ODT_SCRATCH_ASAN
_Static_assert(ODT_SCRATCH_ALIGN % 8u == 0u, "takes must start on an 8-byte ASan granule");
void __asan_poison_memory_region(void const volatile *addr, size_t size);
void __asan_unpoison_memory_region(void const volatile *addr, size_t size);
#define SCRATCH_POISON(addr, size) __asan_poison_memory_region((addr), (size))
#define SCRATCH_UNPOISON(addr, size) __asan_unpoison_memory_region((addr), (size))
#else
#define SCRATCH_POISON(addr, size) ((void)(addr), (void)(size))
#define SCRATCH_UNPOISON(addr, size) ((void)(addr), (void)(size))
#endif

void odtScratchInit(odtScratch_t *s, uint8_t *base, size_t bytes) {
    if (base == NULL ? bytes != 0 : ((uintptr_t)base % ODT_SCRATCH_ALIGN) != 0) {
        PRINT_ERROR("odtScratchInit: base %p with %zu B is neither %u-aligned nor an empty "
                    "region (NULL, 0)",
                    (void *)base, bytes, ODT_SCRATCH_ALIGN);
        exit(1);
    }
    *s = (odtScratch_t){.base = base, .bytes = bytes, .top = 0, .peak = 0};
    if (bytes > 0) {
        SCRATCH_POISON(base, bytes);
    }
}

void odtScratchDeinit(odtScratch_t *s) {
    if (s->bytes > 0) {
        SCRATCH_UNPOISON(s->base, s->bytes);
    }
}

void odtScratchInitMeasure(odtScratch_t *s) {
    *s = (odtScratch_t){.base = NULL, .bytes = 0, .top = 0, .peak = 0, .measure = true};
}

bool odtScratchMeasuring(const odtScratch_t *s) {
    return s != NULL && s->measure;
}

size_t odtScratchRound(size_t n) {
    if (n > SIZE_MAX - (ODT_SCRATCH_ALIGN - 1u)) {
        PRINT_ERROR("odtScratchRound: %zu B overflows when rounded to %u", n, ODT_SCRATCH_ALIGN);
        exit(1);
    }
    return (n + (ODT_SCRATCH_ALIGN - 1u)) & ~(size_t)(ODT_SCRATCH_ALIGN - 1u);
}

uint8_t *odtScratchTake(odtScratch_t *s, size_t n, const char *who) {
    if (n == 0) {
        return NULL;
    }
    if (s->measure) {
        PRINT_ERROR("%s: scratch take while measuring (%zu B)", who, n);
        exit(1);
    }
    size_t need = odtScratchRound(n);
    if (need > s->bytes - s->top) {
        PRINT_ERROR("%s: scratch take of %zu B does not fit (top %zu B of %zu B)", who, need,
                    s->top, s->bytes);
        exit(1);
    }
    uint8_t *p = s->base + s->top;
    SCRATCH_UNPOISON(p, n);
    s->top += need;
    if (s->top > s->peak) {
        s->peak = s->top;
    }
    return p;
}

size_t odtScratchMark(const odtScratch_t *s) {
    return s->top;
}

void odtScratchRelease(odtScratch_t *s, size_t mark) {
    if (s->top > mark) {
        SCRATCH_POISON(s->base + mark, s->top - mark);
    }
    s->top = mark;
}
