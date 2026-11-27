#define SOURCE_FILE "spec_augment"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "Dataset.h"
#include "NPYLoader.h"
#include "StorageApi.h"
#include "spec_augment.h"

#define SPEC_AUG_FAIL(...)                                                                         \
    do {                                                                                           \
        fprintf(stderr, "ERROR: " __VA_ARGS__);                                                    \
        fputc('\n', stderr);                                                                       \
        exit(1);                                                                                   \
    } while (0)

void specAugOpen(specAugStream_t *s, const char *path, size_t minEpochs, size_t expectN) {
    FILE *f = fopen(path, "rb");
    if (f == NULL) {
        SPEC_AUG_FAIL("specAugOpen: cannot open %s", path);
    }
    npyHeader_t h;
    npyReadHeader(f, path, &h);
    if (h.dtype != INT_32 || h.numberOfDims != 3 || h.dims[2] != SPEC_AUG_ROW) {
        SPEC_AUG_FAIL("specAugOpen: %s is not an '<i4' [epochs, n, %u] mask stream", path,
                      SPEC_AUG_ROW);
    }
    if (h.dims[0] < minEpochs || h.dims[1] != expectN) {
        SPEC_AUG_FAIL("specAugOpen: %s holds %zu epochs of %zu samples; the run needs >= %zu "
                      "epochs of %zu",
                      path, h.dims[0], h.dims[1], minEpochs, expectN);
    }
    *s = (specAugStream_t){.f = f,
                           .dataOffset = ftell(f),
                           .epochs = h.dims[0],
                           .n = h.dims[1],
                           .epochRows = reserveMemory(expectN * SPEC_AUG_ROW * sizeof(int32_t))};
    if (s->dataOffset < 0) {
        SPEC_AUG_FAIL("specAugOpen: %s: cannot read the payload offset", path);
    }
    specAugLoadEpoch(s, 0);
}

void specAugLoadEpoch(specAugStream_t *s, size_t epoch) {
    if (epoch >= s->epochs) {
        SPEC_AUG_FAIL("specAugLoadEpoch: epoch %zu, the stream holds %zu", epoch, s->epochs);
    }
    const size_t count = s->n * SPEC_AUG_ROW;
    const long offset = s->dataOffset + (long)(epoch * count * sizeof(int32_t));
    if (fseek(s->f, offset, SEEK_SET) != 0 ||
        fread(s->epochRows, sizeof(int32_t), count, s->f) != count) {
        SPEC_AUG_FAIL("specAugLoadEpoch: cannot read epoch %zu of the mask stream", epoch);
    }
    s->loadedEpoch = epoch;
}

static void requireStripe(int32_t start, int32_t width, size_t dim, size_t sampleId,
                          const char *axis) {
    if (start < 0 || width < 0 || (size_t)start + (size_t)width > dim) {
        SPEC_AUG_FAIL("specAugApply: sample %zu: %s stripe [%d, %d + %d) leaves the axis of %zu",
                      sampleId, axis, (int)start, (int)start, (int)width, dim);
    }
}

void specAugApply(const specAugStream_t *s, size_t sampleId, const float *src, float *dst, size_t F,
                  size_t T) {
    if (sampleId >= s->n) {
        SPEC_AUG_FAIL("specAugApply: sample %zu, the stream holds %zu", sampleId, s->n);
    }
    const int32_t *row = s->epochRows + sampleId * SPEC_AUG_ROW;
    for (size_t m = 0; m < 4; ++m) {
        requireStripe(row[2 * m], row[2 * m + 1], m < 2 ? T : F, sampleId,
                      m < 2 ? "time" : "frequency");
    }
    if (dst != src) {
        memcpy(dst, src, F * T * sizeof(float));
    }
    for (size_t m = 0; m < 2; ++m) {
        const size_t t0 = (size_t)row[2 * m];
        const size_t tw = (size_t)row[2 * m + 1];
        for (size_t f = 0; f < F; ++f) {
            for (size_t t = t0; t < t0 + tw; ++t) {
                dst[f * T + t] = 0.0f;
            }
        }
    }
    for (size_t m = 2; m < 4; ++m) {
        const size_t f0 = (size_t)row[2 * m];
        const size_t fw = (size_t)row[2 * m + 1];
        for (size_t f = f0; f < f0 + fw; ++f) {
            for (size_t t = 0; t < T; ++t) {
                dst[f * T + t] = 0.0f;
            }
        }
    }
}

void specAugClose(specAugStream_t *s) {
    freeReservedMemory(s->epochRows);
    fclose(s->f);
    *s = (specAugStream_t){0};
}

void specAugRingInit(specAugRing_t *r, size_t slots, size_t F, size_t T) {
    if (slots == 0) {
        SPEC_AUG_FAIL("specAugRingInit: a ring needs >= 1 slot (one per macro-batch sample)");
    }
    *r = (specAugRing_t){.slots = reserveMemory(slots * sizeof(tensor_t)),
                         .data = reserveMemory(slots * F * T * sizeof(float)),
                         .count = slots,
                         .F = F,
                         .T = T,
                         .next = 0};
}

tensor_t *specAugRingMask(specAugRing_t *r, const specAugStream_t *s, size_t sampleId,
                          const tensor_t *item) {
    const size_t k = r->next;
    r->next = (k + 1) % r->count;
    float *data = r->data + k * r->F * r->T;
    specAugApply(s, sampleId, (const float *)item->data, data, r->F, r->T);
    tensor_t *slot = &r->slots[k];
    *slot = *item;
    slot->data = (uint8_t *)data;
    return slot;
}

void specAugRingFree(specAugRing_t *r) {
    freeReservedMemory(r->data);
    freeReservedMemory(r->slots);
    *r = (specAugRing_t){0};
}
