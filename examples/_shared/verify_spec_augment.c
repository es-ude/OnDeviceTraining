#define SOURCE_FILE "verify_spec_augment"

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "NPYLoader.h"
#include "StorageApi.h"
#include "Tensor.h"
#include "npy_writer.h"
#include "spec_augment.h"

/* Built by python/tests/test_spec_augment.py (the command is there) and by the examples preset.
 *   apply <masks.npy> <x.npy> <out.npy> <epochs>
 *       x is '<f4' [N, F, T]; writes '<f4' [epochs, N, F, T]: every sample masked with every
 *       epoch's row of the stream, for the comparison with the Python applier.
 *   selfcheck <dir>
 *       the C-only checks below, on a stream written into dir; prints PASS/FAIL per check and
 *       exits 1 on any failure.
 */

enum { CHECK_F = 40, CHECK_T = 98, CHECK_N = 600, CHECK_RING = 512 };

static size_t g_sampleShapeDims[2] = {CHECK_F, CHECK_T};
static size_t g_sampleShapeOrder[2] = {0, 1};
static shape_t g_sampleShape = {.dimensions = g_sampleShapeDims,
                                .numberOfDimensions = 2,
                                .orderOfDimensions = g_sampleShapeOrder};

static float *readFloats(const char *path, size_t *n, size_t *F, size_t *T) {
    FILE *f = fopen(path, "rb");
    if (f == NULL) {
        fprintf(stderr, "verify_spec_augment: cannot open %s\n", path);
        exit(1);
    }
    npyHeader_t h;
    npyReadHeader(f, path, &h);
    if (h.dtype != FLOAT_32 || h.numberOfDims != 3) {
        fprintf(stderr, "verify_spec_augment: %s is not '<f4' [N, F, T]\n", path);
        exit(1);
    }
    float *x = reserveMemory(h.payloadBytes);
    if (fread(x, 1, h.payloadBytes, f) != h.payloadBytes) {
        fprintf(stderr, "verify_spec_augment: short read of %s\n", path);
        exit(1);
    }
    fclose(f);
    *n = h.dims[0];
    *F = h.dims[1];
    *T = h.dims[2];
    return x;
}

static int runApply(char **argv) {
    size_t n, F, T;
    float *x = readFloats(argv[3], &n, &F, &T);
    const size_t epochs = (size_t)strtoull(argv[5], NULL, 10);
    specAugStream_t stream;
    specAugOpen(&stream, argv[2], epochs, n);
    float *out = reserveMemory(epochs * n * F * T * sizeof(float));
    for (size_t e = 0; e < epochs; ++e) {
        specAugLoadEpoch(&stream, e);
        for (size_t i = 0; i < n; ++i) {
            specAugApply(&stream, i, x + i * F * T, out + (e * n + i) * F * T, F, T);
        }
    }
    specAugClose(&stream);
    const size_t shape[4] = {epochs, n, F, T};
    const int rc = npyWriteFloat32(argv[4], out, shape, 4);
    freeReservedMemory(out);
    freeReservedMemory(x);
    return rc;
}

/* Hand-made rows, not drawn: each id gets its own stripes, so a mask read under another id
 * changes the bytes. */
static void writeCheckStream(const char *path) {
    int32_t *rows = reserveMemory((size_t)CHECK_N * 8 * sizeof(int32_t));
    for (size_t id = 0; id < CHECK_N; ++id) {
        int32_t *r = rows + id * 8;
        r[0] = (int32_t)(1 + id % 60);
        r[1] = (int32_t)(1 + id % 24);
        r[2] = (int32_t)(1 + (id * 7) % 70);
        r[3] = (int32_t)((id * 3) % 25);
        r[4] = (int32_t)(1 + id % 30);
        r[5] = (int32_t)(1 + id % 6);
        r[6] = (int32_t)(1 + (id * 5) % 33);
        r[7] = (int32_t)((id * 11) % 7);
    }
    const size_t shape[3] = {1, CHECK_N, 8};
    if (npyWriteInt32(path, rows, shape, 3) != 0) {
        fprintf(stderr, "verify_spec_augment: cannot write %s\n", path);
        exit(1);
    }
    freeReservedMemory(rows);
}

/* Sample id's values are distinct from every other sample's and include negatives. */
static void fillDataset(float *data, tensor_t *items) {
    for (size_t id = 0; id < CHECK_N; ++id) {
        float *x = data + id * CHECK_F * CHECK_T;
        for (size_t k = 0; k < (size_t)CHECK_F * CHECK_T; ++k) {
            x[k] = (float)id + (float)k * 1e-4f - 0.5f;
        }
        items[id] = (tensor_t){.data = (uint8_t *)x, .shape = &g_sampleShape};
    }
}

static void maskedReference(const specAugStream_t *s, const tensor_t *items, size_t id,
                            float *dst) {
    specAugApply(s, id, (const float *)items[id].data, dst, CHECK_F, CHECK_T);
}

/* Shuffle orders A (reversed) and B (stride 7 mod N): the same id lands at another ring
 * position and another fetch number, so a mask indexed by either would move. */
static size_t orderA(size_t pos) {
    return CHECK_N - 1 - pos;
}
static size_t orderB(size_t pos) {
    return (pos * 7) % CHECK_N;
}

static int testMaskFollowsSampleIdNotPosition(const specAugStream_t *s, const tensor_t *items) {
    const size_t sampleBytes = (size_t)CHECK_F * CHECK_T * sizeof(float);
    uint8_t *viaA = reserveMemory(CHECK_N * sampleBytes);
    uint8_t *viaB = reserveMemory(CHECK_N * sampleBytes);
    float *want = reserveMemory(sampleBytes);
    specAugRing_t ring;
    specAugRingInit(&ring, CHECK_RING, CHECK_F, CHECK_T);
    for (size_t pos = 0; pos < CHECK_N; ++pos) {
        const size_t id = orderA(pos);
        memcpy(viaA + id * sampleBytes, specAugRingMask(&ring, s, id, &items[id])->data,
               sampleBytes);
    }
    for (size_t pos = 0; pos < CHECK_N; ++pos) {
        const size_t id = orderB(pos);
        memcpy(viaB + id * sampleBytes, specAugRingMask(&ring, s, id, &items[id])->data,
               sampleBytes);
    }
    int ok = 1;
    for (size_t id = 0; id < CHECK_N && ok; ++id) {
        maskedReference(s, items, id, want);
        ok = memcmp(viaA + id * sampleBytes, viaB + id * sampleBytes, sampleBytes) == 0 &&
             memcmp(viaA + id * sampleBytes, want, sampleBytes) == 0 &&
             memcmp(want, items[id].data, sampleBytes) != 0;
        if (!ok) {
            fprintf(stderr, "  sample %zu differs between the two orders\n", id);
        }
    }
    specAugRingFree(&ring);
    freeReservedMemory(want);
    freeReservedMemory(viaB);
    freeReservedMemory(viaA);
    return ok;
}

/* A fake loader's getBatch: all CHECK_RING samples of a macro batch are fetched before the
 * first is read (DataLoaderApi.c getBatch), so every returned tensor must still hold its own
 * sample when the last one has been fetched. */
static int testMaskedSamplesSurviveAWholeMacroBatch(const specAugStream_t *s,
                                                    const tensor_t *items) {
    const size_t sampleBytes = (size_t)CHECK_F * CHECK_T * sizeof(float);
    tensor_t **batch = reserveMemory(CHECK_RING * sizeof(tensor_t *));
    size_t *ids = reserveMemory(CHECK_RING * sizeof(size_t));
    float *want = reserveMemory(sampleBytes);
    specAugRing_t ring;
    specAugRingInit(&ring, CHECK_RING, CHECK_F, CHECK_T);
    /* One fetch first, so the macro batch starts mid-ring, as after a probe fetch. */
    (void)specAugRingMask(&ring, s, 0, &items[0]);
    for (size_t pos = 0; pos < CHECK_RING; ++pos) {
        ids[pos] = orderB(pos + 3);
        batch[pos] = specAugRingMask(&ring, s, ids[pos], &items[ids[pos]]);
    }
    int ok = 1;
    for (size_t pos = 0; pos < CHECK_RING && ok; ++pos) {
        maskedReference(s, items, ids[pos], want);
        ok = memcmp(batch[pos]->data, want, sampleBytes) == 0 &&
             batch[pos]->shape == items[ids[pos]].shape;
        if (!ok) {
            fprintf(stderr, "  batch slot %zu no longer holds sample %zu\n", pos, ids[pos]);
        }
    }
    specAugRingFree(&ring);
    freeReservedMemory(want);
    freeReservedMemory(ids);
    freeReservedMemory(batch);
    return ok;
}

static int report(const char *name, int ok) {
    printf("%s %s\n", ok ? "PASS" : "FAIL", name);
    return ok ? 0 : 1;
}

static int runSelfCheck(const char *dir) {
    char path[4096];
    if (snprintf(path, sizeof path, "%s/check_masks.npy", dir) >= (int)sizeof path) {
        fprintf(stderr, "verify_spec_augment: directory path too long\n");
        return 1;
    }
    writeCheckStream(path);
    specAugStream_t stream;
    specAugOpen(&stream, path, 1, CHECK_N);
    specAugLoadEpoch(&stream, 0);
    float *data = reserveMemory((size_t)CHECK_N * CHECK_F * CHECK_T * sizeof(float));
    tensor_t *items = reserveMemory(CHECK_N * sizeof(tensor_t));
    fillDataset(data, items);

    int failures = 0;
    failures += report("testMaskFollowsSampleIdNotPosition",
                       testMaskFollowsSampleIdNotPosition(&stream, items));
    failures += report("testMaskedSamplesSurviveAWholeMacroBatch",
                       testMaskedSamplesSurviveAWholeMacroBatch(&stream, items));

    freeReservedMemory(items);
    freeReservedMemory(data);
    specAugClose(&stream);
    return failures == 0 ? 0 : 1;
}

int main(int argc, char **argv) {
    if (argc == 6 && strcmp(argv[1], "apply") == 0) {
        return runApply(argv);
    }
    if (argc == 3 && strcmp(argv[1], "selfcheck") == 0) {
        return runSelfCheck(argv[2]);
    }
    fprintf(stderr, "usage: %s apply <masks.npy> <x.npy> <out.npy> <epochs> | selfcheck <dir>\n",
            argv[0]);
    return 1;
}
