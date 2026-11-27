#define SOURCE_FILE "BENCH_MATMUL"

/* FLOAT32 GEMM bench: times matmulFloat32Reference (the frozen naive kernel) and the live
 * matmulFloat32Tensors* entry on the KWT shape set, with the operands in the layouts Linear and
 * attention pass. Single-threaded; pin it (taskset) for stable numbers. */

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "Matmul.h"
#include "MatmulReference.h"
#include "Tensor.h"

#define KWT_ROWS 6336 /* 99 tokens x micro-batch 64 */
#define KWT_TOKENS 99
#define KWT_DIM 64

/* Which tensors are transposed views (orderOfDimensions {1,0}) of a stored [cols, rows] buffer. */
typedef struct {
    const char *name;
    size_t m, k, n;
    bool aTransposed;
    bool bTransposed;
    bool bias;
} benchShape_t;

/* Linear stores W as [out, in]. Forward: X [R,in] x W^T view (+ bias). dX: dY [R,out] x W
 * [out,in]. dW: dY^T view [out,R] x X [R,in], the reduction over R. Attention per sample (T
 * tokens, head width D): S = Q K^T, O = P V and their backward products, with K^T, V^T, dS^T
 * and P^T as transposed views of the stored [T, .] buffers. */
static const benchShape_t kwtShapes[] = {
    {"qkv.fwd", KWT_ROWS, 64, 192, false, true, true},
    {"qkv.dX", KWT_ROWS, 192, 64, false, false, false},
    {"qkv.dW", 192, KWT_ROWS, 64, true, false, false},
    {"out.fwd", KWT_ROWS, 64, 64, false, true, true},
    {"out.dX", KWT_ROWS, 64, 64, false, false, false},
    {"out.dW", 64, KWT_ROWS, 64, true, false, false},
    {"mlp1.fwd", KWT_ROWS, 64, 256, false, true, true},
    {"mlp1.dX", KWT_ROWS, 256, 64, false, false, false},
    {"mlp1.dW", 256, KWT_ROWS, 64, true, false, false},
    {"mlp2.fwd", KWT_ROWS, 256, 64, false, true, true},
    {"mlp2.dX", KWT_ROWS, 64, 256, false, false, false},
    {"mlp2.dW", 64, KWT_ROWS, 256, true, false, false},
    {"attn.QKt", KWT_TOKENS, KWT_DIM, KWT_TOKENS, false, true, false},
    {"attn.PV", KWT_TOKENS, KWT_TOKENS, KWT_DIM, false, false, false},
    {"attn.dQ", KWT_TOKENS, KWT_TOKENS, KWT_DIM, false, false, false},
    {"attn.dK", KWT_TOKENS, KWT_TOKENS, KWT_DIM, true, false, false},
    {"attn.dP", KWT_TOKENS, KWT_DIM, KWT_TOKENS, false, true, false},
    {"attn.dV", KWT_TOKENS, KWT_TOKENS, KWT_DIM, true, false, false},
};

/* Tiny shapes for a quick check of the CLI and the JSON; their numbers mean nothing. */
static const benchShape_t smokeShapes[] = {
    {"smoke.fwd", 64, 16, 24, false, true, true},
    {"smoke.dX", 64, 24, 16, false, false, false},
    {"smoke.dW", 24, 64, 16, true, false, false},
};

typedef struct {
    size_t dims[2];
    size_t order[2];
    shape_t shape;
    quantization_t q;
    tensor_t tensor;
} benchMatrix_t;

static uint32_t lcgState = 12345u;

static float nextUniform(void) {
    lcgState = lcgState * 1664525u + 1013904223u;
    return (float)(lcgState >> 8) / 8388608.0f - 1.0f;
}

/* A logical [rows, cols] FLOAT32 matrix; transposed = stored [cols, rows] and viewed through
 * orderOfDimensions {1,0}, exactly as transposeTensor leaves it. */
static void benchMatrixInit(benchMatrix_t *m, size_t rows, size_t cols, bool transposed) {
    size_t count = rows * cols;
    float *data = malloc(count * sizeof(float));
    if (data == NULL) {
        fprintf(stderr, "bench_matmul: out of memory (%zu floats)\n", count);
        exit(1);
    }
    for (size_t i = 0; i < count; i++) {
        data[i] = nextUniform();
    }
    m->dims[0] = transposed ? cols : rows;
    m->dims[1] = transposed ? rows : cols;
    m->order[0] = 0;
    m->order[1] = 1;
    m->shape =
        (shape_t){.dimensions = m->dims, .orderOfDimensions = m->order, .numberOfDimensions = 2};
    m->q = (quantization_t){.type = FLOAT32};
    m->tensor = (tensor_t){
        .data = (uint8_t *)data, .shape = &m->shape, .quantization = &m->q, .sparsity = NULL};
    if (transposed) {
        transposeTensor(&m->tensor, 0, 1);
    }
}

static double nowSeconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int compareDoubles(const void *x, const void *y) {
    double a = *(const double *)x;
    double b = *(const double *)y;
    return (a > b) - (a < b);
}

static double median(double *values, size_t count) {
    qsort(values, count, sizeof(double), compareDoubles);
    return count % 2 ? values[count / 2] : 0.5 * (values[count / 2 - 1] + values[count / 2]);
}

static void runReference(tensor_t *a, tensor_t *b, tensor_t *out, tensor_t *bias) {
    matmulFloat32Reference(a, b, out, bias);
}

static void runCurrent(tensor_t *a, tensor_t *b, tensor_t *out, tensor_t *bias) {
    if (bias != NULL) {
        matmulFloat32TensorsWithBias(a, b, out, bias);
    } else {
        matmulFloat32Tensors(a, b, out);
    }
}

typedef struct {
    double referenceSeconds;
    double currentSeconds;
    bool bitIdentical;
    double maxRelError;
} benchResult_t;

/* max |cur - ref| / max |ref| over the output: the norm-wise relative error a build that may fuse
 * (FMA) is held to, where bit identity is not the contract. */
static double maxRelativeError(const float *ref, const float *cur, size_t count) {
    double maxDiff = 0.0;
    double maxRef = 0.0;
    for (size_t i = 0; i < count; i++) {
        double diff = fabs((double)cur[i] - (double)ref[i]);
        double mag = fabs((double)ref[i]);
        maxDiff = diff > maxDiff ? diff : maxDiff;
        maxRef = mag > maxRef ? mag : maxRef;
    }
    return maxRef > 0.0 ? maxDiff / maxRef : maxDiff;
}

/* Reference and current alternate inside each repetition, so drift from a loaded machine hits
 * both and their ratio stays meaningful. */
static benchResult_t benchShape(const benchShape_t *s, size_t warmups, size_t reps) {
    benchMatrix_t a, b, refOut, curOut, bias;
    benchMatrixInit(&a, s->m, s->k, s->aTransposed);
    benchMatrixInit(&b, s->k, s->n, s->bTransposed);
    benchMatrixInit(&refOut, s->m, s->n, false);
    benchMatrixInit(&curOut, s->m, s->n, false);
    benchMatrixInit(&bias, 1, s->n, false);
    size_t biasDims[] = {s->n};
    bias.shape.dimensions = biasDims;
    bias.shape.numberOfDimensions = 1;
    tensor_t *biasTensor = s->bias ? &bias.tensor : NULL;

    double *refTimes = malloc(reps * sizeof(double));
    double *curTimes = malloc(reps * sizeof(double));
    if (refTimes == NULL || curTimes == NULL) {
        fprintf(stderr, "bench_matmul: out of memory\n");
        exit(1);
    }
    for (size_t r = 0; r < warmups + reps; r++) {
        double t0 = nowSeconds();
        runReference(&a.tensor, &b.tensor, &refOut.tensor, biasTensor);
        double t1 = nowSeconds();
        runCurrent(&a.tensor, &b.tensor, &curOut.tensor, biasTensor);
        double t2 = nowSeconds();
        if (r >= warmups) {
            refTimes[r - warmups] = t1 - t0;
            curTimes[r - warmups] = t2 - t1;
        }
    }

    benchResult_t result = {
        .referenceSeconds = median(refTimes, reps),
        .currentSeconds = median(curTimes, reps),
        .bitIdentical =
            memcmp(refOut.tensor.data, curOut.tensor.data, s->m * s->n * sizeof(float)) == 0,
        .maxRelError = maxRelativeError((const float *)refOut.tensor.data,
                                        (const float *)curOut.tensor.data, s->m * s->n),
    };
    free(refTimes);
    free(curTimes);
    free(a.tensor.data);
    free(b.tensor.data);
    free(refOut.tensor.data);
    free(curOut.tensor.data);
    free(bias.tensor.data);
    return result;
}

static void usage(void) {
    fprintf(stderr, "usage: bench_matmul [--shapes kwt|smoke] [--reps N] [--warmup N] "
                    "[--json PATH]\n");
    exit(2);
}

static size_t parseCount(const char *text) {
    char *end = NULL;
    long value = strtol(text, &end, 10);
    if (end == text || *end != '\0' || value < 0) {
        usage();
    }
    return (size_t)value;
}

int main(int argc, char **argv) {
    const char *shapeSet = "kwt";
    const char *jsonPath = NULL;
    size_t reps = 10;
    size_t warmups = 2;
    for (int i = 1; i < argc; i++) {
        if (i + 1 >= argc) {
            usage();
        }
        if (strcmp(argv[i], "--shapes") == 0) {
            shapeSet = argv[++i];
        } else if (strcmp(argv[i], "--reps") == 0) {
            reps = parseCount(argv[++i]);
        } else if (strcmp(argv[i], "--warmup") == 0) {
            warmups = parseCount(argv[++i]);
        } else if (strcmp(argv[i], "--json") == 0) {
            jsonPath = argv[++i];
        } else {
            usage();
        }
    }
    if (reps == 0) {
        usage();
    }

    const benchShape_t *shapes;
    size_t shapeCount;
    if (strcmp(shapeSet, "kwt") == 0) {
        shapes = kwtShapes;
        shapeCount = sizeof(kwtShapes) / sizeof(kwtShapes[0]);
    } else if (strcmp(shapeSet, "smoke") == 0) {
        shapes = smokeShapes;
        shapeCount = sizeof(smokeShapes) / sizeof(smokeShapes[0]);
    } else {
        usage();
    }

    FILE *json = NULL;
    if (jsonPath != NULL) {
        json = fopen(jsonPath, "w");
        if (json == NULL) {
            fprintf(stderr, "bench_matmul: cannot open %s\n", jsonPath);
            return 1;
        }
        fprintf(json,
                "{\n  \"shapeSet\": \"%s\",\n  \"reps\": %zu,\n  \"warmup\": %zu,\n"
                "  \"compiler\": \"%s\",\n  \"shapes\": [\n",
                shapeSet, reps, warmups, __VERSION__);
    }

    printf("%-10s %6s %6s %6s %3s %3s %4s %12s %9s %12s %9s %8s %4s %9s\n", "shape", "M", "K", "N",
           "aT", "bT", "bias", "ref_s", "ref_GMAC", "cur_s", "cur_GMAC", "cur/ref", "bits",
           "relErr");
    for (size_t i = 0; i < shapeCount; i++) {
        const benchShape_t *s = &shapes[i];
        benchResult_t r = benchShape(s, warmups, reps);
        double gmac = (double)s->m * (double)s->k * (double)s->n * 1e-9;
        double refGmacs = gmac / r.referenceSeconds;
        double curGmacs = gmac / r.currentSeconds;
        printf("%-10s %6zu %6zu %6zu %3d %3d %4d %12.6f %9.4f %12.6f %9.4f %8.4f %4s %9.2e\n",
               s->name, s->m, s->k, s->n, s->aTransposed, s->bTransposed, s->bias,
               r.referenceSeconds, refGmacs, r.currentSeconds, curGmacs, curGmacs / refGmacs,
               r.bitIdentical ? "same" : "DIFF", r.maxRelError);
        fflush(stdout);
        if (json != NULL) {
            fprintf(json,
                    "    {\"name\": \"%s\", \"m\": %zu, \"k\": %zu, \"n\": %zu, "
                    "\"aTransposed\": %s, \"bTransposed\": %s, \"bias\": %s, "
                    "\"reference\": {\"medianSeconds\": %.9g, \"gmacs\": %.6g}, "
                    "\"current\": {\"medianSeconds\": %.9g, \"gmacs\": %.6g}, "
                    "\"bitIdentical\": %s, \"maxRelError\": %.3g}%s\n",
                    s->name, s->m, s->k, s->n, s->aTransposed ? "true" : "false",
                    s->bTransposed ? "true" : "false", s->bias ? "true" : "false",
                    r.referenceSeconds, refGmacs, r.currentSeconds, curGmacs,
                    r.bitIdentical ? "true" : "false", r.maxRelError,
                    i + 1 < shapeCount ? "," : "");
        }
    }
    if (json != NULL) {
        fprintf(json, "  ]\n}\n");
        fclose(json);
    }
    return 0;
}
