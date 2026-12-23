#define SOURCE_FILE "mbv2_finetune_run"

#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "Common.h"
#include "NPYLoaderApi.h"
#include "Tensor.h"
#include "TensorApi.h"
#include "mbv2_run.h"

/* 5 warm-up + 50 cosine epochs at batch 64, as upstream. */
#define DEFAULT_EPOCHS 55
#define DEFAULT_WARMUP_EPOCHS 5
#define DEFAULT_BATCH 64
#define MAX_CLASSES 1000

static const float kMean[3] = {0.5f, 0.5f, 0.5f};
static const float kStd[3] = {0.5f, 0.5f, 0.5f};

static void failUsage(const char *msg, const char *name, const char *value) {
    fprintf(stderr, "ERROR: %s=%s: %s\n", name, value, msg);
    exit(1);
}

/* An unset knob takes dflt; a set one must be a whole number in [lo, hi]. */
static long envLong(const char *name, long dflt, long lo, long hi) {
    const char *v = getenv(name);
    if (v == NULL || v[0] == '\0') {
        return dflt;
    }
    char *end = NULL;
    errno = 0;
    long x = strtol(v, &end, 10);
    if (errno != 0 || *end != '\0' || x < lo || x > hi) {
        char msg[96];
        snprintf(msg, sizeof(msg), "expected a whole number in [%ld, %ld]", lo, hi);
        failUsage(msg, name, v);
    }
    return x;
}

/* An unset knob takes dflt; a set one must be a finite number in [lo, hi). */
static double envDouble(const char *name, double dflt, double lo, double hi) {
    const char *v = getenv(name);
    if (v == NULL || v[0] == '\0') {
        return dflt;
    }
    char *end = NULL;
    errno = 0;
    double x = strtod(v, &end);
    if (errno != 0 || *end != '\0' || !isfinite(x) || x < lo || x >= hi) {
        char msg[96];
        snprintf(msg, sizeof(msg), "expected a number in [%g, %g)", lo, hi);
        failUsage(msg, name, v);
    }
    return x;
}

/* An unset knob takes choices[0]; a set one must be one of the n choices. Returns its index. */
static size_t envChoice(const char *name, const char *const *choices, size_t n,
                        const char *expected) {
    const char *v = getenv(name);
    if (v == NULL || v[0] == '\0') {
        return 0;
    }
    for (size_t i = 0; i < n; ++i) {
        if (strcmp(v, choices[i]) == 0) {
            return i;
        }
    }
    failUsage(expected, name, v);
    return 0;
}

static const char *envString(const char *name) {
    const char *v = getenv(name);
    return (v != NULL && v[0] != '\0') ? v : NULL;
}

static void requireWholeMicroBatches(const runConfig_t *cfg) {
    if (cfg->batch % cfg->microBatch != 0) {
        fprintf(stderr, "ERROR: MBV2_MICROBATCH=%zu must divide MBV2_BATCH=%zu\n", cfg->microBatch,
                cfg->batch);
        exit(1);
    }
}

/* The memory run: one epoch without warm-up, whatever the schedule variables say. The heap
 * counters read 0 in a build without ODT_MEM_PROFILE. */
static void requireMemRun(runConfig_t *cfg) {
#ifndef ODT_MEM_PROFILE
    failUsage("needs a build with ODT_MEM_PROFILE (preset examples_release_memprofile)", "MBV2_MEM",
              "1");
#endif
    if (cfg->microBatch != 1) {
        fprintf(stderr, "ERROR: MBV2_MEM=1 measures micro-batch 1; MBV2_MICROBATCH=%zu\n",
                cfg->microBatch);
        exit(1);
    }
    cfg->epochs = 1;
    cfg->warmupEpochs = 0;
}

/* The twin's rules for a training run. */
static void requireTrainable(const runConfig_t *cfg) {
    const char *lr = envString("MBV2_LR");
    if (lr == NULL) {
        fprintf(stderr, "ERROR: MBV2_LR is required (the base LR of the schedule)\n");
        exit(1);
    }
    if (cfg->lr == 0.0) {
        failUsage("must be > 0 (the base LR of the schedule)", "MBV2_LR", lr);
    }
    if (cfg->warmupEpochs >= cfg->epochs) {
        fprintf(stderr,
                "ERROR: MBV2_WARMUP_EPOCHS=%zu must be below MBV2_EPOCHS=%zu: the cosine runs over "
                "the epochs after the warm-up\n",
                cfg->warmupEpochs, cfg->epochs);
        exit(1);
    }
    requireWholeMicroBatches(cfg);
}

runConfig_t mbv2ReadConfig(void) {
    runConfig_t cfg = {0};
    cfg.root = envString("MBV2_ROOT");
    if (cfg.root == NULL) {
        fprintf(stderr, "ERROR: MBV2_ROOT is required (holds data/<dataset>/ and weights/)\n");
        exit(1);
    }
    const char *datasets[] = {"flowers", "pets"};
    if (envString("MBV2_DATA") == NULL) {
        fprintf(stderr, "ERROR: MBV2_DATA is required (flowers or pets)\n");
        exit(1);
    }
    cfg.dataset = datasets[envChoice("MBV2_DATA", datasets, 2, "expected flowers or pets")];
    const char *arms[] = {"float32", "sym8", "asym8a", "bfp"};
    const mbv2Arm_t armOf[] = {MBV2_FLOAT32, MBV2_SYM8, MBV2_SYM8W_ASYM8A, MBV2_BFP};
    const size_t arm = envChoice("MBV2_ARM", arms, 4, "expected float32, sym8, asym8a or bfp");
    cfg.arm = armOf[arm];
    cfg.armName = arms[arm];
    const char *schemes[] = {"full", "last2"};
    const size_t scheme = envChoice("MBV2_SCHEME", schemes, 2, "expected full or last2");
    cfg.scheme = scheme == 0 ? MBV2_FULL : MBV2_LAST2;
    cfg.schemeName = schemes[scheme];
    cfg.seed = (unsigned)envLong("MBV2_SEED", 0, 0, 1000000);
    cfg.batch = (size_t)envLong("MBV2_BATCH", DEFAULT_BATCH, 1, 4096);
    cfg.microBatch = (size_t)envLong("MBV2_MICROBATCH", 1, 1, 4096);
    cfg.epochs = (size_t)envLong("MBV2_EPOCHS", DEFAULT_EPOCHS, 1, 100000);
    cfg.warmupEpochs = (size_t)envLong("MBV2_WARMUP_EPOCHS", DEFAULT_WARMUP_EPOCHS, 0, 100000);
    cfg.dropoutP = (float)envDouble("MBV2_DROPOUT", 0.0, 0.0, 1.0);
    cfg.lr = envDouble("MBV2_LR", 0.0, 0.0, 10.0);
    cfg.outDir = envString("MBV2_OUT");
    if (cfg.outDir == NULL) {
        cfg.outDir = "examples/mbv2_finetune/logs";
    }
    cfg.weightsDir = envString("MBV2_WEIGHTS");
    cfg.archPath = envString("MBV2_ARCH");
    cfg.forwardDump = (size_t)envLong("MBV2_FORWARD_DUMP", 0, 1, 1000000);
    cfg.smoke = envLong("MBV2_SMOKE", 0, 0, 1) == 1;
    cfg.mem = envLong("MBV2_MEM", 0, 0, 1) == 1;
    if ((cfg.forwardDump > 0) + cfg.smoke + cfg.mem > 1) {
        fprintf(stderr, "ERROR: MBV2_FORWARD_DUMP, MBV2_SMOKE and MBV2_MEM are separate modes; "
                        "set one\n");
        exit(1);
    }
    if (cfg.smoke && cfg.microBatch != 1) {
        fprintf(stderr, "ERROR: MBV2_SMOKE trains at micro-batch 1; MBV2_MICROBATCH=%zu\n",
                cfg.microBatch);
        exit(1);
    }
    if (cfg.arm != MBV2_FLOAT32 && cfg.microBatch != 1) {
        fprintf(stderr,
                "ERROR: MBV2_MICROBATCH=%zu: the quantized arms (MBV2_ARM=%s) run at "
                "micro-batch 1 only\n",
                cfg.microBatch, cfg.armName);
        exit(1);
    }
    cfg.train = cfg.forwardDump == 0 && !cfg.smoke;
    cfg.stepTrace = envLong("MBV2_STEP_TRACE", 0, 0, 1) == 1;
    if (cfg.mem) {
        requireMemRun(&cfg);
    }
    if (cfg.train) {
        requireTrainable(&cfg);
    }
    return cfg;
}

void mbv2EnsureDir(const char *dir) {
    char p[512];
    snprintf(p, sizeof(p), "%s", dir);
    for (char *c = p + 1;; ++c) {
        const bool end = *c == '\0';
        if (*c == '/' || end) {
            *c = '\0';
            if (mkdir(p, S_IRWXU | S_IRWXG | S_IROTH | S_IXOTH) != 0 && errno != EEXIST) {
                fprintf(stderr, "ERROR: cannot create %s: %s\n", p, strerror(errno));
                exit(1);
            }
            if (end) {
                return;
            }
            *c = '/';
        }
    }
}

double mbv2SecondsSince(const struct timespec *t0) {
    struct timespec t1;
    clock_gettime(CLOCK_MONOTONIC, &t1);
    return (double)(t1.tv_sec - t0->tv_sec) + 1e-9 * (double)(t1.tv_nsec - t0->tv_nsec);
}

/* ---- data ---------------------------------------------------------------------------------- */

evalSplit_t mbv2LoadTestSplit(const char *dir) {
    char path[600];
    snprintf(path, sizeof path, "%s/test_y.npy", dir);
    tensorArray_t *labels = npyLoad(path);
    const shape_t *ls = labels->array[0]->shape;
    if (labels->array[0]->quantization->type != FLOAT32 || ls->numberOfDimensions != 1 ||
        ls->dimensions[0] < 2 || ls->dimensions[0] > MAX_CLASSES) {
        fprintf(stderr, "ERROR: %s is not float32 one-hot [N, classes], 2 <= classes <= %d\n", path,
                MAX_CLASSES);
        exit(1);
    }
    evalSplit_t s = {.labels = labels, .classes = ls->dimensions[0]};
    const size_t numLabels = labels->size;

    snprintf(path, sizeof path, "%s/test.npy", dir);
    s.items = npyLoad(path);
    const shape_t *xs = s.items->array[0]->shape;
    if (xs->numberOfDimensions != 3 || xs->dimensions[0] != 3 ||
        xs->dimensions[1] != xs->dimensions[2]) {
        fprintf(stderr, "ERROR: %s items are not [3, H, H]\n", path);
        exit(1);
    }
    if (s.items->size != numLabels) {
        fprintf(stderr, "ERROR: %s holds %zu images and test_y.npy %zu labels\n", path,
                s.items->size, numLabels);
        exit(1);
    }
    s.inputHW = xs->dimensions[1];
    npyNormalizeChannels(s.items, 255.0f, kMean, kStd, 3);
    return s;
}

void mbv2KeepFirstRows(evalSplit_t *split, size_t rows) {
    for (size_t i = rows; i < split->items->size; ++i) {
        freeTensor(split->items->array[i]);
        freeTensor(split->labels->array[i]);
    }
    if (split->items->size > rows) {
        split->items->size = rows;
        split->labels->size = rows;
    }
}

void mbv2FreeSplit(evalSplit_t *split) {
    freeTensorArray(split->labels);
    freeTensorArray(split->items);
}

static uint64_t fileFnv1a64(const char *path) {
    FILE *f = fopen(path, "rb");
    if (f == NULL) {
        fprintf(stderr, "ERROR: cannot open %s: %s\n", path, strerror(errno));
        exit(1);
    }
    uint64_t hash = 0xcbf29ce484222325u;
    uint8_t buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) {
        for (size_t i = 0; i < n; ++i) {
            hash = (hash ^ buf[i]) * 0x100000001b3u;
        }
    }
    if (ferror(f) != 0) {
        fprintf(stderr, "ERROR: reading %s failed: %s\n", path, strerror(errno));
        exit(1);
    }
    fclose(f);
    return hash;
}

void mbv2LoadTrainEpoch(const char *dir, unsigned seed, size_t epoch, const evalSplit_t *test,
                        tensorArray_t **items, tensorArray_t **labels) {
    char path[700];
    snprintf(path, sizeof path, "%s/train_s%u_e%02zu_y.npy", dir, seed, epoch);
    *labels = npyLoad(path);
    const shape_t *ls = (*labels)->array[0]->shape;
    if ((*labels)->array[0]->quantization->type != FLOAT32 || ls->numberOfDimensions != 1 ||
        ls->dimensions[0] != test->classes) {
        fprintf(stderr, "ERROR: %s is not float32 one-hot [N, %zu] like test_y.npy\n", path,
                test->classes);
        exit(1);
    }
    snprintf(path, sizeof path, "%s/train_s%u_e%02zu.npy", dir, seed, epoch);
    *items = npyLoad(path);
    const shape_t *xs = (*items)->array[0]->shape;
    if (xs->numberOfDimensions != 3 || xs->dimensions[0] != 3 ||
        xs->dimensions[1] != test->inputHW || xs->dimensions[2] != test->inputHW ||
        (*items)->size != (*labels)->size) {
        fprintf(stderr, "ERROR: %s is not [%zu, 3, %zu, %zu] like its labels and test.npy\n", path,
                (*labels)->size, test->inputHW, test->inputHW);
        exit(1);
    }
    npyNormalizeChannels(*items, 255.0f, kMean, kStd, 3);
    printf("epoch_file %zu train_s%u_e%02zu.npy fnv1a64=%016" PRIx64 "\n", epoch, seed, epoch,
           fileFnv1a64(path));
}
