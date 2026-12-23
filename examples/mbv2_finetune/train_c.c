#define SOURCE_FILE "mbv2_finetune_train_c"

#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>

#include "AddLayer.h"
#include "BatchView.h"
#include "CalculateGradsSequential.h"
#include "Common.h"
#include "Conv2d.h"
#include "DataLoaderApi.h"
#include "Dropout.h"
#include "GlobalAvgPool2d.h"
#include "InferenceApi.h"
#include "Layer.h"
#include "LayerConfigAccess.h"
#include "Linear.h"
#include "LossFunction.h"
#include "MemProfile.h"
#include "Model.h"
#include "NPYLoaderApi.h"
#include "OptimizerApi.h"
#include "QuantizationApi.h"
#include "Relu.h"
#include "RematScheduler.h"
#include "Rounding.h"
#include "SgdApi.h"
#include "Softmax.h"
#include "StorageApi.h"
#include "Tensor.h"
#include "TensorApi.h"
#include "TrainingLoopApi.h"
#include "mbv2_model.h"
#include "mbv2_run.h"
#include "mbv2_train.h"
#include "npy_writer.h"

/* Fine-tunes the BN-folded ImageNet MobileNetV2 on Flowers102 or Oxford-IIIT Pets in one of four
 * arithmetic arms and two update schemes, all chosen by environment variables. Data comes from
 * prepare_data.py (MBV2_ROOT/data/<dataset>/), weights from export_weights.py
 * (MBV2_ROOT/weights/<classes>/). This file holds main and the check modes (MBV2_FORWARD_DUMP,
 * MBV2_SMOKE); without either the program trains (mbv2_train.c). MBV2_MEM=1 makes that a short run
 * that reports its memory (mbv2_mem.c). */

/* MBV2_SMOKE: the test samples scored after the one training call, the stack region it runs
 * on, and the LR when MBV2_LR is not given (the paper LR, bs256_lr 0.01 scaled to batch 64). */
#define SMOKE_EVAL_SAMPLES 16
#define SMOKE_STACK_REGION ((size_t)256 << 20)
#define PAPER_LR 0.0025f
#define MBV2_MAX_LAYERS_SNAPSHOT (4 * MBV2_MAX_BLOCKS + 4)

/* ---- model report -------------------------------------------------------------------------- */

static const char *typeName(layerType_t t) {
    switch (t) {
    case QUANTIZATION:
        return "QUANTIZATION";
    case CONV2D:
        return "CONV2D";
    case RELU6:
        return "RELU6";
    case ADD:
        return "ADD";
    case GLOBAL_AVGPOOL2D:
        return "GLOBAL_AVGPOOL2D";
    case FLATTEN:
        return "FLATTEN";
    case DROPOUT:
        return "DROPOUT";
    case LINEAR:
        return "LINEAR";
    case SOFTMAX:
        return "SOFTMAX";
    default:
        return "OTHER";
    }
}

static const char *dtypeName(qtype_t t) {
    switch (t) {
    case FLOAT32:
        return "FLOAT32";
    case SYM_INT32:
        return "SYM_INT32";
    case SYM:
        return "SYM";
    case ASYM:
        return "ASYM";
    case BFP:
        return "BFP";
    default:
        return "OTHER";
    }
}

/* "HA" / "SR", or "-" for a wire that rounds nothing (FLOAT32, or none). */
static const char *wireRounding(const quantization_t *q) {
    if (q == NULL) {
        return "-";
    }
    roundingMode_t rm;
    switch (q->type) {
    case SYM_INT32:
        rm = ((const symInt32QConfig_t *)q->qConfig)->roundingMode;
        break;
    case SYM:
        rm = ((const symQConfig_t *)q->qConfig)->roundingMode;
        break;
    case ASYM:
        rm = ((const asymQConfig_t *)q->qConfig)->roundingMode;
        break;
    case BFP:
        rm = ((const bfpQConfig_t *)q->qConfig)->roundingMode;
        break;
    default:
        return "-";
    }
    return rm == SR_HALF_AWAY ? "SR" : "HA";
}

static const char *mathRounding(const arithmetic_t *a) {
    if (a == NULL) {
        return "-";
    }
    return a->roundingMode == SR_HALF_AWAY ? "SR" : "HA";
}

/* The backward math slots a node declares; NULL where its type has none. */
static void backwardMaths(const layer_t *l, const arithmetic_t **prop, const arithmetic_t **wgrad,
                          const arithmetic_t **bgrad) {
    *prop = *wgrad = *bgrad = NULL;
    switch (l->type) {
    case CONV2D:
        *prop = &l->config->conv2d->propLossMath;
        *wgrad = &l->config->conv2d->weightGradMath;
        *bgrad = &l->config->conv2d->biasGradMath;
        break;
    case LINEAR:
        *prop = &l->config->linear->propLossMath;
        *wgrad = &l->config->linear->weightGradMath;
        *bgrad = &l->config->linear->biasGradMath;
        break;
    case RELU6:
        *prop = &l->config->relu->propLossMath;
        break;
    case ADD:
        *prop = &l->config->add->propLossMath;
        break;
    case GLOBAL_AVGPOOL2D:
        *prop = &l->config->globalAvgPool2d->propLossMath;
        break;
    case DROPOUT:
        *prop = &l->config->dropout->propLossMath;
        break;
    case SOFTMAX:
        *prop = &l->config->softmax->propLossMath;
        break;
    default:
        break;
    }
}

/* One "round" line per node: the rounding of its activation wire, forwardMath, dx wire and
 * backward maths, so a log shows which slots draw. */
static void printRoundings(const mbv2Model_t *mm) {
    const model_t *m = &mm->m;
    for (size_t j = 0; j < m->numLayers; ++j) {
        layer_t *l = m->layers[j];
        const arithmetic_t fwd = layerForwardMath(l);
        const arithmetic_t *prop;
        const arithmetic_t *wgrad;
        const arithmetic_t *bgrad;
        backwardMaths(l, &prop, &wgrad, &bgrad);
        printf("round %s out=%s fwd=%s dx=%s prop=%s wgrad=%s bgrad=%s\n", mm->nodeNames[j],
               wireRounding(layerOutputQ(l)), l->type == FLATTEN ? "-" : mathRounding(&fwd),
               wireRounding(backwardWireQ(l)), mathRounding(prop), mathRounding(wgrad),
               mathRounding(bgrad));
    }
}

/* One line per node (index, name, type, output-wire dtype, output shape of one sample), one per
 * parameter layer (the stored dtypes after loading), the trainable-parameter count, then the
 * "round" lines of printRoundings. */
static void printModel(const mbv2Model_t *mm, size_t inputHW) {
    const model_t *m = &mm->m;
    const size_t n = m->numLayers;
    size_t (*dims)[4] = calloc(n + 1, sizeof *dims);
    size_t (*order)[4] = calloc(n + 1, sizeof *order);
    shape_t *shapes = calloc(n + 1, sizeof *shapes);
    if (dims == NULL || order == NULL || shapes == NULL) {
        fprintf(stderr, "ERROR: out of memory\n");
        exit(1);
    }
    for (size_t j = 0; j <= n; ++j) {
        shapes[j] = (shape_t){.dimensions = dims[j], .orderOfDimensions = order[j]};
    }
    size_t inDims[4] = {1, 3, inputHW, inputHW};
    size_t inOrder[4] = {0, 1, 2, 3};
    const shape_t input = {
        .dimensions = inDims, .orderOfDimensions = inOrder, .numberOfDimensions = 4};
    modelShapePass(m, &input, shapes);
    for (size_t j = 0; j < n; ++j) {
        const shape_t *s = &shapes[j + 1];
        /* Flatten has no wire config of its own: it passes its input's through. */
        const quantization_t *wire = layerOutputQ(m->layers[j]);
        printf("node %2zu %-20s %-16s %-9s [", j, mm->nodeNames[j], typeName(m->layers[j]->type),
               wire != NULL ? dtypeName(wire->type) : "PASS");
        for (size_t d = 1; d < s->numberOfDimensions; ++d) {
            printf(d > 1 ? ",%zu" : "%zu", s->dimensions[d]);
        }
        printf("]\n");
    }
    free(shapes);
    free(order);
    free(dims);

    size_t p = 0;
    for (size_t j = 0; j < n; ++j) {
        parameter_t *w;
        parameter_t *b;
        if (layerParameters(m->layers[j], &w, &b)) {
            printf("param %2zu %-20s weight=%s bias=%s trainable=%d\n", p++, mm->nodeNames[j],
                   dtypeName(w->param->quantization->type), dtypeName(b->param->quantization->type),
                   !layerIsFrozen(m->layers[j]));
        }
    }
    printf("trainable parameters: %zu\n", mbv2CountTrainable(mm));
    printRoundings(mm);
}

/* ---- forward dump -------------------------------------------------------------------------- */

/* <outDir>/logits.npy: the head's output (before the Softmax) for the first n test samples, one
 * at a time, [n, classes]. */
static void forwardDump(const mbv2Model_t *mm, const evalSplit_t *test, size_t n,
                        const char *outDir) {
    if (n > test->items->size) {
        fprintf(stderr, "ERROR: MBV2_FORWARD_DUMP=%zu, but the test split holds %zu samples\n", n,
                test->items->size);
        exit(1);
    }
    /* The Softmax is the last node and nothing reads its output, so the first numLayers - 1
     * nodes are a valid model that ends at the head. */
    const model_t logitsModel = {.layers = mm->m.layers,
                                 .numLayers = mm->m.numLayers - 1,
                                 .inputStart = mm->m.inputStart,
                                 .inputIds = mm->m.inputIds};
    float *logits = reserveMemory(n * test->classes * sizeof(float));
    for (size_t i = 0; i < n; ++i) {
        batchView_t view;
        tensor_t *out = inference(&logitsModel, batchViewOf(&view, test->items->array[i]));
        if (out->quantization->type != FLOAT32 ||
            calcNumberOfElementsByTensor(out) != test->classes) {
            fprintf(stderr, "ERROR: the head output is not FLOAT32 [%zu]\n", test->classes);
            exit(1);
        }
        memcpy(logits + i * test->classes, out->data, test->classes * sizeof(float));
        freeTensor(out);
    }
    mbv2EnsureDir(outDir);
    char path[600];
    snprintf(path, sizeof path, "%s/logits.npy", outDir);
    if (npyWriteFloat32(path, logits, (const size_t[]){n, test->classes}, 2) != 0) {
        fprintf(stderr, "ERROR: cannot write %s\n", path);
        exit(1);
    }
    freeReservedMemory(logits);
    printf("MBV2_FORWARD_DUMP: wrote %zu x %zu logits to %s\n", n, test->classes, path);
}

/* ---- smoke ---------------------------------------------------------------------------------- */

/* The smoke's run state, file-scope because the loader and epoch callbacks take no context. */
static struct {
    const model_t *model;
    tensor_t *trainItem; /* train sample 0 of epoch 0 */
    tensor_t *trainLabel;
    const evalSplit_t *test;
    size_t evalSamples;
    dataLoader_t *evalLoader; /* the callback's own, distinct from trainingRun's */
    size_t evalRowsRead;      /* samples the callback's loader served */
    epochStats_t eval;        /* evaluationEpochWithMetrics from the epoch callback */
    epochStats_t monitor;     /* trainingRun's own evaluation */
    double trainCallS;
    size_t updates; /* optimizer steps of the epoch, from the callback */
    trainingRunResult_t result;
} g_smoke;

static sample_t *getTrainSample(size_t id) {
    (void)id;
    sample_t *s = reserveMemory(sizeof(sample_t));
    s->item = g_smoke.trainItem;
    s->label = g_smoke.trainLabel;
    return s;
}

static size_t getTrainSize(void) {
    return 1;
}

static sample_t *getTestSample(size_t id) {
    sample_t *s = reserveMemory(sizeof(sample_t));
    s->item = g_smoke.test->items->array[id];
    s->label = g_smoke.test->labels->array[id];
    return s;
}

static sample_t *getEvalSample(size_t id) {
    g_smoke.evalRowsRead++;
    return getTestSample(id);
}

static size_t getTestSize(void) {
    return g_smoke.evalSamples;
}

static trainingStats_t *timedGrads(const model_t *model, lossConfig_t lossConfig,
                                   reduction_t forwardReduction, tensor_t *input, tensor_t *label,
                                   const trainingCall_t *call) {
    struct timespec t0;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    trainingStats_t *st =
        calculateGradsSequential(model, lossConfig, forwardReduction, input, label, call);
    g_smoke.trainCallS = mbv2SecondsSince(&t0);
    return st;
}

/* The trainer's test-split path: the public evaluator from inside the epoch callback, while
 * trainingRun's arena is alive. It passes a NULL call, so inference builds its own heap eval
 * scheduler. */
static void smokeEpochCallback(epochInfo_t info, epochStats_t evalStats) {
    g_smoke.updates = info.parameterUpdates;
    g_smoke.monitor = evalStats;
    g_smoke.eval = evaluationEpochWithMetrics(g_smoke.model, CROSS_ENTROPY, g_smoke.evalLoader,
                                              inferenceWithLoss, REDUCTION_MEAN, 1);
}

/* A copy of every parameter tensor's bytes (frozen layers included), to see what the step
 * changed. */
typedef struct paramSnapshot {
    size_t count;
    tensor_t *tensor[2 * MBV2_MAX_LAYERS_SNAPSHOT];
    bool frozen[2 * MBV2_MAX_LAYERS_SNAPSHOT];
    uint8_t *bytes[2 * MBV2_MAX_LAYERS_SNAPSHOT];
} paramSnapshot_t;

static size_t tensorBytes(tensor_t *t) {
    return calcNumberOfBytesForData(t->quantization, calcNumberOfElementsByTensor(t));
}

static void snapshotParams(const model_t *m, paramSnapshot_t *snap) {
    snap->count = 0;
    for (size_t j = 0; j < m->numLayers; ++j) {
        parameter_t *w;
        parameter_t *b;
        if (!layerParameters(m->layers[j], &w, &b)) {
            continue;
        }
        tensor_t *pair[2] = {w->param, b->param};
        for (size_t k = 0; k < 2; ++k) {
            if (snap->count == 2 * MBV2_MAX_LAYERS_SNAPSHOT) {
                fprintf(stderr, "ERROR: more than %d parameter layers to snapshot\n",
                        MBV2_MAX_LAYERS_SNAPSHOT);
                exit(1);
            }
            const size_t n = tensorBytes(pair[k]);
            uint8_t *copy = malloc(n > 0 ? n : 1);
            if (copy == NULL) {
                fprintf(stderr, "ERROR: out of memory\n");
                exit(1);
            }
            memcpy(copy, pair[k]->data, n);
            snap->tensor[snap->count] = pair[k];
            snap->frozen[snap->count] = layerIsFrozen(m->layers[j]);
            snap->bytes[snap->count++] = copy;
        }
    }
}

typedef struct paramChanges {
    size_t trainable;     /* trainable tensors */
    size_t changed;       /* trainable tensors whose bytes changed */
    size_t frozenChanged; /* frozen tensors whose bytes changed (must stay 0) */
} paramChanges_t;

/* Compares against the snapshot, then frees it; call before the optimizer frees its params. */
static paramChanges_t diffAndFreeSnapshot(paramSnapshot_t *snap) {
    paramChanges_t c = {0};
    for (size_t i = 0; i < snap->count; ++i) {
        const bool changed =
            memcmp(snap->bytes[i], snap->tensor[i]->data, tensorBytes(snap->tensor[i])) != 0;
        if (snap->frozen[i]) {
            c.frozenChanged += changed;
        } else {
            c.trainable++;
            c.changed += changed;
        }
        free(snap->bytes[i]);
    }
    snap->count = 0;
    return c;
}

typedef struct smokeRun {
    const model_t *model;
    lossConfig_t loss;
    dataLoader_t *trainLoader;
    dataLoader_t *monitorLoader;
    optimizer_t *optimizer;
    const trainingRunOptions_t *options;
} smokeRun_t;

/* Runs on measurePeakStackBytes's thread. */
static void smokeTrainingRun(void *arg) {
    const smokeRun_t *r = arg;
    g_smoke.result = trainingRun(r->model, r->loss, r->trainLoader, r->monitorLoader, r->optimizer,
                                 1, timedGrads, inferenceWithLoss, r->options);
}

/* One 1-epoch trainingRun with the LIVENESS arena: one training call at micro-batch 1 on train
 * sample 0 of epoch 0 (one SGD step), then trainingRun's evaluation and the callback's
 * evaluationEpochWithMetrics, each over the first SMOKE_EVAL_SAMPLES test samples. The whole
 * run executes on a SMOKE_STACK_REGION stack whose peak is measured. The SMOKE line also counts
 * the optimizer updates and the parameter tensors the step changed, so a step that updates
 * nothing shows. Prints one SMOKE line;
 * judging it (finite losses, stack_saturated) is the caller's. */
static void runSmoke(mbv2Model_t *mm, const evalSplit_t *test, tensorArray_t *trainItems,
                     tensorArray_t *trainLabels, const runConfig_t *cfg) {
    if (test->items->size < SMOKE_EVAL_SAMPLES) {
        fprintf(stderr, "ERROR: MBV2_SMOKE scores %d test samples, the split holds %zu\n",
                SMOKE_EVAL_SAMPLES, test->items->size);
        exit(1);
    }
    g_smoke.model = &mm->m;
    g_smoke.trainItem = trainItems->array[0];
    g_smoke.trainLabel = trainLabels->array[0];
    g_smoke.test = test;
    g_smoke.evalSamples = SMOKE_EVAL_SAMPLES;

    const lossConfig_t ce = defaultLossConfig(CROSS_ENTROPY);
    rematScheduler_t remat;
    batchView_t xv;
    rematArenaInit(&remat, &mm->m, ce, batchViewOf(&xv, g_smoke.trainItem),
                   &(rematPlanSpec_t){.policy = REMAT_PLAN_LIVENESS});
    dataLoader_t *trainLoader = dataLoaderInit(getTrainSample, getTrainSize, 1, NULL, NULL,
                                               /*shuffle*/ false, /*dropLast*/ true);
    dataLoader_t *monitorLoader = dataLoaderInit(getTestSample, getTestSize, 1, NULL, NULL,
                                                 /*shuffle*/ false, /*dropLast*/ true);
    g_smoke.evalLoader = dataLoaderInit(getEvalSample, getTestSize, 1, NULL, NULL,
                                        /*shuffle*/ false, /*dropLast*/ true);
    quantization_t *momentumQ = quantizationInitFloat();
    const float lr = cfg->lr > 0.0 ? (float)cfg->lr : PAPER_LR;
    optimizer_t *sgd =
        sgdMCreateOptim(lr, MBV2_MOMENTUM, MBV2_WEIGHT_DECAY, &mm->m, momentumQ,
                        (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});
    trainingRng_t rng;
    trainingRngInit(&rng, cfg->seed);
    const trainingRunOptions_t options = {
        .remat = &remat, .microBatchSize = 1, .callback = smokeEpochCallback, .rng = &rng};
    smokeRun_t run = {.model = &mm->m,
                      .loss = ce,
                      .trainLoader = trainLoader,
                      .monitorLoader = monitorLoader,
                      .optimizer = sgd,
                      .options = &options};
    static paramSnapshot_t snap;
    snapshotParams(&mm->m, &snap);
    const size_t stackPeak = measurePeakStackBytes(smokeTrainingRun, &run, SMOKE_STACK_REGION);
    const paramChanges_t changes = diffAndFreeSnapshot(&snap);
    rematReport_t rep;
    rematSchedulerReport(&remat, &rep);

    printf("SMOKE train_loss=%.6g train_call_s=%.3f lr=%g eval_rows=%zu eval_loss=%.9g "
           "eval_acc=%.6g monitor_loss=%.9g monitor_acc=%.6g arena_b=%zu peak_live_b=%zu "
           "scratch_b=%zu metadata_b=%zu stack_peak_b=%zu stack_region_b=%zu updates=%zu "
           "trainable_tensors=%zu "
           "params_changed=%zu frozen_changed=%zu\n",
           (double)g_smoke.result.finalTrainLoss, g_smoke.trainCallS, (double)lr,
           g_smoke.evalRowsRead, (double)g_smoke.eval.loss, (double)g_smoke.eval.accuracy,
           (double)g_smoke.monitor.loss, (double)g_smoke.monitor.accuracy, rep.arenaBytes,
           rep.peakLiveBytes, rep.scratchBytes, rep.metadataBytes, stackPeak, SMOKE_STACK_REGION,
           g_smoke.updates, changes.trainable, changes.changed, changes.frozenChanged);

    rematSchedulerDeinit(&remat);
    freeOptim(sgd);
    mm->trainableParamsFreed = true;
    freeQuantization(momentumQ);
    freeDataLoader(g_smoke.evalLoader);
    freeDataLoader(monitorLoader);
    freeDataLoader(trainLoader);
}

/* Real-size runs need a raised stack limit (see the README); the log shows what this run got. */
static void printStackRlimit(void) {
    struct rlimit rl;
    if (getrlimit(RLIMIT_STACK, &rl) != 0) {
        fprintf(stderr, "ERROR: getrlimit(RLIMIT_STACK): %s\n", strerror(errno));
        exit(1);
    }
    char soft[32] = "unlimited";
    char hard[32] = "unlimited";
    if (rl.rlim_cur != RLIM_INFINITY) {
        snprintf(soft, sizeof soft, "%llu", (unsigned long long)rl.rlim_cur);
    }
    if (rl.rlim_max != RLIM_INFINITY) {
        snprintf(hard, sizeof hard, "%llu", (unsigned long long)rl.rlim_max);
    }
    printf("stack_rlimit soft=%s hard=%s\n", soft, hard);
}

int main(void) {
    const runConfig_t cfg = mbv2ReadConfig();
    printStackRlimit();
    char dataDir[600];
    snprintf(dataDir, sizeof dataDir, "%s/data/%s", cfg.root, cfg.dataset);
    evalSplit_t test = mbv2LoadTestSplit(dataDir);
    const size_t testBytes = memProfileMark(); /* 0 without ODT_MEM_PROFILE */

    char weightsDir[600];
    if (cfg.weightsDir != NULL) {
        snprintf(weightsDir, sizeof weightsDir, "%s", cfg.weightsDir);
    } else {
        snprintf(weightsDir, sizeof weightsDir, "%s/weights/%zu", cfg.root, test.classes);
    }
    char archPath[700];
    if (cfg.archPath != NULL) {
        snprintf(archPath, sizeof archPath, "%s", cfg.archPath);
    } else {
        snprintf(archPath, sizeof archPath, "%s/arch.txt", weightsDir);
    }
    char backboneDir[700];
    char headDir[700];
    snprintf(backboneDir, sizeof backboneDir, "%s/backbone", weightsDir);
    snprintf(headDir, sizeof headDir, "%s/head_seed%u", weightsDir, cfg.seed);

    mbv2Arch_t arch;
    mbv2ReadArch(archPath, &arch);
    printf("data %s: %zu test samples, [3, %zu, %zu], %zu classes; arch %s: %zu blocks\n",
           cfg.dataset, test.items->size, test.inputHW, test.inputHW, test.classes, archPath,
           arch.numBlocks);

    static mbv2Model_t mm;
    mbv2Build(&mm, &arch, test.classes, test.inputHW, cfg.arm, cfg.scheme, cfg.dropoutP,
              cfg.microBatch);
    mbv2LoadParams(&mm, backboneDir, headDir);
    printModel(&mm, test.inputHW);

    if (cfg.train) {
        mbv2Train(&mm, &cfg, &test, testBytes, dataDir);
    } else if (cfg.smoke) {
        tensorArray_t *trainItems;
        tensorArray_t *trainLabels;
        mbv2LoadTrainEpoch(dataDir, cfg.seed, 0, &test, &trainItems, &trainLabels);
        runSmoke(&mm, &test, trainItems, trainLabels, &cfg);
        freeTensorArray(trainLabels);
        freeTensorArray(trainItems);
    } else {
        forwardDump(&mm, &test, cfg.forwardDump, cfg.outDir);
    }
    mbv2Free(&mm);
    mbv2FreeSplit(&test);
    return 0;
}
