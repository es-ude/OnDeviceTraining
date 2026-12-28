#define SOURCE_FILE "mbv2_finetune_train"

#include <errno.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "CalculateGradsSequential.h"
#include "Common.h"
#include "DataLoaderApi.h"
#include "InferenceApi.h"
#include "LossFunction.h"
#include "LrScheduler.h"
#include "NPYLoaderApi.h"
#include "OptimizerApi.h"
#include "QuantizationApi.h"
#include "RematScheduler.h"
#include "SgdApi.h"
#include "StorageApi.h"
#include "TensorApi.h"
#include "TrainingEpochDefault.h"
#include "TrainingLoopApi.h"
#include "mbv2_mem.h"
#include "mbv2_train.h"
#include "npy_writer.h"

/* The full test split is scored at epochs 10, 20, ... and the last one (upstream); val_* covers
 * its first rows every epoch. final.test_acc in c.json is the last scored epoch's. */
#define EVAL_EVERY 10
#define MONITOR_ROWS 256
/* The updates of a memory run. */
#define MEM_UPDATES 4

/* File-scope because the loader and epoch callbacks take no context. */
static struct {
    const mbv2Model_t *mm;
    const runConfig_t *cfg;
    const char *dataDir;
    const evalSplit_t *monitor;
    evalSplit_t test;     /* loaded only while an eval epoch scores it */
    tensorArray_t *items; /* the current epoch's file */
    tensorArray_t *labels;
    size_t epochRows; /* rows trained per epoch: they fix the schedule and the loader's indices */
    FILE *log;
    struct timespec epochT0;
    epochStats_t lastTest;
} g_run;

static sample_t *sampleOf(const tensorArray_t *items, const tensorArray_t *labels, size_t id) {
    sample_t *s = reserveMemory(sizeof(sample_t));
    s->item = items->array[id];
    s->label = labels->array[id];
    return s;
}

static sample_t *getTrainSample(size_t id, void *ctx) {
    (void)ctx;
    return sampleOf(g_run.items, g_run.labels, id);
}
static size_t getTrainSize(void) {
    return g_run.epochRows;
}
static sample_t *getMonitorSample(size_t id, void *ctx) {
    (void)ctx;
    return sampleOf(g_run.monitor->items, g_run.monitor->labels, id);
}
static size_t getMonitorSize(void) {
    return g_run.monitor->items->size;
}
static sample_t *getTestSample(size_t id, void *ctx) {
    (void)ctx;
    return sampleOf(g_run.test.items, g_run.test.labels, id);
}

static void loadEpoch(size_t epoch) {
    mbv2LoadTrainEpoch(g_run.dataDir, g_run.cfg->seed, epoch, g_run.monitor, &g_run.items,
                       &g_run.labels);
}

static void freeEpoch(void) {
    freeTensorArray(g_run.labels);
    freeTensorArray(g_run.items);
}

/* ---- step trace ----------------------------------------------------------------------------- */

static struct {
    float *losses;
    size_t count;          /* updates recorded */
    size_t callsPerUpdate; /* batch / micro-batch */
    size_t calls;          /* of the current update */
    double sum;
    bool ended; /* past the first non-finite loss, where the twin stops training */
} g_trace;

/* One loss per optimizer update: the mean over the update's micro-batch calls. */
static trainingStats_t *tracedLossGrads(const model_t *model, lossConfig_t lossConfig,
                                        reduction_t forwardReduction, tensor_t *input,
                                        tensor_t *label, const trainingCall_t *call) {
    trainingStats_t *stats =
        calculateGradsSequential(model, lossConfig, forwardReduction, input, label, call);
    if (g_trace.ended) {
        return stats;
    }
    g_trace.sum += (double)stats->loss;
    if (++g_trace.calls == g_trace.callsPerUpdate) {
        const float loss = (float)(g_trace.sum / (double)g_trace.callsPerUpdate);
        g_trace.losses[g_trace.count++] = loss;
        g_trace.ended = !isfinite(loss);
        g_trace.calls = 0;
        g_trace.sum = 0.0;
    }
    return stats;
}

/* ---- epochs --------------------------------------------------------------------------------- */

/* The whole test split, loaded for this call only: at FLOAT32 it takes over 1 GiB. */
static epochStats_t scoreTestSplit(void) {
    g_run.test = mbv2LoadTestSplit(g_run.dataDir);
    /* Batch 1, so no row is dropped; the micro-batch only groups rows. */
    dataLoader_t *loader =
        dataLoaderInit(getTestSample, NULL, g_run.test.items->size, 1, NULL, NULL,
                       /*shuffle*/ false, /*dropLast*/ true);
    const epochStats_t stats =
        evaluationEpochWithMetrics(&g_run.mm->m, CROSS_ENTROPY, loader, inferenceWithLoss,
                                   REDUCTION_MEAN, g_run.cfg->microBatch);
    freeDataLoader(loader);
    mbv2FreeSplit(&g_run.test);
    return stats;
}

static void logEpoch(epochInfo_t info, epochStats_t monitor, bool scored) {
    const double wallS = mbv2SecondsSince(&g_run.epochT0);
    fprintf(g_run.log,
            "%s    {\"epoch\": %zu, \"step_losses\": [], \"train_loss\": %.9g, "
            "\"val_loss\": %.9g, \"val_acc\": %.9g, \"lr\": %.9g, \"batch_size\": %zu, "
            "\"parameter_updates\": %zu, ",
            info.epoch == 0 ? "" : ",\n", info.epoch, (double)info.trainLoss, (double)monitor.loss,
            (double)monitor.accuracy, (double)info.learningRate, info.batchSize,
            info.parameterUpdates);
    printf("epoch %zu: lr=%.6g train_loss=%.4f val_loss=%.4f val_acc=%.4f", info.epoch,
           (double)info.learningRate, (double)info.trainLoss, (double)monitor.loss,
           (double)monitor.accuracy);
    if (scored) {
        fprintf(g_run.log, "\"test_loss\": %.9g, \"test_acc\": %.9g, ", (double)g_run.lastTest.loss,
                (double)g_run.lastTest.accuracy);
        printf(" test_acc=%.4f", (double)g_run.lastTest.accuracy);
    }
    fprintf(g_run.log, "\"wall_s\": %.4f}", wallS);
    fflush(g_run.log);
    printf(" wall_s=%.2f\n", wallS);
}

/* trainingRun calls back after the epoch's monitor evaluation and before the next epoch reads its
 * first sample: the one point to score the test split and swap the epoch file. The finished
 * epoch's file is freed first, so the two never share memory with the test split. */
static void epochCallback(epochInfo_t info, epochStats_t monitor, void *ctx) {
    (void)ctx;
    const size_t done = info.epoch + 1;
    /* trainingRun's own stop rule (stopOnNonFiniteLoss): a diverged epoch is the last one. */
    const bool last =
        done == g_run.cfg->epochs || !isfinite(info.trainLoss) || !isfinite(monitor.loss);
    const bool scored = done % EVAL_EVERY == 0 || last;
    freeEpoch();
    if (scored) {
        g_run.lastTest = scoreTestSplit();
    }
    logEpoch(info, monitor, scored);

    clock_gettime(CLOCK_MONOTONIC, &g_run.epochT0);
    if (!last) {
        loadEpoch(done);
        if (g_run.items->size != g_run.epochRows) {
            fprintf(stderr,
                    "ERROR: %s/train_s%u_e%02zu.npy holds %zu rows, epoch 0's file %zu: the LR "
                    "schedule and the loader need the same count\n",
                    g_run.dataDir, g_run.cfg->seed, done, g_run.items->size, g_run.epochRows);
            exit(1);
        }
    }
    fflush(stdout);
}

/* ---- run ------------------------------------------------------------------------------------ */

/* Upstream's CosineLRwithWarmup, one step per update: linear from 0 over W updates, then a cosine
 * over D updates with the warm-up not subtracted, so it ends one step short of 0. The cosine is
 * initialised first: it must capture the base LR before the warm-up writes 0. Returns the one to
 * step; without warm-up that is the cosine alone. */
static lrScheduler_t *initSchedule(lrScheduler_t *warmup, lrScheduler_t *cosine, optimizer_t *sgd,
                                   const runConfig_t *cfg, size_t updatesPerEpoch) {
    cosineAnnealingLrInit(cosine, sgd, (cfg->epochs - cfg->warmupEpochs) * updatesPerEpoch, 0.0f);
    if (cfg->warmupEpochs == 0) {
        return cosine;
    }
    linearWarmupLrInit(warmup, sgd, cfg->warmupEpochs * updatesPerEpoch, 0.0f, cosine);
    return warmup;
}

/* An arena under `policy`, keyed to [microBatch, 3, inputHW, inputHW] inputs; prints its sizes.
 * Train with REMAT_PLAN_LIVENESS, the MCU configuration. Release with rematSchedulerDeinit. */
static void mbv2InitArena(rematScheduler_t *remat, const model_t *m, lossConfig_t loss,
                          rematPlanPolicy_t policy, size_t microBatch, size_t inputHW) {
    size_t dims[4] = {microBatch, 3, inputHW, inputHW};
    size_t order[4] = {0, 1, 2, 3};
    shape_t shape = {.dimensions = dims, .orderOfDimensions = order, .numberOfDimensions = 4};
    quantization_t q = {.type = FLOAT32};
    const tensor_t inputLike = {.shape = &shape, .quantization = &q};
    rematArenaInit(remat, m, loss, &inputLike, &(rematPlanSpec_t){.policy = policy});
    rematReport_t rep;
    rematSchedulerReport(remat, &rep);
    printf("remat %s: arena_b=%zu peak_live_b=%zu scratch_b=%zu metadata_b=%zu\n",
           policy == REMAT_PLAN_LIVENESS ? "liveness" : "store_all", rep.arenaBytes,
           rep.peakLiveBytes, rep.scratchBytes, rep.metadataBytes);
}

/* The recipe's SGD over m's trainable parameters, FLOAT32 state and arithmetic. Release with
 * freeOptim; it borrows the parameters mbv2Free frees, so it must not step after mbv2Free. */
static optimizer_t *mbv2CreateOptimizer(model_t *m, double lr) {
    quantization_t *momentumQ = quantizationInitFloat();
    optimizer_t *sgd =
        sgdMCreateOptim((float)lr, MBV2_MOMENTUM, MBV2_WEIGHT_DECAY, m, momentumQ,
                        (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});
    freeQuantization(momentumQ);
    return sgd;
}

/* Opens <outDir>/c.json and writes everything up to the epochs list. */
static void openLog(const runConfig_t *cfg, size_t numParams) {
    mbv2EnsureDir(cfg->outDir);
    char path[600];
    snprintf(path, sizeof path, "%s/c.json", cfg->outDir);
    g_run.log = fopen(path, "w");
    if (g_run.log == NULL) {
        fprintf(stderr, "ERROR: cannot open %s: %s\n", path, strerror(errno));
        exit(1);
    }
    fprintf(g_run.log,
            "{\n"
            "  \"impl\": \"c\",\n"
            "  \"example\": \"mbv2_finetune\",\n"
            "  \"config\": {\"epochs\": %zu, \"batch\": %zu, \"lr\": %.17g, \"momentum\": %.6g, "
            "\"seed\": %u, \"lr_schedule\": \"warmup_cosine\", \"warmup_epochs\": %zu, "
            "\"optimizer\": \"sgd\", \"weight_decay\": %.6g, \"micro_batch\": %zu, "
            "\"num_params\": %zu, \"arm\": \"%s\", \"scheme\": \"%s\", \"dataset\": \"%s\", "
            "\"toolchain\": \"%s\"},\n"
            "  \"epochs\": [\n",
            cfg->epochs, cfg->batch, cfg->lr, (double)MBV2_MOMENTUM, cfg->seed, cfg->warmupEpochs,
            (double)MBV2_WEIGHT_DECAY, cfg->microBatch, numParams, cfg->armName, cfg->schemeName,
            cfg->dataset, __VERSION__);
    fflush(g_run.log);
}

/* mem: NULL, or the memory run's report; such a run has no test score. */
static void closeLog(const trainingRunResult_t *result, const mbv2MemReport_t *mem) {
    fprintf(g_run.log, "\n  ],\n  \"final\": {");
    if (mem == NULL) {
        fprintf(g_run.log, "\"test_loss\": %.9g, \"test_acc\": %.9g, ", (double)g_run.lastTest.loss,
                (double)g_run.lastTest.accuracy);
    } else {
        fprintf(g_run.log, "\"test_loss\": null, \"test_acc\": null, ");
    }
    fprintf(g_run.log, "\"test_auc\": null, \"diverged\": %d, \"epochs_completed\": %zu}",
            result->stoppedOnNonFiniteLoss ? 1 : 0, result->epochsCompleted);
    if (mem != NULL) {
        fprintf(g_run.log, ",\n  \"memory\": ");
        mbv2MemWrite(mem, g_run.log);
    }
    fprintf(g_run.log, "\n}\n");
    /* A full disk must not pass for a finished run. */
    if (ferror(g_run.log) != 0 || fclose(g_run.log) != 0) {
        fprintf(stderr, "ERROR: writing c.json failed: %s\n", strerror(errno));
        exit(1);
    }
}

static void writeTrace(const char *outDir) {
    char path[600];
    snprintf(path, sizeof path, "%s/step_losses.npy", outDir);
    if (npyWriteFloat32(path, g_trace.losses, (const size_t[]){g_trace.count}, 1) != 0) {
        fprintf(stderr, "ERROR: cannot write %s\n", path);
        exit(1);
    }
    free(g_trace.losses);
}

typedef struct memArgs {
    const model_t *model;
    lossConfig_t loss;
    dataLoader_t *loader;
    optimizer_t *sgd;
    calculateGradsFn_t grads;
    size_t microBatch;
    trainingCall_t call;
    lrScheduler_t *schedule;
    float trainLoss;
} memArgs_t;

/* The epoch without trainingRun, which would evaluate inside the measurement. */
static void runMemEpoch(void *arg) {
    memArgs_t *a = arg;
    a->trainLoss = trainingEpochDefault(a->model, a->loss, a->loader, a->sgd, a->grads,
                                        REDUCTION_MEAN, a->microBatch, &a->call, a->schedule);
}

/* Measures the memory run's epoch and logs it, then fills the rest of the report. */
static trainingRunResult_t memoryRun(mbv2MemReport_t *mem, memArgs_t *args,
                                     dataLoader_t *monitorLoader, rematScheduler_t *remat) {
    const runConfig_t *cfg = g_run.cfg;
    const evalSplit_t *data = g_run.monitor;
    epochInfo_t info = {
        .learningRate = (float)cfg->lr, .batchSize = cfg->batch, .parameterUpdates = MEM_UPDATES};
    mbv2MemMeasure(mem, runMemEpoch, args);
    info.trainLoss = args->trainLoss;
    const epochStats_t monitor =
        evaluationEpochWithMetrics(args->model, args->loss.funcType, monitorLoader,
                                   inferenceWithLoss, REDUCTION_MEAN, cfg->microBatch);
    logEpoch(info, monitor, false);

    mbv2MemSizes(mem, g_run.mm, args->sgd, data->inputHW, data->classes);
    mbv2MemPlan(mem, g_run.mm, remat);
    mbv2MemHostPack(mem, g_run.mm);
    /* Built only now, so its arena is not in the measured peak. */
    rematScheduler_t storeAll;
    mbv2InitArena(&storeAll, args->model, args->loss, REMAT_PLAN_STORE_ALL, cfg->microBatch,
                  data->inputHW);
    rematSchedulerReport(&storeAll, &mem->storeAll);
    rematSchedulerDeinit(&storeAll);
    freeEpoch();
    return (trainingRunResult_t){.epochsCompleted = 1,
                                 .stoppedOnNonFiniteLoss =
                                     !isfinite(info.trainLoss) || !isfinite(monitor.loss)};
}

void mbv2Train(mbv2Model_t *mm, const runConfig_t *cfg, evalSplit_t *test, size_t testBytes,
               const char *dataDir) {
    const size_t testRows = test->items->size;
    const size_t liveBefore = memProfileMark(); /* the model and the whole test split */
    mbv2KeepFirstRows(test, MONITOR_ROWS);
    g_run.mm = mm;
    g_run.cfg = cfg;
    g_run.dataDir = dataDir;
    g_run.monitor = test;
    loadEpoch(0);
    /* The test split as cut, and the epoch file. */
    mbv2MemReport_t mem = {.dataset = testBytes + memProfileMark() - liveBefore};
    g_run.epochRows = cfg->mem ? MEM_UPDATES * cfg->batch : g_run.items->size;
    if (g_run.epochRows > g_run.items->size) {
        fprintf(stderr, "ERROR: MBV2_MEM=1 needs %zu train rows (%d batches of %zu), got %zu\n",
                g_run.epochRows, MEM_UPDATES, cfg->batch, g_run.items->size);
        exit(1);
    }
    /* Every file of a seed holds the whole split, so epoch 0's row count fixes the schedule. */
    const size_t updatesPerEpoch = g_run.epochRows / cfg->batch;
    if (updatesPerEpoch == 0) {
        fprintf(stderr, "ERROR: the train split holds %zu rows, fewer than one batch (%zu)\n",
                g_run.epochRows, cfg->batch);
        exit(1);
    }
    /* The files are shuffled already. */
    dataLoader_t *trainLoader =
        dataLoaderInit(getTrainSample, NULL, g_run.epochRows, (uint16_t)cfg->batch, NULL, NULL,
                       /*shuffle*/ false, /*dropLast*/ true);
    dataLoader_t *monitorLoader =
        dataLoaderInit(getMonitorSample, NULL, g_run.monitor->items->size, 1, NULL, NULL,
                       /*shuffle*/ false, /*dropLast*/ true);

    mem.loaderIndex = (getTrainSize() + getMonitorSize()) * sizeof(size_t);

    const lossConfig_t ce = defaultLossConfig(CROSS_ENTROPY);
    rematScheduler_t remat;
    mbv2InitArena(&remat, &mm->m, ce, REMAT_PLAN_LIVENESS, cfg->microBatch, test->inputHW);
    optimizer_t *sgd = mbv2CreateOptimizer(&mm->m, cfg->lr);
    lrScheduler_t warmup;
    lrScheduler_t cosine;
    lrScheduler_t *schedule = initSchedule(&warmup, &cosine, sgd, cfg, updatesPerEpoch);
    trainingRng_t rng;
    trainingRngInit(&rng, cfg->seed);

    if (cfg->stepTrace) {
        g_trace.callsPerUpdate = cfg->batch / cfg->microBatch;
        g_trace.losses = malloc(cfg->epochs * updatesPerEpoch * sizeof(float));
        if (g_trace.losses == NULL) {
            fprintf(stderr, "ERROR: out of memory\n");
            exit(1);
        }
    }
    const size_t numParams = mbv2CountTrainable(mm);
    openLog(cfg, numParams);
    printf("data %s: train %zu (%zu updates/epoch), test %zu; trainable parameters %zu; arm=%s "
           "scheme=%s epochs=%zu warmup=%zu lr=%g batch=%zu micro_batch=%zu seed=%u\n",
           cfg->dataset, g_run.epochRows, updatesPerEpoch, testRows, numParams, cfg->armName,
           cfg->schemeName, cfg->epochs, cfg->warmupEpochs, cfg->lr, cfg->batch, cfg->microBatch,
           cfg->seed);
    fflush(stdout);

    const trainingRunOptions_t options = {.lrScheduler = schedule,
                                          .lrStepPerOptimizerStep = true,
                                          .callback = epochCallback,
                                          .stopOnNonFiniteLoss = true,
                                          .microBatchSize = cfg->microBatch,
                                          .remat = &remat,
                                          .rng = &rng};
    struct timespec runT0;
    clock_gettime(CLOCK_MONOTONIC, &runT0);
    g_run.epochT0 = runT0;
    const calculateGradsFn_t grads = cfg->stepTrace ? tracedLossGrads : calculateGradsSequential;
    trainingRunResult_t result;
    if (cfg->mem) {
        memArgs_t args = {.model = &mm->m,
                          .loss = ce,
                          .loader = trainLoader,
                          .sgd = sgd,
                          .grads = grads,
                          .microBatch = cfg->microBatch,
                          .call = {.remat = &remat, .rng = &rng},
                          .schedule = schedule};
        result = memoryRun(&mem, &args, monitorLoader, &remat);
    } else {
        result = trainingRun(&mm->m, ce, trainLoader, monitorLoader, sgd, cfg->epochs, grads,
                             inferenceWithLoss, &options);
    }
    closeLog(&result, cfg->mem ? &mem : NULL);
    if (cfg->stepTrace) {
        writeTrace(cfg->outDir);
    }
    if (!cfg->mem) {
        printf("FINAL test_loss=%.4f test_acc=%.4f diverged=%d wall_s=%.1f\n",
               (double)g_run.lastTest.loss, (double)g_run.lastTest.accuracy,
               result.stoppedOnNonFiniteLoss ? 1 : 0, mbv2SecondsSince(&runT0));
    }

    rematSchedulerDeinit(&remat);
    freeOptim(sgd);
    freeDataLoader(monitorLoader);
    freeDataLoader(trainLoader);
}
