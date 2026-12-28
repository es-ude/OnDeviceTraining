#define SOURCE_FILE "har_classifier_train_c_finetune"

/* #380 PR3: two-stage pretrain -> freeze -> finetune demo. Same model/data as
 * train_c.c. Stage 1 trains the full model, serializes it to an ODTS
 * checkpoint. Stage 2 rebuilds the SAME topology with the three Conv1d
 * factories set `.trainable = TRAINABLE_FALSE`, deserializes the stage-1
 * checkpoint into it (Task 1's tolerant grad-presence load: a fully-trainable
 * file loads cleanly into a frozen-backbone skeleton, grads skipped), builds
 * an optimizer over it (PR1: frozen layers are optimizer-invisible -- it
 * collects ONLY the head Linear's weight+bias), and fine-tunes just the head.
 *
 * The report lines below are the point of the example: PR2's backward
 * truncation means stage 2 never computes or allocates a dx wire below the
 * head, collapsing the transient dx ping-pong that dominates stage 1's
 * backward memory. */

#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#include "BatchView.h"
#include "CalculateGradsSequential.h"
#include "Common.h"
#include "Conv1dApi.h"
#include "DataLoader.h"
#include "DataLoaderApi.h"
#include "Deserialize.h"
#include "FlattenApi.h"
#include "InferenceApi.h"
#include "Layer.h"
#include "LayerCommon.h"
#include "LayerQuant.h"
#include "LinearApi.h"
#include "LossFunction.h"
#include "NPYLoaderApi.h"
#include "OptimizerApi.h"
#include "Pool1dApi.h"
#include "Quantization.h"
#include "QuantizationApi.h"
#include "RNG.h"
#include "ReluApi.h"
#include "RematScheduler.h"
#include "Serialize.h"
#include "SgdApi.h"
#include "SoftmaxApi.h"
#include "StorageApi.h"
#include "Tensor.h"
#include "TensorApi.h"
#include "TraceApi.h"
#include "TrainingLoopApi.h"

#include "mem_instrument.h"
#include "npy_writer.h"
#include "remat_select.h"

#define BATCH 64 /* macro-batch: loader groups 64 samples per optimizer step */
/* Micro-batch = concurrent samples per forward/backward. The training loop
 * streams the macro-batch one sample at a time (loss.md B=1), so peak activation
 * memory is ONE sample's worth — this is what the analytic footprint must use. */
#define MICRO_BATCH 1
#define NUM_CLASSES 6

#define IN_CHANNELS 9
#define LEN_INPUT 128

#define C1_OUT 16
#define C1_K 7
#define C2_OUT 32
#define C2_K 5
#define C3_OUT 64
#define C3_K 3

/* 3 x (Conv1d + ReLU + Pool) + Flatten + Linear + Softmax = 12 layers.
 * model[10] (head Linear) is the sole trainable layer once conv1/conv2/conv3
 * freeze -- see the dxPeakBytesFrozenHead comment below. */
#define MODEL_SIZE 12

static dataset_t g_trainDataset;
static dataset_t g_valDataset;
static dataset_t g_testDataset;

/* Runtime config (env-overridable); defaults mirror train_c.c's single EPOCHS. */
static int g_stage1Epochs = 20;
static int g_stage2Epochs = 20;
static float g_lr = 0.01f;
static float g_momentum = 0.9f;
static unsigned g_seed = 42;

static float envFloat(const char *name, float dflt) {
    const char *v = getenv(name);
    return (v != NULL && v[0] != '\0') ? strtof(v, NULL) : dflt;
}
static int envInt(const char *name, int dflt) {
    const char *v = getenv(name);
    return (v != NULL && v[0] != '\0') ? (int)strtol(v, NULL, 10) : dflt;
}

static tensorArray_t *buildOneHotLabels(tensorArray_t *intLabels) {
    tensorArray_t *out = reserveMemory(sizeof(tensorArray_t));
    tensor_t **arr = reserveMemory(intLabels->size * sizeof(tensor_t *));
    out->array = arr;
    out->size = intLabels->size;

    for (size_t i = 0; i < intLabels->size; ++i) {
        size_t *dims = reserveMemory(1 * sizeof(size_t));
        size_t *order = reserveMemory(1 * sizeof(size_t));
        dims[0] = NUM_CLASSES;
        order[0] = 0;
        shape_t *shape = reserveMemory(sizeof(shape_t));
        shape->dimensions = dims;
        shape->orderOfDimensions = order;
        shape->numberOfDimensions = 1;

        quantization_t *q = quantizationInitFloat();
        tensor_t *t = initTensor(shape, q, NULL);

        int32_t cls = ((int32_t *)intLabels->array[i]->data)[0];
        float *data = (float *)t->data;
        for (size_t c = 0; c < NUM_CLASSES; ++c) {
            data[c] = (c == (size_t)cls) ? 1.0f : 0.0f;
        }
        arr[i] = t;
    }
    return out;
}

static void initDataSets(void) {
    /* Data path: reuse legacy directory; v2 doesn't duplicate the data. */
    tensorArray_t *trainItems = npyLoad("examples/har_classifier/data/train_x.npy");
    tensorArray_t *trainLabelsRaw = npyLoad("examples/har_classifier/data/train_y.npy");
    g_trainDataset.items = trainItems;
    g_trainDataset.labels = buildOneHotLabels(trainLabelsRaw);

    tensorArray_t *valItems = npyLoad("examples/har_classifier/data/val_x.npy");
    tensorArray_t *valLabelsRaw = npyLoad("examples/har_classifier/data/val_y.npy");
    g_valDataset.items = valItems;
    g_valDataset.labels = buildOneHotLabels(valLabelsRaw);

    tensorArray_t *testItems = npyLoad("examples/har_classifier/data/test_x.npy");
    tensorArray_t *testLabelsRaw = npyLoad("examples/har_classifier/data/test_y.npy");
    g_testDataset.items = testItems;
    g_testDataset.labels = buildOneHotLabels(testLabelsRaw);
}

static sample_t *getTrainSample(size_t id) {
    return npyGetSample(&g_trainDataset, id);
}
static sample_t *getTestSample(size_t id) {
    return npyGetSample(&g_testDataset, id);
}
static size_t getTestSize(void) {
    return g_testDataset.items->size;
}

/* Same 12-layer topology as train_c.c. `freezeConv` sets `.trainable =
 * TRAINABLE_FALSE` on the three Conv1d factories (model[0]/[3]/[6]) for stage
 * 2 -- the head Linear (model[10]) always stays at the trainable default. */
static void buildModel(layer_t **model, layerQuant_t *lq, bool freezeConv,
                       const trainingRng_t *rng) {
    trainable_t convTrainable = freezeConv ? TRAINABLE_FALSE : TRAINABLE_DEFAULT;
    const rngKey_t initKey0 = trainingRngInitKey(rng, 0);
    const rngKey_t initKey3 = trainingRngInitKey(rng, 3);
    const rngKey_t initKey6 = trainingRngInitKey(rng, 6);
    const rngKey_t initKey10 = trainingRngInitKey(rng, 10);

    /* Block 1: Conv1d(9->16, K=7, padding=SAME), ReLU, MaxPool(K=2, S=2). */
    model[0] = conv1dLayerInit(&(conv1dInit_t){.inChannels = IN_CHANNELS,
                                               .outChannels = C1_OUT,
                                               .kernelSize = C1_K,
                                               .padding = SAME,
                                               .trainable = convTrainable,
                                               .weightInit.key = &initKey0},
                               lq);
    model[1] = reluLayerInit(lq);
    model[2] = maxPool1dLayerInit(
        &(maxPool1dInit_t){
            .kernelSize = 2, .stride = 2, .inputChannels = C1_OUT, .inputLength = LEN_INPUT},
        lq);

    /* Block 2 */
    model[3] = conv1dLayerInit(&(conv1dInit_t){.inChannels = C1_OUT,
                                               .outChannels = C2_OUT,
                                               .kernelSize = C2_K,
                                               .padding = SAME,
                                               .trainable = convTrainable,
                                               .weightInit.key = &initKey3},
                               lq);
    model[4] = reluLayerInit(lq);
    model[5] = maxPool1dLayerInit(
        &(maxPool1dInit_t){
            .kernelSize = 2, .stride = 2, .inputChannels = C2_OUT, .inputLength = LEN_INPUT / 2},
        lq);

    /* Block 3 */
    model[6] = conv1dLayerInit(&(conv1dInit_t){.inChannels = C2_OUT,
                                               .outChannels = C3_OUT,
                                               .kernelSize = C3_K,
                                               .padding = SAME,
                                               .trainable = convTrainable,
                                               .weightInit.key = &initKey6},
                               lq);
    model[7] = reluLayerInit(lq);
    model[8] = avgPool1dLayerInit(
        &(avgPool1dInit_t){.kernelSize = LEN_INPUT / 4, .stride = LEN_INPUT / 4}, lq);

    /* Head — always trainable, even in stage 2. */
    model[9] = flattenLayerInit();
    model[10] = linearLayerInit(&(linearInit_t){.inFeatures = C3_OUT,
                                                .outFeatures = NUM_CLASSES,
                                                .weightInit.key = &initKey10},
                                lq);
    model[11] = softmaxLayerInit(lq);
}

/* Frees what buildModel built; call after freeOptim of any optimizer over the model. */
static void freeModel(layer_t **model) {
    for (size_t i = 0; i < 9; i += 3) {
        freeConv1dLayer(model[i]);
        freeReluLayer(model[i + 1]);
    }
    freeMaxPool1dLayer(model[2]);
    freeMaxPool1dLayer(model[5]);
    freeAvgPool1dLayer(model[8]);
    freeFlattenLayer(model[9]);
    freeLinearLayer(model[10]);
    freeSoftmaxLayer(model[11]);
}

static FILE *g_log_file = NULL;
static int g_first_epoch = 1;
static int g_currentStage = 1;
static struct timespec g_epoch_t0;

static void epochCallback(epochInfo_t info, epochStats_t evalStats, void *ctx) {
    (void)ctx;
    struct timespec t1;
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double wall_s =
        (double)(t1.tv_sec - g_epoch_t0.tv_sec) + (double)(t1.tv_nsec - g_epoch_t0.tv_nsec) * 1e-9;

    if (!g_first_epoch) {
        fprintf(g_log_file, ",\n");
    }
    fprintf(g_log_file,
            "    {\"stage\": %d, \"epoch\": %zu, \"step_losses\": [], \"train_loss\": %.6f, "
            "\"val_loss\": %.6f, \"val_acc\": %.6f, \"wall_s\": %.4f}",
            g_currentStage, info.epoch, (double)info.trainLoss, (double)evalStats.loss,
            (double)evalStats.accuracy, wall_s);
    fflush(g_log_file);
    g_first_epoch = 0;

    fprintf(stdout, "stage%d epoch %zu: train_loss=%.4f val_loss=%.4f val_acc=%.4f wall_s=%.2f\n",
            g_currentStage, info.epoch, (double)info.trainLoss, (double)evalStats.loss,
            (double)evalStats.accuracy, wall_s);
    fflush(stdout);

    clock_gettime(CLOCK_MONOTONIC, &g_epoch_t0);
}

static int ensureDir(const char *p) {
    if (mkdir(p, S_IRWXU | S_IRWXG | S_IROTH | S_IXOTH) == 0) {
        return 0;
    }
    if (errno == EEXIST) {
        return 0;
    }
    fprintf(stderr, "ERROR: cannot create %s: %s\n", p, strerror(errno));
    return 1;
}

/* Sink for traceModelWeights: accumulates calcBytesPerTensor over every
 * weight/bias PARAM tensor in the model, frozen or not. Unlike
 * memInstrumentParamBytes(optim) (which walks only the optimizer's COLLECTED
 * -- i.e. trainable -- parameters), this is the TRUE resident params_b for a
 * model with frozen layers: a frozen Conv1d's weights are still live on
 * device, just not tracked by the optimizer or trained. Every prior HAR
 * binary had 100% trainable layers, where the two sums coincide; this is the
 * first one where they diverge. */
static void sumParamBytesSink(void *ctx, size_t layerIdx, layerType_t layerType, const char *phase,
                              tensor_t *tensor) {
    (void)layerIdx;
    (void)layerType;
    (void)phase;
    size_t *total = (size_t *)ctx;
    *total += calcBytesPerTensor(tensor);
}

static size_t modelResidentParamBytes(layer_t **model, size_t modelSize) {
    size_t total = 0;
    traceModelWeights(&MODEL_CHAIN(model, modelSize), "w", sumParamBytesSink, &total);
    return total;
}

/* #380 PR3: stage 2 freezes conv1/conv2/conv3; the head Linear (model[10])
 * is the ONLY trainable layer, and it is ALSO the only node with runsBackward
 * set (modelGradFlags: the Softmax above it is the CE combined-gradient skip,
 * the frozen convs below need no gradient): the one backward step is
 * BACKWARD(10), the first trainable layer, which
 * produces no dx -- no GRAD wire below the seed is EVER live under the remat
 * wire table's lifetimes. There is no dx pair in stage 2 at all; the sole
 * live gradient buffer is the combined CE+Softmax lossGrad seed, shape
 * [NUM_CLASSES]. Reusing memInstrumentHarDxPeakBytes's "peak concurrent dx
 * pair" formula here would misreport this collapse -- that formula prices in
 * a dx pair that, post-truncation, never exists -- so this is computed
 * directly instead of through the shared (full-model) helper. */
static size_t dxPeakBytesFrozenHead(size_t microBatch) {
    return (size_t)NUM_CLASSES * microBatch * sizeof(float);
}

/* Stage 2's scheduler (remat_select.h), keyed to one training sample's
 * [1, ...] view: the frozen backbone is part of its key, so stage 1 runs on
 * the training call's default instead. */
static bool buildStage2Remat(rematScheduler_t *s, const rematSelection_t *sel, layer_t **model2,
                             lossConfig_t lossConfig) {
    sample_t *keySample = getTrainSample(0);
    batchView_t keyView;
    bool built =
        rematSelectInit(s, sel, "har_classifier_finetune", &MODEL_CHAIN(model2, MODEL_SIZE),
                        lossConfig, batchViewOf(&keyView, keySample->item));
    freeSample(keySample);
    return built;
}

/* DUMP_PROBLEM=1: stage 2's problem, the one its scheduler is built for. */
static bool dumpStage2Problem(layer_t **model2, lossConfig_t lossConfig) {
    sample_t *keySample = getTrainSample(0);
    batchView_t keyView;
    bool dumped = rematSelectDumpProblem(stdout, stderr, &MODEL_CHAIN(model2, MODEL_SIZE),
                                         lossConfig, batchViewOf(&keyView, keySample->item));
    freeSample(keySample);
    return dumped;
}

int main(void) {
    if (ensureDir("examples/har_classifier/logs") != 0) {
        return 1;
    }
    if (ensureDir("examples/har_classifier/outputs") != 0) {
        return 1;
    }

    g_stage1Epochs = envInt("STAGE1_EPOCHS", g_stage1Epochs);
    g_stage2Epochs = envInt("STAGE2_EPOCHS", g_stage2Epochs);
    g_lr = envFloat("LR", g_lr);
    g_momentum = envFloat("MOMENTUM", g_momentum);
    g_seed = (unsigned)envInt("SEED", (int)g_seed);
    const char *logPath = getenv("LOG_PATH");
    const char *checkpointPath = "examples/har_classifier/outputs/har_pretrained.odts";
    rematSelection_t rematSel;
    if (!rematSelectFromEnv(&rematSel, MODEL_SIZE)) {
        return 1;
    }
    const lossConfig_t lossConfig = {
        .funcType = CROSS_ENTROPY, .backwardReduction = REDUCTION_MEAN, .classWeights = NULL};
    /* Stage 2's memory scheme; zeroed, so the deinit is a no-op when none
     * was built. */
    rematScheduler_t remat = {0};
    trainingCall_t rematCall = {0};

#ifdef ODT_MEM_PROFILE
    /* Reset the heap counter before the first reserveMemory so dataset_b starts
     * from a clean baseline. */
    memProfileReset();
#endif

    initDataSets();

#ifdef ODT_MEM_PROFILE
    size_t markDataset = memProfileMark(); /* dataset_b */
#endif

    dataLoader_t *testLoader =
        dataLoaderInit(npyDatasetSample, &g_testDataset, g_testDataset.items->size, 1, NULL, NULL,
                       /*shuffle*/ false,
                       /*dropLast*/ true);
    dataLoader_t *trainLoader = dataLoaderInit(npyDatasetSample, &g_trainDataset,
                                               g_trainDataset.items->size, BATCH, NULL, NULL,
                                               /*shuffle*/ true, /*dropLast*/ true);
    dataLoader_t *valLoader =
        dataLoaderInit(npyDatasetSample, &g_valDataset, g_valDataset.items->size, 1, NULL, NULL,
                       /*shuffle*/ false,
                       /*dropLast*/ true);

    layerQuant_t lq;
    layerQuantInitUniform(&lq, quantizationInitFloat());

    trainingRng_t rng;
    trainingRngInit(&rng, g_seed);
    rematCall.rng = &rng;

    if (rematSel.dryPlan || rematSel.dumpProblem) {
        /* The stage-2 plan and problem depend on topology, frozen flags and
         * the input shape, not on weights: no stage-1 checkpoint is needed. */
        layer_t *planModel[MODEL_SIZE];
        buildModel(planModel, &lq, /*freezeConv*/ true, &rng);
        if (rematSel.dumpProblem) {
            return dumpStage2Problem(planModel, lossConfig) ? 0 : 1;
        }
        if (!buildStage2Remat(&remat, &rematSel, planModel, lossConfig)) {
            return 1;
        }
        rematSelectPrintPlan(stdout, "har_classifier_finetune", &rematSel, &remat);
        rematSchedulerDeinit(&remat);
        return 0;
    }

    const char *outLog = (logPath != NULL && logPath[0] != '\0')
                             ? logPath
                             : "examples/har_classifier/logs/c_finetune.json";
    g_log_file = fopen(outLog, "w");
    if (!g_log_file) {
        fprintf(stderr, "ERROR: cannot open log file for writing\n");
        return 1;
    }
    fprintf(g_log_file,
            "{\n"
            "  \"impl\": \"c-finetune\",\n"
            "  \"example\": \"har_classifier\",\n"
            "  \"config\": {\"stage1_epochs\": %d, \"stage2_epochs\": %d, \"batch\": %d, "
            "\"lr\": %.6f, \"momentum\": %.6f, \"seed\": %u",
            g_stage1Epochs, g_stage2Epochs, BATCH, (double)g_lr, (double)g_momentum, g_seed);
    rematSelectPrintConfigKeys(g_log_file, &rematSel);
    if (rematSel.chosen) {
        /* Stage 1 runs on the training call's default: the scheduler and the
         * memory section's remat keys are stage 2's. */
        fprintf(g_log_file, ", \"remat_stage\": 2");
    }
    fprintf(g_log_file, "},\n  \"epochs\": [\n");
    fflush(g_log_file);

    /* ---- Stage 1: full trainable model ------------------------------------ */

    layer_t *model[MODEL_SIZE];
    buildModel(model, &lq, /*freezeConv*/ false, &rng);

    quantization_t *momentumQ1 = quantizationInitFloat();
    optimizer_t *sgd1 = sgdMCreateOptim(
        g_lr, g_momentum, /*weightDecay*/ 0.0f, &MODEL_CHAIN(model, MODEL_SIZE), momentumQ1,
        (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});
    freeQuantization(momentumQ1);

    clock_gettime(CLOCK_MONOTONIC, &g_epoch_t0);
    g_currentStage = 1;
    trainingRunResult_t stage1Result =
        trainingRun(&MODEL_CHAIN(model, MODEL_SIZE), lossConfig, trainLoader, valLoader, sgd1,
                    g_stage1Epochs, calculateGradsSequential, inferenceWithLoss,
                    &(trainingRunOptions_t){.callback = epochCallback, .rng = &rng});
    (void)stage1Result;

    epochStats_t stage1TestStats =
        evaluationEpochWithMetrics(&MODEL_CHAIN(model, MODEL_SIZE), CROSS_ENTROPY, testLoader,
                                   inferenceWithLoss, REDUCTION_MEAN, 0);
    fprintf(stdout, "STAGE1 test_loss=%.4f test_acc=%.4f\n", (double)stage1TestStats.loss,
            (double)stage1TestStats.accuracy);

    /* Analytic full-model figures, captured BEFORE freeing stage 1. */
    size_t gradsFullB = memInstrumentGradBytes(sgd1);
    size_t optstateFullB = memInstrumentOptStateBytes(sgd1);
    size_t dxPeakStage1B = memInstrumentHarDxPeakBytes(MICRO_BATCH, NULL);
    size_t paramsFullB = modelResidentParamBytes(model, MODEL_SIZE);

    FILE *fOut = fopen(checkpointPath, "wb");
    if (!fOut) {
        fprintf(stderr, "ERROR: cannot open %s for writing\n", checkpointPath);
        return 1;
    }
    serializeModel(&MODEL_CHAIN(model, MODEL_SIZE), fOut);
    fclose(fOut);

    /* Teardown of stage 1 before stage 2 builds its model, so stage 2's heap
     * figures do not carry stage 1's parameters. */
    freeOptim(sgd1);
    freeModel(model);

    /* ---- Stage 2: frozen backbone, head-only finetune --------------------- */

#ifdef ODT_MEM_PROFILE
    size_t markBeforeModel2 = memProfileMark();
#endif
    layer_t *model2[MODEL_SIZE];
    buildModel(model2, &lq, /*freezeConv*/ true, &rng);
#ifdef ODT_MEM_PROFILE
    size_t markAfterModel2 = memProfileMark(); /* params_grads_b = delta */
    size_t markBeforeOpt2 = 0, markAfterOpt2 = 0;
#endif

    FILE *fIn = fopen(checkpointPath, "rb");
    if (!fIn) {
        fprintf(stderr, "ERROR: cannot open %s for reading\n", checkpointPath);
        return 1;
    }
    deserializeModel(&MODEL_CHAIN(model2, MODEL_SIZE), fIn);
    fclose(fIn);

#ifdef ODT_MEM_PROFILE
    markBeforeOpt2 = memProfileMark();
#endif
    quantization_t *momentumQ2 = quantizationInitFloat();
    optimizer_t *sgd2 = sgdMCreateOptim(
        g_lr, g_momentum, /*weightDecay*/ 0.0f, &MODEL_CHAIN(model2, MODEL_SIZE), momentumQ2,
        (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});
    freeQuantization(momentumQ2);
#ifdef ODT_MEM_PROFILE
    markAfterOpt2 = memProfileMark(); /* optstate_b = delta */
#endif
    if (sgd2->sizeStates != 2) {
        fprintf(stderr,
                "ERROR: expected 2 trainable states (head weight+bias) after freezing the "
                "conv backbone, got %zu\n",
                sgd2->sizeStates);
        return 1;
    }

    if (rematSel.chosen) {
        if (!buildStage2Remat(&remat, &rematSel, model2, lossConfig)) {
            return 1;
        }
        rematCall.remat = &remat;
    }

    clock_gettime(CLOCK_MONOTONIC, &g_epoch_t0);
    g_currentStage = 2;
    trainingRunResult_t stage2Result = trainingRun(
        &MODEL_CHAIN(model2, MODEL_SIZE), lossConfig, trainLoader, valLoader, sgd2, g_stage2Epochs,
        calculateGradsSequential, inferenceWithLoss,
        &(trainingRunOptions_t){.callback = epochCallback, .remat = rematCall.remat, .rng = &rng});
    (void)stage2Result;

    epochStats_t stage2TestStats =
        evaluationEpochWithMetrics(&MODEL_CHAIN(model2, MODEL_SIZE), CROSS_ENTROPY, testLoader,
                                   inferenceWithLoss, REDUCTION_MEAN, 0);
    fprintf(stdout, "STAGE2 test_loss=%.4f test_acc=%.4f\n", (double)stage2TestStats.loss,
            (double)stage2TestStats.accuracy);

    fprintf(g_log_file,
            "\n  ],\n"
            "  \"final\": {\"stage1_test_loss\": %.6f, \"stage1_test_acc\": %.6f, "
            "\"stage2_test_loss\": %.6f, \"stage2_test_acc\": %.6f, \"test_auc\": null}",
            (double)stage1TestStats.loss, (double)stage1TestStats.accuracy,
            (double)stage2TestStats.loss, (double)stage2TestStats.accuracy);
    fflush(g_log_file);

    /* Analytic frozen-model figures, plus the headline dx-peak collapse. */
    size_t gradsFrozenB = memInstrumentGradBytes(sgd2);
    size_t optstateFrozenB = memInstrumentOptStateBytes(sgd2);
    size_t dxPeakStage2B = dxPeakBytesFrozenHead(MICRO_BATCH);
    size_t paramsFrozenB = modelResidentParamBytes(model2, MODEL_SIZE);

    fprintf(stdout,
            "FREEZE params_full_b=%zu params_frozen_b=%zu (unchanged: freezing "
            "doesn't evict resident weights)\n",
            paramsFullB, paramsFrozenB);
    fprintf(stdout, "FREEZE optstate_analytic_full_b=%zu optstate_analytic_frozen_b=%zu\n",
            optstateFullB, optstateFrozenB);
    fprintf(stdout, "FREEZE grads_full_b=%zu grads_frozen_b=%zu\n", gradsFullB, gradsFrozenB);
    fprintf(stdout, "FREEZE dx_peak_stage1_b=%zu dx_peak_stage2_b=%zu\n", dxPeakStage1B,
            dxPeakStage2B);
    fflush(stdout);

    /* Predictions on the fine-tuned (stage 2) model. A distinct filename from
     * train_c.c/train_c_adamw.c's c_predictions.npy -- this is a different
     * model, and clobbering their comparison artifact would silently break
     * compare.py for anyone running the binaries back-to-back. */
    size_t numTest = getTestSize();
    int32_t *predictions = malloc(numTest * sizeof(int32_t));
    if (!predictions) {
        fprintf(stderr, "OOM allocating predictions\n");
        return 1;
    }

    for (size_t i = 0; i < numTest; ++i) {
        sample_t *s = getTestSample(i);
        batchView_t itemView;
        tensor_t *out =
            inference(&MODEL_CHAIN(model2, MODEL_SIZE), batchViewOf(&itemView, s->item));
        float *probs = (float *)out->data;
        size_t argmax = 0;
        float best = probs[0];
        for (size_t c = 1; c < NUM_CLASSES; ++c) {
            if (probs[c] > best) {
                best = probs[c];
                argmax = c;
            }
        }
        predictions[i] = (int32_t)argmax;
        freeTensor(out);
        freeSample(s);
    }

    size_t outShape[] = {numTest};
    int status = 0;
    int rc = npyWriteInt32("examples/har_classifier/outputs/c_predictions_finetune.npy",
                           predictions, outShape, 1);
    if (rc != 0) {
        fprintf(stderr, "ERROR: npyWriteInt32 failed (rc=%d)\n", rc);
        status = 1;
    }
    free(predictions);

    /* Leave the JSON object OPEN (no closing brace): the "memory" block, if
     * profiling is enabled, is appended after predictions are written — the stack probe
     * runs one REAL step and mutates the model, so it must follow the inference
     * loop above — then close the object. */
#ifdef ODT_MEM_PROFILE
    memReport_t report = {0};
    report.sym_bits = -1; /* float binary: no SYM width */
    report.storage_dtype = "float";
    report.dataset_b = markDataset;
    /* Stage 2's build/optimizer heap deltas (bracketed above, around model2's
     * buildModel/sgdMCreateOptim calls) — stage 1's already-freed footprint is
     * excluded by construction, since these are DELTAS taken after stage 1
     * finished. */
    report.params_grads_b = markAfterModel2 - markBeforeModel2;
    report.optstate_b = markAfterOpt2 - markBeforeOpt2;
    report.params_b = paramsFrozenB;
    report.grads_b = gradsFrozenB;
    report.optstate_analytic_b = optstateFrozenB;
    report.activations_b = memInstrumentHarActivationBytes(MICRO_BATCH, NULL);
    report.io_b = memInstrumentHarIoBytes(MICRO_BATCH);
    report.pool_backward_b = memInstrumentPoolBackwardBytes(&MODEL_CHAIN(model2, MODEL_SIZE));
    report.dx_peak_b = dxPeakStage2B;

    sample_t *stepSample = getTrainSample(0);
    memStepCtx_t stepCtx = {
        .model = MODEL_CHAIN(model2, MODEL_SIZE),
        .lossConfig = lossConfig,
        .input = stepSample->item,
        .label = stepSample->label,
        .optim = sgd2,
        .call = &rematCall,
    };
    report.stack_peak_b = memInstrumentStackPeakBytes(&stepCtx, 1u << 20);
    freeSample(stepSample);

    memInstrumentSetRemat(&report, rematCall.remat);
    report.heap_peak_b = memProfilePeakBytes();
    report.rss_peak_kb = memProfileRssPeakKb();
    memInstrumentFinalize(&report);
    memInstrumentPrintReconciliation(&report);

    fprintf(g_log_file, ",\n  \"memory\": ");
    memInstrumentEmitJson(g_log_file, &report);
#endif
    fprintf(g_log_file, "\n}\n");
    fclose(g_log_file);

    rematSchedulerDeinit(&remat);
    freeOptim(sgd2);
    freeModel(model2);
    return status;
}
