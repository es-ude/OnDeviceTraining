#define SOURCE_FILE "UNIT_TEST_KWT_TRAINING"

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "AdamWApi.h"
#include "AddApi.h"
#include "BorrowedLayer.h"
#include "CalculateGradsSequential.h"
#include "ClsPosEmbedApi.h"
#include "Conv1d.h"
#include "Conv1dApi.h"
#include "DataLoaderApi.h"
#include "GeluApi.h"
#include "InferenceApi.h"
#include "Layer.h"
#include "LayerNormApi.h"
#include "LayerQuant.h"
#include "LinearApi.h"
#include "LossFunction.h"
#include "LrScheduler.h"
#include "Model.h"
#include "ModelGraphApi.h"
#include "MultiHeadAttention.h"
#include "MultiHeadAttentionApi.h"
#include "OptimizerApi.h"
#include "ParameterWalk.h"
#include "QuantizationApi.h"
#include "RNG.h"
#include "RematPlan.h"
#include "RematScheduler.h"
#include "SelectTokenApi.h"
#include "SoftmaxApi.h"
#include "StorageApi.h"
#include "Tensor.h"
#include "TensorApi.h"
#include "TrainingLoopApi.h"
#include "expected_kwt.h"
#include "unity.h"

void setUp(void) {}
void tearDown(void) {}

#define KWT_SAMPLES 4
#define KWT_MICRO 2
#define KWT_STEPS 6
#define KWT_CIN 4
#define KWT_FRAMES 6
#define KWT_DIM 8
#define KWT_MLP 16
#define KWT_CLASSES 3
#define KWT_BLOCKS 2
/* conv, embed, 2 x (MHA, ADD, LN, Linear, GELU, Linear, ADD, LN), select, head, softmax */
#define KWT_NODES 21
#define KWT_EDGES 25 /* 17 one-input nodes + 4 ADDs x 2 */

typedef struct kwt {
    layer_t *layers[KWT_NODES];
    uint16_t inputStart[KWT_NODES + 1];
    uint16_t inputIds[KWT_EDGES];
    graphBuilder_t g;
    model_t m;
} kwt_t;

static tensor_t *buildFloatTensor(const size_t *dims, size_t rank, const float *src) {
    size_t *ownedDims = reserveMemory(rank * sizeof(size_t));
    memcpy(ownedDims, dims, rank * sizeof(size_t));
    size_t *order = reserveMemory(rank * sizeof(size_t));
    setOrderOfDimsForNewTensor(rank, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, ownedDims, rank, order);
    tensor_t *t = initTensor(shape, quantizationInitFloat(), NULL);
    if (src != NULL) {
        tensorFillFromFloatBuffer(t, src, calcNumberOfElementsByTensor(t));
    }
    return t;
}

/* The factories' random draws are overwritten by kwtInit; the key only has to be valid. */
static rngKey_t g_initKey;

static uint16_t addBlock(kwt_t *f, layerQuant_t *lq, uint16_t h) {
    uint16_t a = graphNode(&f->g,
                           mhaLayerInit(&(mhaInit_t){.embedDim = KWT_DIM,
                                                     .numHeads = 2,
                                                     .seqLen = KWT_FRAMES + 1,
                                                     .maxRows = KWT_MICRO,
                                                     .weightInit.key = &g_initKey},
                                        lq),
                           h);
    uint16_t r1 = graphMerge(&f->g, addLayerInit(lq), h, a);
    layerNormInit_t ln = {.normalizedShape = (size_t[]){KWT_DIM}, .numNormDims = 1, .eps = 1e-6f};
    uint16_t n1 = graphNode(&f->g, layerNormLayerInit(&ln, lq), r1);
    uint16_t up = graphNode(&f->g,
                            linearLayerInit(&(linearInit_t){.inFeatures = KWT_DIM,
                                                            .outFeatures = KWT_MLP,
                                                            .weightInit.key = &g_initKey},
                                            lq),
                            n1);
    uint16_t act = graphNode(&f->g, geluLayerInit(lq), up);
    uint16_t down = graphNode(&f->g,
                              linearLayerInit(&(linearInit_t){.inFeatures = KWT_MLP,
                                                              .outFeatures = KWT_DIM,
                                                              .weightInit.key = &g_initKey},
                                              lq),
                              act);
    uint16_t r2 = graphMerge(&f->g, addLayerInit(lq), n1, down);
    return graphNode(&f->g, layerNormLayerInit(&ln, lq), r2);
}

typedef struct paramCursor {
    const float *src; /* NULL: copy out of the params into dst */
    float *dst;
    bool grads;
    float scale;
    size_t tensor;
    size_t offset;
} paramCursor_t;

/* Walk order is the generator's order: tensor sizes are asserted on the way. */
static void copyParam(const paramRef_t *ref, void *ctx) {
    paramCursor_t *c = ctx;
    tensor_t *t = c->grads ? ref->parameter->grad : ref->parameter->param;
    size_t n = calcNumberOfElementsByTensor(t);
    TEST_ASSERT_TRUE_MESSAGE(c->tensor < KWT_NUM_TENSORS, "more tensors than the generator's");
    TEST_ASSERT_EQUAL_size_t_MESSAGE(kwtTensorSizes[c->tensor], n, "tensor size vs generator");
    float *data = (float *)t->data;
    for (size_t i = 0; i < n; i++) {
        if (c->src != NULL) {
            data[i] = c->src[c->offset + i];
        } else {
            c->dst[c->offset + i] = data[i] * c->scale;
        }
    }
    c->tensor++;
    c->offset += n;
}

static void walkParams(const model_t *m, paramCursor_t c) {
    forEachTrainableParameter(m, copyParam, &c);
    TEST_ASSERT_EQUAL_size_t(KWT_NUM_TENSORS, c.tensor);
    TEST_ASSERT_EQUAL_size_t(KWT_NUM_SCALARS, c.offset);
}

/* TK, every wire FLOAT32 on q, parameters loaded from kwtInit. */
static void buildKwt(kwt_t *f, quantization_t *q) {
    g_initKey = rngFold(rngKeyFromSeed(18u), RNG_TAG_INIT, 0u);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    graphBegin(&f->g, f->layers, f->inputStart, f->inputIds, KWT_NODES, KWT_EDGES);
    uint16_t h = graphNode(&f->g,
                           conv1dLayerInit(&(conv1dInit_t){.inChannels = KWT_CIN,
                                                           .outChannels = KWT_DIM,
                                                           .kernelSize = 1,
                                                           .weightInit.key = &g_initKey},
                                           &lq),
                           GRAPH_INPUT);
    h = graphNode(&f->g,
                  clsPosEmbedLayerInit(&(clsPosEmbedInit_t){.embedDim = KWT_DIM,
                                                            .numTokens = KWT_FRAMES,
                                                            .weightInit.key = &g_initKey},
                                       &lq),
                  h);
    for (size_t b = 0; b < KWT_BLOCKS; b++) {
        h = addBlock(f, &lq, h);
    }
    h = graphNode(&f->g, selectTokenLayerInit(0, &lq), h);
    h = graphNode(&f->g,
                  linearLayerInit(&(linearInit_t){.inFeatures = KWT_DIM,
                                                  .outFeatures = KWT_CLASSES,
                                                  .weightInit.key = &g_initKey},
                                  &lq),
                  h);
    (void)graphNode(&f->g, softmaxLayerInit(&lq), h);
    f->m = graphFinish(&f->g);
    walkParams(&f->m, (paramCursor_t){.src = kwtInit});
}

/* freeOptim has already freed every parameter: free what each layer owns besides them. */
static void freeKwtShells(kwt_t *f) {
    for (size_t j = 0; j < f->m.numLayers; j++) {
        layer_t *layer = f->layers[j];
        switch (layer->type) {
        case CONV1D:
            layer->config->conv1d->weights = NULL;
            layer->config->conv1d->bias = NULL;
            freeConv1dLayer(layer);
            continue;
        case CLS_POS_EMBED:
            freeReservedMemory(layer->config->clsPosEmbed);
            break;
        case MULTI_HEAD_ATTENTION: {
            mhaConfig_t *c = layer->config->mha;
            freeTensor(c->qkv);
            freeTensor(c->probs);
            freeTensor(c->context);
            freeReservedMemory(c);
            break;
        }
        case LAYERNORM:
            freeReservedMemory(layer->config->layerNorm->normalizedShape);
            freeReservedMemory(layer->config->layerNorm);
            break;
        case LINEAR:
            freeLinearLayerShellOnly(layer);
            continue;
        case GELU:
            freeGeluLayer(layer);
            continue;
        case ADD:
            freeAddLayer(layer);
            continue;
        case SELECT_TOKEN:
            freeSelectTokenLayer(layer);
            continue;
        case SOFTMAX:
            freeSoftmaxLayer(layer);
            continue;
        default:
            TEST_FAIL_MESSAGE("freeKwtShells: a layer type TK does not build");
        }
        freeReservedMemory(layer->config);
        freeReservedMemory(layer);
    }
}

static void freeParam(const paramRef_t *ref, void *ctx) {
    (void)ctx;
    freeParameter(ref->parameter);
}

/* An evaluation tail through every KWT layer: an ARENA and a HEAP scheduler keyed to the
 * [KWT_MICRO, ...] chunk evaluate a 1-row chunk bit for bit as the NULL path does. */
void testTinyKwtEvaluatesATailChunkOnTheSchedulerAsWithoutIt(void) {
    quantization_t *q = quantizationInitFloat();
    kwt_t f;
    buildKwt(&f, q);
    const lossConfig_t ce = defaultLossConfig(CROSS_ENTROPY);
    tensor_t *chunkLike = buildFloatTensor((size_t[]){KWT_MICRO, KWT_CIN, KWT_FRAMES}, 3, NULL);
    tensor_t *x = buildFloatTensor((size_t[]){1, KWT_CIN, KWT_FRAMES}, 3, kwtX);
    tensor_t *y = buildFloatTensor((size_t[]){1, KWT_CLASSES}, 2, kwtY);
    inferenceStats_t *ref = inferenceWithLoss(&f.m, x, y, CROSS_ENTROPY, REDUCTION_MEAN, NULL);
    for (size_t arena = 0; arena < 2; arena++) {
        rematScheduler_t s;
        if (arena) {
            rematArenaInit(&s, &f.m, ce, chunkLike, NULL);
        } else {
            rematHeapInit(&s, &f.m, ce, chunkLike, NULL);
        }
        inferenceStats_t *got = inferenceWithLoss(&f.m, x, y, CROSS_ENTROPY, REDUCTION_MEAN,
                                                  &(trainingCall_t){.remat = &s});
        const char *row = arena ? "ARENA" : "HEAP";
        TEST_ASSERT_EQUAL_MEMORY_MESSAGE(&ref->loss, &got->loss, sizeof(float), row);
        TEST_ASSERT_EQUAL_size_t_MESSAGE(KWT_CLASSES, calcNumberOfElementsByTensor(got->output),
                                         row);
        TEST_ASSERT_EQUAL_MEMORY_MESSAGE(ref->output->data, got->output->data,
                                         KWT_CLASSES * sizeof(float), row);
        freeInferenceStats(got);
        rematSchedulerDeinit(&s);
    }
    freeInferenceStats(ref);
    freeTensor(y);
    freeTensor(x);
    freeTensor(chunkLike);
    forEachTrainableParameter(&f.m, freeParam, NULL);
    freeKwtShells(&f);
    freeQuantization(q);
}

/* ---- training through trainingRun ---------------------------------------------------------- */

/* File-scope because the loader and epoch callbacks take no context. */
static tensor_t *g_items[KWT_SAMPLES];
static tensor_t *g_labels[KWT_SAMPLES];
static float g_trainLoss[KWT_STEPS];
static float g_lr[KWT_STEPS];
static size_t g_epochs;
static size_t g_gradCalls;
static const model_t *g_model;
static float g_step1Grads[KWT_NUM_SCALARS];

static sample_t *getSample(size_t id) {
    sample_t *s = reserveMemory(sizeof(sample_t));
    s->item = g_items[id];
    s->label = g_labels[id];
    return s;
}

static size_t getDatasetSize(void) {
    return KWT_SAMPLES;
}

/* One macro batch per epoch: the epoch's train loss and LR are those of its one update. */
static void recordEpoch(epochInfo_t info, epochStats_t evalStats) {
    (void)evalStats;
    TEST_ASSERT_TRUE(g_epochs < KWT_STEPS);
    TEST_ASSERT_EQUAL_size_t(1, info.parameterUpdates);
    g_trainLoss[g_epochs] = info.trainLoss;
    g_lr[g_epochs] = info.learningRate;
    g_epochs++;
}

/* After the first step's two chunks the grads hold the raw sums of all 4 samples; times the
 * CE mean scale 1/4 they are torch's mean-loss grads. */
static trainingStats_t *capturingGrads(const model_t *model, lossConfig_t lossConfig,
                                       reduction_t forwardReduction, tensor_t *input,
                                       tensor_t *label, const trainingCall_t *call) {
    trainingStats_t *st =
        calculateGradsSequential(model, lossConfig, forwardReduction, input, label, call);
    if (++g_gradCalls == KWT_SAMPLES / KWT_MICRO) {
        walkParams(g_model, (paramCursor_t){
                                .dst = g_step1Grads, .grads = true, .scale = 1.0f / KWT_SAMPLES});
    }
    return st;
}

/* allclose: |ref - got| <= atol + rtol * |ref|. Returns the first failing index, or SIZE_MAX. */
static size_t firstMismatch(const float *ref, const float *got, size_t n, float atol, float rtol) {
    for (size_t i = 0; i < n; i++) {
        if (!(fabsf(ref[i] - got[i]) <= atol + rtol * fabsf(ref[i]))) {
            return i;
        }
    }
    return SIZE_MAX;
}
/* What one training run leaves behind, copied out before the teardown. moments holds each
 * parameter's AdamW m, then v, in the optimizer's parameter order. */
typedef struct kwtRun {
    trainingRunResult_t res;
    float loss[KWT_STEPS];
    float lr[KWT_STEPS];
    float params[KWT_NUM_SCALARS];
    float moments[2 * KWT_NUM_SCALARS];
    rematReport_t report;
} kwtRun_t;

static void copyMoments(const optimizer_t *o, float *dst) {
    size_t at = 0;
    for (size_t p = 0; p < o->sizeStates; p++) {
        TEST_ASSERT_EQUAL_size_t(2, o->states[p]->statesPerParameter);
        for (size_t s = 0; s < 2; s++) {
            tensor_t *t = o->states[p]->stateBuffers[s];
            size_t n = calcNumberOfElementsByTensor(t);
            TEST_ASSERT_TRUE_MESSAGE(at + n <= 2 * KWT_NUM_SCALARS, "more moments than params");
            memcpy(dst + at, t->data, n * sizeof(float));
            at += n;
        }
    }
    TEST_ASSERT_EQUAL_size_t(2 * KWT_NUM_SCALARS, at);
}

/* The KWT fixture trained for KWT_STEPS updates from kwtInit on kwtX / kwtY: CE on smoothed
 * (soft) labels, AdamW with the transformer no-decay group and the per-step warm-up x cosine
 * LR, batch 4 in micro-batches of 2, on a `type` scheduler under `spec`. */
static void runKwt(rematSchedulerType_t type, const rematPlanSpec_t *spec, calculateGradsFn_t grads,
                   kwtRun_t *out) {
    for (size_t i = 0; i < KWT_SAMPLES; i++) {
        g_items[i] =
            buildFloatTensor((size_t[]){KWT_CIN, KWT_FRAMES}, 2, kwtX + KWT_CIN * KWT_FRAMES * i);
        g_labels[i] = buildFloatTensor((size_t[]){KWT_CLASSES}, 1, kwtY + KWT_CLASSES * i);
    }
    quantization_t *q = quantizationInitFloat();
    kwt_t f;
    buildKwt(&f, q);
    const lossConfig_t ce = defaultLossConfig(CROSS_ENTROPY);

    tensor_t *chunkLike = buildFloatTensor((size_t[]){KWT_MICRO, KWT_CIN, KWT_FRAMES}, 3, NULL);
    rematScheduler_t s;
    if (type == REMAT_ARENA) {
        rematArenaInit(&s, &f.m, ce, chunkLike, spec);
    } else {
        rematHeapInit(&s, &f.m, ce, chunkLike, spec);
    }

    dataLoader_t *trainDl =
        dataLoaderInit(getSample, getDatasetSize, KWT_SAMPLES, NULL, NULL, false, true);
    dataLoader_t *evalDl = dataLoaderInit(getSample, getDatasetSize, 1, NULL, NULL, false, true);
    quantization_t *momentQ = quantizationInitFloat();
    optimizer_t *adamW =
        adamWCreateOptim(1e-2f, 0.9, 0.999, 1e-7, 0.5, &f.m, momentQ,
                         (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});
    (void)adamWAddGroup(adamW, &f.m, paramSelectNoDecay, NULL, 1.0f, 0.0);
    lrScheduler_t sched;
    warmupCosineLrInit(&sched, adamW, 2, KWT_STEPS);

    g_epochs = 0;
    g_gradCalls = 0;
    g_model = &f.m;
    const trainingRunOptions_t opt = {.lrScheduler = &sched,
                                      .lrStepPerOptimizerStep = true,
                                      .microBatchSize = KWT_MICRO,
                                      .remat = &s,
                                      .callback = recordEpoch};
    out->res =
        trainingRun(&f.m, ce, trainDl, evalDl, adamW, KWT_STEPS, grads, inferenceWithLoss, &opt);
    TEST_ASSERT_EQUAL_size_t(KWT_STEPS, g_epochs);
    memcpy(out->loss, g_trainLoss, sizeof out->loss);
    memcpy(out->lr, g_lr, sizeof out->lr);
    walkParams(&f.m, (paramCursor_t){.dst = out->params, .scale = 1.0f});
    copyMoments(adamW, out->moments);
    rematSchedulerReport(&s, &out->report);

    rematSchedulerDeinit(&s);
    freeTensor(chunkLike);
    freeOptim(adamW);
    freeQuantization(momentQ);
    freeDataLoader(evalDl);
    freeDataLoader(trainDl);
    freeKwtShells(&f);
    freeQuantization(q);
    for (size_t i = 0; i < KWT_SAMPLES; i++) {
        freeTensor(g_labels[i]);
        freeTensor(g_items[i]);
    }
}

/* The first end-to-end run of every KWT layer together: Conv1d k1 -> CLS_POS_EMBED -> 2 post-norm
 * blocks over the DAG's residual ADDs -> SELECT_TOKEN -> Linear -> Softmax, on a STORE_ALL heap
 * plan, against PyTorch. */
void testTinyKwtFloat32TrainingMatchesPyTorch(void) {
    static kwtRun_t run;
    runKwt(REMAT_HEAP, &(rematPlanSpec_t){.policy = REMAT_PLAN_STORE_ALL}, capturingGrads, &run);

    TEST_ASSERT_EQUAL_size_t(KWT_STEPS, run.res.epochsCompleted);
    for (size_t j = 0; j < KWT_STEPS; j++) {
        TEST_ASSERT_EQUAL_FLOAT_MESSAGE(kwtLr[j], run.lr[j], "LR of an update vs torch");
        TEST_ASSERT_FLOAT_WITHIN_MESSAGE(1e-5f, kwtLoss[j], run.loss[j], "loss of a step");
    }
    TEST_ASSERT_EQUAL_size_t_MESSAGE(
        SIZE_MAX, firstMismatch(kwtStep1Grads, g_step1Grads, KWT_NUM_SCALARS, 1e-6f, 1e-4f),
        "step-1 grads diverge from PyTorch");
    TEST_ASSERT_EQUAL_size_t_MESSAGE(
        SIZE_MAX, firstMismatch(kwtFinal, run.params, KWT_NUM_SCALARS, 1e-6f, 1e-4f),
        "trained params diverge from PyTorch");
}

/* LIVENESS, the training call's default plan, frees each wire after its last reader; the
 * attention layer's saved state stays in its own buffers and its backward reads only its input
 * wire, which the op table declares. So the run must be STORE_ALL's to the bit, on an arena whose
 * freed bytes later wires reuse, at a peak no higher. */
void testTinyKwtTrainsBitEqualUnderLivenessAndStoreAll(void) {
    static kwtRun_t storeAll, liveness;
    runKwt(REMAT_HEAP, &(rematPlanSpec_t){.policy = REMAT_PLAN_STORE_ALL}, calculateGradsSequential,
           &storeAll);
    runKwt(REMAT_ARENA, &(rematPlanSpec_t){.policy = REMAT_PLAN_LIVENESS}, calculateGradsSequential,
           &liveness);

    TEST_ASSERT_EQUAL_size_t(KWT_STEPS, liveness.res.epochsCompleted);
    TEST_ASSERT_EQUAL_MEMORY_MESSAGE(storeAll.loss, liveness.loss, sizeof storeAll.loss,
                                     "train loss per step");
    TEST_ASSERT_EQUAL_MEMORY_MESSAGE(storeAll.params, liveness.params, sizeof storeAll.params,
                                     "trained params");
    TEST_ASSERT_EQUAL_MEMORY_MESSAGE(storeAll.moments, liveness.moments, sizeof storeAll.moments,
                                     "AdamW m and v");
    TEST_ASSERT_EQUAL_INT(REMAT_PLAN_LIVENESS, liveness.report.policy);
    TEST_ASSERT_LESS_OR_EQUAL_size_t(storeAll.report.peakLiveBytes, liveness.report.peakLiveBytes);
    TEST_ASSERT_LESS_OR_EQUAL_size_t(storeAll.report.activationsPeakBytes,
                                     liveness.report.activationsPeakBytes);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(testTinyKwtFloat32TrainingMatchesPyTorch);
    RUN_TEST(testTinyKwtTrainsBitEqualUnderLivenessAndStoreAll);
    RUN_TEST(testTinyKwtEvaluatesATailChunkOnTheSchedulerAsWithoutIt);
    return UNITY_END();
}
