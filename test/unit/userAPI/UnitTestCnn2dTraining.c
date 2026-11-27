#define SOURCE_FILE "UNIT_TEST_CNN2D_TRAINING"

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "AddApi.h"
#include "BatchView.h"
#include "BorrowedLayer.h"
#include "CalculateGradsSequential.h"
#include "Conv2dApi.h"
#include "DataLoaderApi.h"
#include "DeathTest.h"
#include "FlattenApi.h"
#include "GlobalPool2dApi.h"
#include "InferenceApi.h"
#include "Layer.h"
#include "LayerQuant.h"
#include "LayerWeightsApi.h"
#include "LinearApi.h"
#include "LossFunction.h"
#include "MemProfile.h"
#include "Model.h"
#include "ModelGraphApi.h"
#include "OptimizerApi.h"
#include "QuantizationApi.h"
#include "RNG.h"
#include "ReluApi.h"
#include "RematPlan.h"
#include "RematScheduler.h"
#include "SgdApi.h"
#include "SoftmaxApi.h"
#include "StorageApi.h"
#include "Tensor.h"
#include "TensorApi.h"
#include "TrainingLoopApi.h"
#include "expected_cnn2d.h"
#include "unity.h"

void setUp(void) {}
void tearDown(void) {}

/* Model T2D, x [3, 8, 8] per sample, 3 classes under cross-entropy:
 *
 *   n0 Conv2d 3->8 k3 s2 p1 -> [8, 4, 4]   n1 ReLU6
 *   n2 depthwise Conv2d 8 k3 s1 p1 g8      n3 ReLU6
 *   n4 pointwise Conv2d 8->8 k1            n5 ADD(out n1, out n4)
 *   n6 GlobalAvgPool2d -> [8, 1, 1]        n7 Flatten -> [8]
 *   n8 Linear 8->3 (FLOAT32 in every arm)  n9 Softmax (FLOAT32)
 *
 * Parameters in model order: W0 216, b0 8, W2 72, b2 8, W4 64, b4 8, W8 24, b8 3. */
#define T2D_NODES 10
#define T2D_EDGES 11
#define T2D_PARAMS 403
#define T2D_SAMPLES 4
#define T2D_MAX_EPOCHS 20
#define T2D_FLOAT_EPOCHS 3

static const size_t kConvWeightOffset[3] = {0, 224, 304};
static const size_t kConvWeightCount[3] = {216, 72, 64};

/* Build in place and never copy: the model points into the struct's arrays. */
typedef struct t2d {
    layer_t *layers[T2D_NODES];
    uint16_t inputStart[T2D_NODES + 1];
    uint16_t inputIds[T2D_EDGES];
    graphBuilder_t g;
    model_t m;
} t2d_t;

/* One arithmetic arm: the wire configs, the compute and the parameter storage of every layer
 * below the FLOAT32 head. `actSmall` and `dxSmall` serve the 8-element wires (the pool output and
 * the head's dx), where a BFP group of 16 does not fit; every other arm passes act / dx. */
typedef struct arm {
    quantization_t *act;
    quantization_t *actSmall;
    quantization_t *dx;
    quantization_t *dxSmall;
    arithmetic_t math;
    quantization_t *wq[3]; /* weight storage of n0, n2, n4; NULL keeps the FLOAT32 init */
    quantization_t *bq;
    quantization_t *inputQ; /* the samples' grid; NULL keeps them FLOAT32 */
} arm_t;

static quantization_t *floatQ(void) {
    static quantization_t q = {.type = FLOAT32, .qConfig = NULL};
    return &q;
}

static layerQuant_t armWires(const arm_t *a, quantization_t *out, quantization_t *dx) {
    layerQuant_t lq;
    layerQuantInitUniform(&lq, out);
    lq.forwardMath = lq.weightGradMath = lq.biasGradMath = lq.propLossMath = a->math;
    lq.propLossQ = dx;
    return lq;
}

/* FLOAT32 init plus requantizeTensorInPlace, the documented path to quantized params; the init
 * key only has to be valid, the gold values overwrite the draw. */
static layer_t *t2dConv(const arm_t *a, size_t which, size_t in, size_t out, size_t k,
                        size_t stride, size_t groups, const float *w, const float *b) {
    layerQuant_t lq = armWires(a, a->act, a->dx);
    lq.weightStorage = lq.biasStorage = floatQ();
    lq.weightGradStorage = lq.biasGradStorage = floatQ();
    const rngKey_t key = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, (uint32_t)which);
    layer_t *layer = conv2dLayerInit(&(conv2dInit_t){.inChannels = in,
                                                     .outChannels = out,
                                                     .kernelSize = k,
                                                     .stride = stride,
                                                     .padding = k > 1 ? EXPLICIT : VALID,
                                                     .paddingAmount = k / 2,
                                                     .groups = groups,
                                                     .weightInit.key = &key},
                                     &lq);
    float wCopy[216];
    float bCopy[8];
    memcpy(wCopy, w, kConvWeightCount[which] * sizeof(float));
    memcpy(bCopy, b, sizeof bCopy);
    layerLoadWeights(layer, wCopy, bCopy);
    if (a->wq[which] != NULL) {
        requantizeTensorInPlace(layer->config->conv2d->weights->param, a->wq[which]);
        requantizeTensorInPlace(layer->config->conv2d->bias->param, a->bq);
    }
    return layer;
}

/* FLOAT32 math, params and output; only its dx is on the arm's wire, so the backward below the
 * head stays in the arm. */
static layer_t *t2dHead(const arm_t *a, const float *w, const float *b) {
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ());
    lq.propLossQ = a->dxSmall;
    const rngKey_t key = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 8u);
    layer_t *layer = linearLayerInit(
        &(linearInit_t){.inFeatures = 8, .outFeatures = 3, .weightInit.key = &key}, &lq);
    float wCopy[24];
    float bCopy[3];
    memcpy(wCopy, w, sizeof wCopy);
    memcpy(bCopy, b, sizeof bCopy);
    layerLoadWeights(layer, wCopy, bCopy);
    return layer;
}

static void buildT2d(t2d_t *f, const arm_t *a) {
    const float *p = cnnInit;
    layerQuant_t wires = armWires(a, a->act, a->dx);
    layerQuant_t pool = armWires(a, a->actSmall, a->dx);
    layerQuant_t head;
    layerQuantInitUniform(&head, floatQ());
    graphBegin(&f->g, f->layers, f->inputStart, f->inputIds, T2D_NODES, T2D_EDGES);
    uint16_t h1 = graphNode(&f->g, t2dConv(a, 0, 3, 8, 3, 2, 1, p, p + 216), GRAPH_INPUT);
    uint16_t h2 = graphNode(&f->g, relu6LayerInit(&wires), h1);
    uint16_t h3 = graphNode(&f->g, t2dConv(a, 1, 8, 8, 3, 1, 8, p + 224, p + 296), h2);
    uint16_t h4 = graphNode(&f->g, relu6LayerInit(&wires), h3);
    uint16_t h5 = graphNode(&f->g, t2dConv(a, 2, 8, 8, 1, 1, 1, p + 304, p + 368), h4);
    uint16_t h6 = graphMerge(&f->g, addLayerInit(&wires), h2, h5);
    uint16_t h7 = graphNode(&f->g, globalAvgPool2dLayerInit(&pool), h6);
    uint16_t h8 = graphNode(&f->g, flattenLayerInit(), h7);
    uint16_t h9 = graphNode(&f->g, t2dHead(a, p + 376, p + 400), h8);
    (void)graphNode(&f->g, softmaxLayerInit(&head), h9);
    f->m = graphFinish(&f->g);
}

/* After freeOptim has freed every trainable parameter, the conv and linear layers go as shells. */
static void freeT2d(t2d_t *f, bool paramsFreed) {
    for (size_t j = 0; j < f->m.numLayers; j++) {
        layer_t *layer = f->layers[j];
        switch (layer->type) {
        case CONV2D:
            if (paramsFreed) {
                freeReservedMemory(layer->config->conv2d->kernel);
                freeReservedMemory(layer->config->conv2d);
                freeReservedMemory(layer->config);
                freeReservedMemory(layer);
            } else {
                freeConv2dLayer(layer);
            }
            break;
        case LINEAR:
            if (paramsFreed) {
                freeLinearLayerShellOnly(layer);
            } else {
                freeLinearLayer(layer);
            }
            break;
        case RELU6:
            freeReluLayer(layer);
            break;
        case ADD:
            freeAddLayer(layer);
            break;
        case GLOBAL_AVGPOOL2D:
            freeGlobalAvgPool2dLayer(layer);
            break;
        case FLATTEN:
            freeFlattenLayer(layer);
            break;
        case SOFTMAX:
            freeSoftmaxLayer(layer);
            break;
        default:
            TEST_FAIL_MESSAGE("freeT2d: a layer type T2D does not build");
        }
    }
}

/* ---- training through trainingRun ---------------------------------------------------------- */

/* File-scope because the loader and epoch callbacks take no context. */
static tensor_t *g_items[T2D_SAMPLES];
static tensor_t *g_labels[T2D_SAMPLES];
static float g_trainLoss[T2D_MAX_EPOCHS];
static float g_evalLoss[T2D_MAX_EPOCHS];
static size_t g_epochs;
static size_t g_gradCalls;
static const model_t *g_model;
static float g_step1Grads[T2D_PARAMS];

static sample_t *getSample(size_t id) {
    sample_t *s = reserveMemory(sizeof(sample_t));
    s->item = g_items[id];
    s->label = g_labels[id];
    return s;
}

static size_t getDatasetSize(void) {
    return T2D_SAMPLES;
}

static void recordEpoch(epochInfo_t info, epochStats_t evalStats) {
    TEST_ASSERT_TRUE(g_epochs < T2D_MAX_EPOCHS);
    g_trainLoss[g_epochs] = info.trainLoss;
    g_evalLoss[g_epochs] = evalStats.loss;
    g_epochs++;
}

/* Every trainable grad times scale, in model order; every arm stores its grads in FLOAT32. */
static void snapshotGrads(const model_t *m, float scale, float *out) {
    parameter_t *slots[8];
    TEST_ASSERT_EQUAL_size_t(8, calcTotalNumberOfStates(m));
    collectTrainableParameters(m, slots);
    size_t k = 0;
    for (size_t p = 0; p < 8; p++) {
        TEST_ASSERT_EQUAL_INT(FLOAT32, slots[p]->grad->quantization->type);
        const float *g = (const float *)slots[p]->grad->data;
        size_t count = calcNumberOfElementsByTensor(slots[p]->grad);
        for (size_t i = 0; i < count; i++) {
            out[k++] = g[i] * scale;
        }
    }
    TEST_ASSERT_EQUAL_size_t(T2D_PARAMS, k);
}

/* The 4th call of the run is the last micro-batch of step 1: the grads then hold the step-1
 * batch sum, before the optimizer applies it. Times the CE mean scale 1/B, they are PyTorch's
 * mean-loss grads. */
static trainingStats_t *capturingGrads(const model_t *model, lossConfig_t lossConfig,
                                       reduction_t forwardReduction, tensor_t *input,
                                       tensor_t *label, const trainingCall_t *call) {
    trainingStats_t *st =
        calculateGradsSequential(model, lossConfig, forwardReduction, input, label, call);
    if (++g_gradCalls == T2D_SAMPLES) {
        snapshotGrads(g_model, 1.0f / T2D_SAMPLES, g_step1Grads);
    }
    return st;
}

/* The remat plans a DAG admits. */
typedef struct cell {
    bool arena;
    rematPlanPolicy_t policy;
    const char *name;
} cell_t;

static const cell_t kCells[4] = {
    {false, REMAT_PLAN_STORE_ALL, "HEAP/STORE_ALL"},
    {false, REMAT_PLAN_LIVENESS, "HEAP/LIVENESS"},
    {true, REMAT_PLAN_STORE_ALL, "ARENA/STORE_ALL"},
    {true, REMAT_PLAN_LIVENESS, "ARENA/LIVENESS"},
};

typedef struct armRun {
    size_t epochs;
    float trainLoss[T2D_MAX_EPOCHS];
    float evalLoss[T2D_MAX_EPOCHS];
    float step1Grads[T2D_PARAMS];
    float params[T2D_PARAMS]; /* FLOAT32 arm only */
    rematReport_t rep;        /* when run on a cell */
    size_t peakStackBytes;    /* one training call on the cell, measured after the run */
} armRun_t;

static tensor_t *buildFloatTensor(const size_t *dims, size_t rank, const float *src) {
    size_t *ownedDims = reserveMemory(rank * sizeof(size_t));
    memcpy(ownedDims, dims, rank * sizeof(size_t));
    size_t *order = reserveMemory(rank * sizeof(size_t));
    setOrderOfDimsForNewTensor(rank, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, ownedDims, rank, order);
    tensor_t *t = initTensor(shape, quantizationInitFloat(), NULL);
    tensorFillFromFloatBuffer(t, src, calcNumberOfElementsByTensor(t));
    return t;
}

typedef struct stackCall {
    const model_t *m;
    tensor_t *x;
    tensor_t *y;
    rematScheduler_t *s;
} stackCall_t;

/* Runs on measurePeakStackBytes's thread: no Unity assert may fire here. */
static void oneTrainingCall(void *arg) {
    stackCall_t *c = arg;
    freeTrainingStats(calculateGradsSequential(c->m, defaultLossConfig(CROSS_ENTROPY),
                                               REDUCTION_MEAN, c->x, c->y,
                                               &(trainingCall_t){.remat = c->s}));
}

#define T2D_STACK_REGION (1u << 20)

/* The run's key root. Every wire rounds HALF_AWAY; only the optimizer's write-back onto 8-bit
 * params draws (its SR_HALF_AWAY default lets sub-step updates land in expectation). */
#define T2D_RNG_SEED 330u

/* SGD lr 0.05, no momentum, batch 4 at micro-batch 1, `epochs` epochs through trainingRun, on
 * cell c (NULL: no scheduler). With a cell, its report and the peak stack of one more training
 * call on it land in r. */
static void runArm(const arm_t *a, const cell_t *c, size_t epochs, armRun_t *r) {
    for (size_t i = 0; i < T2D_SAMPLES; i++) {
        g_items[i] = buildFloatTensor((size_t[]){3, 8, 8}, 3, cnnX + 192 * i);
        g_labels[i] = buildFloatTensor((size_t[]){3}, 1, cnnY + 3 * i);
        if (a->inputQ != NULL) {
            requantizeTensorInPlace(g_items[i], a->inputQ);
        }
    }
    t2d_t f;
    buildT2d(&f, a);
    const lossConfig_t ce = defaultLossConfig(CROSS_ENTROPY);
    rematScheduler_t s;
    batchView_t xv;
    batchView_t yv;
    tensor_t *x0 = batchViewOf(&xv, g_items[0]);
    if (c != NULL) {
        const rematPlanSpec_t spec = {.policy = c->policy};
        if (c->arena) {
            rematArenaInit(&s, &f.m, ce, x0, &spec);
        } else {
            rematHeapInit(&s, &f.m, ce, x0, &spec);
        }
    }

    dataLoader_t *trainDl =
        dataLoaderInit(getSample, getDatasetSize, T2D_SAMPLES, NULL, NULL, false, true);
    dataLoader_t *evalDl = dataLoaderInit(getSample, getDatasetSize, 1, NULL, NULL, false, true);
    quantization_t *momentumQ = quantizationInitFloat();
    optimizer_t *sgd =
        sgdMCreateOptim(0.05f, 0.f, 0.f, &f.m, momentumQ,
                        (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});
    trainingRng_t rng;
    trainingRngInit(&rng, T2D_RNG_SEED);
    const trainingRunOptions_t opt = {
        .remat = c != NULL ? &s : NULL, .microBatchSize = 1, .callback = recordEpoch, .rng = &rng};
    g_epochs = 0;
    g_gradCalls = 0;
    g_model = &f.m;
    trainingRunResult_t res = trainingRun(&f.m, ce, trainDl, evalDl, sgd, epochs, capturingGrads,
                                          inferenceWithLoss, &opt);
    r->epochs = res.epochsCompleted;
    memcpy(r->trainLoss, g_trainLoss, sizeof r->trainLoss);
    memcpy(r->evalLoss, g_evalLoss, sizeof r->evalLoss);
    memcpy(r->step1Grads, g_step1Grads, sizeof r->step1Grads);

    parameter_t *slots[8];
    collectTrainableParameters(&f.m, slots);
    size_t k = 0;
    for (size_t p = 0; p < 8; p++) {
        size_t count = calcNumberOfElementsByTensor(slots[p]->param);
        /* The conv weights trained in the arm's storage, not on a FLOAT32 fallback. */
        if (p < 6 && p % 2 == 0 && a->wq[p / 2] != NULL) {
            TEST_ASSERT_EQUAL_INT(a->wq[p / 2]->type, slots[p]->param->quantization->type);
        }
        if (slots[p]->param->quantization->type == FLOAT32) {
            memcpy(r->params + k, slots[p]->param->data, count * sizeof(float));
        }
        k += count;
    }

    if (c != NULL) {
        rematSchedulerReport(&s, &r->rep);
        stackCall_t call = {.m = &f.m, .x = x0, .y = batchViewOf(&yv, g_labels[0]), .s = &s};
        r->peakStackBytes = measurePeakStackBytes(oneTrainingCall, &call, T2D_STACK_REGION);
        rematSchedulerDeinit(&s);
    }
    freeOptim(sgd);
    freeQuantization(momentumQ);
    freeDataLoader(evalDl);
    freeDataLoader(trainDl);
    freeT2d(&f, true);
    for (size_t i = 0; i < T2D_SAMPLES; i++) {
        freeTensor(g_labels[i]);
        freeTensor(g_items[i]);
    }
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

static double cosine(const float *a, const float *b, size_t n) {
    double ab = 0.0;
    double aa = 0.0;
    double bb = 0.0;
    for (size_t i = 0; i < n; i++) {
        ab += (double)a[i] * b[i];
        aa += (double)a[i] * a[i];
        bb += (double)b[i] * b[i];
    }
    return ab / sqrt(aa * bb);
}

/* ---- FLOAT32 against PyTorch --------------------------------------------------------------- */

static const arm_t *float32Arm(void) {
    static arm_t a;
    a = (arm_t){.act = floatQ(),
                .actSmall = floatQ(),
                .dx = floatQ(),
                .dxSmall = floatQ(),
                .math = {ARITH_FLOAT32, HALF_AWAY}};
    return &a;
}

/* Three steps compound every gradient path into the parameters: the fan-out of n1 (the ADD
 * runs backward first and writes its gradient; the depthwise branch's dx arrives as a PART and
 * is summed in), both ReLU6 edges (the generator asserts some n0 output above 6) and the pool's
 * spread. The scheduler-free run is the reference; each cell reproduces it bit for bit. */
void testCnn2dFloat32TrainingMatchesPyTorchOnEveryAdmittedPlan(void) {
    static armRun_t ref;
    static armRun_t cellRun[4];
    runArm(float32Arm(), NULL, T2D_FLOAT_EPOCHS, &ref);
    for (size_t c = 0; c < 4; c++) {
        runArm(float32Arm(), &kCells[c], T2D_FLOAT_EPOCHS, &cellRun[c]);
    }

    TEST_ASSERT_EQUAL_size_t(T2D_FLOAT_EPOCHS, ref.epochs);
    for (size_t e = 0; e < T2D_FLOAT_EPOCHS; e++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-5f, cnnTrainLoss[e], ref.trainLoss[e]);
        TEST_ASSERT_FLOAT_WITHIN(1e-5f, cnnEvalLoss[e], ref.evalLoss[e]);
    }
    TEST_ASSERT_EQUAL_size_t_MESSAGE(SIZE_MAX,
                                     firstMismatch(cnnFinal, ref.params, T2D_PARAMS, 1e-6f, 1e-4f),
                                     "trained params diverge from PyTorch");
    for (size_t c = 0; c < 4; c++) {
        TEST_ASSERT_EQUAL_MEMORY_MESSAGE(ref.params, cellRun[c].params, sizeof ref.params,
                                         kCells[c].name);
        TEST_ASSERT_EQUAL_MEMORY_MESSAGE(ref.trainLoss, cellRun[c].trainLoss,
                                         T2D_FLOAT_EPOCHS * sizeof(float), kCells[c].name);
        TEST_ASSERT_EQUAL_MEMORY_MESSAGE(ref.evalLoss, cellRun[c].evalLoss,
                                         T2D_FLOAT_EPOCHS * sizeof(float), kCells[c].name);
    }
    const armRun_t *live = &cellRun[3];
    printf("T2D FLOAT32: arena %zu B, plan peak %zu B, activations peak %zu B, peak stack %zu B\n",
           live->rep.arenaBytes, live->rep.peakLiveBytes, live->rep.activationsPeakBytes,
           live->peakStackBytes);
}

/* ---- quantized arms against PyTorch -------------------------------------------------------- */

/* The quantized arms run on ARENA/LIVENESS, the MCU configuration. Gates (a ballpark, see
 * docs/CONVENTIONS.md): the step-1 loss within 5 % of PyTorch's, the step-1 grads of every conv
 * weight at cosine >= 0.95 to PyTorch's, and the eval loss after 20 steps below 0.8 times the
 * arm's own step-1 loss (it trains) and below 1.15 times PyTorch's cnnEvalLossAfter20 (it trains
 * as far as float). 1.15: over key roots 1..10 the worst arm ends at 0.2943, +5.4 % on PyTorch's
 * 0.2792; a HALF_AWAY write-back, whose 8-bit dead zone stalls small updates, ends at +22..42 %
 * and passes only the first. Measured (gcc 15.2, key root
 * T2D_RNG_SEED; PyTorch: step-1 loss 1.420211, eval loss after 20 steps 0.279164):
 *   arm              step-1 loss   min cosine   eval after 20
 *   SYM_INT32 @8     +0.10 %       0.9970       0.2767
 *   packed SYM 8     = SYM_INT32 @8, bit for bit
 *   BFP              -0.42 %       0.9942       0.2839
 *   SYM8w + ASYM8a   +0.15 %       0.9988       0.2779 */
static void assertArmTracksPyTorch(const char *name, const armRun_t *r) {
    TEST_ASSERT_EQUAL_size_t(T2D_MAX_EPOCHS, r->epochs);
    TEST_ASSERT_FLOAT_WITHIN_MESSAGE(0.05f * cnnTrainLoss[0], cnnTrainLoss[0], r->trainLoss[0],
                                     name);
    double cosMin = 1.0;
    for (size_t w = 0; w < 3; w++) {
        double cs = cosine(cnnStep1Grads + kConvWeightOffset[w],
                           r->step1Grads + kConvWeightOffset[w], kConvWeightCount[w]);
        cosMin = fmin(cosMin, cs);
        char msg[64];
        snprintf(msg, sizeof msg, "%s: conv weight %zu step-1 grad cosine %.4f", name, w, cs);
        TEST_ASSERT_TRUE_MESSAGE(cs >= 0.95, msg);
    }
    float after = r->evalLoss[T2D_MAX_EPOCHS - 1];
    TEST_ASSERT_TRUE_MESSAGE(after < 0.8f * r->trainLoss[0], name);
    TEST_ASSERT_TRUE_MESSAGE(after < 1.15f * cnnEvalLossAfter20, name);
    printf("T2D %s: step-1 loss %.6f (torch %.6f), min conv cosine %.4f, eval loss after 20 %.6f "
           "(torch %.6f); arena %zu B, plan peak %zu B, activations peak %zu B, peak stack %zu B\n",
           name, (double)r->trainLoss[0], (double)cnnTrainLoss[0], cosMin, (double)after,
           (double)cnnEvalLossAfter20, r->rep.arenaBytes, r->rep.peakLiveBytes,
           r->rep.activationsPeakBytes, r->peakStackBytes);
}

/* Per output channel: Cin/g * kH * kW weights per group. */
static void perChannelSym(quantization_t **wq) {
    wq[0] = quantizationInitSymGrouped(8, HALF_AWAY, 8, 27);
    wq[1] = quantizationInitSymGrouped(8, HALF_AWAY, 8, 9);
    wq[2] = quantizationInitSymGrouped(8, HALF_AWAY, 8, 8);
}

static void freeArmParams(arm_t *a) {
    for (size_t w = 0; w < 3; w++) {
        freeQuantization(a->wq[w]);
    }
    freeQuantization(a->bq);
}

/* SYM_INT32 @8 wires, HALF_AWAY; weights 8-bit SYM with one scale per output channel (SYM_INT32
 * holds one scale per tensor), biases SYM_INT32 @16 as in examples/mixed_width_mlp. */
static void symInt32Arm(arm_t *a, quantization_t *wire) {
    *a = (arm_t){.act = wire,
                 .actSmall = wire,
                 .dx = wire,
                 .dxSmall = wire,
                 .math = {ARITH_SYM_INT32, HALF_AWAY},
                 .bq = quantizationInitSymInt32WithBits(HALF_AWAY, 16)};
    perChannelSym(a->wq);
}

void testCnn2dSymInt32TrainsAndTracksPyTorch(void) {
    quantization_t *wire = quantizationInitSymInt32WithBits(HALF_AWAY, 8);
    arm_t a;
    symInt32Arm(&a, wire);
    static armRun_t r;
    runArm(&a, &kCells[3], T2D_MAX_EPOCHS, &r);
    freeArmParams(&a);
    freeQuantization(wire);
    assertArmTracksPyTorch("SYM_INT32", &r);
}

/* BFP mantissa 8, exponent 8: the wires in groups of 16 (every [8, 4, 4] wire and the input),
 * the 8-element pool output and head dx per tensor, the weights one group per output channel
 * (216 and 72 weights split into no groups of 16), the biases per tensor at mantissa 16. With
 * bfpInput the samples are requantized onto the input grid first; otherwise they stay FLOAT32. */
static void runBfpArm(bool bfpInput, size_t epochs, armRun_t *r) {
    quantization_t *wire = quantizationInitBfpGrouped(8, 8, HALF_AWAY, 8, 16);
    quantization_t *small = quantizationInitBfp(8, 8, HALF_AWAY);
    quantization_t *input = quantizationInitBfpGrouped(8, 8, HALF_AWAY, 12, 16);
    arm_t a = {.act = wire,
               .actSmall = small,
               .dx = wire,
               .dxSmall = small,
               .math = {ARITH_BFP, HALF_AWAY},
               .wq = {quantizationInitBfpGrouped(8, 8, HALF_AWAY, 8, 27),
                      quantizationInitBfpGrouped(8, 8, HALF_AWAY, 8, 9),
                      quantizationInitBfpGrouped(8, 8, HALF_AWAY, 8, 8)},
               .bq = quantizationInitBfp(16, 8, HALF_AWAY),
               .inputQ = bfpInput ? input : NULL};
    runArm(&a, &kCells[3], epochs, r);
    freeArmParams(&a);
    freeQuantization(input);
    freeQuantization(small);
    freeQuantization(wire);
}

void testCnn2dBfpTrainsAndTracksPyTorch(void) {
    static armRun_t r;
    runBfpArm(true, T2D_MAX_EPOCHS, &r);
    assertArmTracksPyTorch("BFP", &r);
}

static void trainBfpOnFloat32Samples(void) {
    static armRun_t r;
    runBfpArm(false, 1, &r);
}

/* A BFP first conv takes no FLOAT32 input: the model input must be on a BFP grid already
 * (requantized samples or a leading Quantization layer). */
void testCnn2dBfpFirstConvRefusesAFloat32Input(void) {
    ASSERT_EXITS_WITH_OUTPUT(1, "FLOAT32-stored operand 0 in an integer BFP forward",
                             trainBfpOnFloat32Samples());
}

/* SYM8w + ASYM8a: every activation wire ASYM 8 per tensor, every dx wire packed SYM 8, every op
 * on ARITH_SYM_INT32 (ReLU6 in the code domain), the head's dx packed SYM 8. */
void testCnn2dAsymActivationsTrainsAndTracksPyTorch(void) {
    quantization_t *asym8 = quantizationInitAsym(8, HALF_AWAY);
    quantization_t *sym8 = quantizationInitSym(8, HALF_AWAY);
    arm_t a = {.act = asym8,
               .actSmall = asym8,
               .dx = sym8,
               .dxSmall = sym8,
               .math = {ARITH_SYM_INT32, HALF_AWAY},
               .bq = quantizationInitSymInt32WithBits(HALF_AWAY, 16)};
    perChannelSym(a.wq);
    static armRun_t r;
    runArm(&a, &kCells[3], T2D_MAX_EPOCHS, &r);
    freeArmParams(&a);
    freeQuantization(sym8);
    freeQuantization(asym8);
    assertArmTracksPyTorch("SYM8w+ASYM8a", &r);
}

/* SYM_INT32 @8 requantizes per tensor onto the same 8-bit grid as packed SYM 8 (one scale per
 * tensor, the same rounding), so packing changes the bytes per element and nothing else. */
void testCnn2dPackedSym8WiresTrackTheSymInt32Arm(void) {
    quantization_t *int32Wire = quantizationInitSymInt32WithBits(HALF_AWAY, 8);
    quantization_t *packedWire = quantizationInitSym(8, HALF_AWAY);
    arm_t a;
    static armRun_t r[2];
    symInt32Arm(&a, int32Wire);
    runArm(&a, &kCells[3], T2D_MAX_EPOCHS, &r[0]);
    freeArmParams(&a);
    symInt32Arm(&a, packedWire);
    runArm(&a, &kCells[3], T2D_MAX_EPOCHS, &r[1]);
    freeArmParams(&a);
    freeQuantization(packedWire);
    freeQuantization(int32Wire);

    TEST_ASSERT_EQUAL_MEMORY(r[0].trainLoss, r[1].trainLoss, sizeof r[0].trainLoss);
    TEST_ASSERT_EQUAL_MEMORY(r[0].evalLoss, r[1].evalLoss, sizeof r[0].evalLoss);
    TEST_ASSERT_EQUAL_MEMORY(r[0].step1Grads, r[1].step1Grads, sizeof r[0].step1Grads);
    assertArmTracksPyTorch("packed SYM 8", &r[1]);
}

/* ---- wire bytes ---------------------------------------------------------------------------- */

/* The bytes of every activation wire but the caller's input, from the remat table. */
static size_t activationWireBytes(const arm_t *a) {
    tensor_t *x = buildFloatTensor((size_t[]){3, 8, 8}, 3, cnnX);
    batchView_t xv;
    t2d_t f;
    buildT2d(&f, a);
    rematScheduler_t s;
    rematHeapInit(&s, &f.m, defaultLossConfig(CROSS_ENTROPY), batchViewOf(&xv, x),
                  &(rematPlanSpec_t){.policy = REMAT_PLAN_LIVENESS});
    size_t total = 0;
    for (size_t j = 1; j <= f.m.numLayers; j++) {
        TEST_ASSERT_EQUAL_UINT8(REMAT_WIRE_ACT, s.wires->wires[j].kind);
        total += s.wires->wires[j].bytes;
    }
    rematSchedulerDeinit(&s);
    freeT2d(&f, false);
    freeTensor(x);
    return total;
}

/* T2D's activation wires: n0..n5 write [1, 8, 4, 4] (128 elements each), the pool and the
 * Flatten [1, 8, 1, 1] and [1, 8] on the arm's wire, the head and the Softmax [1, 3] FLOAT32.
 *   SYM_INT32 @8: 6 * 128 * 4 + 2 * 8 * 4 + 2 * 3 * 4 = 3072 + 64 + 24 = 3160 B
 *   packed SYM 8: 6 * 128 * 1 + 2 * 8 * 1 + 2 * 3 * 4 =  768 + 16 + 24 =  808 B
 * The 24 FLOAT32 head bytes are common; the arm's own wires shrink 3136 -> 784, a quarter. */
void testCnn2dPackedSym8TotalIsAQuarterOfTheSymInt32Total(void) {
    quantization_t *int32Wire = quantizationInitSymInt32WithBits(HALF_AWAY, 8);
    quantization_t *packedWire = quantizationInitSym(8, HALF_AWAY);
    arm_t a;
    symInt32Arm(&a, int32Wire);
    size_t int32Bytes = activationWireBytes(&a);
    freeArmParams(&a);
    symInt32Arm(&a, packedWire);
    size_t packedBytes = activationWireBytes(&a);
    freeArmParams(&a);
    freeQuantization(packedWire);
    freeQuantization(int32Wire);

    TEST_ASSERT_EQUAL_size_t(3160, int32Bytes);
    TEST_ASSERT_EQUAL_size_t(808, packedBytes);
    TEST_ASSERT_EQUAL_size_t(4 * (packedBytes - 24), int32Bytes - 24);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(testCnn2dFloat32TrainingMatchesPyTorchOnEveryAdmittedPlan);
    RUN_TEST(testCnn2dSymInt32TrainsAndTracksPyTorch);
    RUN_TEST(testCnn2dBfpTrainsAndTracksPyTorch);
    RUN_TEST(testCnn2dBfpFirstConvRefusesAFloat32Input);
    RUN_TEST(testCnn2dAsymActivationsTrainsAndTracksPyTorch);
    RUN_TEST(testCnn2dPackedSym8WiresTrackTheSymInt32Arm);
    RUN_TEST(testCnn2dPackedSym8TotalIsAQuarterOfTheSymInt32Total);
    return UNITY_END();
}
