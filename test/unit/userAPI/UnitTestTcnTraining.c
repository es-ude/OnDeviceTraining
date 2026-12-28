#define SOURCE_FILE "UNIT_TEST_TCN_TRAINING"

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "AdamWApi.h"
#include "AddApi.h"
#include "BorrowedLayer.h"
#include "CalculateGradsSequential.h"
#include "Conv1dApi.h"
#include "DataLoaderApi.h"
#include "GroupNormApi.h"
#include "InferenceApi.h"
#include "LastStepApi.h"
#include "Layer.h"
#include "LayerQuant.h"
#include "LinearApi.h"
#include "LossFunction.h"
#include "Model.h"
#include "ModelGraphApi.h"
#include "OptimizerApi.h"
#include "ParameterWalk.h"
#include "QuantLayerApi.h"
#include "QuantizationApi.h"
#include "ReluApi.h"
#include "RematPlan.h"
#include "RematScheduler.h"
#include "SoftmaxApi.h"
#include "StorageApi.h"
#include "Tensor.h"
#include "TensorApi.h"
#include "TrainingLoopApi.h"
#include "expected_tcn.h"
#include "unity.h"

void setUp(void) {}
void tearDown(void) {}

/* The tiny TCN: input [2, 8]; 2 levels (dilation 1, 2) of two causal k3 convs to 4 channels
 * (weight-normed in the wn arm), each [-> GroupNorm(1, 4)] -> ReLU, a k1 shortcut 2 -> 4 at
 * level 0, ADD, ReLU; then LastStep -> Linear(4 -> 3) -> Softmax. No Dropout. */
#define TINY_SAMPLES 4
#define TINY_CIN 2
#define TINY_LEN 8
#define TINY_C 4
#define TINY_K 3
#define TINY_CLASSES 3
#define TINY_LEVELS 2
/* the bfp8 input layer, per level conv1, gn1, relu1, conv2, gn2, relu2, add, relu, level 0's
 * shortcut, then laststep, head, softmax */
#define TINY_MAX_NODES (1 + 8 * TINY_LEVELS + 1 + 3)
#define TINY_MAX_EDGES (TINY_MAX_NODES + TINY_LEVELS)
#define TINY_MAX_PARAMS 32
#define TINY_MAX_WIRE_TEMPLATES 8
#define TINY_BFP_BLOCK 16

typedef enum tinyNorm { TINY_NORM_NONE, TINY_NORM_GLN, TINY_NORM_WN } tinyNorm_t;
/* The trainer's arms: FLOAT32; packed SYM8 per-tensor wires, weights and grads on SYM_INT32
 * compute; BFP m8 blocked by 16 where 16 divides (else per tensor) on native BFP compute with a
 * FLOAT32 head and an input Quantization layer. */
typedef enum tinyRecipe { TINY_FP32, TINY_SYM8, TINY_BFP8 } tinyRecipe_t;

typedef struct bfpWire {
    size_t elems;
    roundingMode_t mode;
    quantization_t *q;
} bfpWire_t;

typedef struct tinyTcn {
    layer_t *layers[TINY_MAX_NODES];
    uint16_t inputStart[TINY_MAX_NODES + 1];
    uint16_t inputIds[TINY_MAX_EDGES];
    graphBuilder_t g;
    model_t m;
    trainingRng_t rng;
    tinyRecipe_t recipe;
    size_t body; /* the next node's index without the bfp8 input layer: its init key */
    /* The recipe's templates, borrowed by every layer; NULL where the recipe has none. */
    quantization_t *floatQ;
    quantization_t *symWireQ;   /* sym8: every wire but the head's */
    quantization_t *symHeadQ;   /* sym8: the Softmax's two wires */
    quantization_t *gradQ;      /* sym8, bfp8: every parameter's grad */
    quantization_t *normParamQ; /* sym8, bfp8: GroupNorm's gamma and beta */
    bfpWire_t wires[TINY_MAX_WIRE_TEMPLATES];
    size_t numWires;
} tinyTcn_t;

/* One BFP m8 template per (wire size, rounding): blocks of 16 where 16 divides the per-sample
 * element count into more than one block, else per tensor. */
static quantization_t *bfpWire(tinyTcn_t *t, size_t elems, roundingMode_t mode) {
    for (size_t i = 0; i < t->numWires; i++) {
        if (t->wires[i].elems == elems && t->wires[i].mode == mode) {
            return t->wires[i].q;
        }
    }
    TEST_ASSERT_TRUE_MESSAGE(t->numWires < TINY_MAX_WIRE_TEMPLATES, "bfpWire: too many sizes");
    quantization_t *q =
        (elems % TINY_BFP_BLOCK == 0 && elems / TINY_BFP_BLOCK > 1)
            ? quantizationInitBfpGrouped(8, 8, mode, elems / TINY_BFP_BLOCK, TINY_BFP_BLOCK)
            : quantizationInitBfp(8, 8, mode);
    t->wires[t->numWires++] = (bfpWire_t){.elems = elems, .mode = mode, .q = q};
    return q;
}

/* A layer without parameters that reads inElems and writes outElems per sample. */
static layerQuant_t tinyWireLq(tinyTcn_t *t, size_t inElems, size_t outElems) {
    layerQuant_t lq;
    switch (t->recipe) {
    case TINY_SYM8: {
        const arithmetic_t symMath = {ARITH_SYM_INT32, HALF_AWAY};
        layerQuantInitUniform(&lq, t->symWireQ);
        lq.forwardMath = lq.weightGradMath = lq.biasGradMath = lq.propLossMath = symMath;
        break;
    }
    case TINY_BFP8:
        layerQuantInitUniform(&lq, bfpWire(t, outElems, HALF_AWAY));
        lq.propLossQ = bfpWire(t, inElems, HALF_AWAY);
        lq.forwardMath = lq.weightGradMath = lq.biasGradMath = (arithmetic_t){ARITH_BFP, HALF_AWAY};
        lq.propLossMath = (arithmetic_t){ARITH_BFP, SR_HALF_AWAY};
        break;
    default:
        layerQuantInitUniform(&lq, t->floatQ);
        break;
    }
    return lq;
}

/* Conv1d and Linear: FLOAT32 parameters at build (the factories' rule), requantized afterwards
 * by requantizeTinyParam; 8-bit per-tensor grads. */
static layerQuant_t tinyGemmLq(tinyTcn_t *t, size_t inElems, size_t outElems) {
    layerQuant_t lq = tinyWireLq(t, inElems, outElems);
    lq.weightStorage = t->floatQ;
    lq.biasStorage = t->floatQ;
    lq.weightGradStorage = t->gradQ;
    lq.biasGradStorage = t->gradQ;
    return lq;
}

/* GroupNorm: gamma and beta built in their storage dtype (SYM_INT32 under sym8, per-tensor BFP
 * under bfp8); 8-bit per-tensor grads. */
static layerQuant_t tinyNormLq(tinyTcn_t *t, size_t elems) {
    layerQuant_t lq = tinyWireLq(t, elems, elems);
    if (t->normParamQ != NULL) {
        lq.weightStorage = t->normParamQ;
        lq.biasStorage = t->normParamQ;
    }
    lq.weightGradStorage = t->gradQ;
    lq.biasGradStorage = t->gradQ;
    return lq;
}

/* The Softmax: CrossEntropy reads no packed SYM model output, so the sym8 head is SYM_INT32 at 8
 * bits; the bfp8 head is the float head (FLOAT32 Softmax and p - y, one SR conversion onto the
 * BFP loss-grad wire). */
static layerQuant_t tinyHeadLq(tinyTcn_t *t) {
    layerQuant_t lq;
    switch (t->recipe) {
    case TINY_SYM8:
        layerQuantInitUniform(&lq, t->symHeadQ);
        break;
    case TINY_BFP8:
        layerQuantInitUniform(&lq, t->floatQ);
        lq.propLossQ = bfpWire(t, TINY_CLASSES, SR_HALF_AWAY);
        lq.propLossMath = (arithmetic_t){ARITH_FLOAT32, SR_HALF_AWAY};
        break;
    default:
        layerQuantInitUniform(&lq, t->floatQ);
        break;
    }
    return lq;
}

static uint16_t tinyConv(tinyTcn_t *t, size_t in, size_t k, size_t dilation, bool weightNorm,
                         uint16_t input) {
    const rngKey_t key = trainingRngInitKey(&t->rng, t->body++);
    layerQuant_t lq = tinyGemmLq(t, in * TINY_LEN, TINY_C * TINY_LEN);
    return graphNode(&t->g,
                     conv1dLayerInit(&(conv1dInit_t){.inChannels = in,
                                                     .outChannels = TINY_C,
                                                     .kernelSize = k,
                                                     .padding = CAUSAL,
                                                     .dilation = dilation,
                                                     .weightInit.key = &key,
                                                     .weightNorm = weightNorm},
                                     &lq),
                     input);
}

static uint16_t tinyRelu(tinyTcn_t *t, uint16_t input) {
    t->body++;
    layerQuant_t lq = tinyWireLq(t, TINY_C * TINY_LEN, TINY_C * TINY_LEN);
    return graphNode(&t->g, reluLayerInit(&lq), input);
}

static uint16_t tinyNormAfter(tinyTcn_t *t, tinyNorm_t norm, uint16_t input) {
    if (norm != TINY_NORM_GLN) {
        return input;
    }
    t->body++;
    layerQuant_t lq = tinyNormLq(t, TINY_C * TINY_LEN);
    return graphNode(
        &t->g, groupNormLayerInit(&(groupNormInit_t){.numGroups = 1, .numChannels = TINY_C}, &lq),
        input);
}

/* Weights and biases of Conv1d and Linear onto the recipe's 8-bit storage: sym8 per tensor; bfp8
 * blocks of 16 where 16 divides the weight, else one block per output channel, biases per
 * tensor. GroupNorm's gamma and beta were built in their storage dtype. */
static void requantizeTinyParam(const paramRef_t *ref, void *ctx) {
    const tinyTcn_t *t = ctx;
    if (ref->role != PARAM_ROLE_WEIGHT && ref->role != PARAM_ROLE_BIAS) {
        return;
    }
    tensor_t *p = ref->parameter->param;
    quantization_t *q;
    if (t->recipe == TINY_SYM8) {
        q = quantizationInitSym(8, HALF_AWAY);
    } else {
        const size_t n = calcNumberOfElementsByTensor(p);
        const size_t channel = n / p->shape->dimensions[0];
        const size_t block = n % TINY_BFP_BLOCK == 0 ? TINY_BFP_BLOCK : channel;
        q = (ref->role == PARAM_ROLE_WEIGHT && n / block > 1)
                ? quantizationInitBfpGrouped(8, 8, HALF_AWAY, n / block, block)
                : quantizationInitBfp(8, 8, HALF_AWAY);
    }
    requantizeTensorInPlace(p, q);
    freeQuantization(q);
}

/* Builds the tiny TCN under `recipe` from INIT_DEFAULT draws (node j's key is
 * trainingRngInitKey(rng, j), j counted without the bfp8 input layer). The wn arm weight-normalizes
 * the two branch convs of each level, never the shortcut; its parameters are FLOAT32 only. */
static void buildTinyTcn(tinyTcn_t *t, tinyNorm_t norm, tinyRecipe_t recipe) {
    TEST_ASSERT_TRUE_MESSAGE(norm != TINY_NORM_WN || recipe == TINY_FP32,
                             "buildTinyTcn: weight norm is built in FLOAT32 only");
    memset(t, 0, sizeof(*t));
    t->recipe = recipe;
    trainingRngInit(&t->rng, 7u);
    t->floatQ = quantizationInitFloat();
    if (recipe == TINY_SYM8) {
        t->symWireQ = quantizationInitSym(8, HALF_AWAY);
        t->symHeadQ = quantizationInitSymInt32WithBits(HALF_AWAY, 8);
        t->gradQ = quantizationInitSym(8, HALF_AWAY);
        t->normParamQ = quantizationInitSymInt32(HALF_AWAY);
    } else if (recipe == TINY_BFP8) {
        t->gradQ = quantizationInitBfp(8, 8, SR_HALF_AWAY);
        t->normParamQ = quantizationInitBfp(8, 8, HALF_AWAY);
    }

    graphBegin(&t->g, t->layers, t->inputStart, t->inputIds, TINY_MAX_NODES, TINY_MAX_EDGES);
    uint16_t h = GRAPH_INPUT;
    if (recipe == TINY_BFP8) {
        quantization_t *inQ = bfpWire(t, TINY_CIN * TINY_LEN, HALF_AWAY);
        h = graphNode(&t->g, quantLayerInit(&(layerQuant_t){.outputQ = inQ, .propLossQ = inQ}), h);
    }
    size_t in = TINY_CIN;
    for (size_t level = 0; level < TINY_LEVELS; level++) {
        const size_t dilation = (size_t)1 << level;
        const uint16_t blockIn = h;
        const bool weightNorm = norm == TINY_NORM_WN;
        uint16_t m = tinyConv(t, in, TINY_K, dilation, weightNorm, blockIn);
        m = tinyNormAfter(t, norm, m);
        m = tinyRelu(t, m);
        m = tinyConv(t, TINY_C, TINY_K, dilation, weightNorm, m);
        m = tinyNormAfter(t, norm, m);
        m = tinyRelu(t, m);
        const uint16_t skip = in != TINY_C ? tinyConv(t, in, 1, 1, false, blockIn) : blockIn;
        t->body++;
        layerQuant_t addLq = tinyWireLq(t, TINY_C * TINY_LEN, TINY_C * TINY_LEN);
        h = tinyRelu(t, graphMerge(&t->g, addLayerInit(&addLq), m, skip));
        in = TINY_C;
    }
    t->body++;
    layerQuant_t lastLq = tinyWireLq(t, TINY_C * TINY_LEN, TINY_C);
    h = graphNode(&t->g, lastStepLayerInit(&lastLq), h);
    const rngKey_t headKey = trainingRngInitKey(&t->rng, t->body++);
    layerQuant_t headLq = tinyGemmLq(t, TINY_C, TINY_CLASSES);
    h = graphNode(&t->g,
                  linearLayerInit(&(linearInit_t){.inFeatures = TINY_C,
                                                  .outFeatures = TINY_CLASSES,
                                                  .weightInit.key = &headKey},
                                  &headLq),
                  h);
    layerQuant_t softmaxLq = tinyHeadLq(t);
    (void)graphNode(&t->g, softmaxLayerInit(&softmaxLq), h);
    t->m = graphFinish(&t->g);
    if (recipe != TINY_FP32) {
        forEachTrainableParameter(&t->m, requantizeTinyParam, t);
    }
}

/* freeOptim has already freed every parameter: free the layer shells and the templates. */
static void freeTinyTcn(tinyTcn_t *t) {
    for (size_t j = 0; j < t->m.numLayers; j++) {
        layer_t *layer = t->layers[j];
        switch (layer->type) {
        case CONV1D: {
            conv1dConfig_t *c = layer->config->conv1d;
            if (c->weightNorm != NULL) {
                /* the optimizer held v and g, not the derived w: the layer frees w */
                freeReservedMemory(c->weightNorm);
                c->weightNorm = NULL;
            } else {
                c->weights = NULL;
            }
            c->bias = NULL;
            freeConv1dLayer(layer);
            break;
        }
        case GROUPNORM:
            freeReservedMemory(layer->config->groupNorm);
            freeReservedMemory(layer->config);
            freeReservedMemory(layer);
            break;
        case LINEAR:
            freeLinearLayerShellOnly(layer);
            break;
        case RELU:
            freeReluLayer(layer);
            break;
        case ADD:
            freeAddLayer(layer);
            break;
        case LAST_STEP:
            freeLastStepLayer(layer);
            break;
        case SOFTMAX:
            freeSoftmaxLayer(layer);
            break;
        case QUANTIZATION:
            freeQuantLayer(layer);
            break;
        default:
            TEST_FAIL_MESSAGE("freeTinyTcn: a layer type the tiny TCN does not build");
        }
    }
    for (size_t i = 0; i < t->numWires; i++) {
        freeQuantization(t->wires[i].q);
    }
    quantization_t *shared[] = {t->floatQ, t->symWireQ, t->symHeadQ, t->gradQ, t->normParamQ};
    for (size_t i = 0; i < sizeof(shared) / sizeof(shared[0]); i++) {
        if (shared[i] != NULL) {
            freeQuantization(shared[i]);
        }
    }
}

/* ---- one AdamW step through trainingRun ---------------------------------------------------- */

/* File-scope because the loader and epoch callbacks take no context. */
static tensor_t *g_items[TINY_SAMPLES];
static tensor_t *g_labels[TINY_SAMPLES];
static float g_trainLoss[TCN_UPDATES];
static size_t g_epochs;

static sample_t *getSample(size_t id, void *ctx) {
    (void)ctx;
    sample_t *s = reserveMemory(sizeof(sample_t));
    s->item = g_items[id];
    s->label = g_labels[id];
    return s;
}

/* One macro batch per epoch: the epoch's train loss is that of its one update. */
static void recordEpoch(epochInfo_t info, epochStats_t evalStats, void *ctx) {
    (void)ctx;
    (void)evalStats;
    TEST_ASSERT_TRUE_MESSAGE(g_epochs < TCN_UPDATES, "more epochs than the loss record holds");
    TEST_ASSERT_EQUAL_size_t(1, info.parameterUpdates);
    g_trainLoss[g_epochs] = info.trainLoss;
    g_epochs++;
}

static tensor_t *floatTensor(const size_t *dims, size_t rank) {
    return initTensor(buildOwnedShape(dims, rank), quantizationInitFloat(), NULL);
}

/* x in [-1, 1) without a draw; class i mod 3. */
static void buildTinyData(void) {
    for (size_t i = 0; i < TINY_SAMPLES; i++) {
        g_items[i] = floatTensor((size_t[]){TINY_CIN, TINY_LEN}, 2);
        float *x = (float *)g_items[i]->data;
        for (size_t e = 0; e < TINY_CIN * TINY_LEN; e++) {
            x[e] = (float)((int)((e * 7 + i * 11) % 16) - 8) / 8.0f;
        }
        g_labels[i] = floatTensor((size_t[]){TINY_CLASSES}, 1);
        ((float *)g_labels[i]->data)[i % TINY_CLASSES] = 1.0f;
    }
}

typedef struct paramBytes {
    uint8_t *before[TINY_MAX_PARAMS];
    size_t size[TINY_MAX_PARAMS];
    size_t count;
    size_t checked;
} paramBytes_t;

static size_t paramByteCount(const tensor_t *p) {
    return calcNumberOfBytesForData(p->quantization, calcNumberOfElementsByTensor((tensor_t *)p));
}

static void copyParamBytes(const paramRef_t *ref, void *ctx) {
    paramBytes_t *b = ctx;
    TEST_ASSERT_TRUE_MESSAGE(b->count < TINY_MAX_PARAMS, "more walk tensors than the copy holds");
    const tensor_t *p = ref->parameter->param;
    b->size[b->count] = paramByteCount(p);
    b->before[b->count] = reserveMemory(b->size[b->count]);
    memcpy(b->before[b->count], p->data, b->size[b->count]);
    b->count++;
}

static void requireParamBytesChanged(const paramRef_t *ref, void *ctx) {
    paramBytes_t *b = ctx;
    const tensor_t *p = ref->parameter->param;
    TEST_ASSERT_EQUAL_size_t_MESSAGE(b->size[b->checked], paramByteCount(p),
                                     "a parameter changed its byte size");
    TEST_ASSERT_TRUE_MESSAGE(memcmp(b->before[b->checked], p->data, b->size[b->checked]) != 0,
                             "a parameter kept its bytes through the step");
    b->checked++;
}

/* The tiny TCN under `recipe`: a LIVENESS heap plan accepts its wires, and one AdamW update
 * (LR 1e-2, no weight decay, FLOAT32 moments) at micro-batch 1 over the 4 samples gives a finite
 * loss and moves every parameter tensor. */
static void runOneAdamWStep(tinyNorm_t norm, tinyRecipe_t recipe) {
    buildTinyData();
    tinyTcn_t t;
    buildTinyTcn(&t, norm, recipe);
    const lossConfig_t ce = defaultLossConfig(CROSS_ENTROPY);
    tensor_t *sampleLike = floatTensor((size_t[]){1, TINY_CIN, TINY_LEN}, 3);
    rematScheduler_t s;
    rematHeapInit(&s, &t.m, ce, sampleLike, &(rematPlanSpec_t){.policy = REMAT_PLAN_LIVENESS});

    paramBytes_t bytes = {0};
    forEachTrainableParameter(&t.m, copyParamBytes, &bytes);
    dataLoader_t *trainDl =
        dataLoaderInit(getSample, NULL, TINY_SAMPLES, TINY_SAMPLES, NULL, NULL, false, true);
    dataLoader_t *evalDl =
        dataLoaderInit(getSample, NULL, TINY_SAMPLES, 1, NULL, NULL, false, true);
    quantization_t *momentQ = quantizationInitFloat();
    optimizer_t *adamW = adamWCreateOptim(1e-2f, 0.9, 0.999, 1e-8, 0.0, &t.m, momentQ,
                                          (arithmetic_t){ARITH_FLOAT32, HALF_AWAY});
    g_epochs = 0;
    const trainingRunOptions_t opt = {
        .callback = recordEpoch, .microBatchSize = 1, .remat = &s, .rng = &t.rng};
    (void)trainingRun(&t.m, ce, trainDl, evalDl, adamW, 1, calculateGradsSequential,
                      inferenceWithLoss, &opt);

    TEST_ASSERT_EQUAL_size_t(1, g_epochs);
    TEST_ASSERT_FLOAT_IS_DETERMINATE(g_trainLoss[0]);
    bytes.checked = 0;
    forEachTrainableParameter(&t.m, requireParamBytesChanged, &bytes);
    TEST_ASSERT_EQUAL_size_t(bytes.count, bytes.checked);

    for (size_t i = 0; i < bytes.count; i++) {
        freeReservedMemory(bytes.before[i]);
    }
    rematSchedulerDeinit(&s);
    freeTensor(sampleLike);
    freeOptim(adamW);
    freeQuantization(momentQ);
    freeDataLoader(evalDl);
    freeDataLoader(trainDl);
    freeTinyTcn(&t);
    for (size_t i = 0; i < TINY_SAMPLES; i++) {
        freeTensor(g_labels[i]);
        freeTensor(g_items[i]);
    }
}

void testTinyTcnN0Sym8OneAdamWStep(void) {
    runOneAdamWStep(TINY_NORM_NONE, TINY_SYM8);
}

void testTinyTcnN0Bfp8OneAdamWStep(void) {
    runOneAdamWStep(TINY_NORM_NONE, TINY_BFP8);
}

void testTinyTcnN2Bfp8OneAdamWStep(void) {
    runOneAdamWStep(TINY_NORM_GLN, TINY_BFP8);
}

/* ---- FLOAT32 against the PyTorch twin (generate_expected_tcn.py) ----------------------------- */

_Static_assert(sizeof(tcnX) / sizeof(tcnX[0]) == TINY_SAMPLES * TINY_CIN * TINY_LEN,
               "the generator's x is not the tiny TCN's input");
_Static_assert(sizeof(tcnY) / sizeof(tcnY[0]) == TINY_SAMPLES * TINY_CLASSES,
               "the generator's y is not the tiny TCN's labels");

/* One arm's golds, flat in the walk order (c_layout). */
typedef struct tinyGold {
    size_t numTensors;
    size_t numScalars;
    const size_t *tensorSizes;
    const float *init;
    const float *final;
    const float *step1Grads;
    const float *loss;  /* [TCN_UPDATES]: the batch mean before each update */
    const float *probs; /* [TINY_SAMPLES * TINY_CLASSES]: softmax of tcnX after the last update */
} tinyGold_t;

static tinyGold_t goldOf(tinyNorm_t norm) {
    switch (norm) {
    case TINY_NORM_WN:
        return (tinyGold_t){TCN_WN_NUM_TENSORS, TCN_WN_NUM_SCALARS, tcnWnTensorSizes, tcnWnInit,
                            tcnWnFinal,         tcnWnStep1Grads,    tcnWnLoss,        tcnWnProbs};
    case TINY_NORM_GLN:
        return (tinyGold_t){TCN_GLN_NUM_TENSORS, TCN_GLN_NUM_SCALARS, tcnGlnTensorSizes,
                            tcnGlnInit,          tcnGlnFinal,         tcnGlnStep1Grads,
                            tcnGlnLoss,          tcnGlnProbs};
    default:
        return (tinyGold_t){TCN_NONE_NUM_TENSORS, TCN_NONE_NUM_SCALARS, tcnNoneTensorSizes,
                            tcnNoneInit,          tcnNoneFinal,         tcnNoneStep1Grads,
                            tcnNoneLoss,          tcnNoneProbs};
    }
}

typedef struct paramCursor {
    const tinyGold_t *gold;
    const float *src; /* NULL: copy out of the walk into dst */
    float *dst;
    bool grads;
    float scale;
    size_t tensor;
    size_t offset;
} paramCursor_t;

/* The walk order is the generator's: every tensor's size is asserted on the way. */
static void copyParam(const paramRef_t *ref, void *ctx) {
    paramCursor_t *c = ctx;
    tensor_t *t = c->grads ? ref->parameter->grad : ref->parameter->param;
    const size_t n = calcNumberOfElementsByTensor(t);
    TEST_ASSERT_TRUE_MESSAGE(c->tensor < c->gold->numTensors, "more tensors than the generator's");
    TEST_ASSERT_EQUAL_size_t_MESSAGE(c->gold->tensorSizes[c->tensor], n,
                                     "tensor size vs generator");
    float *data = (float *)t->data;
    if (c->src != NULL) {
        memcpy(data, c->src + c->offset, n * sizeof(float));
    } else {
        for (size_t i = 0; i < n; i++) {
            c->dst[c->offset + i] = data[i] * c->scale;
        }
    }
    c->tensor++;
    c->offset += n;
}

static void walkParams(const model_t *m, paramCursor_t c) {
    forEachTrainableParameter(m, copyParam, &c);
    TEST_ASSERT_EQUAL_size_t(c.gold->numTensors, c.tensor);
    TEST_ASSERT_EQUAL_size_t(c.gold->numScalars, c.offset);
}

static void loadGoldData(void) {
    for (size_t i = 0; i < TINY_SAMPLES; i++) {
        g_items[i] = floatTensor((size_t[]){TINY_CIN, TINY_LEN}, 2);
        memcpy(g_items[i]->data, tcnX + i * TINY_CIN * TINY_LEN,
               TINY_CIN * TINY_LEN * sizeof(float));
        g_labels[i] = floatTensor((size_t[]){TINY_CLASSES}, 1);
        memcpy(g_labels[i]->data, tcnY + i * TINY_CLASSES, TINY_CLASSES * sizeof(float));
    }
}

static size_t g_gradCalls;
static size_t g_microBatch;
static const model_t *g_model;
static const tinyGold_t *g_gold;
static float g_step1Grads[TCN_MAX_SCALARS];

/* After the first update's TINY_SAMPLES / g_microBatch chunks the grads hold the raw sums over
 * the 4 samples; times the CE mean scale 1/4 they are torch's mean-loss grads. */
static trainingStats_t *capturingGrads(const model_t *model, lossConfig_t lossConfig,
                                       reduction_t forwardReduction, tensor_t *input,
                                       tensor_t *label, const trainingCall_t *call) {
    trainingStats_t *st =
        calculateGradsSequential(model, lossConfig, forwardReduction, input, label, call);
    if (++g_gradCalls == TINY_SAMPLES / g_microBatch) {
        walkParams(g_model, (paramCursor_t){.gold = g_gold,
                                            .dst = g_step1Grads,
                                            .grads = true,
                                            .scale = 1.0f / TINY_SAMPLES});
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
 * parameter's AdamW m, then v, in the walk order. */
typedef struct tinyRun {
    float loss[TCN_UPDATES];
    float grads[TCN_MAX_SCALARS];
    float params[TCN_MAX_SCALARS];
    float moments[2 * TCN_MAX_SCALARS];
    float probs[TINY_SAMPLES * TINY_CLASSES];
    rematReport_t report;
    size_t wnConvs;            /* weight-normed Conv1d layers in the model */
    size_t wnConvsReforwarded; /* ... of them with a REFORWARD step in the TRAIN program */
} tinyRun_t;

static void copyMoments(const optimizer_t *o, size_t numScalars, float *dst) {
    size_t at = 0;
    for (size_t p = 0; p < o->sizeStates; p++) {
        TEST_ASSERT_EQUAL_size_t(2, o->states[p]->statesPerParameter);
        for (size_t s = 0; s < 2; s++) {
            tensor_t *t = o->states[p]->stateBuffers[s];
            const size_t n = calcNumberOfElementsByTensor(t);
            TEST_ASSERT_TRUE_MESSAGE(at + n <= 2 * numScalars, "more moments than params");
            memcpy(dst + at, t->data, n * sizeof(float));
            at += n;
        }
    }
    TEST_ASSERT_EQUAL_size_t(2 * numScalars, at);
}

/* Rule F and ACT n, nothing else (RematPlan.c's requireTheChainSetKept): keeps every ACT j
 * (1 <= j < n) that a node other than node j reads and drops every other ACT, so a backward step
 * that reads a dropped ACT has it recomputed from the nearest kept ACT below it. */
static void chainSetOnlyMask(const model_t *m, bool *retain) {
    const size_t n = m->numLayers;
    memset(retain, 0, (n + 1) * sizeof(bool));
    for (size_t i = 0; i < n; i++) {
        uint16_t ids[MODEL_MAX_ARITY];
        const uint8_t k = modelNodeInputs(m, i, ids);
        for (uint8_t a = 0; a < k; a++) {
            if (ids[a] != i) {
                retain[ids[a]] = true;
            }
        }
    }
    retain[0] = false; /* the caller's input: the plan ignores its flag */
    retain[n] = true;
}

static void countReforwardedWnConvs(const rematScheduler_t *s, const model_t *m, tinyRun_t *out) {
    const rematProgram_t *p = rematPlanProgram(s->plan, REMAT_MODE_TRAIN);
    for (size_t j = 0; j < m->numLayers; j++) {
        const layer_t *layer = m->layers[j];
        if (layer->type != CONV1D || layer->config->conv1d->weightNorm == NULL) {
            continue;
        }
        out->wnConvs++;
        for (size_t k = 0; k < p->numSteps; k++) {
            if (p->steps[k].kind == REMAT_STEP_REFORWARD && p->steps[k].layer == j) {
                out->wnConvsReforwarded++;
                break;
            }
        }
    }
}

/* The softmax of each tcnX sample through the trained model, one [1, 2, 8] inference each. */
static void evalProbs(const model_t *m, float *probs) {
    for (size_t i = 0; i < TINY_SAMPLES; i++) {
        tensor_t *x = floatTensor((size_t[]){1, TINY_CIN, TINY_LEN}, 3);
        memcpy(x->data, tcnX + i * TINY_CIN * TINY_LEN, TINY_CIN * TINY_LEN * sizeof(float));
        tensor_t *p = inference(m, x);
        TEST_ASSERT_EQUAL_INT(FLOAT32, p->quantization->type);
        TEST_ASSERT_EQUAL_size_t(TINY_CLASSES, calcNumberOfElementsByTensor(p));
        memcpy(probs + i * TINY_CLASSES, p->data, TINY_CLASSES * sizeof(float));
        freeTensor(p);
        freeTensor(x);
    }
}

/* The FLOAT32 tiny TCN under `norm` from the generator's init on tcnX / tcnY: CE, AdamW (LR 1e-2,
 * betas 0.9/0.999, eps 1e-8, no weight decay, constant LR), TCN_UPDATES updates of the batch of 4
 * in micro-batches of `microBatch`, on a `type` scheduler under `spec`. A RETAIN_LIST spec runs
 * the model's chainSetOnlyMask. */
static void runTinyTcn(tinyNorm_t norm, size_t microBatch, rematSchedulerType_t type,
                       const rematPlanSpec_t *spec, tinyRun_t *out) {
    const tinyGold_t gold = goldOf(norm);
    memset(out, 0, sizeof(*out));
    loadGoldData();
    tinyTcn_t t;
    buildTinyTcn(&t, norm, TINY_FP32);
    /* A weight-normed conv's w needs no load: every forward recomputes it from v and g. */
    walkParams(&t.m, (paramCursor_t){.gold = &gold, .src = gold.init});
    const lossConfig_t ce = defaultLossConfig(CROSS_ENTROPY);
    tensor_t *chunkLike = floatTensor((size_t[]){microBatch, TINY_CIN, TINY_LEN}, 3);
    bool retain[TINY_MAX_NODES + 1];
    rematPlanSpec_t plan = *spec;
    if (plan.policy == REMAT_PLAN_RETAIN_LIST) {
        chainSetOnlyMask(&t.m, retain);
        plan.retain = retain;
    }
    rematScheduler_t s;
    if (type == REMAT_ARENA) {
        rematArenaInit(&s, &t.m, ce, chunkLike, &plan);
    } else {
        rematHeapInit(&s, &t.m, ce, chunkLike, &plan);
    }
    countReforwardedWnConvs(&s, &t.m, out);

    dataLoader_t *trainDl =
        dataLoaderInit(getSample, NULL, TINY_SAMPLES, TINY_SAMPLES, NULL, NULL, false, true);
    dataLoader_t *evalDl =
        dataLoaderInit(getSample, NULL, TINY_SAMPLES, 1, NULL, NULL, false, true);
    quantization_t *momentQ = quantizationInitFloat();
    optimizer_t *adamW = adamWCreateOptim(1e-2f, 0.9, 0.999, 1e-8, 0.0, &t.m, momentQ,
                                          (arithmetic_t){ARITH_FLOAT32, HALF_AWAY});
    g_epochs = 0;
    g_gradCalls = 0;
    g_microBatch = microBatch;
    g_model = &t.m;
    g_gold = &gold;
    const trainingRunOptions_t opt = {
        .callback = recordEpoch, .microBatchSize = microBatch, .remat = &s, .rng = &t.rng};
    (void)trainingRun(&t.m, ce, trainDl, evalDl, adamW, TCN_UPDATES, capturingGrads,
                      inferenceWithLoss, &opt);
    TEST_ASSERT_EQUAL_size_t(TCN_UPDATES, g_epochs);
    TEST_ASSERT_EQUAL_size_t_MESSAGE(TCN_UPDATES * (TINY_SAMPLES / microBatch), g_gradCalls,
                                     "one gradient call per micro-batch");
    memcpy(out->loss, g_trainLoss, sizeof out->loss);
    memcpy(out->grads, g_step1Grads, gold.numScalars * sizeof(float));
    walkParams(&t.m, (paramCursor_t){.gold = &gold, .dst = out->params, .scale = 1.0f});
    copyMoments(adamW, gold.numScalars, out->moments);
    rematSchedulerReport(&s, &out->report);
    evalProbs(&t.m, out->probs);

    rematSchedulerDeinit(&s);
    freeTensor(chunkLike);
    freeOptim(adamW);
    freeQuantization(momentQ);
    freeDataLoader(evalDl);
    freeDataLoader(trainDl);
    freeTinyTcn(&t);
    for (size_t i = 0; i < TINY_SAMPLES; i++) {
        freeTensor(g_labels[i]);
        freeTensor(g_items[i]);
    }
}

/* PyTorch's run within the KWT test's tolerances: the loss of each update within 1e-5, the
 * step-1 grads and the final params allclose (atol 1e-6, rtol 1e-4), the eval probabilities
 * within 1e-5. */
static void requireMatchesTorch(const tinyRun_t *run, tinyNorm_t norm, const char *what) {
    const tinyGold_t gold = goldOf(norm);
    char msg[96];
    for (size_t j = 0; j < TCN_UPDATES; j++) {
        snprintf(msg, sizeof msg, "%s: the loss of update %zu vs torch", what, j);
        TEST_ASSERT_FLOAT_WITHIN_MESSAGE(1e-5f, gold.loss[j], run->loss[j], msg);
    }
    snprintf(msg, sizeof msg, "%s: the step-1 grads diverge from PyTorch", what);
    TEST_ASSERT_EQUAL_size_t_MESSAGE(
        SIZE_MAX, firstMismatch(gold.step1Grads, run->grads, gold.numScalars, 1e-6f, 1e-4f), msg);
    snprintf(msg, sizeof msg, "%s: the trained params diverge from PyTorch", what);
    TEST_ASSERT_EQUAL_size_t_MESSAGE(
        SIZE_MAX, firstMismatch(gold.final, run->params, gold.numScalars, 1e-6f, 1e-4f), msg);
    for (size_t i = 0; i < TINY_SAMPLES * TINY_CLASSES; i++) {
        snprintf(msg, sizeof msg, "%s: eval probability %zu vs torch", what, i);
        TEST_ASSERT_FLOAT_WITHIN_MESSAGE(1e-5f, gold.probs[i], run->probs[i], msg);
    }
}

void testTinyTcnN0Float32MatchesPyTorch(void) {
    static tinyRun_t run;
    runTinyTcn(TINY_NORM_NONE, 2, REMAT_HEAP, &(rematPlanSpec_t){.policy = REMAT_PLAN_STORE_ALL},
               &run);
    requireMatchesTorch(&run, TINY_NORM_NONE, "none, micro-batch 2");
}

void testTinyTcnN2Float32MatchesPyTorch(void) {
    static tinyRun_t run;
    runTinyTcn(TINY_NORM_GLN, 2, REMAT_HEAP, &(rematPlanSpec_t){.policy = REMAT_PLAN_STORE_ALL},
               &run);
    requireMatchesTorch(&run, TINY_NORM_GLN, "gln, micro-batch 2");
}

/* Weight norm's v and g grads accumulate over the micro-batches while dW is written fresh by
 * each backward: two chunks of 2 and one chunk of 4 must both give torch's full-batch run. */
void testTinyTcnN1MatchesPyTorchAtMicroBatch2And4(void) {
    static tinyRun_t run;
    runTinyTcn(TINY_NORM_WN, 2, REMAT_HEAP, &(rematPlanSpec_t){.policy = REMAT_PLAN_STORE_ALL},
               &run);
    requireMatchesTorch(&run, TINY_NORM_WN, "wn, micro-batch 2");
    runTinyTcn(TINY_NORM_WN, 4, REMAT_HEAP, &(rematPlanSpec_t){.policy = REMAT_PLAN_STORE_ALL},
               &run);
    requireMatchesTorch(&run, TINY_NORM_WN, "wn, micro-batch 4");
}

/* A weight-normed conv rewrites w from v and g on every forward, a REFORWARD included. LIVENESS
 * frees each wire after its last reader; the chain-set-only RETAIN_LIST keeps ACT 0, the ACTs a
 * later node reads across a branch and ACT n, so every weight-normed conv is reforwarded before
 * its backward. Both must train STORE_ALL's run to the bit. */
void testTinyTcnN1TrainsBitEqualUnderStoreAllLivenessAndRecompute(void) {
    static tinyRun_t storeAll, liveness, recompute;
    runTinyTcn(TINY_NORM_WN, 2, REMAT_HEAP, &(rematPlanSpec_t){.policy = REMAT_PLAN_STORE_ALL},
               &storeAll);
    runTinyTcn(TINY_NORM_WN, 2, REMAT_ARENA, &(rematPlanSpec_t){.policy = REMAT_PLAN_LIVENESS},
               &liveness);
    runTinyTcn(TINY_NORM_WN, 2, REMAT_ARENA, &(rematPlanSpec_t){.policy = REMAT_PLAN_RETAIN_LIST},
               &recompute);

    const size_t n = goldOf(TINY_NORM_WN).numScalars;
    const tinyRun_t *runs[] = {&liveness, &recompute};
    for (size_t r = 0; r < 2; r++) {
        TEST_ASSERT_EQUAL_MEMORY_MESSAGE(storeAll.loss, runs[r]->loss, sizeof storeAll.loss,
                                         "train loss per update");
        TEST_ASSERT_EQUAL_MEMORY_MESSAGE(storeAll.params, runs[r]->params, n * sizeof(float),
                                         "trained params");
        TEST_ASSERT_EQUAL_MEMORY_MESSAGE(storeAll.moments, runs[r]->moments, 2 * n * sizeof(float),
                                         "AdamW m and v");
    }
    TEST_ASSERT_EQUAL_INT(REMAT_PLAN_RETAIN_LIST, recompute.report.policy);
    TEST_ASSERT_GREATER_THAN_size_t(0, recompute.report.refwdSteps);
    TEST_ASSERT_EQUAL_size_t(2 * TINY_LEVELS, recompute.wnConvs);
    TEST_ASSERT_EQUAL_size_t_MESSAGE(recompute.wnConvs, recompute.wnConvsReforwarded,
                                     "a weight-normed conv is not reforwarded");
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(testTinyTcnN0Sym8OneAdamWStep);
    RUN_TEST(testTinyTcnN0Bfp8OneAdamWStep);
    RUN_TEST(testTinyTcnN2Bfp8OneAdamWStep);
    RUN_TEST(testTinyTcnN0Float32MatchesPyTorch);
    RUN_TEST(testTinyTcnN2Float32MatchesPyTorch);
    RUN_TEST(testTinyTcnN1MatchesPyTorchAtMicroBatch2And4);
    RUN_TEST(testTinyTcnN1TrainsBitEqualUnderStoreAllLivenessAndRecompute);
    return UNITY_END();
}
