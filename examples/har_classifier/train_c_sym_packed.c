#define SOURCE_FILE "har_classifier_train_c_sym_packed"

/* HAR conv classifier with packed SYM or ASYM storage beyond the weights (knobs and log schema:
 * examples/har_classifier/README.md). Use it to measure what packing the grads, the SGD momentum
 * and the wires costs and saves; train_c_sym.c is the trainer for packed weights alone.
 *
 *   - params: weights one group per output channel, biases per tensor, both PACK_DTYPE at
 *     SYM_BITS. The factories build FLOAT32 params, which are requantized right after the build
 *     with a deterministic HALF_AWAY first encode.
 *   - math: the GEMM forward and dx run ARITH_SYM_INT32, dW and db ARITH_FLOAT32; ReLU and the
 *     pools work on the wire codes (ARITH_SYM_INT32).
 *   - wires: PACK_A=1 packs every forward and dx wire per tensor in PACK_DTYPE at SYM_BITS,
 *     PACK_A=0 keeps them SYM_INT32 at SYM_BITS. The head stays FLOAT32: the Softmax reads the
 *     logits wire, writes FLOAT32 probabilities, and CrossEntropy's p - y lands on a FLOAT32
 *     loss-grad wire.
 *   - grads (PACK_G) and the momentum state (PACK_S): per tensor in PACK_DTYPE at SYM_BITS, or
 *     FLOAT32. MFOLD=b folds the momentum into the grad buffer (optimizerSetMomentumFold): no
 *     momentum state, so it needs PACK_S=0.
 *   - rounding (SYM_ROUNDING) reaches every training-side write: the dx packs through
 *     propLossMath, the optimizer write-backs through optimizerSetWriteBackRounding, and the grad
 *     accumulate through the grad template, because the accumulate epilogue rounds by the target
 *     storage's own mode (not by weightGradMath). Forward wires and the first param encode stay
 *     HALF_AWAY, so inference is deterministic.
 *
 * The env contract fails closed: an unknown value of any knob exits 1 naming the knob. Gates
 * (exit 2): PARAM, GRAD and STATE check every tensor's storage against the knobs before training,
 * WIRE checks every wire the first training step produces, INITIAL_LOSS checks the untrained loss
 * against ln 6. A non-finite loss exits 3 after the log is written; a scale outside the dyadic
 * range stops inside the library with exit 1 and a named message. */

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "CalculateGradsSequential.h"
#include "Common.h"
#include "Conv1d.h"
#include "Conv1dApi.h"
#include "DataLoader.h"
#include "DataLoaderApi.h"
#include "FlattenApi.h"
#include "InferenceApi.h"
#include "Layer.h"
#include "LayerQuant.h"
#include "Linear.h"
#include "LinearApi.h"
#include "LossFunction.h"
#include "NPYLoaderApi.h"
#include "Optimizer.h"
#include "OptimizerApi.h"
#include "Pool1dApi.h"
#include "Quantization.h"
#include "QuantizationApi.h"
#include "RNG.h"
#include "ReluApi.h"
#include "Rounding.h"
#include "SgdApi.h"
#include "SoftmaxApi.h"
#include "StorageApi.h"
#include "Tensor.h"
#include "TensorApi.h"
#include "TensorConversion.h"
#include "TraceApi.h"
#include "TrainingLoopApi.h"

#include "har_env.h"
#include "mem_instrument.h"
#include "param_gate.h"

#define BATCH 64 /* samples per optimizer step */
/* Samples per forward/backward: the loop streams the batch one sample at a time, so the memory
 * model counts one sample's wires. */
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

/* 3 x (Conv1d + ReLU + Pool) + Flatten + Linear + Softmax */
#define MODEL_SIZE 12
#define LINEAR_IDX 10
#define SOFTMAX_IDX 11
_Static_assert(MODEL_SIZE == HAR_NUM_LAYERS, "HAR topology");

#define NUM_PARAM_TENSORS 8 /* 4 GEMM layers x (weight, bias) */
#define INITIAL_LOSS_TOLERANCE 0.25

static const char *const kLayerNames[MODEL_SIZE] = {"conv1", "relu1",   "pool1",  "conv2",
                                                    "relu2", "pool2",   "conv3",  "relu3",
                                                    "pool3", "flatten", "linear", "softmax"};
/* Per-sample forward output elements of the fixed topology (mem_instrument.c). */
static const size_t kOutElems[MODEL_SIZE] = {2048, 2048, 1024, 2048, 2048, 1024,
                                             2048, 2048, 64,   64,   6,    6};
/* dx produced by layer k = its input elements; 0 = never allocated (conv1 is the deepest
 * trainable layer). Slot 11 is the CE loss grad on the Softmax's dx wire. */
static const size_t kDxElems[MODEL_SIZE] = {0,    2048, 2048, 1024, 2048, 2048,
                                            1024, 2048, 2048, 64,   64,   6};

/* ---- Run configuration -------------------------------------------------------------------- */

typedef struct packedConfig {
    qtype_t dtype; /* SYM or ASYM */
    const char *dtypeStr;
    int bits;
    bool packA;
    bool packG;
    bool packS;
    roundingMode_t rounding; /* every training-side write */
    const char *roundingStr;
    float lr;
    float momentum;
    unsigned seed;
    int epochs;
    bool trackMovement;
    const char *logPath;
    bool noVal;
    momentumFold_t mfold;
    bool mfoldSet; /* only a given MFOLD calls optimizerSetMomentumFold */
} packedConfig_t;

static packedConfig_t g_cfg;

static const char *envValue(const char *name) {
    const char *v = getenv(name);
    return (v != NULL && v[0] != '\0') ? v : NULL;
}

static _Noreturn void failKnob(const char *name, const char *value, const char *allowed) {
    fprintf(stderr, "ERROR: %s=%s not supported (%s)\n", name, value, allowed);
    exit(1);
}

/* Unset or empty -> dflt. The whole value must be a decimal integer in [lo, hi]. */
static long envLong(const char *name, long dflt, long lo, long hi, const char *allowed) {
    const char *v = envValue(name);
    if (v == NULL) {
        return dflt;
    }
    char *end = NULL;
    errno = 0;
    long x = strtol(v, &end, 10);
    if (end == v || *end != '\0' || errno != 0 || x < lo || x > hi) {
        failKnob(name, v, allowed);
    }
    return x;
}

static bool envFlag(const char *name, bool dflt) {
    return envLong(name, dflt ? 1 : 0, 0, 1, "only: 0, 1") != 0;
}

/* Unset or empty -> dflt. The whole value must parse as a finite float > 0. */
static float envPositiveFloat(const char *name, float dflt) {
    const char *v = envValue(name);
    if (v == NULL) {
        return dflt;
    }
    char *end = NULL;
    errno = 0;
    float x = strtof(v, &end);
    if (end == v || *end != '\0' || errno != 0 || !isfinite(x) || x <= 0.0f) {
        failKnob(name, v, "a finite float > 0");
    }
    return x;
}

/* strtoul wraps a leading minus into a huge value, so only plain digits are accepted. */
static unsigned envUnsigned(const char *name, unsigned dflt) {
    const char *v = envValue(name);
    if (v == NULL) {
        return dflt;
    }
    char *end = NULL;
    errno = 0;
    unsigned long x = strtoul(v, &end, 10);
    if (!isdigit((unsigned char)v[0]) || *end != '\0' || errno != 0 || x > UINT_MAX) {
        failKnob(name, v, "an unsigned int");
    }
    return (unsigned)x;
}

/* A knob this trainer fixes: unset, empty or the fixed value runs, anything else stops. */
static void requireFixedKnob(const char *name, const char *fixed) {
    const char *v = envValue(name);
    if (v != NULL && strcmp(v, fixed) != 0) {
        char allowed[64];
        snprintf(allowed, sizeof(allowed), "fixed at %s in train_c_sym_packed", fixed);
        failKnob(name, v, allowed);
    }
}

static void parseConfig(void) {
    g_cfg.noVal = harNoVal();
    g_cfg.mfold = harMomentumFold(&g_cfg.mfoldSet);

    const char *dtype = envValue("PACK_DTYPE");
    if (dtype == NULL || strcmp(dtype, "sym") == 0) {
        g_cfg.dtype = SYM;
        g_cfg.dtypeStr = "sym";
    } else if (strcmp(dtype, "asym") == 0) {
        g_cfg.dtype = ASYM;
        g_cfg.dtypeStr = "asym";
    } else {
        failKnob("PACK_DTYPE", dtype, "only: sym, asym");
    }

    /* The upper bound is the SYM_INT32 GEMM operand cap (ODT_SYM_OPERAND_QMAXBITS): packed
     * weights and wires convert to that operand every step. SYM has no 1-bit grid (its qMax is
     * 0 at one bit). ASYM has a 1-bit grid, but the grouped kernels reject it (below). */
    const long minBits = (g_cfg.dtype == ASYM) ? 1 : 2;
    g_cfg.bits = (int)envLong("SYM_BITS", 8, minBits, ODT_SYM_OPERAND_QMAXBITS,
                              (g_cfg.dtype == ASYM) ? "an integer in [2, 12] for PACK_DTYPE=asym"
                                                    : "an integer in [2, 12] for PACK_DTYPE=sym");
    /* The grouped SYM_INT32 GEMM kernels check per-channel ASYM weight groups with the SYM grid
     * rule, which starts at 2 bits, so a 1-bit ASYM weight would stop mid-forward. */
    if (g_cfg.dtype == ASYM && g_cfg.bits == 1) {
        failKnob("SYM_BITS", "1",
                 "PACK_DTYPE=asym needs 2 bits or more here: per-channel ASYM weights stop in the "
                 "grouped SYM_INT32 GEMM kernels, whose group check starts at 2 bits");
    }

    const char *groupMode = envValue("GROUP_MODE");
    if (groupMode != NULL && strcmp(groupMode, "channel") != 0) {
        failKnob("GROUP_MODE", groupMode, "only: channel");
    }

    g_cfg.packA = envFlag("PACK_A", true);
    g_cfg.packG = envFlag("PACK_G", true);
    g_cfg.packS = envFlag("PACK_S", true);
    if (g_cfg.mfold == MFOLD_B && g_cfg.packS) {
        fprintf(stderr, "ERROR: MFOLD=b keeps the momentum in the gradient buffer; PACK_S has no "
                        "state to set (PACK_S=0 is required, its default is 1)\n");
        exit(1);
    }

    const char *rounding = envValue("SYM_ROUNDING");
    if (rounding == NULL || strcmp(rounding, "sr") == 0) {
        g_cfg.rounding = SR_HALF_AWAY;
        g_cfg.roundingStr = "sr";
    } else if (strcmp(rounding, "det") == 0) {
        g_cfg.rounding = HALF_AWAY;
        g_cfg.roundingStr = "det";
    } else if (strcmp(rounding, "half_even") == 0) {
        g_cfg.rounding = HALF_EVEN;
        g_cfg.roundingStr = "half_even";
    } else {
        failKnob("SYM_ROUNDING", rounding, "only: sr, det, half_even");
    }

    g_cfg.lr = envPositiveFloat("LR", 0.01f);
    /* The STATE gate needs a momentum state, which the factory only allocates for momentum > 0. */
    g_cfg.momentum = envPositiveFloat("MOMENTUM", 0.9f);
    g_cfg.seed = envUnsigned("SEED", 1u);
    g_cfg.epochs = (int)envLong("EPOCHS", 50, 0, INT_MAX, "an integer >= 0");
    g_cfg.trackMovement = envFlag("LOG_CODE_MOVEMENT", false);
    g_cfg.logPath = envValue("LOG_PATH");

    requireFixedKnob("BATCH_SIZE", "64");
    requireFixedKnob("MICRO_BATCH", "1");
    requireFixedKnob("RESHUFFLE", "0");
    requireFixedKnob("LR_SCHEDULE", "none");

    static const char *const foreignKnobs[] = {"WEIGHT_DTYPE", "SYM_WIRES", "SYM_BWD",
                                               "GROUP_SIZE",   "LR_MIN",    "ODTS_ROUNDTRIP"};
    for (size_t i = 0; i < sizeof(foreignKnobs) / sizeof(foreignKnobs[0]); i++) {
        if (envValue(foreignKnobs[i]) != NULL) {
            fprintf(stderr, "WARN: %s is ignored by train_c_sym_packed\n", foreignKnobs[i]);
        }
    }
}

/* ---- Quantization templates ----------------------------------------------------------------
 * Built once, borrowed by every layer for the whole run (the factories clone what they keep). */

static quantization_t *g_floatQ = NULL; /* the head's wires and the FLOAT32 param build */
static quantization_t *g_wireQ = NULL;  /* every other forward and dx wire */
static quantization_t *g_gradQ = NULL;  /* NULL = FLOAT32 grads */

static quantization_t *packedTemplate(roundingMode_t mode) {
    return (g_cfg.dtype == ASYM) ? quantizationInitAsym((uint8_t)g_cfg.bits, mode)
                                 : quantizationInitSym((uint8_t)g_cfg.bits, mode);
}

/* Wire templates round HALF_AWAY: a training-side write carries its own rounding in the op's
 * math (propLossMath), and an op-less storage encode stays deterministic. The grad template
 * carries the training rounding itself: the accumulate epilogue rounds by the target's mode. */
static void buildTemplates(void) {
    g_floatQ = quantizationInitFloat();
    g_wireQ = g_cfg.packA ? packedTemplate(HALF_AWAY)
                          : quantizationInitSymInt32WithBits(HALF_AWAY, (uint8_t)g_cfg.bits);
    g_gradQ = g_cfg.packG ? packedTemplate(g_cfg.rounding) : NULL;
}

/* ReLU and the pools read and write wire codes; derived math would be ARITH_FLOAT32 for a packed
 * template, which those layers reject on a packed wire, so every slot is set explicitly. */
static layerQuant_t wireLayerQuant(void) {
    layerQuant_t lq;
    layerQuantInitUniform(&lq, g_wireQ);
    lq.forwardMath = (arithmetic_t){.type = ARITH_SYM_INT32, .roundingMode = HALF_AWAY};
    lq.weightGradMath = lq.forwardMath;
    lq.biasGradMath = lq.forwardMath;
    lq.propLossMath = (arithmetic_t){.type = ARITH_SYM_INT32, .roundingMode = g_cfg.rounding};
    return lq;
}

static layerQuant_t gemmLayerQuant(void) {
    layerQuant_t lq = wireLayerQuant();
    lq.weightGradMath = (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY};
    lq.biasGradMath = lq.weightGradMath;
    lq.weightStorage = g_floatQ; /* requantized right after the build */
    lq.biasStorage = g_floatQ;
    lq.weightGradStorage = g_gradQ;
    lq.biasGradStorage = g_gradQ;
    /* The only accumulate mode an ASYM grad target accepts, and the one a FLOAT32 target
     * requires. */
    lq.weightGradAccMode = OUT_ACC_DYNAMIC_RESCALE;
    lq.biasGradAccMode = OUT_ACC_DYNAMIC_RESCALE;
    return lq;
}

/* The FLOAT32 head: the CrossEntropy loss grad inherits the Softmax output's FLOAT32 dtype. */
static layerQuant_t headLayerQuant(void) {
    layerQuant_t lq;
    layerQuantInitUniform(&lq, g_floatQ);
    return lq;
}

static void buildModel(layer_t **model, const trainingRng_t *rng) {
    layerQuant_t gemm = gemmLayerQuant();
    layerQuant_t wire = wireLayerQuant();
    layerQuant_t head = headLayerQuant();
    const rngKey_t initKey0 = trainingRngInitKey(rng, 0);
    const rngKey_t initKey3 = trainingRngInitKey(rng, 3);
    const rngKey_t initKey6 = trainingRngInitKey(rng, 6);
    const rngKey_t initKey10 = trainingRngInitKey(rng, 10);

    model[0] = conv1dLayerInit(&(conv1dInit_t){.inChannels = IN_CHANNELS,
                                               .outChannels = C1_OUT,
                                               .kernelSize = C1_K,
                                               .padding = SAME,
                                               .weightInit.key = &initKey0},
                               &gemm);
    model[1] = reluLayerInit(&wire);
    model[2] = maxPool1dLayerInit(
        &(maxPool1dInit_t){
            .kernelSize = 2, .stride = 2, .inputChannels = C1_OUT, .inputLength = LEN_INPUT},
        &wire);
    model[3] = conv1dLayerInit(&(conv1dInit_t){.inChannels = C1_OUT,
                                               .outChannels = C2_OUT,
                                               .kernelSize = C2_K,
                                               .padding = SAME,
                                               .weightInit.key = &initKey3},
                               &gemm);
    model[4] = reluLayerInit(&wire);
    model[5] = maxPool1dLayerInit(
        &(maxPool1dInit_t){
            .kernelSize = 2, .stride = 2, .inputChannels = C2_OUT, .inputLength = LEN_INPUT / 2},
        &wire);
    model[6] = conv1dLayerInit(&(conv1dInit_t){.inChannels = C2_OUT,
                                               .outChannels = C3_OUT,
                                               .kernelSize = C3_K,
                                               .padding = SAME,
                                               .weightInit.key = &initKey6},
                               &gemm);
    model[7] = reluLayerInit(&wire);
    model[8] = avgPool1dLayerInit(
        &(avgPool1dInit_t){.kernelSize = LEN_INPUT / 4, .stride = LEN_INPUT / 4}, &wire);
    model[9] = flattenLayerInit();
    model[LINEAR_IDX] = linearLayerInit(&(linearInit_t){.inFeatures = C3_OUT,
                                                        .outFeatures = NUM_CLASSES,
                                                        .weightInit.key = &initKey10},
                                        &gemm);
    model[SOFTMAX_IDX] = softmaxLayerInit(&head);
}

/* One group per output channel of a weight tensor. */
static groupShape_t channelShape(tensor_t *weight) {
    size_t outCh = weight->shape->dimensions[0];
    return (groupShape_t){.numGroups = outCh,
                          .groupSize = calcNumberOfElementsByTensor(weight) / outCh};
}

static void requantizeParam(tensor_t *param, bool isWeight) {
    quantization_t *q;
    if (isWeight) {
        groupShape_t gs = channelShape(param);
        q = (g_cfg.dtype == ASYM) ? quantizationInitAsymGrouped((uint8_t)g_cfg.bits, HALF_AWAY,
                                                                gs.numGroups, gs.groupSize)
                                  : quantizationInitSymGrouped((uint8_t)g_cfg.bits, HALF_AWAY,
                                                               gs.numGroups, gs.groupSize);
    } else {
        q = packedTemplate(HALF_AWAY);
    }
    requantizeTensorInPlace(param, q);
    freeQuantization(q);
}

static void requantizeParams(layer_t **model) {
    const size_t convIdx[3] = {0, 3, 6};
    for (size_t k = 0; k < 3; k++) {
        conv1dConfig_t *cfg = model[convIdx[k]]->config->conv1d;
        requantizeParam(cfg->weights->param, true);
        requantizeParam(cfg->bias->param, false);
    }
    linearConfig_t *fc = model[LINEAR_IDX]->config->linear;
    requantizeParam(fc->weights->param, true);
    requantizeParam(fc->bias->param, false);
}

/* ---- Data --------------------------------------------------------------------------------- */

static dataset_t g_trainDataset;
static dataset_t g_valDataset;
static dataset_t g_testDataset;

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

        tensor_t *t = initTensor(shape, quantizationInitFloat(), NULL);
        int32_t cls = ((int32_t *)intLabels->array[i]->data)[0];
        float *data = (float *)t->data;
        for (size_t c = 0; c < NUM_CLASSES; ++c) {
            data[c] = (c == (size_t)cls) ? 1.0f : 0.0f;
        }
        arr[i] = t;
    }
    return out;
}

static void loadSplit(dataset_t *d, const char *split) {
    char path[1024];
    harSplitPath(path, sizeof(path), split, "x");
    d->items = npyLoad(path);
    harSplitPath(path, sizeof(path), split, "y");
    tensorArray_t *labelsRaw = npyLoad(path);
    harRequireSplit(d->items, labelsRaw, NUM_CLASSES, split);
    d->labels = buildOneHotLabels(labelsRaw);
}

/* Under NO_VAL the val files are never opened and g_valDataset stays empty. */
static void initDataSets(void) {
    loadSplit(&g_trainDataset, "train");
    if (!g_cfg.noVal) {
        loadSplit(&g_valDataset, "val");
    }
    loadSplit(&g_testDataset, "test");
}

static sample_t *getTrainSample(size_t id) {
    return npyGetSample(&g_trainDataset, id);
}
/* The initial-loss gate's set under NO_VAL: train batch 0 in file order (never the test split). */
static size_t getTrainBatch0Size(void) {
    return g_trainDataset.items->size < BATCH ? g_trainDataset.items->size : BATCH;
}
static sample_t *getValSample(size_t id) {
    return npyGetSample(&g_valDataset, id);
}
static sample_t *getTestSample(size_t id) {
    return npyGetSample(&g_testDataset, id);
}
static size_t getTrainSize(void) {
    return g_trainDataset.items->size;
}
static size_t getValSize(void) {
    return g_valDataset.items->size;
}
static size_t getTestSize(void) {
    return g_testDataset.items->size;
}

/* ---- Gates ---------------------------------------------------------------------------------
 * Every expectation comes from the knobs and the tensor's own geometry, never from the templates
 * the trainer built, so a wrong template fails its gate. */

static paramGateExpect_t packedPerTensor(void) {
    return (paramGateExpect_t){.type = g_cfg.dtype,
                               .bits = (uint8_t)g_cfg.bits,
                               .shape = {.numGroups = 1, .groupSize = 0}};
}

static roundingMode_t storageRounding(const quantization_t *q) {
    return (q->type == ASYM) ? ((const asymQConfig_t *)q->qConfig)->roundingMode
                             : ((const symQConfig_t *)q->qConfig)->roundingMode;
}

typedef struct tensorGateCtx {
    bool isGrad;
    int count;
    int fails;
} tensorGateCtx_t;

/* PARAM: weights one group per output channel, biases per tensor, PACK_DTYPE at SYM_BITS.
 * GRAD: per tensor in PACK_DTYPE at SYM_BITS with the training rounding as storage mode (the
 * accumulate's rounding) under PACK_G=1, FLOAT32 otherwise. */
static void tensorGateSink(void *ctxVoid, size_t layerIdx, layerType_t layerType, const char *phase,
                           tensor_t *tensor) {
    if (layerType != LINEAR && layerType != CONV1D) {
        return;
    }
    tensorGateCtx_t *ctx = ctxVoid;
    bool isBias = strstr(phase, ".bias") != NULL;
    paramGateExpect_t expect;
    if (ctx->isGrad) {
        expect = g_cfg.packG ? packedPerTensor() : (paramGateExpect_t){.type = FLOAT32};
    } else {
        expect = packedPerTensor();
        if (!isBias) {
            expect.shape = channelShape(tensor);
        }
    }
    char msg[160];
    if (!paramGateCheck(tensor, &expect, msg, sizeof(msg))) {
        fprintf(stderr, "GATE FAIL: layer %zu %s %s\n", layerIdx, phase, msg);
        ctx->fails++;
        return;
    }
    if (ctx->isGrad && g_cfg.packG && storageRounding(tensor->quantization) != g_cfg.rounding) {
        fprintf(stderr, "GATE FAIL: layer %zu %s accumulates with rounding %d, expected %s\n",
                layerIdx, phase, (int)storageRounding(tensor->quantization), g_cfg.roundingStr);
        ctx->fails++;
        return;
    }
    ctx->count++;
}

static int tensorGate(layer_t **model, bool isGrad) {
    tensorGateCtx_t ctx = {.isGrad = isGrad, .count = 0, .fails = 0};
    if (isGrad) {
        traceModelGrads(&MODEL_CHAIN(model, MODEL_SIZE), "gate", tensorGateSink, &ctx);
    } else {
        traceModelWeights(&MODEL_CHAIN(model, MODEL_SIZE), "gate", tensorGateSink, &ctx);
    }
    const char *name = isGrad ? "GRAD" : "PARAM";
    if (ctx.fails != 0 || ctx.count != NUM_PARAM_TENSORS) {
        fprintf(stderr, "%s GATE FAILED (ok=%d fails=%d, expected %d)\n", name, ctx.count,
                ctx.fails, NUM_PARAM_TENSORS);
        return 2;
    }
    if (isGrad && g_cfg.packG) {
        fprintf(stdout, "GATES PASS: GRAD grads=%s@%d per-tensor rounding=%s (%d checks)\n",
                g_cfg.dtypeStr, g_cfg.bits, g_cfg.roundingStr, ctx.count);
    } else if (isGrad) {
        fprintf(stdout, "GATES PASS: GRAD grads=FLOAT32 (%d checks)\n", ctx.count);
    } else {
        fprintf(stdout,
                "GATES PASS: PARAM weights=%s@%d per-channel biases=%s@%d per-tensor (%d "
                "checks)\n",
                g_cfg.dtypeStr, g_cfg.bits, g_cfg.dtypeStr, g_cfg.bits, ctx.count);
    }
    fflush(stdout);
    return 0;
}

/* STATE: one momentum buffer per param tensor, per tensor in PACK_DTYPE at SYM_BITS under
 * PACK_S=1, FLOAT32 otherwise; the write-backs round by the training rounding. */
static int stateGate(const optimizer_t *optim) {
    if (g_cfg.mfold == MFOLD_B) {
        int fails = 0;
        if (optim->states != NULL) {
            fprintf(stderr, "GATE FAIL: MFOLD=b left a momentum state allocated\n");
            fails++;
        }
        if (optim->writeBackRounding != g_cfg.rounding) {
            fprintf(stderr, "GATE FAIL: optimizer write-back rounding %d, expected %s\n",
                    (int)optim->writeBackRounding, g_cfg.roundingStr);
            fails++;
        }
        if (fails != 0) {
            return 2;
        }
        fprintf(stdout, "GATES PASS: STATE state=folded (no momentum state) write_back=%s\n",
                g_cfg.roundingStr);
        fflush(stdout);
        return 0;
    }
    if (optim->states == NULL) {
        fprintf(stderr, "GATE FAIL: the optimizer has no momentum state\n");
        return 2;
    }
    int count = 0;
    int fails = 0;
    paramGateExpect_t expect =
        g_cfg.packS ? packedPerTensor() : (paramGateExpect_t){.type = FLOAT32};
    for (size_t i = 0; i < optim->sizeStates; i++) {
        const states_t *s = optim->states[i];
        for (size_t j = 0; j < s->statesPerParameter; j++) {
            char msg[160];
            if (paramGateCheck(s->stateBuffers[j], &expect, msg, sizeof(msg))) {
                count++;
            } else {
                fprintf(stderr, "GATE FAIL: momentum state %zu/%zu %s\n", i, j, msg);
                fails++;
            }
        }
    }
    if (optim->writeBackRounding != g_cfg.rounding) {
        fprintf(stderr, "GATE FAIL: optimizer write-back rounding %d, expected %s\n",
                (int)optim->writeBackRounding, g_cfg.roundingStr);
        fails++;
    }
    if (fails != 0 || count != NUM_PARAM_TENSORS) {
        fprintf(stderr, "STATE GATE FAILED (ok=%d fails=%d, expected %d)\n", count, fails,
                NUM_PARAM_TENSORS);
        return 2;
    }
    if (g_cfg.packS) {
        fprintf(stdout, "GATES PASS: STATE state=%s@%d per-tensor write_back=%s (%d checks)\n",
                g_cfg.dtypeStr, g_cfg.bits, g_cfg.roundingStr, count);
    } else {
        fprintf(stdout, "GATES PASS: STATE state=FLOAT32 write_back=%s (%d checks)\n",
                g_cfg.roundingStr, count);
    }
    fflush(stdout);
    return 0;
}

/* WIRE, on the first training step. Slots: [0,12) fwd@b, [12] lossgrad, [13,24) agrad@b (the
 * backward runs from linear down to conv1). */
#define WIRE_EVENTS (MODEL_SIZE + 1 + (MODEL_SIZE - 1))
typedef struct wireGateCtx {
    bool seen[WIRE_EVENTS];
    int fails;
} wireGateCtx_t;
static wireGateCtx_t g_wireGate;
static bool g_wireGateDone = false;

/* head: the Softmax output and the loss grad, FLOAT32 by design; every other wire follows
 * PACK_A. paramGateCheck has no SYM_INT32 arm, so the PACK_A=0 wire is checked here. */
static void checkWire(const char *what, tensor_t *t, size_t elems, bool head) {
    size_t n = calcNumberOfElementsByTensor(t);
    if (n != elems) {
        fprintf(stderr, "WIRE GATE FAIL: %s has %zu elements, expected %zu\n", what, n, elems);
        g_wireGate.fails++;
        return;
    }
    const quantization_t *q = t->quantization;
    if (!head && !g_cfg.packA) {
        if (q->type != SYM_INT32 ||
            ((const symInt32QConfig_t *)q->qConfig)->qMaxBits != (uint8_t)g_cfg.bits) {
            fprintf(stderr, "WIRE GATE FAIL: %s is dtype %s, expected SYM_INT32 at %d bits\n", what,
                    quantTypeToString(q->type), g_cfg.bits);
            g_wireGate.fails++;
        }
        return;
    }
    paramGateExpect_t expect = head ? (paramGateExpect_t){.type = FLOAT32} : packedPerTensor();
    char msg[160];
    if (!paramGateCheck(t, &expect, msg, sizeof(msg))) {
        fprintf(stderr, "WIRE GATE FAIL: %s %s\n", what, msg);
        g_wireGate.fails++;
    }
}

/* Observational only: no allocation, no RNG, no tensor mutation (the traced step is the first
 * real training sample; tracedGrads shares its implementation with calculateGradsSequential). */
static void wireGateSink(void *ctx, size_t layerIdx, layerType_t layerType, const char *phase,
                         tensor_t *tensor) {
    (void)ctx;
    (void)layerType;
    char what[48];
    size_t slot;
    if (strcmp(phase, "fwd") == 0 && layerIdx < MODEL_SIZE) {
        slot = layerIdx;
        snprintf(what, sizeof(what), "fwd %s.out", kLayerNames[layerIdx]);
        checkWire(what, tensor, kOutElems[layerIdx], layerIdx == SOFTMAX_IDX);
    } else if (strcmp(phase, "lossgrad") == 0 && layerIdx == MODEL_SIZE) {
        slot = MODEL_SIZE;
        checkWire("lossgrad (softmax.dx)", tensor, kDxElems[SOFTMAX_IDX], true);
    } else if (strcmp(phase, "agrad") == 0 && layerIdx < MODEL_SIZE - 1) {
        slot = MODEL_SIZE + 1 + layerIdx;
        if (layerIdx == LINEAR_IDX) { /* the gradient entering linear is the loss grad */
            checkWire("agrad linear (loss grad)", tensor, kDxElems[SOFTMAX_IDX], true);
        } else {
            snprintf(what, sizeof(what), "agrad %s (= %s.dx)", kLayerNames[layerIdx],
                     kLayerNames[layerIdx + 1]);
            checkWire(what, tensor, kDxElems[layerIdx + 1], false);
        }
    } else {
        fprintf(stderr, "WIRE GATE FAIL: unexpected event %s@%zu\n", phase, layerIdx);
        g_wireGate.fails++;
        return;
    }
    if (g_wireGate.seen[slot]) {
        fprintf(stderr, "WIRE GATE FAIL: duplicate event %s@%zu\n", phase, layerIdx);
        g_wireGate.fails++;
    }
    g_wireGate.seen[slot] = true;
}

/* The calculateGradsFn handed to trainingRun: the first call is traced and gated, every later
 * one is calculateGradsSequential. */
static trainingStats_t *firstStepGatedGrads(const model_t *model, lossConfig_t lossConfig,
                                            reduction_t forwardReduction, tensor_t *input,
                                            tensor_t *label, const trainingCall_t *call) {
    if (g_wireGateDone) {
        return calculateGradsSequential(model, lossConfig, forwardReduction, input, label, call);
    }
    g_wireGateDone = true;
    trainingStats_t *stats = tracedGrads(model, lossConfig, forwardReduction, input, label,
                                         wireGateSink, &g_wireGate, call);
    int missing = 0;
    for (size_t s = 0; s < WIRE_EVENTS; s++) {
        if (!g_wireGate.seen[s]) {
            fprintf(stderr, "WIRE GATE FAIL: missing event slot %zu\n", s);
            missing++;
        }
    }
    if (g_wireGate.fails != 0 || missing != 0) {
        fprintf(stderr, "WIRE GATE FAILED (fails=%d missing=%d of %d events)\n", g_wireGate.fails,
                missing, WIRE_EVENTS);
        exit(2);
    }
    if (g_cfg.packA) {
        fprintf(stdout, "GATES PASS: WIRE wires=%s@%d per-tensor head=FLOAT32 (%d events)\n",
                g_cfg.dtypeStr, g_cfg.bits, WIRE_EVENTS);
    } else {
        fprintf(stdout, "GATES PASS: WIRE wires=SYM_INT32@%d head=FLOAT32 (%d events)\n",
                g_cfg.bits, WIRE_EVENTS);
    }
    fflush(stdout);
    return stats;
}

/* INITIAL_LOSS: the untrained 6-class model is near uniform, so its loss is near ln 6. */
static int initialLossGate(layer_t **model, dataLoader_t *valLoader) {
    /* Without a val split the gate reads train batch 0; the test split stays untouched. */
    dataLoader_t *gateLoader =
        g_cfg.noVal ? dataLoaderInit(getTrainSample, getTrainBatch0Size, 1, NULL, NULL,
                                     /*shuffle*/ false, /*dropLast*/ true)
                    : valLoader;
    const char *gateName = g_cfg.noVal ? "initial_train_batch0" : "initial_val";
    epochStats_t stats =
        evaluationEpochWithMetrics(&MODEL_CHAIN(model, MODEL_SIZE), CROSS_ENTROPY, gateLoader,
                                   inferenceWithLoss, REDUCTION_MEAN, 0);
    if (g_cfg.noVal) {
        freeDataLoader(gateLoader);
    }
    fprintf(stdout, "%s_loss=%.6f %s_acc=%.6f (expected ~%.4f)\n", gateName, (double)stats.loss,
            gateName, (double)stats.accuracy, log(6.0));
    if (!(fabs((double)stats.loss - log(6.0)) < INITIAL_LOSS_TOLERANCE)) {
        fprintf(stderr, "GATE FAIL: initial %s loss %.6f not near ln(6)=%.4f\n",
                g_cfg.noVal ? "train batch 0" : "val", (double)stats.loss, log(6.0));
        return 2;
    }
    fprintf(stdout, "GATES PASS: INITIAL_LOSS %s_loss within %.2f of ln(6)\n", gateName,
            INITIAL_LOSS_TOLERANCE);
    fflush(stdout);
    return 0;
}

/* ---- Log ---------------------------------------------------------------------------------- */

typedef struct groupLogInfo {
    groupShape_t conv1, conv2, conv3, linear;
    size_t overheadBytes;
} groupLogInfo_t;

/* Read off the requantized params, so the log reports what was built. */
static groupLogInfo_t computeGroupLogInfo(layer_t **model) {
    const size_t convIdx[3] = {0, 3, 6};
    groupShape_t shapes[4];
    size_t totalGroups = 0;
    for (size_t k = 0; k < 4; k++) {
        bool isLinear = (k == 3);
        tensor_t *w = isLinear ? model[LINEAR_IDX]->config->linear->weights->param
                               : model[convIdx[k]]->config->conv1d->weights->param;
        tensor_t *b = isLinear ? model[LINEAR_IDX]->config->linear->bias->param
                               : model[convIdx[k]]->config->conv1d->bias->param;
        qShapeView_t wv = viewQShape(w->quantization);
        shapes[k] = (groupShape_t){.numGroups = wv.numGroups, .groupSize = wv.groupSize};
        totalGroups += wv.numGroups + viewQShape(b->quantization).numGroups;
    }
    return (groupLogInfo_t){.conv1 = shapes[0],
                            .conv2 = shapes[1],
                            .conv3 = shapes[2],
                            .linear = shapes[3],
                            .overheadBytes = packedMetadataBytes(g_cfg.dtype, totalGroups)};
}

static FILE *g_logFile = NULL;
static bool g_firstEpoch = true;
static struct timespec g_epochT0;
static optimizer_t *g_optim = NULL;

/* LOG_CODE_MOVEMENT: the previous epoch's snapshot of every packed param byte. */
static uint8_t *g_wsnap = NULL;
static size_t g_wsnapLen = 0;

/* Fraction of packed param storage bytes that changed since the previous call: the dead-zone
 * signal (deterministic rounding freezes codes once updates go below one level; SR keeps them
 * moving). Byte-granular, which answers "did any code in this byte move". -1 on the first call,
 * which has nothing to compare against. */
static double codeMovementFraction(void) {
    size_t total = 0;
    for (size_t i = 0; i < g_optim->sizeStates; i++) {
        tensor_t *w = g_optim->parameter[i]->param;
        total += calcNumberOfBytesForData(w->quantization, calcNumberOfElementsByTensor(w));
    }
    bool firstCall = (g_wsnap == NULL);
    if (firstCall) {
        g_wsnap = reserveMemory(total);
        g_wsnapLen = total;
    }
    size_t changed = 0;
    size_t off = 0;
    for (size_t i = 0; i < g_optim->sizeStates; i++) {
        tensor_t *w = g_optim->parameter[i]->param;
        size_t nb = calcNumberOfBytesForData(w->quantization, calcNumberOfElementsByTensor(w));
        const uint8_t *cur = (const uint8_t *)w->data;
        for (size_t b = 0; b < nb && off + b < g_wsnapLen; b++) {
            if (!firstCall && cur[b] != g_wsnap[off + b]) {
                changed++;
            }
            g_wsnap[off + b] = cur[b];
        }
        off += nb;
    }
    return firstCall ? -1.0 : (double)changed / (double)total;
}

static void epochCallback(epochInfo_t info, epochStats_t evalStats) {
    struct timespec t1;
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double wallS =
        (double)(t1.tv_sec - g_epochT0.tv_sec) + (double)(t1.tv_nsec - g_epochT0.tv_nsec) * 1e-9;

    if (g_logFile != NULL) {
        fprintf(g_logFile, "%s    {\"epoch\": %zu, \"step_losses\": [], \"train_loss\": %.6f, ",
                g_firstEpoch ? "" : ",\n", info.epoch, (double)info.trainLoss);
        /* Keyed on NO_VAL, never on NaN: a diverged run with a val split keeps logging its nan. */
        if (g_cfg.noVal) {
            fprintf(g_logFile, "\"val_loss\": null, \"val_acc\": null, ");
        } else {
            fprintf(g_logFile, "\"val_loss\": %.6f, \"val_acc\": %.6f, ", (double)evalStats.loss,
                    (double)evalStats.accuracy);
        }
        fprintf(g_logFile, "\"wall_s\": %.4f, \"lr\": %.8f", wallS,
                (double)optimizerFunctions[g_optim->type].getLr(g_optim));
        if (g_cfg.trackMovement) {
            fprintf(g_logFile, ", \"codes_changed_frac\": %.6f", codeMovementFraction());
        }
        fprintf(g_logFile, "}");
        fflush(g_logFile);
    }
    g_firstEpoch = false;

    if (g_cfg.noVal) {
        fprintf(stdout, "epoch %zu: train_loss=%.4f wall_s=%.2f\n", info.epoch,
                (double)info.trainLoss, wallS);
    } else {
        fprintf(stdout, "epoch %zu: train_loss=%.4f val_loss=%.4f val_acc=%.4f wall_s=%.2f\n",
                info.epoch, (double)info.trainLoss, (double)evalStats.loss,
                (double)evalStats.accuracy, wallS);
    }
    fflush(stdout);
    clock_gettime(CLOCK_MONOTONIC, &g_epochT0);
}

static void writeLogHeader(const groupLogInfo_t *gi, size_t trainRows, size_t stepsPerEpoch,
                           size_t testRows) {
    g_logFile = fopen(g_cfg.logPath, "w");
    if (g_logFile == NULL) {
        fprintf(stderr, "ERROR: LOG_PATH=%s: cannot open for writing: %s\n", g_cfg.logPath,
                strerror(errno));
        exit(1);
    }
    fprintf(g_logFile,
            "{\n  \"impl\": \"c-sym-packed\", \"example\": \"har_classifier\",\n"
            "  \"config\": {\"pack_dtype\": \"%s\", \"sym_bits\": %d, \"group_mode\": \"channel\", "
            "\"pack_a\": %d, \"pack_g\": %d, \"pack_s\": %d, \"sym_rounding\": \"%s\", "
            "\"epochs\": %d, \"seed\": %u, \"lr\": %.6f, \"momentum\": %.6f, \"batch\": %d, "
            "\"micro_batch\": %d, \"reshuffle\": 0, \"lr_schedule\": \"none\", "
            "\"train_rows\": %zu, \"steps_per_epoch\": %zu, \"test_rows\": %zu, \"no_val\": %d, "
            "\"groups_resolved\": {\"conv1\": [%zu, %zu], \"conv2\": [%zu, %zu], "
            "\"conv3\": [%zu, %zu], \"linear\": [%zu, %zu]}, "
            "\"group_overhead_b\": %zu",
            g_cfg.dtypeStr, g_cfg.bits, g_cfg.packA, g_cfg.packG, g_cfg.packS, g_cfg.roundingStr,
            g_cfg.epochs, g_cfg.seed, (double)g_cfg.lr, (double)g_cfg.momentum, BATCH, MICRO_BATCH,
            trainRows, stepsPerEpoch, testRows, g_cfg.noVal ? 1 : 0, gi->conv1.numGroups,
            gi->conv1.groupSize, gi->conv2.numGroups, gi->conv2.groupSize, gi->conv3.numGroups,
            gi->conv3.groupSize, gi->linear.numGroups, gi->linear.groupSize, gi->overheadBytes);
    if (g_cfg.mfoldSet) {
        fprintf(g_logFile, ", \"mfold\": \"%s\"", harMomentumFoldName(g_cfg.mfold));
    }
    fprintf(g_logFile, "},\n  \"epochs\": [\n");
    fflush(g_logFile);
}

/* ---- Memory report ------------------------------------------------------------------------ */

#ifdef ODT_MEM_PROFILE
static size_t gradMetadataBytes(const optimizer_t *o) {
    size_t bytes = 0;
    for (size_t i = 0; i < o->sizeStates; i++) {
        const quantization_t *q = o->parameter[i]->grad->quantization;
        if (q->type != FLOAT32) {
            bytes += packedMetadataBytes(q->type, viewQShape(q).numGroups);
        }
    }
    return bytes;
}

static size_t stateMetadataBytes(const optimizer_t *o) {
    if (o->states == NULL) {
        return 0;
    }
    size_t bytes = 0;
    for (size_t i = 0; i < o->sizeStates; i++) {
        for (size_t j = 0; j < o->states[i]->statesPerParameter; j++) {
            const quantization_t *q = o->states[i]->stateBuffers[j]->quantization;
            if (q->type != FLOAT32) {
                bytes += packedMetadataBytes(q->type, viewQShape(q).numGroups);
            }
        }
    }
    return bytes;
}

/* PACK_A=1 only: every wire packed per tensor except the FLOAT32 head (softmax.out and the loss
 * grad in dx slot 11); conv1 produces no dx. PACK_A=0 passes NULL profiles: a SYM_INT32 wire
 * holds 4 B per element like FLOAT32 and carries no packed metadata. */
static void fillWireProfiles(harWireProfile_t out[HAR_NUM_LAYERS],
                             harWireProfile_t dx[HAR_NUM_LAYERS]) {
    const harWireProfile_t packed = {
        .present = true, .type = g_cfg.dtype, .bits = (uint8_t)g_cfg.bits, .numGroups = 1};
    const harWireProfile_t head = {.present = true, .type = FLOAT32, .bits = 32, .numGroups = 0};
    for (size_t i = 0; i < MODEL_SIZE; i++) {
        out[i] = (i == SOFTMAX_IDX) ? head : packed;
        if (kDxElems[i] == 0) {
            dx[i] = (harWireProfile_t){.present = false};
        } else {
            dx[i] = (i == SOFTMAX_IDX) ? head : packed;
        }
    }
}
#endif /* ODT_MEM_PROFILE */

int main(void) {
    parseConfig();

#ifdef ODT_MEM_PROFILE
    /* Before the first allocation, so dataset_b counts from zero. */
    memProfileReset();
#endif

    buildTemplates();
    initDataSets();

#ifdef ODT_MEM_PROFILE
    size_t markDataset = memProfileMark();
#endif

    /* After the data load: the split sizes are part of the machine-read line. */
    const size_t trainRows = getTrainSize();
    const size_t stepsPerEpoch = trainRows / BATCH; /* dropLast */
    const size_t testRows = getTestSize();
    fprintf(stdout,
            "CONFIG pack_dtype=%s sym_bits=%d group_mode=%s pack_a=%d pack_g=%d pack_s=%d "
            "sym_rounding=%s epochs=%d seed=%u lr=%.6f momentum=%.6f train_rows=%zu "
            "steps_per_epoch=%zu test_rows=%zu",
            g_cfg.dtypeStr, g_cfg.bits, "channel", g_cfg.packA, g_cfg.packG, g_cfg.packS,
            g_cfg.roundingStr, g_cfg.epochs, g_cfg.seed, (double)g_cfg.lr, (double)g_cfg.momentum,
            trainRows, stepsPerEpoch, testRows);
    if (g_cfg.mfoldSet) {
        fprintf(stdout, " mfold=%s", harMomentumFoldName(g_cfg.mfold));
    }
    fprintf(stdout, "\n"); /* keys set only by an optional knob go before this newline */
    fflush(stdout);

    layer_t *model[MODEL_SIZE];
    trainingRng_t rng;
    trainingRngInit(&rng, g_cfg.seed);
#ifdef ODT_MEM_PROFILE
    size_t markBeforeModel = memProfileMark();
#endif
    buildModel(model, &rng);
    requantizeParams(model);
#ifdef ODT_MEM_PROFILE
    size_t markAfterModel = memProfileMark();
#endif
    if (tensorGate(model, false) != 0 || tensorGate(model, true) != 0) {
        return 2;
    }

    dataLoader_t *trainLoader = dataLoaderInit(getTrainSample, getTrainSize, BATCH, NULL, NULL,
                                               /*shuffle*/ true, /*dropLast*/ true);
    dataLoader_t *valLoader = g_cfg.noVal ? NULL
                                          : dataLoaderInit(getValSample, getValSize, 1, NULL, NULL,
                                                           /*shuffle*/ false, /*dropLast*/ true);
    dataLoader_t *testLoader = dataLoaderInit(getTestSample, getTestSize, 1, NULL, NULL,
                                              /*shuffle*/ false, /*dropLast*/ true);
    if (initialLossGate(model, valLoader) != 0) {
        return 2;
    }

#ifdef ODT_MEM_PROFILE
    size_t markBeforeOpt = memProfileMark();
#endif
    quantization_t *momentumQ =
        g_cfg.packS ? packedTemplate(g_cfg.rounding) : quantizationInitFloat();
    optimizer_t *sgd = sgdMCreateOptim(
        g_cfg.lr, g_cfg.momentum, /*weightDecay*/ 0.0f, &MODEL_CHAIN(model, MODEL_SIZE), momentumQ,
        (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});
    freeQuantization(momentumQ);
    /* Inside the optimizer's memory window, so optstate_b excludes the freed state. */
    size_t foldFreedBytes = g_cfg.mfoldSet ? optimizerSetMomentumFold(sgd, g_cfg.mfold) : 0;
    /* One call covers the param and the momentum-state write-backs. */
    optimizerSetWriteBackRounding(sgd, g_cfg.rounding);
#ifdef ODT_MEM_PROFILE
    size_t markAfterOpt = memProfileMark();
#endif
    if (g_cfg.mfoldSet) {
        fprintf(stdout, "MFOLD=%s freed_state_bytes=%zu\n", harMomentumFoldName(g_cfg.mfold),
                foldFreedBytes);
    }
    if (stateGate(sgd) != 0) {
        return 2;
    }
    g_optim = sgd;

    groupLogInfo_t groupInfo = computeGroupLogInfo(model);
    if (g_cfg.logPath != NULL) {
        writeLogHeader(&groupInfo, trainRows, stepsPerEpoch, testRows);
    }

    clock_gettime(CLOCK_MONOTONIC, &g_epochT0);
    trainingRunResult_t result = trainingRun(
        &MODEL_CHAIN(model, MODEL_SIZE),
        (lossConfig_t){
            .funcType = CROSS_ENTROPY, .backwardReduction = REDUCTION_MEAN, .classWeights = NULL},
        trainLoader, valLoader, sgd, g_cfg.epochs, firstStepGatedGrads, inferenceWithLoss,
        &(trainingRunOptions_t){
            .callback = epochCallback, .rng = &rng, .stopOnNonFiniteLoss = true});

    epochStats_t testStats =
        evaluationEpochWithMetrics(&MODEL_CHAIN(model, MODEL_SIZE), CROSS_ENTROPY, testLoader,
                                   inferenceWithLoss, REDUCTION_MEAN, 0);
    fprintf(stdout, "FINAL test_loss=%.4f test_acc=%.4f\n", (double)testStats.loss,
            (double)testStats.accuracy);
    fflush(stdout);
    const bool nonFinite = result.stoppedOnNonFiniteLoss || !isfinite(testStats.loss);

#ifdef ODT_MEM_PROFILE
    /* The stack probe runs one real training step on the trained model, after every output the
     * run reports. A diverged model's step can stop inside the library (exit 1, cut log), so a
     * diverged run skips the probe and keeps the rest of the report. */
    memReport_t report = {0};
    report.sym_bits = g_cfg.bits;
    report.storage_dtype = g_cfg.dtypeStr;
    report.dataset_b = markDataset;
    report.params_grads_b = markAfterModel - markBeforeModel;
    report.optstate_b = markAfterOpt - markBeforeOpt;
    report.params_b = memInstrumentParamBytes(sgd);
    report.grads_b = memInstrumentGradBytes(sgd);
    report.optstate_analytic_b = memInstrumentOptStateBytes(sgd);
    report.io_b = memInstrumentHarIoBytes(MICRO_BATCH);
    report.pool_backward_b = memInstrumentPoolBackwardBytes(&MODEL_CHAIN(model, MODEL_SIZE));
    harWireProfile_t outProf[HAR_NUM_LAYERS];
    harWireProfile_t dxProf[HAR_NUM_LAYERS];
    fillWireProfiles(outProf, dxProf);
    const harWireProfile_t *out = g_cfg.packA ? outProf : NULL;
    const harWireProfile_t *dx = g_cfg.packA ? dxProf : NULL;
    report.activations_b = memInstrumentHarActivationBytes(MICRO_BATCH, out);
    report.dx_peak_b = memInstrumentHarDxPeakBytes(MICRO_BATCH, dx);
    report.wire_overhead_b = memInstrumentHarWireOverheadBytes(MICRO_BATCH, out, dx);
    report.group_overhead_b = groupInfo.overheadBytes;
    report.grad_overhead_b = gradMetadataBytes(sgd);
    report.optstate_overhead_b = stateMetadataBytes(sgd);

    if (nonFinite) {
        report.stackProbeSkipped = true;
    } else {
        sample_t *stepSample = getTrainSample(0);
        memStepCtx_t stepCtx = {
            .model = MODEL_CHAIN(model, MODEL_SIZE),
            .lossConfig = (lossConfig_t){.funcType = CROSS_ENTROPY,
                                         .backwardReduction = REDUCTION_MEAN,
                                         .classWeights = NULL},
            .input = stepSample->item,
            .label = stepSample->label,
            .optim = sgd,
            .call = &(trainingCall_t){.rng = &rng},
        };
        report.stack_peak_b = memInstrumentStackPeakBytes(&stepCtx, 1u << 20);
        freeSample(stepSample);
    }

    report.heap_peak_b = memProfilePeakBytes();
    report.rss_peak_kb = memProfileRssPeakKb();
    memInstrumentFinalize(&report);
    memInstrumentPrintReconciliation(&report);
#endif

    if (g_logFile != NULL) {
        fprintf(g_logFile,
                "\n  ],\n  \"final\": {\"test_loss\": %.6f, \"test_acc\": %.6f, "
                "\"test_auc\": null}",
                (double)testStats.loss, (double)testStats.accuracy);
#ifdef ODT_MEM_PROFILE
        fprintf(g_logFile, ",\n  \"memory\": ");
        memInstrumentEmitJson(g_logFile, &report);
#endif
        fprintf(g_logFile, "\n}\n");
        fclose(g_logFile);
    }

    if (nonFinite) {
        /* epochsCompleted counts the epoch that stopped the run. */
        size_t epoch = result.epochsCompleted > 0 ? result.epochsCompleted - 1 : 0;
        fprintf(stderr, "ERROR: non-finite loss at epoch %zu%s\n", epoch,
                result.stoppedOnNonFiniteLoss ? "" : " (test loss)");
        return 3;
    }
    return 0;
}
