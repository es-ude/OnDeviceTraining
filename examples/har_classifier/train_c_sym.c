#define SOURCE_FILE "har_classifier_train_c_sym"

/* SPIKE — SYM-quantized-WEIGHTS HAR conv classifier (de-risking a config the
 * framework has never run: trainable params stored as packed sub-byte SYM).
 *
 * Config:
 *   - weight storage + bias storage = packed SYM@SYM_BITS (the sub-byte `SYM`
 *     dtype, NOT the SYM_INT32 int32 container). Factories can only init
 *     FLOAT32-native param storage (#270 requireFloat32 gate), so the params
 *     are built FLOAT32/Kaiming and requantized in place to SYM@SYM_BITS after
 *     construction (requantizeTensorInPlace — the mixed_width_mlp dance,
 *     retargeted from SYM_INT32 to packed SYM).
 *   - conv/linear forward compute = ARITH_SYM_INT32: the executeOp prologue
 *     converts each operand to the SYM_INT32 arithmetic form. For the packed
 *     SYM weight/bias that is conversionMatrix[SYM][SYM_INT32]
 *     (convertSymTensorToSymInt32Tensor); for the FLOAT32 activation wire it is
 *     convertFloatTensorToSymInt32Tensor. Restored to FLOAT32 at the producer
 *     (outputQ) by the OUT_WRITE epilogue.
 *   - backward compute (weightGradMath/biasGradMath/propLossMath) FLOAT32 by
 *     default; SYM_BWD=1 switches all three to ARITH_SYM_INT32 (integer
 *     dW/db/dx), independent of SYM_WIRES. Grad storage stays FLOAT32 either
 *     way (weightGradStorage/biasGradStorage left NULL = per-layer FLOAT32
 *     default). No sub-byte packing on the grad side here.
 *   - all activation + dx wires FLOAT32 (SYM_WIRES=1: SYM_INT32).
 *   - optimizer: SGD-M, routed through executeOp like every other op (#284) --
 *     per-target dtype dispatch is a funnel property, not an optimizer-level
 *     switch: the prologue converts operands to the update arithmetic and the
 *     OUT_WRITE epilogue requants rawOut into each TARGET tensor's own dtype,
 *     so the packed-SYM weight round-trips SYM->FLOAT32->SYM every step.
 *     Update arithmetic itself = FLOAT32 via the `updateMath` knob (fail-fast
 *     on anything else, #310); write-back rounding is OPTIMIZER-owned (#279):
 *     the factory defaults to seeded SR_HALF_AWAY, `SYM_ROUNDING=det` opts
 *     out to deterministic HALF_AWAY (`SYM_ROUNDING=half_even` to HALF_EVEN)
 *     via optimizerSetWriteBackRounding.
 *     Param storage qConfigs stay HALF_AWAY (deterministic init encode +
 *     serialization truth).
 *
 * SYM_BITS / SYM_WIRES / SYM_BWD / SEED / LR / MOMENTUM / EPOCHS / LOG_PATH
 * / NO_VAL / HAR_DATA_DIR (har_env.h) are env-overridable. MFOLD (har_env.h)
 * accepts only `off`: this trainer keeps its FLOAT32 momentum state, so
 * MFOLD=b stops the run instead of training unfolded. */

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#include "ArithmeticType.h"
#include "CalculateGradsSequential.h"
#include "Common.h"
#include "Conv1d.h"
#include "Conv1dApi.h"
#include "DataLoader.h"
#include "DataLoaderApi.h"
#include "Deserialize.h"
#include "FlattenApi.h"
#include "InferenceApi.h"
#include "Layer.h"
#include "LayerCommon.h"
#include "LayerQuant.h"
#include "Linear.h"
#include "LinearApi.h"
#include "LossFunction.h"
#include "LrScheduler.h"
#include "NPYLoaderApi.h"
#include "Optimizer.h"
#include "Pool1dApi.h"
#include "Quantization.h"
#include "QuantizationApi.h"
#include "RNG.h"
#include "ReluApi.h"
#include "Rounding.h"
#include "Serialize.h"
#include "SgdApi.h"
#include "SoftmaxApi.h"
#include "StateDictApi.h"
#include "StorageApi.h"
#include "Tensor.h"
#include "TensorApi.h"
#include "TensorConversion.h"
#include "TraceApi.h"
#include "TrainingLoopApi.h"

#include "har_env.h"
#include "mem_instrument.h"
#include "param_gate.h"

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

/* 3 x (Conv1d + ReLU + Pool) + Flatten + Linear + Softmax = 12 layers */
#define MODEL_SIZE 12

static dataset_t g_trainDataset;
static dataset_t g_valDataset;
static dataset_t g_testDataset;

/* Runtime config (env-overridable). */
static float g_lr = 0.01f;
static float g_momentum = 0.9f;
static int g_epochs = 50;
static unsigned g_seed = 1;
static int g_symBits = 12;
static int g_symWires = 0;          /* SYM_WIRES=1 -> full-SYM wires (#206 acceptance) */
static int g_symBwd = 0;            /* SYM_BWD=1 -> SYM_INT32 dW/db/dx math, any wires */
static int g_useCosine = 0;         /* LR_SCHEDULE=cosine */
static float g_lrMin = 0.0f;        /* LR_MIN (cosine floor) */
static optimizer_t *g_optim = NULL; /* for per-epoch LR logging in epochCallback */
static bool g_noVal = false;        /* NO_VAL: no val split, no per-epoch evaluation */
static bool g_mfoldSet = false;     /* MFOLD=off given: echoed, changes nothing */

/* Group-quant PR5 axis (#300): GROUP_MODE/GROUP_SIZE/WEIGHT_DTYPE env knobs.
 * groupModeSweep_t / groupShape_t / qShapeView_t and the shape helpers live
 * in examples/_shared/param_gate.h (#417) so the BFP trainer shares them. */
typedef enum weightDtypeSweep { WEIGHT_DTYPE_SYM, WEIGHT_DTYPE_ASYM } weightDtypeSweep_t;

static groupModeSweep_t g_groupMode = GROUP_MODE_TENSOR;    /* GROUP_MODE=tensor|channel|size */
static int g_groupSize = 0;                                 /* GROUP_SIZE (mode=size only) */
static weightDtypeSweep_t g_weightDtype = WEIGHT_DTYPE_SYM; /* WEIGHT_DTYPE=sym|asym */

static float envFloat(const char *name, float dflt) {
    const char *v = getenv(name);
    return (v != NULL && v[0] != '\0') ? strtof(v, NULL) : dflt;
}
static int envInt(const char *name, int dflt) {
    const char *v = getenv(name);
    return (v != NULL && v[0] != '\0') ? (int)strtol(v, NULL, 10) : dflt;
}

/* Builds a fresh weight-quantization template matching the resolved group
 * shape: per-tensor (numGroups==1) uses the plain quantizationInitSym/Asym,
 * grouped uses the *Grouped variant. Caller owns the returned template and
 * must freeQuantization it after the one requantizeTensorInPlace call it is
 * built for (requantizeTensorInPlace clones via getQLike; caller keeps
 * ownership of the original). */
static quantization_t *buildWeightQuant(groupShape_t gs, bool isAsym) {
    if (gs.numGroups == 1) {
        return isAsym ? quantizationInitAsym((uint8_t)g_symBits, HALF_AWAY)
                      : quantizationInitSym((uint8_t)g_symBits, HALF_AWAY);
    }
    return isAsym ? quantizationInitAsymGrouped((uint8_t)g_symBits, HALF_AWAY, gs.numGroups,
                                                gs.groupSize)
                  : quantizationInitSymGrouped((uint8_t)g_symBits, HALF_AWAY, gs.numGroups,
                                               gs.groupSize);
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

/* Under NO_VAL the val files are never opened and g_valDataset stays empty. */
static void initDataSets(void) {
    char path[1024];
    harSplitPath(path, sizeof(path), "train", "x");
    tensorArray_t *trainItems = npyLoad(path);
    harSplitPath(path, sizeof(path), "train", "y");
    tensorArray_t *trainLabelsRaw = npyLoad(path);
    g_trainDataset.items = trainItems;
    harRequireSplit(trainItems, trainLabelsRaw, NUM_CLASSES, "train");
    g_trainDataset.labels = buildOneHotLabels(trainLabelsRaw);

    if (!g_noVal) {
        harSplitPath(path, sizeof(path), "val", "x");
        tensorArray_t *valItems = npyLoad(path);
        harSplitPath(path, sizeof(path), "val", "y");
        tensorArray_t *valLabelsRaw = npyLoad(path);
        g_valDataset.items = valItems;
        harRequireSplit(valItems, valLabelsRaw, NUM_CLASSES, "val");
        g_valDataset.labels = buildOneHotLabels(valLabelsRaw);
    }

    harSplitPath(path, sizeof(path), "test", "x");
    tensorArray_t *testItems = npyLoad(path);
    harSplitPath(path, sizeof(path), "test", "y");
    tensorArray_t *testLabelsRaw = npyLoad(path);
    g_testDataset.items = testItems;
    harRequireSplit(testItems, testLabelsRaw, NUM_CLASSES, "test");
    g_testDataset.labels = buildOneHotLabels(testLabelsRaw);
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

/* Shared quantization templates (borrowed by every layer for the whole run). */
typedef struct symQuant {
    quantization_t *floatQ;   /* FLOAT32 wire + temp weight/bias init storage */
    quantization_t *symWireQ; /* SYM_INT32 int12 wires (SYM_WIRES=1, #206) */
} symQuant_t;

/* SYM layerQuant for conv/linear: SYM_INT32 forward compute, FLOAT32 grad
 * storage (weightGradStorage/biasGradStorage NULL => per-layer FLOAT32
 * default). Wires are FLOAT32 by default; SYM_WIRES=1
 * switches the activation + dx wires to SYM_INT32 and the dx COMPUTE to the
 * native SYM arms. SYM_BWD=1 switches the dW/db/dx COMPUTE to SYM_INT32 under
 * either wire setting (FLOAT32 wire operands are staged to SYM_INT32 by the
 * executeOp prologue). Param grads are STORED FLOAT32 in every combination
 * (#261). weightStorage/biasStorage are FLOAT32 during construction (factory
 * only inits FLOAT32-native param storage, #270); main() requantizes them to
 * packed SYM@SYM_BITS post-build. */
static layerQuant_t symLayerQuant(symQuant_t *sq) {
    const arithmetic_t symMath = {ARITH_SYM_INT32, HALF_AWAY};
    const arithmetic_t floatMath = {ARITH_FLOAT32, HALF_AWAY};
    quantization_t *wireQ = g_symWires ? sq->symWireQ : sq->floatQ;
    return (layerQuant_t){
        .forwardMath = symMath,
        .weightGradMath = g_symBwd ? symMath : floatMath,
        .biasGradMath = g_symBwd ? symMath : floatMath,
        .propLossMath = (g_symWires || g_symBwd) ? symMath : floatMath,
        .outputQ = wireQ,
        .propLossQ = wireQ,
        .weightStorage = sq->floatQ, /* temp; requantized to SYM@SYM_BITS post-build */
        .biasStorage = sq->floatQ,   /* temp; requantized to SYM@SYM_BITS post-build */
        .weightGradStorage = NULL,   /* FLOAT32 grad default */
        .biasGradStorage = NULL,     /* FLOAT32 grad default */
        /* FLOAT32 grad target: accumulateOut adds in float regardless of mode,
         * but the factory still requires a valid ACC value (executeOpValidateAccMode
         * rejects the OUT_WRITE==0 zero-init). */
        .weightGradAccMode = OUT_ACC_DYNAMIC_RESCALE,
        .biasGradAccMode = OUT_ACC_DYNAMIC_RESCALE,
    };
}

static void buildModel(layer_t **model, symQuant_t *sq, layerQuant_t *lqNontrain,
                       const trainingRng_t *rng) {
    layerQuant_t lqSym = symLayerQuant(sq);
    const rngKey_t initKey0 = trainingRngInitKey(rng, 0);
    const rngKey_t initKey3 = trainingRngInitKey(rng, 3);
    const rngKey_t initKey6 = trainingRngInitKey(rng, 6);
    const rngKey_t initKey10 = trainingRngInitKey(rng, 10);

    /* Block 1: Conv1d(9->16, K=7, SAME), ReLU, MaxPool(K=2, S=2). */
    model[0] = conv1dLayerInit(&(conv1dInit_t){.inChannels = IN_CHANNELS,
                                               .outChannels = C1_OUT,
                                               .kernelSize = C1_K,
                                               .padding = SAME,
                                               .weightInit.key = &initKey0},
                               &lqSym);
    model[1] = reluLayerInit(lqNontrain);
    model[2] = maxPool1dLayerInit(
        &(maxPool1dInit_t){
            .kernelSize = 2, .stride = 2, .inputChannels = C1_OUT, .inputLength = LEN_INPUT},
        lqNontrain);

    /* Block 2 */
    model[3] = conv1dLayerInit(&(conv1dInit_t){.inChannels = C1_OUT,
                                               .outChannels = C2_OUT,
                                               .kernelSize = C2_K,
                                               .padding = SAME,
                                               .weightInit.key = &initKey3},
                               &lqSym);
    model[4] = reluLayerInit(lqNontrain);
    model[5] = maxPool1dLayerInit(
        &(maxPool1dInit_t){
            .kernelSize = 2, .stride = 2, .inputChannels = C2_OUT, .inputLength = LEN_INPUT / 2},
        lqNontrain);

    /* Block 3 */
    model[6] = conv1dLayerInit(&(conv1dInit_t){.inChannels = C2_OUT,
                                               .outChannels = C3_OUT,
                                               .kernelSize = C3_K,
                                               .padding = SAME,
                                               .weightInit.key = &initKey6},
                               &lqSym);
    model[7] = reluLayerInit(lqNontrain);
    model[8] = avgPool1dLayerInit(
        &(avgPool1dInit_t){.kernelSize = LEN_INPUT / 4, .stride = LEN_INPUT / 4}, lqNontrain);

    /* Head */
    model[9] = flattenLayerInit();
    model[10] = linearLayerInit(&(linearInit_t){.inFeatures = C3_OUT,
                                                .outFeatures = NUM_CLASSES,
                                                .weightInit.key = &initKey10},
                                &lqSym);
    model[11] = softmaxLayerInit(lqNontrain);
}

/* Requantize weights -> per-layer SYM/ASYM (grouped per GROUP_MODE) and bias
 * -> per-tensor SYM/ASYM (SAME dtype as the weights, but a SEPARATE template:
 * a grouped weight template has the wrong element count for the bias tensor)
 * for the 4 trainable layers. Weight groups are resolved from each tensor's
 * OWN shape (N = element count, outCh = dim-0 size) via resolveGroupShape --
 * see the HAR table on that function. Grad tensors are untouched (FLOAT32,
 * from the NULL grad knob at construction). Every weight template is a
 * throwaway built for exactly one requantizeTensorInPlace call (which
 * deep-clones it; caller keeps ownership) and is freed immediately after;
 * the bias template is shared across all 4 biases (identical dtype/bits/
 * per-tensor shape for every layer) and freed once at the end. */
static void requantizeParamsToSym(layer_t **model) {
    bool isAsym = (g_weightDtype == WEIGHT_DTYPE_ASYM);
    quantization_t *biasQ = isAsym ? quantizationInitAsym((uint8_t)g_symBits, HALF_AWAY)
                                   : quantizationInitSym((uint8_t)g_symBits, HALF_AWAY);

    const size_t convIdx[3] = {0, 3, 6};
    for (size_t k = 0; k < 3; k++) {
        conv1dConfig_t *cfg = model[convIdx[k]]->config->conv1d;
        tensor_t *w = cfg->weights->param;
        groupShape_t gs = resolveGroupShape(calcNumberOfElementsByTensor(w),
                                            w->shape->dimensions[0], g_groupMode, g_groupSize);
        quantization_t *weightQ = buildWeightQuant(gs, isAsym);
        requantizeTensorInPlace(w, weightQ);
        freeQuantization(weightQ);
        if (cfg->bias != NULL) {
            requantizeTensorInPlace(cfg->bias->param, biasQ);
        }
    }

    linearConfig_t *fc = model[10]->config->linear;
    tensor_t *lw = fc->weights->param;
    groupShape_t linGs = resolveGroupShape(calcNumberOfElementsByTensor(lw),
                                           lw->shape->dimensions[0], g_groupMode, g_groupSize);
    quantization_t *linWeightQ = buildWeightQuant(linGs, isAsym);
    requantizeTensorInPlace(lw, linWeightQ);
    freeQuantization(linWeightQ);
    requantizeTensorInPlace(fc->bias->param, biasQ);

    freeQuantization(biasQ);
}

/* Group-quant PR5 (#300) Part A -- ODTS round-trip demo skeleton builder.
 * ALWAYS builds PER-TENSOR (numGroups=1) weight templates, regardless of this
 * run's own GROUP_MODE: the point of the demo is exercising
 * deserializeQConfig's realloc-on-numGroups-mismatch relax (Deserialize.c,
 * group-quant PR2/PR4 Task 5) on a REAL model -- a file written by a GROUPED
 * run must load cleanly into a per-tensor reader, reallocating its scales[]
 * (and, for ASYM, zeroPoints[]) to the file's shape. dtype (SYM vs ASYM) DOES
 * still have to match the run's WEIGHT_DTYPE: deserializeQuantization
 * fail-fasts on a dtype mismatch (#316) before any group-shape reconciliation
 * happens. Mirrors requantizeParamsToSym's structure exactly, minus the
 * resolveGroupShape call (gs is the {1,0} per-tensor sentinel unconditionally
 * for every weight tensor, biases are per-tensor already). */
static void requantizeParamsToPerTensorSym(layer_t **model) {
    bool isAsym = (g_weightDtype == WEIGHT_DTYPE_ASYM);
    groupShape_t perTensor = {.numGroups = 1, .groupSize = 0};
    quantization_t *biasQ = isAsym ? quantizationInitAsym((uint8_t)g_symBits, HALF_AWAY)
                                   : quantizationInitSym((uint8_t)g_symBits, HALF_AWAY);

    const size_t convIdx[3] = {0, 3, 6};
    for (size_t k = 0; k < 3; k++) {
        conv1dConfig_t *cfg = model[convIdx[k]]->config->conv1d;
        quantization_t *weightQ = buildWeightQuant(perTensor, isAsym);
        requantizeTensorInPlace(cfg->weights->param, weightQ);
        freeQuantization(weightQ);
        if (cfg->bias != NULL) {
            requantizeTensorInPlace(cfg->bias->param, biasQ);
        }
    }

    linearConfig_t *fc = model[10]->config->linear;
    quantization_t *linWeightQ = buildWeightQuant(perTensor, isAsym);
    requantizeTensorInPlace(fc->weights->param, linWeightQ);
    freeQuantization(linWeightQ);
    requantizeTensorInPlace(fc->bias->param, biasQ);

    freeQuantization(biasQ);
}

/* ---- Gates -------------------------------------------------------------- */

typedef struct paramGateCtx {
    bool isGrad;
    int expectBits;
    int count;
    int fails;
} paramGateCtx_t;

/* PARAM gate: every trainable weight/bias tensor is packed SYM-or-ASYM (per
 * WEIGHT_DTYPE) @SYM_BITS, in the group SHAPE GROUP_MODE/GROUP_SIZE should
 * have produced for that specific tensor (weights: resolveGroupShape on the
 * tensor's own N/outCh; biases: always per-tensor {1,0}) -- an independent
 * recheck of what requantizeParamsToSym built, via the same shared helper.
 * GRAD gate: every trainable grad tensor is FLOAT32 (the NULL grad-knob
 * default). The per-tensor check itself is examples/_shared/param_gate.c
 * (#417); this sink only filters, counts and reports. */
static void paramGateSink(void *ctxVoid, size_t layerIdx, layerType_t layerType, const char *phase,
                          tensor_t *tensor) {
    if (layerType != LINEAR && layerType != CONV1D) {
        return;
    }
    paramGateCtx_t *ctx = ctxVoid;

    paramGateExpect_t expect;
    if (ctx->isGrad) {
        expect = (paramGateExpect_t){.type = FLOAT32};
    } else {
        bool isBias = strstr(phase, ".bias") != NULL;
        groupShape_t shape;
        if (isBias) {
            shape = (groupShape_t){.numGroups = 1, .groupSize = 0};
        } else {
            size_t N = calcNumberOfElementsByTensor(tensor);
            size_t outCh = tensor->shape->dimensions[0];
            shape = resolveGroupShape(N, outCh, g_groupMode, g_groupSize);
        }
        expect = (paramGateExpect_t){.type = (g_weightDtype == WEIGHT_DTYPE_ASYM) ? ASYM : SYM,
                                     .bits = (uint8_t)ctx->expectBits,
                                     .shape = shape};
    }

    char msg[160];
    if (!paramGateCheck(tensor, &expect, msg, sizeof(msg))) {
        fprintf(stderr, "GATE FAIL: layer %zu %s %s\n", layerIdx, phase, msg);
        ctx->fails++;
        return;
    }
    ctx->count++;
}

typedef struct groupLogInfo {
    groupShape_t conv1, conv2, conv3, linear;
    size_t overheadBytes;
} groupLogInfo_t;

/* Reads the ACTUAL post-requantize group shape off each of the 8 trainable
 * param tensors -- single source of truth, no separate bookkeeping to drift
 * from what requantizeParamsToSym actually built -- for the log's
 * "groups_resolved" (the 4 weight tensors) and "group_overhead_b" (all 8:
 * weights AND biases, since even a per-tensor {1,0} tensor carries one float
 * scale [+ one uint16 zero-point if ASYM] of metadata; honest
 * accuracy-per-byte accounting requires it). */
static groupLogInfo_t computeGroupLogInfo(layer_t **model, bool isAsym) {
    size_t bytesPerGroup = sizeof(float) + (isAsym ? sizeof(uint16_t) : 0);
    const size_t convIdx[3] = {0, 3, 6};
    groupShape_t convShapes[3];
    size_t totalGroups = 0;

    for (size_t k = 0; k < 3; k++) {
        conv1dConfig_t *cfg = model[convIdx[k]]->config->conv1d;
        qShapeView_t wv = viewQShape(cfg->weights->param->quantization);
        convShapes[k] = (groupShape_t){.numGroups = wv.numGroups, .groupSize = wv.groupSize};
        totalGroups += wv.numGroups;
        if (cfg->bias != NULL) {
            totalGroups += viewQShape(cfg->bias->param->quantization).numGroups;
        }
    }

    linearConfig_t *fc = model[10]->config->linear;
    qShapeView_t lwv = viewQShape(fc->weights->param->quantization);
    groupShape_t linearShape = {.numGroups = lwv.numGroups, .groupSize = lwv.groupSize};
    totalGroups += lwv.numGroups;
    totalGroups += viewQShape(fc->bias->param->quantization).numGroups;

    return (groupLogInfo_t){
        .conv1 = convShapes[0],
        .conv2 = convShapes[1],
        .conv3 = convShapes[2],
        .linear = linearShape,
        .overheadBytes = totalGroups * bytesPerGroup,
    };
}

static FILE *g_log_file = NULL;
static int g_first_epoch = 1;
static struct timespec g_epoch_t0;
static float g_firstTrainLoss = -1.0f;
static float g_lastTrainLoss = -1.0f;

/* #279 code-movement instrumentation (opt-in via LOG_CODE_MOVEMENT, off by
 * default so the mem study / bit-parity runs are untouched). */
static int g_trackMovement = 0;
static uint8_t *g_wsnap = NULL; /* previous-epoch snapshot of all packed-SYM param bytes */
static size_t g_wsnapLen = 0;

/* Fraction of trainable packed-SYM param STORAGE bytes that changed since the
 * previous epoch. This is the direct #279 dead-zone signal: HALF_AWAY freezes
 * the codes once the FLOAT32 grad step goes sub-ULP (-> collapses to 0), while
 * seeded SR_HALF_AWAY keeps dithering them (-> stays > 0). Byte-granular (a
 * packed byte holds several sub-byte codes) so it answers "did any code in this
 * byte move" -- exact for the frozen-vs-moving question, which is all the
 * mechanism claim needs. Returns -1 on the first call (baseline epoch, no prior
 * snapshot to diff against). */
static double codeMovementFraction(void) {
    size_t total = 0;
    for (size_t i = 0; i < g_optim->sizeStates; i++) {
        tensor_t *w = g_optim->parameter[i]->param;
        total += calcNumberOfBytesForData(w->quantization, calcNumberOfElementsByTensor(w));
    }
    if (total == 0) {
        return -1.0;
    }
    int firstCall = (g_wsnap == NULL);
    if (firstCall) {
        g_wsnap = reserveMemory(total);
        g_wsnapLen = total;
    }
    size_t changed = 0, off = 0;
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
    double wall_s =
        (double)(t1.tv_sec - g_epoch_t0.tv_sec) + (double)(t1.tv_nsec - g_epoch_t0.tv_nsec) * 1e-9;

    if (g_firstTrainLoss < 0.0f) {
        g_firstTrainLoss = info.trainLoss;
    }
    g_lastTrainLoss = info.trainLoss;

    if (g_log_file != NULL) {
        if (!g_first_epoch) {
            fprintf(g_log_file, ",\n");
        }
        /* Keyed on NO_VAL, never on NaN: a diverged run with a val split keeps logging its nan. */
        fprintf(g_log_file, "    {\"epoch\": %zu, \"step_losses\": [], \"train_loss\": %.6f, ",
                info.epoch, (double)info.trainLoss);
        if (g_noVal) {
            fprintf(g_log_file, "\"val_loss\": null, \"val_acc\": null, ");
        } else {
            fprintf(g_log_file, "\"val_loss\": %.6f, \"val_acc\": %.6f, ", (double)evalStats.loss,
                    (double)evalStats.accuracy);
        }
        fprintf(g_log_file, "\"wall_s\": %.4f, \"lr\": %.8f", wall_s,
                (double)optimizerFunctions[g_optim->type].getLr(g_optim));
        if (g_trackMovement) {
            fprintf(g_log_file, ", \"codes_changed_frac\": %.6f", codeMovementFraction());
        }
        fprintf(g_log_file, "}");
        fflush(g_log_file);
    }
    g_first_epoch = 0;

    if (g_noVal) {
        fprintf(stdout, "epoch %zu: train_loss=%.4f wall_s=%.2f\n", info.epoch,
                (double)info.trainLoss, wall_s);
    } else {
        fprintf(stdout, "epoch %zu: train_loss=%.4f val_loss=%.4f val_acc=%.4f wall_s=%.2f\n",
                info.epoch, (double)info.trainLoss, (double)evalStats.loss,
                (double)evalStats.accuracy, wall_s);
    }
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

/* Group-quant PR5 (#300) Part A -- ODTS v5 round-trip demo (env
 * `ODTS_ROUNDTRIP=1`, default off). Serializes the just-trained model,
 * deserializes it into a FRESH per-tensor skeleton (ALWAYS per-tensor,
 * regardless of this run's own GROUP_MODE -- requantizeParamsToPerTensorSym
 * above), re-evaluates on the SAME test set, and asserts the result is
 * bit-identical to `original` (the final eval this file already ran). This is
 * the format-parity evidence the group-quant ODTS contract calls for: a file
 * written by a GROUPED run loads cleanly into a per-tensor reader via
 * deserializeQConfig's realloc-on-numGroups-mismatch relax (Deserialize.c),
 * exercised here on a REAL model rather than only the unit-test fixtures. A
 * mismatch is a genuine round-trip defect (loud stderr + exit 1), not a
 * recorded finding, unlike the convergence diagnostic at the end of main. */
static void runOdtsRoundtrip(layer_t **model, dataLoader_t *testLoader, epochStats_t original,
                             const trainingRng_t *rng) {
    if (ensureDir("examples/har_classifier/outputs") != 0) {
        exit(1);
    }
    const char *path = "examples/har_classifier/outputs/har_sym_group.odts";

    FILE *fOut = fopen(path, "wb");
    if (fOut == NULL) {
        fprintf(stderr, "ODTS_ROUNDTRIP: cannot open %s for writing\n", path);
        exit(1);
    }
    serializeModel(&MODEL_CHAIN(model, MODEL_SIZE), fOut);
    fclose(fOut);

    /* Fresh per-tensor skeleton: same topology (buildModel), same WEIGHT_DTYPE
     * (deserializeQuantization fail-fasts on a dtype mismatch, #316) --
     * requantized to per-tensor BEFORE deserialize so the skeleton's own
     * qConfig arrays exist and can be reallocated to whatever shape the file
     * actually carries (numGroups==1 already if this run itself used
     * GROUP_MODE=tensor -- the realloc is then a same-size no-op). */
    symQuant_t sq2 = {
        .floatQ = quantizationInitFloat(),
        .symWireQ = quantizationInitSymInt32(HALF_AWAY),
    };
    layerQuant_t lqNontrain2;
    layerQuantInitUniform(&lqNontrain2, g_symWires ? sq2.symWireQ : quantizationInitFloat());
    layer_t *model2[MODEL_SIZE];
    buildModel(model2, &sq2, &lqNontrain2, rng);
    requantizeParamsToPerTensorSym(model2);

    FILE *fIn = fopen(path, "rb");
    if (fIn == NULL) {
        fprintf(stderr, "ODTS_ROUNDTRIP: cannot open %s for reading\n", path);
        exit(1);
    }
    deserializeModel(&MODEL_CHAIN(model2, MODEL_SIZE), fIn);
    fclose(fIn);

    epochStats_t reloaded =
        evaluationEpochWithMetrics(&MODEL_CHAIN(model2, MODEL_SIZE), CROSS_ENTROPY, testLoader,
                                   inferenceWithLoss, REDUCTION_MEAN, 0);

    if (reloaded.loss != original.loss || reloaded.accuracy != original.accuracy) {
        fprintf(stderr,
                "ODTS_ROUNDTRIP MISMATCH: original test_loss=%.6f test_acc=%.6f, reloaded "
                "test_loss=%.6f test_acc=%.6f\n",
                (double)original.loss, (double)original.accuracy, (double)reloaded.loss,
                (double)reloaded.accuracy);
        exit(1);
    }
    fprintf(stdout,
            "ODTS_ROUNDTRIP ok: test_loss=%.6f test_acc=%.6f (group_mode=%s weight_dtype=%s -> "
            "per-tensor skeleton realloc verified)\n",
            (double)reloaded.loss, (double)reloaded.accuracy,
            (g_groupMode == GROUP_MODE_CHANNEL) ? "channel"
            : (g_groupMode == GROUP_MODE_SIZE)  ? "size"
                                                : "tensor",
            (g_weightDtype == WEIGHT_DTYPE_ASYM) ? "asym" : "sym");
    fflush(stdout);

    /* No optimizer for model2 (eval-only) -- nothing to freeOptim. model2's
     * layer shells/tensors and sq2's two templates are left unfreed, matching
     * this file's own discipline for the FIRST model/optimizer (main() never
     * calls freeOptim(sgd) either): every HAR example binary leaves its model
     * torn down by process exit, not explicit teardown. */
}

int main(void) {
    g_noVal = harNoVal();
    if (harMomentumFold(&g_mfoldSet) == MFOLD_B) {
        fprintf(stderr, "ERROR: MFOLD=b is not supported by train_c_har_classifier_sym (its "
                        "momentum state stays FLOAT32); momentum folding runs in "
                        "train_c_har_classifier, train_c_har_classifier_bfp and "
                        "train_c_sym_packed\n");
        return 1;
    }
    g_symBits = envInt("SYM_BITS", g_symBits);
    g_symWires = envInt("SYM_WIRES", g_symWires);
    g_symBwd = envInt("SYM_BWD", g_symBwd);
    if (g_symBwd != 0 && g_symBwd != 1) {
        fprintf(stderr, "SYM_BWD must be 0 or 1 (got %d)\n", g_symBwd);
        return 2;
    }
    g_lr = envFloat("LR", g_lr);
    g_momentum = envFloat("MOMENTUM", g_momentum);
    g_epochs = envInt("EPOCHS", g_epochs);
    g_seed = (unsigned)envInt("SEED", (int)g_seed);
    g_trackMovement = envInt("LOG_CODE_MOVEMENT", 0);
    const char *schedEnv = getenv("LR_SCHEDULE");
    if (schedEnv != NULL && schedEnv[0] != '\0') {
        if (strcmp(schedEnv, "cosine") != 0) {
            fprintf(stderr, "LR_SCHEDULE=%s not supported (only: cosine)\n", schedEnv);
            exit(1);
        }
        g_useCosine = 1;
    }
    g_lrMin = envFloat("LR_MIN", g_lrMin);

    /* Group-quant PR5 axis (#300): GROUP_MODE/GROUP_SIZE/WEIGHT_DTYPE. */
    const char *groupModeEnv = getenv("GROUP_MODE");
    if (groupModeEnv != NULL && groupModeEnv[0] != '\0') {
        if (strcmp(groupModeEnv, "tensor") == 0) {
            g_groupMode = GROUP_MODE_TENSOR;
        } else if (strcmp(groupModeEnv, "channel") == 0) {
            g_groupMode = GROUP_MODE_CHANNEL;
        } else if (strcmp(groupModeEnv, "size") == 0) {
            g_groupMode = GROUP_MODE_SIZE;
        } else {
            fprintf(stderr, "GROUP_MODE=%s not supported (only: tensor, channel, size)\n",
                    groupModeEnv);
            exit(1);
        }
    }
    if (g_groupMode == GROUP_MODE_SIZE) {
        g_groupSize = envInt("GROUP_SIZE", 0);
        if (g_groupSize <= 0) {
            fprintf(stderr, "GROUP_SIZE must be > 0 when GROUP_MODE=size (got %d)\n", g_groupSize);
            exit(1);
        }
    }
    const char *weightDtypeEnv = getenv("WEIGHT_DTYPE");
    if (weightDtypeEnv != NULL && weightDtypeEnv[0] != '\0') {
        if (strcmp(weightDtypeEnv, "sym") == 0) {
            g_weightDtype = WEIGHT_DTYPE_SYM;
        } else if (strcmp(weightDtypeEnv, "asym") == 0) {
            g_weightDtype = WEIGHT_DTYPE_ASYM;
        } else {
            fprintf(stderr, "WEIGHT_DTYPE=%s not supported (only: sym, asym)\n", weightDtypeEnv);
            exit(1);
        }
    }
    /* Group-quant PR5 (#300) Part A: env-gated ODTS round-trip demo, default
     * off (see runOdtsRoundtrip above). */
    int odtsRoundtrip = envInt("ODTS_ROUNDTRIP", 0);

    const char *logPath = getenv("LOG_PATH");

    /* Packed-SYM/ASYM STORAGE supports wide widths, but this example's forward
     * is ARITH_SYM_INT32: it multiplies the packed weights as integer operands
     * accumulated in an int32 accumulator, and matmul/conv cap the SYM_INT32
     * operand at 12 bits (#227) — wider weights (e.g. 16) would overflow int32
     * over the conv accumulation length, so the kernel rejects them mid-forward.
     * Fail fast here with the reason instead of crashing deep in the matmul.
     * This ceiling applies to WEIGHT_DTYPE=asym too (ASYM's own group-quant D6 ceiling is
     * [1,16], looser): the ASYM-stored weight still converts to the same
     * SYM_INT32 forward operand every step (conversionMatrix[ASYM][SYM_INT32]). */
    /* SYM needs at least 2 bits (qMax = 2^(qBits-1)-1 is 0 at 1 bit, #479); ASYM keeps 1. */
    int minSymBits = (g_weightDtype == WEIGHT_DTYPE_ASYM) ? 1 : 2;
    if (g_symBits < minSymBits || g_symBits > 12) {
        fprintf(stderr,
                "SYM_BITS must be in [%d, 12] for WEIGHT_DTYPE=%s: the SYM_INT32 forward operand "
                "contract caps at 12 bits (#227; int32 accumulator would overflow at wider "
                "widths), and SYM has no 1-bit grid (#479). Got %d.\n",
                minSymBits, (g_weightDtype == WEIGHT_DTYPE_ASYM) ? "asym" : "sym", g_symBits);
        return 2;
    }

    /* Stochastic rounding (SR_HALF_AWAY) on the training write-back is the
     * dead-zone escape (#279, sweep-ratified default): a FLOAT32 grad step
     * smaller than one SYM level would deterministically round back to the
     * same int under HALF_AWAY and vanish; SR_HALF_AWAY rounds it up with
     * probability equal to the fractional part, so sub-ULP updates move the
     * weight IN EXPECTATION. Since #279 the mode is OPTIMIZER-owned (set on
     * the optimizer below); the param storage qConfig stays HALF_AWAY so the
     * initial requantize + any storage encode stay deterministic.
     * SYM_ROUNDING=det forces deterministic HALF_AWAY write-backs, to compare
     * against the SR write-backs;
     * SYM_ROUNDING=half_even forces deterministic round-half-to-even ones.
     * Unset, empty or sr keep the SR default; anything else stops the run. */
    const char *roundingEnv = getenv("SYM_ROUNDING");
    roundingMode_t symRounding = SR_HALF_AWAY;
    const char *symRoundingStr = "sr";
    if (roundingEnv != NULL && roundingEnv[0] != '\0' && strcmp(roundingEnv, "sr") != 0) {
        if (strcmp(roundingEnv, "det") == 0) {
            symRounding = HALF_AWAY;
            symRoundingStr = "det";
        } else if (strcmp(roundingEnv, "half_even") == 0) {
            symRounding = HALF_EVEN;
            symRoundingStr = "half_even";
        } else {
            fprintf(stderr, "SYM_ROUNDING=%s not supported (only: sr, det, half_even)\n",
                    roundingEnv);
            exit(1);
        }
    }

    const char *weightDtypeStr = (g_weightDtype == WEIGHT_DTYPE_ASYM) ? "asym" : "sym";
    const char *groupModeStr = (g_groupMode == GROUP_MODE_CHANNEL) ? "channel"
                               : (g_groupMode == GROUP_MODE_SIZE)  ? "size"
                                                                   : "tensor";
    int groupSizeForLog = (g_groupMode == GROUP_MODE_SIZE) ? g_groupSize : 0;

#ifdef ODT_MEM_PROFILE
    /* Reset the heap counter to 0 BEFORE the first allocation so dataset_b is
     * counted from a clean baseline; env reads / printf above allocate nothing
     * via reserveMemory. */
    memProfileReset();
#endif

    initDataSets();

#ifdef ODT_MEM_PROFILE
    size_t markDataset = memProfileMark(); /* dataset_b */
#endif

    /* After the data load: the split sizes are part of the machine-read line. */
    const size_t trainRows = getTrainSize();
    const size_t stepsPerEpoch = trainRows / BATCH; /* dropLast */
    const size_t testRows = getTestSize();
    fprintf(stdout,
            "CONFIG sym_bits=%d sym_wires=%d sym_bwd=%d lr=%.6f momentum=%.6f epochs=%d seed=%u "
            "group_mode=%s group_size=%d weight_dtype=%s sym_rounding=%s train_rows=%zu "
            "steps_per_epoch=%zu test_rows=%zu%s\n",
            g_symBits, g_symWires, g_symBwd, (double)g_lr, (double)g_momentum, g_epochs, g_seed,
            groupModeStr, groupSizeForLog, weightDtypeStr, symRoundingStr, trainRows, stepsPerEpoch,
            testRows, g_mfoldSet ? " mfold=off" : "");

    symQuant_t sq = {
        .floatQ = quantizationInitFloat(),
        .symWireQ = quantizationInitSymInt32(HALF_AWAY),
    };

    /* Non-trainable layers (ReLU/pools/Softmax): FLOAT32 wires by default;
     * under SYM_WIRES=1 the uniform lq carries the SYM wire config, so their
     * forward/propLoss dispatch selects the native SYM arms (#205) and Softmax
     * runs its funnel dequant->stable-float->requant path. */
    layerQuant_t lqNontrain;
    layerQuantInitUniform(&lqNontrain, g_symWires ? sq.symWireQ : quantizationInitFloat());

    layer_t *model[MODEL_SIZE];
    trainingRng_t rng;
    trainingRngInit(&rng, g_seed);
#ifdef ODT_MEM_PROFILE
    size_t markBeforeModel = memProfileMark();
#endif
    buildModel(model, &sq, &lqNontrain, &rng);
    requantizeParamsToSym(model);
#ifdef ODT_MEM_PROFILE
    size_t markAfterModel = memProfileMark(); /* params_grads_b = delta */
#endif

    /* ---- Gate: param + grad storage dtypes -------------------------------- */
    paramGateCtx_t wCtx = {.isGrad = false, .expectBits = g_symBits, .count = 0, .fails = 0};
    traceModelWeights(&MODEL_CHAIN(model, MODEL_SIZE), "gate", paramGateSink, &wCtx);
    paramGateCtx_t gCtx = {.isGrad = true, .expectBits = 0, .count = 0, .fails = 0};
    traceModelGrads(&MODEL_CHAIN(model, MODEL_SIZE), "gate", paramGateSink, &gCtx);
    /* 4 trainable layers x (weight + bias) = 8 each. */
    if (wCtx.fails != 0 || gCtx.fails != 0 || wCtx.count != 8 || gCtx.count != 8) {
        fprintf(stderr, "GATES FAILED (weight ok=%d fails=%d; grad ok=%d fails=%d)\n", wCtx.count,
                wCtx.fails, gCtx.count, gCtx.fails);
        return 2;
    }
    fprintf(stdout, "GATES PASS: weights+bias=%s@%d grads=FLOAT32 (8 param + 8 grad checks)\n",
            weightDtypeStr, g_symBits);
    fflush(stdout);

    dataLoader_t *trainLoader = dataLoaderInit(getTrainSample, getTrainSize, BATCH, NULL, NULL,
                                               /*shuffle*/ true, /*dropLast*/ true);
    dataLoader_t *valLoader = g_noVal ? NULL
                                      : dataLoaderInit(getValSample, getValSize, 1, NULL, NULL,
                                                       /*shuffle*/ false, /*dropLast*/ true);
    dataLoader_t *testLoader = dataLoaderInit(getTestSample, getTestSize, 1, NULL, NULL,
                                              /*shuffle*/ false, /*dropLast*/ true);

    /* ---- Gate: sane initial loss (~ln(6)=1.7918 for 6-class near-uniform) -- */
    /* Without a val split the gate reads train batch 0; the test split stays untouched. */
    dataLoader_t *gateLoader =
        g_noVal ? dataLoaderInit(getTrainSample, getTrainBatch0Size, 1, NULL, NULL,
                                 /*shuffle*/ false, /*dropLast*/ true)
                : valLoader;
    const char *gateName = g_noVal ? "initial_train_batch0" : "initial_val";
    epochStats_t initStats =
        evaluationEpochWithMetrics(&MODEL_CHAIN(model, MODEL_SIZE), CROSS_ENTROPY, gateLoader,
                                   inferenceWithLoss, REDUCTION_MEAN, 0);
    if (g_noVal) {
        freeDataLoader(gateLoader);
    }
    fprintf(stdout, "%s_loss=%.6f %s_acc=%.6f (expected ~%.4f)\n", gateName, (double)initStats.loss,
            gateName, (double)initStats.accuracy, log(6.0));
    fflush(stdout);
    if (!(fabs((double)initStats.loss - log(6.0)) < 0.25)) {
        fprintf(stderr, "GATE FAIL: initial %s loss %.6f not near ln(6)=%.4f\n",
                g_noVal ? "train batch 0" : "val", (double)initStats.loss, log(6.0));
        return 2;
    }

    /* SGD-M routes through executeOp (#284): per-target dtype dispatch is a
     * funnel property, so the packed-SYM weights round-trip SYM<->FLOAT32 each
     * step, write-back rounding OPTIMIZER-owned (SYM_ROUNDING env -> setter
     * below, #279), while the FLOAT32 grad and momentum state (below) are
     * read/written directly. Update arithmetic itself is FLOAT32 via
     * updateMath. */
#ifdef ODT_MEM_PROFILE
    size_t markBeforeOpt = memProfileMark();
#endif
    /* Momentum accumulator is FLOAT32, DECOUPLED from the packed-SYM params via
     * the epic's own-config knob. A packed-SYM momentum would requantize the
     * running velocity to the same coarse levels as the weights and reinstate a
     * dead-zone in the accumulator; a FLOAT32 accumulator keeps velocity precise
     * so ONLY the weights carry the memory win. */
    quantization_t *momentumQ = quantizationInitFloat();
    optimizer_t *sgd = sgdMCreateOptim(
        g_lr, g_momentum, /*weightDecay*/ 0.0f, &MODEL_CHAIN(model, MODEL_SIZE), momentumQ,
        (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});
    freeQuantization(momentumQ);
    /* Set explicitly in BOTH directions (factory already defaults SR): the
     * A/B arms of the #279 sweep should read symmetrically from the code. */
    optimizerSetWriteBackRounding(sgd, symRounding);
#ifdef ODT_MEM_PROFILE
    size_t markAfterOpt = memProfileMark(); /* optstate_b = delta */
#endif
    g_optim = sgd;
    lrScheduler_t cosineSched;
    lrScheduler_t *sched = NULL;
    if (g_useCosine && g_epochs < 1) {
        fprintf(stderr, "LR_SCHEDULE=cosine requires EPOCHS >= 1\n");
        exit(1);
    }
    if (g_useCosine) {
        /* tMax = full run length: one half-cosine from g_lr down to g_lrMin.
         * The tail deliberately drives per-step updates below one SYM level —
         * SR_HALF_AWAY keeps them alive in expectation (#279); see README. */
        cosineAnnealingLrInit(&cosineSched, sgd, (size_t)g_epochs, g_lrMin);
        sched = &cosineSched;
    }

    groupLogInfo_t groupInfo = computeGroupLogInfo(model, g_weightDtype == WEIGHT_DTYPE_ASYM);

    /* Group-quant PR5 Part A: "odts_roundtrip" is written into the config
     * block HERE (header time), speculatively, guarded only by whether the
     * env is set -- NOT by whether the round trip (which runs much later,
     * after the final eval) actually succeeds. This is safe because a FAILED
     * round trip calls exit(1) from runOdtsRoundtrip before this JSON object's
     * closing brace / "final" block are ever written, leaving a truncated,
     * unparseable file -- exactly how every other fatal gate in this file
     * already behaves (the param/grad gates and the initial-loss gate also
     * exit before touching the log). Any log that DOES parse successfully is
     * therefore guaranteed to reflect a real bit-identical round trip. */
    const char *odtsRoundtripFrag = odtsRoundtrip ? ", \"odts_roundtrip\": \"ok\"" : "";

    if (logPath != NULL && logPath[0] != '\0') {
        g_log_file = fopen(logPath, "w");
        if (g_log_file != NULL) {
            fprintf(g_log_file,
                    "{\n  \"impl\": \"c-sym-weights\", \"example\": \"har_classifier\",\n"
                    "  \"config\": {\"sym_bits\": %d, \"sym_wires\": %d, \"sym_bwd\": %d, "
                    "\"epochs\": %d, \"batch\": %d, \"lr\": %.6f, "
                    "\"momentum\": %.6f, \"seed\": %u, "
                    "\"lr_schedule\": \"%s\", \"lr_min\": %.6f, "
                    "\"weight_dtype\": \"%s\", \"group_mode\": \"%s\", \"group_size\": %d, "
                    "\"train_rows\": %zu, \"steps_per_epoch\": %zu, \"test_rows\": %zu, "
                    "\"no_val\": %d%s, "
                    "\"groups_resolved\": {\"conv1\": [%zu, %zu], \"conv2\": [%zu, %zu], "
                    "\"conv3\": [%zu, %zu], \"linear\": [%zu, %zu]}, "
                    "\"group_overhead_b\": %zu%s},\n  \"epochs\": [\n",
                    g_symBits, g_symWires, g_symBwd, g_epochs, BATCH, (double)g_lr,
                    (double)g_momentum, g_seed, g_useCosine ? "cosine" : "none", (double)g_lrMin,
                    weightDtypeStr, groupModeStr, groupSizeForLog, trainRows, stepsPerEpoch,
                    testRows, g_noVal ? 1 : 0, g_mfoldSet ? ", \"mfold\": \"off\"" : "",
                    groupInfo.conv1.numGroups, groupInfo.conv1.groupSize, groupInfo.conv2.numGroups,
                    groupInfo.conv2.groupSize, groupInfo.conv3.numGroups, groupInfo.conv3.groupSize,
                    groupInfo.linear.numGroups, groupInfo.linear.groupSize, groupInfo.overheadBytes,
                    odtsRoundtripFrag);
        }
    }

    clock_gettime(CLOCK_MONOTONIC, &g_epoch_t0);

    trainingRunResult_t result = trainingRun(
        &MODEL_CHAIN(model, MODEL_SIZE),
        (lossConfig_t){
            .funcType = CROSS_ENTROPY, .backwardReduction = REDUCTION_MEAN, .classWeights = NULL},
        trainLoader, valLoader, sgd, g_epochs, calculateGradsSequential, inferenceWithLoss,
        &(trainingRunOptions_t){.lrScheduler = sched, .callback = epochCallback, .rng = &rng});
    (void)result;

    epochStats_t testStats =
        evaluationEpochWithMetrics(&MODEL_CHAIN(model, MODEL_SIZE), CROSS_ENTROPY, testLoader,
                                   inferenceWithLoss, REDUCTION_MEAN, 0);

    fprintf(stdout, "FINAL test_loss=%.4f test_acc=%.4f\n", (double)testStats.loss,
            (double)testStats.accuracy);
    fflush(stdout);

    /* Group-quant PR5 (#300) Part A: opt-in ODTS round-trip demo. Placed BEFORE
     * the ODT_MEM_PROFILE stack probe below (which runs one further REAL
     * training step, mutating model + momentum) so the round trip serializes
     * and re-evaluates the EXACT model this FINAL line just measured, not a
     * subsequently-mutated one. */
#ifdef ODT_MEM_PROFILE
    /* Snapshot BEFORE the optional round-trip demo: its second model would
     * otherwise inflate the honest heap peak (~+60 KB) — the demo is study
     * evidence, not part of the training footprint the report accounts for.
     * (The probe step below only repeats allocations already inside the
     * training peak, so the pre-roundtrip snapshot loses nothing.) */
    size_t heapPeakBeforeRoundtrip = memProfilePeakBytes();
#endif
    if (odtsRoundtrip) {
        runOdtsRoundtrip(model, testLoader, testStats, &rng);
    }

#ifdef ODT_MEM_PROFILE
    /* Honest per-run memory breakdown. The stack probe below runs one REAL
     * training step (mutating model + momentum), but no evaluation / output
     * follows, so the mutation is inert. */
    memReport_t report = {0};
    report.sym_bits = g_symBits;
    report.storage_dtype = (g_weightDtype == WEIGHT_DTYPE_ASYM) ? "asym" : "sym";
    report.group_overhead_b = groupInfo.overheadBytes;
    report.dataset_b = markDataset;
    report.params_grads_b = markAfterModel - markBeforeModel;
    report.optstate_b = markAfterOpt - markBeforeOpt;
    report.params_b = memInstrumentParamBytes(sgd);
    report.grads_b = memInstrumentGradBytes(sgd);
    report.optstate_analytic_b = memInstrumentOptStateBytes(sgd);
    report.activations_b = memInstrumentHarActivationBytes(MICRO_BATCH, NULL);
    report.io_b = memInstrumentHarIoBytes(MICRO_BATCH);
    report.pool_backward_b = memInstrumentPoolBackwardBytes(&MODEL_CHAIN(model, MODEL_SIZE));
    report.dx_peak_b = memInstrumentHarDxPeakBytes(MICRO_BATCH, NULL);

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

    report.heap_peak_b = odtsRoundtrip ? heapPeakBeforeRoundtrip : memProfilePeakBytes();
    report.rss_peak_kb = memProfileRssPeakKb();
    memInstrumentFinalize(&report);
    memInstrumentPrintReconciliation(&report);
#endif

    if (g_log_file != NULL) {
        fprintf(g_log_file,
                "\n  ],\n  \"final\": {\"test_loss\": %.6f, \"test_acc\": %.6f, "
                "\"test_auc\": null}",
                (double)testStats.loss, (double)testStats.accuracy);
#ifdef ODT_MEM_PROFILE
        fprintf(g_log_file, ",\n  \"memory\": ");
        memInstrumentEmitJson(g_log_file, &report);
#endif
        fprintf(g_log_file, "\n}\n");
        fclose(g_log_file);
    }

    /* ---- Convergence DIAGNOSTIC (advisory, never fatal) ------------------- */
    /* At coarse widths (e.g. SYM@4) a config may legitimately fail to descend;
     * that is a result to record, not a run to crash. This is a printed
     * diagnostic only — per-epoch train_loss is already in the JSON. The fatal
     * build-sanity gates are the dtype checks + the initial-loss gate above;
     * those still hard-fail on a genuinely broken build. */
    fprintf(stdout, "train_loss first=%.6f last=%.6f\n", (double)g_firstTrainLoss,
            (double)g_lastTrainLoss);
    if (g_epochs < 2) {
        /* first/last are per-EPOCH means: with one epoch they are the same
         * number by construction, so the comparison below would always WARN
         * (bit the CI stack-watermark probe, which runs EPOCHS=1). */
        fprintf(stdout, "CONVERGENCE SKIP: single-epoch run — first/last epoch means are "
                        "identical by construction\n");
    } else if (g_lastTrainLoss < g_firstTrainLoss) {
        fprintf(stdout, "CONVERGENCE OK: train loss decreased (%.6f -> %.6f)\n",
                (double)g_firstTrainLoss, (double)g_lastTrainLoss);
    } else {
        fprintf(stderr,
                "CONVERGENCE WARN: train loss did not decrease (first=%.6f last=%.6f) — SYM@%d "
                "may be too coarse to descend at base_lr=%.4f lr_schedule=%s (recorded, not "
                "fatal)\n",
                (double)g_firstTrainLoss, (double)g_lastTrainLoss, g_symBits, (double)g_lr,
                g_useCosine ? "cosine" : "none");
    }

    return 0;
}
