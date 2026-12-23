#define SOURCE_FILE "har_tcn_train_c"

#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#include "AdamWApi.h"
#include "AddApi.h"
#include "BatchView.h"
#include "CalculateGradsSequential.h"
#include "Common.h"
#include "Conv1d.h"
#include "Conv1dApi.h"
#include "DataLoader.h"
#include "DataLoaderApi.h"
#include "DropoutApi.h"
#include "GroupNormApi.h"
#include "InferenceApi.h"
#include "LastStepApi.h"
#include "Layer.h"
#include "LayerQuant.h"
#include "LinearApi.h"
#include "LossFunction.h"
#include "LrScheduler.h"
#include "Model.h"
#include "ModelGraphApi.h"
#include "NPYLoaderApi.h"
#include "Optimizer.h"
#include "ParameterWalk.h"
#include "QuantLayerApi.h"
#include "QuantizationApi.h"
#include "ReluApi.h"
#include "RematScheduler.h"
#include "SoftmaxApi.h"
#include "StorageApi.h"
#include "Tensor.h"
#include "TensorApi.h"
#include "TraceApi.h"
#include "TrainingEpochDefault.h"
#include "TrainingLoopApi.h"
#include "npy_writer.h"
#include "param_gate.h"
#include "remat_select.h"

/* A dilated residual TCN (Bai et al. 2018) on UCI HAR windows [9, 128]: 5 levels at dilation
 * 2^i, each two causal k3 Conv1d to 32 channels [-> GroupNorm(1, 32)] -> ReLU -> Dropout, a k1
 * shortcut 9 -> 32 at level 0 (identity after), ADD, ReLU; then the last time step ->
 * Linear(32 -> 6) -> Softmax under CrossEntropy. TCN_NORM picks the norm (none; wn: weight norm
 * on the two k3 convs of each level; gln), TCN_ARM the number format of wires, weights and grads
 * (fp32, sym8, bfp8).
 *
 * fp32 trains with the twin's recipe (train_pytorch.py): AdamW with weight decay 0, LR 2e-3 x 0.1
 * every 10 epochs, batch 64 with the last partial batch dropped, a keyed reshuffle per epoch.
 * Knobs: TCN_SEED (default 0), TCN_EPOCHS (default 20), TCN_DROPOUT (default 0.05),
 * TCN_MICROBATCH (default 64), TCN_DATA_DIR (default examples/har_classifier/data), TCN_OUT
 * (default examples/har_tcn/logs; the log is TCN_OUT/c.json). sym8 and bfp8 run DRY_PLAN only.
 *
 * TCN_SAME_START=DIR starts from the twin's exported start (train_pytorch.py --export-init)
 * instead of training from its own init, so both sides can be compared update by update: the
 * fp32 model built with Dropout p = 0 (TCN_DROPOUT does not apply) takes the twin's start from
 * DIR (one <node>.<slot>.npy per walk entry, the twin's c_layout names), trains the first
 * TCN_SAME_START_STEPS (1..100, default 100) updates of epoch 0 at micro-batch = batch = 64, and
 * writes its state, step losses and eval probabilities to TCN_OUT; TCN_SAME_START_TRACE=1 runs the
 * one update (STEPS=1) through tracedGrads and also writes every ReLU's output. */

#define EXAMPLE_NAME "har_tcn"

#define IN_CHANNELS 9
#define IN_LEN 128
#define CHANNELS 32
#define LEVELS 5
#define KERNEL 3
#define NUM_CLASSES 6
#define BATCH 64
#define BFP_BLOCK 16

#define DEFAULT_DROPOUT 0.05f
#define DEFAULT_EPOCHS 20
#define MAX_EPOCHS 1000
#define BASE_LR 2e-3f
#define ADAM_BETA1 0.9
#define ADAM_BETA2 0.999
#define ADAM_EPS 1e-8
#define WEIGHT_DECAY 0.0
#define LR_STEP_EPOCHS 10
#define LR_GAMMA 0.1f

#define PREPARE_DATA "uv run examples/har_classifier/prepare_data.py"

/* TCN_SAME_START_STEPS range: 1 to 100 updates, default 100 */
#define SAME_START_MAX_STEPS 100
/* validation rows whose probabilities the same-start mode writes */
#define SAME_START_EVAL_ROWS 200

/* bfp8's input layer; per level conv1, norm1, relu1, drop1, conv2, norm2, relu2, drop2, add, relu;
 * level 0's shortcut; laststep, head, softmax */
#define MAX_NODES (1 + 10 * LEVELS + 1 + 3)
/* one input per node, plus the second input of each ADD */
#define MAX_EDGES (MAX_NODES + LEVELS)
/* the BFP wire sizes per sample: input, [32, 128], [32], [6] */
#define MAX_BFP_WIRES 8

typedef enum tcnArm { TCN_ARM_FP32, TCN_ARM_SYM8, TCN_ARM_BFP8 } tcnArm_t;
typedef enum tcnNorm { TCN_NORM_NONE, TCN_NORM_WN, TCN_NORM_GLN } tcnNorm_t;

typedef struct tcnConfig {
    tcnArm_t arm;
    tcnNorm_t norm;
    size_t microBatch;
    unsigned seed;
    size_t epochs;
    float dropout;
    const char *dataDir;
    const char *outDir;
    const char *sameStartDir; /* NULL = the recipe's training run */
    size_t sameStartSteps;
    bool sameStartTrace; /* the one update through tracedGrads, writing the ReLU outputs */
} tcnConfig_t;

static const char *const ARM_NAMES[] = {"fp32", "sym8", "bfp8"};
static const char *const NORM_NAMES[] = {"none", "wn", "gln"};

static const lossConfig_t LOSS = {
    .funcType = CROSS_ENTROPY, .backwardReduction = REDUCTION_MEAN, .classWeights = NULL};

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

static const char *envString(const char *name) {
    const char *v = getenv(name);
    return (v != NULL && v[0] != '\0') ? v : NULL;
}

static const char *envPath(const char *name, const char *dflt) {
    const char *v = envString(name);
    return v != NULL ? v : dflt;
}

/* TCN_DROPOUT: unset takes the default; a set one must be a number p with 0 <= p < 1 as a float
 * (the value the Dropout layers get). */
static float envDropout(void) {
    const char *v = envString("TCN_DROPOUT");
    if (v == NULL) {
        return DEFAULT_DROPOUT;
    }
    char *end = NULL;
    errno = 0;
    const float p = strtof(v, &end);
    if (errno != 0 || end == v || *end != '\0' || !(p >= 0.0f && p < 1.0f)) {
        failUsage("expected a number in [0, 1)", "TCN_DROPOUT", v);
    }
    return p;
}

/* TCN_ARM (fp32 | sym8 | bfp8), TCN_NORM (none | wn | gln), TCN_MICROBATCH (divides 64),
 * TCN_SEED, TCN_EPOCHS, TCN_DROPOUT, TCN_DATA_DIR, TCN_OUT and the TCN_SAME_START knobs; exits
 * naming the knob on a value outside its range. */
static tcnConfig_t readConfig(void) {
    tcnConfig_t cfg = {.arm = TCN_ARM_FP32, .norm = TCN_NORM_NONE};
    const char *arm = envString("TCN_ARM");
    if (arm == NULL || strcmp(arm, "fp32") == 0) {
        cfg.arm = TCN_ARM_FP32;
    } else if (strcmp(arm, "sym8") == 0) {
        cfg.arm = TCN_ARM_SYM8;
    } else if (strcmp(arm, "bfp8") == 0) {
        cfg.arm = TCN_ARM_BFP8;
    } else {
        failUsage("expected fp32, sym8 or bfp8", "TCN_ARM", arm);
    }
    const char *norm = envString("TCN_NORM");
    if (norm == NULL || strcmp(norm, "none") == 0) {
        cfg.norm = TCN_NORM_NONE;
    } else if (strcmp(norm, "wn") == 0) {
        cfg.norm = TCN_NORM_WN;
    } else if (strcmp(norm, "gln") == 0) {
        cfg.norm = TCN_NORM_GLN;
    } else if (strcmp(norm, "bn") == 0) {
        failUsage("the BatchNorm arm needs quantized BatchNorm1d", "TCN_NORM", norm);
    } else {
        failUsage("expected none, wn or gln", "TCN_NORM", norm);
    }
    cfg.microBatch = (size_t)envLong("TCN_MICROBATCH", BATCH, 1, BATCH);
    if (BATCH % cfg.microBatch != 0) {
        failUsage("the micro-batch must divide the batch of 64", "TCN_MICROBATCH",
                  getenv("TCN_MICROBATCH"));
    }
    cfg.seed = (unsigned)envLong("TCN_SEED", 0, 0, (long)UINT32_MAX);
    cfg.epochs = (size_t)envLong("TCN_EPOCHS", DEFAULT_EPOCHS, 1, MAX_EPOCHS);
    cfg.dropout = envDropout();
    cfg.dataDir = envPath("TCN_DATA_DIR", "examples/har_classifier/data");
    cfg.outDir = envPath("TCN_OUT", "examples/har_tcn/logs");
    cfg.sameStartDir = envString("TCN_SAME_START");
    cfg.sameStartSteps =
        (size_t)envLong("TCN_SAME_START_STEPS", SAME_START_MAX_STEPS, 1, SAME_START_MAX_STEPS);
    cfg.sameStartTrace = envLong("TCN_SAME_START_TRACE", 0, 0, 1) == 1;
    if (cfg.sameStartDir != NULL) {
        if (cfg.microBatch != BATCH) {
            failUsage("a same-start run needs micro-batch = batch = 64", "TCN_MICROBATCH",
                      getenv("TCN_MICROBATCH"));
        }
        cfg.dropout = 0.0f;
    }
    if (cfg.sameStartTrace && (cfg.sameStartDir == NULL || cfg.sameStartSteps != 1)) {
        fprintf(stderr, "ERROR: TCN_SAME_START_TRACE=1 traces the one update of a same-start run: "
                        "set TCN_SAME_START and TCN_SAME_START_STEPS=1\n");
        exit(1);
    }
    return cfg;
}

/* The layer count of the design's layer list, written out apart from the builder so a dropped or
 * doubled node shows up as a mismatch. */
static size_t expectedLayers(const tcnConfig_t *cfg) {
    const size_t perLevel = 8 + (cfg->norm == TCN_NORM_GLN ? 2 : 0);
    return (cfg->arm == TCN_ARM_BFP8 ? 1 : 0) + perLevel * LEVELS + 1 + 3;
}

static size_t expectedParams(const tcnConfig_t *cfg) {
    size_t n = 0;
    size_t in = IN_CHANNELS;
    for (size_t level = 0; level < LEVELS; level++) {
        n += in * CHANNELS * KERNEL + CHANNELS + CHANNELS * CHANNELS * KERNEL + CHANNELS;
        if (in != CHANNELS) {
            n += in * CHANNELS + CHANNELS;
        }
        if (cfg->norm == TCN_NORM_WN) {
            n += 2 * CHANNELS; /* g of conv1 and conv2; v has the weight's count */
        }
        if (cfg->norm == TCN_NORM_GLN) {
            n += 2 * 2 * CHANNELS;
        }
        in = CHANNELS;
    }
    return n + CHANNELS * NUM_CLASSES + NUM_CLASSES;
}

/* ---- the arms' quantization templates -------------------------------------------------------
 * Built once and borrowed by every layer for the whole run.
 * sym8: packed SYM8 per-tensor wires, weights (FLOAT32 init requantized after the build) and
 * grads on SYM_INT32 compute; GroupNorm's gamma and beta in SYM_INT32. CrossEntropy reads no
 * packed SYM model output, so the Softmax's two wires are SYM_INT32 at 8 bits.
 * bfp8: BFP m8 e8 on native BFP compute, wires and weights in blocks of 16 where 16 divides them
 * (else per tensor for a wire, one block per output channel for a weight), grads and GroupNorm's
 * gamma and beta per tensor; an input Quantization layer puts the FLOAT32 sample on the first
 * BFP wire; the float head (FLOAT32 Softmax and p - y, one conversion onto the BFP loss-grad
 * wire). Wire templates round HALF_AWAY and the dx packs SR_HALF_AWAY through propLossMath; the
 * loss-grad wire and the grads round SR_HALF_AWAY. */

typedef struct bfpWire {
    size_t elems;
    roundingMode_t mode;
    quantization_t *q;
} bfpWire_t;

typedef struct armQuant {
    tcnArm_t arm;
    quantization_t *floatQ;
    quantization_t *symWireQ;
    quantization_t *symHeadQ;
    quantization_t *gradQ;
    quantization_t *normParamQ;
    bfpWire_t bfpWires[MAX_BFP_WIRES];
    size_t numBfpWires;
} armQuant_t;

static armQuant_t g_q;

static void initArmQuant(tcnArm_t arm) {
    g_q = (armQuant_t){.arm = arm, .floatQ = quantizationInitFloat()};
    if (arm == TCN_ARM_SYM8) {
        g_q.symWireQ = quantizationInitSym(8, HALF_AWAY);
        g_q.symHeadQ = quantizationInitSymInt32WithBits(HALF_AWAY, 8);
        g_q.gradQ = quantizationInitSym(8, HALF_AWAY);
        g_q.normParamQ = quantizationInitSymInt32(HALF_AWAY);
    } else if (arm == TCN_ARM_BFP8) {
        g_q.gradQ = quantizationInitBfp(8, 8, SR_HALF_AWAY);
        g_q.normParamQ = quantizationInitBfp(8, 8, HALF_AWAY);
    }
}

/* The BFP template of a wire of `elems` values per sample. */
static quantization_t *bfpWire(size_t elems, roundingMode_t mode) {
    for (size_t i = 0; i < g_q.numBfpWires; i++) {
        if (g_q.bfpWires[i].elems == elems && g_q.bfpWires[i].mode == mode) {
            return g_q.bfpWires[i].q;
        }
    }
    if (g_q.numBfpWires == MAX_BFP_WIRES) {
        fprintf(stderr, "ERROR: bfpWire: more than %d BFP wire sizes\n", MAX_BFP_WIRES);
        exit(1);
    }
    const groupShape_t gs = resolveWireShape(elems, WIRE_BLOCK_SIZE, BFP_BLOCK);
    quantization_t *q = gs.numGroups == 1
                            ? quantizationInitBfp(8, 8, mode)
                            : quantizationInitBfpGrouped(8, 8, mode, gs.numGroups, gs.groupSize);
    g_q.bfpWires[g_q.numBfpWires++] = (bfpWire_t){.elems = elems, .mode = mode, .q = q};
    return q;
}

/* A layer without parameters reading inElems and writing outElems per sample. */
static layerQuant_t wireLq(size_t inElems, size_t outElems) {
    layerQuant_t lq;
    switch (g_q.arm) {
    case TCN_ARM_SYM8: {
        const arithmetic_t symMath = {ARITH_SYM_INT32, HALF_AWAY};
        layerQuantInitUniform(&lq, g_q.symWireQ);
        lq.forwardMath = lq.weightGradMath = lq.biasGradMath = lq.propLossMath = symMath;
        break;
    }
    case TCN_ARM_BFP8:
        layerQuantInitUniform(&lq, bfpWire(outElems, HALF_AWAY));
        lq.propLossQ = bfpWire(inElems, HALF_AWAY);
        lq.forwardMath = lq.weightGradMath = lq.biasGradMath = (arithmetic_t){ARITH_BFP, HALF_AWAY};
        lq.propLossMath = (arithmetic_t){ARITH_BFP, SR_HALF_AWAY};
        break;
    default:
        layerQuantInitUniform(&lq, g_q.floatQ);
        break;
    }
    return lq;
}

/* Conv1d and Linear: FLOAT32 parameters at build, requantized by requantizeParam. */
static layerQuant_t gemmLq(size_t inElems, size_t outElems) {
    layerQuant_t lq = wireLq(inElems, outElems);
    lq.weightStorage = g_q.floatQ;
    lq.biasStorage = g_q.floatQ;
    lq.weightGradStorage = g_q.gradQ;
    lq.biasGradStorage = g_q.gradQ;
    return lq;
}

/* GroupNorm builds gamma and beta in their storage dtype. */
static layerQuant_t normLq(size_t elems) {
    layerQuant_t lq = wireLq(elems, elems);
    if (g_q.normParamQ != NULL) {
        lq.weightStorage = g_q.normParamQ;
        lq.biasStorage = g_q.normParamQ;
    }
    lq.weightGradStorage = g_q.gradQ;
    lq.biasGradStorage = g_q.gradQ;
    return lq;
}

static layerQuant_t headLq(void) {
    layerQuant_t lq;
    switch (g_q.arm) {
    case TCN_ARM_SYM8:
        layerQuantInitUniform(&lq, g_q.symHeadQ);
        break;
    case TCN_ARM_BFP8:
        layerQuantInitUniform(&lq, g_q.floatQ);
        lq.propLossQ = bfpWire(NUM_CLASSES, SR_HALF_AWAY);
        lq.propLossMath = (arithmetic_t){ARITH_FLOAT32, SR_HALF_AWAY};
        break;
    default:
        layerQuantInitUniform(&lq, g_q.floatQ);
        break;
    }
    return lq;
}

/* Conv1d and Linear weights and biases onto the arm's 8-bit storage (HALF_AWAY: a deterministic
 * first encode). */
static void requantizeParam(const paramRef_t *ref, void *ctx) {
    (void)ctx;
    if (ref->role != PARAM_ROLE_WEIGHT && ref->role != PARAM_ROLE_BIAS) {
        return;
    }
    tensor_t *p = ref->parameter->param;
    quantization_t *q;
    if (g_q.arm == TCN_ARM_SYM8) {
        q = quantizationInitSym(8, HALF_AWAY);
    } else {
        const groupShape_t gs =
            ref->role == PARAM_ROLE_WEIGHT
                ? resolveGroupShape(calcNumberOfElementsByTensor(p), p->shape->dimensions[0],
                                    GROUP_MODE_SIZE, BFP_BLOCK)
                : (groupShape_t){.numGroups = 1, .groupSize = 0};
        q = gs.numGroups == 1
                ? quantizationInitBfp(8, 8, HALF_AWAY)
                : quantizationInitBfpGrouped(8, 8, HALF_AWAY, gs.numGroups, gs.groupSize);
    }
    requantizeTensorInPlace(p, q);
    freeQuantization(q);
}

/* ---- the graph ------------------------------------------------------------------------------ */

/* The model points into these arrays, so they live for the whole run. */
static layer_t *g_layers[MAX_NODES];
static uint16_t g_inputStart[MAX_NODES + 1];
static uint16_t g_inputIds[MAX_EDGES];
/* Node names by layer index: the twin's c_layout prefixes and relu_layers names, which the
 * same-start files carry. */
static char g_nodeNames[MAX_NODES][24];

/* Node j draws its init values from trainingRngInitKey(rng, j), j counted without bfp8's input
 * layer, so every arm starts from the same draws. */
typedef struct tcnBuilder {
    graphBuilder_t g;
    const tcnConfig_t *cfg;
    const trainingRng_t *rng;
    size_t body;
    char prefix[16]; /* "level<i>." inside a level, else empty */
} tcnBuilder_t;

/* Names the node of graph buffer `buffer` (its layer index + 1) <prefix><name>. */
static uint16_t named(const tcnBuilder_t *b, const char *name, uint16_t buffer) {
    snprintf(g_nodeNames[buffer - 1], sizeof(g_nodeNames[0]), "%s%s", b->prefix, name);
    return buffer;
}

/* weightNorm is per call: the wn arm puts it on the two k3 convs of a level, never on the
 * shortcut. */
static uint16_t conv(tcnBuilder_t *b, const char *name, size_t in, size_t k, size_t dilation,
                     bool weightNorm, uint16_t input) {
    const rngKey_t key = trainingRngInitKey(b->rng, b->body++);
    layerQuant_t lq = gemmLq(in * IN_LEN, CHANNELS * IN_LEN);
    layer_t *l = conv1dLayerInit(&(conv1dInit_t){.inChannels = in,
                                                 .outChannels = CHANNELS,
                                                 .kernelSize = k,
                                                 .padding = CAUSAL,
                                                 .dilation = dilation,
                                                 .weightInit.key = &key,
                                                 .weightNorm = weightNorm},
                                 &lq);
    return named(b, name, graphNode(&b->g, l, input));
}

static uint16_t norm(tcnBuilder_t *b, const char *name, uint16_t input) {
    if (b->cfg->norm != TCN_NORM_GLN) {
        return input;
    }
    b->body++;
    layerQuant_t lq = normLq(CHANNELS * IN_LEN);
    return named(b, name,
                 graphNode(&b->g,
                           groupNormLayerInit(
                               &(groupNormInit_t){.numGroups = 1, .numChannels = CHANNELS}, &lq),
                           input));
}

static uint16_t relu(tcnBuilder_t *b, const char *name, uint16_t input) {
    b->body++;
    layerQuant_t lq = wireLq(CHANNELS * IN_LEN, CHANNELS * IN_LEN);
    return named(b, name, graphNode(&b->g, reluLayerInit(&lq), input));
}

/* Each Dropout gets its own mask of microBatch rows, held by the layer for the whole run: train
 * with exactly that micro-batch. */
static uint16_t dropout(tcnBuilder_t *b, const char *name, uint16_t input) {
    b->body++;
    tensor_t *mask =
        initTensor(buildOwnedShape((size_t[]){b->cfg->microBatch, CHANNELS, IN_LEN}, 3),
                   quantizationInitBool(), NULL);
    layerQuant_t lq = wireLq(CHANNELS * IN_LEN, CHANNELS * IN_LEN);
    return named(
        b, name,
        graphNode(&b->g, dropoutLayerInit(b->cfg->dropout, mask, lq.outputQ, lq.propLossQ), input));
}

static uint16_t add(tcnBuilder_t *b, uint16_t path, uint16_t skip) {
    b->body++;
    layerQuant_t lq = wireLq(CHANNELS * IN_LEN, CHANNELS * IN_LEN);
    return named(b, "add", graphMerge(&b->g, addLayerInit(&lq), path, skip));
}

/* conv1 [-> norm1] -> ReLU -> Dropout -> conv2 [-> norm2] -> ReLU -> Dropout, plus the shortcut
 * (a k1 conv where the width changes), ADD, ReLU. */
static uint16_t level(tcnBuilder_t *b, size_t in, size_t dilation, uint16_t input) {
    const bool wn = b->cfg->norm == TCN_NORM_WN;
    uint16_t m = conv(b, "conv1", in, KERNEL, dilation, wn, input);
    m = dropout(b, "drop1", relu(b, "relu1", norm(b, "gn1", m)));
    m = conv(b, "conv2", CHANNELS, KERNEL, dilation, wn, m);
    m = dropout(b, "drop2", relu(b, "relu2", norm(b, "gn2", m)));
    const uint16_t skip = in != CHANNELS ? conv(b, "down", in, 1, 1, false, input) : input;
    return relu(b, "relu", add(b, m, skip));
}

static model_t buildTcn(const tcnConfig_t *cfg, const trainingRng_t *rng) {
    initArmQuant(cfg->arm);
    tcnBuilder_t b = {.cfg = cfg, .rng = rng};
    graphBegin(&b.g, g_layers, g_inputStart, g_inputIds, MAX_NODES, MAX_EDGES);
    uint16_t h = GRAPH_INPUT;
    if (cfg->arm == TCN_ARM_BFP8) {
        quantization_t *inQ = bfpWire(IN_CHANNELS * IN_LEN, HALF_AWAY);
        h = named(
            &b, "input",
            graphNode(&b.g, quantLayerInit(&(layerQuant_t){.outputQ = inQ, .propLossQ = inQ}), h));
    }
    size_t in = IN_CHANNELS;
    for (size_t i = 0; i < LEVELS; i++) {
        snprintf(b.prefix, sizeof(b.prefix), "level%zu.", i);
        h = level(&b, in, (size_t)1 << i, h);
        in = CHANNELS;
    }
    b.prefix[0] = '\0';
    b.body++;
    layerQuant_t lastLq = wireLq(CHANNELS * IN_LEN, CHANNELS);
    h = named(&b, "laststep", graphNode(&b.g, lastStepLayerInit(&lastLq), h));
    const rngKey_t headKey = trainingRngInitKey(rng, b.body++);
    layerQuant_t lq = gemmLq(CHANNELS, NUM_CLASSES);
    h = named(&b, "head",
              graphNode(&b.g,
                        linearLayerInit(&(linearInit_t){.inFeatures = CHANNELS,
                                                        .outFeatures = NUM_CLASSES,
                                                        .weightInit.key = &headKey},
                                        &lq),
                        h));
    layerQuant_t softmaxLq = headLq();
    (void)named(&b, "softmax", graphNode(&b.g, softmaxLayerInit(&softmaxLq), h));
    const model_t m = graphFinish(&b.g);
    if (cfg->arm != TCN_ARM_FP32) {
        forEachTrainableParameter(&m, requantizeParam, NULL);
    }
    return m;
}

static void countParameter(const paramRef_t *ref, void *ctx) {
    *(size_t *)ctx += calcNumberOfElementsByParameter(ref->parameter);
}

/* Exits unless every node from the first conv to the last level's ReLU writes [32, 128] (causal
 * padding keeps the length), LastStep [32], the model [6], and the parameter and layer counts are
 * the layer list's; then prints the MODEL line and returns the parameter count. */
static size_t checkModel(const model_t *m, const tcnConfig_t *cfg) {
    const size_t n = m->numLayers;
    if (n != expectedLayers(cfg)) {
        fprintf(stderr, "ERROR: the model has %zu layers, the layer list gives %zu\n", n,
                expectedLayers(cfg));
        exit(1);
    }
    size_t dims[MAX_NODES + 1][3];
    size_t order[MAX_NODES + 1][3];
    shape_t shapes[MAX_NODES + 1];
    for (size_t j = 0; j <= n; ++j) {
        shapes[j] = (shape_t){.dimensions = dims[j], .orderOfDimensions = order[j]};
    }
    size_t inDims[3] = {1, IN_CHANNELS, IN_LEN};
    size_t inOrder[3] = {0, 1, 2};
    const shape_t input = {
        .dimensions = inDims, .orderOfDimensions = inOrder, .numberOfDimensions = 3};
    modelShapePass(m, &input, shapes);

    bool ok = true;
    const size_t first = cfg->arm == TCN_ARM_BFP8 ? 1 : 0;
    for (size_t j = first; j + 3 < n; ++j) {
        const shape_t *s = &shapes[j + 1];
        if (s->numberOfDimensions != 3 || s->dimensions[1] != CHANNELS ||
            s->dimensions[2] != IN_LEN) {
            fprintf(stderr, "ERROR: node %zu does not write [%d, %d]\n", j, CHANNELS, IN_LEN);
            ok = false;
        }
    }
    const struct {
        size_t node, width;
        const char *what;
    } heads[] = {{n - 3, CHANNELS, "LastStep"}, {n - 1, NUM_CLASSES, "the model"}};
    for (size_t i = 0; i < sizeof(heads) / sizeof(heads[0]); ++i) {
        const shape_t *s = &shapes[heads[i].node + 1];
        if (s->numberOfDimensions != 2 || s->dimensions[1] != heads[i].width) {
            fprintf(stderr, "ERROR: %s does not write [%zu]\n", heads[i].what, heads[i].width);
            ok = false;
        }
    }
    size_t params = 0;
    forEachTrainableParameter(m, countParameter, &params);
    if (params != expectedParams(cfg)) {
        fprintf(stderr, "ERROR: %zu parameters, the layer list gives %zu\n", params,
                expectedParams(cfg));
        ok = false;
    }
    if (!ok) {
        exit(1);
    }
    printf("MODEL example=" EXAMPLE_NAME " norm=%s arm=%s params=%zu layers=%zu\n",
           NORM_NAMES[cfg->norm], ARM_NAMES[cfg->arm], params, n);
    return params;
}

/* ---- the data ------------------------------------------------------------------------------ */

static dataset_t g_train;
static dataset_t g_val;
static dataset_t g_test;

static const char *const SPLITS[3] = {"train", "val", "test"};

static void dataPath(char *path, size_t size, const char *dir, const char *split, char kind) {
    snprintf(path, size, "%s/%s_%c.npy", dir, split, kind);
}

static void failData(const char *path, const char *what) {
    fprintf(stderr, "ERROR: %s: %s; run " PREPARE_DATA "\n", path, what);
    exit(1);
}

/* npyLoad's own message on a missing file does not name it, so every file is checked first. */
static void requireDataFiles(const char *dir) {
    char path[1024];
    for (size_t s = 0; s < 3; ++s) {
        for (const char *kind = "xy"; *kind != '\0'; ++kind) {
            dataPath(path, sizeof(path), dir, SPLITS[s], *kind);
            struct stat st;
            if (stat(path, &st) != 0) {
                failData(path, "not found");
            }
        }
    }
}

static int32_t labelAt(const tensorArray_t *labels, size_t i) {
    return ((const int32_t *)labels->array[i]->data)[0];
}

static tensorArray_t *loadSplitFile(const char *dir, const char *split, char kind, qtype_t type,
                                    const char *notType) {
    char path[1024];
    dataPath(path, sizeof(path), dir, split, kind);
    tensorArray_t *arr = npyLoad(path);
    if (arr->array[0]->quantization->type != type) {
        failData(path, notType);
    }
    return arr;
}

/* One FLOAT32 one-hot [6] per int32 label in [0, 6). */
static tensorArray_t *loadOneHotLabels(const char *dir, const char *split) {
    char path[1024];
    dataPath(path, sizeof(path), dir, split, 'y');
    tensorArray_t *y = loadSplitFile(dir, split, 'y', INT32, "expected int32 labels");
    if (y->array[0]->shape->numberOfDimensions != 0) {
        failData(path, "expected [N] labels");
    }
    tensorArray_t *out = reserveMemory(sizeof(tensorArray_t));
    out->array = reserveMemory(y->size * sizeof(tensor_t *));
    out->size = y->size;
    for (size_t i = 0; i < y->size; ++i) {
        const int32_t cls = labelAt(y, i);
        if (cls < 0 || cls >= NUM_CLASSES) {
            fprintf(stderr,
                    "ERROR: %s: label %d at row %zu is outside [0, %d); run " PREPARE_DATA "\n",
                    path, cls, i, NUM_CLASSES);
            exit(1);
        }
        tensor_t *t =
            initTensor(buildOwnedShape((size_t[]){NUM_CLASSES}, 1), quantizationInitFloat(), NULL);
        ((float *)t->data)[cls] = 1.0f;
        out->array[i] = t;
    }
    freeTensorArray(y);
    return out;
}

/* Samples must be [9, 128], as many as the split's labels. */
static void checkItems(const char *dir, const char *split, const tensorArray_t *items,
                       const tensorArray_t *labels) {
    char path[1024];
    dataPath(path, sizeof(path), dir, split, 'x');
    const shape_t *s = items->array[0]->shape;
    if (s->numberOfDimensions != 2 || s->dimensions[0] != IN_CHANNELS ||
        s->dimensions[1] != IN_LEN) {
        char got[96];
        int len = snprintf(got, sizeof(got), "[%zu", items->size);
        for (size_t d = 0; d < s->numberOfDimensions && len > 0 && (size_t)len < sizeof(got); ++d) {
            len += snprintf(got + len, sizeof(got) - (size_t)len, ", %zu", s->dimensions[d]);
        }
        fprintf(stderr, "ERROR: %s: expected [N, %d, %d], got %s]; run " PREPARE_DATA "\n", path,
                IN_CHANNELS, IN_LEN, got);
        exit(1);
    }
    if (items->size != labels->size) {
        fprintf(stderr, "ERROR: %s: %zu samples, %s_y.npy holds %zu labels; run " PREPARE_DATA "\n",
                path, items->size, split, labels->size);
        exit(1);
    }
}

/* Labels first, each split's raw labels freed before the next split loads, samples last: the heap
 * peak right after loading then exceeds the live dataset bytes only by the one quantization_t
 * template npyLoad frees at its end, so a later peak minus those bytes is training memory and
 * never a loading transient. */
static void loadDatasets(const char *dir) {
    requireDataFiles(dir);
    dataset_t *splits[3] = {&g_train, &g_val, &g_test};
    for (size_t s = 0; s < 3; ++s) {
        splits[s]->labels = loadOneHotLabels(dir, SPLITS[s]);
    }
    for (size_t s = 0; s < 3; ++s) {
        splits[s]->items = loadSplitFile(dir, SPLITS[s], 'x', FLOAT32, "expected float32 samples");
        checkItems(dir, SPLITS[s], splits[s]->items, splits[s]->labels);
    }
    if (g_train.items->size < BATCH) {
        fprintf(stderr, "ERROR: train holds %zu samples, fewer than one batch of %d\n",
                g_train.items->size, BATCH);
        exit(1);
    }
}

static sample_t *getTrainSample(size_t id) {
    return npyGetSample(&g_train, id);
}
static sample_t *getValSample(size_t id) {
    return npyGetSample(&g_val, id);
}
static sample_t *getTestSample(size_t id) {
    return npyGetSample(&g_test, id);
}
static size_t getTrainSize(void) {
    return g_train.items->size;
}
static size_t getValSize(void) {
    return g_val.items->size;
}
static size_t getTestSize(void) {
    return g_test.items->size;
}

/* ---- the run log ---------------------------------------------------------------------------- */

static FILE *g_log = NULL;
static bool g_firstEpoch = true;
static struct timespec g_epochT0;

static double secondsSince(const struct timespec *t0) {
    struct timespec t1;
    clock_gettime(CLOCK_MONOTONIC, &t1);
    return (double)(t1.tv_sec - t0->tv_sec) + (double)(t1.tv_nsec - t0->tv_nsec) * 1e-9;
}

static void epochCallback(epochInfo_t info, epochStats_t evalStats) {
    const double wallS = secondsSince(&g_epochT0);
    fprintf(g_log,
            "%s    {\"epoch\": %zu, \"step_losses\": [], \"train_loss\": %.6f, "
            "\"val_loss\": %.6f, \"val_acc\": %.6f, \"wall_s\": %.4f, \"lr\": %.9g, "
            "\"batch_size\": %zu, \"parameter_updates\": %zu}",
            g_firstEpoch ? "" : ",\n", info.epoch, (double)info.trainLoss, (double)evalStats.loss,
            (double)evalStats.accuracy, wallS, (double)info.learningRate, info.batchSize,
            info.parameterUpdates);
    fflush(g_log);
    g_firstEpoch = false;
    printf("epoch %zu: lr=%.6g train_loss=%.4f val_loss=%.4f val_acc=%.4f wall_s=%.2f\n",
           info.epoch, (double)info.learningRate, (double)info.trainLoss, (double)evalStats.loss,
           (double)evalStats.accuracy, wallS);
    fflush(stdout);
    clock_gettime(CLOCK_MONOTONIC, &g_epochT0);
}

/* mkdir -p: TCN_OUT may name a nested directory that does not exist yet. */
static void ensureDir(const char *dir) {
    char p[1024];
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

#ifdef ODT_MEM_PROFILE
typedef struct paramBytes {
    size_t params;
    size_t grads;
} paramBytes_t;

/* A weight-normed conv's walk gives v, g and bias; its derived w and the dW in w->grad are
 * resident too and are reached through layerParameters, once per conv (at g). */
static void addParameterBytes(const paramRef_t *ref, void *ctx) {
    paramBytes_t *bytes = ctx;
    bytes->params += calcBytesPerTensor(ref->parameter->param);
    bytes->grads += calcBytesPerTensor(ref->parameter->grad);
    if (ref->role == PARAM_ROLE_WEIGHT_NORM_G) {
        parameter_t *w = NULL;
        parameter_t *bias = NULL;
        (void)layerParameters(ref->layer, &w, &bias);
        bytes->params += calcBytesPerTensor(w->param);
        bytes->grads += calcBytesPerTensor(w->grad);
    }
}

static size_t optimizerStateBytes(const optimizer_t *optim) {
    size_t total = 0;
    for (size_t i = 0; i < optim->sizeStates; ++i) {
        const states_t *s = optim->states[i];
        for (size_t j = 0; j < s->statesPerParameter; ++j) {
            total += calcBytesPerTensor(s->stateBuffers[j]);
        }
    }
    return total;
}

/* The memory block: training memory excludes everything dataset-proportional (the loaded splits
 * and the train/val loader index arrays); the scheduler's numbers only when one was chosen. */
static void writeMemory(size_t heapPeak, size_t datasetBytes, size_t loaderIndexBytes,
                        const model_t *m, const optimizer_t *adamW, const rematScheduler_t *remat) {
    const size_t trainHeapPeak = heapPeak - datasetBytes - loaderIndexBytes;
    paramBytes_t bytes = {0};
    forEachTrainableParameter(m, addParameterBytes, &bytes);
    const size_t optState = optimizerStateBytes(adamW);
    fprintf(g_log,
            ",\n  \"memory\": {\"dataset_b\": %zu, \"loader_index_b\": %zu, "
            "\"heap_peak_b\": %zu, \"train_heap_peak_b\": %zu, \"params_b\": %zu, "
            "\"grads_b\": %zu, \"optstate_analytic_b\": %zu",
            datasetBytes, loaderIndexBytes, heapPeak, trainHeapPeak, bytes.params, bytes.grads,
            optState);
    printf("MEMORY dataset_b=%zu loader_index_b=%zu heap_peak_b=%zu train_heap_peak_b=%zu "
           "params_b=%zu grads_b=%zu optstate_analytic_b=%zu",
           datasetBytes, loaderIndexBytes, heapPeak, trainHeapPeak, bytes.params, bytes.grads,
           optState);
    if (remat != NULL) {
        rematReport_t r;
        rematSchedulerReport(remat, &r);
        fprintf(g_log,
                ", \"activations_peak_b\": %zu, \"wires_peak_b\": %zu, \"arena_b\": %zu, "
                "\"scratch_b\": %zu",
                r.activationsPeakBytes, r.peakLiveBytes, r.arenaBytes, r.scratchBytes);
        printf(" activations_peak_b=%zu wires_peak_b=%zu arena_b=%zu scratch_b=%zu",
               r.activationsPeakBytes, r.peakLiveBytes, r.arenaBytes, r.scratchBytes);
    }
    fprintf(g_log, "}");
    printf("\n");
}
#endif

/* ---- training ------------------------------------------------------------------------------- */

/* The recipe's train loader and optimizer, shared by the training run and the same-start run,
 * so that run uses exactly what training runs: batch 64, last partial batch dropped, a keyed
 * reshuffle per epoch; AdamW at the base LR (the moment template is cloned per buffer). */
static dataLoader_t *trainLoaderInit(void) {
    dataLoader_t *loader = dataLoaderInit(getTrainSample, getTrainSize, BATCH, NULL, NULL,
                                          /*shuffle*/ true, /*dropLast*/ true);
    dataLoaderSetReshufflePerEpoch(loader, true);
    return loader;
}

static optimizer_t *createAdamW(const model_t *m) {
    return adamWCreateOptim(BASE_LR, ADAM_BETA1, ADAM_BETA2, ADAM_EPS, WEIGHT_DECAY, m, g_q.floatQ,
                            (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});
}

/* trainingRun over the twin's recipe: validation after every epoch, the test set once at the end.
 * remat is the chosen scheduler or NULL. Writes <outDir>/c.json. */
static int runTraining(const model_t *m, size_t numParams, const tcnConfig_t *cfg,
                       trainingRng_t *rng, size_t datasetBytes, const rematSelection_t *sel,
                       rematScheduler_t *remat) {
    dataLoader_t *trainLoader = trainLoaderInit();
    dataLoader_t *valLoader = dataLoaderInit(getValSample, getValSize, 1, NULL, NULL,
                                             /*shuffle*/ false, /*dropLast*/ true);
    /* One index per sample: dataset-proportional like the splits themselves, so it is reported
     * apart from the training memory. */
    const size_t loaderIndexBytes = (getTrainSize() + getValSize()) * sizeof(size_t);

    optimizer_t *adamW = createAdamW(m);
    lrScheduler_t lrSched;
    stepLrInit(&lrSched, adamW, LR_STEP_EPOCHS, LR_GAMMA);

    ensureDir(cfg->outDir);
    char logPath[1100];
    snprintf(logPath, sizeof(logPath), "%s/c.json", cfg->outDir);
    g_log = fopen(logPath, "w");
    if (g_log == NULL) {
        fprintf(stderr, "ERROR: cannot open %s: %s\n", logPath, strerror(errno));
        return 1;
    }
    printf("epochs=%zu micro_batch=%zu seed=%u dropout=%.6g log=%s\n", cfg->epochs, cfg->microBatch,
           cfg->seed, (double)cfg->dropout, logPath);
    fprintf(g_log,
            "{\n"
            "  \"impl\": \"c\",\n"
            "  \"example\": \"" EXAMPLE_NAME "\",\n"
            "  \"config\": {\"epochs\": %zu, \"batch\": %d, \"lr\": %.6g, \"seed\": %u, "
            "\"optimizer\": \"adamw\", \"weight_decay\": %.6g, \"lr_schedule\": \"step\", "
            "\"step_size\": %d, \"gamma\": %.6g, \"adam_beta1\": %.6g, \"adam_beta2\": %.6g, "
            "\"adam_eps\": %.6g, \"norm\": \"%s\", \"dropout\": %.6g, \"num_params\": %zu, "
            "\"arm\": \"%s\", \"micro_batch\": %zu",
            cfg->epochs, BATCH, (double)BASE_LR, cfg->seed, WEIGHT_DECAY, LR_STEP_EPOCHS,
            (double)LR_GAMMA, ADAM_BETA1, ADAM_BETA2, ADAM_EPS, NORM_NAMES[cfg->norm],
            (double)cfg->dropout, numParams, ARM_NAMES[cfg->arm], cfg->microBatch);
    rematSelectPrintConfigKeys(g_log, sel);
    fprintf(g_log,
            ", \"toolchain\": \"%s\"},\n"
            "  \"epochs\": [\n",
            __VERSION__);
    fflush(g_log);

    const trainingRunOptions_t options = {.lrScheduler = &lrSched,
                                          .callback = epochCallback,
                                          .stopOnNonFiniteLoss = true,
                                          .microBatchSize = cfg->microBatch,
                                          .remat = remat,
                                          .rng = rng};
    struct timespec runT0;
    clock_gettime(CLOCK_MONOTONIC, &runT0);
    g_epochT0 = runT0;
    const trainingRunResult_t result =
        trainingRun(m, LOSS, trainLoader, valLoader, adamW, cfg->epochs, calculateGradsSequential,
                    inferenceWithLoss, &options);
#ifdef ODT_MEM_PROFILE
    const size_t heapPeak = memProfilePeakBytes();
#endif
    /* Created after the training peak is read, so its index array stays out of that peak. */
    dataLoader_t *testLoader = dataLoaderInit(getTestSample, getTestSize, 1, NULL, NULL,
                                              /*shuffle*/ false, /*dropLast*/ true);
    const epochStats_t test = evaluationEpochWithMetrics(
        m, CROSS_ENTROPY, testLoader, inferenceWithLoss, REDUCTION_MEAN, cfg->microBatch);
    const double wallS = secondsSince(&runT0);

    fprintf(g_log,
            "\n  ],\n"
            "  \"final\": {\"test_loss\": %.6f, \"test_acc\": %.6f, \"test_auc\": null, "
            "\"diverged\": %d, \"epochs_completed\": %zu}",
            (double)test.loss, (double)test.accuracy, result.stoppedOnNonFiniteLoss ? 1 : 0,
            result.epochsCompleted);
#ifdef ODT_MEM_PROFILE
    writeMemory(heapPeak, datasetBytes, loaderIndexBytes, m, adamW, remat);
#else
    (void)datasetBytes;
    (void)loaderIndexBytes;
#endif
    fprintf(g_log, "\n}\n");
    fclose(g_log);
    printf("FINAL test_loss=%.4f test_acc=%.4f wall_s=%.1f\n", (double)test.loss,
           (double)test.accuracy, wallS);
    /* A diverged run is a recorded result (final.diverged), not a failed program. */
    return 0;
}

/* ---- the same-start run --------------------------------------------------------------------- */

/* The slot of a walk entry's twin file <node name>.<slot>.npy, as c_layout names it. */
static const char *twinSlot(const paramRef_t *ref) {
    switch (ref->role) {
    case PARAM_ROLE_WEIGHT:
        return ref->layer->type == CONV1D && ref->layer->config->conv1d->weightNorm != NULL
                   ? "v"
                   : "weight";
    case PARAM_ROLE_WEIGHT_NORM_G:
        return "g";
    case PARAM_ROLE_NORM_SCALE:
        return "weight";
    case PARAM_ROLE_BIAS:
    case PARAM_ROLE_NORM_SHIFT:
        return "bias";
    default:
        fprintf(stderr,
                "ERROR: TCN_SAME_START: node %s holds a parameter the twin does not export\n",
                g_nodeNames[ref->layerIndex]);
        exit(1);
    }
}

/* "[d0, d1, ...]" of a shape, for messages. */
static void shapeText(char *buf, size_t size, const shape_t *s) {
    int len = snprintf(buf, size, "[");
    for (size_t d = 0; d < s->numberOfDimensions && len > 0 && (size_t)len < size; ++d) {
        len += snprintf(buf + len, size - (size_t)len, d == 0 ? "%zu" : ", %zu", s->dimensions[d]);
    }
    if (len > 0 && (size_t)len < size) {
        snprintf(buf + len, size - (size_t)len, "]");
    }
}

static bool sameDims(const shape_t *a, const shape_t *b) {
    if (a->numberOfDimensions != b->numberOfDimensions) {
        return false;
    }
    for (size_t d = 0; d < a->numberOfDimensions; ++d) {
        if (a->dimensions[d] != b->dimensions[d]) {
            return false;
        }
    }
    return true;
}

typedef struct twinLoad {
    const char *dir;
    size_t numFiles;
} twinLoad_t;

/* Copies each twin file into its walk tensor after checking that it exists, holds float32 and has
 * the tensor's shape. A weight-normed conv takes v and g, never w: every forward derives w, and
 * modelLoadStateDict refuses such a conv. */
static void loadTwinParameter(const paramRef_t *ref, void *ctx) {
    twinLoad_t *s = ctx;
    char path[1100];
    snprintf(path, sizeof(path), "%s/%s.%s.npy", s->dir, g_nodeNames[ref->layerIndex],
             twinSlot(ref));
    /* npyLoadFlat's own message on a missing file does not name it */
    struct stat st;
    if (stat(path, &st) != 0) {
        fprintf(stderr, "ERROR: TCN_SAME_START: %s not found\n", path);
        exit(1);
    }
    tensor_t *t = npyLoadFlat(path);
    tensor_t *param = ref->parameter->param;
    if (t->quantization->type != FLOAT32) {
        fprintf(stderr, "ERROR: TCN_SAME_START: %s is not float32\n", path);
        exit(1);
    }
    if (!sameDims(t->shape, param->shape)) {
        char got[96];
        char want[96];
        shapeText(got, sizeof(got), t->shape);
        shapeText(want, sizeof(want), param->shape);
        fprintf(stderr, "ERROR: TCN_SAME_START: %s holds %s, the model's tensor is %s\n", path, got,
                want);
        exit(1);
    }
    memcpy(param->data, t->data, calcNumberOfElementsByTensor(param) * sizeof(float));
    freeTensor(t);
    ++s->numFiles;
}

static void loadTwinState(const model_t *m, const char *dir) {
    twinLoad_t s = {.dir = dir};
    forEachTrainableParameter(m, loadTwinParameter, &s);
    printf("TCN_SAME_START: loaded %zu parameter tensors from %s\n", s.numFiles, dir);
}

static float g_stepLoss[SAME_START_MAX_STEPS];
static size_t g_stepsRecorded;

/* At micro-batch = batch each update is one grads call, so its loss is the update's batch mean.
 * The window holds at most SAME_START_MAX_STEPS updates, which bounds the index. */
static trainingStats_t *recordStepLoss(const model_t *model, lossConfig_t lossConfig,
                                       reduction_t forwardReduction, tensor_t *input,
                                       tensor_t *label, const trainingCall_t *call) {
    trainingStats_t *stats =
        calculateGradsSequential(model, lossConfig, forwardReduction, input, label, call);
    g_stepLoss[g_stepsRecorded++] = stats->loss;
    return stats;
}

static void writeNpy(const char *dir, const char *file, const float *data, const size_t *shape,
                     size_t ndim) {
    char path[1100];
    snprintf(path, sizeof(path), "%s/%s", dir, file);
    if (npyWriteFloat32(path, data, shape, ndim) != 0) {
        fprintf(stderr, "ERROR: cannot write %s\n", path);
        exit(1);
    }
}

/* <dir>/<NN>.<node name>.npy: every ReLU's forward output of the traced update, NN its node
 * index. Its backward passes the gradient exactly where the output is > 0, so these are C's
 * on/off decisions. */
static void reluOutputSink(void *ctx, size_t layerIdx, layerType_t layerType, const char *phase,
                           tensor_t *tensor) {
    if (layerType != RELU || strcmp(phase, "fwd") != 0) {
        return;
    }
    const shape_t *sh = tensor->shape;
    for (size_t d = 0; d < sh->numberOfDimensions; ++d) {
        if (sh->orderOfDimensions[d] != d) {
            fprintf(stderr, "ERROR: TCN_SAME_START_TRACE: ReLU node %zu output is permuted\n",
                    layerIdx);
            exit(1);
        }
    }
    char file[64];
    snprintf(file, sizeof(file), "%02zu.%s.npy", layerIdx, g_nodeNames[layerIdx]);
    writeNpy(ctx, file, (const float *)tensor->data, sh->dimensions, sh->numberOfDimensions);
}

static char g_reluDir[1100];

static trainingStats_t *tracedStep(const model_t *model, lossConfig_t lossConfig,
                                   reduction_t forwardReduction, tensor_t *input, tensor_t *label,
                                   const trainingCall_t *call) {
    trainingStats_t *stats = tracedGrads(model, lossConfig, forwardReduction, input, label,
                                         reluOutputSink, g_reluDir, call);
    g_stepLoss[g_stepsRecorded++] = stats->loss;
    return stats;
}

static size_t g_sameStartSteps;

static size_t sameStartSamples(void) {
    return g_sameStartSteps * BATCH;
}

/* <dir>/param<i>.npy, exp_avg<i>.npy and exp_avg_sq<i>.npy per walk entry in walk order: the
 * parameter and AdamW's first and second moments under torch's names. */
static void writeTrainingState(const optimizer_t *adamW, const char *dir) {
    ensureDir(dir);
    char file[48];
    for (size_t i = 0; i < adamW->sizeStates; ++i) {
        const size_t n[1] = {calcNumberOfElementsByParameter(adamW->parameter[i])};
        snprintf(file, sizeof(file), "param%02zu.npy", i);
        writeNpy(dir, file, (const float *)adamW->parameter[i]->param->data, n, 1);
        snprintf(file, sizeof(file), "exp_avg%02zu.npy", i);
        writeNpy(dir, file, (const float *)adamW->states[i]->stateBuffers[0]->data, n, 1);
        snprintf(file, sizeof(file), "exp_avg_sq%02zu.npy", i);
        writeNpy(dir, file, (const float *)adamW->states[i]->stateBuffers[1]->data, n, 1);
    }
}

/* <dir>/val_probs.npy: the softmax output of the first SAME_START_EVAL_ROWS validation samples,
 * [rows, classes]. */
static void writeValProbs(const model_t *m, const char *dir) {
    float *probs = reserveMemory(SAME_START_EVAL_ROWS * NUM_CLASSES * sizeof(float));
    for (size_t i = 0; i < SAME_START_EVAL_ROWS; ++i) {
        sample_t *s = getValSample(i);
        batchView_t itemView;
        tensor_t *out = inference(m, batchViewOf(&itemView, s->item));
        memcpy(probs + i * NUM_CLASSES, out->data, NUM_CLASSES * sizeof(float));
        freeTensor(out);
        freeSample(s);
    }
    writeNpy(dir, "val_probs.npy", probs, (const size_t[]){SAME_START_EVAL_ROWS, NUM_CLASSES}, 2);
    freeReservedMemory(probs);
}

/* The first cfg->sameStartSteps updates of the training run's epoch 0 from the twin's start: the
 * recipe's train loader shuffled under epoch 0's key, then trainingEpochDefault (the per-batch
 * code trainingRun runs) over a copy of it whose dataset ends after those updates, at the
 * recipe's AdamW and the epoch-0 LR. Writes <outDir>/step_losses.npy, the state after the last
 * update to <outDir>/state/ and <outDir>/val_probs.npy; with TCN_SAME_START_TRACE=1 also the
 * ReLU outputs to <outDir>/relu/. */
static int runSameStart(const model_t *m, const tcnConfig_t *cfg, trainingRng_t *rng) {
    if (getTrainSize() / BATCH < cfg->sameStartSteps) {
        fprintf(stderr, "ERROR: TCN_SAME_START: epoch 0 holds %zu updates, fewer than %zu\n",
                getTrainSize() / BATCH, cfg->sameStartSteps);
        exit(1);
    }
    if (getValSize() < SAME_START_EVAL_ROWS) {
        fprintf(stderr, "ERROR: TCN_SAME_START: val holds %zu samples, fewer than %d\n",
                getValSize(), SAME_START_EVAL_ROWS);
        exit(1);
    }
    loadTwinState(m, cfg->sameStartDir);
    dataLoader_t *trainLoader = trainLoaderInit();
    const rngKey_t shuffleKey = trainingRngShuffleKey(rng, trainLoader->reshufflePerEpoch);
    dataLoaderShuffle(trainLoader, &shuffleKey);
    g_sameStartSteps = cfg->sameStartSteps;
    dataLoader_t window = *trainLoader;
    window.getDatasetSize = sameStartSamples;

    optimizer_t *adamW = createAdamW(m);
    const trainingCall_t call = {.rng = rng};
    ensureDir(cfg->outDir);
    if (cfg->sameStartTrace) {
        snprintf(g_reluDir, sizeof(g_reluDir), "%s/relu", cfg->outDir);
        ensureDir(g_reluDir);
    }
    (void)trainingEpochDefault(m, LOSS, &window, adamW,
                               cfg->sameStartTrace ? tracedStep : recordStepLoss, REDUCTION_MEAN,
                               cfg->microBatch, &call, NULL);

    writeNpy(cfg->outDir, "step_losses.npy", g_stepLoss, (const size_t[]){g_stepsRecorded}, 1);
    char stateDir[1100];
    snprintf(stateDir, sizeof(stateDir), "%s/state", cfg->outDir);
    writeTrainingState(adamW, stateDir);
    writeValProbs(m, cfg->outDir);
    printf("TCN_SAME_START: %zu updates, loss %.6f -> %.6f, wrote step_losses.npy, state/ and "
           "val_probs.npy to %s\n",
           g_stepsRecorded, (double)g_stepLoss[0], (double)g_stepLoss[g_stepsRecorded - 1],
           cfg->outDir);
    freeDataLoader(trainLoader);
    return 0;
}

/* DRY_PLAN keys the scheduler to the training input [microBatch, 9, 128] FLOAT32 (its shape and
 * dtype only), so it loads no data. A training run loads the data before it builds the model, so
 * the heap mark after loading is the dataset's bytes. */
int main(void) {
    const tcnConfig_t cfg = readConfig();
    rematSelection_t sel;
    if (!rematSelectFromEnv(&sel, expectedLayers(&cfg))) {
        return 1;
    }
    if (cfg.sameStartDir != NULL && sel.chosen) {
        fprintf(stderr, "ERROR: REMAT_STORAGE, REMAT_PLAN, REMAT_BUDGET_B, DRY_PLAN and "
                        "DUMP_PROBLEM do not apply to a TCN_SAME_START run\n");
        return 1;
    }
    if (sel.dumpProblem) {
        fprintf(stderr, "ERROR: DUMP_PROBLEM=1: the planner accepts no LAST_STEP or "
                        "GROUPNORM layer; DRY_PLAN=1 prints the plan\n");
        return 1;
    }
    if (!sel.dryPlan && cfg.arm != TCN_ARM_FP32) {
        failUsage("8-bit training is not supported yet; only DRY_PLAN runs", "TCN_ARM",
                  ARM_NAMES[cfg.arm]);
    }

    size_t datasetBytes = 0;
    if (!sel.dryPlan) {
        loadDatasets(cfg.dataDir);
        datasetBytes = memProfileMark();
        printf("data: train %zu, val %zu, test %zu, [%d, %d], %d classes\n", getTrainSize(),
               getValSize(), getTestSize(), IN_CHANNELS, IN_LEN, NUM_CLASSES);
#ifdef ODT_MEM_PROFILE
        printf("MEMORY after load: live %zu, peak %zu\n", datasetBytes, memProfilePeakBytes());
#endif
    }

    trainingRng_t rng;
    trainingRngInit(&rng, cfg.seed);
    const model_t model = buildTcn(&cfg, &rng);
    const size_t numParams = checkModel(&model, &cfg);
    if (cfg.sameStartDir != NULL) {
        return runSameStart(&model, &cfg, &rng);
    }

    /* Zeroed, so the final deinit is a no-op when no scheduler was built. */
    rematScheduler_t remat = {0};
    if (sel.chosen) {
        size_t dims[3] = {cfg.microBatch, IN_CHANNELS, IN_LEN};
        size_t order[3] = {0, 1, 2};
        shape_t shape = {.dimensions = dims, .orderOfDimensions = order, .numberOfDimensions = 3};
        quantization_t q = {.type = FLOAT32};
        const tensor_t inputLike = {.shape = &shape, .quantization = &q};
        if (!rematSelectInit(&remat, &sel, EXAMPLE_NAME, &model, LOSS, &inputLike)) {
            return 1;
        }
        if (sel.dryPlan) {
            rematSelectPrintPlan(stdout, EXAMPLE_NAME, &sel, &remat);
            rematSchedulerDeinit(&remat);
            return 0;
        }
    }
    const int rc =
        runTraining(&model, numParams, &cfg, &rng, datasetBytes, &sel, sel.chosen ? &remat : NULL);
    rematSchedulerDeinit(&remat);
    return rc;
}
