#define SOURCE_FILE "har_classifier_train_c_bfp"

/* BFP epic #410 PR7 -- block-floating-point HAR conv classifier for the sweep
 * (knobs and log schema: examples/har_classifier/README.md; numerics contract:
 * docs/conventions/arithmetic-bfp.md).
 *
 *   - params: FLOAT32-init (#270) then requantizeTensorInPlace to BFP at
 *     (BFP_MANTISSA_BITS, BFP_EXPONENT_BITS); weights blocked per
 *     BFP_WEIGHT_BLOCK via resolveGroupShape (per-channel fallback when the
 *     size does not divide N -- conv1 at 32/64), biases per-tensor {1,0}.
 *   - wires: BFP_WIRE_BLOCK=float keeps FLOAT32 wires (arm A: the GEMM math
 *     still runs ARITH_BFP and stages the float operand per-tensor at the
 *     weight widths, arithmetic-bfp.md §5.4); tensor|N builds ONE BFP template PER WIRE,
 *     forward and dx resolved independently by resolveWireShape (6-element
 *     head wires always fall back to per-tensor -- recorded in wires_resolved).
 *     Under BFP wires + native math an input Quantization layer writes the
 *     input.out wire first, so the integer forward never sees a float; on
 *     the full-integer path the samples are pre-converted into that wire's
 *     format (--write-bfp-data) and the layer passes them straight through.
 *   - math: native = ARITH_BFP on the four GEMM slots; fq = those slots
 *     pinned ARITH_FLOAT32 (the GEMM fake-quant reference, NOT a whole-model
 *     twin: Relu/pools keep their BFP arms; the head is BFP_HEAD's).
 *   - head (BFP_HEAD, REQUIRED, no default): the Softmax forward + the
 *     combined CrossEntropy gradient p - y (Softmax's own backward is
 *     skipped). float: FLOAT32 Softmax forward (logits dequantized), CE
 *     value and p - y in float, ONE float -> BFP conversion onto the
 *     loss-grad wire (the Softmax's propLossQ); bfp: the integer Softmax and
 *     the integer p - y, no float on the gradient path (BFP wires only). The
 *     loss VALUE is float on both heads (monitoring, off the gradient path).
 *   - rounding: OUT_WRITE rounds by the OPERATION's mode, so the
 *     carriers are the math slots: forward/weightGrad/biasGrad HALF_AWAY
 *     (deterministic inference + staging), propLossMath SR_HALF_AWAY under
 *     BFP_ROUNDING=sr (dx packs; HALF_AWAY under det, HALF_EVEN under
 *     half_even), grad/state templates and the optimizer write-back likewise. The CE loss-grad pack
 * (both heads) rounds by the loss-grad wire's template, built with the same training-side mode.
 *   - grads / momentum: FLOAT32 by default; BFP_GRADS=1 / BFP_STATE=1 opt
 *     into per-tensor BFP storage (grouped BFP grads are rejected upstream).
 *     MFOLD=b folds the momentum into the grad buffer (optimizerSetMomentumFold):
 *     no momentum state, so it is rejected together with BFP_STATE=1.
 *   - optimizer: SGD-M via optimizerStep; updateMath FLOAT32 (#310).
 *   - the full-integer path (native math, BFP wires, BFP_GRADS=1 BFP_STATE=1;
 *     the bfp8full configs): the FULL gate checks at init that every layer
 *     and the SGD step declare the integer kernels (fullGateLayers /
 *     fullGateOptimizer below).
 *
 * Knobs: BFP_HEAD (required) BFP_MANTISSA_BITS BFP_EXPONENT_BITS
 * BFP_WEIGHT_BLOCK BFP_WIRE_BLOCK BFP_MATH BFP_GRADS BFP_STATE BFP_ROUNDING
 * (examples/_shared/param_gate.h)
 * + LR MOMENTUM EPOCHS SEED LR_SCHEDULE LR_MIN LOG_PATH
 * LOG_CODE_MOVEMENT (inherited) + NO_VAL HAR_DATA_DIR MFOLD (har_env.h). The SYM-only
 * knobs are ignored with a WARN. */

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#include "ArithmeticType.h"
#include "AvgPool1d.h"
#include "CalculateGradsSequential.h"
#include "Common.h"
#include "Conv1d.h"
#include "Conv1dApi.h"
#include "DataLoader.h"
#include "DataLoaderApi.h"
#include "FlattenApi.h"
#include "InferenceApi.h"
#include "Layer.h"
#include "LayerCommon.h"
#include "LayerQuant.h"
#include "Linear.h"
#include "LinearApi.h"
#include "LossFunction.h"
#include "LrScheduler.h"
#include "MaxPool1d.h"
#include "NPYLoaderApi.h"
#include "Optimizer.h"
#include "OptimizerApi.h"
#include "Pool1dApi.h"
#include "QuantLayerApi.h"
#include "Quantization.h"
#include "QuantizationApi.h"
#include "QuantizationLayer.h"
#include "RNG.h"
#include "Relu.h"
#include "ReluApi.h"
#include "Rounding.h"
#include "Sgd.h"
#include "SgdApi.h"
#include "Softmax.h"
#include "SoftmaxApi.h"
#include "StorageApi.h"
#include "Tensor.h"
#include "TensorApi.h"
#include "TensorConversion.h"
#include "TraceApi.h"
#include "TrainingLoopApi.h"

#include "bfp_dataset.h"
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

/* 3 x (Conv1d + ReLU + Pool) + Flatten + Linear + Softmax = 12 body layers,
 * behind an optional input Quantization layer (FLOAT32 -> BFP wire; a straight
 * pass for the full-integer path's pre-converted samples). It exists iff the wires are BFP and
 * the math is native (g_inLayer): under BFP_WIRE_BLOCK=float there is no BFP
 * wire to quantize into, and fq stays the unchanged GEMM fake-quant
 * reference. Every per-layer table below is indexed by BODY layer (0 =
 * conv1); model[] = {input layer?, body...}. */
#define MODEL_SIZE 12
#define MODEL_SIZE_MAX (MODEL_SIZE + 1)
_Static_assert(MODEL_SIZE == HAR_NUM_LAYERS, "HAR topology");
#define IN_ELEMS (IN_CHANNELS * LEN_INPUT)

static dataset_t g_trainDataset;
static dataset_t g_valDataset;
static dataset_t g_testDataset;

/* Runtime config (env-overridable). */
static float g_lr = 0.01f;
static float g_momentum = 0.9f;
static int g_epochs = 50;
static unsigned g_seed = 1;
static int g_useCosine = 0;         /* LR_SCHEDULE=cosine */
static float g_lrMin = 0.0f;        /* LR_MIN (cosine floor) */
static optimizer_t *g_optim = NULL; /* for per-epoch LR logging in epochCallback */
static bool g_noVal = false;        /* NO_VAL: no val split, no per-epoch evaluation */
/* MFOLD: off | b; given or not (only a given MFOLD calls optimizerSetMomentumFold). */
static momentumFold_t g_mfold = MFOLD_OFF;
static bool g_mfoldSet = false;

static bfpSweepConfig_t g_cfg;

/* Wire templates: trainer-owned, one per forward wire (g_outQ)
 * and one per dx wire (g_dxQ, NULL where the run never allocates one);
 * layers never own them. Under BFP_WIRE_BLOCK=float every slot is g_floatQ. */
static quantization_t *g_floatQ = NULL;
static quantization_t *g_gradQ = NULL; /* per-tensor BFP grad template when BFP_GRADS=1 */
static quantization_t *g_outQ[MODEL_SIZE];
static quantization_t *g_dxQ[MODEL_SIZE];
static groupShape_t g_outShape[MODEL_SIZE];
static groupShape_t g_dxShape[MODEL_SIZE];
/* The input layer's output wire; it has no dx (below conv1, the deepest
 * trainable layer). */
static size_t g_inLayer = 0; /* 1 iff model[0] is the input Quantization layer */
static size_t g_modelSize = MODEL_SIZE;
static quantization_t *g_inQ = NULL;
static groupShape_t g_inShape;

static const char *const kLayerNames[MODEL_SIZE] = {"conv1", "relu1",   "pool1",  "conv2",
                                                    "relu2", "pool2",   "conv3",  "relu3",
                                                    "pool3", "flatten", "linear", "softmax"};
/* Per-sample forward output elements of the fixed topology (mem_instrument.c). */
static const size_t kOutElems[MODEL_SIZE] = {2048, 2048, 1024, 2048, 2048, 1024,
                                             2048, 2048, 64,   64,   6,    6};
/* dx PRODUCED by layer k = its input elements; 0 = never allocated (conv1 is
 * the deepest trainable layer, #380 PR2). softmax's dx is the CE loss grad:
 * CrossEntropy's combined p - y replaces the Softmax backward and writes the
 * Softmax's dx wire (its propLossQ, 6 elements). */
static const size_t kDxElems[MODEL_SIZE] = {0,    2048, 2048, 1024, 2048, 2048,
                                            1024, 2048, 2048, 64,   64,   6};
static const bool kIsGemm[MODEL_SIZE] = {true, false, false, true,  false, false,
                                         true, false, false, false, true,  false};

static roundingMode_t trainingSideRounding(void) {
    switch (g_cfg.rounding) {
    case BFP_ROUNDING_SR:
        return SR_HALF_AWAY;
    case BFP_ROUNDING_DET:
        return HALF_AWAY;
    case BFP_ROUNDING_HALF_EVEN:
        return HALF_EVEN;
    }
    return HALF_AWAY;
}

static const char *trainingSideRoundingName(void) {
    switch (g_cfg.rounding) {
    case BFP_ROUNDING_SR:
        return "sr";
    case BFP_ROUNDING_DET:
        return "det";
    case BFP_ROUNDING_HALF_EVEN:
        return "half_even";
    }
    return "sr";
}

static quantization_t *makeWireTemplateRounded(groupShape_t gs, roundingMode_t mode) {
    if (g_cfg.wireMode == WIRE_BLOCK_FLOAT) {
        return g_floatQ;
    }
    if (gs.numGroups == 1) {
        return quantizationInitBfp(g_cfg.mantissaBits, g_cfg.exponentBits, mode);
    }
    return quantizationInitBfpGrouped(g_cfg.mantissaBits, g_cfg.exponentBits, mode, gs.numGroups,
                                      gs.groupSize);
}

static quantization_t *makeWireTemplate(groupShape_t gs) {
    return makeWireTemplateRounded(gs, HALF_AWAY);
}

#define SOFTMAX_IDX 11

static void buildWireTemplates(void) {
    g_floatQ = quantizationInitFloat();
    g_inLayer = (g_cfg.wireMode != WIRE_BLOCK_FLOAT && g_cfg.math == BFP_MATH_NATIVE) ? 1 : 0;
    g_modelSize = MODEL_SIZE + g_inLayer;
    if (g_inLayer) {
        g_inShape = resolveWireShape(IN_ELEMS, g_cfg.wireMode, g_cfg.wireSize);
        g_inQ = makeWireTemplate(g_inShape);
    }
    for (size_t i = 0; i < MODEL_SIZE; i++) {
        g_outShape[i] = resolveWireShape(kOutElems[i], g_cfg.wireMode, g_cfg.wireSize);
        g_outQ[i] = makeWireTemplate(g_outShape[i]);
        if (kDxElems[i] == 0) {
            g_dxShape[i] = (groupShape_t){.numGroups = 1, .groupSize = 0};
            g_dxQ[i] = NULL;
        } else {
            g_dxShape[i] = resolveWireShape(kDxElems[i], g_cfg.wireMode, g_cfg.wireSize);
            /* the loss-grad wire: CE packs p - y by this template's mode */
            g_dxQ[i] = (i == SOFTMAX_IDX)
                           ? makeWireTemplateRounded(g_dxShape[i], trainingSideRounding())
                           : makeWireTemplate(g_dxShape[i]);
        }
    }
    if (g_cfg.head == BFP_HEAD_FLOAT && g_outQ[SOFTMAX_IDX] != g_floatQ) {
        /* the float head keeps p in FLOAT32: no pack between Softmax and CE */
        freeQuantization(g_outQ[SOFTMAX_IDX]);
        g_outQ[SOFTMAX_IDX] = g_floatQ;
        g_outShape[SOFTMAX_IDX] = (groupShape_t){.numGroups = 1, .groupSize = 0};
    }
    if (g_cfg.bfpGrads) {
        g_gradQ =
            quantizationInitBfp(g_cfg.mantissaBits, g_cfg.exponentBits, trainingSideRounding());
    }
}

static void freeWireTemplates(void) {
    for (size_t i = 0; i < MODEL_SIZE; i++) {
        if (g_outQ[i] != g_floatQ) {
            freeQuantization(g_outQ[i]);
        }
        if (g_dxQ[i] != NULL && g_dxQ[i] != g_floatQ) {
            freeQuantization(g_dxQ[i]);
        }
    }
    if (g_gradQ != NULL) {
        freeQuantization(g_gradQ);
    }
    if (g_inQ != NULL) {
        freeQuantization(g_inQ);
    }
    freeQuantization(g_floatQ);
}

/* One layer's profile. layerQuantInitUniform derives the math
 * type AND copies the template's HALF_AWAY into every slot; the rounding
 * carriers are then set explicitly: forward/staging deterministic, dx packs
 * training-side. GEMM math is pinned by BFP_MATH regardless of wire dtype
 * (under float wires the derivation would silently yield FLOAT32). */
static layerQuant_t layerQuantFor(size_t i) {
    layerQuant_t lq;
    layerQuantInitUniform(&lq, g_outQ[i]);
    /* A layer with no dx wire never reads propLossQ; point it at the out
     * template so no float/BFP mix exists on paper. Flatten has no config at
     * all: its dx clones pool3.out's config (same N=64 -> same resolution). */
    lq.propLossQ = (g_dxQ[i] != NULL) ? g_dxQ[i] : g_outQ[i];
    lq.forwardMath.roundingMode = HALF_AWAY;
    lq.weightGradMath.roundingMode = HALF_AWAY;
    lq.biasGradMath.roundingMode = HALF_AWAY;
    lq.propLossMath.roundingMode = trainingSideRounding();
    if (kIsGemm[i]) {
        bool fq = (g_cfg.math == BFP_MATH_FQ);
        lq.forwardMath =
            (arithmetic_t){.type = fq ? ARITH_FLOAT32 : ARITH_BFP, .roundingMode = HALF_AWAY};
        lq.weightGradMath = lq.forwardMath;
        lq.biasGradMath = lq.forwardMath;
        lq.propLossMath = (arithmetic_t){.type = fq ? ARITH_FLOAT32 : ARITH_BFP,
                                         .roundingMode = trainingSideRounding()};
        lq.weightStorage = g_floatQ; /* #270: FLOAT32 init, requantized post-build */
        lq.biasStorage = g_floatQ;
        lq.weightGradStorage = g_cfg.bfpGrads ? g_gradQ : NULL;
        lq.biasGradStorage = g_cfg.bfpGrads ? g_gradQ : NULL;
        /* DYNAMIC_RESCALE: the only ACC mode that can never abort on a BFP
         * grad target (FIXED_SCALE aborts on mantissa overflow -- a coarse
         * config's FINDING must not become a crash). Also the required value
         * for a FLOAT32 target (executeOpValidateAccMode). */
        lq.weightGradAccMode = OUT_ACC_DYNAMIC_RESCALE;
        lq.biasGradAccMode = OUT_ACC_DYNAMIC_RESCALE;
    }
    if (i == SOFTMAX_IDX) {
        /* The head, explicit (BFP_HEAD; requireCrossEntropyHead validates the
         * tuple at init). propLossQ is the loss-grad wire; propLossMath
         * declares the combined p - y. float: FLOAT32 Softmax on the
         * (dequantized) logits, p FLOAT32, p - y float, one conversion onto
         * the wire. bfp: the integer Softmax and the integer p - y. */
        arithmeticType_t headMath = (g_cfg.head == BFP_HEAD_BFP) ? ARITH_BFP : ARITH_FLOAT32;
        lq.outputQ = g_outQ[i];
        lq.forwardMath = (arithmetic_t){.type = headMath, .roundingMode = HALF_AWAY};
        lq.propLossMath = (arithmetic_t){.type = headMath, .roundingMode = trainingSideRounding()};
    }
    return lq;
}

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

/* ---- Pre-converted BFP data (the full-integer path) ----------------------
 * The full-integer path trains on data converted ONCE, before training: the
 * samples into input.out's BFP format (the input Quantization layer then
 * passes them straight through), the one-hot labels into per-tensor BFP
 * (m, e) -- so no float data reaches a training step. `<trainer>
 * --write-bfp-data` (same env) writes them with the library's own FLOAT32 ->
 * BFP cell, bit-identical to the online input layer (examples/_shared/
 * bfp_dataset.h: ODTA files of ODTS tensor records); a training run of the
 * full-integer path reads them and fails fast when they are missing or not in
 * this run's format. Every other config reads the float .npy files. */
static bool fullIntegerPath(void);

static const char *const kSplits[3] = {"train", "val", "test"};

/* A long HAR_DATA_DIR stops here instead of opening a shortened path. */
static void requirePathFits(int written, size_t cap, const char *what) {
    if (written < 0 || (size_t)written >= cap) {
        fprintf(stderr, "ERROR: HAR_DATA_DIR=%s: the path of %s is too long (%zu bytes max)\n",
                harDataDir(), what, cap - 1);
        exit(1);
    }
}

static void bfpDataDir(char *buf, size_t len) {
    requirePathFits(snprintf(buf, len, "%s/bfp_m%u_e%u_w%s", harDataDir(),
                             (unsigned)g_cfg.mantissaBits, (unsigned)g_cfg.exponentBits,
                             g_cfg.wireBlockStr),
                    len, "the pre-converted BFP data dir");
}

static void bfpDataPath(char *buf, size_t len, const char *split, const char *xy) {
    char dir[1024];
    bfpDataDir(dir, sizeof(dir));
    requirePathFits(snprintf(buf, len, "%s/%s_%s.odta", dir, split, xy), len,
                    "a pre-converted BFP split");
}

static quantization_t *bfpLabelTemplate(void) {
    return quantizationInitBfp(g_cfg.mantissaBits, g_cfg.exponentBits, HALF_AWAY);
}

/* --write-bfp-data: converts the three float splits and exits. */
static int writeBfpData(void) {
    if (!fullIntegerPath()) {
        fprintf(stderr, "--write-bfp-data: only the full-integer path (native math, BFP wires, "
                        "BFP_GRADS=1 BFP_STATE=1) trains on pre-converted data\n");
        return 1;
    }
    char dir[1024];
    bfpDataDir(dir, sizeof(dir));
    if (mkdir(dir, 0755) != 0 && errno != EEXIST) {
        fprintf(stderr, "--write-bfp-data: cannot create %s\n", dir);
        return 1;
    }
    /* Every split is checked before any .odta is written: a bad val or test split must not leave
     * fresh train files next to stale ones from an earlier write. */
    tensorArray_t *items[3] = {NULL, NULL, NULL};
    tensorArray_t *classes[3] = {NULL, NULL, NULL};
    char path[1024];
    for (size_t s = 0; s < 3; s++) {
        /* NO_VAL writes no val_*.odta; a stale one from an earlier write is never read. */
        if (g_noVal && strcmp(kSplits[s], "val") == 0) {
            continue;
        }
        harSplitPath(path, sizeof(path), kSplits[s], "x");
        items[s] = npyLoad(path);
        harSplitPath(path, sizeof(path), kSplits[s], "y");
        classes[s] = npyLoad(path);
        harRequireSplit(items[s], classes[s], NUM_CLASSES, kSplits[s]);
    }
    quantization_t *labelQ = bfpLabelTemplate();
    for (size_t s = 0; s < 3; s++) {
        if (items[s] == NULL) {
            continue;
        }
        tensorArray_t *bfpItems = bfpDatasetConvert(items[s], g_inQ);
        tensorArray_t *bfpLabels = bfpDatasetOneHotLabels(classes[s], NUM_CLASSES, labelQ);
        bfpDataPath(path, sizeof(path), kSplits[s], "x");
        tensorArrayWriteFile(path, bfpItems);
        bfpDataPath(path, sizeof(path), kSplits[s], "y");
        tensorArrayWriteFile(path, bfpLabels);
        fprintf(stdout, "BFP DATA %s: %zu samples -> %s/%s_{x,y}.odta\n", kSplits[s],
                bfpItems->size, dir, kSplits[s]);
        freeTensorArray(bfpLabels);
        freeTensorArray(bfpItems);
        freeTensorArray(classes[s]);
        freeTensorArray(items[s]);
    }
    freeQuantization(labelQ);
    return 0;
}

static tensorArray_t *readBfpSplit(const char *split, const char *xy) {
    char path[1024];
    bfpDataPath(path, sizeof(path), split, xy);
    FILE *probe = fopen(path, "rb");
    if (probe == NULL) {
        fprintf(stderr,
                "BFP DATA MISSING: %s -- the full-integer path trains on pre-converted data; run "
                "this trainer once with --write-bfp-data (same env) first\n",
                path);
        exit(1);
    }
    fclose(probe);
    return tensorArrayReadFile(path);
}

/* Under NO_VAL no val file (npy or odta) is opened and g_valDataset stays empty. */
static void initDataSets(void) {
    if (fullIntegerPath()) {
        g_trainDataset.items = readBfpSplit("train", "x");
        g_trainDataset.labels = readBfpSplit("train", "y");
        if (!g_noVal) {
            g_valDataset.items = readBfpSplit("val", "x");
            g_valDataset.labels = readBfpSplit("val", "y");
        }
        g_testDataset.items = readBfpSplit("test", "x");
        g_testDataset.labels = readBfpSplit("test", "y");
        return;
    }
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

/* Init keys stay at the BODY index (0/3/6/10), not the model position, so
 * the native (13-layer) and fq/float-wire (12-layer) arms start from the same
 * weights. The input layer converts by its template's HALF_AWAY: no draws. */
static void buildModel(layer_t **fullModel, const trainingRng_t *rng) {
    if (g_inLayer) {
        layerQuant_t inLq = {.outputQ = g_inQ, .propLossQ = g_inQ}; /* no dx below conv1 */
        fullModel[0] = quantLayerInit(&inLq);
    }
    layer_t **model = fullModel + g_inLayer;
    layerQuant_t lq[MODEL_SIZE];
    for (size_t i = 0; i < MODEL_SIZE; i++) {
        lq[i] = layerQuantFor(i);
    }
    const rngKey_t initKey0 = trainingRngInitKey(rng, 0);
    const rngKey_t initKey3 = trainingRngInitKey(rng, 3);
    const rngKey_t initKey6 = trainingRngInitKey(rng, 6);
    const rngKey_t initKey10 = trainingRngInitKey(rng, 10);
    model[0] = conv1dLayerInit(&(conv1dInit_t){.inChannels = IN_CHANNELS,
                                               .outChannels = C1_OUT,
                                               .kernelSize = C1_K,
                                               .padding = SAME,
                                               .weightInit.key = &initKey0},
                               &lq[0]);
    model[1] = reluLayerInit(&lq[1]);
    model[2] = maxPool1dLayerInit(
        &(maxPool1dInit_t){
            .kernelSize = 2, .stride = 2, .inputChannels = C1_OUT, .inputLength = LEN_INPUT},
        &lq[2]);
    model[3] = conv1dLayerInit(&(conv1dInit_t){.inChannels = C1_OUT,
                                               .outChannels = C2_OUT,
                                               .kernelSize = C2_K,
                                               .padding = SAME,
                                               .weightInit.key = &initKey3},
                               &lq[3]);
    model[4] = reluLayerInit(&lq[4]);
    model[5] = maxPool1dLayerInit(
        &(maxPool1dInit_t){
            .kernelSize = 2, .stride = 2, .inputChannels = C2_OUT, .inputLength = LEN_INPUT / 2},
        &lq[5]);
    model[6] = conv1dLayerInit(&(conv1dInit_t){.inChannels = C2_OUT,
                                               .outChannels = C3_OUT,
                                               .kernelSize = C3_K,
                                               .padding = SAME,
                                               .weightInit.key = &initKey6},
                               &lq[6]);
    model[7] = reluLayerInit(&lq[7]);
    model[8] = avgPool1dLayerInit(
        &(avgPool1dInit_t){.kernelSize = LEN_INPUT / 4, .stride = LEN_INPUT / 4}, &lq[8]);
    model[9] = flattenLayerInit();
    model[10] = linearLayerInit(&(linearInit_t){.inFeatures = C3_OUT,
                                                .outFeatures = NUM_CLASSES,
                                                .weightInit.key = &initKey10},
                                &lq[10]);
    model[11] = softmaxLayerInit(&lq[11]);
}

static quantization_t *buildBfpWeightQuant(groupShape_t gs) {
    if (gs.numGroups == 1) {
        return quantizationInitBfp(g_cfg.mantissaBits, g_cfg.exponentBits, HALF_AWAY);
    }
    return quantizationInitBfpGrouped(g_cfg.mantissaBits, g_cfg.exponentBits, HALF_AWAY,
                                      gs.numGroups, gs.groupSize);
}

/* Weights -> BFP grouped per BFP_WEIGHT_BLOCK (resolveGroupShape on the
 * tensor's own N/outCh), biases -> per-tensor BFP; HALF_AWAY templates
 * (deterministic initial encode). Every template is freed right after
 * its one requantizeTensorInPlace (which deep-clones it). */
static void requantizeParamsToBfp(layer_t **model) {
    quantization_t *biasQ = quantizationInitBfp(g_cfg.mantissaBits, g_cfg.exponentBits, HALF_AWAY);
    const size_t convIdx[3] = {0, 3, 6};
    for (size_t k = 0; k < 3; k++) {
        conv1dConfig_t *cfg = model[convIdx[k]]->config->conv1d;
        tensor_t *w = cfg->weights->param;
        groupShape_t gs =
            resolveGroupShape(calcNumberOfElementsByTensor(w), w->shape->dimensions[0],
                              g_cfg.weightMode, g_cfg.weightSize);
        quantization_t *weightQ = buildBfpWeightQuant(gs);
        requantizeTensorInPlace(w, weightQ);
        freeQuantization(weightQ);
        if (cfg->bias != NULL) {
            requantizeTensorInPlace(cfg->bias->param, biasQ);
        }
    }
    linearConfig_t *fc = model[10]->config->linear;
    tensor_t *lw = fc->weights->param;
    groupShape_t linGs =
        resolveGroupShape(calcNumberOfElementsByTensor(lw), lw->shape->dimensions[0],
                          g_cfg.weightMode, g_cfg.weightSize);
    quantization_t *linWeightQ = buildBfpWeightQuant(linGs);
    requantizeTensorInPlace(lw, linWeightQ);
    freeQuantization(linWeightQ);
    requantizeTensorInPlace(fc->bias->param, biasQ);
    freeQuantization(biasQ);
}

/* ---- Gates -------------------------------------------------------------- */

typedef struct paramGateCtx {
    bool isGrad;
    int count;
    int fails;
} paramGateCtx_t;

/* PARAM gate: every trainable weight/bias tensor is BFP at
 * (m, e), in the group SHAPE BFP_WEIGHT_BLOCK should have produced for that
 * specific tensor (weights: resolveGroupShape on the tensor's own N/outCh;
 * biases: always per-tensor {1,0}) -- an independent recheck of what
 * requantizeParamsToBfp built, via the same shared helper. GRAD gate:
 * every trainable grad tensor is FLOAT32 (BFP_GRADS=0) or per-tensor BFP at
 * (m, e) (BFP_GRADS=1). The per-tensor check itself is
 * examples/_shared/param_gate.c (#417); this sink only filters, counts and
 * reports. */
static void paramGateSink(void *ctxVoid, size_t layerIdx, layerType_t layerType, const char *phase,
                          tensor_t *tensor) {
    if (layerType != LINEAR && layerType != CONV1D) {
        return;
    }
    paramGateCtx_t *ctx = ctxVoid;

    paramGateExpect_t expect;
    if (ctx->isGrad) {
        expect = g_cfg.bfpGrads ? (paramGateExpect_t){.type = BFP,
                                                      .bits = g_cfg.mantissaBits,
                                                      .exponentBits = g_cfg.exponentBits,
                                                      .shape = {.numGroups = 1, .groupSize = 0}}
                                : (paramGateExpect_t){.type = FLOAT32};
    } else {
        bool isBias = strstr(phase, ".bias") != NULL;
        groupShape_t shape;
        if (isBias) {
            shape = (groupShape_t){.numGroups = 1, .groupSize = 0};
        } else {
            size_t N = calcNumberOfElementsByTensor(tensor);
            size_t outCh = tensor->shape->dimensions[0];
            shape = resolveGroupShape(N, outCh, g_cfg.weightMode, g_cfg.weightSize);
        }
        expect = (paramGateExpect_t){.type = BFP,
                                     .bits = g_cfg.mantissaBits,
                                     .exponentBits = g_cfg.exponentBits,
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

/* STATE gate (new for BFP: state dtype is a sweep axis). Every momentum buffer
 * is FLOAT32 (BFP_STATE=0) or per-tensor BFP at (m, e) (BFP_STATE=1); 8 total. */
static int stateGate(optimizer_t *optim) {
    if (g_mfold == MFOLD_B) {
        if (optim->states != NULL) {
            fprintf(stderr, "GATE FAIL: MFOLD=b left a momentum state allocated\n");
            return 2;
        }
        fprintf(stdout, "STATE GATE PASS: state=folded (no momentum state)\n");
        return 0;
    }
    if (optim->states == NULL) {
        fprintf(stderr, "GATE FAIL: optimizer has no momentum state (MOMENTUM must be > 0)\n");
        return 2;
    }
    int count = 0, fails = 0;
    for (size_t i = 0; i < optim->sizeStates; i++) {
        states_t *s = optim->states[i];
        for (size_t j = 0; j < s->statesPerParameter; j++) {
            paramGateExpect_t expect =
                g_cfg.bfpState ? (paramGateExpect_t){.type = BFP,
                                                     .bits = g_cfg.mantissaBits,
                                                     .exponentBits = g_cfg.exponentBits,
                                                     .shape = {.numGroups = 1, .groupSize = 0}}
                               : (paramGateExpect_t){.type = FLOAT32};
            char msg[160];
            if (!paramGateCheck(s->stateBuffers[j], &expect, msg, sizeof(msg))) {
                fprintf(stderr, "GATE FAIL: momentum state %zu/%zu %s\n", i, j, msg);
                fails++;
            } else {
                count++;
            }
        }
    }
    if (fails != 0 || count != 8) {
        fprintf(stderr, "STATE GATE FAILED (ok=%d fails=%d, expected 8)\n", count, fails);
        return 2;
    }
    fprintf(stdout, "STATE GATE PASS: momentum=%s (8 checks)\n",
            g_cfg.bfpState ? "BFP per-tensor" : "FLOAT32");
    return 0;
}

/* FULL gate: the integer training path (native math, BFP wires, BFP_GRADS=1,
 * BFP_STATE=1 -- the bfp8full configs) is integer only if every layer DECLARES it:
 * the kernels dispatch on these config fields, and a slot left FLOAT32 (or a
 * GEMM grad under the fixed-scale mode, which keeps the float bridge) would run
 * a float kernel silently. Checked at init on the built model and optimizer,
 * next to the PARAM/GRAD/STATE gates (storage) and before the first-step WIRE
 * gate (wire shapes): the input layer is the Quantization boundary; every body
 * slot is ARITH_BFP on BFP wires except the head's, which BFP_HEAD decides
 * (float: FLOAT32 Softmax + p - y, FLOAT32 p, BFP loss-grad wire); the SGD step
 * takes its integer ops (lr and momentum encoded, no weight decay). */
static bool fullIntegerPath(void) {
    return g_inLayer && g_cfg.bfpGrads && g_cfg.bfpState;
}

typedef struct fullGateCtx {
    int count;
    int fails;
} fullGateCtx_t;

static void fullGateExpect(fullGateCtx_t *g, size_t layerIdx, const char *what, bool ok) {
    if (ok) {
        g->count++;
        return;
    }
    fprintf(stderr, "FULL GATE FAIL: layer %zu %s\n", layerIdx, what);
    g->fails++;
}

static void fullGateMath(fullGateCtx_t *g, size_t layerIdx, const char *slot, arithmetic_t math,
                         arithmeticType_t expected) {
    char what[96];
    snprintf(what, sizeof(what), "%s is arithmetic %d, expected %d", slot, (int)math.type,
             (int)expected);
    fullGateExpect(g, layerIdx, what, math.type == expected);
}

static void fullGateWire(fullGateCtx_t *g, size_t layerIdx, const char *slot,
                         const quantization_t *q, qtype_t expected) {
    char what[96];
    snprintf(what, sizeof(what), "%s is %s, expected %s", slot,
             q == NULL ? "NULL" : quantTypeToString(q->type), quantTypeToString(expected));
    fullGateExpect(g, layerIdx, what, q != NULL && q->type == expected);
}

static int fullGateReport(const fullGateCtx_t *g, const char *what) {
    if (g->fails != 0) {
        fprintf(stderr, "FULL GATE FAILED: %s (ok=%d fails=%d)\n", what, g->count, g->fails);
        return 2;
    }
    fprintf(stdout, "FULL GATE PASS: %s, head=%s (%d checks)\n", what,
            (g_cfg.head == BFP_HEAD_BFP) ? "bfp" : "float", g->count);
    fflush(stdout);
    return 0;
}

/* The layers, right after the model is built (before any data loads). */
static int fullGateLayers(layer_t **model) {
    fullGateCtx_t g = {.count = 0, .fails = 0};
    const arithmeticType_t headMath = (g_cfg.head == BFP_HEAD_BFP) ? ARITH_BFP : ARITH_FLOAT32;
    const qtype_t headOut = (g_cfg.head == BFP_HEAD_BFP) ? BFP : FLOAT32;
    fullGateExpect(&g, 0, "is not the input Quantization layer", model[0]->type == QUANTIZATION);
    if (model[0]->type == QUANTIZATION) {
        fullGateWire(&g, 0, "outputQ", model[0]->config->quantization->outputQ, BFP);
    }
    for (size_t i = 1; i < g_modelSize; i++) {
        layer_t *l = model[i];
        switch (l->type) {
        case CONV1D:
        case LINEAR: {
            bool conv = (l->type == CONV1D);
            conv1dConfig_t *c = conv ? l->config->conv1d : NULL;
            linearConfig_t *f = conv ? NULL : l->config->linear;
            fullGateMath(&g, i, "forwardMath", conv ? c->forwardMath : f->forwardMath, ARITH_BFP);
            fullGateMath(&g, i, "weightGradMath", conv ? c->weightGradMath : f->weightGradMath,
                         ARITH_BFP);
            fullGateMath(&g, i, "biasGradMath", conv ? c->biasGradMath : f->biasGradMath,
                         ARITH_BFP);
            fullGateMath(&g, i, "propLossMath", conv ? c->propLossMath : f->propLossMath,
                         ARITH_BFP);
            fullGateExpect(&g, i, "weightGradAccMode is not OUT_ACC_DYNAMIC_RESCALE",
                           (conv ? c->weightGradAccMode : f->weightGradAccMode) ==
                               OUT_ACC_DYNAMIC_RESCALE);
            fullGateExpect(&g, i, "biasGradAccMode is not OUT_ACC_DYNAMIC_RESCALE",
                           (conv ? c->biasGradAccMode : f->biasGradAccMode) ==
                               OUT_ACC_DYNAMIC_RESCALE);
            fullGateWire(&g, i, "outputQ", conv ? c->outputQ : f->outputQ, BFP);
            fullGateWire(&g, i, "propLossQ", conv ? c->propLossQ : f->propLossQ, BFP);
            break;
        }
        case RELU:
            fullGateMath(&g, i, "forwardMath", l->config->relu->forwardMath, ARITH_BFP);
            fullGateMath(&g, i, "propLossMath", l->config->relu->propLossMath, ARITH_BFP);
            fullGateWire(&g, i, "outputQ", l->config->relu->outputQ, BFP);
            fullGateWire(&g, i, "propLossQ", l->config->relu->propLossQ, BFP);
            break;
        case MAXPOOL1D:
            fullGateMath(&g, i, "forwardMath", l->config->maxPool1d->forwardMath, ARITH_BFP);
            fullGateMath(&g, i, "propLossMath", l->config->maxPool1d->propLossMath, ARITH_BFP);
            fullGateWire(&g, i, "outputQ", l->config->maxPool1d->outputQ, BFP);
            fullGateWire(&g, i, "propLossQ", l->config->maxPool1d->propLossQ, BFP);
            break;
        case AVGPOOL1D:
            fullGateMath(&g, i, "forwardMath", l->config->avgPool1d->forwardMath, ARITH_BFP);
            fullGateMath(&g, i, "propLossMath", l->config->avgPool1d->propLossMath, ARITH_BFP);
            fullGateWire(&g, i, "outputQ", l->config->avgPool1d->outputQ, BFP);
            fullGateWire(&g, i, "propLossQ", l->config->avgPool1d->propLossQ, BFP);
            break;
        case FLATTEN: /* no config: payload and exponents pass through */
            break;
        case SOFTMAX:
            fullGateExpect(&g, i, "the Softmax is not the last layer", i == g_modelSize - 1);
            fullGateMath(&g, i, "forwardMath (head)", l->config->softmax->forwardMath, headMath);
            fullGateMath(&g, i, "propLossMath (head)", l->config->softmax->propLossMath, headMath);
            fullGateWire(&g, i, "outputQ (head)", l->config->softmax->outputQ, headOut);
            fullGateWire(&g, i, "propLossQ (loss-grad wire)", l->config->softmax->propLossQ, BFP);
            break;
        default:
            fullGateExpect(&g, i, "has a layer type the integer path does not know", false);
            break;
        }
    }
    return fullGateReport(&g,
                          "integer forward + backward (input layer, every layer's math + wires, "
                          "GEMM grad accumulate mode)");
}

/* The optimizer, right after its creation: the SGD step takes its integer ops. */
static int fullGateOptimizer(optimizer_t *optim) {
    fullGateCtx_t g = {.count = 0, .fails = 0};
    sgd_t *sgd = (optim->type == SGD_M) ? optim->impl->sgd : NULL;
    fullGateExpect(&g, g_modelSize, "optimizer is not SGD-M", sgd != NULL);
    if (sgd != NULL) {
        fullGateExpect(&g, g_modelSize, "SGD lr has no integer encoding",
                       sgd->learningRateIntValid);
        fullGateExpect(&g, g_modelSize, "SGD momentum has no integer encoding",
                       !sgd->momentumIsZero && sgd->momentumIntValid);
        fullGateExpect(&g, g_modelSize, "SGD weight decay is nonzero", !sgd->weightDecayIsNonzero);
    }
    return fullGateReport(&g, "integer SGD step (lr + momentum encoded, no weight decay)");
}

/* The data, right after it loads: every sample is BFP in exactly input.out's
 * storage format (so the input layer passes it straight through -- any other
 * format would be re-blocked through float), every label an exact BFP
 * one-hot. One failure line per split and kind (not per sample). */
static void fullGateSplit(fullGateCtx_t *g, const char *split, const dataset_t *d) {
    const bfpQConfig_t *inQC = g_inQ->qConfig;
    size_t badItems = 0, badLabels = 0;
    for (size_t i = 0; i < d->items->size; i++) {
        tensor_t *x = d->items->array[i];
        const bfpQConfig_t *qc = x->quantization->type == BFP ? x->quantization->qConfig : NULL;
        bool ok = qc != NULL && qc->mantissaBits == inQC->mantissaBits &&
                  qc->exponentBits == inQC->exponentBits && qc->numGroups == inQC->numGroups &&
                  qc->groupSize == inQC->groupSize && x->shape->numberOfDimensions == 2 &&
                  x->shape->dimensions[0] == IN_CHANNELS && x->shape->dimensions[1] == LEN_INPUT;
        badItems += ok ? 0 : 1;
    }
    for (size_t i = 0; i < d->labels->size; i++) {
        tensor_t *y = d->labels->array[i];
        size_t cls;
        bool ok = calcNumberOfElementsByTensor(y) == NUM_CLASSES && bfpOneHotClass(y, &cls);
        badLabels += ok ? 0 : 1;
    }
    char what[160];
    snprintf(what, sizeof(what), "dataset %s: %zu of %zu samples not BFP in input.out's format",
             split, badItems, d->items->size);
    fullGateExpect(g, 0, what, badItems == 0 && d->items->size > 0);
    snprintf(what, sizeof(what), "dataset %s: %zu of %zu labels not an exact BFP one-hot", split,
             badLabels, d->labels->size);
    fullGateExpect(g, 0, what, badLabels == 0);
    /* The x and y .odta files are read separately and nothing ties their counts; training would
     * index past the shorter array. */
    snprintf(what, sizeof(what), "dataset %s: %s_x.odta has %zu samples but %s_y.odta has %zu",
             split, split, d->items->size, split, d->labels->size);
    fullGateExpect(g, 0, what, d->labels->size == d->items->size);
}

static int fullGateDataset(void) {
    fullGateCtx_t g = {.count = 0, .fails = 0};
    fullGateSplit(&g, "train", &g_trainDataset);
    if (!g_noVal) {
        fullGateSplit(&g, "val", &g_valDataset);
    }
    fullGateSplit(&g, "test", &g_testDataset);
    return fullGateReport(&g, "pre-converted data (samples BFP in input.out's format, labels exact "
                              "BFP one-hots)");
}

typedef struct groupLogInfo {
    groupShape_t conv1, conv2, conv3, linear;
    size_t overheadBytes;
} groupLogInfo_t;

/* Reads the ACTUAL post-requantize group shape off each of the 8 trainable
 * param tensors -- single source of truth, no separate bookkeeping to drift
 * from what requantizeParamsToBfp actually built -- for the log's
 * "groups_resolved" (the 4 weight tensors) and "group_overhead_b" (all 8:
 * weights AND biases, since even a per-tensor {1,0} tensor carries one u8
 * exponent of metadata; honest accuracy-per-byte accounting
 * requires it). */
static groupLogInfo_t computeGroupLogInfo(layer_t **model) {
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
        .overheadBytes = packedMetadataBytes(BFP, totalGroups),
    };
}

static void emitWiresResolved(FILE *f) {
    fputs("{", f);
    if (g_inLayer) {
        fprintf(f, "\"input.out\": [%zu, %zu], ", g_inShape.numGroups, g_inShape.groupSize);
    }
    for (size_t i = 0; i < MODEL_SIZE; i++) {
        fprintf(f, "%s\"%s.out\": [%zu, %zu]", i == 0 ? "" : ", ", kLayerNames[i],
                g_outShape[i].numGroups, g_outShape[i].groupSize);
        if (kDxElems[i] != 0) {
            fprintf(f, ", \"%s.dx\": [%zu, %zu]", kLayerNames[i], g_dxShape[i].numGroups,
                    g_dxShape[i].groupSize);
        }
    }
    fputs("}", f);
}

#ifdef ODT_MEM_PROFILE
static size_t gradMetadataBytes(optimizer_t *o) {
    size_t bytes = 0;
    for (size_t i = 0; i < o->sizeStates; i++) {
        quantization_t *q = o->parameter[i]->grad->quantization;
        if (q->type != FLOAT32) {
            bytes += packedMetadataBytes(q->type, viewQShape(q).numGroups);
        }
    }
    return bytes;
}

static size_t stateMetadataBytes(optimizer_t *o) {
    if (o->states == NULL) {
        return 0;
    }
    size_t bytes = 0;
    for (size_t i = 0; i < o->sizeStates; i++) {
        for (size_t j = 0; j < o->states[i]->statesPerParameter; j++) {
            quantization_t *q = o->states[i]->stateBuffers[j]->quantization;
            if (q->type != FLOAT32) {
                bytes += packedMetadataBytes(q->type, viewQShape(q).numGroups);
            }
        }
    }
    return bytes;
}

/* Wire profiles for mem_instrument, read off the templates the
 * trainer actually built; numGroups is derived from the wire's N exactly as
 * the allocators do. Slot dx[11] is the CE loss grad (6 elements) on the
 * Softmax's dx wire. */
static harWireProfile_t profileFrom(const quantization_t *q, size_t elems) {
    if (q->type == FLOAT32) {
        return (harWireProfile_t){.present = true, .type = FLOAT32, .bits = 32, .numGroups = 0};
    }
    qShapeView_t v = viewQShape(q);
    return (harWireProfile_t){.present = true,
                              .type = BFP,
                              .bits = v.qBits,
                              .numGroups = (v.groupSize == 0) ? 1 : elems / v.groupSize};
}

static void fillWireProfiles(harWireProfile_t out[HAR_NUM_LAYERS],
                             harWireProfile_t dx[HAR_NUM_LAYERS]) {
    for (size_t i = 0; i < MODEL_SIZE; i++) {
        out[i] = profileFrom(g_outQ[i], kOutElems[i]);
        dx[i] = (kDxElems[i] == 0) ? (harWireProfile_t){.present = false}
                                   : profileFrom(g_dxQ[i], kDxElems[i]);
    }
}
#endif /* ODT_MEM_PROFILE */

static FILE *g_log_file = NULL;
static int g_first_epoch = 1;
static struct timespec g_epoch_t0;
static float g_firstTrainLoss = -1.0f;
static float g_lastTrainLoss = -1.0f;

/* #279 code-movement instrumentation (opt-in via LOG_CODE_MOVEMENT, off by
 * default so the mem study / bit-parity runs are untouched). */
static int g_trackMovement = 0;
static uint8_t *g_wsnap = NULL; /* previous-epoch snapshot of all packed-BFP param bytes */
static size_t g_wsnapLen = 0;

/* Fraction of trainable packed-BFP param STORAGE bytes that changed since the
 * previous epoch. This is the direct #279 dead-zone signal: HALF_AWAY freezes
 * the codes once the FLOAT32 grad step goes sub-ULP (-> collapses to 0), while
 * seeded SR_HALF_AWAY keeps dithering them (-> stays > 0). Byte-granular (a
 * packed byte holds several sub-byte mantissas) so it answers "did any code in this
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

/* Headroom preflight gate: every GEMM product op and every BFP sum op of the fixed
 * topology, checked with the kernels' own segment rule BEFORE the dataset
 * loads. run 0 = per-tensor operand; a FLOAT32 operand stages per-tensor at
 * the weight widths (arithmetic-bfp.md §5.4 Decision 1) -> run 0 as well. Skipped under fq (no
 * int32 partials). The kernel guards stay authoritative (defense in depth). */
static size_t runOf(groupShape_t gs) {
    return gs.groupSize; /* 0 for per-tensor, the guards' convention */
}

static void headroomPreflight(void) {
    if (g_cfg.math == BFP_MATH_FQ) {
        return;
    }
    uint8_t m = g_cfg.mantissaBits;
    /* Weight runs from the same policy the requantize will apply. */
    size_t wRun[4] = {runOf(resolveGroupShape(1008, 16, g_cfg.weightMode, g_cfg.weightSize)),
                      runOf(resolveGroupShape(2560, 32, g_cfg.weightMode, g_cfg.weightSize)),
                      runOf(resolveGroupShape(6144, 64, g_cfg.weightMode, g_cfg.weightSize)),
                      runOf(resolveGroupShape(384, 6, g_cfg.weightMode, g_cfg.weightSize))};
    bool bfpWires = (g_cfg.wireMode != WIRE_BLOCK_FLOAT);
    /* input-wire run per GEMM: input.out (staged per-tensor without the input
     * layer), pool1.out, pool2.out, flatten.out */
    size_t inRun[4] = {g_inLayer ? runOf(g_inShape) : 0, bfpWires ? runOf(g_outShape[2]) : 0,
                       bfpWires ? runOf(g_outShape[5]) : 0, bfpWires ? runOf(g_outShape[9]) : 0};
    /* dY entering each GEMM's backward = dx produced by the layer above:
     * relu1.dx, relu2.dx, relu3.dx, and the loss grad (softmax.dx). */
    size_t dyRun[4] = {bfpWires ? runOf(g_dxShape[1]) : 0, bfpWires ? runOf(g_dxShape[4]) : 0,
                       bfpWires ? runOf(g_dxShape[7]) : 0,
                       bfpWires ? runOf(g_dxShape[SOFTMAX_IDX]) : 0};
    static const size_t fwdK[4] = {63, 80, 96, 64};   /* inCh*K, inFeatures */
    static const size_t wgradK[4] = {128, 64, 32, 1}; /* L of the output, batch 1 for linear */
    static const size_t dxK[4] = {0, 160, 192, 6};    /* outCh*K; conv1 has no dx */
    static const char *const names[4] = {"conv1", "conv2", "conv3", "linear"};
    for (size_t g = 0; g < 4; g++) {
        if (!bfpBlockHeadroomFits(m, m, wRun[g], inRun[g], fwdK[g])) {
            fprintf(stderr,
                    "PREFLIGHT FAIL: %s forward -- (m=%u, weight block, input block) would "
                    "overflow the int32 block partial over K=%zu (#227 headroom)\n",
                    names[g], m, fwdK[g]);
            exit(1);
        }
        if (!bfpBlockHeadroomFits(m, m, dyRun[g], inRun[g], wgradK[g])) {
            fprintf(stderr, "PREFLIGHT FAIL: %s weightGrad -- headroom over L=%zu\n", names[g],
                    wgradK[g]);
            exit(1);
        }
        if (dxK[g] != 0 && !bfpBlockHeadroomFits(m, m, dyRun[g], wRun[g], dxK[g])) {
            fprintf(stderr, "PREFLIGHT FAIL: %s dx -- headroom over outCh*K=%zu\n", names[g],
                    dxK[g]);
            exit(1);
        }
        if (bfpWires && !bfpSumHeadroomFits(m, dyRun[g], wgradK[g])) {
            fprintf(stderr, "PREFLIGHT FAIL: %s biasGrad -- sum headroom over L=%zu\n", names[g],
                    wgradK[g]);
            exit(1);
        }
    }
    if (bfpWires && !bfpSumHeadroomFits(m, runOf(g_outShape[7]), 32)) {
        fprintf(stderr, "PREFLIGHT FAIL: avgpool forward -- sum headroom over K=32\n");
        exit(1);
    }
    fprintf(stdout, "PREFLIGHT PASS: headroom ok for m=%u at every HAR reduction\n", m);
}

/* ---- First-real-step wire gate ------------------------------------------ */
/* Slots by BODY index b: [0,12) fwd@b, [12] lossgrad, [13,24) agrad@b (the
 * backward runs linear down to conv1, the deepest trainable layer), [24] fwd
 * of the input layer. agrad never fires for the input layer: no dx below conv1. */
#define WIRE_EVENTS_BODY (MODEL_SIZE + 1 + (MODEL_SIZE - 1))
#define WIRE_SLOT_INPUT WIRE_EVENTS_BODY
#define WIRE_EVENTS_MAX (WIRE_EVENTS_BODY + 1)
typedef struct wireGateCtx {
    bool seen[WIRE_EVENTS_MAX];
    int fails;
} wireGateCtx_t;
static wireGateCtx_t g_wireGate;
static bool g_wireGateDone = false;

/* tmpl: the template the trainer built for this wire (g_floatQ = FLOAT32). */
static void checkWire(wireGateCtx_t *g, const char *what, tensor_t *t, size_t elems,
                      groupShape_t shape, const quantization_t *tmpl) {
    size_t n = calcNumberOfElementsByTensor(t);
    if (n != elems) {
        fprintf(stderr, "WIRE GATE FAIL: %s has %zu elements, expected %zu\n", what, n, elems);
        g->fails++;
        return;
    }
    paramGateExpect_t expect = (tmpl == g_floatQ)
                                   ? (paramGateExpect_t){.type = FLOAT32}
                                   : (paramGateExpect_t){.type = BFP,
                                                         .bits = g_cfg.mantissaBits,
                                                         .exponentBits = g_cfg.exponentBits,
                                                         .shape = shape};
    char msg[160];
    if (!paramGateCheck(t, &expect, msg, sizeof(msg))) {
        fprintf(stderr, "WIRE GATE FAIL: %s %s\n", what, msg);
        g->fails++;
    }
}

/* Observational only: no allocation, no RNG, no tensor mutation (the traced
 * step IS the first real optimizer sample -- tracedGrads shares
 * calculateGradsImpl with calculateGradsSequential). */
static void wireGateSink(void *ctx, size_t layerIdx, layerType_t layerType, const char *phase,
                         tensor_t *tensor) {
    wireGateCtx_t *g = ctx;
    char what[48];
    size_t slot;
    bool isInputLayer = g_inLayer && layerIdx == 0;
    size_t b = layerIdx - g_inLayer; /* body index; unused for the input layer */
    if (strcmp(phase, "fwd") == 0 && isInputLayer) {
        slot = WIRE_SLOT_INPUT;
        if (layerType != QUANTIZATION) {
            fprintf(stderr,
                    "WIRE GATE FAIL: model[0] is layer type %d, not the input "
                    "Quantization layer\n",
                    (int)layerType);
            g->fails++;
        }
        checkWire(g, "fwd input.out", tensor, IN_ELEMS, g_inShape, g_inQ);
    } else if (strcmp(phase, "fwd") == 0 && layerIdx < g_modelSize) {
        slot = b;
        snprintf(what, sizeof(what), "fwd %s.out", kLayerNames[b]);
        checkWire(g, what, tensor, kOutElems[b], g_outShape[b], g_outQ[b]);
    } else if (strcmp(phase, "lossgrad") == 0 && layerIdx == g_modelSize) {
        slot = MODEL_SIZE;
        checkWire(g, "lossgrad (softmax.dx)", tensor, kDxElems[SOFTMAX_IDX], g_dxShape[SOFTMAX_IDX],
                  g_dxQ[SOFTMAX_IDX]);
    } else if (strcmp(phase, "agrad") == 0 && !isInputLayer && layerIdx < g_modelSize - 1) {
        slot = MODEL_SIZE + 1 + b;
        if (b == MODEL_SIZE - 2) { /* agrad@linear == the loss grad tensor */
            checkWire(g, "agrad linear (loss grad)", tensor, kDxElems[SOFTMAX_IDX],
                      g_dxShape[SOFTMAX_IDX], g_dxQ[SOFTMAX_IDX]);
        } else {
            snprintf(what, sizeof(what), "agrad %s (= %s.dx)", kLayerNames[b], kLayerNames[b + 1]);
            checkWire(g, what, tensor, kDxElems[b + 1], g_dxShape[b + 1], g_dxQ[b + 1]);
        }
    } else {
        fprintf(stderr, "WIRE GATE FAIL: unexpected event %s@%zu\n", phase, layerIdx);
        g->fails++;
        return;
    }
    if (g->seen[slot]) {
        fprintf(stderr, "WIRE GATE FAIL: duplicate event %s@%zu\n", phase, layerIdx);
        g->fails++;
    }
    g->seen[slot] = true;
}

/* The calculateGradsFn handed to trainingRun: input/label arrive already wrapped
 * as [1, ...] views by trainingBatchDefault (the loop owns the batch axis, #152
 * PR3a), so they go to calculateGradsSequential/tracedGrads unchanged. */
static trainingStats_t *firstStepGatedGrads(const model_t *model, lossConfig_t lossConfig,
                                            reduction_t forwardReduction, tensor_t *input,
                                            tensor_t *label, const trainingCall_t *call) {
    if (g_wireGateDone) {
        return calculateGradsSequential(model, lossConfig, forwardReduction, input, label, call);
    }
    g_wireGateDone = true;
    trainingStats_t *stats = tracedGrads(model, lossConfig, forwardReduction, input, label,
                                         wireGateSink, &g_wireGate, call);
    size_t expected = WIRE_EVENTS_BODY + g_inLayer;
    int missing = 0;
    for (size_t s = 0; s < expected; s++) {
        if (!g_wireGate.seen[s]) {
            fprintf(stderr, "WIRE GATE FAIL: missing event slot %zu\n", s);
            missing++;
        }
    }
    if (g_wireGate.fails != 0 || missing != 0) {
        fprintf(stderr, "WIRE GATE FAILED (fails=%d missing=%d of %d events)\n", g_wireGate.fails,
                missing, (int)expected);
        exit(2);
    }
    fprintf(stdout, "WIRE GATE PASS: %d traced wires match wires_resolved\n", (int)expected);
    fflush(stdout);
    return stats;
}

int main(int argc, char **argv) {
    bool writeData = (argc == 2 && strcmp(argv[1], "--write-bfp-data") == 0);
    if (argc > 1 && !writeData) {
        fprintf(stderr, "usage: %s [--write-bfp-data]\n", argv[0]);
        exit(1);
    }
    g_noVal = harNoVal();
    g_mfold = harMomentumFold(&g_mfoldSet);
    const char *cfgErr = bfpSweepConfigFromEnv(&g_cfg);
    if (cfgErr != NULL) {
        fprintf(stderr, "%s\n", cfgErr);
        exit(1);
    }
    /* This also keeps the full-integer path (it needs BFP_STATE=1) unfolded. */
    if (g_mfold == MFOLD_B && g_cfg.bfpState) {
        fprintf(stderr, "ERROR: MFOLD=b keeps the momentum in the gradient buffer; BFP_STATE has "
                        "no state to set\n");
        exit(1);
    }
    static const struct {
        unsigned bit;
        const char *name;
    } legacyKnobs[] = {
        {LEGACY_KNOB_SYM_BITS, "SYM_BITS"},
        {LEGACY_KNOB_SYM_WIRES, "SYM_WIRES"},
        {LEGACY_KNOB_WEIGHT_DTYPE, "WEIGHT_DTYPE"},
        {LEGACY_KNOB_GROUP_MODE, "GROUP_MODE"},
        {LEGACY_KNOB_GROUP_SIZE, "GROUP_SIZE"},
        {LEGACY_KNOB_SYM_ROUNDING, "SYM_ROUNDING"},
        {LEGACY_KNOB_ODTS_ROUNDTRIP, "ODTS_ROUNDTRIP"},
    };
    for (size_t i = 0; i < sizeof(legacyKnobs) / sizeof(legacyKnobs[0]); i++) {
        if (g_cfg.ignoredLegacyKnobs & legacyKnobs[i].bit) {
            fprintf(stderr, "WARN: %s is a SYM-trainer knob and is IGNORED by the BFP trainer\n",
                    legacyKnobs[i].name);
        }
    }
    g_lr = envFloat("LR", g_lr);
    g_momentum = envFloat("MOMENTUM", g_momentum);
    /* sgdMCreateOptim only special-cases exactly 0 (no state); a negative or
     * non-finite factor would allocate state, pass the STATE gate and train
     * with v = -v + g. Reject it here with the other env-boundary errors. */
    if (!isfinite(g_momentum) || g_momentum <= 0.0f) {
        fprintf(stderr, "MOMENTUM=%g not supported (must be finite and > 0)\n", (double)g_momentum);
        exit(1);
    }
    g_epochs = envInt("EPOCHS", g_epochs);
    g_seed = (unsigned)envInt("SEED", (int)g_seed);
    g_trackMovement = envInt("LOG_CODE_MOVEMENT", 0);
    /* run_matrix passes LR_SCHEDULE=none explicitly (every knob in the name);
     * the SYM trainer only knew "cosine", so accept "none" here. */
    const char *schedEnv = getenv("LR_SCHEDULE");
    if (schedEnv != NULL && schedEnv[0] != '\0' && strcmp(schedEnv, "none") != 0) {
        if (strcmp(schedEnv, "cosine") != 0) {
            fprintf(stderr, "LR_SCHEDULE=%s not supported (only: none, cosine)\n", schedEnv);
            exit(1);
        }
        g_useCosine = 1;
    }
    g_lrMin = envFloat("LR_MIN", g_lrMin);
    const char *logPath = getenv("LOG_PATH");
    const char *mathStr = (g_cfg.math == BFP_MATH_FQ) ? "fq" : "native";
    const char *roundingStr = trainingSideRoundingName();
    const char *headStr = (g_cfg.head == BFP_HEAD_BFP) ? "bfp" : "float";

#ifdef ODT_MEM_PROFILE
    /* Reset the heap counter to 0 BEFORE the first allocation so dataset_b is
     * counted from a clean baseline; env reads / printf above allocate nothing
     * via reserveMemory. */
    memProfileReset();
#endif

    buildWireTemplates(); /* resolves every wire; the preflight reads the shapes */
    if (writeData) {
        int rc = writeBfpData();
        freeWireTemplates();
        return rc;
    }
    headroomPreflight();

    initDataSets();

#ifdef ODT_MEM_PROFILE
    size_t markDataset = memProfileMark(); /* dataset_b */
#endif

    /* After the data load: the split sizes are part of the machine-read line. --write-bfp-data
     * returned above: it trains nothing, so it prints no CONFIG. */
    const size_t trainRows = getTrainSize();
    const size_t stepsPerEpoch = trainRows / BATCH; /* dropLast */
    const size_t testRows = getTestSize();
    fprintf(stdout,
            "CONFIG mantissa_bits=%u exponent_bits=%u weight_block=%s wire_block=%s bfp_math=%s "
            "bfp_grads=%d bfp_state=%d bfp_rounding=%s bfp_head=%s lr=%.6f momentum=%.6f "
            "epochs=%d seed=%u train_rows=%zu steps_per_epoch=%zu test_rows=%zu",
            g_cfg.mantissaBits, g_cfg.exponentBits, g_cfg.weightBlockStr, g_cfg.wireBlockStr,
            mathStr, (int)g_cfg.bfpGrads, (int)g_cfg.bfpState, roundingStr, headStr, (double)g_lr,
            (double)g_momentum, g_epochs, g_seed, trainRows, stepsPerEpoch, testRows);
    if (g_mfoldSet) {
        fprintf(stdout, " mfold=%s", harMomentumFoldName(g_mfold));
    }
    fprintf(stdout, "\n"); /* keys set only by an optional knob go before this newline */
    fflush(stdout);

    if (fullIntegerPath() && fullGateDataset() != 0) {
        return 2;
    }

    layer_t *model[MODEL_SIZE_MAX];
    trainingRng_t rng;
    trainingRngInit(&rng, g_seed);
#ifdef ODT_MEM_PROFILE
    size_t markBeforeModel = memProfileMark();
#endif
    buildModel(model, &rng);
    requantizeParamsToBfp(model + g_inLayer);
#ifdef ODT_MEM_PROFILE
    size_t markAfterModel = memProfileMark(); /* params_grads_b = delta */
#endif

    /* ---- Gate: param + grad storage dtypes -------------------------------- */
    paramGateCtx_t wCtx = {.isGrad = false, .count = 0, .fails = 0};
    traceModelWeights(&MODEL_CHAIN(model, g_modelSize), "gate", paramGateSink, &wCtx);
    paramGateCtx_t gCtx = {.isGrad = true, .count = 0, .fails = 0};
    traceModelGrads(&MODEL_CHAIN(model, g_modelSize), "gate", paramGateSink, &gCtx);
    /* 4 trainable layers x (weight + bias) = 8 each. */
    if (wCtx.fails != 0 || gCtx.fails != 0 || wCtx.count != 8 || gCtx.count != 8) {
        fprintf(stderr, "GATES FAILED (weight ok=%d fails=%d; grad ok=%d fails=%d)\n", wCtx.count,
                wCtx.fails, gCtx.count, gCtx.fails);
        return 2;
    }
    fprintf(stdout, "GATES PASS: weights+bias=BFP m%u/e%u grads=%s (8 param + 8 grad checks)\n",
            g_cfg.mantissaBits, g_cfg.exponentBits, g_cfg.bfpGrads ? "BFP per-tensor" : "FLOAT32");
    fflush(stdout);
    if (fullIntegerPath() && fullGateLayers(model) != 0) {
        return 2;
    }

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
        evaluationEpochWithMetrics(&MODEL_CHAIN(model, g_modelSize), CROSS_ENTROPY, gateLoader,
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
     * funnel property, so the BFP weights round-trip BFP<->FLOAT32 each step,
     * write-back rounding OPTIMIZER-owned (BFP_ROUNDING -> setter below, #279),
     * while grad and momentum state are read/written in their own storage
     * dtype (BFP_GRADS / BFP_STATE). Update arithmetic itself is FLOAT32 via
     * updateMath -- except with BFP_GRADS=1 BFP_STATE=1, where both update ops
     * (momentum store, parameter update) are the integer engines on BFP
     * storage (docs/conventions/arithmetic-bfp.md §15.7). */
#ifdef ODT_MEM_PROFILE
    size_t markBeforeOpt = memProfileMark();
#endif
    quantization_t *momentumQ =
        g_cfg.bfpState
            ? quantizationInitBfp(g_cfg.mantissaBits, g_cfg.exponentBits, trainingSideRounding())
            : quantizationInitFloat();
    optimizer_t *sgd = sgdMCreateOptim(
        g_lr, g_momentum, /*weightDecay*/ 0.0f, &MODEL_CHAIN(model, g_modelSize), momentumQ,
        (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});
    freeQuantization(momentumQ);
    /* Inside the optimizer's memory window, so optstate_b excludes the freed state. */
    size_t foldFreedBytes = g_mfoldSet ? optimizerSetMomentumFold(sgd, g_mfold) : 0;
    /* ONE call covers the param write-back AND the momentum-state write-back
     * (Sgd.c runs both update ops with writeBackRounding as the op rounding). */
    optimizerSetWriteBackRounding(sgd, trainingSideRounding());
#ifdef ODT_MEM_PROFILE
    size_t markAfterOpt = memProfileMark(); /* optstate_b = delta */
#endif
    if (g_mfoldSet) {
        fprintf(stdout, "MFOLD=%s freed_state_bytes=%zu\n", harMomentumFoldName(g_mfold),
                foldFreedBytes);
    }
    if (stateGate(sgd) != 0) {
        return 2;
    }
    if (fullIntegerPath() && fullGateOptimizer(sgd) != 0) {
        return 2;
    }
    g_optim = sgd;
    lrScheduler_t cosineSched;
    lrScheduler_t *sched = NULL;
    if (g_useCosine && g_epochs < 1) {
        fprintf(stderr, "LR_SCHEDULE=cosine requires EPOCHS >= 1\n");
        exit(1);
    }
    if (g_useCosine) {
        /* tMax = full run length: one half-cosine from g_lr down to g_lrMin.
         * The tail deliberately drives per-step updates below one BFP level —
         * SR_HALF_AWAY keeps them alive in expectation (#279); see README. */
        cosineAnnealingLrInit(&cosineSched, sgd, (size_t)g_epochs, g_lrMin);
        sched = &cosineSched;
    }

    groupLogInfo_t groupInfo = computeGroupLogInfo(model + g_inLayer);

    if (logPath != NULL && logPath[0] != '\0') {
        g_log_file = fopen(logPath, "w");
        if (g_log_file != NULL) {
            fprintf(g_log_file,
                    "{\n  \"impl\": \"c-bfp\", \"example\": \"har_classifier\",\n"
                    "  \"config\": {\"epochs\": %d, \"batch\": %d, \"lr\": %.6f, "
                    "\"momentum\": %.6f, \"seed\": %u, "
                    "\"lr_schedule\": \"%s\", \"lr_min\": %.6f, "
                    "\"weight_dtype\": \"bfp\", \"mantissa_bits\": %u, \"exponent_bits\": %u, "
                    "\"weight_block\": \"%s\", \"wire_block\": \"%s\", \"bfp_math\": \"%s\", "
                    "\"bfp_grads\": %d, \"bfp_state\": %d, \"bfp_rounding\": \"%s\", "
                    "\"bfp_head\": \"%s\", "
                    "\"train_rows\": %zu, \"steps_per_epoch\": %zu, \"test_rows\": %zu, "
                    "\"no_val\": %d, "
                    "\"groups_resolved\": {\"conv1\": [%zu, %zu], \"conv2\": [%zu, %zu], "
                    "\"conv3\": [%zu, %zu], \"linear\": [%zu, %zu]}, ",
                    g_epochs, BATCH, (double)g_lr, (double)g_momentum, g_seed,
                    g_useCosine ? "cosine" : "none", (double)g_lrMin, g_cfg.mantissaBits,
                    g_cfg.exponentBits, g_cfg.weightBlockStr, g_cfg.wireBlockStr, mathStr,
                    (int)g_cfg.bfpGrads, (int)g_cfg.bfpState, roundingStr, headStr, trainRows,
                    stepsPerEpoch, testRows, g_noVal ? 1 : 0, groupInfo.conv1.numGroups,
                    groupInfo.conv1.groupSize, groupInfo.conv2.numGroups, groupInfo.conv2.groupSize,
                    groupInfo.conv3.numGroups, groupInfo.conv3.groupSize,
                    groupInfo.linear.numGroups, groupInfo.linear.groupSize);
            if (g_mfoldSet) {
                fprintf(g_log_file, "\"mfold\": \"%s\", ", harMomentumFoldName(g_mfold));
            }
            if (g_cfg.wireMode != WIRE_BLOCK_FLOAT) {
                fputs("\"wires_resolved\": ", g_log_file);
                emitWiresResolved(g_log_file);
                fputs(", ", g_log_file);
            }
            fprintf(g_log_file, "\"group_overhead_b\": %zu},\n  \"epochs\": [\n",
                    groupInfo.overheadBytes);
        }
    }

    clock_gettime(CLOCK_MONOTONIC, &g_epoch_t0);

    trainingRunResult_t result = trainingRun(
        &MODEL_CHAIN(model, g_modelSize),
        (lossConfig_t){
            .funcType = CROSS_ENTROPY, .backwardReduction = REDUCTION_MEAN, .classWeights = NULL},
        trainLoader, valLoader, sgd, g_epochs, firstStepGatedGrads, inferenceWithLoss,
        &(trainingRunOptions_t){.lrScheduler = sched, .callback = epochCallback, .rng = &rng});
    (void)result;

    epochStats_t testStats =
        evaluationEpochWithMetrics(&MODEL_CHAIN(model, g_modelSize), CROSS_ENTROPY, testLoader,
                                   inferenceWithLoss, REDUCTION_MEAN, 0);

    fprintf(stdout, "FINAL test_loss=%.4f test_acc=%.4f\n", (double)testStats.loss,
            (double)testStats.accuracy);
    fflush(stdout);

#ifdef ODT_MEM_PROFILE
    /* Honest per-run memory breakdown. The stack probe below runs one REAL
     * training step (mutating model + momentum), but no evaluation / output
     * follows, so the mutation is inert. */
    memReport_t report = {0};
    report.sym_bits = -1;
    report.storage_dtype = "bfp";
    report.dataset_b = markDataset;
    report.params_grads_b = markAfterModel - markBeforeModel;
    report.optstate_b = markAfterOpt - markBeforeOpt;
    report.params_b = memInstrumentParamBytes(sgd);
    report.grads_b = memInstrumentGradBytes(sgd);
    report.optstate_analytic_b = memInstrumentOptStateBytes(sgd);
    report.io_b = memInstrumentHarIoBytes(MICRO_BATCH);
    report.pool_backward_b = memInstrumentPoolBackwardBytes(&MODEL_CHAIN(model, g_modelSize));
    harWireProfile_t outProf[HAR_NUM_LAYERS], dxProf[HAR_NUM_LAYERS];
    fillWireProfiles(outProf, dxProf);
    report.activations_b = memInstrumentHarActivationBytes(MICRO_BATCH, outProf);
    report.dx_peak_b = memInstrumentHarDxPeakBytes(MICRO_BATCH, dxProf);
    report.wire_overhead_b = memInstrumentHarWireOverheadBytes(MICRO_BATCH, outProf, dxProf);
    if (g_inLayer) {
        harWireProfile_t inProf = profileFrom(g_inQ, IN_ELEMS);
        report.activations_b += memInstrumentHarInputWireBytes(MICRO_BATCH, inProf);
        report.wire_overhead_b += memInstrumentHarInputWireMetadataBytes(inProf);
    }
    report.group_overhead_b = groupInfo.overheadBytes;
    report.grad_overhead_b = gradMetadataBytes(sgd);
    report.optstate_overhead_b = stateMetadataBytes(sgd);

    sample_t *stepSample = getTrainSample(0);
    memStepCtx_t stepCtx = {
        .model = MODEL_CHAIN(model, g_modelSize),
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

    report.heap_peak_b = memProfilePeakBytes();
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
    /* At coarse widths (e.g. m=4) a config may legitimately fail to descend;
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
                "CONVERGENCE WARN: train loss did not decrease (first=%.6f last=%.6f) — BFP "
                "m%u/e%u may be too coarse to descend at base_lr=%.4f lr_schedule=%s (recorded, "
                "not fatal)\n",
                (double)g_firstTrainLoss, (double)g_lastTrainLoss, g_cfg.mantissaBits,
                g_cfg.exponentBits, (double)g_lr, g_useCosine ? "cosine" : "none");
    }

    freeWireTemplates();
    return 0;
}
