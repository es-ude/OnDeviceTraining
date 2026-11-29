#define SOURCE_FILE "kws_tcresnet8_train_c"

#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#include "AdaptivePool1dApi.h"
#include "AddApi.h"
#include "BatchNorm1d.h"
#include "BatchNorm1dApi.h"
#include "BatchView.h"
#include "CalculateGradsSequential.h"
#include "Common.h"
#include "Conv1dApi.h"
#include "DataLoader.h"
#include "DataLoaderApi.h"
#include "DropoutApi.h"
#include "FlattenApi.h"
#include "InferenceApi.h"
#include "Layer.h"
#include "LayerQuant.h"
#include "LinearApi.h"
#include "LossFunction.h"
#include "LrScheduler.h"
#include "Model.h"
#include "ModelGraphApi.h"
#include "NPYLoaderApi.h"
#include "OptimizerApi.h"
#include "ParameterWalk.h"
#include "QuantizationApi.h"
#include "RNG.h"
#include "ReluApi.h"
#include "RematScheduler.h"
#include "SgdApi.h"
#include "SoftmaxApi.h"
#include "StateDictApi.h"
#include "StorageApi.h"
#include "Tensor.h"
#include "TensorApi.h"
#include "TraceApi.h"
#include "TrainingEpochDefault.h"
#include "TrainingLoopApi.h"
#include "npy_writer.h"
#include "remat_select.h"
#include "spec_augment.h"

/* TC-ResNet8 (Choi et al. 2019) trained with the paper's recipe. The input is MFCC [40, T]
 * (coefficients as channels, frames as length); T and the class count come from the data, or
 * from TCR_INPUT_LEN / TCR_NUM_CLASSES for a plan without data. */

#define IN_CHANNELS 40
#define NUM_BLOCKS 3
#define BATCH 100
#define BASE_LR 0.1f
#define MOMENTUM 0.9f
#define WEIGHT_DECAY 1e-3f
#define LR_GAMMA 0.1f
#define PAPER_ITERS_PER_DROP 10000
#define DROPOUT_P 0.5f
#define BN_MOMENTUM 0.003f
#define BN_EPS 1e-3f

/* stem 3 + 10 per block (main 5, shortcut 3, add, relu) + head 5 */
#define MAX_NODES (3 + 10 * NUM_BLOCKS + 5)
/* one input per node, plus the second input of each Add */
#define MAX_EDGES (MAX_NODES + NUM_BLOCKS)

/* TCR_SAME_START_STEPS range: 1 for the one-update check, the default 100 for the loss curve */
#define SAME_START_MAX_STEPS 100
/* validation rows whose eval-mode probabilities the same-start mode writes */
#define SAME_START_EVAL_ROWS 200

static const size_t FULL_STEM = 16;
static const size_t FULL_BLOCK_OUT[NUM_BLOCKS] = {24, 32, 48};

typedef struct runConfig {
    const char *dataDir;
    bool halfWidth;
    unsigned seed;
    size_t microBatch;
    size_t epochsOverride; /* 0 = the paper's iteration budget */
    const char *outDir;
    const char *sameStartDir; /* NULL = the paper's training run */
    size_t sameStartSteps;
    size_t inputLen;          /* TCR_INPUT_LEN; 0 = unset */
    size_t numClasses;        /* TCR_NUM_CLASSES; 0 = unset */
    bool planWithoutData;     /* DUMP_PROBLEM or DRY_PLAN with both of the above */
    const char *dumpStateDir; /* TCR_DUMP_STATE; NULL = no dump */
    bool sameStartTrace;      /* the one update through tracedGrads, writing the ReLU outputs */
    const char *specAugDir;   /* NULL = no SpecAugment; else holds masks_seed<seed>.npy */
} runConfig_t;

#define EXAMPLE_NAME "kws_tcresnet8"

static const lossConfig_t LOSS = {
    .funcType = CROSS_ENTROPY, .backwardReduction = REDUCTION_MEAN, .classWeights = NULL};

static dataset_t g_train;
static dataset_t g_val;
static dataset_t g_test;
static size_t g_numClasses;
static size_t g_inputLen;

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

/* DUMP_PROBLEM and DRY_PLAN read the input length and class count from TCR_INPUT_LEN and
 * TCR_NUM_CLASSES when both are set, so a planner gets the problem without the dataset; with
 * neither set they come from KWS_DATA_DIR. A run that loads data checks each one set against it
 * (requireDataMatches). */
static runConfig_t readConfig(const rematSelection_t *sel) {
    runConfig_t cfg = {0};
    cfg.inputLen = (size_t)envLong("TCR_INPUT_LEN", 0, 1, INT32_MAX);
    cfg.numClasses = (size_t)envLong("TCR_NUM_CLASSES", 0, 1, INT32_MAX);
    if ((sel->dumpProblem || sel->dryPlan) && (cfg.inputLen == 0) != (cfg.numClasses == 0)) {
        fprintf(stderr,
                "ERROR: %s is not set: DUMP_PROBLEM and DRY_PLAN without data need both "
                "TCR_INPUT_LEN and TCR_NUM_CLASSES\n",
                cfg.inputLen == 0 ? "TCR_INPUT_LEN" : "TCR_NUM_CLASSES");
        exit(1);
    }
    cfg.planWithoutData = (sel->dumpProblem || sel->dryPlan) && cfg.inputLen != 0;
    cfg.dataDir = envString("KWS_DATA_DIR");
    if (cfg.dataDir == NULL && !cfg.planWithoutData) {
        fprintf(stderr, "ERROR: KWS_DATA_DIR is required (a directory with "
                        "{train,val,test}_{x,y}.npy)\n");
        exit(1);
    }
    const char *width = getenv("TCR_WIDTH");
    if (width == NULL || width[0] == '\0' || strcmp(width, "full") == 0) {
        cfg.halfWidth = false;
    } else if (strcmp(width, "half") == 0) {
        cfg.halfWidth = true;
    } else {
        failUsage("expected full or half", "TCR_WIDTH", width);
    }
    cfg.seed = (unsigned)envLong("TCR_SEED", 42, 0, (long)UINT32_MAX);
    cfg.microBatch = (size_t)envLong("TCR_MICROBATCH", BATCH, 1, BATCH);
    if (BATCH % cfg.microBatch != 0) {
        failUsage("the micro-batch must divide the batch of 100", "TCR_MICROBATCH",
                  getenv("TCR_MICROBATCH"));
    }
    cfg.epochsOverride = (size_t)envLong("TCR_EPOCHS", 0, 1, 100000);
    const char *out = getenv("TCR_OUT");
    cfg.outDir = (out != NULL && out[0] != '\0') ? out : "examples/kws_tcresnet8/logs";
    const char *sameStart = getenv("TCR_SAME_START");
    cfg.sameStartDir = (sameStart != NULL && sameStart[0] != '\0') ? sameStart : NULL;
    if (cfg.sameStartDir != NULL && cfg.microBatch != BATCH) {
        failUsage("the same-start check needs micro-batch = batch = 100 (BN batch statistics as "
                  "in PyTorch)",
                  "TCR_MICROBATCH", getenv("TCR_MICROBATCH"));
    }
    cfg.sameStartSteps =
        (size_t)envLong("TCR_SAME_START_STEPS", SAME_START_MAX_STEPS, 1, SAME_START_MAX_STEPS);
    cfg.dumpStateDir = envString("TCR_DUMP_STATE");
    if (cfg.sameStartDir != NULL && (sel->chosen || cfg.dumpStateDir != NULL)) {
        fprintf(stderr, "ERROR: REMAT_STORAGE, REMAT_PLAN, DRY_PLAN, DUMP_PROBLEM, REMAT_BUDGET_B "
                        "and TCR_DUMP_STATE do not apply to a TCR_SAME_START run (it writes its "
                        "own state)\n");
        exit(1);
    }
    cfg.sameStartTrace = envLong("TCR_SAME_START_TRACE", 0, 0, 1) == 1;
    if (cfg.sameStartTrace && (cfg.sameStartDir == NULL || cfg.sameStartSteps != 1)) {
        fprintf(stderr, "ERROR: TCR_SAME_START_TRACE=1 traces the one update of a same-start "
                        "run: set TCR_SAME_START and TCR_SAME_START_STEPS=1\n");
        exit(1);
    }
    cfg.specAugDir = envString("TCR_SPECAUG");
    return cfg;
}

/* A dimension given next to the data must be the data's: the plan it was used for would
 * otherwise describe another model. */
static void requireDataMatches(const runConfig_t *cfg) {
    const struct {
        const char *name;
        size_t given, data;
    } dims[] = {{"TCR_INPUT_LEN", cfg->inputLen, g_inputLen},
                {"TCR_NUM_CLASSES", cfg->numClasses, g_numClasses}};
    for (size_t i = 0; i < sizeof(dims) / sizeof(dims[0]); ++i) {
        if (dims[i].given != 0 && dims[i].given != dims[i].data) {
            fprintf(stderr, "ERROR: %s=%zu does not match the data (%zu)\n", dims[i].name,
                    dims[i].given, dims[i].data);
            exit(1);
        }
    }
}

static int32_t labelAt(const tensorArray_t *labels, size_t i) {
    return ((const int32_t *)labels->array[i]->data)[0];
}

static tensorArray_t *buildOneHotLabels(const tensorArray_t *intLabels, const char *split) {
    tensorArray_t *out = reserveMemory(sizeof(tensorArray_t));
    out->array = reserveMemory(intLabels->size * sizeof(tensor_t *));
    out->size = intLabels->size;
    for (size_t i = 0; i < intLabels->size; ++i) {
        const int32_t cls = labelAt(intLabels, i);
        if (cls < 0 || (size_t)cls >= g_numClasses) {
            fprintf(stderr, "ERROR: %s label %d at row %zu is outside [0, %zu)\n", split, cls, i,
                    g_numClasses);
            exit(1);
        }
        tensor_t *t =
            initTensor(buildOwnedShape((size_t[]){g_numClasses}, 1), quantizationInitFloat(), NULL);
        ((float *)t->data)[cls] = 1.0f;
        out->array[i] = t;
    }
    return out;
}

static tensorArray_t *loadArray(const char *dir, const char *file, qtype_t type,
                                const char *typeName) {
    char path[512];
    snprintf(path, sizeof(path), "%s/%s", dir, file);
    tensorArray_t *arr = npyLoad(path);
    if (arr->array[0]->quantization->type != type) {
        fprintf(stderr, "ERROR: %s is not %s\n", file, typeName);
        exit(1);
    }
    return arr;
}

/* Every split must hold [N, 40, T] items and N labels; returns the split's T. The rank is checked
 * before any dimension is read: npyLoad gives each sample exactly the file's rank minus one. */
static size_t checkItems(const tensorArray_t *items, const tensorArray_t *labels,
                         const char *split) {
    if (items->size == 0 || items->size != labels->size) {
        fprintf(stderr, "ERROR: %s has %zu items and %zu labels\n", split, items->size,
                labels->size);
        exit(1);
    }
    const shape_t *s = items->array[0]->shape;
    if (s->numberOfDimensions != 2 || s->dimensions[0] != IN_CHANNELS) {
        fprintf(stderr, "ERROR: %s items are not [%d, T]\n", split, IN_CHANNELS);
        exit(1);
    }
    return s->dimensions[1];
}

/* Labels first, each split's raw labels freed before the next split loads, items last: the heap
 * peak right after loading then equals the live dataset bytes, so a later peak minus those bytes
 * is training memory and never a loading transient. */
static void loadDatasets(const char *dir) {
    dataset_t *splits[3] = {&g_train, &g_val, &g_test};
    const char *names[3] = {"train", "val", "test"};
    char file[32];
    for (size_t s = 0; s < 3; ++s) {
        snprintf(file, sizeof(file), "%s_y.npy", names[s]);
        tensorArray_t *y = loadArray(dir, file, INT32, "int32");
        if (s == 0) {
            int32_t maxLabel = 0;
            for (size_t i = 0; i < y->size; ++i) {
                maxLabel = labelAt(y, i) > maxLabel ? labelAt(y, i) : maxLabel;
            }
            g_numClasses = (size_t)maxLabel + 1;
        }
        splits[s]->labels = buildOneHotLabels(y, names[s]);
        freeTensorArray(y);
    }
    for (size_t s = 0; s < 3; ++s) {
        snprintf(file, sizeof(file), "%s_x.npy", names[s]);
        splits[s]->items = loadArray(dir, file, FLOAT32, "float32");
        const size_t frames = checkItems(splits[s]->items, splits[s]->labels, names[s]);
        if (s == 0) {
            g_inputLen = frames;
        } else if (frames != g_inputLen) {
            fprintf(stderr, "ERROR: %s items are [%d, %zu], train items [%d, %zu]\n", names[s],
                    IN_CHANNELS, frames, IN_CHANNELS, g_inputLen);
            exit(1);
        }
    }
    if (g_train.items->size < BATCH) {
        fprintf(stderr, "ERROR: train holds %zu samples, fewer than one batch of %d\n",
                g_train.items->size, BATCH);
        exit(1);
    }
}

/* With TCR_SPECAUG, training samples (and only they) are masked copies in a ring of one macro
 * batch; g_specAug holds the epoch that trains now. */
static bool g_specAugOn;
static specAugStream_t g_specAug;
static specAugRing_t g_specAugRing;

static sample_t *getTrainSample(size_t id) {
    sample_t *s = npyGetSample(&g_train, id);
    if (g_specAugOn) {
        s->item = specAugRingMask(&g_specAugRing, &g_specAug, id, s->item);
    }
    return s;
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

/* The model points into these arrays, so they live for the whole run. */
static layer_t *g_layers[MAX_NODES];
static uint16_t g_inputStart[MAX_NODES + 1];
static uint16_t g_inputIds[MAX_EDGES];
static const char *g_nodeNames[MAX_NODES];

/* Node j draws its init values from trainingRngInitKey(rng, j). */
typedef struct tcrBuilder {
    graphBuilder_t g;
    layerQuant_t *lq;
    const trainingRng_t *rng;
    size_t next;
} tcrBuilder_t;

static uint16_t addNode(tcrBuilder_t *b, const char *name, layer_t *layer, uint16_t in) {
    g_nodeNames[b->next++] = name;
    return graphNode(&b->g, layer, in);
}

static uint16_t conv(tcrBuilder_t *b, const char *name, size_t in, size_t out, size_t k,
                     size_t stride, uint16_t input) {
    const rngKey_t key = trainingRngInitKey(b->rng, b->next);
    layer_t *l =
        conv1dLayerInit(&(conv1dInit_t){.inChannels = in,
                                        .outChannels = out,
                                        .kernelSize = k,
                                        .stride = stride,
                                        .padding = SAME,
                                        .bias = BIAS_FALSE,
                                        .weightInit = {.scheme = INIT_XAVIER_UNIFORM, .key = &key}},
                        b->lq);
    return addNode(b, name, l, input);
}

static uint16_t bn(tcrBuilder_t *b, const char *name, size_t channels, uint16_t input) {
    layer_t *l = batchNorm1dLayerInit(&(batchNorm1dInit_t){.numChannels = channels,
                                                           .eps = BN_EPS,
                                                           .momentumMode = BN_MOMENTUM_VALUE,
                                                           .momentum = BN_MOMENTUM},
                                      b->lq);
    return addNode(b, name, l, input);
}

static uint16_t relu(tcrBuilder_t *b, const char *name, uint16_t input) {
    return addNode(b, name, reluLayerInit(b->lq), input);
}

/* main: conv k9 s2 -> BN -> ReLU -> conv k9 s1 -> BN; shortcut: conv k1 s2 -> BN -> ReLU;
 * out = ReLU(main + shortcut). */
static uint16_t residualBlock(tcrBuilder_t *b, size_t in, size_t out, uint16_t input) {
    uint16_t m = conv(b, "block.conv_a", in, out, 9, 2, input);
    m = bn(b, "block.bn_a", out, m);
    m = relu(b, "block.relu_a", m);
    m = conv(b, "block.conv_b", out, out, 9, 1, m);
    m = bn(b, "block.bn_b", out, m);
    uint16_t s = conv(b, "block.conv_short", in, out, 1, 2, input);
    s = bn(b, "block.bn_short", out, s);
    s = relu(b, "block.relu_short", s);
    g_nodeNames[b->next++] = "block.add";
    const uint16_t sum = graphMerge(&b->g, addLayerInit(NULL), m, s);
    return relu(b, "block.relu_out", sum);
}

typedef struct tcrModel {
    model_t model;
    tensor_t *dropoutMask;
    size_t numParams;
    size_t stemNode;
    size_t blockNode[NUM_BLOCKS];
    size_t poolNode;
} tcrModel_t;

static void countParameter(const paramRef_t *ref, void *ctx) {
    *(size_t *)ctx += calcNumberOfElementsByParameter(ref->parameter);
}

static void countNormParameter(const paramRef_t *ref, void *ctx) {
    if (paramSelectNormOrBias(ref, NULL)) {
        ++*(size_t *)ctx;
    }
}

static void countAllParameterTensors(const paramRef_t *ref, void *ctx) {
    (void)ref;
    ++*(size_t *)ctx;
}

static size_t channelsOf(size_t full, bool halfWidth) {
    return halfWidth ? full / 2 : full;
}

/* The count the paper's layer list gives, written out separately from the walk over the built
 * model, so a wrong layer argument shows up as a mismatch. Running statistics are buffers, not
 * parameters. */
static size_t expectedParamCount(bool halfWidth, size_t classes) {
    const size_t stem = channelsOf(FULL_STEM, halfWidth);
    size_t n = IN_CHANNELS * stem * 3 + 2 * stem;
    size_t in = stem;
    for (size_t i = 0; i < NUM_BLOCKS; ++i) {
        const size_t out = channelsOf(FULL_BLOCK_OUT[i], halfWidth);
        n += in * out * 9 + out * out * 9 + in * out + 3 * 2 * out;
        in = out;
    }
    return n + in * classes;
}

/* dropoutP is a parameter so a run that must match another implementation's masks can turn the
 * draws off. The Dropout mask holds microBatch rows: train with exactly that micro-batch. */
static tcrModel_t buildModel(bool halfWidth, size_t classes, float dropoutP, size_t microBatch,
                             layerQuant_t *lq, const trainingRng_t *rng) {
    tcrModel_t r = {0};
    tcrBuilder_t b = {.lq = lq, .rng = rng, .next = 0};
    graphBegin(&b.g, g_layers, g_inputStart, g_inputIds, MAX_NODES, MAX_EDGES);

    const size_t stem = channelsOf(FULL_STEM, halfWidth);
    uint16_t h = conv(&b, "stem.conv", IN_CHANNELS, stem, 3, 1, GRAPH_INPUT);
    h = bn(&b, "stem.bn", stem, h);
    h = relu(&b, "stem.relu", h);
    r.stemNode = b.next - 1;
    size_t in = stem;
    for (size_t i = 0; i < NUM_BLOCKS; ++i) {
        const size_t out = channelsOf(FULL_BLOCK_OUT[i], halfWidth);
        h = residualBlock(&b, in, out, h);
        r.blockNode[i] = b.next - 1;
        in = out;
    }
    h = addNode(&b, "head.pool",
                adaptiveAvgPool1dLayerInit(&(adaptiveAvgPool1dInit_t){.outputSize = 1}, lq), h);
    r.poolNode = b.next - 1;
    h = addNode(&b, "head.flatten", flattenLayerInit(), h);
    r.dropoutMask =
        initTensor(buildOwnedShape((size_t[]){microBatch, in}, 2), quantizationInitBool(), NULL);
    h = addNode(&b, "head.dropout",
                dropoutLayerInit(dropoutP, r.dropoutMask, lq->outputQ, lq->propLossQ), h);
    const rngKey_t fcKey = trainingRngInitKey(rng, b.next);
    h = addNode(&b, "head.fc",
                linearLayerInit(
                    &(linearInit_t){.inFeatures = in,
                                    .outFeatures = classes,
                                    .bias = BIAS_FALSE,
                                    .weightInit = {.scheme = INIT_XAVIER_UNIFORM, .key = &fcKey}},
                    lq),
                h);
    (void)addNode(&b, "head.softmax", softmaxLayerInit(lq), h);
    r.model = graphFinish(&b.g);
    return r;
}

/* Prints every node's output shape for one sample and the parameter count unless quiet; exits 1
 * unless the checkpoints match the paper's architecture (each stride-2 block maps T to
 * ceil(T / 2)). */
static void checkModel(bool quiet, const tcrModel_t *r, bool halfWidth, size_t inputLen,
                       size_t classes) {
    const size_t n = r->model.numLayers;
    size_t dims[MAX_NODES + 1][3];
    size_t order[MAX_NODES + 1][3];
    shape_t shapes[MAX_NODES + 1];
    for (size_t j = 0; j <= n; ++j) {
        shapes[j] = (shape_t){.dimensions = dims[j], .orderOfDimensions = order[j]};
    }
    size_t inDims[3] = {1, IN_CHANNELS, inputLen};
    size_t inOrder[3] = {0, 1, 2};
    const shape_t input = {
        .dimensions = inDims, .orderOfDimensions = inOrder, .numberOfDimensions = 3};
    modelShapePass(&r->model, &input, shapes);

    for (size_t j = 0; j < n && !quiet; ++j) {
        const shape_t *s = &shapes[j + 1];
        printf("node %2zu %-18s [", j, g_nodeNames[j]);
        for (size_t d = 1; d < s->numberOfDimensions; ++d) {
            printf(d > 1 ? ",%zu" : "%zu", s->dimensions[d]);
        }
        printf("]\n");
    }

    bool ok = true;
    const size_t stem = channelsOf(FULL_STEM, halfWidth);
    const struct {
        size_t node, channels, length;
        const char *what;
    } want[] = {
        {r->stemNode, stem, inputLen, "stem"},
        {r->blockNode[0], channelsOf(FULL_BLOCK_OUT[0], halfWidth), (inputLen + 1) / 2, "block1"},
        {r->blockNode[1], channelsOf(FULL_BLOCK_OUT[1], halfWidth), (inputLen + 3) / 4, "block2"},
        {r->blockNode[2], channelsOf(FULL_BLOCK_OUT[2], halfWidth), (inputLen + 7) / 8, "block3"},
        {r->poolNode, channelsOf(FULL_BLOCK_OUT[2], halfWidth), 1, "pool"},
    };
    for (size_t i = 0; i < sizeof(want) / sizeof(want[0]); ++i) {
        const shape_t *s = &shapes[want[i].node + 1];
        if (s->numberOfDimensions != 3 || s->dimensions[1] != want[i].channels ||
            s->dimensions[2] != want[i].length) {
            fprintf(stderr, "ERROR: %s output is not [%zu,%zu]\n", want[i].what, want[i].channels,
                    want[i].length);
            ok = false;
        }
    }
    const shape_t *out = &shapes[n];
    if (out->numberOfDimensions != 2 || out->dimensions[1] != classes) {
        fprintf(stderr, "ERROR: the model output is not [%zu]\n", classes);
        ok = false;
    }

    const size_t expected = expectedParamCount(halfWidth, classes);
    if (!quiet) {
        printf("parameters: %zu (%s width, %zu classes)\n", r->numParams,
               halfWidth ? "half" : "full", classes);
    }
    if (r->numParams != expected) {
        fprintf(stderr, "ERROR: %zu parameters, the layer list gives %zu\n", r->numParams,
                expected);
        ok = false;
    }
    if (!ok) {
        exit(1);
    }
}

static size_t walkCount(const model_t *m, paramVisitFn_t visit) {
    size_t n = 0;
    forEachTrainableParameter(m, visit, &n);
    return n;
}

/* The paper drops the LR at 10k and 20k iterations and stops at 30k; whole epochs that come
 * closest to that at a batch of 100 (the last partial batch is dropped). */
static size_t paperStepSizeEpochs(size_t trainSize) {
    const size_t itersPerEpoch = trainSize / BATCH;
    const size_t s = (PAPER_ITERS_PER_DROP + itersPerEpoch / 2) / itersPerEpoch;
    return s > 0 ? s : 1;
}

static FILE *g_log = NULL;
static bool g_firstEpoch = true;
static struct timespec g_epochT0;

static double secondsSince(const struct timespec *t0) {
    struct timespec t1;
    clock_gettime(CLOCK_MONOTONIC, &t1);
    return (double)(t1.tv_sec - t0->tv_sec) + (double)(t1.tv_nsec - t0->tv_nsec) * 1e-9;
}

static size_t g_runEpochs;

static void epochCallback(epochInfo_t info, epochStats_t evalStats) {
    const double wallS = secondsSince(&g_epochT0);
    /* trainingRun calls back after the epoch's evaluation and before the next epoch's first
     * sample, the one point to switch the masks to the next epoch's rows. */
    if (g_specAugOn && info.epoch + 1 < g_runEpochs) {
        specAugLoadEpoch(&g_specAug, info.epoch + 1);
    }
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

/* mkdir -p: the sweep runner hands each run its own nested directory. */
static void ensureDir(const char *dir) {
    char p[512];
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

/* SGD with momentum, weight decay on conv/fc weights only (BN scale/shift in a group without
 * decay). */
static optimizer_t *createPaperOptimizer(const model_t *m) {
    /* caller-owned template: each momentum state gets its own clone during creation */
    quantization_t *momentumQ = quantizationInitFloat();
    optimizer_t *sgd =
        sgdMCreateOptim(BASE_LR, MOMENTUM, WEIGHT_DECAY, m, momentumQ,
                        (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});
    freeQuantization(momentumQ);
    (void)sgdMAddGroup(sgd, m, paramSelectNormOrBias, NULL, 1.0f, 0.0f);
    return sgd;
}

/* Loads the files train_pytorch.py --export-init writes: p<i>.weight.npy (+ p<i>.bias.npy, the
 * BN shift) for parameter layer i and bn<j>.running_{mean,var}.npy for BN layer j, both in node
 * order. The parameter walk drives the loading, so every file is checked for float32 and against
 * the size of the parameter it fills before modelLoadStateDict copies it. */
#define MAX_PARAM_LAYERS MAX_NODES
#define MAX_BN_LAYERS MAX_NODES

typedef struct twinLoad {
    const char *dir;
    stateDictEntry_t entries[MAX_PARAM_LAYERS];
    tensor_t *files[2 * MAX_PARAM_LAYERS];
    size_t numFiles;
    size_t numLayers;
    size_t lastLayerIndex;
    size_t bnChannels[MAX_BN_LAYERS];
    size_t numBn;
} twinLoad_t;

static tensor_t *loadTwinFile(const char *dir, const char *file, size_t expected) {
    char path[600];
    snprintf(path, sizeof(path), "%s/%s", dir, file);
    tensor_t *t = npyLoadFlat(path);
    if (t == NULL) {
        fprintf(stderr, "ERROR: TCR_SAME_START: cannot load %s\n", path);
        exit(1);
    }
    if (t->quantization->type != FLOAT32) {
        fprintf(stderr, "ERROR: TCR_SAME_START: %s is not float32\n", path);
        exit(1);
    }
    if (calcNumberOfElementsByTensor(t) != expected) {
        fprintf(stderr, "ERROR: TCR_SAME_START: %s holds %zu values, the model expects %zu\n", path,
                calcNumberOfElementsByTensor(t), expected);
        exit(1);
    }
    return t;
}

static void loadTwinParameter(const paramRef_t *ref, void *ctx) {
    twinLoad_t *s = ctx;
    if (s->numLayers == 0 || ref->layerIndex != s->lastLayerIndex) {
        s->entries[s->numLayers++] = (stateDictEntry_t){.name = g_nodeNames[ref->layerIndex]};
        s->lastLayerIndex = ref->layerIndex;
    }
    stateDictEntry_t *e = &s->entries[s->numLayers - 1];
    const size_t n = calcNumberOfElementsByParameter(ref->parameter);
    const bool shift = ref->role == PARAM_ROLE_BIAS || ref->role == PARAM_ROLE_NORM_SHIFT;
    char file[48];
    snprintf(file, sizeof(file), "p%02zu.%s.npy", s->numLayers - 1, shift ? "bias" : "weight");
    tensor_t *t = loadTwinFile(s->dir, file, n);
    s->files[s->numFiles++] = t;
    if (shift) {
        e->biasData = (float *)t->data;
    } else {
        e->weightData = (float *)t->data;
    }
    if (ref->role == PARAM_ROLE_NORM_SCALE) {
        s->bnChannels[s->numBn++] = n;
    }
}

static void loadTwinState(const model_t *m, const char *dir) {
    twinLoad_t s = {.dir = dir};
    forEachTrainableParameter(m, loadTwinParameter, &s);
    modelLoadStateDict(m, s.entries, s.numLayers);

    stateDictBuffers_t buffers[MAX_BN_LAYERS];
    tensor_t *bufferFiles[2 * MAX_BN_LAYERS];
    for (size_t j = 0; j < s.numBn; ++j) {
        char file[48];
        snprintf(file, sizeof(file), "bn%02zu.running_mean.npy", j);
        bufferFiles[2 * j] = loadTwinFile(dir, file, s.bnChannels[j]);
        snprintf(file, sizeof(file), "bn%02zu.running_var.npy", j);
        bufferFiles[2 * j + 1] = loadTwinFile(dir, file, s.bnChannels[j]);
        /* the exported state is the untrained one: no batch tracked yet */
        buffers[j] = (stateDictBuffers_t){.runningMean = (float *)bufferFiles[2 * j]->data,
                                          .runningVar = (float *)bufferFiles[2 * j + 1]->data,
                                          .numBatchesTracked = 0};
    }
    modelLoadStateDictBuffers(m, buffers, s.numBn);

    for (size_t i = 0; i < s.numFiles; ++i) {
        freeTensor(s.files[i]);
    }
    for (size_t i = 0; i < 2 * s.numBn; ++i) {
        freeTensor(bufferFiles[i]);
    }
    printf("TCR_SAME_START: loaded %zu parameter layers and %zu BN buffers from %s\n", s.numLayers,
           s.numBn, dir);
}

static float g_stepLoss[SAME_START_MAX_STEPS];
static size_t g_stepsRecorded;

/* At micro-batch = batch each step is one grads call, so its loss is the step's batch mean. The
 * window loader runs cfg->sameStartSteps <= SAME_START_MAX_STEPS steps, which bounds the index. */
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
    char path[600];
    snprintf(path, sizeof(path), "%s/%s", dir, file);
    if (npyWriteFloat32(path, data, shape, ndim) != 0) {
        fprintf(stderr, "ERROR: cannot write %s\n", path);
        exit(1);
    }
}

/* <dir>/<NN>.<node name>.npy: every ReLU's forward output of the traced step, NN its node
 * index. Its backward passes the gradient exactly where the output is > 0 (input > 0), so these
 * are C's on/off decisions. */
static void reluOutputSink(void *ctx, size_t layerIdx, layerType_t layerType, const char *phase,
                           tensor_t *tensor) {
    if (layerType != RELU || strcmp(phase, "fwd") != 0) {
        return;
    }
    const shape_t *sh = tensor->shape;
    for (size_t d = 0; d < sh->numberOfDimensions; ++d) {
        if (sh->orderOfDimensions[d] != d) {
            fprintf(stderr, "ERROR: TCR_SAME_START_TRACE: ReLU node %zu output is permuted\n",
                    layerIdx);
            exit(1);
        }
    }
    char file[64];
    snprintf(file, sizeof(file), "%02zu.%s.npy", layerIdx, g_nodeNames[layerIdx]);
    writeNpy(ctx, file, (const float *)tensor->data, sh->dimensions, sh->numberOfDimensions);
}

static char g_reluDir[600];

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

/* <dir>/param<i>.npy and momentum<i>.npy per parameter tensor in the optimizer's order (node
 * order; BN scale, then shift), running_mean<j>.npy and running_var<j>.npy per BN layer: the
 * order train_pytorch.training_state lists them in. */
static void writeTrainingState(const model_t *m, const optimizer_t *sgd, const char *dir) {
    ensureDir(dir);
    char file[48];
    for (size_t i = 0; i < sgd->sizeStates; ++i) {
        const size_t n[1] = {calcNumberOfElementsByParameter(sgd->parameter[i])};
        snprintf(file, sizeof(file), "param%02zu.npy", i);
        writeNpy(dir, file, (const float *)sgd->parameter[i]->param->data, n, 1);
        snprintf(file, sizeof(file), "momentum%02zu.npy", i);
        writeNpy(dir, file, (const float *)sgd->states[i]->stateBuffers[0]->data, n, 1);
    }
    size_t bn = 0;
    for (size_t l = 0; l < m->numLayers; ++l) {
        if (m->layers[l]->type != BATCHNORM1D) {
            continue;
        }
        const batchNorm1dConfig_t *c = m->layers[l]->config->batchNorm1d;
        const size_t n[1] = {c->numChannels};
        snprintf(file, sizeof(file), "running_mean%02zu.npy", bn);
        writeNpy(dir, file, (const float *)c->runningMean->data, n, 1);
        snprintf(file, sizeof(file), "running_var%02zu.npy", bn);
        writeNpy(dir, file, (const float *)c->runningVar->data, n, 1);
        ++bn;
    }
}

/* <dir>/val_probs.npy: the eval-mode softmax output (running BN statistics, Dropout off) of the
 * first SAME_START_EVAL_ROWS validation samples, [rows, classes]. */
static void writeValProbs(const model_t *m, const char *dir) {
    if (getValSize() < SAME_START_EVAL_ROWS) {
        fprintf(stderr, "ERROR: val holds %zu samples, val_probs.npy needs %d\n", getValSize(),
                SAME_START_EVAL_ROWS);
        exit(1);
    }
    float *probs = reserveMemory(SAME_START_EVAL_ROWS * g_numClasses * sizeof(float));
    for (size_t i = 0; i < SAME_START_EVAL_ROWS; ++i) {
        sample_t *s = getValSample(i);
        batchView_t itemView;
        tensor_t *out = inference(m, batchViewOf(&itemView, s->item));
        memcpy(probs + i * g_numClasses, out->data, g_numClasses * sizeof(float));
        freeTensor(out);
        freeSample(s);
    }
    writeNpy(dir, "val_probs.npy", probs, (const size_t[]){SAME_START_EVAL_ROWS, g_numClasses}, 2);
    freeReservedMemory(probs);
}

/* The first cfg->sameStartSteps steps of trainingRun's epoch 0: the train loader is shuffled
 * under epoch 0's key, then trainingEpochDefault (the per-batch code trainingRun runs) trains over
 * a copy of the loader whose dataset ends after those steps. Writes <outDir>/step_losses.npy (one
 * loss per step), the training state after the last step to <outDir>/state/, and
 * <outDir>/val_probs.npy. same_start.py runs 1 step for the state and eval checks and 100 for the
 * loss curve. With TCR_SAME_START_TRACE=1 the step runs through tracedGrads and also writes the
 * ReLU outputs to <outDir>/relu/; same_start.py requires its other outputs to be bit-equal to an
 * untraced run's. */
static int runSameStart(const tcrModel_t *r, const runConfig_t *cfg, trainingRng_t *rng) {
    if (getTrainSize() / BATCH < cfg->sameStartSteps) {
        fprintf(stderr, "ERROR: TCR_SAME_START: epoch 0 holds %zu steps, fewer than %zu\n",
                getTrainSize() / BATCH, cfg->sameStartSteps);
        exit(1);
    }
    g_sameStartSteps = cfg->sameStartSteps;
    loadTwinState(&r->model, cfg->sameStartDir);
    dataLoader_t *trainLoader = dataLoaderInit(getTrainSample, getTrainSize, BATCH, NULL, NULL,
                                               /*shuffle*/ true, /*dropLast*/ true);
    dataLoaderSetReshufflePerEpoch(trainLoader, true);
    const rngKey_t shuffleKey = trainingRngShuffleKey(rng, trainLoader->reshufflePerEpoch);
    dataLoaderShuffle(trainLoader, &shuffleKey);
    dataLoader_t window = *trainLoader;
    window.getDatasetSize = sameStartSamples;

    optimizer_t *sgd = createPaperOptimizer(&r->model);
    const trainingCall_t call = {.rng = rng};
    ensureDir(cfg->outDir);
    if (cfg->sameStartTrace) {
        snprintf(g_reluDir, sizeof(g_reluDir), "%s/relu", cfg->outDir);
        ensureDir(g_reluDir);
    }
    (void)trainingEpochDefault(&r->model, LOSS, &window, sgd,
                               cfg->sameStartTrace ? tracedStep : recordStepLoss, REDUCTION_MEAN,
                               cfg->microBatch, &call, NULL);

    writeNpy(cfg->outDir, "step_losses.npy", g_stepLoss, (const size_t[]){g_stepsRecorded}, 1);
    char stateDir[600];
    snprintf(stateDir, sizeof(stateDir), "%s/state", cfg->outDir);
    writeTrainingState(&r->model, sgd, stateDir);
    writeValProbs(&r->model, cfg->outDir);
    printf("TCR_SAME_START: %zu steps, loss %.6f -> %.6f, wrote step_losses.npy, state/ and "
           "val_probs.npy to %s\n",
           g_stepsRecorded, (double)g_stepLoss[0], (double)g_stepLoss[g_stepsRecorded - 1],
           cfg->outDir);
    freeDataLoader(trainLoader);
    return 0;
}

/* trainingRun over the paper's recipe: the optimizer above, STEP_LR per epoch, validation after
 * every epoch and the test set once at the end. remat is the chosen scheduler or NULL. With
 * TCR_DUMP_STATE the final training state goes to <dir>/state/ and the validation probabilities
 * to <dir>/val_probs.npy, the layout of the same-start check, so two runs compare file by file. */
static int runPaperTraining(const tcrModel_t *r, const runConfig_t *cfg, trainingRng_t *rng,
                            size_t datasetBytes, const rematSelection_t *sel,
                            rematScheduler_t *remat) {
    const size_t stepSize = paperStepSizeEpochs(getTrainSize());
    const size_t epochs = g_runEpochs;

    dataLoader_t *trainLoader = dataLoaderInit(getTrainSample, getTrainSize, BATCH, NULL, NULL,
                                               /*shuffle*/ true, /*dropLast*/ true);
    dataLoaderSetReshufflePerEpoch(trainLoader, true);
    dataLoader_t *valLoader = dataLoaderInit(getValSample, getValSize, 1, NULL, NULL,
                                             /*shuffle*/ false, /*dropLast*/ true);
    /* One index per sample: dataset-proportional like the splits themselves, so it is reported
     * apart from the training memory. */
    const size_t loaderIndexBytes = (getTrainSize() + getValSize()) * sizeof(size_t);

    optimizer_t *sgd = createPaperOptimizer(&r->model);
    lrScheduler_t lrSched;
    stepLrInit(&lrSched, sgd, stepSize, LR_GAMMA);

    ensureDir(cfg->outDir);
    char logPath[600];
    snprintf(logPath, sizeof(logPath), "%s/c.json", cfg->outDir);
    g_log = fopen(logPath, "w");
    if (g_log == NULL) {
        fprintf(stderr, "ERROR: cannot open %s: %s\n", logPath, strerror(errno));
        return 1;
    }
    printf("epochs=%zu step_size=%zu micro_batch=%zu seed=%u log=%s\n", epochs, stepSize,
           cfg->microBatch, cfg->seed, logPath);
    fprintf(g_log,
            "{\n"
            "  \"impl\": \"c\",\n"
            "  \"example\": \"" EXAMPLE_NAME "\",\n"
            "  \"config\": {\"epochs\": %zu, \"batch\": %d, \"lr\": %.6f, \"momentum\": %.6f, "
            "\"seed\": %u, \"lr_schedule\": \"step\", \"gamma\": %.6f, \"step_size\": %zu, "
            "\"optimizer\": \"sgd\", \"weight_decay\": %.6f, \"reshuffle\": 1, "
            "\"width\": \"%s\", \"micro_batch\": %zu, \"num_params\": %zu",
            epochs, BATCH, (double)BASE_LR, (double)MOMENTUM, cfg->seed, (double)LR_GAMMA, stepSize,
            (double)WEIGHT_DECAY, cfg->halfWidth ? "half" : "full", cfg->microBatch, r->numParams);
    rematSelectPrintConfigKeys(g_log, sel);
    fprintf(g_log,
            ", \"spec_augment\": %d, \"toolchain\": \"%s\"},\n"
            "  \"epochs\": [\n",
            g_specAugOn ? 1 : 0, __VERSION__);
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
        trainingRun(&r->model, LOSS, trainLoader, valLoader, sgd, epochs, calculateGradsSequential,
                    inferenceWithLoss, &options);
    const size_t heapPeak = memProfilePeakBytes();
    /* Created after the training peak is read, so its index array stays out of that peak. */
    dataLoader_t *testLoader = dataLoaderInit(getTestSample, getTestSize, 1, NULL, NULL,
                                              /*shuffle*/ false, /*dropLast*/ true);
    const epochStats_t test = evaluationEpochWithMetrics(
        &r->model, CROSS_ENTROPY, testLoader, inferenceWithLoss, REDUCTION_MEAN, cfg->microBatch);
    const double wallS = secondsSince(&runT0);

    fprintf(g_log,
            "\n  ],\n"
            "  \"final\": {\"test_loss\": %.6f, \"test_acc\": %.6f, \"test_auc\": null, "
            "\"diverged\": %d, \"epochs_completed\": %zu}",
            (double)test.loss, (double)test.accuracy, result.stoppedOnNonFiniteLoss ? 1 : 0,
            result.epochsCompleted);
#ifdef ODT_MEM_PROFILE
    /* Training memory excludes everything dataset-proportional: the loaded splits and the
     * train/val loader index arrays. */
    const size_t trainHeapPeak = heapPeak - datasetBytes - loaderIndexBytes;
    fprintf(g_log,
            ",\n  \"memory\": {\"dataset_b\": %zu, \"loader_index_b\": %zu, "
            "\"heap_peak_b\": %zu, \"train_heap_peak_b\": %zu}",
            datasetBytes, loaderIndexBytes, heapPeak, trainHeapPeak);
    printf("MEMORY dataset_b=%zu loader_index_b=%zu heap_peak_b=%zu train_heap_peak_b=%zu\n",
           datasetBytes, loaderIndexBytes, heapPeak, trainHeapPeak);
#else
    (void)datasetBytes;
    (void)loaderIndexBytes;
    (void)heapPeak;
#endif
    fprintf(g_log, "\n}\n");
    fclose(g_log);
    printf("FINAL test_loss=%.4f test_acc=%.4f wall_s=%.1f\n", (double)test.loss,
           (double)test.accuracy, wallS);
    if (cfg->dumpStateDir != NULL) {
        char stateDir[600];
        snprintf(stateDir, sizeof(stateDir), "%s/state", cfg->dumpStateDir);
        writeTrainingState(&r->model, sgd, stateDir);
        writeValProbs(&r->model, cfg->dumpStateDir);
        printf("TCR_DUMP_STATE: wrote state/ and val_probs.npy to %s\n", cfg->dumpStateDir);
    }
    /* A diverged run is a recorded result (final.diverged), not a failed program. */
    return 0;
}

/* The scheduler is keyed to every training input, [microBatch, 40, T]; it reads the input's shape
 * and dtype only, so a header without data serves in plan mode too. DUMP_PROBLEM and DRY_PLAN
 * print nothing but the problem and its hash line, or the plan line: a planner reads both streams
 * whole. */
int main(void) {
    rematSelection_t sel;
    if (!rematSelectFromEnv(&sel, MAX_NODES)) {
        return 1;
    }
    const runConfig_t cfg = readConfig(&sel);
    const bool quiet = sel.dumpProblem || sel.dryPlan;
    size_t datasetBytes = 0;
    if (cfg.planWithoutData) {
        g_inputLen = cfg.inputLen;
        g_numClasses = cfg.numClasses;
    } else {
        loadDatasets(cfg.dataDir);
        requireDataMatches(&cfg);
        datasetBytes = memProfileMark();
        if (!quiet) {
            printf("data: train %zu, val %zu, test %zu, [%d, %zu], %zu classes\n", getTrainSize(),
                   getValSize(), getTestSize(), IN_CHANNELS, g_inputLen, g_numClasses);
#ifdef ODT_MEM_PROFILE
            printf("MEMORY after load: live %zu, peak %zu\n", datasetBytes, memProfilePeakBytes());
#endif
        }
        g_runEpochs =
            cfg.epochsOverride > 0 ? cfg.epochsOverride : 3 * paperStepSizeEpochs(getTrainSize());
        if (cfg.specAugDir != NULL) {
            /* The stream must cover every epoch the run trains (the same-start trains epoch 0 of
             * that run); its epoch rows and the ring count as training memory. */
            char path[600];
            snprintf(path, sizeof(path), "%s/masks_seed%u.npy", cfg.specAugDir, cfg.seed);
            specAugOpen(&g_specAug, path, g_runEpochs, getTrainSize());
            specAugRingInit(&g_specAugRing, BATCH, IN_CHANNELS, g_inputLen);
            g_specAugOn = true;
            if (!quiet) {
                printf("TCR_SPECAUG: %s, %zu of its %zu epochs\n", path, g_runEpochs,
                       g_specAug.epochs);
            }
        }
    }

    layerQuant_t lq;
    layerQuantInitUniform(&lq, quantizationInitFloat());
    trainingRng_t rng;
    trainingRngInit(&rng, cfg.seed);
    /* The same-start check turns Dropout off: matching masks across implementations needs
     * tooling that does not exist. */
    const float dropoutP = cfg.sameStartDir != NULL ? 0.0f : DROPOUT_P;
    tcrModel_t r = buildModel(cfg.halfWidth, g_numClasses, dropoutP, cfg.microBatch, &lq, &rng);
    r.numParams = walkCount(&r.model, countParameter);
    checkModel(quiet, &r, cfg.halfWidth, g_inputLen, g_numClasses);
    if (!quiet) {
        printf("parameter tensors: %zu, of them BN scale/shift (no weight decay): %zu\n",
               walkCount(&r.model, countAllParameterTensors),
               walkCount(&r.model, countNormParameter));
    }

    if (cfg.sameStartDir != NULL) {
        return runSameStart(&r, &cfg, &rng);
    }

    /* Zeroed, so the final deinit is a no-op when no scheduler was built. */
    rematScheduler_t remat = {0};
    if (sel.chosen) {
        size_t dims[3] = {cfg.microBatch, IN_CHANNELS, g_inputLen};
        size_t order[3] = {0, 1, 2};
        shape_t shape = {.dimensions = dims, .orderOfDimensions = order, .numberOfDimensions = 3};
        quantization_t q = {.type = FLOAT32};
        const tensor_t inputLike = {.shape = &shape, .quantization = &q};
        if (sel.dumpProblem) {
            return rematSelectDumpProblem(stdout, stderr, &r.model, LOSS, &inputLike) ? 0 : 1;
        }
        if (!rematSelectInit(&remat, &sel, EXAMPLE_NAME, &r.model, LOSS, &inputLike)) {
            return 1;
        }
        if (sel.dryPlan) {
            rematSelectPrintPlan(stdout, EXAMPLE_NAME, &sel, &remat);
            rematSchedulerDeinit(&remat);
            return 0;
        }
    }
    const int rc = runPaperTraining(&r, &cfg, &rng, datasetBytes, &sel, sel.chosen ? &remat : NULL);
    rematSchedulerDeinit(&remat);
    return rc;
}
