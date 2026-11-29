#define SOURCE_FILE "kws_kwt_train_c"

#include <errno.h>
#include <math.h>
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
#include "ClsPosEmbedApi.h"
#include "Common.h"
#include "Conv1dApi.h"
#include "DataLoader.h"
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
#include "MultiHeadAttentionApi.h"
#include "NPYLoaderApi.h"
#include "OptimizerApi.h"
#include "ParameterWalk.h"
#include "QuantizationApi.h"
#include "RNG.h"
#include "RematScheduler.h"
#include "SelectTokenApi.h"
#include "SoftmaxApi.h"
#include "StorageApi.h"
#include "Tensor.h"
#include "TensorApi.h"
#include "TraceApi.h"
#include "TrainingEpochDefault.h"
#include "TrainingLoopApi.h"
#include "npy_writer.h"
#include "spec_augment.h"

/* KWT-1, the Keyword Transformer (Berg et al. 2021), trained with the reference's recipe (see
 * README.md). The input is MFCC [40, 98] (coefficients as channels, frames as length); the class
 * count comes from the data. */

#define IN_CHANNELS 40
#define FRAMES 98
#define D_MODEL 64
#define HEADS 1
#define MLP_DIM 256
#define NUM_BLOCKS 12
#define LN_EPS 1e-6f
#define BATCH 512
#define DEFAULT_MICROBATCH 64
/* Evaluation stacks this many rows per forward, whatever the training micro-batch. */
#define EVAL_MICROBATCH 64
#define BASE_LR 1e-3f
#define WEIGHT_DECAY 0.1
#define ADAM_BETA1 0.9
#define ADAM_BETA2 0.999
#define ADAM_EPS 1e-7
#define LABEL_SMOOTHING 0.1f
#define WARMUP_EPOCHS 10
#define EPOCHS 320
/* The reference's own KWT-1 summary (12 classes, out projection with bias). */
#define KWT1_PARAMS_12_CLASSES 607308u

/* proj, embed, 8 per block (att, add, ln1, ffn1, gelu, ffn2, add, ln2), select, head, softmax */
#define MAX_NODES (2 + 8 * NUM_BLOCKS + 3)
/* one input per node, plus the second input of each ADD */
#define MAX_EDGES (MAX_NODES + 2 * NUM_BLOCKS)

/* KWT_SAME_START_STEPS range: 1 for the one-update check, up to 100 for the loss curve; unset
 * runs 100, or all of epoch 0 when it is shorter (72 on data A) */
#define SAME_START_MAX_STEPS 100
/* validation rows whose eval-mode probabilities the same-start mode writes */
#define SAME_START_EVAL_ROWS 200

typedef struct runConfig {
    const char *dataDir;
    unsigned seed;
    size_t microBatch;
    size_t steps; /* 0 = the whole schedule */
    bool recomputeProbs;
    const char *outDir;
    const char *sameStartDir; /* NULL = the recipe's training run */
    size_t sameStartSteps;    /* 0 = unset, resolved once the train split is loaded */
    bool sameStartTrace;      /* the one update's first micro-batch through tracedGrads */
    const char *specAugDir;   /* NULL = no SpecAugment; else holds masks_seed<seed>.npy */
} runConfig_t;

static dataset_t g_train;
static dataset_t g_val;
static dataset_t g_test;
static size_t g_numClasses;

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

static runConfig_t readConfig(void) {
    runConfig_t cfg = {0};
    cfg.dataDir = envString("KWS_DATA_DIR");
    if (cfg.dataDir == NULL) {
        fprintf(stderr, "ERROR: KWS_DATA_DIR is required (a directory with "
                        "{train,val,test}_{x,y}.npy)\n");
        exit(1);
    }
    cfg.seed = (unsigned)envLong("KWT_SEED", 42, 0, (long)UINT32_MAX);
    cfg.microBatch = (size_t)envLong("KWT_MICROBATCH", DEFAULT_MICROBATCH, 1, BATCH);
    if (BATCH % cfg.microBatch != 0) {
        failUsage("the micro-batch must divide the batch of 512", "KWT_MICROBATCH",
                  getenv("KWT_MICROBATCH"));
    }
    /* The upper bound is checked against the schedule once the train split is loaded. */
    cfg.steps = (size_t)envLong("KWT_STEPS", 0, 1, 1000000000L);
    cfg.recomputeProbs = envLong("KWT_RECOMPUTE_PROBS", 0, 0, 1) == 1;
    cfg.outDir = envString("KWT_OUT") != NULL ? envString("KWT_OUT") : "examples/kws_kwt/logs";
    cfg.sameStartDir = envString("KWT_SAME_START");
    cfg.sameStartSteps = (size_t)envLong("KWT_SAME_START_STEPS", 0, 1, SAME_START_MAX_STEPS);
    cfg.sameStartTrace = envLong("KWT_SAME_START_TRACE", 0, 0, 1) == 1;
    if (cfg.sameStartTrace && (cfg.sameStartDir == NULL || cfg.sameStartSteps != 1)) {
        fprintf(stderr, "ERROR: KWT_SAME_START_TRACE=1 traces the one update of a same-start "
                        "run: set KWT_SAME_START and KWT_SAME_START_STEPS=1\n");
        exit(1);
    }
    cfg.specAugDir = envString("KWT_SPECAUG");
    /* The check must cover the mask path the sweep trains on. */
    if (cfg.sameStartDir != NULL && cfg.specAugDir == NULL) {
        fprintf(stderr, "ERROR: KWT_SAME_START runs with SpecAugment on: set KWT_SPECAUG\n");
        exit(1);
    }
    return cfg;
}

static int32_t labelAt(const tensorArray_t *labels, size_t i) {
    return ((const int32_t *)labels->array[i]->data)[0];
}

/* The target distribution per sample: (1 - s) * onehot + s / classes, s = smoothing. Training
 * gets s = LABEL_SMOOTHING (the reference's smoothed CE, written into the target since FLOAT32 CE
 * takes any distribution); evaluation gets s = 0, plain CE as in the twin. */
static tensorArray_t *buildTargets(const tensorArray_t *intLabels, const char *split,
                                   float smoothing) {
    tensorArray_t *out = reserveMemory(sizeof(tensorArray_t));
    out->array = reserveMemory(intLabels->size * sizeof(tensor_t *));
    out->size = intLabels->size;
    const float off = smoothing / (float)g_numClasses;
    for (size_t i = 0; i < intLabels->size; ++i) {
        const int32_t cls = labelAt(intLabels, i);
        if (cls < 0 || (size_t)cls >= g_numClasses) {
            fprintf(stderr, "ERROR: %s label %d at row %zu is outside [0, %zu)\n", split, cls, i,
                    g_numClasses);
            exit(1);
        }
        tensor_t *t =
            initTensor(buildOwnedShape((size_t[]){g_numClasses}, 1), quantizationInitFloat(), NULL);
        float *p = (float *)t->data;
        for (size_t c = 0; c < g_numClasses; ++c) {
            p[c] = off;
        }
        p[cls] = 1.0f - smoothing + off;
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

/* Every split must hold [N, 40, 98] items and N labels: KWT-1's position table has one row per
 * frame plus the class token. The rank is checked before any dimension is read. */
static void checkItems(const tensorArray_t *items, const tensorArray_t *labels, const char *split) {
    if (items->size == 0 || items->size != labels->size) {
        fprintf(stderr, "ERROR: %s has %zu items and %zu labels\n", split, items->size,
                labels->size);
        exit(1);
    }
    const shape_t *s = items->array[0]->shape;
    if (s->numberOfDimensions != 2 || s->dimensions[0] != IN_CHANNELS ||
        s->dimensions[1] != FRAMES) {
        fprintf(stderr, "ERROR: %s items are not [%d, %d]\n", split, IN_CHANNELS, FRAMES);
        exit(1);
    }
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
        splits[s]->labels = buildTargets(y, names[s], s == 0 ? LABEL_SMOOTHING : 0.0f);
        freeTensorArray(y);
    }
    for (size_t s = 0; s < 3; ++s) {
        snprintf(file, sizeof(file), "%s_x.npy", names[s]);
        splits[s]->items = loadArray(dir, file, FLOAT32, "float32");
        checkItems(splits[s]->items, splits[s]->labels, names[s]);
    }
    if (g_train.items->size < BATCH) {
        fprintf(stderr, "ERROR: train holds %zu samples, fewer than one batch of %d\n",
                g_train.items->size, BATCH);
        exit(1);
    }
}

/* With KWT_SPECAUG, training samples (and only they) are masked copies in a ring of one macro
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
/* Node names; the same-start mode maps them to the twin's export files. */
static char g_nodeNames[MAX_NODES][24];
/* The nodes whose forward output the traced same-start step writes. */
static bool g_traceNode[MAX_NODES];

/* Node j draws its init values from trainingRngInitKey(rng, j). */
typedef struct kwtBuilder {
    graphBuilder_t g;
    layerQuant_t *lq;
    const trainingRng_t *rng;
    size_t next;
    size_t maxRows;
    bool recomputeProbs;
} kwtBuilder_t;

static weightInit_t truncNormal(const rngKey_t *key) {
    return (weightInit_t){.scheme = INIT_TRUNC_NORMAL, .key = key};
}

static void nameNode(kwtBuilder_t *b, const char *prefix, const char *name, bool traced) {
    snprintf(g_nodeNames[b->next], sizeof(g_nodeNames[0]), "%s%s", prefix, name);
    g_traceNode[b->next] = traced;
    ++b->next;
}

static uint16_t addNode(kwtBuilder_t *b, const char *prefix, const char *name, bool traced,
                        layer_t *layer, uint16_t in) {
    nameNode(b, prefix, name, traced);
    return graphNode(&b->g, layer, in);
}

static uint16_t addResidual(kwtBuilder_t *b, const char *prefix, const char *name, uint16_t x,
                            uint16_t y) {
    nameNode(b, prefix, name, false);
    return graphMerge(&b->g, addLayerInit(b->lq), x, y);
}

static uint16_t linear(kwtBuilder_t *b, const char *prefix, const char *name, size_t in, size_t out,
                       uint16_t input) {
    const rngKey_t key = trainingRngInitKey(b->rng, b->next);
    layer_t *l = linearLayerInit(
        &(linearInit_t){.inFeatures = in, .outFeatures = out, .weightInit = truncNormal(&key)},
        b->lq);
    return addNode(b, prefix, name, strcmp(name, "head") == 0, l, input);
}

static uint16_t layerNorm(kwtBuilder_t *b, const char *prefix, const char *name, uint16_t input) {
    layerNormInit_t ln = {.normalizedShape = (size_t[]){D_MODEL}, .numNormDims = 1, .eps = LN_EPS};
    return addNode(b, prefix, name, true, layerNormLayerInit(&ln, b->lq), input);
}

/* Post-norm: x = LN(x + MHA(x)); x = LN(x + FFN(x)), FFN = Linear -> GELU -> Linear. */
static uint16_t encoderBlock(kwtBuilder_t *b, size_t i, uint16_t x) {
    char prefix[12];
    snprintf(prefix, sizeof(prefix), "block%02zu.", i);
    const rngKey_t key = trainingRngInitKey(b->rng, b->next);
    layer_t *att = mhaLayerInit(&(mhaInit_t){.embedDim = D_MODEL,
                                             .numHeads = HEADS,
                                             .seqLen = FRAMES + 1,
                                             .maxRows = b->maxRows,
                                             .qkvBias = false,
                                             .outBias = BIAS_TRUE,
                                             .recomputeProbs = b->recomputeProbs,
                                             .weightInit = truncNormal(&key)},
                                b->lq);
    const uint16_t a = addNode(b, prefix, "att", false, att, x);
    x = layerNorm(b, prefix, "ln1", addResidual(b, prefix, "add1", x, a));
    uint16_t f = linear(b, prefix, "ffn1", D_MODEL, MLP_DIM, x);
    f = addNode(b, prefix, "gelu", false, geluLayerInit(b->lq), f);
    f = linear(b, prefix, "ffn2", MLP_DIM, D_MODEL, f);
    return layerNorm(b, prefix, "ln2", addResidual(b, prefix, "add2", x, f));
}

typedef struct kwtModel {
    model_t model;
    size_t numParams;
    size_t projNode;
    size_t embedNode;
    size_t blockNode[NUM_BLOCKS];
    size_t selectNode;
} kwtModel_t;

/* maxRows: the largest stacked call any layer sees, max(training, evaluation micro-batch); the
 * attention layers size their saved state for it. */
static kwtModel_t buildModel(size_t classes, size_t maxRows, bool recomputeProbs, layerQuant_t *lq,
                             const trainingRng_t *rng) {
    kwtModel_t r = {0};
    kwtBuilder_t b = {
        .lq = lq, .rng = rng, .next = 0, .maxRows = maxRows, .recomputeProbs = recomputeProbs};
    graphBegin(&b.g, g_layers, g_inputStart, g_inputIds, MAX_NODES, MAX_EDGES);

    /* Conv1d k1 is the reference's per-frame Dense(40 -> 64) on the channels-first input. */
    const rngKey_t projKey = trainingRngInitKey(rng, b.next);
    uint16_t h = addNode(&b, "", "proj", true,
                         conv1dLayerInit(&(conv1dInit_t){.inChannels = IN_CHANNELS,
                                                         .outChannels = D_MODEL,
                                                         .kernelSize = 1,
                                                         .weightInit = truncNormal(&projKey)},
                                         lq),
                         GRAPH_INPUT);
    r.projNode = b.next - 1;
    const rngKey_t embedKey = trainingRngInitKey(rng, b.next);
    h = addNode(&b, "", "embed", true,
                clsPosEmbedLayerInit(&(clsPosEmbedInit_t){.embedDim = D_MODEL,
                                                          .numTokens = FRAMES,
                                                          .weightInit = truncNormal(&embedKey)},
                                     lq),
                h);
    r.embedNode = b.next - 1;
    for (size_t i = 0; i < NUM_BLOCKS; ++i) {
        h = encoderBlock(&b, i, h);
        r.blockNode[i] = b.next - 1;
    }
    h = addNode(&b, "", "select", true, selectTokenLayerInit(0, lq), h);
    r.selectNode = b.next - 1;
    h = linear(&b, "", "head", D_MODEL, classes, h);
    (void)addNode(&b, "", "softmax", true, softmaxLayerInit(lq), h);
    r.model = graphFinish(&b.g);
    return r;
}

static void countParameter(const paramRef_t *ref, void *ctx) {
    *(size_t *)ctx += calcNumberOfElementsByParameter(ref->parameter);
}

static void countNoDecayParameter(const paramRef_t *ref, void *ctx) {
    if (paramSelectNoDecay(ref, NULL)) {
        ++*(size_t *)ctx;
    }
}

static void countAllParameterTensors(const paramRef_t *ref, void *ctx) {
    (void)ref;
    ++*(size_t *)ctx;
}

static size_t walkCount(const model_t *m, paramVisitFn_t visit) {
    size_t n = 0;
    forEachTrainableParameter(m, visit, &n);
    return n;
}

/* The count spec section 5 breaks KWT-1 into, written out apart from the walk over the built
 * model, so a wrong layer argument shows up as a mismatch. */
static size_t expectedParamCount(size_t classes) {
    const size_t proj = IN_CHANNELS * D_MODEL + D_MODEL;
    const size_t embed = D_MODEL + (FRAMES + 1) * D_MODEL;
    const size_t attention = D_MODEL * 3 * D_MODEL + D_MODEL * D_MODEL + D_MODEL;
    const size_t ffn = D_MODEL * MLP_DIM + MLP_DIM + MLP_DIM * D_MODEL + D_MODEL;
    const size_t norms = 2 * 2 * D_MODEL;
    const size_t head = D_MODEL * classes + classes;
    return proj + embed + NUM_BLOCKS * (attention + ffn + norms) + head;
}

/* Prints every node's output shape for one sample and the parameter count; exits 1 unless the
 * checkpoints match KWT-1 and, at 12 classes, the count is the reference's 607,308. */
static void checkModel(const kwtModel_t *r, size_t classes) {
    const size_t n = r->model.numLayers;
    size_t dims[MAX_NODES + 1][3];
    size_t order[MAX_NODES + 1][3];
    shape_t shapes[MAX_NODES + 1];
    for (size_t j = 0; j <= n; ++j) {
        shapes[j] = (shape_t){.dimensions = dims[j], .orderOfDimensions = order[j]};
    }
    size_t inDims[3] = {1, IN_CHANNELS, FRAMES};
    size_t inOrder[3] = {0, 1, 2};
    const shape_t input = {
        .dimensions = inDims, .orderOfDimensions = inOrder, .numberOfDimensions = 3};
    modelShapePass(&r->model, &input, shapes);

    for (size_t j = 0; j < n; ++j) {
        const shape_t *s = &shapes[j + 1];
        printf("node %3zu %-14s [", j, g_nodeNames[j]);
        for (size_t d = 1; d < s->numberOfDimensions; ++d) {
            printf(d > 1 ? ",%zu" : "%zu", s->dimensions[d]);
        }
        printf("]\n");
    }

    bool ok = true;
    const struct {
        size_t node, rows, cols;
        const char *what;
    } want[] = {
        {r->projNode, D_MODEL, FRAMES, "proj"},
        {r->embedNode, FRAMES + 1, D_MODEL, "embed"},
        {r->blockNode[0], FRAMES + 1, D_MODEL, "block00"},
        {r->blockNode[NUM_BLOCKS - 1], FRAMES + 1, D_MODEL, "block11"},
    };
    for (size_t i = 0; i < sizeof(want) / sizeof(want[0]); ++i) {
        const shape_t *s = &shapes[want[i].node + 1];
        if (s->numberOfDimensions != 3 || s->dimensions[1] != want[i].rows ||
            s->dimensions[2] != want[i].cols) {
            fprintf(stderr, "ERROR: %s output is not [%zu,%zu]\n", want[i].what, want[i].rows,
                    want[i].cols);
            ok = false;
        }
    }
    const shape_t *sel = &shapes[r->selectNode + 1];
    if (sel->numberOfDimensions != 2 || sel->dimensions[1] != D_MODEL) {
        fprintf(stderr, "ERROR: the selected token is not [%d]\n", D_MODEL);
        ok = false;
    }
    const shape_t *out = &shapes[n];
    if (out->numberOfDimensions != 2 || out->dimensions[1] != classes) {
        fprintf(stderr, "ERROR: the model output is not [%zu]\n", classes);
        ok = false;
    }

    const size_t expected = expectedParamCount(classes);
    printf("parameters: %zu (%zu classes)\n", r->numParams, classes);
    if (r->numParams != expected) {
        fprintf(stderr, "ERROR: %zu parameters, the layer list gives %zu\n", r->numParams,
                expected);
        ok = false;
    }
    if (classes == 12 && r->numParams != KWT1_PARAMS_12_CLASSES) {
        fprintf(stderr, "ERROR: %zu parameters, the reference's KWT-1 has %u\n", r->numParams,
                KWT1_PARAMS_12_CLASSES);
        ok = false;
    }
    if (!ok) {
        exit(1);
    }
}

static FILE *g_log = NULL;
static bool g_firstEpoch = true;
static struct timespec g_epochT0;
static size_t g_runEpochs;

static double secondsSince(const struct timespec *t0) {
    struct timespec t1;
    clock_gettime(CLOCK_MONOTONIC, &t1);
    return (double)(t1.tv_sec - t0->tv_sec) + (double)(t1.tv_nsec - t0->tv_nsec) * 1e-9;
}

/* The one place the epoch counter of the SpecAugment stream advances: trainingRun calls back
 * after the epoch's evaluation and before the next epoch's first sample, and the tail epoch of a
 * KWT_STEPS run calls it at the same point. */
static void epochCallback(epochInfo_t info, epochStats_t evalStats) {
    const double wallS = secondsSince(&g_epochT0);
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
    printf("epoch %zu: lr=%.6g train_loss=%.4f val_loss=%.4f val_acc=%.4f updates=%zu "
           "wall_s=%.2f\n",
           info.epoch, (double)info.learningRate, (double)info.trainLoss, (double)evalStats.loss,
           (double)evalStats.accuracy, info.parameterUpdates, wallS);
    fflush(stdout);
    clock_gettime(CLOCK_MONOTONIC, &g_epochT0);
}

/* mkdir -p: a sweep runner hands each run its own nested directory. */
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

/* AdamW with decay on the matrix weights only: biases, LayerNorm scale/shift, the class token
 * and the position table go to a group without decay (the reference's exclude list). */
static optimizer_t *createAdamW(const model_t *m) {
    /* caller-owned template: each moment buffer gets its own clone during creation */
    quantization_t *momentQ = quantizationInitFloat();
    optimizer_t *adamW =
        adamWCreateOptim(BASE_LR, ADAM_BETA1, ADAM_BETA2, ADAM_EPS, WEIGHT_DECAY, m, momentQ,
                         (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});
    freeQuantization(momentQ);
    (void)adamWAddGroup(adamW, m, paramSelectNoDecay, NULL, 1.0f, 0.0);
    return adamW;
}

static const lossConfig_t g_loss = {
    .funcType = CROSS_ENTROPY, .backwardReduction = REDUCTION_MEAN, .classWeights = NULL};

static dataLoader_t *trainLoaderInit(void) {
    dataLoader_t *l = dataLoaderInit(getTrainSample, getTrainSize, BATCH, NULL, NULL,
                                     /*shuffle*/ true, /*dropLast*/ true);
    dataLoaderSetReshufflePerEpoch(l, true);
    return l;
}

/* A copy of the train loader whose dataset ends after `steps` batches, shuffled first under the
 * key the next trainingRun epoch would use, so its batches are that epoch's first `steps`. The
 * copy shares the loader's index array. */
static size_t g_windowSamples;

static size_t windowSize(void) {
    return g_windowSamples;
}

static dataLoader_t epochPrefix(dataLoader_t *trainLoader, const trainingRng_t *rng, size_t steps) {
    const rngKey_t shuffleKey = trainingRngShuffleKey(rng, trainLoader->reshufflePerEpoch);
    dataLoaderShuffle(trainLoader, &shuffleKey);
    g_windowSamples = steps * BATCH;
    dataLoader_t window = *trainLoader;
    window.getDatasetSize = windowSize;
    return window;
}

/* ---- same-start ------------------------------------------------------------------------ */

/* The twin's export file of a parameter: <node name>.<suffix>.npy, the suffix by the parameter's
 * place in its layer's walk (README "Same-start export"). */
static const char *twinSuffix(layerType_t type, size_t ordinal) {
    static const char *const affine[] = {"weight", "bias"};
    static const char *const embed[] = {"class_token", "pos_emb"};
    static const char *const attention[] = {"wQkv", "wOut", "bOut"};
    switch (type) {
    case CONV1D:
    case LINEAR:
    case LAYERNORM:
        return ordinal < 2 ? affine[ordinal] : NULL;
    case CLS_POS_EMBED:
        return ordinal < 2 ? embed[ordinal] : NULL;
    case MULTI_HEAD_ATTENTION:
        return ordinal < 3 ? attention[ordinal] : NULL;
    default:
        return NULL;
    }
}

typedef struct twinLoad {
    const char *dir;
    size_t lastLayer;
    size_t ordinal;
    size_t numFiles;
} twinLoad_t;

/* Copies each export file into its parameter in walk order, after checking float32 and the
 * element count; modelLoadStateDict refuses attention models, so the walk does the loading. */
static void loadTwinParameter(const paramRef_t *ref, void *ctx) {
    twinLoad_t *s = ctx;
    s->ordinal = (s->numFiles > 0 && ref->layerIndex == s->lastLayer) ? s->ordinal + 1 : 0;
    s->lastLayer = ref->layerIndex;
    const char *suffix = twinSuffix(ref->layer->type, s->ordinal);
    if (suffix == NULL) {
        fprintf(stderr, "ERROR: KWT_SAME_START: no export file for parameter %zu of node %s\n",
                s->ordinal, g_nodeNames[ref->layerIndex]);
        exit(1);
    }
    char path[600];
    snprintf(path, sizeof(path), "%s/%s.%s.npy", s->dir, g_nodeNames[ref->layerIndex], suffix);
    tensor_t *t = npyLoadFlat(path);
    if (t == NULL) {
        fprintf(stderr, "ERROR: KWT_SAME_START: cannot load %s\n", path);
        exit(1);
    }
    tensor_t *param = ref->parameter->param;
    const size_t n = calcNumberOfElementsByTensor(param);
    if (t->quantization->type != FLOAT32 || param->quantization->type != FLOAT32) {
        fprintf(stderr, "ERROR: KWT_SAME_START: %s or its parameter is not float32\n", path);
        exit(1);
    }
    if (calcNumberOfElementsByTensor(t) != n) {
        fprintf(stderr, "ERROR: KWT_SAME_START: %s holds %zu values, the model expects %zu\n", path,
                calcNumberOfElementsByTensor(t), n);
        exit(1);
    }
    memcpy(param->data, t->data, n * sizeof(float));
    freeTensor(t);
    ++s->numFiles;
}

static void loadTwinState(const model_t *m, const char *dir) {
    twinLoad_t s = {.dir = dir};
    forEachTrainableParameter(m, loadTwinParameter, &s);
    printf("KWT_SAME_START: loaded %zu parameter tensors from %s\n", s.numFiles, dir);
}

static float g_stepLoss[SAME_START_MAX_STEPS];
static size_t g_gradCalls;
static size_t g_chunksPerStep;

/* Each grads call returns its chunk's mean loss; the step's batch mean is their mean over the
 * BATCH / microBatch chunks, as the twin's train_step sums it. */
static void addChunkLoss(const trainingStats_t *stats) {
    g_stepLoss[g_gradCalls / g_chunksPerStep] += stats->loss / (float)g_chunksPerStep;
    ++g_gradCalls;
}

static trainingStats_t *recordStepLoss(const model_t *model, lossConfig_t lossConfig,
                                       reduction_t forwardReduction, tensor_t *input,
                                       tensor_t *label, const trainingCall_t *call) {
    trainingStats_t *stats =
        calculateGradsSequential(model, lossConfig, forwardReduction, input, label, call);
    addChunkLoss(stats);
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

/* <dir>/<NNN>.<node name>.npy: the forward output of each g_traceNode node (proj, embed, every
 * LayerNorm, select, head, softmax) for the step's first micro-batch. KWT has no ReLU, so there
 * are no on/off decisions to record; these are the checkpoints a layer-by-layer comparison
 * needs, a few MB instead of every node of every chunk. */
static void traceSink(void *ctx, size_t layerIdx, layerType_t layerType, const char *phase,
                      tensor_t *tensor) {
    (void)layerType;
    if (layerIdx >= MAX_NODES || !g_traceNode[layerIdx] || strcmp(phase, "fwd") != 0) {
        return;
    }
    const shape_t *sh = tensor->shape;
    for (size_t d = 0; d < sh->numberOfDimensions; ++d) {
        if (sh->orderOfDimensions[d] != d) {
            fprintf(stderr, "ERROR: KWT_SAME_START_TRACE: node %zu output is permuted\n", layerIdx);
            exit(1);
        }
    }
    char file[64];
    snprintf(file, sizeof(file), "%03zu.%s.npy", layerIdx, g_nodeNames[layerIdx]);
    writeNpy(ctx, file, (const float *)tensor->data, sh->dimensions, sh->numberOfDimensions);
}

static char g_traceDir[600];

static trainingStats_t *tracedStep(const model_t *model, lossConfig_t lossConfig,
                                   reduction_t forwardReduction, tensor_t *input, tensor_t *label,
                                   const trainingCall_t *call) {
    trainingStats_t *stats =
        g_gradCalls == 0
            ? tracedGrads(model, lossConfig, forwardReduction, input, label, traceSink, g_traceDir,
                          call)
            : calculateGradsSequential(model, lossConfig, forwardReduction, input, label, call);
    addChunkLoss(stats);
    return stats;
}

/* <dir>/param<i>.npy, exp_avg<i>.npy and exp_avg_sq<i>.npy per parameter tensor in the
 * optimizer's (walk) order: AdamW's first and second moments under torch's names. */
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
    if (getValSize() < SAME_START_EVAL_ROWS) {
        fprintf(stderr, "ERROR: KWT_SAME_START: val holds %zu samples, fewer than %d\n",
                getValSize(), SAME_START_EVAL_ROWS);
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

/* The first KWT_SAME_START_STEPS steps of the training run's epoch 0 at the constant LR 1e-3
 * (spec: same-start runs without the schedule, whose update 0 runs at LR 0), from the twin's
 * --export-init start and with SpecAugment (KWT_SPECAUG is required). Writes
 * <outDir>/step_losses.npy, the training state after the last step to <outDir>/state/ and
 * <outDir>/val_probs.npy. With KWT_SAME_START_TRACE=1 the step's first micro-batch runs through
 * tracedGrads and writes its checkpoints to <outDir>/trace/. */
static int runSameStart(const kwtModel_t *r, const runConfig_t *cfg, trainingRng_t *rng,
                        rematScheduler_t *remat) {
    const size_t epochSteps = getTrainSize() / BATCH;
    size_t planned = cfg->sameStartSteps;
    if (planned == 0) {
        /* unset: 100, or all of epoch 0 when it is shorter; at least 1, so an empty epoch fails */
        planned = epochSteps < SAME_START_MAX_STEPS ? epochSteps : SAME_START_MAX_STEPS;
        planned = planned > 0 ? planned : 1;
    }
    if (epochSteps < planned) {
        fprintf(stderr, "ERROR: KWT_SAME_START: epoch 0 holds %zu steps, fewer than %zu\n",
                epochSteps, planned);
        exit(1);
    }
    loadTwinState(&r->model, cfg->sameStartDir);
    dataLoader_t *trainLoader = trainLoaderInit();
    dataLoader_t window = epochPrefix(trainLoader, rng, planned);

    optimizer_t *adamW = createAdamW(&r->model);
    const trainingCall_t call = {.remat = remat, .rng = rng};
    ensureDir(cfg->outDir);
    if (cfg->sameStartTrace) {
        snprintf(g_traceDir, sizeof(g_traceDir), "%s/trace", cfg->outDir);
        ensureDir(g_traceDir);
    }
    g_chunksPerStep = BATCH / cfg->microBatch;
    (void)trainingEpochDefault(&r->model, g_loss, &window, adamW,
                               cfg->sameStartTrace ? tracedStep : recordStepLoss, REDUCTION_MEAN,
                               cfg->microBatch, &call, NULL);

    const size_t steps = g_gradCalls / g_chunksPerStep;
    writeNpy(cfg->outDir, "step_losses.npy", g_stepLoss, (const size_t[]){steps}, 1);
    char stateDir[600];
    snprintf(stateDir, sizeof(stateDir), "%s/state", cfg->outDir);
    writeTrainingState(adamW, stateDir);
    writeValProbs(&r->model, cfg->outDir);
    printf("KWT_SAME_START: %zu steps, loss %.6f -> %.6f, wrote step_losses.npy, state/ and "
           "val_probs.npy to %s\n",
           steps, (double)g_stepLoss[0], (double)g_stepLoss[steps - 1], cfg->outDir);
    freeDataLoader(trainLoader);
    return 0;
}

/* ---- the recipe's training run --------------------------------------------------------- */

/* The last, partial epoch of a KWT_STEPS run: the first `steps` batches of the epoch trainingRun
 * would run next, then the evaluation and the callback trainingRun would do. Returns true when
 * its train or val loss is not finite. */
static bool runTailEpoch(const model_t *m, dataLoader_t *trainLoader, dataLoader_t *valLoader,
                         optimizer_t *adamW, lrScheduler_t *lrSched, size_t epoch, size_t steps,
                         size_t microBatch, trainingRng_t *rng, rematScheduler_t *remat) {
    dataLoader_t window = epochPrefix(trainLoader, rng, steps);
    epochInfo_t info = {.epoch = epoch,
                        .batchSize = BATCH,
                        .parameterUpdates = steps,
                        .learningRate = optimizerFunctions[adamW->type].getLr(adamW)};
    const trainingCall_t call = {.remat = remat, .rng = rng};
    info.trainLoss = trainingEpochDefault(m, g_loss, &window, adamW, calculateGradsSequential,
                                          REDUCTION_MEAN, microBatch, &call, lrSched);
    const epochStats_t val = evaluationEpochWithMetrics(
        m, CROSS_ENTROPY, valLoader, inferenceWithLoss, REDUCTION_MEAN, EVAL_MICROBATCH);
    trainingRngAdvanceEpoch(rng);
    epochCallback(info, val);
    return !isfinite(info.trainLoss) || !isfinite(val.loss);
}

/* trainingRun over the recipe: AdamW, warm-up x cosine stepped after every update, validation
 * after every epoch and the test set once at the end. KWT_STEPS runs the whole epochs it covers
 * through trainingRun and its remainder as runTailEpoch, so a short run is a prefix of the full
 * one. */
static int runTraining(const kwtModel_t *r, const runConfig_t *cfg, trainingRng_t *rng,
                       rematScheduler_t *remat, size_t steps, size_t datasetBytes) {
    const size_t iters = getTrainSize() / BATCH;
    const size_t warmup = WARMUP_EPOCHS * iters;
    const size_t total = EPOCHS * iters;
    const size_t fullEpochs = steps / iters;
    const size_t tailSteps = steps % iters;

    dataLoader_t *trainLoader = trainLoaderInit();
    dataLoader_t *valLoader = dataLoaderInit(getValSample, getValSize, 1, NULL, NULL,
                                             /*shuffle*/ false, /*dropLast*/ true);
    /* One index per sample: dataset-proportional like the splits themselves, so it is reported
     * apart from the training memory. */
    const size_t loaderIndexBytes = (getTrainSize() + getValSize()) * sizeof(size_t);

    optimizer_t *adamW = createAdamW(&r->model);
    lrScheduler_t lrSched;
    warmupCosineLrInit(&lrSched, adamW, warmup, total);

    ensureDir(cfg->outDir);
    char logPath[600];
    snprintf(logPath, sizeof(logPath), "%s/c.json", cfg->outDir);
    g_log = fopen(logPath, "w");
    if (g_log == NULL) {
        fprintf(stderr, "ERROR: cannot open %s: %s\n", logPath, strerror(errno));
        return 1;
    }
    printf("steps=%zu of %zu warmup=%zu epochs=%zu micro_batch=%zu eval_micro_batch=%d seed=%u "
           "recompute_probs=%d log=%s\n",
           steps, total, warmup, g_runEpochs, cfg->microBatch, EVAL_MICROBATCH, cfg->seed,
           cfg->recomputeProbs ? 1 : 0, logPath);
    fprintf(g_log,
            "{\n"
            "  \"impl\": \"c\",\n"
            "  \"example\": \"kws_kwt\",\n"
            "  \"config\": {\"epochs\": %zu, \"batch\": %d, \"lr\": %.6g, \"seed\": %u, "
            "\"lr_schedule\": \"warmup_cosine\", \"total_steps\": %zu, \"warmup_steps\": %zu, "
            "\"optimizer\": \"adamw\", \"weight_decay\": %.6g, \"adam_beta1\": %.6g, "
            "\"adam_beta2\": %.6g, \"adam_eps\": %.6g, \"label_smoothing\": %.6g, "
            "\"reshuffle\": 1, \"micro_batch\": %zu, \"num_params\": %zu, "
            "\"spec_augment\": %d, \"recompute_probs\": %d, \"remat_storage\": \"heap\", "
            "\"remat_plan\": \"store_all\", \"toolchain\": \"%s\"},\n"
            "  \"epochs\": [\n",
            g_runEpochs, BATCH, (double)BASE_LR, cfg->seed, total, warmup, WEIGHT_DECAY, ADAM_BETA1,
            ADAM_BETA2, ADAM_EPS, (double)LABEL_SMOOTHING, cfg->microBatch, r->numParams,
            g_specAugOn ? 1 : 0, cfg->recomputeProbs ? 1 : 0, __VERSION__);
    fflush(g_log);

    const trainingRunOptions_t options = {.lrScheduler = &lrSched,
                                          .lrStepPerOptimizerStep = true,
                                          .callback = epochCallback,
                                          .stopOnNonFiniteLoss = true,
                                          .microBatchSize = cfg->microBatch,
                                          .evalMicroBatchSize = EVAL_MICROBATCH,
                                          .remat = remat,
                                          .rng = rng};
    struct timespec runT0;
    clock_gettime(CLOCK_MONOTONIC, &runT0);
    g_epochT0 = runT0;
    trainingRunResult_t result = {0};
    if (fullEpochs > 0) {
        result = trainingRun(&r->model, g_loss, trainLoader, valLoader, adamW, fullEpochs,
                             calculateGradsSequential, inferenceWithLoss, &options);
    }
    if (tailSteps > 0 && !result.stoppedOnNonFiniteLoss) {
        result.stoppedOnNonFiniteLoss =
            runTailEpoch(&r->model, trainLoader, valLoader, adamW, &lrSched, fullEpochs, tailSteps,
                         cfg->microBatch, rng, remat);
        result.epochsCompleted = fullEpochs + 1;
    }
    const size_t heapPeak = memProfilePeakBytes();
    /* Created after the training peak is read, so its index array stays out of that peak. */
    dataLoader_t *testLoader = dataLoaderInit(getTestSample, getTestSize, 1, NULL, NULL,
                                              /*shuffle*/ false, /*dropLast*/ true);
    const epochStats_t test = evaluationEpochWithMetrics(
        &r->model, CROSS_ENTROPY, testLoader, inferenceWithLoss, REDUCTION_MEAN, EVAL_MICROBATCH);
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
    /* A diverged run is a recorded result (final.diverged), not a failed program. */
    return 0;
}

int main(void) {
    const runConfig_t cfg = readConfig();
    loadDatasets(cfg.dataDir);
    const size_t datasetBytes = memProfileMark();
    printf("data: train %zu, val %zu, test %zu, [%d, %d], %zu classes\n", getTrainSize(),
           getValSize(), getTestSize(), IN_CHANNELS, FRAMES, g_numClasses);
#ifdef ODT_MEM_PROFILE
    printf("MEMORY after load: live %zu, peak %zu\n", datasetBytes, memProfilePeakBytes());
#endif
    const size_t iters = getTrainSize() / BATCH;
    const size_t total = EPOCHS * iters;
    const size_t steps = cfg.steps > 0 ? cfg.steps : total;
    if (steps > total) {
        fprintf(stderr, "ERROR: KWT_STEPS=%zu: the schedule ends after %zu updates\n", steps,
                total);
        exit(1);
    }
    g_runEpochs = cfg.sameStartDir != NULL ? 1 : (steps + iters - 1) / iters;
    if (cfg.specAugDir != NULL) {
        /* The stream must cover every epoch the run trains; its epoch rows and the ring count as
         * training memory. */
        char path[600];
        snprintf(path, sizeof(path), "%s/masks_seed%u.npy", cfg.specAugDir, cfg.seed);
        specAugOpen(&g_specAug, path, g_runEpochs, getTrainSize());
        specAugRingInit(&g_specAugRing, BATCH, IN_CHANNELS, FRAMES);
        g_specAugOn = true;
        printf("KWT_SPECAUG: %s, %zu of its %zu epochs\n", path, g_runEpochs, g_specAug.epochs);
    }

    layerQuant_t lq;
    layerQuantInitUniform(&lq, quantizationInitFloat());
    trainingRng_t rng;
    trainingRngInit(&rng, cfg.seed);
    const size_t maxRows = cfg.microBatch > EVAL_MICROBATCH ? cfg.microBatch : EVAL_MICROBATCH;
    kwtModel_t r = buildModel(g_numClasses, maxRows, cfg.recomputeProbs, &lq, &rng);
    r.numParams = walkCount(&r.model, countParameter);
    checkModel(&r, g_numClasses);
    printf("parameter tensors: %zu, of them without weight decay: %zu\n",
           walkCount(&r.model, countAllParameterTensors),
           walkCount(&r.model, countNoDecayParameter));

    /* An attention model plans under STORE_ALL only; the training call's own default plan
     * (LIVENESS) would stop at its first call, so every training entry gets this scheduler. */
    /* The scheduler reads only the chunk's shape and dtype; a payload here would be a micro-batch
     * of input (1 MB at m = 64) live through training and counted in the training heap. */
    size_t chunkDims[3] = {cfg.microBatch, IN_CHANNELS, FRAMES};
    size_t chunkOrder[3] = {0, 1, 2};
    shape_t chunkShape = {
        .dimensions = chunkDims, .orderOfDimensions = chunkOrder, .numberOfDimensions = 3};
    quantization_t chunkQ = {.type = FLOAT32};
    const tensor_t chunkLike = {.shape = &chunkShape, .quantization = &chunkQ};
    rematScheduler_t remat;
    rematHeapInit(&remat, &r.model, g_loss, &chunkLike,
                  &(rematPlanSpec_t){.policy = REMAT_PLAN_STORE_ALL});

    const int rc = cfg.sameStartDir != NULL
                       ? runSameStart(&r, &cfg, &rng, &remat)
                       : runTraining(&r, &cfg, &rng, &remat, steps, datasetBytes);
    rematSchedulerDeinit(&remat);
    return rc;
}
