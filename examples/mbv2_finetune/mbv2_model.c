#define SOURCE_FILE "mbv2_model"

#include <ctype.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "AddApi.h"
#include "Common.h"
#include "Conv2d.h"
#include "Conv2dApi.h"
#include "DropoutApi.h"
#include "FlattenApi.h"
#include "GlobalPool2dApi.h"
#include "Layer.h"
#include "LayerQuant.h"
#include "LinearApi.h"
#include "NPYLoaderApi.h"
#include "ParameterWalk.h"
#include "QuantLayerApi.h"
#include "QuantizationApi.h"
#include "RNG.h"
#include "ReluApi.h"
#include "SoftmaxApi.h"
#include "StateDictApi.h"
#include "StorageApi.h"
#include "TensorApi.h"
#include "mbv2_model.h"

/* ---- arch.txt ---------------------------------------------------------------------------- */

#define ARCH_MAX_LINE 256
#define ARCH_MAX_FIELDS 8
/* Bounds every number in arch.txt far above any real width, so sizes never overflow. */
#define ARCH_MAX_VALUE 100000

static void archFail(const char *path, size_t line, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "ERROR: %s:%zu: ", path, line);
    vfprintf(stderr, fmt, ap);
    fprintf(stderr, "\n");
    va_end(ap);
    exit(1);
}

static size_t splitFields(char *line, char **fields) {
    size_t n = 0;
    for (char *t = strtok(line, " \t\r\n"); t != NULL; t = strtok(NULL, " \t\r\n")) {
        if (n == ARCH_MAX_FIELDS) {
            return n + 1;
        }
        fields[n++] = t;
    }
    return n;
}

/* fields[0..n) as whole numbers in [0, ARCH_MAX_VALUE]; digits only, so "-1" is refused. */
static void parseNumbers(const char *path, size_t line, char **fields, size_t n, size_t *out) {
    for (size_t i = 0; i < n; ++i) {
        const size_t len = strlen(fields[i]);
        bool digits = len > 0 && len <= 6;
        for (size_t c = 0; digits && c < len; ++c) {
            digits = isdigit((unsigned char)fields[i][c]) != 0;
        }
        out[i] = digits ? (size_t)strtoul(fields[i], NULL, 10) : 0;
        if (!digits || out[i] > ARCH_MAX_VALUE) {
            archFail(path, line, "'%s' is not a whole number in [0, %d]", fields[i],
                     ARCH_MAX_VALUE);
        }
    }
}

static void readBlock(const char *path, size_t line, char **fields, size_t n, size_t prevOut,
                      mbv2Block_t *b) {
    if (n != 6) {
        archFail(path, line,
                 "expected 'k stride expand in out residual' (6 numbers), got %zu "
                 "fields",
                 n);
    }
    size_t v[6];
    parseNumbers(path, line, fields, 6, v);
    *b = (mbv2Block_t){.k = v[0],
                       .stride = v[1],
                       .expand = v[2],
                       .inC = v[3],
                       .outC = v[4],
                       .residual = v[5] == 1};
    if (v[0] == 0 || v[1] == 0 || v[2] == 0 || v[3] == 0 || v[4] == 0 || v[0] % 2 == 0) {
        archFail(path, line, "needs positive sizes and an odd kernel");
    }
    if (v[5] > 1) {
        archFail(path, line, "residual must be 0 or 1");
    }
    if (b->inC != prevOut) {
        archFail(path, line, "in channels %zu != previous out channels %zu", b->inC, prevOut);
    }
    if (b->residual && (b->stride != 1 || b->inC != b->outC)) {
        archFail(path, line, "a residual needs stride 1 and in == out");
    }
}

void mbv2ReadArch(const char *path, mbv2Arch_t *out) {
    FILE *f = fopen(path, "r");
    if (f == NULL) {
        fprintf(stderr, "ERROR: cannot open %s\n", path);
        exit(1);
    }
    *out = (mbv2Arch_t){0};
    char buf[ARCH_MAX_LINE];
    char *fields[ARCH_MAX_FIELDS];
    size_t line = 0;
    bool sawLast = false;
    while (fgets(buf, sizeof buf, f) != NULL) {
        ++line;
        if (strchr(buf, '\n') == NULL && !feof(f)) {
            archFail(path, line, "line longer than %d characters", ARCH_MAX_LINE - 2);
        }
        if (sawLast) {
            archFail(path, line, "nothing may follow the 'last' line");
        }
        const size_t n = splitFields(buf, fields);
        size_t v[4];
        if (line == 1) {
            if (n != 5 || strcmp(fields[0], "first") != 0) {
                archFail(path, line, "expected 'first 3 <out> 3 2'");
            }
            parseNumbers(path, line, fields + 1, 4, v);
            if (v[0] != 3 || v[2] != 3 || v[3] != 2 || v[1] == 0) {
                archFail(path, line,
                         "the first conv must be 3 -> out (out > 0), kernel 3, "
                         "stride 2");
            }
            out->firstOut = v[1];
        } else if (n > 0 && strcmp(fields[0], "last") == 0) {
            if (n != 3) {
                archFail(path, line, "expected 'last <in> <out>'");
            }
            parseNumbers(path, line, fields + 1, 2, v);
            if (out->numBlocks == 0) {
                archFail(path, line, "the arch has no blocks");
            }
            if (v[0] != out->blocks[out->numBlocks - 1].outC) {
                archFail(path, line, "last conv in %zu != last block out %zu", v[0],
                         out->blocks[out->numBlocks - 1].outC);
            }
            if (v[1] == 0) {
                archFail(path, line, "last conv out must be > 0");
            }
            out->lastOut = v[1];
            sawLast = true;
        } else {
            if (out->numBlocks == MBV2_MAX_BLOCKS) {
                archFail(path, line, "more than %d blocks", MBV2_MAX_BLOCKS);
            }
            const size_t prevOut =
                out->numBlocks == 0 ? out->firstOut : out->blocks[out->numBlocks - 1].outC;
            readBlock(path, line, fields, n, prevOut, &out->blocks[out->numBlocks]);
            ++out->numBlocks;
        }
    }
    fclose(f);
    if (!sawLast) {
        archFail(path, line + 1, "missing the 'last <in> <out>' line");
    }
}

/* ---- wire templates ---------------------------------------------------------------------- */

#define BFP_GROUP 16

/* The group size to pass a grouped factory: the library spells a single group as per-tensor
 * {1, 0}, so one group (a 16-value wire, a conv with one output channel) passes 0. */
static size_t groupSizeFor(size_t numGroups, size_t groupSize) {
    return numGroups == 1 ? 0 : groupSize;
}

/* One template per (type, elems, rm); elems is 0 for the per-tensor types, rm is HALF_AWAY for
 * FLOAT32. */
static quantization_t *ownedTemplate(mbv2Model_t *mm, qtype_t type, size_t elems,
                                     roundingMode_t rm) {
    for (size_t i = 0; i < mm->numOwnedQ; ++i) {
        if (mm->ownedQ[i]->type == type && mm->ownedQElems[i] == elems &&
            mm->ownedQRounding[i] == rm) {
            return mm->ownedQ[i];
        }
    }
    if (mm->numOwnedQ == MBV2_MAX_OWNED_Q) {
        fprintf(stderr, "ERROR: mbv2Build: more than %d wire templates\n", MBV2_MAX_OWNED_Q);
        exit(1);
    }
    quantization_t *q = NULL;
    switch (type) {
    case FLOAT32:
        q = quantizationInitFloat();
        break;
    case SYM:
        q = quantizationInitSym(8, rm);
        break;
    case ASYM:
        q = quantizationInitAsym(8, rm);
        break;
    case BFP:
        q = quantizationInitBfpGrouped(8, 8, rm, elems / BFP_GROUP,
                                       groupSizeFor(elems / BFP_GROUP, BFP_GROUP));
        break;
    default:
        fprintf(stderr, "ERROR: mbv2Build: no wire template for dtype %d\n", (int)type);
        exit(1);
    }
    mm->ownedQ[mm->numOwnedQ] = q;
    mm->ownedQElems[mm->numOwnedQ] = elems;
    mm->ownedQRounding[mm->numOwnedQ] = rm;
    ++mm->numOwnedQ;
    return q;
}

static quantization_t *floatQ(mbv2Model_t *mm) {
    return ownedTemplate(mm, FLOAT32, 0, HALF_AWAY);
}

/* The library would refuse such a wire too, but only at the first forward and without the
 * node's name. */
static quantization_t *bfpWire(mbv2Model_t *mm, size_t elems, roundingMode_t rm, const char *node) {
    if (elems % BFP_GROUP != 0) {
        fprintf(stderr,
                "ERROR: mbv2Build: the BFP wire of %s holds %zu elements, not a multiple of %d "
                "(change the input size)\n",
                node, elems, BFP_GROUP);
        exit(1);
    }
    return ownedTemplate(mm, BFP, elems, rm);
}

/* Forward wire of a node whose output holds elems values per sample. */
static quantization_t *actWire(mbv2Model_t *mm, size_t elems, const char *node) {
    switch (mm->arm) {
    case MBV2_SYM8:
        return ownedTemplate(mm, SYM, 0, HALF_AWAY);
    case MBV2_SYM8W_ASYM8A:
        return ownedTemplate(mm, ASYM, 0, HALF_AWAY);
    case MBV2_BFP:
        return bfpWire(mm, elems, HALF_AWAY, node);
    default:
        return floatQ(mm);
    }
}

/* dx wire of a node whose input holds elems values per sample. It rounds stochastically, as the
 * rest of a quantized arm's backward pass (the sum at a residual merge excepted); the forward
 * wires round to nearest. */
static quantization_t *dxWire(mbv2Model_t *mm, size_t elems, const char *node) {
    switch (mm->arm) {
    case MBV2_SYM8:
    case MBV2_SYM8W_ASYM8A:
        return ownedTemplate(mm, SYM, 0, SR_HALF_AWAY);
    case MBV2_BFP:
        return bfpWire(mm, elems, SR_HALF_AWAY, node);
    default:
        return floatQ(mm);
    }
}

static arithmetic_t armMath(mbv2Arm_t arm) {
    switch (arm) {
    case MBV2_SYM8:
    case MBV2_SYM8W_ASYM8A:
        return (arithmetic_t){ARITH_SYM_INT32, HALF_AWAY};
    case MBV2_BFP:
        return (arithmetic_t){ARITH_BFP, HALF_AWAY};
    default:
        return (arithmetic_t){ARITH_FLOAT32, HALF_AWAY};
    }
}

/* The quantized arms' backward rounds stochastically, like their dx wires: an op's OUT_WRITE onto a
 * wire rounds by the op's mode, not the wire's. */
static void roundBackwardStochastically(mbv2Arm_t arm, layerQuant_t *lq) {
    if (arm == MBV2_FLOAT32) {
        return;
    }
    lq->weightGradMath.roundingMode = SR_HALF_AWAY;
    lq->biasGradMath.roundingMode = SR_HALF_AWAY;
    lq->propLossMath.roundingMode = SR_HALF_AWAY;
}

/* The arm's profile for one node; parameters and grads are FLOAT32 storage (the quantized arms
 * requantize the parameters after loading). */
static layerQuant_t nodeQuant(mbv2Model_t *mm, const char *node, size_t outElems, size_t inElems) {
    layerQuant_t lq;
    layerQuantInitUniform(&lq, actWire(mm, outElems, node));
    lq.forwardMath = lq.weightGradMath = lq.biasGradMath = lq.propLossMath = armMath(mm->arm);
    roundBackwardStochastically(mm->arm, &lq);
    lq.propLossQ = dxWire(mm, inElems, node);
    lq.weightStorage = lq.biasStorage = floatQ(mm);
    lq.weightGradStorage = lq.biasGradStorage = floatQ(mm);
    return lq;
}

/* ---- graph ------------------------------------------------------------------------------- */

typedef struct builder {
    mbv2Model_t *mm;
    size_t hw;   /* spatial size of the current wire */
    size_t next; /* index of the next node */
} builder_t;

static const char *ownName(const char *fmt, ...) {
    char buf[64];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    char *s = malloc(strlen(buf) + 1);
    if (s == NULL) {
        fprintf(stderr, "ERROR: out of memory\n");
        exit(1);
    }
    strcpy(s, buf);
    return s;
}

static uint16_t addNode(builder_t *b, const char *name, layer_t *layer, uint16_t in) {
    b->mm->nodeNames[b->next++] = name;
    return graphNode(&b->mm->g, layer, in);
}

/* The random draw is a placeholder that mbv2LoadParams overwrites; it only needs a key. */
static rngKey_t placeholderKey(const builder_t *b) {
    return rngFold(rngKeyFromSeed(0u), RNG_TAG_INIT, (uint32_t)b->next);
}

/* PyTorch's padding=k//2 on both axes: SAME would read other pixels at stride 2. */
static uint16_t conv(builder_t *b, const char *name, size_t inC, size_t outC, size_t k,
                     size_t stride, size_t groups, bool frozen, uint16_t in) {
    const size_t hwOut = (b->hw + 2 * (k / 2) - k) / stride + 1;
    layerQuant_t lq = nodeQuant(b->mm, name, outC * hwOut * hwOut, inC * b->hw * b->hw);
    const rngKey_t key = placeholderKey(b);
    layer_t *l =
        conv2dLayerInit(&(conv2dInit_t){.inChannels = inC,
                                        .outChannels = outC,
                                        .kernelSize = k,
                                        .stride = stride,
                                        .padding = EXPLICIT,
                                        .paddingAmount = k / 2,
                                        .groups = groups,
                                        .weightInit.key = &key,
                                        .trainable = frozen ? TRAINABLE_FALSE : TRAINABLE_DEFAULT},
                        &lq);
    b->hw = hwOut;
    return addNode(b, name, l, in);
}

static uint16_t relu6(builder_t *b, const char *name, size_t channels, uint16_t in) {
    const size_t elems = channels * b->hw * b->hw;
    layerQuant_t lq = nodeQuant(b->mm, name, elems, elems);
    return addNode(b, name, relu6LayerInit(&lq), in);
}

static uint16_t block(builder_t *b, size_t i, const mbv2Block_t *blk, bool frozen, uint16_t in) {
    const size_t mid = blk->inC * blk->expand;
    uint16_t h = in;
    if (blk->expand > 1) {
        h = conv(b, ownName("b%02zu_expand", i), blk->inC, mid, 1, 1, 1, frozen, h);
        h = relu6(b, ownName("b%02zu_expand_relu6", i), mid, h);
    }
    h = conv(b, ownName("b%02zu_dw", i), mid, mid, blk->k, blk->stride, mid, frozen, h);
    h = relu6(b, ownName("b%02zu_dw_relu6", i), mid, h);
    h = conv(b, ownName("b%02zu_project", i), mid, blk->outC, 1, 1, 1, frozen, h);
    if (!blk->residual) {
        return h;
    }
    const char *name = ownName("b%02zu_add", i);
    const size_t elems = blk->outC * b->hw * b->hw;
    layerQuant_t lq = nodeQuant(b->mm, name, elems, elems);
    b->mm->nodeNames[b->next++] = name;
    return graphMerge(&b->mm->g, addLayerInit(&lq), in, h);
}

static void *allocOrDie(size_t bytes) {
    void *p = calloc(1, bytes);
    if (p == NULL) {
        fprintf(stderr, "ERROR: out of memory\n");
        exit(1);
    }
    return p;
}

void mbv2Build(mbv2Model_t *out, const mbv2Arch_t *a, size_t classes, size_t inputHW, mbv2Arm_t arm,
               mbv2Scheme_t scheme, float dropoutP, size_t microBatch) {
    if (scheme == MBV2_LAST2 && a->numBlocks < 2) {
        fprintf(stderr,
                "ERROR: mbv2Build: scheme last2 needs at least 2 blocks, the arch has "
                "%zu\n",
                a->numBlocks);
        exit(1);
    }
    *out = (mbv2Model_t){.arm = arm};
    /* input quant, first conv + ReLU6, up to 6 nodes per block, last conv + ReLU6, GAP,
     * Flatten, Dropout, head, Softmax */
    const size_t maxNodes = 1 + 2 + 6 * a->numBlocks + 2 + 5;
    const size_t maxEdges = maxNodes + a->numBlocks;
    out->layers = allocOrDie(maxNodes * sizeof(layer_t *));
    out->inputStart = allocOrDie((maxNodes + 1) * sizeof(uint16_t));
    out->inputIds = allocOrDie(maxEdges * sizeof(uint16_t));
    out->nodeNames = allocOrDie(maxNodes * sizeof(char *));
    graphBegin(&out->g, out->layers, out->inputStart, out->inputIds, maxNodes, maxEdges);

    builder_t b = {.mm = out, .hw = inputHW};
    uint16_t h = GRAPH_INPUT;
    if (arm != MBV2_FLOAT32) {
        const char *name = ownName("%s", MBV2_INPUT_QUANT_NAME);
        layerQuant_t lq;
        layerQuantInitUniform(&lq, actWire(out, 3 * inputHW * inputHW, name));
        lq.propLossQ = floatQ(out);
        h = addNode(&b, name, quantLayerInit(&lq), h);
    }
    const bool frozenStem = scheme == MBV2_LAST2;
    h = conv(&b, ownName("first_conv"), 3, a->firstOut, 3, 2, 1, frozenStem, h);
    h = relu6(&b, ownName("first_relu6"), a->firstOut, h);
    for (size_t i = 0; i < a->numBlocks; ++i) {
        const bool frozen = scheme == MBV2_LAST2 && i < a->numBlocks - 2;
        h = block(&b, i, &a->blocks[i], frozen, h);
    }
    const size_t lastIn = a->blocks[a->numBlocks - 1].outC;
    h = conv(&b, ownName("last_conv"), lastIn, a->lastOut, 1, 1, 1, false, h);
    h = relu6(&b, ownName("last_relu6"), a->lastOut, h);

    const char *gap = ownName("gap");
    layerQuant_t poolQ = nodeQuant(out, gap, a->lastOut, a->lastOut * b.hw * b.hw);
    h = addNode(&b, gap, globalAvgPool2dLayerInit(&poolQ), h);
    h = addNode(&b, ownName("flatten"), flattenLayerInit(), h);
    if (dropoutP > 0.0f) {
        const char *name = ownName("dropout");
        out->dropoutMask = initTensor(buildOwnedShape((size_t[]){microBatch, a->lastOut}, 2),
                                      quantizationInitBool(), NULL);
        h = addNode(&b, name,
                    dropoutLayerInit(dropoutP, out->dropoutMask, actWire(out, a->lastOut, name),
                                     dxWire(out, a->lastOut, name)),
                    h);
    }

    /* The head computes and stores FLOAT32 in every arm; only its dx is on the arm's wire. */
    const char *headName = ownName("head");
    layerQuant_t headQ;
    layerQuantInitUniform(&headQ, floatQ(out));
    headQ.propLossQ = dxWire(out, a->lastOut, headName);
    roundBackwardStochastically(arm, &headQ);
    const rngKey_t headKey = placeholderKey(&b);
    h = addNode(&b, headName,
                linearLayerInit(&(linearInit_t){.inFeatures = a->lastOut,
                                                .outFeatures = classes,
                                                .weightInit.key = &headKey},
                                &headQ),
                h);
    layerQuant_t softmaxQ;
    layerQuantInitUniform(&softmaxQ, floatQ(out));
    (void)addNode(&b, ownName("softmax"), softmaxLayerInit(&softmaxQ), h);
    out->m = graphFinish(&out->g);
}

/* ---- parameters -------------------------------------------------------------------------- */

static tensor_t *loadParamFile(const char *dir, size_t index, const char *what,
                               const tensor_t *param) {
    char path[1024];
    snprintf(path, sizeof path, "%s/p%02zu.%s.npy", dir, index, what);
    tensor_t *t = npyLoadFlat(path);
    if (t == NULL) {
        fprintf(stderr, "ERROR: cannot load %s\n", path);
        exit(1);
    }
    const shape_t *want = param->shape;
    const shape_t *got = t->shape;
    bool same =
        t->quantization->type == FLOAT32 && got->numberOfDimensions == want->numberOfDimensions;
    for (size_t d = 0; same && d < want->numberOfDimensions; ++d) {
        same = got->dimensions[d] == want->dimensions[d];
    }
    if (!same) {
        fprintf(stderr, "ERROR: %s is not float32 [", path);
        for (size_t d = 0; d < want->numberOfDimensions; ++d) {
            fprintf(stderr, d > 0 ? ", %zu" : "%zu", want->dimensions[d]);
        }
        fprintf(stderr, "]\n");
        exit(1);
    }
    return t;
}

/* Conv weights one group per output channel (Cin/g * k * k values), biases per tensor: SYM 8 /
 * SYM_INT32 @16 in the SYM arms, BFP m8 / BFP m16 in the BFP arm. */
static void requantizeConv(const layer_t *layer, mbv2Arm_t arm) {
    parameter_t *w = NULL;
    parameter_t *bias = NULL;
    (void)layerParameters(layer, &w, &bias);
    const size_t *dims = w->param->shape->dimensions;
    const size_t groupSize = groupSizeFor(dims[0], dims[1] * dims[2] * dims[3]);
    quantization_t *wq;
    quantization_t *bq;
    if (arm == MBV2_BFP) {
        wq = quantizationInitBfpGrouped(8, 8, HALF_AWAY, dims[0], groupSize);
        bq = quantizationInitBfp(16, 8, HALF_AWAY);
    } else {
        wq = quantizationInitSymGrouped(8, HALF_AWAY, dims[0], groupSize);
        bq = quantizationInitSymInt32WithBits(HALF_AWAY, 16);
    }
    requantizeTensorInPlace(w->param, wq);
    requantizeTensorInPlace(bias->param, bq);
    freeQuantization(wq);
    freeQuantization(bq);
}

void mbv2LoadParams(mbv2Model_t *mm, const char *backboneDir, const char *headDir) {
    const model_t *m = &mm->m;
    size_t numParamLayers = 0;
    for (size_t j = 0; j < m->numLayers; ++j) {
        parameter_t *w;
        parameter_t *bias;
        numParamLayers += layerParameters(m->layers[j], &w, &bias) ? 1 : 0;
    }
    stateDictEntry_t *entries = allocOrDie(numParamLayers * sizeof(stateDictEntry_t));
    tensor_t **files = allocOrDie(2 * numParamLayers * sizeof(tensor_t *));
    size_t p = 0;
    for (size_t j = 0; j < m->numLayers; ++j) {
        parameter_t *w;
        parameter_t *bias;
        if (!layerParameters(m->layers[j], &w, &bias)) {
            continue;
        }
        /* the head is the last parameter layer */
        const char *dir = p == numParamLayers - 1 ? headDir : backboneDir;
        files[2 * p] = loadParamFile(dir, p, "weight", w->param);
        files[2 * p + 1] = loadParamFile(dir, p, "bias", bias->param);
        entries[p] = (stateDictEntry_t){.name = mm->nodeNames[j],
                                        .weightData = (float *)files[2 * p]->data,
                                        .biasData = (float *)files[2 * p + 1]->data};
        ++p;
    }
    modelLoadStateDict(m, entries, numParamLayers);
    for (size_t i = 0; i < 2 * numParamLayers; ++i) {
        freeTensor(files[i]);
    }
    free(files);
    free(entries);

    if (mm->arm == MBV2_FLOAT32) {
        return;
    }
    for (size_t j = 0; j < m->numLayers; ++j) {
        if (m->layers[j]->type == CONV2D) {
            requantizeConv(m->layers[j], mm->arm);
        }
    }
}

/* ---- teardown ---------------------------------------------------------------------------- */

static void freeConv(mbv2Model_t *mm, layer_t *layer) {
    conv2dConfig_t *cfg = layer->config->conv2d;
    if (!mm->trainableParamsFreed || cfg->frozen) {
        freeConv2dLayer(layer);
        return;
    }
    freeReservedMemory(cfg->kernel);
    freeReservedMemory(cfg);
    freeReservedMemory(layer->config);
    freeReservedMemory(layer);
}

static void freeHead(mbv2Model_t *mm, layer_t *layer) {
    if (!mm->trainableParamsFreed) {
        freeLinearLayer(layer);
        return;
    }
    freeReservedMemory(layer->config->linear);
    freeReservedMemory(layer->config);
    freeReservedMemory(layer);
}

static void countElements(const paramRef_t *ref, void *ctx) {
    *(size_t *)ctx += calcNumberOfElementsByParameter(ref->parameter);
}

size_t mbv2CountTrainable(const mbv2Model_t *mm) {
    size_t n = 0;
    forEachTrainableParameter(&mm->m, countElements, &n);
    return n;
}

void mbv2Free(mbv2Model_t *mm) {
    for (size_t j = 0; j < mm->m.numLayers; ++j) {
        layer_t *layer = mm->layers[j];
        switch (layer->type) {
        case QUANTIZATION:
            freeQuantLayer(layer);
            break;
        case CONV2D:
            freeConv(mm, layer);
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
        case DROPOUT:
            freeDropoutLayer(layer);
            break;
        case LINEAR:
            freeHead(mm, layer);
            break;
        case SOFTMAX:
            freeSoftmaxLayer(layer);
            break;
        default:
            fprintf(stderr, "ERROR: mbv2Free: layer type %d is not built by mbv2Build\n",
                    (int)layer->type);
            exit(1);
        }
        free((void *)mm->nodeNames[j]);
    }
    if (mm->dropoutMask != NULL) {
        freeTensor(mm->dropoutMask);
    }
    for (size_t i = 0; i < mm->numOwnedQ; ++i) {
        freeQuantization(mm->ownedQ[i]);
    }
    free(mm->nodeNames);
    free(mm->inputIds);
    free(mm->inputStart);
    free(mm->layers);
    *mm = (mbv2Model_t){0};
}
