#define SOURCE_FILE "UNIT_TEST_LAYER_SCRATCH_POOL_NORM"

#include <string.h>

#include "AdaptivePool1dApi.h"
#include "BatchNorm1d.h"
#include "BatchNorm1dApi.h"
#include "DeathTest.h"
#include "Dropout.h"
#include "DropoutApi.h"
#include "FlattenApi.h"
#include "GlobalPool2dApi.h"
#include "GroupNorm.h"
#include "GroupNormApi.h"
#include "LastStepApi.h"
#include "LayerNorm.h"
#include "LayerNormApi.h"
#include "LayerQuant.h"
#include "OpTable.h"
#include "Pool1dApi.h"
#include "QuantLayerApi.h"
#include "QuantizationApi.h"
#include "ReluApi.h"
#include "Scratch.h"
#include "ScratchCase.h"
#include "SelectTokenApi.h"
#include "SoftmaxApi.h"
#include "StorageApi.h"
#include "TensorApi.h"
#include "unity.h"

void setUp(void) {}
void tearDown(void) {}

static bool armIs(const scratchCase_t *c, const char *name) {
    return strcmp(c->arm->name, name) == 0;
}

static void assertArmsRun(const scCount_t *n, const char *const *names, size_t count) {
    for (size_t i = 0; i < count; i++) {
        TEST_ASSERT_TRUE_MESSAGE(n->perArm[scArmNamed(names[i]) - SC_ARMS] > 0, names[i]);
    }
}

static void assertEveryArmRuns(const scCount_t *n) {
    for (size_t a = 0; a < SC_ARM_COUNT; a++) {
        TEST_ASSERT_TRUE_MESSAGE(n->perArm[a] > 0, SC_ARMS[a].name);
    }
}

/* The wires of a parameterless unary layer: in, out (from the row's shape function), dy, dx. */
static void unaryWires(const scratchCase_t *c, scFixture_t *f, const size_t *inDims, size_t rank) {
    f->k = 1;
    f->in[0] = scWire(c->arm, inDims, rank, 1u);
    size_t outDims[8];
    size_t outRank = scOutDims(f->layer, f->in[0], outDims);
    f->out = scWire(c->arm, outDims, outRank, 0u);
    f->dy = scWire(c->arm, outDims, outRank, 2u);
    f->dx[0] = scWire(c->arm, inDims, rank, 0u);
    f->dxMode[0] = OP_MODE_WRITE;
    scWatch(f, f->in[0]);
    scWatch(f, f->out);
    scWatch(f, f->dy);
    scWatch(f, f->dx[0]);
}

/* ---- the pools on [B, C, L] ---- */

static bool poolSupports(const scratchCase_t *c) {
    (void)c;
    return true;
}

static void poolLayerQuant(const scratchCase_t *c, scFixture_t *f, layerQuant_t *lq) {
    const arithmetic_t math = {c->arm->arith, HALF_AWAY};
    f->keep[0] = scWireQ(c->arm, 1);
    *lq = (layerQuant_t){
        .forwardMath = math, .propLossMath = math, .outputQ = f->keep[0], .propLossQ = f->keep[0]};
}

/* The BFP mean is an exponent shift: a power-of-two kernel. */
static bool avgPoolSupports(const scratchCase_t *c) {
    return c->arm->arith != ARITH_BFP || c->kernel == 2;
}

static void maxPoolBuild(const scratchCase_t *c, scFixture_t *f) {
    layerQuant_t lq;
    poolLayerQuant(c, f, &lq);
    f->layer = maxPool1dLayerInit(&(maxPool1dInit_t){.kernelSize = c->kernel,
                                                     .inputChannels = c->channelsIn,
                                                     .inputLength = c->length,
                                                     .stride = c->stride},
                                  &lq);
    unaryWires(c, f, (const size_t[]){c->batch, c->channelsIn, c->length}, 3);
}

static void maxPoolRelease(scFixture_t *f) {
    scFreeWires(f);
    freeMaxPool1dLayer(f->layer);
}

static void avgPoolBuild(const scratchCase_t *c, scFixture_t *f) {
    layerQuant_t lq;
    poolLayerQuant(c, f, &lq);
    f->layer =
        avgPool1dLayerInit(&(avgPool1dInit_t){.kernelSize = c->kernel, .stride = c->stride}, &lq);
    unaryWires(c, f, (const size_t[]){c->batch, c->channelsIn, c->length}, 3);
}

static void avgPoolRelease(scFixture_t *f) {
    scFreeWires(f);
    freeAvgPool1dLayer(f->layer);
}

static void adaptivePoolBuild(const scratchCase_t *c, scFixture_t *f) {
    layerQuant_t lq;
    poolLayerQuant(c, f, &lq);
    f->layer =
        adaptiveAvgPool1dLayerInit(&(adaptiveAvgPool1dInit_t){.outputSize = c->outLength}, &lq);
    unaryWires(c, f, (const size_t[]){c->batch, c->channelsIn, c->length}, 3);
}

static void adaptivePoolRelease(scFixture_t *f) {
    scFreeWires(f);
    freeAdaptiveAvgPool1dLayer(f->layer);
}

static const scFamily_t maxPoolFamily = {.name = "MaxPool1d",
                                         .supports = poolSupports,
                                         .build = maxPoolBuild,
                                         .release = maxPoolRelease};
static const scFamily_t avgPoolFamily = {.name = "AvgPool1d",
                                         .supports = avgPoolSupports,
                                         .build = avgPoolBuild,
                                         .release = avgPoolRelease};
static const scFamily_t adaptivePoolFamily = {.name = "AdaptiveAvgPool1d",
                                              .supports = poolSupports,
                                              .build = adaptivePoolBuild,
                                              .release = adaptivePoolRelease};

static const size_t POOL_CHANNELS[] = {1, 3};
static const size_t POOL_LENGTHS[] = {7, 12};
static const size_t BATCHES[] = {1, 3};

static scCount_t runWindowPool(const scFamily_t *fam) {
    scratchAxes_t ax = {
        .batches = BATCHES,
        .nBatches = 2,
        .channelsIns = POOL_CHANNELS,
        .nChannelsIns = 2,
        .lengths = POOL_LENGTHS,
        .nLengths = 2,
        .kernels = (const size_t[]){2, 3},
        .nKernels = 2,
        .strides = (const size_t[]){1, 2},
        .nStrides = 2,
        .trains = SC_BOOLS,
        .nTrains = 2,
    };
    scCount_t n = scratchRunFamily(fam, &ax);
    scratchPrintCount(fam->name, &n);
    return n;
}

void testMaxPool1dScratchFunctionsMatchRecordedPeak(void) {
    scCount_t n = runWindowPool(&maxPoolFamily);
    TEST_ASSERT_TRUE(n.total >= 345);
    assertEveryArmRuns(&n);
}

void testAvgPool1dScratchFunctionsMatchRecordedPeak(void) {
    scCount_t n = runWindowPool(&avgPoolFamily);
    TEST_ASSERT_TRUE(n.total >= 316);
    assertEveryArmRuns(&n);
}

void testAdaptiveAvgPool1dScratchFunctionsMatchRecordedPeak(void) {
    scratchAxes_t ax = {
        .batches = BATCHES,
        .nBatches = 2,
        .channelsIns = POOL_CHANNELS,
        .nChannelsIns = 2,
        .lengths = POOL_LENGTHS,
        .nLengths = 2,
        .outLengths = (const size_t[]){1, 3},
        .nOutLengths = 2,
        .trains = SC_BOOLS,
        .nTrains = 2,
    };
    scCount_t n = scratchRunFamily(&adaptivePoolFamily, &ax);
    scratchPrintCount(adaptivePoolFamily.name, &n);
    TEST_ASSERT_TRUE(n.total >= 172);
    assertEveryArmRuns(&n);
}

/* ---- Softmax: rank 2 [B, L] or rank 4 [B, 2, 1, L]; a row is every dim after axis 0 ---- */

static const char *const SOFTMAX_ARMS[] = {"F32", "SYM32@8g", "FQ-SYM8P", "BFP-m8g16"};

/* The FLOAT32 backward reads FLOAT32 wires only, so fake quant is forward-only; the BFP arm
 * takes a single row. */
static bool softmaxSupports(const scratchCase_t *c) {
    if (armIs(c, "FQ-SYM8P")) {
        return !c->train;
    }
    if (armIs(c, "BFP-m8g16")) {
        return c->batch == 1;
    }
    return true;
}

static void softmaxBuild(const scratchCase_t *c, scFixture_t *f) {
    layerQuant_t lq;
    poolLayerQuant(c, f, &lq);
    f->layer = softmaxLayerInit(&lq);
    if (c->rank == 2) {
        unaryWires(c, f, (const size_t[]){c->batch, c->length}, 2);
    } else {
        unaryWires(c, f, (const size_t[]){c->batch, 2, 1, c->length}, 4);
    }
}

static void softmaxRelease(scFixture_t *f) {
    scFreeWires(f);
    freeSoftmaxLayer(f->layer);
}

static const scFamily_t softmaxFamily = {.name = "Softmax",
                                         .supports = softmaxSupports,
                                         .build = softmaxBuild,
                                         .release = softmaxRelease};

void testSoftmaxScratchFunctionsMatchRecordedPeak(void) {
    const scArm_t *arms[4];
    for (size_t i = 0; i < 4; i++) {
        arms[i] = scArmNamed(SOFTMAX_ARMS[i]);
    }
    scratchAxes_t ax = {
        .arms = arms,
        .nArms = 4,
        .batches = BATCHES,
        .nBatches = 2,
        .ranks = (const size_t[]){2, 4},
        .nRanks = 2,
        .lengths = (const size_t[]){5, 16},
        .nLengths = 2,
        .trains = SC_BOOLS,
        .nTrains = 2,
    };
    scCount_t n = scratchRunFamily(&softmaxFamily, &ax);
    scratchPrintCount(softmaxFamily.name, &n);
    TEST_ASSERT_TRUE(n.total >= 43);
    assertArmsRun(&n, SOFTMAX_ARMS, 4);
}

/* ---- QuantizationLayer [B, L]: slotWire[0] -> slotWire[1] forward, back again backward ---- */

/* A wire of dtype type at the widths the arms use for it. */
static tensor_t *dtypeWire(qtype_t type, const size_t *dims, uint32_t seed) {
    const scArm_t as = {.wire = type};
    return scWire(&as, dims, 2, seed);
}

/* Same-dtype pairs are a config error except the SYM_INT32 requant and the BFP re-block. */
static bool quantSupports(const scratchCase_t *c) {
    return c->slotWire[0] != c->slotWire[1] || c->slotWire[0] == SYM_INT32 || c->slotWire[0] == BFP;
}

static void quantBuild(const scratchCase_t *c, scFixture_t *f) {
    const size_t dims[2] = {c->batch, c->length};
    const scArm_t from = {.wire = c->slotWire[0]};
    const scArm_t to = {.wire = c->slotWire[1]};
    f->keep[0] = scWireQ(&to, 1);
    f->keep[1] = scWireQ(&from, 1);
    f->layer = quantLayerInit(&(layerQuant_t){.outputQ = f->keep[0], .propLossQ = f->keep[1]});
    f->k = 1;
    f->in[0] = dtypeWire(c->slotWire[0], dims, 1u);
    f->out = dtypeWire(c->slotWire[1], dims, 0u);
    f->dy = dtypeWire(c->slotWire[1], dims, 2u);
    f->dx[0] = dtypeWire(c->slotWire[0], dims, 0u);
    f->dxMode[0] = OP_MODE_WRITE;
    scWatch(f, f->in[0]);
    scWatch(f, f->out);
    scWatch(f, f->dy);
    scWatch(f, f->dx[0]);
}

static void quantRelease(scFixture_t *f) {
    scFreeWires(f);
    freeQuantLayer(f->layer);
}

static const scFamily_t quantFamily = {.name = "QuantizationLayer",
                                       .supports = quantSupports,
                                       .build = quantBuild,
                                       .release = quantRelease};

#define QUANT_DTYPES 5u
static const qtype_t QUANT_DTYPE[QUANT_DTYPES] = {FLOAT32, SYM_INT32, SYM, ASYM, BFP};

void testQuantizationLayerScratchFunctionsMatchRecordedPeak(void) {
    qtype_t pairs[QUANT_DTYPES * QUANT_DTYPES][2];
    for (size_t i = 0; i < QUANT_DTYPES; i++) {
        for (size_t j = 0; j < QUANT_DTYPES; j++) {
            pairs[i * QUANT_DTYPES + j][0] = QUANT_DTYPE[i];
            pairs[i * QUANT_DTYPES + j][1] = QUANT_DTYPE[j];
        }
    }
    const scArm_t *arms[1] = {scArmNamed("F32")}; /* the wires carry the dtypes */
    scratchAxes_t ax = {
        .arms = arms,
        .nArms = 1,
        .batches = BATCHES,
        .nBatches = 2,
        .lengths = (const size_t[]){7, 32},
        .nLengths = 2,
        .slotWires = (const qtype_t(*)[2])pairs,
        .nSlotWires = QUANT_DTYPES * QUANT_DTYPES,
        .trains = SC_BOOLS,
        .nTrains = 2,
    };
    scCount_t n = scratchRunFamily(&quantFamily, &ax);
    scratchPrintCount(quantFamily.name, &n);
    TEST_ASSERT_TRUE(n.total >= 158);
}

/* ---- the BFP anchor: FLOAT32 wires under ARITH_BFP stage at the produced wire's widths ---- */

/* Every wire of f FLOAT32, so the BFP op stages them (and their exponents) at its anchor: the
 * all-BFP arm stages nothing at the anchor and cannot see it. */
static void floatWires(scFixture_t *f) {
    scFloatWire(f, f->in[0], 1u);
    scFloatWire(f, f->out, 0u);
    scFloatWire(f, f->dy, 2u);
    if (f->dx[0] != NULL) {
        scFloatWire(f, f->dx[0], 0u);
    }
}

static void maxPoolF32Build(const scratchCase_t *c, scFixture_t *f) {
    maxPoolBuild(c, f);
    floatWires(f);
}

static void avgPoolF32Build(const scratchCase_t *c, scFixture_t *f) {
    avgPoolBuild(c, f);
    floatWires(f);
}

static void adaptivePoolF32Build(const scratchCase_t *c, scFixture_t *f) {
    adaptivePoolBuild(c, f);
    floatWires(f);
}

static void softmaxF32Build(const scratchCase_t *c, scFixture_t *f) {
    softmaxBuild(c, f);
    floatWires(f);
}

static const scFamily_t anchorFamilies[] = {
    {.name = "MaxPool1d+f32",
     .supports = avgPoolSupports,
     .build = maxPoolF32Build,
     .release = maxPoolRelease},
    {.name = "AvgPool1d+f32",
     .supports = avgPoolSupports,
     .build = avgPoolF32Build,
     .release = avgPoolRelease},
    {.name = "AdaptiveAvgPool1d+f32",
     .supports = poolSupports,
     .build = adaptivePoolF32Build,
     .release = adaptivePoolRelease},
    {.name = "Softmax+f32",
     .supports = softmaxSupports,
     .build = softmaxF32Build,
     .release = softmaxRelease},
};

void testBfpPoolsAndSoftmaxSizeTheAnchorStageOfFloat32Wires(void) {
    const scArm_t *arms[1] = {scArmNamed("BFP-m8g16")};
    scratchAxes_t ax = {
        .arms = arms,
        .nArms = 1,
        .batches = (const size_t[]){1},
        .nBatches = 1,
        .channelsIns = (const size_t[]){3},
        .nChannelsIns = 1,
        .lengths = (const size_t[]){12},
        .nLengths = 1,
        .kernels = (const size_t[]){2},
        .nKernels = 1,
        .strides = (const size_t[]){2},
        .nStrides = 1,
        .outLengths = (const size_t[]){3},
        .nOutLengths = 1,
        .ranks = (const size_t[]){2},
        .nRanks = 1,
        .trains = (const bool[]){true},
        .nTrains = 1,
    };
    for (size_t i = 0; i < sizeof anchorFamilies / sizeof anchorFamilies[0]; i++) {
        scCount_t n = scratchRunFamily(&anchorFamilies[i], &ax);
        TEST_ASSERT_EQUAL_size_t_MESSAGE(1, n.total, anchorFamilies[i].name);
    }
}

/* ---- the norms ---- */

static bool trainFlagsSupported(const scratchCase_t *c) {
    return c->train || (!c->frozen && !c->withDx);
}

static void watchParam(scFixture_t *f, parameter_t *p) {
    if (p != NULL) {
        scWatch(f, p->param);
        scWatch(f, p->grad);
    }
}

/* The storage of gamma and beta as the norms take them: FLOAT32 under FLOAT32 math, SYM_INT32
 * 8-bit (GroupNorm caps its SYM operands at 12 bits), BFP m16 per tensor. */
static quantization_t *normParamQ(const scArm_t *arm) {
    switch (arm->arith) {
    case ARITH_FLOAT32:
        return quantizationInitFloat();
    case ARITH_SYM_INT32:
        return quantizationInitSymInt32WithBits(HALF_AWAY, 8);
    default:
        return scBiasQ(arm);
    }
}

static void normLayerQuant(const scArm_t *arm, layerQuant_t *lq) {
    scLayerQuant(arm, lq);
    freeQuantization(lq->weightStorage);
    freeQuantization(lq->biasStorage);
    lq->weightStorage = normParamQ(arm);
    lq->biasStorage = normParamQ(arm);
}

/* The wires of a norm over dims, dx only when asked for. */
static void normWires(const scratchCase_t *c, scFixture_t *f, const size_t *dims) {
    f->k = 1;
    f->in[0] = scWire(c->arm, dims, 3, 1u);
    f->out = scWire(c->arm, dims, 3, 0u);
    f->dy = scWire(c->arm, dims, 3, 2u);
    f->dx[0] = c->withDx ? scWire(c->arm, dims, 3, 0u) : NULL;
    f->dxMode[0] = OP_MODE_WRITE;
    scWatch(f, f->in[0]);
    scWatch(f, f->out);
    scWatch(f, f->dy);
    scWatch(f, f->dx[0]);
}

/* The backward reads SYM_INT32 wires under SYM math and FLOAT32 wires under FLOAT32 math, so the
 * packed arms (SYM8P, ASYM8, FQ-SYM8P) are forward-only; the forward stages them. */
static bool normSupports(const scratchCase_t *c) {
    bool packed = c->arm->wire == SYM || c->arm->wire == ASYM;
    return trainFlagsSupported(c) && !(packed && c->train);
}

/* LayerNorm over C of [B, T, C]. An odd T gives an odd group count G = B * T, where each stats
 * row rounds up on its own. */
static void layerNormBuild(const scratchCase_t *c, scFixture_t *f) {
    layerQuant_t lq;
    normLayerQuant(c->arm, &lq);
    size_t normalized[1] = {c->channelsIn};
    f->layer = layerNormLayerInitOwning(
        &(layerNormInit_t){.normalizedShape = normalized,
                           .numNormDims = 1,
                           .trainable = c->frozen ? TRAINABLE_FALSE : TRAINABLE_TRUE},
        &lq);
    scLayerQuantFree(&lq);
    const layerNormConfig_t *cfg = f->layer->config->layerNorm;
    watchParam(f, cfg->gamma);
    watchParam(f, cfg->beta);
    normWires(c, f, (const size_t[]){c->batch, c->length, c->channelsIn});
}

static void layerNormRelease(scFixture_t *f) {
    scFreeWires(f);
    freeLayerNormLayer(f->layer);
}

static const scFamily_t layerNormFamily = {.name = "LayerNorm",
                                           .supports = normSupports,
                                           .build = layerNormBuild,
                                           .release = layerNormRelease};

void testLayerNormScratchFunctionsMatchRecordedPeak(void) {
    scratchAxes_t ax = {
        .batches = BATCHES,
        .nBatches = 2,
        .lengths = (const size_t[]){5, 8, 32},
        .nLengths = 3,
        .channelsIns = (const size_t[]){4, 8},
        .nChannelsIns = 2,
        .frozens = SC_BOOLS,
        .nFrozens = 2,
        .withDxs = SC_BOOLS,
        .nWithDxs = 2,
        .trains = SC_BOOLS,
        .nTrains = 2,
    };
    scCount_t n = scratchRunFamily(&layerNormFamily, &ax);
    scratchPrintCount(layerNormFamily.name, &n);
    TEST_ASSERT_TRUE(n.total >= 194);
    assertEveryArmRuns(&n);
}

/* GroupNorm over [B, C, L] in c->groups groups. */
static void groupNormBuild(const scratchCase_t *c, scFixture_t *f) {
    layerQuant_t lq;
    normLayerQuant(c->arm, &lq);
    f->layer = groupNormLayerInitOwning(
        &(groupNormInit_t){.numGroups = scGroupsOf(c),
                           .numChannels = c->channelsIn,
                           .trainable = c->frozen ? TRAINABLE_FALSE : TRAINABLE_TRUE},
        &lq);
    scLayerQuantFree(&lq);
    const groupNormConfig_t *cfg = f->layer->config->groupNorm;
    watchParam(f, cfg->gamma);
    watchParam(f, cfg->beta);
    normWires(c, f, (const size_t[]){c->batch, c->channelsIn, c->length});
}

static void groupNormRelease(scFixture_t *f) {
    scFreeWires(f);
    freeGroupNormLayer(f->layer);
}

static const scFamily_t groupNormFamily = {.name = "GroupNorm",
                                           .supports = normSupports,
                                           .build = groupNormBuild,
                                           .release = groupNormRelease};

void testGroupNormScratchFunctionsMatchRecordedPeak(void) {
    scratchAxes_t ax = {
        .batches = BATCHES,
        .nBatches = 2,
        .channelsIns = (const size_t[]){4, 8},
        .nChannelsIns = 2,
        .groups = (const size_t[]){1, 2, SC_DEPTHWISE},
        .nGroups = 3,
        .lengths = (const size_t[]){5, 9},
        .nLengths = 2,
        .frozens = SC_BOOLS,
        .nFrozens = 2,
        .withDxs = SC_BOOLS,
        .nWithDxs = 2,
        .trains = SC_BOOLS,
        .nTrains = 2,
    };
    scCount_t n = scratchRunFamily(&groupNormFamily, &ax);
    scratchPrintCount(groupNormFamily.name, &n);
    TEST_ASSERT_TRUE(n.total >= 388);
    assertEveryArmRuns(&n);
}

/* BatchNorm1d over [B, C, L] in training mode, so the forward updates the running statistics
 * the canary watches. FLOAT32 only. In place: out = x. */
static bool batchNormSupports(const scratchCase_t *c) {
    return trainFlagsSupported(c) && armIs(c, "F32");
}

static void batchNormBuild(const scratchCase_t *c, scFixture_t *f) {
    layerQuant_t lq;
    scLayerQuant(c->arm, &lq);
    f->layer = batchNorm1dLayerInitOwning(
        &(batchNorm1dInit_t){.numChannels = c->channelsIn,
                             .trainable = c->frozen ? TRAINABLE_FALSE : TRAINABLE_TRUE},
        &lq);
    scLayerQuantFree(&lq);
    batchNorm1dConfig_t *cfg = f->layer->config->batchNorm1d;
    cfg->training = true;
    watchParam(f, cfg->gamma);
    watchParam(f, cfg->beta);
    size_t statBytes = c->channelsIn * sizeof(float);
    scWatchState(f, cfg->runningMean->data, statBytes, "the running mean");
    scWatchState(f, cfg->runningVar->data, statBytes, "the running variance");
    scWatchState(f, &cfg->numBatchesTracked, sizeof cfg->numBatchesTracked, "numBatchesTracked");
    const size_t dims[3] = {c->batch, c->channelsIn, c->length};
    normWires(c, f, dims);
    if (c->inPlace) {
        freeTensor(f->out);
        f->out = f->in[0];
        f->nWatch = 0;
        watchParam(f, cfg->gamma);
        watchParam(f, cfg->beta);
        scWatch(f, f->in[0]);
        scWatch(f, f->dy);
        scWatch(f, f->dx[0]);
    }
}

static void batchNormRelease(scFixture_t *f) {
    scFreeWires(f);
    freeBatchNorm1dLayer(f->layer);
}

static const scFamily_t batchNormFamily = {.name = "BatchNorm1d",
                                           .supports = batchNormSupports,
                                           .build = batchNormBuild,
                                           .release = batchNormRelease};

void testBatchNorm1dScratchFunctionsMatchRecordedPeak(void) {
    scratchAxes_t ax = {
        .batches = (const size_t[]){2, 3},
        .nBatches = 2,
        .channelsIns = (const size_t[]){3, 8},
        .nChannelsIns = 2,
        .lengths = (const size_t[]){1, 6},
        .nLengths = 2,
        .frozens = SC_BOOLS,
        .nFrozens = 2,
        .withDxs = SC_BOOLS,
        .nWithDxs = 2,
        .trains = SC_BOOLS,
        .nTrains = 2,
        .inPlaces = SC_BOOLS,
        .nInPlaces = 2,
    };
    scCount_t n = scratchRunFamily(&batchNormFamily, &ax);
    scratchPrintCount(batchNormFamily.name, &n);
    TEST_ASSERT_TRUE(n.total >= 72);
}

static void measureBatchNormBackward(void) {
    const scratchCase_t c = {.arm = scArmNamed("F32"),
                             .batch = 2,
                             .channelsIn = 3,
                             .length = 4,
                             .withDx = true,
                             .train = true};
    scFixture_t f = {0};
    batchNormBuild(&c, &f);
    (void)opBackwardScratchBytesMeasured(f.layer, f.in, f.k, f.dy, f.dx, f.dxMode);
}

/* BatchNorm1d's backward does its data work outside the funnel: measuring it would read placed
 * data, so the measured entry refuses it by name and the scheduler takes the function. */
void testMeasuredSizingRefusesAnUnmeasurableDirection(void) {
    ASSERT_EXITS_WITH_OUTPUT(1, "BatchNorm1d backward: not measurable", measureBatchNormBackward());
}

/* The BFP norms with FLOAT32 wires: every wire stages at propLossQ / outputQ's widths. */
static void layerNormF32Build(const scratchCase_t *c, scFixture_t *f) {
    layerNormBuild(c, f);
    floatWires(f);
}

static void groupNormF32Build(const scratchCase_t *c, scFixture_t *f) {
    groupNormBuild(c, f);
    floatWires(f);
}

void testBfpNormsSizeTheAnchorStageOfFloat32Wires(void) {
    const scFamily_t families[] = {
        {.name = "LayerNorm+f32",
         .supports = normSupports,
         .build = layerNormF32Build,
         .release = layerNormRelease},
        {.name = "GroupNorm+f32",
         .supports = normSupports,
         .build = groupNormF32Build,
         .release = groupNormRelease},
    };
    const scArm_t *arms[1] = {scArmNamed("BFP-m8g16")};
    scratchAxes_t ax = {
        .arms = arms,
        .nArms = 1,
        .batches = (const size_t[]){3},
        .nBatches = 1,
        .channelsIns = (const size_t[]){4},
        .nChannelsIns = 1,
        .groups = (const size_t[]){2},
        .nGroups = 1,
        .lengths = (const size_t[]){8},
        .nLengths = 1,
        .frozens = SC_BOOLS,
        .nFrozens = 2,
        .withDxs = SC_BOOLS,
        .nWithDxs = 2,
        .trains = (const bool[]){true},
        .nTrains = 1,
    };
    for (size_t i = 0; i < 2; i++) {
        scCount_t n = scratchRunFamily(&families[i], &ax);
        TEST_ASSERT_EQUAL_size_t_MESSAGE(4, n.total, families[i].name);
    }
}

/* ---- GlobalAvgPool2d [B, C, H, H]: one AvgPool1d over each flattened plane ---- */

/* The BFP mean is an exponent shift: a power-of-two plane. */
static bool globalPoolSupports(const scratchCase_t *c) {
    return c->arm->arith != ARITH_BFP || c->height == 2;
}

static void globalPoolBuild(const scratchCase_t *c, scFixture_t *f) {
    layerQuant_t lq;
    poolLayerQuant(c, f, &lq);
    f->layer = globalAvgPool2dLayerInit(&lq);
    unaryWires(c, f, (const size_t[]){c->batch, c->channelsIn, c->height, c->height}, 4);
}

static void globalPoolRelease(scFixture_t *f) {
    scFreeWires(f);
    freeGlobalAvgPool2dLayer(f->layer);
}

static const scFamily_t globalPoolFamily = {.name = "GlobalAvgPool2d",
                                            .supports = globalPoolSupports,
                                            .build = globalPoolBuild,
                                            .release = globalPoolRelease};

void testGlobalAvgPool2dScratchFunctionsMatchRecordedPeak(void) {
    scratchAxes_t ax = {
        .batches = BATCHES,
        .nBatches = 2,
        .channelsIns = POOL_CHANNELS,
        .nChannelsIns = 2,
        .heights = (const size_t[]){2, 3},
        .nHeights = 2,
        .trains = SC_BOOLS,
        .nTrains = 2,
    };
    scCount_t n = scratchRunFamily(&globalPoolFamily, &ax);
    scratchPrintCount(globalPoolFamily.name, &n);
    TEST_ASSERT_TRUE(n.total >= 79);
    assertEveryArmRuns(&n);
}

/* In place is the same header (OpTable.h), so a 1x1 plane pooled into its own wire sizes the same
 * before its data is bound, as a scheduler sizes at init, and the run takes exactly that. */
void testGlobalAvgPool2dInPlaceSizesTheSameBeforeItsDataIsBound(void) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    layer_t *layer = globalAvgPool2dLayerInit(&lq);
    tensor_t *t = scTensor((const size_t[]){1, 1, 1, 1}, 4, q, 0u);
    ((float *)t->data)[0] = 3.0f;
    tensor_t *const in[1] = {t};
    tensor_t *const dx[1] = {t};
    const uint8_t dxMode[1] = {OP_MODE_WRITE};

    uint8_t *payload = t->data;
    t->data = NULL;
    size_t forward = opForwardScratchBytes(layer, in, 1u, t);
    size_t backward = opBackwardScratchBytes(layer, in, 1u, t, dx, dxMode);
    TEST_ASSERT_EQUAL_size_t(forward, opForwardScratchBytesMeasured(layer, in, 1u, t));
    TEST_ASSERT_EQUAL_size_t(backward,
                             opBackwardScratchBytesMeasured(layer, in, 1u, t, dx, dxMode));
    t->data = payload;
    TEST_ASSERT_EQUAL_size_t(forward, opForwardScratchBytes(layer, in, 1u, t));
    TEST_ASSERT_EQUAL_size_t(backward, opBackwardScratchBytes(layer, in, 1u, t, dx, dxMode));

    uint8_t *base = reserveMemory(256u);
    odtScratch_t s;
    odtScratchInit(&s, base, 256u);
    const layerExec_t exec = {.key = rngKeyFromSeed(0x5c4a7c4u), .scratch = &s};
    opFunctions[layer->type].forward(layer, in, 1u, t, &exec);
    TEST_ASSERT_EQUAL_size_t(forward, s.peak);
    TEST_ASSERT_EQUAL_FLOAT(3.0f, ((float *)t->data)[0]);
    s.peak = 0;
    opFunctions[layer->type].backward(layer, in, 1u, t, dx, dxMode, &exec);
    TEST_ASSERT_EQUAL_size_t(backward, s.peak);
    TEST_ASSERT_EQUAL_FLOAT(3.0f, ((float *)t->data)[0]);
    odtScratchDeinit(&s);
    freeReservedMemory(base);

    freeTensor(t);
    freeGlobalAvgPool2dLayer(layer);
    freeQuantization(q);
}

/* ---- the layers that take nothing from a region: ReLU, ReLU6, Flatten, Dropout, SelectToken,
 * LastStep ---- */

static const size_t TRANSPARENT_DIMS = 3; /* [B, 4, 6] */

static void transparentWires(const scratchCase_t *c, scFixture_t *f) {
    unaryWires(c, f, (const size_t[]){c->batch, 4, 6}, TRANSPARENT_DIMS);
}

/* Under FLOAT32 math ReLU reads FLOAT32 wires only; SYM math reads the SYM class as codes. */
static bool reluSupports(const scratchCase_t *c) {
    return !armIs(c, "FQ-SYM8P");
}

static void reluBuild(const scratchCase_t *c, scFixture_t *f) {
    layerQuant_t lq;
    poolLayerQuant(c, f, &lq);
    f->layer = reluLayerInit(&lq);
    transparentWires(c, f);
}

static void relu6Build(const scratchCase_t *c, scFixture_t *f) {
    layerQuant_t lq;
    poolLayerQuant(c, f, &lq);
    f->layer = relu6LayerInit(&lq);
    transparentWires(c, f);
}

static void reluRelease(scFixture_t *f) {
    scFreeWires(f);
    freeReluLayer(f->layer);
}

static bool everyArm(const scratchCase_t *c) {
    (void)c;
    return true;
}

static void flattenBuild(const scratchCase_t *c, scFixture_t *f) {
    f->layer = flattenLayerInit();
    transparentWires(c, f);
}

static void flattenRelease(scFixture_t *f) {
    scFreeWires(f);
    freeFlattenLayer(f->layer);
}

/* The wire's dtype picks the arithmetic; a training case masks. */
static void dropoutBuild(const scratchCase_t *c, scFixture_t *f) {
    const size_t dims[3] = {c->batch, 4, 6};
    f->keep[0] = scWireQ(c->arm, 1);
    tensor_t *mask = initTensor(buildOwnedShape(dims, 3), quantizationInitBool(), NULL);
    f->layer = dropoutLayerInit(0.25f, mask, f->keep[0], f->keep[0]);
    f->layer->config->dropout->training = c->train;
    transparentWires(c, f);
}

static void dropoutRelease(scFixture_t *f) {
    scFreeWires(f);
    freeTensor(f->layer->config->dropout->mask);
    freeDropoutLayer(f->layer);
}

/* FLOAT32 wires only; [B, T, D] -> [B, D]. */
static bool selectTokenSupports(const scratchCase_t *c) {
    return armIs(c, "F32");
}

static void selectTokenBuild(const scratchCase_t *c, scFixture_t *f) {
    layerQuant_t lq;
    poolLayerQuant(c, f, &lq);
    f->layer = selectTokenLayerInit(1, &lq);
    transparentWires(c, f);
}

static void selectTokenRelease(scFixture_t *f) {
    scFreeWires(f);
    freeSelectTokenLayer(f->layer);
}

/* [B, C, T] -> [B, C] on every arm. Under BFP-m8g16 group size 16 divides neither the [B, 4]
 * output and dy (4 or 12 elements) nor the [B, 4, 6] input and dx (24 or 72), so scWireQ
 * declares each BFP wire per tensor (one group), as train_c_bfp.c declares its head wires. */
static void lastStepBuild(const scratchCase_t *c, scFixture_t *f) {
    layerQuant_t lq;
    poolLayerQuant(c, f, &lq);
    f->layer = lastStepLayerInit(&lq);
    transparentWires(c, f);
}

static void lastStepRelease(scFixture_t *f) {
    scFreeWires(f);
    freeLastStepLayer(f->layer);
}

static const scFamily_t transparentFamilies[] = {
    {.name = "ReLU", .supports = reluSupports, .build = reluBuild, .release = reluRelease},
    {.name = "ReLU6", .supports = reluSupports, .build = relu6Build, .release = reluRelease},
    {.name = "Flatten", .supports = everyArm, .build = flattenBuild, .release = flattenRelease},
    {.name = "Dropout", .supports = everyArm, .build = dropoutBuild, .release = dropoutRelease},
    {.name = "SelectToken",
     .supports = selectTokenSupports,
     .build = selectTokenBuild,
     .release = selectTokenRelease},
    {.name = "LastStep", .supports = everyArm, .build = lastStepBuild, .release = lastStepRelease},
};

/* Each transparent family's case-count floor. */
static const size_t TRANSPARENT_FLOOR[] = {18, 18, 21, 21, 4, 24};

/* The arm of each transparent family's empty-region case: BFP runs Dropout's float bridge, the
 * BFP code copies and LastStep's re-blocking; SelectToken takes FLOAT32 only. */
static const char *const EMPTY_REGION_ARM[] = {"BFP-m8g16", "BFP-m8g16", "BFP-m8g16",
                                               "BFP-m8g16", "F32",       "BFP-m8g16"};

/* Forward and backward of one training case run on a region with no memory: any take exits. */
static void runOnAnEmptyRegion(const scFamily_t *fam, const scArm_t *arm) {
    scratchCase_t c = {.arm = arm, .batch = 3, .train = true};
    scFixture_t f = {0};
    fam->build(&c, &f);
    odtScratch_t s;
    odtScratchInit(&s, NULL, 0);
    const layerExec_t exec = {.key = rngKeyFromSeed(0x5c4a7c4u), .scratch = &s};
    opFunctions[f.layer->type].forward(f.layer, f.in, f.k, f.out, &exec);
    opFunctions[f.layer->type].backward(f.layer, f.in, f.k, f.dy, f.dx, f.dxMode, &exec);
    fam->release(&f);
    TEST_ASSERT_EQUAL_size_t_MESSAGE(0, s.peak, fam->name);
}

void testTransparentLayersScratchFunctionsMatchRecordedPeak(void) {
    scratchAxes_t ax = {
        .batches = BATCHES,
        .nBatches = 2,
        .trains = SC_BOOLS,
        .nTrains = 2,
    };
    for (size_t i = 0; i < sizeof transparentFamilies / sizeof transparentFamilies[0]; i++) {
        const scFamily_t *fam = &transparentFamilies[i];
        scCount_t n = scratchRunFamily(fam, &ax);
        scratchPrintCount(fam->name, &n);
        TEST_ASSERT_TRUE_MESSAGE(n.total >= TRANSPARENT_FLOOR[i], fam->name);
        runOnAnEmptyRegion(fam, scArmNamed(EMPTY_REGION_ARM[i]));
    }
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(testMaxPool1dScratchFunctionsMatchRecordedPeak);
    RUN_TEST(testAvgPool1dScratchFunctionsMatchRecordedPeak);
    RUN_TEST(testAdaptiveAvgPool1dScratchFunctionsMatchRecordedPeak);
    RUN_TEST(testSoftmaxScratchFunctionsMatchRecordedPeak);
    RUN_TEST(testQuantizationLayerScratchFunctionsMatchRecordedPeak);
    RUN_TEST(testBfpPoolsAndSoftmaxSizeTheAnchorStageOfFloat32Wires);
    RUN_TEST(testLayerNormScratchFunctionsMatchRecordedPeak);
    RUN_TEST(testGroupNormScratchFunctionsMatchRecordedPeak);
    RUN_TEST(testBatchNorm1dScratchFunctionsMatchRecordedPeak);
    RUN_TEST(testMeasuredSizingRefusesAnUnmeasurableDirection);
    RUN_TEST(testBfpNormsSizeTheAnchorStageOfFloat32Wires);
    RUN_TEST(testGlobalAvgPool2dScratchFunctionsMatchRecordedPeak);
    RUN_TEST(testGlobalAvgPool2dInPlaceSizesTheSameBeforeItsDataIsBound);
    RUN_TEST(testTransparentLayersScratchFunctionsMatchRecordedPeak);
    return UNITY_END();
}
