#define SOURCE_FILE "UNIT_TEST_LAYER_SCRATCH_POOL_NORM"

#include <string.h>

#include "AdaptivePool1dApi.h"
#include "Pool1dApi.h"
#include "QuantLayerApi.h"
#include "QuantizationApi.h"
#include "ScratchCase.h"
#include "SoftmaxApi.h"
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
    TEST_ASSERT_TRUE(n.total >= 24);
    assertEveryArmRuns(&n);
}

void testAvgPool1dScratchFunctionsMatchRecordedPeak(void) {
    scCount_t n = runWindowPool(&avgPoolFamily);
    TEST_ASSERT_TRUE(n.total >= 24);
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
    TEST_ASSERT_TRUE(n.total >= 24);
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
    TEST_ASSERT_TRUE(n.total >= 24);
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
    TEST_ASSERT_TRUE(n.total >= 12);
}

/* ---- the BFP anchor: FLOAT32 wires under ARITH_BFP stage at the produced wire's widths ---- */

/* Every wire of f FLOAT32, so the BFP op stages them (and their exponents) at its anchor: the
 * all-BFP arm stages nothing at the anchor and cannot see it. */
static void floatWires(scFixture_t *f) {
    scFloatWire(f, f->in[0], 1u);
    scFloatWire(f, f->out, 0u);
    scFloatWire(f, f->dy, 2u);
    scFloatWire(f, f->dx[0], 0u);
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

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(testMaxPool1dScratchFunctionsMatchRecordedPeak);
    RUN_TEST(testAvgPool1dScratchFunctionsMatchRecordedPeak);
    RUN_TEST(testAdaptiveAvgPool1dScratchFunctionsMatchRecordedPeak);
    RUN_TEST(testSoftmaxScratchFunctionsMatchRecordedPeak);
    RUN_TEST(testQuantizationLayerScratchFunctionsMatchRecordedPeak);
    RUN_TEST(testBfpPoolsAndSoftmaxSizeTheAnchorStageOfFloat32Wires);
    return UNITY_END();
}
