#define SOURCE_FILE "UNIT_TEST_LAYER_SCRATCH_GEMM"

#include <stdio.h>
#include <string.h>

#include "Conv1d.h"
#include "Conv1dApi.h"
#include "Conv1dTransposed.h"
#include "Conv1dTransposedApi.h"
#include "Conv2d.h"
#include "Conv2dApi.h"
#include "Linear.h"
#include "LinearApi.h"
#include "OpTable.h"
#include "QuantizationApi.h"
#include "ScratchCase.h"
#include "TensorApi.h"
#include "unity.h"

void setUp(void) {}
void tearDown(void) {}

/* ---- shared GEMM-family wiring ---- */

static trainable_t trainableOf(const scratchCase_t *c) {
    return c->frozen ? TRAINABLE_FALSE : TRAINABLE_TRUE;
}

static bias_t biasOf(const scratchCase_t *c) {
    return c->bias ? BIAS_TRUE : BIAS_FALSE;
}

/* Stores the parameters in the arm's dtypes and watches them and their grads. */
static void gemmParams(const scratchCase_t *c, scFixture_t *f, parameter_t *w, parameter_t *b) {
    tensor_t *wt = w->param;
    scRequantize(wt, scWeightQ(c->arm, wt->shape->dimensions[0], calcNumberOfElementsByTensor(wt)));
    scWatch(f, wt);
    scWatch(f, w->grad);
    if (b != NULL) {
        scRequantize(b->param, scBiasQ(c->arm));
        scWatch(f, b->param);
        scWatch(f, b->grad);
    }
}

/* x, the output, dy and (withDx) dx on the arm's wires. */
static void gemmWires(const scratchCase_t *c, scFixture_t *f, const size_t *inDims, size_t rank) {
    f->k = 1;
    f->in[0] = scWire(c->arm, inDims, rank, 1u);
    size_t outDims[4];
    size_t outRank = scOutDims(f->layer, f->in[0], outDims);
    f->out = scWire(c->arm, outDims, outRank, 0u);
    f->dy = scWire(c->arm, outDims, outRank, 2u);
    f->dx[0] = c->withDx ? scWire(c->arm, inDims, rank, 0u) : NULL;
    f->dxMode[0] = OP_MODE_WRITE;
    scWatch(f, f->in[0]);
    scWatch(f, f->out);
    scWatch(f, f->dy);
    scWatch(f, f->dx[0]);
}

/* frozen and withDx only shape a backward. */
static bool trainFlagsSupported(const scratchCase_t *c) {
    return c->train || (!c->frozen && !c->withDx);
}

static bool isArm(const scratchCase_t *c, const char *name) {
    return strcmp(c->arm->name, name) == 0;
}

/* ---- Linear ---- */

static bool linearSupports(const scratchCase_t *c) {
    if (!trainFlagsSupported(c)) {
        return false;
    }
    /* Rank > 2 needs ARITH_FLOAT32 (linearCalcOutputShape). */
    return c->rank == 2 || (c->rank == 3 && isArm(c, "F32"));
}

static void linearBuild(const scratchCase_t *c, scFixture_t *f) {
    layerQuant_t lq;
    scLayerQuant(c->arm, &lq);
    f->layer = linearLayerInitOwning(&(linearInit_t){.inFeatures = c->channelsIn,
                                                     .outFeatures = c->channelsOut,
                                                     .bias = biasOf(c),
                                                     .weightInit.key = scInitKey(),
                                                     .trainable = trainableOf(c)},
                                     &lq);
    scLayerQuantFree(&lq);
    linearConfig_t *cfg = f->layer->config->linear;
    gemmParams(c, f, cfg->weights, cfg->bias);
    size_t x2[2] = {c->batch, c->channelsIn};
    size_t x3[3] = {c->batch, c->length, c->channelsIn};
    gemmWires(c, f, c->rank == 3 ? x3 : x2, c->rank);
}

static void linearRelease(scFixture_t *f) {
    scFreeWires(f);
    freeLinearLayer(f->layer);
}

static const scFamily_t linearFamily = {
    .name = "Linear", .supports = linearSupports, .build = linearBuild, .release = linearRelease};

/* ---- Conv1d ---- */

static bool conv1dSupports(const scratchCase_t *c) {
    size_t g = scGroupsOf(c);
    return trainFlagsSupported(c) && c->channelsIn % g == 0 && c->channelsOut % g == 0 &&
           (c->padding != VALID || c->length >= c->kernel);
}

static void conv1dBuildWith(const scratchCase_t *c, scFixture_t *f, bool weightNorm) {
    layerQuant_t lq;
    scLayerQuant(c->arm, &lq);
    f->layer = conv1dLayerInitOwning(&(conv1dInit_t){.inChannels = c->channelsIn,
                                                     .outChannels = c->channelsOut,
                                                     .kernelSize = c->kernel,
                                                     .stride = c->stride,
                                                     .padding = c->padding,
                                                     .groups = scGroupsOf(c),
                                                     .bias = biasOf(c),
                                                     .weightInit.key = scInitKey(),
                                                     .trainable = trainableOf(c),
                                                     .weightNorm = weightNorm},
                                     &lq);
    scLayerQuantFree(&lq);
    conv1dConfig_t *cfg = f->layer->config->conv1d;
    gemmParams(c, f, cfg->weights, cfg->bias);
    if (weightNorm) {
        scWatch(f, cfg->weightNorm->v->param);
        scWatch(f, cfg->weightNorm->v->grad);
        scWatch(f, cfg->weightNorm->g->param);
        scWatch(f, cfg->weightNorm->g->grad);
    }
    gemmWires(c, f, (size_t[]){c->batch, c->channelsIn, c->length}, 3);
}

static void conv1dBuild(const scratchCase_t *c, scFixture_t *f) {
    conv1dBuildWith(c, f, false);
}

static void conv1dRelease(scFixture_t *f) {
    scFreeWires(f);
    freeConv1dLayer(f->layer);
}

static const scFamily_t conv1dFamily = {
    .name = "Conv1d", .supports = conv1dSupports, .build = conv1dBuild, .release = conv1dRelease};

/* ---- Conv1dTransposed ---- */

static bool convT1dSupports(const scratchCase_t *c) {
    size_t g = scGroupsOf(c);
    return trainFlagsSupported(c) && c->channelsIn % g == 0 && c->channelsOut % g == 0;
}

static void convT1dBuild(const scratchCase_t *c, scFixture_t *f) {
    layerQuant_t lq;
    scLayerQuant(c->arm, &lq);
    f->layer =
        conv1dTransposedLayerInitOwning(&(conv1dTransposedInit_t){.inChannels = c->channelsIn,
                                                                  .outChannels = c->channelsOut,
                                                                  .kernelSize = c->kernel,
                                                                  .stride = c->stride,
                                                                  .groups = scGroupsOf(c),
                                                                  .bias = biasOf(c),
                                                                  .weightInit.key = scInitKey(),
                                                                  .trainable = trainableOf(c)},
                                        &lq);
    scLayerQuantFree(&lq);
    conv1dTransposedConfig_t *cfg = f->layer->config->conv1dTransposed;
    gemmParams(c, f, cfg->weights, cfg->bias);
    gemmWires(c, f, (size_t[]){c->batch, c->channelsIn, c->length}, 3);
}

static void convT1dRelease(scFixture_t *f) {
    scFreeWires(f);
    freeConv1dTransposedLayer(f->layer);
}

static const scFamily_t convT1dFamily = {.name = "Conv1dTransposed",
                                         .supports = convT1dSupports,
                                         .build = convT1dBuild,
                                         .release = convT1dRelease};

/* ---- Conv2d (square input H = W = height, C in = C out) ---- */

static bool conv2dSupports(const scratchCase_t *c) {
    return trainFlagsSupported(c) && c->channelsIn == c->channelsOut &&
           (c->padding != VALID || c->height >= c->kernel);
}

static void conv2dBuild(const scratchCase_t *c, scFixture_t *f) {
    layerQuant_t lq;
    scLayerQuant(c->arm, &lq);
    f->layer = conv2dLayerInitOwning(&(conv2dInit_t){.inChannels = c->channelsIn,
                                                     .outChannels = c->channelsOut,
                                                     .kernelSize = c->kernel,
                                                     .stride = c->stride,
                                                     .padding = c->padding,
                                                     .groups = scGroupsOf(c),
                                                     .bias = biasOf(c),
                                                     .weightInit.key = scInitKey(),
                                                     .trainable = trainableOf(c)},
                                     &lq);
    scLayerQuantFree(&lq);
    conv2dConfig_t *cfg = f->layer->config->conv2d;
    gemmParams(c, f, cfg->weights, cfg->bias);
    gemmWires(c, f, (size_t[]){c->batch, c->channelsIn, c->height, c->height}, 4);
}

static void conv2dRelease(scFixture_t *f) {
    scFreeWires(f);
    freeConv2dLayer(f->layer);
}

static const scFamily_t conv2dFamily = {
    .name = "Conv2d", .supports = conv2dSupports, .build = conv2dBuild, .release = conv2dRelease};

/* ---- the family tests ---- */

static const size_t B[] = {1, 3};

static void assertCaseFloor(const scCount_t *n, size_t floor) {
    char msg[96];
    snprintf(msg, sizeof msg, "%zu cases, floor %zu", n->total, floor);
    TEST_ASSERT_TRUE_MESSAGE(n->total >= floor, msg);
}

static void assertEveryArmRuns(const scCount_t *n, size_t floor) {
    char msg[96];
    assertCaseFloor(n, floor);
    for (size_t a = 0; a < SC_ARM_COUNT; a++) {
        snprintf(msg, sizeof msg, "no case for arm %s", SC_ARMS[a].name);
        TEST_ASSERT_TRUE_MESSAGE(n->perArm[a] > 0, msg);
    }
}

void testLinearScratchFunctionsMatchRecordedPeak(void) {
    scratchAxes_t ax = {
        .batches = B,
        .nBatches = 2,
        .channelsIns = (const size_t[]){5, 16},
        .nChannelsIns = 2,
        .channelsOuts = (const size_t[]){3, 8},
        .nChannelsOuts = 2,
        .ranks = (const size_t[]){2, 3},
        .nRanks = 2,
        .lengths = (const size_t[]){4},
        .nLengths = 1,
        .biases = SC_BOOLS,
        .nBiases = 2,
        .frozens = SC_BOOLS,
        .nFrozens = 2,
        .withDxs = SC_BOOLS,
        .nWithDxs = 2,
        .trains = SC_BOOLS,
        .nTrains = 2,
    };
    scCount_t n = scratchRunFamily(&linearFamily, &ax);
    scratchPrintCount("Linear", &n);
    assertEveryArmRuns(&n, 504);
}

/* Shared by the plain and the weight-normed Conv1d families. */
static const scratchAxes_t CONV1D_AXES = {
    .batches = B,
    .nBatches = 2,
    .channelsIns = (const size_t[]){2, 4},
    .nChannelsIns = 2,
    .channelsOuts = (const size_t[]){4},
    .nChannelsOuts = 1,
    .lengths = (const size_t[]){7, 12},
    .nLengths = 2,
    .kernels = (const size_t[]){1, 3},
    .nKernels = 2,
    .strides = (const size_t[]){1, 2},
    .nStrides = 2,
    .groups = (const size_t[]){1, SC_DEPTHWISE},
    .nGroups = 2,
    .paddings = (const paddingType_t[]){VALID, SAME, CAUSAL},
    .nPaddings = 3,
    .biases = SC_BOOLS,
    .nBiases = 2,
    .frozens = SC_BOOLS,
    .nFrozens = 2,
    .withDxs = SC_BOOLS,
    .nWithDxs = 2,
    .trains = SC_BOOLS,
    .nTrains = 2,
};

void testConv1dScratchFunctionsMatchRecordedPeak(void) {
    scCount_t n = scratchRunFamily(&conv1dFamily, &CONV1D_AXES);
    scratchPrintCount("Conv1d", &n);
    assertEveryArmRuns(&n, 10368);
}

/* ---- Conv1d with weight norm ---- */

/* FLOAT32 math and a trainable layer only (the factory refuses a frozen one). */
static bool conv1dWnSupports(const scratchCase_t *c) {
    return conv1dSupports(c) && isArm(c, "F32") && !c->frozen;
}

static void conv1dWnBuild(const scratchCase_t *c, scFixture_t *f) {
    conv1dBuildWith(c, f, true);
}

/* The w op before the forward, and dW written fresh before the g and v grads accumulate: the
 * v grad's raw is the backward's largest take. */
void testConv1dWeightNormScratchFunctionsMatchRecordedPeak(void) {
    const scFamily_t family = {.name = "Conv1d+wn",
                               .supports = conv1dWnSupports,
                               .build = conv1dWnBuild,
                               .release = conv1dRelease};
    scCount_t n = scratchRunFamily(&family, &CONV1D_AXES);
    scratchPrintCount("Conv1d+wn", &n);
    assertCaseFloor(&n, 1152);
}

void testConv1dTransposedScratchFunctionsMatchRecordedPeak(void) {
    scratchAxes_t ax = {
        .batches = B,
        .nBatches = 2,
        .channelsIns = (const size_t[]){2, 4},
        .nChannelsIns = 2,
        .channelsOuts = (const size_t[]){4},
        .nChannelsOuts = 1,
        .lengths = (const size_t[]){5, 8},
        .nLengths = 2,
        .kernels = (const size_t[]){2, 3},
        .nKernels = 2,
        .strides = (const size_t[]){1, 2},
        .nStrides = 2,
        .groups = (const size_t[]){1, SC_DEPTHWISE},
        .nGroups = 2,
        .biases = SC_BOOLS,
        .nBiases = 2,
        .frozens = SC_BOOLS,
        .nFrozens = 2,
        .withDxs = SC_BOOLS,
        .nWithDxs = 2,
        .trains = SC_BOOLS,
        .nTrains = 2,
    };
    scCount_t n = scratchRunFamily(&convT1dFamily, &ax);
    scratchPrintCount("Conv1dTransposed", &n);
    assertEveryArmRuns(&n, 3456);
}

static const size_t C2[] = {2, 4};

void testConv2dScratchFunctionsMatchRecordedPeak(void) {
    scratchAxes_t ax = {
        .batches = B,
        .nBatches = 2,
        .channelsIns = C2,
        .nChannelsIns = 2,
        .channelsOuts = C2,
        .nChannelsOuts = 2,
        .heights = (const size_t[]){5, 8},
        .nHeights = 2,
        .kernels = (const size_t[]){1, 3},
        .nKernels = 2,
        .strides = (const size_t[]){1, 2},
        .nStrides = 2,
        .groups = (const size_t[]){1, SC_DEPTHWISE},
        .nGroups = 2,
        .paddings = (const paddingType_t[]){VALID, SAME},
        .nPaddings = 2,
        .biases = SC_BOOLS,
        .nBiases = 2,
        .frozens = SC_BOOLS,
        .nFrozens = 2,
        .withDxs = SC_BOOLS,
        .nWithDxs = 2,
        .trains = SC_BOOLS,
        .nTrains = 2,
    };
    scCount_t n = scratchRunFamily(&conv2dFamily, &ax);
    scratchPrintCount("Conv2d", &n);
    assertEveryArmRuns(&n, 6912);
}

/* ---- the bias-grad op as the largest op ---- */

/* In every arm the bias grad shares the weight grad's arithmetic, so it stages a subset of the
 * weight grad's operands into a smaller raw and is never the largest op. Here it runs
 * SYM_INT32 next to a FLOAT32 weight grad that stages nothing: it stages dy, which outweighs the
 * one-column weight's raw. */
static const arithmetic_t SYM_MATH = {ARITH_SYM_INT32, HALF_AWAY};

static void linearSymBiasBuild(const scratchCase_t *c, scFixture_t *f) {
    linearBuild(c, f);
    f->layer->config->linear->biasGradMath = SYM_MATH;
}
static void conv1dSymBiasBuild(const scratchCase_t *c, scFixture_t *f) {
    conv1dBuild(c, f);
    f->layer->config->conv1d->biasGradMath = SYM_MATH;
}
static void convT1dSymBiasBuild(const scratchCase_t *c, scFixture_t *f) {
    convT1dBuild(c, f);
    f->layer->config->conv1dTransposed->biasGradMath = SYM_MATH;
}
static void conv2dSymBiasBuild(const scratchCase_t *c, scFixture_t *f) {
    conv2dBuild(c, f);
    f->layer->config->conv2d->biasGradMath = SYM_MATH;
}

void testGemmBiasGradSizedWhereItIsTheLargestOp(void) {
    const scFamily_t families[] = {
        {"Linear+symBias", linearSupports, linearSymBiasBuild, linearRelease},
        {"Conv1d+symBias", conv1dSupports, conv1dSymBiasBuild, conv1dRelease},
        {"Conv1dTransposed+symBias", convT1dSupports, convT1dSymBiasBuild, convT1dRelease},
        {"Conv2d+symBias", conv2dSupports, conv2dSymBiasBuild, conv2dRelease},
    };
    const scArm_t *const f32[] = {scArmNamed("F32")};
    scratchAxes_t ax = {
        .arms = f32,
        .nArms = 1,
        .batches = (const size_t[]){3},
        .nBatches = 1,
        .channelsIns = (const size_t[]){1},
        .nChannelsIns = 1,
        .channelsOuts = (const size_t[]){1, 4},
        .nChannelsOuts = 2,
        .lengths = (const size_t[]){12},
        .nLengths = 1,
        .heights = (const size_t[]){5},
        .nHeights = 1,
        .kernels = (const size_t[]){1},
        .nKernels = 1,
        .strides = (const size_t[]){1},
        .nStrides = 1,
        .groups = (const size_t[]){1},
        .nGroups = 1,
        .ranks = (const size_t[]){2},
        .nRanks = 1,
        .biases = (const bool[]){true},
        .nBiases = 1,
        .withDxs = SC_BOOLS,
        .nWithDxs = 2,
        .trains = (const bool[]){true},
        .nTrains = 1,
    };
    for (size_t i = 0; i < sizeof families / sizeof families[0]; i++) {
        scCount_t n = scratchRunFamily(&families[i], &ax);
        TEST_ASSERT_TRUE_MESSAGE(n.total > 0, families[i].name);
    }
}

/* ---- FLOAT32 operands under ARITH_BFP ---- */

/* The BFP arm stores every operand BFP, so nothing stages at the weight's widths there. With a
 * FLOAT32 bias (forward, which then needs a FLOAT32 output: a BFP output takes BFP operands only)
 * and a FLOAT32 dy (backward), the ops stage at the anchor and add its exponent bytes. */
static void floatBiasAndDy(scFixture_t *f, parameter_t *bias) {
    if (bias != NULL) {
        quantization_t *q = quantizationInitFloat();
        requantizeTensorInPlace(bias->param, q);
        freeQuantization(q);
    }
    scFloatWire(f, f->out, 0u);
    scFloatWire(f, f->dy, 2u);
}
static void linearFloatOperandsBuild(const scratchCase_t *c, scFixture_t *f) {
    linearBuild(c, f);
    floatBiasAndDy(f, f->layer->config->linear->bias);
}
static void conv1dFloatOperandsBuild(const scratchCase_t *c, scFixture_t *f) {
    conv1dBuild(c, f);
    floatBiasAndDy(f, f->layer->config->conv1d->bias);
}
static void convT1dFloatOperandsBuild(const scratchCase_t *c, scFixture_t *f) {
    convT1dBuild(c, f);
    floatBiasAndDy(f, f->layer->config->conv1dTransposed->bias);
}
static void conv2dFloatOperandsBuild(const scratchCase_t *c, scFixture_t *f) {
    conv2dBuild(c, f);
    floatBiasAndDy(f, f->layer->config->conv2d->bias);
}

void testGemmBfpSizesTheAnchorStageOfFloat32Operands(void) {
    const scFamily_t families[] = {
        {"Linear+f32", linearSupports, linearFloatOperandsBuild, linearRelease},
        {"Conv1d+f32", conv1dSupports, conv1dFloatOperandsBuild, conv1dRelease},
        {"Conv1dTransposed+f32", convT1dSupports, convT1dFloatOperandsBuild, convT1dRelease},
        {"Conv2d+f32", conv2dSupports, conv2dFloatOperandsBuild, conv2dRelease},
    };
    const scArm_t *const bfp[] = {scArmNamed("BFP-m8g16")};
    scratchAxes_t ax = {
        .arms = bfp,
        .nArms = 1,
        .batches = (const size_t[]){1, 3},
        .nBatches = 2,
        .channelsIns = (const size_t[]){4},
        .nChannelsIns = 1,
        .channelsOuts = (const size_t[]){4},
        .nChannelsOuts = 1,
        .lengths = (const size_t[]){8},
        .nLengths = 1,
        .heights = (const size_t[]){5},
        .nHeights = 1,
        .kernels = (const size_t[]){3},
        .nKernels = 1,
        .strides = (const size_t[]){1},
        .nStrides = 1,
        .groups = (const size_t[]){1},
        .nGroups = 1,
        .ranks = (const size_t[]){2},
        .nRanks = 1,
        .biases = SC_BOOLS,
        .nBiases = 2,
        .withDxs = SC_BOOLS,
        .nWithDxs = 2,
        .trains = SC_BOOLS,
        .nTrains = 2,
    };
    for (size_t i = 0; i < sizeof families / sizeof families[0]; i++) {
        scCount_t n = scratchRunFamily(&families[i], &ax);
        TEST_ASSERT_TRUE_MESSAGE(n.total > 0, families[i].name);
    }
}

/* ---- re-sizing and the harness itself ---- */

static size_t linearBackwardBytes(scFixture_t *f) {
    return layerBackwardScratchBytes(f->layer, f->in[0], f->dy, f->dx[0]);
}

/* Sizing reads the config as it is now: a layer frozen after it was built sizes like one built
 * frozen, with no call in between. Grads only (no dx), so freezing drops every op. */
void testScratchFunctionFollowsAFrozenToggle(void) {
    scratchCase_t c = {.arm = scArmNamed("SYM8P"),
                       .batch = 3,
                       .channelsIn = 16,
                       .channelsOut = 8,
                       .rank = 2,
                       .bias = true,
                       .train = true};
    scFixture_t trained = {0};
    linearBuild(&c, &trained);
    size_t whileTrainable = linearBackwardBytes(&trained);
    trained.layer->config->linear->frozen = true;
    size_t afterToggle = linearBackwardBytes(&trained);

    c.frozen = true;
    scFixture_t frozen = {0};
    linearBuild(&c, &frozen);
    size_t builtFrozen = linearBackwardBytes(&frozen);
    linearRelease(&frozen);
    trained.layer->config->linear->frozen = false;
    linearRelease(&trained);

    TEST_ASSERT_EQUAL_size_t(builtFrozen, afterToggle);
    TEST_ASSERT_TRUE(whileTrainable != afterToggle);
}

static size_t underForwardBytes(scFixture_t *f) {
    return opForwardScratchBytes(f->layer, f->in, f->k, f->out) - 8u;
}

static void underBuild(const scratchCase_t *c, scFixture_t *f) {
    conv2dBuild(c, f);
    f->forwardBytes = underForwardBytes;
}

/* A function that plans 8 B short fails the case, and the message names the combination. */
void testScratchHarnessReportsTheCombination(void) {
    const scFamily_t under = {.name = "Conv2dUnder",
                              .supports = conv2dSupports,
                              .build = underBuild,
                              .release = conv2dRelease};
    scratchCase_t c = {.arm = scArmNamed("SYM8P"),
                       .batch = 1,
                       .channelsIn = 4,
                       .channelsOut = 4,
                       .height = 8,
                       .kernel = 3,
                       .stride = 2,
                       .groups = 1,
                       .padding = SAME,
                       .bias = true};
    char msg[512] = {0};
    TEST_ASSERT_FALSE(scratchCheckCase(&under, &c, msg, sizeof msg));
    TEST_ASSERT_NOT_NULL_MESSAGE(strstr(msg, "arm=SYM8P"), msg);
    TEST_ASSERT_NOT_NULL_MESSAGE(strstr(msg, "s=2"), msg);
    TEST_ASSERT_NOT_NULL_MESSAGE(strstr(msg, "planned="), msg);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(testScratchHarnessReportsTheCombination);
    RUN_TEST(testScratchFunctionFollowsAFrozenToggle);
    RUN_TEST(testLinearScratchFunctionsMatchRecordedPeak);
    RUN_TEST(testConv1dScratchFunctionsMatchRecordedPeak);
    RUN_TEST(testConv1dWeightNormScratchFunctionsMatchRecordedPeak);
    RUN_TEST(testConv1dTransposedScratchFunctionsMatchRecordedPeak);
    RUN_TEST(testConv2dScratchFunctionsMatchRecordedPeak);
    RUN_TEST(testGemmBiasGradSizedWhereItIsTheLargestOp);
    RUN_TEST(testGemmBfpSizesTheAnchorStageOfFloat32Operands);
    return UNITY_END();
}
