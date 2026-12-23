#define SOURCE_FILE "UNIT_TEST_OP_TABLE"

#include <stddef.h>
#include <stdint.h>

#include "Layer.h"
#include "OpTable.h"
#include "unity.h"

void setUp(void) {}
void tearDown(void) {}

static int g_calls;
static size_t g_rankSeen;
static layer_t *g_layerSeen;

static void spyShape(layer_t *l, shape_t *in, shape_t *out) {
    (void)in;
    g_calls++;
    g_rankSeen = out->numberOfDimensions;
    g_layerSeen = l;
}

/* Patches the live layerFunctions slot so the spy sees what the adapter hands
 * the layer's shape function. */
static void callShapeThroughASpy(layerType_t t, size_t inRank) {
    calcOutputShapeFn_t saved = layerFunctions[t].calcOutputShape;
    layerFunctions[t].calcOutputShape = spyShape;
    layer_t layer = {.type = t};
    size_t inDims[3] = {2, 3, 4}, inOrder[3] = {0, 1, 2}, d[3], o[3];
    shape_t inShape = {
        .numberOfDimensions = inRank, .dimensions = inDims, .orderOfDimensions = inOrder};
    shape_t out = {.numberOfDimensions = 0, .dimensions = d, .orderOfDimensions = o};
    const shape_t *in[1] = {&inShape};
    g_calls = 0;
    opFunctions[t].shape(&layer, in, 1, &out);
    layerFunctions[t].calcOutputShape = saved;
    TEST_ASSERT_EQUAL_INT(1, g_calls);
    TEST_ASSERT_EQUAL_PTR(&layer, g_layerSeen);
}

/* EXEC is a sentinel the adapters only forward; nothing dereferences it. */
static int g_execMarker;
#define EXEC ((const layerExec_t *)&g_execMarker)

static struct {
    int calls;
    layer_t *layer;
    tensor_t *in, *out;
    const layerExec_t *exec;
} g_fwd;

static struct {
    int calls;
    layer_t *layer;
    tensor_t *in, *dy, *dx;
    const layerExec_t *exec;
} g_bwd;

static void resetSpies(void) {
    g_fwd.calls = 0;
    g_fwd.layer = NULL;
    g_fwd.in = g_fwd.out = NULL;
    g_fwd.exec = NULL;
    g_bwd.calls = 0;
    g_bwd.layer = NULL;
    g_bwd.in = g_bwd.dy = g_bwd.dx = NULL;
    g_bwd.exec = NULL;
}

static void spyForward(layer_t *layer, tensor_t *in, tensor_t *out, const layerExec_t *exec) {
    g_fwd.calls++;
    g_fwd.layer = layer;
    g_fwd.in = in;
    g_fwd.out = out;
    g_fwd.exec = exec;
}

static void spyBackward(layer_t *layer, tensor_t *in, tensor_t *dy, tensor_t *dx,
                        const layerExec_t *exec) {
    g_bwd.calls++;
    g_bwd.layer = layer;
    g_bwd.in = in;
    g_bwd.dy = dy;
    g_bwd.dx = dx;
    g_bwd.exec = exec;
}

/* Every layer row but ADD's, so a type appended later is checked too. A row left out of the
 * designated initialiser reads as zeros: arity 0 makes modelRequireValid's wiring arity check
 * reject every wired node of that type, and a NULL slot crashes the driver. accumulatesDx on a
 * unary row would let the deriver ask a layer for an ACC it cannot do. */
void testEveryLayerRowIsAUnaryRowWithAllThreeFunctions(void) {
    for (size_t t = LINEAR; t < LAYER_TYPE_COUNT; t++) {
        if (t == ADD) {
            continue;
        }
        TEST_ASSERT_NOT_NULL(opFunctions[t].forward);
        TEST_ASSERT_NOT_NULL(opFunctions[t].backward);
        TEST_ASSERT_NOT_NULL(opFunctions[t].shape);
        TEST_ASSERT_EQUAL_UINT8(1u, opFunctions[t].arity);
        TEST_ASSERT_FALSE(opFunctions[t].accumulatesDx);
    }
}

/* Tests and tools patch the mutable layerFunctions[]; the const table must reach the patch. */
void testEveryRowDispatchesThroughLayerFunctionsAtCallTime(void) {
    for (size_t t = LINEAR; t < LAYER_TYPE_COUNT; t++) {
        if (t == ADD) {
            continue;
        }
        layerFunctions_t saved = layerFunctions[t];
        layerFunctions[t].forward = spyForward;
        layerFunctions[t].backward = spyBackward;
        layer_t layer = {.type = (layerType_t)t, .config = NULL};
        tensor_t x, y, dy, dx;
        const uint8_t write[1] = {OP_MODE_WRITE};
        resetSpies();
        opFunctions[t].forward(&layer, (tensor_t *const[]){&x}, 1, &y, EXEC);
        opFunctions[t].backward(&layer, (tensor_t *const[]){&x}, 1, &dy, (tensor_t *const[]){&dx},
                                write, EXEC);
        layerFunctions[t] = saved; /* restore before asserting: Unity longjmps on failure */
        TEST_ASSERT_EQUAL_INT(1, g_fwd.calls);
        TEST_ASSERT_EQUAL_PTR(&layer, g_fwd.layer);
        TEST_ASSERT_EQUAL_PTR(&x, g_fwd.in);
        TEST_ASSERT_EQUAL_PTR(&y, g_fwd.out);
        TEST_ASSERT_EQUAL_PTR(EXEC, g_fwd.exec);
        TEST_ASSERT_EQUAL_INT(1, g_bwd.calls);
        TEST_ASSERT_EQUAL_PTR(&x, g_bwd.in);
        TEST_ASSERT_EQUAL_PTR(&dy, g_bwd.dy);
        TEST_ASSERT_EQUAL_PTR(&dx, g_bwd.dx);
        TEST_ASSERT_EQUAL_PTR(EXEC, g_bwd.exec);
    }
}

/* dx[0] == NULL is today's grads-only call (backwardFn_t in Layer.h), passed through as
 * propLoss NULL. */
void testUnaryBackwardHandsANullDxThroughAsAGradsOnlyCall(void) {
    layerFunctions_t saved = layerFunctions[LINEAR];
    layerFunctions[LINEAR].backward = spyBackward;
    layer_t layer = {.type = LINEAR, .config = NULL};
    tensor_t x, dy;
    const uint8_t write[1] = {OP_MODE_WRITE};
    resetSpies();
    g_bwd.dx = (tensor_t *)&x; /* a non-NULL start, so a skipped call cannot pass */
    opFunctions[LINEAR].backward(&layer, (tensor_t *const[]){&x}, 1, &dy, (tensor_t *const[]){NULL},
                                 write, EXEC);
    layerFunctions[LINEAR] = saved;
    TEST_ASSERT_EQUAL_INT(1, g_bwd.calls);
    TEST_ASSERT_NULL(g_bwd.dx);
}

/* The adapter reaches the live layerFunctions slot and presets the rank. */
void testUnaryShapePresetsTheInputRank(void) {
    callShapeThroughASpy(RELU, 3);
    TEST_ASSERT_EQUAL_size_t(3, g_rankSeen);
}

void testUnaryShapePresetsRankTwoForFlatten(void) {
    callShapeThroughASpy(FLATTEN, 3);
    TEST_ASSERT_EQUAL_size_t(2, g_rankSeen);
}

/* [N, T', D] -> [N, D]: SelectToken drops the token axis. */
void testUnaryShapePresetsRankTwoForSelectToken(void) {
    callShapeThroughASpy(SELECT_TOKEN, 3);
    TEST_ASSERT_EQUAL_size_t(2, g_rankSeen);
}

/* [N, C, T] -> [N, C]: LastStep drops the time axis. */
void testUnaryShapePresetsRankTwoForLastStep(void) {
    callShapeThroughASpy(LAST_STEP, 3);
    TEST_ASSERT_EQUAL_size_t(2, g_rankSeen);
}

/* x feeds only Conv2d's weight grad, as for the 1D GEMM family; a wrong NEVER would let the
 * remat plan free an input a trainable Conv2d backward still reads. */
void testOpTableConv2dReadsInputsIfTrainable(void) {
    TEST_ASSERT_EQUAL_UINT8(OP_READS_IF_TRAINABLE, opFunctions[CONV2D].readsInputs);
    TEST_ASSERT_EQUAL_UINT8(1u, opFunctions[CONV2D].arity);
}

/* RELU6 masks dy by x on both edges (0 < x < 6), so its backward always reads x; a wrong NEVER
 * would let the remat plan free it. */
void testOpTableRelu6ReadsInputsAlways(void) {
    TEST_ASSERT_EQUAL_UINT8(OP_READS_ALWAYS, opFunctions[RELU6].readsInputs);
    TEST_ASSERT_EQUAL_UINT8(1u, opFunctions[RELU6].arity);
}

/* The global pool's dx is dy / (H*W) on every pixel, its geometry taken from dx's own shape:
 * the backward never reads x, so the remat plan may free it right after the forward. */
void testOpTableGlobalAvgPool2dReadsInputsNever(void) {
    TEST_ASSERT_EQUAL_UINT8(OP_READS_NEVER, opFunctions[GLOBAL_AVGPOOL2D].readsInputs);
    TEST_ASSERT_EQUAL_UINT8(1u, opFunctions[GLOBAL_AVGPOOL2D].arity);
}

/* GELU's dx = dy (Phi(x) + x phi(x)) is read off x, so its backward always reads the forward
 * input; a wrong NEVER would let the remat plan free it. */
void testOpTableGeluReadsInputsAlways(void) {
    TEST_ASSERT_EQUAL_UINT8(OP_READS_ALWAYS, opFunctions[GELU].readsInputs);
    TEST_ASSERT_EQUAL_UINT8(1u, opFunctions[GELU].arity);
}

/* dx is dy transposed back and the two grads are sums of dy: the forward input is never read,
 * so the remat plan may free it. */
void testOpTableClsPosEmbedReadsInputsNever(void) {
    TEST_ASSERT_EQUAL_UINT8(OP_READS_NEVER, opFunctions[CLS_POS_EMBED].readsInputs);
    TEST_ASSERT_EQUAL_UINT8(1u, opFunctions[CLS_POS_EMBED].arity);
}

/* dx is dy scattered into row tokenIndex of a zeroed buffer, its geometry from dx's own shape:
 * the forward input is never read, so the remat plan may free it. The dx is not a copy of dy
 * (it has T' times the elements), so the row is not dxCopiesDy. */
void testOpTableSelectTokenReadsInputsNever(void) {
    TEST_ASSERT_EQUAL_UINT8(OP_READS_NEVER, opFunctions[SELECT_TOKEN].readsInputs);
    TEST_ASSERT_EQUAL_UINT8(1u, opFunctions[SELECT_TOKEN].arity);
    TEST_ASSERT_FALSE(opFunctions[SELECT_TOKEN].dxCopiesDy);
}

/* dx is dy written into time step T - 1 of a zeroed buffer, its geometry from dx's own shape: the
 * forward input is never read, so the remat plan may free it. dx is not a copy of dy (T times its
 * elements), and the walk runs no funnel op, so neither direction is measurable. */
void testOpTableLastStepReadsInputsNeverAndIsNotMeasurable(void) {
    TEST_ASSERT_EQUAL_UINT8(OP_READS_NEVER, opFunctions[LAST_STEP].readsInputs);
    TEST_ASSERT_EQUAL_UINT8(1u, opFunctions[LAST_STEP].arity);
    TEST_ASSERT_FALSE(opFunctions[LAST_STEP].dxCopiesDy);
    TEST_ASSERT_EQUAL_UINT8(0u, opFunctions[LAST_STEP].measurable);
}

/* The TCN head's shape: 32 channels of 128 steps per sample become 32 features. */
void testOpTableLastStepShapeDropsTheTimeAxis(void) {
    layer_t layer = {.type = LAST_STEP, .config = NULL};
    size_t inDims[3] = {5, 32, 128}, inOrder[3] = {0, 1, 2}, d[3], o[3];
    shape_t inShape = {.numberOfDimensions = 3, .dimensions = inDims, .orderOfDimensions = inOrder};
    shape_t out = {.numberOfDimensions = 0, .dimensions = d, .orderOfDimensions = o};
    const shape_t *in[1] = {&inShape};

    opFunctions[LAST_STEP].shape(&layer, in, 1, &out);

    TEST_ASSERT_EQUAL_size_t(2, out.numberOfDimensions);
    TEST_ASSERT_EQUAL_size_t(5, d[0]);
    TEST_ASSERT_EQUAL_size_t(32, d[1]);
    TEST_ASSERT_EQUAL_size_t(0, o[0]);
    TEST_ASSERT_EQUAL_size_t(1, o[1]);
}

/* dWqkv = x^T dQkv reads the forward input, frozen or not: the remat plan must keep it. */
void testOpTableMhaReadsInputsAlways(void) {
    TEST_ASSERT_EQUAL_UINT8(OP_READS_ALWAYS, opFunctions[MULTI_HEAD_ATTENTION].readsInputs);
    TEST_ASSERT_EQUAL_UINT8(1u, opFunctions[MULTI_HEAD_ATTENTION].arity);
    TEST_ASSERT_FALSE(opFunctions[MULTI_HEAD_ATTENTION].dxCopiesDy);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(testEveryLayerRowIsAUnaryRowWithAllThreeFunctions);
    RUN_TEST(testEveryRowDispatchesThroughLayerFunctionsAtCallTime);
    RUN_TEST(testUnaryBackwardHandsANullDxThroughAsAGradsOnlyCall);
    RUN_TEST(testUnaryShapePresetsTheInputRank);
    RUN_TEST(testUnaryShapePresetsRankTwoForFlatten);
    RUN_TEST(testUnaryShapePresetsRankTwoForSelectToken);
    RUN_TEST(testUnaryShapePresetsRankTwoForLastStep);
    RUN_TEST(testOpTableConv2dReadsInputsIfTrainable);
    RUN_TEST(testOpTableRelu6ReadsInputsAlways);
    RUN_TEST(testOpTableGlobalAvgPool2dReadsInputsNever);
    RUN_TEST(testOpTableGeluReadsInputsAlways);
    RUN_TEST(testOpTableClsPosEmbedReadsInputsNever);
    RUN_TEST(testOpTableSelectTokenReadsInputsNever);
    RUN_TEST(testOpTableLastStepReadsInputsNeverAndIsNotMeasurable);
    RUN_TEST(testOpTableLastStepShapeDropsTheTimeAxis);
    RUN_TEST(testOpTableMhaReadsInputsAlways);
    return UNITY_END();
}
