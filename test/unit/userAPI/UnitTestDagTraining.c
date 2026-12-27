#define SOURCE_FILE "UNIT_TEST_DAG_TRAINING"

#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "AddApi.h"
#include "BatchNorm1d.h"
#include "BatchNorm1dApi.h"
#include "BatchView.h"
#include "BorrowedLayer.h"
#include "CalculateGradsSequential.h"
#include "Conv1dApi.h"
#include "DagFixtures.h"
#include "DataLoaderApi.h"
#include "DropoutApi.h"
#include "FlattenApi.h"
#include "InferenceApi.h"
#include "Layer.h"
#include "LayerQuant.h"
#include "LayerWeightsApi.h"
#include "LinearApi.h"
#include "LossFunction.h"
#include "Model.h"
#include "ModelGraphApi.h"
#include "OdtAssert.h"
#include "Optimizer.h"
#include "OptimizerApi.h"
#include "Pool1dApi.h"
#include "QuantLayerApi.h"
#include "QuantizationApi.h"
#include "RNG.h"
#include "ReluApi.h"
#include "RematPlan.h"
#include "RematScheduler.h"
#include "SgdApi.h"
#include "SoftmaxApi.h"
#include "StorageApi.h"
#include "Tensor.h"
#include "TensorApi.h"
#include "TensorConversion.h"
#include "TraceApi.h"
#include "TrainingBatchDefault.h"
#include "TrainingLoopApi.h"
#include "expected_dag.h"
#include "unity.h"

void setUp(void) {}
void tearDown(void) {}

/* ---- shared harness ------------------------------------------------------------------------ */

/* Natural-shape FLOAT32 tensor: batchViewOf adds axis 0. */
static tensor_t *buildFloatTensor(const size_t *dims, size_t rank, const float *src) {
    size_t *ownedDims = reserveMemory(rank * sizeof(size_t));
    for (size_t i = 0; i < rank; i++) {
        ownedDims[i] = dims[i];
    }
    size_t *order = reserveMemory(rank * sizeof(size_t));
    setOrderOfDimsForNewTensor(rank, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, ownedDims, rank, order);
    tensor_t *t = initTensor(shape, quantizationInitFloat(), NULL);
    if (src != NULL) {
        tensorFillFromFloatBuffer(t, src, calcNumberOfElementsByTensor(t));
    }
    return t;
}

#define GOLD_MAX_WEIGHTS 64

/* A FLOAT32 Linear holding the gold weights. The init key only has to be valid: the drawn
 * values are overwritten. The local copy keeps the gold arrays const. */
static layer_t *goldLinear(size_t in, size_t out, trainable_t tr, const float *w, const float *b,
                           size_t node) {
    TEST_ASSERT_TRUE(in * out <= GOLD_MAX_WEIGHTS);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, dagFloatQ());
    const rngKey_t key = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, (uint32_t)node);
    layer_t *layer = linearLayerInit(
        &(linearInit_t){
            .inFeatures = in, .outFeatures = out, .trainable = tr, .weightInit.key = &key},
        &lq);
    float wCopy[GOLD_MAX_WEIGHTS];
    float bCopy[GOLD_MAX_WEIGHTS];
    memcpy(wCopy, w, in * out * sizeof(float));
    memcpy(bCopy, b, out * sizeof(float));
    layerLoadWeights(layer, wCopy, bCopy);
    return layer;
}

static layer_t *goldSoftmax(void) {
    layerQuant_t lq;
    layerQuantInitUniform(&lq, dagFloatQ());
    return softmaxLayerInit(&lq);
}

#define MAX_PARAMS 16

static size_t trainableSlots(const model_t *m, parameter_t **slots) {
    size_t n = calcTotalNumberOfStates(m);
    TEST_ASSERT_TRUE_MESSAGE(n <= MAX_PARAMS, "raise MAX_PARAMS");
    collectTrainableParameters(m, slots);
    return n;
}

/* The factories hand out zeroed grads, but every call accumulates: clear before each one. */
static void zeroGrads(const model_t *m) {
    parameter_t *slots[MAX_PARAMS];
    size_t n = trainableSlots(m, slots);
    for (size_t p = 0; p < n; p++) {
        memset(slots[p]->grad->data, 0, calcBytesPerTensor(slots[p]->grad));
    }
}

/* Every trainable FLOAT32 grad times scale, in model order; returns the element count, which
 * callers assert after teardown. */
static size_t snapshotGrads(const model_t *m, float scale, float *out, size_t cap) {
    parameter_t *slots[MAX_PARAMS];
    size_t n = trainableSlots(m, slots);
    size_t k = 0;
    for (size_t p = 0; p < n; p++) {
        const float *g = (const float *)slots[p]->grad->data;
        size_t count = calcNumberOfElementsByTensor(slots[p]->grad);
        TEST_ASSERT_TRUE_MESSAGE(k + count <= cap, "raise the grad cap");
        for (size_t i = 0; i < count; i++) {
            out[k++] = g[i] * scale;
        }
    }
    return k;
}

/* allclose: |ref - got| <= atol + rtol * |ref|. Returns the first failing index, or SIZE_MAX. */
static size_t firstMismatch(const float *ref, const float *got, size_t n, float atol, float rtol) {
    for (size_t i = 0; i < n; i++) {
        if (!(fabsf(ref[i] - got[i]) <= atol + rtol * fabsf(ref[i]))) {
            return i;
        }
    }
    return SIZE_MAX;
}

/* Build in place and never copy: the model points into the struct's arrays. */
typedef struct dagGraph {
    layer_t *layers[16];
    uint16_t inputStart[17];
    uint16_t inputIds[20];
    graphBuilder_t g;
    model_t m;
} dagGraph_t;

static void dagGraphBegin(dagGraph_t *f) {
    graphBegin(&f->g, f->layers, f->inputStart, f->inputIds, 16, 20);
}

static void dagGraphFree(dagGraph_t *f) {
    for (size_t j = 0; j < f->m.numLayers; j++) {
        layer_t *layer = f->layers[j];
        switch (layer->type) {
        case LINEAR:
            freeLinearLayer(layer);
            break;
        case RELU:
            freeReluLayer(layer);
            break;
        case SOFTMAX:
            freeSoftmaxLayer(layer);
            break;
        case ADD:
            freeAddLayer(layer);
            break;
        case CONV1D:
            freeConv1dLayer(layer);
            break;
        case BATCHNORM1D:
            freeBatchNorm1dLayer(layer);
            break;
        case FLATTEN:
            freeFlattenLayer(layer);
            break;
        case QUANTIZATION:
            freeQuantLayer(layer);
            break;
        case MAXPOOL1D:
            freeMaxPool1dLayer(layer);
            break;
        case AVGPOOL1D:
            freeAvgPool1dLayer(layer);
            break;
        case DROPOUT:
            freeDropoutLayer(layer);
            break;
        default:
            TEST_FAIL_MESSAGE("dagGraphFree: a layer type the harness does not build");
        }
    }
}

/* The remat plans a DAG admits. A RETAIN_LIST cell runs chainSetOnlyMask of its model. */
typedef struct dagCell {
    bool arena;
    rematPlanPolicy_t policy;
    const char *name;
} dagCell_t;

#define DAG_CELLS 6

static const dagCell_t kCells[DAG_CELLS] = {
    {false, REMAT_PLAN_STORE_ALL, "HEAP/STORE_ALL"},
    {false, REMAT_PLAN_LIVENESS, "HEAP/LIVENESS"},
    {true, REMAT_PLAN_STORE_ALL, "ARENA/STORE_ALL"},
    {true, REMAT_PLAN_LIVENESS, "ARENA/LIVENESS"},
    {false, REMAT_PLAN_RETAIN_LIST, "HEAP/RETAIN_LIST"},
    {true, REMAT_PLAN_RETAIN_LIST, "ARENA/RETAIN_LIST"},
};

/* ACT 0..16 of a dagGraph_t's 16 nodes. */
#define DAG_MAX_ACTS 17

/* Is ACT j (1 <= j < n) in the chain set F: read by a node other than node j, or by no node? */
static bool inChainSet(const model_t *m, size_t j) {
    bool readByNodeJ = false;
    bool readByAnother = false;
    for (size_t i = 0; i < m->numLayers; i++) {
        uint16_t ids[MODEL_MAX_ARITY];
        uint8_t k = modelNodeInputs(m, i, ids);
        for (uint8_t a = 0; a < k; a++) {
            if (ids[a] == j) {
                readByNodeJ = readByNodeJ || i == j;
                readByAnother = readByAnother || i != j;
            }
        }
    }
    return readByAnother || !readByNodeJ;
}

/* Keeps F and ACT n and drops every other ACT: the fewest ACTs a DAG mask keeps while the loss
 * still reads a stored output. */
static void chainSetOnlyMask(const model_t *m, bool *retain) {
    size_t n = m->numLayers;
    TEST_ASSERT_TRUE_MESSAGE(n < DAG_MAX_ACTS, "raise DAG_MAX_ACTS");
    retain[0] = false;
    for (size_t j = 1; j < n; j++) {
        retain[j] = inChainSet(m, j);
    }
    retain[n] = true;
}

static void cellInit(rematScheduler_t *s, const dagCell_t *cell, const model_t *m,
                     lossConfig_t loss, const tensor_t *x) {
    bool retain[DAG_MAX_ACTS];
    chainSetOnlyMask(m, retain);
    const rematPlanSpec_t spec = {
        .policy = cell->policy, .retain = (cell->policy == REMAT_PLAN_RETAIN_LIST) ? retain : NULL};
    if (cell->arena) {
        rematArenaInit(s, m, loss, x, &spec);
    } else {
        rematHeapInit(s, m, loss, x, &spec);
    }
}

#define DAG_MAX_GRADS 128
#define DAG_MAX_OUT 8

/* The first numOut output values as floats. A quantized head (the BFP residual's packed
 * mantissas) is dequantized, so the copy reads only its own bytes and also carries its scale or
 * exponents into the plan compare. */
static void copyOutputAsFloat(tensor_t *out, size_t numOut, float *dst) {
    TEST_ASSERT_TRUE_MESSAGE(numOut <= calcNumberOfElementsByTensor(out), "numOut > output");
    tensor_t *f = initTensor(getShapeLike(out->shape), quantizationInitFloat(), NULL);
    convertTensor(out, f, NULL);
    memcpy(dst, f->data, numOut * sizeof(float));
    freeTensor(f);
}

/* One parity run: the NULL-call reference (loss, output, grads), then the same call on each
 * caller-owned cell scheduler, compared byte for byte against the reference (loss and output
 * asserted here, grads left in cellDiff), then loss-free inference. Everything it builds is freed
 * before it returns. */
typedef struct parityRun {
    size_t count;
    float loss;
    float ref[DAG_MAX_GRADS];
    float out[DAG_MAX_OUT];
    float outInf[DAG_MAX_OUT];
    int cellDiff[DAG_CELLS];
} parityRun_t;

static void runParity(const model_t *m, lossConfig_t loss, tensor_t *x, tensor_t *y, size_t numOut,
                      parityRun_t *r) {
    TEST_ASSERT_TRUE_MESSAGE(numOut <= DAG_MAX_OUT, "raise DAG_MAX_OUT");
    zeroGrads(m);
    trainingStats_t *st = calculateGradsSequential(m, loss, REDUCTION_MEAN, x, y, NULL);
    r->loss = st->loss;
    copyOutputAsFloat(st->output, numOut, r->out);
    freeTrainingStats(st);
    r->count = snapshotGrads(m, 1.0f, r->ref, DAG_MAX_GRADS);

    for (size_t c = 0; c < DAG_CELLS; c++) {
        float got[DAG_MAX_GRADS];
        zeroGrads(m);
        rematScheduler_t s;
        cellInit(&s, &kCells[c], m, loss, x);
        trainingStats_t *cellSt =
            calculateGradsSequential(m, loss, REDUCTION_MEAN, x, y, &(trainingCall_t){.remat = &s});
        float cellLoss = cellSt->loss;
        float cellOut[DAG_MAX_OUT];
        copyOutputAsFloat(cellSt->output, numOut, cellOut);
        freeTrainingStats(cellSt);
        rematSchedulerDeinit(&s);
        TEST_ASSERT_EQUAL_MEMORY_MESSAGE(&r->loss, &cellLoss, sizeof(float), kCells[c].name);
        TEST_ASSERT_EQUAL_MEMORY_MESSAGE(r->out, cellOut, numOut * sizeof(float), kCells[c].name);
        snapshotGrads(m, 1.0f, got, DAG_MAX_GRADS);
        r->cellDiff[c] = memcmp(r->ref, got, r->count * sizeof(float));
    }

    tensor_t *inf = inference(m, x);
    copyOutputAsFloat(inf, numOut, r->outInf);
    freeTensor(inf);
}

/* ---- the residual block -------------------------------------------------------------------- */

/* n0 = Linear 4->4 (b0); n1 = ReLU (b1); n2 = Linear 4->4 (b2); n3 = ADD (b1, b3). b1 fans out
 * to the ReLU and the ADD, so its gradient is the SUM of two contributions. */
static uint16_t buildResidualTrunk(dagGraph_t *f, const float *w0, const float *b0, const float *w2,
                                   const float *b2) {
    dagGraphBegin(f);
    uint16_t h1 = graphNode(&f->g, goldLinear(4, 4, TRAINABLE_DEFAULT, w0, b0, 0), GRAPH_INPUT);
    uint16_t h2 = graphNode(&f->g, dagRelu(), h1);
    uint16_t h3 = graphNode(&f->g, goldLinear(4, 4, TRAINABLE_DEFAULT, w2, b2, 2), h2);
    return graphMerge(&f->g, addLayerInit(NULL), h1, h3);
}

#define RES_GRADS 50 /* (16 + 4) + (16 + 4) + (8 + 2) */
#define RES_CE_GRADS 40

void testResidualBlockMatchesPyTorchOnEveryAdmittedPlan(void) {
    dagGraph_t f;
    uint16_t h4 = buildResidualTrunk(&f, dagResW0, dagResB0, dagResW2, dagResB2);
    (void)graphNode(&f.g, goldLinear(4, 2, TRAINABLE_DEFAULT, dagResW4, dagResB4, 4), h4);
    f.m = graphFinish(&f.g);
    tensor_t *x = buildFloatTensor((size_t[]){4}, 1, dagResX);
    tensor_t *y = buildFloatTensor((size_t[]){2}, 1, dagResY);
    batchView_t xv;
    batchView_t yv;

    parityRun_t r;
    runParity(&f.m, defaultLossConfig(MSE), batchViewOf(&xv, x), batchViewOf(&yv, y), 2, &r);

    freeTensor(y);
    freeTensor(x);
    dagGraphFree(&f);

    TEST_ASSERT_EQUAL_size_t(RES_GRADS, r.count);
    TEST_ASSERT_EQUAL_size_t_MESSAGE(SIZE_MAX,
                                     firstMismatch(dagResGrads, r.ref, RES_GRADS, 1e-6f, 1e-4f),
                                     "grads diverge from PyTorch");
    TEST_ASSERT_FLOAT_WITHIN(1e-5f, dagResLoss, r.loss);
    TEST_ASSERT_EQUAL_size_t(SIZE_MAX, firstMismatch(dagResOut, r.out, 2, 1e-6f, 1e-5f));
    TEST_ASSERT_EQUAL_MEMORY(r.out, r.outInf, 2 * sizeof(float));
    for (size_t c = 0; c < DAG_CELLS; c++) {
        TEST_ASSERT_EQUAL_INT_MESSAGE(0, r.cellDiff[c], kCells[c].name);
    }
}

/* A Linear on the wires and math of `wires` with params requantized onto wq / bq and FLOAT32
 * grads: FLOAT32 init plus requantizeTensorInPlace, the documented path to quantized params. */
static layer_t *quantLinear(size_t in, size_t out, const float *w, const float *b, size_t node,
                            const layerQuant_t *wires, quantization_t *wq, quantization_t *bq) {
    TEST_ASSERT_TRUE(in * out <= GOLD_MAX_WEIGHTS);
    layerQuant_t lq = *wires;
    lq.weightStorage = dagFloatQ();
    lq.biasStorage = dagFloatQ();
    lq.weightGradStorage = dagFloatQ();
    lq.biasGradStorage = dagFloatQ();
    const rngKey_t key = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, (uint32_t)node);
    layer_t *layer = linearLayerInit(&(linearInit_t){.inFeatures = in,
                                                     .outFeatures = out,
                                                     .trainable = TRAINABLE_DEFAULT,
                                                     .weightInit.key = &key},
                                     &lq);
    float wCopy[GOLD_MAX_WEIGHTS];
    float bCopy[GOLD_MAX_WEIGHTS];
    memcpy(wCopy, w, in * out * sizeof(float));
    memcpy(bCopy, b, out * sizeof(float));
    layerLoadWeights(layer, wCopy, bCopy);
    requantizeTensorInPlace(layer->config->linear->weights->param, wq);
    requantizeTensorInPlace(layer->config->linear->bias->param, bq);
    return layer;
}

/* Model R with dagRunInit's params on the wires and math of lq, params on wq / bq; the head's
 * output is headQ (MSE reads no packed output). `input`, when set, is the first node and quantizes
 * the model input (the BFP forward reads no FLOAT32 wire). */
static void buildQuantResidual(dagGraph_t *f, layer_t *input, const layerQuant_t *lq,
                               quantization_t *headQ, quantization_t *wq, quantization_t *bq) {
    layerQuant_t wires = *lq;
    layerQuant_t head = *lq;
    head.outputQ = headQ;
    dagGraphBegin(f);
    uint16_t h0 = input != NULL ? graphNode(&f->g, input, GRAPH_INPUT) : GRAPH_INPUT;
    uint16_t h1 =
        graphNode(&f->g, quantLinear(4, 4, dagRunInit, dagRunInit + 16, 0, &wires, wq, bq), h0);
    uint16_t h2 = graphNode(&f->g, reluLayerInit(&wires), h1);
    uint16_t h3 = graphNode(
        &f->g, quantLinear(4, 4, dagRunInit + 20, dagRunInit + 36, 2, &wires, wq, bq), h2);
    uint16_t h4 = graphMerge(&f->g, addLayerInit(&wires), h1, h3);
    (void)graphNode(&f->g, quantLinear(4, 2, dagRunInit + 40, dagRunInit + 48, 4, &head, wq, bq),
                    h4);
    f->m = graphFinish(&f->g);
}

/* Model R's FLOAT32 grads on (x, y), the reference a quantized twin must stay near; the same
 * FLOAT32 R is pinned to PyTorch by testTrainingRunOnResidualModelMatchesPyTorch. */
static void floatResidualGrads(tensor_t *x, tensor_t *y, float *out) {
    dagGraph_t f;
    uint16_t h4 =
        buildResidualTrunk(&f, dagRunInit, dagRunInit + 16, dagRunInit + 20, dagRunInit + 36);
    (void)graphNode(&f.g, goldLinear(4, 2, TRAINABLE_DEFAULT, dagRunInit + 40, dagRunInit + 48, 4),
                    h4);
    f.m = graphFinish(&f.g);
    zeroGrads(&f.m);
    trainingStats_t *st =
        calculateGradsSequential(&f.m, defaultLossConfig(MSE), REDUCTION_MEAN, x, y, NULL);
    freeTrainingStats(st);
    TEST_ASSERT_EQUAL_size_t(RES_GRADS, snapshotGrads(&f.m, 1.0f, out, RES_GRADS));
    dagGraphFree(&f);
}

/* Per parameter tensor of R (w0, b0, w2, b2, w4, b4), every quantized grad within tol times the
 * tensor's FLOAT32 absmax. */
static void assertNearFloatGrads(const float *ref, const float *got, float tol) {
    static const size_t sizes[6] = {16, 4, 16, 4, 8, 2};
    size_t k = 0;
    for (size_t p = 0; p < 6; p++) {
        float amax = 0.0f;
        for (size_t i = 0; i < sizes[p]; i++) {
            amax = fmaxf(amax, fabsf(ref[k + i]));
        }
        TEST_ASSERT_TRUE_MESSAGE(amax > 0.0f, "a FLOAT32 reference grad tensor is all zero");
        for (size_t i = 0; i < sizes[p]; i++) {
            float ratio = fabsf(got[k + i] - ref[k + i]) / amax;
            char msg[64];
            snprintf(msg, sizeof(msg), "param tensor %zu, element %zu", p, i);
            TEST_ASSERT_TRUE_MESSAGE(ratio <= tol, msg);
        }
        k += sizes[p];
    }
}

/* Model R on quantized wires (q, params wq / bq), first training sample: every admitted remat
 * plan must give the reference grads bit for bit, and those must stay within tol of the
 * FLOAT32 R. */
static void runQuantResidualParity(layer_t *input, const layerQuant_t *lq, quantization_t *headQ,
                                   quantization_t *wq, quantization_t *bq, float tol) {
    tensor_t *x = buildFloatTensor((size_t[]){4}, 1, dagRunX);
    tensor_t *y = buildFloatTensor((size_t[]){2}, 1, dagRunY);
    batchView_t xv;
    batchView_t yv;
    tensor_t *xb = batchViewOf(&xv, x);
    tensor_t *yb = batchViewOf(&yv, y);
    float floatRef[RES_GRADS];
    floatResidualGrads(xb, yb, floatRef);

    dagGraph_t f;
    buildQuantResidual(&f, input, lq, headQ, wq, bq);
    parityRun_t r;
    runParity(&f.m, defaultLossConfig(MSE), xb, yb, 2, &r);
    freeTensor(y);
    freeTensor(x);
    dagGraphFree(&f);

    TEST_ASSERT_EQUAL_size_t(RES_GRADS, r.count);
    for (size_t c = 0; c < DAG_CELLS; c++) {
        TEST_ASSERT_EQUAL_INT_MESSAGE(0, r.cellDiff[c], kCells[c].name);
    }
    assertNearFloatGrads(floatRef, r.ref, tol);
}

/* The grads pass about a dozen 8-bit roundings between the input and a parameter grad (input,
 * three weights, h1..h4 and the output forward; dy, the ADD's dx and its accumulate, and two
 * Linear dx backward), each off by at most half a step, 2^-8 of its tensor's absmax, so 12 * 2^-8
 * ~ 5 % of a tensor's largest grad bounds the drift to first order; 0.08 leaves room for the
 * products of two rounded factors (measured: SYM 0.8 %, BFP 3.4 %). */
#define QUANT_R_GRAD_TOL 0.08f

/* Model R on SYM_INT32 8-bit wires, weights 8 bit, bias 16 bit: the fan-out of b1 is a SYM_INT32
 * accumulate, which no plan may round differently. */
void testSymResidualIsBitIdenticalOnEveryAdmittedPlan(void) {
    quantization_t *q = quantizationInitSymInt32WithBits(HALF_AWAY, 8);
    quantization_t *wq = quantizationInitSymInt32WithBits(HALF_AWAY, 8);
    quantization_t *bq = quantizationInitSymInt32WithBits(HALF_AWAY, 16);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    runQuantResidualParity(NULL, &lq, q, wq, bq, QUANT_R_GRAD_TOL);
    freeQuantization(q);
    freeQuantization(wq);
    freeQuantization(bq);
}

/* The BFP twin, 8-bit mantissas per tensor (bias 16): a Quantization node puts the input on the
 * BFP grid, the ADD's dx WRITE, its ACC and the SUM over a BFP PART run the integer kernels. */
void testBfpResidualIsBitIdenticalOnEveryAdmittedPlan(void) {
    quantization_t *q = quantizationInitBfp(8, 8, HALF_AWAY);
    quantization_t *wq = quantizationInitBfp(8, 8, HALF_AWAY);
    quantization_t *bq = quantizationInitBfp(16, 8, HALF_AWAY);
    layer_t *input = quantLayerInit(&(layerQuant_t){.outputQ = q, .propLossQ = dagFloatQ()});
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    runQuantResidualParity(input, &lq, q, wq, bq, QUANT_R_GRAD_TOL);
    freeQuantization(q);
    freeQuantization(wq);
    freeQuantization(bq);
}

/* The SYM8w + ASYM8a arm on R: every hidden ACT is ASYM 8 (h1, h2 the Relu's, h3, h4 the ADD's),
 * every gradient wire packed SYM 8, every op on ARITH_SYM_INT32 (the Relu in the code domain),
 * weights SYM_INT32 8, biases 16; the head writes FLOAT32 (MSE reads no packed output). The
 * fan-out of h1 accumulates into a packed SYM GRAD, and its PART is summed in the same kernel.
 * The tolerance is the SYM one: the same dozen 8-bit roundings (an ASYM step is (max - min) / 255,
 * no coarser than a SYM 8 step (2 absmax / 254) for any band containing 0). */
void testAsymResidualIsBitIdenticalOnEveryAdmittedPlan(void) {
    quantization_t *asym8 = quantizationInitAsym(8, HALF_AWAY);
    quantization_t *sym8 = quantizationInitSym(8, HALF_AWAY);
    quantization_t *wq = quantizationInitSymInt32WithBits(HALF_AWAY, 8);
    quantization_t *bq = quantizationInitSymInt32WithBits(HALF_AWAY, 16);
    const arithmetic_t code = {ARITH_SYM_INT32, HALF_AWAY};
    layerQuant_t lq;
    layerQuantInitUniform(&lq, asym8);
    lq.forwardMath = lq.weightGradMath = lq.biasGradMath = lq.propLossMath = code;
    lq.propLossQ = sym8;
    runQuantResidualParity(NULL, &lq, dagFloatQ(), wq, bq, QUANT_R_GRAD_TOL);
    freeQuantization(asym8);
    freeQuantization(sym8);
    freeQuantization(wq);
    freeQuantization(bq);
}

/* The Softmax sink couples with CE: the ADD output's gradient is the seed p - y, and the
 * Softmax itself never runs backward. */
void testResidualIntoSoftmaxMatchesPyTorchUnderCrossEntropy(void) {
    dagGraph_t f;
    uint16_t h4 = buildResidualTrunk(&f, dagResW0, dagResB0, dagResW2, dagResB2);
    (void)graphNode(&f.g, goldSoftmax(), h4);
    f.m = graphFinish(&f.g);
    tensor_t *x = buildFloatTensor((size_t[]){4}, 1, dagResX);
    tensor_t *y = buildFloatTensor((size_t[]){4}, 1, dagResCeY);
    batchView_t xv;
    batchView_t yv;

    parityRun_t r;
    runParity(&f.m, defaultLossConfig(CROSS_ENTROPY), batchViewOf(&xv, x), batchViewOf(&yv, y), 4,
              &r);

    freeTensor(y);
    freeTensor(x);
    dagGraphFree(&f);

    TEST_ASSERT_EQUAL_size_t(RES_CE_GRADS, r.count);
    TEST_ASSERT_EQUAL_size_t_MESSAGE(
        SIZE_MAX, firstMismatch(dagResCeGrads, r.ref, RES_CE_GRADS, 1e-6f, 1e-4f),
        "grads diverge from PyTorch");
    TEST_ASSERT_FLOAT_WITHIN(1e-5f, dagResCeLoss, r.loss);
    TEST_ASSERT_EQUAL_size_t(SIZE_MAX, firstMismatch(dagResCeOut, r.out, 4, 1e-6f, 1e-5f));
    TEST_ASSERT_EQUAL_MEMORY(r.out, r.outInf, 4 * sizeof(float));
    for (size_t c = 0; c < DAG_CELLS; c++) {
        TEST_ASSERT_EQUAL_INT_MESSAGE(0, r.cellDiff[c], kCells[c].name);
    }
}

/* ---- fan-out mechanics: 4 -> 2 MSE fixtures -------------------------------------------------- */

/* Finishes the wiring, runs the parity on x[4] / y[2], copies the caller's input bytes out after
 * the run into xAfter, and frees everything. */
static void runMseParity(dagGraph_t *f, const float *xData, const float *yData, float *xAfter,
                         parityRun_t *r) {
    f->m = graphFinish(&f->g);
    tensor_t *x = buildFloatTensor((size_t[]){4}, 1, xData);
    tensor_t *y = buildFloatTensor((size_t[]){2}, 1, yData);
    batchView_t xv;
    batchView_t yv;
    runParity(&f->m, defaultLossConfig(MSE), batchViewOf(&xv, x), batchViewOf(&yv, y), 2, r);
    memcpy(xAfter, x->data, 4 * sizeof(float));
    freeTensor(y);
    freeTensor(x);
    dagGraphFree(f);
}

static void assertMseParity(const parityRun_t *r, size_t count, const float *grads, float loss,
                            const float *out) {
    TEST_ASSERT_EQUAL_size_t(count, r->count);
    TEST_ASSERT_EQUAL_size_t_MESSAGE(SIZE_MAX, firstMismatch(grads, r->ref, count, 1e-6f, 1e-4f),
                                     "grads diverge from PyTorch");
    TEST_ASSERT_FLOAT_WITHIN(1e-5f, loss, r->loss);
    TEST_ASSERT_EQUAL_size_t(SIZE_MAX, firstMismatch(out, r->out, 2, 1e-6f, 1e-5f));
    TEST_ASSERT_EQUAL_MEMORY(r->out, r->outInf, 2 * sizeof(float));
    for (size_t c = 0; c < DAG_CELLS; c++) {
        TEST_ASSERT_EQUAL_INT_MESSAGE(0, r->cellDiff[c], kCells[c].name);
    }
}

/* Both ADD slots read b1: the first writes g(b1), the second accumulates onto it. */
void testAddOfOneBufferWithItselfDoublesItsGradient(void) {
    dagGraph_t f;
    dagGraphBegin(&f);
    uint16_t h1 =
        graphNode(&f.g, goldLinear(4, 4, TRAINABLE_DEFAULT, dagSelfW0, dagSelfB0, 0), GRAPH_INPUT);
    uint16_t h2 = graphMerge(&f.g, addLayerInit(NULL), h1, h1);
    (void)graphNode(&f.g, goldLinear(4, 2, TRAINABLE_DEFAULT, dagSelfW2, dagSelfB2, 2), h2);

    parityRun_t r;
    float xAfter[4];
    runMseParity(&f, dagSelfX, dagSelfY, xAfter, &r);

    assertMseParity(&r, 30, dagSelfGrads, dagSelfLoss, dagSelfOut);
}

/* The model input needs no gradient, so the ADD's second slot has no dx; the input bytes the
 * caller owns stay untouched. */
void testSkipFromTheModelInputGetsNoGradient(void) {
    dagGraph_t f;
    dagGraphBegin(&f);
    uint16_t h1 =
        graphNode(&f.g, goldLinear(4, 4, TRAINABLE_DEFAULT, dagIn0W0, dagIn0B0, 0), GRAPH_INPUT);
    uint16_t h2 = graphNode(&f.g, dagRelu(), h1);
    uint16_t h3 = graphMerge(&f.g, addLayerInit(NULL), h2, GRAPH_INPUT);
    (void)graphNode(&f.g, goldLinear(4, 2, TRAINABLE_DEFAULT, dagIn0W3, dagIn0B3, 3), h3);

    parityRun_t r;
    float xAfter[4];
    runMseParity(&f, dagIn0X, dagIn0Y, xAfter, &r);

    TEST_ASSERT_EQUAL_MEMORY(dagIn0X, xAfter, 4 * sizeof(float));
    assertMseParity(&r, 30, dagIn0Grads, dagIn0Loss, dagIn0Out);
}

/* b1 has three consumers: the second ADD writes g(b1), the first ADD accumulates onto it, and
 * L1's dx arrives as a partial that is summed in. */
void testFanOutThreeWritesAccumulatesAndSums(void) {
    dagGraph_t f;
    dagGraphBegin(&f);
    uint16_t h1 =
        graphNode(&f.g, goldLinear(4, 4, TRAINABLE_DEFAULT, dagFan3W0, dagFan3B0, 0), GRAPH_INPUT);
    uint16_t h2 = graphNode(&f.g, goldLinear(4, 4, TRAINABLE_DEFAULT, dagFan3W1, dagFan3B1, 1), h1);
    uint16_t h3 = graphMerge(&f.g, addLayerInit(NULL), h1, h2);
    uint16_t h4 = graphMerge(&f.g, addLayerInit(NULL), h3, h1);
    (void)graphNode(&f.g, goldLinear(4, 2, TRAINABLE_DEFAULT, dagFan3W4, dagFan3B4, 4), h4);

    parityRun_t r;
    float xAfter[4];
    runMseParity(&f, dagFan3X, dagFan3Y, xAfter, &r);

    assertMseParity(&r, 50, dagFan3Grads, dagFan3Loss, dagFan3Out);
}

/* ---- freezing: which nodes run backward --------------------------------------------------- */

typedef struct agradLog {
    size_t idx[8];
    size_t n;
} agradLog_t;

/* Counts every "agrad" event but stores at most 8, so an overflow shows up as a wrong count. */
static void recordAgrad(void *ctx, size_t layerIdx, layerType_t t, const char *phase, tensor_t *x) {
    (void)t;
    (void)x;
    agradLog_t *log = ctx;
    if (strcmp(phase, "agrad") == 0) {
        if (log->n < 8) {
            log->idx[log->n] = layerIdx;
        }
        log->n++;
    }
}

/* runMseParity with a traced NULL-call run first: its agrad order and grads land in log/got. */
static void runTracedMseParity(dagGraph_t *f, const float *xData, const float *yData,
                               agradLog_t *log, float *got, size_t *gotCount, parityRun_t *r) {
    f->m = graphFinish(&f->g);
    tensor_t *x = buildFloatTensor((size_t[]){4}, 1, xData);
    tensor_t *y = buildFloatTensor((size_t[]){2}, 1, yData);
    batchView_t xv;
    batchView_t yv;
    tensor_t *xView = batchViewOf(&xv, x);
    tensor_t *yView = batchViewOf(&yv, y);
    zeroGrads(&f->m);
    freeTrainingStats(tracedGrads(&f->m, defaultLossConfig(MSE), REDUCTION_MEAN, xView, yView,
                                  recordAgrad, log, NULL));
    *gotCount = snapshotGrads(&f->m, 1.0f, got, DAG_MAX_GRADS);
    runParity(&f->m, defaultLossConfig(MSE), xView, yView, 2, r);
    freeTensor(y);
    freeTensor(x);
    dagGraphFree(f);
}

/* The skip carries b1 out of the frozen prefix: the ADD gives b1 no gradient, and node 2, whose
 * input needs none either, runs grads-only. The prefix never runs backward. */
void testFrozenPrefixWithSkipAcrossTheBoundary(void) {
    dagGraph_t f;
    dagGraphBegin(&f);
    uint16_t h1 =
        graphNode(&f.g, goldLinear(4, 4, TRAINABLE_FALSE, dagFrzW0, dagFrzB0, 0), GRAPH_INPUT);
    uint16_t h2 = graphNode(&f.g, dagRelu(), h1);
    uint16_t h3 = graphNode(&f.g, goldLinear(4, 4, TRAINABLE_DEFAULT, dagFrzW2, dagFrzB2, 2), h2);
    uint16_t h4 = graphMerge(&f.g, addLayerInit(NULL), h1, h3);
    (void)graphNode(&f.g, goldLinear(4, 2, TRAINABLE_DEFAULT, dagFrzW4, dagFrzB4, 4), h4);

    agradLog_t log = {0};
    float got[DAG_MAX_GRADS];
    size_t count;
    parityRun_t r;
    runTracedMseParity(&f, dagFrzX, dagFrzY, &log, got, &count, &r);

    TEST_ASSERT_EQUAL_size_t(3, log.n);
    ODT_ASSERT_EQUAL_size_t_ARRAY(((size_t[]){4, 3, 2}), log.idx, 3);
    TEST_ASSERT_EQUAL_size_t(30, count);
    TEST_ASSERT_EQUAL_size_t_MESSAGE(SIZE_MAX, firstMismatch(dagFrzGrads, got, 30, 1e-6f, 1e-4f),
                                     "grads diverge from PyTorch");
    assertMseParity(&r, 30, dagFrzGrads, dagFrzLoss, dagFrzOut);
}

/* Node 2 is frozen and reads b1, which needs no gradient, so the backward skips it between
 * nodes 3 and 1: the ADD gives b3 no gradient, and node 1 runs grads-only. */
void testFrozenNodeOnTheSkipPathLeavesAGapInTheBackward(void) {
    dagGraph_t f;
    dagGraphBegin(&f);
    uint16_t h1 =
        graphNode(&f.g, goldLinear(4, 4, TRAINABLE_FALSE, dagGapW0, dagGapB0, 0), GRAPH_INPUT);
    uint16_t h2 = graphNode(&f.g, goldLinear(4, 4, TRAINABLE_DEFAULT, dagGapW1, dagGapB1, 1), h1);
    uint16_t h3 = graphNode(&f.g, goldLinear(4, 4, TRAINABLE_FALSE, dagGapW2, dagGapB2, 2), h1);
    uint16_t h4 = graphMerge(&f.g, addLayerInit(NULL), h2, h3);
    (void)graphNode(&f.g, goldLinear(4, 2, TRAINABLE_DEFAULT, dagGapW4, dagGapB4, 4), h4);

    agradLog_t log = {0};
    float got[DAG_MAX_GRADS];
    size_t count;
    parityRun_t r;
    runTracedMseParity(&f, dagGapX, dagGapY, &log, got, &count, &r);

    TEST_ASSERT_EQUAL_size_t(3, log.n);
    ODT_ASSERT_EQUAL_size_t_ARRAY(((size_t[]){4, 3, 1}), log.idx, 3);
    TEST_ASSERT_EQUAL_size_t(30, count);
    TEST_ASSERT_EQUAL_size_t_MESSAGE(SIZE_MAX, firstMismatch(dagGapGrads, got, 30, 1e-6f, 1e-4f),
                                     "grads diverge from PyTorch");
    assertMseParity(&r, 30, dagGapGrads, dagGapLoss, dagGapOut);
}

/* ---- BatchNorm inside the residual block, per micro-batch --------------------------------- */

/* A FLOAT32 Conv1d k3 SAME holding the gold weights ([out, in, k], as in PyTorch). */
static layer_t *goldConv1d(size_t in, size_t out, const float *w, const float *b, size_t node) {
    TEST_ASSERT_TRUE(in * out * 3 <= GOLD_MAX_WEIGHTS);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, dagFloatQ());
    const rngKey_t key = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, (uint32_t)node);
    layer_t *layer = conv1dLayerInit(&(conv1dInit_t){.inChannels = in,
                                                     .outChannels = out,
                                                     .kernelSize = 3,
                                                     .padding = SAME,
                                                     .weightInit.key = &key},
                                     &lq);
    float wCopy[GOLD_MAX_WEIGHTS];
    float bCopy[GOLD_MAX_WEIGHTS];
    memcpy(wCopy, w, in * out * 3 * sizeof(float));
    memcpy(bCopy, b, out * sizeof(float));
    layerLoadWeights(layer, wCopy, bCopy);
    return layer;
}

static layer_t *goldBatchNorm1d(const float *gamma, const float *beta) {
    layerQuant_t lq;
    layerQuantInitUniform(&lq, dagFloatQ());
    layer_t *layer = batchNorm1dLayerInit(&(batchNorm1dInit_t){.numChannels = 3}, &lq);
    float g[3];
    float b[3];
    memcpy(g, gamma, sizeof g);
    memcpy(b, beta, sizeof b);
    layerLoadWeights(layer, g, b);
    return layer;
}

/* trainingBatchDefault frees every sample_t it consumes, so each run needs fresh samples over
 * the same tensors; freeBatch releases the rest afterwards. */
static batch_t *buildBatch(tensor_t **items, tensor_t **labels, size_t n) {
    batch_t *batch = reserveMemory(sizeof(batch_t));
    batch->samples = reserveMemory(n * sizeof(sample_t *));
    batch->size = n;
    for (size_t i = 0; i < n; i++) {
        sample_t *s = reserveMemory(sizeof(sample_t));
        s->item = items[i];
        s->label = labels[i];
        batch->samples[i] = s;
    }
    return batch;
}

#define BN_B 4
#define BN_GRADS 95 /* (18 + 3) + (3 + 3) + (27 + 3) + (36 + 2) */

typedef struct bnRun {
    size_t count;
    float grads[DAG_MAX_GRADS];
    float mean[3];
    float var[3];
    uint64_t nbt;
    float loss;
} bnRun_t;

/* n0 = Conv1d 2->3 (b0); n1 = BN (b1); n2 = ReLU (b2); n3 = Conv1d 3->3 (b3); n4 = ADD(b1, b4);
 * n5 = Flatten (b5); n6 = Linear 18->2 (b6). One macro batch of 4 in chunks of m rows; the
 * grads are snapshot times the MSE mean scale, as the optimizer would see them. */
static void runBnResidual(size_t m, bnRun_t *r) {
    dagGraph_t f;
    dagGraphBegin(&f);
    layer_t *bn = goldBatchNorm1d(dagBnGamma, dagBnBeta);
    uint16_t h1 = graphNode(&f.g, goldConv1d(2, 3, dagBnW0, dagBnB0, 0), GRAPH_INPUT);
    uint16_t h2 = graphNode(&f.g, bn, h1);
    uint16_t h3 = graphNode(&f.g, dagRelu(), h2);
    uint16_t h4 = graphNode(&f.g, goldConv1d(3, 3, dagBnW3, dagBnB3, 3), h3);
    uint16_t h5 = graphMerge(&f.g, addLayerInit(NULL), h1, h4);
    uint16_t h6 = graphNode(&f.g, flattenLayerInit(), h5);
    (void)graphNode(&f.g, goldLinear(18, 2, TRAINABLE_DEFAULT, dagBnW6, dagBnB6, 6), h6);
    f.m = graphFinish(&f.g);

    tensor_t *items[BN_B];
    tensor_t *labels[BN_B];
    for (size_t s = 0; s < BN_B; s++) {
        items[s] = buildFloatTensor((size_t[]){2, 6}, 2, dagBnX + 12 * s);
        labels[s] = buildFloatTensor((size_t[]){2}, 1, dagBnY + 2 * s);
    }
    batchView_t view;
    float scale = lossFunctions[MSE].computeMeanScale(BN_B, batchViewOf(&view, labels[0]));
    batch_t *batch = buildBatch(items, labels, BN_B);
    r->loss = trainingBatchDefault(&f.m, defaultLossConfig(MSE), batch, calculateGradsSequential,
                                   REDUCTION_MEAN, m, NULL);
    freeBatch(batch);
    r->count = snapshotGrads(&f.m, scale, r->grads, DAG_MAX_GRADS);
    const batchNorm1dConfig_t *c = bn->config->batchNorm1d;
    memcpy(r->mean, c->runningMean->data, sizeof r->mean);
    memcpy(r->var, c->runningVar->data, sizeof r->var);
    r->nbt = c->numBatchesTracked;

    for (size_t s = 0; s < BN_B; s++) {
        freeTensor(labels[s]);
        freeTensor(items[s]);
    }
    dagGraphFree(&f);
}

/* Ghost BN over each chunk of m rows: the running stats update B/m times, and b1's gradient
 * sums the ADD's skip contribution with the BN branch's partial. */
void testBatchNormInsideTheBlockMatchesPyTorchPerMicroBatch(void) {
    static const size_t ms[3] = {1, 2, 4};
    static const char *const label[3] = {"m=1", "m=2", "m=4"};
    static const char *const diverge[3] = {"m=1: grads diverge from PyTorch",
                                           "m=2: grads diverge from PyTorch",
                                           "m=4: grads diverge from PyTorch"};
    const float *goldGrads[3] = {dagBnGrads_m1, dagBnGrads_m2, dagBnGrads_m4};
    const float *goldMean[3] = {dagBnRunningMean_m1, dagBnRunningMean_m2, dagBnRunningMean_m4};
    const float *goldVar[3] = {dagBnRunningVar_m1, dagBnRunningVar_m2, dagBnRunningVar_m4};
    const uint64_t goldNbt[3] = {dagBnNbt_m1, dagBnNbt_m2, dagBnNbt_m4};
    const float goldLoss[3] = {dagBnLoss_m1, dagBnLoss_m2, dagBnLoss_m4};
    bnRun_t r[3];
    for (size_t k = 0; k < 3; k++) {
        runBnResidual(ms[k], &r[k]);
    }

    for (size_t k = 0; k < 3; k++) {
        TEST_ASSERT_EQUAL_size_t_MESSAGE(BN_GRADS, r[k].count, label[k]);
        TEST_ASSERT_EQUAL_size_t_MESSAGE(
            SIZE_MAX, firstMismatch(goldGrads[k], r[k].grads, BN_GRADS, 1e-6f, 1e-4f), diverge[k]);
        TEST_ASSERT_EQUAL_size_t_MESSAGE(
            SIZE_MAX, firstMismatch(goldMean[k], r[k].mean, 3, 1e-6f, 1e-5f), label[k]);
        TEST_ASSERT_EQUAL_size_t_MESSAGE(
            SIZE_MAX, firstMismatch(goldVar[k], r[k].var, 3, 1e-6f, 1e-5f), label[k]);
        TEST_ASSERT_EQUAL_UINT64_MESSAGE(goldNbt[k], r[k].nbt, label[k]);
        TEST_ASSERT_FLOAT_WITHIN_MESSAGE(1e-5f, goldLoss[k], r[k].loss, label[k]);
    }
}

/* ---- full training through trainingRun ---------------------------------------------------- */

#define RUN_N 4

/* File-scope because the loader callbacks take no context. */
static tensor_t *runItems[RUN_N];
static tensor_t *runLabels[RUN_N];

static sample_t *getRunSample(size_t id) {
    sample_t *s = reserveMemory(sizeof(sample_t));
    s->item = runItems[id];
    s->label = runLabels[id];
    return s;
}

static size_t getRunDatasetSize(void) {
    return RUN_N;
}

typedef struct runOut {
    size_t epochsCompleted;
    float params[RES_GRADS];
    float trainLoss;
    float evalLoss;
    size_t calls;       /* forwardingInference calls */
    size_t onScheduler; /* of those, the calls on g_expectedRemat */
    size_t gradCalls;   /* countingGrads calls */
    size_t gradRows2;   /* of those, the calls on a [2, 4] input */
} runOut_t;

/* A calculateGradsFn_t conformer that wraps calculateGradsSequential: it counts its calls and
 * those whose input stacks two rows, and forwards each call unchanged. */
static size_t g_gradCalls;
static size_t g_gradRows2;

static trainingStats_t *countingGrads(const model_t *model, lossConfig_t lossConfig,
                                      reduction_t forwardReduction, tensor_t *input,
                                      tensor_t *label, const trainingCall_t *call) {
    g_gradCalls++;
    if (input->shape->numberOfDimensions == 2 && input->shape->dimensions[0] == 2) {
        g_gradRows2++;
    }
    return calculateGradsSequential(model, lossConfig, forwardReduction, input, label, call);
}

/* An inferenceWithLossFn_t conformer that wraps the real one: it counts its calls and those on
 * g_expectedRemat, and forwards each call unchanged. */
static size_t g_forwardedCalls;
static size_t g_forwardedOnScheduler;
static rematScheduler_t *g_expectedRemat;

static inferenceStats_t *forwardingInference(const model_t *model, tensor_t *input, tensor_t *label,
                                             lossFuncType_t funcType, reduction_t forwardReduction,
                                             const trainingCall_t *call) {
    g_forwardedCalls++;
    if (call != NULL && call->remat != NULL && call->remat == g_expectedRemat) {
        g_forwardedOnScheduler++;
    }
    return inferenceWithLoss(model, input, label, funcType, forwardReduction, call);
}

/* Model R from dagRunInit, 3 epochs of SGD over the 4 samples (train batch trainBatch in order,
 * eval batch 1) through countingGrads; micro == 0 passes no micro-batch size (options NULL
 * without a scheduler). s == NULL trains without a scheduler. Otherwise s is initialised as cell
 * on the built model, keyed to the [1, 4] view of one sample, and is left for the caller to
 * report on and deinit. Everything else it builds is freed before it returns; freeOptim owns the
 * parameters, so the Linears go as shells. */
static runOut_t runResidualTraining(rematScheduler_t *s, const dagCell_t *cell,
                                    inferenceWithLossFn_t fn, size_t trainBatch, size_t micro) {
    for (size_t i = 0; i < RUN_N; i++) {
        runItems[i] = buildFloatTensor((size_t[]){4}, 1, dagRunX + 4 * i);
        runLabels[i] = buildFloatTensor((size_t[]){2}, 1, dagRunY + 2 * i);
    }
    dagGraph_t f;
    uint16_t h4 =
        buildResidualTrunk(&f, dagRunInit, dagRunInit + 16, dagRunInit + 20, dagRunInit + 36);
    (void)graphNode(&f.g, goldLinear(4, 2, TRAINABLE_DEFAULT, dagRunInit + 40, dagRunInit + 48, 4),
                    h4);
    f.m = graphFinish(&f.g);
    if (s != NULL) {
        batchView_t view;
        cellInit(s, cell, &f.m, defaultLossConfig(MSE), batchViewOf(&view, runItems[0]));
    }

    dataLoader_t *trainDl =
        dataLoaderInit(getRunSample, getRunDatasetSize, trainBatch, NULL, NULL, false, true);
    dataLoader_t *evalDl =
        dataLoaderInit(getRunSample, getRunDatasetSize, 1, NULL, NULL, false, true);
    quantization_t *momentumQ = quantizationInitFloat();
    optimizer_t *sgd =
        sgdMCreateOptim(0.1f, 0.f, 0.f, &f.m, momentumQ,
                        (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});
    const trainingRunOptions_t opt = {.remat = s, .microBatchSize = micro};
    const trainingRunOptions_t *options = (s != NULL || micro != 0) ? &opt : NULL;
    g_forwardedCalls = 0;
    g_forwardedOnScheduler = 0;
    g_gradCalls = 0;
    g_gradRows2 = 0;
    trainingRunResult_t res = trainingRun(&f.m, defaultLossConfig(MSE), trainDl, evalDl, sgd, 3,
                                          countingGrads, fn, options);

    runOut_t r = {.epochsCompleted = res.epochsCompleted,
                  .trainLoss = res.finalTrainLoss,
                  .evalLoss = res.finalEvalStats.loss,
                  .calls = g_forwardedCalls,
                  .onScheduler = g_forwardedOnScheduler,
                  .gradCalls = g_gradCalls,
                  .gradRows2 = g_gradRows2};
    parameter_t *slots[MAX_PARAMS];
    size_t n = trainableSlots(&f.m, slots);
    size_t k = 0;
    for (size_t p = 0; p < n; p++) {
        size_t count = calcNumberOfElementsByTensor(slots[p]->param);
        TEST_ASSERT_TRUE_MESSAGE(k + count <= RES_GRADS, "model R has 50 parameters");
        memcpy(r.params + k, slots[p]->param->data, count * sizeof(float));
        k += count;
    }
    TEST_ASSERT_EQUAL_size_t(RES_GRADS, k);

    freeOptim(sgd);
    freeQuantization(momentumQ);
    freeDataLoader(evalDl);
    freeDataLoader(trainDl);
    for (size_t j = 0; j < f.m.numLayers; j++) {
        layer_t *layer = f.layers[j];
        if (layer->type == LINEAR) {
            freeLinearLayerShellOnly(layer);
        } else if (layer->type == RELU) {
            freeReluLayer(layer);
        } else {
            freeAddLayer(layer);
        }
    }
    for (size_t i = 0; i < RUN_N; i++) {
        freeTensor(runLabels[i]);
        freeTensor(runItems[i]);
    }
    return r;
}

/* Six optimizer steps compound every gradient path, the fan-out SUM included, into the
 * parameters; both reported losses follow trainingRun's MEAN convention. */
void testTrainingRunOnResidualModelMatchesPyTorch(void) {
    runOut_t r = runResidualTraining(NULL, NULL, inferenceWithLoss, 2, 0);
    TEST_ASSERT_EQUAL_size_t(3, r.epochsCompleted);
    TEST_ASSERT_EQUAL_size_t_MESSAGE(SIZE_MAX,
                                     firstMismatch(dagRunFinal, r.params, 50, 1e-5f, 1e-4f),
                                     "trained params diverge from PyTorch");
    TEST_ASSERT_FLOAT_WITHIN(1e-5f + 1e-4f * fabsf(dagRunTrainLoss), dagRunTrainLoss, r.trainLoss);
    TEST_ASSERT_FLOAT_WITHIN(1e-5f + 1e-4f * fabsf(dagRunEvalLoss), dagRunEvalLoss, r.evalLoss);
}

/* Batch 4 in two stacked [2, 4] calls per step: the ADD, its fan-out SUM and the loss run on two
 * rows, and the grads of both calls add up before the one step. R has no batch statistics, so
 * the gold is that of any m; the call counts pin that m = 2 reached the driver and the eval
 * chunks, and a loop that stepped per micro-batch would land on dagRunFinal instead. */
void testTrainingRunOnResidualModelWithMicroBatchTwoMatchesPyTorch(void) {
    g_expectedRemat = NULL;
    runOut_t r = runResidualTraining(NULL, NULL, forwardingInference, 4, 2);
    TEST_ASSERT_EQUAL_size_t(3, r.epochsCompleted);
    TEST_ASSERT_EQUAL_size_t(6, r.gradCalls); /* 3 epochs x 2 chunks */
    TEST_ASSERT_EQUAL_size_t(6, r.gradRows2);
    TEST_ASSERT_EQUAL_size_t(6, r.calls); /* eval inherits m: 3 epochs x 2 chunks */
    TEST_ASSERT_EQUAL_size_t_MESSAGE(SIZE_MAX,
                                     firstMismatch(dagRunMbFinal, r.params, 50, 1e-5f, 1e-4f),
                                     "trained params diverge from PyTorch");
    TEST_ASSERT_FLOAT_WITHIN(1e-5f + 1e-4f * fabsf(dagRunMbTrainLoss), dagRunMbTrainLoss,
                             r.trainLoss);
    TEST_ASSERT_FLOAT_WITHIN(1e-5f + 1e-4f * fabsf(dagRunMbEvalLoss), dagRunMbEvalLoss, r.evalLoss);
}

/* Evaluation inherits the training micro-batch 1, so it runs on the training scheduler keyed to
 * the [1, 4] view, and a DAG's EVAL on ARENA uses the TRAIN offsets: every cell reproduces the
 * scheduler-free run bit for bit. The last scheduler call is an eval call, so the observed peak
 * is the EVAL program's. */
void testTrainingRunWithEvaluationIsBitIdenticalOnEveryScheduler(void) {
    g_expectedRemat = NULL;
    runOut_t ref = runResidualTraining(NULL, NULL, forwardingInference, 2, 0);
    runOut_t run[DAG_CELLS];
    rematReport_t rep[DAG_CELLS];
    size_t evalPeak[DAG_CELLS];
    for (size_t c = 0; c < DAG_CELLS; c++) {
        rematScheduler_t s;
        g_expectedRemat = &s;
        run[c] = runResidualTraining(&s, &kCells[c], forwardingInference, 2, 0);
        rematSchedulerReport(&s, &rep[c]);
        evalPeak[c] = rematPlanProgram(s.plan, REMAT_MODE_EVAL)->peakLiveBytes;
        rematSchedulerDeinit(&s);
    }
    g_expectedRemat = NULL;

    TEST_ASSERT_EQUAL_size_t(12, ref.calls); /* 3 epochs x 4 eval samples */
    TEST_ASSERT_EQUAL_size_t(0, ref.onScheduler);
    for (size_t c = 0; c < DAG_CELLS; c++) {
        TEST_ASSERT_EQUAL_MEMORY_MESSAGE(ref.params, run[c].params, sizeof ref.params,
                                         kCells[c].name);
        TEST_ASSERT_EQUAL_MEMORY(&ref.trainLoss, &run[c].trainLoss, sizeof(float));
        TEST_ASSERT_EQUAL_MEMORY_MESSAGE(&ref.evalLoss, &run[c].evalLoss, sizeof(float),
                                         kCells[c].name);
        TEST_ASSERT_EQUAL_size_t_MESSAGE(12, run[c].onScheduler, kCells[c].name);
        TEST_ASSERT_EQUAL_size_t(evalPeak[c], rep[c].observedPeakLiveBytes);
    }
    TEST_ASSERT_EQUAL_size_t_MESSAGE(SIZE_MAX,
                                     firstMismatch(dagRunFinal, ref.params, 50, 1e-5f, 1e-4f),
                                     "trained params diverge from PyTorch");
}

/* An evaluation tail on a DAG: every admitted plan keyed to [3, 4] evaluates [1, 4] and [2, 4]
 * chunks of model R bit for bit as the NULL path does (its own eval-only scheduler, keyed to the
 * chunk), and the observed peak stays the EVAL program's. */
void testATailEvalChunkOnEveryDagSchedulerMatchesTheNullPath(void) {
    dagGraph_t f;
    uint16_t h4 =
        buildResidualTrunk(&f, dagRunInit, dagRunInit + 16, dagRunInit + 20, dagRunInit + 36);
    (void)graphNode(&f.g, goldLinear(4, 2, TRAINABLE_DEFAULT, dagRunInit + 40, dagRunInit + 48, 4),
                    h4);
    f.m = graphFinish(&f.g);
    tensor_t *key = buildFloatTensor((size_t[]){3, 4}, 2, dagRunX);
    for (size_t rows = 1; rows < 3; rows++) {
        tensor_t *x = buildFloatTensor((size_t[]){rows, 4}, 2, dagRunX + 4);
        tensor_t *y = buildFloatTensor((size_t[]){rows, 2}, 2, dagRunY + 2);
        inferenceStats_t *ref = inferenceWithLoss(&f.m, x, y, MSE, REDUCTION_MEAN, NULL);
        float refOut[DAG_MAX_OUT];
        copyOutputAsFloat(ref->output, 2 * rows, refOut);
        for (size_t c = 0; c < DAG_CELLS; c++) {
            rematScheduler_t s;
            cellInit(&s, &kCells[c], &f.m, defaultLossConfig(MSE), key);
            inferenceStats_t *got =
                inferenceWithLoss(&f.m, x, y, MSE, REDUCTION_MEAN, &(trainingCall_t){.remat = &s});
            float gotOut[DAG_MAX_OUT];
            copyOutputAsFloat(got->output, 2 * rows, gotOut);
            rematReport_t rep;
            rematSchedulerReport(&s, &rep);
            size_t evalPeak = rematPlanProgram(s.plan, REMAT_MODE_EVAL)->peakLiveBytes;
            TEST_ASSERT_EQUAL_MEMORY_MESSAGE(&ref->loss, &got->loss, sizeof(float), kCells[c].name);
            TEST_ASSERT_EQUAL_MEMORY_MESSAGE(refOut, gotOut, 2 * rows * sizeof(float),
                                             kCells[c].name);
            TEST_ASSERT_EQUAL_size_t_MESSAGE(evalPeak, rep.observedPeakLiveBytes, kCells[c].name);
            freeInferenceStats(got);
            rematSchedulerDeinit(&s);
        }
        freeInferenceStats(ref);
        freeTensor(y);
        freeTensor(x);
    }
    freeTensor(key);
    dagGraphFree(&f);
}

/* ---- memory of the fan-out scheme ---------------------------------------------------------- */

/* The plan numbers of m under policy p; a HEAP row, since the plan peaks are placement-free. */
static rematReport_t planReport(const model_t *m, lossConfig_t loss, tensor_t *xView,
                                rematPlanPolicy_t p) {
    rematScheduler_t s;
    rematHeapInit(&s, m, loss, xView, &(rematPlanSpec_t){.policy = p});
    rematReport_t rep;
    rematSchedulerReport(&s, &rep);
    rematSchedulerDeinit(&s);
    return rep;
}

/* M is the residual trunk with its ADD as the MSE sink; the chain twin drops the skip. Every wire
 * is [1, 4] FLOAT32 (16 B), and every number below is derived by hand from the TRAIN programs,
 * ACT 0 excluded. The skip keeps b1 live until the ReLU's backward, and g(b1) opens at the ADD's
 * backward while g3 is still unread: +16 B under LIVENESS, +32 B under STORE_ALL. */
void testResidualPeaksAgainstTheChainTwin(void) {
    dagGraph_t f;
    (void)buildResidualTrunk(&f, dagResW0, dagResB0, dagResW2, dagResB2);
    f.m = graphFinish(&f.g);
    layer_t *chain[3] = {goldLinear(4, 4, TRAINABLE_DEFAULT, dagResW0, dagResB0, 0), dagRelu(),
                         goldLinear(4, 4, TRAINABLE_DEFAULT, dagResW2, dagResB2, 2)};
    tensor_t *x = buildFloatTensor((size_t[]){4}, 1, dagResX);
    batchView_t xv;
    tensor_t *xView = batchViewOf(&xv, x);
    const lossConfig_t mse = defaultLossConfig(MSE);

    rematReport_t resLive = planReport(&f.m, mse, xView, REMAT_PLAN_LIVENESS);
    rematReport_t resAll = planReport(&f.m, mse, xView, REMAT_PLAN_STORE_ALL);
    rematReport_t chainLive = planReport(&MODEL_CHAIN(chain, 3), mse, xView, REMAT_PLAN_LIVENESS);
    rematReport_t chainAll = planReport(&MODEL_CHAIN(chain, 3), mse, xView, REMAT_PLAN_STORE_ALL);

    freeTensor(x);
    freeLinearLayer(chain[2]);
    freeReluLayer(chain[1]);
    freeLinearLayer(chain[0]);
    dagGraphFree(&f);

    TEST_ASSERT_EQUAL_size_t(11, resLive.numSteps);
    TEST_ASSERT_EQUAL_size_t(80, resLive.peakLiveBytes);
    TEST_ASSERT_EQUAL_size_t(64, resLive.activationsPeakBytes);
    TEST_ASSERT_EQUAL_size_t(11, resAll.numSteps);
    TEST_ASSERT_EQUAL_size_t(112, resAll.peakLiveBytes);
    TEST_ASSERT_EQUAL_size_t(64, resAll.activationsPeakBytes);
    TEST_ASSERT_EQUAL_size_t(8, chainLive.numSteps);
    TEST_ASSERT_EQUAL_size_t(64, chainLive.peakLiveBytes);
    TEST_ASSERT_EQUAL_size_t(48, chainLive.activationsPeakBytes);
    TEST_ASSERT_EQUAL_size_t(8, chainAll.numSteps);
    TEST_ASSERT_EQUAL_size_t(80, chainAll.peakLiveBytes);
    TEST_ASSERT_EQUAL_size_t(48, chainAll.activationsPeakBytes);
}

/* The ReLU's dx for b1 arrives after the ADD opened g(b1), so it is a PART: written by the ReLU's
 * backward (step 8), summed at step 9, and sized as g(b1). It lives outside the peak steps 6-7,
 * so it adds nothing to M's peak. */
void testPartWireLivesExactlyTwoSteps(void) {
    static const rematPlanPolicy_t policies[2] = {REMAT_PLAN_LIVENESS, REMAT_PLAN_STORE_ALL};
    static const char *const name[2] = {"LIVENESS", "STORE_ALL"};
    dagGraph_t f;
    (void)buildResidualTrunk(&f, dagResW0, dagResB0, dagResW2, dagResB2);
    f.m = graphFinish(&f.g);
    tensor_t *x = buildFloatTensor((size_t[]){4}, 1, dagResX);
    batchView_t xv;
    tensor_t *xView = batchViewOf(&xv, x);

    size_t partRanges[2] = {0, 0};
    rematRange_t part[2] = {{0}};
    size_t partBytes[2] = {0, 0};
    for (size_t k = 0; k < 2; k++) {
        rematScheduler_t s;
        rematHeapInit(&s, &f.m, defaultLossConfig(MSE), xView,
                      &(rematPlanSpec_t){.policy = policies[k]});
        const rematProgram_t *p = rematPlanProgram(s.plan, REMAT_MODE_TRAIN);
        for (size_t r = 0; r < p->numRanges; r++) {
            const rematWire_t *w = &s.wires->wires[p->ranges[r].wire];
            if (w->kind == REMAT_WIRE_PART) {
                part[k] = p->ranges[r];
                partBytes[k] = w->bytes;
                partRanges[k]++;
            }
        }
        rematSchedulerDeinit(&s);
    }

    freeTensor(x);
    dagGraphFree(&f);

    for (size_t k = 0; k < 2; k++) {
        TEST_ASSERT_EQUAL_size_t_MESSAGE(1, partRanges[k], name[k]);
        TEST_ASSERT_EQUAL_UINT16_MESSAGE(8, part[k].begin, name[k]);
        TEST_ASSERT_EQUAL_UINT16_MESSAGE(9, part[k].end, name[k]);
        TEST_ASSERT_EQUAL_size_t_MESSAGE(16, partBytes[k], name[k]);
    }
}

/* One real training call on M's LIVENESS plan: the SDK's observed bind/release maximum equals
 * the plan's hand-derived 80 B peak at steps 6-7. The PART (steps 8-9) lives under that peak, so
 * this does not pin how the PART is booked; testPartWireLivesExactlyTwoSteps pins its range. */
void testObservedPeakEqualsPlanPeakOnADag(void) {
    dagGraph_t f;
    (void)buildResidualTrunk(&f, dagResW0, dagResB0, dagResW2, dagResB2);
    f.m = graphFinish(&f.g);
    tensor_t *x = buildFloatTensor((size_t[]){4}, 1, dagResX);
    tensor_t *y = buildFloatTensor((size_t[]){4}, 1, dagResCeY);
    batchView_t xv;
    batchView_t yv;
    tensor_t *xView = batchViewOf(&xv, x);
    const lossConfig_t mse = defaultLossConfig(MSE);

    rematScheduler_t s;
    rematHeapInit(&s, &f.m, mse, xView, &(rematPlanSpec_t){.policy = REMAT_PLAN_LIVENESS});
    freeTrainingStats(calculateGradsSequential(
        &f.m, mse, REDUCTION_MEAN, xView, batchViewOf(&yv, y), &(trainingCall_t){.remat = &s}));
    rematReport_t rep;
    rematSchedulerReport(&s, &rep);
    rematSchedulerDeinit(&s);

    freeTensor(y);
    freeTensor(x);
    dagGraphFree(&f);

    TEST_ASSERT_EQUAL_size_t(80, rep.observedPeakLiveBytes);
}

/* ---- RETAIN_LIST on DAGs --------------------------------------------------------------------- */

/* The silent-keep check of UnitTestRematPlan's assertRetainPlanIsSoundOn, on a scheduler's plan:
 * a kept ACT has one range, none has more than two, and a dropped ACT's range that opens in the
 * forward phase ends at or before LOSS_FORWARD (step n). A missed recompute shows up only here:
 * the scan turns it into a longer forward range, and the results stay bit-equal. */
static void assertNoSilentKeep(const rematScheduler_t *s, const bool *retain, const char *msg) {
    const rematProgram_t *p = rematPlanProgram(s->plan, REMAT_MODE_TRAIN);
    size_t n = s->wires->modelSize;
    for (size_t j = 1; j <= n; j++) {
        size_t rangesOfAct = 0;
        for (size_t r = 0; r < p->numRanges; r++) {
            const rematRange_t *range = &p->ranges[r];
            if (range->wire != rematActId(s->wires, j)) {
                continue;
            }
            rangesOfAct++;
            if (!retain[j] && range->begin < n) {
                TEST_ASSERT_TRUE_MESSAGE(range->end <= n, msg);
            }
        }
        TEST_ASSERT_TRUE_MESSAGE(rangesOfAct <= 2u, msg);
        if (retain[j]) {
            TEST_ASSERT_EQUAL_size_t_MESSAGE(1, rangesOfAct, msg);
        }
    }
}

typedef struct callResult {
    float loss;
    float out[DAG_MAX_OUT];
    float grads[DAG_MAX_GRADS];
    size_t count;
} callResult_t;

static void runCall(const model_t *m, lossConfig_t loss, tensor_t *x, tensor_t *y, size_t numOut,
                    const rngKey_t *key, rematScheduler_t *s, callResult_t *r) {
    zeroGrads(m);
    trainingStats_t *st = calculateGradsSequential(m, loss, REDUCTION_MEAN, x, y,
                                                   &(trainingCall_t){.remat = s, .key = key});
    r->loss = st->loss;
    copyOutputAsFloat(st->output, numOut, r->out);
    freeTrainingStats(st);
    r->count = snapshotGrads(m, 1.0f, r->grads, DAG_MAX_GRADS);
}

/* What a sweep saw: the masks it ran, the plan peaks of the mask that keeps every ACT and of the
 * one that keeps F alone, and the REFORWARD steps of chainSetOnlyMask's plan. */
typedef struct retainSweep {
    size_t masks;
    size_t keepAllPeak;
    size_t fewestPeak;
    size_t chainSetOnlyRefwd;
} retainSweep_t;

/* Every mask over ACT 1..n that keeps F (ACT n may drop), on HEAP and on ARENA, against one
 * HEAP/STORE_ALL call under the same key: loss, output and grads byte for byte, the policy, no
 * REFORWARD when every ACT is kept and some under chainSetOnlyMask, ARENA's observed peak equal
 * to its plan peak, and no silent keep. */
static retainSweep_t assertEveryRetainMaskMatchesStoreAll(const model_t *m, lossConfig_t loss,
                                                          tensor_t *x, tensor_t *y, size_t numOut,
                                                          const rngKey_t *key) {
    TEST_ASSERT_TRUE_MESSAGE(numOut <= DAG_MAX_OUT, "raise DAG_MAX_OUT");
    rematScheduler_t s;
    rematHeapInit(&s, m, loss, x, &(rematPlanSpec_t){.policy = REMAT_PLAN_STORE_ALL});
    callResult_t ref;
    runCall(m, loss, x, y, numOut, key, &s, &ref);
    rematSchedulerDeinit(&s);

    size_t n = m->numLayers;
    bool chainSetOnly[DAG_MAX_ACTS];
    chainSetOnlyMask(m, chainSetOnly);
    size_t freeActs[DAG_MAX_ACTS];
    size_t numFree = 0;
    for (size_t j = 1; j <= n; j++) {
        if (j == n || !chainSetOnly[j]) {
            freeActs[numFree++] = j;
        }
    }
    retainSweep_t sweep = {0};
    for (uint32_t bits = 0; bits < (1u << numFree); bits++) {
        bool retain[DAG_MAX_ACTS];
        memcpy(retain, chainSetOnly, sizeof retain);
        uint32_t kept = 0;
        for (size_t i = 0; i < numFree; i++) {
            retain[freeActs[i]] = ((bits >> i) & 1u) != 0u;
        }
        for (size_t j = 1; j <= n; j++) {
            kept |= retain[j] ? (1u << j) : 0u;
        }
        bool keepAll = bits == (1u << numFree) - 1u;
        bool isChainSetOnly = bits == (1u << (numFree - 1u));
        const rematPlanSpec_t spec = {.policy = REMAT_PLAN_RETAIN_LIST, .retain = retain};
        for (int arena = 0; arena <= 1; arena++) {
            char msg[80];
            snprintf(msg, sizeof msg, "%s, kept ACT bits 0x%" PRIx32, arena ? "ARENA" : "HEAP",
                     kept);
            if (arena) {
                rematArenaInit(&s, m, loss, x, &spec);
            } else {
                rematHeapInit(&s, m, loss, x, &spec);
            }
            callResult_t got;
            runCall(m, loss, x, y, numOut, key, &s, &got);
            rematReport_t rep;
            rematSchedulerReport(&s, &rep);
            assertNoSilentKeep(&s, retain, msg);
            rematSchedulerDeinit(&s);
            TEST_ASSERT_EQUAL_MEMORY_MESSAGE(&ref.loss, &got.loss, sizeof(float), msg);
            TEST_ASSERT_EQUAL_MEMORY_MESSAGE(ref.out, got.out, numOut * sizeof(float), msg);
            TEST_ASSERT_EQUAL_size_t_MESSAGE(ref.count, got.count, msg);
            TEST_ASSERT_EQUAL_MEMORY_MESSAGE(ref.grads, got.grads, ref.count * sizeof(float), msg);
            TEST_ASSERT_EQUAL_INT_MESSAGE(REMAT_PLAN_RETAIN_LIST, rep.policy, msg);
            if (keepAll) {
                TEST_ASSERT_EQUAL_size_t_MESSAGE(0, rep.refwdSteps, msg);
                sweep.keepAllPeak = rep.peakLiveBytes;
            }
            if (isChainSetOnly) {
                TEST_ASSERT_TRUE_MESSAGE(rep.refwdSteps > 0u, msg);
                sweep.chainSetOnlyRefwd = rep.refwdSteps;
            }
            if (bits == 0u) {
                sweep.fewestPeak = rep.peakLiveBytes;
            }
            if (arena) {
                TEST_ASSERT_EQUAL_size_t_MESSAGE(rep.peakLiveBytes, rep.observedPeakLiveBytes, msg);
            }
        }
        sweep.masks++;
    }
    return sweep;
}

/* The residual trunk plus a Linear 4->2 head: n0 Linear (b0); n1 ReLU (b1); n2 Linear (b2);
 * n3 ADD (b1, b3); n4 Linear (b4). */
static void buildResidualWithHead(dagGraph_t *f) {
    uint16_t h4 = buildResidualTrunk(f, dagResW0, dagResB0, dagResW2, dagResB2);
    (void)graphNode(&f->g, goldLinear(4, 2, TRAINABLE_DEFAULT, dagResW4, dagResB4, 4), h4);
    f->m = graphFinish(&f->g);
}

/* F = {1}: the skip source. ACT 2..5 are free, so 16 masks, among them ones that drop ACT 5 and
 * recompute through the merge before LOSS_BACKWARD. */
void testResidualTrunkMatchesStoreAllOnEveryRetainMask(void) {
    dagGraph_t f;
    buildResidualWithHead(&f);
    tensor_t *x = buildFloatTensor((size_t[]){4}, 1, dagResX);
    tensor_t *y = buildFloatTensor((size_t[]){2}, 1, dagResY);
    batchView_t xv;
    batchView_t yv;
    retainSweep_t sweep = assertEveryRetainMaskMatchesStoreAll(
        &f.m, defaultLossConfig(MSE), batchViewOf(&xv, x), batchViewOf(&yv, y), 2, NULL);
    freeTensor(y);
    freeTensor(x);
    dagGraphFree(&f);
    TEST_ASSERT_EQUAL_size_t(16, sweep.masks);
}

/* n0 Linear (b0); n1 ReLU (b1); n2 Linear (b1); n3 ADD (b2, b3); n4 Linear (b4). The branch
 * outputs interleave: ACT 2 is read by the ADD, not by node 2, so F = {1, 2} and 8 masks. */
void testInterleavedBranchesMatchStoreAllOnEveryRetainMask(void) {
    dagGraph_t f;
    dagGraphBegin(&f);
    uint16_t h1 =
        graphNode(&f.g, goldLinear(4, 4, TRAINABLE_DEFAULT, dagResW0, dagResB0, 0), GRAPH_INPUT);
    uint16_t h2 = graphNode(&f.g, dagRelu(), h1);
    uint16_t h3 = graphNode(&f.g, goldLinear(4, 4, TRAINABLE_DEFAULT, dagResW2, dagResB2, 2), h1);
    uint16_t h4 = graphMerge(&f.g, addLayerInit(NULL), h2, h3);
    (void)graphNode(&f.g, goldLinear(4, 2, TRAINABLE_DEFAULT, dagResW4, dagResB4, 4), h4);
    f.m = graphFinish(&f.g);
    tensor_t *x = buildFloatTensor((size_t[]){4}, 1, dagResX);
    tensor_t *y = buildFloatTensor((size_t[]){2}, 1, dagResY);
    batchView_t xv;
    batchView_t yv;
    retainSweep_t sweep = assertEveryRetainMaskMatchesStoreAll(
        &f.m, defaultLossConfig(MSE), batchViewOf(&xv, x), batchViewOf(&yv, y), 2, NULL);
    freeTensor(y);
    freeTensor(x);
    dagGraphFree(&f);
    TEST_ASSERT_EQUAL_size_t(8, sweep.masks);
}

#define HAR_IN 2
#define HAR_LEN 8
#define HAR_CH 2
#define HAR_CLASSES 3

static layer_t *keyedConv1d(size_t in, size_t k, size_t node) {
    layerQuant_t lq;
    layerQuantInitUniform(&lq, dagFloatQ());
    const rngKey_t key = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, (uint32_t)node);
    return conv1dLayerInit(&(conv1dInit_t){.inChannels = in,
                                           .outChannels = HAR_CH,
                                           .kernelSize = k,
                                           .padding = SAME,
                                           .weightInit.key = &key},
                           &lq);
}

/* The 12-node graph of train_c_residual.c at a small size: conv k7, ReLU, MaxPool (ACT 3, the
 * skip source), conv k5, ReLU, conv k5, ADD (ACT 3, ACT 6), ReLU, AvgPool, Flatten, Linear,
 * Softmax, under CrossEntropy. F = {3}, so 2^11 masks; dropping everything but F must also lower
 * the plan peak, or recompute on this model would buy nothing. */
void testHarResidualTopologyMatchesStoreAllOnEveryRetainMask(void) {
    layerQuant_t lq;
    layerQuantInitUniform(&lq, dagFloatQ());
    dagGraph_t f;
    dagGraphBegin(&f);
    uint16_t h = graphNode(&f.g, keyedConv1d(HAR_IN, 7, 0), GRAPH_INPUT);
    h = graphNode(&f.g, dagRelu(), h);
    const uint16_t pooled = graphNode(&f.g,
                                      maxPool1dLayerInit(&(maxPool1dInit_t){.kernelSize = 2,
                                                                            .stride = 2,
                                                                            .inputChannels = HAR_CH,
                                                                            .inputLength = HAR_LEN},
                                                         &lq),
                                      h);
    h = graphNode(&f.g, keyedConv1d(HAR_CH, 5, 3), pooled);
    h = graphNode(&f.g, dagRelu(), h);
    h = graphNode(&f.g, keyedConv1d(HAR_CH, 5, 5), h);
    h = graphMerge(&f.g, addLayerInit(NULL), pooled, h);
    h = graphNode(&f.g, dagRelu(), h);
    h = graphNode(&f.g,
                  avgPool1dLayerInit(
                      &(avgPool1dInit_t){.kernelSize = HAR_LEN / 2, .stride = HAR_LEN / 2}, &lq),
                  h);
    h = graphNode(&f.g, flattenLayerInit(), h);
    const rngKey_t fcKey = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 10u);
    h = graphNode(&f.g,
                  linearLayerInit(&(linearInit_t){.inFeatures = HAR_CH,
                                                  .outFeatures = HAR_CLASSES,
                                                  .weightInit.key = &fcKey},
                                  &lq),
                  h);
    (void)graphNode(&f.g, goldSoftmax(), h);
    f.m = graphFinish(&f.g);
    float xData[HAR_IN * HAR_LEN];
    for (size_t i = 0; i < HAR_IN * HAR_LEN; i++) {
        xData[i] = (float)((int)((i * 7u) % 11u) - 5) / 4.0f;
    }
    tensor_t *x = buildFloatTensor((size_t[]){HAR_IN, HAR_LEN}, 2, xData);
    tensor_t *y = buildFloatTensor((size_t[]){HAR_CLASSES}, 1, (const float[]){0.0f, 1.0f, 0.0f});
    batchView_t xv;
    batchView_t yv;
    retainSweep_t sweep = assertEveryRetainMaskMatchesStoreAll(
        &f.m, defaultLossConfig(CROSS_ENTROPY), batchViewOf(&xv, x), batchViewOf(&yv, y), 3, NULL);
    freeTensor(y);
    freeTensor(x);
    dagGraphFree(&f);
    TEST_ASSERT_EQUAL_size_t(2048, sweep.masks);
    TEST_ASSERT_TRUE(sweep.fewestPeak < sweep.keepAllPeak);
}

/* The topology of testFrozenNodeOnTheSkipPathLeavesAGapInTheBackward: node 2 is frozen and runs no
 * backward, so nothing below it may schedule a REFORWARD for it. F = {1, 2}, 8 masks. Keeping F and
 * ACT 5 drops ACT 3 and ACT 4: B4 reads ACT 4, so RF 2 and RF 3 run from the kept ACT 2, and the
 * gap adds no REFORWARD of its own (2 in all). */
void testFrozenGapMatchesStoreAllOnEveryRetainMask(void) {
    dagGraph_t f;
    dagGraphBegin(&f);
    uint16_t h1 =
        graphNode(&f.g, goldLinear(4, 4, TRAINABLE_FALSE, dagGapW0, dagGapB0, 0), GRAPH_INPUT);
    uint16_t h2 = graphNode(&f.g, goldLinear(4, 4, TRAINABLE_DEFAULT, dagGapW1, dagGapB1, 1), h1);
    uint16_t h3 = graphNode(&f.g, goldLinear(4, 4, TRAINABLE_FALSE, dagGapW2, dagGapB2, 2), h1);
    uint16_t h4 = graphMerge(&f.g, addLayerInit(NULL), h2, h3);
    (void)graphNode(&f.g, goldLinear(4, 2, TRAINABLE_DEFAULT, dagGapW4, dagGapB4, 4), h4);
    f.m = graphFinish(&f.g);
    tensor_t *x = buildFloatTensor((size_t[]){4}, 1, dagGapX);
    tensor_t *y = buildFloatTensor((size_t[]){2}, 1, dagGapY);
    batchView_t xv;
    batchView_t yv;
    tensor_t *xView = batchViewOf(&xv, x);
    rematWireTable_t *t = NULL;
    rematWireTableInit(&t, &f.m, defaultLossConfig(MSE), xView);
    uint8_t runsBackward2 = t->runsBackward[2];
    rematWireTableFree(t);
    retainSweep_t sweep = assertEveryRetainMaskMatchesStoreAll(&f.m, defaultLossConfig(MSE), xView,
                                                               batchViewOf(&yv, y), 2, NULL);
    freeTensor(y);
    freeTensor(x);
    dagGraphFree(&f);
    TEST_ASSERT_EQUAL_UINT8(0, runsBackward2);
    TEST_ASSERT_EQUAL_size_t(8, sweep.masks);
    TEST_ASSERT_EQUAL_size_t(2, sweep.chainSetOnlyRefwd);
}

/* A BOOL [4] mask for a Dropout over one 4-wide row. */
static tensor_t *buildBoolMask(void) {
    size_t *dims = reserveMemory(sizeof(size_t));
    dims[0] = 4;
    size_t *order = reserveMemory(sizeof(size_t));
    setOrderOfDimsForNewTensor(1, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, dims, 1, order);
    return initTensor(shape, quantizationInitBool(), NULL);
}

typedef struct refwdLog {
    size_t onNode2;
    size_t total;
} refwdLog_t;

static void recordRefwd(void *ctx, size_t layerIdx, layerType_t t, const char *phase, tensor_t *x) {
    (void)t;
    (void)x;
    refwdLog_t *log = ctx;
    if (strcmp(phase, "refwd") == 0) {
        log->onNode2 += (layerIdx == 2u) ? 1u : 0u;
        log->total++;
    }
}

/* The residual trunk with a Dropout (p = 0.5) after the branch ReLU: n0 Linear (b0); n1 ReLU (b1);
 * n2 Dropout (b2); n3 Linear (b3); n4 ADD (b1, b4); n5 Linear (b5). chainSetOnlyMask drops the
 * Dropout's output, which n3's backward reads, so the Dropout runs again in the backward phase and
 * must draw the mask of its forward from the same call key: every mask stays bit-equal to
 * STORE_ALL, and the drawn mask is mixed, so a different draw would show. */
void testDropoutRecomputeOnADagRedrawsTheSameMask(void) {
    tensor_t *mask = buildBoolMask();
    dagGraph_t f;
    dagGraphBegin(&f);
    uint16_t h1 =
        graphNode(&f.g, goldLinear(4, 4, TRAINABLE_DEFAULT, dagResW0, dagResB0, 0), GRAPH_INPUT);
    uint16_t h2 = graphNode(&f.g, dagRelu(), h1);
    uint16_t h3 = graphNode(&f.g, dropoutLayerInit(0.5f, mask, dagFloatQ(), dagFloatQ()), h2);
    uint16_t h4 = graphNode(&f.g, goldLinear(4, 4, TRAINABLE_DEFAULT, dagResW2, dagResB2, 3), h3);
    uint16_t h5 = graphMerge(&f.g, addLayerInit(NULL), h1, h4);
    (void)graphNode(&f.g, goldLinear(4, 2, TRAINABLE_DEFAULT, dagResW4, dagResB4, 5), h5);
    f.m = graphFinish(&f.g);
    tensor_t *x = buildFloatTensor((size_t[]){4}, 1, dagResX);
    tensor_t *y = buildFloatTensor((size_t[]){2}, 1, dagResY);
    batchView_t xv;
    batchView_t yv;
    tensor_t *xView = batchViewOf(&xv, x);
    tensor_t *yView = batchViewOf(&yv, y);
    const rngKey_t key = rngKeyFromSeed(7u);

    retainSweep_t sweep =
        assertEveryRetainMaskMatchesStoreAll(&f.m, defaultLossConfig(MSE), xView, yView, 2, &key);
    size_t keptBits = 0;
    for (size_t i = 0; i < 4; i++) {
        keptBits += tensorBoolGet(mask, i) ? 1u : 0u;
    }
    bool retain[DAG_MAX_ACTS];
    chainSetOnlyMask(&f.m, retain);
    rematScheduler_t s;
    rematHeapInit(&s, &f.m, defaultLossConfig(MSE), xView,
                  &(rematPlanSpec_t){.policy = REMAT_PLAN_RETAIN_LIST, .retain = retain});
    refwdLog_t log = {0};
    zeroGrads(&f.m);
    freeTrainingStats(tracedGrads(&f.m, defaultLossConfig(MSE), REDUCTION_MEAN, xView, yView,
                                  recordRefwd, &log, &(trainingCall_t){.remat = &s, .key = &key}));
    rematSchedulerDeinit(&s);
    freeTensor(y);
    freeTensor(x);
    dagGraphFree(&f);
    freeTensor(mask);

    TEST_ASSERT_EQUAL_size_t(32, sweep.masks);
    TEST_ASSERT_TRUE_MESSAGE(keptBits > 0u && keptBits < 4u, "the drawn mask is not mixed");
    TEST_ASSERT_EQUAL_size_t(1, log.onNode2);
}

/* The residual trunk plus head keeping ACT 1 only: LOSS_BACKWARD needs ACT 5, and the run 1..4
 * from ACT 1 recomputes ACT 2..5 once; B4, B2 and B1 then read ACTs that run left present, so
 * nothing is recomputed again. LIVENESS's 13 steps plus 4 REFORWARD. */
void testDagRetainRecomputesEachDroppedActOnce(void) {
    dagGraph_t f;
    buildResidualWithHead(&f);
    tensor_t *x = buildFloatTensor((size_t[]){4}, 1, dagResX);
    batchView_t xv;
    const bool retain[6] = {false, true, false, false, false, false};
    rematScheduler_t s;
    rematHeapInit(&s, &f.m, defaultLossConfig(MSE), batchViewOf(&xv, x),
                  &(rematPlanSpec_t){.policy = REMAT_PLAN_RETAIN_LIST, .retain = retain});
    rematReport_t rep;
    rematSchedulerReport(&s, &rep);
    rematSchedulerDeinit(&s);
    freeTensor(x);
    dagGraphFree(&f);
    TEST_ASSERT_EQUAL_size_t(4, rep.refwdSteps);
    TEST_ASSERT_EQUAL_size_t(17, rep.numSteps);
}

/* The residual trunk with its ADD as the MSE sink, keeping ACT 1 and ACT 4: one real ARENA call
 * binds and releases the recomputed wires at their second ranges, and the SDK's observed maximum
 * is the plan's peak. */
void testObservedArenaPeakEqualsPlanPeakOnADagRetainPlan(void) {
    dagGraph_t f;
    (void)buildResidualTrunk(&f, dagResW0, dagResB0, dagResW2, dagResB2);
    f.m = graphFinish(&f.g);
    tensor_t *x = buildFloatTensor((size_t[]){4}, 1, dagResX);
    tensor_t *y = buildFloatTensor((size_t[]){4}, 1, dagResCeY);
    batchView_t xv;
    batchView_t yv;
    tensor_t *xView = batchViewOf(&xv, x);
    const lossConfig_t mse = defaultLossConfig(MSE);
    const bool retain[5] = {false, true, false, false, true};
    rematScheduler_t s;
    rematArenaInit(&s, &f.m, mse, xView,
                   &(rematPlanSpec_t){.policy = REMAT_PLAN_RETAIN_LIST, .retain = retain});
    freeTrainingStats(calculateGradsSequential(
        &f.m, mse, REDUCTION_MEAN, xView, batchViewOf(&yv, y), &(trainingCall_t){.remat = &s}));
    rematReport_t rep;
    rematSchedulerReport(&s, &rep);
    rematSchedulerDeinit(&s);
    freeTensor(y);
    freeTensor(x);
    dagGraphFree(&f);
    TEST_ASSERT_TRUE(rep.refwdSteps > 0u);
    TEST_ASSERT_EQUAL_size_t(rep.peakLiveBytes, rep.observedPeakLiveBytes);
}

#define SEQ_STEP(k, l) {.kind = REMAT_STEP_##k, .layer = (l)}

/* A hand SEQUENCE is the way to recompute an ACT of F, which no RETAIN_LIST mask may drop. On the
 * residual trunk plus head (F = {1}), plan A is LIVENESS's list with REFORWARD(0) right before B1:
 * ACT 1 closes after the ADD's forward and reopens for B1. Plan B also re-forwards node 1 before
 * B2, so ACT 2 is recomputed from the recomputed ACT 1. Each trains on HEAP and on ARENA byte for
 * byte like one HEAP/STORE_ALL call, and ARENA's observed peak is its plan peak. */
void testHandSequenceRecomputingAnActOfFMatchesStoreAll(void) {
    static const rematStep_t planA[] = {
        SEQ_STEP(FORWARD, 0),       SEQ_STEP(FORWARD, 1),   SEQ_STEP(FORWARD, 2),
        SEQ_STEP(FORWARD, 3),       SEQ_STEP(FORWARD, 4),   SEQ_STEP(LOSS_FORWARD, 5),
        SEQ_STEP(LOSS_BACKWARD, 5), SEQ_STEP(BACKWARD, 4),  SEQ_STEP(BACKWARD, 3),
        SEQ_STEP(BACKWARD, 2),      SEQ_STEP(REFORWARD, 0), SEQ_STEP(BACKWARD, 1),
        SEQ_STEP(SUM, 1),           SEQ_STEP(BACKWARD, 0)};
    static const rematStep_t planB[] = {
        SEQ_STEP(FORWARD, 0),       SEQ_STEP(FORWARD, 1),   SEQ_STEP(FORWARD, 2),
        SEQ_STEP(FORWARD, 3),       SEQ_STEP(FORWARD, 4),   SEQ_STEP(LOSS_FORWARD, 5),
        SEQ_STEP(LOSS_BACKWARD, 5), SEQ_STEP(BACKWARD, 4),  SEQ_STEP(BACKWARD, 3),
        SEQ_STEP(REFORWARD, 0),     SEQ_STEP(REFORWARD, 1), SEQ_STEP(BACKWARD, 2),
        SEQ_STEP(BACKWARD, 1),      SEQ_STEP(SUM, 1),       SEQ_STEP(BACKWARD, 0)};
    const struct {
        const char *name;
        const rematStep_t *steps;
        size_t len;
        size_t refwd;
    } plans[] = {{"plan A", planA, sizeof planA / sizeof planA[0], 1},
                 {"plan B", planB, sizeof planB / sizeof planB[0], 2}};
    dagGraph_t f;
    buildResidualWithHead(&f);
    tensor_t *x = buildFloatTensor((size_t[]){4}, 1, dagResX);
    tensor_t *y = buildFloatTensor((size_t[]){2}, 1, dagResY);
    batchView_t xv;
    batchView_t yv;
    tensor_t *xView = batchViewOf(&xv, x);
    tensor_t *yView = batchViewOf(&yv, y);
    const lossConfig_t mse = defaultLossConfig(MSE);
    rematScheduler_t s;
    rematHeapInit(&s, &f.m, mse, xView, &(rematPlanSpec_t){.policy = REMAT_PLAN_STORE_ALL});
    callResult_t ref;
    runCall(&f.m, mse, xView, yView, 2, NULL, &s, &ref);
    rematSchedulerDeinit(&s);
    for (size_t i = 0; i < sizeof plans / sizeof plans[0]; i++) {
        const rematPlanSpec_t spec = {
            .policy = REMAT_PLAN_SEQUENCE, .sequence = plans[i].steps, .sequenceLen = plans[i].len};
        for (int arena = 0; arena <= 1; arena++) {
            char msg[32];
            snprintf(msg, sizeof msg, "%s, %s", plans[i].name, arena ? "ARENA" : "HEAP");
            if (arena) {
                rematArenaInit(&s, &f.m, mse, xView, &spec);
            } else {
                rematHeapInit(&s, &f.m, mse, xView, &spec);
            }
            callResult_t got;
            runCall(&f.m, mse, xView, yView, 2, NULL, &s, &got);
            rematReport_t rep;
            rematSchedulerReport(&s, &rep);
            rematSchedulerDeinit(&s);
            TEST_ASSERT_EQUAL_MEMORY_MESSAGE(&ref.loss, &got.loss, sizeof(float), msg);
            TEST_ASSERT_EQUAL_MEMORY_MESSAGE(ref.out, got.out, 2 * sizeof(float), msg);
            TEST_ASSERT_EQUAL_size_t_MESSAGE(ref.count, got.count, msg);
            TEST_ASSERT_EQUAL_MEMORY_MESSAGE(ref.grads, got.grads, ref.count * sizeof(float), msg);
            TEST_ASSERT_EQUAL_INT_MESSAGE(REMAT_PLAN_SEQUENCE, rep.policy, msg);
            TEST_ASSERT_EQUAL_size_t_MESSAGE(plans[i].refwd, rep.refwdSteps, msg);
            if (arena) {
                TEST_ASSERT_EQUAL_size_t_MESSAGE(rep.peakLiveBytes, rep.observedPeakLiveBytes, msg);
            }
        }
    }
    freeTensor(y);
    freeTensor(x);
    dagGraphFree(&f);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(testResidualBlockMatchesPyTorchOnEveryAdmittedPlan);
    RUN_TEST(testSymResidualIsBitIdenticalOnEveryAdmittedPlan);
    RUN_TEST(testBfpResidualIsBitIdenticalOnEveryAdmittedPlan);
    RUN_TEST(testAsymResidualIsBitIdenticalOnEveryAdmittedPlan);
    RUN_TEST(testResidualIntoSoftmaxMatchesPyTorchUnderCrossEntropy);
    RUN_TEST(testAddOfOneBufferWithItselfDoublesItsGradient);
    RUN_TEST(testSkipFromTheModelInputGetsNoGradient);
    RUN_TEST(testFanOutThreeWritesAccumulatesAndSums);
    RUN_TEST(testFrozenPrefixWithSkipAcrossTheBoundary);
    RUN_TEST(testFrozenNodeOnTheSkipPathLeavesAGapInTheBackward);
    RUN_TEST(testBatchNormInsideTheBlockMatchesPyTorchPerMicroBatch);
    RUN_TEST(testTrainingRunOnResidualModelMatchesPyTorch);
    RUN_TEST(testTrainingRunOnResidualModelWithMicroBatchTwoMatchesPyTorch);
    RUN_TEST(testTrainingRunWithEvaluationIsBitIdenticalOnEveryScheduler);
    RUN_TEST(testATailEvalChunkOnEveryDagSchedulerMatchesTheNullPath);
    RUN_TEST(testResidualPeaksAgainstTheChainTwin);
    RUN_TEST(testPartWireLivesExactlyTwoSteps);
    RUN_TEST(testObservedPeakEqualsPlanPeakOnADag);
    RUN_TEST(testResidualTrunkMatchesStoreAllOnEveryRetainMask);
    RUN_TEST(testInterleavedBranchesMatchStoreAllOnEveryRetainMask);
    RUN_TEST(testHarResidualTopologyMatchesStoreAllOnEveryRetainMask);
    RUN_TEST(testFrozenGapMatchesStoreAllOnEveryRetainMask);
    RUN_TEST(testDropoutRecomputeOnADagRedrawsTheSameMask);
    RUN_TEST(testDagRetainRecomputesEachDroppedActOnce);
    RUN_TEST(testObservedArenaPeakEqualsPlanPeakOnADagRetainPlan);
    RUN_TEST(testHandSequenceRecomputingAnActOfFMatchesStoreAll);
    return UNITY_END();
}
