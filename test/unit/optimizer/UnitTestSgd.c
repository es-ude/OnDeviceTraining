#define SOURCE_FILE "SGD-UTEST"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ArithmeticType.h"
#include "BfpKernelSupport.h"
#include "BorrowedLayer.h"
#include "DeathTest.h"
#include "DyadicScale.h"
#include "ExecuteOp.h"
#include "Layer.h"
#include "LayerNorm.h"
#include "LayerNormApi.h"
#include "LayerQuant.h"
#include "Linear.h"
#include "LinearApi.h"
#include "MemProfile.h"
#include "Optimizer.h"
#include "OptimizerApi.h"
#include "OptimizerKeys.h"
#include "QuantizationApi.h"
#include "RNG.h"
#include "Sgd.h"
#include "SgdApi.h"
#include "StackGrowth.h"
#include "StorageApi.h"
#include "Tensor.h"
#include "TensorApi.h"
#include "TensorConversion.h"
#include "TestScale.h"
#include "UpdateOp.h"
#include "unity.h"

#include <ReluApi.h>

#include "expected_clip_grad_norm.h"
#include "expected_sgd_grouped.h"

/* #310 contract: sgdMCreateOptim takes a by-value arithmetic_t updateMath
 * (mirroring the layer-side forwardMath/weightGradMath knobs) as its last
 * parameter -- the arithmetic the three SGD update ops run in. _Generic
 * picks 1 only for the exact 6-arg signature; anything else fails at
 * compile time. */
_Static_assert(_Generic(&sgdMCreateOptim,
                   optimizer_t *(*)(float, float, float, const model_t *, quantization_t *,
                                    arithmetic_t): 1,
                   default: 0),
               "#310: sgdMCreateOptim must be (lr, momentumFactor, weightDecay, "
               "model, momentumQuant, updateMath)");

/* #328 groundwork: the shared factory helpers PR C's adamWCreateOptim reuses. */
_Static_assert(_Generic(&collectTrainableParameters,
                   void (*)(const model_t *, parameter_t **): 1,
                   default: 0),
               "collectTrainableParameters must be (model, slots)");
_Static_assert(_Generic(&validateOptimizerGradStorage,
                   void (*)(optimizer_t *, const char *): 1,
                   default: 0),
               "validateOptimizerGradStorage must be (optim, factoryName)");
_Static_assert(_Generic(&modelHasFrozenLayer, bool (*)(const model_t *): 1, default: 0),
               "modelHasFrozenLayer must be (model)");
_Static_assert(_Generic(&freeOptim, void (*)(optimizer_t *): 1, default: 0),
               "#328: freeOptim must be (optim)");
_Static_assert(_Generic(&optimizerClipGradNorm, float (*)(optimizer_t *, float): 1, default: 0),
               "#382: optimizerClipGradNorm must be (optim, maxNorm)");

void setUp() {}
void tearDown() {}

/* An owning FLOAT32 Linear layer with a fixed init key; trainable picks frozen or trainable.
 * Free it with freeLinearLayer; no optimizer over it may step afterwards. */
static layer_t *buildFloatLinear(size_t inFeatures, size_t outFeatures, trainable_t trainable) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    const rngKey_t initKey = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    layer_t *layer = linearLayerInitOwning(&(linearInit_t){.inFeatures = inFeatures,
                                                           .outFeatures = outFeatures,
                                                           .trainable = trainable,
                                                           .weightInit.key = &initKey},
                                           &lq);
    freeQuantization(q);
    return layer;
}

static void fillFloatGrad(parameter_t *p, float value) {
    float *g = (float *)p->grad->data;
    for (size_t i = 0; i < calcNumberOfElementsByParameter(p); i++) {
        g[i] = value;
    }
}

/* One plain-SGD step (lr 0.5, every grad 1) over both layers of model, then freeOptim. */
static void stepOnceAndFreeOptim(layer_t **model) {
    for (size_t l = 0; l < 2; l++) {
        fillFloatGrad(model[l]->config->linear->weights, 1.0f);
        fillFloatGrad(model[l]->config->linear->bias, 1.0f);
    }
    optimizer_t *optim = sgdMCreateOptim(0.5f, 0.0f, 0.0f, &MODEL_CHAIN(model, 2), NULL,
                                         (arithmetic_t){.type = ARITH_FLOAT32});
    optimizerStep(optim, NULL);
    freeOptim(optim);
}

/* The teardown generated code relies on: the layers own their parameters and the optimizer only
 * borrows them, so freeOptim leaves the trained model intact and a second optimizer can train
 * it further before the layers free their own parameters. */
void testModelStaysUsableAfterFreeOptim(void) {
    layer_t *model[] = {buildFloatLinear(3, 2, TRAINABLE_DEFAULT),
                        buildFloatLinear(2, 1, TRAINABLE_DEFAULT)};
    const float *w0 = (const float *)model[0]->config->linear->weights->param->data;
    const float *b1 = (const float *)model[1]->config->linear->bias->param->data;
    float w0Before[6];
    memcpy(w0Before, w0, sizeof(w0Before));
    const float b1Before = b1[0];

    stepOnceAndFreeOptim(model);
    float w0AfterFirst[6];
    memcpy(w0AfterFirst, w0, sizeof(w0AfterFirst));
    const float b1AfterFirst = b1[0];

    stepOnceAndFreeOptim(model);
    float w0AfterSecond[6];
    memcpy(w0AfterSecond, w0, sizeof(w0AfterSecond));
    const float b1AfterSecond = b1[0];

    freeLinearLayer(model[1]);
    freeLinearLayer(model[0]);

    for (size_t i = 0; i < 6; i++) {
        TEST_ASSERT_EQUAL_FLOAT(w0Before[i] - 0.5f, w0AfterFirst[i]);
        TEST_ASSERT_EQUAL_FLOAT(w0Before[i] - 1.0f, w0AfterSecond[i]);
    }
    TEST_ASSERT_EQUAL_FLOAT(b1Before - 0.5f, b1AfterFirst);
    TEST_ASSERT_EQUAL_FLOAT(b1Before - 1.0f, b1AfterSecond);
}

/* Frozen layers must contribute zero states and never be
 * collected -- a 2-layer model (frozen + trainable) must count/collect as if
 * only the trainable layer existed. The teardown pins that frozen and trainable
 * layers alike free with public calls only (freeOptim, then freeLinearLayer). */
void testOptimizerSkipsFrozenLayerInCountAndCollection(void) {
    layer_t *frozenL = buildFloatLinear(3, 2, TRAINABLE_FALSE);
    layer_t *trainL = buildFloatLinear(3, 2, TRAINABLE_DEFAULT);
    layer_t *model[] = {frozenL, trainL};
    size_t count = calcTotalNumberOfStates(&MODEL_CHAIN(model, 2));

    quantization_t *momentumQ = quantizationInitFloat();
    optimizer_t *optim = sgdMCreateOptim(0.1f, 0.9f, 0.0f, &MODEL_CHAIN(model, 2), momentumQ,
                                         (arithmetic_t){.type = ARITH_FLOAT32});
    size_t sizeStates = optim->sizeStates;
    bool slot0IsTrainWeights = optim->parameter[0] == trainL->config->linear->weights;
    bool slot1IsTrainBias = optim->parameter[1] == trainL->config->linear->bias;
    bool statesAllocated = optim->states != NULL;

    freeOptim(optim);
    freeLinearLayer(trainL);
    freeLinearLayer(frozenL);
    freeQuantization(momentumQ);

    TEST_ASSERT_EQUAL_size_t(2, count);
    TEST_ASSERT_EQUAL_size_t(2, sizeStates);
    TEST_ASSERT_TRUE(slot0IsTrainWeights);
    TEST_ASSERT_TRUE(slot1IsTrainBias);
    TEST_ASSERT_TRUE(statesAllocated);
}

/* #380 PR1 Task 4: an all-frozen model has zero trainable states -- the
 * factory must fail fast (exit(1)) rather than build a degenerate optimizer
 * (also forecloses the reserveMemory(0)/#160 N=0 edge). */
void testSgdCreateAllFrozenModelExits(void) {
    ASSERT_EXITS_WITH(1, {
        layer_t *frozenL = buildFloatLinear(3, 2, TRAINABLE_FALSE);
        layer_t *model[] = {frozenL};
        quantization_t *momentumQ = quantizationInitFloat();
        sgdMCreateOptim(0.1f, 0.0f, 0.0f, &MODEL_CHAIN(model, 1), momentumQ,
                        (arithmetic_t){.type = ARITH_FLOAT32});
    });
}

void testSgdMCreateOptim() {
    /* Shared layer-config quantization (caller-owned). */
    quantization_t *layerQ = quantizationInitFloat();

    /* linear0 weights (heap shape, FLOAT32, dims {1, 3}, ndims=2). */
    size_t *w0Dims = reserveMemory(2 * sizeof(size_t));
    w0Dims[0] = 1;
    w0Dims[1] = 3;
    size_t *w0Order = reserveMemory(2 * sizeof(size_t));
    setOrderOfDimsForNewTensor(2, w0Order);
    shape_t *w0Shape = reserveMemory(sizeof(shape_t));
    setShape(w0Shape, w0Dims, 2, w0Order);
    tensor_t *w0Param = initTensor(w0Shape, quantizationInitFloat(), NULL);
    tensorFillFromFloatBuffer(w0Param, (float[]){0.f, 1.f, 2.f}, 3);
    tensor_t *w0Grad = gradInitFloat(w0Param, NULL);
    tensorFillFromFloatBuffer(w0Grad, (float[]){0.f, 0.f, 0.f}, 3);
    parameter_t *weights0 = parameterInit(w0Param, w0Grad);

    /* linear0 bias (heap shape, FLOAT32, dims {1, 3}, ndims=1 -> 1 element). */
    size_t *b0Dims = reserveMemory(1 * sizeof(size_t));
    b0Dims[0] = 1;
    size_t *b0Order = reserveMemory(1 * sizeof(size_t));
    setOrderOfDimsForNewTensor(1, b0Order);
    shape_t *b0Shape = reserveMemory(sizeof(shape_t));
    setShape(b0Shape, b0Dims, 1, b0Order);
    tensor_t *b0Param = initTensor(b0Shape, quantizationInitFloat(), NULL);
    tensorFillFromFloatBuffer(b0Param, (float[]){0.f}, 1);
    tensor_t *b0Grad = gradInitFloat(b0Param, NULL);
    tensorFillFromFloatBuffer(b0Grad, (float[]){0.f}, 1);
    parameter_t *bias0 = parameterInit(b0Param, b0Grad);

    /* linear1 needs its OWN weights/bias parameters: each layer frees the
     * parameters it was given, so sharing them would double-free. */
    size_t *w1Dims = reserveMemory(2 * sizeof(size_t));
    w1Dims[0] = 1;
    w1Dims[1] = 3;
    size_t *w1Order = reserveMemory(2 * sizeof(size_t));
    setOrderOfDimsForNewTensor(2, w1Order);
    shape_t *w1Shape = reserveMemory(sizeof(shape_t));
    setShape(w1Shape, w1Dims, 2, w1Order);
    tensor_t *w1Param = initTensor(w1Shape, quantizationInitFloat(), NULL);
    tensorFillFromFloatBuffer(w1Param, (float[]){0.f, 1.f, 2.f}, 3);
    tensor_t *w1Grad = gradInitFloat(w1Param, NULL);
    tensorFillFromFloatBuffer(w1Grad, (float[]){0.f, 0.f, 0.f}, 3);
    parameter_t *weights1 = parameterInit(w1Param, w1Grad);

    size_t *b1Dims = reserveMemory(1 * sizeof(size_t));
    b1Dims[0] = 1;
    size_t *b1Order = reserveMemory(1 * sizeof(size_t));
    setOrderOfDimsForNewTensor(1, b1Order);
    shape_t *b1Shape = reserveMemory(sizeof(shape_t));
    setShape(b1Shape, b1Dims, 1, b1Order);
    tensor_t *b1Param = initTensor(b1Shape, quantizationInitFloat(), NULL);
    tensorFillFromFloatBuffer(b1Param, (float[]){0.f}, 1);
    tensor_t *b1Grad = gradInitFloat(b1Param, NULL);
    tensorFillFromFloatBuffer(b1Grad, (float[]){0.f}, 1);
    parameter_t *bias1 = parameterInit(b1Param, b1Grad);

    layerQuant_t lq;
    layerQuantInitUniform(&lq, layerQ);
    layer_t *linear0 = buildBorrowedLinearLayer(weights0, bias0, layerQ);
    layer_t *relu0 = reluLayerInit(&lq);
    layer_t *linear1 = buildBorrowedLinearLayer(weights1, bias1, layerQ);

    layer_t *model[] = {linear0, relu0, linear1};
    size_t sizeModel = sizeof(model) / sizeof(model[0]);
    float lr = 0.1f;
    float momentumFactor = 0.9f;
    float weightDecay = 0.5f;

    quantization_t *momentumQ = quantizationInitFloat();
    optimizer_t *optim =
        sgdMCreateOptim(lr, momentumFactor, weightDecay, &MODEL_CHAIN(model, sizeModel), momentumQ,
                        (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});
    sgd_t *sgd = optim->impl->sgd;

    linearConfig_t *linear0Conf = linear0->config->linear;
    linearConfig_t *linear1Conf = linear1->config->linear;

    /* CAPTURE before frees. */
    float capturedLr = sgd->learningRate;
    float capturedMomentum = sgd->momentumFactor;
    float capturedWeightDecay = sgd->weightDecay;
    size_t capturedSizeStates = optim->sizeStates;

    parameter_t *capturedL0Weights = linear0Conf->weights;
    parameter_t *capturedL0Bias = linear0Conf->bias;
    parameter_t *capturedL1Weights = linear1Conf->weights;
    parameter_t *capturedL1Bias = linear1Conf->bias;
    parameter_t *capturedOptimP0 = optim->parameter[0];
    parameter_t *capturedOptimP1 = optim->parameter[1];
    parameter_t *capturedOptimP2 = optim->parameter[2];
    parameter_t *capturedOptimP3 = optim->parameter[3];

    size_t l0WeightsN = calcNumberOfElementsByParameter(linear0Conf->weights);
    size_t l0BiasN = calcNumberOfElementsByParameter(linear0Conf->bias);
    size_t l1WeightsN = calcNumberOfElementsByParameter(linear1Conf->weights);
    size_t l1BiasN = calcNumberOfElementsByParameter(linear1Conf->bias);

    /* l0WeightsN=3, l0BiasN=1, l1WeightsN=3, l1BiasN=1 (per shape semantics above). */
    float capturedL0WGrad[3];
    float capturedL0WState[3];
    for (size_t i = 0; i < l0WeightsN; i++) {
        capturedL0WGrad[i] = ((float *)linear0Conf->weights->grad->data)[i];
        capturedL0WState[i] = ((float *)optim->states[0]->stateBuffers[0]->data)[i];
    }

    float capturedL0BGrad[1];
    float capturedL0BState[1];
    for (size_t i = 0; i < l0BiasN; i++) {
        capturedL0BGrad[i] = ((float *)linear0Conf->bias->grad->data)[i];
        capturedL0BState[i] = ((float *)optim->states[1]->stateBuffers[0]->data)[i];
    }

    float capturedL1WGrad[3];
    float capturedL1WState[3];
    for (size_t i = 0; i < l1WeightsN; i++) {
        capturedL1WGrad[i] = ((float *)linear1Conf->weights->grad->data)[i];
        capturedL1WState[i] = ((float *)optim->states[2]->stateBuffers[0]->data)[i];
    }

    float capturedL1BGrad[1];
    float capturedL1BState[1];
    for (size_t i = 0; i < l1BiasN; i++) {
        capturedL1BGrad[i] = ((float *)linear1Conf->bias->grad->data)[i];
        capturedL1BState[i] = ((float *)optim->states[3]->stateBuffers[0]->data)[i];
    }

    /* FREE in reverse-init order: the optimizer first, then the layers that own the parameters. */
    freeOptim(optim);
    freeLinearLayer(linear1);
    freeReluLayer(relu0);
    freeLinearLayer(linear0);
    freeQuantization(momentumQ);
    freeQuantization(layerQ);

    /* ASSERT. */
    TEST_ASSERT_EQUAL_FLOAT(lr, capturedLr);
    TEST_ASSERT_EQUAL_FLOAT(momentumFactor, capturedMomentum);
    TEST_ASSERT_EQUAL_FLOAT(weightDecay, capturedWeightDecay);
    TEST_ASSERT_EQUAL_size_t(4, capturedSizeStates);

    TEST_ASSERT_EQUAL_PTR(capturedL0Weights, capturedOptimP0);
    TEST_ASSERT_EQUAL_PTR(capturedL0Bias, capturedOptimP1);
    TEST_ASSERT_EQUAL_PTR(capturedL1Weights, capturedOptimP2);
    TEST_ASSERT_EQUAL_PTR(capturedL1Bias, capturedOptimP3);

    TEST_ASSERT_EQUAL_FLOAT_ARRAY(capturedL0WGrad, capturedL0WState, l0WeightsN);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(capturedL0BGrad, capturedL0BState, l0BiasN);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(capturedL1WGrad, capturedL1WState, l1WeightsN);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(capturedL1BGrad, capturedL1BState, l1BiasN);
}

void testSGDStep() {
    quantization_t *layerQ = quantizationInitFloat();

    /* weights (heap shape, FLOAT32, dims {3, 1}, ndims=1 -> 3 elements). */
    size_t *wDims = reserveMemory(1 * sizeof(size_t));
    wDims[0] = 3;
    size_t *wOrder = reserveMemory(1 * sizeof(size_t));
    setOrderOfDimsForNewTensor(1, wOrder);
    shape_t *wShape = reserveMemory(sizeof(shape_t));
    setShape(wShape, wDims, 1, wOrder);
    tensor_t *weightParam = initTensor(wShape, quantizationInitFloat(), NULL);
    tensorFillFromFloatBuffer(weightParam, (float[]){1.f, 2.f, -3.f}, 3);
    tensor_t *weightGrad = gradInitFloat(weightParam, NULL);
    /* Bug 2 fix: populate the heap-allocated grad buffer rather than
     * overwriting weightGrad->data with a stack pointer (which would leak
     * the heap buffer and make freeTensor UB on the dangling stack ptr). */
    tensorFillFromFloatBuffer(weightGrad, (float[]){1.f, -1.f, 2.f}, 3);
    parameter_t *weights = parameterInit(weightParam, weightGrad);

    /* bias (heap shape, FLOAT32, dims {2, 1}, ndims=1 -> 2 elements). */
    size_t *bDims = reserveMemory(1 * sizeof(size_t));
    bDims[0] = 2;
    size_t *bOrder = reserveMemory(1 * sizeof(size_t));
    setOrderOfDimsForNewTensor(1, bOrder);
    shape_t *bShape = reserveMemory(sizeof(shape_t));
    setShape(bShape, bDims, 1, bOrder);
    tensor_t *biasParam = initTensor(bShape, quantizationInitFloat(), NULL);
    tensorFillFromFloatBuffer(biasParam, (float[]){-1.f, 3.f}, 2);
    tensor_t *biasGrad = gradInitFloat(biasParam, NULL);
    tensorFillFromFloatBuffer(biasGrad, (float[]){1.f, 3.f}, 2);
    parameter_t *bias = parameterInit(biasParam, biasGrad);

    layer_t *linear = buildBorrowedLinearLayer(weights, bias, layerQ);

    layer_t *model[] = {linear};
    size_t modelSize = 1;
    float lr = 0.1f;
    float momentumFactor = 0.9f;
    float weightDecay = 0.01f;

    quantization_t *momentumQ = quantizationInitFloat();
    optimizer_t *sgd =
        sgdMCreateOptim(lr, momentumFactor, weightDecay, &MODEL_CHAIN(model, modelSize), momentumQ,
                        (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});

    optimizerFunctions_t sgdFns = optimizerFunctions[sgd->type];
    sgdFns.step(sgd, NULL);

    /* CAPTURE first-step values before second step. */
    float capturedWAfterStep1[3];
    for (size_t i = 0; i < 3; i++) {
        capturedWAfterStep1[i] = ((float *)linear->config->linear->weights->param->data)[i];
    }
    float capturedBAfterStep1[2];
    for (size_t i = 0; i < 2; i++) {
        capturedBAfterStep1[i] = ((float *)linear->config->linear->bias->param->data)[i];
    }

    sgdFns.step(sgd, NULL);

    /* CAPTURE second-step values before frees. */
    float capturedWAfterStep2[3];
    for (size_t i = 0; i < 3; i++) {
        capturedWAfterStep2[i] = ((float *)linear->config->linear->weights->param->data)[i];
    }
    float capturedBAfterStep2[2];
    for (size_t i = 0; i < 2; i++) {
        capturedBAfterStep2[i] = ((float *)linear->config->linear->bias->param->data)[i];
    }

    freeOptim(sgd);
    freeLinearLayer(linear);
    freeQuantization(momentumQ);
    freeQuantization(layerQ);

    /* ASSERT. */
    float wPExpected[] = {0.899f, 2.098f, -3.197f};
    float bPExpected[] = {-1.099f, 2.697f};
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(wPExpected, capturedWAfterStep1, 3);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(bPExpected, capturedBAfterStep1, 2);

    float wPExpected2[] = {0.707201f, 2.284102f, -3.571103f};
    float bPExpected2[] = {-1.287001f, 2.121603f};
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(wPExpected2, capturedWAfterStep2, 3);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(bPExpected2, capturedBAfterStep2, 2);
}

void testSGDZeroGrad() {
    quantization_t *layerQ = quantizationInitFloat();

    /* weights (heap shape, FLOAT32, dims {3, 1}, ndims=2 -> 3 elements). */
    size_t *wDims = reserveMemory(2 * sizeof(size_t));
    wDims[0] = 3;
    wDims[1] = 1;
    size_t *wOrder = reserveMemory(2 * sizeof(size_t));
    setOrderOfDimsForNewTensor(2, wOrder);
    shape_t *wShape = reserveMemory(sizeof(shape_t));
    setShape(wShape, wDims, 2, wOrder);
    tensor_t *weightParam = initTensor(wShape, quantizationInitFloat(), NULL);
    tensorFillFromFloatBuffer(weightParam, (float[]){1.f, 2.f, -3.f}, 3);
    tensor_t *weightGrad = gradInitFloat(weightParam, NULL);
    /* Bug 2 fix: same as testSGDStep. */
    tensorFillFromFloatBuffer(weightGrad, (float[]){1.f, -1.f, 2.f}, 3);
    parameter_t *weights = parameterInit(weightParam, weightGrad);

    /* bias (heap shape, FLOAT32, dims {2, 1}, ndims=2 -> 2 elements). */
    size_t *bDims = reserveMemory(2 * sizeof(size_t));
    bDims[0] = 2;
    bDims[1] = 1;
    size_t *bOrder = reserveMemory(2 * sizeof(size_t));
    setOrderOfDimsForNewTensor(2, bOrder);
    shape_t *bShape = reserveMemory(sizeof(shape_t));
    setShape(bShape, bDims, 2, bOrder);
    tensor_t *biasParam = initTensor(bShape, quantizationInitFloat(), NULL);
    tensorFillFromFloatBuffer(biasParam, (float[]){-1.f, 3.f}, 2);
    /* Bug 3 fix: gradInitFloat must take biasParam (not weightParam) so the
     * grad's shape matches bias (2 elements), not weight (3 elements). */
    tensor_t *biasGrad = gradInitFloat(biasParam, NULL);
    tensorFillFromFloatBuffer(biasGrad, (float[]){1.f, 3.f}, 2);
    parameter_t *bias = parameterInit(biasParam, biasGrad);

    layer_t *linear = buildBorrowedLinearLayer(weights, bias, layerQ);

    layer_t *model[] = {linear};
    size_t modelSize = 1;
    float lr = 0.1f;
    float momentumFactor = 0.9f;
    float weightDecay = 0.01f;

    quantization_t *momentumQ = quantizationInitFloat();
    optimizer_t *sgd =
        sgdMCreateOptim(lr, momentumFactor, weightDecay, &MODEL_CHAIN(model, modelSize), momentumQ,
                        (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});

    optimizerZeroGrad(sgd);

    /* CAPTURE before frees. */
    float capturedWGrad[3];
    for (size_t i = 0; i < 3; i++) {
        capturedWGrad[i] = ((float *)weights->grad->data)[i];
    }
    float capturedBGrad[2];
    for (size_t i = 0; i < 2; i++) {
        capturedBGrad[i] = ((float *)bias->grad->data)[i];
    }

    freeOptim(sgd);
    freeLinearLayer(linear);
    freeQuantization(momentumQ);
    freeQuantization(layerQ);

    /* ASSERT. */
    float wGradExpected[] = {0.f, 0.f, 0.f};
    float bGradExpected[] = {0.f, 0.f};
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(wGradExpected, capturedWGrad, 3);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(bGradExpected, capturedBGrad, 2);
}

void testSgdZeroGradOnSymInt32GradZeroesMantissasAndResetsScale(void) {
    /* PR1c: default grads are FLOAT32; SYM via knob. weightGradStorage/
     * biasGradStorage opt this layer's grads back into SYM_INT32 so this test
     * keeps exercising the SYM zero+scale-reset path it's named for. */
    quantization_t *fwd = quantizationInitFloat();
    quantization_t *bwd = quantizationInitSymInt32(HALF_AWAY);
    layerQuant_t lq = {.forwardMath = arithmeticFromQuantization(fwd),
                       .weightGradMath = arithmeticFromQuantization(bwd),
                       .biasGradMath = arithmeticFromQuantization(bwd),
                       .propLossMath = arithmeticFromQuantization(bwd),
                       .outputQ = fwd,
                       .propLossQ = bwd,
                       .weightStorage = fwd,
                       .biasStorage = fwd,
                       .weightGradStorage = bwd,
                       .biasGradStorage = bwd,
                       .weightGradAccMode = OUT_ACC_DYNAMIC_RESCALE,
                       .biasGradAccMode = OUT_ACC_DYNAMIC_RESCALE};
    const rngKey_t initKey = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    layer_t *layer = linearLayerInit(
        &(linearInit_t){
            .inFeatures = 3, .outFeatures = 2, .bias = BIAS_TRUE, .weightInit.key = &initKey},
        &lq);

    tensor_t *wGrad = layer->config->linear->weights->grad;
    TEST_ASSERT_EQUAL_INT(SYM_INT32, wGrad->quantization->type); /* guard */

    /* Pre-load non-zero mantissas and a non-1.0 scale to prove the reset. */
    size_t nW = calcNumberOfElementsByTensor(wGrad);
    for (size_t i = 0; i < nW; i++) {
        ((int32_t *)wGrad->data)[i] = 123 + (int32_t)i;
    }
    ((symInt32QConfig_t *)wGrad->quantization->qConfig)->scale =
        odtScaleFromFloat(0.07f, ODT_SCALE_NEAREST);

    layer_t *model[] = {layer};
    quantization_t *momentumQ = quantizationInitFloat();
    optimizer_t *optim =
        sgdMCreateOptim(0.1f, 0.9f, 0.0f, &MODEL_CHAIN(model, 1), momentumQ,
                        (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});

    optimizerZeroGrad(optim);

    /* CAPTURE post-zero state. */
    int allZero = 1;
    for (size_t i = 0; i < nW; i++) {
        if (((int32_t *)wGrad->data)[i] != 0) {
            allZero = 0;
        }
    }
    float scaleAfterZero =
        odtScaleToFloat(((symInt32QConfig_t *)wGrad->quantization->qConfig)->scale);

    /* Prove subsequent accumulation works: load a fresh int mantissa. */
    ((int32_t *)wGrad->data)[0] = 5;
    int accumWorks = (((int32_t *)wGrad->data)[0] == 5);

    freeOptim(optim);
    freeLinearLayer(layer);
    freeQuantization(momentumQ);
    freeQuantization(bwd);
    freeQuantization(fwd);

    TEST_ASSERT_TRUE_MESSAGE(allZero, "optimizerZeroGrad must zero SYM_INT32 grad mantissas");
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, 1.0f, scaleAfterZero);
    TEST_ASSERT_TRUE(accumWorks);
}

void testSgdZeroGradBfpResetsExponentsToZeroState(void) {
    /* BFP twin of testSgdZeroGradOnSymInt32GradZeroesMantissasAndResetsScale
     * above (BFP epic PR3 Task 6): byte-zero alone is not VALUE-zero for BFP
     * -- a stale exponent left over from the previous step's accumulate
     * would be misread by the next FixedGrid accumulate as an already-
     * gridded tensor (phase A tests codes-only). The zeroGrad BFP arm must
     * reset every packed mantissa byte to 0 AND every exponent to bias
     * (127 for e=8). */
    quantization_t *fwd = quantizationInitFloat();
    quantization_t *bwd = quantizationInitBfp(8, 8, HALF_AWAY);
    layerQuant_t lq = {.forwardMath = arithmeticFromQuantization(fwd),
                       .weightGradMath = arithmeticFromQuantization(bwd),
                       .biasGradMath = arithmeticFromQuantization(bwd),
                       .propLossMath = arithmeticFromQuantization(bwd),
                       .outputQ = fwd,
                       .propLossQ = bwd,
                       .weightStorage = fwd,
                       .biasStorage = fwd,
                       .weightGradStorage = bwd,
                       .biasGradStorage = bwd,
                       .weightGradAccMode = OUT_ACC_DYNAMIC_RESCALE,
                       .biasGradAccMode = OUT_ACC_DYNAMIC_RESCALE};
    const rngKey_t initKey = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    layer_t *layer = linearLayerInit(
        &(linearInit_t){
            .inFeatures = 3, .outFeatures = 2, .bias = BIAS_TRUE, .weightInit.key = &initKey},
        &lq);

    tensor_t *wGrad = layer->config->linear->weights->grad;
    TEST_ASSERT_EQUAL_INT(BFP, wGrad->quantization->type); /* guard */

    /* Pre-load non-zero mantissa bytes and a non-bias exponent to prove the
     * reset (mantissaBits=8 -> exactly 1 byte/element, N=6). */
    size_t nW = calcNumberOfElementsByTensor(wGrad);
    for (size_t i = 0; i < nW; i++) {
        wGrad->data[i] = (uint8_t)(0x40 + i);
    }
    ((bfpQConfig_t *)wGrad->quantization->qConfig)->exponents[0] = 200;

    layer_t *model[] = {layer};
    quantization_t *momentumQ = quantizationInitFloat();
    optimizer_t *optim =
        sgdMCreateOptim(0.1f, 0.9f, 0.0f, &MODEL_CHAIN(model, 1), momentumQ,
                        (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});

    optimizerZeroGrad(optim);

    /* CAPTURE post-zero state. */
    int allZero = 1;
    for (size_t i = 0; i < nW; i++) {
        if (wGrad->data[i] != 0) {
            allZero = 0;
        }
    }
    uint8_t exponentAfterZero = ((bfpQConfig_t *)wGrad->quantization->qConfig)->exponents[0];

    /* Prove subsequent accumulation works: load a fresh mantissa byte. */
    wGrad->data[0] = 5;
    int accumWorks = (wGrad->data[0] == 5);

    freeOptim(optim);
    freeLinearLayer(layer);
    freeQuantization(momentumQ);
    freeQuantization(bwd);
    freeQuantization(fwd);

    TEST_ASSERT_TRUE_MESSAGE(allZero, "optimizerZeroGrad must zero BFP grad mantissa bytes");
    TEST_ASSERT_EQUAL_UINT8(127, exponentAfterZero);
    TEST_ASSERT_TRUE(accumWorks);
}

/* TDD RED for #277 Task 2: momentum state must carry its OWN quantization
 * config, decoupled from the parameter's dtype. Before this change,
 * sgdMCreateOptim built each state via getTensorLike(param->param), so a
 * SYM_INT32 weight/bias produced a SYM_INT32 momentum accumulator -- this
 * pins a FLOAT32 momentumQuant against a SYM_INT32 param and asserts the
 * state buffer lands FLOAT32 regardless. */
void testSgdMCreateOptimMomentumStateIsFloatIndependentOfSymInt32ParamDtype(void) {
    quantization_t *symQ = quantizationInitSymInt32(HALF_AWAY);

    /* weights: SYM_INT32 param + SYM_INT32 grad, shape [2, 3]. */
    size_t *wDims = reserveMemory(2 * sizeof(size_t));
    wDims[0] = 2;
    wDims[1] = 3;
    size_t *wOrder = reserveMemory(2 * sizeof(size_t));
    setOrderOfDimsForNewTensor(2, wOrder);
    shape_t *wShape = reserveMemory(sizeof(shape_t));
    setShape(wShape, wDims, 2, wOrder);
    tensor_t *wParam = initTensor(wShape, quantizationInitSymInt32(HALF_AWAY), NULL);
    tensorFillFromFloatBuffer(wParam, (float[]){0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, 6);
    tensor_t *wGrad = gradInitSymInt32(wParam, HALF_AWAY, NULL);
    parameter_t *weights = parameterInit(wParam, wGrad);

    /* bias: SYM_INT32 param + SYM_INT32 grad, shape [2]. */
    size_t *bDims = reserveMemory(1 * sizeof(size_t));
    bDims[0] = 2;
    size_t *bOrder = reserveMemory(1 * sizeof(size_t));
    setOrderOfDimsForNewTensor(1, bOrder);
    shape_t *bShape = reserveMemory(sizeof(shape_t));
    setShape(bShape, bDims, 1, bOrder);
    tensor_t *bParam = initTensor(bShape, quantizationInitSymInt32(HALF_AWAY), NULL);
    tensorFillFromFloatBuffer(bParam, (float[]){0.f, 0.f}, 2);
    tensor_t *bGrad = gradInitSymInt32(bParam, HALF_AWAY, NULL);
    parameter_t *bias = parameterInit(bParam, bGrad);

    layer_t *layer = buildBorrowedLinearLayer(weights, bias, symQ);
    layer_t *model[1] = {layer};

    quantization_t *momentumQ = quantizationInitFloat();
    optimizer_t *optim =
        sgdMCreateOptim(0.1f, 0.9f, 0.0f, &MODEL_CHAIN(model, 1), momentumQ,
                        (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});

    /* CAPTURE before frees. */
    qtype_t capturedWeightParamType =
        weights->param->quantization->type; /* guard: stays SYM_INT32 */
    qtype_t capturedBiasParamType = bias->param->quantization->type;
    qtype_t capturedWeightStateType = optim->states[0]->stateBuffers[0]->quantization->type;
    qtype_t capturedBiasStateType = optim->states[1]->stateBuffers[0]->quantization->type;

    freeOptim(optim);
    freeLinearLayer(layer);
    freeQuantization(momentumQ);
    freeQuantization(symQ);

    TEST_ASSERT_EQUAL_INT(SYM_INT32, capturedWeightParamType);
    TEST_ASSERT_EQUAL_INT(SYM_INT32, capturedBiasParamType);
    TEST_ASSERT_EQUAL_INT(FLOAT32, capturedWeightStateType);
    TEST_ASSERT_EQUAL_INT(FLOAT32, capturedBiasStateType);
}

void testSgdMCreateOptimRegistersLayerNormGammaAndBeta(void) {
    /* Build gamma parameter: shape [3], FLOAT32. */
    size_t *gDims = reserveMemory(1 * sizeof(size_t));
    gDims[0] = 3;
    size_t *gOrder = reserveMemory(1 * sizeof(size_t));
    setOrderOfDimsForNewTensor(1, gOrder);
    shape_t *gShape = reserveMemory(sizeof(shape_t));
    setShape(gShape, gDims, 1, gOrder);
    tensor_t *gParam = initTensor(gShape, quantizationInitFloat(), NULL);
    tensorFillFromFloatBuffer(gParam, (float[]){1.f, 1.f, 1.f}, 3);
    tensor_t *gGrad = gradInitFloat(gParam, NULL);
    tensorFillFromFloatBuffer(gGrad, (float[]){0.f, 0.f, 0.f}, 3);
    parameter_t *gamma = parameterInit(gParam, gGrad);

    /* Build beta parameter: shape [3], FLOAT32. */
    size_t *bDims = reserveMemory(1 * sizeof(size_t));
    bDims[0] = 3;
    size_t *bOrder = reserveMemory(1 * sizeof(size_t));
    setOrderOfDimsForNewTensor(1, bOrder);
    shape_t *bShape = reserveMemory(sizeof(shape_t));
    setShape(bShape, bDims, 1, bOrder);
    tensor_t *bParam = initTensor(bShape, quantizationInitFloat(), NULL);
    tensorFillFromFloatBuffer(bParam, (float[]){0.f, 0.f, 0.f}, 3);
    tensor_t *bGrad = gradInitFloat(bParam, NULL);
    tensorFillFromFloatBuffer(bGrad, (float[]){0.f, 0.f, 0.f}, 3);
    parameter_t *beta = parameterInit(bParam, bGrad);

    /* Build LayerNorm config + layer. */
    quantization_t *fq = quantizationInitFloat();
    quantization_t *bq = quantizationInitFloat();

    size_t *normShape = reserveMemory(sizeof(size_t));
    normShape[0] = 3;

    layerNormConfig_t *lnCfg = reserveMemory(sizeof(layerNormConfig_t));
    initLayerNormConfig(lnCfg, gamma, beta, normShape, 1, 1e-5f, fq, bq);

    layerConfig_t *lcfg = reserveMemory(sizeof(layerConfig_t));
    lcfg->layerNorm = lnCfg;

    layer_t *lnLayer = reserveMemory(sizeof(layer_t));
    lnLayer->type = LAYERNORM;
    lnLayer->config = lcfg;

    layer_t *model[] = {lnLayer};
    size_t sizeModel = 1;
    float lr = 0.1f;
    float momentumFactor = 0.9f;
    float weightDecay = 0.0f;

    quantization_t *momentumQ = quantizationInitFloat();
    optimizer_t *optim =
        sgdMCreateOptim(lr, momentumFactor, weightDecay, &MODEL_CHAIN(model, sizeModel), momentumQ,
                        (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});

    /* CAPTURE before frees. */
    size_t capturedSizeStates = optim->sizeStates;
    parameter_t *capturedP0 = optim->parameter[0];
    parameter_t *capturedP1 = optim->parameter[1];

    size_t gammaN = calcNumberOfElementsByParameter(lnCfg->gamma);
    size_t betaN = calcNumberOfElementsByParameter(lnCfg->beta);

    size_t capturedGammaStateN = calcNumberOfElementsByTensor(optim->states[0]->stateBuffers[0]);
    size_t capturedBetaStateN = calcNumberOfElementsByTensor(optim->states[1]->stateBuffers[0]);

    freeOptim(optim);
    freeLayerNormLayer(lnLayer);
    freeQuantization(momentumQ);
    freeQuantization(bq);
    freeQuantization(fq);

    /* ASSERT. */
    TEST_ASSERT_EQUAL_size_t(2, capturedSizeStates);
    TEST_ASSERT_EQUAL_PTR(gamma, capturedP0);
    TEST_ASSERT_EQUAL_PTR(beta, capturedP1);
    TEST_ASSERT_EQUAL_size_t(gammaN, capturedGammaStateN);
    TEST_ASSERT_EQUAL_size_t(betaN, capturedBetaStateN);
}

void testLayerNormContributesTwoOptimizerStates(void) {
    /* forEachTrainableParameter checks layerIsFrozen(layer) first, which for
     * LAYERNORM dereferences layer->config->layerNorm->frozen, so a bare
     * .config = NULL fixture would crash. A stack-local layerNormConfig_t with
     * frozen left at its zero-init default (false, the trainable case) keeps
     * this a minimal, config-only fixture. */
    layerNormConfig_t lnCfg = {0};
    layerConfig_t lcfg = {.layerNorm = &lnCfg};
    layer_t layer = {.type = LAYERNORM, .config = &lcfg};
    layer_t *model[] = {&layer};
    size_t sizeModel = 1;

    size_t nStates = calcTotalNumberOfStates(&MODEL_CHAIN(model, sizeModel));

    TEST_ASSERT_EQUAL_size_t(2, nStates);
}

void testSgdStepSymInt32DoesNotRoundTripGrad(void) {
    /* Manual SYM param+grad (low-level path — heap shape per file convention). */
    size_t *pDims = reserveMemory(1 * sizeof(size_t));
    pDims[0] = 3;
    size_t *pOrder = reserveMemory(1 * sizeof(size_t));
    setOrderOfDimsForNewTensor(1, pOrder);
    shape_t *pShape = reserveMemory(sizeof(shape_t));
    setShape(pShape, pDims, 1, pOrder);
    tensor_t *p = initTensor(pShape, quantizationInitSymInt32(HALF_AWAY), NULL);
    tensorFillFromFloatBuffer(p, (float[]){0.1f, -0.2f, 0.3f}, 3);
    tensor_t *g = gradInitSymInt32(p, HALF_AWAY, NULL);
    parameter_t *param = parameterInit(p, g);

    /* Pre-load known grad mantissas + a non-1.0 scale. */
    ((int32_t *)g->data)[0] = 10;
    ((int32_t *)g->data)[1] = -20;
    ((int32_t *)g->data)[2] = 30;
    ((symInt32QConfig_t *)g->quantization->qConfig)->scale = odtTestScale(0.046875f); /* 3 * 2^-6 */

    /* Minimal stack optimizer around one parameter; hand-assembled momentum==0
     * optimizer; SYM_INT32 param. sgdStepM's unified momentum==0 fast path reads only
     * impl/sizeStates/parameter (+ sgd learningRate/weightDecay). */
    sgd_t sgd;
    sgdInit(&sgd, 0.1f, 0.0f, 0.0f,
            (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});
    parameter_t *params[1] = {param};
    optimImpl_t impl;
    impl.sgd = &sgd;
    optimizer_t optim = {0};
    optim.parameter = params;
    optim.states = NULL;
    optim.sizeStates = 1;
    optim.impl = &impl;
    optim.writeBackRounding =
        HALF_AWAY; /* hand-built: field is otherwise uninitialized stack (#279) */

    sgdStepM(&optim, NULL);

    /* CAPTURE -> free -> assert: grad mantissas + scale must be untouched. */
    int32_t m0 = ((int32_t *)g->data)[0];
    int32_t m1 = ((int32_t *)g->data)[1];
    int32_t m2 = ((int32_t *)g->data)[2];
    float gScale = odtScaleToFloat(((symInt32QConfig_t *)g->quantization->qConfig)->scale);

    freeParameter(param);

    TEST_ASSERT_EQUAL_INT(10, m0);
    TEST_ASSERT_EQUAL_INT(-20, m1);
    TEST_ASSERT_EQUAL_INT(30, m2);
    TEST_ASSERT_FLOAT_WITHIN(1e-9f, 0.046875f, gScale);
}

void testSgdStepMMomentumZeroIgnoresStatesAndUpdatesParam(void) {
    /* #308 contract: momentumFactor == 0 makes the momentum state
     * semantically nonexistent -- sgdStepM must not touch optim->states
     * (explicitly NULL here; the factory allocates none in this mode) and
     * must apply the plain update param -= lr*(grad + wd*param) in a single
     * op. RED before the fast path: sgdStepM unconditionally derefs
     * optim->states[i] -> NULL-deref crash. */
    size_t *pDims = reserveMemory(1 * sizeof(size_t));
    pDims[0] = 2;
    size_t *pOrder = reserveMemory(1 * sizeof(size_t));
    setOrderOfDimsForNewTensor(1, pOrder);
    shape_t *pShape = reserveMemory(sizeof(shape_t));
    setShape(pShape, pDims, 1, pOrder);
    tensor_t *p = initTensor(pShape, quantizationInitFloat(), NULL);
    tensorFillFromFloatBuffer(p, (float[]){1.f, -2.f}, 2);
    tensor_t *g = gradInitFloat(p, NULL);
    tensorFillFromFloatBuffer(g, (float[]){0.5f, 0.25f}, 2);
    parameter_t *param = parameterInit(p, g);

    sgd_t sgd;
    sgdInit(&sgd, 0.1f, 0.0f, 0.5f,
            (arithmetic_t){.type = ARITH_FLOAT32,
                           .roundingMode = HALF_AWAY}); /* lr=0.1, momentum=0, wd=0.5 */
    parameter_t *params[1] = {param};
    optimImpl_t impl;
    impl.sgd = &sgd;
    optimizer_t optim = {0};
    optim.parameter = params;
    optim.states = NULL; /* the #308 contract under test */
    optim.sizeStates = 1;
    optim.impl = &impl;
    optim.writeBackRounding =
        HALF_AWAY; /* hand-built: field is otherwise uninitialized stack (#279) */

    sgdStepM(&optim, NULL);

    /* CAPTURE -> free -> assert (file convention). */
    float p0 = ((float *)p->data)[0];
    float p1 = ((float *)p->data)[1];
    freeParameter(param);

    /* param -= lr*(grad + wd*param):
     * p0: 1.0  - 0.1*(0.5  + 0.5*1.0)  = 1.0 - 0.1*1.0    = 0.9
     * p1: -2.0 - 0.1*(0.25 + 0.5*-2.0) = -2.0 - 0.1*-0.75 = -1.925 */
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, 0.9f, p0);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, -1.925f, p1);
}

void testSgdZeroGradAsymSubByteZeroesAllPackedBytes(void) {
    /* ASYM qBits=3, N=10 grad -> packed ceil(30/8) = 4 bytes. Pre-fix sizing
     * (size_t division inside ceil()) truncated to 3, leaving stale grad bits in
     * the last packed byte. Mutation guard: reverting to the old formula leaves
     * byte 3 == 0xFF -> RED. */
    size_t *pDims = reserveMemory(2 * sizeof(size_t));
    pDims[0] = 2;
    pDims[1] = 5;
    size_t *pOrder = reserveMemory(2 * sizeof(size_t));
    setOrderOfDimsForNewTensor(2, pOrder);
    shape_t *pShape = reserveMemory(sizeof(shape_t));
    setShape(pShape, pDims, 2, pOrder);
    tensor_t *p = initTensor(pShape, quantizationInitFloat(), NULL);
    tensorFillFromFloatBuffer(p, (float[]){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, 10);
    tensor_t *g = gradInitAsym(p, 3, HALF_AWAY, NULL);
    parameter_t *param = parameterInit(p, g);
    memset(g->data, 0xFF, 4); /* poison all packed grad bytes */
    /* Poison the config too (PR3): byte-zero alone is not
     * VALUE-zero for ASYM (code 0 decodes to -zeroPoint*scale, PR4 code
     * domain) — the config
     * reset asserted below is the fix for the PR2 watch-list item. */
    asymQConfig_t *gAsymQ = g->quantization->qConfig;
    gAsymQ->scales[0] = odtScaleFromFloat(0.42f, ODT_SCALE_NEAREST);
    gAsymQ->zeroPoints[0] = 5;

    /* Hand-built optimizer: sgdMCreateOptim rejects sub-byte grad storage until
     * PR3, but optimizerZeroGrad reads only sizeStates/parameter — this characterizes
     * the primitive PR3 will rely on. */
    sgd_t sgd;
    sgdInit(&sgd, 0.1f, 0.0f, 0.0f,
            (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});
    parameter_t *params[1] = {param};
    optimImpl_t impl;
    impl.sgd = &sgd;
    optimizer_t optim = {0};
    optim.parameter = params;
    optim.sizeStates = 1;
    optim.impl = &impl;
    optim.writeBackRounding =
        HALF_AWAY; /* hand-built: field is otherwise uninitialized stack (#279) */

    optimizerZeroGrad(&optim);

    /* CAPTURE -> free -> assert (file convention). */
    uint8_t b0 = g->data[0];
    uint8_t b1 = g->data[1];
    uint8_t b2 = g->data[2];
    uint8_t b3 = g->data[3];
    float scaleAfter = odtScaleToFloat(gAsymQ->scales[0]);
    uint16_t zeroPointAfter = gAsymQ->zeroPoints[0];
    freeParameter(param);

    TEST_ASSERT_EQUAL_UINT8(0, b0);
    TEST_ASSERT_EQUAL_UINT8(0, b1);
    TEST_ASSERT_EQUAL_UINT8(0, b2);
    TEST_ASSERT_EQUAL_UINT8(0, b3);
    /* ADDITIVE (PR3): value-zero, not just byte-zero — code 0 must decode to
     * exactly 0.0f, which requires zeroPoint==0 (scale is irrelevant to that
     * particular identity, but reset for hygiene/consistency with SYM/SYM_INT32). */
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, 1.0f, scaleAfter);
    TEST_ASSERT_EQUAL_UINT16(0, zeroPointAfter);
}

void testSgdZeroGradSymSubByteZeroesAllPackedBytesAndResetsScale(void) {
    /* SYM sibling of the ASYM test above (PR3). qBits=3, N=10 grad
     * -> packed ceil(30/8)=4 bytes. SYM's all-zero-mantissa state is already
     * the first-store trigger for accumulateFloatIntoSymTensorFixedGrid, so
     * correctness does not depend on the scale reset — this asserts the
     * hygiene/consistency reset anyway. */
    size_t *pDims = reserveMemory(2 * sizeof(size_t));
    pDims[0] = 2;
    pDims[1] = 5;
    size_t *pOrder = reserveMemory(2 * sizeof(size_t));
    setOrderOfDimsForNewTensor(2, pOrder);
    shape_t *pShape = reserveMemory(sizeof(shape_t));
    setShape(pShape, pDims, 2, pOrder);
    tensor_t *p = initTensor(pShape, quantizationInitFloat(), NULL);
    tensorFillFromFloatBuffer(p, (float[]){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, 10);
    tensor_t *g = gradInitSym(p, 3, HALF_AWAY, NULL);
    parameter_t *param = parameterInit(p, g);
    memset(g->data, 0xFF, 4); /* poison all packed grad bytes */
    symQConfig_t *gSymQ = g->quantization->qConfig;
    gSymQ->scales[0] = odtScaleFromFloat(0.42f, ODT_SCALE_NEAREST); /* poison the scale too */

    sgd_t sgd;
    sgdInit(&sgd, 0.1f, 0.0f, 0.0f,
            (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});
    parameter_t *params[1] = {param};
    optimImpl_t impl;
    impl.sgd = &sgd;
    optimizer_t optim = {0};
    optim.parameter = params;
    optim.sizeStates = 1;
    optim.impl = &impl;
    optim.writeBackRounding =
        HALF_AWAY; /* hand-built: field is otherwise uninitialized stack (#279) */

    optimizerZeroGrad(&optim);

    /* CAPTURE -> free -> assert (file convention). */
    uint8_t b0 = g->data[0];
    uint8_t b1 = g->data[1];
    uint8_t b2 = g->data[2];
    uint8_t b3 = g->data[3];
    float scaleAfter = odtScaleToFloat(gSymQ->scales[0]);
    freeParameter(param);

    TEST_ASSERT_EQUAL_UINT8(0, b0);
    TEST_ASSERT_EQUAL_UINT8(0, b1);
    TEST_ASSERT_EQUAL_UINT8(0, b2);
    TEST_ASSERT_EQUAL_UINT8(0, b3);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, 1.0f, scaleAfter);
}

void testSgdMCreateOptimAdmitsPackedSymGradStorage(void) {
    /* CONTRACT FLIP (second of exactly two sanctioned in this PR. The other is Task 3's ExecuteOp
     * `testAccIntoSubByteTargetAborts` -> `testAccFixedIntoPackedSymDerivesThenCarriesGrid`).
     * This test used to be `testSgdMCreateOptimRejectsSubByteGradStorage`,
     * pinning "packed SYM grad storage aborts optimizer construction". PR3
     * deliberately admits SYM (and ASYM) grads at the optimizer gate, so
     * construction of the exact same fixture must now SUCCEED. The BOOL-grad
     * rejection sibling below takes over this test's former negative-coverage
     * role (BOOL remains unsupported). */
    size_t *wDims = reserveMemory(2 * sizeof(size_t));
    wDims[0] = 2;
    wDims[1] = 3;
    size_t *wOrder = reserveMemory(2 * sizeof(size_t));
    setOrderOfDimsForNewTensor(2, wOrder);
    shape_t *wShape = reserveMemory(sizeof(shape_t));
    setShape(wShape, wDims, 2, wOrder);
    tensor_t *wParam = initTensor(wShape, quantizationInitFloat(), NULL);
    tensorFillFromFloatBuffer(wParam, (float[]){0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, 6);
    tensor_t *wGrad = gradInitSym(wParam, 8, HALF_AWAY, NULL);
    parameter_t *weights = parameterInit(wParam, wGrad);

    size_t *bDims = reserveMemory(1 * sizeof(size_t));
    bDims[0] = 2;
    size_t *bOrder = reserveMemory(1 * sizeof(size_t));
    setOrderOfDimsForNewTensor(1, bOrder);
    shape_t *bShape = reserveMemory(sizeof(shape_t));
    setShape(bShape, bDims, 1, bOrder);
    tensor_t *bParam = initTensor(bShape, quantizationInitFloat(), NULL);
    tensorFillFromFloatBuffer(bParam, (float[]){0.f, 0.f}, 2);
    tensor_t *bGrad = gradInitFloat(bParam, NULL);
    parameter_t *bias = parameterInit(bParam, bGrad);

    quantization_t *fQ = quantizationInitFloat();
    layer_t *layer = buildBorrowedLinearLayer(weights, bias, fQ);
    layer_t *model[1] = {layer};

    quantization_t *momentumQ = quantizationInitFloat();
    optimizer_t *optim =
        sgdMCreateOptim(0.1f, 0.0f, 0.0f, &MODEL_CHAIN(model, 1), momentumQ,
                        (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});

    /* CAPTURE before frees. */
    qtype_t capturedWGradType = weights->grad->quantization->type;
    size_t capturedSizeStates = optim->sizeStates;

    freeOptim(optim);
    freeLinearLayer(layer);
    freeQuantization(momentumQ);
    freeQuantization(fQ);

    TEST_ASSERT_EQUAL_INT(SYM, capturedWGradType);
    TEST_ASSERT_EQUAL_size_t(2, capturedSizeStates);
}

void testSgdMCreateOptimAdmitsBfpGradStorage(void) {
    /* BFP epic PR3 Task 6: twin of testSgdMCreateOptimAdmitsPackedSymGradStorage
     * above -- validateOptimizerGradStorage's accept-list gains per-tensor
     * BFP (#300 axis: grads stay per-tensor-only, gradInit's own carrier gate
     * rejects a grouped template before construction ever reaches here). No
     * gradInitBfp scalar-signature shortcut exists (unlike gradInitSym/
     * gradInitAsym), so the grad tensor is built via gradInit directly. */
    size_t *wDims = reserveMemory(2 * sizeof(size_t));
    wDims[0] = 2;
    wDims[1] = 3;
    size_t *wOrder = reserveMemory(2 * sizeof(size_t));
    setOrderOfDimsForNewTensor(2, wOrder);
    shape_t *wShape = reserveMemory(sizeof(shape_t));
    setShape(wShape, wDims, 2, wOrder);
    tensor_t *wParam = initTensor(wShape, quantizationInitFloat(), NULL);
    tensorFillFromFloatBuffer(wParam, (float[]){0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, 6);
    quantization_t *bfpGradQ = quantizationInitBfp(8, 8, HALF_AWAY);
    tensor_t *wGrad = gradInit(wParam, bfpGradQ, NULL);
    freeQuantization(bfpGradQ); /* gradInit clones via getQLike -- template unused after */
    parameter_t *weights = parameterInit(wParam, wGrad);

    size_t *bDims = reserveMemory(1 * sizeof(size_t));
    bDims[0] = 2;
    size_t *bOrder = reserveMemory(1 * sizeof(size_t));
    setOrderOfDimsForNewTensor(1, bOrder);
    shape_t *bShape = reserveMemory(sizeof(shape_t));
    setShape(bShape, bDims, 1, bOrder);
    tensor_t *bParam = initTensor(bShape, quantizationInitFloat(), NULL);
    tensorFillFromFloatBuffer(bParam, (float[]){0.f, 0.f}, 2);
    tensor_t *bGrad = gradInitFloat(bParam, NULL);
    parameter_t *bias = parameterInit(bParam, bGrad);

    quantization_t *fQ = quantizationInitFloat();
    layer_t *layer = buildBorrowedLinearLayer(weights, bias, fQ);
    layer_t *model[1] = {layer};

    quantization_t *momentumQ = quantizationInitFloat();
    optimizer_t *optim =
        sgdMCreateOptim(0.1f, 0.0f, 0.0f, &MODEL_CHAIN(model, 1), momentumQ,
                        (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});

    /* CAPTURE before frees. */
    qtype_t capturedWGradType = weights->grad->quantization->type;
    size_t capturedSizeStates = optim->sizeStates;

    freeOptim(optim);
    freeLinearLayer(layer);
    freeQuantization(momentumQ);
    freeQuantization(fQ);

    TEST_ASSERT_EQUAL_INT(BFP, capturedWGradType);
    TEST_ASSERT_EQUAL_size_t(2, capturedSizeStates);
}

void testSgdMCreateOptimRejectsBoolGradStorage(void) {
    /* New negative fixture (replaces the flipped test's old rejection role):
     * FLOAT32 weight param whose grad is allocated BOOL — never a legitimate
     * grad dtype (no meaningful gradient value fits one bit). Optimizer
     * construction must abort. Hand-built per the old fixture's pattern
     * (initTensor + explicit quantization, no factory). */
    size_t *wDims = reserveMemory(2 * sizeof(size_t));
    wDims[0] = 2;
    wDims[1] = 3;
    size_t *wOrder = reserveMemory(2 * sizeof(size_t));
    setOrderOfDimsForNewTensor(2, wOrder);
    shape_t *wShape = reserveMemory(sizeof(shape_t));
    setShape(wShape, wDims, 2, wOrder);
    tensor_t *wParam = initTensor(wShape, quantizationInitFloat(), NULL);
    tensorFillFromFloatBuffer(wParam, (float[]){0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, 6);
    tensor_t *wGrad = initTensor(getShapeLike(wParam->shape), quantizationInitBool(), NULL);
    parameter_t *weights = parameterInit(wParam, wGrad);

    size_t *bDims = reserveMemory(1 * sizeof(size_t));
    bDims[0] = 2;
    size_t *bOrder = reserveMemory(1 * sizeof(size_t));
    setOrderOfDimsForNewTensor(1, bOrder);
    shape_t *bShape = reserveMemory(sizeof(shape_t));
    setShape(bShape, bDims, 1, bOrder);
    tensor_t *bParam = initTensor(bShape, quantizationInitFloat(), NULL);
    tensorFillFromFloatBuffer(bParam, (float[]){0.f, 0.f}, 2);
    tensor_t *bGrad = gradInitFloat(bParam, NULL);
    parameter_t *bias = parameterInit(bParam, bGrad);

    quantization_t *fQ = quantizationInitFloat();
    layer_t *layer = buildBorrowedLinearLayer(weights, bias, fQ);
    layer_t *model[1] = {layer};

    quantization_t *momentumQ = quantizationInitFloat();
    ASSERT_EXITS_WITH_FAILURE(
        sgdMCreateOptim(0.1f, 0.0f, 0.0f, &MODEL_CHAIN(model, 1), momentumQ,
                        (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY}));

    /* Teardown (parent continues after the fork-based assert; file convention). */
    freeLinearLayer(layer);
    freeQuantization(momentumQ);
    freeQuantization(fQ);
}

void testSgdMCreateOptimRejectsNullGradSlot(void) {
    /* PR #366 hardening: every factory-collected trainable parameter must
     * carry an allocated grad -- no freeze mechanism exists, and step/zeroGrad
     * dereference grad unconditionally, so a NULL grad in a slot is a
     * mis-built model that would otherwise crash mid-training. Fail fast at
     * create instead of silently skipping the slot (old behavior). */
    size_t *wDims = reserveMemory(2 * sizeof(size_t));
    wDims[0] = 2;
    wDims[1] = 3;
    size_t *wOrder = reserveMemory(2 * sizeof(size_t));
    setOrderOfDimsForNewTensor(2, wOrder);
    shape_t *wShape = reserveMemory(sizeof(shape_t));
    setShape(wShape, wDims, 2, wOrder);
    tensor_t *wParam = initTensor(wShape, quantizationInitFloat(), NULL);
    tensorFillFromFloatBuffer(wParam, (float[]){0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, 6);
    parameter_t *weights = parameterInit(wParam, NULL);

    quantization_t *fQ = quantizationInitFloat();
    layer_t *layer = buildBorrowedLinearLayer(weights, NULL, fQ);
    layer_t *model[1] = {layer};

    quantization_t *momentumQ = quantizationInitFloat();
    ASSERT_EXITS_WITH_FAILURE(
        sgdMCreateOptim(0.1f, 0.0f, 0.0f, &MODEL_CHAIN(model, 1), momentumQ,
                        (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY}));

    /* Teardown (parent continues after the fork-based assert; file convention). */
    freeLinearLayer(layer);
    freeQuantization(momentumQ);
    freeQuantization(fQ);
}

void testSgdMCreateOptimRejectsNonFloat32UpdateMath(void) {
    /* #310: ARITH_SYM_INT32 update arithmetic is not implemented -- the
     * factory must fail fast at creation, not corrupt at step time. Also
     * pins that the factory actually forwards updateMath into sgdInit
     * (a factory that dropped the arg would NOT exit -> RED). */
    quantization_t *layerQ = quantizationInitFloat();

    size_t *wDims = reserveMemory(2 * sizeof(size_t));
    wDims[0] = 1;
    wDims[1] = 2;
    size_t *wOrder = reserveMemory(2 * sizeof(size_t));
    setOrderOfDimsForNewTensor(2, wOrder);
    shape_t *wShape = reserveMemory(sizeof(shape_t));
    setShape(wShape, wDims, 2, wOrder);
    tensor_t *wParam = initTensor(wShape, quantizationInitFloat(), NULL);
    tensorFillFromFloatBuffer(wParam, (float[]){1.f, 2.f}, 2);
    tensor_t *wGrad = gradInitFloat(wParam, NULL);
    parameter_t *weights = parameterInit(wParam, wGrad);
    layer_t *linear = buildBorrowedLinearLayer(weights, NULL, layerQ);
    layer_t *model[] = {linear};
    quantization_t *momentumQ = quantizationInitFloat();

    ASSERT_EXITS_WITH_FAILURE(
        sgdMCreateOptim(0.1f, 0.0f, 0.0f, &MODEL_CHAIN(model, 1), momentumQ,
                        (arithmetic_t){.type = ARITH_SYM_INT32, .roundingMode = HALF_AWAY}));

    freeLinearLayer(linear);
    freeQuantization(momentumQ);
    freeQuantization(layerQ);
}

void testSgdStepMFloatReadsPackedSymGradGeneric(void) {
    /* Packed-SYM grad through the fast path (generic-read guard, PR3 #261).
     * Hand-built optimizer (UnitTestSgd.c:545-556 stack pattern): FLOAT32
     * param, grad = SYM@8 seeded via ONE accumulateFloatIntoSymTensorFixedGrid
     * call. The grad starts fresh (all-zero mantissa from initTensor's
     * zero-fill), so the call triggers first-store grid derivation:
     * scale = CEIL15(absmax(inc)/qMax) (the canonical grid), qMax = 2^(8-1)-1 =
     * 127. inc = {2.0, -1.5, 0.5} -> absmax = 2.0 -> scale = CEIL15(2.0/127),
     * a hair above 2.0/127; codes = round(inc/scale) (unchanged by the CEIL):
     *   2.0  / scale =  126.99          -> code  127
     *  -1.5  / scale =  -95.25          -> code  -95
     *   0.5  / scale =   31.75          -> code   32
     * (no rounding ties: HALF_AWAY only matters at x.5, none of these land
     * on one). momentumFactor=0 routes through the #308 fast path (single op,
     * optim->states untouched): param -= lr*dequant(grad).
     * Mutation: forcing the executeOp prologue to raw-cast the packed SYM bytes
     * instead of dequantizing them (its per-dtype operand conversion) misreads
     * the storage as raw floats -> garbage grad values -> RED. */
    size_t *pDims = reserveMemory(1 * sizeof(size_t));
    pDims[0] = 3;
    size_t *pOrder = reserveMemory(1 * sizeof(size_t));
    setOrderOfDimsForNewTensor(1, pOrder);
    shape_t *pShape = reserveMemory(sizeof(shape_t));
    setShape(pShape, pDims, 1, pOrder);
    tensor_t *p = initTensor(pShape, quantizationInitFloat(), NULL);
    tensorFillFromFloatBuffer(p, (float[]){1.f, 2.f, -3.f}, 3);
    tensor_t *g = gradInitSym(p, 8, HALF_AWAY, NULL);
    parameter_t *param = parameterInit(p, g);

    float inc[] = {2.0f, -1.5f, 0.5f};
    accumulateFloatIntoSymTensorFixedGrid(g, inc, 3, NULL);

    /* Minimal stack optimizer around one parameter (file convention,
     * UnitTestSgd.c:545-556): momentumFactor==0 -> sgdStepM never reads
     * optim->states (#308). */
    sgd_t sgd;
    sgdInit(&sgd, 0.1f, 0.0f, 0.0f,
            (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});
    parameter_t *params[1] = {param};
    optimImpl_t impl;
    impl.sgd = &sgd;
    optimizer_t optim = {0};
    optim.parameter = params;
    optim.states = NULL;
    optim.sizeStates = 1;
    optim.impl = &impl;
    optim.writeBackRounding =
        HALF_AWAY; /* hand-built: field is otherwise uninitialized stack (#279) */

    sgdStepM(&optim, NULL);

    /* CAPTURE -> free -> assert: derive expected with the SAME formula the
     * comment above walks through (scale = CEIL15(2.0f/127.f)), not hardcoded
     * decimals, so the tolerance below is only absorbing FP-order noise, not
     * a hand-rounding mismatch. */
    float p0 = ((float *)p->data)[0];
    float p1 = ((float *)p->data)[1];
    float p2 = ((float *)p->data)[2];

    freeParameter(param);

    float lr = 0.1f;
    float scale = odtScaleCanonFloat(2.0f / 127.f, ODT_SCALE_CEIL);
    float expected0 = 1.f - lr * (127.f * scale);
    float expected1 = 2.f - lr * (-95.f * scale);
    float expected2 = -3.f - lr * (32.f * scale);

    TEST_ASSERT_FLOAT_WITHIN(1e-6f, expected0, p0);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, expected1, p1);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, expected2, p2);
}

void testSgdStepMMixedDtypeMovesBothParamsCorrectly(void) {
    /* Momentum==0 fast path (#308) over a mixed-dtype model: a FLOAT32 and a
     * SYM_INT32 parameter must both update correctly from the SAME
     * momentum-free sgdStepM call, with optim->states left NULL throughout.
     * Per-target dtype dispatch happens in the executeOp funnel's epilogue
     * (conversionMatrix lookup on OUT_WRITE), not via any qtype switch in
     * sgdStepM itself -- this is what lets one code path serve both dtypes. */

    /* Parameter A: FLOAT32 param + grad, shape [2]. */
    size_t *aDims = reserveMemory(1 * sizeof(size_t));
    aDims[0] = 2;
    size_t *aOrder = reserveMemory(1 * sizeof(size_t));
    setOrderOfDimsForNewTensor(1, aOrder);
    shape_t *aShape = reserveMemory(sizeof(shape_t));
    setShape(aShape, aDims, 1, aOrder);
    tensor_t *paramA = initTensor(aShape, quantizationInitFloat(), NULL);
    tensorFillFromFloatBuffer(paramA, (float[]){1.f, 2.f}, 2);
    tensor_t *gradA = gradInitFloat(paramA, NULL);
    tensorFillFromFloatBuffer(gradA, (float[]){1.f, 1.f}, 2);
    parameter_t *A = parameterInit(paramA, gradA);

    /* Parameter B: SYM_INT32 param + grad, shape [2]. */
    size_t *bDims = reserveMemory(1 * sizeof(size_t));
    bDims[0] = 2;
    size_t *bOrder = reserveMemory(1 * sizeof(size_t));
    setOrderOfDimsForNewTensor(1, bOrder);
    shape_t *bShape = reserveMemory(sizeof(shape_t));
    setShape(bShape, bDims, 1, bOrder);
    tensor_t *paramB = initTensor(bShape, quantizationInitSymInt32(HALF_AWAY), NULL);
    tensorFillFromFloatBuffer(paramB, (float[]){0.5f, -0.5f}, 2);
    tensor_t *gradB = gradInitSymInt32(paramB, HALF_AWAY, NULL);
    tensorFillFromFloatBuffer(gradB, (float[]){1.f, 1.f}, 2);
    parameter_t *B = parameterInit(paramB, gradB);

    /* Minimal stack optimizer around two heterogeneous-dtype parameters (file
     * convention, UnitTestSgd.c:545-556 pattern extended to 2 params).
     * momentumFactor==0 -> sgdStepM never reads optim->states (#308). */
    sgd_t sgd;
    sgdInit(&sgd, 0.1f, 0.0f, 0.0f,
            (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});
    parameter_t *params[2] = {A, B};
    optimImpl_t impl;
    impl.sgd = &sgd;
    optimizer_t optim = {0};
    optim.parameter = params;
    optim.states = NULL;
    optim.sizeStates = 2;
    optim.impl = &impl;
    optim.writeBackRounding =
        HALF_AWAY; /* hand-built: field is otherwise uninitialized stack (#279) */

    sgdStepM(&optim, NULL);

    /* CAPTURE -> free -> assert (file convention). */
    float aAfter[2];
    aAfter[0] = ((float *)paramA->data)[0];
    aAfter[1] = ((float *)paramA->data)[1];

    float bBefore[2] = {0.5f, -0.5f};
    tensor_t bAfterFloat;
    quantization_t bAfterFloatQ;
    initFloat32Quantization(&bAfterFloatQ);
    uint8_t bAfterFloatData[2 * sizeof(float)];
    setTensorValuesForConversion(bAfterFloatData, &bAfterFloatQ, paramB, &bAfterFloat);
    convertTensor(paramB, &bAfterFloat, NULL);
    float bAfter[2];
    bAfter[0] = ((float *)bAfterFloat.data)[0];
    bAfter[1] = ((float *)bAfterFloat.data)[1];

    freeParameter(A);
    freeParameter(B);

    /* A: pure FLOAT32 arithmetic, no quantization noise -- fast path collapses
     * to param -= lr*grad (weightDecay=0) = param - 0.1*1.0. */
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, 0.9f, aAfter[0]);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, 1.9f, aAfter[1]);

    /* B: SYM_INT32 param must move in the gradient-descent direction (param
     * decreases where grad > 0), within int12 quantization noise
     * (qMaxBits=12 -> scale ~ 0.6/2047, error << 0.01). */
    TEST_ASSERT_TRUE_MESSAGE(bAfter[0] < bBefore[0], "SYM_INT32 param[0] must decrease");
    TEST_ASSERT_TRUE_MESSAGE(bAfter[1] < bBefore[1], "SYM_INT32 param[1] must decrease");
    TEST_ASSERT_FLOAT_WITHIN(0.01f, 0.4f, bAfter[0]);
    TEST_ASSERT_FLOAT_WITHIN(0.01f, -0.6f, bAfter[1]);
}

/* #279 SRHTE dead-zone fixture (optimizer epic #277, Task 3): shape-[2]
 * SYM_INT32 param. Index 0 is a large "anchor" (grad=0, weightDecay=0) whose
 * decoded value always equals the tensor's absmax by construction -- writeOut's
 * FLOAT32->SYM_INT32 requant (convertFloatTensorToSymInt32Tensor) RE-DERIVES
 * the per-tensor scale from the current decoded values on every OUT_WRITE
 * (there is no hidden full-precision accumulator), so pinning the absmax
 * pins the scale essentially constant across iterations too. Index 1 is the
 * "target": its constant grad produces a per-step update of exactly
 * fraction*scale (fraction=0.25, comfortably sub-ULP: < the 0.5 half-grid
 * boundary round-to-nearest needs to move a code). Caller owns freeing the
 * returned parameter_t (freeParameter cascades param+grad). */
static parameter_t *buildSymDeadZoneFixture(roundingMode_t roundingMode, float lr) {
    size_t *pDims = reserveMemory(1 * sizeof(size_t));
    pDims[0] = 2;
    size_t *pOrder = reserveMemory(1 * sizeof(size_t));
    setOrderOfDimsForNewTensor(1, pOrder);
    shape_t *pShape = reserveMemory(sizeof(shape_t));
    setShape(pShape, pDims, 1, pOrder);
    tensor_t *p = initTensor(pShape, quantizationInitSymInt32(HALF_AWAY), NULL);

    /* Filled under HALF_AWAY (a key-less fill into an SR template stops),
     * then the storage mode the test asks for; both codes are exact. */
    const float anchorVal = 100.f;
    tensorFillFromFloatBuffer(p, (float[]){anchorVal, 0.f}, 2);
    ((symInt32QConfig_t *)p->quantization->qConfig)->roundingMode = roundingMode;

    /* qMax for the default 12-bit SYM_INT32 operand width (ODT_SYM_OPERAND_QMAXBITS,
     * #227): 2^(12-1) - 1. Mirrors convertFloatTensorToSymInt32Tensor's own
     * derivation so `scale` here matches what the OUT_WRITE epilogue computes. */
    const float qMax = 2047.f;
    const float scale = anchorVal / qMax;
    const float fraction = 0.25f;
    const float delta = fraction * scale;
    const float targetGrad = delta / lr; /* so that lr*targetGrad == delta */

    tensor_t *g = gradInitFloat(p, NULL);
    tensorFillFromFloatBuffer(g, (float[]){0.f, targetGrad}, 2);

    return parameterInit(p, g);
}

void testSgdStepHalfAwayNeverEscapesSymDeadZone(void) {
    /* #279 control: deterministic HALF_AWAY write-back (the explicit opt-out
     * on the OPTIMIZER, matching the param's own qConfig). Every sgdStepM
     * momentum==0 step re-decodes the target from its (unchanged) integer
     * code, applies the same sub-ULP delta, and requants -- landing back on
     * the exact same code every time. Mutation guard: if writeOut ever
     * stopped re-deriving the target's value from its stored code (e.g. a
     * latent float accumulator were added), this would go RED (code would
     * drift and eventually move), so this test also pins that absence of
     * hidden state. */
    const float lr = 0.1f;
    parameter_t *param = buildSymDeadZoneFixture(HALF_AWAY, lr);

    int32_t initialTargetCode = ((int32_t *)param->param->data)[1];
    TEST_ASSERT_EQUAL_INT(0, initialTargetCode); /* fixture guard */

    sgd_t sgd;
    sgdInit(&sgd, lr, 0.f, 0.f, (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});
    parameter_t *params[1] = {param};
    optimImpl_t impl;
    impl.sgd = &sgd;
    optimizer_t optim = {0};
    optim.parameter = params;
    optim.states = NULL;
    optim.sizeStates = 1;
    optim.impl = &impl;
    optim.writeBackRounding = HALF_AWAY;

    int codeEverMoved = 0;
    for (int i = 0; i < 500; i++) {
        sgdStepM(&optim, NULL);
        if (((int32_t *)param->param->data)[1] != initialTargetCode) {
            codeEverMoved = 1;
        }
    }
    int32_t finalTargetCode = ((int32_t *)param->param->data)[1];

    freeParameter(param);

    TEST_ASSERT_FALSE_MESSAGE(codeEverMoved, "#279 dead-zone: HALF_AWAY must never move a sub-ULP "
                                             "SYM_INT32 code across 500 identical updates");
    TEST_ASSERT_EQUAL_INT(0, finalTargetCode);
}

void testSgdStepDetWriteBackOverridesSrParamQConfig(void) {
    /* #279 inverse direction: the param's own qConfig says SR_HALF_AWAY, but
     * the OPTIMIZER opts out to deterministic HALF_AWAY -- the write-back
     * must stay frozen. Together with the SR-over-HALF_AWAY test below this
     * pins that the optimizer's writeBackRounding wins in BOTH directions
     * (the storage qConfig never leaks into the training write-back), which
     * is what makes HALF_AWAY-for-storage + SR-for-training composable. The
     * steps run key-less: a HALF_AWAY write-back never draws. */
    const float lr = 0.1f;
    parameter_t *param = buildSymDeadZoneFixture(SR_HALF_AWAY, lr);

    int32_t initialTargetCode = ((int32_t *)param->param->data)[1];
    TEST_ASSERT_EQUAL_INT(0, initialTargetCode); /* fixture guard */

    sgd_t sgd;
    sgdInit(&sgd, lr, 0.f, 0.f, (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});
    parameter_t *params[1] = {param};
    optimImpl_t impl;
    impl.sgd = &sgd;
    optimizer_t optim = {0};
    optim.parameter = params;
    optim.states = NULL;
    optim.sizeStates = 1;
    optim.impl = &impl;
    optim.writeBackRounding = HALF_AWAY;

    int codeEverMoved = 0;
    for (int i = 0; i < 500; i++) {
        sgdStepM(&optim, NULL);
        if (((int32_t *)param->param->data)[1] != initialTargetCode) {
            codeEverMoved = 1;
        }
    }
    roundingMode_t storageModeAfter =
        ((symInt32QConfig_t *)param->param->quantization->qConfig)->roundingMode;

    freeParameter(param);

    TEST_ASSERT_FALSE_MESSAGE(codeEverMoved,
                              "#279 opt-out: deterministic writeBackRounding must keep a "
                              "sub-ULP update frozen even when the param's own qConfig "
                              "says SR_HALF_AWAY");
    TEST_ASSERT_EQUAL_INT_MESSAGE(SR_HALF_AWAY, storageModeAfter,
                                  "write-back swap must restore the param's own storage "
                                  "roundingMode");
}

void testSgdStepOptimizerSrWriteBackOverridesHalfAwayParamQConfig(void) {
    /* #279 default policy: the OPTIMIZER owns the training write-back rounding.
     * A param whose storage qConfig says HALF_AWAY (the obvious construction,
     * and what serialization persists) must still escape the dead-zone when
     * optim->writeBackRounding is SR_HALF_AWAY -- and the swap must be
     * transient: after stepping, the storage config still reads HALF_AWAY.
     * Each step runs under its own update key (one reused key would repeat
     * one draw every step). */
    const float lr = 0.1f;
    parameter_t *param = buildSymDeadZoneFixture(HALF_AWAY, lr);

    int32_t initialTargetCode = ((int32_t *)param->param->data)[1];
    TEST_ASSERT_EQUAL_INT(0, initialTargetCode); /* fixture guard */

    sgd_t sgd;
    sgdInit(&sgd, lr, 0.f, 0.f, (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});
    parameter_t *params[1] = {param};
    optimImpl_t impl;
    impl.sgd = &sgd;
    optimizer_t optim = {0};
    optim.parameter = params;
    optim.states = NULL;
    optim.sizeStates = 1;
    optim.impl = &impl;
    optim.writeBackRounding = SR_HALF_AWAY;

    int codeEverMoved = 0;
    for (int i = 0; i < 500; i++) {
        const rngKey_t updateKey = rngKeyFromSeed(24680u + (uint64_t)i);
        sgdStepM(&optim, &updateKey);
        if (((int32_t *)param->param->data)[1] != initialTargetCode) {
            codeEverMoved = 1;
        }
    }
    roundingMode_t storageModeAfter =
        ((symInt32QConfig_t *)param->param->quantization->qConfig)->roundingMode;

    freeParameter(param);

    TEST_ASSERT_TRUE_MESSAGE(codeEverMoved, "#279 default: optimizer-owned SR_HALF_AWAY write-back "
                                            "must escape the dead-zone of a HALF_AWAY-configured "
                                            "SYM_INT32 param within 500 iterations");
    TEST_ASSERT_EQUAL_INT_MESSAGE(HALF_AWAY, storageModeAfter,
                                  "write-back swap must restore the param's own storage "
                                  "roundingMode (it is serialized into checkpoints)");
}

void testSgdStepMMomentumPathHonorsOptimizerSrWriteBack(void) {
    /* #279: the momentum>0 param write-back is the same training write-back
     * seam as the momentum==0 fast path -- the optimizer's SR_HALF_AWAY must
     * escape the dead-zone of a HALF_AWAY-configured param through THIS path
     * too. momentumFactor=0.25 keeps the asymptotic per-step delta at
     * fraction/(1-m) = 0.333*scale -- still sub-ULP (< the 0.5 half-grid
     * boundary a deterministic round needs), so HALF_AWAY would stay frozen
     * forever while SR escapes with per-step probability >= 0.25. FLOAT32
     * momentum state (the shipped #277 decoupling) accumulates exactly. Each
     * step runs under its own update key. */
    const float lr = 0.1f;
    parameter_t *param = buildSymDeadZoneFixture(HALF_AWAY, lr);

    int32_t initialTargetCode = ((int32_t *)param->param->data)[1];
    TEST_ASSERT_EQUAL_INT(0, initialTargetCode); /* fixture guard */

    sgd_t sgd;
    sgdInit(&sgd, lr, 0.25f, 0.f, (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});
    parameter_t *params[1] = {param};
    optimImpl_t impl;
    impl.sgd = &sgd;

    tensor_t *state = initTensor(getShapeLike(param->param->shape), quantizationInitFloat(), NULL);
    tensor_t *stateBuffers[1] = {state};
    states_t paramStates = {.stateBuffers = stateBuffers, .statesPerParameter = 1};
    states_t *states[1] = {&paramStates};

    optimizer_t optim = {0};
    optim.parameter = params;
    optim.states = states;
    optim.sizeStates = 1;
    optim.impl = &impl;
    optim.writeBackRounding = SR_HALF_AWAY;

    int codeEverMoved = 0;
    for (int i = 0; i < 500; i++) {
        const rngKey_t updateKey = rngKeyFromSeed(97531u + (uint64_t)i);
        sgdStepM(&optim, &updateKey);
        if (((int32_t *)param->param->data)[1] != initialTargetCode) {
            codeEverMoved = 1;
        }
    }

    freeTensor(state);
    freeParameter(param);

    TEST_ASSERT_TRUE_MESSAGE(codeEverMoved, "#279: optimizer SR write-back must escape the "
                                            "dead-zone through the momentum param path");
}

void testSgdStepMStateWriteBackHonorsOptimizerSrRounding(void) {
    /* #279: momentum-STATE storage is a training write-back too (Leo's call:
     * params + states). A quantized state accumulating sub-ULP increments has
     * the identical dead-zone -- the running velocity freezes instead of the
     * weight. Fixture: SYM_INT32 state with a 100.0 anchor pinning the scale
     * (same construction as buildSymDeadZoneFixture); momentumFactor=1 makes
     * the state kernel out = state + grad, so a grad of 0.25*scale is a pure
     * sub-ULP state increment. HALF_AWAY on the state's own qConfig would
     * freeze it; the optimizer's SR_HALF_AWAY must move it. The param is
     * FLOAT32 so the param write-back stays out of the picture. Each step runs
     * under its own update key. */
    size_t *pDims = reserveMemory(1 * sizeof(size_t));
    pDims[0] = 2;
    size_t *pOrder = reserveMemory(1 * sizeof(size_t));
    setOrderOfDimsForNewTensor(1, pOrder);
    shape_t *pShape = reserveMemory(sizeof(shape_t));
    setShape(pShape, pDims, 1, pOrder);
    tensor_t *p = initTensor(pShape, quantizationInitFloat(), NULL);
    tensorFillFromFloatBuffer(p, (float[]){0.f, 0.f}, 2);

    const float anchorVal = 100.f;
    const float qMax = 2047.f;
    const float scale = anchorVal / qMax;
    const float subUlpIncrement = 0.25f * scale;

    tensor_t *g = gradInitFloat(p, NULL);
    tensorFillFromFloatBuffer(g, (float[]){0.f, subUlpIncrement}, 2);
    parameter_t *param = parameterInit(p, g);

    tensor_t *state = initTensor(getShapeLike(p->shape), quantizationInitSymInt32(HALF_AWAY), NULL);
    tensorFillFromFloatBuffer(state, (float[]){anchorVal, 0.f}, 2);
    int32_t initialStateCode = ((int32_t *)state->data)[1];
    TEST_ASSERT_EQUAL_INT(0, initialStateCode); /* fixture guard */

    sgd_t sgd;
    sgdInit(&sgd, 0.1f, 1.0f, 0.f,
            (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});
    parameter_t *params[1] = {param};
    optimImpl_t impl;
    impl.sgd = &sgd;
    tensor_t *stateBuffers[1] = {state};
    states_t paramStates = {.stateBuffers = stateBuffers, .statesPerParameter = 1};
    states_t *states[1] = {&paramStates};
    optimizer_t optim = {0};
    optim.parameter = params;
    optim.states = states;
    optim.sizeStates = 1;
    optim.impl = &impl;
    optim.writeBackRounding = SR_HALF_AWAY;

    int stateCodeEverMoved = 0;
    for (int i = 0; i < 500; i++) {
        const rngKey_t updateKey = rngKeyFromSeed(86420u + (uint64_t)i);
        sgdStepM(&optim, &updateKey);
        if (((int32_t *)state->data)[1] != initialStateCode) {
            stateCodeEverMoved = 1;
        }
    }
    roundingMode_t stateStorageModeAfter =
        ((symInt32QConfig_t *)state->quantization->qConfig)->roundingMode;

    freeTensor(state);
    freeParameter(param);

    TEST_ASSERT_TRUE_MESSAGE(stateCodeEverMoved,
                             "#279: optimizer SR write-back must move a sub-ULP increment "
                             "on quantized momentum-state storage within 500 iterations");
    TEST_ASSERT_EQUAL_INT_MESSAGE(HALF_AWAY, stateStorageModeAfter,
                                  "state write-back swap must restore the state's own "
                                  "storage roundingMode");
}

void testSgdMCreateOptimMomentumZeroAllocatesNoStates(void) {
    /* momentumFactor == 0 must not allocate momentum-state buffers
     * (real RAM on an MCU for a configuration that has no state), and it
     * never inspects the unused momentum template: a grouped one is accepted.
     * Contract: optim->states == NULL. */
    quantization_t *layerQ = quantizationInitFloat();

    size_t *wDims = reserveMemory(2 * sizeof(size_t));
    wDims[0] = 1;
    wDims[1] = 3;
    size_t *wOrder = reserveMemory(2 * sizeof(size_t));
    setOrderOfDimsForNewTensor(2, wOrder);
    shape_t *wShape = reserveMemory(sizeof(shape_t));
    setShape(wShape, wDims, 2, wOrder);
    tensor_t *wParam = initTensor(wShape, quantizationInitFloat(), NULL);
    tensorFillFromFloatBuffer(wParam, (float[]){1.f, 2.f, 3.f}, 3);
    tensor_t *wGrad = gradInitFloat(wParam, NULL);
    parameter_t *weights = parameterInit(wParam, wGrad);

    layer_t *linear = buildBorrowedLinearLayer(weights, NULL, layerQ);
    layer_t *model[] = {linear};

    quantization_t *momentumQ = quantizationInitSymGrouped(4, HALF_AWAY, 2, 4);
    optimizer_t *optim =
        sgdMCreateOptim(0.1f, 0.0f, 0.0f, &MODEL_CHAIN(model, 1), momentumQ,
                        (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});

    /* CAPTURE -> free -> assert. */
    states_t **capturedStates = optim->states;
    size_t capturedSizeStates = optim->sizeStates;

    freeOptim(optim);
    freeLinearLayer(linear);
    freeQuantization(momentumQ);
    freeQuantization(layerQ);

    TEST_ASSERT_EQUAL_size_t(1, capturedSizeStates);
    TEST_ASSERT_NULL(capturedStates);
}

/* A parameterless model builds no state, so its momentum template is never inspected: a
 * grouped one is accepted. */
void testSgdMCreateOptimParameterlessModelIgnoresMomentumTemplate(void) {
    quantization_t *layerQ = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, layerQ);
    layer_t *relu = reluLayerInit(&lq);
    layer_t *model[] = {relu};

    quantization_t *momentumQ = quantizationInitSymGrouped(4, HALF_AWAY, 2, 4);
    optimizer_t *optim =
        sgdMCreateOptim(0.1f, 0.9f, 0.0f, &MODEL_CHAIN(model, 1), momentumQ,
                        (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});
    size_t capturedSizeStates = optim->sizeStates;

    freeOptim(optim);
    freeReluLayer(relu);
    freeQuantization(momentumQ);
    freeQuantization(layerQ);

    TEST_ASSERT_EQUAL_size_t(0, capturedSizeStates);
}

void testSgdMCreateOptimDefaultsWriteBackRoundingToSr(void) {
    /* #279 ratified default: a factory-built optimizer trains with seeded
     * SR_HALF_AWAY write-backs (the sweep-proven dead-zone escape), so a
     * quantized model built the obvious way cannot silently sit frozen.
     * Deterministic HALF_AWAY is the explicit opt-out. */
    quantization_t *layerQ = quantizationInitFloat();

    size_t *wDims = reserveMemory(2 * sizeof(size_t));
    wDims[0] = 1;
    wDims[1] = 3;
    size_t *wOrder = reserveMemory(2 * sizeof(size_t));
    setOrderOfDimsForNewTensor(2, wOrder);
    shape_t *wShape = reserveMemory(sizeof(shape_t));
    setShape(wShape, wDims, 2, wOrder);
    tensor_t *wParam = initTensor(wShape, quantizationInitFloat(), NULL);
    tensorFillFromFloatBuffer(wParam, (float[]){1.f, 2.f, 3.f}, 3);
    tensor_t *wGrad = gradInitFloat(wParam, NULL);
    parameter_t *weights = parameterInit(wParam, wGrad);

    layer_t *linear = buildBorrowedLinearLayer(weights, NULL, layerQ);
    layer_t *model[] = {linear};

    quantization_t *momentumQ = quantizationInitFloat();
    optimizer_t *optim =
        sgdMCreateOptim(0.1f, 0.0f, 0.0f, &MODEL_CHAIN(model, 1), momentumQ,
                        (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});

    /* CAPTURE -> free -> assert. */
    roundingMode_t capturedDefault = optim->writeBackRounding;

    freeOptim(optim);
    freeLinearLayer(linear);
    freeQuantization(momentumQ);
    freeQuantization(layerQ);

    TEST_ASSERT_EQUAL_INT_MESSAGE(SR_HALF_AWAY, capturedDefault,
                                  "#279: sgdMCreateOptim must default writeBackRounding "
                                  "to seeded SR_HALF_AWAY");
}

void testOptimizerSetWriteBackRoundingOptsOutToDeterministic(void) {
    /* #279: the explicit opt-out -- callers wanting deterministic write-backs
     * (bit-parity twins, storage round-trip tests) state it in one call
     * instead of silently inheriting the non-learning default. */
    quantization_t *layerQ = quantizationInitFloat();

    size_t *wDims = reserveMemory(2 * sizeof(size_t));
    wDims[0] = 1;
    wDims[1] = 3;
    size_t *wOrder = reserveMemory(2 * sizeof(size_t));
    setOrderOfDimsForNewTensor(2, wOrder);
    shape_t *wShape = reserveMemory(sizeof(shape_t));
    setShape(wShape, wDims, 2, wOrder);
    tensor_t *wParam = initTensor(wShape, quantizationInitFloat(), NULL);
    tensorFillFromFloatBuffer(wParam, (float[]){1.f, 2.f, 3.f}, 3);
    tensor_t *wGrad = gradInitFloat(wParam, NULL);
    parameter_t *weights = parameterInit(wParam, wGrad);

    layer_t *linear = buildBorrowedLinearLayer(weights, NULL, layerQ);
    layer_t *model[] = {linear};

    quantization_t *momentumQ = quantizationInitFloat();
    optimizer_t *optim =
        sgdMCreateOptim(0.1f, 0.0f, 0.0f, &MODEL_CHAIN(model, 1), momentumQ,
                        (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});

    optimizerSetWriteBackRounding(optim, HALF_AWAY);

    /* CAPTURE -> free -> assert. */
    roundingMode_t capturedAfterOptOut = optim->writeBackRounding;

    freeOptim(optim);
    freeLinearLayer(linear);
    freeQuantization(momentumQ);
    freeQuantization(layerQ);

    TEST_ASSERT_EQUAL_INT_MESSAGE(HALF_AWAY, capturedAfterOptOut,
                                  "optimizerSetWriteBackRounding must write through to the "
                                  "field the step write-backs read");
}

void testOptimizerVtableGetSetLrRoundTripsSgdLearningRate(void) {
    /* #327: the scheduler reaches the LR only through the vtable. Pin that
     * the SGD row exposes working accessors and that setLr writes through to
     * the struct field the step kernels actually read. */
    sgd_t sgd;
    sgdInit(&sgd, 0.5f, 0.9f, 0.0f,
            (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});
    optimImpl_t impl = {.sgd = &sgd};
    optimizer_t optim = {
        .type = SGD_M, .impl = &impl, .parameter = NULL, .states = NULL, .sizeStates = 0};

    TEST_ASSERT_EQUAL_FLOAT(0.5f, optimizerFunctions[SGD_M].getLr(&optim));

    optimizerFunctions[SGD_M].setLr(&optim, 0.125f);

    TEST_ASSERT_EQUAL_FLOAT(0.125f, optimizerFunctions[SGD_M].getLr(&optim));
    TEST_ASSERT_EQUAL_FLOAT(0.125f, sgd.learningRate);
}

/* #382: shared 1-D FLOAT32 tensor builder for the clip-grad-norm fixtures
 * below (heap shape per file convention; src == NULL leaves the tensor
 * zero-filled -- fine for the dummy param half of a parameter_t, since
 * clip-norm only ever reads grads). */
static tensor_t *buildFloatTensor1D(const float *src, size_t n) {
    size_t *dims = reserveMemory(1 * sizeof(size_t));
    dims[0] = n;
    size_t *order = reserveMemory(1 * sizeof(size_t));
    setOrderOfDimsForNewTensor(1, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, dims, 1, order);
    tensor_t *t = initTensor(shape, quantizationInitFloat(), NULL);
    if (src != NULL) {
        tensorFillFromFloatBuffer(t, src, n);
    }
    return t;
}

/* Two-parameter FLOAT32 hand-assembled optimizer over the clip_grad_a/
 * clip_grad_b gold fixtures (expected_clip_grad_norm.h, #382). The
 * designated-initializer literal below zero-fills every optimizer_t field
 * this fixture doesn't name (type, impl, states) -- sidesteps the
 * uninitialized-stack-field trap a field-by-field `optim.x = ...` build
 * would hit on future struct growth. */
typedef struct {
    parameter_t *a;
    parameter_t *b;
    parameter_t *parArr[2];
    optimizer_t optim;
} clipGradNormHarness_t;

static optimizer_t *clipGradNormHarnessInit(clipGradNormHarness_t *h, const float *gradA,
                                            size_t lenA, const float *gradB, size_t lenB) {
    h->a = parameterInit(buildFloatTensor1D(NULL, lenA), buildFloatTensor1D(gradA, lenA));
    h->b = parameterInit(buildFloatTensor1D(NULL, lenB), buildFloatTensor1D(gradB, lenB));
    h->parArr[0] = h->a;
    h->parArr[1] = h->b;
    h->optim =
        (optimizer_t){.parameter = h->parArr, .sizeStates = 2, .writeBackRounding = HALF_AWAY};
    return &h->optim;
}

static void clipGradNormHarnessFree(clipGradNormHarness_t *h) {
    freeParameter(h->a);
    freeParameter(h->b);
}

void testOptimizerClipGradNormNoClipLeavesGradsByteIdenticalAndReturnsNorm(void) {
    /* #382: max_norm clearly above total_norm -> clip_coef > 1, clamped to 1
     * -> optimizerClipGradNorm must skip the scale call entirely (per
     * scaleOptimizerGradients's own "caller must not call with factor==1"
     * contract), leaving grad bytes byte-for-byte untouched -- not merely
     * numerically close after a no-op *= 1.0f rounding. */
    clipGradNormHarness_t h;
    optimizer_t *optim =
        clipGradNormHarnessInit(&h, clip_grad_a, clip_grad_a_len, clip_grad_b, clip_grad_b_len);

    float preA[5], preB[7];
    memcpy(preA, h.a->grad->data, sizeof preA);
    memcpy(preB, h.b->grad->data, sizeof preB);

    float totalNorm = optimizerClipGradNorm(optim, clip_noclip_max_norm);

    float postA[5], postB[7];
    memcpy(postA, h.a->grad->data, sizeof postA);
    memcpy(postB, h.b->grad->data, sizeof postB);

    clipGradNormHarnessFree(&h);

    TEST_ASSERT_FLOAT_WITHIN(1e-6f, clip_total_norm, totalNorm);
    TEST_ASSERT_EQUAL_MEMORY(preA, postA, sizeof preA);
    TEST_ASSERT_EQUAL_MEMORY(preB, postB, sizeof preB);
}

void testOptimizerClipGradNormClipBranchMatchesGold(void) {
    /* #382: max_norm clearly below total_norm -> FLOAT32 grads must land on
     * the torch-cross-checked post-clip gold (expected_clip_grad_norm.h). */
    clipGradNormHarness_t h;
    optimizer_t *optim =
        clipGradNormHarnessInit(&h, clip_grad_a, clip_grad_a_len, clip_grad_b, clip_grad_b_len);

    float totalNorm = optimizerClipGradNorm(optim, clip_clip_max_norm);

    float postA[5], postB[7];
    memcpy(postA, h.a->grad->data, sizeof postA);
    memcpy(postB, h.b->grad->data, sizeof postB);

    clipGradNormHarnessFree(&h);

    TEST_ASSERT_FLOAT_WITHIN(1e-6f, clip_total_norm, totalNorm);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(clip_clip_a, postA, clip_clip_a_len);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(clip_clip_b, postB, clip_clip_b_len);
}

void testOptimizerClipGradNormExactlyAtNormStillClipsByEpsilon(void) {
    /* #382 mutation guard: max_norm == total_norm exactly. Dropping the
     * +1e-6 epsilon (or the <1 clamp) collapses clip_coef to exactly 1.0, so
     * this fixture's grads would come back unchanged instead of the
     * torch-matching scale-down below -- a generic no-clip/clip pair alone
     * cannot see that regression. Deliberately uses the clip_eps_grad_a/b
     * fixture (~1000x smaller magnitude than clip_grad_a/b, see
     * generate_expected_clip_grad_norm.py's module docstring): shrinking
     * total_norm inflates the epsilon's RELATIVE effect on the post-clip
     * values from ~5e-7 (sub-tolerance, would false-pass) to ~5e-4 (40x+
     * above both TEST_ASSERT_EQUAL_FLOAT_ARRAY's ~1e-5 default tolerance and
     * any plausible cross-toolchain FMA/rounding noise), so this test can use
     * the same tolerant comparison as every other gold fixture instead of a
     * toolchain-fragile bit-exact one. */
    clipGradNormHarness_t h;
    optimizer_t *optim = clipGradNormHarnessInit(&h, clip_eps_grad_a, clip_eps_grad_a_len,
                                                 clip_eps_grad_b, clip_eps_grad_b_len);

    float totalNorm = optimizerClipGradNorm(optim, clip_exact_max_norm);

    float postA[5], postB[7];
    memcpy(postA, h.a->grad->data, sizeof postA);
    memcpy(postB, h.b->grad->data, sizeof postB);

    clipGradNormHarnessFree(&h);

    TEST_ASSERT_FLOAT_WITHIN(1e-6f, clip_eps_total_norm, totalNorm);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(clip_exact_a, postA, clip_exact_a_len);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(clip_exact_b, postB, clip_exact_b_len);
}

void testOptimizerClipGradNormSymInt32FoldsCoefIntoScaleMantissasUntouched(void) {
    /* #382: single SYM_INT32 grad parameter -- norm must match the
     * scale*sqrt(sum(mantissa^2)) derivation, and applying a clip_coef < 1
     * must fold the coefficient into the qConfig scale (O(1), exact) --
     * reusing scaleOptimizerGradients's own SYM_INT32 fold (OptimizerApi.c)
     * as the application mechanism -- leaving the int32 mantissas
     * byte-identical. */
    size_t *pDims = reserveMemory(1 * sizeof(size_t));
    pDims[0] = 3;
    size_t *pOrder = reserveMemory(1 * sizeof(size_t));
    setOrderOfDimsForNewTensor(1, pOrder);
    shape_t *pShape = reserveMemory(sizeof(shape_t));
    setShape(pShape, pDims, 1, pOrder);
    tensor_t *p = initTensor(pShape, quantizationInitFloat(), NULL);
    tensorFillFromFloatBuffer(p, (float[]){0.f, 0.f, 0.f}, 3);
    tensor_t *g = gradInitSymInt32(p, HALF_AWAY, NULL);
    parameter_t *param = parameterInit(p, g);

    ((int32_t *)g->data)[0] = 10;
    ((int32_t *)g->data)[1] = -20;
    ((int32_t *)g->data)[2] = 30;
    symInt32QConfig_t *gradQ = g->quantization->qConfig;
    const float scaleBefore = 0.05f;
    gradQ->scale = odtScaleFromFloat(scaleBefore, ODT_SCALE_NEAREST);

    parameter_t *params[1] = {param};
    optimizer_t optim = {.parameter = params, .sizeStates = 1, .writeBackRounding = HALF_AWAY};

    /* scaleBefore*sqrt(10^2+20^2+30^2) = 0.05*sqrt(1400) ~= 1.8708 -- pick a
     * maxNorm comfortably below it so this test exercises the clip branch. */
    const float maxNorm = 0.5f;
    float totalNorm = optimizerClipGradNorm(&optim, maxNorm);

    /* CAPTURE -> free -> assert (file convention). */
    int32_t m0 = ((int32_t *)g->data)[0];
    int32_t m1 = ((int32_t *)g->data)[1];
    int32_t m2 = ((int32_t *)g->data)[2];
    float scaleAfter = odtScaleToFloat(gradQ->scale);

    freeParameter(param);

    float expectedNorm = scaleBefore * sqrtf(10.f * 10.f + 20.f * 20.f + 30.f * 30.f);
    float expectedCoef = maxNorm / (expectedNorm + 1e-6f);
    float expectedScaleAfter = scaleBefore * expectedCoef;

    TEST_ASSERT_FLOAT_WITHIN(1e-4f, expectedNorm, totalNorm);
    TEST_ASSERT_EQUAL_INT32(10, m0);
    TEST_ASSERT_EQUAL_INT32(-20, m1);
    TEST_ASSERT_EQUAL_INT32(30, m2);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, expectedScaleAfter, scaleAfter);
}

void testOptimizerClipGradNormRejectsPackedSymGradStorage(void) {
    /* #382 v1 fail-fast: packed SYM/ASYM grad storage needs unpacked element
     * values to compute a norm -- the O(1) scale-fold only helps APPLYING an
     * already-computed clip coefficient, not computing the norm itself
     * (follow-up noted in optimizerClipGradNorm's doc comment). */
    size_t *pDims = reserveMemory(1 * sizeof(size_t));
    pDims[0] = 4;
    size_t *pOrder = reserveMemory(1 * sizeof(size_t));
    setOrderOfDimsForNewTensor(1, pOrder);
    shape_t *pShape = reserveMemory(sizeof(shape_t));
    setShape(pShape, pDims, 1, pOrder);
    tensor_t *p = initTensor(pShape, quantizationInitFloat(), NULL);
    tensorFillFromFloatBuffer(p, (float[]){0.f, 0.f, 0.f, 0.f}, 4);
    tensor_t *g = gradInitSym(p, 8, HALF_AWAY, NULL);
    parameter_t *param = parameterInit(p, g);

    parameter_t *params[1] = {param};
    optimizer_t optim = {.parameter = params, .sizeStates = 1, .writeBackRounding = HALF_AWAY};

    ASSERT_EXITS_WITH_FAILURE(optimizerClipGradNorm(&optim, 1.0f));

    freeParameter(param);
}

void testOptimizerClipGradNormRejectsBfpGradStorage(void) {
    /* BFP epic PR3 Task 6: BFP twin of
     * testOptimizerClipGradNormRejectsPackedSymGradStorage above -- folded
     * into the SAME packed reject (same reasoning: computing a norm needs
     * unpacked element values, and BFP's block-shared exponent makes the
     * O(1) scale-fold approach doubly inapplicable). */
    size_t *pDims = reserveMemory(1 * sizeof(size_t));
    pDims[0] = 4;
    size_t *pOrder = reserveMemory(1 * sizeof(size_t));
    setOrderOfDimsForNewTensor(1, pOrder);
    shape_t *pShape = reserveMemory(sizeof(shape_t));
    setShape(pShape, pDims, 1, pOrder);
    tensor_t *p = initTensor(pShape, quantizationInitFloat(), NULL);
    tensorFillFromFloatBuffer(p, (float[]){0.f, 0.f, 0.f, 0.f}, 4);
    quantization_t *bfpGradQ = quantizationInitBfp(8, 8, HALF_AWAY);
    tensor_t *g = gradInit(p, bfpGradQ, NULL);
    freeQuantization(bfpGradQ); /* gradInit clones via getQLike -- template unused after */
    parameter_t *param = parameterInit(p, g);

    parameter_t *params[1] = {param};
    optimizer_t optim = {.parameter = params, .sizeStates = 1, .writeBackRounding = HALF_AWAY};

    ASSERT_EXITS_WITH_FAILURE(optimizerClipGradNorm(&optim, 1.0f));

    freeParameter(param);
}

/* initMomentStates (OptimizerApi.c) builds the momentum
 * buffer via getQLike(momentumQuant) after its own carrier gate, like
 * gradInit (TensorApi.c) fail-fasts a grouped SYM grad template. Without
 * it a grouped SYM momentumQuant would silently getQLike-clone into a
 * grouped momentum buffer, contradicting the plan's PR3 boundary (groups are legal
 * ONLY as GEMM-family weights in the two gather forwards) -- momentum must
 * fail-fast exactly like grads do. momentumFactor=0.9f (nonzero) so
 * initMomentStates actually runs (momentumFactor==0 allocates no states at
 * all). The gate is on the momentumQuant TEMPLATE, mirroring gradInit's
 * gate on gradQ, not on the param being decorated -- so the weight tensor's
 * OWN element count (2*4=8) is deliberately made to EQUAL the momentumQuant
 * template's numGroups*groupSize (2*4=8): this rules out the death coming
 * from the UNRELATED, pre-existing initTensor/validateSymQConfigShape guard
 * (TensorApi.c) tripping on a coincidental group-shape/element-count
 * mismatch instead of the new gate under test (mutation-vacuity guard --
 * confirmed by construction, not just by inspection, since an earlier draft
 * of this test used a mismatched shape and passed for the WRONG reason
 * before this gate existed). bias=NULL keeps the model to exactly one
 * trainable state (the weight), so there is no second initMomentStates
 * call to reason about. */
void testSgdCreateGroupedSymMomentumQuantExits(void) {
    ASSERT_EXITS_WITH(1, {
        quantization_t *layerQ = quantizationInitFloat();
        size_t *wDims = reserveMemory(2 * sizeof(size_t));
        wDims[0] = 2;
        wDims[1] = 4;
        size_t *wOrder = reserveMemory(2 * sizeof(size_t));
        setOrderOfDimsForNewTensor(2, wOrder);
        shape_t *wShape = reserveMemory(sizeof(shape_t));
        setShape(wShape, wDims, 2, wOrder);
        tensor_t *wParam = initTensor(wShape, quantizationInitFloat(), NULL);
        tensorFillFromFloatBuffer(wParam, (float[]){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, 8);
        tensor_t *wGrad = gradInitFloat(wParam, NULL);
        parameter_t *weights = parameterInit(wParam, wGrad);

        layer_t *linear = buildBorrowedLinearLayer(weights, NULL, layerQ);
        layer_t *model[] = {linear};

        quantization_t *momentumQ = quantizationInitSymGrouped(4, HALF_AWAY, 2, 4);
        sgdMCreateOptim(0.1f, 0.9f, 0.0f, &MODEL_CHAIN(model, 1), momentumQ,
                        (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});
    });
}

/* BFP epic PR3 Task 7: the PR1 unconditional carrier gate lifts --
 * initMomentStates now admits a PER-TENSOR BFP momentum template, mirroring
 * gradInit's Task 6 lift (grads and states share the per-tensor-only rule,
 * #300 axis). The state buffer must be a getQLike clone at zero-state:
 * BFP-typed, per-tensor {numGroups=1, groupSize=0}, exponent at bias
 * (e=8 -> 127), all-zero packed codes (reserveMemory zero-fill). */
void testSgdCreateAdmitsPerTensorBfpMomentum(void) {
    quantization_t *layerQ = quantizationInitFloat();
    size_t *wDims = reserveMemory(2 * sizeof(size_t));
    wDims[0] = 2;
    wDims[1] = 4;
    size_t *wOrder = reserveMemory(2 * sizeof(size_t));
    setOrderOfDimsForNewTensor(2, wOrder);
    shape_t *wShape = reserveMemory(sizeof(shape_t));
    setShape(wShape, wDims, 2, wOrder);
    tensor_t *wParam = initTensor(wShape, quantizationInitFloat(), NULL);
    tensorFillFromFloatBuffer(wParam, (float[]){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, 8);
    tensor_t *wGrad = gradInitFloat(wParam, NULL);
    parameter_t *weights = parameterInit(wParam, wGrad);

    layer_t *linear = buildBorrowedLinearLayer(weights, NULL, layerQ);
    layer_t *model[] = {linear};

    quantization_t *momentumQ = quantizationInitBfp(8, 8, HALF_AWAY);
    optimizer_t *optim =
        sgdMCreateOptim(0.1f, 0.9f, 0.0f, &MODEL_CHAIN(model, 1), momentumQ,
                        (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});

    /* CAPTURE -> free -> assert (file convention). */
    tensor_t *state = optim->states[0]->stateBuffers[0];
    qtype_t stateType = state->quantization->type;
    bfpQConfig_t *stateQC = state->quantization->qConfig;
    size_t stateNumGroups = stateQC->numGroups;
    uint8_t stateExp = stateQC->exponents[0];
    bool codesAllZero = true;
    for (size_t i = 0; i < 8; i++) { /* 8 elements x 8-bit mantissas = 8 packed bytes */
        if (((uint8_t *)state->data)[i] != 0) {
            codesAllZero = false;
        }
    }
    freeOptim(optim);
    freeLinearLayer(linear);
    freeQuantization(momentumQ);
    freeQuantization(layerQ);

    TEST_ASSERT_EQUAL_INT(BFP, stateType);
    TEST_ASSERT_EQUAL_size_t(1, stateNumGroups);
    TEST_ASSERT_EQUAL_UINT8(127, stateExp); /* bias = 2^(8-1)-1: zero-state */
    TEST_ASSERT_TRUE_MESSAGE(codesAllZero,
                             "fresh BFP momentum state must have all-zero packed codes");
}

/* Grouped-BFP twin of testSgdCreateGroupedSymMomentumQuantExits above: the
 * lifted gate keeps rejecting GROUPED templates (a grouped state template
 * only fits one param's element count -- per-tensor only, #300 axis). Same
 * shape-coincidence discipline as the SYM twin: the weight's element count
 * (2*4=8) EQUALS the template's numGroups*groupSize (2*4=8), so the death
 * cannot come from the unrelated initTensor/validateBfpQConfigShape guard
 * tripping on a mismatch instead of the gate under test. */
void testSgdCreateRejectsGroupedBfpMomentum(void) {
    ASSERT_EXITS_WITH(1, {
        quantization_t *layerQ = quantizationInitFloat();
        size_t *wDims = reserveMemory(2 * sizeof(size_t));
        wDims[0] = 2;
        wDims[1] = 4;
        size_t *wOrder = reserveMemory(2 * sizeof(size_t));
        setOrderOfDimsForNewTensor(2, wOrder);
        shape_t *wShape = reserveMemory(sizeof(shape_t));
        setShape(wShape, wDims, 2, wOrder);
        tensor_t *wParam = initTensor(wShape, quantizationInitFloat(), NULL);
        tensorFillFromFloatBuffer(wParam, (float[]){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, 8);
        tensor_t *wGrad = gradInitFloat(wParam, NULL);
        parameter_t *weights = parameterInit(wParam, wGrad);

        layer_t *linear = buildBorrowedLinearLayer(weights, NULL, layerQ);
        layer_t *model[] = {linear};

        quantization_t *momentumQ = quantizationInitBfpGrouped(8, 8, HALF_AWAY, 2, 4);
        sgdMCreateOptim(0.1f, 0.9f, 0.0f, &MODEL_CHAIN(model, 1), momentumQ,
                        (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});
    });
}

/* ---- Group-quant PR3 Task 4: SGD updates a grouped-SYM param -------------
 *
 * The update opSpecs now declare the param's groupedSymOperandPos, so the
 * EXISTING funnel machinery does the requant -- no new C-side conversion
 * code: the FLOAT32 prologue dequants the grouped param per-group
 * (convertSymTensorToFloat32Tensor's grouped path, PR2 Task 2), the kernel
 * runs its usual float32 arithmetic, and the OUT_WRITE epilogue re-derives
 * fresh per-group absmax scales (packFloatBufferAsSym's grouped path).
 * Gold values come from generate_expected_sgd_grouped.py, whose module
 * docstring discloses the exact op sequence each fixture emulates.
 * writeBackRounding is set to the deterministic HALF_AWAY opt-out (#279) so
 * the comparison is bit-exact -- factories default to seeded SR_HALF_AWAY,
 * which the gold generator does NOT emulate (consistent with every other
 * goldgen script in this tree). RED before Task 4's pos declarations: the
 * funnel's grouped-operand gate (ExecuteOp.c ~:269) fail-fasts with
 * "reached an op without a matching groupedSymOperandPos declaration". */

/* Builds a 1-D grouped-SYM tensor (n elements) with EXACT mantissas/scales
 * from a gold fixture -- direct low-level construction (NOT FLOAT32-init +
 * requantizeTensorInPlace, since the gold pins SPECIFIC mantissas a fresh
 * absmax pass would not necessarily reproduce). Mirrors UnitTestLinear.c's
 * buildGroupedFixtureLayer. Caller frees via freeTensor. */
static tensor_t *buildGroupedSymParam1D(const int32_t *mantissas, const float *scales, size_t n,
                                        size_t groupSize, size_t numGroups, uint8_t qBits) {
    size_t *dims = reserveMemory(1 * sizeof(size_t));
    dims[0] = n;
    size_t *order = reserveMemory(1 * sizeof(size_t));
    setOrderOfDimsForNewTensor(1, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, dims, 1, order);
    tensor_t *t =
        initTensor(shape, quantizationInitSymGrouped(qBits, HALF_AWAY, numGroups, groupSize), NULL);
    byteConversion((uint8_t *)mantissas, 32, t->data, qBits, n);
    symQConfig_t *qc = t->quantization->qConfig;
    for (size_t g = 0; g < numGroups; g++) {
        qc->scales[g] = odtTestScale(scales[g]);
    }
    return t;
}

void testSgdStepGroupedSymParamMatchesGold(void) {
    /* momentumFactor == 0 -- the single-op fast path (sgdUpdateKernel
     * {param, grad}, param declared at groupedSymOperandPos==1). */
    tensor_t *p = buildGroupedSymParam1D(sgdGroupedStep0ParamMantissas, sgdGroupedStep0ParamScales,
                                         6, (size_t)sgdGroupedGroupSize,
                                         (size_t)sgdGroupedNumGroups, (uint8_t)sgdGroupedQBits);
    tensor_t *g = gradInitFloat(p, NULL);
    tensorFillFromFloatBuffer(g, sgdGroupedStep0Grad, 6);
    parameter_t *param = parameterInit(p, g);

    sgd_t sgd;
    sgdInit(&sgd, sgdGroupedStep0Lr, 0.0f, sgdGroupedStep0WeightDecay,
            (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});
    parameter_t *params[1] = {param};
    optimImpl_t impl = {.sgd = &sgd};
    optimizer_t optim = {.parameter = params,
                         .states = NULL,
                         .sizeStates = 1,
                         .impl = &impl,
                         /* #279 explicit opt-out: deterministic write-back for
                          * a bit-exact gold (factories default to seeded
                          * SR_HALF_AWAY). */
                         .writeBackRounding = HALF_AWAY};

    sgdStepM(&optim, NULL);

    /* CAPTURE -> free -> assert (file convention). */
    int32_t mant[6];
    unpackSignExtend(p->data, (size_t)sgdGroupedQBits, 0, mant, 6);
    float scale0 = odtScaleToFloat(((symQConfig_t *)p->quantization->qConfig)->scales[0]);
    float scale1 = odtScaleToFloat(((symQConfig_t *)p->quantization->qConfig)->scales[1]);
    freeParameter(param);

    for (size_t i = 0; i < 6; i++) {
        TEST_ASSERT_EQUAL_INT32(sgdGroupedStep0NewMantissas[i], mant[i]);
    }
    TEST_ASSERT_EQUAL_FLOAT(sgdGroupedStep0NewScales[0], scale0);
    TEST_ASSERT_EQUAL_FLOAT(sgdGroupedStep0NewScales[1], scale1);
}

void testSgdStepGroupedSymParamMomentumMatchesGold(void) {
    /* momentumFactor > 0 on a FLOAT32 state and grad: sgdStepM runs the fused
     * op ({param, state, grad}, the param declared at position 1, the new
     * state written as its auxOut). The gold emulates the two-op sequence
     * (state op, then param op; generate_expected_sgd_grouped.py's module
     * docstring), whose bits the fused op gives: the FLOAT32 state write never
     * rounds. The state stays per-tensor FLOAT32. */
    tensor_t *p = buildGroupedSymParam1D(
        sgdGroupedMomentumParamMantissas, sgdGroupedMomentumParamScales, 6,
        (size_t)sgdGroupedGroupSize, (size_t)sgdGroupedNumGroups, (uint8_t)sgdGroupedQBits);
    tensor_t *g = gradInitFloat(p, NULL);
    tensorFillFromFloatBuffer(g, sgdGroupedMomentumGrad, 6);
    parameter_t *param = parameterInit(p, g);

    tensor_t *state = buildFloatTensor1D(sgdGroupedMomentumStatePrev, 6);

    sgd_t sgd;
    sgdInit(&sgd, sgdGroupedMomentumLr, sgdGroupedMomentumMomentum, sgdGroupedMomentumWeightDecay,
            (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});
    parameter_t *params[1] = {param};
    optimImpl_t impl = {.sgd = &sgd};
    tensor_t *stateBuffers[1] = {state};
    states_t paramStates = {.stateBuffers = stateBuffers, .statesPerParameter = 1};
    states_t *states[1] = {&paramStates};
    optimizer_t optim = {.parameter = params,
                         .states = states,
                         .sizeStates = 1,
                         .impl = &impl,
                         .writeBackRounding = HALF_AWAY};

    sgdStepM(&optim, NULL);

    /* CAPTURE -> free -> assert. */
    int32_t mant[6];
    unpackSignExtend(p->data, (size_t)sgdGroupedQBits, 0, mant, 6);
    float scale0 = odtScaleToFloat(((symQConfig_t *)p->quantization->qConfig)->scales[0]);
    float scale1 = odtScaleToFloat(((symQConfig_t *)p->quantization->qConfig)->scales[1]);
    float stateOut[6];
    memcpy(stateOut, state->data, sizeof stateOut);
    freeTensor(state);
    freeParameter(param);

    for (size_t i = 0; i < 6; i++) {
        TEST_ASSERT_EQUAL_INT32(sgdGroupedMomentumNewMantissas[i], mant[i]);
        TEST_ASSERT_EQUAL_FLOAT(sgdGroupedMomentumNewState[i], stateOut[i]);
    }
    TEST_ASSERT_EQUAL_FLOAT(sgdGroupedMomentumNewScales[0], scale0);
    TEST_ASSERT_EQUAL_FLOAT(sgdGroupedMomentumNewScales[1], scale1);
}

/* BFP epic PR3 Task 7: momentum step with a per-tensor BFP param AND a
 * per-tensor BFP momentum state -- the BFP sibling of the grouped-SYM
 * momentum gold above, same dtype-agnostic funnel wiring: the FLOAT32
 * prologue dequants BOTH BFP operands exactly (code * 2^(E-bias),
 * dequantChunkToFloat's BFP arm), the kernels run the identical float32
 * math, and each OUT_WRITE epilogue re-packs its target per-tensor with a
 * FRESH absmax exponent (packFloatBufferAsBfp). Load-bearing sequence pin:
 * op2 (sgdMParamKernel) reads the state from its freshly REQUANTIZED codes,
 * not op1's raw float result -- the gold (sym_gold.sgd_bfp_step_ref via
 * generate_expected_sgd_grouped.py) mirrors exactly that, and its
 * self-checks guarantee the fixture can observe a violation (param exponent
 * moves; both repacks change values). Both tensors reach BFP storage the
 * documented user way (FLOAT32 init + requantizeTensorInPlace,
 * docs/conventions/arithmetic-bfp.md); the fixture's canonical-input
 * self-check guarantees that requantize reproduces the generator's exact
 * input codes AND exponents bit-for-bit. writeBackRounding = HALF_AWAY
 * opt-out (#279) as in every gold here -- the generator does not emulate
 * the seeded SR factory default. */
static void runBfpMomentumGoldCase(int32_t mantissaBits, int32_t exponentBits,
                                   const float *paramValues, const float *statePrev,
                                   const float *gradValues, float lr, float momentum,
                                   float weightDecay, const int32_t *expectedParamCodes,
                                   int32_t expectedParamExp, const int32_t *expectedStateCodes,
                                   int32_t expectedStateExp) {
    quantization_t *bfpTemplate =
        quantizationInitBfp((uint8_t)mantissaBits, (uint8_t)exponentBits, HALF_AWAY);

    tensor_t *p = buildFloatTensor1D(paramValues, 6);
    requantizeTensorInPlace(p, bfpTemplate);
    tensor_t *g = gradInitFloat(p, NULL);
    tensorFillFromFloatBuffer(g, gradValues, 6);
    parameter_t *param = parameterInit(p, g);

    tensor_t *state = buildFloatTensor1D(statePrev, 6);
    requantizeTensorInPlace(state, bfpTemplate);
    freeQuantization(bfpTemplate);

    sgd_t sgd;
    sgdInit(&sgd, lr, momentum, weightDecay,
            (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});
    parameter_t *params[1] = {param};
    optimImpl_t impl = {.sgd = &sgd};
    tensor_t *stateBuffers[1] = {state};
    states_t paramStates = {.stateBuffers = stateBuffers, .statesPerParameter = 1};
    states_t *states[1] = {&paramStates};
    optimizer_t optim = {.parameter = params,
                         .states = states,
                         .sizeStates = 1,
                         .impl = &impl,
                         .writeBackRounding = HALF_AWAY};

    sgdStepM(&optim, NULL);

    /* CAPTURE -> free -> assert. */
    int32_t paramCodes[6], stateCodes[6];
    unpackSignExtend(p->data, (size_t)mantissaBits, 0, paramCodes, 6);
    unpackSignExtend(state->data, (size_t)mantissaBits, 0, stateCodes, 6);
    int32_t paramExp = (int32_t)((bfpQConfig_t *)p->quantization->qConfig)->exponents[0];
    int32_t stateExp = (int32_t)((bfpQConfig_t *)state->quantization->qConfig)->exponents[0];
    freeTensor(state);
    freeParameter(param);

    for (size_t i = 0; i < 6; i++) {
        TEST_ASSERT_EQUAL_INT32(expectedParamCodes[i], paramCodes[i]);
        TEST_ASSERT_EQUAL_INT32(expectedStateCodes[i], stateCodes[i]);
    }
    TEST_ASSERT_EQUAL_INT32_MESSAGE(expectedParamExp, paramExp,
                                    "param write-back must derive the PARAM's own exponent");
    TEST_ASSERT_EQUAL_INT32_MESSAGE(expectedStateExp, stateExp,
                                    "state write-back must derive the STATE's own exponent");
}

void testSgdStepBfpParamBfpMomentumMatchesGold(void) {
    runBfpMomentumGoldCase(sgdBfpMomMantissaBits, sgdBfpMomExponentBits, sgdBfpMomParamValues,
                           sgdBfpMomStatePrev, sgdBfpMomGrad, sgdBfpMomLr, sgdBfpMomMomentum,
                           sgdBfpMomWeightDecay, sgdBfpMomNewParamCodes, sgdBfpMomNewParamExp,
                           sgdBfpMomNewStateCodes, sgdBfpMomNewStateExp);
}

/* #420 C3: the state-binade-cross twin of the fixture above. In V1 the param
 * and the state both land on stored exponent 121, so the two exponent
 * asserts are interchangeable -- a param/state exponent CROSS-WIRING passes,
 * and the state-exponent assert can only fail transitively through the
 * codes. V2's operands are picked (generator-asserted, not assumed) so the
 * two final exponents are three binades apart -- param 119 -> 120, state
 * 122 -> 123 -- which makes each exponent assert kill on its own. Everything
 * else, including the load-bearing "op2 reads the REQUANTIZED state" pin, is
 * V1's. */
void testSgdStepBfpParamBfpMomentumStateBinadeCrossMatchesGold(void) {
    runBfpMomentumGoldCase(sgdBfpMomV2MantissaBits, sgdBfpMomV2ExponentBits, sgdBfpMomV2ParamValues,
                           sgdBfpMomV2StatePrev, sgdBfpMomV2Grad, sgdBfpMomV2Lr,
                           sgdBfpMomV2Momentum, sgdBfpMomV2WeightDecay, sgdBfpMomV2NewParamCodes,
                           sgdBfpMomV2NewParamExp, sgdBfpMomV2NewStateCodes,
                           sgdBfpMomV2NewStateExp);
}

/* ---- Group-quant PR4 (Task 3): SGD updates a grouped-ASYM param ----------
 *
 * Same funnel wiring as the grouped-SYM tests above (the pos declarations in
 * Sgd.c are dtype-agnostic): the FLOAT32 prologue dequants the grouped ASYM
 * param per-group AFFINE ((code - zp[g]) * scale[g],
 * convertAsymTensorToFloatTensor's grouped path, Task 2), the kernel runs
 * the identical float32 update, and the OUT_WRITE epilogue re-derives a
 * fresh NUDGED code-domain grid PER GROUP (quantizeFloatToAsym's grouped
 * path): scales AND zeroPoints both move each step, so all three are pinned
 * exactly. Golds from generate_expected_sgd_grouped.py's asymStep0 fixture
 * (its self-checks pin pre/post zp distinctness and group-collapse
 * discriminability). */

/* Grouped-ASYM sibling of buildGroupedSymParam1D: packed non-negative codes
 * (byteConversion, no sign bit) + per-group scales AND code-domain
 * zeroPoints written directly. */
static tensor_t *buildGroupedAsymParam1D(const int32_t *codes, const float *scales,
                                         const int32_t *zps, size_t n, size_t groupSize,
                                         size_t numGroups, uint8_t qBits) {
    size_t *dims = reserveMemory(1 * sizeof(size_t));
    dims[0] = n;
    size_t *order = reserveMemory(1 * sizeof(size_t));
    setOrderOfDimsForNewTensor(1, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, dims, 1, order);
    tensor_t *t = initTensor(
        shape, quantizationInitAsymGrouped(qBits, HALF_AWAY, numGroups, groupSize), NULL);
    byteConversion((uint8_t *)codes, 32, t->data, qBits, n);
    asymQConfig_t *qc = t->quantization->qConfig;
    for (size_t g = 0; g < numGroups; g++) {
        qc->scales[g] = odtTestScale(scales[g]);
        qc->zeroPoints[g] = (uint16_t)zps[g];
    }
    return t;
}

void testSgdStepGroupedAsymParamMatchesGold(void) {
    /* momentumFactor == 0 -- the single-op fast path (sgdUpdateKernel
     * {param, grad}, param declared at groupedSymOperandPos==1), on a
     * grouped-ASYM param. */
    tensor_t *p = buildGroupedAsymParam1D(
        sgdGroupedAsymStep0ParamCodes, sgdGroupedAsymStep0ParamScales, sgdGroupedAsymStep0ParamZps,
        6, (size_t)sgdGroupedGroupSize, (size_t)sgdGroupedNumGroups, (uint8_t)sgdGroupedQBits);
    tensor_t *g = gradInitFloat(p, NULL);
    tensorFillFromFloatBuffer(g, sgdGroupedAsymStep0Grad, 6);
    parameter_t *param = parameterInit(p, g);

    sgd_t sgd;
    sgdInit(&sgd, sgdGroupedAsymStep0Lr, 0.0f, sgdGroupedAsymStep0WeightDecay,
            (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});
    parameter_t *params[1] = {param};
    optimImpl_t impl = {.sgd = &sgd};
    optimizer_t optim = {.parameter = params,
                         .states = NULL,
                         .sizeStates = 1,
                         .impl = &impl,
                         /* #279 explicit opt-out: deterministic write-back for
                          * a bit-exact gold (factories default to seeded
                          * SR_HALF_AWAY). */
                         .writeBackRounding = HALF_AWAY};

    sgdStepM(&optim, NULL);

    /* CAPTURE -> free -> assert (file convention). Codes are non-negative:
     * zero-extend readback (byteConversion widen), no sign restore. */
    int32_t codes[6] = {0};
    byteConversion(p->data, (size_t)sgdGroupedQBits, (uint8_t *)codes, 32, 6);
    asymQConfig_t *qc = p->quantization->qConfig;
    float scale0 = odtScaleToFloat(qc->scales[0]);
    float scale1 = odtScaleToFloat(qc->scales[1]);
    int32_t zp0 = (int32_t)qc->zeroPoints[0];
    int32_t zp1 = (int32_t)qc->zeroPoints[1];
    freeParameter(param);

    for (size_t i = 0; i < 6; i++) {
        TEST_ASSERT_EQUAL_INT32(sgdGroupedAsymStep0NewCodes[i], codes[i]);
    }
    TEST_ASSERT_EQUAL_FLOAT(sgdGroupedAsymStep0NewScales[0], scale0);
    TEST_ASSERT_EQUAL_FLOAT(sgdGroupedAsymStep0NewScales[1], scale1);
    TEST_ASSERT_EQUAL_INT32(sgdGroupedAsymStep0NewZps[0], zp0);
    TEST_ASSERT_EQUAL_INT32(sgdGroupedAsymStep0NewZps[1], zp1);
}

/* ASYM twin of testSgdCreateGroupedSymMomentumQuantExits: the momentum-state
 * carrier gate must reject a grouped ASYM template exactly like the grouped
 * SYM one -- getQLike would otherwise deep-clone the grouped grid into a
 * momentum buffer (its ASYM arm copies scales AND zeroPoints), a state the
 * carrier contract never admits (#300 axis). Same
 * shape-coincidence discipline as the SYM twin: the weight's element count
 * (2*4=8) EQUALS the template's numGroups*groupSize so the death cannot come
 * from the unrelated attach-time shape guard. */
void testSgdCreateGroupedAsymMomentumQuantExits(void) {
    ASSERT_EXITS_WITH(1, {
        quantization_t *layerQ = quantizationInitFloat();
        size_t *wDims = reserveMemory(2 * sizeof(size_t));
        wDims[0] = 2;
        wDims[1] = 4;
        size_t *wOrder = reserveMemory(2 * sizeof(size_t));
        setOrderOfDimsForNewTensor(2, wOrder);
        shape_t *wShape = reserveMemory(sizeof(shape_t));
        setShape(wShape, wDims, 2, wOrder);
        tensor_t *wParam = initTensor(wShape, quantizationInitFloat(), NULL);
        tensorFillFromFloatBuffer(wParam, (float[]){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, 8);
        tensor_t *wGrad = gradInitFloat(wParam, NULL);
        parameter_t *weights = parameterInit(wParam, wGrad);

        layer_t *linear = buildBorrowedLinearLayer(weights, NULL, layerQ);
        layer_t *model[] = {linear};

        quantization_t *momentumQ = quantizationInitAsymGrouped(4, HALF_AWAY, 2, 4);
        sgdMCreateOptim(0.1f, 0.9f, 0.0f, &MODEL_CHAIN(model, 1), momentumQ,
                        (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});
    });
}

/* ---- the update keys of the optimizer step (#4) ---- */

/* Expected values from the Python mirror (PARAM 19, OP 7, OUT 10, SCALE 20
 * spelled as numbers), repository root:
 *   uv run python -c "from examples._shared.keyed_rng import (fold, key_from_seed as kfs,
 *   open_stream as o); u = kfs(0x0b7e); op = lambda p, k: fold(fold(u, 19, p), 7, k); print(
 *   [hex(w) for w in op(1, 1)]); print([hex(o(fold(op(p, k), 10, 0)))
 *   for (p, k) in ((0, 1), (1, 1), (0, 0), (0, 2))]); print(hex(o(fold(fold(u, 19, 1), 20, 0))))"
 * Each check also compares with the explicit rngFold chain. */
#define UPDATE_KEY_TEST_SEED 0x0b7eu
#define SGD_CELL_RECORDS 4

/* An update op's key is the update key folded with (PARAM, p), then (OP, k). */
void testOptimizerUpdateOpKeyFoldsTheParamThenTheOp(void) {
    const rngKey_t updateKey = rngKeyFromSeed(UPDATE_KEY_TEST_SEED);
    rngKey_t storage;

    const rngKey_t *key = optimizerUpdateOpKey(&updateKey, 1u, 1u, &storage);

    TEST_ASSERT_EQUAL_PTR(&storage, key);
    rngKey_t chain = rngFold(rngFold(updateKey, RNG_TAG_PARAM, 1u), RNG_TAG_OP, 1u);
    TEST_ASSERT_EQUAL_HEX32(chain.w[0], storage.w[0]);
    TEST_ASSERT_EQUAL_HEX32(chain.w[1], storage.w[1]);
    TEST_ASSERT_EQUAL_HEX32(0x5a6e3440u, storage.w[0]);
    TEST_ASSERT_EQUAL_HEX32(0xa8bd4dc8u, storage.w[1]);
}

/* A gradient mean-scale draws from the update key folded with (PARAM, p),
 * then (SCALE, 0). */
void testOptimizerScaleStreamOpensTheScaleKeyOfTheParam(void) {
    const rngKey_t updateKey = rngKeyFromSeed(UPDATE_KEY_TEST_SEED);
    rngStream_t storage;

    rngStream_t *stream = optimizerScaleStream(&updateKey, 1u, &storage);

    TEST_ASSERT_EQUAL_PTR(&storage, stream);
    rngKey_t chain = rngFold(rngFold(updateKey, RNG_TAG_PARAM, 1u), RNG_TAG_SCALE, 0u);
    TEST_ASSERT_EQUAL_HEX32(rngOpen(chain).state, storage.state);
    TEST_ASSERT_EQUAL_HEX32(0x07e65303u, storage.state);
}

/* Without an update key there is no op key and no stream; storage is left alone. */
void testOptimizerUpdateKeysAreNullWithoutAnUpdateKey(void) {
    rngKey_t key = {{0xdeadbeefu, 0xdeadbeefu}};
    rngStream_t stream = {.state = 0xdeadbeefu};

    TEST_ASSERT_NULL(optimizerUpdateOpKey(NULL, 1u, 1u, &key));
    TEST_ASSERT_NULL(optimizerScaleStream(NULL, 1u, &stream));
    TEST_ASSERT_EQUAL_HEX32(0xdeadbeefu, key.w[0]);
    TEST_ASSERT_EQUAL_HEX32(0xdeadbeefu, stream.state);
}

typedef struct {
    bool hasStream;
    uint32_t state;
} sgdCellRecord_t;

static sgdCellRecord_t sgdCellRecords[SGD_CELL_RECORDS];
static size_t sgdCellRecordCount;
static conversionFunction_t sgdSavedCell;

/* Records the stream, then runs the real [FLOAT32][SYM_INT32] cell: every
 * OUT_WRITE of a SYM_INT32 param or state passes here. */
static void sgdRecordingCell(tensor_t *in, tensor_t *out, rngStream_t *rs) {
    if (sgdCellRecordCount < SGD_CELL_RECORDS) {
        sgdCellRecords[sgdCellRecordCount].hasStream = rs != NULL;
        sgdCellRecords[sgdCellRecordCount].state = (rs != NULL) ? rs->state : 0u;
    }
    sgdCellRecordCount++;
    sgdSavedCell(in, out, rs);
}

static void sgdInstallRecordingCell(void) {
    sgdSavedCell = conversionMatrix[FLOAT32][SYM_INT32];
    conversionMatrix[FLOAT32][SYM_INT32] = sgdRecordingCell;
    sgdCellRecordCount = 0;
}

static void sgdRestoreCell(void) {
    conversionMatrix[FLOAT32][SYM_INT32] = sgdSavedCell;
}

static void assertUpdateOutStream(size_t record, rngKey_t updateKey, uint32_t param, uint32_t op,
                                  uint32_t pythonState) {
    rngKey_t opKey = rngFold(rngFold(updateKey, RNG_TAG_PARAM, param), RNG_TAG_OP, op);
    TEST_ASSERT_TRUE(sgdCellRecords[record].hasStream);
    TEST_ASSERT_EQUAL_HEX32(rngOpen(rngFold(opKey, RNG_TAG_OUT, 0u)).state,
                            sgdCellRecords[record].state);
    TEST_ASSERT_EQUAL_HEX32(pythonState, sgdCellRecords[record].state);
}

/* One stateless SGD step over two SYM_INT32 params. */
static void stepTwoSymParams(const rngKey_t *updateKey) {
    parameter_t *params[2] = {buildSymDeadZoneFixture(HALF_AWAY, 0.1f),
                              buildSymDeadZoneFixture(HALF_AWAY, 0.1f)};
    sgd_t sgd;
    sgdInit(&sgd, 0.1f, 0.f, 0.f, (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});
    optimImpl_t impl = {.sgd = &sgd};
    optimizer_t optim = {.type = SGD_M,
                         .impl = &impl,
                         .parameter = params,
                         .states = NULL,
                         .sizeStates = 2,
                         .writeBackRounding = SR_HALF_AWAY};
    sgdInstallRecordingCell();

    sgdStepM(&optim, updateKey);

    sgdRestoreCell();
    freeParameter(params[0]);
    freeParameter(params[1]);
}

/* Stateless SGD writes param p back under (PARAM, p)/(OP, 1): the param
 * write is OP 1 on both SGD paths. */
void testSgdStepWritesEachParamBackUnderItsUpdateOpKey(void) {
    const rngKey_t updateKey = rngKeyFromSeed(UPDATE_KEY_TEST_SEED);

    stepTwoSymParams(&updateKey);

    TEST_ASSERT_EQUAL_UINT32(2u, (uint32_t)sgdCellRecordCount);
    assertUpdateOutStream(0, updateKey, 0u, 1u, 0x08a6cedfu);
    assertUpdateOutStream(1, updateKey, 1u, 1u, 0xb26eb23au);
}

static void stepSymParamSrWithoutAKey(void) {
    parameter_t *params[1] = {buildSymDeadZoneFixture(HALF_AWAY, 0.1f)};
    sgd_t sgd;
    sgdInit(&sgd, 0.1f, 0.f, 0.f, (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});
    optimImpl_t impl = {.sgd = &sgd};
    optimizer_t optim = {.type = SGD_M,
                         .impl = &impl,
                         .parameter = params,
                         .states = NULL,
                         .sizeStates = 1,
                         .writeBackRounding = SR_HALF_AWAY};
    optimizerStep(&optim, NULL);
}

/* No key, no randomness: an SR write-back into a SYM_INT32 param without an
 * update key stops at its first rounding (a FLOAT32 param never draws:
 * testSgdFloat32SrWriteBackStepsWithoutAnUpdateKey). */
void testOptimizerStepWithoutAnUpdateKeyExitsOnAnSrWriteBack(void) {
    ASSERT_EXITS_WITH_OUTPUT(1, "roundByMode: SR rounding without a stream",
                             stepSymParamSrWithoutAKey());
}

/* Momentum SGD writes the state first (OP 0), then the param (OP 1). */
void testSgdMomentumStepWritesStateThenParamUnderTheirOpKeys(void) {
    const rngKey_t updateKey = rngKeyFromSeed(UPDATE_KEY_TEST_SEED);
    parameter_t *param = buildSymDeadZoneFixture(HALF_AWAY, 0.1f);
    size_t *sDims = reserveMemory(sizeof(size_t));
    sDims[0] = 2;
    size_t *sOrder = reserveMemory(sizeof(size_t));
    setOrderOfDimsForNewTensor(1, sOrder);
    shape_t *sShape = reserveMemory(sizeof(shape_t));
    setShape(sShape, sDims, 1, sOrder);
    tensor_t *state = initTensor(sShape, quantizationInitSymInt32(HALF_AWAY), NULL);
    tensor_t *stateBuffers[1] = {state};
    states_t st = {.stateBuffers = stateBuffers, .statesPerParameter = 1};
    states_t *stArr[1] = {&st};
    parameter_t *params[1] = {param};
    sgd_t sgd;
    sgdInit(&sgd, 0.1f, 0.25f, 0.f,
            (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});
    optimImpl_t impl = {.sgd = &sgd};
    optimizer_t optim = {.type = SGD_M,
                         .impl = &impl,
                         .parameter = params,
                         .states = stArr,
                         .sizeStates = 1,
                         .writeBackRounding = SR_HALF_AWAY};
    sgdInstallRecordingCell();

    sgdStepM(&optim, &updateKey);

    sgdRestoreCell();
    freeTensor(state);
    freeParameter(param);
    TEST_ASSERT_EQUAL_UINT32(2u, (uint32_t)sgdCellRecordCount);
    assertUpdateOutStream(0, updateKey, 0u, 0u, 0xba8218a2u);
    assertUpdateOutStream(1, updateKey, 0u, 1u, 0x08a6cedfu);
}

#define PIN_N 8
#define PIN_PARAMS 7

/* A FLOAT32 tensor of PIN_N values, requantized into `q` (NULL keeps FLOAT32;
 * `q` is freed here). */
static tensor_t *pinTensor(const float *values, quantization_t *q) {
    tensor_t *t = buildFloatTensor1D(values, PIN_N);
    if (q != NULL) {
        requantizeTensorInPlace(t, q);
        freeQuantization(q);
    }
    return t;
}

static void pinDequantBits(tensor_t *t, uint32_t bits[PIN_N]) {
    tensor_t view;
    quantization_t viewQ;
    initFloat32Quantization(&viewQ);
    float values[PIN_N];
    setTensorValuesForConversion((uint8_t *)values, &viewQ, t, &view);
    convertTensor(t, &view, NULL);
    memcpy(bits, values, sizeof(values));
}

/* HALF_EVEN write-back: plain SGD (lr 1, no momentum, no weight decay) moves params 7, 1, 2, 3,
 * -1, -2, -3, -7 by 0, -0.5, ..., 0 onto 7, 0.5, 1.5, 2.5, -0.5, -1.5, -2.5, -7. On a SYM@4 or
 * BFP m=4 grid of step 1 every inner value is a tie, so the stored codes must be the even
 * neighbours. Covered: the float update op's OUT_WRITE into SYM and into BFP, and the native
 * integer BFP update (BFP param and BFP grad). No update key: the write-back must not draw. */
void testSgdHalfEvenWriteBackRoundsTiesToEven(void) {
    static const float paramValues[PIN_N] = {7.f, 1.f, 2.f, 3.f, -1.f, -2.f, -3.f, -7.f};
    static const float gradValues[PIN_N] = {0.f, 0.5f, 0.5f, 0.5f, -0.5f, -0.5f, -0.5f, 0.f};
    enum { N_PARAMS = 3 };
    tensor_t *p[N_PARAMS] = {
        pinTensor(paramValues, quantizationInitSym(4, HALF_AWAY)),
        pinTensor(paramValues, quantizationInitBfp(4, 8, HALF_AWAY)),
        pinTensor(paramValues, quantizationInitBfp(4, 8, HALF_AWAY)),
    };
    tensor_t *g[N_PARAMS] = {
        pinTensor(gradValues, NULL),
        pinTensor(gradValues, NULL),
        pinTensor(gradValues, quantizationInitBfp(4, 8, HALF_AWAY)),
    };
    parameter_t *params[N_PARAMS];
    for (size_t i = 0; i < N_PARAMS; i++) {
        params[i] = parameterInit(p[i], g[i]);
    }
    sgd_t sgd;
    sgdInit(&sgd, 1.0f, 0.0f, 0.0f,
            (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});
    optimImpl_t impl = {.sgd = &sgd};
    optimizer_t optim = {.type = SGD_M,
                         .impl = &impl,
                         .parameter = params,
                         .states = NULL,
                         .sizeStates = N_PARAMS,
                         .writeBackRounding = SR_HALF_AWAY};
    optimizerSetWriteBackRounding(&optim, HALF_EVEN);

    optimizerStep(&optim, NULL);

    float got[N_PARAMS][PIN_N];
    for (size_t i = 0; i < N_PARAMS; i++) {
        pinDequantBits(p[i], (uint32_t *)got[i]);
        freeParameter(params[i]);
    }
    static const float even[PIN_N] = {7.f, 0.f, 2.f, 2.f, 0.f, -2.f, -2.f, -7.f};
    for (size_t i = 0; i < N_PARAMS; i++) {
        TEST_ASSERT_EQUAL_FLOAT_ARRAY(even, got[i], PIN_N);
    }
}

/* Momentum SGD with FLOAT32 state, SR write-back under an update key, nonzero
 * weight decay, two steps (the state feeds back), over every param dtype a
 * FLOAT32 state serves: FLOAT32, SYM, grouped SYM, grouped ASYM, BFP, and SYM
 * and BFP params on quantized grads. The goldens are bit patterns captured
 * from the two-op path (state op, then param op); lr, momentum and weight
 * decay are powers of two, so every product is exact and FMA contraction
 * cannot move them. */
void testSgdMomentumFloatStateStepPinsParamAndStateBits(void) {
    static const float paramValues[PIN_N] = {0.91f,  -0.37f, 0.052f, -1.2f,
                                             0.333f, 0.71f,  -0.08f, 0.44f};
    static const float gradValues[PIN_N] = {0.21f,  -0.013f, 0.4f,  0.077f,
                                            -0.31f, 0.0042f, 0.19f, -0.26f};
    static const float stateValues[PIN_N] = {0.05f,  -0.11f, 0.02f,  0.3f,
                                             -0.07f, 0.013f, -0.22f, 0.09f};
    tensor_t *p[PIN_PARAMS] = {
        pinTensor(paramValues, NULL),
        pinTensor(paramValues, quantizationInitSym(8, HALF_AWAY)),
        pinTensor(paramValues, quantizationInitSymGrouped(8, HALF_AWAY, 2, 4)),
        pinTensor(paramValues, quantizationInitAsymGrouped(8, HALF_AWAY, 2, 4)),
        pinTensor(paramValues, quantizationInitBfp(8, 8, HALF_AWAY)),
        pinTensor(paramValues, quantizationInitSym(8, HALF_AWAY)),
        pinTensor(paramValues, quantizationInitBfp(8, 8, HALF_AWAY)),
    };
    tensor_t *g[PIN_PARAMS];
    for (size_t i = 0; i < 5; i++) {
        g[i] = pinTensor(gradValues, NULL);
    }
    g[5] = pinTensor(gradValues, quantizationInitSym(8, HALF_AWAY));
    g[6] = pinTensor(gradValues, quantizationInitBfp(8, 8, HALF_AWAY));

    parameter_t *params[PIN_PARAMS];
    tensor_t *stateTensors[PIN_PARAMS];
    tensor_t *stateBuffers[PIN_PARAMS][1];
    states_t st[PIN_PARAMS];
    states_t *stArr[PIN_PARAMS];
    for (size_t i = 0; i < PIN_PARAMS; i++) {
        params[i] = parameterInit(p[i], g[i]);
        stateTensors[i] = pinTensor(stateValues, NULL);
        stateBuffers[i][0] = stateTensors[i];
        st[i] = (states_t){.stateBuffers = stateBuffers[i], .statesPerParameter = 1};
        stArr[i] = &st[i];
    }
    sgd_t sgd;
    sgdInit(&sgd, 0.125f, 0.5f, 0.0625f,
            (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});
    optimImpl_t impl = {.sgd = &sgd};
    optimizer_t optim = {.type = SGD_M,
                         .impl = &impl,
                         .parameter = params,
                         .states = stArr,
                         .sizeStates = PIN_PARAMS,
                         .writeBackRounding = SR_HALF_AWAY};

    for (uint64_t step = 0; step < 2; step++) {
        const rngKey_t updateKey = rngKeyFromSeed(UPDATE_KEY_TEST_SEED + step);
        sgdStepM(&optim, &updateKey);
    }

    uint32_t paramBits[PIN_PARAMS][PIN_N];
    uint32_t stateBits[PIN_PARAMS][PIN_N];
    for (size_t i = 0; i < PIN_PARAMS; i++) {
        pinDequantBits(p[i], paramBits[i]);
        memcpy(stateBits[i], stateTensors[i]->data, sizeof(stateBits[i]));
        freeTensor(stateTensors[i]);
        freeParameter(params[i]);
    }

    static const uint32_t expectedParamBits[PIN_PARAMS][PIN_N] = {
        {0x3f527ba4u, 0xbeb26cf2u, 0xbd9a98f6u, 0xbf9d42d2u, 0x3edbf6c3u, 0x3f319365u, 0xbdefd999u,
         0x3f01087bu},
        {0x3f500aa0u, 0xbeb25240u, 0xbd8ab1c0u, 0xbf9d44fcu, 0x3ed9f2c0u, 0x3f325240u, 0xbdedc300u,
         0x3f0343a8u},
        {0x3f5284a8u, 0xbeb74650u, 0xbd9e8200u, 0xbf9d44fcu, 0x3edfbb00u, 0x3f319608u, 0xbdeaeac0u,
         0x3f00a520u},
        {0x3f4ff478u, 0xbeb53040u, 0xbd943ec0u, 0xbf9d82acu, 0x3eda2698u, 0x3f317374u, 0xbdf0f150u,
         0x3f016cdeu},
        {0x3f540000u, 0xbeb00000u, 0xbdc00000u, 0xbf9c0000u, 0x3ee00000u, 0x3f300000u, 0xbde00000u,
         0x3f000000u},
        {0x3f527210u, 0xbeb73620u, 0xbd9e7400u, 0xbf9d3718u, 0x3ed9df80u, 0x3f324280u, 0xbdedae00u,
         0x3f00be40u},
        {0x3f500000u, 0xbeb00000u, 0xbda00000u, 0xbfa00000u, 0x3ed80000u, 0x3f2c0000u, 0xbe000000u,
         0x3ef80000u},
    };
    static const uint32_t expectedStateBits[PIN_PARAMS][PIN_N] = {
        {0x3ed23148u, 0xbda5d687u, 0x3f1b4d2fu, 0x3d9d4fdfu, 0xbee5c25eu, 0x3d9aff48u, 0x3e633d70u,
         0xbea64a3du},
        {0x3ed1d688u, 0xbda54ce2u, 0x3f1b7cb5u, 0x3d9d4e35u, 0xbee61396u, 0x3d9a9aacu, 0x3e63927au,
         0xbea600e7u},
        {0x3ed2252au, 0xbda6876au, 0x3f1b5564u, 0x3d9d4e35u, 0xbee5a01au, 0x3d9b006eu, 0x3e635890u,
         0xbea6360cu},
        {0x3ed21446u, 0xbda64e14u, 0x3f1b46f5u, 0x3d9cd823u, 0xbee5e6aeu, 0x3d9adebeu, 0x3e632c90u,
         0xbea64d74u},
        {0x3ed22e14u, 0xbda6418au, 0x3f1b0148u, 0x3d9d24ddu, 0xbee5ca3eu, 0x3d9a8ef4u, 0x3e63051eu,
         0xbea6a8f5u},
        {0x3ed2eda6u, 0xbda549e4u, 0x3f1b55abu, 0x3d990026u, 0xbee50d48u, 0x3d9897b0u, 0x3e6200b6u,
         0xbea7671fu},
        {0x3ed2e666u, 0xbda251ecu, 0x3f1aa7aeu, 0x3d9e999au, 0xbee4b5c2u, 0x3d97a7f0u, 0x3e652e14u,
         0xbea7fae1u},
    };
    for (size_t i = 0; i < PIN_PARAMS; i++) {
        TEST_ASSERT_EQUAL_HEX32_ARRAY(expectedParamBits[i], paramBits[i], PIN_N);
        TEST_ASSERT_EQUAL_HEX32_ARRAY(expectedStateBits[i], stateBits[i], PIN_N);
    }
}

static size_t sgdDecodeCount;
static conversionFunction_t sgdSavedDecodeCell;

static void sgdCountingDecodeCell(tensor_t *in, tensor_t *out, rngStream_t *rs) {
    sgdDecodeCount++;
    sgdSavedDecodeCell(in, out, rs);
}

/* SYM_INT32 decodes during one momentum step of a SYM_INT32 param with a
 * FLOAT32 state; a SYM_INT32 grad when quantizedGrad. */
static size_t symInt32DecodesOfOneMomentumStep(bool quantizedGrad) {
    const rngKey_t updateKey = rngKeyFromSeed(UPDATE_KEY_TEST_SEED);
    parameter_t *param = buildSymDeadZoneFixture(HALF_AWAY, 0.1f);
    if (quantizedGrad) {
        quantization_t *gradQ = quantizationInitSymInt32(HALF_AWAY);
        requantizeTensorInPlace(param->grad, gradQ);
        freeQuantization(gradQ);
    }
    tensor_t *state = buildFloatTensor1D((float[]){0.5f, -0.25f}, 2);
    tensor_t *stateBuffers[1] = {state};
    states_t st = {.stateBuffers = stateBuffers, .statesPerParameter = 1};
    states_t *stArr[1] = {&st};
    parameter_t *params[1] = {param};
    sgd_t sgd;
    sgdInit(&sgd, 0.1f, 0.25f, 0.f,
            (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});
    optimImpl_t impl = {.sgd = &sgd};
    optimizer_t optim = {.type = SGD_M,
                         .impl = &impl,
                         .parameter = params,
                         .states = stArr,
                         .sizeStates = 1,
                         .writeBackRounding = SR_HALF_AWAY};
    sgdSavedDecodeCell = conversionMatrix[SYM_INT32][FLOAT32];
    conversionMatrix[SYM_INT32][FLOAT32] = sgdCountingDecodeCell;
    sgdDecodeCount = 0;

    sgdStepM(&optim, &updateKey);

    conversionMatrix[SYM_INT32][FLOAT32] = sgdSavedDecodeCell;
    freeTensor(state);
    freeParameter(param);
    return sgdDecodeCount;
}

/* With a FLOAT32 state and grad the step is one op: the param decodes once.
 * A quantized grad keeps the two ops (on this executeOp fallback one op would
 * stage param, grad and raw at once): param + grad in the state op, the param
 * again in the param op. */
void testSgdMomentumFusesOnlyWhenStateAndGradAreFloat32(void) {
    TEST_ASSERT_EQUAL_UINT32(1u, (uint32_t)symInt32DecodesOfOneMomentumStep(false));
    TEST_ASSERT_EQUAL_UINT32(3u, (uint32_t)symInt32DecodesOfOneMomentumStep(true));
}

/* A FLOAT32 param has no rounding step: an SR write-back without an update
 * key steps normally (a missing key matters only where a draw happens). */
static void stepFloat32SrWithoutAKey(void) {
    tensor_t *p = buildFloatTensor1D((float[]){1.f, -2.f}, 2);
    tensor_t *g = gradInitFloat(p, NULL);
    tensorFillFromFloatBuffer(g, (float[]){0.5f, 0.25f}, 2);
    parameter_t *param = parameterInit(p, g);
    parameter_t *params[1] = {param};
    sgd_t sgd;
    sgdInit(&sgd, 0.1f, 0.f, 0.f, (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});
    optimImpl_t impl = {.sgd = &sgd};
    optimizer_t optim = {.type = SGD_M,
                         .impl = &impl,
                         .parameter = params,
                         .states = NULL,
                         .sizeStates = 1,
                         .writeBackRounding = SR_HALF_AWAY};
    optimizerStep(&optim, NULL);
    freeParameter(param);
}

void testSgdFloat32SrWriteBackStepsWithoutAnUpdateKey(void) {
    ASSERT_EXITS_WITH_OUTPUT(0, "", stepFloat32SrWithoutAKey());
}

#define HALF_STEP_ELEMENTS 16

/* Element 0 anchors the default 12-bit scale at 100 / 2047; one step moves
 * each of elements 1..15 by half a code step, so each one is rounded by its
 * own draw of the SR write-back. */
static parameter_t *buildHalfStepParam(float lr) {
    size_t *dims = reserveMemory(sizeof(size_t));
    dims[0] = HALF_STEP_ELEMENTS;
    size_t *order = reserveMemory(sizeof(size_t));
    setOrderOfDimsForNewTensor(1, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, dims, 1, order);
    tensor_t *p = initTensor(shape, quantizationInitSymInt32(HALF_AWAY), NULL);
    float values[HALF_STEP_ELEMENTS] = {100.f};
    tensorFillFromFloatBuffer(p, values, HALF_STEP_ELEMENTS);

    const float halfStep = 0.5f * (100.f / 2047.f);
    float grads[HALF_STEP_ELEMENTS] = {0.f};
    for (size_t i = 1; i < HALF_STEP_ELEMENTS; i++) {
        grads[i] = halfStep / lr;
    }
    tensor_t *g = gradInitFloat(p, NULL);
    tensorFillFromFloatBuffer(g, grads, HALF_STEP_ELEMENTS);
    return parameterInit(p, g);
}

/* One SR step of two identical params under updateKey; codes[p] = param p. */
static void stepTwoHalfStepParams(const rngKey_t *updateKey, int32_t codes[2][HALF_STEP_ELEMENTS]) {
    const float lr = 0.1f;
    parameter_t *params[2] = {buildHalfStepParam(lr), buildHalfStepParam(lr)};
    sgd_t sgd;
    sgdInit(&sgd, lr, 0.f, 0.f, (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});
    optimImpl_t impl = {.sgd = &sgd};
    optimizer_t optim = {.type = SGD_M,
                         .impl = &impl,
                         .parameter = params,
                         .states = NULL,
                         .sizeStates = 2,
                         .writeBackRounding = SR_HALF_AWAY};

    optimizerStep(&optim, updateKey);

    for (size_t p = 0; p < 2; p++) {
        memcpy(codes[p], params[p]->param->data, sizeof(codes[p]));
        freeParameter(params[p]);
    }
}

/* The write-back draws are a function of the update key and the parameter
 * index only: the same key repeats them, another key or another parameter
 * index draws others. (The update key's own dependence on the root and the
 * update count is the training state's.) */
void testSgdSrWriteBackIsAPureFunctionOfTheUpdateKeyAndTheParam(void) {
    const rngKey_t updateKey = rngKeyFromSeed(UPDATE_KEY_TEST_SEED);
    const rngKey_t otherKey = rngKeyFromSeed(UPDATE_KEY_TEST_SEED + 1u);
    int32_t first[2][HALF_STEP_ELEMENTS];
    int32_t again[2][HALF_STEP_ELEMENTS];
    int32_t other[2][HALF_STEP_ELEMENTS];

    stepTwoHalfStepParams(&updateKey, first);
    stepTwoHalfStepParams(&updateKey, again);
    stepTwoHalfStepParams(&otherKey, other);

    TEST_ASSERT_EQUAL_INT32_ARRAY_MESSAGE(first[0], again[0], HALF_STEP_ELEMENTS,
                                          "the same key repeats param 0's codes");
    TEST_ASSERT_EQUAL_INT32_ARRAY_MESSAGE(first[1], again[1], HALF_STEP_ELEMENTS,
                                          "the same key repeats param 1's codes");
    TEST_ASSERT_FALSE_MESSAGE(memcmp(first[0], other[0], sizeof(first[0])) == 0,
                              "another update key rounds param 0 otherwise");
    TEST_ASSERT_FALSE_MESSAGE(memcmp(first[0], first[1], sizeof(first[0])) == 0,
                              "two equal params under one key round otherwise");
}

#if SIZE_MAX > UINT32_MAX
static void stepPastUint32MaxParams(void) {
    const rngKey_t updateKey = rngKeyFromSeed(UPDATE_KEY_TEST_SEED);
    optimizer_t optim = {.type = SGD_M, .sizeStates = (size_t)UINT32_MAX + 2u};
    optimizerStep(&optim, &updateKey);
}

/* rngFold's index is 32 bits wide: a keyed step over more than 2^32
 * parameters stops before it touches one. */
void testOptimizerStepExitsWhenAParameterIndexExceedsUint32Max(void) {
    ASSERT_EXITS_WITH_OUTPUT(1, "optimizerStep: parameter index exceeds UINT32_MAX",
                             stepPastUint32MaxParams());
}
#endif

/* An optimizer over no parameters (every layer frozen) under an update key:
 * there is no parameter index to check, so the check must not wrap
 * sizeStates - 1. */
static void stepNoParametersUnderAKey(void) {
    const rngKey_t updateKey = rngKeyFromSeed(UPDATE_KEY_TEST_SEED);
    sgd_t sgd;
    sgdInit(&sgd, 0.1f, 0.f, 0.f, (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});
    optimImpl_t impl = {.sgd = &sgd};
    optimizer_t optim = {
        .type = SGD_M, .impl = &impl, .sizeStates = 0, .writeBackRounding = SR_HALF_AWAY};
    optimizerStep(&optim, &updateKey);
}

/* A grad built outside gradInit can be grouped; scaling and zeroGrad would touch only
 * group 0, so the factory rejects it. */
void testSgdCreateRejectsAGroupedSymGrad(void) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    lq.weightGradAccMode = OUT_ACC_DYNAMIC_RESCALE;
    lq.biasGradAccMode = OUT_ACC_DYNAMIC_RESCALE;
    const rngKey_t initKey = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    layer_t *layer = linearLayerInit(
        &(linearInit_t){
            .inFeatures = 3, .outFeatures = 2, .bias = BIAS_FALSE, .weightInit.key = &initKey},
        &lq);
    quantization_t *grouped = quantizationInitSymGrouped(8, HALF_AWAY, 2, 3);
    requantizeTensorInPlace(layer->config->linear->weights->grad, grouped);
    layer_t *model[] = {layer};

    ASSERT_EXITS_WITH_OUTPUT(
        1, "gradients must be per-tensor",
        sgdMCreateOptim(0.1f, 0.0f, 0.0f, &MODEL_CHAIN(model, 1), NULL,
                        (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY}));

    freeLinearLayer(layer);
    freeQuantization(grouped);
    freeQuantization(q);
}

void testOptimizerStepOverNoParametersUnderAKeyDoesNotExit(void) {
    ASSERT_EXITS_WITH_OUTPUT(0, "", stepNoParametersUnderAKey());
}

/* ---- Integer momentum store on BFP state (BFP grad + BFP state) ----------
 * With a BFP gradient AND a BFP state the state op is the integer engine
 * momentumStoreBfpInPlace (mu encoded once at sgdInit), drawing on the stream
 * the funnel's OUT_WRITE re-pack used: OUT of the state op's key (op 0). The
 * param op still runs the funnel and reads the STORED new state. */

#define BFP_MOM_N 64

static tensor_t *buildBfpTensor1DBits(const float *src, size_t n, uint8_t mantissaBits) {
    tensor_t *t = buildFloatTensor1D(src, n);
    quantization_t *tq = quantizationInitBfp(mantissaBits, 8, HALF_AWAY);
    requantizeTensorInPlace(t, tq);
    freeQuantization(tq);
    return t;
}

static tensor_t *buildBfpTensor1D(const float *src, size_t n) {
    return buildBfpTensor1DBits(src, n, 8);
}

static size_t bfpPayloadBytes(const tensor_t *t) {
    const bfpQConfig_t *qc = t->quantization->qConfig;
    return (calcNumberOfElementsByTensor((tensor_t *)t) * qc->mantissaBits + 7) / 8;
}

static void copyBfpPayload(tensor_t *dst, const tensor_t *src) {
    memcpy(dst->data, src->data, bfpPayloadBytes(src));
    ((bfpQConfig_t *)dst->quantization->qConfig)->exponents[0] =
        ((const bfpQConfig_t *)src->quantization->qConfig)->exponents[0];
}

static bool bfpPayloadEqual(const tensor_t *a, const tensor_t *b) {
    return memcmp(a->data, b->data, bfpPayloadBytes(a)) == 0 &&
           ((const bfpQConfig_t *)a->quantization->qConfig)->exponents[0] ==
               ((const bfpQConfig_t *)b->quantization->qConfig)->exponents[0];
}

typedef struct {
    tensor_t *p, *g, *state;
    parameter_t *param;
    sgd_t sgd;
    optimImpl_t impl;
    parameter_t *params[1];
    tensor_t *stateBuffers[1];
    states_t st;
    states_t *stArr[1];
    optimizer_t optim;
} bfpMomFix_t;

/* One parameter: BFP8 param, grad g (BFP16, or FLOAT32 when gFloat != NULL),
 * BFP8 state (or no state at mu == 0); write-back mode wb. */
static void bfpMomFixInit(bfpMomFix_t *f, const float *pv, const float *gv, const float *gFloat,
                          const float *sv, float lr, float mu, float wd, roundingMode_t wb) {
    f->p = buildBfpTensor1D(pv, BFP_MOM_N);
    f->g = gFloat != NULL ? buildFloatTensor1D(gFloat, BFP_MOM_N)
                          : buildBfpTensor1DBits(gv, BFP_MOM_N, 16);
    f->param = parameterInit(f->p, f->g);
    f->state = sv != NULL ? buildBfpTensor1D(sv, BFP_MOM_N) : NULL;
    sgdInit(&f->sgd, lr, mu, wd, (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});
    f->impl.sgd = &f->sgd;
    f->params[0] = f->param;
    f->stateBuffers[0] = f->state;
    f->st = (states_t){.stateBuffers = f->stateBuffers, .statesPerParameter = 1};
    f->stArr[0] = &f->st;
    f->optim = (optimizer_t){.type = SGD_M,
                             .impl = &f->impl,
                             .parameter = f->params,
                             .states = sv != NULL ? f->stArr : NULL,
                             .sizeStates = 1,
                             .writeBackRounding = wb};
}

static void bfpMomFixFree(bfpMomFix_t *f) {
    if (f->state != NULL) {
        freeTensor(f->state);
    }
    freeParameter(f->param);
}

/* State BFP8 on 2^-7, gradient BFP16 on 2^-22 (all values exact). Element 1
 * separates the integer store from the float op: with mu = 58983 * 2^-16
 * (exact in float, encoded as q = 29492, e = -15) the integer sum is
 * 2 * 29492 * 2^-22 + 22936 * 2^-22 = 2.5 code steps EXACTLY (HALF_AWAY ->
 * 3), the float op's 2 * 0.9000091... + 0.6999511... = 2.49997 (-> 2). */
#define BFP_MOM_MU (58983.0f / 65536.0f)

static void bfpMomValues(float *p, float *g, float *s) {
    for (size_t i = 0; i < BFP_MOM_N; i++) {
        p[i] = 0.5f * sinf(0.37f * (float)i + 0.1f);
        g[i] = ldexpf((float)((int)((i * 53u) % 2001u) - 1000), -22);
        s[i] = ldexpf((float)((int)((i * 37u) % 201u) - 100), -7);
    }
    s[0] = ldexpf(127.0f, -7); /* pins the state grid: 0.9 * 127 > 63.5 */
    g[0] = 0.0f;
    s[1] = ldexpf(2.0f, -7);
    g[1] = ldexpf(22936.0f, -22); /* pins the gradient grid: 22936 <= 32767 */
}

static bfpMomFix_t bfpMomA, bfpMomF, bfpMomB;

static void assertSgdRunsTheIntegerMomentumStore(roundingMode_t wb) {
    float pv[BFP_MOM_N], gv[BFP_MOM_N], sv[BFP_MOM_N], gDeq[BFP_MOM_N];
    bfpMomValues(pv, gv, sv);
    const rngKey_t updateKey = rngKeyFromSeed(UPDATE_KEY_TEST_SEED + 8u);
    const float lr = 0.05f;

    /* the expected state: the engine on the state op's OUT stream */
    tensor_t *expState = buildBfpTensor1D(sv, BFP_MOM_N);
    tensor_t *expGrad = buildBfpTensor1DBits(gv, BFP_MOM_N, 16);
    rngKey_t opKey;
    rngStream_t rs = rngOpen(rngFold(
        *optimizerUpdateOpKey(&updateKey, 0u, 0u /* SGD_OP_STATE */, &opKey), RNG_TAG_OUT, 0u));
    momentumStoreBfpInPlace(expState, expGrad, bfpScalarFromFloat(BFP_MOM_MU, "t"), wb, &rs);
    int32_t expCode1[2];
    unpackSignExtend(expState->data, 8, 0, expCode1, 2);

    bfpMomFixInit(&bfpMomA, pv, gv, NULL, sv, lr, BFP_MOM_MU, 0.0f, wb);
    sgdStepM(&bfpMomA.optim, &updateKey);
    const bool stateIsEngine = bfpPayloadEqual(bfpMomA.state, expState);

    /* vacuity: the same values through the float op (FLOAT32 grad holding
     * the BFP grad's exact values) */
    dequantChunkToFloat(expGrad, 0, BFP_MOM_N, gDeq);
    bfpMomFixInit(&bfpMomF, pv, NULL, gDeq, sv, lr, BFP_MOM_MU, 0.0f, wb);
    sgdStepM(&bfpMomF.optim, &updateKey);
    int32_t floatCode1[2];
    unpackSignExtend(bfpMomF.state->data, 8, 0, floatCode1, 2);

    /* the param op read the STORED new state: the stateless op with that
     * state as its gradient, same key (both param ops are op 1), is the same */
    bfpMomFixInit(&bfpMomB, pv, gv, NULL, NULL, lr, 0.0f, 0.0f, wb);
    freeTensor(bfpMomB.param->grad);
    bfpMomB.g = buildBfpTensor1D(sv, BFP_MOM_N);
    bfpMomB.param->grad = bfpMomB.g;
    copyBfpPayload(bfpMomB.g, bfpMomA.state);
    sgdStepM(&bfpMomB.optim, &updateKey);
    const bool paramFromStoredState = bfpPayloadEqual(bfpMomB.p, bfpMomA.p);

    freeTensor(expState);
    freeTensor(expGrad);
    bfpMomFixFree(&bfpMomA);
    bfpMomFixFree(&bfpMomF);
    bfpMomFixFree(&bfpMomB);
    TEST_ASSERT_TRUE_MESSAGE(stateIsEngine, "BFP state op must be the integer momentum store");
    TEST_ASSERT_TRUE_MESSAGE(paramFromStoredState, "param op must read the stored new state");
    if (wb == HALF_AWAY) {
        TEST_ASSERT_EQUAL_INT32_MESSAGE(3, expCode1[1], "integer tie lifts");
        TEST_ASSERT_EQUAL_INT32_MESSAGE(2, floatCode1[1], "vacuity: float op stays below");
    }
}

void testSgdBfpGradAndBfpStateRunTheIntegerMomentumStore(void) {
    assertSgdRunsTheIntegerMomentumStore(HALF_AWAY);
    assertSgdRunsTheIntegerMomentumStore(SR_HALF_AWAY);
}

static void bfpMomentumStepWith(float mu, float wd) {
    float pv[BFP_MOM_N], gv[BFP_MOM_N], sv[BFP_MOM_N];
    bfpMomValues(pv, gv, sv);
    const rngKey_t updateKey = rngKeyFromSeed(UPDATE_KEY_TEST_SEED);
    bfpMomFixInit(&bfpMomA, pv, gv, NULL, sv, 0.05f, mu, wd, SR_HALF_AWAY);
    sgdStepM(&bfpMomA.optim, &updateKey);
}
static void bfpMomentumStepWithWeightDecay(void) {
    bfpMomentumStepWith(0.9f, 1e-4f);
}
static void bfpMomentumStepWithMomentumAboveOne(void) {
    bfpMomentumStepWith(1.5f, 0.0f);
}
static void bfpMomentumStepPlain(void) {
    bfpMomentumStepWith(0.9f, 0.0f);
}

/* The factory refuses the same configuration up front: BFP momentum on a BFP
 * weight gradient with weight decay (the bias grad stays FLOAT32 here). */
static void createBfpMomentumOnBfpGradWith(float mu, float wd) {
    shape_t *wShape = reserveMemory(sizeof(shape_t));
    size_t *w2 = reserveMemory(2 * sizeof(size_t));
    w2[0] = 2;
    w2[1] = 3;
    size_t *o2 = reserveMemory(2 * sizeof(size_t));
    setOrderOfDimsForNewTensor(2, o2);
    setShape(wShape, w2, 2, o2);
    tensor_t *wParam = initTensor(wShape, quantizationInitFloat(), NULL);
    quantization_t *bfpQ = quantizationInitBfp(8, 8, HALF_AWAY);
    parameter_t *weights = parameterInit(wParam, gradInit(wParam, bfpQ, NULL));
    size_t *bDims = reserveMemory(1 * sizeof(size_t));
    bDims[0] = 2;
    size_t *bOrder = reserveMemory(1 * sizeof(size_t));
    setOrderOfDimsForNewTensor(1, bOrder);
    shape_t *bShape = reserveMemory(sizeof(shape_t));
    setShape(bShape, bDims, 1, bOrder);
    tensor_t *bParam = initTensor(bShape, quantizationInitFloat(), NULL);
    parameter_t *bias = parameterInit(bParam, gradInitFloat(bParam, NULL));
    layer_t *layer = buildBorrowedLinearLayer(weights, bias, quantizationInitFloat());
    layer_t *model[1] = {layer};
    (void)sgdMCreateOptim(0.1f, mu, wd, &MODEL_CHAIN(model, 1), bfpQ,
                          (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});
}
static void createBfpMomentumWithWeightDecay(void) {
    createBfpMomentumOnBfpGradWith(0.9f, 1e-4f);
}
static void createBfpMomentumAboveOne(void) {
    createBfpMomentumOnBfpGradWith(1.5f, 0.0f);
}
static void createBfpMomentumPlain(void) {
    createBfpMomentumOnBfpGradWith(0.9f, 0.0f);
}

void testSgdMCreateOptimRejectsAnUnimplementedBfpMomentumStore(void) {
    ASSERT_EXITS_WITH_FAILURE(createBfpMomentumWithWeightDecay());
    ASSERT_EXITS_WITH_FAILURE(createBfpMomentumAboveOne());
    ASSERT_EXITS_WITH(0, createBfpMomentumPlain());
}

/* Not implemented in the integer store, so a fail fast, never a silent float
 * fallback: coupled weight decay, and a momentum outside (0, 1]. */
void testSgdBfpMomentumStoreRejectsWeightDecayAndMomentumAboveOne(void) {
    ASSERT_EXITS_WITH_FAILURE(bfpMomentumStepWithWeightDecay());
    ASSERT_EXITS_WITH_FAILURE(bfpMomentumStepWithMomentumAboveOne());
    ASSERT_EXITS_WITH(0, bfpMomentumStepPlain());
}

/* ---- Integer parameter update on BFP parameters --------------------------
 * A BFP parameter on a BFP gradient is updated by the integer engine
 * paramUpdateBfpInPlace, w' = w - lr * u (lr encoded once at sgdInit and at
 * every sgdSetLr): u is the STORED new momentum when the state is BFP too,
 * the gradient on the stateless (momentumFactor == 0) path. The stream is the
 * one the funnel's OUT_WRITE re-pack used: OUT of the param op's key (op 1).
 * Fixture: a per-channel parameter (4 groups of 16), per-tensor BFP8 gradient
 * and state, as in the HAR weights. Element 1 separates the integer update
 * from the float op: lr = 0.75 + 2^-17 is encoded as exactly 0.75 (15 bits),
 * so w'_1 = 10 - 0.75 * 2 = 8.5 code steps EXACTLY (HALF_AWAY -> 9), while
 * the float op's 10 - 1.5000153 = 8.49998 rounds to 8. */

#define BFP_PU_N 64
#define BFP_PU_GROUPS 4
#define BFP_PU_LR_TIE (0.75f + 0x1p-17f)

typedef struct {
    tensor_t *p, *g, *state;
    parameter_t *param;
    sgd_t sgd;
    optimImpl_t impl;
    parameter_t *params[1];
    tensor_t *stateBuffers[1];
    states_t st;
    states_t *stArr[1];
    optimizer_t optim;
} bfpPuFix_t;

static tensor_t *buildGroupedBfpParam1D(const float *src) {
    tensor_t *t = buildFloatTensor1D(src, BFP_PU_N);
    quantization_t *tq =
        quantizationInitBfpGrouped(8, 8, HALF_AWAY, BFP_PU_GROUPS, BFP_PU_N / BFP_PU_GROUPS);
    requantizeTensorInPlace(t, tq);
    freeQuantization(tq);
    return t;
}

static void bfpPuValues(float *p, float *g) {
    for (size_t i = 0; i < BFP_PU_N; i++) {
        p[i] = ldexpf(0.5f * sinf(0.37f * (float)i + 0.1f), -(int)(i / 16)); /* exponents differ */
        g[i] = ldexpf((float)((int)((i * 53u) % 201u) - 100), -14);
    }
    p[0] = ldexpf(127.0f, -7); /* pins group 0 on 2^-7: w'_0 = w_0 (g_0 = 0) */
    g[0] = 0.0f;
    p[1] = ldexpf(10.0f, -7);
    g[1] = ldexpf(1.0f, -6); /* pins the gradient grid: code 64 on 2^-12 */
}

/* The initial momentum: nonzero, so v' = 0.9 v + g differs from g and a
 * parameter update reading the gradient instead of the stored v' shows.
 * v_0 = v_1 = 0 keep the two pins above (v'_1 = g_1 exactly); |v'| stays
 * below |g_1|, so v''s per-tensor grid is the gradient's 2^-12. */
static void bfpPuStateValues(float *v) {
    for (size_t i = 0; i < BFP_PU_N; i++) {
        v[i] = i < 2 ? 0.0f : ldexpf((float)((int)((i * 29u) % 97u) - 48), -14);
    }
}

/* One parameter: grouped BFP8 param; gradient BFP8 per-tensor (FLOAT32 when
 * gFloat != NULL); BFP8 state from bfpPuStateValues when withState; mu = 0.9
 * or 0 (stateless); write-back mode wb. */
static void bfpPuFixInit(bfpPuFix_t *f, const float *pv, const float *gv, const float *gFloat,
                         bool withState, float lr, float wd, roundingMode_t wb) {
    f->p = buildGroupedBfpParam1D(pv);
    f->g = gFloat != NULL ? buildFloatTensor1D(gFloat, BFP_PU_N) : buildBfpTensor1D(gv, BFP_PU_N);
    f->param = parameterInit(f->p, f->g);
    float v0[BFP_PU_N];
    bfpPuStateValues(v0);
    f->state = withState ? buildBfpTensor1D(v0, BFP_PU_N) : NULL;
    sgdInit(&f->sgd, lr, withState ? 0.9f : 0.0f, wd,
            (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});
    f->impl.sgd = &f->sgd;
    f->params[0] = f->param;
    f->stateBuffers[0] = f->state;
    f->st = (states_t){.stateBuffers = f->stateBuffers, .statesPerParameter = 1};
    f->stArr[0] = &f->st;
    f->optim = (optimizer_t){.type = SGD_M,
                             .impl = &f->impl,
                             .parameter = f->params,
                             .states = withState ? f->stArr : NULL,
                             .sizeStates = 1,
                             .writeBackRounding = wb};
}

static void bfpPuFixFree(bfpPuFix_t *f) {
    if (f->state != NULL) {
        freeTensor(f->state);
    }
    freeParameter(f->param);
}

static bool bfpGroupedPayloadEqual(const tensor_t *a, const tensor_t *b) {
    const bfpQConfig_t *qa = a->quantization->qConfig;
    const bfpQConfig_t *qb = b->quantization->qConfig;
    return qa->numGroups == qb->numGroups && memcmp(a->data, b->data, bfpPayloadBytes(a)) == 0 &&
           memcmp(qa->exponents, qb->exponents, qa->numGroups) == 0;
}

static rngStream_t sgdOpOutStream(const rngKey_t *updateKey, uint32_t op) {
    rngKey_t opKey;
    return rngOpen(rngFold(*optimizerUpdateOpKey(updateKey, 0u, op, &opKey), RNG_TAG_OUT, 0u));
}

static bfpPuFix_t bfpPuA, bfpPuE, bfpPuF;

/* withState: the momentum path (state op 0, then the param op 1 reading the
 * STORED v'); otherwise the stateless path (param op 1 on the gradient). */
static void assertSgdRunsTheIntegerParamUpdate(bool withState, roundingMode_t wb) {
    float pv[BFP_PU_N], gv[BFP_PU_N], deq[BFP_PU_N];
    bfpPuValues(pv, gv);
    const rngKey_t updateKey = rngKeyFromSeed(UPDATE_KEY_TEST_SEED + 9u);
    const bfpScalar_t lrEnc = bfpScalarFromFloat(BFP_PU_LR_TIE, "t");

    /* expected: [the momentum engine on op 0's OUT stream, then] the
     * parameter engine on op 1's OUT stream, reading the stored v' */
    bfpPuFixInit(&bfpPuE, pv, gv, NULL, withState, BFP_PU_LR_TIE, 0.0f, wb);
    const tensor_t *update = bfpPuE.g;
    if (withState) {
        rngStream_t rs0 = sgdOpOutStream(&updateKey, 0u);
        momentumStoreBfpInPlace(bfpPuE.state, bfpPuE.g, bfpScalarFromFloat(0.9f, "t"), wb, &rs0);
        update = bfpPuE.state;
    }
    rngStream_t rs1 = sgdOpOutStream(&updateKey, 1u);
    paramUpdateBfpInPlace(bfpPuE.p, update, lrEnc, wb, &rs1);
    int32_t expCodes[2];
    unpackSignExtend(bfpPuE.p->data, 8, 0, expCodes, 2);

    /* vacuity of the stored-v' read: the same update from the GRADIENT (what
     * a param op reading g instead of v' produces) must differ */
    bool gradReadDiffers = true;
    if (withState) {
        bfpPuFixInit(&bfpPuF, pv, gv, NULL, false, BFP_PU_LR_TIE, 0.0f, wb);
        rngStream_t rsG = sgdOpOutStream(&updateKey, 1u);
        paramUpdateBfpInPlace(bfpPuF.p, bfpPuF.g, lrEnc, wb, &rsG);
        gradReadDiffers = !bfpGroupedPayloadEqual(bfpPuF.p, bfpPuE.p);
        bfpPuFixFree(&bfpPuF);
    }

    bfpPuFixInit(&bfpPuA, pv, gv, NULL, withState, BFP_PU_LR_TIE, 0.0f, wb);
    sgdStepM(&bfpPuA.optim, &updateKey);
    const bool paramIsEngine = bfpGroupedPayloadEqual(bfpPuA.p, bfpPuE.p);
    const bool stateIsEngine = !withState || bfpPayloadEqual(bfpPuA.state, bfpPuE.state);

    /* vacuity: the float op on the same values (a FLOAT32 gradient holding
     * the exact update the integer op read), stateless */
    dequantChunkToFloat((tensor_t *)update, 0, BFP_PU_N, deq);
    bfpPuFixInit(&bfpPuF, pv, NULL, deq, false, BFP_PU_LR_TIE, 0.0f, wb);
    sgdStepM(&bfpPuF.optim, &updateKey);
    int32_t floatCodes[2];
    unpackSignExtend(bfpPuF.p->data, 8, 0, floatCodes, 2);
    const uint8_t expGroup0 = ((bfpQConfig_t *)bfpPuE.p->quantization->qConfig)->exponents[0];

    bfpPuFixFree(&bfpPuE);
    bfpPuFixFree(&bfpPuA);
    bfpPuFixFree(&bfpPuF);
    TEST_ASSERT_TRUE_MESSAGE(gradReadDiffers, "vacuity: v' and g must give different updates");
    TEST_ASSERT_TRUE_MESSAGE(stateIsEngine, "BFP state op must be the integer momentum store");
    TEST_ASSERT_TRUE_MESSAGE(paramIsEngine,
                             "BFP param op must be the integer update on the stored update");
    TEST_ASSERT_EQUAL_UINT8_MESSAGE(127 - 7, expGroup0, "group 0 stays on 2^-7");
    if (wb == HALF_AWAY) {
        TEST_ASSERT_EQUAL_INT32_MESSAGE(9, expCodes[1], "integer tie lifts");
        TEST_ASSERT_EQUAL_INT32_MESSAGE(8, floatCodes[1], "vacuity: float op stays below");
    }
}

void testSgdBfpMomentumPathRunsTheIntegerParamUpdate(void) {
    assertSgdRunsTheIntegerParamUpdate(true, HALF_AWAY);
    assertSgdRunsTheIntegerParamUpdate(true, SR_HALF_AWAY);
}

void testSgdBfpStatelessPathRunsTheIntegerParamUpdate(void) {
    assertSgdRunsTheIntegerParamUpdate(false, HALF_AWAY);
    assertSgdRunsTheIntegerParamUpdate(false, SR_HALF_AWAY);
}

/* sgdSetLr re-encodes: after setLr(0.75 + 2^-17) on an optimizer created
 * with lr = 0.25, the integer step uses the new encoding (element 1: 8.5 ->
 * 9; the stale 0.25 would give 9.5 -> 10). */
void testSgdSetLrReEncodesTheIntegerLearningRate(void) {
    float pv[BFP_PU_N], gv[BFP_PU_N];
    bfpPuValues(pv, gv);
    const rngKey_t updateKey = rngKeyFromSeed(UPDATE_KEY_TEST_SEED + 10u);
    bfpPuFixInit(&bfpPuE, pv, gv, NULL, false, BFP_PU_LR_TIE, 0.0f, HALF_AWAY);
    rngStream_t rs1 = sgdOpOutStream(&updateKey, 1u);
    paramUpdateBfpInPlace(bfpPuE.p, bfpPuE.g, bfpScalarFromFloat(BFP_PU_LR_TIE, "t"), HALF_AWAY,
                          &rs1);
    bfpPuFixInit(&bfpPuA, pv, gv, NULL, false, 0.25f, 0.0f, HALF_AWAY);
    optimizerFunctions[SGD_M].setLr(&bfpPuA.optim, BFP_PU_LR_TIE);
    sgdStepM(&bfpPuA.optim, &updateKey);
    int32_t got[2];
    unpackSignExtend(bfpPuA.p->data, 8, 0, got, 2);
    const bool same = bfpGroupedPayloadEqual(bfpPuA.p, bfpPuE.p);
    bfpPuFixFree(&bfpPuE);
    bfpPuFixFree(&bfpPuA);
    TEST_ASSERT_TRUE_MESSAGE(same, "the step after setLr must use the re-encoded lr");
    TEST_ASSERT_EQUAL_INT32(9, got[1]);
}

/* Not implemented by the integer update, so a fail fast, never a silent
 * float fallback: coupled weight decay, and a non-finite learning rate. */
static void bfpStatelessStepWith(float lr, float wd) {
    float pv[BFP_PU_N], gv[BFP_PU_N];
    bfpPuValues(pv, gv);
    const rngKey_t updateKey = rngKeyFromSeed(UPDATE_KEY_TEST_SEED);
    bfpPuFixInit(&bfpPuA, pv, gv, NULL, false, lr, wd, SR_HALF_AWAY);
    sgdStepM(&bfpPuA.optim, &updateKey);
}
static void bfpStatelessStepWithWeightDecay(void) {
    bfpStatelessStepWith(0.05f, 1e-4f);
}
static void bfpStatelessStepWithNanLr(void) {
    bfpStatelessStepWith(NAN, 0.0f);
}
static void bfpStatelessStepPlain(void) {
    bfpStatelessStepWith(0.05f, 0.0f);
}
static void bfpStatelessStepAfterSetLrInf(void) {
    float pv[BFP_PU_N], gv[BFP_PU_N];
    bfpPuValues(pv, gv);
    const rngKey_t updateKey = rngKeyFromSeed(UPDATE_KEY_TEST_SEED);
    bfpPuFixInit(&bfpPuA, pv, gv, NULL, false, 0.05f, 0.0f, SR_HALF_AWAY);
    optimizerFunctions[SGD_M].setLr(&bfpPuA.optim, INFINITY);
    sgdStepM(&bfpPuA.optim, &updateKey);
}
static void bfpMomentumStepWithNanLr(void) {
    float pv[BFP_PU_N], gv[BFP_PU_N];
    bfpPuValues(pv, gv);
    const rngKey_t updateKey = rngKeyFromSeed(UPDATE_KEY_TEST_SEED);
    bfpPuFixInit(&bfpPuA, pv, gv, NULL, true, NAN, 0.0f, SR_HALF_AWAY);
    sgdStepM(&bfpPuA.optim, &updateKey);
}

void testSgdBfpParamUpdateRejectsWeightDecayAndNonFiniteLr(void) {
    ASSERT_EXITS_WITH_FAILURE(bfpStatelessStepWithWeightDecay());
    ASSERT_EXITS_WITH_FAILURE(bfpStatelessStepWithNanLr());
    ASSERT_EXITS_WITH_FAILURE(bfpStatelessStepAfterSetLrInf());
    ASSERT_EXITS_WITH_FAILURE(bfpMomentumStepWithNanLr());
    ASSERT_EXITS_WITH(0, bfpStatelessStepPlain());
}

/* The factory refuses the stateless configuration up front: a BFP weight on
 * a BFP weight gradient without momentum, with weight decay or a non-finite
 * learning rate (the bias stays FLOAT32 here). */
static void createStatelessBfpWith(float lr, float wd) {
    shape_t *wShape = reserveMemory(sizeof(shape_t));
    size_t *w2 = reserveMemory(2 * sizeof(size_t));
    w2[0] = 2;
    w2[1] = 3;
    size_t *o2 = reserveMemory(2 * sizeof(size_t));
    setOrderOfDimsForNewTensor(2, o2);
    setShape(wShape, w2, 2, o2);
    tensor_t *wParam = initTensor(wShape, quantizationInitFloat(), NULL);
    quantization_t *bfpQ = quantizationInitBfp(8, 8, HALF_AWAY);
    requantizeTensorInPlace(wParam, bfpQ);
    parameter_t *weights = parameterInit(wParam, gradInit(wParam, bfpQ, NULL));
    size_t *bDims = reserveMemory(1 * sizeof(size_t));
    bDims[0] = 2;
    size_t *bOrder = reserveMemory(1 * sizeof(size_t));
    setOrderOfDimsForNewTensor(1, bOrder);
    shape_t *bShape = reserveMemory(sizeof(shape_t));
    setShape(bShape, bDims, 1, bOrder);
    tensor_t *bParam = initTensor(bShape, quantizationInitFloat(), NULL);
    parameter_t *bias = parameterInit(bParam, gradInitFloat(bParam, NULL));
    layer_t *layer = buildBorrowedLinearLayer(weights, bias, quantizationInitFloat());
    layer_t *model[1] = {layer};
    (void)sgdMCreateOptim(lr, 0.0f, wd, &MODEL_CHAIN(model, 1), quantizationInitFloat(),
                          (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});
}
static void createStatelessBfpWithWeightDecay(void) {
    createStatelessBfpWith(0.1f, 1e-4f);
}
static void createStatelessBfpWithNanLr(void) {
    createStatelessBfpWith(NAN, 0.0f);
}
static void createStatelessBfpPlain(void) {
    createStatelessBfpWith(0.1f, 0.0f);
}

void testSgdMCreateOptimRejectsAnUnimplementedBfpParamUpdate(void) {
    ASSERT_EXITS_WITH_FAILURE(createStatelessBfpWithWeightDecay());
    ASSERT_EXITS_WITH_FAILURE(createStatelessBfpWithNanLr());
    ASSERT_EXITS_WITH(0, createStatelessBfpPlain());
}

/* ---- Packed-storage update ops: bit-identical to the full-tensor funnel ----
 *
 * The reference runs sgdStepM's update ops as full-tensor executeOp calls
 * (same op keys, same grouped-operand positions), with kernels written as
 * Sgd.c's: the same expressions in the same order. lr, momentum and weight
 * decay are powers of two, so every product is exact and FMA contraction
 * cannot move a bit between the two compiled copies. */

typedef struct {
    float lr, weightDecay;
} refUpdateCtx_t;
typedef struct {
    float momentum, weightDecay;
} refStateCtx_t;
typedef struct {
    float lr;
} refParamCtx_t;

static void refUpdateKernel(tensor_t **op, size_t n, tensor_t *rawOut, tensor_t *aux,
                            const void *ctxv, rngStream_t *rs) {
    (void)n;
    (void)aux;
    (void)rs;
    const refUpdateCtx_t *ctx = ctxv;
    size_t count = calcNumberOfElementsByTensor(rawOut);
    float *param = (float *)op[0]->data;
    float *grad = (float *)op[1]->data;
    float *out = (float *)rawOut->data;
    for (size_t i = 0; i < count; i++) {
        float g = grad[i] + ctx->weightDecay * param[i];
        out[i] = param[i] - ctx->lr * g;
    }
}

static void refStateKernel(tensor_t **op, size_t n, tensor_t *rawOut, tensor_t *aux,
                           const void *ctxv, rngStream_t *rs) {
    (void)n;
    (void)aux;
    (void)rs;
    const refStateCtx_t *ctx = ctxv;
    size_t count = calcNumberOfElementsByTensor(rawOut);
    float *state = (float *)op[0]->data;
    float *grad = (float *)op[1]->data;
    float *param = (float *)op[2]->data;
    float *out = (float *)rawOut->data;
    for (size_t i = 0; i < count; i++) {
        float g = grad[i] + ctx->weightDecay * param[i];
        out[i] = ctx->momentum * state[i] + g;
    }
}

static void refParamKernel(tensor_t **op, size_t n, tensor_t *rawOut, tensor_t *aux,
                           const void *ctxv, rngStream_t *rs) {
    (void)n;
    (void)aux;
    (void)rs;
    const refParamCtx_t *ctx = ctxv;
    size_t count = calcNumberOfElementsByTensor(rawOut);
    float *param = (float *)op[0]->data;
    float *state = (float *)op[1]->data;
    float *out = (float *)rawOut->data;
    for (size_t i = 0; i < count; i++) {
        out[i] = param[i] - ctx->lr * state[i];
    }
}

/* sgdStepM's ops for one parameter (index 0) as full-tensor executeOp calls:
 * stateless when state is NULL, else the state op then the param op. */
static void refSgdStep(parameter_t *p, tensor_t *state, float lr, float momentum, float wd,
                       roundingMode_t rm, const rngKey_t *updateKey) {
    arithmetic_t math = {.type = ARITH_FLOAT32, .roundingMode = rm};
    rngKey_t key;
    if (state == NULL) {
        refUpdateCtx_t uc = {.lr = lr, .weightDecay = wd};
        executeOp(&(opSpec_t){.kernel = refUpdateKernel,
                              .ctx = &uc,
                              .inputs = (tensor_t *[]){p->param, p->grad},
                              .nInputs = 2,
                              .arithmetic = math,
                              .key = optimizerUpdateOpKey(updateKey, 0u, 1u, &key),
                              .mode = OUT_WRITE,
                              .writesInPlaceSafe = true,
                              .groupedSymOperandPos = 1},
                  p->param);
        return;
    }
    refStateCtx_t sc = {.momentum = momentum, .weightDecay = wd};
    executeOp(&(opSpec_t){.kernel = refStateKernel,
                          .ctx = &sc,
                          .inputs = (tensor_t *[]){state, p->grad, p->param},
                          .nInputs = 3,
                          .arithmetic = math,
                          .key = optimizerUpdateOpKey(updateKey, 0u, 0u, &key),
                          .mode = OUT_WRITE,
                          .writesInPlaceSafe = true,
                          .groupedSymOperandPos = 3},
              state);
    refParamCtx_t pc = {.lr = lr};
    executeOp(&(opSpec_t){.kernel = refParamKernel,
                          .ctx = &pc,
                          .inputs = (tensor_t *[]){p->param, state},
                          .nInputs = 2,
                          .arithmetic = math,
                          .key = optimizerUpdateOpKey(updateKey, 0u, 1u, &key),
                          .mode = OUT_WRITE,
                          .writesInPlaceSafe = true,
                          .groupedSymOperandPos = 1},
              p->param);
}

/* A tensor's storage: FLOAT32, or packed SYM / ASYM / BFP (bits = the BFP
 * mantissa width, 8 exponent bits), per tensor (groupSize 0) or in groups of
 * groupSize elements. */
typedef struct {
    qtype_t type;
    uint8_t bits;
    size_t groupSize;
} chunkStorage_t;

#define CHUNK_F32 ((chunkStorage_t){.type = FLOAT32})
#define CHUNK_SYM(b, gs) ((chunkStorage_t){.type = SYM, .bits = (b), .groupSize = (gs)})
#define CHUNK_ASYM(b, gs) ((chunkStorage_t){.type = ASYM, .bits = (b), .groupSize = (gs)})
#define CHUNK_BFP(b, gs) ((chunkStorage_t){.type = BFP, .bits = (b), .groupSize = (gs)})

/* Deterministic values in [-0.5, 0.5), times a slowly varying factor so that
 * groups get different scales. */
static float chunkValue(uint32_t seed, size_t i) {
    uint32_t h = (uint32_t)i * 0x9E3779B1u + seed * 0x85EBCA77u;
    h ^= h >> 15;
    h *= 0x2C1B3C6Du;
    h ^= h >> 12;
    float u = (float)(h >> 8) / 16777216.0f - 0.5f;
    return u * (float)(1u + (uint32_t)(i / 37u) % 4u);
}

/* n values (those in [zeroBegin, zeroEnd) 0) in storage s, whose stored
 * rounding mode is storageRm. */
static tensor_t *chunkTensor(chunkStorage_t s, size_t n, uint32_t seed, float amplitude,
                             size_t zeroBegin, size_t zeroEnd, roundingMode_t storageRm) {
    float *values = reserveMemory(n * sizeof(float));
    for (size_t i = 0; i < n; i++) {
        values[i] = i >= zeroBegin && i < zeroEnd ? 0.f : amplitude * chunkValue(seed, i);
    }
    tensor_t *t = buildFloatTensor1D(values, n);
    freeReservedMemory(values);
    if (s.type == FLOAT32) {
        return t;
    }
    size_t groups = s.groupSize == 0 ? 1 : n / s.groupSize;
    size_t groupSize = s.groupSize;
    quantization_t *q =
        s.type == SYM    ? quantizationInitSymGrouped(s.bits, HALF_AWAY, groups, groupSize)
        : s.type == ASYM ? quantizationInitAsymGrouped(s.bits, HALF_AWAY, groups, groupSize)
        : groupSize == 0 ? quantizationInitBfp(s.bits, 8, HALF_AWAY)
                         : quantizationInitBfpGrouped(s.bits, 8, HALF_AWAY, groups, groupSize);
    requantizeTensorInPlace(t, q);
    freeQuantization(q);
    if (s.type == SYM) {
        ((symQConfig_t *)t->quantization->qConfig)->roundingMode = storageRm;
    } else if (s.type == ASYM) {
        ((asymQConfig_t *)t->quantization->qConfig)->roundingMode = storageRm;
    } else {
        ((bfpQConfig_t *)t->quantization->qConfig)->roundingMode = storageRm;
    }
    return t;
}

/* Gives every SYM, ASYM or BFP group of t inside [zeroBegin, zeroEnd) the
 * stored scale `scale` (a power of two for BFP, stored as its exponent): an
 * all-zero group keeps the grid of an earlier step, which the next write-back
 * must replace, not carry. An all-zero group's codes decode to 0 under any
 * scale (its ASYM zero point is 0 already). */
static void setZeroGroupScales(tensor_t *t, size_t zeroBegin, size_t zeroEnd, float scale) {
    size_t numGroups;
    size_t groupSize;
    odtScale_t *scales = NULL;
    bfpQConfig_t *bfp = NULL;
    if (t->quantization->type == SYM) {
        symQConfig_t *qc = t->quantization->qConfig;
        numGroups = qc->numGroups;
        groupSize = qc->groupSize;
        scales = qc->scales;
    } else if (t->quantization->type == ASYM) {
        asymQConfig_t *qc = t->quantization->qConfig;
        numGroups = qc->numGroups;
        groupSize = qc->groupSize;
        scales = qc->scales;
    } else if (t->quantization->type == BFP) {
        bfp = t->quantization->qConfig;
        numGroups = bfp->numGroups;
        groupSize = bfp->groupSize;
    } else {
        return;
    }
    size_t n = calcNumberOfElementsByTensor(t);
    size_t groupLen = numGroups == 1 ? n : groupSize;
    for (size_t g = 0; g < numGroups; g++) {
        if (g * groupLen >= zeroBegin && (g + 1) * groupLen <= zeroEnd) {
            if (bfp != NULL) {
                bfp->exponents[g] = (uint8_t)(bfpExponentBias(bfp) + ilogbf(scale));
            } else {
                scales[g] = odtTestScale(scale);
            }
        }
    }
}

/* Payload bytes, every group's {m, e} (and ASYM zero point) or BFP exponent,
 * and the stored rounding mode of two tensors of one storage; the first
 * difference into why. */
static bool sameStorage(const tensor_t *expected, const tensor_t *actual, char *why,
                        size_t whySize) {
    size_t n = calcNumberOfElementsByTensor((tensor_t *)expected);
    size_t bytes = calcNumberOfBytesForData(expected->quantization, n);
    for (size_t b = 0; b < bytes; b++) {
        if (expected->data[b] != actual->data[b]) {
            snprintf(why, whySize, "payload byte %zu: expected 0x%02x, got 0x%02x", b,
                     expected->data[b], actual->data[b]);
            return false;
        }
    }
    const odtScale_t *es = NULL;
    const odtScale_t *as = NULL;
    size_t groups = 0;
    if (expected->quantization->type == SYM) {
        const symQConfig_t *e = expected->quantization->qConfig;
        const symQConfig_t *a = actual->quantization->qConfig;
        es = e->scales;
        as = a->scales;
        groups = e->numGroups;
        if (e->roundingMode != a->roundingMode) {
            snprintf(why, whySize, "stored rounding mode %d vs %d", (int)e->roundingMode,
                     (int)a->roundingMode);
            return false;
        }
    } else if (expected->quantization->type == ASYM) {
        const asymQConfig_t *e = expected->quantization->qConfig;
        const asymQConfig_t *a = actual->quantization->qConfig;
        es = e->scales;
        as = a->scales;
        groups = e->numGroups;
        for (size_t g = 0; g < groups; g++) {
            if (e->zeroPoints[g] != a->zeroPoints[g]) {
                snprintf(why, whySize, "group %zu zero point %u vs %u", g,
                         (unsigned)e->zeroPoints[g], (unsigned)a->zeroPoints[g]);
                return false;
            }
        }
    } else if (expected->quantization->type == BFP) {
        const bfpQConfig_t *e = expected->quantization->qConfig;
        const bfpQConfig_t *a = actual->quantization->qConfig;
        for (size_t g = 0; g < e->numGroups; g++) {
            if (e->exponents[g] != a->exponents[g]) {
                snprintf(why, whySize, "group %zu exponent %u vs %u", g, (unsigned)e->exponents[g],
                         (unsigned)a->exponents[g]);
                return false;
            }
        }
        if (e->roundingMode != a->roundingMode) {
            snprintf(why, whySize, "stored rounding mode %d vs %d", (int)e->roundingMode,
                     (int)a->roundingMode);
            return false;
        }
    }
    for (size_t g = 0; g < groups; g++) {
        if (es[g].m != as[g].m || es[g].e != as[g].e) {
            snprintf(why, whySize, "group %zu scale {m %u, e %d} vs {m %u, e %d}", g,
                     (unsigned)es[g].m, (int)es[g].e, (unsigned)as[g].m, (int)as[g].e);
            return false;
        }
    }
    return true;
}

typedef struct {
    const char *name;
    size_t n;
    chunkStorage_t param, grad, state;
    bool stateless;
    float weightDecay;
    size_t zeroGradState; /* grad and state elements that are 0 (last ones if zerosTrail) */
    size_t zeroParam;     /* param elements that are 0 (last ones if zerosTrail) */
    bool zerosTrail;      /* the zero elements trail instead of lead */
    float zeroGroupScale; /* not 0: the stored scale of all-zero packed groups */
} chunkCase_t;

/* Two SGD steps of one parameter through sgdStepM and through the reference,
 * on twin fixtures; the parameter's (and state's) stored bits must agree. The
 * stored rounding modes are the opposite of the write-back mode, which must
 * win and leave them untouched. */
static void assertChunkCaseMatchesReference(const chunkCase_t *c, roundingMode_t rm) {
    const roundingMode_t storageRm = rm == HALF_AWAY ? SR_HALF_AWAY : HALF_AWAY;
    const float lr = 0.125f;
    const float momentum = c->stateless ? 0.f : 0.5f;
    tensor_t *p[2];
    tensor_t *s[2] = {NULL, NULL};
    parameter_t *params[2];
    const size_t pzBegin = c->zerosTrail ? c->n - c->zeroParam : 0;
    const size_t pzEnd = c->zerosTrail ? c->n : c->zeroParam;
    const size_t gzBegin = c->zerosTrail ? c->n - c->zeroGradState : 0;
    const size_t gzEnd = c->zerosTrail ? c->n : c->zeroGradState;
    for (size_t k = 0; k < 2; k++) {
        p[k] = chunkTensor(c->param, c->n, 1u, 1.0f, pzBegin, pzEnd, storageRm);
        tensor_t *g = chunkTensor(c->grad, c->n, 2u, 0.5f, gzBegin, gzEnd, storageRm);
        if (!c->stateless) {
            s[k] = chunkTensor(c->state, c->n, 3u, 0.25f, gzBegin, gzEnd, storageRm);
        }
        if (c->zeroGroupScale != 0.f) {
            setZeroGroupScales(p[k], pzBegin, pzEnd, c->zeroGroupScale);
            if (s[k] != NULL) {
                setZeroGroupScales(s[k], gzBegin, gzEnd, c->zeroGroupScale);
            }
        }
        params[k] = parameterInit(p[k], g);
    }
    sgd_t sgd;
    sgdInit(&sgd, lr, momentum, c->weightDecay,
            (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});
    tensor_t *stateBuffers[1] = {s[0]};
    states_t st = {.stateBuffers = stateBuffers, .statesPerParameter = 1};
    states_t *stArr[1] = {&st};
    optimImpl_t impl = {.sgd = &sgd};
    optimizer_t optim = {.type = SGD_M,
                         .impl = &impl,
                         .parameter = &params[0],
                         .states = c->stateless ? NULL : stArr,
                         .sizeStates = 1,
                         .writeBackRounding = rm};

    for (uint64_t step = 0; step < 2; step++) {
        const rngKey_t updateKey = rngKeyFromSeed(UPDATE_KEY_TEST_SEED + step);
        sgdStepM(&optim, &updateKey);
        refSgdStep(params[1], s[1], lr, momentum, c->weightDecay, rm, &updateKey);
    }

    char why[160] = "";
    char msg[256];
    bool same = sameStorage(p[1], p[0], why, sizeof why);
    snprintf(msg, sizeof msg, "%s, %s, param: %s", c->name,
             rm == HALF_AWAY ? "HALF_AWAY" : "SR_HALF_AWAY", why);
    if (same && !c->stateless) {
        same = sameStorage(s[1], s[0], why, sizeof why);
        snprintf(msg, sizeof msg, "%s, %s, state: %s", c->name,
                 rm == HALF_AWAY ? "HALF_AWAY" : "SR_HALF_AWAY", why);
    }
    for (size_t k = 0; k < 2; k++) {
        freeParameter(params[k]);
        if (s[k] != NULL) {
            freeTensor(s[k]);
        }
    }
    TEST_ASSERT_TRUE_MESSAGE(same, msg);
}

static void assertChunkCasesMatchReference(const chunkCase_t *cases, size_t count) {
    for (size_t i = 0; i < count; i++) {
        assertChunkCaseMatchesReference(&cases[i], HALF_AWAY);
        assertChunkCaseMatchesReference(&cases[i], SR_HALF_AWAY);
    }
}

/* Grouped SYM8 param, packed SYM8 grad and momentum: the HAR sym8 storage
 * ladder, with and without weight decay, groups straddling chunk ends. And
 * the train_c_sym shape, a grouped SYM8 param whose groups span several
 * chunks on a FLOAT32 grad and momentum: the fused op. */
void testSgdPackedSymMomentumStepMatchesTheFullTensorOps(void) {
    static const chunkCase_t cases[] = {
        {.name = "sym8 grouped, wd 0",
         .n = 600,
         .param = CHUNK_SYM(8, 120),
         .grad = CHUNK_SYM(8, 0),
         .state = CHUNK_SYM(8, 0)},
        {.name = "sym8 grouped, wd",
         .n = 600,
         .param = CHUNK_SYM(8, 120),
         .grad = CHUNK_SYM(8, 0),
         .state = CHUNK_SYM(8, 0),
         .weightDecay = 0.0625f},
        {.name = "sym8 groups over chunks, f32 grad and state, wd",
         .n = 1800,
         .param = CHUNK_SYM(8, 600),
         .grad = CHUNK_F32,
         .state = CHUNK_F32,
         .weightDecay = 0.0625f},
    };
    assertChunkCasesMatchReference(cases, sizeof cases / sizeof cases[0]);
}

void testSgdPackedSymStatelessStepMatchesTheFullTensorOps(void) {
    static const chunkCase_t cases[] = {
        {.name = "stateless sym8, groups above a chunk",
         .n = 600,
         .param = CHUNK_SYM(8, 300),
         .grad = CHUNK_SYM(8, 0),
         .stateless = true,
         .weightDecay = 0.0625f},
        {.name = "stateless per-tensor sym8, float grad",
         .n = 1000,
         .param = CHUNK_SYM(8, 0),
         .grad = CHUNK_F32,
         .stateless = true},
        {.name = "stateless float param, sym8 grad",
         .n = 1000,
         .param = CHUNK_F32,
         .grad = CHUNK_SYM(8, 0),
         .stateless = true,
         .weightDecay = 0.0625f},
    };
    assertChunkCasesMatchReference(cases, sizeof cases / sizeof cases[0]);
}

/* Lengths around one chunk (256) and group sizes below, at and above it. */
void testSgdPackedSymStepMatchesTheFullTensorOpsAtChunkEdges(void) {
    static const chunkCase_t cases[] = {
        {.name = "n below a chunk",
         .n = 100,
         .param = CHUNK_SYM(8, 25),
         .grad = CHUNK_SYM(8, 0),
         .state = CHUNK_SYM(8, 0),
         .weightDecay = 0.0625f},
        {.name = "n one chunk",
         .n = 256,
         .param = CHUNK_SYM(8, 64),
         .grad = CHUNK_SYM(8, 0),
         .state = CHUNK_SYM(8, 0)},
        {.name = "n one past a chunk",
         .n = 257,
         .param = CHUNK_SYM(8, 0),
         .grad = CHUNK_SYM(8, 0),
         .state = CHUNK_SYM(8, 0),
         .weightDecay = 0.0625f},
        {.name = "n not a chunk multiple, groups straddle chunks",
         .n = 1000,
         .param = CHUNK_SYM(8, 40),
         .grad = CHUNK_SYM(8, 0),
         .state = CHUNK_SYM(8, 0)},
        {.name = "group one chunk",
         .n = 768,
         .param = CHUNK_SYM(8, 256),
         .grad = CHUNK_SYM(8, 0),
         .state = CHUNK_SYM(8, 0)},
        {.name = "group above a chunk",
         .n = 1000,
         .param = CHUNK_SYM(8, 500),
         .grad = CHUNK_SYM(8, 0),
         .state = CHUNK_SYM(8, 0),
         .weightDecay = 0.0625f},
        {.name = "groups of one",
         .n = 300,
         .param = CHUNK_SYM(8, 1),
         .grad = CHUNK_SYM(8, 0),
         .state = CHUNK_SYM(8, 0)},
    };
    assertChunkCasesMatchReference(cases, sizeof cases / sizeof cases[0]);
}

/* Widths whose groups end mid-byte (5-bit groups of 3: 15 bits), narrow and
 * 16-bit codes, ASYM params read by the state op, FLOAT32 targets fed by
 * packed operands, ASYM targets per tensor and grouped (their zero points
 * drawn before any code under SR), an all-zero ASYM state, and the fused op
 * on a grouped ASYM param whose groups span several chunks. */
void testSgdPackedStepMatchesTheFullTensorOpsAcrossWidthsAndDtypes(void) {
    static const chunkCase_t cases[] = {
        {.name = "sym5 groups of 3, sym3 grad, sym4 state",
         .n = 999,
         .param = CHUNK_SYM(5, 3),
         .grad = CHUNK_SYM(3, 0),
         .state = CHUNK_SYM(4, 0),
         .weightDecay = 0.0625f},
        {.name = "sym16",
         .n = 600,
         .param = CHUNK_SYM(16, 200),
         .grad = CHUNK_SYM(16, 0),
         .state = CHUNK_SYM(16, 0)},
        {.name = "grouped asym8 param",
         .n = 1000,
         .param = CHUNK_ASYM(8, 50),
         .grad = CHUNK_SYM(8, 0),
         .state = CHUNK_SYM(8, 0),
         .weightDecay = 0.0625f},
        {.name = "asym5 param, sym4 grad",
         .n = 777,
         .param = CHUNK_ASYM(5, 0),
         .grad = CHUNK_SYM(4, 0),
         .state = CHUNK_SYM(8, 0)},
        {.name = "float param, sym grad and state",
         .n = 1000,
         .param = CHUNK_F32,
         .grad = CHUNK_SYM(8, 0),
         .state = CHUNK_SYM(8, 0),
         .weightDecay = 0.0625f},
        {.name = "float state, sym grad, grouped sym param",
         .n = 1000,
         .param = CHUNK_SYM(8, 100),
         .grad = CHUNK_SYM(8, 0),
         .state = CHUNK_F32},
        {.name = "asym8 param, asym8 grad, asym8 state",
         .n = 1000,
         .param = CHUNK_ASYM(8, 0),
         .grad = CHUNK_ASYM(8, 0),
         .state = CHUNK_ASYM(8, 0),
         .weightDecay = 0.0625f},
        {.name = "grouped asym8 param, asym8 grad and state",
         .n = 1000,
         .param = CHUNK_ASYM(8, 50),
         .grad = CHUNK_ASYM(8, 0),
         .state = CHUNK_ASYM(8, 0),
         .weightDecay = 0.0625f},
        {.name = "asym5 groups of 3, asym3 grad, asym4 state",
         .n = 999,
         .param = CHUNK_ASYM(5, 3),
         .grad = CHUNK_ASYM(3, 0),
         .state = CHUNK_ASYM(4, 0)},
        {.name = "asym16 param, sym8 grad, asym8 state",
         .n = 600,
         .param = CHUNK_ASYM(16, 200),
         .grad = CHUNK_SYM(8, 0),
         .state = CHUNK_ASYM(8, 0)},
        {.name = "zero asym8 grad and state",
         .n = 600,
         .param = CHUNK_ASYM(8, 120),
         .grad = CHUNK_ASYM(8, 0),
         .state = CHUNK_ASYM(8, 0),
         .zeroGradState = 600,
         .zeroGroupScale = 0.25f},
        {.name = "grouped asym8 param over chunks, f32 grad and state",
         .n = 1800,
         .param = CHUNK_ASYM(8, 600),
         .grad = CHUNK_F32,
         .state = CHUNK_F32},
    };
    assertChunkCasesMatchReference(cases, sizeof cases / sizeof cases[0]);
}

/* BFP targets per tensor and grouped (groups of 40 cross the 256-element chunk
 * edge, 5-bit groups of 3 end mid-byte), BFP operands decoded per group at any
 * position (a grouped BFP state where the op declares none), an all-zero BFP
 * param group whose stored exponent the write-back must replace, and the
 * FLOAT32-grad, FLOAT32-state pairs, whose fused op writes the momentum as
 * its auxOut in the chunked writing pass (a grouped param's groups spanning
 * several chunks among them). */
void testSgdPackedBfpStepMatchesTheFullTensorOps(void) {
    static const chunkCase_t cases[] = {
        {.name = "bfp8 param, f32 grad, f32 state",
         .n = 1000,
         .param = CHUNK_BFP(8, 0),
         .grad = CHUNK_F32,
         .state = CHUNK_F32},
        {.name = "bfp8 param, sym8 grad, f32 state, wd",
         .n = 1000,
         .param = CHUNK_BFP(8, 0),
         .grad = CHUNK_SYM(8, 0),
         .state = CHUNK_F32,
         .weightDecay = 0.0625f},
        {.name = "bfp6 param, f32 grad, stateless",
         .n = 999,
         .param = CHUNK_BFP(6, 0),
         .grad = CHUNK_F32,
         .stateless = true},
        {.name = "f32 param, f32 grad, bfp8 state",
         .n = 1000,
         .param = CHUNK_F32,
         .grad = CHUNK_F32,
         .state = CHUNK_BFP(8, 0)},
        {.name = "sym8 param, f32 grad, grouped bfp8 state",
         .n = 1024,
         .param = CHUNK_SYM(8, 0),
         .grad = CHUNK_F32,
         .state = CHUNK_BFP(8, 16)},
        {.name = "bfp8 param, bfp8 grad, f32 state, wd",
         .n = 1000,
         .param = CHUNK_BFP(8, 0),
         .grad = CHUNK_BFP(8, 0),
         .state = CHUNK_F32,
         .weightDecay = 0.0625f},
        {.name = "asym8 param, f32 grad, f32 state",
         .n = 1000,
         .param = CHUNK_ASYM(8, 0),
         .grad = CHUNK_F32,
         .state = CHUNK_F32},
        {.name = "bfp8 param, zero f32 grad and state",
         .n = 600,
         .param = CHUNK_BFP(8, 0),
         .grad = CHUNK_F32,
         .state = CHUNK_F32,
         .zeroGradState = 600},
        {.name = "grouped bfp8 param, sym8 grad, f32 state",
         .n = 1000,
         .param = CHUNK_BFP(8, 40),
         .grad = CHUNK_SYM(8, 0),
         .state = CHUNK_F32},
        {.name = "bfp8 param, f32 grad, stateless, wd",
         .n = 999,
         .param = CHUNK_BFP(8, 0),
         .grad = CHUNK_F32,
         .stateless = true,
         .weightDecay = 0.0625f},
        {.name = "zero first bfp8 param group, zero bfp8 grad, f32 state",
         .n = 600,
         .param = CHUNK_BFP(8, 120),
         .grad = CHUNK_BFP(8, 0),
         .state = CHUNK_F32,
         .zeroGradState = 600,
         .zeroParam = 120,
         .zeroGroupScale = 0.25f},
        {.name = "bfp5 groups of 3, sym3 grad, f32 state",
         .n = 999,
         .param = CHUNK_BFP(5, 3),
         .grad = CHUNK_SYM(3, 0),
         .state = CHUNK_F32},
        {.name = "grouped bfp8 param over chunks, f32 grad and state, wd",
         .n = 1800,
         .param = CHUNK_BFP(8, 600),
         .grad = CHUNK_F32,
         .state = CHUNK_F32,
         .weightDecay = 0.0625f},
    };
    assertChunkCasesMatchReference(cases, sizeof cases / sizeof cases[0]);
}

/* A grouped BFP param whose raw turns NaN past the first chunk: the chunked
 * write-back exits from its absmax pass with requireFiniteBfpSource's message.
 * HALF_AWAY needs no key, so only that check can stop the step. */
static void stepGroupedBfpParamOnANanGrad(void) {
    const size_t n = 1024;
    tensor_t *grad = chunkTensor(CHUNK_F32, n, 2u, 0.5f, 0, 0, HALF_AWAY);
    ((float *)grad->data)[600] = NAN;
    parameter_t *params[1] = {
        parameterInit(chunkTensor(CHUNK_BFP(8, 16), n, 1u, 1.0f, 0, 0, HALF_AWAY), grad)};
    sgd_t sgd;
    sgdInit(&sgd, 0.125f, 0.f, 0.f,
            (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});
    optimImpl_t impl = {.sgd = &sgd};
    optimizer_t optim = {.type = SGD_M,
                         .impl = &impl,
                         .parameter = params,
                         .states = NULL,
                         .sizeStates = 1,
                         .writeBackRounding = HALF_AWAY};
    sgdStepM(&optim, NULL);
}

void testSgdBfpChunkedStepExitsOnANonFiniteRaw(void) {
    ASSERT_EXITS_WITH_OUTPUT(1, "executeUpdateOp: non-finite raw value",
                             stepGroupedBfpParamOnANanGrad());
}

/* An all-zero gradient and state make the state op's raw all zero (absmax 0:
 * scale 1); a zero param group with zero grad and state there does the same
 * for that group of the param op. The zero groups start from a stored scale
 * other than 1, so the write-back must store 1 rather than keep it; the last
 * group being the zero one rules out carrying the previous group's scale. */
void testSgdPackedSymStepMatchesTheFullTensorOpsOnZeroData(void) {
    static const chunkCase_t cases[] = {
        {.name = "zero grad and state",
         .n = 600,
         .param = CHUNK_SYM(8, 120),
         .grad = CHUNK_SYM(8, 0),
         .state = CHUNK_SYM(8, 0),
         .zeroGradState = 600,
         .zeroGroupScale = 0.25f},
        {.name = "zero first param group",
         .n = 600,
         .param = CHUNK_SYM(8, 120),
         .grad = CHUNK_SYM(8, 0),
         .state = CHUNK_SYM(8, 0),
         .weightDecay = 0.0625f,
         .zeroGradState = 120,
         .zeroParam = 120,
         .zeroGroupScale = 0.25f},
        {.name = "zero last param group",
         .n = 600,
         .param = CHUNK_SYM(8, 120),
         .grad = CHUNK_SYM(8, 0),
         .state = CHUNK_SYM(8, 0),
         .weightDecay = 0.0625f,
         .zeroGradState = 120,
         .zeroParam = 120,
         .zerosTrail = true},
    };
    assertChunkCasesMatchReference(cases, sizeof cases / sizeof cases[0]);
}

/* {x, y} -> aux = 64 y, raw = x + y, with aux[i] written before the operands
 * at i are read: legal while the auxOut is not an operand. */
static void auxFirstKernel(tensor_t **op, size_t n, tensor_t *rawOut, tensor_t *aux,
                           const void *ctxv, rngStream_t *rs) {
    (void)n;
    (void)ctxv;
    (void)rs;
    size_t count = calcNumberOfElementsByTensor(rawOut);
    float *x = (float *)op[0]->data;
    float *y = (float *)op[1]->data;
    float *a = (float *)aux->data;
    float *out = (float *)rawOut->data;
    for (size_t i = 0; i < count; i++) {
        a[i] = 64.f * y[i];
        out[i] = x[i] + y[i];
    }
}

/* A measuring pass sends the kernel's aux output to a row no operand is read
 * from, so a kernel that writes aux[i] first still sees its decoded x. */
void testSgdUpdateOpAuxWrittenBeforeItsOperandsMatchesExecuteOp(void) {
    const size_t n = 600;
    tensor_t *x[2];
    tensor_t *y[2];
    tensor_t *z[2];
    for (size_t k = 0; k < 2; k++) {
        x[k] = chunkTensor(CHUNK_SYM(8, 0), n, 1u, 1.0f, 0, 0, HALF_AWAY);
        y[k] = chunkTensor(CHUNK_F32, n, 2u, 0.5f, 0, 0, HALF_AWAY);
        z[k] = chunkTensor(CHUNK_F32, n, 3u, 0.25f, 0, 0, HALF_AWAY);
    }
    opSpec_t spec = {.kernel = auxFirstKernel,
                     .inputs = (tensor_t *[]){x[0], y[0]},
                     .nInputs = 2,
                     .arithmetic = {.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY},
                     .mode = OUT_WRITE,
                     .auxOut = z[0],
                     .writesInPlaceSafe = true};
    executeOp(&spec, x[0]);
    spec.inputs = (tensor_t *[]){x[1], y[1]};
    spec.auxOut = z[1];
    executeUpdateOp(&spec, x[1]);

    char why[160] = "";
    bool same = sameStorage(x[0], x[1], why, sizeof why);
    bool sameAux = memcmp(z[0]->data, z[1]->data, n * sizeof(float)) == 0;
    for (size_t k = 0; k < 2; k++) {
        freeTensor(x[k]);
        freeTensor(y[k]);
        freeTensor(z[k]);
    }
    TEST_ASSERT_TRUE_MESSAGE(same, why);
    TEST_ASSERT_TRUE_MESSAGE(sameAux, "auxOut differs");
}

#define SGD_STACK_LONG 16384u

typedef struct {
    optimizer_t *optim;
    const rngKey_t *updateKey;
} sgdStackRun_t;

static void sgdStackRun(void *arg) {
    sgdStackRun_t *run = arg;
    sgdStepM(run->optim, run->updateKey);
}

/* Peak stack of one SR step of an n-element param in storage paramS on a grad
 * in storage gradS, with a momentum state in storage stateS unless stateless
 * (stateS is then ignored). */
static size_t sgdPackedStepPeakStack(size_t n, chunkStorage_t paramS, chunkStorage_t gradS,
                                     chunkStorage_t stateS, bool stateless) {
    parameter_t *param = parameterInit(chunkTensor(paramS, n, 1u, 1.0f, 0, 0, HALF_AWAY),
                                       chunkTensor(gradS, n, 2u, 0.5f, 0, 0, HALF_AWAY));
    tensor_t *state = stateless ? NULL : chunkTensor(stateS, n, 3u, 0.25f, 0, 0, HALF_AWAY);
    sgd_t sgd;
    sgdInit(&sgd, 0.125f, stateless ? 0.f : 0.5f, 0.0625f,
            (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});
    tensor_t *stateBuffers[1] = {state};
    states_t st = {.stateBuffers = stateBuffers, .statesPerParameter = 1};
    states_t *stArr[1] = {&st};
    parameter_t *params[1] = {param};
    optimImpl_t impl = {.sgd = &sgd};
    optimizer_t optim = {.type = SGD_M,
                         .impl = &impl,
                         .parameter = params,
                         .states = stateless ? NULL : stArr,
                         .sizeStates = 1,
                         .writeBackRounding = SR_HALF_AWAY};
    const rngKey_t updateKey = rngKeyFromSeed(UPDATE_KEY_TEST_SEED);
    sgdStackRun_t run = {.optim = &optim, .updateKey = &updateKey};
    size_t peak = measurePeakStackBytes(sgdStackRun, &run, 1u << 20);
    freeParameter(param);
    if (state != NULL) {
        freeTensor(state);
    }
    return peak;
}

/* The step's stack is a fixed chunk, not a full-tensor copy per operand. */
void testSgdPackedSymStepStackDoesNotGrowWithLength(void) {
    const chunkStorage_t param = CHUNK_SYM(8, 64);
    const chunkStorage_t grad = CHUNK_SYM(8, 0);
    const chunkStorage_t state = CHUNK_SYM(8, 0);
    size_t shortMomentum = sgdPackedStepPeakStack(128, param, grad, state, false);
    size_t longMomentum = sgdPackedStepPeakStack(SGD_STACK_LONG, param, grad, state, false);
    size_t shortStateless = sgdPackedStepPeakStack(128, param, grad, state, true);
    size_t longStateless = sgdPackedStepPeakStack(SGD_STACK_LONG, param, grad, state, true);
    ODT_SKIP_STACK_GROWTH_UNDER_ASAN();
    TEST_ASSERT_INT_WITHIN(64, 0, (int)longMomentum - (int)shortMomentum);
    TEST_ASSERT_INT_WITHIN(64, 0, (int)longStateless - (int)shortStateless);
}

/* ASYM targets: the state op and the grouped param op both write ASYM. */
void testSgdPackedAsymStepStackDoesNotGrowWithLength(void) {
    const chunkStorage_t param = CHUNK_ASYM(8, 64);
    const chunkStorage_t grad = CHUNK_ASYM(8, 0);
    const chunkStorage_t state = CHUNK_ASYM(8, 0);
    size_t shortMomentum = sgdPackedStepPeakStack(128, param, grad, state, false);
    size_t longMomentum = sgdPackedStepPeakStack(SGD_STACK_LONG, param, grad, state, false);
    ODT_SKIP_STACK_GROWTH_UNDER_ASAN();
    TEST_ASSERT_INT_WITHIN(64, 0, (int)longMomentum - (int)shortMomentum);
}

/* Two BFP steps. A FLOAT32 state op with BFP operands, then a grouped BFP
 * param op: the BFP grad keeps the two ops, the FLOAT32 state keeps the
 * integer store out. And a grouped BFP state, which the state op reads at
 * position 1 and the param op at position 2, where neither declares a grouped
 * operand: a grouped BFP operand stays chunked at any position. */
void testSgdPackedBfpStepStackDoesNotGrowWithLength(void) {
    const chunkStorage_t param = CHUNK_BFP(8, 16);
    const chunkStorage_t grad = CHUNK_BFP(8, 0);
    const chunkStorage_t state = CHUNK_F32;
    size_t shortMomentum = sgdPackedStepPeakStack(128, param, grad, state, false);
    size_t longMomentum = sgdPackedStepPeakStack(SGD_STACK_LONG, param, grad, state, false);
    const chunkStorage_t symParam = CHUNK_SYM(8, 0);
    const chunkStorage_t floatGrad = CHUNK_F32;
    const chunkStorage_t groupedState = CHUNK_BFP(8, 16);
    size_t shortGroupedState =
        sgdPackedStepPeakStack(128, symParam, floatGrad, groupedState, false);
    size_t longGroupedState =
        sgdPackedStepPeakStack(SGD_STACK_LONG, symParam, floatGrad, groupedState, false);
    ODT_SKIP_STACK_GROWTH_UNDER_ASAN();
    TEST_ASSERT_INT_WITHIN(64, 0, (int)longMomentum - (int)shortMomentum);
    TEST_ASSERT_INT_WITHIN(64, 0, (int)longGroupedState - (int)shortGroupedState);
}

/* A FLOAT32 grad and a FLOAT32 momentum make the step one fused op, which
 * writes the new momentum as its auxOut and the packed param as its target. */
static void assertFusedMomentumStackDoesNotGrowWithLength(chunkStorage_t param) {
    size_t shortStep = sgdPackedStepPeakStack(128, param, CHUNK_F32, CHUNK_F32, false);
    size_t longStep = sgdPackedStepPeakStack(SGD_STACK_LONG, param, CHUNK_F32, CHUNK_F32, false);
    ODT_SKIP_STACK_GROWTH_UNDER_ASAN();
    TEST_ASSERT_INT_WITHIN(64, 0, (int)longStep - (int)shortStep);
}

void testSgdFusedMomentumSymParamStackDoesNotGrowWithLength(void) {
    assertFusedMomentumStackDoesNotGrowWithLength(CHUNK_SYM(8, 64));
}

void testSgdFusedMomentumAsymParamStackDoesNotGrowWithLength(void) {
    assertFusedMomentumStackDoesNotGrowWithLength(CHUNK_ASYM(8, 64));
}

void testSgdFusedMomentumBfpParamStackDoesNotGrowWithLength(void) {
    assertFusedMomentumStackDoesNotGrowWithLength(CHUNK_BFP(8, 16));
}

int main() {
    UNITY_BEGIN();
    RUN_TEST(testOptimizerSkipsFrozenLayerInCountAndCollection);
    RUN_TEST(testModelStaysUsableAfterFreeOptim);
    RUN_TEST(testSgdCreateAllFrozenModelExits);
    RUN_TEST(testSgdMCreateOptim);
    RUN_TEST(testSGDStep);
    RUN_TEST(testSGDZeroGrad);
    RUN_TEST(testSgdZeroGradOnSymInt32GradZeroesMantissasAndResetsScale);
    RUN_TEST(testSgdMCreateOptimMomentumStateIsFloatIndependentOfSymInt32ParamDtype);
    RUN_TEST(testLayerNormContributesTwoOptimizerStates);
    RUN_TEST(testSgdMCreateOptimRegistersLayerNormGammaAndBeta);
    RUN_TEST(testSgdStepSymInt32DoesNotRoundTripGrad);
    RUN_TEST(testSgdStepMMomentumZeroIgnoresStatesAndUpdatesParam);
    RUN_TEST(testSgdMCreateOptimAdmitsPackedSymGradStorage);
    RUN_TEST(testSgdMCreateOptimAdmitsBfpGradStorage);
    RUN_TEST(testSgdMCreateOptimRejectsBoolGradStorage);
    RUN_TEST(testSgdMCreateOptimRejectsNullGradSlot);
    RUN_TEST(testSgdMCreateOptimRejectsNonFloat32UpdateMath);
    RUN_TEST(testSgdStepMFloatReadsPackedSymGradGeneric);
    RUN_TEST(testSgdZeroGradAsymSubByteZeroesAllPackedBytes);
    RUN_TEST(testSgdZeroGradSymSubByteZeroesAllPackedBytesAndResetsScale);
    RUN_TEST(testSgdZeroGradBfpResetsExponentsToZeroState);
    RUN_TEST(testSgdStepMMixedDtypeMovesBothParamsCorrectly);
    RUN_TEST(testSgdStepHalfAwayNeverEscapesSymDeadZone);
    RUN_TEST(testSgdStepDetWriteBackOverridesSrParamQConfig);
    RUN_TEST(testSgdStepOptimizerSrWriteBackOverridesHalfAwayParamQConfig);
    RUN_TEST(testSgdStepMMomentumPathHonorsOptimizerSrWriteBack);
    RUN_TEST(testSgdStepMStateWriteBackHonorsOptimizerSrRounding);
    RUN_TEST(testSgdMCreateOptimMomentumZeroAllocatesNoStates);
    RUN_TEST(testSgdMCreateOptimParameterlessModelIgnoresMomentumTemplate);
    RUN_TEST(testSgdMCreateOptimDefaultsWriteBackRoundingToSr);
    RUN_TEST(testOptimizerSetWriteBackRoundingOptsOutToDeterministic);
    RUN_TEST(testOptimizerVtableGetSetLrRoundTripsSgdLearningRate);
    RUN_TEST(testOptimizerClipGradNormNoClipLeavesGradsByteIdenticalAndReturnsNorm);
    RUN_TEST(testOptimizerClipGradNormClipBranchMatchesGold);
    RUN_TEST(testOptimizerClipGradNormExactlyAtNormStillClipsByEpsilon);
    RUN_TEST(testOptimizerClipGradNormSymInt32FoldsCoefIntoScaleMantissasUntouched);
    RUN_TEST(testOptimizerClipGradNormRejectsPackedSymGradStorage);
    RUN_TEST(testOptimizerClipGradNormRejectsBfpGradStorage);
    RUN_TEST(testSgdCreateGroupedSymMomentumQuantExits);
    RUN_TEST(testSgdCreateAdmitsPerTensorBfpMomentum);
    RUN_TEST(testSgdCreateRejectsGroupedBfpMomentum);
    RUN_TEST(testSgdStepGroupedSymParamMatchesGold);
    RUN_TEST(testSgdStepGroupedSymParamMomentumMatchesGold);
    RUN_TEST(testSgdStepBfpParamBfpMomentumMatchesGold);
    RUN_TEST(testSgdStepBfpParamBfpMomentumStateBinadeCrossMatchesGold);
    RUN_TEST(testSgdStepGroupedAsymParamMatchesGold);
    RUN_TEST(testSgdCreateGroupedAsymMomentumQuantExits);
    RUN_TEST(testOptimizerUpdateOpKeyFoldsTheParamThenTheOp);
    RUN_TEST(testOptimizerScaleStreamOpensTheScaleKeyOfTheParam);
    RUN_TEST(testOptimizerUpdateKeysAreNullWithoutAnUpdateKey);
    RUN_TEST(testSgdStepWritesEachParamBackUnderItsUpdateOpKey);
    RUN_TEST(testOptimizerStepWithoutAnUpdateKeyExitsOnAnSrWriteBack);
    RUN_TEST(testSgdMomentumStepWritesStateThenParamUnderTheirOpKeys);
    RUN_TEST(testSgdHalfEvenWriteBackRoundsTiesToEven);
    RUN_TEST(testSgdMomentumFloatStateStepPinsParamAndStateBits);
    RUN_TEST(testSgdMomentumFusesOnlyWhenStateAndGradAreFloat32);
    RUN_TEST(testSgdFloat32SrWriteBackStepsWithoutAnUpdateKey);
    RUN_TEST(testSgdSrWriteBackIsAPureFunctionOfTheUpdateKeyAndTheParam);
#if SIZE_MAX > UINT32_MAX
    RUN_TEST(testOptimizerStepExitsWhenAParameterIndexExceedsUint32Max);
#endif
    RUN_TEST(testOptimizerStepOverNoParametersUnderAKeyDoesNotExit);
    RUN_TEST(testSgdCreateRejectsAGroupedSymGrad);
    RUN_TEST(testSgdBfpGradAndBfpStateRunTheIntegerMomentumStore);
    RUN_TEST(testSgdBfpMomentumStoreRejectsWeightDecayAndMomentumAboveOne);
    RUN_TEST(testSgdMCreateOptimRejectsAnUnimplementedBfpMomentumStore);
    RUN_TEST(testSgdBfpMomentumPathRunsTheIntegerParamUpdate);
    RUN_TEST(testSgdBfpStatelessPathRunsTheIntegerParamUpdate);
    RUN_TEST(testSgdSetLrReEncodesTheIntegerLearningRate);
    RUN_TEST(testSgdBfpParamUpdateRejectsWeightDecayAndNonFiniteLr);
    RUN_TEST(testSgdMCreateOptimRejectsAnUnimplementedBfpParamUpdate);
    RUN_TEST(testSgdPackedSymMomentumStepMatchesTheFullTensorOps);
    RUN_TEST(testSgdPackedSymStatelessStepMatchesTheFullTensorOps);
    RUN_TEST(testSgdPackedSymStepMatchesTheFullTensorOpsAtChunkEdges);
    RUN_TEST(testSgdPackedStepMatchesTheFullTensorOpsAcrossWidthsAndDtypes);
    RUN_TEST(testSgdPackedSymStepMatchesTheFullTensorOpsOnZeroData);
    RUN_TEST(testSgdPackedBfpStepMatchesTheFullTensorOps);
    RUN_TEST(testSgdBfpChunkedStepExitsOnANonFiniteRaw);
    RUN_TEST(testSgdPackedSymStepStackDoesNotGrowWithLength);
    RUN_TEST(testSgdPackedAsymStepStackDoesNotGrowWithLength);
    RUN_TEST(testSgdUpdateOpAuxWrittenBeforeItsOperandsMatchesExecuteOp);
    RUN_TEST(testSgdPackedBfpStepStackDoesNotGrowWithLength);
    RUN_TEST(testSgdFusedMomentumSymParamStackDoesNotGrowWithLength);
    RUN_TEST(testSgdFusedMomentumAsymParamStackDoesNotGrowWithLength);
    RUN_TEST(testSgdFusedMomentumBfpParamStackDoesNotGrowWithLength);
    return UNITY_END();
}
