#define SOURCE_FILE "UNIT_TEST_CALCULATE_GRADS_CONFORMANCE"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "AdaptivePool1dApi.h"
#include "BatchNorm1dApi.h"
#include "CalculateGradsSequential.h"
#include "Common.h"
#include "Conv1dTransposedApi.h"
#include "DeathTest.h"
#include "DropoutApi.h"
#include "GroupNormApi.h"
#include "InferenceApi.h"
#include "Layer.h"
#include "LayerQuant.h"
#include "Linear.h"
#include "LossFunction.h"
#include "MaxPool1d.h"
#include "OdtHook.h"
#include "Quantization.h"
#include "QuantizationApi.h"
#include "RNG.h"
#include "RematPlan.h"
#include "RematTestFixtures.h"
#include "StorageApi.h"
#include "Tensor.h"
#include "TensorApi.h"
#include "TraceApi.h"
#include "TrainingLoopApi.h"
#include "unity.h"

void setUp(void) {}
void tearDown(void) {}

/* ---- the fixture zoo: one model per layer, wire and loss class ---- */

/* A tensor with real, deterministic bytes: the driver's checker requires the
 * input to be resident, and remat P1 needs values that exercise every layer. */
static tensor_t *makeFloatTensor(const size_t *dims, size_t rank, float seed) {
    size_t *d = reserveMemory(rank * sizeof(size_t));
    size_t *order = reserveMemory(rank * sizeof(size_t));
    size_t elements = 1;
    for (size_t k = 0; k < rank; k++) {
        d[k] = dims[k];
        elements *= dims[k];
    }
    setOrderOfDimsForNewTensor(rank, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, d, rank, order);
    tensor_t *t = initTensor(shape, quantizationInitFloat(), NULL);
    float *v = (float *)t->data;
    for (size_t i = 0; i < elements; i++) {
        v[i] = seed * (float)((int)((i * 37u + 11u) % 17u) - 8) / 8.0f;
    }
    return t;
}

/* A one-hot [1, classes] label for the CE fixtures. */
static tensor_t *makeOneHot(size_t classes, size_t hot) {
    tensor_t *t = makeFloatTensor((size_t[]){1, classes}, 2, 0.0f);
    ((float *)t->data)[hot] = 1.0f;
    return t;
}

static tensor_t *makeBoolMask(size_t elements) {
    size_t *dims = reserveMemory(sizeof(size_t));
    size_t *order = reserveMemory(sizeof(size_t));
    dims[0] = elements;
    setOrderOfDimsForNewTensor(1, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, dims, 1, order);
    return initTensor(shape, quantizationInitBool(), NULL);
}

#define ZOO_MAX_LAYERS 12
#define ZOO_MAX_TEMPLATES 4
typedef struct zooFixture {
    layer_t *model[ZOO_MAX_LAYERS];
    size_t n;
    lossConfig_t loss;
    tensor_t *x;
    tensor_t *y;
    /* Wire templates and the Dropout mask the layers borrow. */
    quantization_t *templates[ZOO_MAX_TEMPLATES];
    size_t numTemplates;
    tensor_t *mask;
} zooFixture_t;

static void beginZoo(zooFixture_t *f) {
    memset(f, 0, sizeof *f);
}

static quantization_t *keepTemplate(zooFixture_t *f, quantization_t *q) {
    TEST_ASSERT_TRUE(f->numTemplates < ZOO_MAX_TEMPLATES);
    f->templates[f->numTemplates++] = q;
    return q;
}

static void freeZoo(zooFixture_t *f) {
    for (size_t i = 0; i < f->n; i++) {
        switch (f->model[i]->type) {
        case GROUPNORM:
            freeGroupNormLayer(f->model[i]);
            break;
        case DROPOUT:
            freeDropoutLayer(f->model[i]);
            break;
        case BATCHNORM1D:
            freeBatchNorm1dLayer(f->model[i]);
            break;
        case CONV1D_TRANSPOSED:
            freeConv1dTransposedLayer(f->model[i]);
            break;
        case ADAPTIVE_AVGPOOL1D:
            freeAdaptiveAvgPool1dLayer(f->model[i]);
            break;
        default:
            freeModel(&f->model[i], 1);
        }
    }
    for (size_t k = 0; k < f->numTemplates; k++) {
        freeQuantization(f->templates[k]);
    }
    if (f->mask != NULL) {
        freeTensor(f->mask);
    }
    freeTensor(f->x);
    freeTensor(f->y);
}

static void mseLabel(zooFixture_t *f, size_t outFeatures) {
    f->loss = defaultLossConfig(MSE);
    f->y = makeFloatTensor((size_t[]){1, outFeatures}, 2, 0.5f);
}

/* Linear 4 -> 3 -> ReLU -> Linear 3 -> 2 under MSE: forward wires, the seed,
 * one dx wire, grads-only at deepest. */
static void buildMlp(zooFixture_t *f) {
    beginZoo(f);
    f->model[0] = makeLinear(4, 3, false, 0);
    f->model[1] = makeRelu(&g_floatQ);
    f->model[2] = makeLinear(3, 2, false, 2);
    f->n = 3;
    f->x = makeFloatTensor((size_t[]){1, 4}, 2, 1.0f);
    mseLabel(f, 2);
}

/* HAR (RematTestFixtures.h) under CE; freezeConvs is the #380-truncated
 * stage-2 backbone (deepest 10). */
static void buildHarZoo(zooFixture_t *f, bool freezeConvs) {
    beginZoo(f);
    buildHar(f->model, freezeConvs);
    f->n = HAR_N;
    f->loss = defaultLossConfig(CROSS_ENTROPY);
    f->x = makeFloatTensor((size_t[]){1, 9, 128}, 3, 1.0f);
    f->y = makeOneHot(6, 2);
}

static void buildHarCnn(zooFixture_t *f) {
    buildHarZoo(f, false);
}

static void buildTruncatedHar(zooFixture_t *f) {
    buildHarZoo(f, true);
}

/* MSE after Softmax: the Softmax backward runs and reads its logits (no CE
 * positional skip). */
static void buildSoftmaxMse(zooFixture_t *f) {
    beginZoo(f);
    f->model[0] = makeLinear(4, 3, false, 0);
    f->model[1] = makeSoftmax();
    f->n = 2;
    f->x = makeFloatTensor((size_t[]){1, 4}, 2, 1.0f);
    mseLabel(f, 3);
}

/* A frozen LayerNorm and a frozen Linear above deepest 0: the norm's backward
 * reads its input, the frozen GEMM's does not. */
static void buildFrozenLayerNorm(zooFixture_t *f) {
    beginZoo(f);
    f->model[0] = makeLinear(4, 4, false, 0);
    f->model[1] = makeLayerNorm(4, true);
    f->model[2] = makeLinear(4, 4, true, 2);
    f->model[3] = makeLinear(4, 2, false, 3);
    f->n = 4;
    f->x = makeFloatTensor((size_t[]){1, 4}, 2, 1.0f);
    mseLabel(f, 2);
}

/* Conv1d -> frozen GroupNorm -> Flatten -> Linear: a frozen norm above
 * deepest on the [B, C, L] path. */
static void buildFrozenGroupNorm(zooFixture_t *f) {
    beginZoo(f);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, &g_floatQ);
    const rngKey_t initKey0 = rngFold(rngKeyFromSeed(7u), RNG_TAG_INIT, 0u);
    f->model[0] = conv1dLayerInit(
        &(conv1dInit_t){
            .inChannels = 4, .outChannels = 4, .kernelSize = 1, .weightInit.key = &initKey0},
        &lq);
    f->model[1] = groupNormLayerInit(
        &(groupNormInit_t){.numGroups = 2, .numChannels = 4, .trainable = TRAINABLE_FALSE}, &lq);
    f->model[2] = flattenLayerInit();
    f->model[3] = makeLinear(12, 2, false, 3);
    f->n = 4;
    f->x = makeFloatTensor((size_t[]){1, 4, 3}, 3, 1.0f);
    mseLabel(f, 2);
}

/* Nothing trains: FORWARD x n and LOSS_FORWARD only, four events still. */
static void buildAllFrozen(zooFixture_t *f) {
    beginZoo(f);
    f->model[0] = makeLinear(4, 2, true, 0);
    f->model[1] = makeRelu(&g_floatQ);
    f->n = 2;
    f->x = makeFloatTensor((size_t[]){1, 4}, 2, 1.0f);
    mseLabel(f, 2);
}

/* Dropout draws its mask from its layer's mask stream under the call key. */
static void buildDropout(zooFixture_t *f) {
    beginZoo(f);
    f->mask = makeBoolMask(4);
    f->model[0] = makeLinear(4, 4, false, 0);
    f->model[1] = dropoutLayerInit(0.5f, f->mask, &g_floatQ, &g_floatQ);
    f->model[2] = makeLinear(4, 2, false, 2);
    f->n = 3;
    f->x = makeFloatTensor((size_t[]){1, 4}, 2, 1.0f);
    mseLabel(f, 2);
}

/* Two Quantization layers: ACT 2 is SYM_INT32 at qMaxBits 8, GRAD 2 and
 * GRAD 1 at qMaxBits 10 (a SYM -> SYM requant in the first layer's
 * backward), so every SYM width differs from the int12 default. */
static void buildQuantSym(zooFixture_t *f) {
    beginZoo(f);
    quantization_t *act = keepTemplate(f, quantizationInitSymInt32WithBits(HALF_AWAY, 8));
    quantization_t *grad = keepTemplate(f, quantizationInitSymInt32WithBits(HALF_AWAY, 10));
    f->model[0] = makeLinear(4, 4, false, 0);
    f->model[1] = makeQuant(act, grad);
    f->model[2] = makeQuant(&g_floatQ, grad);
    f->model[3] = makeLinear(4, 2, false, 3);
    f->n = 4;
    f->x = makeFloatTensor((size_t[]){1, 4}, 2, 1.0f);
    mseLabel(f, 2);
}

/* A Linear whose forward op rounds stochastically into a SYM_INT32 wire: its
 * OUT_WRITE epilogue draws once per element under the op's own rounding (the
 * wire's storage config stays HALF_AWAY). A Quantization layer dequantizes the
 * wire for the trained Linear behind it and hands back a HALF_AWAY SYM_INT32
 * dx, so only the forward draws. */
static void buildSrForward(zooFixture_t *f) {
    beginZoo(f);
    quantization_t *act = keepTemplate(f, quantizationInitSymInt32WithBits(HALF_AWAY, 8));
    quantization_t *grad = keepTemplate(f, quantizationInitSymInt32WithBits(HALF_AWAY, 10));
    layerQuant_t lq;
    layerQuantInitUniform(&lq, &g_floatQ);
    lq.forwardMath = (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = SR_HALF_AWAY};
    lq.outputQ = act;
    const rngKey_t initKey0 = rngFold(rngKeyFromSeed(7u), RNG_TAG_INIT, 0u);
    f->model[0] = linearLayerInit(&(linearInit_t){.inFeatures = 4,
                                                  .outFeatures = 16,
                                                  .trainable = TRAINABLE_DEFAULT,
                                                  .weightInit.key = &initKey0},
                                  &lq);
    f->model[1] = makeQuant(&g_floatQ, grad);
    f->model[2] = makeLinear(16, 2, false, 2);
    f->n = 3;
    f->x = makeFloatTensor((size_t[]){1, 4}, 2, 1.0f);
    mseLabel(f, 2);
}

/* Flatten at 0: ACT 1 takes the caller's input config. */
static void buildFlattenAt0(zooFixture_t *f) {
    beginZoo(f);
    f->model[0] = flattenLayerInit();
    f->model[1] = makeLinear(6, 2, false, 1);
    f->n = 2;
    f->x = makeFloatTensor((size_t[]){1, 2, 3}, 3, 1.0f);
    mseLabel(f, 2);
}

/* The F1 alignment model: ACT 1 is a 5-byte per-tensor BFP wire. */
static void buildF1Zoo(zooFixture_t *f) {
    beginZoo(f);
    quantization_t *bfp = keepTemplate(f, quantizationInitBfp(8, 8, HALF_AWAY));
    f->model[0] = makeQuant(bfp, &g_floatQ);
    f->model[1] = makeLinear(5, 1, false, 1);
    f->n = 2;
    f->x = makeFloatTensor((size_t[]){1, 5}, 2, 1.0f);
    mseLabel(f, 1);
}

/* A grouped BFP wire: 8 elements in groups of 4 (the numberOfValues /
 * groupSize arm); the template's own numGroups is ignored. */
static void buildGroupedBfp(zooFixture_t *f) {
    beginZoo(f);
    quantization_t *bfp = keepTemplate(f, quantizationInitBfpGrouped(8, 8, HALF_AWAY, 2, 4));
    f->model[0] = makeQuant(bfp, &g_floatQ);
    f->model[1] = makeLinear(8, 2, false, 1);
    f->n = 2;
    f->x = makeFloatTensor((size_t[]){1, 8}, 2, 1.0f);
    mseLabel(f, 2);
}

/* n = 1 under CrossEntropy: the Softmax alone (CE requires the last Softmax);
 * nothing trains, no BACKWARD step: forward and loss only. */
static void buildSingleLayerCe(zooFixture_t *f) {
    beginZoo(f);
    f->model[0] = makeSoftmax();
    f->n = 1;
    f->loss = defaultLossConfig(CROSS_ENTROPY);
    f->x = makeFloatTensor((size_t[]){1, 4}, 2, 1.0f);
    f->y = makeOneHot(4, 1);
}

/* CE with only the last Linear trainable: deepest 2 = top. */
static void buildCeLastLinearOnly(zooFixture_t *f) {
    beginZoo(f);
    f->model[0] = makeLinear(4, 4, true, 0);
    f->model[1] = makeRelu(&g_floatQ);
    f->model[2] = makeLinear(4, 3, false, 2);
    f->model[3] = makeSoftmax();
    f->n = 4;
    f->loss = defaultLossConfig(CROSS_ENTROPY);
    f->x = makeFloatTensor((size_t[]){1, 4}, 2, 1.0f);
    f->y = makeOneHot(3, 0);
}

/* CE over a model whose last layer is not a Softmax: CE's backward is the
 * combined Softmax + CE gradient, so the skipped last layer must be the
 * Softmax; this topology dies (testCeWithoutATrailingSoftmaxDies). */
static void buildCeWithoutSoftmax(zooFixture_t *f) {
    beginZoo(f);
    f->model[0] = makeLinear(4, 3, false, 0);
    f->model[1] = makeRelu(&g_floatQ);
    f->n = 2;
    f->loss = defaultLossConfig(CROSS_ENTROPY);
    f->x = makeFloatTensor((size_t[]){1, 4}, 2, 1.0f);
    f->y = makeOneHot(3, 2);
}

/* BatchNorm1d (#460): its backward reads the training flag, and its training
 * forward moves the running stats. Four rows, so the batch variance is not 0. */
static void buildBatchNorm(zooFixture_t *f) {
    beginZoo(f);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, &g_floatQ);
    f->model[0] = batchNorm1dLayerInit(&(batchNorm1dInit_t){.numChannels = 2}, &lq);
    f->model[1] = makeLinear(2, 2, false, 1);
    f->n = 2;
    f->loss = defaultLossConfig(MSE);
    f->x = makeFloatTensor((size_t[]){4, 2}, 2, 1.0f);
    f->y = makeFloatTensor((size_t[]){4, 2}, 2, 0.5f);
}

/* Conv1d -> ConvTranspose1d -> Flatten -> Linear under MSE. ConvTranspose1d
 * reads its input only for the weight grad. The frozen one sits above the
 * trainable Conv1d: at the deepest position the frozen-layer cut would drop
 * its backward, and its "does not read" case would never run. */
static void buildConvTransposed(zooFixture_t *f, bool frozen) {
    beginZoo(f);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, &g_floatQ);
    const rngKey_t initKey0 = rngFold(rngKeyFromSeed(7u), RNG_TAG_INIT, 0u);
    const rngKey_t initKey1 = rngFold(rngKeyFromSeed(7u), RNG_TAG_INIT, 1u);
    f->model[0] = conv1dLayerInit(
        &(conv1dInit_t){
            .inChannels = 2, .outChannels = 2, .kernelSize = 1, .weightInit.key = &initKey0},
        &lq);
    f->model[1] = conv1dTransposedLayerInit(
        &(conv1dTransposedInit_t){.inChannels = 2,
                                  .outChannels = 2,
                                  .kernelSize = 2,
                                  .trainable = frozen ? TRAINABLE_FALSE : TRAINABLE_DEFAULT,
                                  .weightInit.key = &initKey1},
        &lq);
    f->model[2] = flattenLayerInit();
    f->model[3] = makeLinear(8, 2, false, 3);
    f->n = 4;
    f->x = makeFloatTensor((size_t[]){1, 2, 3}, 3, 1.0f);
    mseLabel(f, 2);
}

static void buildConvTransposedTrainable(zooFixture_t *f) {
    buildConvTransposed(f, false);
}

static void buildFrozenConvTransposed(zooFixture_t *f) {
    buildConvTransposed(f, true);
}

/* Conv1d -> AdaptiveAvgPool1d (length 5 -> 2) -> Flatten -> Linear under
 * MSE: the pool's backward reads no input, so under LIVENESS its input dies
 * at its forward. */
static void buildAdaptiveAvgPool(zooFixture_t *f) {
    beginZoo(f);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, &g_floatQ);
    const rngKey_t initKey0 = rngFold(rngKeyFromSeed(7u), RNG_TAG_INIT, 0u);
    f->model[0] = conv1dLayerInit(
        &(conv1dInit_t){
            .inChannels = 2, .outChannels = 2, .kernelSize = 1, .weightInit.key = &initKey0},
        &lq);
    f->model[1] = adaptiveAvgPool1dLayerInit(&(adaptiveAvgPool1dInit_t){.outputSize = 2}, &lq);
    f->model[2] = flattenLayerInit();
    f->model[3] = makeLinear(4, 2, false, 3);
    f->n = 4;
    f->x = makeFloatTensor((size_t[]){1, 2, 5}, 3, 1.0f);
    mseLabel(f, 2);
}

/* buildQuantSym with a stochastically rounded ACT template and 16 features
 * (enough draws that two keys do not round alike): Quantization layer 1
 * converts the FLOAT32 ACT 1 into the SYM_INT32 ACT 2 with one draw per
 * element from its FORWARD-phase convert stream. */
static void buildSrQuant(zooFixture_t *f) {
    beginZoo(f);
    quantization_t *act = keepTemplate(f, quantizationInitSymInt32WithBits(SR_HALF_AWAY, 8));
    quantization_t *grad = keepTemplate(f, quantizationInitSymInt32WithBits(HALF_AWAY, 10));
    f->model[0] = makeLinear(4, 16, false, 0);
    f->model[1] = makeQuant(act, grad);
    f->model[2] = makeQuant(&g_floatQ, grad);
    f->model[3] = makeLinear(16, 2, false, 3);
    f->n = 4;
    f->x = makeFloatTensor((size_t[]){1, 4}, 2, 1.0f);
    mseLabel(f, 2);
}

/* A frozen Linear on SYM_INT32 arithmetic that rounds stochastically: its
 * forward draws for the SYM operands it writes and for its bias seed, whose
 * SYM_INT32 parameter rounds SR_HALF_AWAY when it is rescaled into the
 * accumulator's scale. Parameters are FLOAT32-initialised and requantized in
 * place (the factory initialises FLOAT32 storage only); a Quantization layer
 * hands FLOAT32 to the trained Linear behind it. */
static void buildSymSrBias(zooFixture_t *f) {
    beginZoo(f);
    quantization_t *act = keepTemplate(f, quantizationInitSymInt32WithBits(HALF_AWAY, 12));
    quantization_t *weightQ = keepTemplate(f, quantizationInitSymInt32WithBits(HALF_AWAY, 8));
    quantization_t *biasQ = keepTemplate(f, quantizationInitSymInt32WithBits(HALF_AWAY, 16));
    layerQuant_t lq;
    layerQuantInitUniform(&lq, &g_floatQ);
    lq.forwardMath = (arithmetic_t){.type = ARITH_SYM_INT32, .roundingMode = SR_HALF_AWAY};
    lq.outputQ = act;
    const rngKey_t initKey0 = rngFold(rngKeyFromSeed(7u), RNG_TAG_INIT, 0u);
    f->model[0] = linearLayerInit(&(linearInit_t){.inFeatures = 4,
                                                  .outFeatures = 4,
                                                  .trainable = TRAINABLE_FALSE,
                                                  .weightInit.key = &initKey0},
                                  &lq);
    linearConfig_t *cfg = f->model[0]->config->linear;
    requantizeTensorInPlace(cfg->weights->param, weightQ);
    requantizeTensorInPlace(cfg->bias->param, biasQ);
    ((symInt32QConfig_t *)cfg->bias->param->quantization->qConfig)->roundingMode = SR_HALF_AWAY;
    f->model[1] = makeQuant(&g_floatQ, &g_floatQ);
    f->model[2] = makeLinear(4, 2, false, 2);
    f->n = 3;
    f->x = makeFloatTensor((size_t[]){1, 4}, 2, 1.0f);
    mseLabel(f, 2);
}

/* A native BFP Softmax under MSE that rounds stochastically twice in its
 * forward: the exp's shifts (BFP_SHIFT_SR, its SOFTMAX_SHIFT stream) and the
 * pack into its BFP output (SR_HALF_AWAY, the OUT_WRITE epilogue). Its
 * backward recomputes the softmax from its input with the forward's shift
 * draws. One row of 8: the BFP Softmax is single-row. */
static void buildBfpSrSoftmaxMse(zooFixture_t *f) {
    beginZoo(f);
    quantization_t *in = keepTemplate(f, quantizationInitBfp(16, 8, HALF_AWAY));
    quantization_t *out = keepTemplate(f, quantizationInitBfp(16, 8, SR_HALF_AWAY));
    f->model[0] = makeLinear(4, 8, false, 0);
    f->model[1] = makeQuant(in, &g_floatQ);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, out);
    f->model[2] = softmaxLayerInit(&lq);
    softmaxSetBfpExpShiftRounding(f->model[2], BFP_SHIFT_SR);
    f->n = 3;
    f->x = makeFloatTensor((size_t[]){1, 4}, 2, 1.0f);
    mseLabel(f, 8);
}

/* Dropout on BFP wires (the ARITH_BFP arm): its forward draws the mask and
 * re-packs the masked, scaled values into a BFP output that rounds
 * stochastically (its DROPOUT_BRIDGE stream). p = 0.25 scales by 4/3, so the
 * re-pack is inexact and its draws matter (p = 0.5 scales by 2, exactly).
 * Both wires share one block grid (8 elements in groups of 4); a Quantization
 * layer hands FLOAT32 to the trained Linear behind it. */
static void buildBfpSrDropoutBridge(zooFixture_t *f) {
    beginZoo(f);
    quantization_t *in = keepTemplate(f, quantizationInitBfpGrouped(8, 8, HALF_AWAY, 2, 4));
    quantization_t *out = keepTemplate(f, quantizationInitBfpGrouped(8, 8, SR_HALF_AWAY, 2, 4));
    f->mask = makeBoolMask(8);
    f->model[0] = makeQuant(in, &g_floatQ);
    f->model[1] = dropoutLayerInit(0.25f, f->mask, out, out);
    f->model[2] = makeQuant(&g_floatQ, &g_floatQ);
    f->model[3] = makeLinear(8, 2, false, 3);
    f->n = 4;
    f->x = makeFloatTensor((size_t[]){1, 8}, 2, 1.0f);
    mseLabel(f, 2);
}

/* ---- capturing one call (remat P1, P3-P5, P9) ---- */

/* Static, never reserved, so a capture cannot move the memory-profile
 * counters it sits beside (remat P5). */
#define BLOB_MAX_BYTES 262144u
typedef struct blob {
    size_t used;
    uint8_t bytes[BLOB_MAX_BYTES];
} blob_t;

#define CAPTURE_MAX_EVENTS 8
typedef struct runCapture {
    float loss;
    size_t numEvents;                      /* remat P3 */
    odtEvent_t events[CAPTURE_MAX_EVENTS]; /* remat P3 */
    size_t memBefore;                      /* remat P5 */
    size_t memAfter;                       /* remat P5 */
    blob_t values;                         /* remat P1 */
    blob_t trace;                          /* remat P4 */
} runCapture_t;
/* The oracle's capture: the explicit reference's (initReference), under the
 * same call key as the side it is compared with. */
static runCapture_t g_oracle;
static runCapture_t g_driver;

static void appendBytes(blob_t *b, const void *src, size_t n) {
    TEST_ASSERT_TRUE_MESSAGE(b->used + n <= BLOB_MAX_BYTES, "raise BLOB_MAX_BYTES");
    memcpy(b->bytes + b->used, src, n);
    b->used += n;
}

/* A tensor's shape (rank, dims, dim order) and bytes with its dynamic quantization state: the SYM
 * scale and the BFP exponents are values too (remat D9). */
static void captureTensor(blob_t *b, tensor_t *t) {
    size_t elements = calcNumberOfElementsByTensor(t);
    int type = (int)t->quantization->type;
    appendBytes(b, &type, sizeof type);
    appendBytes(b, &elements, sizeof elements);
    appendBytes(b, &t->shape->numberOfDimensions, sizeof t->shape->numberOfDimensions);
    appendBytes(b, t->shape->dimensions, t->shape->numberOfDimensions * sizeof(size_t));
    appendBytes(b, t->shape->orderOfDimensions, t->shape->numberOfDimensions * sizeof(size_t));
    appendBytes(b, t->data, calcNumberOfBytesForData(t->quantization, elements));
    if (t->quantization->type == SYM_INT32) {
        const symInt32QConfig_t *qc = t->quantization->qConfig;
        appendBytes(b, &qc->scale, sizeof odtScaleToFloat(qc->scale));
    } else if (t->quantization->type == BFP) {
        const bfpQConfig_t *qc = t->quantization->qConfig;
        appendBytes(b, &qc->numGroups, sizeof qc->numGroups);
        appendBytes(b, qc->exponents, qc->numGroups);
    }
}

/* Every parameter grad, into b; or, with b == NULL, zeroed. The zoo's grads
 * are FLOAT32, whose zero is all-zero bytes. */
static void forEachGrad(layer_t **model, size_t n, blob_t *b) {
    for (size_t i = 0; i < n; i++) {
        parameter_t *w = NULL;
        parameter_t *bias = NULL;
        if (!layerParameters(model[i], &w, &bias)) {
            continue;
        }
        parameter_t *params[2] = {w, bias};
        for (size_t p = 0; p < 2; p++) {
            tensor_t *g = (params[p] != NULL) ? getGradFromParameter(params[p]) : NULL;
            if (g == NULL) {
                continue; /* no bias, or a frozen layer (#380: no grad tensor) */
            }
            if (b != NULL) {
                captureTensor(b, g);
            } else {
                TEST_ASSERT_EQUAL_INT(FLOAT32, g->quantization->type);
                memset(g->data, 0, calcNumberOfElementsByTensor(g) * sizeof(float));
            }
        }
    }
}

/* BatchNorm1d's running stats: a training call moves them, so they are
 * captured as values and restored before the second run. */
#define BN_SAVE_MAX 16
typedef struct bnState {
    float mean[BN_SAVE_MAX];
    float var[BN_SAVE_MAX];
    uint64_t tracked;
} bnState_t;
static bnState_t g_bnSaved[ZOO_MAX_LAYERS];

static void bnStateIo(zooFixture_t *f, bool save, blob_t *b) {
    for (size_t i = 0; i < f->n; i++) {
        if (f->model[i]->type != BATCHNORM1D) {
            continue;
        }
        batchNorm1dConfig_t *c = f->model[i]->config->batchNorm1d;
        if (c->runningMean == NULL) {
            continue; /* untracked: no running statistics */
        }
        size_t bytes = calcNumberOfElementsByTensor(c->runningMean) * sizeof(float);
        TEST_ASSERT_TRUE(bytes <= sizeof g_bnSaved[i].mean);
        if (b != NULL) {
            captureTensor(b, c->runningMean);
            captureTensor(b, c->runningVar);
            appendBytes(b, &c->numBatchesTracked, sizeof c->numBatchesTracked);
        } else if (save) {
            memcpy(g_bnSaved[i].mean, c->runningMean->data, bytes);
            memcpy(g_bnSaved[i].var, c->runningVar->data, bytes);
            g_bnSaved[i].tracked = c->numBatchesTracked;
        } else {
            memcpy(c->runningMean->data, g_bnSaved[i].mean, bytes);
            memcpy(c->runningVar->data, g_bnSaved[i].var, bytes);
            c->numBatchesTracked = g_bnSaved[i].tracked;
        }
    }
}

static void countingHook(void *ctx, odtEvent_t event) {
    runCapture_t *cap = ctx;
    if (cap->numEvents < CAPTURE_MAX_EVENTS) {
        cap->events[cap->numEvents] = event;
    }
    cap->numEvents++;
}

/* "refwd" records per layer since the last reset: the recompute cells check
 * that their plan recomputed. */
static size_t g_refwds[ZOO_MAX_LAYERS];

/* remat P4: the (idx, phase) sequence and every traced tensor's bytes, without
 * the "refwd" records a recompute plan adds (the reference has none). */
static void recordingSink(void *ctx, size_t layerIdx, layerType_t layerType, const char *phase,
                          tensor_t *tensor) {
    if (strcmp(phase, "refwd") == 0) {
        TEST_ASSERT_LESS_THAN_size_t_MESSAGE(ZOO_MAX_LAYERS, layerIdx,
                                             "refwd record: layer index outside the zoo bound");
        g_refwds[layerIdx]++;
        return;
    }
    blob_t *b = ctx;
    char name[16] = {0};
    strncpy(name, phase, sizeof name - 1);
    appendBytes(b, &layerIdx, sizeof layerIdx);
    appendBytes(b, name, sizeof name);
    appendBytes(b, &layerType, sizeof layerType);
    captureTensor(b, tensor);
}

/* remat P9: the caller's input header and bytes; room for a 3-row HAR tail (13824 B). */
#define INPUT_MAX_BYTES 16384u
typedef struct inputSnapshot {
    tensor_t header;
    shape_t shape;
    size_t dims[TEST_MAX_RANK];
    size_t order[TEST_MAX_RANK];
    size_t bytes;
    uint8_t data[INPUT_MAX_BYTES];
} inputSnapshot_t;

static void snapshotInput(inputSnapshot_t *s, const tensor_t *x) {
    s->header = *x;
    s->shape = *x->shape;
    TEST_ASSERT_TRUE(x->shape->numberOfDimensions <= TEST_MAX_RANK);
    memcpy(s->dims, x->shape->dimensions, x->shape->numberOfDimensions * sizeof(size_t));
    memcpy(s->order, x->shape->orderOfDimensions, x->shape->numberOfDimensions * sizeof(size_t));
    s->bytes =
        calcNumberOfBytesForData(x->quantization, calcNumberOfElementsByTensor((tensor_t *)x));
    TEST_ASSERT_TRUE(s->bytes <= INPUT_MAX_BYTES);
    memcpy(s->data, x->data, s->bytes);
}

static void assertInputUnchanged(const inputSnapshot_t *s, const tensor_t *x) {
    TEST_ASSERT_EQUAL_MEMORY_MESSAGE(&s->header, x, sizeof *x, "remat P9: input header");
    TEST_ASSERT_EQUAL_MEMORY_MESSAGE(&s->shape, x->shape, sizeof s->shape, "remat P9: input shape");
    TEST_ASSERT_EQUAL_MEMORY_MESSAGE(s->dims, x->shape->dimensions,
                                     x->shape->numberOfDimensions * sizeof(size_t),
                                     "remat P9: input dims");
    TEST_ASSERT_EQUAL_MEMORY_MESSAGE(s->order, x->shape->orderOfDimensions,
                                     x->shape->numberOfDimensions * sizeof(size_t),
                                     "remat P9: input dim order");
    TEST_ASSERT_EQUAL_MEMORY_MESSAGE(s->data, x->data, s->bytes, "remat P9: input bytes");
}
static inputSnapshot_t g_input;

/* RUN_REFERENCE is the driver on the explicit HEAP + STORE_ALL reference; it
 * is the oracle, so its run saves the BN running stats. */
typedef enum { RUN_DRIVER, RUN_REFERENCE } runner_t;

/* One call from the same starting state: zeroed grads (they accumulate,
 * OUT_ACC) and restored BN running stats. The counting hook is installed
 * around the call only. */
static void captureRun(runner_t runner, zooFixture_t *f, const trainingCall_t *call,
                       runCapture_t *cap) {
    forEachGrad(f->model, f->n, NULL);
    bnStateIo(f, runner != RUN_DRIVER, NULL);
    cap->numEvents = 0;
    cap->values.used = 0;
    cap->trace.used = 0;
    snapshotInput(&g_input, f->x);

    cap->memBefore = memProfileCurrentBytes();
    odtHookSet(countingHook, cap);
    trainingStats_t *stats = tracedGrads(&MODEL_CHAIN(f->model, f->n), f->loss, REDUCTION_MEAN,
                                         f->x, f->y, recordingSink, &cap->trace, call);
    odtHookSet(NULL, NULL);
    cap->loss = stats->loss;
    captureTensor(&cap->values, stats->output);
    freeTrainingStats(stats);
    cap->memAfter = memProfileCurrentBytes();

    forEachGrad(f->model, f->n, &cap->values);
    bnStateIo(f, false, &cap->values);
    assertInputUnchanged(&g_input, f->x);
}

/* A failure message that names the matrix cell; cell == NULL is the NULL
 * path, whose messages stay bare. */
static char g_message[128];
static const char *say(const char *cell, const char *what) {
    if (cell == NULL) {
        return what;
    }
    (void)snprintf(g_message, sizeof g_message, "%s: %s", cell, what);
    return g_message;
}

static void assertSameValues(const char *cell) {
    TEST_ASSERT_TRUE(g_oracle.values.used > 0);
    TEST_ASSERT_EQUAL_MEMORY_MESSAGE(&g_oracle.loss, &g_driver.loss, sizeof g_oracle.loss,
                                     say(cell, "remat P1: loss"));
    TEST_ASSERT_EQUAL_size_t_MESSAGE(g_oracle.values.used, g_driver.values.used,
                                     say(cell, "remat P1: captured byte count"));
    TEST_ASSERT_EQUAL_MEMORY_MESSAGE(
        g_oracle.values.bytes, g_driver.values.bytes, g_oracle.values.used,
        say(cell, "remat P1: output snapshot, parameter grads, BN running stats"));
}

static void assertConforms(const char *cell) {
    assertSameValues(cell);
    TEST_ASSERT_EQUAL_size_t_MESSAGE(4, g_driver.numEvents,
                                     say(cell, "remat P3: four hook events"));
    TEST_ASSERT_EQUAL_size_t_MESSAGE(g_oracle.numEvents, g_driver.numEvents,
                                     say(cell, "remat P3: event count"));
    TEST_ASSERT_EQUAL_MEMORY_MESSAGE(g_oracle.events, g_driver.events,
                                     g_driver.numEvents * sizeof(odtEvent_t),
                                     say(cell, "remat P3: event order"));
    TEST_ASSERT_EQUAL_size_t_MESSAGE(g_oracle.trace.used, g_driver.trace.used,
                                     say(cell, "remat P4: trace byte count"));
    TEST_ASSERT_EQUAL_MEMORY_MESSAGE(g_oracle.trace.bytes, g_driver.trace.bytes,
                                     g_oracle.trace.used,
                                     say(cell, "remat P4: trace (idx, phase, tensor)"));
    TEST_ASSERT_EQUAL_size_t_MESSAGE(g_oracle.memBefore, g_oracle.memAfter,
                                     "remat P5: the oracle releases everything but the stats");
    TEST_ASSERT_EQUAL_size_t_MESSAGE(
        g_driver.memBefore, g_driver.memAfter,
        say(cell, "remat P5: the driver releases everything but the stats"));
}

/* The oracle: the driver on an explicit HEAP + STORE_ALL scheduler (not the
 * NULL path, which runs the default LIVENESS plan), under the same call key
 * as the side it is compared with. It is the driver itself, so a value bug
 * that every scheduler shares cannot show here; the layer and loss golds
 * catch those. */
static void initReference(rematScheduler_t *s, zooFixture_t *f) {
    rematHeapInit(s, &MODEL_CHAIN(f->model, f->n), f->loss, f->x, NULL);
}

#define ZOO_KEY_SEED 0x2a5eu

/* Call i of one update under a fixed root: every side of a comparison runs
 * call i under this key, so a draw can differ only by order or by key path. */
static rngKey_t zooCallKey(size_t callIndex) {
    trainingRng_t rng;
    trainingRngInit(&rng, ZOO_KEY_SEED);
    return trainingRngCallKey(trainingRngStepKey(&rng), callIndex);
}

static void captureReferenceRun(zooFixture_t *f, const rngKey_t *key, runCapture_t *cap) {
    rematScheduler_t ref;
    initReference(&ref, f);
    captureRun(RUN_REFERENCE, f, &(trainingCall_t){.remat = &ref, .key = key}, cap);
    rematSchedulerDeinit(&ref);
}

static void assertNullPathMatchesTheReference(void (*build)(zooFixture_t *)) {
    const rngKey_t key = zooCallKey(0);
    zooFixture_t f;
    build(&f);
    captureReferenceRun(&f, &key, &g_oracle);
    captureRun(RUN_DRIVER, &f, &(trainingCall_t){.key = &key}, &g_driver);
    freeZoo(&f);
    assertConforms(NULL);
}

static trainingStats_t *runOnce(zooFixture_t *f, const trainingCall_t *call) {
    return calculateGradsSequential(&MODEL_CHAIN(f->model, f->n), f->loss, REDUCTION_MEAN, f->x,
                                    f->y, call);
}

/* A caller that does not zero between calls: the grads accumulate over both,
 * BN's running stats move twice and Dropout draws a mask in each call. */
static void captureTwoCalls(runner_t runner, zooFixture_t *f, const trainingCall_t *first,
                            const trainingCall_t *second, runCapture_t *cap) {
    forEachGrad(f->model, f->n, NULL);
    bnStateIo(f, runner != RUN_DRIVER, NULL);
    cap->values.used = 0;
    freeTrainingStats(runOnce(f, first));
    trainingStats_t *stats = runOnce(f, second);
    cap->loss = stats->loss;
    captureTensor(&cap->values, stats->output);
    freeTrainingStats(stats);
    forEachGrad(f->model, f->n, &cap->values);
    bnStateIo(f, false, &cap->values);
}

/* remat P6 on the reference: two reference calls, each under its own call
 * key, against two NULL-path calls under the same two keys. */
static void assertTwoCallsMatchTheReference(void (*build)(zooFixture_t *)) {
    const rngKey_t keys[2] = {zooCallKey(0), zooCallKey(1)};
    zooFixture_t f;
    build(&f);
    rematScheduler_t ref;
    initReference(&ref, &f);
    captureTwoCalls(RUN_REFERENCE, &f, &(trainingCall_t){.remat = &ref, .key = &keys[0]},
                    &(trainingCall_t){.remat = &ref, .key = &keys[1]}, &g_oracle);
    rematSchedulerDeinit(&ref);
    captureTwoCalls(RUN_DRIVER, &f, &(trainingCall_t){.key = &keys[0]},
                    &(trainingCall_t){.key = &keys[1]}, &g_driver);
    freeZoo(&f);
    assertSameValues(NULL);
}

/* ---- the NULL scheduler against the reference, fixture by fixture ---- */

/* The plain wrapper as well: calculateGradsSequential and tracedGrads share
 * one body, and the sink only observes. */
void testNullPathMatchesTheReferenceOnTheMlp(void) {
    zooFixture_t f;
    buildMlp(&f);
    rematScheduler_t ref;
    initReference(&ref, &f);
    forEachGrad(f.model, f.n, NULL);
    trainingStats_t *reference =
        calculateGradsSequential(&MODEL_CHAIN(f.model, f.n), f.loss, REDUCTION_MEAN, f.x, f.y,
                                 &(trainingCall_t){.remat = &ref});
    g_oracle.values.used = 0;
    g_oracle.loss = reference->loss;
    captureTensor(&g_oracle.values, reference->output);
    freeTrainingStats(reference);
    forEachGrad(f.model, f.n, &g_oracle.values);
    rematSchedulerDeinit(&ref);

    forEachGrad(f.model, f.n, NULL);
    trainingStats_t *driver = calculateGradsSequential(&MODEL_CHAIN(f.model, f.n), f.loss,
                                                       REDUCTION_MEAN, f.x, f.y, NULL);
    g_driver.values.used = 0;
    g_driver.loss = driver->loss;
    captureTensor(&g_driver.values, driver->output);
    freeTrainingStats(driver);
    forEachGrad(f.model, f.n, &g_driver.values);
    freeZoo(&f);
    assertSameValues(NULL);
}

void testTracedMlpConforms(void) {
    assertNullPathMatchesTheReference(buildMlp);
}

void testHarCnnUnderCeConforms(void) {
    assertNullPathMatchesTheReference(buildHarCnn);
}

void testSoftmaxUnderMseConforms(void) {
    assertNullPathMatchesTheReference(buildSoftmaxMse);
}

void testFrozenLayerNormAboveDeepestConforms(void) {
    assertNullPathMatchesTheReference(buildFrozenLayerNorm);
}

/* Same-shape layers of one model start from different weights (each makeLinear
 * position roots its own init key): a scheduler that bound one Linear's
 * parameters to the other's would otherwise still match the reference. */
void testFrozenLayerNormSameShapeLinearsStartFromDifferentWeights(void) {
    zooFixture_t f;
    buildFrozenLayerNorm(&f);
    const float *w0 = (const float *)f.model[0]->config->linear->weights->param->data;
    const float *w2 = (const float *)f.model[2]->config->linear->weights->param->data;
    TEST_ASSERT_FALSE(memcmp(w0, w2, 16 * sizeof(float)) == 0);
    freeZoo(&f);
}

void testFrozenGroupNormAboveDeepestConforms(void) {
    assertNullPathMatchesTheReference(buildFrozenGroupNorm);
}

void testTruncatedHarConforms(void) {
    assertNullPathMatchesTheReference(buildTruncatedHar);
}

void testAllFrozenModelConforms(void) {
    assertNullPathMatchesTheReference(buildAllFrozen);
}

void testDropoutConforms(void) {
    assertNullPathMatchesTheReference(buildDropout);
}

void testSrForwardConforms(void) {
    assertNullPathMatchesTheReference(buildSrForward);
}

static void runTheSrForwardFixtureWithoutAKey(void) {
    zooFixture_t f;
    buildSrForward(&f);
    freeTrainingStats(calculateGradsSequential(&MODEL_CHAIN(f.model, f.n), f.loss, REDUCTION_MEAN,
                                               f.x, f.y, NULL));
}

/* No key, no randomness: a training call on a fixture that draws stops at
 * its first draw when the call carries no key. */
void testCalculateGradsWithoutAKeyExitsOnAnSrFixture(void) {
    ASSERT_EXITS_WITH_OUTPUT(1, "roundByMode: SR rounding without a stream",
                             runTheSrForwardFixtureWithoutAKey());
}

void testQuantizationToSymInt32WiresConforms(void) {
    assertNullPathMatchesTheReference(buildQuantSym);
}

void testFlattenAt0Conforms(void) {
    assertNullPathMatchesTheReference(buildFlattenAt0);
}

void testPerTensorBfpF1ModelConforms(void) {
    assertNullPathMatchesTheReference(buildF1Zoo);
}

void testGroupedBfpWireConforms(void) {
    assertNullPathMatchesTheReference(buildGroupedBfp);
}

void testSingleLayerUnderCeConforms(void) {
    assertNullPathMatchesTheReference(buildSingleLayerCe);
}

void testCeWithOnlyTheLastLinearTrainableConforms(void) {
    assertNullPathMatchesTheReference(buildCeLastLinearOnly);
}

void testBatchNormConforms(void) {
    assertNullPathMatchesTheReference(buildBatchNorm);
}

static void runCeWithoutSoftmax(void) {
    zooFixture_t f;
    buildCeWithoutSoftmax(&f);
    freeTrainingStats(runOnce(&f, NULL));
}

void testCeWithoutATrailingSoftmaxDies(void) {
    ASSERT_EXITS_WITH_OUTPUT(1, "so the model must end in a SOFTMAX layer", runCeWithoutSoftmax());
}

void testConvTransposedConforms(void) {
    assertNullPathMatchesTheReference(buildConvTransposedTrainable);
}

void testFrozenConvTransposedAboveDeepestConforms(void) {
    assertNullPathMatchesTheReference(buildFrozenConvTransposed);
}

void testAdaptiveAvgPoolConforms(void) {
    assertNullPathMatchesTheReference(buildAdaptiveAvgPool);
}

void testTwoCallsInARowMatchTheReferenceOnBatchNorm(void) {
    assertTwoCallsMatchTheReference(buildBatchNorm);
}

void testTwoCallsInARowMatchTheReferenceOnDropout(void) {
    assertTwoCallsMatchTheReference(buildDropout);
}

/* The "agrad" trace phase fires BEFORE the layer's backward. Most backwards
 * leave their gradIn as it is, so the traced bytes cannot tell before from
 * after; in an in-place call a ReLU, Dropout or Flatten backward overwrites
 * its gradIn, and the sink sees the bytes before that write. The layer's own
 * weight grad tells the order: zeroed before the call, written by its
 * backward. */
typedef struct agradProbe {
    zooFixture_t *f;
    size_t agrads;
    size_t writtenAtAgrad;
} agradProbe_t;

static void agradOrderSink(void *ctx, size_t layerIdx, layerType_t layerType, const char *phase,
                           tensor_t *tensor) {
    (void)layerType;
    (void)tensor;
    agradProbe_t *p = ctx;
    parameter_t *w = NULL;
    parameter_t *b = NULL;
    if (strcmp(phase, "agrad") != 0) {
        return;
    }
    p->agrads++;
    if (!layerParameters(p->f->model[layerIdx], &w, &b) || getGradFromParameter(w) == NULL) {
        return;
    }
    tensor_t *g = getGradFromParameter(w);
    const uint8_t *bytes = g->data;
    size_t n = calcNumberOfBytesForData(g->quantization, calcNumberOfElementsByTensor(g));
    for (size_t i = 0; i < n; i++) {
        if (bytes[i] != 0) {
            p->writtenAtAgrad++;
            return;
        }
    }
}

static agradProbe_t probeAgradOrder(void) {
    zooFixture_t f;
    buildMlp(&f);
    forEachGrad(f.model, f.n, NULL);
    agradProbe_t p = {.f = &f};
    freeTrainingStats(tracedGrads(&MODEL_CHAIN(f.model, f.n), f.loss, REDUCTION_MEAN, f.x, f.y,
                                  agradOrderSink, &p, NULL));
    freeZoo(&f);
    return p;
}

void testAgradFiresBeforeTheLayersBackward(void) {
    agradProbe_t driver = probeAgradOrder();
    TEST_ASSERT_EQUAL_size_t_MESSAGE(3, driver.agrads, "driver: agrad at layers 2, 1, 0");
    TEST_ASSERT_EQUAL_size_t_MESSAGE(0, driver.writtenAtAgrad, "driver: agrad before backward");
}

/* ---- what the validating interpreter changes: checked inputs, named exits ---- */

/* ACT 0 is borrowed, so it is exempt from the bind generation but not from
 * residency. A validator rule: with ODT_REMAT_CHECK=OFF nothing names it. */
#ifdef ODT_REMAT_CHECK
void testAnInputWithoutBytesExitsBeforeLayer0Runs(void) {
    zooFixture_t f;
    buildMlp(&f);
    uint8_t *bytes = f.x->data;
    f.x->data = NULL;
    ASSERT_EXITS_WITH_OUTPUT(
        1, "remat[heap]: step #0 FORWARD(layer 0) violates 'operand not resident: in ACT 0'",
        freeTrainingStats(calculateGradsSequential(&MODEL_CHAIN(f.model, f.n), f.loss,
                                                   REDUCTION_MEAN, f.x, f.y, NULL)));
    f.x->data = bytes;
    freeZoo(&f);
}
#endif

/* The wire table cannot describe an empty model. The label has the input's
 * shape, so only the model size keeps the call from running. */
void testAnEmptyModelExitsNamingIt(void) {
    zooFixture_t f;
    buildMlp(&f);
    tensor_t *inputShapedLabel = makeFloatTensor((size_t[]){1, 4}, 2, 0.5f);
    ASSERT_EXITS_WITH_OUTPUT(
        1, "rematWireTableInit: modelSize == 0: nothing to schedule",
        freeTrainingStats(calculateGradsSequential(&MODEL_CHAIN(f.model, 0), f.loss, REDUCTION_MEAN,
                                                   f.x, inputShapedLabel, NULL)));
    freeTensor(inputShapedLabel);
    freeZoo(&f);
}

/* Wire headers carry no sparsity marker (an input's marker is not
 * propagated), so a marked input yields an unmarked output snapshot and
 * nothing is reserved for markers. The values still match the reference. */
void testAMarkedInputYieldsAnUnmarkedOutputAndLeaksNothing(void) {
    zooFixture_t f;
    buildMlp(&f);
    sparsity_t marker = {0};
    f.x->sparsity = &marker;
    captureReferenceRun(&f, NULL, &g_oracle);

    forEachGrad(f.model, f.n, NULL);
    g_driver.values.used = 0;
    size_t before = memProfileCurrentBytes();
    trainingStats_t *stats = calculateGradsSequential(&MODEL_CHAIN(f.model, f.n), f.loss,
                                                      REDUCTION_MEAN, f.x, f.y, NULL);
    bool outputMarked = stats->output->sparsity != NULL;
    g_driver.loss = stats->loss;
    captureTensor(&g_driver.values, stats->output);
    freeTrainingStats(stats);
    size_t after = memProfileCurrentBytes();
    forEachGrad(f.model, f.n, &g_driver.values);

    f.x->sparsity = NULL;
    freeZoo(&f);
    TEST_ASSERT_FALSE_MESSAGE(outputMarked, "the output snapshot carries no sparsity marker");
    TEST_ASSERT_EQUAL_size_t_MESSAGE(before, after, "no marker is reserved, so none leaks");
    assertSameValues(NULL);
}

/* ---- a caller's scheduler through the call struct: borrowed, never torn down ---- */

/* remat P1's values of one call from zeroed grads: the loss, the output snapshot and
 * every parameter grad. */
static void captureValues(zooFixture_t *f, const trainingCall_t *call, runCapture_t *cap) {
    forEachGrad(f->model, f->n, NULL);
    cap->values.used = 0;
    trainingStats_t *stats = calculateGradsSequential(&MODEL_CHAIN(f->model, f->n), f->loss,
                                                      REDUCTION_MEAN, f->x, f->y, call);
    cap->loss = stats->loss;
    captureTensor(&cap->values, stats->output);
    freeTrainingStats(stats);
    forEachGrad(f->model, f->n, &cap->values);
}

static void captureReferenceValues(zooFixture_t *f, runCapture_t *cap) {
    rematScheduler_t ref;
    initReference(&ref, f);
    captureValues(f, &(trainingCall_t){.remat = &ref}, cap);
    rematSchedulerDeinit(&ref);
}

/* Built from the fixture's own model and input, so the first bind's key check
 * passes. */
static void initFixtureHeap(rematScheduler_t *s, zooFixture_t *f) {
    rematHeapInit(s, &MODEL_CHAIN(f->model, f->n), f->loss, f->x, NULL);
}

static rematReport_t reportOf(const rematScheduler_t *s) {
    rematReport_t r;
    rematSchedulerReport(s, &r);
    return r;
}

/* A bind resets the observed peak and every bound wire raises it; nothing
 * lowers it before the next bind. So a scheduler that ran the call reports the
 * planned peak afterwards, and one the driver ignored keeps the 0 of a fresh
 * init. */
void testCalculateGradsSequentialRunsOnTheCallersScheduler(void) {
    zooFixture_t f;
    buildMlp(&f);
    captureReferenceValues(&f, &g_oracle);
    rematScheduler_t s;
    initFixtureHeap(&s, &f);
    size_t observedBefore = reportOf(&s).observedPeakLiveBytes;
    captureValues(&f, &(trainingCall_t){.remat = &s}, &g_driver);
    rematReport_t after = reportOf(&s);
    rematSchedulerDeinit(&s);
    freeZoo(&f);
    TEST_ASSERT_EQUAL_size_t(0, observedBefore);
    TEST_ASSERT_TRUE(after.peakLiveBytes > 0);
    TEST_ASSERT_EQUAL_size_t_MESSAGE(after.peakLiveBytes, after.observedPeakLiveBytes,
                                     "the call ran on the caller's scheduler");
    assertSameValues(NULL);
}

void testTracedGradsRunsOnTheCallersScheduler(void) {
    zooFixture_t f;
    buildMlp(&f);
    rematScheduler_t s;
    initFixtureHeap(&s, &f);
    g_driver.trace.used = 0;
    freeTrainingStats(tracedGrads(&MODEL_CHAIN(f.model, f.n), f.loss, REDUCTION_MEAN, f.x, f.y,
                                  recordingSink, &g_driver.trace, &(trainingCall_t){.remat = &s}));
    rematReport_t after = reportOf(&s);
    rematSchedulerDeinit(&s);
    freeZoo(&f);
    TEST_ASSERT_TRUE(g_driver.trace.used > 0);
    TEST_ASSERT_TRUE(after.peakLiveBytes > 0);
    TEST_ASSERT_EQUAL_size_t_MESSAGE(after.peakLiveBytes, after.observedPeakLiveBytes,
                                     "the traced call ran on the caller's scheduler");
}

static void twoCallsOnOneScheduler(zooFixture_t *f, rematScheduler_t *s) {
    const trainingCall_t call = {.remat = s};
    freeTrainingStats(calculateGradsSequential(&MODEL_CHAIN(f->model, f->n), f->loss,
                                               REDUCTION_MEAN, f->x, f->y, &call));
    freeTrainingStats(calculateGradsSequential(&MODEL_CHAIN(f->model, f->n), f->loss,
                                               REDUCTION_MEAN, f->x, f->y, &call));
}

/* The driver borrows a caller's scheduler and tears down only its own
 * ephemeral one, so a second call on the same instance runs. */
void testTheCallersSchedulerSurvivesTheCall(void) {
    zooFixture_t f;
    buildMlp(&f);
    rematScheduler_t s;
    initFixtureHeap(&s, &f);
    ASSERT_EXITS_WITH_OUTPUT(0, "", twoCallsOnOneScheduler(&f, &s));
    rematSchedulerDeinit(&s);
    freeZoo(&f);
}

/* A NULL call and a zero-initialised one mean the same: the ephemeral
 * scheduler. The death-test wrapper turns a NULL dereference into a readable
 * failure instead of a crashed binary. */
void testAZeroInitialisedCallIsTheNullScheduler(void) {
    zooFixture_t f;
    buildMlp(&f);
    ASSERT_EXITS_WITH_OUTPUT(
        0, "",
        freeTrainingStats(calculateGradsSequential(
            &MODEL_CHAIN(f.model, f.n), f.loss, REDUCTION_MEAN, f.x, f.y, &(trainingCall_t){0})));
    captureReferenceValues(&f, &g_oracle);
    captureValues(&f, &(trainingCall_t){0}, &g_driver);
    freeZoo(&f);
    assertSameValues(NULL);
}

/* ---- the default plan of a training call without a scheduler ---- */

/* What a NULL scheduler resolves to is the training call's rule, visible to
 * its callers: LIVENESS (remat D15). The scheduler library's own NULL spec
 * stays STORE_ALL. */
void testANullSchedulerResolvesToTheNamedDefaultPlan(void) {
    const rematPlanSpec_t *spec = calculateGradsDefaultPlanSpec();
    TEST_ASSERT_NOT_NULL(spec);
    TEST_ASSERT_EQUAL_INT(REMAT_PLAN_LIVENESS, spec->policy);
}

#ifdef ODT_MEM_PROFILE
/* HAR under CE: BACKWARD 10..0 (the Softmax at 11 has none). */
#define HAR_CNN_AGRADS 11u

/* Live bytes at every "agrad" event of one call, relative to a mark taken
 * right before the call. The sink asserts nothing: a Unity failure would
 * longjmp out of the driver mid-call. */
typedef struct liveSampler {
    size_t mark;
    size_t agrads;
    bool underflow;
    size_t at[ZOO_MAX_LAYERS];
} liveSampler_t;

static void liveBytesSink(void *ctx, size_t layerIdx, layerType_t layerType, const char *phase,
                          tensor_t *tensor) {
    (void)layerType;
    (void)tensor;
    liveSampler_t *s = ctx;
    if (strcmp(phase, "agrad") != 0 || layerIdx >= ZOO_MAX_LAYERS) {
        return;
    }
    size_t cur = memProfileCurrentBytes();
    if (cur < s->mark) {
        s->underflow = true;
        return;
    }
    s->at[layerIdx] = cur - s->mark;
    s->agrads++;
}

/* One traced HAR CNN call, on the NULL path or on an explicit HEAP scheduler
 * built from spec before the mark. The NULL path reserves its table, plan and
 * scratch block inside the call, after the mark, so the explicit scheduler's
 * metadata and scratch are added back: both then count the same blocks. */
static liveSampler_t sampleHarCnn(bool explicitScheduler, const rematPlanSpec_t *spec) {
    zooFixture_t f;
    buildHarCnn(&f);
    rematScheduler_t s = {0};
    size_t meta = 0;
    if (explicitScheduler) {
        rematHeapInit(&s, &MODEL_CHAIN(f.model, f.n), f.loss, f.x, spec);
        meta = reportOf(&s).metadataBytes + reportOf(&s).scratchBytes;
    }
    const trainingCall_t call = {.remat = explicitScheduler ? &s : NULL};
    liveSampler_t smp = {0};
    smp.mark = memProfileCurrentBytes();
    freeTrainingStats(tracedGrads(&MODEL_CHAIN(f.model, f.n), f.loss, REDUCTION_MEAN, f.x, f.y,
                                  liveBytesSink, &smp, &call));
    rematSchedulerDeinit(&s);
    freeZoo(&f);
    for (size_t l = 0; l < HAR_CNN_AGRADS; l++) {
        smp.at[l] += meta;
    }
    return smp;
}

/* The NULL path holds exactly what a scheduler built from the named default
 * holds, at every backward step: the default is the whole difference. */
void testANullSchedulerHoldsWhatTheDefaultPlansSchedulerHolds(void) {
    liveSampler_t nullPath = sampleHarCnn(false, NULL);
    liveSampler_t viaDefault = sampleHarCnn(true, calculateGradsDefaultPlanSpec());
    TEST_ASSERT_FALSE_MESSAGE(nullPath.underflow, "NULL path: live bytes below the mark");
    TEST_ASSERT_FALSE_MESSAGE(viaDefault.underflow, "default plan: live bytes below the mark");
    TEST_ASSERT_EQUAL_size_t_MESSAGE(HAR_CNN_AGRADS, nullPath.agrads, "NULL path: agrads");
    TEST_ASSERT_EQUAL_size_t_MESSAGE(HAR_CNN_AGRADS, viaDefault.agrads, "default plan: agrads");
    for (size_t l = 0; l < HAR_CNN_AGRADS; l++) {
        TEST_ASSERT_EQUAL_size_t_MESSAGE(viaDefault.at[l], nullPath.at[l],
                                         "live bytes at the agrad of this layer index");
    }
}

/* What the default buys: mid-backward the NULL path holds less than a
 * STORE_ALL scheduler at every backward step (remat D15). */
void testANullSchedulerHoldsLessThanStoreAllMidBackward(void) {
    liveSampler_t nullPath = sampleHarCnn(false, NULL);
    liveSampler_t storeAll = sampleHarCnn(true, &(rematPlanSpec_t){.policy = REMAT_PLAN_STORE_ALL});
    TEST_ASSERT_FALSE_MESSAGE(nullPath.underflow, "NULL path: live bytes below the mark");
    TEST_ASSERT_FALSE_MESSAGE(storeAll.underflow, "STORE_ALL: live bytes below the mark");
    TEST_ASSERT_EQUAL_size_t_MESSAGE(HAR_CNN_AGRADS, nullPath.agrads, "NULL path: agrads");
    TEST_ASSERT_EQUAL_size_t_MESSAGE(HAR_CNN_AGRADS, storeAll.agrads, "STORE_ALL: agrads");
    for (size_t l = 0; l < HAR_CNN_AGRADS; l++) {
        TEST_ASSERT_LESS_THAN_size_t_MESSAGE(storeAll.at[l], nullPath.at[l],
                                             "live bytes at the agrad of this layer index");
    }
}
#endif

/* ---- the conformance matrix: {ARENA, HEAP} x {STORE_ALL, LIVENESS} ---- */

typedef struct matrixCell {
    const char *name;
    rematSchedulerType_t row;
    const rematPlanSpec_t *spec;
} matrixCell_t;

#define MATRIX_CELLS 4
static const matrixCell_t g_cells[MATRIX_CELLS] = {
    {"arena/store-all", REMAT_ARENA, NULL},
    {"arena/liveness", REMAT_ARENA, &g_liveness},
    {"heap/store-all", REMAT_HEAP, NULL},
    {"heap/liveness", REMAT_HEAP, &g_liveness},
};

/* A persistent scheduler of the cell, built from the fixture's own model and
 * input. */
static void initCell(rematScheduler_t *s, const matrixCell_t *cell, zooFixture_t *f) {
    if (cell->row == REMAT_ARENA) {
        rematArenaInit(s, &MODEL_CHAIN(f->model, f->n), f->loss, f->x, cell->spec);
    } else {
        rematHeapInit(s, &MODEL_CHAIN(f->model, f->n), f->loss, f->x, cell->spec);
    }
}

/* One cell's own observations; the call's remat P1, P3-P5 and P9 land in g_driver. */
typedef struct cellRun {
    rematReport_t report;
    size_t memBeforeInit;
    size_t memAfterDeinit;
    uint32_t members;
} cellRun_t;

/* The wires the cell's plan marks as in-place members, one bit per wire id;
 * 0 for a plan without marks. */
static uint32_t inPlaceMembers(const rematScheduler_t *s) {
    const uint8_t *marks = s->plan->inPlace;
    if (marks == NULL) {
        return 0;
    }
    TEST_ASSERT_TRUE_MESSAGE(s->wires->numWires <= 32u, "a fixture of at most 32 wires");
    uint32_t bits = 0;
    for (size_t w = 0; w < s->wires->numWires; w++) {
        bits |= (marks[w] != 0u) ? (1u << w) : 0u;
    }
    return bits;
}

/* A fresh fixture per cell, so every cell starts from the state the oracle saw.
 * remat P5's call bracket starts after the init, whose blocks the caller owns, and
 * the deinit must return them. The reference and the cell run under *key. */
static cellRun_t captureCell(void (*build)(zooFixture_t *), const matrixCell_t *cell,
                             const rngKey_t *key) {
    zooFixture_t f;
    build(&f);
    captureReferenceRun(&f, key, &g_oracle);
    cellRun_t c;
    c.memBeforeInit = memProfileCurrentBytes();
    rematScheduler_t s;
    initCell(&s, cell, &f);
    captureRun(RUN_DRIVER, &f, &(trainingCall_t){.remat = &s, .key = key}, &g_driver);
    c.report = reportOf(&s);
    c.members = inPlaceMembers(&s);
    rematSchedulerDeinit(&s);
    c.memAfterDeinit = memProfileCurrentBytes();
    freeZoo(&f);
    return c;
}

/* One test per fixture and row, so a failing row cannot mask the other: the
 * poison mutation must turn both red. The row's heap/store-all cell is the
 * reference itself; the other cells of the two rows carry the proof. */
static void assertRowMatchesTheReference(void (*build)(zooFixture_t *), rematSchedulerType_t row) {
    const rngKey_t key = zooCallKey(0);
    for (size_t k = 0; k < MATRIX_CELLS; k++) {
        const matrixCell_t *cell = &g_cells[k];
        if (cell->row != row) {
            continue;
        }
        cellRun_t c = captureCell(build, cell, &key);
        TEST_ASSERT_EQUAL_INT_MESSAGE(cell->row, c.report.type, say(cell->name, "the cell's row"));
        TEST_ASSERT_EQUAL_INT_MESSAGE(cell->spec == NULL ? REMAT_PLAN_STORE_ALL
                                                         : cell->spec->policy,
                                      c.report.policy, say(cell->name, "the cell's plan"));
        assertConforms(cell->name);
        TEST_ASSERT_TRUE_MESSAGE(c.report.peakLiveBytes > 0,
                                 say(cell->name, "remat P8: a planned peak"));
        TEST_ASSERT_EQUAL_size_t_MESSAGE(
            c.report.peakLiveBytes, c.report.observedPeakLiveBytes,
            say(cell->name, "remat P8: the call ran on the cell's scheduler"));
        TEST_ASSERT_EQUAL_size_t_MESSAGE(
            c.memBeforeInit, c.memAfterDeinit,
            say(cell->name, "remat P5: the deinit returns what the init reserved"));
    }
}

void testMlpMatchesTheReferenceOnArena(void) {
    assertRowMatchesTheReference(buildMlp, REMAT_ARENA);
}

void testMlpMatchesTheReferenceOnHeap(void) {
    assertRowMatchesTheReference(buildMlp, REMAT_HEAP);
}

void testHarCnnMatchesTheReferenceOnArena(void) {
    assertRowMatchesTheReference(buildHarCnn, REMAT_ARENA);
}

void testHarCnnMatchesTheReferenceOnHeap(void) {
    assertRowMatchesTheReference(buildHarCnn, REMAT_HEAP);
}

void testTruncatedHarMatchesTheReferenceOnArena(void) {
    assertRowMatchesTheReference(buildTruncatedHar, REMAT_ARENA);
}

void testTruncatedHarMatchesTheReferenceOnHeap(void) {
    assertRowMatchesTheReference(buildTruncatedHar, REMAT_HEAP);
}

void testSoftmaxMseMatchesTheReferenceOnArena(void) {
    assertRowMatchesTheReference(buildSoftmaxMse, REMAT_ARENA);
}

void testSoftmaxMseMatchesTheReferenceOnHeap(void) {
    assertRowMatchesTheReference(buildSoftmaxMse, REMAT_HEAP);
}

void testFrozenLayerNormMatchesTheReferenceOnArena(void) {
    assertRowMatchesTheReference(buildFrozenLayerNorm, REMAT_ARENA);
}

void testFrozenLayerNormMatchesTheReferenceOnHeap(void) {
    assertRowMatchesTheReference(buildFrozenLayerNorm, REMAT_HEAP);
}

void testFrozenGroupNormMatchesTheReferenceOnArena(void) {
    assertRowMatchesTheReference(buildFrozenGroupNorm, REMAT_ARENA);
}

void testFrozenGroupNormMatchesTheReferenceOnHeap(void) {
    assertRowMatchesTheReference(buildFrozenGroupNorm, REMAT_HEAP);
}

void testAllFrozenMatchesTheReferenceOnArena(void) {
    assertRowMatchesTheReference(buildAllFrozen, REMAT_ARENA);
}

void testAllFrozenMatchesTheReferenceOnHeap(void) {
    assertRowMatchesTheReference(buildAllFrozen, REMAT_HEAP);
}

void testDropoutMatchesTheReferenceOnArena(void) {
    assertRowMatchesTheReference(buildDropout, REMAT_ARENA);
}

void testDropoutMatchesTheReferenceOnHeap(void) {
    assertRowMatchesTheReference(buildDropout, REMAT_HEAP);
}

void testSrForwardMatchesTheReferenceOnArena(void) {
    assertRowMatchesTheReference(buildSrForward, REMAT_ARENA);
}

void testSrForwardMatchesTheReferenceOnHeap(void) {
    assertRowMatchesTheReference(buildSrForward, REMAT_HEAP);
}

void testQuantSymMatchesTheReferenceOnArena(void) {
    assertRowMatchesTheReference(buildQuantSym, REMAT_ARENA);
}

void testQuantSymMatchesTheReferenceOnHeap(void) {
    assertRowMatchesTheReference(buildQuantSym, REMAT_HEAP);
}

void testFlattenAt0MatchesTheReferenceOnArena(void) {
    assertRowMatchesTheReference(buildFlattenAt0, REMAT_ARENA);
}

void testFlattenAt0MatchesTheReferenceOnHeap(void) {
    assertRowMatchesTheReference(buildFlattenAt0, REMAT_HEAP);
}

void testF1ZooMatchesTheReferenceOnArena(void) {
    assertRowMatchesTheReference(buildF1Zoo, REMAT_ARENA);
}

void testF1ZooMatchesTheReferenceOnHeap(void) {
    assertRowMatchesTheReference(buildF1Zoo, REMAT_HEAP);
}

void testGroupedBfpMatchesTheReferenceOnArena(void) {
    assertRowMatchesTheReference(buildGroupedBfp, REMAT_ARENA);
}

void testGroupedBfpMatchesTheReferenceOnHeap(void) {
    assertRowMatchesTheReference(buildGroupedBfp, REMAT_HEAP);
}

void testSingleLayerCeMatchesTheReferenceOnArena(void) {
    assertRowMatchesTheReference(buildSingleLayerCe, REMAT_ARENA);
}

void testSingleLayerCeMatchesTheReferenceOnHeap(void) {
    assertRowMatchesTheReference(buildSingleLayerCe, REMAT_HEAP);
}

void testCeLastLinearOnlyMatchesTheReferenceOnArena(void) {
    assertRowMatchesTheReference(buildCeLastLinearOnly, REMAT_ARENA);
}

void testCeLastLinearOnlyMatchesTheReferenceOnHeap(void) {
    assertRowMatchesTheReference(buildCeLastLinearOnly, REMAT_HEAP);
}

void testBatchNormMatchesTheReferenceOnArena(void) {
    assertRowMatchesTheReference(buildBatchNorm, REMAT_ARENA);
}

void testBatchNormMatchesTheReferenceOnHeap(void) {
    assertRowMatchesTheReference(buildBatchNorm, REMAT_HEAP);
}

void testConvTransposedMatchesTheReferenceOnArena(void) {
    assertRowMatchesTheReference(buildConvTransposedTrainable, REMAT_ARENA);
}

void testConvTransposedMatchesTheReferenceOnHeap(void) {
    assertRowMatchesTheReference(buildConvTransposedTrainable, REMAT_HEAP);
}

void testFrozenConvTransposedMatchesTheReferenceOnArena(void) {
    assertRowMatchesTheReference(buildFrozenConvTransposed, REMAT_ARENA);
}

void testFrozenConvTransposedMatchesTheReferenceOnHeap(void) {
    assertRowMatchesTheReference(buildFrozenConvTransposed, REMAT_HEAP);
}

void testAdaptiveAvgPoolMatchesTheReferenceOnArena(void) {
    assertRowMatchesTheReference(buildAdaptiveAvgPool, REMAT_ARENA);
}

void testAdaptiveAvgPoolMatchesTheReferenceOnHeap(void) {
    assertRowMatchesTheReference(buildAdaptiveAvgPool, REMAT_HEAP);
}

void testSrQuantConforms(void) {
    assertNullPathMatchesTheReference(buildSrQuant);
}

void testSrQuantMatchesTheReferenceOnArena(void) {
    assertRowMatchesTheReference(buildSrQuant, REMAT_ARENA);
}

void testSrQuantMatchesTheReferenceOnHeap(void) {
    assertRowMatchesTheReference(buildSrQuant, REMAT_HEAP);
}

void testSymSrBiasConforms(void) {
    assertNullPathMatchesTheReference(buildSymSrBias);
}

void testSymSrBiasMatchesTheReferenceOnArena(void) {
    assertRowMatchesTheReference(buildSymSrBias, REMAT_ARENA);
}

void testSymSrBiasMatchesTheReferenceOnHeap(void) {
    assertRowMatchesTheReference(buildSymSrBias, REMAT_HEAP);
}

void testBfpSrSoftmaxMseConforms(void) {
    assertNullPathMatchesTheReference(buildBfpSrSoftmaxMse);
}

void testBfpSrSoftmaxMseMatchesTheReferenceOnArena(void) {
    assertRowMatchesTheReference(buildBfpSrSoftmaxMse, REMAT_ARENA);
}

void testBfpSrSoftmaxMseMatchesTheReferenceOnHeap(void) {
    assertRowMatchesTheReference(buildBfpSrSoftmaxMse, REMAT_HEAP);
}

void testBfpSrDropoutBridgeConforms(void) {
    assertNullPathMatchesTheReference(buildBfpSrDropoutBridge);
}

void testBfpSrDropoutBridgeMatchesTheReferenceOnArena(void) {
    assertRowMatchesTheReference(buildBfpSrDropoutBridge, REMAT_ARENA);
}

void testBfpSrDropoutBridgeMatchesTheReferenceOnHeap(void) {
    assertRowMatchesTheReference(buildBfpSrDropoutBridge, REMAT_HEAP);
}

/* ---- one persistent instance across calls (remat P6, P9) ---- */

typedef void (*fixtureEdit_t)(zooFixture_t *f);

/* One call on s; with s == NULL, on a reference built on the fixture as it
 * is at this call, so the oracle reads every config live. */
static trainingStats_t *runEditedCall(zooFixture_t *f, rematScheduler_t *s, const rngKey_t *key) {
    if (s != NULL) {
        return runOnce(f, &(trainingCall_t){.remat = s, .key = key});
    }
    rematScheduler_t ref;
    initReference(&ref, f);
    trainingStats_t *stats = runOnce(f, &(trainingCall_t){.remat = &ref, .key = key});
    rematSchedulerDeinit(&ref);
    return stats;
}

/* Two calls from zeroed grads, without zeroing between them, and `edit`
 * applied to the live fixture between them; call i runs under keys[i]. */
static void captureEditedTwoCalls(zooFixture_t *f, rematScheduler_t *s, const rngKey_t *keys,
                                  fixtureEdit_t edit, runCapture_t *cap) {
    forEachGrad(f->model, f->n, NULL);
    cap->values.used = 0;
    freeTrainingStats(runEditedCall(f, s, &keys[0]));
    edit(f);
    trainingStats_t *stats = runEditedCall(f, s, &keys[1]);
    cap->loss = stats->loss;
    captureTensor(&cap->values, stats->output);
    freeTrainingStats(stats);
    forEachGrad(f->model, f->n, &cap->values);
}

/* The reference is built anew for each call; each cell's scheduler is built
 * on the unedited fixture before the first call, so its second bind must
 * re-derive the edited wire (a key-preserving edit, remat P6). Call i of both
 * sides runs under the call key zooCallKey(i). */
static void assertEditedTwoCallsMatchTheReference(void (*build)(zooFixture_t *),
                                                  fixtureEdit_t edit) {
    const rngKey_t keys[2] = {zooCallKey(0), zooCallKey(1)};
    for (size_t k = 0; k < MATRIX_CELLS; k++) {
        const matrixCell_t *cell = &g_cells[k];
        zooFixture_t f;
        build(&f);
        captureEditedTwoCalls(&f, NULL, keys, edit, &g_oracle);
        freeZoo(&f);
        build(&f);
        rematScheduler_t s;
        initCell(&s, cell, &f);
        captureEditedTwoCalls(&f, &s, keys, edit, &g_driver);
        rematSchedulerDeinit(&s);
        freeZoo(&f);
        assertSameValues(cell->name);
    }
}

/* buildQuantSym's ACT template is its first kept template. */
static symInt32QConfig_t *quantSymActConfig(zooFixture_t *f) {
    return f->templates[0]->qConfig;
}

static void raiseTheActWidthTo16(zooFixture_t *f) {
    quantSymActConfig(f)->qMaxBits = 16;
}

static void roundTheActStochastically(zooFixture_t *f) {
    quantSymActConfig(f)->roundingMode = SR_HALF_AWAY;
}

/* remat P6: qMaxBits 8 -> 16 between two calls on one instance. */
void testTwoCallsAcrossAWidthEditMatchTheReference(void) {
    assertEditedTwoCallsMatchTheReference(buildQuantSym, raiseTheActWidthTo16);
}

/* The draw-count half of testBindRederivesRoundingModeAndDrawCount: after the
 * switch to stochastic rounding the second call draws, and each cell must draw
 * exactly what the reference's second call draws under the same call key. */
void testTwoCallsAcrossARoundingEditMatchTheReference(void) {
    assertEditedTwoCallsMatchTheReference(buildQuantSym, roundTheActStochastically);
}

/* A [1, 4, 4] input quantized to BFP in numGroups groups of groupSize. */
static tensor_t *makeBfpInput(size_t numGroups, size_t groupSize) {
    tensor_t *x = makeFloatTensor((size_t[]){1, 4, 4}, 3, 1.0f);
    quantization_t *q = quantizationInitBfpGrouped(8, 8, HALF_AWAY, numGroups, groupSize);
    requantizeTensorInPlace(x, q);
    freeQuantization(q);
    return x;
}

/* Flatten at 0 inherits the input's config: ACT 1 is BFP in the input's
 * grouping, then back to FLOAT32 for the trained Linear. */
static void buildBfpFlattenAt0(zooFixture_t *f) {
    beginZoo(f);
    f->model[0] = flattenLayerInit();
    f->model[1] = makeQuant(&g_floatQ, &g_floatQ);
    f->model[2] = makeLinear(16, 2, false, 2);
    f->n = 3;
    f->x = makeBfpInput(4, 4);
    mseLabel(f, 2);
}

/* The caller re-quantizes its input between calls: {4 x 4} -> {2 x 8} shrinks
 * within the built exponent capacity (testBindRederivesFlattenBfpGroupingFromTheLiveInput). */
static void regroupTheInput(zooFixture_t *f) {
    freeTensor(f->x);
    f->x = makeBfpInput(2, 8);
}

void testTwoCallsAcrossAnInputRegroupMatchTheReference(void) {
    assertEditedTwoCallsMatchTheReference(buildBfpFlattenAt0, regroupTheInput);
}

/* remat P9, second half: a scheduler built on sample A runs sample B (same shape,
 * other bytes) exactly as the reference runs B, and leaves B untouched. */
void testASchedulerBuiltOnSampleARunsSampleB(void) {
    for (size_t k = 0; k < MATRIX_CELLS; k++) {
        const matrixCell_t *cell = &g_cells[k];
        zooFixture_t f;
        buildMlp(&f);
        tensor_t *sampleA = f.x;
        tensor_t *sampleB = makeFloatTensor((size_t[]){1, 4}, 2, -0.75f);
        f.x = sampleB;
        captureReferenceRun(&f, NULL, &g_oracle);
        f.x = sampleA;
        rematScheduler_t s;
        initCell(&s, cell, &f);
        f.x = sampleB;
        captureRun(RUN_DRIVER, &f, &(trainingCall_t){.remat = &s}, &g_driver);
        rematSchedulerDeinit(&s);
        f.x = sampleA;
        freeTensor(sampleB);
        freeZoo(&f);
        assertConforms(cell->name);
    }
}

/* ---- evaluation on the matrix (remat D19) ---- */

typedef struct zooEntry {
    const char *name;
    void (*build)(zooFixture_t *f);
} zooEntry_t;

/* The returned output is SYM_INT32: its scale is compared. */
static void buildSymOutput(zooFixture_t *f) {
    beginZoo(f);
    quantization_t *act = keepTemplate(f, quantizationInitSymInt32WithBits(HALF_AWAY, 8));
    f->model[0] = makeLinear(4, 2, false, 0);
    f->model[1] = makeQuant(act, &g_floatQ);
    f->n = 2;
    f->x = makeFloatTensor((size_t[]){1, 4}, 2, 1.0f);
    mseLabel(f, 2);
}

/* The returned output is grouped BFP: its exponents are compared. */
static void buildBfpOutput(zooFixture_t *f) {
    beginZoo(f);
    quantization_t *bfp = keepTemplate(f, quantizationInitBfpGrouped(8, 8, HALF_AWAY, 2, 4));
    f->model[0] = makeLinear(8, 8, false, 0);
    f->model[1] = makeQuant(bfp, &g_floatQ);
    f->n = 2;
    f->x = makeFloatTensor((size_t[]){1, 8}, 2, 1.0f);
    mseLabel(f, 8);
}

#define ZOO_FIXTURES 20
static const zooEntry_t g_zoo[ZOO_FIXTURES] = {
    {"mlp", buildMlp},
    {"har-cnn", buildHarCnn},
    {"softmax-mse", buildSoftmaxMse},
    {"frozen-layernorm", buildFrozenLayerNorm},
    {"frozen-groupnorm", buildFrozenGroupNorm},
    {"truncated-har", buildTruncatedHar},
    {"all-frozen", buildAllFrozen},
    {"dropout", buildDropout},
    {"quant-sym", buildQuantSym},
    {"flatten-at-0", buildFlattenAt0},
    {"f1-bfp", buildF1Zoo},
    {"grouped-bfp", buildGroupedBfp},
    {"single-layer-ce", buildSingleLayerCe},
    {"ce-last-linear-only", buildCeLastLinearOnly},
    {"batchnorm", buildBatchNorm},
    {"sym-output", buildSymOutput},
    {"bfp-output", buildBfpOutput},
    {"conv-transposed", buildConvTransposedTrainable},
    {"frozen-conv-transposed", buildFrozenConvTransposed},
    {"adaptive-avgpool", buildAdaptiveAvgPool},
};

/* One inferenceWithLoss call: the loss, the returned output with its shape
 * and dynamic state (SYM scale, BFP exponents), and the memory bracket. */
typedef struct evalCapture {
    float loss;
    size_t memBefore;
    size_t memAfter;
    blob_t output;
    blob_t state;
} evalCapture_t;
static evalCapture_t g_evalNull;
static evalCapture_t g_evalCell;

static void captureEval(zooFixture_t *f, const trainingCall_t *call, evalCapture_t *cap) {
    snapshotInput(&g_input, f->x);
    cap->output.used = 0;
    cap->memBefore = memProfileCurrentBytes();
    inferenceStats_t *stats = inferenceWithLoss(&MODEL_CHAIN(f->model, f->n), f->x, f->y,
                                                f->loss.funcType, REDUCTION_MEAN, call);
    cap->loss = stats->loss;
    captureTensor(&cap->output, stats->output);
    freeInferenceStats(stats);
    cap->memAfter = memProfileCurrentBytes();
    cap->state.used = 0;
    forEachGrad(f->model, f->n, &cap->state);
    bnStateIo(f, false, &cap->state);
    assertInputUnchanged(&g_input, f->x);
}

static char g_evalMessage[160];
static const char *sayEval(const char *fixture, const char *cell, const char *what) {
    (void)snprintf(g_evalMessage, sizeof g_evalMessage, "%s on %s: %s", fixture, cell, what);
    return g_evalMessage;
}

static void assertEvalCaptureMatches(const char *fixture, const char *cell, const char *what) {
    TEST_ASSERT_EQUAL_MEMORY_MESSAGE(&g_evalNull.loss, &g_evalCell.loss, sizeof(float),
                                     sayEval(fixture, cell, what));
    TEST_ASSERT_EQUAL_size_t_MESSAGE(g_evalNull.output.used, g_evalCell.output.used,
                                     sayEval(fixture, cell, what));
    TEST_ASSERT_EQUAL_MEMORY_MESSAGE(g_evalNull.output.bytes, g_evalCell.output.bytes,
                                     g_evalNull.output.used, sayEval(fixture, cell, what));
    TEST_ASSERT_EQUAL_size_t_MESSAGE(g_evalNull.state.used, g_evalCell.state.used,
                                     sayEval(fixture, cell, "model state after eval"));
    /* all-frozen without BatchNorm has no state; Unity rejects a 0-byte compare */
    if (g_evalNull.state.used > 0) {
        TEST_ASSERT_EQUAL_MEMORY_MESSAGE(g_evalNull.state.bytes, g_evalCell.state.bytes,
                                         g_evalNull.state.used,
                                         sayEval(fixture, cell, "model state after eval"));
    }
}

/* Every zoo fixture on every cell of one row: output, loss and the model state
 * after the call memcmp-equal to the NULL path (remat D9), the input untouched
 * (remat P9, in captureEval), the observed peak the EVAL program's (remat P8),
 * and every byte the call reserved returned with the stats (remat P5). */
static void assertEvalMatchesTheNullPath(rematSchedulerType_t row) {
    for (size_t z = 0; z < ZOO_FIXTURES; z++) {
        for (size_t k = 0; k < MATRIX_CELLS; k++) {
            const matrixCell_t *cell = &g_cells[k];
            if (cell->row != row) {
                continue;
            }
            zooFixture_t f;
            g_zoo[z].build(&f);
            captureEval(&f, NULL, &g_evalNull);
            rematScheduler_t s;
            initCell(&s, cell, &f);
            captureEval(&f, &(trainingCall_t){.remat = &s}, &g_evalCell);
            rematReport_t report = reportOf(&s);
            size_t evalPeak = rematPlanProgram(s.plan, REMAT_MODE_EVAL)->peakLiveBytes;
            rematSchedulerDeinit(&s);
            freeZoo(&f);
            const char *name = g_zoo[z].name;
            assertEvalCaptureMatches(name, cell->name, "the output");
            TEST_ASSERT_EQUAL_size_t_MESSAGE(evalPeak, report.observedPeakLiveBytes,
                                             sayEval(name, cell->name, "remat P8 in eval"));
            TEST_ASSERT_EQUAL_size_t_MESSAGE(g_evalCell.memBefore, g_evalCell.memAfter,
                                             sayEval(name, cell->name, "remat P5 in eval"));
        }
    }
}

/* Evaluation on a scheduler drops an input's sparsity marker, as training
 * does: the wire headers carry none, so the output is unmarked and nothing is
 * reserved for a marker, the values equal the unmarked NULL path's, and the
 * marked input stays unchanged (remat P9). The NULL path runs unmarked here:
 * it would hand the output a fresh marker, and freeSparsity is a no-op. */
void testAMarkedInputEvaluatesToAnUnmarkedOutputOnEitherRow(void) {
    for (size_t k = 0; k < MATRIX_CELLS; k++) {
        const matrixCell_t *cell = &g_cells[k];
        zooFixture_t f;
        buildMlp(&f);
        captureEval(&f, NULL, &g_evalNull);
        rematScheduler_t s;
        initCell(&s, cell, &f);
        sparsity_t marker = {0};
        f.x->sparsity = &marker;
        snapshotInput(&g_input, f.x);
        size_t before = memProfileCurrentBytes();
        inferenceStats_t *stats =
            inferenceWithLoss(&MODEL_CHAIN(f.model, f.n), f.x, f.y, f.loss.funcType, REDUCTION_MEAN,
                              &(trainingCall_t){.remat = &s});
        assertInputUnchanged(&g_input, f.x);
        bool outputMarked = stats->output->sparsity != NULL;
        g_evalCell.loss = stats->loss;
        g_evalCell.output.used = 0;
        captureTensor(&g_evalCell.output, stats->output);
        freeInferenceStats(stats);
        size_t after = memProfileCurrentBytes();
        f.x->sparsity = NULL;
        rematSchedulerDeinit(&s);
        freeZoo(&f);
        TEST_ASSERT_FALSE_MESSAGE(outputMarked,
                                  sayEval("mlp", cell->name, "the output carries no marker"));
        TEST_ASSERT_EQUAL_size_t_MESSAGE(before, after,
                                         sayEval("mlp", cell->name, "no marker is reserved"));
        TEST_ASSERT_EQUAL_MEMORY_MESSAGE(&g_evalNull.loss, &g_evalCell.loss, sizeof(float),
                                         sayEval("mlp", cell->name, "the loss"));
        TEST_ASSERT_EQUAL_size_t_MESSAGE(g_evalNull.output.used, g_evalCell.output.used,
                                         sayEval("mlp", cell->name, "the output's size"));
        TEST_ASSERT_EQUAL_MEMORY_MESSAGE(g_evalNull.output.bytes, g_evalCell.output.bytes,
                                         g_evalNull.output.used,
                                         sayEval("mlp", cell->name, "the output"));
    }
}

void testEvalOverTheZooMatchesTheNullPathOnArena(void) {
    assertEvalMatchesTheNullPath(REMAT_ARENA);
}

void testEvalOverTheZooMatchesTheNullPathOnHeap(void) {
    assertEvalMatchesTheNullPath(REMAT_HEAP);
}

/* The fixture's input and label restacked to rows rows: trailing dims kept, fresh values, a
 * one-hot per row under CrossEntropy. */
static void restackRows(zooFixture_t *f, size_t rows) {
    size_t xDims[TEST_MAX_RANK];
    size_t yDims[TEST_MAX_RANK];
    const shape_t *xs = f->x->shape;
    const shape_t *ys = f->y->shape;
    memcpy(xDims, xs->dimensions, xs->numberOfDimensions * sizeof(size_t));
    memcpy(yDims, ys->dimensions, ys->numberOfDimensions * sizeof(size_t));
    xDims[0] = rows;
    yDims[0] = rows;
    tensor_t *x = makeFloatTensor(xDims, xs->numberOfDimensions, 1.0f);
    bool oneHot = f->loss.funcType == CROSS_ENTROPY;
    tensor_t *y = makeFloatTensor(yDims, ys->numberOfDimensions, oneHot ? 0.0f : 0.5f);
    if (oneHot) {
        size_t classes = yDims[1];
        for (size_t r = 0; r < rows; r++) {
            ((float *)y->data)[r * classes + r % classes] = 1.0f;
        }
    }
    freeTensor(f->x);
    freeTensor(f->y);
    f->x = x;
    f->y = y;
}

#define TAIL_KEY_ROWS 4

/* An evaluation tail: every zoo fixture on every cell of one row, keyed to TAIL_KEY_ROWS rows and
 * evaluated on 1 and on 3 rows, matches the NULL path on those rows as the full-batch call does
 * (output, loss, state, P5); the observed peak stays the EVAL program's (P8), since a tail binds
 * the keyed slots. */
static void assertTailEvalMatchesTheNullPath(rematSchedulerType_t row) {
    static const size_t tailRows[] = {1, 3};
    for (size_t z = 0; z < ZOO_FIXTURES; z++) {
        for (size_t k = 0; k < MATRIX_CELLS; k++) {
            const matrixCell_t *cell = &g_cells[k];
            if (cell->row != row) {
                continue;
            }
            for (size_t r = 0; r < sizeof tailRows / sizeof tailRows[0]; r++) {
                zooFixture_t f;
                g_zoo[z].build(&f);
                restackRows(&f, TAIL_KEY_ROWS);
                rematScheduler_t s;
                initCell(&s, cell, &f);
                restackRows(&f, tailRows[r]);
                captureEval(&f, NULL, &g_evalNull);
                captureEval(&f, &(trainingCall_t){.remat = &s}, &g_evalCell);
                rematReport_t report = reportOf(&s);
                size_t evalPeak = rematPlanProgram(s.plan, REMAT_MODE_EVAL)->peakLiveBytes;
                rematSchedulerDeinit(&s);
                freeZoo(&f);
                const char *name = g_zoo[z].name;
                assertEvalCaptureMatches(name, cell->name, "the tail output");
                TEST_ASSERT_EQUAL_size_t_MESSAGE(evalPeak, report.observedPeakLiveBytes,
                                                 sayEval(name, cell->name, "remat P8 on a tail"));
                TEST_ASSERT_EQUAL_size_t_MESSAGE(g_evalCell.memBefore, g_evalCell.memAfter,
                                                 sayEval(name, cell->name, "remat P5 on a tail"));
            }
        }
    }
}

void testTailEvalOverTheZooMatchesTheNullPathOnArena(void) {
    assertTailEvalMatchesTheNullPath(REMAT_ARENA);
}

void testTailEvalOverTheZooMatchesTheNullPathOnHeap(void) {
    assertTailEvalMatchesTheNullPath(REMAT_HEAP);
}

#ifdef ODT_MEM_PROFILE
/* Every successful init reserves exactly what its report accounts for
 * (arenaBytes + metadataBytes + scratchBytes), on every zoo fixture and cell. Measured here
 * with the memory counter, so the rule stays tested apart from the check
 * inside each init. In a child, so an exit reads as this test's verdict: 1 =
 * the check inside an init stopped it, 3 = this measurement disagrees with
 * the report. */
static void initEveryZooCell(void) {
    for (size_t z = 0; z < ZOO_FIXTURES; z++) {
        for (size_t k = 0; k < MATRIX_CELLS; k++) {
            const matrixCell_t *cell = &g_cells[k];
            zooFixture_t f;
            g_zoo[z].build(&f);
            rematScheduler_t s;
            size_t mark = memProfileCurrentBytes();
            initCell(&s, cell, &f);
            size_t reserved = memProfileCurrentBytes() - mark;
            rematReport_t r;
            rematSchedulerReport(&s, &r);
            size_t accounted = r.arenaBytes + r.metadataBytes + r.scratchBytes;
            if (reserved != accounted) {
                printf("zoo %s on %s: init reserved %zu B, the report accounts for %zu B "
                       "(arenaBytes %zu + metadataBytes %zu + scratchBytes %zu)\n",
                       g_zoo[z].name, cell->name, reserved, accounted, r.arenaBytes,
                       r.metadataBytes, r.scratchBytes);
                exit(3);
            }
            rematSchedulerDeinit(&s);
            freeZoo(&f);
        }
    }
}

void testEveryZooInitReservesWhatItsReportAccountsFor(void) {
    ASSERT_EXITS_WITH_OUTPUT(0, "", initEveryZooCell());
}
#endif

/* One persistent scheduler across modes: train, evaluate, train again equals
 * the reference's train, the NULL path's eval, the reference's train (remat P1
 * on both training calls; the eval call leaves nothing the next training call
 * sees), and an eval call on sample B of a scheduler built on sample A equals
 * the NULL path on B (remat P9). BatchNorm carries running stats from training
 * into eval.
 * Each eval call leaves the parameter grads and BatchNorm running stats as the
 * NULL path's eval does; it is compared right there, because the training
 * captures reset both. */
static void assertTrainEvalTrainMatches(const matrixCell_t *cells, size_t numCells,
                                        rematSchedulerType_t row) {
    const zooEntry_t fixtures[2] = {{"har-cnn", buildHarCnn}, {"batchnorm", buildBatchNorm}};
    for (size_t z = 0; z < 2u; z++) {
        for (size_t k = 0; k < numCells; k++) {
            const matrixCell_t *cell = &cells[k];
            if (cell->row != row) {
                continue;
            }
            zooFixture_t f;
            fixtures[z].build(&f);
            captureReferenceRun(&f, NULL, &g_oracle);
            captureEval(&f, NULL, &g_evalNull);
            rematScheduler_t s;
            initCell(&s, cell, &f);
            const trainingCall_t call = {.remat = &s};
            captureRun(RUN_DRIVER, &f, &call, &g_driver);
            assertSameValues(cell->name);
            captureEval(&f, &call, &g_evalCell);
            assertEvalCaptureMatches(fixtures[z].name, cell->name, "eval between trainings");
            captureRun(RUN_DRIVER, &f, &call, &g_driver);
            assertSameValues(cell->name);
            tensor_t *sampleA = f.x;
            f.x = makeFloatTensor(sampleA->shape->dimensions, sampleA->shape->numberOfDimensions,
                                  2.5f);
            captureEval(&f, NULL, &g_evalNull);
            captureEval(&f, &call, &g_evalCell);
            assertEvalCaptureMatches(fixtures[z].name, cell->name, "remat P9: eval on sample B");
            freeTensor(f.x);
            f.x = sampleA;
            rematSchedulerDeinit(&s);
            freeZoo(&f);
        }
    }
}

void testTrainEvalTrainOnOneArenaMatchesTheReference(void) {
    assertTrainEvalTrainMatches(g_cells, MATRIX_CELLS, REMAT_ARENA);
}

void testTrainEvalTrainOnOneHeapMatchesTheReference(void) {
    assertTrainEvalTrainMatches(g_cells, MATRIX_CELLS, REMAT_HEAP);
}

/* ---- recompute: a REFORWARD runs FORWARD's arm under FORWARD's key ---- */

/* buildMlp's model with a BatchNorm1d(3) in ReLU's place, on 4 rows so the
 * batch variance is not 0. Untracked, it keeps no running statistics; frozen,
 * it normalizes with them and never moves them. Both forwards are pure, so a
 * plan may recompute them. */
static void buildMlpWithBatchNorm(zooFixture_t *f, bool tracked, bool frozen) {
    beginZoo(f);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, &g_floatQ);
    f->model[0] = makeLinear(4, 3, false, 0);
    f->model[1] = batchNorm1dLayerInit(
        &(batchNorm1dInit_t){.numChannels = 3,
                             .noRunningStats = !tracked,
                             .trainable = frozen ? TRAINABLE_FALSE : TRAINABLE_DEFAULT},
        &lq);
    f->model[2] = makeLinear(3, 2, false, 2);
    f->n = 3;
    f->loss = defaultLossConfig(MSE);
    f->x = makeFloatTensor((size_t[]){4, 4}, 2, 1.0f);
    f->y = makeFloatTensor((size_t[]){4, 2}, 2, 0.5f);
}

static void buildMlpWithAnUntrackedBatchNorm(zooFixture_t *f) {
    buildMlpWithBatchNorm(f, false, false);
}

static void buildMlpWithAFrozenBatchNorm(zooFixture_t *f) {
    buildMlpWithBatchNorm(f, true, true);
}

/* The row's cell on the MLP3 recompute plan (REFORWARD(0) and REFORWARD(1)
 * regenerate ACT 1 and ACT 2 after LOSS_BACKWARD) against the reference:
 * values (BN running statistics included), four hook events, the trace
 * without its "refwd" records, and every byte returned. */
static void assertRecomputeMatchesTheReference(void (*build)(zooFixture_t *),
                                               rematSchedulerType_t row) {
    const rngKey_t key = zooCallKey(0);
    const matrixCell_t cell = {row == REMAT_ARENA ? "arena/recompute" : "heap/recompute", row,
                               &g_mlp3Recompute};
    cellRun_t c = captureCell(build, &cell, &key);
    TEST_ASSERT_EQUAL_INT_MESSAGE(REMAT_PLAN_SEQUENCE, c.report.policy,
                                  say(cell.name, "the cell's plan"));
    assertConforms(cell.name);
    TEST_ASSERT_EQUAL_size_t_MESSAGE(
        c.report.peakLiveBytes, c.report.observedPeakLiveBytes,
        say(cell.name, "remat P8: the call ran on the cell's scheduler"));
    TEST_ASSERT_EQUAL_size_t_MESSAGE(
        c.memBeforeInit, c.memAfterDeinit,
        say(cell.name, "remat P5: the deinit returns what the init reserved"));
}

void testMlpRecomputePlanMatchesTheReferenceOnArena(void) {
    assertRecomputeMatchesTheReference(buildMlp, REMAT_ARENA);
}

void testMlpRecomputePlanMatchesTheReferenceOnHeap(void) {
    assertRecomputeMatchesTheReference(buildMlp, REMAT_HEAP);
}

void testRecomputingAnUntrackedBatchNormMatchesTheReferenceOnArena(void) {
    assertRecomputeMatchesTheReference(buildMlpWithAnUntrackedBatchNorm, REMAT_ARENA);
}

void testRecomputingAnUntrackedBatchNormMatchesTheReferenceOnHeap(void) {
    assertRecomputeMatchesTheReference(buildMlpWithAnUntrackedBatchNorm, REMAT_HEAP);
}

void testRecomputingAFrozenBatchNormMatchesTheReferenceOnArena(void) {
    assertRecomputeMatchesTheReference(buildMlpWithAFrozenBatchNorm, REMAT_ARENA);
}

void testRecomputingAFrozenBatchNormMatchesTheReferenceOnHeap(void) {
    assertRecomputeMatchesTheReference(buildMlpWithAFrozenBatchNorm, REMAT_HEAP);
}

typedef struct traceOrder {
    char text[160];
    size_t used;
} traceOrder_t;

static void traceOrderSink(void *ctx, size_t layerIdx, layerType_t layerType, const char *phase,
                           tensor_t *tensor) {
    (void)layerType;
    (void)tensor;
    traceOrder_t *o = ctx;
    size_t room = sizeof o->text - o->used;
    int wrote =
        snprintf(o->text + o->used, room, "%s%s%zu", (o->used > 0) ? " " : "", phase, layerIdx);
    TEST_ASSERT_TRUE_MESSAGE(wrote > 0 && (size_t)wrote < room, "raise traceOrder_t.text");
    o->used += (size_t)wrote;
}

/* MLP3's recompute order: the run 0..1 sits between the loss gradient
 * ("lossgrad", layerIdx == n) and BACKWARD(2)'s "agrad". */
void testRecomputePlanTraceOrderOnTheMlp(void) {
    const rngKey_t key = zooCallKey(0);
    zooFixture_t f;
    buildMlp(&f);
    rematScheduler_t s;
    rematHeapInit(&s, &MODEL_CHAIN(f.model, f.n), f.loss, f.x, &g_mlp3Recompute);
    traceOrder_t o = {.used = 0};
    freeTrainingStats(tracedGrads(&MODEL_CHAIN(f.model, f.n), f.loss, REDUCTION_MEAN, f.x, f.y,
                                  traceOrderSink, &o, &(trainingCall_t){.remat = &s, .key = &key}));
    rematSchedulerDeinit(&s);
    freeZoo(&f);
    TEST_ASSERT_EQUAL_STRING("fwd0 fwd1 fwd2 lossgrad3 refwd0 refwd1 agrad2 agrad1 agrad0", o.text);
}

/* trackRunningStats is not in the table's key: a caller that switches it on
 * after the build reaches the call, and rematBegin stops it before any
 * forward moves the running statistics. Kept with ODT_REMAT_CHECK=OFF. */
static const batchNorm1dConfig_t *g_bnAtExit;

static void printBatchesTrackedAtExit(void) {
    printf("numBatchesTracked=%llu\n", (unsigned long long)g_bnAtExit->numBatchesTracked);
}

static void runWithTrackingSwitchedOnAfterTheBuild(zooFixture_t *f) {
    batchNorm1dConfig_t *bn = f->model[1]->config->batchNorm1d;
    bn->trackRunningStats = false;
    rematScheduler_t s;
    rematHeapInit(&s, &MODEL_CHAIN(f->model, f->n), f->loss, f->x, &g_mlp3Recompute);
    bn->trackRunningStats = true;
    g_bnAtExit = bn;
    (void)atexit(printBatchesTrackedAtExit);
    const rngKey_t key = zooCallKey(0);
    (void)runOnce(f, &(trainingCall_t){.remat = &s, .key = &key});
}

void testATrackedBatchNormSwitchedOnAfterTheBuildExitsBeforeItsFirstForward(void) {
    zooFixture_t f;
    buildMlpWithBatchNorm(&f, true, false);
    ASSERT_EXITS_WITH_OUTPUT(1,
                             "rematBegin: remat[heap] plan step #6 REFORWARD(layer 1) is a "
                             "'reforward of a state-updating layer' (layer 1 updates its state in "
                             "every training forward: a tracked, unfrozen BatchNorm1d; keep ACT 2)",
                             runWithTrackingSwitchedOnAfterTheBuild(&f));
    ASSERT_EXITS_WITH_OUTPUT(1, "numBatchesTracked=0\n",
                             runWithTrackingSwitchedOnAfterTheBuild(&f));
    freeZoo(&f);
}

/* ---- the equivalence suite: recompute plans against the reference ---- */

/* One fixture of the suite: its RETAIN_LIST mask (retain[j] for ACT j,
 * written out per fixture), the layer whose forward draws (-1: none), whether
 * the mask recomputes anything, and whether MLP3's recompute-twice step list
 * fits its shape (3 layers under MSE, layer 0 trains, layers 1 and 2 read
 * their input in backward). */
typedef struct recomputeEntry {
    const char *name;
    void (*build)(zooFixture_t *f);
    bool retain[ZOO_MAX_LAYERS + 1];
    int drawing;
    bool recomputes;
    bool twice;
} recomputeEntry_t;

static void buildMlpWithATrackedBatchNorm(zooFixture_t *f) {
    buildMlpWithBatchNorm(f, true, false);
}

/* Every mask keeps ACT n; HAR keeps ACT 3, ACT 7 and ACT 12; the BFP Softmax
 * keeps its input, so its output is rebuilt for LOSS_BACKWARD. The tracked
 * BatchNorm1d keeps its own output: the run then recomputes only the Linear
 * below it. Left out: the zoo's BatchNorm1d at layer 0 (any run would
 * recompute it: the death tests). A cross-entropy model without a last
 * Softmax, or a single-layer one, no longer trains (the remat table init
 * rejects it), so it has no entry. */
#define RECOMPUTE_ENTRIES 24
static const recomputeEntry_t g_recompute[RECOMPUTE_ENTRIES] = {
    {"mlp", buildMlp, {[3] = true}, -1, true, true},
    {"har-cnn", buildHarCnn, {[3] = true, [7] = true, [12] = true}, -1, true, false},
    {"softmax-mse", buildSoftmaxMse, {[2] = true}, -1, true, false},
    {"frozen-layernorm", buildFrozenLayerNorm, {[4] = true}, -1, true, false},
    {"frozen-groupnorm", buildFrozenGroupNorm, {[4] = true}, -1, true, false},
    {"truncated-har", buildTruncatedHar, {[12] = true}, -1, true, false},
    {"all-frozen", buildAllFrozen, {[2] = true}, -1, false, false},
    {"dropout", buildDropout, {[3] = true}, 1, true, false},
    {"sr-forward", buildSrForward, {[3] = true}, 0, true, false},
    {"quant-sym", buildQuantSym, {[4] = true}, -1, true, false},
    {"flatten-at-0", buildFlattenAt0, {[2] = true}, -1, true, false},
    {"f1-bfp", buildF1Zoo, {[2] = true}, -1, true, false},
    {"grouped-bfp", buildGroupedBfp, {[2] = true}, -1, true, false},
    {"ce-last-linear-only", buildCeLastLinearOnly, {[4] = true}, -1, true, false},
    {"conv-transposed", buildConvTransposedTrainable, {[4] = true}, -1, true, false},
    {"frozen-conv-transposed", buildFrozenConvTransposed, {[4] = true}, -1, true, false},
    {"adaptive-avgpool", buildAdaptiveAvgPool, {[4] = true}, -1, true, false},
    {"sr-quant", buildSrQuant, {[4] = true}, 1, true, false},
    {"sym-sr-bias", buildSymSrBias, {[3] = true}, 0, true, false},
    {"bfp-sr-softmax-mse", buildBfpSrSoftmaxMse, {[2] = true}, 2, true, false},
    {"bfp-sr-dropout-bridge", buildBfpSrDropoutBridge, {[4] = true}, 1, true, false},
    {"untracked-bn-mlp", buildMlpWithAnUntrackedBatchNorm, {[3] = true}, -1, true, true},
    {"frozen-bn-mlp", buildMlpWithAFrozenBatchNorm, {[3] = true}, -1, true, true},
    {"tracked-bn-mlp", buildMlpWithATrackedBatchNorm, {[2] = true, [3] = true}, -1, true, false},
};

static const rematStep_t g_mlp3RecomputeTwiceSteps[] = MLP3_RECOMPUTE_TWICE_STEPS;

/* One recompute cell against the reference under one call key: values (BN
 * running statistics included), four hook events, the trace without its
 * "refwd" records, every byte returned, the planned peak observed; and the
 * plan really recomputed: at least one REFORWARD, and one of the drawing
 * layer, whose output the grammar guarantees is read. */
static void assertRecomputeCell(const recomputeEntry_t *e, rematSchedulerType_t row,
                                const rematPlanSpec_t *spec, const char *what) {
    char name[96];
    (void)snprintf(name, sizeof name, "%s/%s/%s", e->name, row == REMAT_ARENA ? "arena" : "heap",
                   what);
    const rngKey_t key = zooCallKey(0);
    const matrixCell_t cell = {name, row, spec};
    memset(g_refwds, 0, sizeof g_refwds);
    cellRun_t c = captureCell(e->build, &cell, &key);
    TEST_ASSERT_EQUAL_INT_MESSAGE(spec->policy, c.report.policy, say(name, "the cell's plan"));
    assertConforms(name);
    TEST_ASSERT_EQUAL_size_t_MESSAGE(c.report.peakLiveBytes, c.report.observedPeakLiveBytes,
                                     say(name, "remat P8: the call ran on the cell's scheduler"));
    TEST_ASSERT_EQUAL_size_t_MESSAGE(
        c.memBeforeInit, c.memAfterDeinit,
        say(name, "remat P5: the deinit returns what the init reserved"));
    size_t refwds = 0;
    for (size_t l = 0; l < ZOO_MAX_LAYERS; l++) {
        refwds += g_refwds[l];
    }
    TEST_ASSERT_EQUAL_INT_MESSAGE(e->recomputes, refwds > 0, say(name, "the plan recomputes"));
    TEST_ASSERT_EQUAL_size_t_MESSAGE(c.report.refwdSteps, refwds,
                                     say(name, "the report counts every REFORWARD the driver ran"));
    if (e->drawing >= 0) {
        TEST_ASSERT_TRUE_MESSAGE(g_refwds[e->drawing] >= 1,
                                 say(name, "the drawing layer is recomputed"));
    }
}

static void assertEntryMatchesTheReference(const recomputeEntry_t *e, rematSchedulerType_t row) {
    const rematPlanSpec_t retain = {.policy = REMAT_PLAN_RETAIN_LIST, .retain = e->retain};
    assertRecomputeCell(e, row, &retain, "retain");
    if (e->twice) {
        const rematPlanSpec_t twice = {.policy = REMAT_PLAN_SEQUENCE,
                                       .sequence = g_mlp3RecomputeTwiceSteps,
                                       .sequenceLen = COUNT_OF(g_mlp3RecomputeTwiceSteps)};
        assertRecomputeCell(e, row, &twice, "twice");
    }
}

static void assertTheSuiteMatchesTheReference(rematSchedulerType_t row) {
    for (size_t k = 0; k < RECOMPUTE_ENTRIES; k++) {
        assertEntryMatchesTheReference(&g_recompute[k], row);
    }
}

void testRematGradsBitIdenticalToStoreAllOnArena(void) {
    assertTheSuiteMatchesTheReference(REMAT_ARENA);
}

void testRematGradsBitIdenticalToStoreAllOnHeap(void) {
    assertTheSuiteMatchesTheReference(REMAT_HEAP);
}

/* Each stochastic-rounding fixture on its own, so a key change in the
 * recompute turns every one of them red, not only the first in the table. */
static void assertDrawingEntryMatchesTheReference(const char *name, rematSchedulerType_t row) {
    for (size_t k = 0; k < RECOMPUTE_ENTRIES; k++) {
        if (strcmp(g_recompute[k].name, name) == 0) {
            TEST_ASSERT_TRUE(g_recompute[k].drawing >= 0);
            assertEntryMatchesTheReference(&g_recompute[k], row);
            return;
        }
    }
    TEST_FAIL_MESSAGE("no such fixture in g_recompute");
}

void testRecomputingTheDropoutMatchesTheReferenceOnArena(void) {
    assertDrawingEntryMatchesTheReference("dropout", REMAT_ARENA);
}

void testRecomputingTheDropoutMatchesTheReferenceOnHeap(void) {
    assertDrawingEntryMatchesTheReference("dropout", REMAT_HEAP);
}

void testRecomputingTheSrForwardMatchesTheReferenceOnArena(void) {
    assertDrawingEntryMatchesTheReference("sr-forward", REMAT_ARENA);
}

void testRecomputingTheSrForwardMatchesTheReferenceOnHeap(void) {
    assertDrawingEntryMatchesTheReference("sr-forward", REMAT_HEAP);
}

void testRecomputingTheSrQuantMatchesTheReferenceOnArena(void) {
    assertDrawingEntryMatchesTheReference("sr-quant", REMAT_ARENA);
}

void testRecomputingTheSrQuantMatchesTheReferenceOnHeap(void) {
    assertDrawingEntryMatchesTheReference("sr-quant", REMAT_HEAP);
}

void testRecomputingTheSymSrBiasMatchesTheReferenceOnArena(void) {
    assertDrawingEntryMatchesTheReference("sym-sr-bias", REMAT_ARENA);
}

void testRecomputingTheSymSrBiasMatchesTheReferenceOnHeap(void) {
    assertDrawingEntryMatchesTheReference("sym-sr-bias", REMAT_HEAP);
}

void testRecomputingTheBfpSrSoftmaxMatchesTheReferenceOnArena(void) {
    assertDrawingEntryMatchesTheReference("bfp-sr-softmax-mse", REMAT_ARENA);
}

void testRecomputingTheBfpSrSoftmaxMatchesTheReferenceOnHeap(void) {
    assertDrawingEntryMatchesTheReference("bfp-sr-softmax-mse", REMAT_HEAP);
}

void testRecomputingTheBfpSrDropoutBridgeMatchesTheReferenceOnArena(void) {
    assertDrawingEntryMatchesTheReference("bfp-sr-dropout-bridge", REMAT_ARENA);
}

void testRecomputingTheBfpSrDropoutBridgeMatchesTheReferenceOnHeap(void) {
    assertDrawingEntryMatchesTheReference("bfp-sr-dropout-bridge", REMAT_HEAP);
}

/* ---- a recomputed output is the first forward's bytes ---- */

/* Per layer, what its first forward left: the output with its shape and
 * dynamic state (SYM scale, BFP exponents), and the layer state no wire
 * holds: Dropout's mask and MaxPool's argmax. */
#define FORWARD_SNAPSHOT_MAX_BYTES 20480u
typedef struct forwardSnapshot {
    size_t used;
    uint8_t bytes[FORWARD_SNAPSHOT_MAX_BYTES];
} forwardSnapshot_t;
static forwardSnapshot_t g_firstForward[ZOO_MAX_LAYERS];
static blob_t g_forwardScratch;

typedef struct refwdCheck {
    zooFixture_t *f;
    size_t compared;
    size_t dropoutMasks;
    size_t maxPoolArgmaxes;
} refwdCheck_t;

static void captureForward(refwdCheck_t *chk, size_t l, tensor_t *out) {
    g_forwardScratch.used = 0;
    captureTensor(&g_forwardScratch, out);
    layer_t *layer = chk->f->model[l];
    if (layer->type == DROPOUT) {
        captureTensor(&g_forwardScratch, layer->config->dropout->mask);
    } else if (layer->type == MAXPOOL1D) {
        captureTensor(&g_forwardScratch, layer->config->maxPool1d->argmaxIndices);
    }
}

static void refwdCheckSink(void *ctx, size_t layerIdx, layerType_t layerType, const char *phase,
                           tensor_t *tensor) {
    refwdCheck_t *chk = ctx;
    bool first = strcmp(phase, "fwd") == 0;
    if (!first && strcmp(phase, "refwd") != 0) {
        return;
    }
    TEST_ASSERT_TRUE(layerIdx < ZOO_MAX_LAYERS);
    captureForward(chk, layerIdx, tensor);
    forwardSnapshot_t *snap = &g_firstForward[layerIdx];
    if (first) {
        TEST_ASSERT_TRUE_MESSAGE(g_forwardScratch.used <= FORWARD_SNAPSHOT_MAX_BYTES,
                                 "raise FORWARD_SNAPSHOT_MAX_BYTES");
        snap->used = g_forwardScratch.used;
        memcpy(snap->bytes, g_forwardScratch.bytes, snap->used);
        return;
    }
    TEST_ASSERT_EQUAL_size_t_MESSAGE(snap->used, g_forwardScratch.used,
                                     "refwd: captured byte count");
    TEST_ASSERT_EQUAL_MEMORY_MESSAGE(snap->bytes, g_forwardScratch.bytes, snap->used,
                                     "refwd: output, its SYM scale or BFP exponents, or the "
                                     "Dropout mask or MaxPool argmax differ from the forward's");
    chk->compared++;
    chk->dropoutMasks += (layerType == DROPOUT) ? 1u : 0u;
    chk->maxPoolArgmaxes += (layerType == MAXPOOL1D) ? 1u : 0u;
}

/* Every recompute of the suite, on both rows: each "refwd" record and the
 * layer state after it equal what the same layer's "fwd" left. */
void testRefwdWireBitIdenticalToFwd(void) {
    const rngKey_t key = zooCallKey(0);
    refwdCheck_t chk = {.f = NULL, .compared = 0, .dropoutMasks = 0, .maxPoolArgmaxes = 0};
    for (size_t k = 0; k < RECOMPUTE_ENTRIES; k++) {
        const recomputeEntry_t *e = &g_recompute[k];
        const rematPlanSpec_t spec = {.policy = REMAT_PLAN_RETAIN_LIST, .retain = e->retain};
        for (int r = 0; r < 2; r++) {
            zooFixture_t f;
            e->build(&f);
            chk.f = &f;
            size_t before = chk.compared;
            rematScheduler_t s;
            const matrixCell_t cell = {e->name, r == 0 ? REMAT_ARENA : REMAT_HEAP, &spec};
            initCell(&s, &cell, &f);
            freeTrainingStats(tracedGrads(&MODEL_CHAIN(f.model, f.n), f.loss, REDUCTION_MEAN, f.x,
                                          f.y, refwdCheckSink, &chk,
                                          &(trainingCall_t){.remat = &s, .key = &key}));
            rematSchedulerDeinit(&s);
            freeZoo(&f);
            TEST_ASSERT_EQUAL_INT_MESSAGE(e->recomputes, chk.compared > before, e->name);
        }
    }
    TEST_ASSERT_TRUE_MESSAGE(chk.dropoutMasks > 0, "no Dropout mask was compared");
    TEST_ASSERT_TRUE_MESSAGE(chk.maxPoolArgmaxes > 0, "no MaxPool argmax was compared");
}

/* ---- in-place dx ---- */

/* buildMlp's ReLU is an in-place pair under inPlaceDx: its BACKWARD (step #6)
 * writes GRAD 1 into GRAD 2's bytes, 12 B each. */
static const matrixCell_t g_inPlaceCells[2] = {
    {"arena/liveness+inplace", REMAT_ARENA, &g_livenessInPlace},
    {"heap/liveness+inplace", REMAT_HEAP, &g_livenessInPlace},
};

/* The first in-place call end to end: on both rows the MLP under LIVENESS +
 * inPlaceDx gives the reference's loss, output, grads, hook events and trace
 * (remat P1, P3-P5) and observes its planned peak (P8). The trace's agrad of
 * the ReLU's gradIn is taken before the ReLU writes over it: a sink borrows
 * the tensor only for the duration of the call. */
void testAnInPlaceMlpMatchesTheReferenceOnBothRows(void) {
    const rngKey_t key = zooCallKey(0);
    for (size_t k = 0; k < 2u; k++) {
        const matrixCell_t *cell = &g_inPlaceCells[k];
        cellRun_t c = captureCell(buildMlp, cell, &key);
        assertConforms(cell->name);
        TEST_ASSERT_TRUE_MESSAGE(c.report.peakLiveBytes > 0,
                                 say(cell->name, "remat P8: a planned peak"));
        TEST_ASSERT_EQUAL_size_t_MESSAGE(c.report.peakLiveBytes, c.report.observedPeakLiveBytes,
                                         say(cell->name, "remat P8: the planned peak"));
        TEST_ASSERT_EQUAL_size_t_MESSAGE(
            c.memBeforeInit, c.memAfterDeinit,
            say(cell->name, "remat P5: the deinit returns what the init reserved"));
    }
}

/* Linear(4->4) -> ReLU -> Dropout -> Linear(4->2) under MSE: a chain of two
 * members. Wires ACT 0..4 = 0..4, the seed GRAD 4 = 5, the root GRAD 3 = 6,
 * Dropout's dx GRAD 2 = 7 and the ReLU's GRAD 1 = 8, 16 B each. */
static void buildReluDropoutChain(zooFixture_t *f) {
    beginZoo(f);
    f->mask = makeBoolMask(4);
    f->model[0] = makeLinear(4, 4, false, 0);
    f->model[1] = makeRelu(&g_floatQ);
    f->model[2] = dropoutLayerInit(0.5f, f->mask, &g_floatQ, &g_floatQ);
    f->model[3] = makeLinear(4, 2, false, 3);
    f->n = 4;
    f->x = makeFloatTensor((size_t[]){1, 4}, 2, 1.0f);
    mseLabel(f, 2);
}

/* Linear(4->4) -> ReLU -> Softmax under CE: the ReLU at n - 2 runs the top
 * BACKWARD, so its dx GRAD 1 (wire 5) writes into the loss seed GRAD 3 (wire
 * 4), a root whose header the table derives from ACT 3. */
static void buildCeReluSoftmax(zooFixture_t *f) {
    beginZoo(f);
    f->model[0] = makeLinear(4, 4, false, 0);
    f->model[1] = makeRelu(&g_floatQ);
    f->model[2] = makeSoftmax();
    f->n = 3;
    f->loss = defaultLossConfig(CROSS_ENTROPY);
    f->x = makeFloatTensor((size_t[]){1, 4}, 2, 1.0f);
    f->y = makeOneHot(4, 1);
}

/* Linear(4->4, the deepest, SYM weight grad over a 12-bit ACT 1) -> ReLU
 * (14-bit wires) -> Linear(4->2) whose dx is stored at 12 bits, under MSE,
 * B = 1. In place, the ReLU's 14-bit GRAD 1 (wire 6) writes into the bytes of
 * the 12-bit GRAD 2 (wire 5): equal bytes make the pair, the widths do not,
 * and each wire keeps its own config. The ReLU copies codes verbatim, so its
 * wires are at least as wide as the wires it copies from (table init rejects
 * the narrower way round). */
static void buildSymReluOverA12BitDx(zooFixture_t *f) {
    beginZoo(f);
    quantization_t *sym12 = keepTemplate(f, quantizationInitSymInt32WithBits(HALF_AWAY, 12));
    quantization_t *sym14 = keepTemplate(f, quantizationInitSymInt32WithBits(HALF_AWAY, 14));
    f->model[0] = makeLinear(4, 4, false, 0);
    f->model[0]->config->linear->outputQ = sym12;
    f->model[0]->config->linear->weightGradMath =
        (arithmetic_t){.type = ARITH_SYM_INT32, .roundingMode = HALF_AWAY};
    layerQuant_t lq;
    layerQuantInitUniform(&lq, sym14);
    f->model[1] = reluLayerInit(&lq);
    f->model[2] = makeLinear(4, 2, false, 2);
    f->model[2]->config->linear->propLossQ = sym12;
    f->n = 3;
    f->x = makeFloatTensor((size_t[]){1, 4}, 2, 1.0f);
    mseLabel(f, 2);
}

/* One in-place fixture: the ACTs its RETAIN_LIST plan keeps, whether MLP3's
 * recompute step list fits it, and the wires its plan marks as members, one
 * bit per wire id. */
typedef struct inPlaceEntry {
    const char *name;
    void (*build)(zooFixture_t *f);
    bool retain[ZOO_MAX_LAYERS + 1];
    bool sequence;
    uint32_t members;
} inPlaceEntry_t;

#define WIRE_BIT(w) (1u << (w))
/* HAR's members are Flatten's dx and the three ReLUs' (wires 15, 17, 20,
 * 23); its RETAIN_LIST plan recomputes inside the chains' root ranges. */
#define IN_PLACE_FLOAT_ENTRIES 4
static const inPlaceEntry_t g_inPlaceFloat[IN_PLACE_FLOAT_ENTRIES] = {
    {"mlp", buildMlp, {[3] = true}, true, WIRE_BIT(6)},
    {"relu-dropout", buildReluDropoutChain, {[4] = true}, false, WIRE_BIT(7) | WIRE_BIT(8)},
    {"har-cnn",
     buildHarCnn,
     {[3] = true, [7] = true, [12] = true},
     false,
     WIRE_BIT(15) | WIRE_BIT(17) | WIRE_BIT(20) | WIRE_BIT(23)},
    {"ce-relu-softmax", buildCeReluSoftmax, {[3] = true}, false, WIRE_BIT(5)},
};
static const inPlaceEntry_t g_inPlaceSym = {
    "sym-14-over-12", buildSymReluOverA12BitDx, {[3] = true}, true, WIRE_BIT(6)};

/* Every plan kind with inPlaceDx on one fixture and row: STORE_ALL,
 * LIVENESS, RETAIN_LIST and, where it fits, MLP3's SEQUENCE. Each call
 * equals the HEAP + STORE_ALL reference under the same key (remat P1,
 * P3-P5) and observes its planned peak (P8), and its plan marks exactly the
 * fixture's members, so no cell passes without sharing bytes. */
static void assertInPlaceEntryMatchesTheReference(const inPlaceEntry_t *e,
                                                  rematSchedulerType_t row) {
    const rematPlanSpec_t specs[4] = {
        {.policy = REMAT_PLAN_STORE_ALL, .inPlaceDx = true},
        {.policy = REMAT_PLAN_LIVENESS, .inPlaceDx = true},
        {.policy = REMAT_PLAN_RETAIN_LIST, .retain = e->retain, .inPlaceDx = true},
        {.policy = REMAT_PLAN_SEQUENCE,
         .sequence = g_mlp3RecomputeSteps,
         .sequenceLen = COUNT_OF(g_mlp3RecomputeSteps),
         .inPlaceDx = true},
    };
    static const char *const kinds[4] = {"store-all+inplace", "liveness+inplace", "retain+inplace",
                                         "sequence+inplace"};
    const rngKey_t key = zooCallKey(0);
    for (size_t p = 0; p < (e->sequence ? 4u : 3u); p++) {
        char name[96];
        (void)snprintf(name, sizeof name, "%s/%s/%s", e->name,
                       row == REMAT_ARENA ? "arena" : "heap", kinds[p]);
        const matrixCell_t cell = {name, row, &specs[p]};
        cellRun_t c = captureCell(e->build, &cell, &key);
        TEST_ASSERT_EQUAL_INT_MESSAGE(specs[p].policy, c.report.policy,
                                      say(name, "the cell's plan"));
        TEST_ASSERT_EQUAL_HEX32_MESSAGE(e->members, c.members,
                                        say(name, "the plan's in-place members"));
        assertConforms(name);
        TEST_ASSERT_TRUE_MESSAGE(c.report.peakLiveBytes > 0, say(name, "remat P8: a planned peak"));
        TEST_ASSERT_EQUAL_size_t_MESSAGE(c.report.peakLiveBytes, c.report.observedPeakLiveBytes,
                                         say(name, "remat P8: the planned peak"));
        TEST_ASSERT_EQUAL_size_t_MESSAGE(
            c.memBeforeInit, c.memAfterDeinit,
            say(name, "remat P5: the deinit returns what the init reserved"));
    }
}

static void assertTheFloatEntriesMatchTheReference(rematSchedulerType_t row) {
    for (size_t k = 0; k < IN_PLACE_FLOAT_ENTRIES; k++) {
        assertInPlaceEntryMatchesTheReference(&g_inPlaceFloat[k], row);
    }
}

void testInPlaceDxGradsBitIdenticalFloat32OnArena(void) {
    assertTheFloatEntriesMatchTheReference(REMAT_ARENA);
}

void testInPlaceDxGradsBitIdenticalFloat32OnHeap(void) {
    assertTheFloatEntriesMatchTheReference(REMAT_HEAP);
}

/* An evaluation call between two training calls on one in-place scheduler:
 * it binds no member, and the next training call shares again. */
void testTrainEvalTrainInPlaceOnOneArenaMatchesTheReference(void) {
    assertTrainEvalTrainMatches(g_inPlaceCells, COUNT_OF(g_inPlaceCells), REMAT_ARENA);
}

void testTrainEvalTrainInPlaceOnOneHeapMatchesTheReference(void) {
    assertTrainEvalTrainMatches(g_inPlaceCells, COUNT_OF(g_inPlaceCells), REMAT_HEAP);
}

void testInPlaceDxGradsBitIdenticalSymInt32OnArena(void) {
    assertInPlaceEntryMatchesTheReference(&g_inPlaceSym, REMAT_ARENA);
}

void testInPlaceDxGradsBitIdenticalSymInt32OnHeap(void) {
    assertInPlaceEntryMatchesTheReference(&g_inPlaceSym, REMAT_HEAP);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(testNullPathMatchesTheReferenceOnTheMlp);
    RUN_TEST(testTracedMlpConforms);
    RUN_TEST(testHarCnnUnderCeConforms);
    RUN_TEST(testSoftmaxUnderMseConforms);
    RUN_TEST(testFrozenLayerNormAboveDeepestConforms);
    RUN_TEST(testFrozenLayerNormSameShapeLinearsStartFromDifferentWeights);
    RUN_TEST(testFrozenGroupNormAboveDeepestConforms);
    RUN_TEST(testTruncatedHarConforms);
    RUN_TEST(testAllFrozenModelConforms);
    RUN_TEST(testDropoutConforms);
    RUN_TEST(testSrForwardConforms);
    RUN_TEST(testCalculateGradsWithoutAKeyExitsOnAnSrFixture);
    RUN_TEST(testQuantizationToSymInt32WiresConforms);
    RUN_TEST(testFlattenAt0Conforms);
    RUN_TEST(testPerTensorBfpF1ModelConforms);
    RUN_TEST(testGroupedBfpWireConforms);
    RUN_TEST(testSingleLayerUnderCeConforms);
    RUN_TEST(testCeWithOnlyTheLastLinearTrainableConforms);
    RUN_TEST(testBatchNormConforms);
    RUN_TEST(testCeWithoutATrailingSoftmaxDies);
    RUN_TEST(testConvTransposedConforms);
    RUN_TEST(testFrozenConvTransposedAboveDeepestConforms);
    RUN_TEST(testAdaptiveAvgPoolConforms);
    RUN_TEST(testTwoCallsInARowMatchTheReferenceOnBatchNorm);
    RUN_TEST(testTwoCallsInARowMatchTheReferenceOnDropout);
    RUN_TEST(testAgradFiresBeforeTheLayersBackward);
#ifdef ODT_REMAT_CHECK
    RUN_TEST(testAnInputWithoutBytesExitsBeforeLayer0Runs);
#endif
    RUN_TEST(testAnEmptyModelExitsNamingIt);
    RUN_TEST(testAMarkedInputYieldsAnUnmarkedOutputAndLeaksNothing);
    RUN_TEST(testCalculateGradsSequentialRunsOnTheCallersScheduler);
    RUN_TEST(testTracedGradsRunsOnTheCallersScheduler);
    RUN_TEST(testTheCallersSchedulerSurvivesTheCall);
    RUN_TEST(testAZeroInitialisedCallIsTheNullScheduler);
    RUN_TEST(testANullSchedulerResolvesToTheNamedDefaultPlan);
#ifdef ODT_MEM_PROFILE
    RUN_TEST(testANullSchedulerHoldsWhatTheDefaultPlansSchedulerHolds);
    RUN_TEST(testANullSchedulerHoldsLessThanStoreAllMidBackward);
    RUN_TEST(testEveryZooInitReservesWhatItsReportAccountsFor);
#endif
    RUN_TEST(testMlpMatchesTheReferenceOnArena);
    RUN_TEST(testMlpMatchesTheReferenceOnHeap);
    RUN_TEST(testHarCnnMatchesTheReferenceOnArena);
    RUN_TEST(testHarCnnMatchesTheReferenceOnHeap);
    RUN_TEST(testTruncatedHarMatchesTheReferenceOnArena);
    RUN_TEST(testTruncatedHarMatchesTheReferenceOnHeap);
    RUN_TEST(testSoftmaxMseMatchesTheReferenceOnArena);
    RUN_TEST(testSoftmaxMseMatchesTheReferenceOnHeap);
    RUN_TEST(testFrozenLayerNormMatchesTheReferenceOnArena);
    RUN_TEST(testFrozenLayerNormMatchesTheReferenceOnHeap);
    RUN_TEST(testFrozenGroupNormMatchesTheReferenceOnArena);
    RUN_TEST(testFrozenGroupNormMatchesTheReferenceOnHeap);
    RUN_TEST(testAllFrozenMatchesTheReferenceOnArena);
    RUN_TEST(testAllFrozenMatchesTheReferenceOnHeap);
    RUN_TEST(testDropoutMatchesTheReferenceOnArena);
    RUN_TEST(testDropoutMatchesTheReferenceOnHeap);
    RUN_TEST(testSrForwardMatchesTheReferenceOnArena);
    RUN_TEST(testSrForwardMatchesTheReferenceOnHeap);
    RUN_TEST(testQuantSymMatchesTheReferenceOnArena);
    RUN_TEST(testQuantSymMatchesTheReferenceOnHeap);
    RUN_TEST(testFlattenAt0MatchesTheReferenceOnArena);
    RUN_TEST(testFlattenAt0MatchesTheReferenceOnHeap);
    RUN_TEST(testF1ZooMatchesTheReferenceOnArena);
    RUN_TEST(testF1ZooMatchesTheReferenceOnHeap);
    RUN_TEST(testGroupedBfpMatchesTheReferenceOnArena);
    RUN_TEST(testGroupedBfpMatchesTheReferenceOnHeap);
    RUN_TEST(testSingleLayerCeMatchesTheReferenceOnArena);
    RUN_TEST(testSingleLayerCeMatchesTheReferenceOnHeap);
    RUN_TEST(testCeLastLinearOnlyMatchesTheReferenceOnArena);
    RUN_TEST(testCeLastLinearOnlyMatchesTheReferenceOnHeap);
    RUN_TEST(testBatchNormMatchesTheReferenceOnArena);
    RUN_TEST(testBatchNormMatchesTheReferenceOnHeap);
    RUN_TEST(testConvTransposedMatchesTheReferenceOnArena);
    RUN_TEST(testConvTransposedMatchesTheReferenceOnHeap);
    RUN_TEST(testFrozenConvTransposedMatchesTheReferenceOnArena);
    RUN_TEST(testFrozenConvTransposedMatchesTheReferenceOnHeap);
    RUN_TEST(testAdaptiveAvgPoolMatchesTheReferenceOnArena);
    RUN_TEST(testAdaptiveAvgPoolMatchesTheReferenceOnHeap);
    RUN_TEST(testSrQuantConforms);
    RUN_TEST(testSrQuantMatchesTheReferenceOnArena);
    RUN_TEST(testSrQuantMatchesTheReferenceOnHeap);
    RUN_TEST(testSymSrBiasConforms);
    RUN_TEST(testSymSrBiasMatchesTheReferenceOnArena);
    RUN_TEST(testSymSrBiasMatchesTheReferenceOnHeap);
    RUN_TEST(testBfpSrSoftmaxMseConforms);
    RUN_TEST(testBfpSrSoftmaxMseMatchesTheReferenceOnArena);
    RUN_TEST(testBfpSrSoftmaxMseMatchesTheReferenceOnHeap);
    RUN_TEST(testBfpSrDropoutBridgeConforms);
    RUN_TEST(testBfpSrDropoutBridgeMatchesTheReferenceOnArena);
    RUN_TEST(testBfpSrDropoutBridgeMatchesTheReferenceOnHeap);
    RUN_TEST(testTwoCallsAcrossAWidthEditMatchTheReference);
    RUN_TEST(testTwoCallsAcrossARoundingEditMatchTheReference);
    RUN_TEST(testTwoCallsAcrossAnInputRegroupMatchTheReference);
    RUN_TEST(testASchedulerBuiltOnSampleARunsSampleB);
    RUN_TEST(testAMarkedInputEvaluatesToAnUnmarkedOutputOnEitherRow);
    RUN_TEST(testEvalOverTheZooMatchesTheNullPathOnArena);
    RUN_TEST(testEvalOverTheZooMatchesTheNullPathOnHeap);
    RUN_TEST(testTailEvalOverTheZooMatchesTheNullPathOnArena);
    RUN_TEST(testTailEvalOverTheZooMatchesTheNullPathOnHeap);
    RUN_TEST(testTrainEvalTrainOnOneArenaMatchesTheReference);
    RUN_TEST(testTrainEvalTrainOnOneHeapMatchesTheReference);
    RUN_TEST(testMlpRecomputePlanMatchesTheReferenceOnArena);
    RUN_TEST(testMlpRecomputePlanMatchesTheReferenceOnHeap);
    RUN_TEST(testRecomputingAnUntrackedBatchNormMatchesTheReferenceOnArena);
    RUN_TEST(testRecomputingAnUntrackedBatchNormMatchesTheReferenceOnHeap);
    RUN_TEST(testRecomputingAFrozenBatchNormMatchesTheReferenceOnArena);
    RUN_TEST(testRecomputingAFrozenBatchNormMatchesTheReferenceOnHeap);
    RUN_TEST(testRecomputePlanTraceOrderOnTheMlp);
    RUN_TEST(testATrackedBatchNormSwitchedOnAfterTheBuildExitsBeforeItsFirstForward);
    RUN_TEST(testRematGradsBitIdenticalToStoreAllOnArena);
    RUN_TEST(testRematGradsBitIdenticalToStoreAllOnHeap);
    RUN_TEST(testRecomputingTheDropoutMatchesTheReferenceOnArena);
    RUN_TEST(testRecomputingTheDropoutMatchesTheReferenceOnHeap);
    RUN_TEST(testRecomputingTheSrForwardMatchesTheReferenceOnArena);
    RUN_TEST(testRecomputingTheSrForwardMatchesTheReferenceOnHeap);
    RUN_TEST(testRecomputingTheSrQuantMatchesTheReferenceOnArena);
    RUN_TEST(testRecomputingTheSrQuantMatchesTheReferenceOnHeap);
    RUN_TEST(testRecomputingTheSymSrBiasMatchesTheReferenceOnArena);
    RUN_TEST(testRecomputingTheSymSrBiasMatchesTheReferenceOnHeap);
    RUN_TEST(testRecomputingTheBfpSrSoftmaxMatchesTheReferenceOnArena);
    RUN_TEST(testRecomputingTheBfpSrSoftmaxMatchesTheReferenceOnHeap);
    RUN_TEST(testRecomputingTheBfpSrDropoutBridgeMatchesTheReferenceOnArena);
    RUN_TEST(testRecomputingTheBfpSrDropoutBridgeMatchesTheReferenceOnHeap);
    RUN_TEST(testRefwdWireBitIdenticalToFwd);
    RUN_TEST(testAnInPlaceMlpMatchesTheReferenceOnBothRows);
    RUN_TEST(testInPlaceDxGradsBitIdenticalFloat32OnArena);
    RUN_TEST(testInPlaceDxGradsBitIdenticalFloat32OnHeap);
    RUN_TEST(testTrainEvalTrainInPlaceOnOneArenaMatchesTheReference);
    RUN_TEST(testTrainEvalTrainInPlaceOnOneHeapMatchesTheReference);
    RUN_TEST(testInPlaceDxGradsBitIdenticalSymInt32OnArena);
    RUN_TEST(testInPlaceDxGradsBitIdenticalSymInt32OnHeap);
    return UNITY_END();
}
