#define SOURCE_FILE "UNIT_TEST_SCRATCH_STACK"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "CalculateGradsSequential.h"
#include "Conv1d.h"
#include "FlattenApi.h"
#include "InferenceApi.h"
#include "LayerNormApi.h"
#include "LayerQuant.h"
#include "LinearApi.h"
#include "LossFunction.h"
#include "MemProfile.h"
#include "Model.h"
#include "RematScheduler.h"
#include "ScratchModels.h"
#include "SoftmaxApi.h"
#include "StackGrowth.h"
#include "StorageApi.h"
#include "Tensor.h"
#include "unity.h"

void setUp(void) {}
void tearDown(void) {}

/* A training or eval call's stack holds frames and terms in channels, kernel size and rank, never
 * one in the spatial size or the sequence length: those buffers live in the scheduler's scratch
 * block, or for chain inference in a per-layer block. Each test measures one call at two sizes,
 * on an ARENA LIVENESS scheduler unless it says otherwise. */
#define STACK_TOLERANCE 256
#define STACK_REGION (4u << 20)

static const rematPlanSpec_t g_liveness = {.policy = REMAT_PLAN_LIVENESS};

typedef struct stackCall {
    const model_t *m;
    lossConfig_t loss;
    tensor_t *x;
    tensor_t *y;
    rematScheduler_t *s;
} stackCall_t;

/* Both run on measurePeakStackBytes's thread: no Unity assert may fire there. */
static void trainingCall(void *arg) {
    stackCall_t *c = arg;
    freeTrainingStats(calculateGradsSequential(c->m, c->loss, REDUCTION_MEAN, c->x, c->y,
                                               &(trainingCall_t){.remat = c->s}));
}

static void evalCall(void *arg) {
    stackCall_t *c = arg;
    freeInferenceStats(inferenceWithLoss(c->m, c->x, c->y, c->loss.funcType, REDUCTION_MEAN,
                                         &(trainingCall_t){.remat = c->s}));
}

/* One warm training call first, so a lazily sized buffer does not count. */
static size_t peakStackOf(const model_t *m, lossConfig_t loss, tensor_t *x, tensor_t *y,
                          bool eval) {
    rematScheduler_t s;
    rematArenaInit(&s, m, loss, x, &g_liveness);
    stackCall_t c = {.m = m, .loss = loss, .x = x, .y = y, .s = &s};
    trainingCall(&c);
    size_t peak = measurePeakStackBytes(eval ? evalCall : trainingCall, &c, STACK_REGION);
    rematSchedulerDeinit(&s);
    return peak;
}

static const char *const g_armName[] = {"FLOAT32", "SYM8 packed", "BFP m8 g16"};

static void assertBlockStackFlat(bool eval) {
    const size_t sizes[2] = {8, 16};
    size_t peak[SM_BFP + 1][2];
    for (int arm = SM_FLOAT32; arm <= SM_BFP; arm++) {
        for (size_t k = 0; k < 2; k++) {
            smBlock_t f;
            smBlockBuild(&f, (smArm_t)arm, 4, 24, sizes[k]);
            peak[arm][k] = peakStackOf(&f.m, defaultLossConfig(CROSS_ENTROPY), f.x, f.y, eval);
            smBlockFree(&f);
        }
    }
    ODT_SKIP_STACK_GROWTH_UNDER_ASAN();
    for (int arm = SM_FLOAT32; arm <= SM_BFP; arm++) {
        TEST_ASSERT_INT_WITHIN_MESSAGE(STACK_TOLERANCE, 0, (int)peak[arm][1] - (int)peak[arm][0],
                                       g_armName[arm]);
    }
}

void testTrainingStackDoesNotGrowWithTheSpatialSize(void) {
    assertBlockStackFlat(false);
}

void testEvalStackDoesNotGrowWithTheSpatialSize(void) {
    assertBlockStackFlat(true);
}

/* x [1, L, 4] -> Linear 4->8 (rank 3) -> LayerNorm over the 8 channels, so its statistics have
 * one row per position -> Flatten -> Linear 8L->3 -> Softmax, FLOAT32 under cross-entropy. */
#define LN_LAYERS 5
static size_t layerNormChainStack(size_t L) {
    layerQuant_t lq;
    layerQuantInitUniform(&lq, smFloatQ());
    const rngKey_t key = rngFold(rngKeyFromSeed(3u), RNG_TAG_INIT, 0u);
    layerNormInit_t ln = {.normalizedShape = (size_t[]){8}, .numNormDims = 1, .eps = 1e-5f};
    layer_t *model[LN_LAYERS] = {
        linearLayerInit(&(linearInit_t){.inFeatures = 4, .outFeatures = 8, .weightInit.key = &key},
                        &lq),
        layerNormLayerInit(&ln, &lq),
        flattenLayerInit(),
        linearLayerInit(
            &(linearInit_t){.inFeatures = 8 * L, .outFeatures = 3, .weightInit.key = &key}, &lq),
        softmaxLayerInit(&lq),
    };
    tensor_t *x = smTensor((size_t[]){1, L, 4}, 3);
    tensor_t *y = smLabel(1, 3);
    size_t peak =
        peakStackOf(&MODEL_CHAIN(model, LN_LAYERS), defaultLossConfig(CROSS_ENTROPY), x, y, false);
    for (size_t j = 0; j < LN_LAYERS; j++) {
        smFreeLayer(model[j]);
    }
    freeTensor(x);
    freeTensor(y);
    return peak;
}

void testLayerNormTrainingStackDoesNotGrowWithTheSequenceLength(void) {
    size_t shortSeq = layerNormChainStack(64);
    size_t longSeq = layerNormChainStack(256);
    ODT_SKIP_STACK_GROWTH_UNDER_ASAN();
    TEST_ASSERT_INT_WITHIN(STACK_TOLERANCE, 0, (int)longSeq - (int)shortSeq);
}

/* x [1, 3, H, H] -> Conv2d 3->4 k3 p1 -> Softmax over all of a sample, FLOAT32 under MSE. */
static size_t softmaxMseStack(size_t H) {
    layerQuant_t lq;
    layerQuantInitUniform(&lq, smFloatQ());
    const rngKey_t key = rngFold(rngKeyFromSeed(4u), RNG_TAG_INIT, 0u);
    layer_t *model[2] = {
        conv2dLayerInit(&(conv2dInit_t){.inChannels = 3,
                                        .outChannels = 4,
                                        .kernelSize = 3,
                                        .stride = 1,
                                        .padding = EXPLICIT,
                                        .paddingAmount = 1,
                                        .groups = 1,
                                        .weightInit.key = &key},
                        &lq),
        softmaxLayerInit(&lq),
    };
    tensor_t *x = smTensor((size_t[]){1, 3, H, H}, 4);
    tensor_t *y = smTensor((size_t[]){1, 4, H, H}, 4);
    size_t peak = peakStackOf(&MODEL_CHAIN(model, 2), defaultLossConfig(MSE), x, y, false);
    smFreeLayer(model[0]);
    smFreeLayer(model[1]);
    freeTensor(x);
    freeTensor(y);
    return peak;
}

void testSoftmaxMseTrainingStackDoesNotGrowWithTheSpatialSize(void) {
    size_t small = softmaxMseStack(8);
    size_t large = softmaxMseStack(16);
    ODT_SKIP_STACK_GROWTH_UNDER_ASAN();
    TEST_ASSERT_INT_WITHIN(STACK_TOLERANCE, 0, (int)large - (int)small);
}

/* The KWT's LayerNorm statistics have one row per token and sample (G = B * T). */
static size_t kwtStack(size_t frames) {
    smKwt_t f;
    smKwtBuild(&f, frames, 2);
    size_t peak = peakStackOf(&f.m, defaultLossConfig(CROSS_ENTROPY), f.x, f.y, false);
    smKwtFree(&f);
    return peak;
}

void testKwtTrainingStackDoesNotGrowWithTheSequenceLength(void) {
    size_t shortSeq = kwtStack(15);
    size_t longSeq = kwtStack(127);
    ODT_SKIP_STACK_GROWTH_UNDER_ASAN();
    TEST_ASSERT_INT_WITHIN(STACK_TOLERANCE, 0, (int)longSeq - (int)shortSeq);
}

/* Chain inference has no scheduler: each layer's forward gets a block sized by its function.
 * x [1, 4, L] -> Conv1d 4->8 k3 p1 -> ReLU -> Conv1d 8->8 k3 p1 -> Flatten -> Linear 8L->3
 * (FLOAT32) -> Softmax (FLOAT32), packed SYM8 wires and per-channel weights under SYM_INT32
 * math, biases SYM_INT32 @16. */
#define CHAIN_LAYERS 6

typedef struct chainCall {
    const model_t *m;
    tensor_t *x;
} chainCall_t;

static void chainInferenceCall(void *arg) {
    chainCall_t *c = arg;
    freeTensor(inference(c->m, c->x));
}

static layer_t *sym8Conv1d(const layerQuant_t *wires, quantization_t *bias, size_t in, size_t out,
                           uint32_t node) {
    layerQuant_t lq = *wires;
    lq.weightStorage = lq.biasStorage = smFloatQ();
    lq.weightGradStorage = lq.biasGradStorage = smFloatQ();
    const rngKey_t key = rngFold(rngKeyFromSeed(5u), RNG_TAG_INIT, node);
    layer_t *layer = conv1dLayerInit(&(conv1dInit_t){.inChannels = in,
                                                     .outChannels = out,
                                                     .kernelSize = 3,
                                                     .padding = EXPLICIT,
                                                     .paddingAmount = 1,
                                                     .weightInit.key = &key},
                                     &lq);
    quantization_t *wq = quantizationInitSymGrouped(8, HALF_AWAY, out, in * 3);
    requantizeTensorInPlace(layer->config->conv1d->weights->param, wq);
    requantizeTensorInPlace(layer->config->conv1d->bias->param, bias);
    freeQuantization(wq);
    return layer;
}

static size_t sym8ChainInferenceStack(size_t L) {
    quantization_t *act = quantizationInitSym(8, HALF_AWAY);
    quantization_t *bias = quantizationInitSymInt32WithBits(HALF_AWAY, 16);
    layerQuant_t wires;
    layerQuantInitUniform(&wires, act);
    wires.forwardMath = wires.weightGradMath = wires.biasGradMath = wires.propLossMath =
        (arithmetic_t){ARITH_SYM_INT32, HALF_AWAY};
    layerQuant_t head;
    layerQuantInitUniform(&head, smFloatQ());
    const rngKey_t key = rngFold(rngKeyFromSeed(5u), RNG_TAG_INIT, 9u);
    layer_t *model[CHAIN_LAYERS] = {
        sym8Conv1d(&wires, bias, 4, 8, 0),
        reluLayerInit(&wires),
        sym8Conv1d(&wires, bias, 8, 8, 2),
        flattenLayerInit(),
        linearLayerInit(
            &(linearInit_t){.inFeatures = 8 * L, .outFeatures = 3, .weightInit.key = &key}, &head),
        softmaxLayerInit(&head),
    };
    tensor_t *x = smTensor((size_t[]){1, 4, L}, 3);
    requantizeTensorInPlace(x, act);
    chainCall_t c = {.m = &MODEL_CHAIN(model, CHAIN_LAYERS), .x = x};
    chainInferenceCall(&c);
    size_t peak = measurePeakStackBytes(chainInferenceCall, &c, STACK_REGION);
    for (size_t j = 0; j < CHAIN_LAYERS; j++) {
        smFreeLayer(model[j]);
    }
    freeTensor(x);
    freeQuantization(act);
    freeQuantization(bias);
    return peak;
}

void testChainInferenceStackDoesNotGrowWithTheInputLength(void) {
    size_t shortSeq = sym8ChainInferenceStack(64);
    size_t longSeq = sym8ChainInferenceStack(256);
    ODT_SKIP_STACK_GROWTH_UNDER_ASAN();
    TEST_ASSERT_INT_WITHIN(STACK_TOLERANCE, 0, (int)longSeq - (int)shortSeq);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(testTrainingStackDoesNotGrowWithTheSpatialSize);
    RUN_TEST(testEvalStackDoesNotGrowWithTheSpatialSize);
    RUN_TEST(testLayerNormTrainingStackDoesNotGrowWithTheSequenceLength);
    RUN_TEST(testSoftmaxMseTrainingStackDoesNotGrowWithTheSpatialSize);
    RUN_TEST(testKwtTrainingStackDoesNotGrowWithTheSequenceLength);
    RUN_TEST(testChainInferenceStackDoesNotGrowWithTheInputLength);
    return UNITY_END();
}
