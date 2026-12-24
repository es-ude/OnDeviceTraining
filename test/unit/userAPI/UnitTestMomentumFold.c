#define SOURCE_FILE "UNIT_TEST_MOMENTUM_FOLD"

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "AdamWApi.h"
#include "ArithmeticType.h"
#include "BorrowedLayer.h"
#include "CalculateGradsSequential.h"
#include "DataLoaderApi.h"
#include "Dataset.h"
#include "DeathTest.h"
#include "Layer.h"
#include "Linear.h"
#include "LossFunction.h"
#include "Optimizer.h"
#include "OptimizerApi.h"
#include "ParameterWalk.h"
#include "Quantization.h"
#include "QuantizationApi.h"
#include "SgdApi.h"
#include "StorageApi.h"
#include "Tensor.h"
#include "TensorApi.h"
#include "TrainingEpochDefault.h"
#include "TrainingLoopApi.h"
#include "unity.h"

void setUp(void) {}
void tearDown(void) {}

/* A Linear 4 -> 3 layer on borrowed FLOAT32 parameters: weights [3, 4], bias [1, 3]. */
#define IN_F 4
#define OUT_F 3
#define W_N (IN_F * OUT_F)

static const float W0[W_N] = {0.30f,  -0.20f, 0.10f, 0.05f, -0.15f, 0.25f,
                              -0.05f, 0.20f,  0.12f, -0.3f, 0.07f,  -0.11f};
static const float B0[OUT_F] = {0.01f, -0.02f, 0.03f};

static tensor_t *floatTensor(size_t d0, size_t d1, const float *src) {
    size_t *dims = reserveMemory(2 * sizeof(size_t));
    dims[0] = d0;
    dims[1] = d1;
    size_t *order = reserveMemory(2 * sizeof(size_t));
    setOrderOfDimsForNewTensor(2, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, dims, 2, order);
    tensor_t *t = initTensor(shape, quantizationInitFloat(), NULL);
    if (src != NULL) {
        tensorFillFromFloatBuffer(t, src, d0 * d1);
    }
    return t;
}

static tensor_t *floatVector(size_t n, const float *src) {
    size_t *dims = reserveMemory(sizeof(size_t));
    dims[0] = n;
    size_t *order = reserveMemory(sizeof(size_t));
    setOrderOfDimsForNewTensor(1, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, dims, 1, order);
    tensor_t *t = initTensor(shape, quantizationInitFloat(), NULL);
    tensorFillFromFloatBuffer(t, src, n);
    return t;
}

typedef struct {
    layer_t *layer[1];
    parameter_t *w, *b;
    quantization_t q; /* borrowed by the layer: lives as long as the fixture */
    optimizer_t *optim;
} foldFix_t;

/* gradQ NULL: FLOAT32 grads; otherwise the weight's grad takes gradQ's storage (the bias stays
 * FLOAT32). */
static void fixInitGrad(foldFix_t *f, optimizerType_t type, float lr, float mu, float wd,
                        quantization_t *gradQ) {
    tensor_t *wp = floatTensor(OUT_F, IN_F, W0);
    tensor_t *bp = floatTensor(1, OUT_F, B0);
    f->w = parameterInit(wp, gradQ == NULL ? gradInitFloat(wp, NULL) : gradInit(wp, gradQ, NULL));
    f->b = parameterInit(bp, gradInitFloat(bp, NULL));
    initFloat32Quantization(&f->q);
    f->layer[0] = buildBorrowedLinearLayer(f->w, f->b, &f->q);
    quantization_t *momentQ = quantizationInitFloat();
    const arithmetic_t math = {.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY};
    f->optim = type == SGD_M ? sgdMCreateOptim(lr, mu, wd, &MODEL_CHAIN(f->layer, 1), momentQ, math)
                             : adamWCreateOptim(lr, mu, 0.999, 1e-8, wd, &MODEL_CHAIN(f->layer, 1),
                                                momentQ, math);
    freeQuantization(momentQ);
}

static void fixInit(foldFix_t *f, float lr, float mu, float wd) {
    fixInitGrad(f, SGD_M, lr, mu, wd, NULL);
}

static void fixFree(foldFix_t *f) {
    freeOptim(f->optim);
    freeLinearLayerShellOnly(f->layer[0]);
}

static void setGrads(foldFix_t *f, const float *wGrad, const float *bGrad) {
    tensorFillFromFloatBuffer(f->w->grad, wGrad, W_N);
    tensorFillFromFloatBuffer(f->b->grad, bGrad, OUT_F);
}

/* ---- The dataset of the epoch-level tests: 16 samples, batches of 4 ---------------------- */

#define SAMPLES 16
#define BATCH 4
static tensor_t *g_items[SAMPLES];
static tensor_t *g_labels[SAMPLES];

static void dataInit(void) {
    for (size_t i = 0; i < SAMPLES; i++) {
        float x[IN_F];
        float y[OUT_F];
        for (size_t j = 0; j < IN_F; j++) {
            x[j] = 0.1f * (float)((int)((i * 7u + j * 3u) % 11u) - 5);
        }
        for (size_t k = 0; k < OUT_F; k++) {
            y[k] = 0.2f * (float)((int)((i * 5u + k * 2u) % 7u) - 3);
        }
        g_items[i] = floatVector(IN_F, x);
        g_labels[i] = floatVector(OUT_F, y);
    }
}

static void dataFree(void) {
    for (size_t i = 0; i < SAMPLES; i++) {
        freeTensor(g_items[i]);
        freeTensor(g_labels[i]);
    }
}

static sample_t *getSample(size_t id) {
    sample_t *s = reserveMemory(sizeof(sample_t));
    s->item = g_items[id];
    s->label = g_labels[id];
    return s;
}

static size_t getSize(void) {
    return SAMPLES;
}

/* Runs `epochs` epochs of trainingEpochDefault (MSE, keyed) and copies the final parameters to
 * out[W_N + OUT_F]. */
static void trainEpochs(foldFix_t *f, size_t epochs, reduction_t reduction, float *out) {
    dataLoader_t *dl = dataLoaderInit(getSample, getSize, BATCH, NULL, NULL, false, true);
    trainingRng_t rng;
    trainingRngInit(&rng, 7u);
    const trainingCall_t call = {.rng = &rng};
    const lossConfig_t loss = {.funcType = MSE, .backwardReduction = reduction};
    for (size_t e = 0; e < epochs; e++) {
        trainingEpochDefault(&MODEL_CHAIN(f->layer, 1), loss, dl, f->optim,
                             calculateGradsSequential, reduction, 1, &call, NULL);
    }
    freeDataLoader(dl);
    memcpy(out, f->w->param->data, W_N * sizeof(float));
    memcpy(out + W_N, f->b->param->data, OUT_F * sizeof(float));
}

/* ---- Behaviour ---------------------------------------------------------------------------- */

void testFoldFreesStateAndReportsBytes(void) {
    foldFix_t f;
    fixInit(&f, 0.1f, 0.9f, 0.0f);
    size_t freed = optimizerSetMomentumFold(f.optim, MFOLD_B);
    const bool statesGone = f.optim->states == NULL;
    const momentumFold_t mode = f.optim->momentumFold;
    fixFree(&f);
    /* One FLOAT32 momentum tensor per parameter: (12 + 3) floats. */
    TEST_ASSERT_EQUAL_size_t((W_N + OUT_F) * sizeof(float), freed);
    TEST_ASSERT_TRUE(statesGone);
    TEST_ASSERT_EQUAL_INT(MFOLD_B, mode);
}

void testFoldOffIsBitIdenticalToNeverSet(void) {
    dataInit();
    foldFix_t never;
    foldFix_t off;
    fixInit(&never, 0.05f, 0.9f, 0.0f);
    fixInit(&off, 0.05f, 0.9f, 0.0f);
    size_t freed = optimizerSetMomentumFold(off.optim, MFOLD_OFF);
    float pNever[W_N + OUT_F];
    float pOff[W_N + OUT_F];
    trainEpochs(&never, 1, REDUCTION_MEAN, pNever);
    trainEpochs(&off, 1, REDUCTION_MEAN, pOff);
    const bool stateKept = off.optim->states != NULL;
    fixFree(&never);
    fixFree(&off);
    dataFree();
    TEST_ASSERT_EQUAL_size_t(0, freed);
    TEST_ASSERT_TRUE(stateKept);
    TEST_ASSERT_EQUAL_MEMORY(pNever, pOff, sizeof pNever);
}

static bool selectBias(const paramRef_t *ref, void *ctx) {
    (void)ctx;
    return ref->role == PARAM_ROLE_BIAS;
}

/* One step from zero gradients-as-raw-sums at N = 4, unfolded (mean scale + SGD-M) into pRef and
 * folded into pFold; `grouped` moves the bias into a second group at twice the learning rate. */
static void oneStepFromZero(bool grouped, float *pRef, float *pFold) {
    const float wSum[W_N] = {1.5f, -2.25f, 0.75f, 3.0f,  -0.5f, 0.125f,
                             2.0f, -1.0f,  0.3f,  -0.7f, 1.1f,  -4.0f};
    const float bSum[OUT_F] = {0.8f, -1.6f, 2.4f};
    foldFix_t ref;
    foldFix_t fold;
    fixInit(&ref, 0.1f, 0.9f, 0.0f);
    fixInit(&fold, 0.1f, 0.9f, 0.0f);
    if (grouped) {
        (void)sgdMAddGroup(ref.optim, &MODEL_CHAIN(ref.layer, 1), selectBias, NULL, 2.0f, 0.0f);
        (void)sgdMAddGroup(fold.optim, &MODEL_CHAIN(fold.layer, 1), selectBias, NULL, 2.0f, 0.0f);
    }
    (void)optimizerSetMomentumFold(fold.optim, MFOLD_B);

    setGrads(&ref, wSum, bSum);
    scaleOptimizerGradientsMean(ref.optim, BATCH, NULL);
    optimizerStep(ref.optim, NULL);

    setGrads(&fold, wSum, bSum);
    optimizerSetFoldDivisor(fold.optim, BATCH);
    optimizerStep(fold.optim, NULL);

    memcpy(pRef, ref.w->param->data, W_N * sizeof(float));
    memcpy(pRef + W_N, ref.b->param->data, OUT_F * sizeof(float));
    memcpy(pFold, fold.w->param->data, W_N * sizeof(float));
    memcpy(pFold + W_N, fold.b->param->data, OUT_F * sizeof(float));
    fixFree(&ref);
    fixFree(&fold);
}

/* From zero momentum one folded step is exact: mu * 0 = 0 and N = 4 is a power of two, so
 * lr * (g / 4) and (lr / 4) * g round the same product. A folded step that ignored N (or used
 * another divisor) would move the parameters 4x as far. */
void testFoldOneStepFromZeroMatchesUnfolded(void) {
    float pRef[W_N + OUT_F];
    float pFold[W_N + OUT_F];
    oneStepFromZero(false, pRef, pFold);
    TEST_ASSERT_EQUAL_MEMORY(pRef, pFold, sizeof pRef);
}

/* Groups share the momentum but not the learning rate: each parameter's folded step takes its
 * own group's lr / N (adding groups before the setter is in contract). */
void testFoldGroupedStepUsesEachGroupsLearningRate(void) {
    float pRef[W_N + OUT_F];
    float pFold[W_N + OUT_F];
    oneStepFromZero(true, pRef, pFold);
    TEST_ASSERT_EQUAL_MEMORY(pRef, pFold, sizeof pRef);
}

static float maxAbsDiff(const float *a, const float *b, size_t n) {
    float m = 0.0f;
    for (size_t i = 0; i < n; i++) {
        m = fmaxf(m, fabsf(a[i] - b[i]));
    }
    return m;
}

static float maxAbs(const float *a, size_t n) {
    float m = 0.0f;
    for (size_t i = 0; i < n; i++) {
        m = fmaxf(m, fabsf(a[i]));
    }
    return m;
}

/* Folded and unfolded SGD-M are the same recurrence in exact arithmetic (B = N * S); in FLOAT32
 * they differ only by rounding: the folded buffer adds the batch's samples on top of mu * B
 * instead of to zero, skips the 1/N multiply, and scales lr by 1/N instead of the grad. Each of
 * the 8 updates has at most 8 roundings per element that the two sides do not share (4 sample
 * adds, the decay, the mean scale, lr / N, and an FMA contraction of mu * S + g that the
 * compiler may or may not form); each reaches the parameter through lr * S, a step far below
 * the parameters, so it costs at most one ulp of the largest one; 8 x 8 = 64 ulps bounds the
 * gap with or without contraction. The same run at mu = 0 must sit far outside it: a decay
 * that silently zeroed the buffer would match that run, not the momentum run. */
void testFoldTrajectoryMatchesUnfolded(void) {
    dataInit();
    foldFix_t ref;
    foldFix_t fold;
    foldFix_t noMomentum;
    fixInit(&ref, 0.05f, 0.9f, 0.0f);
    fixInit(&fold, 0.05f, 0.9f, 0.0f);
    fixInit(&noMomentum, 0.05f, 0.0f, 0.0f);
    (void)optimizerSetMomentumFold(fold.optim, MFOLD_B);
    float pRef[W_N + OUT_F];
    float pFold[W_N + OUT_F];
    float pNoMomentum[W_N + OUT_F];
    trainEpochs(&ref, 2, REDUCTION_MEAN, pRef);
    trainEpochs(&fold, 2, REDUCTION_MEAN, pFold);
    trainEpochs(&noMomentum, 2, REDUCTION_MEAN, pNoMomentum);
    const size_t divisor = fold.optim->foldDivisor;
    fixFree(&ref);
    fixFree(&fold);
    fixFree(&noMomentum);
    dataFree();

    const float tol = 64.0f * FLT_EPSILON * maxAbs(pRef, W_N + OUT_F);
    /* MSE's mean divisor: batch x output features. */
    TEST_ASSERT_EQUAL_size_t(BATCH * OUT_F, divisor);
    TEST_ASSERT_TRUE_MESSAGE(maxAbsDiff(pRef, pFold, W_N + OUT_F) <= tol,
                             "folded trajectory left the unfolded one");
    TEST_ASSERT_TRUE_MESSAGE(maxAbsDiff(pNoMomentum, pFold, W_N + OUT_F) > 100.0f * tol,
                             "folded trajectory matches the momentum-free run");
}

/* REDUCTION_SUM has no mean scale: the fold's divisor is 1. */
void testFoldUnderSumReductionUsesDivisorOne(void) {
    dataInit();
    foldFix_t fold;
    fixInit(&fold, 0.01f, 0.9f, 0.0f);
    (void)optimizerSetMomentumFold(fold.optim, MFOLD_B);
    float p[W_N + OUT_F];
    trainEpochs(&fold, 1, REDUCTION_SUM, p);
    const size_t divisor = fold.optim->foldDivisor;
    fixFree(&fold);
    dataFree();
    TEST_ASSERT_EQUAL_size_t(1, divisor);
}

void testFoldDecayMultipliesByMomentum(void) {
    const float in[OUT_F] = {1.0f, -2.0f, 0.5f};
    const float decayed[OUT_F] = {0.5f, -1.0f, 0.25f}; /* exact: x 0.5 */
    float wIn[W_N];
    float wWant[W_N];
    for (size_t i = 0; i < W_N; i++) {
        wIn[i] = in[i % OUT_F];
        wWant[i] = decayed[i % OUT_F];
    }
    foldFix_t f;
    fixInit(&f, 0.1f, 0.5f, 0.0f);
    (void)optimizerSetMomentumFold(f.optim, MFOLD_B);
    setGrads(&f, wIn, in);
    optimizerFoldDecay(f.optim, NULL);
    float wOut[W_N];
    float bOut[OUT_F];
    memcpy(wOut, f.w->grad->data, sizeof wOut);
    memcpy(bOut, f.b->grad->data, sizeof bOut);
    fixFree(&f);
    TEST_ASSERT_EQUAL_MEMORY(wWant, wOut, sizeof wOut);
    TEST_ASSERT_EQUAL_MEMORY(decayed, bOut, sizeof bOut);
}

/* ---- Contracts at the public entry (each death pins one documented rejection) -------------- */

static void foldFresh(float mu, float wd) {
    foldFix_t f;
    fixInit(&f, 0.1f, mu, wd);
    (void)optimizerSetMomentumFold(f.optim, MFOLD_B);
}

void testFoldRejectsMomentumZero(void) {
    ASSERT_EXITS_WITH_OUTPUT(1, "momentum 0 has no state to fold", foldFresh(0.0f, 0.0f));
}

static void foldTwice(momentumFold_t second) {
    foldFix_t f;
    fixInit(&f, 0.1f, 0.9f, 0.0f);
    (void)optimizerSetMomentumFold(f.optim, MFOLD_B);
    (void)optimizerSetMomentumFold(f.optim, second);
}

void testFoldRejectsSecondCall(void) {
    ASSERT_EXITS_WITH_OUTPUT(1, "called twice", foldTwice(MFOLD_B));
    ASSERT_EXITS_WITH_OUTPUT(1, "called twice", foldTwice(MFOLD_OFF));
}

static void foldNonZeroGrad(void) {
    foldFix_t f;
    fixInit(&f, 0.1f, 0.9f, 0.0f);
    ((float *)f.b->grad->data)[2] = 1e-30f;
    (void)optimizerSetMomentumFold(f.optim, MFOLD_B);
}

void testFoldRejectsNonZeroGrad(void) {
    ASSERT_EXITS_WITH_OUTPUT(1, "gradients must be zero", foldNonZeroGrad());
}

static void foldAdamW(void) {
    foldFix_t f;
    fixInitGrad(&f, ADAM_W, 0.01f, 0.9f, 0.0f, NULL);
    (void)optimizerSetMomentumFold(f.optim, MFOLD_B);
}

void testFoldRejectsAdamW(void) {
    ASSERT_EXITS_WITH_OUTPUT(1, "momentum folding needs SGD_M", foldAdamW());
}

static void foldGroupWeightDecay(void) {
    foldFix_t f;
    fixInit(&f, 0.1f, 0.9f, 0.0f);
    (void)sgdMAddGroup(f.optim, &MODEL_CHAIN(f.layer, 1), selectBias, NULL, 1.0f, 0.01f);
    (void)optimizerSetMomentumFold(f.optim, MFOLD_B);
}

void testFoldRejectsWeightDecay(void) {
    ASSERT_EXITS_WITH_OUTPUT(1, "weight decay is not supported with momentum folding",
                             foldFresh(0.9f, 0.01f));
    /* Group 0 without decay does not hide a decaying later group. */
    ASSERT_EXITS_WITH_OUTPUT(1, "weight decay is not supported with momentum folding",
                             foldGroupWeightDecay());
}

static void foldWithGrad(quantization_t *gradQ) {
    foldFix_t f;
    fixInitGrad(&f, SGD_M, 0.1f, 0.9f, 0.0f, gradQ);
    (void)optimizerSetMomentumFold(f.optim, MFOLD_B);
}

void testFoldRejectsNonFloatGradForNow(void) {
    quantization_t *symQ = quantizationInitSym(8, HALF_AWAY);
    ASSERT_EXITS_WITH_OUTPUT(1, "momentum folding for SYM gradients is not implemented yet",
                             foldWithGrad(symQ));
    freeQuantization(symQ);
}

/* The zero check reads values, not bytes: a SYM/SYM_INT32 code 0, an ASYM code equal to its
 * zero point and a BFP mantissa 0 (any exponent) are zero. A grad that passes it reaches the
 * dtype rejection; one that fails it stops at the zero rejection. */
typedef enum { GRAD_ZERO, GRAD_ONE_CODE_OFF } gradFill_t;

static void foldWithFilledGrad(quantization_t *gradQ, gradFill_t fill) {
    foldFix_t f;
    fixInitGrad(&f, SGD_M, 0.1f, 0.9f, 0.0f, gradQ);
    tensor_t *g = f.w->grad;
    uint8_t *bytes = g->data;
    switch (g->quantization->type) {
    case SYM_INT32:
        ((int32_t *)g->data)[W_N - 1] = fill == GRAD_ONE_CODE_OFF ? 1 : 0;
        break;
    case SYM:
        bytes[W_N - 1] = fill == GRAD_ONE_CODE_OFF ? 0xFF : 0; /* code -1 at 8 bits */
        break;
    case ASYM: {
        asymQConfig_t *aq = g->quantization->qConfig;
        aq->zeroPoints[0] = 3;
        memset(bytes, 3, W_N);
        if (fill == GRAD_ONE_CODE_OFF) {
            bytes[W_N - 1] = 4;
        }
        break;
    }
    case BFP: {
        bfpQConfig_t *bq = g->quantization->qConfig;
        bq->exponents[0] = 5;
        bytes[W_N - 1] = fill == GRAD_ONE_CODE_OFF ? 1 : 0;
        break;
    }
    default:
        break;
    }
    (void)optimizerSetMomentumFold(f.optim, MFOLD_B);
}

void testFoldZeroCheckJudgesValuesPerDtype(void) {
    quantization_t *qs[] = {quantizationInitSymInt32(HALF_AWAY), quantizationInitSym(8, HALF_AWAY),
                            quantizationInitAsym(8, HALF_AWAY),
                            quantizationInitBfp(8, 8, HALF_AWAY)};
    for (size_t i = 0; i < sizeof qs / sizeof qs[0]; i++) {
        /* Fresh, and with the non-zero-byte zero encodings above. */
        ASSERT_EXITS_WITH_OUTPUT(1, "is not implemented yet", foldWithGrad(qs[i]));
        ASSERT_EXITS_WITH_OUTPUT(1, "is not implemented yet", foldWithFilledGrad(qs[i], GRAD_ZERO));
        ASSERT_EXITS_WITH_OUTPUT(1, "gradients must be zero",
                                 foldWithFilledGrad(qs[i], GRAD_ONE_CODE_OFF));
        freeQuantization(qs[i]);
    }
}

static void divisorTwice(size_t first, size_t second) {
    foldFix_t f;
    fixInit(&f, 0.1f, 0.9f, 0.0f);
    (void)optimizerSetMomentumFold(f.optim, MFOLD_B);
    optimizerSetFoldDivisor(f.optim, first);
    optimizerSetFoldDivisor(f.optim, second);
}

void testFoldDivisorChangeFails(void) {
    ASSERT_EXITS_WITH_OUTPUT(1, "changed from 4 to 8", divisorTwice(4, 8));
}

void testFoldDivisorZeroFails(void) {
    ASSERT_EXITS_WITH_OUTPUT(1, "optimizerSetFoldDivisor", divisorTwice(0, 0));
}

static void stepWithoutDivisor(void) {
    foldFix_t f;
    fixInit(&f, 0.1f, 0.9f, 0.0f);
    (void)optimizerSetMomentumFold(f.optim, MFOLD_B);
    optimizerStep(f.optim, NULL);
}

void testFoldStepWithoutDivisorFails(void) {
    ASSERT_EXITS_WITH_OUTPUT(1, "momentum folding has no batch divisor yet", stepWithoutDivisor());
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(testFoldFreesStateAndReportsBytes);
    RUN_TEST(testFoldOffIsBitIdenticalToNeverSet);
    RUN_TEST(testFoldOneStepFromZeroMatchesUnfolded);
    RUN_TEST(testFoldGroupedStepUsesEachGroupsLearningRate);
    RUN_TEST(testFoldTrajectoryMatchesUnfolded);
    RUN_TEST(testFoldUnderSumReductionUsesDivisorOne);
    RUN_TEST(testFoldDecayMultipliesByMomentum);
    RUN_TEST(testFoldRejectsMomentumZero);
    RUN_TEST(testFoldRejectsSecondCall);
    RUN_TEST(testFoldRejectsNonZeroGrad);
    RUN_TEST(testFoldRejectsAdamW);
    RUN_TEST(testFoldRejectsWeightDecay);
    RUN_TEST(testFoldRejectsNonFloatGradForNow);
    RUN_TEST(testFoldZeroCheckJudgesValuesPerDtype);
    RUN_TEST(testFoldDivisorChangeFails);
    RUN_TEST(testFoldDivisorZeroFails);
    RUN_TEST(testFoldStepWithoutDivisorFails);
    return UNITY_END();
}
