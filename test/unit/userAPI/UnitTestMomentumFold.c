#define SOURCE_FILE "UNIT_TEST_MOMENTUM_FOLD"

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "AdamWApi.h"
#include "ArithmeticType.h"
#include "BfpKernelSupport.h"
#include "BorrowedLayer.h"
#include "CalculateGradsSequential.h"
#include "DataLoaderApi.h"
#include "Dataset.h"
#include "DeathTest.h"
#include "Layer.h"
#include "Linear.h"
#include "LinearApi.h"
#include "LossFunction.h"
#include "Optimizer.h"
#include "OptimizerApi.h"
#include "OptimizerKeys.h"
#include "ParameterWalk.h"
#include "Quantization.h"
#include "QuantizationApi.h"
#include "RNG.h"
#include "ScaleCanon.h"
#include "Sgd.h"
#include "SgdApi.h"
#include "SoftmaxApi.h"
#include "StorageApi.h"
#include "Tensor.h"
#include "TensorApi.h"
#include "TensorConversion.h"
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

/* gradQ NULL: FLOAT32 grads; otherwise both grads take gradQ's storage. */
static void fixInitGrad(foldFix_t *f, optimizerType_t type, float lr, float mu, float wd,
                        quantization_t *gradQ) {
    tensor_t *wp = floatTensor(OUT_F, IN_F, W0);
    tensor_t *bp = floatTensor(1, OUT_F, B0);
    f->w = parameterInit(wp, gradQ == NULL ? gradInitFloat(wp, NULL) : gradInit(wp, gradQ, NULL));
    f->b = parameterInit(bp, gradQ == NULL ? gradInitFloat(bp, NULL) : gradInit(bp, gradQ, NULL));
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
    freeLinearLayer(f->layer[0]);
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

static sample_t *getSample(size_t id, void *ctx) {
    (void)ctx;
    sample_t *s = reserveMemory(sizeof(sample_t));
    s->item = g_items[id];
    s->label = g_labels[id];
    return s;
}

/* Runs `epochs` epochs of trainingEpochDefault (MSE, keyed) and copies the final parameters to
 * out[W_N + OUT_F]. */
static void trainEpochs(foldFix_t *f, size_t epochs, reduction_t reduction, float *out) {
    dataLoader_t *dl = dataLoaderInit(getSample, NULL, SAMPLES, BATCH, NULL, NULL, false, true);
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

/* ---- Packed and BFP gradient buffers ------------------------------------------------------ */

/* Writes known codes and a canonical per-tensor scale into a folded SYM_INT32/SYM/ASYM grad
 * (ASYM: zero point 5) and returns the scale. */
static float seedScaleGrad(tensor_t *grad, size_t n, float scale) {
    const float s = canonFixedScale(scale);
    switch (grad->quantization->type) {
    case SYM_INT32: {
        symInt32QConfig_t *q = grad->quantization->qConfig;
        for (size_t j = 0; j < n; j++) {
            ((int32_t *)grad->data)[j] = (int32_t)(j * 37u % 101u) - 50;
        }
        storeCanonScale(&q->scale, s);
        break;
    }
    case SYM: {
        symQConfig_t *q = grad->quantization->qConfig;
        for (size_t j = 0; j < n; j++) {
            ((uint8_t *)grad->data)[j] = (uint8_t)(int8_t)((int)(j * 37u % 101u) - 50);
        }
        storeCanonScale(&q->scales[0], s);
        break;
    }
    case ASYM: {
        asymQConfig_t *q = grad->quantization->qConfig;
        for (size_t j = 0; j < n; j++) {
            ((uint8_t *)grad->data)[j] = (uint8_t)(j * 37u % 101u);
        }
        q->zeroPoints[0] = 5;
        storeCanonScale(&q->scales[0], s);
        break;
    }
    default:
        TEST_FAIL_MESSAGE("not a scale-fold grad dtype");
    }
    return s;
}

static float storedGradScale(const tensor_t *grad) {
    switch (grad->quantization->type) {
    case SYM_INT32:
        return loadCanonScale(&((symInt32QConfig_t *)grad->quantization->qConfig)->scale);
    case SYM:
        return loadCanonScale(&((symQConfig_t *)grad->quantization->qConfig)->scales[0]);
    case ASYM:
        return loadCanonScale(&((asymQConfig_t *)grad->quantization->qConfig)->scales[0]);
    default:
        TEST_FAIL_MESSAGE("not a scale-fold grad dtype");
        return 0.0f;
    }
}

/* SYM_INT32, SYM and ASYM grads decay by folding mu into their per-tensor scale: the codes and
 * the ASYM zero point stay byte for byte, the scale becomes canonCoeffScale(s, mu), the one
 * canonical rounding of the product onto the dyadic grid. */
void testScaleDecayFoldsMomentumIntoScale(void) {
    quantization_t *qs[] = {quantizationInitSymInt32(HALF_AWAY), quantizationInitSym(8, HALF_AWAY),
                            quantizationInitAsym(8, HALF_AWAY)};
    const float mu = 0.9f;
    for (size_t i = 0; i < sizeof qs / sizeof qs[0]; i++) {
        foldFix_t f;
        fixInitGrad(&f, SGD_M, 0.1f, mu, 0.0f, qs[i]);
        (void)optimizerSetMomentumFold(f.optim, MFOLD_B);
        const float sW = seedScaleGrad(f.w->grad, W_N, 0.0123f);
        const float sB = seedScaleGrad(f.b->grad, OUT_F, 0.5f);
        const size_t bytesW = calcBytesPerTensor(f.w->grad);
        const size_t bytesB = calcBytesPerTensor(f.b->grad);
        uint8_t codesW[W_N * sizeof(int32_t)];
        uint8_t codesB[OUT_F * sizeof(int32_t)];
        memcpy(codesW, f.w->grad->data, bytesW);
        memcpy(codesB, f.b->grad->data, bytesB);

        optimizerFoldDecay(f.optim, NULL);

        const float wantW = canonCoeffScale(sW, mu);
        const float wantB = canonCoeffScale(sB, mu);
        const float gotW = storedGradScale(f.w->grad);
        const float gotB = storedGradScale(f.b->grad);
        const bool codesKept = memcmp(codesW, f.w->grad->data, bytesW) == 0 &&
                               memcmp(codesB, f.b->grad->data, bytesB) == 0;
        const bool zeroPointKept =
            qs[i]->type != ASYM ||
            (((asymQConfig_t *)f.w->grad->quantization->qConfig)->zeroPoints[0] == 5 &&
             ((asymQConfig_t *)f.b->grad->quantization->qConfig)->zeroPoints[0] == 5);
        fixFree(&f);
        TEST_ASSERT_EQUAL_MEMORY_MESSAGE(&wantW, &gotW, sizeof(float),
                                         quantTypeToString(qs[i]->type));
        TEST_ASSERT_EQUAL_MEMORY_MESSAGE(&wantB, &gotB, sizeof(float),
                                         quantTypeToString(qs[i]->type));
        TEST_ASSERT_TRUE_MESSAGE(codesKept, quantTypeToString(qs[i]->type));
        TEST_ASSERT_TRUE(zeroPointKept);
        freeQuantization(qs[i]);
    }
}

static const float BFP_W_GRAD[W_N] = {1.37f, -2.91f, 0.43f, 3.77f, -0.61f, 0.19f,
                                      2.23f, -1.13f, 0.71f, -0.3f, 1.51f,  -3.07f};
static const float BFP_B_GRAD[OUT_F] = {0.83f, -1.67f, 2.41f};

/* A folded optimizer whose two BFP m8/e8 grads hold the values above, rounding SR. The fill
 * runs under HALF_AWAY (an SR encode needs a stream); the SR mode is switched on after. */
static void bfpSrFoldFix(foldFix_t *f) {
    quantization_t *gradQ = quantizationInitBfp(8, 8, HALF_AWAY);
    fixInitGrad(f, SGD_M, 0.1f, 0.9f, 0.0f, gradQ);
    freeQuantization(gradQ);
    (void)optimizerSetMomentumFold(f->optim, MFOLD_B);
    setGrads(f, BFP_W_GRAD, BFP_B_GRAD);
    ((bfpQConfig_t *)f->w->grad->quantization->qConfig)->roundingMode = SR_HALF_AWAY;
    ((bfpQConfig_t *)f->b->grad->quantization->qConfig)->roundingMode = SR_HALF_AWAY;
}

static bool bfpGradsEqual(const foldFix_t *a, const foldFix_t *b) {
    const parameter_t *pa[2] = {a->w, a->b};
    const parameter_t *pb[2] = {b->w, b->b};
    for (size_t i = 0; i < 2; i++) {
        const bfpQConfig_t *qa = pa[i]->grad->quantization->qConfig;
        const bfpQConfig_t *qb = pb[i]->grad->quantization->qConfig;
        if (memcmp(pa[i]->grad->data, pb[i]->grad->data, calcBytesPerTensor(pa[i]->grad)) != 0 ||
            qa->exponents[0] != qb->exponents[0]) {
            return false;
        }
    }
    return true;
}

/* A BFP grad decays by the integer momentum scalar (momentumQ, momentumE) on parameter i's
 * SCALE stream of the update key: byte for byte what scaleBfpTensorByScalarInPlace gives with
 * that stream, for both parameters. Another key gives other SR draws, so the key is used. The
 * bias has only three draws: with key 13 the weight's stream (parameter 0) rounds it
 * differently from its own, so a decay that took parameter 0's stream for every grad fails. */
void testBfpDecayMatchesIntegerScalarOnScaleStream(void) {
    const rngKey_t key = rngKeyFromSeed(13u);
    const rngKey_t otherKey = rngKeyFromSeed(12u);
    foldFix_t decayed;
    foldFix_t reference;
    foldFix_t otherDecayed;
    bfpSrFoldFix(&decayed);
    bfpSrFoldFix(&reference);
    bfpSrFoldFix(&otherDecayed);

    optimizerFoldDecay(decayed.optim, &key);
    optimizerFoldDecay(otherDecayed.optim, &otherKey);
    const sgd_t *sgd = reference.optim->impl->sgd;
    const bfpScalar_t mu = {.q = sgd->momentumQ, .e = sgd->momentumE};
    for (uint32_t i = 0; i < 2; i++) {
        rngStream_t stream;
        scaleBfpTensorByScalarInPlace(reference.optim->parameter[i]->grad, mu,
                                      optimizerScaleStream(&key, i, &stream));
    }

    const bool matches = bfpGradsEqual(&decayed, &reference);
    const bool keyUsed = !bfpGradsEqual(&decayed, &otherDecayed);
    fixFree(&decayed);
    fixFree(&reference);
    fixFree(&otherDecayed);
    TEST_ASSERT_TRUE_MESSAGE(matches, "BFP decay is not the integer scalar on the SCALE stream");
    TEST_ASSERT_TRUE_MESSAGE(keyUsed, "BFP decay ignores the update key");
}

/* ---- Folded vs unfolded trajectory with packed and BFP gradients -------------------------
 * Linear 4 -> 3 + Softmax, CrossEntropy (mean over the batch: N = BATCH), weights SYM12 per
 * output channel and bias SYM12 per tensor (the update op writes them back HALF_AWAY), grads in
 * the dtype under test, both accumulating OUT_ACC_DYNAMIC_RESCALE. Labels lean on class 0, so
 * the gradients keep one direction and momentum visibly speeds the run up. */

#define TRAJ_LR 0.02f
#define TRAJ_MU 0.9f
#define TRAJ_EPOCHS 2

static tensor_t *g_ceLabels[SAMPLES];

static void ceDataInit(void) {
    dataInit();
    for (size_t i = 0; i < SAMPLES; i++) {
        float y[OUT_F] = {0.0f, 0.0f, 0.0f};
        y[i % 4u == 3u ? 1u : 0u] = 1.0f;
        g_ceLabels[i] = floatVector(OUT_F, y);
    }
}

static void ceDataFree(void) {
    for (size_t i = 0; i < SAMPLES; i++) {
        freeTensor(g_ceLabels[i]);
    }
    dataFree();
}

static sample_t *getCeSample(size_t id, void *ctx) {
    (void)ctx;
    sample_t *s = reserveMemory(sizeof(sample_t));
    s->item = g_items[id];
    s->label = g_ceLabels[id];
    return s;
}

typedef struct {
    layer_t *layer[2];
    parameter_t *w, *b;
    quantization_t q; /* borrowed by both layers */
    optimizer_t *optim;
} ceFix_t;

static void ceFixInit(ceFix_t *f, float mu, quantization_t *gradQ) {
    tensor_t *wp = floatTensor(OUT_F, IN_F, W0);
    tensor_t *bp = floatTensor(1, OUT_F, B0);
    quantization_t *wQ = quantizationInitSymGrouped(12, HALF_AWAY, OUT_F, IN_F);
    quantization_t *bQ = quantizationInitSym(12, HALF_AWAY);
    requantizeTensorInPlace(wp, wQ);
    requantizeTensorInPlace(bp, bQ);
    freeQuantization(wQ);
    freeQuantization(bQ);
    f->w = parameterInit(wp, gradInit(wp, gradQ, NULL));
    f->b = parameterInit(bp, gradInit(bp, gradQ, NULL));
    initFloat32Quantization(&f->q);
    f->layer[0] = buildBorrowedLinearLayer(f->w, f->b, &f->q);
    f->layer[0]->config->linear->biasGradAccMode = OUT_ACC_DYNAMIC_RESCALE;
    layerQuant_t lq;
    layerQuantInitUniform(&lq, &f->q);
    f->layer[1] = softmaxLayerInit(&lq);
    quantization_t *momentQ = quantizationInitFloat();
    f->optim = sgdMCreateOptim(TRAJ_LR, mu, 0.0f, &MODEL_CHAIN(f->layer, 2), momentQ,
                               (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});
    freeQuantization(momentQ);
    optimizerSetWriteBackRounding(f->optim, HALF_AWAY);
}

static void ceFixFree(ceFix_t *f) {
    freeOptim(f->optim);
    freeLinearLayer(f->layer[0]);
    freeSoftmaxLayer(f->layer[1]);
}

/* TRAJ_EPOCHS keyed epochs; the dequantised parameters go to out[W_N + OUT_F]. */
static void ceTrain(ceFix_t *f, float *out) {
    dataLoader_t *dl = dataLoaderInit(getCeSample, NULL, SAMPLES, BATCH, NULL, NULL, false, true);
    trainingRng_t rng;
    trainingRngInit(&rng, 7u);
    const trainingCall_t call = {.rng = &rng};
    const lossConfig_t loss = {
        .funcType = CROSS_ENTROPY, .backwardReduction = REDUCTION_MEAN, .classWeights = NULL};
    for (size_t e = 0; e < TRAJ_EPOCHS; e++) {
        trainingEpochDefault(&MODEL_CHAIN(f->layer, 2), loss, dl, f->optim,
                             calculateGradsSequential, REDUCTION_MEAN, 1, &call, NULL);
    }
    freeDataLoader(dl);
    dequantChunkToFloat(f->w->param, 0, W_N, out);
    dequantChunkToFloat(f->b->param, 0, OUT_F, out + W_N);
}

/* The bound on max |folded - unfolded| over the parameters, for a per-tensor grad grid whose
 * step is at most gridPerAbsMax * absMax: gridPerAbsMax = 1 / qMax for SYM (absmax fit),
 * 2 / (2^bits - 1) for ASYM (range fit, range <= 2 absmax), 2 / qMax for BFP (the exponent
 * rounds the fit up to a power of two).
 * - CrossEntropy's per-sample grad is (p - y) x: at most 1 per bias element and
 *   max|x| = 0.5 per weight element, so a raw batch sum stays within G = BATCH, and the folded
 *   buffer (mu B + this batch's partial sum) at update k within M_k = G (1 - mu^k) / (1 - mu).
 * - Rounding at update k: the folded buffer re-fits its grid on each of the BATCH sample adds
 *   and rounds once more in the BFP decay (the SYM/ASYM decay leaves the codes alone), at most
 *   half a step of the M_k grid each; mu itself sits on a 15-bit grid (relative 2^-15 of M_k).
 *   The unfolded run rounds its BATCH sample adds on the grid of G.
 * - A buffer error made at update k enters updates k..U with weights mu^j, so it moves the
 *   final parameters by at most (lr / N) e_k (1 - mu^(U - k + 1)) / (1 - mu).
 * - The parameter difference feeds back into the gradients: CrossEntropy's Lipschitz constant
 *   in the weights is at most max|softmax Jacobian| |x|^2 <= 0.5, so each update can grow it by
 *   at most a factor 1 + lr 0.5 / (1 - mu) (the momentum sums the feedback too).
 * - Each SYM12 parameter write-back may round the two runs one parameter step apart: U steps
 *   of max|p| / 2047, |p| < 1 here (checked by the caller).
 * The mu = 0 run, and a decay by a momentum off by a few percent, sit beyond this bound. */
static float trajectoryTolerance(float gridPerAbsMax, size_t divisor) {
    const size_t updates = TRAJ_EPOCHS * SAMPLES / BATCH;
    const float g = (float)BATCH;
    float bufferErrorWeighted = 0.0f;
    float muK = 1.0f;
    for (size_t k = 1; k <= updates; k++) {
        muK *= TRAJ_MU;
        const float mK = g * (1.0f - muK) / (1.0f - TRAJ_MU);
        const float eK = (float)(BATCH + 1) * 0.5f * gridPerAbsMax * mK +
                         (float)BATCH * 0.5f * gridPerAbsMax * g + mK / 32768.0f;
        const float carry = (1.0f - powf(TRAJ_MU, (float)(updates - k + 1))) / (1.0f - TRAJ_MU);
        bufferErrorWeighted += eK * carry;
    }
    const float feedback = powf(1.0f + TRAJ_LR * 0.5f / (1.0f - TRAJ_MU), (float)updates);
    return feedback * TRAJ_LR / (float)divisor * bufferErrorWeighted + (float)updates / 2047.0f;
}

static void foldTrajectoryCase(quantization_t *gradQ, float gridPerAbsMax) {
    const char *name = quantTypeToString(gradQ->type);
    ceDataInit();
    ceFix_t ref;
    ceFix_t fold;
    ceFix_t noMomentum;
    ceFixInit(&ref, TRAJ_MU, gradQ);
    ceFixInit(&fold, TRAJ_MU, gradQ);
    ceFixInit(&noMomentum, 0.0f, gradQ);
    (void)optimizerSetMomentumFold(fold.optim, MFOLD_B);
    float pRef[W_N + OUT_F];
    float pFold[W_N + OUT_F];
    float pNoMomentum[W_N + OUT_F];
    ceTrain(&ref, pRef);
    ceTrain(&fold, pFold);
    ceTrain(&noMomentum, pNoMomentum);
    const size_t divisor = fold.optim->foldDivisor;
    ceFixFree(&ref);
    ceFixFree(&fold);
    ceFixFree(&noMomentum);
    ceDataFree();

    const float tol = trajectoryTolerance(gridPerAbsMax, divisor);
    const float gap = maxAbsDiff(pRef, pFold, W_N + OUT_F);
    const float gapNoMomentum = maxAbsDiff(pNoMomentum, pFold, W_N + OUT_F);
    TEST_ASSERT_EQUAL_size_t_MESSAGE(BATCH, divisor, name);
    TEST_ASSERT_TRUE_MESSAGE(maxAbs(pRef, W_N + OUT_F) < 1.0f, name);
    TEST_ASSERT_TRUE_MESSAGE(gap <= tol, name);
    TEST_ASSERT_TRUE_MESSAGE(gap < gapNoMomentum, name);
    TEST_ASSERT_TRUE_MESSAGE(gapNoMomentum > tol, name);
}

void testPackedFoldTrajectoryTracksUnfolded(void) {
    quantization_t *sym = quantizationInitSym(12, HALF_AWAY);
    quantization_t *asym = quantizationInitAsym(12, HALF_AWAY);
    quantization_t *bfp = quantizationInitBfp(12, 8, HALF_AWAY);
    /* A 12-bit SYM_INT32 grid (re-fitted on every add like SYM), pinned here so the 1/2047
     * bound holds whatever ODT_SYM_OPERAND_QMAXBITS a build sets. */
    quantization_t *symInt32 = quantizationInitSymInt32WithBits(HALF_AWAY, 12);
    foldTrajectoryCase(sym, 1.0f / 2047.0f);
    foldTrajectoryCase(asym, 2.0f / 4095.0f);
    foldTrajectoryCase(bfp, 2.0f / 2047.0f);
    foldTrajectoryCase(symInt32, 1.0f / 2047.0f);
    freeQuantization(sym);
    freeQuantization(asym);
    freeQuantization(bfp);
    freeQuantization(symInt32);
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

/* Every grad dtype the decay handles is accepted, and the state is freed for each. */
static bool foldAccepts(quantization_t *gradQ) {
    foldFix_t f;
    fixInitGrad(&f, SGD_M, 0.1f, 0.9f, 0.0f, gradQ);
    const size_t freed = optimizerSetMomentumFold(f.optim, MFOLD_B);
    const bool statesGone = f.optim->states == NULL;
    fixFree(&f);
    return freed == (W_N + OUT_F) * sizeof(float) && statesGone;
}

void testFoldAcceptsPackedAndBfpGrads(void) {
    quantization_t *qs[] = {quantizationInitSymInt32(HALF_AWAY), quantizationInitSym(8, HALF_AWAY),
                            quantizationInitAsym(8, HALF_AWAY),
                            quantizationInitBfp(8, 8, SR_HALF_AWAY)};
    for (size_t i = 0; i < sizeof qs / sizeof qs[0]; i++) {
        TEST_ASSERT_TRUE_MESSAGE(foldAccepts(qs[i]), quantTypeToString(qs[i]->type));
        freeQuantization(qs[i]);
    }
}

/* The zero check reads values, not bytes: a SYM/SYM_INT32 code 0, an ASYM code equal to its
 * zero point and a BFP mantissa 0 (any exponent) are zero, so the setter folds; one code off
 * stops at the zero rejection. */
typedef enum { GRAD_ZERO, GRAD_ONE_CODE_OFF } gradFill_t;

static bool foldWithFilledGrad(quantization_t *gradQ, gradFill_t fill) {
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
    const bool folded = f.optim->states == NULL;
    fixFree(&f);
    return folded;
}

static void foldWithOneCodeOff(quantization_t *gradQ) {
    (void)foldWithFilledGrad(gradQ, GRAD_ONE_CODE_OFF);
}

void testFoldZeroCheckJudgesValuesPerDtype(void) {
    quantization_t *qs[] = {quantizationInitSymInt32(HALF_AWAY), quantizationInitSym(8, HALF_AWAY),
                            quantizationInitAsym(8, HALF_AWAY),
                            quantizationInitBfp(8, 8, HALF_AWAY)};
    for (size_t i = 0; i < sizeof qs / sizeof qs[0]; i++) {
        /* The non-zero-byte zero encodings above fold like a fresh grad. */
        TEST_ASSERT_TRUE_MESSAGE(foldWithFilledGrad(qs[i], GRAD_ZERO),
                                 quantTypeToString(qs[i]->type));
        ASSERT_EXITS_WITH_OUTPUT(1, "gradients must be zero", foldWithOneCodeOff(qs[i]));
        freeQuantization(qs[i]);
    }
}

static void foldBfpWithMomentum(float mu) {
    quantization_t *gradQ = quantizationInitBfp(8, 8, HALF_AWAY);
    foldFix_t f;
    fixInitGrad(&f, SGD_M, 0.1f, mu, 0.0f, gradQ);
    (void)optimizerSetMomentumFold(f.optim, MFOLD_B);
}

/* The integer BFP decay has no scalar above 1. */
void testFoldRejectsBfpMomentumAboveOne(void) {
    ASSERT_EXITS_WITH_OUTPUT(1, "BFP gradients need 0 < momentum <= 1", foldBfpWithMomentum(1.5f));
}

/* BFP m8/e8 parameters on BFP m8/e8 gradients, the momentum state in momentQ's dtype. */
static void fixInitBfpParams(foldFix_t *f, quantization_t *momentQ) {
    tensor_t *wp = floatTensor(OUT_F, IN_F, W0);
    tensor_t *bp = floatTensor(1, OUT_F, B0);
    quantization_t *bfp = quantizationInitBfp(8, 8, HALF_AWAY);
    requantizeTensorInPlace(wp, bfp);
    requantizeTensorInPlace(bp, bfp);
    f->w = parameterInit(wp, gradInit(wp, bfp, NULL));
    f->b = parameterInit(bp, gradInit(bp, bfp, NULL));
    freeQuantization(bfp);
    initFloat32Quantization(&f->q);
    f->layer[0] = buildBorrowedLinearLayer(f->w, f->b, &f->q);
    f->optim = sgdMCreateOptim(0.1f, 0.9f, 0.0f, &MODEL_CHAIN(f->layer, 1), momentQ,
                               (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY});
}

static bool foldBfpParams(quantization_t *momentQ) {
    foldFix_t f;
    fixInitBfpParams(&f, momentQ);
    (void)optimizerSetMomentumFold(f.optim, MFOLD_B);
    const bool folded = f.optim->states == NULL;
    fixFree(&f);
    return folded;
}

static void foldIntegerBfpUpdate(void) {
    quantization_t *bfpState = quantizationInitBfp(8, 8, HALF_AWAY);
    (void)foldBfpParams(bfpState);
}

/* A BFP state on a BFP grad of a BFP parameter is the integer update (momentum store, then the
 * integer parameter update). The folded step has only the FLOAT32 param op, so folding it would
 * leave the integer path silently: it stops. With a FLOAT32 state the unfolded param op is the
 * FLOAT32 one already, so that configuration folds. */
void testFoldRejectsIntegerBfpParamUpdate(void) {
    ASSERT_EXITS_WITH_OUTPUT(1, "integer parameter update", foldIntegerBfpUpdate());
    quantization_t *floatState = quantizationInitFloat();
    TEST_ASSERT_TRUE(foldBfpParams(floatState));
    freeQuantization(floatState);
}

static void addGroupAfterFold(void) {
    foldFix_t f;
    fixInit(&f, 0.1f, 0.9f, 0.0f);
    (void)optimizerSetMomentumFold(f.optim, MFOLD_B);
    (void)sgdMAddGroup(f.optim, &MODEL_CHAIN(f.layer, 1), selectBias, NULL, 1.0f, 0.01f);
}

/* The setter checks weight decay only in the groups that exist when it runs; a later group's
 * decay would be dropped by the folded step, so a group added after folding stops. */
void testAddGroupAfterFoldFails(void) {
    ASSERT_EXITS_WITH_OUTPUT(1, "add parameter groups before optimizerSetMomentumFold",
                             addGroupAfterFold());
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

static void decayUnfolded(optimizerType_t type) {
    foldFix_t f;
    fixInitGrad(&f, type, 0.1f, 0.9f, 0.0f, NULL);
    optimizerFoldDecay(f.optim, NULL);
}

static void divisorUnfolded(void) {
    foldFix_t f;
    fixInit(&f, 0.1f, 0.9f, 0.0f);
    optimizerSetFoldDivisor(f.optim, 4);
}

/* On an unfolded optimizer the decay would silently shrink the gradients of an SGD-M run and read
 * an ADAM_W optimizer as SGD; the divisor would be set for a step that never reads it. */
void testFoldCallsOnUnfoldedOptimizerFail(void) {
    ASSERT_EXITS_WITH_OUTPUT(1, "optimizerFoldDecay: needs optimizerSetMomentumFold(MFOLD_B) first",
                             decayUnfolded(SGD_M));
    ASSERT_EXITS_WITH_OUTPUT(1, "optimizerFoldDecay: needs optimizerSetMomentumFold(MFOLD_B) first",
                             decayUnfolded(ADAM_W));
    ASSERT_EXITS_WITH_OUTPUT(
        1, "optimizerSetFoldDivisor: needs optimizerSetMomentumFold(MFOLD_B) first",
        divisorUnfolded());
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
    RUN_TEST(testScaleDecayFoldsMomentumIntoScale);
    RUN_TEST(testBfpDecayMatchesIntegerScalarOnScaleStream);
    RUN_TEST(testPackedFoldTrajectoryTracksUnfolded);
    RUN_TEST(testFoldRejectsMomentumZero);
    RUN_TEST(testFoldRejectsSecondCall);
    RUN_TEST(testFoldRejectsNonZeroGrad);
    RUN_TEST(testFoldRejectsAdamW);
    RUN_TEST(testFoldRejectsWeightDecay);
    RUN_TEST(testFoldAcceptsPackedAndBfpGrads);
    RUN_TEST(testFoldZeroCheckJudgesValuesPerDtype);
    RUN_TEST(testFoldRejectsBfpMomentumAboveOne);
    RUN_TEST(testFoldRejectsIntegerBfpParamUpdate);
    RUN_TEST(testAddGroupAfterFoldFails);
    RUN_TEST(testFoldDivisorChangeFails);
    RUN_TEST(testFoldDivisorZeroFails);
    RUN_TEST(testFoldStepWithoutDivisorFails);
    RUN_TEST(testFoldCallsOnUnfoldedOptimizerFail);
    return UNITY_END();
}
