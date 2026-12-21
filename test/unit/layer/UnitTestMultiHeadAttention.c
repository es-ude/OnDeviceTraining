#define SOURCE_FILE "UNIT_TEST_MULTI_HEAD_ATTENTION"

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "DeathTest.h"
#include "Layer.h"
#include "LayerExec.h"
#include "LayerQuant.h"
#include "MultiHeadAttention.h"
#include "MultiHeadAttentionApi.h"
#include "QuantizationApi.h"
#include "RNG.h"
#include "Scratch.h"
#include "Tensor.h"
#include "TensorApi.h"
#include "expected_mha.h"
#include "unity.h"

void setUp(void) {}
void tearDown(void) {}

static tensor_t *makeFloatTensor(const size_t *dims, size_t rank, const float *vals) {
    tensor_t *t = initTensor(buildOwnedShape(dims, rank), quantizationInitFloat(), NULL);
    if (vals != NULL) {
        tensorFillFromFloatBuffer(t, vals, calcNumberOfElementsByTensor(t));
    }
    return t;
}

static layer_t *makeMha(quantization_t *q, size_t heads, bool qkvBias, size_t maxRows,
                        bool recomputeProbs) {
    static rngKey_t key;
    key = rngFold(rngKeyFromSeed(9u), RNG_TAG_INIT, 0u);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    return mhaLayerInit(&(mhaInit_t){.embedDim = MHA_D,
                                     .numHeads = heads,
                                     .seqLen = MHA_T,
                                     .maxRows = maxRows,
                                     .qkvBias = qkvBias,
                                     .recomputeProbs = recomputeProbs,
                                     .weightInit.key = &key},
                        &lq);
}

static void fill(parameter_t *p, const float *vals) {
    tensorFillFromFloatBuffer(p->param, vals, calcNumberOfElementsByTensor(p->param));
}

/* Within 1e-5 + 1e-4 |ref|; NaN fails. */
static void assertClose(const float *ref, const float *got, size_t n, const char *what) {
    for (size_t i = 0; i < n; i++) {
        float tol = 1e-5f + 1e-4f * fabsf(ref[i]);
        if (!(fabsf(got[i] - ref[i]) <= tol)) {
            char msg[96];
            snprintf(msg, sizeof msg, "%s[%zu]: ref %.7g got %.7g", what, i, (double)ref[i],
                     (double)got[i]);
            TEST_FAIL_MESSAGE(msg);
        }
    }
}

typedef struct goldCase {
    size_t heads;
    const float *x, *wQkv, *bQkv, *wOut, *bOut, *dy;
    const float *y, *dWqkv, *dbQkv, *dWout, *dbOut, *dx;
} goldCase_t;

static void runGold(const goldCase_t *g) {
    quantization_t *q = quantizationInitFloat();
    layer_t *layer = makeMha(q, g->heads, g->bQkv != NULL, MHA_N, false);
    mhaConfig_t *cfg = layer->config->mha;
    fill(cfg->wQkv, g->wQkv);
    if (g->bQkv != NULL) {
        fill(cfg->bQkv, g->bQkv);
    }
    fill(cfg->wOut, g->wOut);
    fill(cfg->bOut, g->bOut);
    const size_t dims[3] = {MHA_N, MHA_T, MHA_D};
    tensor_t *x = makeFloatTensor(dims, 3, g->x);
    tensor_t *y = makeFloatTensor(dims, 3, NULL);
    tensor_t *dy = makeFloatTensor(dims, 3, g->dy);
    tensor_t *dx = makeFloatTensor(dims, 3, NULL);

    mhaForward(layer, x, y, NULL);
    mhaBackward(layer, x, dy, dx, NULL);

    const size_t nOut = MHA_N * MHA_T * MHA_D;
    assertClose(g->y, (const float *)y->data, nOut, "y");
    assertClose(g->dWqkv, (const float *)cfg->wQkv->grad->data, MHA_D * 3 * MHA_D, "dWqkv");
    if (g->bQkv != NULL) {
        assertClose(g->dbQkv, (const float *)cfg->bQkv->grad->data, 3 * MHA_D, "dbQkv");
    } else {
        TEST_ASSERT_NULL(cfg->bQkv);
    }
    assertClose(g->dWout, (const float *)cfg->wOut->grad->data, MHA_D * MHA_D, "dWout");
    assertClose(g->dbOut, (const float *)cfg->bOut->grad->data, MHA_D, "dbOut");
    assertClose(g->dx, (const float *)dx->data, nOut, "dx");

    freeTensor(dx);
    freeTensor(dy);
    freeTensor(y);
    freeTensor(x);
    freeMhaLayer(layer);
    freeQuantization(q);
}

/* KWT's form (1 head, no Q/K/V bias) and a 2-head layer with both biases, N = 2 distinct
 * samples, against torch nn.MultiheadAttention with the weights mapped from C's x . W layout. */
void testMhaForwardBackwardFloat32MatchesTorch(void) {
    runGold(&(goldCase_t){.heads = MHA_KWT_HEADS,
                          .x = mhaKwtX,
                          .wQkv = mhaKwtWqkv,
                          .bQkv = NULL,
                          .wOut = mhaKwtWout,
                          .bOut = mhaKwtBout,
                          .dy = mhaKwtDy,
                          .y = mhaKwtExpectedY,
                          .dWqkv = mhaKwtExpectedDwqkv,
                          .dbQkv = NULL,
                          .dWout = mhaKwtExpectedDwout,
                          .dbOut = mhaKwtExpectedDbout,
                          .dx = mhaKwtExpectedDx});
    runGold(&(goldCase_t){.heads = MHA_2H_HEADS,
                          .x = mha2hX,
                          .wQkv = mha2hWqkv,
                          .bQkv = mha2hBqkv,
                          .wOut = mha2hWout,
                          .bOut = mha2hBout,
                          .dy = mha2hDy,
                          .y = mha2hExpectedY,
                          .dWqkv = mha2hExpectedDwqkv,
                          .dbQkv = mha2hExpectedDbqkv,
                          .dWout = mha2hExpectedDwout,
                          .dbOut = mha2hExpectedDbout,
                          .dx = mha2hExpectedDx});
}

typedef struct runResult {
    float y[MHA_N * MHA_T * MHA_D];
    float dx[MHA_N * MHA_T * MHA_D];
    float dWqkv[MHA_D * 3 * MHA_D];
    float dbQkv[3 * MHA_D];
    float dWout[MHA_D * MHA_D];
    float dbOut[MHA_D];
} runResult_t;

static void runMode(bool recomputeProbs, const layerExec_t *exec, runResult_t *r) {
    quantization_t *q = quantizationInitFloat();
    layer_t *layer = makeMha(q, MHA_2H_HEADS, true, MHA_N, recomputeProbs);
    mhaConfig_t *cfg = layer->config->mha;
    fill(cfg->wQkv, mha2hWqkv);
    fill(cfg->bQkv, mha2hBqkv);
    fill(cfg->wOut, mha2hWout);
    fill(cfg->bOut, mha2hBout);
    const size_t dims[3] = {MHA_N, MHA_T, MHA_D};
    tensor_t *x = makeFloatTensor(dims, 3, mha2hX);
    tensor_t *y = makeFloatTensor(dims, 3, NULL);
    tensor_t *dy = makeFloatTensor(dims, 3, mha2hDy);
    tensor_t *dx = makeFloatTensor(dims, 3, NULL);

    mhaForward(layer, x, y, exec);
    mhaBackward(layer, x, dy, dx, exec);

    memcpy(r->y, y->data, sizeof r->y);
    memcpy(r->dx, dx->data, sizeof r->dx);
    memcpy(r->dWqkv, cfg->wQkv->grad->data, sizeof r->dWqkv);
    memcpy(r->dbQkv, cfg->bQkv->grad->data, sizeof r->dbQkv);
    memcpy(r->dWout, cfg->wOut->grad->data, sizeof r->dWout);
    memcpy(r->dbOut, cfg->bOut->grad->data, sizeof r->dbOut);
    freeTensor(dx);
    freeTensor(dy);
    freeTensor(y);
    freeTensor(x);
    freeMhaLayer(layer);
    freeQuantization(q);
}

/* Recompute mode rebuilds the probs per sample in the backward instead of storing them: the
 * same kernels on the same qkv, so every output and grad matches the store mode bit for bit. */
void testMhaRecomputeGivesBitIdenticalGradsToStore(void) {
    static runResult_t store;
    static runResult_t recompute;
    runMode(false, NULL, &store);
    runMode(true, NULL, &recompute);
    TEST_ASSERT_EQUAL_MEMORY(store.y, recompute.y, sizeof store.y);
    TEST_ASSERT_EQUAL_MEMORY(store.dx, recompute.dx, sizeof store.dx);
    TEST_ASSERT_EQUAL_MEMORY(store.dWqkv, recompute.dWqkv, sizeof store.dWqkv);
    TEST_ASSERT_EQUAL_MEMORY(store.dbQkv, recompute.dbQkv, sizeof store.dbQkv);
    TEST_ASSERT_EQUAL_MEMORY(store.dWout, recompute.dWout, sizeof store.dWout);
    TEST_ASSERT_EQUAL_MEMORY(store.dbOut, recompute.dbOut, sizeof store.dbOut);
}

/* With a region in a keyless context every FLOAT32 op stays bit-identical to the stack run. The
 * forward and dx ops write their targets directly, so the peak is the backward's: N T = 10 rows,
 * D = 8, in FLOAT32 bytes, dQkv [10, 24] = 960 held under the QKV grads, whose largest take is the
 * ACC raw of wQkv's [8, 24] = 768: 1728. It is above dQkv + dContext [10, 8] = 320 + dScores
 * [5, 5] (100, rounded to 104) = 1384 around the core backward. */
void testMhaWithScratchExecMatchesStackRun(void) {
    static _Alignas(ODT_SCRATCH_ALIGN) uint8_t region[64u * 1024u];
    static runResult_t onStack;
    static runResult_t inRegion;
    odtScratch_t s;
    odtScratchInit(&s, region, sizeof region);
    const layerExec_t exec = {.keyless = true, .scratch = &s};

    runMode(false, NULL, &onStack);
    runMode(false, &exec, &inRegion);

    TEST_ASSERT_EQUAL_MEMORY(&onStack, &inRegion, sizeof onStack);
    TEST_ASSERT_EQUAL_size_t(0, s.top);
    TEST_ASSERT_EQUAL_size_t(1728u, s.peak);
}

/* The saved state is sized for maxRows samples: a bigger batch must stop before it writes past
 * the buffers. */
void testMhaRejectsMoreRowsThanMaxRows(void) {
    quantization_t *q = quantizationInitFloat();
    layer_t *layer = makeMha(q, 1, false, 2, false);
    const size_t dims[3] = {3, MHA_T, MHA_D};
    tensor_t *x = makeFloatTensor(dims, 3, NULL);
    tensor_t *y = makeFloatTensor(dims, 3, NULL);

    ASSERT_EXITS_WITH_OUTPUT(1, "MultiHeadAttention: 3 rows exceed maxRows 2",
                             mhaForward(layer, x, y, NULL));
    freeTensor(y);
    freeTensor(x);
    freeMhaLayer(layer);
    freeQuantization(q);
}

void testMhaRejectsHeadsNotDividingEmbedDim(void) {
    quantization_t *q = quantizationInitFloat();
    ASSERT_EXITS_WITH_OUTPUT(1, "mhaLayerInit: numHeads 3 does not divide embedDim 8",
                             makeMha(q, 3, false, 1, false));
    freeQuantization(q);
}

/* One sample's recompute probabilities h T T floats and dScores T T floats are sized unchecked
 * in the call, so the factory must refuse a shape whose byte count wraps. T = 2^31 - 1: T T 4
 * still fits a 64-bit size_t, times h = 2 it does not; the factory stops before any buffer. */
static void buildMhaWithWrappingSeqLen(void) {
    static rngKey_t key;
    key = rngFold(rngKeyFromSeed(9u), RNG_TAG_INIT, 0u);
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    (void)mhaLayerInit(&(mhaInit_t){.embedDim = MHA_D,
                                    .numHeads = 2,
                                    .seqLen = ((size_t)1u << 31) - 1u,
                                    .maxRows = 1,
                                    .recomputeProbs = true,
                                    .weightInit.key = &key},
                       &lq);
}

void testMhaRejectsASeqLenWhoseProbabilityBytesOverflow(void) {
#if SIZE_MAX > UINT32_MAX
    ASSERT_EXITS_WITH_OUTPUT(1, "mhaLayerInit: a buffer size overflows size_t",
                             buildMhaWithWrappingSeqLen());
#else
    TEST_IGNORE_MESSAGE("needs a 64-bit size_t for this seqLen");
#endif
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(testMhaForwardBackwardFloat32MatchesTorch);
    RUN_TEST(testMhaRecomputeGivesBitIdenticalGradsToStore);
    RUN_TEST(testMhaWithScratchExecMatchesStackRun);
    RUN_TEST(testMhaRejectsMoreRowsThanMaxRows);
    RUN_TEST(testMhaRejectsHeadsNotDividingEmbedDim);
    RUN_TEST(testMhaRejectsASeqLenWhoseProbabilityBytesOverflow);
    return UNITY_END();
}
