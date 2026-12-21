#define SOURCE_FILE "UNIT_TEST_LAYER_SCRATCH_KWT"

#include "ClsPosEmbed.h"
#include "ClsPosEmbedApi.h"
#include "GeluApi.h"
#include "MultiHeadAttention.h"
#include "MultiHeadAttentionApi.h"
#include "ScratchCase.h"
#include "unity.h"

void setUp(void) {}
void tearDown(void) {}

#define EMBED 8u
/* Above every batch of the axes, so the saved-state buffers are larger than the call's rows. */
#define MAX_ROWS 4u

/* The KWT layers run ARITH_FLOAT32 only; a FLOAT32-math arm may store its wires quantized. */
static bool floatMath(const scratchCase_t *c) {
    return c->arm->arith == ARITH_FLOAT32;
}

static bool trainFlagsSupported(const scratchCase_t *c) {
    return c->train || (!c->frozen && !c->withDx);
}

/* Both FLOAT32-math arms reach the family. */
static void assertFloatMathArmsRun(const scCount_t *n) {
    TEST_ASSERT_TRUE(n->perArm[scArmNamed("F32") - SC_ARMS] > 0);
    TEST_ASSERT_TRUE(n->perArm[scArmNamed("FQ-SYM8P") - SC_ARMS] > 0);
}

static void watchParam(scFixture_t *f, parameter_t *p) {
    if (p != NULL) {
        scWatch(f, p->param);
        scWatch(f, p->grad);
    }
}

/* ---- MultiHeadAttention on [B, T, EMBED] ---- */

static bool mhaSupports(const scratchCase_t *c) {
    return trainFlagsSupported(c) && floatMath(c);
}

static void mhaBuildMode(const scratchCase_t *c, scFixture_t *f, bool recomputeProbs) {
    layerQuant_t lq;
    scLayerQuant(c->arm, &lq);
    f->layer =
        mhaLayerInitOwning(&(mhaInit_t){.embedDim = EMBED,
                                        .numHeads = c->heads,
                                        .seqLen = c->length,
                                        .maxRows = MAX_ROWS,
                                        .qkvBias = c->bias,
                                        .outBias = c->bias ? BIAS_TRUE : BIAS_FALSE,
                                        .recomputeProbs = recomputeProbs,
                                        .weightInit.key = scInitKey(),
                                        .trainable = c->frozen ? TRAINABLE_FALSE : TRAINABLE_TRUE},
                           &lq);
    scLayerQuantFree(&lq);
    const mhaConfig_t *cfg = f->layer->config->mha;
    /* The saved-state buffers stay FLOAT32 (mhaValidateConfig); the parameters take the arm's
     * storage, so FQ-SYM8P stages them. */
    parameter_t *weights[2] = {cfg->wQkv, cfg->wOut};
    parameter_t *biases[2] = {cfg->bQkv, cfg->bOut};
    for (size_t i = 0; i < 2; i++) {
        scRequantize(weights[i]->param,
                     scWeightQ(c->arm, 1, calcNumberOfElementsByTensor(weights[i]->param)));
        if (biases[i] != NULL) {
            scRequantize(biases[i]->param, scBiasQ(c->arm));
        }
    }
    watchParam(f, cfg->wQkv);
    watchParam(f, cfg->bQkv);
    watchParam(f, cfg->wOut);
    watchParam(f, cfg->bOut);
    const size_t dims[3] = {c->batch, c->length, EMBED};
    f->k = 1;
    f->in[0] = scWire(c->arm, dims, 3, 1u);
    f->out = scWire(c->arm, dims, 3, 0u);
    f->dy = scWire(c->arm, dims, 3, 2u);
    f->dx[0] = c->withDx ? scWire(c->arm, dims, 3, 0u) : NULL;
    f->dxMode[0] = OP_MODE_WRITE;
    scWatch(f, f->in[0]);
    scWatch(f, f->out);
    scWatch(f, f->dy);
    scWatch(f, f->dx[0]);
}

static void mhaBuild(const scratchCase_t *c, scFixture_t *f) {
    mhaBuildMode(c, f, false);
}

/* Recompute mode takes one sample's probabilities in both directions' core kernels. */
static void mhaRecomputeBuild(const scratchCase_t *c, scFixture_t *f) {
    mhaBuildMode(c, f, true);
}

static void mhaRelease(scFixture_t *f) {
    scFreeWires(f);
    freeMhaLayer(f->layer);
}

static const scFamily_t mhaFamily = {.name = "MultiHeadAttention",
                                     .supports = mhaSupports,
                                     .build = mhaBuild,
                                     .release = mhaRelease};

static const scFamily_t mhaRecomputeFamily = {.name = "MultiHeadAttention recompute",
                                              .supports = mhaSupports,
                                              .build = mhaRecomputeBuild,
                                              .release = mhaRelease};

static const scratchAxes_t g_mhaAxes = {
    .batches = (const size_t[]){1, 3},
    .nBatches = 2,
    .lengths = (const size_t[]){4, 9},
    .nLengths = 2,
    .heads = (const size_t[]){1, 2},
    .nHeads = 2,
    .biases = SC_BOOLS,
    .nBiases = 2,
    .frozens = SC_BOOLS,
    .nFrozens = 2,
    .withDxs = SC_BOOLS,
    .nWithDxs = 2,
    .trains = SC_BOOLS,
    .nTrains = 2,
};

void testMultiHeadAttentionScratchFunctionsMatchRecordedPeak(void) {
    scCount_t n = scratchRunFamily(&mhaFamily, &g_mhaAxes);
    scratchPrintCount("MultiHeadAttention", &n);
    TEST_ASSERT_TRUE(n.total >= 144);
    assertFloatMathArmsRun(&n);
    n = scratchRunFamily(&mhaRecomputeFamily, &g_mhaAxes);
    scratchPrintCount("MultiHeadAttention recompute", &n);
    TEST_ASSERT_TRUE(n.total >= 144);
    assertFloatMathArmsRun(&n);
}

/* ---- GELU on [B, T, EMBED]; dx always (no parameters); in place: out = x, dx = dy ---- */

static bool geluSupports(const scratchCase_t *c) {
    return floatMath(c);
}

static void geluBuild(const scratchCase_t *c, scFixture_t *f) {
    layerQuant_t lq;
    scLayerQuant(c->arm, &lq);
    f->layer = geluLayerInitOwning(&lq);
    scLayerQuantFree(&lq);
    const size_t dims[3] = {c->batch, c->length, EMBED};
    f->k = 1;
    f->in[0] = scWire(c->arm, dims, 3, 1u);
    f->out = c->inPlace ? f->in[0] : scWire(c->arm, dims, 3, 0u);
    f->dy = scWire(c->arm, dims, 3, 2u);
    f->dx[0] = c->inPlace ? f->dy : scWire(c->arm, dims, 3, 0u);
    f->dxMode[0] = OP_MODE_WRITE;
    scWatch(f, f->in[0]);
    scWatch(f, f->out);
    scWatch(f, f->dy);
    scWatch(f, f->dx[0]);
}

static void geluRelease(scFixture_t *f) {
    scFreeWires(f);
    freeGeluLayer(f->layer);
}

static const scFamily_t geluFamily = {
    .name = "GELU", .supports = geluSupports, .build = geluBuild, .release = geluRelease};

void testGeluScratchFunctionsMatchRecordedPeak(void) {
    scratchAxes_t ax = {
        .batches = (const size_t[]){1, 3},
        .nBatches = 2,
        .lengths = (const size_t[]){4, 9},
        .nLengths = 2,
        .trains = SC_BOOLS,
        .nTrains = 2,
        .inPlaces = SC_BOOLS,
        .nInPlaces = 2,
    };
    scCount_t n = scratchRunFamily(&geluFamily, &ax);
    scratchPrintCount("GELU", &n);
    TEST_ASSERT_TRUE(n.total >= 28);
    assertFloatMathArmsRun(&n);
}

/* ---- ClsPosEmbed: [B, EMBED, T] -> [B, T + 1, EMBED] ---- */

static bool clsSupports(const scratchCase_t *c) {
    return trainFlagsSupported(c) && floatMath(c);
}

static void clsBuild(const scratchCase_t *c, scFixture_t *f) {
    layerQuant_t lq;
    scLayerQuant(c->arm, &lq);
    f->layer = clsPosEmbedLayerInitOwning(
        &(clsPosEmbedInit_t){.embedDim = EMBED,
                             .numTokens = c->length,
                             .weightInit.key = scInitKey(),
                             .trainable = c->frozen ? TRAINABLE_FALSE : TRAINABLE_TRUE},
        &lq);
    scLayerQuantFree(&lq);
    const clsPosEmbedConfig_t *cfg = f->layer->config->clsPosEmbed;
    scRequantize(cfg->classToken->param, scWeightQ(c->arm, 1, EMBED));
    scRequantize(cfg->posEmbed->param, scWeightQ(c->arm, 1, (c->length + 1) * EMBED));
    watchParam(f, cfg->classToken);
    watchParam(f, cfg->posEmbed);
    const size_t inDims[3] = {c->batch, EMBED, c->length};
    const size_t outDims[3] = {c->batch, c->length + 1, EMBED};
    f->k = 1;
    f->in[0] = scWire(c->arm, inDims, 3, 1u);
    f->out = scWire(c->arm, outDims, 3, 0u);
    f->dy = scWire(c->arm, outDims, 3, 2u);
    f->dx[0] = c->withDx ? scWire(c->arm, inDims, 3, 0u) : NULL;
    f->dxMode[0] = OP_MODE_WRITE;
    scWatch(f, f->in[0]);
    scWatch(f, f->out);
    scWatch(f, f->dy);
    scWatch(f, f->dx[0]);
}

static void clsRelease(scFixture_t *f) {
    scFreeWires(f);
    freeClsPosEmbedLayer(f->layer);
}

static const scFamily_t clsFamily = {
    .name = "ClsPosEmbed", .supports = clsSupports, .build = clsBuild, .release = clsRelease};

void testClsPosEmbedScratchFunctionsMatchRecordedPeak(void) {
    scratchAxes_t ax = {
        .batches = (const size_t[]){1, 3},
        .nBatches = 2,
        .lengths = (const size_t[]){4, 9},
        .nLengths = 2,
        .frozens = SC_BOOLS,
        .nFrozens = 2,
        .withDxs = SC_BOOLS,
        .nWithDxs = 2,
        .trains = SC_BOOLS,
        .nTrains = 2,
    };
    scCount_t n = scratchRunFamily(&clsFamily, &ax);
    scratchPrintCount("ClsPosEmbed", &n);
    TEST_ASSERT_TRUE(n.total >= 36);
    assertFloatMathArmsRun(&n);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(testMultiHeadAttentionScratchFunctionsMatchRecordedPeak);
    RUN_TEST(testGeluScratchFunctionsMatchRecordedPeak);
    RUN_TEST(testClsPosEmbedScratchFunctionsMatchRecordedPeak);
    return UNITY_END();
}
