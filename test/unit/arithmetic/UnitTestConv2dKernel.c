#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>

#include "Conv2dGradKernel.h"
#include "Conv2dKernel.h"
#include "DeathTest.h"
#include "QuantizationApi.h"
#include "StorageApi.h"
#include "SymGroupedWeight.h"
#include "Tensor.h"
#include "TensorApi.h"
#include "TestScale.h"
#include "expected_conv2d_kernel.h"
#include "expected_conv2d_sym.h"
#include "unity.h"

void setUp() {}
void tearDown() {}

/* Written into every output before a kernel call, so a kernel that skips an
 * element or accumulates onto stale data fails the comparison. */
#define GARBAGE 1234.5f

static tensor_t *makeTensor(size_t const *dims, size_t rank, float const *data) {
    size_t *ownedDims = reserveMemory(rank * sizeof(size_t));
    memcpy(ownedDims, dims, rank * sizeof(size_t));
    size_t *order = reserveMemory(rank * sizeof(size_t));
    setOrderOfDimsForNewTensor(rank, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, ownedDims, rank, order);
    tensor_t *t = initTensor(shape, quantizationInitFloat(), NULL);
    size_t n = calcNumberOfElementsByTensor(t);
    if (data != NULL) {
        tensorFillFromFloatBuffer(t, data, n);
    } else {
        for (size_t i = 0; i < n; i++) {
            ((float *)t->data)[i] = GARBAGE;
        }
    }
    return t;
}

static tensor_t *makeFloatTensor(size_t const dims[4], float const *data) {
    return makeTensor(dims, 4, data);
}

static tensor_t *makeBiasTensor(size_t channels, float const *data) {
    return makeTensor(&channels, 1, data);
}

static kernel2d_t goldKernel(const conv2dGold_t *f) {
    kernel_t h = {.size = f->w[2],
                  .paddingType = f->padding,
                  .stride = f->strideH,
                  .dilation = 1,
                  .padding = f->padH};
    kernel_t w = {.size = f->w[3],
                  .paddingType = f->padding,
                  .stride = f->strideW,
                  .dilation = 1,
                  .padding = f->padW};
    return (kernel2d_t){.h = h, .w = w};
}

static size_t elems(size_t const dims[4]) {
    return dims[0] * dims[1] * dims[2] * dims[3];
}

static float maxAbsDiff(const float *a, const float *b, size_t n) {
    float worst = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float d = fabsf(a[i] - b[i]);
        worst = d > worst ? d : worst;
    }
    return worst;
}

static void assertClose(const char *fixture, const char *what, const float *ref, const float *got,
                        size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (!(fabsf(ref[i] - got[i]) <= 1e-5f + 1e-4f * fabsf(ref[i]))) {
            char msg[128];
            snprintf(msg, sizeof msg, "%s %s[%zu]: ref %.9g got %.9g", fixture, what, i,
                     (double)ref[i], (double)got[i]);
            TEST_FAIL_MESSAGE(msg);
        }
    }
}

static tensor_t *runForward(const conv2dGold_t *f) {
    kernel2d_t kernel = goldKernel(f);
    tensor_t *x = makeFloatTensor(f->x, f->xData);
    tensor_t *w = makeFloatTensor(f->w, f->wData);
    tensor_t *b = f->bData ? makeBiasTensor(f->w[0], f->bData) : NULL;
    tensor_t *y = makeFloatTensor(f->y, NULL);
    conv2dKernelFloat32(x, w, b, &kernel, f->groups, y);
    return y;
}

void testConv2dForwardFloat32MatchesTorchOnEveryFixture() {
    for (size_t i = 0; i < CONV2D_GOLD_COUNT; i++) {
        const conv2dGold_t *f = &conv2dGolds[i];
        tensor_t *y = runForward(f);
        assertClose(f->name, "y", f->yRef, (const float *)y->data, elems(f->y));
    }
}

void testConv2dForwardFloat32SameStride2DiffersFromExplicitOnEvenInput() {
    const conv2dGold_t *same = &conv2dGolds[F_SAME_S2_IDX];
    const conv2dGold_t *explicitPad = &conv2dGolds[F_MBV2_S2_IDX];
    tensor_t *y = runForward(same);

    assertClose(same->name, "y", same->yRef, (const float *)y->data, elems(same->y));
    TEST_ASSERT_TRUE(maxAbsDiff(explicitPad->yRef, (const float *)y->data, elems(same->y)) > 1e-2f);
}

void testConv2dDxFloat32MatchesTorchOnEveryFixture() {
    for (size_t i = 0; i < CONV2D_GOLD_COUNT; i++) {
        const conv2dGold_t *f = &conv2dGolds[i];
        kernel2d_t kernel = goldKernel(f);
        tensor_t *dy = makeFloatTensor(f->y, f->dyData);
        tensor_t *w = makeFloatTensor(f->w, f->wData);
        tensor_t *dx = makeFloatTensor(f->x, NULL);

        conv2dDxKernelFloat32(dy, w, &kernel, f->groups, dx);

        assertClose(f->name, "dx", f->dxRef, (const float *)dx->data, elems(f->x));
    }

    /* The VALID stride remainder: no window reaches input row 5 or column 7. */
    const conv2dGold_t *rem = &conv2dGolds[F_VALID_REM_IDX];
    kernel2d_t kernel = goldKernel(rem);
    tensor_t *dy = makeFloatTensor(rem->y, rem->dyData);
    tensor_t *w = makeFloatTensor(rem->w, rem->wData);
    tensor_t *dx = makeFloatTensor(rem->x, NULL);
    conv2dDxKernelFloat32(dy, w, &kernel, rem->groups, dx);
    const float *dxArr = (const float *)dx->data;
    size_t const h = rem->x[2], wd = rem->x[3];
    for (size_t bc = 0; bc < rem->x[0] * rem->x[1]; bc++) {
        for (size_t col = 0; col < wd; col++) {
            TEST_ASSERT_EQUAL_FLOAT(0.0f, dxArr[(bc * h + 5) * wd + col]);
        }
        for (size_t row = 0; row < h; row++) {
            TEST_ASSERT_EQUAL_FLOAT(0.0f, dxArr[(bc * h + row) * wd + 7]);
        }
    }
}

void testConv2dWeightGradFloat32MatchesTorchOnEveryFixture() {
    for (size_t i = 0; i < CONV2D_GOLD_COUNT; i++) {
        const conv2dGold_t *f = &conv2dGolds[i];
        kernel2d_t kernel = goldKernel(f);
        tensor_t *x = makeFloatTensor(f->x, f->xData);
        tensor_t *dy = makeFloatTensor(f->y, f->dyData);
        tensor_t *dw = makeFloatTensor(f->w, NULL);

        conv2dWeightGradKernelFloat32(x, dy, &kernel, f->groups, dw);

        assertClose(f->name, "dW", f->dwRef, (const float *)dw->data, elems(f->w));
    }
}

void testConv2dBiasGradFloat32MatchesTorchOnEveryFixture() {
    for (size_t i = 0; i < CONV2D_GOLD_COUNT; i++) {
        const conv2dGold_t *f = &conv2dGolds[i];
        tensor_t *dy = makeFloatTensor(f->y, f->dyData);
        tensor_t *db = makeBiasTensor(f->w[0], NULL);

        conv2dBiasGradKernelFloat32(dy, db);

        assertClose(f->name, "db", f->dbRef, (const float *)db->data, f->w[0]);
    }
}

/* ---- SYM_INT32 ------------------------------------------------------------ */

/* Written into every SYM output before a kernel call (see GARBAGE). */
#define SYM_GARBAGE 0x5A5A5A5A
/* A width no kernel stamps, so a missing stamp fails the bits check. */
#define UNSTAMPED_BITS 5

static tensor_t *makeSymTensor(size_t const *dims, size_t rank, const int32_t *codes, float scale,
                               uint8_t bits) {
    size_t *ownedDims = reserveMemory(rank * sizeof(size_t));
    memcpy(ownedDims, dims, rank * sizeof(size_t));
    size_t *order = reserveMemory(rank * sizeof(size_t));
    setOrderOfDimsForNewTensor(rank, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, ownedDims, rank, order);
    tensor_t *t = initTensor(shape, quantizationInitSymInt32WithBits(HALF_AWAY, bits), NULL);
    size_t n = calcNumberOfElementsByTensor(t);
    for (size_t i = 0; i < n; i++) {
        ((int32_t *)t->data)[i] = codes != NULL ? codes[i] : SYM_GARBAGE;
    }
    ((symInt32QConfig_t *)t->quantization->qConfig)->scale = odtTestScale(scale);
    return t;
}

static float symScaleOf(const tensor_t *t) {
    return odtScaleToFloat(((symInt32QConfig_t *)t->quantization->qConfig)->scale);
}

static uint8_t symBitsOf(const tensor_t *t) {
    return ((symInt32QConfig_t *)t->quantization->qConfig)->qMaxBits;
}

static void assertSymScale(float expected, const tensor_t *t) {
    float got = symScaleOf(t);
    TEST_ASSERT_EQUAL_MEMORY(&expected, &got, sizeof(float));
}

/* The grouped forward/dx operands of one fixture: the weight is the funnel's
 * unpacked scratch (codes, scale 1), its group scales live in `groups`. */
typedef struct symGroupedRun {
    odtScale_t scales[16];
    symQConfig_t groups;
    symGroupedWeight_t grouped;
    tensor_t *w;
} symGroupedRun_t;

static void symGroupedRunInit(symGroupedRun_t *r, const conv2dSymGroupedGold_t *g) {
    const conv2dGold_t *f = &conv2dGolds[g->gold];
    TEST_ASSERT_TRUE(g->numGroups <= 16);
    for (size_t i = 0; i < g->numGroups; i++) {
        r->scales[i] = odtTestScale(g->scales[i]);
    }
    r->groups = (symQConfig_t){.scales = r->scales,
                               .numGroups = g->numGroups,
                               .groupSize = g->groupSize,
                               .qBits = CONV2D_SYM_W_BITS,
                               .roundingMode = HALF_AWAY};
    r->grouped = (symGroupedWeight_t){.groups = &r->groups, .domain = SYM_CODES_TWOS_COMPLEMENT};
    r->w = makeSymTensor(f->w, 4, g->w, 1.0f, CONV2D_SYM_W_BITS);
}

void testConv2dForwardSymInt32PerTensorMatchesExactIntegerGold() {
    for (size_t i = 0; i < CONV2D_SYM_GOLD_COUNT; i++) {
        const conv2dSymGold_t *s = &conv2dSymGolds[i];
        const conv2dGold_t *f = &conv2dGolds[s->gold];
        kernel2d_t kernel = goldKernel(f);
        tensor_t *x = makeSymTensor(f->x, 4, s->x, CONV2D_SYM_X_SCALE, CONV2D_SYM_X_BITS);
        tensor_t *w = makeSymTensor(f->w, 4, s->w, CONV2D_SYM_W_SCALE, CONV2D_SYM_W_BITS);
        tensor_t *b = s->b ? makeSymTensor(&f->w[0], 1, s->b, CONV2D_SYM_B_SCALE, 16) : NULL;
        tensor_t *y = makeSymTensor(f->y, 4, NULL, 1.0f, UNSTAMPED_BITS);

        conv2dKernelSymInt32(x, w, b, &kernel, f->groups, y, NULL);

        TEST_ASSERT_EQUAL_INT32_ARRAY_MESSAGE(s->y, y->data, elems(f->y), s->name);
        assertSymScale(s->yScale, y);
        TEST_ASSERT_EQUAL_UINT8_MESSAGE(s->yBits, symBitsOf(y), s->name);
    }
}

static void runGroupedForward(const conv2dSymGroupedGold_t *g) {
    const conv2dGold_t *f = &conv2dGolds[g->gold];
    kernel2d_t kernel = goldKernel(f);
    symGroupedRun_t r;
    symGroupedRunInit(&r, g);
    tensor_t *x = makeSymTensor(f->x, 4, g->x, CONV2D_SYM_X_SCALE, g->xBits);
    tensor_t *b = makeSymTensor(&f->w[0], 1, g->b, CONV2D_SYM_B_SCALE, 16);
    tensor_t *y = makeSymTensor(f->y, 4, NULL, 1.0f, UNSTAMPED_BITS);

    conv2dKernelSymInt32Grouped(x, r.w, b, &kernel, f->groups, y, &r.grouped, NULL);

    TEST_ASSERT_EQUAL_INT32_ARRAY_MESSAGE(g->y, y->data, elems(f->y), g->name);
    assertSymScale(g->yScale, y);
    TEST_ASSERT_EQUAL_UINT8_MESSAGE(g->yBits, symBitsOf(y), g->name);
}

static void runGroupedDx(const conv2dSymGroupedGold_t *g) {
    const conv2dGold_t *f = &conv2dGolds[g->gold];
    kernel2d_t kernel = goldKernel(f);
    symGroupedRun_t r;
    symGroupedRunInit(&r, g);
    tensor_t *gy = makeSymTensor(f->y, 4, g->gy, CONV2D_SYM_GY_SCALE, g->gyBits);
    tensor_t *dx = makeSymTensor(f->x, 4, NULL, 1.0f, UNSTAMPED_BITS);

    conv2dDxKernelSymInt32Grouped(gy, r.w, &kernel, f->groups, dx, &r.grouped, NULL);

    TEST_ASSERT_EQUAL_INT32_ARRAY_MESSAGE(g->dx, dx->data, elems(f->x), g->name);
    assertSymScale(g->dxScale, dx);
    TEST_ASSERT_EQUAL_UINT8_MESSAGE(g->dxBits, symBitsOf(dx), g->name);
}

/* One group per output channel: the channel-aligned fold loop. */
void testConv2dForwardSymInt32GroupedPerChannelMatchesGold() {
    runGroupedForward(&conv2dSymGroupedGolds[G_PC_IDX]);
}

/* groupSize 9: one group per (oc, ic) 3x3 window on a SAME geometry, so every
 * output combines several group runs and padding clips them (segment walk).
 * On F_RECT's 3x5 kernel the same size straddles the kW-tap sub-rows. */
void testConv2dForwardSymInt32GroupedPerInputWindowMatchesGold() {
    runGroupedForward(&conv2dSymGroupedGolds[G_G9_IDX]);
    runGroupedForward(&conv2dSymGroupedGolds[G_R9_IDX]);
}

void testConv2dDxSymInt32PerTensorMatchesExactIntegerGold() {
    for (size_t i = 0; i < CONV2D_SYM_GOLD_COUNT; i++) {
        const conv2dSymGold_t *s = &conv2dSymGolds[i];
        const conv2dGold_t *f = &conv2dGolds[s->gold];
        kernel2d_t kernel = goldKernel(f);
        tensor_t *gy = makeSymTensor(f->y, 4, s->gy, CONV2D_SYM_GY_SCALE, CONV2D_SYM_GY_BITS);
        tensor_t *w = makeSymTensor(f->w, 4, s->w, CONV2D_SYM_W_SCALE, CONV2D_SYM_W_BITS);
        tensor_t *dx = makeSymTensor(f->x, 4, NULL, 1.0f, UNSTAMPED_BITS);

        conv2dDxKernelSymInt32(gy, w, &kernel, f->groups, dx, NULL);

        TEST_ASSERT_EQUAL_INT32_ARRAY_MESSAGE(s->dx, dx->data, elems(f->x), s->name);
        assertSymScale(s->dxScale, dx);
        TEST_ASSERT_EQUAL_UINT8_MESSAGE(s->dxBits, symBitsOf(dx), s->name);
    }
}

void testConv2dDxSymInt32GroupedPerChannelMatchesGold() {
    runGroupedDx(&conv2dSymGroupedGolds[G_PC_IDX]);
}

/* The groupSize-9 dx: group pieces split each output channel's block
 * (segment walk); the H = 1 oracle cannot see a kh slip in it. */
void testConv2dDxSymInt32GroupedPerInputWindowMatchesGold() {
    runGroupedDx(&conv2dSymGroupedGolds[G_G9_IDX]);
    runGroupedDx(&conv2dSymGroupedGolds[G_R9_IDX]);
}

/* The G9 and PC operands with a 20-bit input / loss wire: no fold is
 * provable, so both kernels take the legacy float rescale (the cursor loops,
 * and PC's channel-aligned loop). */
void testConv2dSymInt32GroupedWideOperandsMatchLegacyGold() {
    runGroupedForward(&conv2dSymGroupedGolds[G_G9W_IDX]);
    runGroupedDx(&conv2dSymGroupedGolds[G_G9W_IDX]);
    runGroupedForward(&conv2dSymGroupedGolds[G_PCW_IDX]);
    runGroupedDx(&conv2dSymGroupedGolds[G_PCW_IDX]);
}

void testConv2dWeightGradSymInt32MatchesExactIntegerGold() {
    for (size_t i = 0; i < CONV2D_SYM_GOLD_COUNT; i++) {
        const conv2dSymGold_t *s = &conv2dSymGolds[i];
        const conv2dGold_t *f = &conv2dGolds[s->gold];
        kernel2d_t kernel = goldKernel(f);
        tensor_t *x = makeSymTensor(f->x, 4, s->x, CONV2D_SYM_X_SCALE, CONV2D_SYM_X_BITS);
        tensor_t *gy = makeSymTensor(f->y, 4, s->gy, CONV2D_SYM_GY_SCALE, CONV2D_SYM_GY_BITS);
        tensor_t *dw = makeSymTensor(f->w, 4, NULL, 1.0f, UNSTAMPED_BITS);

        conv2dWeightGradKernelSymInt32(x, gy, &kernel, f->groups, dw);

        TEST_ASSERT_EQUAL_INT32_ARRAY_MESSAGE(s->dw, dw->data, elems(f->w), s->name);
        assertSymScale(s->dwScale, dw);
    }
}

void testConv2dBiasGradSymInt32MatchesExactIntegerGold() {
    for (size_t i = 0; i < CONV2D_SYM_GOLD_COUNT; i++) {
        const conv2dSymGold_t *s = &conv2dSymGolds[i];
        const conv2dGold_t *f = &conv2dGolds[s->gold];
        tensor_t *gy = makeSymTensor(f->y, 4, s->gy, CONV2D_SYM_GY_SCALE, CONV2D_SYM_GY_BITS);
        tensor_t *db = makeSymTensor(&f->w[0], 1, NULL, 1.0f, UNSTAMPED_BITS);

        conv2dBiasGradKernelSymInt32(gy, db);

        TEST_ASSERT_EQUAL_INT32_ARRAY_MESSAGE(s->db, db->data, f->w[0], s->name);
        assertSymScale(CONV2D_SYM_GY_SCALE, db);
    }
}

/* x [1,1,64,64], k1: one weight-grad element takes B*Ho*Wo = 4096 products.
 * Under 12-bit operands that is unprovable (B*Ho alone, 64, would be proven
 * safe and take the unchecked loop), so full-scale codes abort and small codes
 * run checked and give the exact sum. */
static void runWgGuard64x64(int32_t code) {
    static int32_t codes[64 * 64];
    for (size_t i = 0; i < 64 * 64; i++) {
        codes[i] = code;
    }
    const size_t dims[4] = {1, 1, 64, 64}, wDims[4] = {1, 1, 1, 1};
    kernel_t axis = {.size = 1, .paddingType = VALID, .stride = 1, .dilation = 1};
    kernel2d_t kernel = {.h = axis, .w = axis};
    tensor_t *x = makeSymTensor(dims, 4, codes, 1.0f, 12);
    tensor_t *gy = makeSymTensor(dims, 4, codes, 1.0f, 12);
    tensor_t *dw = makeSymTensor(wDims, 4, NULL, 1.0f, UNSTAMPED_BITS);
    conv2dWeightGradKernelSymInt32(x, gy, &kernel, 1, dw);
    TEST_ASSERT_EQUAL_INT32(code * code * 64 * 64, ((int32_t *)dw->data)[0]);
}

void testConv2dWgGuardCountsBothSpatialAxesInN() {
    ASSERT_EXITS_WITH_OUTPUT(1, "conv2dCalcWeightGradsSymInt32 (batch*outH*outW)",
                             runWgGuard64x64(2047));
    runWgGuard64x64(8);
}

int main() {
    UNITY_BEGIN();
    RUN_TEST(testConv2dForwardFloat32MatchesTorchOnEveryFixture);
    RUN_TEST(testConv2dForwardFloat32SameStride2DiffersFromExplicitOnEvenInput);
    RUN_TEST(testConv2dDxFloat32MatchesTorchOnEveryFixture);
    RUN_TEST(testConv2dWeightGradFloat32MatchesTorchOnEveryFixture);
    RUN_TEST(testConv2dBiasGradFloat32MatchesTorchOnEveryFixture);
    RUN_TEST(testConv2dForwardSymInt32PerTensorMatchesExactIntegerGold);
    RUN_TEST(testConv2dForwardSymInt32GroupedPerChannelMatchesGold);
    RUN_TEST(testConv2dForwardSymInt32GroupedPerInputWindowMatchesGold);
    RUN_TEST(testConv2dDxSymInt32PerTensorMatchesExactIntegerGold);
    RUN_TEST(testConv2dDxSymInt32GroupedPerChannelMatchesGold);
    RUN_TEST(testConv2dDxSymInt32GroupedPerInputWindowMatchesGold);
    RUN_TEST(testConv2dSymInt32GroupedWideOperandsMatchLegacyGold);
    RUN_TEST(testConv2dWeightGradSymInt32MatchesExactIntegerGold);
    RUN_TEST(testConv2dBiasGradSymInt32MatchesExactIntegerGold);
    RUN_TEST(testConv2dWgGuardCountsBothSpatialAxesInN);
    return UNITY_END();
}
