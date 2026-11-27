#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>

#include "Conv2dGradKernel.h"
#include "Conv2dKernel.h"
#include "QuantizationApi.h"
#include "StorageApi.h"
#include "Tensor.h"
#include "TensorApi.h"
#include "expected_conv2d_kernel.h"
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

int main() {
    UNITY_BEGIN();
    RUN_TEST(testConv2dForwardFloat32MatchesTorchOnEveryFixture);
    RUN_TEST(testConv2dForwardFloat32SameStride2DiffersFromExplicitOnEvenInput);
    RUN_TEST(testConv2dDxFloat32MatchesTorchOnEveryFixture);
    RUN_TEST(testConv2dWeightGradFloat32MatchesTorchOnEveryFixture);
    RUN_TEST(testConv2dBiasGradFloat32MatchesTorchOnEveryFixture);
    return UNITY_END();
}
