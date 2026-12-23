#define SOURCE_FILE "ODT_CONV1D_WEIGHT_NORM"

#include "Conv1dWeightNorm.h"

#include <math.h>

#include "Common.h"
#include "ExecuteOp.h"
#include "Tensor.h"

float conv1dWeightNormRowNorm(const float *row, size_t n) {
    float sum = 0.0f;
    for (size_t j = 0; j < n; j++) {
        sum += row[j] * row[j];
    }
    return sqrtf(sum);
}

static float rowDot(const float *a, const float *b, size_t n) {
    float sum = 0.0f;
    for (size_t j = 0; j < n; j++) {
        sum += a[j] * b[j];
    }
    return sum;
}

/* ops {v, g}; rawOut is w. */
static void weightKernelFloat(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                              const void *ctx, rngStream_t *rs) {
    (void)n;
    (void)auxOut;
    (void)ctx;
    (void)rs;
    const float *v = (const float *)ops[0]->data;
    const float *g = (const float *)ops[1]->data;
    float *w = (float *)rawOut->data;
    size_t rows = calcNumberOfElementsByTensor(ops[1]);
    size_t rowLen = calcNumberOfElementsByTensor(ops[0]) / rows;
    for (size_t o = 0; o < rows; o++) {
        const float *vo = v + o * rowLen;
        float scale = g[o] / conv1dWeightNormRowNorm(vo, rowLen);
        for (size_t j = 0; j < rowLen; j++) {
            w[o * rowLen + j] = vo[j] * scale;
        }
    }
}

/* ops {dW, v}; rawOut is the g-grad increment [rows]. */
static void gGradKernelFloat(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                             const void *ctx, rngStream_t *rs) {
    (void)n;
    (void)auxOut;
    (void)ctx;
    (void)rs;
    const float *dW = (const float *)ops[0]->data;
    const float *v = (const float *)ops[1]->data;
    float *dg = (float *)rawOut->data;
    size_t rows = calcNumberOfElementsByTensor(rawOut);
    size_t rowLen = calcNumberOfElementsByTensor(ops[1]) / rows;
    for (size_t o = 0; o < rows; o++) {
        const float *vo = v + o * rowLen;
        dg[o] = rowDot(dW + o * rowLen, vo, rowLen) / conv1dWeightNormRowNorm(vo, rowLen);
    }
}

/* ops {dW, v, g}; rawOut is the v-grad increment, v's shape. */
static void vGradKernelFloat(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                             const void *ctx, rngStream_t *rs) {
    (void)n;
    (void)auxOut;
    (void)ctx;
    (void)rs;
    const float *dW = (const float *)ops[0]->data;
    const float *v = (const float *)ops[1]->data;
    const float *g = (const float *)ops[2]->data;
    float *dv = (float *)rawOut->data;
    size_t rows = calcNumberOfElementsByTensor(ops[2]);
    size_t rowLen = calcNumberOfElementsByTensor(ops[1]) / rows;
    for (size_t o = 0; o < rows; o++) {
        const float *vo = v + o * rowLen;
        const float *dWo = dW + o * rowLen;
        float norm = conv1dWeightNormRowNorm(vo, rowLen);
        float a = g[o] / norm;
        float c = rowDot(dWo, vo, rowLen) / (norm * norm);
        for (size_t j = 0; j < rowLen; j++) {
            dv[o * rowLen + j] = a * (dWo[j] - c * vo[j]);
        }
    }
}

const opDesc_t conv1dWeightNormWeightOp = {
    .name = "Conv1d weight norm (w)",
    .arm = {[ARITH_FLOAT32] = {.fn = weightKernelFloat}},
    .stage = OP_STAGE_AT_ANCHOR,
};

const opDesc_t conv1dWeightNormGGradOp = {
    .name = "Conv1d weight norm (g grad)",
    .arm = {[ARITH_FLOAT32] = {.fn = gGradKernelFloat}},
    .stage = OP_STAGE_AT_ANCHOR,
};

const opDesc_t conv1dWeightNormVGradOp = {
    .name = "Conv1d weight norm (v grad)",
    .arm = {[ARITH_FLOAT32] = {.fn = vGradKernelFloat}},
    .stage = OP_STAGE_AT_ANCHOR,
};
