#define SOURCE_FILE "GELU"

#include <math.h>
#include <stdlib.h>

#include "ArithmeticType.h"
#include "Common.h"
#include "ExecuteOp.h"
#include "Gelu.h"
#include "Layer.h"
#include "LayerExec.h"
#include "Tensor.h"

static bool geluIsArithmetic(arithmeticType_t type) {
    return type == ARITH_FLOAT32 || type == ARITH_SYM_INT32 || type == ARITH_BFP;
}

void geluValidateConfig(const geluConfig_t *cfg, const char *who) {
    if (!geluIsArithmetic(cfg->forwardMath.type) || !geluIsArithmetic(cfg->propLossMath.type)) {
        PRINT_ERROR("%s: forwardMath and propLossMath must be ARITH_FLOAT32, ARITH_SYM_INT32 or "
                    "ARITH_BFP (got %d, %d)",
                    who, (int)cfg->forwardMath.type, (int)cfg->propLossMath.type);
        exit(1);
    }
}

/* OP(k) of each funnel op of this layer, for layerExecOpKey. Part of the
 * value contract: append, never renumber. */
enum {
    GELU_OP_FORWARD = 0,
    GELU_OP_PROP_LOSS = 1,
};

#define GELU_SQRT1_2 0.70710678118654752440f
/* 1 / sqrt(2 pi), the standard normal density at 0. */
#define GELU_INV_SQRT_2PI 0.39894228040143267794f

static void geluForwardKernel(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                              const void *ctx, rngStream_t *rs) {
    (void)n;
    (void)auxOut;
    (void)ctx;
    (void)rs;
    size_t count = calcNumberOfElementsByTensor(ops[0]);
    const float *x = (const float *)ops[0]->data;
    float *y = (float *)rawOut->data;
    for (size_t i = 0; i < count; i++) {
        y[i] = x[i] * 0.5f * (1.0f + erff(x[i] * GELU_SQRT1_2));
    }
}

/* ops = {x, dy}. Phi(x) = 0.5 (1 + erf(x / sqrt 2)), phi(x) = exp(-x^2 / 2) / sqrt(2 pi). */
static void geluBackwardKernel(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                               const void *ctx, rngStream_t *rs) {
    (void)n;
    (void)auxOut;
    (void)ctx;
    (void)rs;
    size_t count = calcNumberOfElementsByTensor(ops[0]);
    const float *x = (const float *)ops[0]->data;
    const float *dy = (const float *)ops[1]->data;
    float *dx = (float *)rawOut->data;
    for (size_t i = 0; i < count; i++) {
        float cdf = 0.5f * (1.0f + erff(x[i] * GELU_SQRT1_2));
        float pdf = GELU_INV_SQRT_2PI * expf(-0.5f * x[i] * x[i]);
        dx[i] = dy[i] * (cdf + x[i] * pdf);
    }
}

static void geluRequireCount(tensor_t *wire, size_t n, const char *where, const char *what) {
    size_t got = calcNumberOfElementsByTensor(wire);
    if (got != n) {
        PRINT_ERROR("%s: %s has %zu elements, the input %zu", where, what, got, n);
        exit(1);
    }
}

/* FLOAT32 only: the SYM and BFP arms are absent, so executeOpDesc exits naming the op. */
static const opDesc_t geluForwardOp = {
    .name = "Gelu forward",
    .arm = {[ARITH_FLOAT32] = {.fn = geluForwardKernel}},
    .stage = OP_STAGE_AT_ANCHOR,
    .writesInPlaceSafe = true,
};

static const opDesc_t geluPropLossOp = {
    .name = "Gelu backward (propLoss)",
    .arm = {[ARITH_FLOAT32] = {.fn = geluBackwardKernel}},
    .stage = OP_STAGE_AT_ANCHOR,
    .writesInPlaceSafe = true,
};

static void geluForwardOps(layer_t *layer, tensor_t *input, tensor_t *output,
                           const layerExec_t *exec) {
    const geluConfig_t *cfg = layer->config->gelu;
    geluRequireCount(output, calcNumberOfElementsByTensor(input), "Gelu forward", "output");
    rngKey_t opKey;
    executeOpDesc(&geluForwardOp,
                  &(opBind_t){
                      .inputs = {input},
                      .nInputs = 1,
                      .arithmetic = cfg->forwardMath,
                      .mode = OUT_WRITE,
                      .key = layerExecOpKey(exec, RNG_TAG_FORWARD, GELU_OP_FORWARD, &opKey),
                      .scratch = layerExecScratch(exec),
                  },
                  output);
}

void geluForward(layer_t *layer, tensor_t *input, tensor_t *output, const layerExec_t *exec) {
    geluForwardOps(layer, input, output, exec);
}

static void geluBackwardOps(layer_t *layer, tensor_t *forwardInput, tensor_t *lossGrad,
                            tensor_t *propLoss, const layerExec_t *exec) {
    const geluConfig_t *cfg = layer->config->gelu;
    size_t n = calcNumberOfElementsByTensor(forwardInput);
    geluRequireCount(lossGrad, n, "Gelu backward", "loss");
    geluRequireCount(propLoss, n, "Gelu backward", "propLoss");
    rngKey_t opKey;
    executeOpDesc(&geluPropLossOp,
                  &(opBind_t){
                      .inputs = {forwardInput, lossGrad},
                      .nInputs = 2,
                      .arithmetic = cfg->propLossMath,
                      .mode = OUT_WRITE,
                      .key = layerExecOpKey(exec, RNG_TAG_BACKWARD, GELU_OP_PROP_LOSS, &opKey),
                      .scratch = layerExecScratch(exec),
                  },
                  propLoss);
}

void geluBackward(layer_t *layer, tensor_t *forwardInput, tensor_t *lossGrad, tensor_t *propLoss,
                  const layerExec_t *exec) {
    geluBackwardOps(layer, forwardInput, lossGrad, propLoss, exec);
}

size_t geluForwardScratchBytes(layer_t *layer, tensor_t *const *in, uint8_t k, tensor_t *out) {
    (void)k;
    return executeOpDescScratchBytes(&geluForwardOp,
                                     &(opBind_t){
                                         .inputs = {in[0]},
                                         .nInputs = 1,
                                         .arithmetic = layer->config->gelu->forwardMath,
                                         .mode = OUT_WRITE,
                                     },
                                     out);
}

size_t geluBackwardScratchBytes(layer_t *layer, tensor_t *const *in, uint8_t k, tensor_t *dy,
                                tensor_t *const *dx, const uint8_t *dxMode) {
    (void)k;
    (void)dxMode;
    return executeOpDescScratchBytes(&geluPropLossOp,
                                     &(opBind_t){
                                         .inputs = {in[0], dy},
                                         .nInputs = 2,
                                         .arithmetic = layer->config->gelu->propLossMath,
                                         .mode = OUT_WRITE,
                                     },
                                     dx[0]);
}
