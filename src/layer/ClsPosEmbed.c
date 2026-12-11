#define SOURCE_FILE "CLS_POS_EMBED"

#include <stdlib.h>

#include "ArithmeticType.h"
#include "ClsPosEmbed.h"
#include "Common.h"
#include "ExecuteOp.h"
#include "Layer.h"
#include "LayerExec.h"
#include "LayerWireGuards.h"
#include "Scratch.h"
#include "Tensor.h"

static bool clsPosEmbedIsArithmetic(arithmeticType_t type) {
    return type == ARITH_FLOAT32 || type == ARITH_SYM_INT32 || type == ARITH_BFP;
}

void clsPosEmbedValidateConfig(const clsPosEmbedConfig_t *cfg, const char *who) {
    if (!clsPosEmbedIsArithmetic(cfg->forwardMath.type) ||
        !clsPosEmbedIsArithmetic(cfg->propLossMath.type)) {
        PRINT_ERROR("%s: forwardMath and propLossMath must be ARITH_FLOAT32, ARITH_SYM_INT32 or "
                    "ARITH_BFP (got %d, %d)",
                    who, (int)cfg->forwardMath.type, (int)cfg->propLossMath.type);
        exit(1);
    }
    const shape_t *cls = cfg->classToken->param->shape;
    const shape_t *pos = cfg->posEmbed->param->shape;
    if (cls->numberOfDimensions != 1 || pos->numberOfDimensions != 2) {
        PRINT_ERROR("%s: classToken must be [D] and posEmbed [T + 1, D] (got ranks %zu, %zu)", who,
                    cls->numberOfDimensions, pos->numberOfDimensions);
        exit(1);
    }
    if (pos->dimensions[1] != cls->dimensions[0]) {
        PRINT_ERROR("%s: posEmbed has %zu columns, expected the class token's %zu", who,
                    pos->dimensions[1], cls->dimensions[0]);
        exit(1);
    }
    if (pos->dimensions[0] < 2) {
        PRINT_ERROR("%s: posEmbed has %zu rows, expected numTokens + 1 >= 2", who,
                    pos->dimensions[0]);
        exit(1);
    }
}

/* OP(k) of each funnel op of this layer, for layerExecOpKey. Part of the
 * value contract: append, never renumber. */
enum {
    CLS_POS_EMBED_OP_FORWARD = 0,
    CLS_POS_EMBED_OP_CLS_GRAD = 1,
    CLS_POS_EMBED_OP_POS_GRAD = 2,
    CLS_POS_EMBED_OP_PROP_LOSS = 3,
};

/* ops = {x [N, D, T], classToken [D], posEmbed [T + 1, D]}. */
static void clsPosEmbedForwardKernel(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                                     const void *ctx, rngStream_t *rs) {
    (void)n;
    (void)auxOut;
    (void)ctx;
    (void)rs;
    const size_t *dims = ops[0]->shape->dimensions;
    size_t batch = dims[0], dim = dims[1], tokens = dims[2];
    const float *x = (const float *)ops[0]->data;
    const float *cls = (const float *)ops[1]->data;
    const float *pos = (const float *)ops[2]->data;
    float *y = (float *)rawOut->data;
    for (size_t b = 0; b < batch; b++) {
        const float *xb = x + b * dim * tokens;
        float *yb = y + b * (tokens + 1) * dim;
        for (size_t d = 0; d < dim; d++) {
            yb[d] = cls[d] + pos[d];
        }
        for (size_t t = 0; t < tokens; t++) {
            for (size_t d = 0; d < dim; d++) {
                yb[(t + 1) * dim + d] = xb[d * tokens + t] + pos[(t + 1) * dim + d];
            }
        }
    }
}

/* ops = {dy [N, T + 1, D]}; rawOut = classToken's grad shape [D]. */
static void clsPosEmbedClsGradKernel(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                                     const void *ctx, rngStream_t *rs) {
    (void)n;
    (void)auxOut;
    (void)ctx;
    (void)rs;
    const size_t *dims = ops[0]->shape->dimensions;
    size_t batch = dims[0], rowsTimesDim = dims[1] * dims[2], dim = dims[2];
    const float *dy = (const float *)ops[0]->data;
    float *g = (float *)rawOut->data;
    for (size_t d = 0; d < dim; d++) {
        g[d] = 0.0f;
    }
    for (size_t b = 0; b < batch; b++) {
        for (size_t d = 0; d < dim; d++) {
            g[d] += dy[b * rowsTimesDim + d];
        }
    }
}

/* ops = {dy [N, T + 1, D]}; rawOut = posEmbed's grad shape [T + 1, D]. */
static void clsPosEmbedPosGradKernel(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                                     const void *ctx, rngStream_t *rs) {
    (void)n;
    (void)auxOut;
    (void)ctx;
    (void)rs;
    const size_t *dims = ops[0]->shape->dimensions;
    size_t batch = dims[0], rowsTimesDim = dims[1] * dims[2];
    const float *dy = (const float *)ops[0]->data;
    float *g = (float *)rawOut->data;
    for (size_t k = 0; k < rowsTimesDim; k++) {
        g[k] = 0.0f;
    }
    for (size_t b = 0; b < batch; b++) {
        for (size_t k = 0; k < rowsTimesDim; k++) {
            g[k] += dy[b * rowsTimesDim + k];
        }
    }
}

/* ops = {dy [N, T + 1, D]}; rawOut = dx [N, D, T]: token rows 1..T transposed back. */
static void clsPosEmbedDxKernel(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                                const void *ctx, rngStream_t *rs) {
    (void)n;
    (void)auxOut;
    (void)ctx;
    (void)rs;
    const size_t *dims = ops[0]->shape->dimensions;
    size_t batch = dims[0], tokens = dims[1] - 1, dim = dims[2];
    const float *dy = (const float *)ops[0]->data;
    float *dx = (float *)rawOut->data;
    for (size_t b = 0; b < batch; b++) {
        const float *dyb = dy + b * (tokens + 1) * dim;
        float *dxb = dx + b * dim * tokens;
        for (size_t d = 0; d < dim; d++) {
            for (size_t t = 0; t < tokens; t++) {
                dxb[d * tokens + t] = dyb[(t + 1) * dim + d];
            }
        }
    }
}

/* FLOAT32 only: the SYM and BFP arms are absent, so executeOpDesc exits naming the op. */
static const opDesc_t clsPosEmbedForwardOp = {
    .name = "ClsPosEmbed forward",
    .arm = {[ARITH_FLOAT32] = {.fn = clsPosEmbedForwardKernel}},
    .stage = OP_STAGE_AT_ANCHOR,
};

static const opDesc_t clsPosEmbedClsGradOp = {
    .name = "ClsPosEmbed backward (classToken grad)",
    .arm = {[ARITH_FLOAT32] = {.fn = clsPosEmbedClsGradKernel}},
    .stage = OP_STAGE_AT_ANCHOR,
};

static const opDesc_t clsPosEmbedPosGradOp = {
    .name = "ClsPosEmbed backward (posEmbed grad)",
    .arm = {[ARITH_FLOAT32] = {.fn = clsPosEmbedPosGradKernel}},
    .stage = OP_STAGE_AT_ANCHOR,
};

static const opDesc_t clsPosEmbedPropLossOp = {
    .name = "ClsPosEmbed backward (propLoss)",
    .arm = {[ARITH_FLOAT32] = {.fn = clsPosEmbedDxKernel}},
    .stage = OP_STAGE_AT_ANCHOR,
};

void clsPosEmbedCalcOutputShape(layer_t *layer, shape_t *inputShape, shape_t *outputShape) {
    const clsPosEmbedConfig_t *cfg = layer->config->clsPosEmbed;
    const size_t *posDims = cfg->posEmbed->param->shape->dimensions;
    if (inputShape->numberOfDimensions != 3) {
        PRINT_ERROR("ClsPosEmbed expects a 3D input [batch, embedDim, numTokens], got %zuD",
                    inputShape->numberOfDimensions);
        exit(1);
    }
    size_t dim = inputShape->dimensions[1];
    size_t tokens = inputShape->dimensions[2];
    if (dim != posDims[1]) {
        PRINT_ERROR("ClsPosEmbed: the input has %zu channels, expected embedDim = %zu", dim,
                    posDims[1]);
        exit(1);
    }
    if (posDims[0] != tokens + 1) {
        PRINT_ERROR("ClsPosEmbed: posEmbed has %zu rows, expected numTokens + 1 = %zu", posDims[0],
                    tokens + 1);
        exit(1);
    }
    outputShape->numberOfDimensions = 3;
    outputShape->dimensions[0] = inputShape->dimensions[0];
    outputShape->dimensions[1] = tokens + 1;
    outputShape->dimensions[2] = dim;
    setOrderOfDimsForNewTensor(3, outputShape->orderOfDimensions);
}

static void clsPosEmbedForwardOps(layer_t *layer, tensor_t *input, tensor_t *output,
                                  const layerExec_t *exec) {
    const clsPosEmbedConfig_t *cfg = layer->config->clsPosEmbed;
    size_t outDims[3];
    size_t outOrder[3];
    shape_t outExpected = {.dimensions = outDims, .orderOfDimensions = outOrder};
    clsPosEmbedCalcOutputShape(layer, input->shape, &outExpected);
    layerRequireDenseWire(input, input->shape, "ClsPosEmbed forward", "input");
    layerRequireDenseWire(output, &outExpected, "ClsPosEmbed forward", "output");
    rngKey_t opKey;
    executeOpDesc(
        &clsPosEmbedForwardOp,
        &(opBind_t){
            .inputs = {input, cfg->classToken->param, cfg->posEmbed->param},
            .nInputs = 3,
            .arithmetic = cfg->forwardMath,
            .mode = OUT_WRITE,
            .key = layerExecOpKey(exec, RNG_TAG_FORWARD, CLS_POS_EMBED_OP_FORWARD, &opKey),
            .scratch = layerExecScratch(exec),
        },
        output);
}

void clsPosEmbedForward(layer_t *layer, tensor_t *input, tensor_t *output,
                        const layerExec_t *exec) {
    clsPosEmbedForwardOps(layer, input, output, exec);
}

static void clsPosEmbedBackwardOps(layer_t *layer, tensor_t *forwardInput, tensor_t *lossGrad,
                                   tensor_t *propLoss, const layerExec_t *exec) {
    (void)forwardInput;
    const clsPosEmbedConfig_t *cfg = layer->config->clsPosEmbed;
    const size_t *posDims = cfg->posEmbed->param->shape->dimensions;
    size_t batch = lossGrad->shape->dimensions[0];
    shape_t dyExpected = {.numberOfDimensions = 3,
                          .dimensions = (size_t[]){batch, posDims[0], posDims[1]},
                          .orderOfDimensions = (size_t[]){0, 1, 2}};
    layerRequireDenseWire(lossGrad, &dyExpected, "ClsPosEmbed backward", "loss");
    if (propLoss != NULL) {
        shape_t dxExpected = {.numberOfDimensions = 3,
                              .dimensions = (size_t[]){batch, posDims[1], posDims[0] - 1},
                              .orderOfDimensions = (size_t[]){0, 1, 2}};
        layerRequireDenseWire(propLoss, &dxExpected, "ClsPosEmbed backward", "propLoss");
    }
    rngKey_t opKey;
    if (!cfg->frozen) {
        executeOpDesc(
            &clsPosEmbedClsGradOp,
            &(opBind_t){
                .inputs = {lossGrad},
                .nInputs = 1,
                .arithmetic = cfg->propLossMath,
                .mode = OUT_ACC_DYNAMIC_RESCALE,
                .key = layerExecOpKey(exec, RNG_TAG_BACKWARD, CLS_POS_EMBED_OP_CLS_GRAD, &opKey),
                .scratch = layerExecScratch(exec),
            },
            cfg->classToken->grad);
        executeOpDesc(
            &clsPosEmbedPosGradOp,
            &(opBind_t){
                .inputs = {lossGrad},
                .nInputs = 1,
                .arithmetic = cfg->propLossMath,
                .mode = OUT_ACC_DYNAMIC_RESCALE,
                .key = layerExecOpKey(exec, RNG_TAG_BACKWARD, CLS_POS_EMBED_OP_POS_GRAD, &opKey),
                .scratch = layerExecScratch(exec),
            },
            cfg->posEmbed->grad);
    }
    if (propLoss != NULL) {
        executeOpDesc(
            &clsPosEmbedPropLossOp,
            &(opBind_t){
                .inputs = {lossGrad},
                .nInputs = 1,
                .arithmetic = cfg->propLossMath,
                .mode = OUT_WRITE,
                .key = layerExecOpKey(exec, RNG_TAG_BACKWARD, CLS_POS_EMBED_OP_PROP_LOSS, &opKey),
                .scratch = layerExecScratch(exec),
            },
            propLoss);
    }
}

void clsPosEmbedBackward(layer_t *layer, tensor_t *forwardInput, tensor_t *lossGrad,
                         tensor_t *propLoss, const layerExec_t *exec) {
    clsPosEmbedBackwardOps(layer, forwardInput, lossGrad, propLoss, exec);
}

size_t clsPosEmbedForwardScratchBytes(layer_t *layer, tensor_t *const *in, uint8_t k,
                                      tensor_t *out) {
    (void)k;
    const clsPosEmbedConfig_t *cfg = layer->config->clsPosEmbed;
    return executeOpDescScratchBytes(
        &clsPosEmbedForwardOp,
        &(opBind_t){
            .inputs = {in[0], cfg->classToken->param, cfg->posEmbed->param},
            .nInputs = 3,
            .arithmetic = cfg->forwardMath,
            .mode = OUT_WRITE,
        },
        out);
}

size_t clsPosEmbedBackwardScratchBytes(layer_t *layer, tensor_t *const *in, uint8_t k, tensor_t *dy,
                                       tensor_t *const *dx, const uint8_t *dxMode) {
    (void)in;
    (void)k;
    (void)dxMode;
    const clsPosEmbedConfig_t *cfg = layer->config->clsPosEmbed;
    size_t bytes = 0;
    if (!cfg->frozen) {
        const opBind_t gradBind = {
            .inputs = {dy},
            .nInputs = 1,
            .arithmetic = cfg->propLossMath,
            .mode = OUT_ACC_DYNAMIC_RESCALE,
        };
        bytes = odtScratchMax(
            executeOpDescScratchBytes(&clsPosEmbedClsGradOp, &gradBind, cfg->classToken->grad),
            executeOpDescScratchBytes(&clsPosEmbedPosGradOp, &gradBind, cfg->posEmbed->grad));
    }
    if (dx[0] != NULL) {
        bytes = odtScratchMax(bytes, executeOpDescScratchBytes(&clsPosEmbedPropLossOp,
                                                               &(opBind_t){
                                                                   .inputs = {dy},
                                                                   .nInputs = 1,
                                                                   .arithmetic = cfg->propLossMath,
                                                                   .mode = OUT_WRITE,
                                                               },
                                                               dx[0]));
    }
    return bytes;
}
