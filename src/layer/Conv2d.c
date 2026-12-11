#define SOURCE_FILE "ODT_CONV2D"

#include "Conv2d.h"

#include "Common.h"
#include "Conv2dGradKernel.h"
#include "Conv2dKernel.h"
#include "ExecuteOp.h"
#include "Layer.h"
#include "LayerExec.h"
#include "LayerWireGuards.h"
#include "Scratch.h"
#include "SlidingWindow2d.h"
#include "SymGroupedWeight.h"
#include "Tensor.h"

void conv2dValidateConfig(const conv2dConfig_t *cfg, const char *who) {
    const kernel2d_t *kernel = cfg->kernel;
    const size_t *weightDims = cfg->weights->param->shape->dimensions;
    if (kernel->h.stride == 0 || kernel->w.stride == 0) {
        PRINT_ERROR("%s: stride (h %zu, w %zu) must be >= 1", who, kernel->h.stride,
                    kernel->w.stride);
        exit(1);
    }
    if (kernel->h.paddingType == CAUSAL || kernel->w.paddingType == CAUSAL) {
        PRINT_ERROR("%s: CAUSAL padding is Conv1d only", who);
        exit(1);
    }
    if (kernel->h.dilation != 1 || kernel->w.dilation != 1) {
        PRINT_ERROR("%s: dilation (h %zu, w %zu) must be 1", who, kernel->h.dilation,
                    kernel->w.dilation);
        exit(1);
    }
    if (cfg->groups == 0) {
        PRINT_ERROR("%s: groups must be >= 1", who);
        exit(1);
    }
    if (weightDims[0] % cfg->groups != 0) {
        PRINT_ERROR("%s: outChannels (%zu) must be divisible by groups (%zu)", who, weightDims[0],
                    cfg->groups);
        exit(1);
    }
    if (kernel->h.size != weightDims[2] || kernel->w.size != weightDims[3]) {
        PRINT_ERROR("%s: kernel size (h %zu, w %zu) must equal the weight's (kH %zu, kW %zu)", who,
                    kernel->h.size, kernel->w.size, weightDims[2], weightDims[3]);
        exit(1);
    }
    if (cfg->bias != NULL && calcNumberOfElementsByTensor(cfg->bias->param) != weightDims[0]) {
        PRINT_ERROR("%s: bias length (%zu) must equal outChannels (%zu)", who,
                    calcNumberOfElementsByTensor(cfg->bias->param), weightDims[0]);
        exit(1);
    }
}

void initConv2dConfigWithWeightsAndBias(conv2dConfig_t *cfg, kernel2d_t *kernel,
                                        parameter_t *weights, parameter_t *bias, size_t groups,
                                        quantization_t *forwardQ, quantization_t *weightGradQ,
                                        quantization_t *biasGradQ, quantization_t *propLossQ) {
    cfg->kernel = kernel;
    cfg->weights = weights;
    cfg->bias = bias;
    cfg->groups = groups;
    cfg->forwardMath = arithmeticFromQuantizationOrDefault(forwardQ);
    cfg->weightGradMath = arithmeticFromQuantizationOrDefault(weightGradQ);
    cfg->biasGradMath = arithmeticFromQuantizationOrDefault(biasGradQ);
    cfg->propLossMath = arithmeticFromQuantizationOrDefault(propLossQ);
    cfg->outputQ = forwardQ;
    cfg->propLossQ = propLossQ;
    cfg->ownsQuantizations = false;
    cfg->weightGradAccMode = OUT_ACC_DYNAMIC_RESCALE;
    cfg->biasGradAccMode = OUT_ACC_DYNAMIC_RESCALE;
    cfg->frozen = false;
    conv2dValidateConfig(cfg, "Conv2d");
}

/* The forward and dx ctx: the geometry plus, for a grouped SYM/ASYM weight,
 * the stored weight's group metadata, which executeOp's unpacked scratch does
 * not keep. The F and S arms of the forward and dx carry groupedOperand = 2
 * (the weight is inputs[1]), FLOAT32 included: the funnel's group-aware
 * dequantization is gated on that field. dx reads the weight in its stored
 * layout, so the same groups apply. */
typedef struct conv2dForwardCtx {
    const conv2dConfig_t *cfg;
    const symGroupedWeight_t *groupedWeight; /* NULL unless grouped SYM or ASYM (then STACK
                                                storage of the frame, symGroupedWeightOrNull) */
} conv2dForwardCtx_t;

/* Forward operands are {input, weights} or {input, weights, bias}; a missing
 * bias is omitted, not NULL-padded. */
static void forwardKernelFloat(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                               const void *ctx, rngStream_t *rs) {
    (void)auxOut;
    (void)rs;
    const conv2dConfig_t *cfg = ((const conv2dForwardCtx_t *)ctx)->cfg;
    tensor_t *bias = (n > 2) ? ops[2] : NULL;
    conv2dKernelFloat32(ops[0], ops[1], bias, cfg->kernel, cfg->groups, rawOut);
}

static void forwardKernelSym(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                             const void *ctx, rngStream_t *rs) {
    (void)auxOut;
    const conv2dForwardCtx_t *fctx = ctx;
    const conv2dConfig_t *cfg = fctx->cfg;
    tensor_t *bias = (n > 2) ? ops[2] : NULL;
    if (fctx->groupedWeight != NULL) {
        conv2dKernelSymInt32Grouped(ops[0], ops[1], bias, cfg->kernel, cfg->groups, rawOut,
                                    fctx->groupedWeight, rs);
    } else {
        conv2dKernelSymInt32(ops[0], ops[1], bias, cfg->kernel, cfg->groups, rawOut, rs);
    }
}

/* BFP operands arrive unpacked and carry their own block metadata, so only the
 * geometry comes from ctx (groupedWeight is NULL for BFP weights). rawOut is
 * the BFP_RAW the forward opts into (the arm's rawOut); the OUT_WRITE
 * epilogue re-blocks or dequantizes it. */
static void forwardKernelBfpRaw(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                                const void *ctx, rngStream_t *rs) {
    (void)auxOut;
    (void)rs; /* SR belongs to the re-block, never to the fold */
    const conv2dConfig_t *cfg = ((const conv2dForwardCtx_t *)ctx)->cfg;
    tensor_t *bias = (n > 2) ? ops[2] : NULL;
    conv2dKernelBfpRaw(ops[0], ops[1], bias, cfg->kernel, cfg->groups, rawOut);
}

static const opDesc_t conv2dForwardOp = {
    .name = "Conv2d forward",
    .arm = {[ARITH_FLOAT32] = {.fn = forwardKernelFloat, .groupedOperand = 2},
            [ARITH_SYM_INT32] = {.fn = forwardKernelSym, .groupedOperand = 2},
            [ARITH_BFP] = {.fn = forwardKernelBfpRaw, .rawOut = BFP_RAW_FORWARD}},
    .stage = OP_STAGE_AT_ANCHOR,
};

/* The width anchor of every ARITH_BFP op: FLOAT32-stored operands are staged
 * per tensor at the BFP-stored weight's widths (docs/conventions/arithmetic-bfp.md
 * section 5.4). Exits on any other weight storage. */
static const bfpQConfig_t *conv2dBfpStage(const tensor_t *weightTensor, const char *what) {
    if (weightTensor->quantization->type != BFP) {
        PRINT_ERROR("%s requires BFP-stored weights (FLOAT32-init + requantizeTensorInPlace, see "
                    "docs/conventions/arithmetic-bfp.md); got dtype %d",
                    what, (int)weightTensor->quantization->type);
        exit(1);
    }
    return weightTensor->quantization->qConfig;
}

/* OP(k) of each funnel op of this layer, for layerExecOpKey. Part of the
 * value contract: append, never renumber. Conv1d's numbers, so op keys and SR
 * draws coincide at H = 1. */
enum {
    CONV2D_OP_FORWARD = 0,
    CONV2D_OP_WEIGHT_GRAD = 1,
    CONV2D_OP_BIAS_GRAD = 2,
    CONV2D_OP_PROP_LOSS = 3,
};

static void conv2dForwardOps(layer_t *layer, tensor_t *input, tensor_t *output,
                             const layerExec_t *exec) {
    rngKey_t opKey;
    conv2dConfig_t *cfg = layer->config->conv2d;
    tensor_t *weightTensor = cfg->weights->param;
    tensor_t *biasTensor = cfg->bias ? cfg->bias->param : NULL;

    symQConfig_t asymWeightView; /* lifetime: this frame (SymGroupedWeight.h view doc) */
    symGroupedWeight_t groupedWeightCtx;
    const symGroupedWeight_t *groupedWeight =
        symGroupedWeightOrNull(weightTensor, &asymWeightView, &groupedWeightCtx);
    conv2dForwardCtx_t fctx = {.cfg = cfg, .groupedWeight = groupedWeight};

    size_t outDims[4];
    size_t outOrder[4];
    shape_t outExpected = {.dimensions = outDims, .orderOfDimensions = outOrder};
    conv2dCalcOutputShape(layer, input->shape, &outExpected);
    layerRequireDenseWire(output, &outExpected, "Conv2d forward", "output");

    executeOpDesc(&conv2dForwardOp,
                  &(opBind_t){
                      .inputs = {input, weightTensor, biasTensor},
                      .nInputs = biasTensor != NULL ? 3 : 2,
                      .arithmetic = cfg->forwardMath,
                      .mode = OUT_WRITE,
                      .bfpAnchor = cfg->forwardMath.type == ARITH_BFP
                                       ? conv2dBfpStage(weightTensor, "Conv2d: ARITH_BFP forward")
                                       : NULL,
                      .ctx = &fctx,
                      .key = layerExecOpKey(exec, RNG_TAG_FORWARD, CONV2D_OP_FORWARD, &opKey),
                      .scratch = layerExecScratch(exec),
                  },
                  output);
}

void conv2dForward(layer_t *layer, tensor_t *input, tensor_t *output, const layerExec_t *exec) {
    conv2dForwardOps(layer, input, output, exec);
}

/* Gradient adapters take ctx = conv2dConfig_t*, dx adapters the
 * conv2dForwardCtx_t. The kernels overwrite rawOut; the accumulate into the
 * grad happens in the executeOp epilogue under the layer's accumulate modes
 * (SYM: the weight grad at s_in*s_loss, dynamic rescale; the bias grad at the
 * loss scale, refolded by the fixed-scale epilogue). */
static void weightGradKernelFloat(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                                  const void *ctx, rngStream_t *rs) {
    (void)n;
    (void)auxOut;
    (void)rs;
    const conv2dConfig_t *cfg = ctx;
    conv2dWeightGradKernelFloat32(ops[0], ops[1], cfg->kernel, cfg->groups, rawOut);
}

static void weightGradKernelSym(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                                const void *ctx, rngStream_t *rs) {
    (void)n;
    (void)auxOut;
    (void)rs;
    const conv2dConfig_t *cfg = ctx;
    conv2dWeightGradKernelSymInt32(ops[0], ops[1], cfg->kernel, cfg->groups, rawOut);
}

static void biasGradKernelSym(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                              const void *ctx, rngStream_t *rs) {
    (void)n;
    (void)auxOut;
    (void)ctx;
    (void)rs;
    conv2dBiasGradKernelSymInt32(ops[0], rawOut);
}

static void biasGradKernelFloat(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                                const void *ctx, rngStream_t *rs) {
    (void)n;
    (void)auxOut;
    (void)ctx;
    (void)rs;
    conv2dBiasGradKernelFloat32(ops[0], rawOut);
}

static void propLossKernelFloat(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                                const void *ctx, rngStream_t *rs) {
    (void)n;
    (void)auxOut;
    (void)rs;
    const conv2dConfig_t *cfg = ((const conv2dForwardCtx_t *)ctx)->cfg;
    conv2dDxKernelFloat32(ops[0], ops[1], cfg->kernel, cfg->groups, rawOut);
}

static void propLossKernelSym(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                              const void *ctx, rngStream_t *rs) {
    (void)n;
    (void)auxOut;
    const conv2dForwardCtx_t *fctx = ctx;
    const conv2dConfig_t *cfg = fctx->cfg;
    if (fctx->groupedWeight != NULL) {
        conv2dDxKernelSymInt32Grouped(ops[0], ops[1], cfg->kernel, cfg->groups, rawOut,
                                      fctx->groupedWeight, rs);
    } else {
        conv2dDxKernelSymInt32(ops[0], ops[1], cfg->kernel, cfg->groups, rawOut, rs);
    }
}

/* BFP gradients: the integer scatter into the FLOAT32 raw (FLOAT32 grads, or
 * BFP grads under the fixed grid) or, for BFP grads under DYNAMIC_RESCALE, the
 * BFP_RAW the funnel's integer engine accumulates (BFP_RAW_BACKWARD_ACC). */
static void weightGradKernelBfp(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                                const void *ctx, rngStream_t *rs) {
    (void)n;
    (void)auxOut;
    (void)rs;
    const conv2dConfig_t *cfg = ctx;
    conv2dWeightGradKernelBfp(ops[0], ops[1], cfg->kernel, cfg->groups, rawOut);
}

static void weightGradKernelBfpRaw(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                                   const void *ctx, rngStream_t *rs) {
    (void)n;
    (void)auxOut;
    (void)rs;
    const conv2dConfig_t *cfg = ctx;
    conv2dWeightGradKernelBfpRaw(ops[0], ops[1], cfg->kernel, cfg->groups, rawOut);
}

static void biasGradKernelBfp(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                              const void *ctx, rngStream_t *rs) {
    (void)n;
    (void)auxOut;
    (void)ctx;
    (void)rs;
    conv2dBiasGradKernelBfp(ops[0], rawOut);
}

static void biasGradKernelBfpRaw(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                                 const void *ctx, rngStream_t *rs) {
    (void)n;
    (void)auxOut;
    (void)ctx;
    (void)rs;
    conv2dBiasGradKernelBfpRaw(ops[0], rawOut);
}

static const opDesc_t conv2dWeightGradOp = {
    .name = "Conv2d backward (weightGrad)",
    .arm = {[ARITH_FLOAT32] = {.fn = weightGradKernelFloat},
            [ARITH_SYM_INT32] = {.fn = weightGradKernelSym},
            [ARITH_BFP] = {.fn = weightGradKernelBfp, .fnRawAcc = weightGradKernelBfpRaw}},
    .stage = OP_STAGE_AT_ANCHOR,
};

static const opDesc_t conv2dBiasGradOp = {
    .name = "Conv2d backward (biasGrad)",
    .arm = {[ARITH_FLOAT32] = {.fn = biasGradKernelFloat},
            [ARITH_SYM_INT32] = {.fn = biasGradKernelSym},
            [ARITH_BFP] = {.fn = biasGradKernelBfp, .fnRawAcc = biasGradKernelBfpRaw}},
    .stage = OP_STAGE_AT_ANCHOR,
};

/* dx on the integer scatter into the BFP_RAW (groupedWeight is NULL for BFP
 * weights). */
static void propLossKernelBfp(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                              const void *ctx, rngStream_t *rs) {
    (void)n;
    (void)auxOut;
    (void)rs;
    const conv2dConfig_t *cfg = ((const conv2dForwardCtx_t *)ctx)->cfg;
    conv2dDxKernelBfpRaw(ops[0], ops[1], cfg->kernel, cfg->groups, rawOut);
}

/* BFP dx is integer end to end: the epilogue re-blocks the BFP_RAW into the dx
 * wire by the op's mode (arithmetic-bfp.md section 14). */
static const opDesc_t conv2dPropLossOp = {
    .name = "Conv2d backward (propLoss)",
    .arm = {[ARITH_FLOAT32] = {.fn = propLossKernelFloat, .groupedOperand = 2},
            [ARITH_SYM_INT32] = {.fn = propLossKernelSym, .groupedOperand = 2},
            [ARITH_BFP] = {.fn = propLossKernelBfp, .rawOut = BFP_RAW_BACKWARD_DX}},
    .stage = OP_STAGE_AT_ANCHOR,
};

static void conv2dBackwardOps(layer_t *layer, tensor_t *forwardInput, tensor_t *lossGrad,
                              tensor_t *propLoss, const layerExec_t *exec) {
    rngKey_t opKey;
    conv2dConfig_t *cfg = layer->config->conv2d;
    tensor_t *weightTensor = cfg->weights->param;

    size_t lossDims[4];
    size_t lossOrder[4];
    shape_t lossExpected = {.dimensions = lossDims, .orderOfDimensions = lossOrder};
    conv2dCalcOutputShape(layer, forwardInput->shape, &lossExpected);
    layerRequireDenseWire(lossGrad, &lossExpected, "Conv2d backward", "loss");
    if (propLoss != NULL) {
        size_t inOrder[4] = {0, 1, 2, 3};
        shape_t inExpected = {.numberOfDimensions = 4,
                              .dimensions = forwardInput->shape->dimensions,
                              .orderOfDimensions = inOrder};
        layerRequireDenseWire(propLoss, &inExpected, "Conv2d backward", "propLoss");
    }

    if (!cfg->frozen) {
        executeOpDesc(
            &conv2dWeightGradOp,
            &(opBind_t){
                .inputs = {forwardInput, lossGrad},
                .nInputs = 2,
                .arithmetic = cfg->weightGradMath,
                .mode = cfg->weightGradAccMode,
                .bfpAnchor =
                    cfg->weightGradMath.type == ARITH_BFP
                        ? conv2dBfpStage(weightTensor, "Conv2d backward: ARITH_BFP weightGrad")
                        : NULL,
                .ctx = cfg,
                .key = layerExecOpKey(exec, RNG_TAG_BACKWARD, CONV2D_OP_WEIGHT_GRAD, &opKey),
                .scratch = layerExecScratch(exec),
            },
            cfg->weights->grad);

        if (cfg->bias != NULL) {
            executeOpDesc(
                &conv2dBiasGradOp,
                &(opBind_t){
                    .inputs = {lossGrad},
                    .nInputs = 1,
                    .arithmetic = cfg->biasGradMath,
                    .mode = cfg->biasGradAccMode,
                    .bfpAnchor =
                        cfg->biasGradMath.type == ARITH_BFP
                            ? conv2dBfpStage(weightTensor, "Conv2d backward: ARITH_BFP biasGrad")
                            : NULL,
                    .ctx = cfg,
                    .key = layerExecOpKey(exec, RNG_TAG_BACKWARD, CONV2D_OP_BIAS_GRAD, &opKey),
                    .scratch = layerExecScratch(exec),
                },
                cfg->bias->grad);
        }
    }

    if (propLoss != NULL) {
        /* Same grouped-weight wiring as conv2dForwardOps. */
        symQConfig_t asymWeightView; /* lifetime: this frame (SymGroupedWeight.h view doc) */
        symGroupedWeight_t groupedWeightCtx;
        const symGroupedWeight_t *groupedWeight =
            symGroupedWeightOrNull(weightTensor, &asymWeightView, &groupedWeightCtx);
        conv2dForwardCtx_t fctx = {.cfg = cfg, .groupedWeight = groupedWeight};

        executeOpDesc(
            &conv2dPropLossOp,
            &(opBind_t){
                .inputs = {lossGrad, weightTensor},
                .nInputs = 2,
                .arithmetic = cfg->propLossMath,
                .mode = OUT_WRITE,
                .bfpAnchor =
                    cfg->propLossMath.type == ARITH_BFP
                        ? conv2dBfpStage(weightTensor, "Conv2d backward: ARITH_BFP propLoss")
                        : NULL,
                .ctx = &fctx,
                .key = layerExecOpKey(exec, RNG_TAG_BACKWARD, CONV2D_OP_PROP_LOSS, &opKey),
                .scratch = layerExecScratch(exec),
            },
            propLoss);
    }
}

void conv2dBackward(layer_t *layer, tensor_t *forwardInput, tensor_t *lossGrad, tensor_t *propLoss,
                    const layerExec_t *exec) {
    conv2dBackwardOps(layer, forwardInput, lossGrad, propLoss, exec);
}

/* The width anchor of the binds below. The funnel reads it only under ARITH_BFP, where the walk
 * requires BFP-stored weights, so it equals the walk's anchor for every op that runs. ctx is left
 * out: the funnel reads it only through an arm's kernelScratch, and these arms have none. */
static const bfpQConfig_t *conv2dSizingAnchor(const tensor_t *weights) {
    return weights->quantization->type == BFP ? weights->quantization->qConfig : NULL;
}

size_t conv2dForwardScratchBytes(layer_t *layer, tensor_t *const *in, uint8_t k, tensor_t *out) {
    (void)k;
    const conv2dConfig_t *cfg = layer->config->conv2d;
    tensor_t *weights = cfg->weights->param;
    tensor_t *bias = cfg->bias != NULL ? cfg->bias->param : NULL;
    return executeOpDescScratchBytes(&conv2dForwardOp,
                                     &(opBind_t){
                                         .inputs = {in[0], weights, bias},
                                         .nInputs = bias != NULL ? 3 : 2,
                                         .arithmetic = cfg->forwardMath,
                                         .mode = OUT_WRITE,
                                         .bfpAnchor = conv2dSizingAnchor(weights),
                                     },
                                     out);
}

size_t conv2dBackwardScratchBytes(layer_t *layer, tensor_t *const *in, uint8_t k, tensor_t *dy,
                                  tensor_t *const *dx, const uint8_t *dxMode) {
    (void)k;
    (void)dxMode;
    const conv2dConfig_t *cfg = layer->config->conv2d;
    tensor_t *weights = cfg->weights->param;
    const bfpQConfig_t *bfpAnchor = conv2dSizingAnchor(weights);
    size_t bytes = 0;
    if (!cfg->frozen) {
        bytes = executeOpDescScratchBytes(&conv2dWeightGradOp,
                                          &(opBind_t){
                                              .inputs = {in[0], dy},
                                              .nInputs = 2,
                                              .arithmetic = cfg->weightGradMath,
                                              .mode = cfg->weightGradAccMode,
                                              .bfpAnchor = bfpAnchor,
                                          },
                                          cfg->weights->grad);
        if (cfg->bias != NULL) {
            bytes =
                odtScratchMax(bytes, executeOpDescScratchBytes(&conv2dBiasGradOp,
                                                               &(opBind_t){
                                                                   .inputs = {dy},
                                                                   .nInputs = 1,
                                                                   .arithmetic = cfg->biasGradMath,
                                                                   .mode = cfg->biasGradAccMode,
                                                                   .bfpAnchor = bfpAnchor,
                                                               },
                                                               cfg->bias->grad));
        }
    }
    if (dx[0] != NULL) {
        bytes = odtScratchMax(bytes, executeOpDescScratchBytes(&conv2dPropLossOp,
                                                               &(opBind_t){
                                                                   .inputs = {dy, weights},
                                                                   .nInputs = 2,
                                                                   .arithmetic = cfg->propLossMath,
                                                                   .mode = OUT_WRITE,
                                                                   .bfpAnchor = bfpAnchor,
                                                               },
                                                               dx[0]));
    }
    return bytes;
}

void conv2dCalcOutputShape(layer_t *layer, shape_t *inputShape, shape_t *outputShape) {
    if (inputShape->numberOfDimensions != 4) {
        PRINT_ERROR("Conv2d expects 4D input [batch, channel, height, width], got %zuD",
                    inputShape->numberOfDimensions);
        exit(1);
    }

    conv2dConfig_t *cfg = layer->config->conv2d;
    size_t inChannels = inputShape->dimensions[1];
    size_t weightInChannels = cfg->weights->param->shape->dimensions[1] * cfg->groups;
    if (inChannels != weightInChannels) {
        PRINT_ERROR("Conv2d: input channels (%zu) must equal weight in-channels-per-group * "
                    "groups (%zu)",
                    inChannels, weightInChannels);
        exit(1);
    }

    windowGeometry2d_t geom =
        windowGeometry2dCalc(inputShape->dimensions[2], inputShape->dimensions[3], cfg->kernel);

    outputShape->dimensions[0] = inputShape->dimensions[0];
    outputShape->dimensions[1] = cfg->weights->param->shape->dimensions[0];
    outputShape->dimensions[2] = geom.h.outputLength;
    outputShape->dimensions[3] = geom.w.outputLength;
    outputShape->numberOfDimensions = 4;
    setOrderOfDimsForNewTensor(4, outputShape->orderOfDimensions);
}
