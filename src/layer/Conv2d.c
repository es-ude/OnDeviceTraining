#define SOURCE_FILE "ODT_CONV2D"

#include "Conv2d.h"

#include "Common.h"
#include "Conv2dGradKernel.h"
#include "Conv2dKernel.h"
#include "ExecuteOp.h"
#include "Layer.h"
#include "LayerExec.h"
#include "LayerWireGuards.h"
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
    cfg->biasGradAccMode = OUT_ACC_FIXED_SCALE;
    cfg->frozen = false;
    conv2dValidateConfig(cfg, "Conv2d");
}

/* The forward and dx ctx: the geometry plus, for a grouped SYM/ASYM weight,
 * the stored weight's group metadata, which executeOp's unpacked scratch does
 * not keep. Pair a non-NULL groupedWeight with groupedSymOperandPos = 2 (the
 * weight is inputs[1]) on every arm, FLOAT32 included: the funnel's
 * group-aware dequantization is gated on that field. dx reads the weight in
 * its stored layout, so the same groups apply. */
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
 * the BFP_RAW the forward opts into (opSpec_t.bfpRawOut); the OUT_WRITE
 * epilogue re-blocks or dequantizes it. */
static void forwardKernelBfpRaw(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                                const void *ctx, rngStream_t *rs) {
    (void)auxOut;
    (void)rs; /* SR belongs to the re-block, never to the fold */
    const conv2dConfig_t *cfg = ((const conv2dForwardCtx_t *)ctx)->cfg;
    tensor_t *bias = (n > 2) ? ops[2] : NULL;
    conv2dKernelBfpRaw(ops[0], ops[1], bias, cfg->kernel, cfg->groups, rawOut);
}

/* The width anchor of every ARITH_BFP op: FLOAT32-stored operands are staged
 * per tensor at the BFP-stored weight's widths (docs/conventions/arithmetic-bfp.md
 * section 5.4). Exits on any other weight storage. */
static bfpQConfig_t conv2dBfpStage(const tensor_t *weightTensor, roundingMode_t mode,
                                   const char *what) {
    if (weightTensor->quantization->type != BFP) {
        PRINT_ERROR("%s requires BFP-stored weights (FLOAT32-init + requantizeTensorInPlace, see "
                    "docs/conventions/arithmetic-bfp.md); got dtype %d",
                    what, (int)weightTensor->quantization->type);
        exit(1);
    }
    const bfpQConfig_t *wQC = weightTensor->quantization->qConfig;
    return (bfpQConfig_t){.exponents = NULL,
                          .numGroups = 1,
                          .groupSize = 0,
                          .roundingMode = mode,
                          .mantissaBits = wQC->mantissaBits,
                          .exponentBits = wQC->exponentBits};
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

void conv2dForward(layer_t *layer, tensor_t *input, tensor_t *output, const layerExec_t *exec) {
    rngKey_t opKey;
    conv2dConfig_t *cfg = layer->config->conv2d;
    tensor_t *weightTensor = cfg->weights->param;
    tensor_t *biasTensor = cfg->bias ? cfg->bias->param : NULL;

    symQConfig_t asymWeightView; /* lifetime: this frame (SymGroupedWeight.h view doc) */
    symGroupedWeight_t groupedWeightCtx;
    const symGroupedWeight_t *groupedWeight =
        symGroupedWeightOrNull(weightTensor, &asymWeightView, &groupedWeightCtx);
    bool grouped = groupedWeight != NULL;
    conv2dForwardCtx_t fctx = {.cfg = cfg, .groupedWeight = groupedWeight};

    size_t outDims[4];
    size_t outOrder[4];
    shape_t outExpected = {.dimensions = outDims, .orderOfDimensions = outOrder};
    conv2dCalcOutputShape(layer, input->shape, &outExpected);
    layerRequireDenseWire(output, &outExpected, "Conv2d forward", "output");

    switch (cfg->forwardMath.type) {
    case ARITH_FLOAT32:
    case ARITH_SYM_INT32:
        executeOp(
            &(opSpec_t){
                .kernel =
                    cfg->forwardMath.type == ARITH_FLOAT32 ? forwardKernelFloat : forwardKernelSym,
                .ctx = &fctx,
                .inputs = biasTensor != NULL ? (tensor_t *[]){input, weightTensor, biasTensor}
                                             : (tensor_t *[]){input, weightTensor},
                .nInputs = biasTensor != NULL ? 3 : 2,
                .arithmetic = cfg->forwardMath,
                .key = layerExecOpKey(exec, RNG_TAG_FORWARD, CONV2D_OP_FORWARD, &opKey),
                .mode = OUT_WRITE,
                .groupedSymOperandPos = grouped ? 2 : 0,
            },
            output);
        break;
    case ARITH_BFP: {
        bfpQConfig_t stage = conv2dBfpStage(weightTensor, cfg->forwardMath.roundingMode,
                                            "Conv2d: ARITH_BFP forward");
        executeOp(
            &(opSpec_t){
                .kernel = forwardKernelBfpRaw,
                .ctx = &fctx,
                .inputs = biasTensor != NULL ? (tensor_t *[]){input, weightTensor, biasTensor}
                                             : (tensor_t *[]){input, weightTensor},
                .nInputs = biasTensor != NULL ? 3 : 2,
                .arithmetic = cfg->forwardMath,
                .key = layerExecOpKey(exec, RNG_TAG_FORWARD, CONV2D_OP_FORWARD, &opKey),
                .mode = OUT_WRITE,
                .bfpStage = {input->quantization->type == FLOAT32 ? &stage : NULL, NULL,
                             (biasTensor != NULL && biasTensor->quantization->type == FLOAT32)
                                 ? &stage
                                 : NULL},
                .bfpRawOut = BFP_RAW_FORWARD,
            },
            output);
        break;
    }
    default:
        PRINT_ERROR("Conv2d forward: arithmetic not implemented");
        exit(1);
    }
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

void conv2dBackward(layer_t *layer, tensor_t *forwardInput, tensor_t *lossGrad, tensor_t *propLoss,
                    const layerExec_t *exec) {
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
        switch (cfg->weightGradMath.type) {
        case ARITH_FLOAT32:
        case ARITH_SYM_INT32:
            executeOp(
                &(opSpec_t){
                    .kernel = cfg->weightGradMath.type == ARITH_FLOAT32 ? weightGradKernelFloat
                                                                        : weightGradKernelSym,
                    .ctx = cfg,
                    .inputs = (tensor_t *[]){forwardInput, lossGrad},
                    .nInputs = 2,
                    .arithmetic = cfg->weightGradMath,
                    .key = layerExecOpKey(exec, RNG_TAG_BACKWARD, CONV2D_OP_WEIGHT_GRAD, &opKey),
                    .mode = cfg->weightGradAccMode,
                },
                cfg->weights->grad);
            break;
        case ARITH_BFP: {
            bfpQConfig_t stage = conv2dBfpStage(weightTensor, cfg->weightGradMath.roundingMode,
                                                "Conv2d backward: ARITH_BFP weightGrad");
            /* BFP grad storage under DYNAMIC_RESCALE: integer end to end. */
            bool intAcc = cfg->weights->grad->quantization->type == BFP &&
                          cfg->weightGradAccMode == OUT_ACC_DYNAMIC_RESCALE;
            executeOp(
                &(opSpec_t){
                    .kernel = intAcc ? weightGradKernelBfpRaw : weightGradKernelBfp,
                    .ctx = cfg,
                    .inputs = (tensor_t *[]){forwardInput, lossGrad},
                    .nInputs = 2,
                    .arithmetic = cfg->weightGradMath,
                    .key = layerExecOpKey(exec, RNG_TAG_BACKWARD, CONV2D_OP_WEIGHT_GRAD, &opKey),
                    .mode = cfg->weightGradAccMode,
                    .bfpStage = {forwardInput->quantization->type == FLOAT32 ? &stage : NULL,
                                 lossGrad->quantization->type == FLOAT32 ? &stage : NULL, NULL},
                    .bfpRawOut = intAcc ? BFP_RAW_BACKWARD_ACC : BFP_RAW_NONE,
                },
                cfg->weights->grad);
            break;
        }
        default:
            PRINT_ERROR("Conv2d backward (weightGrad): arithmetic not implemented");
            exit(1);
        }

        if (cfg->bias != NULL) {
            switch (cfg->biasGradMath.type) {
            case ARITH_FLOAT32:
            case ARITH_SYM_INT32:
                executeOp(
                    &(opSpec_t){
                        .kernel = cfg->biasGradMath.type == ARITH_FLOAT32 ? biasGradKernelFloat
                                                                          : biasGradKernelSym,
                        .ctx = cfg,
                        .inputs = (tensor_t *[]){lossGrad},
                        .nInputs = 1,
                        .arithmetic = cfg->biasGradMath,
                        .key = layerExecOpKey(exec, RNG_TAG_BACKWARD, CONV2D_OP_BIAS_GRAD, &opKey),
                        .mode = cfg->biasGradAccMode,
                    },
                    cfg->bias->grad);
                break;
            case ARITH_BFP: {
                bfpQConfig_t stage = conv2dBfpStage(weightTensor, cfg->biasGradMath.roundingMode,
                                                    "Conv2d backward: ARITH_BFP biasGrad");
                bool intAcc = cfg->bias->grad->quantization->type == BFP &&
                              cfg->biasGradAccMode == OUT_ACC_DYNAMIC_RESCALE;
                executeOp(
                    &(opSpec_t){
                        .kernel = intAcc ? biasGradKernelBfpRaw : biasGradKernelBfp,
                        .ctx = cfg,
                        .inputs = (tensor_t *[]){lossGrad},
                        .nInputs = 1,
                        .arithmetic = cfg->biasGradMath,
                        .key = layerExecOpKey(exec, RNG_TAG_BACKWARD, CONV2D_OP_BIAS_GRAD, &opKey),
                        .mode = cfg->biasGradAccMode,
                        .bfpStage = {lossGrad->quantization->type == FLOAT32 ? &stage : NULL, NULL,
                                     NULL},
                        .bfpRawOut = intAcc ? BFP_RAW_BACKWARD_ACC : BFP_RAW_NONE,
                    },
                    cfg->bias->grad);
                break;
            }
            default:
                PRINT_ERROR("Conv2d backward (biasGrad): arithmetic not implemented");
                exit(1);
            }
        }
    }

    if (propLoss != NULL) {
        /* Same grouped-weight wiring as conv2dForward. */
        symQConfig_t asymWeightView; /* lifetime: this frame (SymGroupedWeight.h view doc) */
        symGroupedWeight_t groupedWeightCtx;
        const symGroupedWeight_t *groupedWeight =
            symGroupedWeightOrNull(weightTensor, &asymWeightView, &groupedWeightCtx);
        bool grouped = groupedWeight != NULL;
        conv2dForwardCtx_t fctx = {.cfg = cfg, .groupedWeight = groupedWeight};

        switch (cfg->propLossMath.type) {
        case ARITH_FLOAT32:
        case ARITH_SYM_INT32:
            executeOp(
                &(opSpec_t){
                    .kernel = cfg->propLossMath.type == ARITH_FLOAT32 ? propLossKernelFloat
                                                                      : propLossKernelSym,
                    .ctx = &fctx,
                    .inputs = (tensor_t *[]){lossGrad, weightTensor},
                    .nInputs = 2,
                    .arithmetic = cfg->propLossMath,
                    .key = layerExecOpKey(exec, RNG_TAG_BACKWARD, CONV2D_OP_PROP_LOSS, &opKey),
                    .mode = OUT_WRITE,
                    .groupedSymOperandPos = grouped ? 2 : 0,
                },
                propLoss);
            break;
        case ARITH_BFP: {
            bfpQConfig_t stage = conv2dBfpStage(weightTensor, cfg->propLossMath.roundingMode,
                                                "Conv2d backward: ARITH_BFP propLoss");
            executeOp(
                &(opSpec_t){
                    .kernel = propLossKernelBfp,
                    .ctx = &fctx,
                    .inputs = (tensor_t *[]){lossGrad, weightTensor},
                    .nInputs = 2,
                    .arithmetic = cfg->propLossMath,
                    .key = layerExecOpKey(exec, RNG_TAG_BACKWARD, CONV2D_OP_PROP_LOSS, &opKey),
                    .mode = OUT_WRITE,
                    /* the weight is BFP-stored, so it is borrowed, never staged */
                    .bfpStage = {lossGrad->quantization->type == FLOAT32 ? &stage : NULL, NULL,
                                 NULL},
                    /* integer dx end to end: the epilogue re-blocks the BFP_RAW
                     * into the dx wire by the op's mode (arithmetic-bfp.md section 14) */
                    .bfpRawOut = BFP_RAW_BACKWARD_DX,
                },
                propLoss);
            break;
        }
        default:
            PRINT_ERROR("Conv2d backward (propLoss): arithmetic not implemented");
            exit(1);
        }
    }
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
