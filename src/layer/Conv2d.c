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
#include "Tensor.h"

void conv2dValidateConfig(const conv2dConfig_t *cfg, const char *who) {
    const kernel2d_t *kernel = cfg->kernel;
    const size_t *weightDims = cfg->weights->param->shape->dimensions;
    if (kernel->h.stride == 0 || kernel->w.stride == 0) {
        PRINT_ERROR("%s: stride (h %zu, w %zu) must be >= 1", who, kernel->h.stride,
                    kernel->w.stride);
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

/* Forward operands are {input, weights} or {input, weights, bias}; a missing
 * bias is omitted, not NULL-padded. ctx = conv2dConfig_t* for the geometry. */
static void forwardKernelFloat(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                               const void *ctx, rngStream_t *rs) {
    (void)auxOut;
    (void)rs;
    const conv2dConfig_t *cfg = ctx;
    tensor_t *bias = (n > 2) ? ops[2] : NULL;
    conv2dKernelFloat32(ops[0], ops[1], bias, cfg->kernel, cfg->groups, rawOut);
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

    size_t outDims[4];
    size_t outOrder[4];
    shape_t outExpected = {.dimensions = outDims, .orderOfDimensions = outOrder};
    conv2dCalcOutputShape(layer, input->shape, &outExpected);
    layerRequireDenseWire(output, &outExpected, "Conv2d forward", "output");

    switch (cfg->forwardMath.type) {
    case ARITH_FLOAT32:
        executeOp(
            &(opSpec_t){
                .kernel = forwardKernelFloat,
                .ctx = cfg,
                .inputs = biasTensor != NULL ? (tensor_t *[]){input, weightTensor, biasTensor}
                                             : (tensor_t *[]){input, weightTensor},
                .nInputs = biasTensor != NULL ? 3 : 2,
                .arithmetic = cfg->forwardMath,
                .key = layerExecOpKey(exec, RNG_TAG_FORWARD, CONV2D_OP_FORWARD, &opKey),
                .mode = OUT_WRITE,
            },
            output);
        break;
    default:
        PRINT_ERROR("Conv2d forward: arithmetic not implemented");
        exit(1);
    }
}

/* Gradient and dx adapters take ctx = conv2dConfig_t* for the geometry. The
 * kernels overwrite rawOut; the accumulate into the grad happens in the
 * executeOp epilogue under the layer's accumulate modes. */
static void weightGradKernelFloat(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                                  const void *ctx, rngStream_t *rs) {
    (void)n;
    (void)auxOut;
    (void)rs;
    const conv2dConfig_t *cfg = ctx;
    conv2dWeightGradKernelFloat32(ops[0], ops[1], cfg->kernel, cfg->groups, rawOut);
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
    const conv2dConfig_t *cfg = ctx;
    conv2dDxKernelFloat32(ops[0], ops[1], cfg->kernel, cfg->groups, rawOut);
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
            executeOp(
                &(opSpec_t){
                    .kernel = weightGradKernelFloat,
                    .ctx = cfg,
                    .inputs = (tensor_t *[]){forwardInput, lossGrad},
                    .nInputs = 2,
                    .arithmetic = cfg->weightGradMath,
                    .key = layerExecOpKey(exec, RNG_TAG_BACKWARD, CONV2D_OP_WEIGHT_GRAD, &opKey),
                    .mode = cfg->weightGradAccMode,
                },
                cfg->weights->grad);
            break;
        default:
            PRINT_ERROR("Conv2d backward (weightGrad): arithmetic not implemented");
            exit(1);
        }

        if (cfg->bias != NULL) {
            switch (cfg->biasGradMath.type) {
            case ARITH_FLOAT32:
                executeOp(
                    &(opSpec_t){
                        .kernel = biasGradKernelFloat,
                        .ctx = cfg,
                        .inputs = (tensor_t *[]){lossGrad},
                        .nInputs = 1,
                        .arithmetic = cfg->biasGradMath,
                        .key = layerExecOpKey(exec, RNG_TAG_BACKWARD, CONV2D_OP_BIAS_GRAD, &opKey),
                        .mode = cfg->biasGradAccMode,
                    },
                    cfg->bias->grad);
                break;
            default:
                PRINT_ERROR("Conv2d backward (biasGrad): arithmetic not implemented");
                exit(1);
            }
        }
    }

    if (propLoss != NULL) {
        switch (cfg->propLossMath.type) {
        case ARITH_FLOAT32:
            executeOp(
                &(opSpec_t){
                    .kernel = propLossKernelFloat,
                    .ctx = cfg,
                    .inputs = (tensor_t *[]){lossGrad, weightTensor},
                    .nInputs = 2,
                    .arithmetic = cfg->propLossMath,
                    .key = layerExecOpKey(exec, RNG_TAG_BACKWARD, CONV2D_OP_PROP_LOSS, &opKey),
                    .mode = OUT_WRITE,
                },
                propLoss);
            break;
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
