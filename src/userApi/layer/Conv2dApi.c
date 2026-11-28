#define SOURCE_FILE "CONV2D_API"

#include <stdbool.h>
#include <stdlib.h>

#include "ArithmeticType.h"
#include "Common.h"
#include "Conv2d.h"
#include "Conv2dApi.h"
#include "ExecuteOp.h"
#include "Kernel.h"
#include "Layer.h"
#include "LayerCommon.h"
#include "LayerQuant.h"
#include "QuantizationApi.h"
#include "StorageApi.h"
#include "Tensor.h"
#include "TensorApi.h"

static bool resolveConv2dBias(bias_t b) {
    switch (b) {
    case BIAS_DEFAULT:
    case BIAS_TRUE:
        return true;
    case BIAS_FALSE:
        return false;
    default:
        PRINT_ERROR("conv2dLayerInit: invalid bias value (got %d)", (int)b);
        exit(1);
    }
}

static void validateConv2dInit(conv2dInit_t *init) {
    if (init == NULL) {
        PRINT_ERROR("conv2dLayerInit: init pointer is NULL");
        exit(1);
    }
    if (init->inChannels == 0) {
        PRINT_ERROR("conv2dLayerInit: inChannels must be > 0");
        exit(1);
    }
    if (init->outChannels == 0) {
        PRINT_ERROR("conv2dLayerInit: outChannels must be > 0");
        exit(1);
    }
    if (init->kernelSize == 0) {
        PRINT_ERROR("conv2dLayerInit: kernelSize must be > 0");
        exit(1);
    }
}

static void validateLayerQuantForConv2d(layerQuant_t *lq, bool hasBias, bool trainable) {
    if (lq == NULL) {
        PRINT_ERROR("conv2dLayerInit: lq pointer is NULL");
        exit(1);
    }
    /* A frozen layer never accumulates grads, so its modes may stay unset. */
    if (trainable) {
        executeOpValidateAccMode(lq->weightGradAccMode,
                                 "conv2dLayerInit: layerQuant.weightGradAccMode");
        if (hasBias) {
            executeOpValidateAccMode(lq->biasGradAccMode,
                                     "conv2dLayerInit: layerQuant.biasGradAccMode");
        }
    }
    if (lq->outputQ == NULL) {
        PRINT_ERROR("conv2dLayerInit: layerQuant.outputQ must be set");
        exit(1);
    }
    if (lq->propLossQ == NULL) {
        PRINT_ERROR("conv2dLayerInit: layerQuant.propLossQ must be set");
        exit(1);
    }
    if (lq->weightStorage == NULL) {
        PRINT_ERROR("conv2dLayerInit: layerQuant.weightStorage must be set");
        exit(1);
    }
    if (hasBias && lq->biasStorage == NULL) {
        PRINT_ERROR("conv2dLayerInit: layerQuant.biasStorage must be set when bias is enabled");
        exit(1);
    }
}

/* The same square window on both axes. */
static kernel2d_t *buildConv2dKernel(conv2dInit_t *init) {
    kernel2d_t *kernel = reserveMemory(sizeof(kernel2d_t));
    size_t stride = init->stride == 0 ? 1 : init->stride;
    if (init->padding == EXPLICIT) {
        initKernelExplicit(&kernel->h, init->kernelSize, init->paddingAmount, 1, stride);
    } else {
        initKernel(&kernel->h, init->kernelSize, init->padding, 1, stride);
    }
    kernel->w = kernel->h;
    return kernel;
}

/* Weight [Cout, Cin/groups, k, k]. PyTorch's _calculate_fan_in_and_fan_out reads the weight
 * shape: fan_in = Cin/groups * k * k, fan_out = Cout * k * k (no groups division); the bias
 * bound uses the weight's fan_in. */
static void allocateConv2dParameters(conv2dConfig_t *cfg, conv2dInit_t *init, layerQuant_t *lq,
                                     bool hasBias, bool trainable) {
    if (init->inChannels % cfg->groups != 0) {
        PRINT_ERROR("conv2dLayerInit: inChannels (%zu) must be divisible by groups (%zu)",
                    init->inChannels, cfg->groups);
        exit(1);
    }
    size_t k = init->kernelSize;
    size_t inPerGroup = init->inChannels / cfg->groups;
    size_t fanIn = inPerGroup * k * k;
    size_t fanOut = init->outChannels * k * k;

    /* Parameter gradients default to FLOAT32; explicit storage overrides take precedence. */
    quantization_t *floatGradQ = quantizationInitFloat();
    quantization_t *weightGradQ =
        lq->weightGradStorage != NULL ? lq->weightGradStorage : floatGradQ;
    quantization_t *biasGradQ = lq->biasGradStorage != NULL ? lq->biasGradStorage : floatGradQ;

    shape_t *weightShape = buildOwnedShape((size_t[]){init->outChannels, inPerGroup, k, k}, 4);
    tensor_t *weightParam = initTensor(weightShape, getQLike(lq->weightStorage), NULL);
    initWeightTensor(weightParam, init->weightInit, fanIn, fanOut);
    cfg->weights =
        parameterInit(weightParam, trainable ? gradInit(weightParam, weightGradQ, NULL) : NULL);

    cfg->bias = NULL;
    if (hasBias) {
        shape_t *biasShape = buildOwnedShape((size_t[]){init->outChannels}, 1);
        tensor_t *biasParam = initTensor(biasShape, getQLike(lq->biasStorage), NULL);
        initBiasTensor(biasParam, fanIn, init->weightInit.key);
        cfg->bias =
            parameterInit(biasParam, trainable ? gradInit(biasParam, biasGradQ, NULL) : NULL);
    }
    freeQuantization(floatGradQ);
}

static layer_t *buildConv2dLayer(conv2dInit_t *init, layerQuant_t *lq, const char *who) {
    validateConv2dInit(init);
    bool hasBias = resolveConv2dBias(init->bias);
    bool trainable = resolveTrainable(init->trainable, who);
    validateLayerQuantForConv2d(lq, hasBias, trainable);
    validateRandomInit(init->weightInit, lq->weightStorage, hasBias ? lq->biasStorage : NULL,
                       "conv2dLayerInit");

    layer_t *layer = reserveMemory(sizeof(layer_t));
    layerConfig_t *layerCfg = reserveMemory(sizeof(layerConfig_t));
    conv2dConfig_t *cfg = reserveMemory(sizeof(conv2dConfig_t));
    layerCfg->conv2d = cfg;
    initLayer(layer, CONV2D, layerCfg);

    cfg->kernel = buildConv2dKernel(init);
    cfg->groups = init->groups == 0 ? 1 : init->groups;
    allocateConv2dParameters(cfg, init, lq, hasBias, trainable);
    cfg->frozen = !trainable;
    cfg->forwardMath = lq->forwardMath;
    cfg->weightGradMath = lq->weightGradMath;
    cfg->biasGradMath = lq->biasGradMath;
    cfg->propLossMath = lq->propLossMath;
    cfg->weightGradAccMode = lq->weightGradAccMode;
    cfg->biasGradAccMode = lq->biasGradAccMode;
    conv2dValidateConfig(cfg, "conv2dLayerInit");
    return layer;
}

layer_t *conv2dLayerInit(conv2dInit_t *init, layerQuant_t *lq) {
    layer_t *layer = buildConv2dLayer(init, lq, "conv2dLayerInit");
    conv2dConfig_t *cfg = layer->config->conv2d;
    cfg->outputQ = lq->outputQ;
    cfg->propLossQ = lq->propLossQ;
    cfg->ownsQuantizations = false;
    return layer;
}

layer_t *conv2dLayerInitOwning(conv2dInit_t *init, layerQuant_t *lq) {
    layer_t *layer = buildConv2dLayer(init, lq, "conv2dLayerInitOwning");
    conv2dConfig_t *cfg = layer->config->conv2d;
    cfg->outputQ = deepCopyQuantization(lq->outputQ);
    cfg->propLossQ = deepCopyQuantization(lq->propLossQ);
    cfg->ownsQuantizations = true;
    return layer;
}

void freeConv2dLayer(layer_t *layer) {
    if (layer == NULL) {
        return;
    }
    conv2dConfig_t *cfg = layer->config->conv2d;
    freeParameter(cfg->weights);
    if (cfg->bias != NULL) {
        freeParameter(cfg->bias);
    }
    freeReservedMemory(cfg->kernel);
    if (cfg->ownsQuantizations) {
        freeQuantization(cfg->outputQ);
        if (cfg->propLossQ != cfg->outputQ) {
            freeQuantization(cfg->propLossQ);
        }
    }
    freeReservedMemory(cfg);
    freeReservedMemory(layer->config);
    freeReservedMemory(layer);
}
