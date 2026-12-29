#define SOURCE_FILE "LAYER_WEIGHTS_API"

#include "LayerWeightsApi.h"
#include "BatchNorm1d.h"
#include "ClsPosEmbed.h"
#include "Common.h"
#include "Conv1d.h"
#include "Conv1dTransposed.h"
#include "Conv2d.h"
#include "GroupNorm.h"
#include "LayerNorm.h"
#include "LayerWeightsInternal.h"
#include "Linear.h"
#include "Tensor.h"
#include "TensorApi.h"
#include "TensorConversion.h"
#include <stdlib.h>
#include <string.h>

layerLoadTargets_t layerLoadTargets(const layer_t *layer, const char *access) {
    layerLoadTargets_t targets = {.weights = NULL, .bias = NULL};
    switch (layer->type) {
    case LINEAR:
        targets.weights = layer->config->linear->weights;
        targets.bias = layer->config->linear->bias;
        break;
    case CONV1D:
        /* The pair would fill w, which the next forward overwrites from v and g. */
        if (layer->config->conv1d->weightNorm != NULL) {
            PRINT_ERROR("layer is a weight-normed Conv1d: %s v and g through "
                        "forEachTrainableParameter",
                        access);
            exit(1);
        }
        targets.weights = layer->config->conv1d->weights;
        targets.bias = layer->config->conv1d->bias;
        break;
    case CONV1D_TRANSPOSED:
        targets.weights = layer->config->conv1dTransposed->weights;
        targets.bias = layer->config->conv1dTransposed->bias;
        break;
    case CONV2D:
        targets.weights = layer->config->conv2d->weights;
        targets.bias = layer->config->conv2d->bias;
        break;
    case LAYERNORM:
        targets.weights = layer->config->layerNorm->gamma;
        targets.bias = layer->config->layerNorm->beta;
        break;
    case GROUPNORM:
        targets.weights = layer->config->groupNorm->gamma;
        targets.bias = layer->config->groupNorm->beta;
        break;
    case BATCHNORM1D:
        if (layer->config->batchNorm1d->affine) {
            targets.weights = layer->config->batchNorm1d->gamma;
            targets.bias = layer->config->batchNorm1d->beta;
        }
        break;
    case CLS_POS_EMBED:
        targets.weights = layer->config->clsPosEmbed->classToken;
        targets.bias = layer->config->clsPosEmbed->posEmbed;
        break;
    case RELU:
    case RELU6:
    case SOFTMAX:
    case FLATTEN:
    case MAXPOOL1D:
    case AVGPOOL1D:
    case ADAPTIVE_AVGPOOL1D:
    case GLOBAL_AVGPOOL2D:
    /* Four tensors do not fit the weight/bias pair: fill wQkv, bQkv, wOut and bOut through the
     * config. */
    case MULTI_HEAD_ATTENTION:
    case GELU:
    case SELECT_TOKEN:
    case LAST_STEP:
    case DROPOUT:
    case QUANTIZATION:
    case ADD:
        break;
    }
    return targets;
}

const char *layerLoadTargetsProblem(layerLoadTargets_t targets, const float *weightData,
                                    const float *biasData) {
    if (weightData == NULL) {
        return "weightData is NULL";
    }
    if (targets.bias != NULL && biasData == NULL) {
        return "layer has a bias/beta but biasData is NULL";
    }
    if (targets.bias == NULL && biasData != NULL) {
        return "layer has no bias but biasData is non-NULL";
    }
    return NULL;
}

static void fillParameter(parameter_t *parameter, const float *data) {
    tensorFillFromFloatBuffer(parameter->param, data,
                              calcNumberOfElementsByTensor(parameter->param));
}

void layerLoadTargetsFill(layerLoadTargets_t targets, const float *weightData,
                          const float *biasData) {
    fillParameter(targets.weights, weightData);
    if (targets.bias != NULL) {
        fillParameter(targets.bias, biasData);
    }
}

void layerLoadWeights(layer_t *layer, float *weightData, float *biasData) {
    if (layer == NULL) {
        PRINT_ERROR("layerLoadWeights: layer is NULL");
        exit(1);
    }
    layerLoadTargets_t targets = layerLoadTargets(layer, "load");
    if (targets.weights == NULL) {
        PRINT_ERROR("layerLoadWeights: layer type %d has no parameters to load", (int)layer->type);
        exit(1);
    }
    const char *problem = layerLoadTargetsProblem(targets, weightData, biasData);
    if (problem != NULL) {
        PRINT_ERROR("layerLoadWeights: layer type %d: %s", (int)layer->type, problem);
        exit(1);
    }
    layerLoadTargetsFill(targets, weightData, biasData);
}

static void requireFloat32(const layer_t *layer, const parameter_t *parameter) {
    const qtype_t type = parameter->param->quantization->type;
    if (type != FLOAT32) {
        PRINT_ERROR("layerReadWeights: layer type %d parameter is %s, only FLOAT32 can be read",
                    (int)layer->type, quantTypeToString(type));
        exit(1);
    }
}

static void readParameter(const parameter_t *parameter, float *out) {
    memcpy(out, parameter->param->data,
           calcNumberOfElementsByTensor(parameter->param) * sizeof(float));
}

void layerReadWeights(const layer_t *layer, float *weightOut, float *biasOut) {
    if (layer == NULL) {
        PRINT_ERROR("layerReadWeights: layer is NULL");
        exit(1);
    }
    layerLoadTargets_t targets = layerLoadTargets(layer, "read");
    if (targets.weights == NULL) {
        PRINT_ERROR("layerReadWeights: layer type %d has no parameters to read", (int)layer->type);
        exit(1);
    }
    const char *problem = layerLoadTargetsProblem(targets, weightOut, biasOut);
    if (problem != NULL) {
        PRINT_ERROR("layerReadWeights: layer type %d: %s", (int)layer->type, problem);
        exit(1);
    }
    requireFloat32(layer, targets.weights);
    if (targets.bias != NULL) {
        requireFloat32(layer, targets.bias);
    }
    readParameter(targets.weights, weightOut);
    if (targets.bias != NULL) {
        readParameter(targets.bias, biasOut);
    }
}
