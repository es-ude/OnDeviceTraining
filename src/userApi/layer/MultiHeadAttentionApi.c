#define SOURCE_FILE "MULTI_HEAD_ATTENTION_API"

#include <stdbool.h>
#include <stdlib.h>

#include "CheckedSize.h"
#include "Common.h"
#include "ExecuteOp.h"
#include "Layer.h"
#include "LayerCommon.h"
#include "LayerQuant.h"
#include "MultiHeadAttention.h"
#include "MultiHeadAttentionApi.h"
#include "QuantizationApi.h"
#include "RNG.h"
#include "StorageApi.h"
#include "Tensor.h"
#include "TensorApi.h"

static bool resolveOutBias(bias_t b, const char *who) {
    switch (b) {
    case BIAS_DEFAULT:
    case BIAS_TRUE:
        return true;
    case BIAS_FALSE:
        return false;
    default:
        PRINT_ERROR("%s: invalid outBias value (got %d)", who, (int)b);
        exit(1);
    }
}

static void validateMhaInit(const mhaInit_t *init, const layerQuant_t *lq, bool anyBias,
                            bool trainable, const char *who) {
    if (init->embedDim == 0 || init->numHeads == 0 || init->seqLen == 0 || init->maxRows == 0) {
        PRINT_ERROR("%s: embedDim, numHeads, seqLen and maxRows must be > 0 (got %zu, %zu, %zu, "
                    "%zu)",
                    who, init->embedDim, init->numHeads, init->seqLen, init->maxRows);
        exit(1);
    }
    if (lq->outputQ == NULL || lq->propLossQ == NULL || lq->weightStorage == NULL) {
        PRINT_ERROR("%s: layerQuant.outputQ, propLossQ and weightStorage must be set", who);
        exit(1);
    }
    if (anyBias && lq->biasStorage == NULL) {
        PRINT_ERROR("%s: layerQuant.biasStorage must be set when a bias is enabled", who);
        exit(1);
    }
    /* A frozen layer never accumulates grads, so its modes may stay unset. */
    if (trainable) {
        executeOpValidateAccMode(lq->weightGradAccMode,
                                 "mhaLayerInit: layerQuant.weightGradAccMode");
        if (anyBias) {
            executeOpValidateAccMode(lq->biasGradAccMode,
                                     "mhaLayerInit: layerQuant.biasGradAccMode");
        }
    }
}

static size_t checkedProduct(size_t a, size_t b, const char *who) {
    size_t product;
    if (!checkedMulSize(a, b, &product)) {
        PRINT_ERROR("%s: a buffer size overflows size_t", who);
        exit(1);
    }
    return product;
}

static tensor_t *floatBuffer(const size_t *dims, size_t rank) {
    return initTensor(buildOwnedShape(dims, rank), quantizationInitFloat(), NULL);
}

/* One projection block: weight [D, cols] (fans D, D: each D x D block is one projection) and
 * its optional bias, from the (PARAM, 0/1) streams of init.key. */
static parameter_t *allocateWeight(size_t d, size_t cols, weightInit_t init,
                                   quantization_t *storageQ, quantization_t *gradQ,
                                   bool trainable) {
    tensor_t *param = initTensor(buildOwnedShape((size_t[]){d, cols}, 2), getQLike(storageQ), NULL);
    initWeightTensor(param, init, d, d);
    tensor_t *grad = trainable ? gradInit(param, gradQ, NULL) : NULL;
    return parameterInit(param, grad);
}

static parameter_t *allocateBias(size_t length, size_t fanIn, weightInit_t init,
                                 quantization_t *storageQ, quantization_t *gradQ, bool trainable) {
    tensor_t *param = initTensor(buildOwnedShape((size_t[]){length}, 1), getQLike(storageQ), NULL);
    initBiasForScheme(param, init, fanIn);
    tensor_t *grad = trainable ? gradInit(param, gradQ, NULL) : NULL;
    return parameterInit(param, grad);
}

static layer_t *buildMhaLayer(mhaInit_t *init, layerQuant_t *lq, bool owning, const char *who) {
    if (init == NULL || lq == NULL) {
        PRINT_ERROR("%s: init and lq must be non-NULL", who);
        exit(1);
    }
    bool outBias = resolveOutBias(init->outBias, who);
    bool trainable = resolveTrainable(init->trainable, who);
    bool anyBias = init->qkvBias || outBias;
    validateMhaInit(init, lq, anyBias, trainable, who);
    validateRandomInit(init->weightInit, lq->weightStorage, anyBias ? lq->biasStorage : NULL, who);

    size_t d = init->embedDim, t = init->seqLen;
    size_t threeD = checkedProduct(3u, d, who);
    size_t rows = checkedProduct(init->maxRows, t, who);
    size_t probSlabs =
        init->recomputeProbs ? init->numHeads : checkedProduct(init->maxRows, init->numHeads, who);

    weightInit_t qkvInit = init->weightInit;
    weightInit_t outInit = init->weightInit;
    rngKey_t outKey;
    if (init->weightInit.key != NULL) {
        outKey = rngFold(*init->weightInit.key, RNG_TAG_PARAM, 2u);
        outInit.key = &outKey;
    }

    layer_t *layer = reserveMemory(sizeof(layer_t));
    layer->type = MULTI_HEAD_ATTENTION;
    layerConfig_t *layerCfg = reserveMemory(sizeof(layerConfig_t));
    mhaConfig_t *cfg = reserveMemory(sizeof(mhaConfig_t));
    layerCfg->mha = cfg;
    layer->config = layerCfg;

    quantization_t *floatGradQ = quantizationInitFloat();
    quantization_t *weightGradQ =
        lq->weightGradStorage != NULL ? lq->weightGradStorage : floatGradQ;
    quantization_t *biasGradQ = lq->biasGradStorage != NULL ? lq->biasGradStorage : floatGradQ;
    cfg->wQkv = allocateWeight(d, threeD, qkvInit, lq->weightStorage, weightGradQ, trainable);
    cfg->bQkv = init->qkvBias
                    ? allocateBias(threeD, d, qkvInit, lq->biasStorage, biasGradQ, trainable)
                    : NULL;
    cfg->wOut = allocateWeight(d, d, outInit, lq->weightStorage, weightGradQ, trainable);
    cfg->bOut = outBias ? allocateBias(d, d, outInit, lq->biasStorage, biasGradQ, trainable) : NULL;
    freeQuantization(floatGradQ);

    cfg->numHeads = init->numHeads;
    cfg->embedDim = d;
    cfg->seqLen = t;
    cfg->maxRows = init->maxRows;
    cfg->recomputeProbs = init->recomputeProbs;
    cfg->qkv = floatBuffer((size_t[]){rows, threeD}, 2);
    cfg->probs = floatBuffer((size_t[]){probSlabs, t, t}, 3);
    cfg->context = floatBuffer((size_t[]){rows, d}, 2);
    cfg->dQkv = floatBuffer((size_t[]){rows, threeD}, 2);
    cfg->dContext = floatBuffer((size_t[]){rows, d}, 2);
    cfg->dScores = floatBuffer((size_t[]){t, t}, 2);

    cfg->forwardMath = lq->forwardMath;
    cfg->weightGradMath = lq->weightGradMath;
    cfg->biasGradMath = lq->biasGradMath;
    cfg->propLossMath = lq->propLossMath;
    cfg->outputQ = owning ? deepCopyQuantization(lq->outputQ) : lq->outputQ;
    cfg->propLossQ = owning ? deepCopyQuantization(lq->propLossQ) : lq->propLossQ;
    cfg->weightGradAccMode = lq->weightGradAccMode;
    cfg->biasGradAccMode = lq->biasGradAccMode;
    cfg->ownsQuantizations = owning;
    cfg->frozen = !trainable;
    mhaValidateConfig(cfg, who);
    return layer;
}

layer_t *mhaLayerInit(mhaInit_t *init, layerQuant_t *lq) {
    return buildMhaLayer(init, lq, false, "mhaLayerInit");
}

layer_t *mhaLayerInitOwning(mhaInit_t *init, layerQuant_t *lq) {
    return buildMhaLayer(init, lq, true, "mhaLayerInitOwning");
}

void freeMhaLayer(layer_t *layer) {
    if (layer == NULL) {
        return;
    }
    mhaConfig_t *cfg = layer->config->mha;
    freeParameter(cfg->wQkv);
    if (cfg->bQkv != NULL) {
        freeParameter(cfg->bQkv);
    }
    freeParameter(cfg->wOut);
    if (cfg->bOut != NULL) {
        freeParameter(cfg->bOut);
    }
    tensor_t *buffers[] = {cfg->qkv,  cfg->probs,    cfg->context,
                           cfg->dQkv, cfg->dContext, cfg->dScores};
    for (size_t i = 0; i < sizeof buffers / sizeof buffers[0]; i++) {
        freeTensor(buffers[i]);
    }
    if (cfg->ownsQuantizations) {
        freeQuantization(cfg->outputQ);
        freeQuantization(cfg->propLossQ);
    }
    freeReservedMemory(cfg);
    freeReservedMemory(layer->config);
    freeReservedMemory(layer);
}
