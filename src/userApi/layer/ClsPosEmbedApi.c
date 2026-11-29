#define SOURCE_FILE "CLS_POS_EMBED_API"

#include <stdbool.h>
#include <stdlib.h>

#include "ClsPosEmbed.h"
#include "ClsPosEmbedApi.h"
#include "Common.h"
#include "Layer.h"
#include "LayerCommon.h"
#include "LayerQuant.h"
#include "QuantizationApi.h"
#include "RNG.h"
#include "StorageApi.h"
#include "TensorApi.h"

static void validateClsPosEmbedInit(const clsPosEmbedInit_t *init, const layerQuant_t *lq,
                                    const char *who) {
    if (init == NULL || lq == NULL) {
        PRINT_ERROR("%s: init and lq must be non-NULL", who);
        exit(1);
    }
    if (init->embedDim == 0 || init->numTokens == 0) {
        PRINT_ERROR("%s: embedDim and numTokens must be > 0 (got %zu, %zu)", who, init->embedDim,
                    init->numTokens);
        exit(1);
    }
    if (init->weightInit.scheme != INIT_DEFAULT && init->weightInit.scheme != INIT_TRUNC_NORMAL) {
        PRINT_ERROR("%s: weightInit.scheme must be INIT_DEFAULT or INIT_TRUNC_NORMAL (got %d)", who,
                    (int)init->weightInit.scheme);
        exit(1);
    }
    if (lq->outputQ == NULL || lq->propLossQ == NULL || lq->weightStorage == NULL) {
        PRINT_ERROR("%s: layerQuant.outputQ, propLossQ and weightStorage must be set", who);
        exit(1);
    }
}

static parameter_t *allocateEmbedding(const size_t *dims, size_t rank, weightInit_t init,
                                      quantization_t *storageQ, quantization_t *gradQ,
                                      bool trainable) {
    tensor_t *param = initTensor(buildOwnedShape(dims, rank), getQLike(storageQ), NULL);
    initWeightTensor(param, init, 0, 0); /* truncated normal: no fan rule */
    tensor_t *grad = trainable ? gradInit(param, gradQ, NULL) : NULL;
    return parameterInit(param, grad);
}

static layer_t *buildClsPosEmbedLayer(clsPosEmbedInit_t *init, layerQuant_t *lq, bool owning,
                                      const char *who) {
    validateClsPosEmbedInit(init, lq, who);
    weightInit_t clsInit = init->weightInit;
    clsInit.scheme = INIT_TRUNC_NORMAL;
    validateRandomInit(clsInit, lq->weightStorage, NULL, who);
    bool trainable = resolveTrainable(init->trainable, who);
    rngKey_t posKey;
    weightInit_t posInit = clsInit;
    if (clsInit.key != NULL) {
        posKey = rngFold(*clsInit.key, RNG_TAG_PARAM, 1u);
        posInit.key = &posKey;
    }

    layer_t *layer = reserveMemory(sizeof(layer_t));
    layer->type = CLS_POS_EMBED;
    layerConfig_t *layerCfg = reserveMemory(sizeof(layerConfig_t));
    clsPosEmbedConfig_t *cfg = reserveMemory(sizeof(clsPosEmbedConfig_t));
    layerCfg->clsPosEmbed = cfg;
    layer->config = layerCfg;

    quantization_t *floatGradQ = quantizationInitFloat();
    quantization_t *gradQ = lq->weightGradStorage != NULL ? lq->weightGradStorage : floatGradQ;
    cfg->classToken = allocateEmbedding((size_t[]){init->embedDim}, 1, clsInit, lq->weightStorage,
                                        gradQ, trainable);
    cfg->posEmbed = allocateEmbedding((size_t[]){init->numTokens + 1, init->embedDim}, 2, posInit,
                                      lq->weightStorage, gradQ, trainable);
    freeQuantization(floatGradQ);

    cfg->forwardMath = lq->forwardMath;
    cfg->propLossMath = lq->propLossMath;
    cfg->outputQ = owning ? deepCopyQuantization(lq->outputQ) : lq->outputQ;
    cfg->propLossQ = owning ? deepCopyQuantization(lq->propLossQ) : lq->propLossQ;
    cfg->ownsQuantizations = owning;
    cfg->frozen = !trainable;
    clsPosEmbedValidateConfig(cfg, who);
    return layer;
}

layer_t *clsPosEmbedLayerInit(clsPosEmbedInit_t *init, layerQuant_t *lq) {
    return buildClsPosEmbedLayer(init, lq, false, "clsPosEmbedLayerInit");
}

layer_t *clsPosEmbedLayerInitOwning(clsPosEmbedInit_t *init, layerQuant_t *lq) {
    return buildClsPosEmbedLayer(init, lq, true, "clsPosEmbedLayerInitOwning");
}

void freeClsPosEmbedLayer(layer_t *layer) {
    if (layer == NULL) {
        return;
    }
    clsPosEmbedConfig_t *cfg = layer->config->clsPosEmbed;
    freeParameter(cfg->classToken);
    freeParameter(cfg->posEmbed);
    if (cfg->ownsQuantizations) {
        freeQuantization(cfg->outputQ);
        freeQuantization(cfg->propLossQ);
    }
    freeReservedMemory(cfg);
    freeReservedMemory(layer->config);
    freeReservedMemory(layer);
}
