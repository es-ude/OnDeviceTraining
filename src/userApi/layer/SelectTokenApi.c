#define SOURCE_FILE "SELECT_TOKEN_API"

#include <stdbool.h>
#include <stdlib.h>

#include "Common.h"
#include "Layer.h"
#include "LayerQuant.h"
#include "SelectToken.h"
#include "SelectTokenApi.h"
#include "StorageApi.h"
#include "TensorApi.h"

static layer_t *buildSelectTokenLayer(size_t tokenIndex, layerQuant_t *lq, bool owning,
                                      const char *who) {
    if (lq == NULL) {
        PRINT_ERROR("%s: lq pointer is NULL", who);
        exit(1);
    }
    if (lq->outputQ == NULL || lq->propLossQ == NULL) {
        PRINT_ERROR("%s: layerQuant.outputQ and layerQuant.propLossQ must be set", who);
        exit(1);
    }

    layer_t *layer = reserveMemory(sizeof(layer_t));
    layer->type = SELECT_TOKEN;
    layerConfig_t *layerCfg = reserveMemory(sizeof(layerConfig_t));
    selectTokenConfig_t *cfg = reserveMemory(sizeof(selectTokenConfig_t));
    layerCfg->selectToken = cfg;
    layer->config = layerCfg;

    cfg->tokenIndex = tokenIndex;
    cfg->outputQ = owning ? deepCopyQuantization(lq->outputQ) : lq->outputQ;
    cfg->propLossQ = owning ? deepCopyQuantization(lq->propLossQ) : lq->propLossQ;
    cfg->ownsQuantizations = owning;
    return layer;
}

layer_t *selectTokenLayerInit(size_t tokenIndex, layerQuant_t *lq) {
    return buildSelectTokenLayer(tokenIndex, lq, false, "selectTokenLayerInit");
}

layer_t *selectTokenLayerInitOwning(size_t tokenIndex, layerQuant_t *lq) {
    return buildSelectTokenLayer(tokenIndex, lq, true, "selectTokenLayerInitOwning");
}

void freeSelectTokenLayer(layer_t *layer) {
    if (layer == NULL) {
        return;
    }
    selectTokenConfig_t *cfg = layer->config->selectToken;
    if (cfg->ownsQuantizations) {
        freeQuantization(cfg->outputQ);
        freeQuantization(cfg->propLossQ);
    }
    freeReservedMemory(cfg);
    freeReservedMemory(layer->config);
    freeReservedMemory(layer);
}
