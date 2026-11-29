#define SOURCE_FILE "GELU_API"

#include <stdbool.h>
#include <stdlib.h>

#include "Common.h"
#include "Gelu.h"
#include "GeluApi.h"
#include "Layer.h"
#include "LayerQuant.h"
#include "StorageApi.h"
#include "TensorApi.h"

static layer_t *buildGeluLayer(layerQuant_t *lq, bool owning, const char *who) {
    if (lq == NULL) {
        PRINT_ERROR("%s: lq pointer is NULL", who);
        exit(1);
    }
    if (lq->outputQ == NULL || lq->propLossQ == NULL) {
        PRINT_ERROR("%s: layerQuant.outputQ and layerQuant.propLossQ must be set", who);
        exit(1);
    }
    geluConfig_t probe = {.forwardMath = lq->forwardMath,
                          .propLossMath = lq->propLossMath,
                          .outputQ = lq->outputQ,
                          .propLossQ = lq->propLossQ};
    geluValidateConfig(&probe, who);

    layer_t *layer = reserveMemory(sizeof(layer_t));
    layer->type = GELU;
    layerConfig_t *layerCfg = reserveMemory(sizeof(layerConfig_t));
    geluConfig_t *cfg = reserveMemory(sizeof(geluConfig_t));
    layerCfg->gelu = cfg;
    layer->config = layerCfg;

    *cfg = probe;
    if (owning) {
        cfg->outputQ = deepCopyQuantization(lq->outputQ);
        cfg->propLossQ = deepCopyQuantization(lq->propLossQ);
    }
    cfg->ownsQuantizations = owning;
    return layer;
}

layer_t *geluLayerInit(layerQuant_t *lq) {
    return buildGeluLayer(lq, false, "geluLayerInit");
}

layer_t *geluLayerInitOwning(layerQuant_t *lq) {
    return buildGeluLayer(lq, true, "geluLayerInitOwning");
}

void freeGeluLayer(layer_t *layer) {
    if (layer == NULL) {
        return;
    }
    geluConfig_t *cfg = layer->config->gelu;
    if (cfg->ownsQuantizations) {
        freeQuantization(cfg->outputQ);
        freeQuantization(cfg->propLossQ);
    }
    freeReservedMemory(cfg);
    freeReservedMemory(layer->config);
    freeReservedMemory(layer);
}
