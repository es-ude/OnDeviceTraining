#define SOURCE_FILE "GLOBAL_POOL2D_API"

#include <stdbool.h>
#include <stdlib.h>

#include "Common.h"
#include "GlobalAvgPool2d.h"
#include "GlobalPool2dApi.h"
#include "Layer.h"
#include "LayerQuant.h"
#include "StorageApi.h"
#include "TensorApi.h"

static layer_t *buildGlobalAvgPool2dLayer(layerQuant_t *lq, bool owning, const char *who) {
    if (lq == NULL) {
        PRINT_ERROR("%s: lq pointer is NULL", who);
        exit(1);
    }
    if (lq->outputQ == NULL || lq->propLossQ == NULL) {
        PRINT_ERROR("%s: layerQuant.outputQ and layerQuant.propLossQ must be set", who);
        exit(1);
    }
    globalAvgPool2dConfig_t probe = {.forwardMath = lq->forwardMath,
                                     .propLossMath = lq->propLossMath,
                                     .outputQ = lq->outputQ,
                                     .propLossQ = lq->propLossQ};
    globalAvgPool2dValidateConfig(&probe, who);

    layer_t *layer = reserveMemory(sizeof(layer_t));
    layer->type = GLOBAL_AVGPOOL2D;
    layerConfig_t *layerCfg = reserveMemory(sizeof(layerConfig_t));
    globalAvgPool2dConfig_t *cfg = reserveMemory(sizeof(globalAvgPool2dConfig_t));
    layerCfg->globalAvgPool2d = cfg;
    layer->config = layerCfg;

    *cfg = probe;
    if (owning) {
        cfg->outputQ = deepCopyQuantization(lq->outputQ);
        cfg->propLossQ = deepCopyQuantization(lq->propLossQ);
    }
    cfg->ownsQuantizations = owning;
    return layer;
}

layer_t *globalAvgPool2dLayerInit(layerQuant_t *lq) {
    return buildGlobalAvgPool2dLayer(lq, false, "globalAvgPool2dLayerInit");
}

layer_t *globalAvgPool2dLayerInitOwning(layerQuant_t *lq) {
    return buildGlobalAvgPool2dLayer(lq, true, "globalAvgPool2dLayerInitOwning");
}

void freeGlobalAvgPool2dLayer(layer_t *layer) {
    if (layer == NULL) {
        return;
    }
    globalAvgPool2dConfig_t *cfg = layer->config->globalAvgPool2d;
    if (cfg->ownsQuantizations) {
        freeQuantization(cfg->outputQ);
        freeQuantization(cfg->propLossQ);
    }
    freeReservedMemory(cfg);
    freeReservedMemory(layer->config);
    freeReservedMemory(layer);
}
