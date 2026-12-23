#define SOURCE_FILE "LAST_STEP_API"

#include <stdbool.h>
#include <stdlib.h>

#include "Common.h"
#include "LastStep.h"
#include "LastStepApi.h"
#include "Layer.h"
#include "LayerQuant.h"
#include "StorageApi.h"
#include "TensorApi.h"

static layer_t *buildLastStepLayer(layerQuant_t *lq, bool owning, const char *who) {
    if (lq == NULL) {
        PRINT_ERROR("%s: lq pointer is NULL", who);
        exit(1);
    }
    if (lq->outputQ == NULL || lq->propLossQ == NULL) {
        PRINT_ERROR("%s: layerQuant.outputQ and layerQuant.propLossQ must be set", who);
        exit(1);
    }

    layer_t *layer = reserveMemory(sizeof(layer_t));
    layer->type = LAST_STEP;
    layerConfig_t *layerCfg = reserveMemory(sizeof(layerConfig_t));
    lastStepConfig_t *cfg = reserveMemory(sizeof(lastStepConfig_t));
    layerCfg->lastStep = cfg;
    layer->config = layerCfg;

    cfg->outputQ = owning ? deepCopyQuantization(lq->outputQ) : lq->outputQ;
    cfg->propLossQ = owning ? deepCopyQuantization(lq->propLossQ) : lq->propLossQ;
    cfg->ownsQuantizations = owning;
    return layer;
}

layer_t *lastStepLayerInit(layerQuant_t *lq) {
    return buildLastStepLayer(lq, false, "lastStepLayerInit");
}

layer_t *lastStepLayerInitOwning(layerQuant_t *lq) {
    return buildLastStepLayer(lq, true, "lastStepLayerInitOwning");
}

void freeLastStepLayer(layer_t *layer) {
    if (layer == NULL) {
        return;
    }
    lastStepConfig_t *cfg = layer->config->lastStep;
    if (cfg->ownsQuantizations) {
        freeQuantization(cfg->outputQ);
        freeQuantization(cfg->propLossQ);
    }
    freeReservedMemory(cfg);
    freeReservedMemory(layer->config);
    freeReservedMemory(layer);
}
