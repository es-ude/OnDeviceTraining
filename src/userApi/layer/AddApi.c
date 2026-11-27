#define SOURCE_FILE "ADD_API"

#include <stdbool.h>

#include "AddApi.h"
#include "AddLayer.h"
#include "ArithmeticType.h"
#include "LayerQuant.h"
#include "QuantizationApi.h"
#include "StorageApi.h"
#include "TensorApi.h"

layer_t *addLayerInit(layerQuant_t *lq) {
    if (lq != NULL) {
        addValidateConfig(&(addConfig_t){.forwardMath = lq->forwardMath,
                                         .propLossMath = lq->propLossMath,
                                         .outputQ = lq->outputQ,
                                         .propLossQ = lq->propLossQ},
                          "addLayerInit");
    }

    layer_t *layer = reserveMemory(sizeof(layer_t));
    layer->type = ADD;
    layerConfig_t *layerCfg = reserveMemory(sizeof(layerConfig_t));
    addConfig_t *cfg = reserveMemory(sizeof(addConfig_t));
    layerCfg->add = cfg;
    layer->config = layerCfg;

    if (lq == NULL) {
        cfg->forwardMath = (arithmetic_t){ARITH_FLOAT32, HALF_AWAY};
        cfg->propLossMath = (arithmetic_t){ARITH_FLOAT32, HALF_AWAY};
        cfg->outputQ = quantizationInitFloat();
        cfg->propLossQ = quantizationInitFloat();
        cfg->ownsQuantizations = true;
    } else {
        cfg->forwardMath = lq->forwardMath;
        cfg->propLossMath = lq->propLossMath;
        cfg->outputQ = lq->outputQ;
        cfg->propLossQ = lq->propLossQ;
        cfg->ownsQuantizations = false;
    }
    return layer;
}

void freeAddLayer(layer_t *addLayer) {
    addConfig_t *cfg = addLayer->config->add;
    if (cfg->ownsQuantizations) {
        freeQuantization(cfg->outputQ);
        freeQuantization(cfg->propLossQ);
    }
    freeReservedMemory(cfg);
    freeReservedMemory(addLayer->config);
    freeReservedMemory(addLayer);
}
