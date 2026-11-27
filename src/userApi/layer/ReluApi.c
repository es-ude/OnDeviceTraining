#define SOURCE_FILE "RELU_API"

#include <stdbool.h>
#include <stdlib.h> /* exit */

#include "ArithmeticType.h"
#include "Common.h" /* PRINT_ERROR */
#include "LayerQuant.h"
#include "Relu.h"
#include "ReluApi.h"
#include "StorageApi.h"
#include "TensorApi.h"

/* A packed SYM or ASYM wire runs in the code domain (ARITH_SYM_INT32), where Relu clamps codes
 * at the zero point: the FLOAT32 math a uniform packed profile derives reads floats and would
 * refuse the wire. Any other math is kept as declared. */
static arithmetic_t reluMathOf(arithmetic_t declared, const quantization_t *wire) {
    if (declared.type == ARITH_FLOAT32 && (wire->type == SYM || wire->type == ASYM)) {
        declared.type = ARITH_SYM_INT32;
    }
    return declared;
}

static layer_t *buildReluLayer(layerType_t type, layerQuant_t *lq, bool owning, const char *who) {
    if (lq == NULL) {
        PRINT_ERROR("%s: lq pointer is NULL", who);
        exit(1);
    }
    if (lq->outputQ == NULL || lq->propLossQ == NULL) {
        PRINT_ERROR("%s: layerQuant.outputQ and layerQuant.propLossQ must be set", who);
        exit(1);
    }
    reluConfig_t probe = {.forwardMath = reluMathOf(lq->forwardMath, lq->outputQ),
                          .propLossMath = reluMathOf(lq->propLossMath, lq->propLossQ),
                          .outputQ = lq->outputQ,
                          .propLossQ = lq->propLossQ};
    reluValidateConfig(&probe, who);

    layer_t *layer = reserveMemory(sizeof(layer_t));
    layer->type = type;
    layerConfig_t *layerCfg = reserveMemory(sizeof(layerConfig_t));
    reluConfig_t *cfg = reserveMemory(sizeof(reluConfig_t));
    layerCfg->relu = cfg;
    layer->config = layerCfg;

    *cfg = probe;
    if (owning) {
        cfg->outputQ = deepCopyQuantization(lq->outputQ);
        cfg->propLossQ = deepCopyQuantization(lq->propLossQ);
    }
    cfg->ownsQuantizations = owning;
    return layer;
}

layer_t *reluLayerInit(layerQuant_t *lq) {
    return buildReluLayer(RELU, lq, false, "reluLayerInit");
}

layer_t *reluLayerInitOwning(layerQuant_t *lq) {
    return buildReluLayer(RELU, lq, true, "reluLayerInitOwning");
}

layer_t *relu6LayerInit(layerQuant_t *lq) {
    return buildReluLayer(RELU6, lq, false, "relu6LayerInit");
}

layer_t *relu6LayerInitOwning(layerQuant_t *lq) {
    return buildReluLayer(RELU6, lq, true, "relu6LayerInitOwning");
}

void freeReluLayer(layer_t *reluLayer) {
    if (reluLayer == NULL) {
        return;
    }
    reluConfig_t *cfg = reluLayer->config->relu;
    if (cfg->ownsQuantizations) {
        freeQuantization(cfg->outputQ);
        freeQuantization(cfg->propLossQ);
    }
    freeReservedMemory(cfg);
    freeReservedMemory(reluLayer->config);
    freeReservedMemory(reluLayer);
}
