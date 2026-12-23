#ifndef ODT_ADD_API_H
#define ODT_ADD_API_H

#include "Layer.h"
#include "LayerQuant.h"

/*! The elementwise sum merge node of a DAG model (a residual connection).
 *  lq == NULL: FLOAT32 math; the layer creates and owns FLOAT32 outputQ / propLossQ.
 *  lq != NULL: it borrows lq->outputQ / lq->propLossQ, which must outlive the layer, and
 *  reads forwardMath and propLossMath. Use SYM_INT32 math on SYM_INT32 wires and BFP math
 *  on BFP wires; packed SYM / ASYM wires are accepted. The remat wire table caps a SYM-class
 *  wire entering the fold at 16 bits (ODT_GROUP_FOLD_MAX_X_BITS) and refuses a merge or
 *  accumulate that mixes SYM-class and BFP wires. addValidateConfig (AddLayer.h) lists what
 *  exits. A fan-out accumulate into a quantized gradient always rounds HALF_AWAY, whatever
 *  propLossMath says. */
layer_t *addLayerInit(layerQuant_t *lq);

/*! Frees the quantizations only when addLayerInit created them. */
void freeAddLayer(layer_t *addLayer);

#endif
