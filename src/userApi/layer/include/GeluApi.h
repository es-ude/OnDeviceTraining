#ifndef ODT_GELU_API_H
#define ODT_GELU_API_H

#include "Layer.h"
#include "LayerQuant.h"

/*! Borrowing variant: the layer keeps lq->outputQ / lq->propLossQ, which must outlive it.
 *  Use when the quantizations are shared or long-lived. Exits on unsupported arithmetic; only
 *  ARITH_FLOAT32 runs so far (a SYM_INT32 or BFP slot builds, its forward or backward exits). */
layer_t *geluLayerInit(layerQuant_t *lq);

/*! Owning variant: deep-copies both quantizations, so the caller may drop them at once;
 *  freeGeluLayer frees the copies. */
layer_t *geluLayerInitOwning(layerQuant_t *lq);

/*! Tears down a GELU layer; frees the two quantizations only when the layer owns them. */
void freeGeluLayer(layer_t *layer);

#endif // ODT_GELU_API_H
