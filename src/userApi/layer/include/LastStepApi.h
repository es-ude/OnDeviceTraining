#ifndef ODT_LAST_STEP_API_H
#define ODT_LAST_STEP_API_H

#include "Layer.h"
#include "LayerQuant.h"

/*! Borrowing variant: the layer keeps lq->outputQ / lq->propLossQ, which must outlive it; the
 *  layer reads no arithmetic slot of lq. The input rank is checked at shape time; each call's
 *  two wires must share a dtype class (FLOAT32, the SYM class or BFP; see LastStep.h). */
layer_t *lastStepLayerInit(layerQuant_t *lq);

/*! Owning variant: deep-copies both quantizations, so the caller may drop them at once;
 *  freeLastStepLayer frees the copies. */
layer_t *lastStepLayerInitOwning(layerQuant_t *lq);

/*! Tears down a LAST_STEP layer; frees the two quantizations only when the layer owns them. */
void freeLastStepLayer(layer_t *layer);

#endif // ODT_LAST_STEP_API_H
