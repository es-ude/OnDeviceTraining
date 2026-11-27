#ifndef GLOBAL_POOL2D_API_H
#define GLOBAL_POOL2D_API_H

#include "Layer.h"
#include "LayerQuant.h"

/*! GlobalAvgPool2d ([N, C, H, W] -> [N, C, 1, 1]) factories. There is no geometry to pass: the
 *  area comes from the input at run time, so the BFP power-of-two rule on H * W is checked by
 *  the forward and backward, not here.
 *
 *  Borrowing variant: the layer keeps lq->outputQ / lq->propLossQ, which must outlive it. An
 *  ARITH_BFP math slot needs a BFP wire config, even a propLossMath slot whose backward never
 *  runs. */
layer_t *globalAvgPool2dLayerInit(layerQuant_t *lq);

/*! Owning variant: deep-copies both quantizations, so the caller may drop them at once;
 *  freeGlobalAvgPool2dLayer frees the copies. */
layer_t *globalAvgPool2dLayerInitOwning(layerQuant_t *lq);

/*! Tears down either variant; frees the quantizations only when the layer owns them. */
void freeGlobalAvgPool2dLayer(layer_t *layer);

#endif /* GLOBAL_POOL2D_API_H */
