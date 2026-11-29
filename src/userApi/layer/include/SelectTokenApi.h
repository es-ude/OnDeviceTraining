#ifndef ODT_SELECT_TOKEN_API_H
#define ODT_SELECT_TOKEN_API_H

#include <stddef.h>

#include "Layer.h"
#include "LayerQuant.h"

/*! Borrowing variant: the layer keeps lq->outputQ / lq->propLossQ, which must outlive it; the
 *  layer reads no arithmetic slot of lq. tokenIndex is checked against the input's token count
 *  at shape time (0 picks the class token). Only FLOAT32 wires run so far. */
layer_t *selectTokenLayerInit(size_t tokenIndex, layerQuant_t *lq);

/*! Owning variant: deep-copies both quantizations, so the caller may drop them at once;
 *  freeSelectTokenLayer frees the copies. */
layer_t *selectTokenLayerInitOwning(size_t tokenIndex, layerQuant_t *lq);

/*! Tears down a SELECT_TOKEN layer; frees the two quantizations only when the layer owns them. */
void freeSelectTokenLayer(layer_t *layer);

#endif // ODT_SELECT_TOKEN_API_H
