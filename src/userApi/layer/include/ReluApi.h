#ifndef ODT_RELU_H
#define ODT_RELU_H

#include "Layer.h"
#include "LayerQuant.h"

/*! Borrowing variant: the layer keeps lq->outputQ / lq->propLossQ, which must outlive it.
 *  Use when the quantizations are shared or long-lived. Exits on unsupported arithmetic. A
 *  FLOAT32 math slot whose wire is packed SYM or ASYM runs as ARITH_SYM_INT32 (on codes), so a
 *  uniform packed profile builds a Relu that runs. */
layer_t *reluLayerInit(layerQuant_t *lq);

/*! Owning variant: deep-copies both quantizations, so the caller may drop them at once;
 *  freeReluLayer frees the copies. */
layer_t *reluLayerInitOwning(layerQuant_t *lq);

/*! ReLU6 (clamp at 0 and 6, PyTorch nn.ReLU6) with Relu's quantization slots; same borrowing
 *  and owning contracts as reluLayerInit / reluLayerInitOwning. */
layer_t *relu6LayerInit(layerQuant_t *lq);
layer_t *relu6LayerInitOwning(layerQuant_t *lq);

/*! Tears down a RELU or RELU6 layer. Reads config->ownsQuantizations to decide whether
 *  to also free the two quantization_t* and their qConfigs. */
void freeReluLayer(layer_t *reluLayer);

#endif // ODT_RELU_H
