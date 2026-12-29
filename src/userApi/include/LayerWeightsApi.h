#ifndef LAYER_WEIGHTS_API_H
#define LAYER_WEIGHTS_API_H

#include "Layer.h"

/*! Overwrite the (already-initialized) weight and bias tensors of `layer`
 *  from the provided buffers (gamma/beta for the norm layers; for CLS_POS_EMBED
 *  weightData = the class token [D] and biasData = the position table
 *  [T + 1, D]). Dispatches by layer->type. The checks below run before the first write.
 *  MULTI_HEAD_ATTENTION has no pair (its four tensors are filled through its config), so it
 *  counts as parameter-free here; modelLoadStateDict refuses a model that has one.
 *
 *  Errors (PRINT_ERROR + exit):
 *   - layer == NULL or weightData == NULL
 *   - layer has no parameters (ReLU/Softmax/Flatten/pooling/Dropout/
 *     Quantization, BatchNorm1d without affine)
 *   - biasData == NULL but layer has a bias or beta
 *   - biasData != NULL but layer was built with bias disabled
 *   - a weight-normed Conv1d, whose pair holds only the derived w: load its v and g
 *     through forEachTrainableParameter
 *
 *  Buffer length is the responsibility of the caller — it must match the
 *  tensor allocation the factory performed for this layer. */
void layerLoadWeights(layer_t *layer, float *weightData, float *biasData);

/*! Copy the weight and bias of `layer` out into caller buffers: the inverse of
 *  layerLoadWeights, same pair and same dispatch. Use it to move trained parameters into a
 *  model rebuilt in memory, e.g. between finetune stages, where freezing a layer means
 *  creating it again with TRAINABLE_FALSE. Reads FLOAT32 parameters only, bit for bit; it
 *  converts nothing.
 *
 *  Errors (PRINT_ERROR + exit), before the first write:
 *   - layerLoadWeights's, with weightOut/biasOut in the roles of weightData/biasData
 *     (the messages keep the loader's names)
 *   - a weight-normed Conv1d, whose pair holds only the derived w: read its v and g
 *     through forEachTrainableParameter
 *   - a weight or bias not stored as FLOAT32
 *
 *  weightOut and biasOut must hold as many floats as the layer's tensors. */
void layerReadWeights(const layer_t *layer, float *weightOut, float *biasOut);

#endif /* LAYER_WEIGHTS_API_H */
