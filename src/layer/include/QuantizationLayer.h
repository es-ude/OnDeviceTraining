#ifndef QUANTIZATIONLAYER_H
#define QUANTIZATIONLAYER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "Tensor.h"

typedef struct layer layer_t;
typedef struct layerExec layerExec_t;

typedef struct quantizationConfig {
    quantization_t *outputQ;   /* forward output target: dtype + qConfig for the layer output */
    quantization_t *propLossQ; /* propLossQ determines backward output storage. */
    bool ownsQuantizations;    /* true → freeQuantLayer tears down outputQ/propLossQ (Owning
                                * factory); false → caller owns them (Borrowing). */
} quantizationConfig_t;

void quantizationForward(layer_t *layer, tensor_t *inputTensor, tensor_t *outputTensor,
                         const layerExec_t *exec);

void quantizationBackward(layer_t *layer, tensor_t *forwardInput, tensor_t *loss,
                          tensor_t *propLoss, const layerExec_t *exec);

void quantizationCalcOutputShape(layer_t *layer, shape_t *inputShape, shape_t *outputShape);

/* The op row's sizing functions (the contract is on opForwardScratchFn_t in OpTable.h); k is
 * ignored. */
size_t quantizationForwardScratchBytes(layer_t *layer, tensor_t *const *in, uint8_t k,
                                       tensor_t *out);
size_t quantizationBackwardScratchBytes(layer_t *layer, tensor_t *const *in, uint8_t k,
                                        tensor_t *dy, tensor_t *const *dx, const uint8_t *dxMode);

#endif // QUANTIZATIONLAYER_H
