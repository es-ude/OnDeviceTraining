#ifndef ODT_ADAPTIVE_AVG_POOL_1D_H
#define ODT_ADAPTIVE_AVG_POOL_1D_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#include "ArithmeticType.h"
#include "Layer.h"
#include "Tensor.h"

typedef struct adaptiveAvgPool1dConfig {
    size_t outputSize;
    arithmetic_t forwardMath;
    arithmetic_t propLossMath;
    quantization_t *outputQ;
    quantization_t *propLossQ;
    bool ownsQuantizations;
} adaptiveAvgPool1dConfig_t;

void initAdaptiveAvgPool1dConfig(adaptiveAvgPool1dConfig_t *cfg, size_t outputSize,
                                 quantization_t *forwardQ, quantization_t *propLossQ);

void adaptiveAvgPool1dForward(layer_t *layer, tensor_t *input, tensor_t *output,
                              const layerExec_t *exec);

void adaptiveAvgPool1dBackward(layer_t *layer, tensor_t *forwardInput, tensor_t *lossGrad,
                               tensor_t *propLoss, const layerExec_t *exec);

void adaptiveAvgPool1dCalcOutputShape(layer_t *layer, shape_t *inputShape, shape_t *outputShape);

/* The op row's sizing functions (the contract is on opForwardScratchFn_t in OpTable.h); k is
 * ignored. */
size_t adaptiveAvgPool1dForwardScratchBytes(layer_t *layer, tensor_t *const *in, uint8_t k,
                                            tensor_t *out);
size_t adaptiveAvgPool1dBackwardScratchBytes(layer_t *layer, tensor_t *const *in, uint8_t k,
                                             tensor_t *dy, tensor_t *const *dx,
                                             const uint8_t *dxMode);

#endif // ODT_ADAPTIVE_AVG_POOL_1D_H
