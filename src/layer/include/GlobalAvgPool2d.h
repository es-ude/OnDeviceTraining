#ifndef ODT_GLOBAL_AVG_POOL_2D_H
#define ODT_GLOBAL_AVG_POOL_2D_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "ArithmeticType.h"
#include "Layer.h"
#include "Tensor.h"

/* [N, C, H, W] -> [N, C, 1, 1], the mean of each plane (PyTorch AdaptiveAvgPool2d(1)); a
 * following Flatten gives [N, C]. The config holds no geometry: H and W come from the wires at
 * every call, so one layer serves any spatial size. Under BFP math H * W must be a power of two
 * (the mean is an exponent shift); the forward and backward check it, since the factory does
 * not know the area. */
typedef struct globalAvgPool2dConfig {
    arithmetic_t forwardMath;
    arithmetic_t propLossMath;
    quantization_t *outputQ;
    quantization_t *propLossQ;
    bool ownsQuantizations;
} globalAvgPool2dConfig_t;

/* The one check of a config, shared by the factory and the loader: each math slot is FLOAT32,
 * SYM_INT32 or BFP, and a BFP slot has a BFP wire config (its staging widths come from it).
 * Exits naming `who`. */
void globalAvgPool2dValidateConfig(const globalAvgPool2dConfig_t *cfg, const char *who);

void globalAvgPool2dForward(layer_t *layer, tensor_t *input, tensor_t *output,
                            const layerExec_t *exec);

/* forwardInput is unused and may be NULL: dx = dy / (H * W) takes its geometry from propLoss. */
void globalAvgPool2dBackward(layer_t *layer, tensor_t *forwardInput, tensor_t *lossGrad,
                             tensor_t *propLoss, const layerExec_t *exec);

void globalAvgPool2dCalcOutputShape(layer_t *layer, shape_t *inputShape, shape_t *outputShape);

/* The op row's sizing functions (the contract is on opForwardScratchFn_t in OpTable.h); k is
 * ignored. */
size_t globalAvgPool2dForwardScratchBytes(layer_t *layer, tensor_t *const *in, uint8_t k,
                                          tensor_t *out);
size_t globalAvgPool2dBackwardScratchBytes(layer_t *layer, tensor_t *const *in, uint8_t k,
                                           tensor_t *dy, tensor_t *const *dx,
                                           const uint8_t *dxMode);

#endif // ODT_GLOBAL_AVG_POOL_2D_H
