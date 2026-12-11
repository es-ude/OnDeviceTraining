#ifndef ODT_GELU_H
#define ODT_GELU_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "ArithmeticType.h"
#include "Layer.h"
#include "Tensor.h"

/* The exact GELU, 0.5 x (1 + erf(x / sqrt 2)) (PyTorch nn.GELU(approximate='none'), not the
 * tanh approximation), elementwise over a wire of any shape; the output takes the input's
 * shape (reluCalcOutputShape). */
typedef struct geluConfig {
    arithmetic_t forwardMath;
    arithmetic_t propLossMath;
    quantization_t *outputQ;
    quantization_t *propLossQ;
    bool ownsQuantizations;
} geluConfig_t;

/* The one check of a config, shared by the factory and the loader: each math slot is FLOAT32,
 * SYM_INT32 or BFP. Exits naming `who`. Only ARITH_FLOAT32 runs so far: forward and backward
 * exit on the other two. */
void geluValidateConfig(const geluConfig_t *cfg, const char *who);

/* Both run through the funnel under FLOAT32 math, so any wire dtype the funnel converts is
 * accepted (a SYM wire is fake-quant). Elementwise: the output (dx) may alias the input (dy). */
void geluForward(layer_t *layer, tensor_t *input, tensor_t *output, const layerExec_t *exec);

/* dx = dy (Phi(x) + x phi(x)), x the forward input, which the backward always reads. */
void geluBackward(layer_t *layer, tensor_t *forwardInput, tensor_t *lossGrad, tensor_t *propLoss,
                  const layerExec_t *exec);

/* The op row's sizing functions (the contract is on opForwardScratchFn_t in OpTable.h); k is
 * ignored. */
size_t geluForwardScratchBytes(layer_t *layer, tensor_t *const *in, uint8_t k, tensor_t *out);
size_t geluBackwardScratchBytes(layer_t *layer, tensor_t *const *in, uint8_t k, tensor_t *dy,
                                tensor_t *const *dx, const uint8_t *dxMode);

#endif // ODT_GELU_H
