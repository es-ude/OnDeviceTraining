#ifndef ODT_CLS_POS_EMBED_H
#define ODT_CLS_POS_EMBED_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "ArithmeticType.h"
#include "Layer.h"
#include "Tensor.h"

/* The ViT/KWT token front end: the channels-first patch features of a Conv1d projection,
 * [N, D, T], become T + 1 tokens [N, T + 1, D]. Token 0 is the learned class token, every
 * token gets its learned position row:
 *   out[n, 0, :] = classToken + posEmbed[0], out[n, t + 1, d] = in[n, d, t] + posEmbed[t + 1, d].
 * T comes from the input; the posEmbed rows fix it at T + 1. */
typedef struct clsPosEmbedConfig {
    parameter_t *classToken; /* [D] */
    parameter_t *posEmbed;   /* [T + 1, D] */
    arithmetic_t forwardMath;
    arithmetic_t propLossMath; /* also drives the two grad ops */
    quantization_t *outputQ;
    quantization_t *propLossQ;
    bool ownsQuantizations;
    bool frozen; /* create-time freeze: no grads, backward writes dx only */
} clsPosEmbedConfig_t;

/* The one check of a config, shared by the factory and the loader: each math slot is FLOAT32,
 * SYM_INT32 or BFP; classToken is [D], posEmbed [rows, D] with rows >= 2. The rows-vs-input
 * rule (rows = T + 1) needs the input, so clsPosEmbedCalcOutputShape checks it. Exits naming
 * `who`. Only ARITH_FLOAT32 runs so far: forward and backward exit on the other two. */
void clsPosEmbedValidateConfig(const clsPosEmbedConfig_t *cfg, const char *who);

/* Both wires dense. The output cannot alias the input (the transpose moves elements). */
void clsPosEmbedForward(layer_t *layer, tensor_t *input, tensor_t *output, const layerExec_t *exec);

/* dCls += sum_n dy[n, 0, :], dPos += sum_n dy[n] (skipped when frozen), dx[n, d, t] =
 * dy[n, t + 1, d] (skipped when propLoss is NULL, a grads-only call). Never reads forwardInput,
 * which may be NULL: the remat plan frees it (OP_READS_NEVER). */
void clsPosEmbedBackward(layer_t *layer, tensor_t *forwardInput, tensor_t *lossGrad,
                         tensor_t *propLoss, const layerExec_t *exec);

/* [N, D, T] -> [N, T + 1, D]; exits unless the input is rank 3 with D channels and the posEmbed
 * rows equal T + 1. */
void clsPosEmbedCalcOutputShape(layer_t *layer, shape_t *inputShape, shape_t *outputShape);

/* The op row's sizing functions (the contract is on opForwardScratchFn_t in OpTable.h); k is
 * ignored. */
size_t clsPosEmbedForwardScratchBytes(layer_t *layer, tensor_t *const *in, uint8_t k,
                                      tensor_t *out);
size_t clsPosEmbedBackwardScratchBytes(layer_t *layer, tensor_t *const *in, uint8_t k, tensor_t *dy,
                                       tensor_t *const *dx, const uint8_t *dxMode);

#endif // ODT_CLS_POS_EMBED_H
