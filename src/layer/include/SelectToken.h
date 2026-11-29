#ifndef ODT_SELECT_TOKEN_H
#define ODT_SELECT_TOKEN_H

#include <stdbool.h>
#include <stddef.h>

#include "Layer.h"
#include "Tensor.h"

/* The ViT/KWT head's token pick: [N, T', D] -> [N, D], row tokenIndex of every sample (0 = the
 * class token). A scale-transparent copy outside the executeOp funnel, like Flatten: no
 * arithmetic slots, the output wire keeps the input's dtype and grid, so declare outputQ as the
 * input's config. */
typedef struct selectTokenConfig {
    size_t tokenIndex;
    quantization_t *outputQ;
    quantization_t *propLossQ;
    bool ownsQuantizations;
} selectTokenConfig_t;

/* Both wires dense, FLOAT32 only so far (SYM_INT32 and BFP exit, naming SelectToken). */
void selectTokenForward(layer_t *layer, tensor_t *input, tensor_t *output, const layerExec_t *exec);

/* dx = 0 except row tokenIndex of each sample, which takes dy; the whole dx buffer is written,
 * so it may start as garbage. The geometry comes from propLoss, which is required; forwardInput
 * is never read and may be NULL (OP_READS_NEVER). */
void selectTokenBackward(layer_t *layer, tensor_t *forwardInput, tensor_t *lossGrad,
                         tensor_t *propLoss, const layerExec_t *exec);

/* [N, T', D] -> [N, D]; exits unless the input is rank 3 and tokenIndex < T'. */
void selectTokenCalcOutputShape(layer_t *layer, shape_t *inputShape, shape_t *outputShape);

#endif // ODT_SELECT_TOKEN_H
