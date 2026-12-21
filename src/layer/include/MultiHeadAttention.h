#ifndef ODT_MULTI_HEAD_ATTENTION_H
#define ODT_MULTI_HEAD_ATTENTION_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "ArithmeticType.h"
#include "ExecuteOp.h"
#include "Tensor.h"

typedef struct layer layer_t;
typedef struct layerExec layerExec_t;

/* Fused multi-head self-attention, the transformer block's attention half, on [N, T, D]:
 *   qkv = x . wQkv + bQkv            [N T, 3D], columns Q | K | V, head h in columns h dh.. of
 *                                    each block (dh = D / numHeads)
 *   context_h = softmax(Q_h K_h^T / sqrt(dh)) V_h   per sample and head, no mask
 *   y = context . wOut + bOut        [N T, D]
 * Both weights act as y = x . W ([in, out]), the layout the KWT twin exports; this is the
 * transpose of Linear's [out, in] and of torch's in_proj_weight / out_proj.weight.
 *
 * The forward keeps what the backward needs in the config's own buffers, sized for maxRows
 * samples by the factory: one layer instance serves one forward/backward pair at a time. The
 * backward's own buffers (dQkv [N T, 3D], dContext [N T, D], dScores [T, T]) and recompute mode's
 * one-sample [h, T, T] probabilities are taken from the call's scratch region and released before
 * it returns, and the sizing functions count them: a model with L attention layers holds one such
 * set at a time, not L. Without a region the backward puts them on the stack, about N T 4D + T T
 * floats (megabytes at N = 64 on KWT): pass a region for anything but tiny unit-test shapes. */
typedef struct mhaConfig {
    size_t numHeads, embedDim, seqLen, maxRows;
    /* false: probs holds every sample's [h, T, T] probabilities from the forward. true: probs is
     * NULL; forward and backward build one sample's [h, T, T] at a time in the call's region, the
     * backward from the saved qkv (bit-identical grads, no per-layer probs, one more
     * Q K^T + softmax per sample). */
    bool recomputeProbs;
    parameter_t *wQkv; /* [D, 3D] */
    parameter_t *bQkv; /* [3D] or NULL */
    parameter_t *wOut; /* [D, D] */
    parameter_t *bOut; /* [D] or NULL */
    /* Saved state: qkv [maxRows T, 3D], probs [maxRows h, T, T] (store; NULL in recompute mode),
     * context [maxRows T, D]. */
    tensor_t *qkv, *probs, *context;
    /* The GEMM family's slots. The attention core runs in forwardMath in the forward and in
     * propLossMath in the backward. */
    arithmetic_t forwardMath, weightGradMath, biasGradMath, propLossMath;
    quantization_t *outputQ, *propLossQ;
    outputMode_t weightGradAccMode, biasGradAccMode;
    bool ownsQuantizations;
    bool frozen; /* create-time freeze: no grads, the backward writes dx only */
} mhaConfig_t;

/* The one check of a config, shared by the factory and the loader: numHeads divides embedDim;
 * each math slot is FLOAT32, SYM_INT32 or BFP; wQkv [D, 3D], bQkv [3D], wOut [D, D], bOut [D];
 * every saved-state buffer is FLOAT32 and shaped for maxRows and numHeads as documented above
 * (probs is not read in recompute mode). Exits naming `who`. Only ARITH_FLOAT32 runs so far:
 * forward and backward exit on the other two. */
void mhaValidateConfig(const mhaConfig_t *cfg, const char *who);

/* Input and output dense [N, T, D] with N <= maxRows; overwrites the saved state. */
void mhaForward(layer_t *layer, tensor_t *input, tensor_t *output, const layerExec_t *exec);

/* Must follow this layer's forward on the same input: reads its saved state. Adds dWqkv, dbQkv,
 * dWout and dbOut into the grads (skipped when frozen) and writes dx (skipped when propLoss is
 * NULL, a grads-only call). */
void mhaBackward(layer_t *layer, tensor_t *forwardInput, tensor_t *lossGrad, tensor_t *propLoss,
                 const layerExec_t *exec);

/* [N, T, D] -> [N, T, D]; exits unless the input is rank 3 with seqLen tokens of embedDim and
 * N <= maxRows. */
void mhaCalcOutputShape(layer_t *layer, shape_t *inputShape, shape_t *outputShape);

/* The op row's sizing functions (the contract is on opForwardScratchFn_t in OpTable.h); k is
 * ignored. */
size_t mhaForwardScratchBytes(layer_t *layer, tensor_t *const *in, uint8_t k, tensor_t *out);
size_t mhaBackwardScratchBytes(layer_t *layer, tensor_t *const *in, uint8_t k, tensor_t *dy,
                               tensor_t *const *dx, const uint8_t *dxMode);

#endif // ODT_MULTI_HEAD_ATTENTION_H
