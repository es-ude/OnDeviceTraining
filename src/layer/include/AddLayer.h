#ifndef ODT_ADD_LAYER_H
#define ODT_ADD_LAYER_H

#include <stdbool.h>
#include <stdint.h>

#include "ArithmeticType.h"
#include "Tensor.h"

typedef struct layer layer_t;
typedef struct layerExec layerExec_t;
typedef struct odtScratch odtScratch_t;
typedef struct rngStream rngStream_t;

/* Elementwise sum of two equally shaped wires, no broadcasting. forwardMath picks the kernel:
 * FLOAT32, the SYM_INT32 fold onto a shared power-of-two scale, or the BFP integer block
 * alignment (docs/conventions/arithmetic-sym.md, arithmetic-bfp.md). */
typedef struct addConfig {
    arithmetic_t forwardMath;
    arithmetic_t propLossMath;
    quantization_t *outputQ;
    quantization_t *propLossQ;
    bool ownsQuantizations;
} addConfig_t;

/* The one config check, shared by addLayerInit and the deserializer: both math slots in
 * {FLOAT32, SYM_INT32, BFP}; both wires set and FLOAT32, SYM_INT32, SYM, ASYM or BFP; an ARITH_BFP
 * forwardMath's outputQ BFP or FLOAT32 (its raw has an epilogue into nothing else), an ARITH_BFP
 * propLossMath's propLossQ BFP (a FLOAT32 dy stages on its widths). It checks declared
 * wires only: the remat wire table checks the wires a model actually feeds in. */
void addValidateConfig(const addConfig_t *cfg, const char *who);

/* SYM_INT32 forward kernel, exposed for kernel tests. Folds each code onto
 * A = 2^(ceil(log2 max(s0, s1)) - F), F = 8, rounding by the raw's (the op's) mode with one draw
 * per input per element, input 0 first; raw = x0' + x1' at scale A, qMaxBits max(b0, b1) + 9.
 * Exits on an input wider than 16 bits or an A outside the canonical scale range. */
void addSymInt32Kernel(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                       const void *ctx, rngStream_t *rs);

/* BFP kernel into a BFP_RAW, exposed for kernel tests. Per raw group E_t = E_top - (30 - mMax),
 * E_top the largest exponent of a nonzero code of either input (0 for an all-zero group); each
 * code enters by bfpAlignPartial (exact left shift, HALF_AWAY right shift). Never draws. */
void addBfpRawKernel(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut, const void *ctx,
                     rngStream_t *rs);

/* in[0..2) have the shape addShape accepted; k is the op's arity (2). */
void addForward(layer_t *layer, tensor_t *const *in, uint8_t k, tensor_t *out,
                const layerExec_t *exec);

/* target += src: the one way a merge adds into an open wire, so ADD's dx accumulate and a remat
 * SUM step share its numerics. A FLOAT32 target adds exactly. A SYM_INT32 (SYM, ASYM) or BFP
 * target runs the forward kernel on {target, src} and rewrites target on a re-fitted grid. It
 * always rounds HALF_AWAY and has no RNG key, so every remat plan produces the same bits. The
 * caller guarantees equal sizes and no SYM/BFP mix (the remat wire table refuses one at init).
 * scratch holds the staged operands and the raw; NULL keeps them on the stack. */
void addAccumulate(tensor_t *src, tensor_t *target, odtScratch_t *scratch);

/* dx[i] = dy (OP_MODE_WRITE) or dx[i] += dy (OP_MODE_ACC), slots in input order, so ADD(y, y)
 * routed to one buffer as WRITE then ACC yields 2 dy. dx[i] == NULL skips the slot. Reads
 * neither in nor the forward output. */
void addBackward(layer_t *layer, tensor_t *const *in, uint8_t k, tensor_t *dy, tensor_t *const *dx,
                 const uint8_t *dxMode, const layerExec_t *exec);

/* The op row's sizing functions (the contract is on opForwardScratchFn_t in OpTable.h). */
size_t addForwardScratchBytes(layer_t *layer, tensor_t *const *in, uint8_t k, tensor_t *out);
size_t addBackwardScratchBytes(layer_t *layer, tensor_t *const *in, uint8_t k, tensor_t *dy,
                               tensor_t *const *dx, const uint8_t *dxMode);

/* The bytes addAccumulate(src, target, scratch) takes from scratch, under the same contract. */
size_t addAccumulateScratchBytes(const tensor_t *src, const tensor_t *target);

/* Exits unless both input shapes are identical (rank, dims, order). */
void addShape(layer_t *layer, const shape_t *const *in, uint8_t k, shape_t *out);

#endif
