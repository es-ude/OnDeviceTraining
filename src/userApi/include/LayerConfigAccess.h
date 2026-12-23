#ifndef ODT_LAYER_CONFIG_ACCESS_H
#define ODT_LAYER_CONFIG_ACCESS_H

#include <stdbool.h>

#include "ArithmeticType.h"
#include "Layer.h"

/* Uniform per-layer-type accessors (docs/conventions/arithmetic-sym.md). The
 * layerType_t switch over a layer's declared wire configs and arithmetic lives
 * here and nowhere else -- every consumer that needs a layer's produced-wire
 * storage config, declared forward arithmetic, its FLOAT32-only status or its
 * backward read-set goes through these functions instead of re-deriving its
 * own switch. Every function expects a factory- or loader-built layer. */

/* Produced forward-wire storage config (dtype + qConfig for the layer's
 * output tensor). NULL for Flatten — it has no per-layer quantization;
 * callers fall back to the upstream tensor's own quantization (passthrough). */
quantization_t *layerOutputQ(layer_t *layer);

/* Producer's declared backward config for the dx wire it emits. NULL
 * for Flatten -> passthrough of the upstream dtype (callers fall back to the
 * upstream tensor's quantization, e.g. the remat wire table's inherited GRAD
 * headers). Relu, ReLU6 and Dropout return their propLossQ, but remat ignores it: their dx
 * carries dy's config (dxCopiesDy, remat D63). */
quantization_t *backwardWireQ(layer_t *layer);

/* The model head under CrossEntropy (ruling R2, arithmetic-bfp.md section
 * 14): CE's backward IS the combined Softmax + CE gradient p - y, so the
 * last layer must be a SOFTMAX (anything else fails fast, naming `what`),
 * and its config declares the head -- (forwardMath, propLossMath, outputQ,
 * propLossQ), propLossQ being the loss-grad wire. A head without any BFP is
 * unchecked (FLOAT32, SYM_INT32 models, as before). With any BFP it must be
 * exactly one of
 *   bfp:   ARITH_BFP, ARITH_BFP, BFP, BFP (integer Softmax, integer p - y);
 *   float: ARITH_FLOAT32, ARITH_FLOAT32, FLOAT32, any (float Softmax and
 *          p - y, ONE conversion onto the loss-grad wire);
 * any other mix -- e.g. an integer Softmax with a float CE gradient -- fails
 * fast. There is no default: the config IS the choice. */
void requireCrossEntropyHead(layer_t *last, const char *what);

/* true iff `last` is a SOFTMAX whose head tuple holds any BFP (an
 * ARITH_BFP math slot or a BFP outputQ / propLossQ): exactly the heads
 * requireCrossEntropyHead checks, i.e. the bfp head and the float head onto
 * a BFP loss-grad wire. Only such a head seeds the backward on its propLossQ
 * (the remat wire table); every other CrossEntropy seed inherits the model
 * output's wire, with propLossQ unused, as before the BFP heads existed. */
bool crossEntropyHeadDeclaresBfp(const layer_t *last);

/* Declared forward compute representation. Flatten and Quantization (a pure
 * conversion node) have no consumed arithmetic -> {ARITH_FLOAT32, HALF_AWAY},
 * matching arithmeticFromQuantizationOrDefault(NULL). */
arithmetic_t layerForwardMath(layer_t *layer);

/* FLOAT32-only gate for stacked training: true iff every arithmetic the layer
 * declares (forwardMath, propLossMath and, for the GEMM family,
 * weightGradMath/biasGradMath), both wire storage configs (outputQ, propLossQ)
 * and the param + grad storage of every parameter are FLOAT32. NULL wire
 * configs (passthrough), a NULL bias (bias-less) and NULL grads (frozen) count
 * as FLOAT32; Flatten and BatchNorm1d (FLOAT32-only by construction) are true,
 * Quantization false. */
bool layerIsFloat32Only(layer_t *layer);

/* The first non-FLOAT32 field layerIsFloat32Only would reject, as a static
 * string ("forwardMath", "weights.grad", "gamma.param", ...), or NULL when the
 * layer passes -- the "offending field" of the stacked-training error. */
const char *layerNonFloat32Field(layer_t *layer);

/* Read-set rule (remat): true iff the layer's backward, whenever
 * the driver runs it, reads its forward input's data or data-dependent
 * metadata (SYM scale, BFP exponents). Linear/Conv1d/Conv1dTransposed read it
 * only for the weight grad, so a frozen one does not; the norms read it
 * frozen or not. false: the backward may be handed an input whose data is
 * NULL. */
bool layerBackwardReadsInput(const layer_t *layer);

/* Recompute rule (remat): true iff the layer's training forward updates
 * layer state that a second forward on the same input would update again, so
 * a plan must never recompute it. Only a BatchNorm1d that tracks running
 * statistics and is not frozen: every training forward moves its running
 * mean, running variance and batch counter. Dropout's mask, MaxPool's argmax
 * and a weight-normed Conv1d's w (from v and g, which only an optimizer step
 * changes) are rewritten with the same values by a forward with the same input
 * and key, so they count as false. Reads the config, never the momentary
 * `training` flag: plans are built outside a training call. */
bool layerForwardUpdatesState(const layer_t *layer);

/* Forward-cost class (remat): an analytic multiply-accumulate count of one
 * forward of the layer on inElements input and outElements output elements
 * (the batch included), the same for every dtype. The remat plan sums it over
 * the forwards and the recomputes of a training call (its report). A GEMM
 * layer counts one per weight an output reads (Conv1dTransposed: an input), a
 * pool its window per output (the adaptive pool its input once), a norm,
 * Softmax, ReLU, Dropout or Quantization one per output, Flatten nothing. A
 * proxy, not a cycle count. A count above SIZE_MAX exits. */
size_t layerForwardCost(const layer_t *layer, size_t inElements, size_t outElements);

/* Forward-only variant for stacked evaluation: the first non-FLOAT32 among
 * forwardMath, outputQ and every parameter's storage, or NULL. Backward
 * arithmetic, the prop-loss wire and grad storage are ignored -- evaluation
 * never runs them. */
const char *layerForwardNonFloat32Field(layer_t *layer);

/* Setup gate for the scale-transparent layers (Relu, Relu6, Dropout, Flatten, SelectToken,
 * LastStep). Their SYM-class paths copy codes from the wire they read (src) into the wire they
 * write (dst) without restoring them to dst's declared width (a packed write keeps the low bits),
 * and the accumulator guard trusts every declared width. Call once per wire pair when the wires
 * are set up, never per element. When the layer is scale-transparent and both configs are of the
 * SYM class (SYM_INT32 qMaxBits, SYM / ASYM qBits) it exits naming the layer if dst is declared
 * narrower than src, or if only one side is ASYM (the copy keeps the zero point); every other
 * pair passes. direction ("forward"/"backward") only names the pair in the message. */
void requireTransparentCopyWidth(const layer_t *layer, size_t index, const char *direction,
                                 const quantization_t *src, const quantization_t *dst);

#endif // ODT_LAYER_CONFIG_ACCESS_H
