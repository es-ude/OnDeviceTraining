#ifndef ODT_OP_TABLE_H
#define ODT_OP_TABLE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "Layer.h"
#include "Tensor.h"

#define OP_TABLE_ROWS ((size_t)LAYER_TYPE_COUNT)

/* in[0..k) are the input shapes; out arrives with caller-owned dimension
 * storage and receives the output shape. */
typedef void (*opShapeFn_t)(layer_t *layer, const shape_t *const *in, uint8_t k, shape_t *out);

/* When a node's backward needs its forward inputs kept alive (or recomputed). */
typedef enum opReads { OP_READS_NEVER = 0, OP_READS_ALWAYS, OP_READS_IF_TRAINABLE } opReads_t;

/* in[0..k) are the node's input wires; out receives its output. */
typedef void (*opForwardFn_t)(layer_t *layer, tensor_t *const *in, uint8_t k, tensor_t *out,
                              const layerExec_t *exec);
/* dx[i] receives the gradient for in[i] in mode dxMode[i]; dx[i] == NULL asks for no dx on
 * that slot (a grads-only call, valid only for param layers -- see backwardFn_t). */
typedef void (*opBackwardFn_t)(layer_t *layer, tensor_t *const *in, uint8_t k, tensor_t *dy,
                               tensor_t *const *dx, const uint8_t *dxMode, const layerExec_t *exec);

/* The sizing functions of an op row: the exact peak bytes the matching forward or backward call
 * takes from its region for these headers and this config (the region's peak after the call,
 * when the region starts empty).
 * - Pure: reads no ->data, writes no header, config, parameter, grad or running statistic, draws
 *   no randomness and does not read cfg->training. Callable any number of times, at any time,
 *   also on a layer no scheduler has placed.
 * - In place means the same tensor_t, or two headers with equal non-NULL data (the views the
 *   Linear and multi-head attention walks build over one buffer).
 * - Built per op from executeOpDescScratchBytes on the bind the walk builds, from the same
 *   opDesc_t. Ops in sequence: the max. A take the layer body holds open across ops is added to
 *   every op it encloses. A take inside a kernel is never added: its arm's kernelScratch owns
 *   it. Every segment is rounded with odtScratchRound.
 * The arguments are those of opForwardFn_t / opBackwardFn_t, without exec. */
typedef size_t (*opForwardScratchFn_t)(layer_t *layer, tensor_t *const *in, uint8_t k,
                                       tensor_t *out);
typedef size_t (*opBackwardScratchFn_t)(layer_t *layer, tensor_t *const *in, uint8_t k,
                                        tensor_t *dy, tensor_t *const *dx, const uint8_t *dxMode);

/* opFunctions_t.measurable: the direction's walk is pure. It reads no ->data and runs no kernel
 * outside executeOpDesc, writes no header, config or state outside it, and needs no key or stream
 * the measuring exec lacks. It is valid on a freshly built layer: it checks no state a forward
 * builds (a measured init runs no forward first). Run on a measuring region it then takes nothing
 * outside the funnel, so the region's peak is the call's size. A clear bit means: size the
 * direction by its function. */
#define OP_MEASURE_FORWARD 0x1u
#define OP_MEASURE_BACKWARD 0x2u

typedef struct opFunctions {
    opForwardFn_t forward;
    opBackwardFn_t backward;
    opShapeFn_t shape;
    uint8_t arity;       /* number of input buffers a node of this op reads */
    uint8_t readsInputs; /* opReads_t: whether backward reads the forward inputs */
    bool accumulatesDx;  /* backward can add into an open dx wire (OP_MODE_ACC) */
    bool dxCopiesDy;     /* backward writes dy's values (masked or scaled) in dy's format, so its
                            dx wire carries dy's config, not the layer's propLossQ */
    opForwardScratchFn_t forwardScratch;
    opBackwardScratchFn_t backwardScratch;
    uint8_t measurable; /* OP_MEASURE_* bits */
} opFunctions_t;

/* Indexed by layerType_t. const so it stays flash-resident; the rows dispatch
 * through the mutable layerFunctions[] at call time. */
extern const opFunctions_t opFunctions[];

/* The region bytes of a node's forward / backward call: its row's sizing function. dx[i] NULL
 * asks for no dx on that slot. */
size_t opForwardScratchBytes(layer_t *layer, tensor_t *const *in, uint8_t k, tensor_t *out);
size_t opBackwardScratchBytes(layer_t *layer, tensor_t *const *in, uint8_t k, tensor_t *dy,
                              tensor_t *const *dx, const uint8_t *dxMode);

/* The same size, got by running the row's own forward / backward on these headers under a
 * measuring region and the measuring exec (layerExecForMeasure): its peak. For a scheduler's
 * optional measure mode and for cross-checking the functions. Nothing is written and nothing is
 * drawn. Exits naming the layer type and direction when the row's bit is clear. */
size_t opForwardScratchBytesMeasured(layer_t *layer, tensor_t *const *in, uint8_t k, tensor_t *out);
size_t opBackwardScratchBytesMeasured(layer_t *layer, tensor_t *const *in, uint8_t k, tensor_t *dy,
                                      tensor_t *const *dx, const uint8_t *dxMode);

/* The unary forms, for a chain layer's forward(layer, input, output) and backward(layer,
 * forwardInput, loss, propLoss) calls; propLoss NULL sizes a grads-only call. */
size_t layerForwardScratchBytes(layer_t *layer, tensor_t *input, tensor_t *output);
size_t layerBackwardScratchBytes(layer_t *layer, tensor_t *forwardInput, tensor_t *loss,
                                 tensor_t *propLoss);

/* The sizing functions of a row whose calls take nothing from the region. */
size_t opNoScratchForward(layer_t *layer, tensor_t *const *in, uint8_t k, tensor_t *out);
size_t opNoScratchBackward(layer_t *layer, tensor_t *const *in, uint8_t k, tensor_t *dy,
                           tensor_t *const *dx, const uint8_t *dxMode);

#endif
