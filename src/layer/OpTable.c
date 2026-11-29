#define SOURCE_FILE "OP_TABLE"

#include "OpTable.h"
#include "AddLayer.h"

/* The one forward rank rule: every layer keeps its input rank except Flatten and
 * SelectToken, which yield rank 2. Dispatches through layerFunctions[] at call time, never
 * a copied pointer, because tests patch that table and the patch must reach
 * every driver. */
static void opUnaryShape(layer_t *layer, const shape_t *const *in, uint8_t k, shape_t *out) {
    (void)k;
    out->numberOfDimensions =
        (layer->type == FLATTEN || layer->type == SELECT_TOKEN) ? 2u : in[0]->numberOfDimensions;
    /* Safe cast: calcOutputShapeFn_t predates const and no implementation
     * writes its input shape. */
    layerFunctions[layer->type].calcOutputShape(layer, (shape_t *)in[0], out);
}

/* Like opUnaryShape, index layerFunctions[] per call so a patched slot is reached. */
static void opUnaryForward(layer_t *layer, tensor_t *const *in, uint8_t k, tensor_t *out,
                           const layerExec_t *exec) {
    (void)k;
    layerFunctions[layer->type].forward(layer, in[0], out, exec);
}

/* k and dxMode are ignored: arity is validated at the entry and a unary row is never asked
 * for ACC. dx[0] == NULL passes through as propLoss NULL (a grads-only call). */
static void opUnaryBackward(layer_t *layer, tensor_t *const *in, uint8_t k, tensor_t *dy,
                            tensor_t *const *dx, const uint8_t *dxMode, const layerExec_t *exec) {
    (void)k;
    (void)dxMode;
    layerFunctions[layer->type].backward(layer, in[0], dy, dx[0], exec);
}

#define UNARY_ROW(reads, copiesDy)                                                                 \
    {.forward = opUnaryForward,                                                                    \
     .backward = opUnaryBackward,                                                                  \
     .shape = opUnaryShape,                                                                        \
     .arity = 1u,                                                                                  \
     .readsInputs = (reads),                                                                       \
     .accumulatesDx = false,                                                                       \
     .dxCopiesDy = (copiesDy)}
#define UNARY(reads) UNARY_ROW(reads, false)
/* The scale-transparent layers: Relu, ReLU6 and Dropout mask dy, Flatten copies it. */
#define TRANSPARENT(reads) UNARY_ROW(reads, true)

const opFunctions_t opFunctions[] = {
    /* x feeds only the weight grad (dW from dy and x); a frozen layer skips it. */
    [LINEAR] = UNARY(OP_READS_IF_TRAINABLE),
    [CONV1D] = UNARY(OP_READS_IF_TRAINABLE),
    [CONV1D_TRANSPOSED] = UNARY(OP_READS_IF_TRAINABLE),
    [CONV2D] = UNARY(OP_READS_IF_TRAINABLE),
    /* Norms (LayerNorm/GroupNorm/BatchNorm1d) recompute x-hat from x, frozen or not; ReLU
     * and ReLU6 mask dy by x; Softmax recomputes softmax(x) for its Jacobian; GELU's dx
     * = dy (Phi(x) + x phi(x)) reads x. */
    [LAYERNORM] = UNARY(OP_READS_ALWAYS),
    [GROUPNORM] = UNARY(OP_READS_ALWAYS),
    [BATCHNORM1D] = UNARY(OP_READS_ALWAYS),
    [RELU] = TRANSPARENT(OP_READS_ALWAYS),
    [RELU6] = TRANSPARENT(OP_READS_ALWAYS),
    [SOFTMAX] = UNARY(OP_READS_ALWAYS),
    [GELU] = UNARY(OP_READS_ALWAYS),
    /* Pools route dy by argmax indices or window geometry; Flatten reshapes; Quantization is
     * straight-through; Dropout uses its stored mask and p. */
    [MAXPOOL1D] = UNARY(OP_READS_NEVER),
    [AVGPOOL1D] = UNARY(OP_READS_NEVER),
    [ADAPTIVE_AVGPOOL1D] = UNARY(OP_READS_NEVER),
    [GLOBAL_AVGPOOL2D] = UNARY(OP_READS_NEVER),
    [FLATTEN] = TRANSPARENT(OP_READS_NEVER),
    [QUANTIZATION] = UNARY(OP_READS_NEVER),
    [DROPOUT] = TRANSPARENT(OP_READS_NEVER),
    /* ClsPosEmbed's dx is dy transposed back and its grads are sums of dy. */
    [CLS_POS_EMBED] = UNARY(OP_READS_NEVER),
    /* SelectToken scatters dy into a zeroed dx shaped by dx itself. Not TRANSPARENT: dx is not
     * a copy of dy (T' times its elements). */
    [SELECT_TOKEN] = UNARY(OP_READS_NEVER),
    /* dWqkv = x^T dQkv reads the input, frozen or not; the rest comes from the saved state. */
    [MULTI_HEAD_ATTENTION] = UNARY(OP_READS_ALWAYS),
    /* dx = dy on both slots: no input and no output is read. */
    [ADD] = {.forward = addForward,
             .backward = addBackward,
             .shape = addShape,
             .arity = 2u,
             .readsInputs = OP_READS_NEVER,
             .accumulatesDx = true,
             .dxCopiesDy = false},
};

_Static_assert(sizeof opFunctions / sizeof opFunctions[0] == LAYER_TYPE_COUNT,
               "one op row per layerType_t member: LAYER_TYPE_COUNT must follow the last member");
