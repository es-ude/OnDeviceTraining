#define SOURCE_FILE "OP_TABLE"

#include <stdlib.h>

#include "AdaptiveAvgPool1d.h"
#include "AddLayer.h"
#include "AvgPool1d.h"
#include "BatchNorm1d.h"
#include "ClsPosEmbed.h"
#include "Common.h"
#include "Conv1d.h"
#include "Conv1dTransposed.h"
#include "Conv2d.h"
#include "Gelu.h"
#include "GlobalAvgPool2d.h"
#include "GroupNorm.h"
#include "LayerExec.h"
#include "LayerNorm.h"
#include "Linear.h"
#include "MaxPool1d.h"
#include "MultiHeadAttention.h"
#include "OpTable.h"
#include "QuantizationLayer.h"
#include "Scratch.h"
#include "Softmax.h"

/* The one forward rank rule: every layer keeps its input rank except Flatten, SelectToken and
 * LastStep, which yield rank 2. Dispatches through layerFunctions[] at call time, never
 * a copied pointer, because tests patch that table and the patch must reach
 * every driver. */
static void opUnaryShape(layer_t *layer, const shape_t *const *in, uint8_t k, shape_t *out) {
    (void)k;
    bool rankTwo =
        layer->type == FLATTEN || layer->type == SELECT_TOKEN || layer->type == LAST_STEP;
    out->numberOfDimensions = rankTwo ? 2u : in[0]->numberOfDimensions;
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

size_t opNoScratchForward(layer_t *layer, tensor_t *const *in, uint8_t k, tensor_t *out) {
    (void)layer;
    (void)in;
    (void)k;
    (void)out;
    return 0;
}

size_t opNoScratchBackward(layer_t *layer, tensor_t *const *in, uint8_t k, tensor_t *dy,
                           tensor_t *const *dx, const uint8_t *dxMode) {
    (void)layer;
    (void)in;
    (void)k;
    (void)dy;
    (void)dx;
    (void)dxMode;
    return 0;
}

#define UNARY_ROW(reads, copiesDy, fwdScratch, bwdScratch, measureBits)                            \
    {.forward = opUnaryForward,                                                                    \
     .backward = opUnaryBackward,                                                                  \
     .shape = opUnaryShape,                                                                        \
     .arity = 1u,                                                                                  \
     .readsInputs = (reads),                                                                       \
     .accumulatesDx = false,                                                                       \
     .dxCopiesDy = (copiesDy),                                                                     \
     .forwardScratch = (fwdScratch),                                                               \
     .backwardScratch = (bwdScratch),                                                              \
     .measurable = (measureBits)}
#define UNARY(reads, fwdScratch, bwdScratch, measureBits)                                          \
    UNARY_ROW(reads, false, fwdScratch, bwdScratch, measureBits)
/* A row whose calls run no funnel op and take nothing from a region. */
#define UNARY_NO_SCRATCH(reads) UNARY(reads, opNoScratchForward, opNoScratchBackward, 0u)
/* The scale-transparent layers: Relu, ReLU6 and Dropout mask dy, Flatten copies it. They take
 * nothing from a region. */
#define TRANSPARENT(reads) UNARY_ROW(reads, true, opNoScratchForward, opNoScratchBackward, 0u)
#define OP_MEASURE_BOTH (OP_MEASURE_FORWARD | OP_MEASURE_BACKWARD)

/* measurable (the walk classes): a set bit marks a pure walk, header checks, views and keys
 * around executeOpDesc calls. Clear: BatchNorm1d (both directions read x and the running
 * statistics, the forward updates them), the LayerNorm, GroupNorm and Softmax backwards (their
 * FLOAT32 and SYM arms do data work in the body), the MultiHeadAttention backward (its body holds
 * dQkv and dContext in the region across ops), MaxPool1d (the forward grows the argmax buffer
 * and rewrites its batch dim before the op; the backward checks that batch dim, so on a freshly
 * built layer it exits), QuantizationLayer (every pair but BFP -> BFP converts outside the
 * funnel), and the rows that run no funnel op. */
const opFunctions_t opFunctions[] = {
    /* x feeds only the weight grad (dW from dy and x); a frozen layer skips it. */
    [LINEAR] = UNARY(OP_READS_IF_TRAINABLE, linearForwardScratchBytes, linearBackwardScratchBytes,
                     OP_MEASURE_BOTH),
    [CONV1D] = UNARY(OP_READS_IF_TRAINABLE, conv1dForwardScratchBytes, conv1dBackwardScratchBytes,
                     OP_MEASURE_BOTH),
    [CONV1D_TRANSPOSED] = UNARY(OP_READS_IF_TRAINABLE, conv1dTransposedForwardScratchBytes,
                                conv1dTransposedBackwardScratchBytes, OP_MEASURE_BOTH),
    [CONV2D] = UNARY(OP_READS_IF_TRAINABLE, conv2dForwardScratchBytes, conv2dBackwardScratchBytes,
                     OP_MEASURE_BOTH),
    /* Norms (LayerNorm/GroupNorm/BatchNorm1d) recompute x-hat from x, frozen or not; ReLU
     * and ReLU6 mask dy by x; Softmax recomputes softmax(x) for its Jacobian; GELU's dx
     * = dy (Phi(x) + x phi(x)) reads x. */
    [LAYERNORM] = UNARY(OP_READS_ALWAYS, layerNormForwardScratchBytes,
                        layerNormBackwardScratchBytes, OP_MEASURE_FORWARD),
    [GROUPNORM] = UNARY(OP_READS_ALWAYS, groupNormForwardScratchBytes,
                        groupNormBackwardScratchBytes, OP_MEASURE_FORWARD),
    /* BatchNorm1d's backward runs outside the funnel. */
    [BATCHNORM1D] = UNARY(OP_READS_ALWAYS, batchNorm1dForwardScratchBytes, opNoScratchBackward, 0u),
    [RELU] = TRANSPARENT(OP_READS_ALWAYS),
    [RELU6] = TRANSPARENT(OP_READS_ALWAYS),
    [SOFTMAX] = UNARY(OP_READS_ALWAYS, softmaxForwardScratchBytes, softmaxBackwardScratchBytes,
                      OP_MEASURE_FORWARD),
    [GELU] =
        UNARY(OP_READS_ALWAYS, geluForwardScratchBytes, geluBackwardScratchBytes, OP_MEASURE_BOTH),
    /* Pools route dy by argmax indices or window geometry; Flatten reshapes; Quantization is
     * straight-through; Dropout uses its stored mask and p. */
    [MAXPOOL1D] =
        UNARY(OP_READS_NEVER, maxPool1dForwardScratchBytes, maxPool1dBackwardScratchBytes, 0u),
    [AVGPOOL1D] = UNARY(OP_READS_NEVER, avgPool1dForwardScratchBytes, avgPool1dBackwardScratchBytes,
                        OP_MEASURE_BOTH),
    [ADAPTIVE_AVGPOOL1D] = UNARY(OP_READS_NEVER, adaptiveAvgPool1dForwardScratchBytes,
                                 adaptiveAvgPool1dBackwardScratchBytes, OP_MEASURE_BOTH),
    [GLOBAL_AVGPOOL2D] = UNARY(OP_READS_NEVER, globalAvgPool2dForwardScratchBytes,
                               globalAvgPool2dBackwardScratchBytes, OP_MEASURE_BOTH),
    [FLATTEN] = TRANSPARENT(OP_READS_NEVER),
    [QUANTIZATION] = UNARY(OP_READS_NEVER, quantizationForwardScratchBytes,
                           quantizationBackwardScratchBytes, 0u),
    [DROPOUT] = TRANSPARENT(OP_READS_NEVER),
    /* ClsPosEmbed's dx is dy transposed back and its grads are sums of dy. */
    [CLS_POS_EMBED] = UNARY(OP_READS_NEVER, clsPosEmbedForwardScratchBytes,
                            clsPosEmbedBackwardScratchBytes, OP_MEASURE_BOTH),
    /* SelectToken scatters dy into a zeroed dx shaped by dx itself. Not TRANSPARENT: dx is not
     * a copy of dy (T' times its elements). */
    [SELECT_TOKEN] = UNARY_NO_SCRATCH(OP_READS_NEVER),
    /* LastStep writes dy into time step T - 1 of a zeroed dx shaped by dx itself. Not
     * TRANSPARENT: dx is not a copy of dy (T times its elements) and takes propLossQ. */
    [LAST_STEP] = UNARY_NO_SCRATCH(OP_READS_NEVER),
    /* dWqkv = x^T dQkv reads the input, frozen or not; the rest comes from the saved state. */
    [MULTI_HEAD_ATTENTION] =
        UNARY(OP_READS_ALWAYS, mhaForwardScratchBytes, mhaBackwardScratchBytes, OP_MEASURE_FORWARD),
    /* dx = dy on both slots: no input and no output is read. */
    [ADD] = {.forward = addForward,
             .backward = addBackward,
             .shape = addShape,
             .arity = 2u,
             .readsInputs = OP_READS_NEVER,
             .accumulatesDx = true,
             .dxCopiesDy = false,
             .forwardScratch = addForwardScratchBytes,
             .backwardScratch = addBackwardScratchBytes,
             .measurable = OP_MEASURE_BOTH},
};

_Static_assert(sizeof opFunctions / sizeof opFunctions[0] == LAYER_TYPE_COUNT,
               "one op row per layerType_t member: LAYER_TYPE_COUNT must follow the last member");

size_t opForwardScratchBytes(layer_t *layer, tensor_t *const *in, uint8_t k, tensor_t *out) {
    return opFunctions[layer->type].forwardScratch(layer, in, k, out);
}

size_t opBackwardScratchBytes(layer_t *layer, tensor_t *const *in, uint8_t k, tensor_t *dy,
                              tensor_t *const *dx, const uint8_t *dxMode) {
    return opFunctions[layer->type].backwardScratch(layer, in, k, dy, dx, dxMode);
}

/* The names of the measured entries' refusal. */
static const char *const opTypeNames[] = {
    [LINEAR] = "Linear",
    [RELU] = "ReLU",
    [CONV1D] = "Conv1d",
    [CONV1D_TRANSPOSED] = "Conv1dTransposed",
    [MAXPOOL1D] = "MaxPool1d",
    [AVGPOOL1D] = "AvgPool1d",
    [SOFTMAX] = "Softmax",
    [FLATTEN] = "Flatten",
    [QUANTIZATION] = "QuantizationLayer",
    [ADAPTIVE_AVGPOOL1D] = "AdaptiveAvgPool1d",
    [DROPOUT] = "Dropout",
    [LAYERNORM] = "LayerNorm",
    [GROUPNORM] = "GroupNorm",
    [BATCHNORM1D] = "BatchNorm1d",
    [ADD] = "ADD",
    [CONV2D] = "Conv2d",
    [RELU6] = "ReLU6",
    [GLOBAL_AVGPOOL2D] = "GlobalAvgPool2d",
    [GELU] = "Gelu",
    [CLS_POS_EMBED] = "ClsPosEmbed",
    [SELECT_TOKEN] = "SelectToken",
    [MULTI_HEAD_ATTENTION] = "MultiHeadAttention",
    [LAST_STEP] = "LastStep",
};

_Static_assert(sizeof opTypeNames / sizeof opTypeNames[0] == LAYER_TYPE_COUNT,
               "one name per layerType_t member");

static void opRequireMeasurable(const layer_t *layer, uint8_t bit, const char *direction) {
    if ((opFunctions[layer->type].measurable & bit) == 0) {
        PRINT_ERROR("%s %s: not measurable (its walk works outside the funnel); size it with "
                    "its sizing function",
                    opTypeNames[layer->type], direction);
        exit(1);
    }
}

size_t opForwardScratchBytesMeasured(layer_t *layer, tensor_t *const *in, uint8_t k,
                                     tensor_t *out) {
    opRequireMeasurable(layer, OP_MEASURE_FORWARD, "forward");
    odtScratch_t s;
    odtScratchInitMeasure(&s);
    layerExec_t exec;
    opFunctions[layer->type].forward(layer, in, k, out, layerExecForMeasure(&s, &exec));
    return s.peak;
}

size_t opBackwardScratchBytesMeasured(layer_t *layer, tensor_t *const *in, uint8_t k, tensor_t *dy,
                                      tensor_t *const *dx, const uint8_t *dxMode) {
    opRequireMeasurable(layer, OP_MEASURE_BACKWARD, "backward");
    odtScratch_t s;
    odtScratchInitMeasure(&s);
    layerExec_t exec;
    opFunctions[layer->type].backward(layer, in, k, dy, dx, dxMode, layerExecForMeasure(&s, &exec));
    return s.peak;
}

size_t layerForwardScratchBytes(layer_t *layer, tensor_t *input, tensor_t *output) {
    tensor_t *const in[1] = {input};
    return opForwardScratchBytes(layer, in, 1u, output);
}

size_t layerBackwardScratchBytes(layer_t *layer, tensor_t *forwardInput, tensor_t *loss,
                                 tensor_t *propLoss) {
    tensor_t *const in[1] = {forwardInput};
    tensor_t *const dx[1] = {propLoss};
    const uint8_t dxMode[1] = {OP_MODE_WRITE};
    return opBackwardScratchBytes(layer, in, 1u, loss, dx, dxMode);
}
