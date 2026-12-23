#ifndef ODT_LAYER_H
#define ODT_LAYER_H

#include <stdbool.h>
#include <stddef.h>

#include "Tensor.h"

typedef struct linearConfig linearConfig_t;
typedef struct reluConfig reluConfig_t;
typedef struct softmaxConfig softmaxConfig_t;
typedef struct conv1dConfig conv1dConfig_t;
typedef struct conv1dTransposedConfig conv1dTransposedConfig_t;
typedef struct maxPool1dConfig maxPool1dConfig_t;
typedef struct avgPool1dConfig avgPool1dConfig_t;
typedef struct adaptiveAvgPool1dConfig adaptiveAvgPool1dConfig_t;
typedef struct dropoutConfig dropoutConfig_t;
typedef struct layerNormConfig layerNormConfig_t;
typedef struct groupNormConfig groupNormConfig_t;
typedef struct batchNorm1dConfig batchNorm1dConfig_t;
typedef struct addConfig addConfig_t;
typedef struct conv2dConfig conv2dConfig_t;
typedef struct globalAvgPool2dConfig globalAvgPool2dConfig_t;
typedef struct geluConfig geluConfig_t;
typedef struct clsPosEmbedConfig clsPosEmbedConfig_t;
typedef struct selectTokenConfig selectTokenConfig_t;
typedef struct mhaConfig mhaConfig_t;
typedef struct lastStepConfig lastStepConfig_t;
typedef struct quantizationConfig quantizationConfig_t;

/* WIRE FORMAT -- append-only. The serialized layer record's uint8 tag is this
 * enum's POSITION (src/serial/Serialize.c). Never insert or reorder members:
 * that renumbers the tail and silently corrupts every previously serialized
 * model. Append new members after the last one, move LAYER_TYPE_COUNT to the
 * new last member, add the member's opFunctions[] and layerFunctions[] rows
 * and extend the wire-tag pins in test/unit/serial/UnitTestSerialize.c. */
typedef enum layerType {
    LINEAR,
    RELU,
    CONV1D,
    CONV1D_TRANSPOSED,
    MAXPOOL1D,
    AVGPOOL1D,
    SOFTMAX,
    FLATTEN,
    QUANTIZATION,
    ADAPTIVE_AVGPOOL1D,
    DROPOUT,
    LAYERNORM,
    GROUPNORM,
    BATCHNORM1D,
    ADD,
    CONV2D,
    RELU6,
    GLOBAL_AVGPOOL2D,
    GELU,
    CLS_POS_EMBED,
    SELECT_TOKEN,
    MULTI_HEAD_ATTENTION,
    LAST_STEP
} layerType_t;

/* The member count, outside the enum so exhaustive layer-type switches need no sentinel arm.
 * It bounds every table indexed by type: the tables' size asserts (Layer.c, OpTable.c) fail
 * when a row is added but this still names the old last member. */
#define LAYER_TYPE_COUNT (LAST_STEP + 1)

/* How a step touches one operand wire. WRITE opens a wire (a node's dx at its buffer's first
 * contribution); ACC adds into an already open one. READ also marks a slot that writes nothing. */
typedef enum opMode { OP_MODE_READ = 0, OP_MODE_META, OP_MODE_WRITE, OP_MODE_ACC } opMode_t;

typedef union layerConfig {
    linearConfig_t *linear;
    reluConfig_t *relu;
    softmaxConfig_t *softmax;
    conv1dConfig_t *conv1d;
    conv1dTransposedConfig_t *conv1dTransposed;
    maxPool1dConfig_t *maxPool1d;
    avgPool1dConfig_t *avgPool1d;
    adaptiveAvgPool1dConfig_t *adaptiveAvgPool1d;
    dropoutConfig_t *dropout;
    layerNormConfig_t *layerNorm;
    groupNormConfig_t *groupNorm;
    batchNorm1dConfig_t *batchNorm1d;
    addConfig_t *add;
    quantizationConfig_t *quantization;
    conv2dConfig_t *conv2d;
    globalAvgPool2dConfig_t *globalAvgPool2d;
    geluConfig_t *gelu;
    clsPosEmbedConfig_t *clsPosEmbed;
    selectTokenConfig_t *selectToken;
    mhaConfig_t *mha;
    lastStepConfig_t *lastStep;
} layerConfig_t;

typedef struct layer {
    layerType_t type;
    layerConfig_t *config;
} layer_t;

/* Pointer-only use: the identical typedef lives in LayerExec.h (C11 allows the
 * repetition), so this header needs no RNG include path. */
typedef struct layerExec layerExec_t;

/* exec: the layer's execution context (LayerExec.h); NULL = no randomness. */
typedef void (*forwardFn_t)(layer_t *layer, tensor_t *inputTensor, tensor_t *outputTensor,
                            const layerExec_t *exec);
/*! Parameter-layer backwards accept NULL propLoss for gradients only. Other backwards require
 *  a buffer unless their own contract explicitly permits NULL. */
typedef void (*backwardFn_t)(layer_t *layer, tensor_t *forwardInput, tensor_t *loss,
                             tensor_t *propLoss, const layerExec_t *exec);
typedef void (*calcOutputShapeFn_t)(layer_t *layer, shape_t *inputShape, shape_t *outputShape);

typedef struct layerFunctions {
    forwardFn_t forward;
    backwardFn_t backward;
    calcOutputShapeFn_t calcOutputShape;
} layerFunctions_t;

extern layerFunctions_t layerFunctions[];

void initLayer(layer_t *layer, layerType_t layerType, layerConfig_t *config);

/*! Whether `layer` was frozen at create time: true for LINEAR/CONV1D/CONV1D_TRANSPOSED/CONV2D/
 *  LAYERNORM/GROUPNORM/BATCHNORM1D/CLS_POS_EMBED/MULTI_HEAD_ATTENTION configs with
 *  `frozen == true`, false for every other layer type. */
bool layerIsFrozen(const layer_t *layer);

/*! The two parameters of a param layer: weight/bias (Linear, Conv1d,
 *  Conv1dTransposed, Conv2d; bias may be NULL), gamma/beta (LayerNorm, GroupNorm,
 *  BatchNorm1d), classToken/posEmbed (ClsPosEmbed) or, for MultiHeadAttention, its two projection
 *  weights wQkv/wOut: two slots cannot hold its four tensors, so its biases are reached only
 *  through forEachTrainableParameter (a trace of the pair misses them). A weight-normed Conv1d
 *  returns its derived w as of the last forward (grad: the last backward's dW) and bias; its
 *  trained v and g are reached only through forEachTrainableParameter. After optimizerStep that
 *  w is one step behind v and g until the next forward, so export v and g, or run a forward
 *  first. Frozen layers still return theirs. Param-free layers return false and leave both
 *  outputs untouched -- including a non-affine BatchNorm1d, which is config-bearing but has no
 *  gamma/beta. */
bool layerParameters(const layer_t *layer, parameter_t **weightOut, parameter_t **biasOut);

#endif
