#define SOURCE_FILE "LAYER_CONFIG_ACCESS"

#include <stdint.h>
#include <stdlib.h>

#include "AdaptiveAvgPool1d.h"
#include "AddLayer.h"
#include "AvgPool1d.h"
#include "BatchNorm1d.h"
#include "CheckedSize.h"
#include "ClsPosEmbed.h"
#include "Common.h"
#include "Conv1d.h"
#include "Conv1dTransposed.h"
#include "Conv2d.h"
#include "Dropout.h"
#include "Gelu.h"
#include "GlobalAvgPool2d.h"
#include "GroupNorm.h"
#include "LastStep.h"
#include "LayerConfigAccess.h"
#include "LayerNorm.h"
#include "Linear.h"
#include "MaxPool1d.h"
#include "MultiHeadAttention.h"
#include "OpTable.h"
#include "QuantizationLayer.h"
#include "Relu.h"
#include "SelectToken.h"
#include "Softmax.h"

/* Flatten/Quantization/SelectToken/LastStep have no consumed arithmetic -- the universal float
 * bridge, matching arithmeticFromQuantizationOrDefault(NULL). */
static const arithmetic_t NO_ARITHMETIC = {.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY};

/* The switches below name every layerType_t (-Werror=switch catches a new one); this ends
 * them for a value outside the enum. */
static _Noreturn void unknownLayerType(const char *fn, layerType_t type) {
    PRINT_ERROR("%s: unknown layer type %d", fn, (int)type);
    exit(1);
}

quantization_t *layerOutputQ(layer_t *layer) {
    switch (layer->type) {
    case LINEAR:
        return layer->config->linear->outputQ;
    case RELU:
    case RELU6:
        return layer->config->relu->outputQ;
    case SOFTMAX:
        return layer->config->softmax->outputQ;
    case FLATTEN:
        // Flatten has no per-layer quantization; output dtype equals input dtype.
        return NULL;
    case CONV1D:
        return layer->config->conv1d->outputQ;
    case CONV1D_TRANSPOSED:
        return layer->config->conv1dTransposed->outputQ;
    case CONV2D:
        return layer->config->conv2d->outputQ;
    case MAXPOOL1D:
        return layer->config->maxPool1d->outputQ;
    case AVGPOOL1D:
        return layer->config->avgPool1d->outputQ;
    case ADAPTIVE_AVGPOOL1D:
        return layer->config->adaptiveAvgPool1d->outputQ;
    case GLOBAL_AVGPOOL2D:
        return layer->config->globalAvgPool2d->outputQ;
    case GELU:
        return layer->config->gelu->outputQ;
    case CLS_POS_EMBED:
        return layer->config->clsPosEmbed->outputQ;
    case SELECT_TOKEN:
        return layer->config->selectToken->outputQ;
    case MULTI_HEAD_ATTENTION:
        return layer->config->mha->outputQ;
    case LAST_STEP:
        return layer->config->lastStep->outputQ;
    case DROPOUT:
        return layer->config->dropout->outputQ;
    case LAYERNORM:
        return layer->config->layerNorm->outputQ;
    case GROUPNORM:
        return layer->config->groupNorm->outputQ;
    case BATCHNORM1D:
        return layer->config->batchNorm1d->outputQ;
    case QUANTIZATION:
        return layer->config->quantization->outputQ;
    case ADD:
        return layer->config->add->outputQ;
    }
    unknownLayerType(__func__, layer->type);
}

static const char *headArithName(arithmeticType_t t) {
    switch (t) {
    case ARITH_FLOAT32:
        return "ARITH_FLOAT32";
    case ARITH_SYM_INT32:
        return "ARITH_SYM_INT32";
    case ARITH_BFP:
        return "ARITH_BFP";
    default:
        return "?";
    }
}

static bool headWireIs(const quantization_t *q, qtype_t t) {
    return q != NULL && q->type == t;
}

bool crossEntropyHeadDeclaresBfp(const layer_t *last) {
    if (last == NULL || last->type != SOFTMAX) {
        return false;
    }
    const softmaxConfig_t *cfg = last->config->softmax;
    return cfg->forwardMath.type == ARITH_BFP || cfg->propLossMath.type == ARITH_BFP ||
           headWireIs(cfg->outputQ, BFP) || headWireIs(cfg->propLossQ, BFP);
}

void requireCrossEntropyHead(layer_t *last, const char *what) {
    if (last == NULL || last->type != SOFTMAX) {
        PRINT_ERROR("%s: CrossEntropy skips the last layer's backward (its gradient is the "
                    "combined Softmax + CrossEntropy p - y), so the model must end in a SOFTMAX "
                    "layer; got %s",
                    what, last == NULL ? "an empty model" : "another layer type");
        exit(1);
    }
    const softmaxConfig_t *cfg = last->config->softmax;
    arithmeticType_t fwd = cfg->forwardMath.type;
    arithmeticType_t bwd = cfg->propLossMath.type;
    if (!crossEntropyHeadDeclaresBfp(last)) {
        return;
    }
    bool bfpHead = fwd == ARITH_BFP && bwd == ARITH_BFP && headWireIs(cfg->outputQ, BFP) &&
                   headWireIs(cfg->propLossQ, BFP);
    bool floatHead = fwd == ARITH_FLOAT32 && bwd == ARITH_FLOAT32 &&
                     headWireIs(cfg->outputQ, FLOAT32) && cfg->propLossQ != NULL;
    if (!bfpHead && !floatHead) {
        PRINT_ERROR("%s: the CrossEntropy head (the last Softmax: forwardMath %s, propLossMath %s, "
                    "outputQ dtype %d, propLossQ dtype %d) is neither the bfp head (ARITH_BFP, "
                    "ARITH_BFP, BFP, BFP: integer Softmax and integer p - y) nor the float head "
                    "(ARITH_FLOAT32, ARITH_FLOAT32, FLOAT32, any loss-grad wire: float Softmax "
                    "and p - y, one conversion onto the wire)",
                    what, headArithName(fwd), headArithName(bwd),
                    cfg->outputQ != NULL ? (int)cfg->outputQ->type : -1,
                    cfg->propLossQ != NULL ? (int)cfg->propLossQ->type : -1);
        exit(1);
    }
}

/* NULL = no declared config (Flatten) -> passthrough of the upstream dtype. The loss-grad seed
 * takes the last Softmax's propLossQ only under CrossEntropy with a BFP-declaring head
 * (crossEntropyHeadDeclaresBfp, the remat wire table); otherwise it inherits the model output's
 * dtype. */
quantization_t *backwardWireQ(layer_t *layer) {
    switch (layer->type) {
    case LINEAR:
        return layer->config->linear->propLossQ;
    case CONV1D:
        return layer->config->conv1d->propLossQ;
    case CONV1D_TRANSPOSED:
        return layer->config->conv1dTransposed->propLossQ;
    case CONV2D:
        return layer->config->conv2d->propLossQ;
    case MAXPOOL1D:
        return layer->config->maxPool1d->propLossQ;
    case AVGPOOL1D:
        return layer->config->avgPool1d->propLossQ;
    case ADAPTIVE_AVGPOOL1D:
        return layer->config->adaptiveAvgPool1d->propLossQ;
    case GLOBAL_AVGPOOL2D:
        return layer->config->globalAvgPool2d->propLossQ;
    case GELU:
        return layer->config->gelu->propLossQ;
    case CLS_POS_EMBED:
        return layer->config->clsPosEmbed->propLossQ;
    case SELECT_TOKEN:
        return layer->config->selectToken->propLossQ;
    case MULTI_HEAD_ATTENTION:
        return layer->config->mha->propLossQ;
    case LAST_STEP:
        return layer->config->lastStep->propLossQ;
    case RELU:
    case RELU6:
        return layer->config->relu->propLossQ;
    case SOFTMAX:
        return layer->config->softmax->propLossQ;
    case DROPOUT:
        return layer->config->dropout->propLossQ;
    case LAYERNORM:
        return layer->config->layerNorm->propLossQ;
    case GROUPNORM:
        return layer->config->groupNorm->propLossQ;
    case BATCHNORM1D:
        return layer->config->batchNorm1d->propLossQ;
    case QUANTIZATION:
        return layer->config->quantization->propLossQ;
    case ADD:
        return layer->config->add->propLossQ;
    case FLATTEN:
        return NULL;
    }
    unknownLayerType(__func__, layer->type);
}

arithmetic_t layerForwardMath(layer_t *layer) {
    switch (layer->type) {
    case LINEAR:
        return layer->config->linear->forwardMath;
    case RELU:
    case RELU6:
        return layer->config->relu->forwardMath;
    case SOFTMAX:
        return layer->config->softmax->forwardMath;
    case FLATTEN:
        return NO_ARITHMETIC;
    case CONV1D:
        return layer->config->conv1d->forwardMath;
    case CONV1D_TRANSPOSED:
        return layer->config->conv1dTransposed->forwardMath;
    case CONV2D:
        return layer->config->conv2d->forwardMath;
    case MAXPOOL1D:
        return layer->config->maxPool1d->forwardMath;
    case AVGPOOL1D:
        return layer->config->avgPool1d->forwardMath;
    case ADAPTIVE_AVGPOOL1D:
        return layer->config->adaptiveAvgPool1d->forwardMath;
    case GLOBAL_AVGPOOL2D:
        return layer->config->globalAvgPool2d->forwardMath;
    case GELU:
        return layer->config->gelu->forwardMath;
    case CLS_POS_EMBED:
        return layer->config->clsPosEmbed->forwardMath;
    case SELECT_TOKEN:
        return NO_ARITHMETIC;
    case MULTI_HEAD_ATTENTION:
        return layer->config->mha->forwardMath;
    case LAST_STEP:
        return NO_ARITHMETIC;
    case DROPOUT:
        return layer->config->dropout->forwardMath;
    case LAYERNORM:
        return layer->config->layerNorm->forwardMath;
    case GROUPNORM:
        return layer->config->groupNorm->forwardMath;
    case BATCHNORM1D:
        return layer->config->batchNorm1d->forwardMath;
    case QUANTIZATION:
        // Pure conversion node: no consumed arithmetic.
        return NO_ARITHMETIC;
    case ADD:
        return layer->config->add->forwardMath;
    }
    unknownLayerType(__func__, layer->type);
}

/* ---- FLOAT32-only gate ----------------------------------------------------
 * Stacked training (microBatchSize > 1) is FLOAT32-only: every declared
 * arithmetic, every storage config and every parameter/grad tensor must be
 * FLOAT32. Stacked evaluation only runs forwards, so its variant (forwardOnly)
 * skips the backward-only slots: propLossMath, propLossQ, the grad arithmetics
 * and grad storage. NULL means "not declared" and never fails the gate: a NULL
 * wire config is the upstream-dtype passthrough, a NULL bias is a bias-less
 * layer, a NULL grad is a frozen layer. */

static bool mathIsFloat32(arithmetic_t a) {
    return a.type == ARITH_FLOAT32;
}

static bool storageIsFloat32(const quantization_t *q) {
    return q == NULL || q->type == FLOAT32;
}

/* The four slots every layer except Flatten/Quantization declares. */
static const char *wireNonFloat32(arithmetic_t forwardMath, arithmetic_t propLossMath,
                                  const quantization_t *outputQ, const quantization_t *propLossQ,
                                  bool forwardOnly) {
    if (!mathIsFloat32(forwardMath)) {
        return "forwardMath";
    }
    if (!forwardOnly && !mathIsFloat32(propLossMath)) {
        return "propLossMath";
    }
    if (!storageIsFloat32(outputQ)) {
        return "outputQ";
    }
    if (!forwardOnly && !storageIsFloat32(propLossQ)) {
        return "propLossQ";
    }
    return NULL;
}

static const char *paramNonFloat32(const parameter_t *p, const char *paramField,
                                   const char *gradField, bool forwardOnly) {
    if (p == NULL) {
        return NULL;
    }
    if (!storageIsFloat32(p->param->quantization)) {
        return paramField;
    }
    if (!forwardOnly && p->grad != NULL && !storageIsFloat32(p->grad->quantization)) {
        return gradField;
    }
    return NULL;
}

/* Linear / Conv1d / Conv1dTransposed / Conv2d: the GEMM family declares per-op grad
 * arithmetic on top of the wire slots. */
static const char *gemmNonFloat32(arithmetic_t forwardMath, arithmetic_t weightGradMath,
                                  arithmetic_t biasGradMath, arithmetic_t propLossMath,
                                  const quantization_t *outputQ, const quantization_t *propLossQ,
                                  const parameter_t *weights, const parameter_t *bias,
                                  bool forwardOnly) {
    if (!forwardOnly && !mathIsFloat32(weightGradMath)) {
        return "weightGradMath";
    }
    if (!forwardOnly && !mathIsFloat32(biasGradMath)) {
        return "biasGradMath";
    }
    const char *field = wireNonFloat32(forwardMath, propLossMath, outputQ, propLossQ, forwardOnly);
    if (field == NULL) {
        field = paramNonFloat32(weights, "weights.param", "weights.grad", forwardOnly);
    }
    if (field == NULL) {
        field = paramNonFloat32(bias, "bias.param", "bias.grad", forwardOnly);
    }
    return field;
}

/* LayerNorm / GroupNorm: no separate grad arithmetic -- propLossMath also
 * drives the dgamma/dbeta ops (LayerNorm.c backward, the executeOp calls with
 * .arithmetic = cfg->propLossMath). */
static const char *normNonFloat32(arithmetic_t forwardMath, arithmetic_t propLossMath,
                                  const quantization_t *outputQ, const quantization_t *propLossQ,
                                  const parameter_t *gamma, const parameter_t *beta,
                                  bool forwardOnly) {
    const char *field = wireNonFloat32(forwardMath, propLossMath, outputQ, propLossQ, forwardOnly);
    if (field == NULL) {
        field = paramNonFloat32(gamma, "gamma.param", "gamma.grad", forwardOnly);
    }
    if (field == NULL) {
        field = paramNonFloat32(beta, "beta.param", "beta.grad", forwardOnly);
    }
    return field;
}

static const char *nonFloat32Field(layer_t *layer, bool forwardOnly) {
    switch (layer->type) {
    case LINEAR: {
        const linearConfig_t *c = layer->config->linear;
        return gemmNonFloat32(c->forwardMath, c->weightGradMath, c->biasGradMath, c->propLossMath,
                              c->outputQ, c->propLossQ, c->weights, c->bias, forwardOnly);
    }
    case CONV1D: {
        const conv1dConfig_t *c = layer->config->conv1d;
        const char *field =
            gemmNonFloat32(c->forwardMath, c->weightGradMath, c->biasGradMath, c->propLossMath,
                           c->outputQ, c->propLossQ, c->weights, c->bias, forwardOnly);
        /* Under weight norm, weights is the derived w, FLOAT32 whatever the settings; v (with the
         * configured grad storage) and g are what the forward reads and the optimizer trains. */
        if (field == NULL && c->weightNorm != NULL) {
            field = paramNonFloat32(c->weightNorm->v, "weightNorm.v.param", "weightNorm.v.grad",
                                    forwardOnly);
        }
        if (field == NULL && c->weightNorm != NULL) {
            field = paramNonFloat32(c->weightNorm->g, "weightNorm.g.param", "weightNorm.g.grad",
                                    forwardOnly);
        }
        return field;
    }
    case CONV1D_TRANSPOSED: {
        const conv1dTransposedConfig_t *c = layer->config->conv1dTransposed;
        return gemmNonFloat32(c->forwardMath, c->weightGradMath, c->biasGradMath, c->propLossMath,
                              c->outputQ, c->propLossQ, c->weights, c->bias, forwardOnly);
    }
    case CONV2D: {
        const conv2dConfig_t *c = layer->config->conv2d;
        return gemmNonFloat32(c->forwardMath, c->weightGradMath, c->biasGradMath, c->propLossMath,
                              c->outputQ, c->propLossQ, c->weights, c->bias, forwardOnly);
    }
    case LAYERNORM: {
        const layerNormConfig_t *c = layer->config->layerNorm;
        return normNonFloat32(c->forwardMath, c->propLossMath, c->outputQ, c->propLossQ, c->gamma,
                              c->beta, forwardOnly);
    }
    case GROUPNORM: {
        const groupNormConfig_t *c = layer->config->groupNorm;
        return normNonFloat32(c->forwardMath, c->propLossMath, c->outputQ, c->propLossQ, c->gamma,
                              c->beta, forwardOnly);
    }
    case BATCHNORM1D:
        return NULL; /* the factory and the loader admit only FLOAT32 */
    case RELU:
    case RELU6: {
        const reluConfig_t *c = layer->config->relu;
        return wireNonFloat32(c->forwardMath, c->propLossMath, c->outputQ, c->propLossQ,
                              forwardOnly);
    }
    case SOFTMAX: {
        const softmaxConfig_t *c = layer->config->softmax;
        return wireNonFloat32(c->forwardMath, c->propLossMath, c->outputQ, c->propLossQ,
                              forwardOnly);
    }
    case MAXPOOL1D: {
        /* argmaxIndices is INT32 index state, not a value wire -- not gated. */
        const maxPool1dConfig_t *c = layer->config->maxPool1d;
        return wireNonFloat32(c->forwardMath, c->propLossMath, c->outputQ, c->propLossQ,
                              forwardOnly);
    }
    case AVGPOOL1D: {
        const avgPool1dConfig_t *c = layer->config->avgPool1d;
        return wireNonFloat32(c->forwardMath, c->propLossMath, c->outputQ, c->propLossQ,
                              forwardOnly);
    }
    case ADAPTIVE_AVGPOOL1D: {
        const adaptiveAvgPool1dConfig_t *c = layer->config->adaptiveAvgPool1d;
        return wireNonFloat32(c->forwardMath, c->propLossMath, c->outputQ, c->propLossQ,
                              forwardOnly);
    }
    case GLOBAL_AVGPOOL2D: {
        const globalAvgPool2dConfig_t *c = layer->config->globalAvgPool2d;
        return wireNonFloat32(c->forwardMath, c->propLossMath, c->outputQ, c->propLossQ,
                              forwardOnly);
    }
    case GELU: {
        const geluConfig_t *c = layer->config->gelu;
        return wireNonFloat32(c->forwardMath, c->propLossMath, c->outputQ, c->propLossQ,
                              forwardOnly);
    }
    case CLS_POS_EMBED: {
        /* propLossMath also drives the two grad ops, as in the norms. */
        const clsPosEmbedConfig_t *c = layer->config->clsPosEmbed;
        const char *field =
            wireNonFloat32(c->forwardMath, c->propLossMath, c->outputQ, c->propLossQ, forwardOnly);
        if (field == NULL) {
            field =
                paramNonFloat32(c->classToken, "classToken.param", "classToken.grad", forwardOnly);
        }
        if (field == NULL) {
            field = paramNonFloat32(c->posEmbed, "posEmbed.param", "posEmbed.grad", forwardOnly);
        }
        return field;
    }
    case DROPOUT: {
        /* The BOOL mask is not a value wire -- not gated (its element count
         * is Dropout's own guard, which fails fast at m > 1). */
        const dropoutConfig_t *c = layer->config->dropout;
        return wireNonFloat32(c->forwardMath, c->propLossMath, c->outputQ, c->propLossQ,
                              forwardOnly);
    }
    case FLATTEN:
        return NULL; /* no per-layer config: pure passthrough */
    case SELECT_TOKEN: {
        const selectTokenConfig_t *c = layer->config->selectToken;
        return wireNonFloat32(NO_ARITHMETIC, NO_ARITHMETIC, c->outputQ, c->propLossQ, forwardOnly);
    }
    case LAST_STEP: {
        const lastStepConfig_t *c = layer->config->lastStep;
        return wireNonFloat32(NO_ARITHMETIC, NO_ARITHMETIC, c->outputQ, c->propLossQ, forwardOnly);
    }
    case MULTI_HEAD_ATTENTION: {
        /* The saved state is FLOAT32 by construction (mhaValidateConfig). */
        const mhaConfig_t *c = layer->config->mha;
        const char *field =
            gemmNonFloat32(c->forwardMath, c->weightGradMath, c->biasGradMath, c->propLossMath,
                           c->outputQ, c->propLossQ, NULL, NULL, forwardOnly);
        if (field == NULL) {
            field = paramNonFloat32(c->wQkv, "wQkv.param", "wQkv.grad", forwardOnly);
        }
        if (field == NULL) {
            field = paramNonFloat32(c->bQkv, "bQkv.param", "bQkv.grad", forwardOnly);
        }
        if (field == NULL) {
            field = paramNonFloat32(c->wOut, "wOut.param", "wOut.grad", forwardOnly);
        }
        if (field == NULL) {
            field = paramNonFloat32(c->bOut, "bOut.param", "bOut.grad", forwardOnly);
        }
        return field;
    }
    case ADD: {
        const addConfig_t *c = layer->config->add;
        return wireNonFloat32(c->forwardMath, c->propLossMath, c->outputQ, c->propLossQ,
                              forwardOnly);
    }
    case QUANTIZATION:
        return "layerType QUANTIZATION (a conversion node)";
    }
    unknownLayerType(__func__, layer->type);
}

const char *layerNonFloat32Field(layer_t *layer) {
    return nonFloat32Field(layer, false);
}

const char *layerForwardNonFloat32Field(layer_t *layer) {
    return nonFloat32Field(layer, true);
}

bool layerIsFloat32Only(layer_t *layer) {
    return layerNonFloat32Field(layer) == NULL;
}

/* The reason per group sits on the opFunctions[] rows (OpTable.c). A new layer
 * type needs its own row: a wrong `false` lets the remat plan free an input the
 * backward still reads. */
bool layerBackwardReadsInput(const layer_t *layer) {
    switch ((opReads_t)opFunctions[layer->type].readsInputs) {
    case OP_READS_ALWAYS:
        return true;
    case OP_READS_IF_TRAINABLE:
        return !layerIsFrozen(layer);
    case OP_READS_NEVER:
        break;
    }
    return false;
}

/* A new layer type needs its own row: a wrong `false` lets a plan recompute a
 * forward whose state update then runs twice. */
bool layerForwardUpdatesState(const layer_t *layer) {
    switch (layer->type) {
    case BATCHNORM1D: {
        const batchNorm1dConfig_t *c = layer->config->batchNorm1d;
        return c->trackRunningStats && !c->frozen;
    }
    case LINEAR:
    case CONV1D:
    case CONV1D_TRANSPOSED:
    case CONV2D:
    case LAYERNORM:
    case GROUPNORM:
    case RELU:
    case RELU6:
    case GELU:
    case CLS_POS_EMBED:
    case SELECT_TOKEN:
    case LAST_STEP:
    case MULTI_HEAD_ATTENTION:
    case SOFTMAX:
    case MAXPOOL1D:
    case AVGPOOL1D:
    case ADAPTIVE_AVGPOOL1D:
    case GLOBAL_AVGPOOL2D:
    case FLATTEN:
    case QUANTIZATION:
    case DROPOUT:
    case ADD:
        return false;
    }
    unknownLayerType(__func__, layer->type);
}

/* A wrapped product would report a recompute as nearly free. */
static size_t forwardCostProduct(const layer_t *layer, size_t a, size_t b) {
    size_t product;
    if (!checkedMulSize(a, b, &product)) {
        PRINT_ERROR("layerForwardCost: the forward cost of layerType_t %d overflows size_t",
                    (int)layer->type);
        exit(1);
    }
    return product;
}

/* A new layer type needs its own row: a silent 0 would hide the cost of
 * recomputing it. */
size_t layerForwardCost(const layer_t *layer, size_t inElements, size_t outElements) {
    switch (layer->type) {
    /* Weights [outF, inF]: inF per output element. */
    case LINEAR: {
        const shape_t *w = layer->config->linear->weights->param->shape;
        return forwardCostProduct(layer, outElements, w->dimensions[1]);
    }
    /* Weights [Cout, Cin/groups, K]: (Cin/groups) * K per output element. */
    case CONV1D: {
        const shape_t *w = layer->config->conv1d->weights->param->shape;
        return forwardCostProduct(layer, forwardCostProduct(layer, outElements, w->dimensions[1]),
                                  w->dimensions[2]);
    }
    /* Weights [Cout, Cin/groups, kH, kW]: (Cin/groups) * kH * kW per output element. */
    case CONV2D: {
        const shape_t *w = layer->config->conv2d->weights->param->shape;
        return forwardCostProduct(
            layer,
            forwardCostProduct(layer, forwardCostProduct(layer, outElements, w->dimensions[1]),
                               w->dimensions[2]),
            w->dimensions[3]);
    }
    /* Weights [Cin, Cout/groups, K]: each input element scatters into
     * (Cout/groups) * K outputs. */
    case CONV1D_TRANSPOSED: {
        const shape_t *w = layer->config->conv1dTransposed->weights->param->shape;
        return forwardCostProduct(layer, forwardCostProduct(layer, inElements, w->dimensions[1]),
                                  w->dimensions[2]);
    }
    case MAXPOOL1D:
        return forwardCostProduct(layer, outElements, layer->config->maxPool1d->kernel->size);
    case AVGPOOL1D:
        return forwardCostProduct(layer, outElements, layer->config->avgPool1d->kernel->size);
    /* Its windows cover the input; where outputSize does not divide the
     * length they overlap, which the class does not count. The global pool's
     * one window per plane covers it exactly. */
    case ADAPTIVE_AVGPOOL1D:
    case GLOBAL_AVGPOOL2D:
        return inElements;
    case LAYERNORM:
    case GROUPNORM:
    case BATCHNORM1D:
    case SOFTMAX:
    case RELU:
    case RELU6:
    case GELU:
    case DROPOUT:
    case QUANTIZATION:
    case ADD:
    /* One add per output element: (T + 1) D per sample. */
    case CLS_POS_EMBED:
    /* One copy per output element: D per sample. */
    case SELECT_TOKEN:
    /* One copy per output element: C per sample. */
    case LAST_STEP:
        return outElements;
    /* Per sample: the Q/K/V projection T D 3D, the scores Q K^T and the context P V 2 T T D over
     * all heads, the out projection T D D. */
    case MULTI_HEAD_ATTENTION: {
        const mhaConfig_t *c = layer->config->mha;
        size_t rows = inElements / c->embedDim;
        size_t samples = rows / c->seqLen;
        size_t projection = forwardCostProduct(layer, forwardCostProduct(layer, rows, c->embedDim),
                                               4u * c->embedDim);
        size_t core = forwardCostProduct(
            layer,
            forwardCostProduct(layer, forwardCostProduct(layer, samples, 2u * c->seqLen),
                               c->seqLen),
            c->embedDim);
        size_t total;
        if (!checkedAddSize(projection, core, &total)) {
            PRINT_ERROR("layerForwardCost: the forward cost of layerType_t %d overflows size_t",
                        (int)layer->type);
            exit(1);
        }
        return total;
    }
    case FLATTEN:
        return 0u;
    }
    unknownLayerType(__func__, layer->type);
}

static const char *scaleTransparentName(layerType_t type) {
    switch (type) {
    case RELU:
        return "Relu";
    case RELU6:
        return "Relu6";
    case DROPOUT:
        return "Dropout";
    case FLATTEN:
        return "Flatten";
    case SELECT_TOKEN:
        return "SelectToken";
    case LAST_STEP:
        return "LastStep";
    default:
        return NULL;
    }
}

static bool isSymClassQ(const quantization_t *q) {
    return q->type == SYM_INT32 || q->type == SYM || q->type == ASYM;
}

/* The declared code width of a SYM-class config. */
static uint8_t symClassBits(const quantization_t *q) {
    switch (q->type) {
    case SYM_INT32:
        return ((const symInt32QConfig_t *)q->qConfig)->qMaxBits;
    case SYM:
        return ((const symQConfig_t *)q->qConfig)->qBits;
    default:
        return ((const asymQConfig_t *)q->qConfig)->qBits;
    }
}

static const char *symClassWidthName(const quantization_t *q) {
    switch (q->type) {
    case SYM_INT32:
        return "SYM_INT32 qMaxBits";
    case SYM:
        return "SYM qBits";
    default:
        return "ASYM qBits";
    }
}

void requireTransparentCopyWidth(const layer_t *layer, size_t index, const char *direction,
                                 const quantization_t *src, const quantization_t *dst) {
    const char *name = scaleTransparentName(layer->type);
    if (name == NULL || !isSymClassQ(src) || !isSymClassQ(dst)) {
        return;
    }
    if ((src->type == ASYM) != (dst->type == ASYM)) {
        PRINT_ERROR("layer %zu (%s) %s: one of its wires is ASYM and the other is not (dtypes %d "
                    "and %d) -- the layer copies codes with their zero point, so declare both "
                    "wires ASYM or neither",
                    index, name, direction, (int)src->type, (int)dst->type);
        exit(1);
    }
    uint8_t srcBits = symClassBits(src);
    uint8_t dstBits = symClassBits(dst);
    if (dstBits < srcBits) {
        PRINT_ERROR("layer %zu (%s) %s: its destination wire is declared %s %u, narrower than its "
                    "source wire's %u -- the layer copies codes verbatim, so declare the "
                    "destination at least %u bits wide",
                    index, name, direction, symClassWidthName(dst), (unsigned)dstBits,
                    (unsigned)srcBits, (unsigned)srcBits);
        exit(1);
    }
}
