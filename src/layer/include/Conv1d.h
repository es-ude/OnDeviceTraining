#ifndef ODT_CONV1D_H
#define ODT_CONV1D_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#include "ArithmeticType.h"
#include "Conv1dWeightNorm.h"
#include "ExecuteOp.h"
#include "Kernel.h"
#include "Layer.h"
#include "Tensor.h"

typedef struct conv1dConfig {
    kernel_t *kernel;
    parameter_t *weights; // [Cout, Cin/groups, K]
    parameter_t *bias;    // [Cout] or NULL
    size_t groups;        // must divide Cin and Cout

    arithmetic_t forwardMath;    /* declared forward compute representation */
    arithmetic_t weightGradMath; /* declared weight-grad ARITHMETIC */
    arithmetic_t biasGradMath;   /* declared bias-grad ARITHMETIC */
    arithmetic_t propLossMath;   /* declared dx-wire ARITHMETIC (kernel selection) */

    quantization_t *outputQ;   /* produced forward-wire storage config */
    quantization_t *propLossQ; /* storage config of the produced dx-wire buffer */

    outputMode_t weightGradAccMode; /* weight-grad executeOp accumulate mode */
    outputMode_t biasGradAccMode;   /* bias-grad executeOp accumulate mode */

    bool ownsQuantizations; /* true -> free* will tear down outputQ/propLossQ and their
                               qConfigs */

    bool frozen; /* no parameter-gradient buffers; optimizer collection, state allocation
                    and backward weight/bias-grad ops skip this layer, but input gradients
                    still propagate */

    /* NULL = plain conv. Else weights is the derived w = g * v / ||v||, rewritten by every
     * forward (FLOAT32 math), and weights->grad is the persistent dW of one backward, written
     * fresh; v->grad and g->grad accumulate under weightGradAccMode. v and g train, w does not.
     * Only on a trainable layer. Since every forward, inference included, writes w, concurrent
     * forwards on one weight-normed layer race: give each thread its own layer. */
    conv1dWeightNorm_t *weightNorm;
} conv1dConfig_t;

/*! The geometry contract forward/backward rely on: stride and dilation >= 1, groups dividing
 *  outChannels (inChannels = weight dim 1 * groups divides by construction), kernel size matching
 *  the weight, and a bias of outChannels elements. Call once where a config enters -- the
 *  factory, the config initialiser and the deserializer -- never per step. `who` prefixes the
 *  message. */
void conv1dValidateConfig(const conv1dConfig_t *cfg, const char *who);

void initConv1dConfigWithWeightsAndBias(conv1dConfig_t *conv1dConfig, kernel_t *kernel,
                                        parameter_t *weights, parameter_t *bias, size_t groups,
                                        quantization_t *forwardQ, quantization_t *weightGradQ,
                                        quantization_t *biasGradQ, quantization_t *propLossQ);

void conv1dForward(layer_t *layer, tensor_t *input, tensor_t *output, const layerExec_t *exec);

void conv1dBackward(layer_t *layer, tensor_t *forwardInput, tensor_t *lossGrad, tensor_t *propLoss,
                    const layerExec_t *exec);

/* Weight / bias gradients without the rest of conv1dBackward. Both pairs run the config's own
 * weightGradMath / biasGradMath slot (the name does not choose the arithmetic) and accumulate into
 * cfg->weights->grad / cfg->bias->grad under the layer's accumulate modes (a weight-normed conv
 * writes its dW instead and leaves v and g alone). Under ARITH_BFP the weights must be
 * BFP-stored: conv1dBackward checks it, these entries do not. */
void conv1dCalcWeightGradsSymInt32(conv1dConfig_t *cfg, tensor_t *forwardInput, tensor_t *lossGrad,
                                   const rngKey_t *key);
void conv1dCalcBiasGradsSymInt32(conv1dConfig_t *cfg, tensor_t *lossGrad, const rngKey_t *key);
void conv1dCalcWeightGradsBfp(conv1dConfig_t *cfg, tensor_t *forwardInput, tensor_t *lossGrad,
                              const rngKey_t *key);
void conv1dCalcBiasGradsBfp(conv1dConfig_t *cfg, tensor_t *lossGrad, const rngKey_t *key);

void conv1dCalcOutputShape(layer_t *layer, shape_t *inputShape, shape_t *outputShape);

/* The op row's sizing functions (the contract is on opForwardScratchFn_t in OpTable.h); k is
 * ignored. */
size_t conv1dForwardScratchBytes(layer_t *layer, tensor_t *const *in, uint8_t k, tensor_t *out);
size_t conv1dBackwardScratchBytes(layer_t *layer, tensor_t *const *in, uint8_t k, tensor_t *dy,
                                  tensor_t *const *dx, const uint8_t *dxMode);

#endif // ODT_CONV1D_H
