#ifndef ODT_CONV2D_H
#define ODT_CONV2D_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#include "ArithmeticType.h"
#include "ExecuteOp.h"
#include "Kernel.h"
#include "Layer.h"
#include "Tensor.h"

typedef struct conv2dConfig {
    kernel2d_t *kernel;
    parameter_t *weights; // [Cout, Cin/groups, kH, kW]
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
} conv2dConfig_t;

/*! The geometry contract the Conv2d kernels trust: stride >= 1 and dilation == 1 on both axes
 *  (the kernels have no dilation), groups dividing outChannels (inChannels = weight dim 1 *
 *  groups divides by construction; conv2dCalcOutputShape checks it against the input), kernel
 *  sizes matching weight dims 2 and 3, and a bias of outChannels elements. Call once where a
 *  config enters -- the factory, the config initialiser and the deserializer -- never per
 *  step. `who` prefixes the message. */
void conv2dValidateConfig(const conv2dConfig_t *cfg, const char *who);

/*! Config-level constructor with caller-owned kernel and parameters, both of which must outlive
 *  the layer. The route for per-axis (non-square) geometry, which the factory does not offer,
 *  and for test fixtures with hand-seeded or non-FLOAT32 parameters. Each arithmetic slot
 *  derives from its quantization; outputQ = forwardQ. */
void initConv2dConfigWithWeightsAndBias(conv2dConfig_t *cfg, kernel2d_t *kernel,
                                        parameter_t *weights, parameter_t *bias, size_t groups,
                                        quantization_t *forwardQ, quantization_t *weightGradQ,
                                        quantization_t *biasGradQ, quantization_t *propLossQ);

/*! FLOAT32 arithmetic only so far; the other arithmetics fail fast. */
void conv2dForward(layer_t *layer, tensor_t *input, tensor_t *output, const layerExec_t *exec);

/*! propLoss == NULL computes the parameter grads only. */
void conv2dBackward(layer_t *layer, tensor_t *forwardInput, tensor_t *lossGrad, tensor_t *propLoss,
                    const layerExec_t *exec);

void conv2dCalcOutputShape(layer_t *layer, shape_t *inputShape, shape_t *outputShape);

/* The op row's sizing functions (the contract is on opForwardScratchFn_t in OpTable.h); k is
 * ignored. */
size_t conv2dForwardScratchBytes(layer_t *layer, tensor_t *const *in, uint8_t k, tensor_t *out);
size_t conv2dBackwardScratchBytes(layer_t *layer, tensor_t *const *in, uint8_t k, tensor_t *dy,
                                  tensor_t *const *dx, const uint8_t *dxMode);

#endif // ODT_CONV2D_H
