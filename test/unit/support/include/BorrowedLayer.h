#ifndef ODT_TEST_BORROWED_LAYER_H
#define ODT_TEST_BORROWED_LAYER_H

/*
 * Hand-wired layer builders (test-only): the built layer owns the parameters it
 * is given; only q / lq (and a stack kernel, see the conv builders) stay with
 * the fixture.
 *
 * The public factories (linearLayerInit, conv1dLayerInit, ...) always allocate
 * and randomly initialize their own FLOAT32 parameters (requireFloat32 in
 * LayerCommon.c). That gate is by design (#270): user code reaches
 * SYM_INT32-native params through FLOAT32 init + requantizeTensorInPlace()
 * (see examples/mixed_width_mlp) or through the LayerNorm/GroupNorm
 * constant-fill factories — not through a factory knob. Tests, however, need
 * what no public path should offer: exact hand-seeded parameter values,
 * SYM_INT32-native (or sub-byte SYM grad) storage built by the fixture, and
 * shapes decoupled from any real inFeatures/outFeatures pairing. These
 * builders wire the layer config directly from fixture-built parameter_t's —
 * replicating the deleted *LayerInitLegacy(weights, bias, q, q, q, q)
 * uniform-Q shape: the single q (caller-owned, ownsQuantizations=false)
 * covers forward + all backward math and the produced outputQ/propLossQ wires.
 *
 * Ownership is the factories' rule: the built layer owns the parameters it is
 * given (heap parameter_t's, each wired into one layer only); tear it down with
 * the public free<Type>Layer and do not step an optimizer over it afterwards.
 * The fixture keeps owning q / lq and frees them itself.
 */

#include "ArithmeticType.h"
#include "Conv1d.h"
#include "Conv2d.h"
#include "Layer.h"
#include "LayerQuant.h"
#include "Linear.h"
#include "StorageApi.h"

static inline layer_t *buildBorrowedLinearLayer(parameter_t *weights, parameter_t *bias,
                                                quantization_t *q) {
    linearConfig_t *cfg = reserveMemory(sizeof(linearConfig_t));
    cfg->weights = weights;
    cfg->bias = bias;
    cfg->forwardMath = arithmeticFromQuantization(q);
    cfg->weightGradMath = arithmeticFromQuantization(q);
    cfg->biasGradMath = arithmeticFromQuantization(q);
    cfg->propLossMath = arithmeticFromQuantization(q);
    cfg->outputQ = q;
    cfg->propLossQ = q;
    /* Hand-wired configs skip the factory's mode validation, so set valid modes here. */
    cfg->weightGradAccMode = OUT_ACC_DYNAMIC_RESCALE;
    cfg->biasGradAccMode = OUT_ACC_FIXED_SCALE;
    cfg->ownsQuantizations = false;
    layerConfig_t *layerCfg = reserveMemory(sizeof(layerConfig_t));
    layerCfg->linear = cfg;
    layer_t *layer = reserveMemory(sizeof(layer_t));
    initLayer(layer, LINEAR, layerCfg);
    return layer;
}

/*! Conv1d analogue at an explicit `groups`; goes straight through
 *  initConv1dConfigWithWeightsAndBias. freeConv1dLayer frees the kernel_t too:
 *  pass a reserveMemory'd one to tear down with it; a fixture that passes a stack
 *  kernel keeps it alive past the layer and frees the layer by hand. Weight shape
 *  must be [Cout, Cin/groups, K] — the factory's own channel-consistency guards
 *  still apply. */
static inline layer_t *buildBorrowedConv1dLayerGrouped(parameter_t *weights, parameter_t *bias,
                                                       kernel_t *kernel, size_t groups,
                                                       quantization_t *q) {
    conv1dConfig_t *cfg = reserveMemory(sizeof(conv1dConfig_t));
    initConv1dConfigWithWeightsAndBias(cfg, kernel, weights, bias, groups, q, q, q, q);
    layerConfig_t *layerCfg = reserveMemory(sizeof(layerConfig_t));
    layerCfg->conv1d = cfg;
    layer_t *layer = reserveMemory(sizeof(layer_t));
    initLayer(layer, CONV1D, layerCfg);
    return layer;
}

/*! groups==1 shorthand (the overwhelmingly common fixture shape). */
static inline layer_t *buildBorrowedConv1dLayer(parameter_t *weights, parameter_t *bias,
                                                kernel_t *kernel, quantization_t *q) {
    return buildBorrowedConv1dLayerGrouped(weights, bias, kernel, 1u, q);
}

/*! Conv2d at an explicit `groups` and a per-axis kernel (the factory is square only). Every
 *  arithmetic slot, both wire configs and both accumulate modes come from `lq`; its storage
 *  slots are ignored (the parameters come built). freeConv2dLayer frees the kernel too, the
 *  same rule as buildBorrowedConv1dLayerGrouped; weights are [Cout, Cin/groups, kH, kW]. */
static inline layer_t *buildBorrowedConv2dLayer(parameter_t *weights, parameter_t *bias,
                                                kernel2d_t *kernel, size_t groups,
                                                layerQuant_t *lq) {
    conv2dConfig_t *cfg = reserveMemory(sizeof(conv2dConfig_t));
    initConv2dConfigWithWeightsAndBias(cfg, kernel, weights, bias, groups, lq->outputQ, NULL, NULL,
                                       lq->propLossQ);
    cfg->forwardMath = lq->forwardMath;
    cfg->weightGradMath = lq->weightGradMath;
    cfg->biasGradMath = lq->biasGradMath;
    cfg->propLossMath = lq->propLossMath;
    cfg->weightGradAccMode = lq->weightGradAccMode;
    cfg->biasGradAccMode = lq->biasGradAccMode;
    layerConfig_t *layerCfg = reserveMemory(sizeof(layerConfig_t));
    layerCfg->conv2d = cfg;
    layer_t *layer = reserveMemory(sizeof(layer_t));
    initLayer(layer, CONV2D, layerCfg);
    return layer;
}

#endif /* ODT_TEST_BORROWED_LAYER_H */
