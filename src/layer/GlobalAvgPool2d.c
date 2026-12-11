#define SOURCE_FILE "ODT_GLOBAL_AVG_POOL_2D"

#include <stdlib.h>

#include "GlobalAvgPool2d.h"

#include "ArithmeticType.h"
#include "AvgPool1d.h"
#include "Common.h"
#include "Kernel.h"
#include "Layer.h"
#include "LayerWireGuards.h"
#include "Quantization.h"
#include "Tensor.h"

static bool isPoolArithmetic(arithmeticType_t type) {
    return type == ARITH_FLOAT32 || type == ARITH_SYM_INT32 || type == ARITH_BFP;
}

void globalAvgPool2dValidateConfig(const globalAvgPool2dConfig_t *cfg, const char *who) {
    if (!isPoolArithmetic(cfg->forwardMath.type) || !isPoolArithmetic(cfg->propLossMath.type)) {
        PRINT_ERROR("%s: forwardMath and propLossMath must be ARITH_FLOAT32, ARITH_SYM_INT32 or "
                    "ARITH_BFP (got %d, %d)",
                    who, (int)cfg->forwardMath.type, (int)cfg->propLossMath.type);
        exit(1);
    }
    if (cfg->forwardMath.type == ARITH_BFP && cfg->outputQ->type != BFP) {
        PRINT_ERROR("%s: ARITH_BFP forwardMath requires a BFP-typed outputQ", who);
        exit(1);
    }
    if (cfg->propLossMath.type == ARITH_BFP && cfg->propLossQ->type != BFP) {
        PRINT_ERROR("%s: ARITH_BFP propLossMath requires a BFP-typed propLossQ", who);
        exit(1);
    }
}

/* The global pool is one AvgPool1d over each flattened plane: kernel = stride = H * W, VALID,
 * so every row of the [N, C, H * W] view yields one output. AvgPool1d brings all three
 * arithmetics, its wire guards and its op keys (forward 0, dx 1). Everything here lives in the
 * caller's frame and the shared config is only read: layers may run on several threads. */
typedef struct planePool {
    kernel_t kernel;
    avgPool1dConfig_t cfg;
    layerConfig_t layerCfg;
    layer_t layer;
} planePool_t;

static void planePoolInit(planePool_t *p, const globalAvgPool2dConfig_t *cfg, size_t area) {
    initKernel(&p->kernel, area, VALID, 1, area);
    p->cfg = (avgPool1dConfig_t){.kernel = &p->kernel,
                                 .forwardMath = cfg->forwardMath,
                                 .propLossMath = cfg->propLossMath,
                                 .outputQ = cfg->outputQ,
                                 .propLossQ = cfg->propLossQ,
                                 .ownsQuantizations = false};
    p->layerCfg.avgPool1d = &p->cfg;
    p->layer = (layer_t){.type = AVGPOOL1D, .config = &p->layerCfg};
}

/* A rank-3 [n, c, len] view of a dense rank-4 wire: same bytes, same quantization (the funnel
 * writes the run-time scale or exponents through it). */
typedef struct rank3View {
    size_t dims[3];
    size_t order[3];
    shape_t shape;
    tensor_t tensor;
} rank3View_t;

static void rank3ViewInit(rank3View_t *v, const tensor_t *t, size_t n, size_t c, size_t len) {
    v->dims[0] = n;
    v->dims[1] = c;
    v->dims[2] = len;
    setOrderOfDimsForNewTensor(3, v->order);
    v->shape =
        (shape_t){.numberOfDimensions = 3, .dimensions = v->dims, .orderOfDimensions = v->order};
    v->tensor = *t;
    v->tensor.shape = &v->shape;
}

void globalAvgPool2dForward(layer_t *layer, tensor_t *input, tensor_t *output,
                            const layerExec_t *exec) {
    const globalAvgPool2dConfig_t *cfg = layer->config->globalAvgPool2d;
    size_t outDims[4];
    size_t outOrder[4];
    shape_t outExpected = {.dimensions = outDims, .orderOfDimensions = outOrder};
    globalAvgPool2dCalcOutputShape(layer, input->shape, &outExpected);
    /* The views drop the 4D order, so both wires must be dense. */
    layerRequireDenseWire(input, input->shape, "GlobalAvgPool2d forward", "input");
    layerRequireDenseWire(output, &outExpected, "GlobalAvgPool2d forward", "output");

    const size_t *d = input->shape->dimensions;
    size_t area = d[2] * d[3];
    if (cfg->forwardMath.type == ARITH_BFP) {
        (void)avgPool1dBfpLog2Divisor(area, "GlobalAvgPool2d forward BFP");
    }
    planePool_t pool;
    planePoolInit(&pool, cfg, area);
    rank3View_t in;
    rank3View_t out;
    rank3ViewInit(&in, input, d[0], d[1], area);
    rank3ViewInit(&out, output, d[0], d[1], 1);
    avgPool1dForward(&pool.layer, &in.tensor, &out.tensor, exec);
}

void globalAvgPool2dBackward(layer_t *layer, tensor_t *forwardInput, tensor_t *lossGrad,
                             tensor_t *propLoss, const layerExec_t *exec) {
    (void)forwardInput;
    const globalAvgPool2dConfig_t *cfg = layer->config->globalAvgPool2d;
    size_t lossDims[4];
    size_t lossOrder[4];
    shape_t lossExpected = {.dimensions = lossDims, .orderOfDimensions = lossOrder};
    globalAvgPool2dCalcOutputShape(layer, propLoss->shape, &lossExpected);
    layerRequireDenseWire(propLoss, propLoss->shape, "GlobalAvgPool2d backward", "propLoss");
    layerRequireDenseWire(lossGrad, &lossExpected, "GlobalAvgPool2d backward", "loss");

    const size_t *d = propLoss->shape->dimensions;
    size_t area = d[2] * d[3];
    if (cfg->propLossMath.type == ARITH_BFP) {
        (void)avgPool1dBfpLog2Divisor(area, "GlobalAvgPool2d backward BFP");
    }
    planePool_t pool;
    planePoolInit(&pool, cfg, area);
    rank3View_t dy;
    rank3View_t dx;
    rank3ViewInit(&dy, lossGrad, d[0], d[1], 1);
    rank3ViewInit(&dx, propLoss, d[0], d[1], area);
    avgPool1dBackward(&pool.layer, NULL, &dy.tensor, &dx.tensor, exec);
}

void globalAvgPool2dCalcOutputShape(layer_t *layer, shape_t *inputShape, shape_t *outputShape) {
    (void)layer;
    if (inputShape->numberOfDimensions != 4) {
        PRINT_ERROR("GlobalAvgPool2d expects 4D input [batch, channel, height, width], got %zuD",
                    inputShape->numberOfDimensions);
        exit(1);
    }
    if (inputShape->dimensions[2] == 0 || inputShape->dimensions[3] == 0) {
        PRINT_ERROR("GlobalAvgPool2d: an empty plane has no mean (H = %zu, W = %zu)",
                    inputShape->dimensions[2], inputShape->dimensions[3]);
        exit(1);
    }
    outputShape->numberOfDimensions = 4;
    outputShape->dimensions[0] = inputShape->dimensions[0];
    outputShape->dimensions[1] = inputShape->dimensions[1];
    outputShape->dimensions[2] = 1;
    outputShape->dimensions[3] = 1;
    setOrderOfDimsForNewTensor(4, outputShape->orderOfDimensions);
}

/* The AvgPool1d functions on the same plane pool and views the walks build. */
size_t globalAvgPool2dForwardScratchBytes(layer_t *layer, tensor_t *const *in, uint8_t k,
                                          tensor_t *out) {
    (void)k;
    const size_t *d = in[0]->shape->dimensions;
    size_t area = d[2] * d[3];
    planePool_t pool;
    planePoolInit(&pool, layer->config->globalAvgPool2d, area);
    rank3View_t x;
    rank3View_t y;
    rank3ViewInit(&x, in[0], d[0], d[1], area);
    rank3ViewInit(&y, out, d[0], d[1], 1);
    tensor_t *const views[1] = {&x.tensor};
    return avgPool1dForwardScratchBytes(&pool.layer, views, 1, &y.tensor);
}

size_t globalAvgPool2dBackwardScratchBytes(layer_t *layer, tensor_t *const *in, uint8_t k,
                                           tensor_t *dy, tensor_t *const *dx,
                                           const uint8_t *dxMode) {
    const size_t *d = dx[0]->shape->dimensions;
    size_t area = d[2] * d[3];
    planePool_t pool;
    planePoolInit(&pool, layer->config->globalAvgPool2d, area);
    rank3View_t dyView;
    rank3View_t dxView;
    rank3ViewInit(&dyView, dy, d[0], d[1], 1);
    rank3ViewInit(&dxView, dx[0], d[0], d[1], area);
    tensor_t *const views[1] = {&dxView.tensor};
    return avgPool1dBackwardScratchBytes(&pool.layer, in, k, &dyView.tensor, views, dxMode);
}
