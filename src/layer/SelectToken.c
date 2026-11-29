#define SOURCE_FILE "SELECT_TOKEN"

#include <stdlib.h>
#include <string.h>

#include "Common.h"
#include "Layer.h"
#include "LayerWireGuards.h"
#include "Quantization.h"
#include "SelectToken.h"
#include "Tensor.h"

void selectTokenCalcOutputShape(layer_t *layer, shape_t *inputShape, shape_t *outputShape) {
    size_t tokenIndex = layer->config->selectToken->tokenIndex;
    if (inputShape->numberOfDimensions != 3) {
        PRINT_ERROR("SelectToken expects a 3D input [batch, numTokens, embedDim], got %zuD",
                    inputShape->numberOfDimensions);
        exit(1);
    }
    size_t tokens = inputShape->dimensions[1];
    if (tokenIndex >= tokens) {
        PRINT_ERROR("SelectToken: tokenIndex %zu is past the %zu tokens", tokenIndex, tokens);
        exit(1);
    }
    outputShape->numberOfDimensions = 2;
    outputShape->dimensions[0] = inputShape->dimensions[0];
    outputShape->dimensions[1] = inputShape->dimensions[2];
    setOrderOfDimsForNewTensor(2, outputShape->orderOfDimensions);
}

static void selectTokenRequireFloat32(const tensor_t *a, const tensor_t *b, const char *where) {
    if (a->quantization->type != FLOAT32 || b->quantization->type != FLOAT32) {
        PRINT_ERROR("%s: only FLOAT32 wires so far (got dtypes %d and %d)", where,
                    (int)a->quantization->type, (int)b->quantization->type);
        exit(1);
    }
}

void selectTokenForward(layer_t *layer, tensor_t *input, tensor_t *output,
                        const layerExec_t *exec) {
    (void)exec;
    size_t outDims[2];
    size_t outOrder[2];
    shape_t outExpected = {.dimensions = outDims, .orderOfDimensions = outOrder};
    selectTokenCalcOutputShape(layer, input->shape, &outExpected);
    selectTokenRequireFloat32(input, output, "SelectToken forward");
    layerRequireDenseWire(input, input->shape, "SelectToken forward", "input");
    layerRequireDenseWire(output, &outExpected, "SelectToken forward", "output");

    size_t tokenIndex = layer->config->selectToken->tokenIndex;
    const size_t *dims = input->shape->dimensions;
    size_t batch = dims[0], tokens = dims[1], dim = dims[2];
    const float *x = (const float *)input->data;
    float *y = (float *)output->data;
    for (size_t b = 0; b < batch; b++) {
        memcpy(y + b * dim, x + (b * tokens + tokenIndex) * dim, dim * sizeof(float));
    }
}

void selectTokenBackward(layer_t *layer, tensor_t *forwardInput, tensor_t *lossGrad,
                         tensor_t *propLoss, const layerExec_t *exec) {
    (void)forwardInput;
    (void)exec;
    size_t dyDims[2];
    size_t dyOrder[2];
    shape_t dyExpected = {.dimensions = dyDims, .orderOfDimensions = dyOrder};
    selectTokenCalcOutputShape(layer, propLoss->shape, &dyExpected);
    selectTokenRequireFloat32(lossGrad, propLoss, "SelectToken backward");
    layerRequireDenseWire(propLoss, propLoss->shape, "SelectToken backward", "propLoss");
    layerRequireDenseWire(lossGrad, &dyExpected, "SelectToken backward", "loss");

    size_t tokenIndex = layer->config->selectToken->tokenIndex;
    const size_t *dims = propLoss->shape->dimensions;
    size_t batch = dims[0], tokens = dims[1], dim = dims[2];
    const float *dy = (const float *)lossGrad->data;
    float *dx = (float *)propLoss->data;
    memset(dx, 0, batch * tokens * dim * sizeof(float));
    for (size_t b = 0; b < batch; b++) {
        memcpy(dx + (b * tokens + tokenIndex) * dim, dy + b * dim, dim * sizeof(float));
    }
}
