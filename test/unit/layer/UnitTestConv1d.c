#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "BfpAccumulateRef.h"
#include "BfpRawFixture.h"
#include "BfpScatterRef.h"
#include "BorrowedLayer.h"
#include "Conv1d.h"
#include "Conv1dApi.h"
#include "ConvTranspose1dKernel.h"
#include "DeathTest.h"
#include "DyadicScale.h"
#include "KeyedDrawCheck.h"
#include "Layer.h"
#include "LayerCommon.h"
#include "LayerExec.h"
#include "LayerQuant.h"
#include "QuantizationApi.h"
#include "RNG.h"
#include "SlidingWindow1d.h"
#include "StorageApi.h"
#include "Tensor.h"
#include "TensorApi.h"
#include "TestScale.h"
#include "expected_bfp_conv1d.h"
#include "expected_bfp_layer_forward.h"
#include "expected_conv1d.h"
#include "expected_conv1d_grouped.h"
#include "unity.h"

typedef struct conv1dFixtureSetup {
    size_t const *weightDims; // length 3
    size_t const *biasDims;   // length 1 (or NULL when hasBias==0)
    size_t const *inputDims;  // length 3
    size_t const *outputDims; // length 3
    int hasBias;
    size_t kSize;
    paddingType_t padding;
    size_t paddingAmount; // used only when padding == EXPLICIT
    size_t dilation;
    size_t stride;
    size_t groups;
    float const *weightData;
    float const *biasData;
    float const *inputData;
} conv1dFixtureSetup_t;

typedef struct conv1dRunResult {
    parameter_t *weights;
    parameter_t *bias;
    layer_t *layer;
    tensor_t *input;
    tensor_t *output;
    quantization_t *q;
} conv1dRunResult_t;

static tensor_t *makeFloatTensor(size_t const *dims, size_t numDims, float const *data) {
    size_t *ownedDims = reserveMemory(numDims * sizeof(size_t));
    memcpy(ownedDims, dims, numDims * sizeof(size_t));
    size_t *order = reserveMemory(numDims * sizeof(size_t));
    setOrderOfDimsForNewTensor(numDims, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, ownedDims, numDims, order);
    tensor_t *t = initTensor(shape, quantizationInitFloat(), NULL);
    if (data != NULL) {
        tensorFillFromFloatBuffer(t, data, calcNumberOfElementsByTensor(t));
    }
    return t;
}

// Builds the layer from caller-supplied parameters and runs forward.
// Caller owns output buffer.
static conv1dRunResult_t conv1dRunForward(conv1dFixtureSetup_t s, float *outputBuf) {
    // Non-reentrant: each call replaces the previous fixture's static
    // layer/config/kernel.
    conv1dRunResult_t r = {0};

    tensor_t *weightParam = makeFloatTensor(s.weightDims, 3, s.weightData);
    tensor_t *weightGrad = gradInitFloat(weightParam, NULL);
    r.weights = parameterInit(weightParam, weightGrad);

    if (s.hasBias) {
        tensor_t *biasParam = makeFloatTensor(s.biasDims, 1, s.biasData);
        tensor_t *biasGrad = gradInitFloat(biasParam, NULL);
        r.bias = parameterInit(biasParam, biasGrad);
    } else {
        r.bias = NULL;
    }

    // kernelStore is static so its address remains valid after this function returns;
    // initConv1dConfigWithWeightsAndBias stores the kernel pointer.
    static kernel_t kernelStore;
    if (s.padding == EXPLICIT) {
        initKernelExplicit(&kernelStore, s.kSize, s.paddingAmount, s.dilation, s.stride);
    } else {
        initKernel(&kernelStore, s.kSize, s.padding, s.dilation, s.stride);
    }
    r.q = quantizationInitFloat();

    // The UserAPI factory (conv1dLayerInit) always allocates its own weights/bias
    // (KAIMING init requires FLOAT32 storage, LayerCommon.c requireFloat32) and
    // cannot borrow caller-built parameter_t/kernel_t, so this fixture goes
    // directly through initConv1dConfigWithWeightsAndBias for every groups value
    // (all statics so their addresses remain valid after this function returns).
    static conv1dConfig_t cfg;
    static layerConfig_t lc;
    static layer_t l;
    initConv1dConfigWithWeightsAndBias(&cfg, &kernelStore, r.weights, r.bias, s.groups, r.q, r.q,
                                       r.q, r.q);
    l.type = CONV1D;
    lc.conv1d = &cfg;
    l.config = &lc;
    r.layer = &l;

    r.input = makeFloatTensor(s.inputDims, 3, s.inputData);
    r.output = makeFloatTensor(s.outputDims, 3, NULL);
    (void)outputBuf;
    conv1dForward(r.layer, r.input, r.output, NULL);

    return r;
}

/* Build a SYM_INT32 (HALF_AWAY, qMaxBits=16) tensor from a float fixture: values
 * are quantized via tensorFillFromFloatBuffer (absmax->scale, round-clamp). The
 * fixtures are dequant-round-trip-stable (sym_gold.stable_dequant) so the C side
 * lands on exactly the gold mantissas+scale. NULL vals -> zero mantissas, scale 1.0. */
static tensor_t *buildSymTensor(size_t numDims, const size_t *dimsIn, const float *vals) {
    size_t *dims = reserveMemory(numDims * sizeof(size_t));
    for (size_t i = 0; i < numDims; i++) {
        dims[i] = dimsIn[i];
    }
    size_t *order = reserveMemory(numDims * sizeof(size_t));
    setOrderOfDimsForNewTensor(numDims, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, dims, numDims, order);
    tensor_t *t = initTensor(shape, quantizationInitSymInt32WithBits(HALF_AWAY, 12), NULL);
    if (vals != NULL) {
        tensorFillFromFloatBuffer(t, vals, calcNumberOfElementsByShape(shape));
    }
    return t;
}

static parameter_t *buildSymParam(size_t numDims, const size_t *dimsIn, const float *vals) {
    tensor_t *p = buildSymTensor(numDims, dimsIn, vals);
    tensor_t *g = gradInitSymInt32(p, HALF_AWAY, NULL);
    return parameterInit(p, g);
}

static float symScaleOf(tensor_t *t) {
    return odtScaleToFloat(((symInt32QConfig_t *)t->quantization->qConfig)->scale);
}

void testConv1dForwardMultiChannelWithBias() {
    size_t weightDims[] = {2, 3, 3};
    tensor_t *weightParam = makeFloatTensor(weightDims, 3, weight_conv1d_multiChannelWithBias);
    tensor_t *weightGrad = gradInitFloat(weightParam, NULL);
    parameter_t *weights = parameterInit(weightParam, weightGrad);

    size_t biasDims[] = {2};
    tensor_t *biasParam = makeFloatTensor(biasDims, 1, bias_conv1d_multiChannelWithBias);
    tensor_t *biasGrad = gradInitFloat(biasParam, NULL);
    parameter_t *bias = parameterInit(biasParam, biasGrad);

    kernel_t kernel;
    initKernel(&kernel, 3, VALID, 1, 1);
    quantization_t *q = quantizationInitFloat();
    layer_t *conv1d = buildBorrowedConv1dLayer(weights, bias, &kernel, q);

    size_t inputDims[] = {1, 3, 5};
    tensor_t *input = makeFloatTensor(inputDims, 3, input_conv1d_multiChannelWithBias);

    size_t outputDims[] = {1, 2, 3};
    tensor_t *output = makeFloatTensor(outputDims, 3, NULL);

    conv1dForward(conv1d, input, output, NULL);

    TEST_ASSERT_EQUAL_FLOAT_ARRAY(expectedForward_conv1d_multiChannelWithBias, output->data,
                                  expectedForward_conv1d_multiChannelWithBias_len);
}

void testConv1dForwardSingleChannelSingleBatch() {
    size_t weightDims[] = {1, 1, 2};
    tensor_t *weightParam = makeFloatTensor(weightDims, 3, weight_conv1d_singleChannelSingleBatch);
    tensor_t *weightGrad = gradInitFloat(weightParam, NULL);
    parameter_t *weights = parameterInit(weightParam, weightGrad);

    kernel_t kernel;
    initKernel(&kernel, 2, VALID, 1, 1);

    quantization_t *q = quantizationInitFloat();
    layer_t *conv1d = buildBorrowedConv1dLayer(weights, NULL, &kernel, q);

    size_t inputDims[] = {1, 1, 4};
    tensor_t *input = makeFloatTensor(inputDims, 3, input_conv1d_singleChannelSingleBatch);

    size_t outputDims[] = {1, 1, 3};
    tensor_t *output = makeFloatTensor(outputDims, 3, NULL);

    conv1dForward(conv1d, input, output, NULL);

    TEST_ASSERT_EQUAL_FLOAT_ARRAY(expectedForward_conv1d_singleChannelSingleBatch, output->data,
                                  expectedForward_conv1d_singleChannelSingleBatch_len);
}

void testConv1dBackwardSingleChannelWithBias() {
    size_t weightDims[] = {1, 1, 2};
    tensor_t *weightParam = makeFloatTensor(weightDims, 3, weight_conv1d_singleChannelWithBias);
    tensor_t *weightGrad = makeFloatTensor(weightDims, 3, NULL);
    parameter_t *weights = parameterInit(weightParam, weightGrad);

    size_t biasDims[] = {1};
    tensor_t *biasParam = makeFloatTensor(biasDims, 1, bias_conv1d_singleChannelWithBias);
    tensor_t *biasGrad = makeFloatTensor(biasDims, 1, NULL);
    parameter_t *bias = parameterInit(biasParam, biasGrad);

    kernel_t kernel;
    initKernel(&kernel, 2, VALID, 1, 1);
    quantization_t *q = quantizationInitFloat();
    layer_t *conv1d = buildBorrowedConv1dLayer(weights, bias, &kernel, q);

    size_t inputDims[] = {1, 1, 4};
    tensor_t *input = makeFloatTensor(inputDims, 3, input_conv1d_singleChannelWithBias);

    // forward (sanity — also fills output)
    size_t outputDims[] = {1, 1, 3};
    tensor_t *output = makeFloatTensor(outputDims, 3, NULL);
    conv1dForward(conv1d, input, output, NULL);

    // lossGrad = ones (matches what the generator used for autograd)
    float lossGradData[3];
    for (size_t i = 0; i < 3; i++) {
        lossGradData[i] = 1.0f;
    }
    tensor_t *lossGrad = makeFloatTensor(outputDims, 3, lossGradData);

    // propLoss buffer caller-owned, pre-zeroed
    tensor_t *propLoss = makeFloatTensor(inputDims, 3, NULL);

    conv1dBackward(conv1d, input, lossGrad, propLoss, NULL);

    TEST_ASSERT_EQUAL_FLOAT_ARRAY(expectedPropLoss_conv1d_singleChannelWithBias, propLoss->data,
                                  expectedPropLoss_conv1d_singleChannelWithBias_len);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(expectedWeightGrad_conv1d_singleChannelWithBias,
                                  weights->grad->data,
                                  expectedWeightGrad_conv1d_singleChannelWithBias_len);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(expectedBiasGrad_conv1d_singleChannelWithBias, bias->grad->data,
                                  expectedBiasGrad_conv1d_singleChannelWithBias_len);
}

void testConv1dBackwardSamePaddingSymmetric() {
    size_t weightDims[] = {1, 1, 3};
    tensor_t *weightParam = makeFloatTensor(weightDims, 3, weight_conv1d_samePaddingSymmetric);
    tensor_t *weightGrad = makeFloatTensor(weightDims, 3, NULL);
    parameter_t *weights = parameterInit(weightParam, weightGrad);

    kernel_t kernel;
    initKernel(&kernel, 3, SAME, 1, 1);
    quantization_t *q = quantizationInitFloat();
    layer_t *conv1d = buildBorrowedConv1dLayer(weights, NULL, &kernel, q);

    size_t inputDims[] = {1, 1, 5};
    tensor_t *input = makeFloatTensor(inputDims, 3, input_conv1d_samePaddingSymmetric);

    size_t outputDims[] = {1, 1, 5};
    tensor_t *output = makeFloatTensor(outputDims, 3, NULL);
    conv1dForward(conv1d, input, output, NULL);

    float lossGradData[5];
    for (size_t i = 0; i < 5; i++) {
        lossGradData[i] = 1.0f;
    }
    tensor_t *lossGrad = makeFloatTensor(outputDims, 3, lossGradData);

    tensor_t *propLoss = makeFloatTensor(inputDims, 3, NULL);

    conv1dBackward(conv1d, input, lossGrad, propLoss, NULL);

    TEST_ASSERT_EQUAL_FLOAT_ARRAY(expectedPropLoss_conv1d_samePaddingSymmetric, propLoss->data,
                                  expectedPropLoss_conv1d_samePaddingSymmetric_len);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(expectedWeightGrad_conv1d_samePaddingSymmetric,
                                  weights->grad->data,
                                  expectedWeightGrad_conv1d_samePaddingSymmetric_len);
}

void testConv1dForwardMultiBatch() {
    size_t weightDims[3] = {2, 2, 2};
    size_t inputDims[3] = {4, 2, 4};
    size_t outputDims[3] = {4, 2, 3};
    float outputData[4 * 2 * 3] = {0};
    conv1dFixtureSetup_t s = {
        .weightDims = weightDims,
        .biasDims = NULL,
        .inputDims = inputDims,
        .outputDims = outputDims,
        .hasBias = 0,
        .kSize = 2,
        .padding = VALID,
        .dilation = 1,
        .stride = 1,
        .groups = 1,
        .weightData = weight_conv1d_multiBatch,
        .biasData = NULL,
        .inputData = input_conv1d_multiBatch,
    };
    conv1dRunResult_t r = conv1dRunForward(s, outputData);

    TEST_ASSERT_EQUAL_size_t(expectedForward_conv1d_multiBatch_len, 4 * 2 * 3);
    for (size_t i = 0; i < expectedForward_conv1d_multiBatch_len; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-4f, expectedForward_conv1d_multiBatch[i],
                                 ((float *)r.output->data)[i]);
    }
}

void testConv1dForwardGroupsDepthwise() {
    size_t weightDims[3] = {4, 1, 2};
    size_t inputDims[3] = {1, 4, 5};
    size_t outputDims[3] = {1, 4, 4};
    float outputData[1 * 4 * 4] = {0};
    conv1dFixtureSetup_t s = {
        .weightDims = weightDims,
        .biasDims = NULL,
        .inputDims = inputDims,
        .outputDims = outputDims,
        .hasBias = 0,
        .kSize = 2,
        .padding = VALID,
        .dilation = 1,
        .stride = 1,
        .groups = 4,
        .weightData = weight_conv1d_groupsDepthwise,
        .biasData = NULL,
        .inputData = input_conv1d_groupsDepthwise,
    };
    conv1dRunResult_t r = conv1dRunForward(s, outputData);

    for (size_t i = 0; i < expectedForward_conv1d_groupsDepthwise_len; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-4f, expectedForward_conv1d_groupsDepthwise[i],
                                 ((float *)r.output->data)[i]);
    }
}

void testConv1dBackwardGroupsDepthwise() {
    size_t weightDims[3] = {4, 1, 2};
    size_t inputDims[3] = {1, 4, 5};
    size_t outputDims[3] = {1, 4, 4};
    float outputData[1 * 4 * 4] = {0};
    conv1dFixtureSetup_t s = {
        .weightDims = weightDims,
        .biasDims = NULL,
        .inputDims = inputDims,
        .outputDims = outputDims,
        .hasBias = 0,
        .kSize = 2,
        .padding = VALID,
        .dilation = 1,
        .stride = 1,
        .groups = 4,
        .weightData = weight_conv1d_groupsDepthwise,
        .biasData = NULL,
        .inputData = input_conv1d_groupsDepthwise,
    };
    conv1dRunResult_t r = conv1dRunForward(s, outputData);

    float lossGradData[1 * 4 * 4];
    for (size_t i = 0; i < 16; i++) {
        lossGradData[i] = 1.0f;
    }
    tensor_t *lossGrad = makeFloatTensor(outputDims, 3, lossGradData);

    tensor_t *propLoss = makeFloatTensor(inputDims, 3, NULL);

    conv1dBackward(r.layer, r.input, lossGrad, propLoss, NULL);

    for (size_t i = 0; i < expectedPropLoss_conv1d_groupsDepthwise_len; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-4f, expectedPropLoss_conv1d_groupsDepthwise[i],
                                 ((float *)propLoss->data)[i]);
    }
    for (size_t i = 0; i < expectedWeightGrad_conv1d_groupsDepthwise_len; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-4f, expectedWeightGrad_conv1d_groupsDepthwise[i],
                                 ((float *)r.weights->grad->data)[i]);
    }
}

void testConv1dForwardGroupsGrouped() {
    size_t weightDims[3] = {8, 2, 2};
    size_t biasDims[1] = {8};
    size_t inputDims[3] = {1, 4, 5};
    size_t outputDims[3] = {1, 8, 4};
    float outputData[1 * 8 * 4] = {0};
    conv1dFixtureSetup_t s = {
        .weightDims = weightDims,
        .biasDims = biasDims,
        .inputDims = inputDims,
        .outputDims = outputDims,
        .hasBias = 1,
        .kSize = 2,
        .padding = VALID,
        .dilation = 1,
        .stride = 1,
        .groups = 2,
        .weightData = weight_conv1d_groupsGrouped,
        .biasData = bias_conv1d_groupsGrouped,
        .inputData = input_conv1d_groupsGrouped,
    };
    conv1dRunResult_t r = conv1dRunForward(s, outputData);

    for (size_t i = 0; i < expectedForward_conv1d_groupsGrouped_len; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-4f, expectedForward_conv1d_groupsGrouped[i],
                                 ((float *)r.output->data)[i]);
    }
}

void testConv1dBackwardGroupsGrouped() {
    size_t weightDims[3] = {8, 2, 2};
    size_t biasDims[1] = {8};
    size_t inputDims[3] = {1, 4, 5};
    size_t outputDims[3] = {1, 8, 4};
    float outputData[1 * 8 * 4] = {0};
    conv1dFixtureSetup_t s = {
        .weightDims = weightDims,
        .biasDims = biasDims,
        .inputDims = inputDims,
        .outputDims = outputDims,
        .hasBias = 1,
        .kSize = 2,
        .padding = VALID,
        .dilation = 1,
        .stride = 1,
        .groups = 2,
        .weightData = weight_conv1d_groupsGrouped,
        .biasData = bias_conv1d_groupsGrouped,
        .inputData = input_conv1d_groupsGrouped,
    };
    conv1dRunResult_t r = conv1dRunForward(s, outputData);

    float lossGradData[1 * 8 * 4];
    for (size_t i = 0; i < 32; i++) {
        lossGradData[i] = 1.0f;
    }
    tensor_t *lossGrad = makeFloatTensor(outputDims, 3, lossGradData);

    tensor_t *propLoss = makeFloatTensor(inputDims, 3, NULL);

    conv1dBackward(r.layer, r.input, lossGrad, propLoss, NULL);

    for (size_t i = 0; i < expectedPropLoss_conv1d_groupsGrouped_len; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-4f, expectedPropLoss_conv1d_groupsGrouped[i],
                                 ((float *)propLoss->data)[i]);
    }
    for (size_t i = 0; i < expectedWeightGrad_conv1d_groupsGrouped_len; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-4f, expectedWeightGrad_conv1d_groupsGrouped[i],
                                 ((float *)r.weights->grad->data)[i]);
    }
    for (size_t i = 0; i < expectedBiasGrad_conv1d_groupsGrouped_len; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-4f, expectedBiasGrad_conv1d_groupsGrouped[i],
                                 ((float *)r.bias->grad->data)[i]);
    }
}

void testConv1dForwardStrideDilation() {
    size_t weightDims[3] = {1, 1, 2};
    size_t inputDims[3] = {1, 1, 9};
    size_t outputDims[3] = {1, 1, 3};
    float outputData[1 * 1 * 3] = {0};
    conv1dFixtureSetup_t s = {
        .weightDims = weightDims,
        .biasDims = NULL,
        .inputDims = inputDims,
        .outputDims = outputDims,
        .hasBias = 0,
        .kSize = 2,
        .padding = VALID,
        .dilation = 2,
        .stride = 3,
        .groups = 1,
        .weightData = weight_conv1d_strideDilation,
        .biasData = NULL,
        .inputData = input_conv1d_strideDilation,
    };
    conv1dRunResult_t r = conv1dRunForward(s, outputData);

    TEST_ASSERT_EQUAL_size_t(3u, expectedForward_conv1d_strideDilation_len);
    for (size_t i = 0; i < expectedForward_conv1d_strideDilation_len; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-4f, expectedForward_conv1d_strideDilation[i],
                                 ((float *)r.output->data)[i]);
    }
}

void testConv1dForwardSamePaddingAsymmetric() {
    size_t weightDims[3] = {1, 1, 4};
    size_t inputDims[3] = {1, 1, 5};
    size_t outputDims[3] = {1, 1, 5};
    float outputData[1 * 1 * 5] = {0};
    conv1dFixtureSetup_t s = {
        .weightDims = weightDims,
        .biasDims = NULL,
        .inputDims = inputDims,
        .outputDims = outputDims,
        .hasBias = 0,
        .kSize = 4,
        .padding = SAME,
        .dilation = 1,
        .stride = 1,
        .groups = 1,
        .weightData = weight_conv1d_samePaddingAsymmetric,
        .biasData = NULL,
        .inputData = input_conv1d_samePaddingAsymmetric,
    };
    conv1dRunResult_t r = conv1dRunForward(s, outputData);

    for (size_t i = 0; i < expectedForward_conv1d_samePaddingAsymmetric_len; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-4f, expectedForward_conv1d_samePaddingAsymmetric[i],
                                 ((float *)r.output->data)[i]);
    }
}

void testConv1dBackwardSamePaddingAsymmetric() {
    size_t weightDims[3] = {1, 1, 4};
    size_t inputDims[3] = {1, 1, 5};
    size_t outputDims[3] = {1, 1, 5};
    float outputData[1 * 1 * 5] = {0};
    conv1dFixtureSetup_t s = {
        .weightDims = weightDims,
        .biasDims = NULL,
        .inputDims = inputDims,
        .outputDims = outputDims,
        .hasBias = 0,
        .kSize = 4,
        .padding = SAME,
        .dilation = 1,
        .stride = 1,
        .groups = 1,
        .weightData = weight_conv1d_samePaddingAsymmetric,
        .biasData = NULL,
        .inputData = input_conv1d_samePaddingAsymmetric,
    };
    conv1dRunResult_t r = conv1dRunForward(s, outputData);

    float lossGradData[5];
    for (size_t i = 0; i < 5; i++) {
        lossGradData[i] = 1.0f;
    }
    tensor_t *lossGrad = makeFloatTensor(outputDims, 3, lossGradData);

    tensor_t *propLoss = makeFloatTensor(inputDims, 3, NULL);

    conv1dBackward(r.layer, r.input, lossGrad, propLoss, NULL);

    for (size_t i = 0; i < expectedPropLoss_conv1d_samePaddingAsymmetric_len; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-4f, expectedPropLoss_conv1d_samePaddingAsymmetric[i],
                                 ((float *)propLoss->data)[i]);
    }
    for (size_t i = 0; i < expectedWeightGrad_conv1d_samePaddingAsymmetric_len; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-4f, expectedWeightGrad_conv1d_samePaddingAsymmetric[i],
                                 ((float *)r.weights->grad->data)[i]);
    }
}

void testConv1dForwardSamePaddingWithGroups() {
    size_t weightDims[3] = {4, 2, 3};
    size_t biasDims[1] = {4};
    size_t inputDims[3] = {2, 4, 6};
    size_t outputDims[3] = {2, 4, 6};
    float outputData[2 * 4 * 6] = {0};
    conv1dFixtureSetup_t s = {
        .weightDims = weightDims,
        .biasDims = biasDims,
        .inputDims = inputDims,
        .outputDims = outputDims,
        .hasBias = 1,
        .kSize = 3,
        .padding = SAME,
        .dilation = 1,
        .stride = 1,
        .groups = 2,
        .weightData = weight_conv1d_samePaddingWithGroups,
        .biasData = bias_conv1d_samePaddingWithGroups,
        .inputData = input_conv1d_samePaddingWithGroups,
    };
    conv1dRunResult_t r = conv1dRunForward(s, outputData);

    for (size_t i = 0; i < expectedForward_conv1d_samePaddingWithGroups_len; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-4f, expectedForward_conv1d_samePaddingWithGroups[i],
                                 ((float *)r.output->data)[i]);
    }
}

void testConv1dBackwardSamePaddingWithGroups() {
    size_t weightDims[3] = {4, 2, 3};
    size_t biasDims[1] = {4};
    size_t inputDims[3] = {2, 4, 6};
    size_t outputDims[3] = {2, 4, 6};
    float outputData[2 * 4 * 6] = {0};
    conv1dFixtureSetup_t s = {
        .weightDims = weightDims,
        .biasDims = biasDims,
        .inputDims = inputDims,
        .outputDims = outputDims,
        .hasBias = 1,
        .kSize = 3,
        .padding = SAME,
        .dilation = 1,
        .stride = 1,
        .groups = 2,
        .weightData = weight_conv1d_samePaddingWithGroups,
        .biasData = bias_conv1d_samePaddingWithGroups,
        .inputData = input_conv1d_samePaddingWithGroups,
    };
    conv1dRunResult_t r = conv1dRunForward(s, outputData);

    float lossGradData[2 * 4 * 6];
    for (size_t i = 0; i < 48; i++) {
        lossGradData[i] = 1.0f;
    }
    tensor_t *lossGrad = makeFloatTensor(outputDims, 3, lossGradData);

    tensor_t *propLoss = makeFloatTensor(inputDims, 3, NULL);

    conv1dBackward(r.layer, r.input, lossGrad, propLoss, NULL);

    for (size_t i = 0; i < expectedPropLoss_conv1d_samePaddingWithGroups_len; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-4f, expectedPropLoss_conv1d_samePaddingWithGroups[i],
                                 ((float *)propLoss->data)[i]);
    }
    for (size_t i = 0; i < expectedWeightGrad_conv1d_samePaddingWithGroups_len; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-4f, expectedWeightGrad_conv1d_samePaddingWithGroups[i],
                                 ((float *)r.weights->grad->data)[i]);
    }
    for (size_t i = 0; i < expectedBiasGrad_conv1d_samePaddingWithGroups_len; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-4f, expectedBiasGrad_conv1d_samePaddingWithGroups[i],
                                 ((float *)r.bias->grad->data)[i]);
    }
}

void testConv1dForwardPointwise() {
    size_t weightDims[3] = {4, 3, 1};
    size_t biasDims[1] = {4};
    size_t inputDims[3] = {2, 3, 5};
    size_t outputDims[3] = {2, 4, 5};
    float outputData[2 * 4 * 5] = {0};
    conv1dFixtureSetup_t s = {
        .weightDims = weightDims,
        .biasDims = biasDims,
        .inputDims = inputDims,
        .outputDims = outputDims,
        .hasBias = 1,
        .kSize = 1,
        .padding = VALID,
        .dilation = 1,
        .stride = 1,
        .groups = 1,
        .weightData = weight_conv1d_pointwise,
        .biasData = bias_conv1d_pointwise,
        .inputData = input_conv1d_pointwise,
    };
    conv1dRunResult_t r = conv1dRunForward(s, outputData);

    for (size_t i = 0; i < expectedForward_conv1d_pointwise_len; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-4f, expectedForward_conv1d_pointwise[i],
                                 ((float *)r.output->data)[i]);
    }
}

void testConv1dBackwardPointwise() {
    size_t weightDims[3] = {4, 3, 1};
    size_t biasDims[1] = {4};
    size_t inputDims[3] = {2, 3, 5};
    size_t outputDims[3] = {2, 4, 5};
    float outputData[2 * 4 * 5] = {0};
    conv1dFixtureSetup_t s = {
        .weightDims = weightDims,
        .biasDims = biasDims,
        .inputDims = inputDims,
        .outputDims = outputDims,
        .hasBias = 1,
        .kSize = 1,
        .padding = VALID,
        .dilation = 1,
        .stride = 1,
        .groups = 1,
        .weightData = weight_conv1d_pointwise,
        .biasData = bias_conv1d_pointwise,
        .inputData = input_conv1d_pointwise,
    };
    conv1dRunResult_t r = conv1dRunForward(s, outputData);

    // Non-uniform lossGrad (from the generator), NOT all-ones: pins output-channel
    // dependence in the weight/bias/input gradients — the channel-mixing that defines
    // a pointwise (1x1) conv. See generate_expected_conv1d.py::fixture_pointwise.
    tensor_t *lossGrad = makeFloatTensor(outputDims, 3, lossGrad_conv1d_pointwise);

    tensor_t *propLoss = makeFloatTensor(inputDims, 3, NULL);

    conv1dBackward(r.layer, r.input, lossGrad, propLoss, NULL);

    for (size_t i = 0; i < expectedPropLoss_conv1d_pointwise_len; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-4f, expectedPropLoss_conv1d_pointwise[i],
                                 ((float *)propLoss->data)[i]);
    }
    for (size_t i = 0; i < expectedWeightGrad_conv1d_pointwise_len; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-4f, expectedWeightGrad_conv1d_pointwise[i],
                                 ((float *)r.weights->grad->data)[i]);
    }
    for (size_t i = 0; i < expectedBiasGrad_conv1d_pointwise_len; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-4f, expectedBiasGrad_conv1d_pointwise[i],
                                 ((float *)r.bias->grad->data)[i]);
    }
}

void testConv1dForwardExplicitPadding() {
    // ECG encoder geometry: K=7, stride=2, EXPLICIT symmetric padding=3.
    size_t weightDims[3] = {3, 2, 7};
    size_t biasDims[1] = {3};
    size_t inputDims[3] = {1, 2, 10};
    size_t outputDims[3] = {1, 3, 5}; // (10 + 2*3 - 7)/2 + 1 = 5
    float outputData[1 * 3 * 5] = {0};
    conv1dFixtureSetup_t s = {
        .weightDims = weightDims,
        .biasDims = biasDims,
        .inputDims = inputDims,
        .outputDims = outputDims,
        .hasBias = 1,
        .kSize = 7,
        .padding = EXPLICIT,
        .paddingAmount = 3,
        .dilation = 1,
        .stride = 2,
        .groups = 1,
        .weightData = weight_conv1d_explicitPadding,
        .biasData = bias_conv1d_explicitPadding,
        .inputData = input_conv1d_explicitPadding,
    };
    conv1dRunResult_t r = conv1dRunForward(s, outputData);

    for (size_t i = 0; i < expectedForward_conv1d_explicitPadding_len; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-4f, expectedForward_conv1d_explicitPadding[i],
                                 ((float *)r.output->data)[i]);
    }
}

void testConv1dBackwardExplicitPadding() {
    // Backward twin of the forward above. conv1dBackward delegates the input
    // gradient to the transposed-conv adjoint, which must also honour the
    // explicit pad.
    size_t weightDims[3] = {3, 2, 7};
    size_t biasDims[1] = {3};
    size_t inputDims[3] = {1, 2, 10};
    size_t outputDims[3] = {1, 3, 5};
    float outputData[1 * 3 * 5] = {0};
    conv1dFixtureSetup_t s = {
        .weightDims = weightDims,
        .biasDims = biasDims,
        .inputDims = inputDims,
        .outputDims = outputDims,
        .hasBias = 1,
        .kSize = 7,
        .padding = EXPLICIT,
        .paddingAmount = 3,
        .dilation = 1,
        .stride = 2,
        .groups = 1,
        .weightData = weight_conv1d_explicitPadding,
        .biasData = bias_conv1d_explicitPadding,
        .inputData = input_conv1d_explicitPadding,
    };
    conv1dRunResult_t r = conv1dRunForward(s, outputData);

    // Non-uniform lossGrad (from the generator), NOT all-ones — pins the output
    // channel in dL/dW (see generate_expected_conv1d.py::fixture_explicit_padding).
    tensor_t *lossGrad = makeFloatTensor(outputDims, 3, lossGrad_conv1d_explicitPadding);

    tensor_t *propLoss = makeFloatTensor(inputDims, 3, NULL);

    conv1dBackward(r.layer, r.input, lossGrad, propLoss, NULL);

    for (size_t i = 0; i < expectedPropLoss_conv1d_explicitPadding_len; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-4f, expectedPropLoss_conv1d_explicitPadding[i],
                                 ((float *)propLoss->data)[i]);
    }
    for (size_t i = 0; i < expectedWeightGrad_conv1d_explicitPadding_len; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-4f, expectedWeightGrad_conv1d_explicitPadding[i],
                                 ((float *)r.weights->grad->data)[i]);
    }
    for (size_t i = 0; i < expectedBiasGrad_conv1d_explicitPadding_len; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-4f, expectedBiasGrad_conv1d_explicitPadding[i],
                                 ((float *)r.bias->grad->data)[i]);
    }
}

/* VALID stride 2 over L=6, K=3 leaves (6-3) % 2 = 1 input position no window
 * reaches: dx keeps length 6 and that position's gradient is exactly 0. Every
 * dx arithmetic shares the propLoss adapter's outputPadding, so each arm is
 * checked against the PyTorch gold. ARITH_BFP requantizes the weights to BFP
 * storage (the BFP arm's width anchor). */
static void runConv1dStrideRemainderBackward(arithmetic_t dxMath, float tol) {
    size_t weightDims[3] = {2, 2, 3};
    size_t biasDims[1] = {2};
    size_t inputDims[3] = {1, 2, 6};
    size_t outputDims[3] = {1, 2, 2};
    conv1dFixtureSetup_t s = {
        .weightDims = weightDims,
        .biasDims = biasDims,
        .inputDims = inputDims,
        .outputDims = outputDims,
        .hasBias = 1,
        .kSize = 3,
        .padding = VALID,
        .dilation = 1,
        .stride = 2,
        .groups = 1,
        .weightData = weight_conv1d_strideRemainder,
        .biasData = bias_conv1d_strideRemainder,
        .inputData = input_conv1d_strideRemainder,
    };
    conv1dRunResult_t r = conv1dRunForward(s, NULL);
    if (dxMath.type == ARITH_BFP) {
        quantization_t *bfp = quantizationInitBfpGrouped(8, 8, HALF_AWAY, 1, 0);
        requantizeTensorInPlace(r.weights->param, bfp);
        freeQuantization(bfp);
    }
    r.layer->config->conv1d->propLossMath = dxMath;
    tensor_t *lossGrad = makeFloatTensor(outputDims, 3, lossGrad_conv1d_strideRemainder);
    tensor_t *propLoss = makeFloatTensor(inputDims, 3, NULL);

    conv1dBackward(r.layer, r.input, lossGrad, propLoss, NULL);

    for (size_t i = 0; i < expectedPropLoss_conv1d_strideRemainder_len; i++) {
        TEST_ASSERT_FLOAT_WITHIN(tol, expectedPropLoss_conv1d_strideRemainder[i],
                                 ((float *)propLoss->data)[i]);
    }
    TEST_ASSERT_EQUAL_FLOAT(0.0f, ((float *)propLoss->data)[5]);
    TEST_ASSERT_EQUAL_FLOAT(0.0f, ((float *)propLoss->data)[11]);
    for (size_t i = 0; i < expectedWeightGrad_conv1d_strideRemainder_len; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-4f, expectedWeightGrad_conv1d_strideRemainder[i],
                                 ((float *)r.weights->grad->data)[i]);
    }
    for (size_t i = 0; i < expectedBiasGrad_conv1d_strideRemainder_len; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-4f, expectedBiasGrad_conv1d_strideRemainder[i],
                                 ((float *)r.bias->grad->data)[i]);
    }
}

void testConv1dBackwardValidStrideRemainderFloat(void) {
    runConv1dStrideRemainderBackward((arithmetic_t){.type = ARITH_FLOAT32}, 1e-4f);
}

void testConv1dBackwardValidStrideRemainderSym(void) {
    runConv1dStrideRemainderBackward(
        (arithmetic_t){.type = ARITH_SYM_INT32, .roundingMode = HALF_AWAY}, 1e-2f);
}

void testConv1dBackwardValidStrideRemainderBfp(void) {
    runConv1dStrideRemainderBackward((arithmetic_t){.type = ARITH_BFP, .roundingMode = HALF_AWAY},
                                     5e-2f);
}

/* CAUSAL against the PyTorch gold F.pad(x, (dilation*(K-1), 0)) + conv1d:
 * 2 batches, 2 -> 3 channels, K=3, bias, the generator's random lossGrad. */
typedef struct conv1dCausalGold {
    size_t length;
    size_t dilation;
    size_t stride;
    float const *input;
    float const *weight;
    float const *bias;
    float const *lossGrad;
    float const *forward;
    float const *propLoss;
    float const *weightGrad;
    float const *biasGrad;
} conv1dCausalGold_t;

static void runConv1dCausalAgainstTorch(conv1dCausalGold_t g) {
    size_t outLength = (g.length - 1) / g.stride + 1;
    size_t weightDims[3] = {3, 2, 3};
    size_t biasDims[1] = {3};
    size_t inputDims[3] = {2, 2, g.length};
    size_t outputDims[3] = {2, 3, outLength};
    conv1dFixtureSetup_t s = {
        .weightDims = weightDims,
        .biasDims = biasDims,
        .inputDims = inputDims,
        .outputDims = outputDims,
        .hasBias = 1,
        .kSize = 3,
        .padding = CAUSAL,
        .dilation = g.dilation,
        .stride = g.stride,
        .groups = 1,
        .weightData = g.weight,
        .biasData = g.bias,
        .inputData = g.input,
    };
    conv1dRunResult_t r = conv1dRunForward(s, NULL);
    for (size_t i = 0; i < 2 * 3 * outLength; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-4f, g.forward[i], ((float *)r.output->data)[i]);
    }

    tensor_t *lossGrad = makeFloatTensor(outputDims, 3, g.lossGrad);
    tensor_t *propLoss = makeFloatTensor(inputDims, 3, NULL);
    conv1dBackward(r.layer, r.input, lossGrad, propLoss, NULL);

    for (size_t i = 0; i < 2 * 2 * g.length; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-4f, g.propLoss[i], ((float *)propLoss->data)[i]);
    }
    for (size_t i = 0; i < 3 * 2 * 3; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-4f, g.weightGrad[i], ((float *)r.weights->grad->data)[i]);
    }
    for (size_t i = 0; i < 3; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-4f, g.biasGrad[i], ((float *)r.bias->grad->data)[i]);
    }

    freeTensor(propLoss);
    freeTensor(lossGrad);
    freeTensor(r.output);
    freeTensor(r.input);
    freeParameter(r.bias);
    freeParameter(r.weights);
    freeQuantization(r.q);
}

#define CONV1D_CAUSAL_GOLD(name, len, dil, str)                                                    \
    ((conv1dCausalGold_t){.length = (len),                                                         \
                          .dilation = (dil),                                                       \
                          .stride = (str),                                                         \
                          .input = input_conv1d_##name,                                            \
                          .weight = weight_conv1d_##name,                                          \
                          .bias = bias_conv1d_##name,                                              \
                          .lossGrad = lossGrad_conv1d_##name,                                      \
                          .forward = expectedForward_conv1d_##name,                                \
                          .propLoss = expectedPropLoss_conv1d_##name,                              \
                          .weightGrad = expectedWeightGrad_conv1d_##name,                          \
                          .biasGrad = expectedBiasGrad_conv1d_##name})

void testConv1dCausalDilation1MatchesTorch(void) {
    runConv1dCausalAgainstTorch(CONV1D_CAUSAL_GOLD(causalDilation1, 8, 1, 1));
}

void testConv1dCausalDilation2MatchesTorch(void) {
    runConv1dCausalAgainstTorch(CONV1D_CAUSAL_GOLD(causalDilation2, 8, 2, 1));
}

void testConv1dCausalDilation4MatchesTorch(void) {
    runConv1dCausalAgainstTorch(CONV1D_CAUSAL_GOLD(causalDilation4, 12, 4, 1));
}

/* Stride 2 follows the same pad-then-conv rule: L_out = (L - 1) / 2 + 1, and the
 * last input (past the last window) gets dL/dx == 0, generator-asserted. */
void testConv1dCausalStride2MatchesTorch(void) {
    runConv1dCausalAgainstTorch(CONV1D_CAUSAL_GOLD(causalStride2, 12, 1, 2));
}

/* Expect produced-wire values after executeOp requantization, for this and the
 * other testConv1dForwardSym* tests. generate_expected_conv1d.py checks the
 * requantized values against the float64 PyTorch reference. */
void testConv1dForwardSymSingleChannelSingleBatch() {
    size_t weightDims[] = {1, 1, 2};
    size_t inputDims[] = {1, 1, 4};
    size_t outputDims[] = {1, 1, 3};

    parameter_t *weights = buildSymParam(3, weightDims, weight_conv1dSym_singleChannelSingleBatch);
    tensor_t *input = buildSymTensor(3, inputDims, input_conv1dSym_singleChannelSingleBatch);
    tensor_t *output = buildSymTensor(3, outputDims, NULL);

    kernel_t kernel;
    initKernel(&kernel, 2, VALID, 1, 1);
    quantization_t *sq = quantizationInitSymInt32(HALF_AWAY);
    layer_t *conv1d = buildBorrowedConv1dLayer(weights, NULL, &kernel, sq);

    conv1dForward(conv1d, input, output, NULL);

    int32_t *m = (int32_t *)output->data;
    for (size_t i = 0; i < expectedForward_conv1dSym_singleChannelSingleBatch_len; i++) {
        TEST_ASSERT_INT_WITHIN(forwardMantissaTol_conv1dSym_singleChannelSingleBatch,
                               expectedForward_conv1dSym_singleChannelSingleBatch[i], m[i]);
    }
    float scale = symScaleOf(output);
    TEST_ASSERT_FLOAT_WITHIN(expectedForwardScale_conv1dSym_singleChannelSingleBatch *
                                 forwardScaleTol_conv1dSym_singleChannelSingleBatch,
                             expectedForwardScale_conv1dSym_singleChannelSingleBatch, scale);
    for (size_t i = 0; i < expectedForwardDequant_conv1dSym_singleChannelSingleBatch_len; i++) {
        TEST_ASSERT_FLOAT_WITHIN(forwardDequantTol_conv1dSym_singleChannelSingleBatch,
                                 expectedForwardDequant_conv1dSym_singleChannelSingleBatch[i],
                                 (float)m[i] * scale);
    }
}

void testConv1dForwardSymSingleChannelWithBias() {
    size_t weightDims[] = {1, 1, 2};
    size_t biasDims[] = {1};
    size_t inputDims[] = {1, 1, 4};
    size_t outputDims[] = {1, 1, 3};

    parameter_t *weights = buildSymParam(3, weightDims, weight_conv1dSym_singleChannelWithBias);
    parameter_t *bias = buildSymParam(1, biasDims, bias_conv1dSym_singleChannelWithBias);
    tensor_t *input = buildSymTensor(3, inputDims, input_conv1dSym_singleChannelWithBias);
    tensor_t *output = buildSymTensor(3, outputDims, NULL);

    kernel_t kernel;
    initKernel(&kernel, 2, VALID, 1, 1);
    quantization_t *sq = quantizationInitSymInt32(HALF_AWAY);
    layer_t *conv1d = buildBorrowedConv1dLayer(weights, bias, &kernel, sq);

    conv1dForward(conv1d, input, output, NULL);

    int32_t *m = (int32_t *)output->data;
    for (size_t i = 0; i < expectedForward_conv1dSym_singleChannelWithBias_len; i++) {
        TEST_ASSERT_INT_WITHIN(forwardMantissaTol_conv1dSym_singleChannelWithBias,
                               expectedForward_conv1dSym_singleChannelWithBias[i], m[i]);
    }
    float scale = symScaleOf(output);
    TEST_ASSERT_FLOAT_WITHIN(expectedForwardScale_conv1dSym_singleChannelWithBias *
                                 forwardScaleTol_conv1dSym_singleChannelWithBias,
                             expectedForwardScale_conv1dSym_singleChannelWithBias, scale);
    for (size_t i = 0; i < expectedForwardDequant_conv1dSym_singleChannelWithBias_len; i++) {
        TEST_ASSERT_FLOAT_WITHIN(forwardDequantTol_conv1dSym_singleChannelWithBias,
                                 expectedForwardDequant_conv1dSym_singleChannelWithBias[i],
                                 (float)m[i] * scale);
    }
}

void testConv1dForwardSymPointwise() {
    size_t weightDims[] = {4, 3, 1};
    size_t biasDims[] = {4};
    size_t inputDims[] = {2, 3, 5};
    size_t outputDims[] = {2, 4, 5};

    parameter_t *weights = buildSymParam(3, weightDims, weight_conv1dSym_pointwise);
    parameter_t *bias = buildSymParam(1, biasDims, bias_conv1dSym_pointwise);
    tensor_t *input = buildSymTensor(3, inputDims, input_conv1dSym_pointwise);
    tensor_t *output = buildSymTensor(3, outputDims, NULL);

    kernel_t kernel;
    initKernel(&kernel, 1, VALID, 1, 1);
    quantization_t *sq = quantizationInitSymInt32(HALF_AWAY);
    layer_t *conv1d = buildBorrowedConv1dLayer(weights, bias, &kernel, sq);

    conv1dForward(conv1d, input, output, NULL);

    int32_t *m = (int32_t *)output->data;
    for (size_t i = 0; i < expectedForward_conv1dSym_pointwise_len; i++) {
        TEST_ASSERT_INT_WITHIN(forwardMantissaTol_conv1dSym_pointwise,
                               expectedForward_conv1dSym_pointwise[i], m[i]);
    }
    float scale = symScaleOf(output);
    TEST_ASSERT_FLOAT_WITHIN(expectedForwardScale_conv1dSym_pointwise *
                                 forwardScaleTol_conv1dSym_pointwise,
                             expectedForwardScale_conv1dSym_pointwise, scale);
    for (size_t i = 0; i < expectedForwardDequant_conv1dSym_pointwise_len; i++) {
        TEST_ASSERT_FLOAT_WITHIN(forwardDequantTol_conv1dSym_pointwise,
                                 expectedForwardDequant_conv1dSym_pointwise[i],
                                 (float)m[i] * scale);
    }
}

void testConv1dForwardSymExplicitPadding() {
    size_t weightDims[] = {3, 2, 7};
    size_t biasDims[] = {3};
    size_t inputDims[] = {1, 2, 10};
    size_t outputDims[] = {1, 3, 5};

    parameter_t *weights = buildSymParam(3, weightDims, weight_conv1dSym_explicitPadding);
    parameter_t *bias = buildSymParam(1, biasDims, bias_conv1dSym_explicitPadding);
    tensor_t *input = buildSymTensor(3, inputDims, input_conv1dSym_explicitPadding);
    tensor_t *output = buildSymTensor(3, outputDims, NULL);

    kernel_t kernel;
    initKernelExplicit(&kernel, 7, 3, 1, 2);
    quantization_t *sq = quantizationInitSymInt32(HALF_AWAY);
    layer_t *conv1d = buildBorrowedConv1dLayer(weights, bias, &kernel, sq);

    conv1dForward(conv1d, input, output, NULL);

    int32_t *m = (int32_t *)output->data;
    for (size_t i = 0; i < expectedForward_conv1dSym_explicitPadding_len; i++) {
        TEST_ASSERT_INT_WITHIN(forwardMantissaTol_conv1dSym_explicitPadding,
                               expectedForward_conv1dSym_explicitPadding[i], m[i]);
    }
    float scale = symScaleOf(output);
    TEST_ASSERT_FLOAT_WITHIN(expectedForwardScale_conv1dSym_explicitPadding *
                                 forwardScaleTol_conv1dSym_explicitPadding,
                             expectedForwardScale_conv1dSym_explicitPadding, scale);
    for (size_t i = 0; i < expectedForwardDequant_conv1dSym_explicitPadding_len; i++) {
        TEST_ASSERT_FLOAT_WITHIN(forwardDequantTol_conv1dSym_explicitPadding,
                                 expectedForwardDequant_conv1dSym_explicitPadding[i],
                                 (float)m[i] * scale);
    }
}

void testConv1dCalcWeightGradsSymGroupsGrouped() {
    size_t weightDims[] = {8, 2, 2};
    size_t biasDims[] = {8};
    size_t inputDims[] = {1, 4, 5};
    size_t lossDims[] = {1, 8, 4};

    parameter_t *weights = buildSymParam(3, weightDims, weight_conv1dSym_groupsGroupedSym);
    parameter_t *bias = buildSymParam(1, biasDims, bias_conv1dSym_groupsGroupedSym);
    tensor_t *input = buildSymTensor(3, inputDims, input_conv1dSym_groupsGroupedSym);
    tensor_t *lossGrad = buildSymTensor(3, lossDims, lossGrad_conv1dSym_groupsGroupedSym);

    kernel_t kernel;
    initKernel(&kernel, 2, VALID, 1, 1);
    conv1dConfig_t cfg;
    quantization_t *sq = quantizationInitSymInt32(HALF_AWAY);
    initConv1dConfigWithWeightsAndBias(&cfg, &kernel, weights, bias, 2, sq, sq, sq, sq);

    conv1dCalcWeightGradsSymInt32(&cfg, input, lossGrad, NULL);

    int32_t *m = (int32_t *)weights->grad->data;
    for (size_t i = 0; i < expectedWeightGrad_conv1dSym_groupsGroupedSym_len; i++) {
        TEST_ASSERT_INT_WITHIN(weightGradMantissaTol_conv1dSym_groupsGroupedSym,
                               expectedWeightGrad_conv1dSym_groupsGroupedSym[i], m[i]);
    }
    float scale = symScaleOf(weights->grad);
    TEST_ASSERT_FLOAT_WITHIN(expectedWeightGradScale_conv1dSym_groupsGroupedSym * 1e-4f,
                             expectedWeightGradScale_conv1dSym_groupsGroupedSym, scale);
    for (size_t i = 0; i < expectedWeightGradDequant_conv1dSym_groupsGroupedSym_len; i++) {
        TEST_ASSERT_FLOAT_WITHIN(weightGradDequantTol_conv1dSym_groupsGroupedSym,
                                 expectedWeightGradDequant_conv1dSym_groupsGroupedSym[i],
                                 (float)m[i] * scale);
    }
}

void testConv1dKernelSymScatterStrideDilation() {
    size_t weightDims[] = {1, 1, 2};
    size_t lossDims[] = {1, 1, 3};
    size_t propDims[] = {1, 1, 9};

    tensor_t *weight = buildSymTensor(3, weightDims, weight_conv1dSym_strideDilationSym);
    tensor_t *lossGrad = buildSymTensor(3, lossDims, lossGrad_conv1dSym_strideDilationSym);
    tensor_t *propLoss = buildSymTensor(3, propDims, NULL);

    kernel_t kernel;
    initKernel(&kernel, 2, VALID, 2, 3); /* size=2, VALID, dilation=2, stride=3 */

    /* Direct kernel call, bypassing executeOp: pins the kernel's raw output,
     * not the requantized propLoss wire (testConv1dBackwardSymStrideDilation). */
    convTranspose1dKernelSymInt32(lossGrad, weight, NULL, &kernel, 1, 0, propLoss, NULL);

    int32_t *m = (int32_t *)propLoss->data;
    for (size_t i = 0; i < expectedPropLossRawKernel_conv1dSym_strideDilationSym_len; i++) {
        TEST_ASSERT_INT_WITHIN(propLossRawKernelMantissaTol_conv1dSym_strideDilationSym,
                               expectedPropLossRawKernel_conv1dSym_strideDilationSym[i], m[i]);
    }
    float scale = symScaleOf(propLoss);
    TEST_ASSERT_FLOAT_WITHIN(expectedPropLossRawKernelScale_conv1dSym_strideDilationSym * 1e-4f,
                             expectedPropLossRawKernelScale_conv1dSym_strideDilationSym, scale);
    for (size_t i = 0; i < expectedPropLossRawKernelDequant_conv1dSym_strideDilationSym_len; i++) {
        TEST_ASSERT_FLOAT_WITHIN(propLossRawKernelDequantTol_conv1dSym_strideDilationSym,
                                 expectedPropLossRawKernelDequant_conv1dSym_strideDilationSym[i],
                                 (float)m[i] * scale);
    }
}

void testConv1dCalcBiasGradsSymPointwise() {
    size_t weightDims[] = {4, 3, 1};
    size_t biasDims[] = {4};
    size_t lossDims[] = {2, 4, 5};

    parameter_t *weights = buildSymParam(3, weightDims, weight_conv1dSym_pointwise);
    parameter_t *bias = buildSymParam(1, biasDims, bias_conv1dSym_pointwise);
    tensor_t *lossGrad = buildSymTensor(3, lossDims, lossGrad_conv1dSym_pointwise);

    kernel_t kernel;
    initKernel(&kernel, 1, VALID, 1, 1);
    conv1dConfig_t cfg;
    quantization_t *sq = quantizationInitSymInt32(HALF_AWAY);
    initConv1dConfigWithWeightsAndBias(&cfg, &kernel, weights, bias, 1, sq, sq, sq, sq);
    cfg.biasGradAccMode = OUT_ACC_FIXED_SCALE; /* the bias golds model the fixed-grid scheme */

    conv1dCalcBiasGradsSymInt32(&cfg, lossGrad, NULL);

    int32_t *m = (int32_t *)bias->grad->data;
    for (size_t i = 0; i < expectedBiasGrad_conv1dSym_pointwise_len; i++) {
        TEST_ASSERT_INT_WITHIN(biasGradMantissaTol_conv1dSym_pointwise,
                               expectedBiasGrad_conv1dSym_pointwise[i], m[i]);
    }
    float scale = symScaleOf(bias->grad);
    TEST_ASSERT_FLOAT_WITHIN(expectedBiasGradScale_conv1dSym_pointwise * 1e-4f,
                             expectedBiasGradScale_conv1dSym_pointwise, scale);
    for (size_t i = 0; i < expectedBiasGradDequant_conv1dSym_pointwise_len; i++) {
        TEST_ASSERT_FLOAT_WITHIN(biasGradDequantTol_conv1dSym_pointwise,
                                 expectedBiasGradDequant_conv1dSym_pointwise[i],
                                 (float)m[i] * scale);
    }
}

/* Expect produced-wire values after executeOp requantization: the propLoss
 * expectations here and in the other testConv1dBackwardSym* tests are the
 * int12-requantized wire, not the kernel's raw output
 * (testConv1dKernelSymScatterStrideDilation pins that). */
void testConv1dBackwardSymExplicitPadding() {
    size_t weightDims[] = {3, 2, 7};
    size_t biasDims[] = {3};
    size_t inputDims[] = {1, 2, 10};
    size_t outputDims[] = {1, 3, 5};

    parameter_t *weights = buildSymParam(3, weightDims, weight_conv1dSym_explicitPadding);
    parameter_t *bias = buildSymParam(1, biasDims, bias_conv1dSym_explicitPadding);
    tensor_t *input = buildSymTensor(3, inputDims, input_conv1dSym_explicitPadding);
    tensor_t *lossGrad = buildSymTensor(3, outputDims, lossGrad_conv1dSym_explicitPadding);
    tensor_t *propLoss = buildSymTensor(3, inputDims, NULL);

    kernel_t kernel;
    initKernelExplicit(&kernel, 7, 3, 1, 2); /* K=7, pad=3, dilation=1, stride=2 */
    conv1dConfig_t cfg;
    quantization_t *sq = quantizationInitSymInt32(HALF_AWAY);
    static layerConfig_t lc;
    static layer_t layer;
    initConv1dConfigWithWeightsAndBias(&cfg, &kernel, weights, bias, 1, sq, sq, sq, sq);
    cfg.biasGradAccMode = OUT_ACC_FIXED_SCALE; /* the bias golds model the fixed-grid scheme */
    layer.type = CONV1D;
    lc.conv1d = &cfg;
    layer.config = &lc;

    conv1dBackward(&layer, input, lossGrad, propLoss, NULL);

    /* propLoss (dx) */
    int32_t *dx = (int32_t *)propLoss->data;
    for (size_t i = 0; i < expectedPropLoss_conv1dSym_explicitPadding_len; i++) {
        TEST_ASSERT_INT_WITHIN(propLossMantissaTol_conv1dSym_explicitPadding,
                               expectedPropLoss_conv1dSym_explicitPadding[i], dx[i]);
    }
    float dxScale = symScaleOf(propLoss);
    TEST_ASSERT_FLOAT_WITHIN(expectedPropLossScale_conv1dSym_explicitPadding * 1e-4f,
                             expectedPropLossScale_conv1dSym_explicitPadding, dxScale);
    for (size_t i = 0; i < expectedPropLossDequant_conv1dSym_explicitPadding_len; i++) {
        TEST_ASSERT_FLOAT_WITHIN(propLossDequantTol_conv1dSym_explicitPadding,
                                 expectedPropLossDequant_conv1dSym_explicitPadding[i],
                                 (float)dx[i] * dxScale);
    }
    /* weightGrad */
    int32_t *dw = (int32_t *)weights->grad->data;
    float dwScale = symScaleOf(weights->grad);
    for (size_t i = 0; i < expectedWeightGrad_conv1dSym_explicitPadding_len; i++) {
        TEST_ASSERT_INT_WITHIN(weightGradMantissaTol_conv1dSym_explicitPadding,
                               expectedWeightGrad_conv1dSym_explicitPadding[i], dw[i]);
        TEST_ASSERT_FLOAT_WITHIN(weightGradDequantTol_conv1dSym_explicitPadding,
                                 expectedWeightGradDequant_conv1dSym_explicitPadding[i],
                                 (float)dw[i] * dwScale);
    }
    /* biasGrad */
    int32_t *db = (int32_t *)bias->grad->data;
    float dbScale = symScaleOf(bias->grad);
    for (size_t i = 0; i < expectedBiasGrad_conv1dSym_explicitPadding_len; i++) {
        TEST_ASSERT_INT_WITHIN(biasGradMantissaTol_conv1dSym_explicitPadding,
                               expectedBiasGrad_conv1dSym_explicitPadding[i], db[i]);
        TEST_ASSERT_FLOAT_WITHIN(biasGradDequantTol_conv1dSym_explicitPadding,
                                 expectedBiasGradDequant_conv1dSym_explicitPadding[i],
                                 (float)db[i] * dbScale);
    }
}

/* SYM_INT32 CAUSAL (K=3, stride 2): the SYM kernels take padLeft from the
 * same geometry as FLOAT32, pinned against the int12 emulation of the gold.
 * The layer borrows *q; the caller frees it after freeConv1dLayer. */
static layer_t *buildSymCausalStride2Layer(tensor_t **input, quantization_t **q) {
    size_t weightDims[] = {3, 2, 3};
    size_t biasDims[] = {3};
    size_t inputDims[] = {2, 2, 12};
    parameter_t *weights = buildSymParam(3, weightDims, weight_conv1dSym_causalStride2);
    parameter_t *bias = buildSymParam(1, biasDims, bias_conv1dSym_causalStride2);
    *input = buildSymTensor(3, inputDims, input_conv1dSym_causalStride2);
    kernel_t *kernel = reserveMemory(sizeof(kernel_t));
    initKernel(kernel, 3, CAUSAL, 1, 2);
    *q = quantizationInitSymInt32(HALF_AWAY);
    return buildBorrowedConv1dLayer(weights, bias, kernel, *q);
}

void testConv1dForwardSymCausalStride2(void) {
    size_t outputDims[] = {2, 3, 6};
    tensor_t *input;
    quantization_t *q;
    layer_t *conv1d = buildSymCausalStride2Layer(&input, &q);
    tensor_t *output = buildSymTensor(3, outputDims, NULL);

    conv1dForward(conv1d, input, output, NULL);

    int32_t *m = (int32_t *)output->data;
    for (size_t i = 0; i < expectedForward_conv1dSym_causalStride2_len; i++) {
        TEST_ASSERT_INT_WITHIN(forwardMantissaTol_conv1dSym_causalStride2,
                               expectedForward_conv1dSym_causalStride2[i], m[i]);
    }
    float scale = symScaleOf(output);
    TEST_ASSERT_FLOAT_WITHIN(expectedForwardScale_conv1dSym_causalStride2 *
                                 forwardScaleTol_conv1dSym_causalStride2,
                             expectedForwardScale_conv1dSym_causalStride2, scale);
    for (size_t i = 0; i < expectedForwardDequant_conv1dSym_causalStride2_len; i++) {
        TEST_ASSERT_FLOAT_WITHIN(forwardDequantTol_conv1dSym_causalStride2,
                                 expectedForwardDequant_conv1dSym_causalStride2[i],
                                 (float)m[i] * scale);
    }

    freeConv1dLayer(conv1d);
    freeQuantization(q);
    freeTensor(output);
    freeTensor(input);
}

void testConv1dBackwardSymCausalStride2(void) {
    size_t inputDims[] = {2, 2, 12};
    size_t outputDims[] = {2, 3, 6};
    tensor_t *input;
    quantization_t *q;
    layer_t *conv1d = buildSymCausalStride2Layer(&input, &q);
    conv1dConfig_t *cfg = conv1d->config->conv1d;
    cfg->biasGradAccMode = OUT_ACC_FIXED_SCALE; /* the bias golds model the fixed-grid scheme */
    tensor_t *lossGrad = buildSymTensor(3, outputDims, lossGrad_conv1dSym_causalStride2);
    tensor_t *propLoss = buildSymTensor(3, inputDims, NULL);

    conv1dBackward(conv1d, input, lossGrad, propLoss, NULL);

    int32_t *dx = (int32_t *)propLoss->data;
    for (size_t i = 0; i < expectedPropLoss_conv1dSym_causalStride2_len; i++) {
        TEST_ASSERT_INT_WITHIN(propLossMantissaTol_conv1dSym_causalStride2,
                               expectedPropLoss_conv1dSym_causalStride2[i], dx[i]);
    }
    float dxScale = symScaleOf(propLoss);
    TEST_ASSERT_FLOAT_WITHIN(expectedPropLossScale_conv1dSym_causalStride2 * 1e-4f,
                             expectedPropLossScale_conv1dSym_causalStride2, dxScale);
    for (size_t i = 0; i < expectedPropLossDequant_conv1dSym_causalStride2_len; i++) {
        TEST_ASSERT_FLOAT_WITHIN(propLossDequantTol_conv1dSym_causalStride2,
                                 expectedPropLossDequant_conv1dSym_causalStride2[i],
                                 (float)dx[i] * dxScale);
    }
    int32_t *dw = (int32_t *)cfg->weights->grad->data;
    float dwScale = symScaleOf(cfg->weights->grad);
    for (size_t i = 0; i < expectedWeightGrad_conv1dSym_causalStride2_len; i++) {
        TEST_ASSERT_INT_WITHIN(weightGradMantissaTol_conv1dSym_causalStride2,
                               expectedWeightGrad_conv1dSym_causalStride2[i], dw[i]);
        TEST_ASSERT_FLOAT_WITHIN(weightGradDequantTol_conv1dSym_causalStride2,
                                 expectedWeightGradDequant_conv1dSym_causalStride2[i],
                                 (float)dw[i] * dwScale);
    }
    int32_t *db = (int32_t *)cfg->bias->grad->data;
    float dbScale = symScaleOf(cfg->bias->grad);
    for (size_t i = 0; i < expectedBiasGrad_conv1dSym_causalStride2_len; i++) {
        TEST_ASSERT_INT_WITHIN(biasGradMantissaTol_conv1dSym_causalStride2,
                               expectedBiasGrad_conv1dSym_causalStride2[i], db[i]);
        TEST_ASSERT_FLOAT_WITHIN(biasGradDequantTol_conv1dSym_causalStride2,
                                 expectedBiasGradDequant_conv1dSym_causalStride2[i],
                                 (float)db[i] * dbScale);
    }

    freeConv1dLayer(conv1d);
    freeQuantization(q);
    freeTensor(propLoss);
    freeTensor(lossGrad);
    freeTensor(input);
}

void testConv1dBackwardSymGroupsGrouped() {
    size_t weightDims[] = {8, 2, 2};
    size_t biasDims[] = {8};
    size_t inputDims[] = {1, 4, 5};
    size_t outputDims[] = {1, 8, 4};

    parameter_t *weights = buildSymParam(3, weightDims, weight_conv1dSym_groupsGroupedSym);
    parameter_t *bias = buildSymParam(1, biasDims, bias_conv1dSym_groupsGroupedSym);
    tensor_t *input = buildSymTensor(3, inputDims, input_conv1dSym_groupsGroupedSym);
    tensor_t *lossGrad = buildSymTensor(3, outputDims, lossGrad_conv1dSym_groupsGroupedSym);
    tensor_t *propLoss = buildSymTensor(3, inputDims, NULL);

    kernel_t kernel;
    initKernel(&kernel, 2, VALID, 1, 1);
    conv1dConfig_t cfg;
    quantization_t *sq = quantizationInitSymInt32(HALF_AWAY);
    static layerConfig_t lc;
    static layer_t layer;
    initConv1dConfigWithWeightsAndBias(&cfg, &kernel, weights, bias, 2, sq, sq, sq, sq);
    cfg.biasGradAccMode = OUT_ACC_FIXED_SCALE; /* the bias golds model the fixed-grid scheme */
    layer.type = CONV1D;
    lc.conv1d = &cfg;
    layer.config = &lc;

    conv1dBackward(&layer, input, lossGrad, propLoss, NULL);

    /* propLoss (dx) */
    int32_t *dx = (int32_t *)propLoss->data;
    for (size_t i = 0; i < expectedPropLoss_conv1dSym_groupsGroupedSym_len; i++) {
        TEST_ASSERT_INT_WITHIN(propLossMantissaTol_conv1dSym_groupsGroupedSym,
                               expectedPropLoss_conv1dSym_groupsGroupedSym[i], dx[i]);
    }
    float dxScale = symScaleOf(propLoss);
    TEST_ASSERT_FLOAT_WITHIN(expectedPropLossScale_conv1dSym_groupsGroupedSym * 1e-4f,
                             expectedPropLossScale_conv1dSym_groupsGroupedSym, dxScale);
    for (size_t i = 0; i < expectedPropLossDequant_conv1dSym_groupsGroupedSym_len; i++) {
        TEST_ASSERT_FLOAT_WITHIN(propLossDequantTol_conv1dSym_groupsGroupedSym,
                                 expectedPropLossDequant_conv1dSym_groupsGroupedSym[i],
                                 (float)dx[i] * dxScale);
    }
    /* weightGrad */
    int32_t *dw = (int32_t *)weights->grad->data;
    float dwScale = symScaleOf(weights->grad);
    for (size_t i = 0; i < expectedWeightGrad_conv1dSym_groupsGroupedSym_len; i++) {
        TEST_ASSERT_INT_WITHIN(weightGradMantissaTol_conv1dSym_groupsGroupedSym,
                               expectedWeightGrad_conv1dSym_groupsGroupedSym[i], dw[i]);
        TEST_ASSERT_FLOAT_WITHIN(weightGradDequantTol_conv1dSym_groupsGroupedSym,
                                 expectedWeightGradDequant_conv1dSym_groupsGroupedSym[i],
                                 (float)dw[i] * dwScale);
    }
    /* biasGrad */
    int32_t *db = (int32_t *)bias->grad->data;
    float dbScale = symScaleOf(bias->grad);
    for (size_t i = 0; i < expectedBiasGrad_conv1dSym_groupsGroupedSym_len; i++) {
        TEST_ASSERT_INT_WITHIN(biasGradMantissaTol_conv1dSym_groupsGroupedSym,
                               expectedBiasGrad_conv1dSym_groupsGroupedSym[i], db[i]);
        TEST_ASSERT_FLOAT_WITHIN(biasGradDequantTol_conv1dSym_groupsGroupedSym,
                                 expectedBiasGradDequant_conv1dSym_groupsGroupedSym[i],
                                 (float)db[i] * dbScale);
    }
}

void testConv1dBackwardSymStrideDilation() {
    size_t weightDims[] = {1, 1, 2};
    size_t inputDims[] = {1, 1, 9};
    size_t outputDims[] = {1, 1, 3};

    parameter_t *weights = buildSymParam(3, weightDims, weight_conv1dSym_strideDilationSym);
    tensor_t *input = buildSymTensor(3, inputDims, input_conv1dSym_strideDilationSym);
    tensor_t *lossGrad = buildSymTensor(3, outputDims, lossGrad_conv1dSym_strideDilationSym);
    tensor_t *propLoss = buildSymTensor(3, inputDims, NULL);

    kernel_t kernel;
    initKernel(&kernel, 2, VALID, 2, 3); /* size=2, VALID, dilation=2, stride=3 */
    conv1dConfig_t cfg;
    quantization_t *sq = quantizationInitSymInt32(HALF_AWAY);
    static layerConfig_t lc;
    static layer_t layer;
    initConv1dConfigWithWeightsAndBias(&cfg, &kernel, weights, NULL, 1, sq, sq, sq, sq);
    layer.type = CONV1D;
    lc.conv1d = &cfg;
    layer.config = &lc;

    conv1dBackward(&layer, input, lossGrad, propLoss, NULL);

    /* propLoss (dx) */
    int32_t *dx = (int32_t *)propLoss->data;
    for (size_t i = 0; i < expectedPropLoss_conv1dSym_strideDilationSym_len; i++) {
        TEST_ASSERT_INT_WITHIN(propLossMantissaTol_conv1dSym_strideDilationSym,
                               expectedPropLoss_conv1dSym_strideDilationSym[i], dx[i]);
    }
    float dxScale = symScaleOf(propLoss);
    TEST_ASSERT_FLOAT_WITHIN(expectedPropLossScale_conv1dSym_strideDilationSym * 1e-4f,
                             expectedPropLossScale_conv1dSym_strideDilationSym, dxScale);
    for (size_t i = 0; i < expectedPropLossDequant_conv1dSym_strideDilationSym_len; i++) {
        TEST_ASSERT_FLOAT_WITHIN(propLossDequantTol_conv1dSym_strideDilationSym,
                                 expectedPropLossDequant_conv1dSym_strideDilationSym[i],
                                 (float)dx[i] * dxScale);
    }
    /* weightGrad */
    int32_t *dw = (int32_t *)weights->grad->data;
    float dwScale = symScaleOf(weights->grad);
    for (size_t i = 0; i < expectedWeightGrad_conv1dSym_strideDilationSym_len; i++) {
        TEST_ASSERT_INT_WITHIN(weightGradMantissaTol_conv1dSym_strideDilationSym,
                               expectedWeightGrad_conv1dSym_strideDilationSym[i], dw[i]);
        TEST_ASSERT_FLOAT_WITHIN(weightGradDequantTol_conv1dSym_strideDilationSym,
                                 expectedWeightGradDequant_conv1dSym_strideDilationSym[i],
                                 (float)dw[i] * dwScale);
    }
    /* no biasGrad: bias == NULL */
}

/* Exercise loss-shape validation before gradient dispatch: a lossGrad whose
 * batch or channel count disagrees with the forward geometry would read or
 * write out of bounds in the gradient kernels. Data is all-zero; only shapes
 * matter. */

void testConv1dWeightGradFloatRejectsBatchMismatch() {
    size_t weightDims[] = {1, 1, 2};
    size_t inputDims[] = {2, 1, 5}; // forward batch 2
    size_t outputDims[] = {2, 1, 4};
    float weightData[2] = {0};
    float inputData[10] = {0};
    float outBuf[8] = {0};
    conv1dFixtureSetup_t s = {
        .weightDims = weightDims,
        .biasDims = NULL,
        .inputDims = inputDims,
        .outputDims = outputDims,
        .hasBias = 0,
        .kSize = 2,
        .padding = VALID,
        .paddingAmount = 0,
        .dilation = 1,
        .stride = 1,
        .groups = 1,
        .weightData = weightData,
        .biasData = NULL,
        .inputData = inputData,
    };
    conv1dRunResult_t r = conv1dRunForward(s, outBuf);

    size_t lossDims[] = {1, 1, 4}; // lossGrad batch 1 != forward batch 2
    float lossData[4] = {0};
    tensor_t *lossGrad = makeFloatTensor(lossDims, 3, lossData);
    size_t propDims[] = {2, 1, 5};
    tensor_t *propLoss = makeFloatTensor(propDims, 3, NULL);

    ASSERT_EXITS_WITH_OUTPUT(1, "Conv1d backward: loss dim 0",
                             conv1dBackward(r.layer, r.input, lossGrad, propLoss, NULL));
}

void testConv1dWeightGradFloatRejectsOutChannelMismatch() {
    size_t weightDims[] = {1, 1, 2}; // weight Cout = 1
    size_t inputDims[] = {1, 1, 5};
    size_t outputDims[] = {1, 1, 4};
    float weightData[2] = {0};
    float inputData[5] = {0};
    float outBuf[4] = {0};
    conv1dFixtureSetup_t s = {
        .weightDims = weightDims,
        .biasDims = NULL,
        .inputDims = inputDims,
        .outputDims = outputDims,
        .hasBias = 0,
        .kSize = 2,
        .padding = VALID,
        .paddingAmount = 0,
        .dilation = 1,
        .stride = 1,
        .groups = 1,
        .weightData = weightData,
        .biasData = NULL,
        .inputData = inputData,
    };
    conv1dRunResult_t r = conv1dRunForward(s, outBuf);

    size_t lossDims[] = {1, 3, 4}; // outChannels 3 != weight Cout 1
    float lossData[12] = {0};
    tensor_t *lossGrad = makeFloatTensor(lossDims, 3, lossData);
    size_t propDims[] = {1, 1, 5};
    tensor_t *propLoss = makeFloatTensor(propDims, 3, NULL);

    ASSERT_EXITS_WITH_OUTPUT(1, "Conv1d backward: loss dim 1",
                             conv1dBackward(r.layer, r.input, lossGrad, propLoss, NULL));
}

/* Input channels must match the stored weight geometry (Cin-per-group * groups).
 * groups 2 with a 1-channel input: a check that forgot the groups factor would
 * accept it. */
void testConv1dForwardRejectsInputChannelMismatch(void) {
    size_t weightDims[] = {4, 1, 2}; // [Cout=4, Cin/groups=1, K=2], groups 2 -> weight Cin = 2
    float weightData[8] = {0};
    tensor_t *weightParam = makeFloatTensor(weightDims, 3, weightData);
    parameter_t *weights = parameterInit(weightParam, NULL);

    kernel_t kernel;
    initKernel(&kernel, 2, VALID, 1, 1);
    quantization_t *q = quantizationInitFloat();
    layer_t *layer = buildBorrowedConv1dLayerGrouped(weights, NULL, &kernel, 2, q);

    size_t inputDims[] = {1, 1, 5};
    tensor_t *input = makeFloatTensor(inputDims, 3, NULL);
    size_t outputDims[] = {1, 4, 4};
    tensor_t *output = makeFloatTensor(outputDims, 3, NULL);

    ASSERT_EXITS_WITH_OUTPUT(
        1, "Conv1d: input channels (1) must equal weight in-channels-per-group * groups (2)",
        layerFunctions[CONV1D].forward(layer, input, output, NULL));
}

/* Create-time trainable knob (trainable_t). */
static layer_t *buildFloatConv1dWithTrainable(trainable_t trainable) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    const rngKey_t initKey = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    layer_t *layer = conv1dLayerInitOwning(&(conv1dInit_t){.inChannels = 2,
                                                           .outChannels = 3,
                                                           .kernelSize = 3,
                                                           .trainable = trainable,
                                                           .weightInit.key = &initKey},
                                           &lq);
    freeQuantization(q);
    return layer;
}

void testConv1dFactoryFrozenElidesGrads(void) {
    layer_t *layer = buildFloatConv1dWithTrainable(TRAINABLE_FALSE);
    conv1dConfig_t *cfg = layer->config->conv1d;
    bool weightsGradNull = cfg->weights->grad == NULL;
    bool biasGradNull = cfg->bias->grad == NULL;
    bool frozen = layerIsFrozen(layer);
    freeConv1dLayer(layer);
    TEST_ASSERT_TRUE(weightsGradNull);
    TEST_ASSERT_TRUE(biasGradNull);
    TEST_ASSERT_TRUE(frozen);
}

void testConv1dFactoryDefaultAllocatesGrads(void) {
    layer_t *layer = buildFloatConv1dWithTrainable(TRAINABLE_DEFAULT);
    conv1dConfig_t *cfg = layer->config->conv1d;
    bool weightsGradPresent = cfg->weights->grad != NULL;
    bool biasGradPresent = cfg->bias->grad != NULL;
    bool frozen = layerIsFrozen(layer);
    freeConv1dLayer(layer);
    TEST_ASSERT_TRUE(weightsGradPresent);
    TEST_ASSERT_TRUE(biasGradPresent);
    TEST_ASSERT_FALSE(frozen);
}

/* A frozen twin must skip the weight/bias
 * grad writes entirely (buffers stay all-zero) while still producing a
 * propLoss byte-identical to its trainable twin. Hand-seeded FLOAT32
 * fixtures via buildBorrowedConv1dLayer (deterministic, no RNG) so the two
 * twins start out bit-identical; only `frozen` differs. */
void testConv1dBackwardFrozenTwinPropLossIdenticalGradsZero(void) {
    size_t weightDims[] = {1, 1, 2};
    size_t biasDims[] = {1};
    size_t inputDims[] = {1, 1, 4};
    size_t outputDims[] = {1, 1, 3};

    tensor_t *weightParamA = makeFloatTensor(weightDims, 3, (float[]){1.f, -1.f});
    tensor_t *weightGradA = gradInitFloat(weightParamA, NULL);
    parameter_t *weightsA = parameterInit(weightParamA, weightGradA);
    tensor_t *biasParamA = makeFloatTensor(biasDims, 1, (float[]){0.5f});
    tensor_t *biasGradA = gradInitFloat(biasParamA, NULL);
    parameter_t *biasA = parameterInit(biasParamA, biasGradA);
    kernel_t kernelA;
    initKernel(&kernelA, 2, VALID, 1, 1);
    quantization_t *q = quantizationInitFloat();
    layer_t *trainableTwin = buildBorrowedConv1dLayer(weightsA, biasA, &kernelA, q);

    tensor_t *weightParamB = makeFloatTensor(weightDims, 3, (float[]){1.f, -1.f});
    tensor_t *weightGradB = gradInitFloat(weightParamB, NULL);
    parameter_t *weightsB = parameterInit(weightParamB, weightGradB);
    tensor_t *biasParamB = makeFloatTensor(biasDims, 1, (float[]){0.5f});
    tensor_t *biasGradB = gradInitFloat(biasParamB, NULL);
    parameter_t *biasB = parameterInit(biasParamB, biasGradB);
    kernel_t kernelB;
    initKernel(&kernelB, 2, VALID, 1, 1);
    layer_t *frozenTwin = buildBorrowedConv1dLayer(weightsB, biasB, &kernelB, q);
    frozenTwin->config->conv1d->frozen = true;

    tensor_t *input = makeFloatTensor(inputDims, 3, (float[]){1.f, 2.f, 3.f, 4.f});
    tensor_t *lossGrad = makeFloatTensor(outputDims, 3, (float[]){1.f, 1.f, 1.f});
    tensor_t *propLossTrainable = makeFloatTensor(inputDims, 3, NULL);
    tensor_t *propLossFrozen = makeFloatTensor(inputDims, 3, NULL);

    conv1dBackward(trainableTwin, input, lossGrad, propLossTrainable, NULL);
    conv1dBackward(frozenTwin, input, lossGrad, propLossFrozen, NULL);

    size_t numWeights = calcNumberOfElementsByTensor(weightParamA);
    size_t numBias = calcNumberOfElementsByTensor(biasParamA);
    size_t numPropLoss = calcNumberOfElementsByTensor(propLossTrainable);

    bool trainableWeightGradNonzero = false;
    bool frozenWeightGradAllZero = true;
    for (size_t i = 0; i < numWeights; i++) {
        if (((float *)weightGradA->data)[i] != 0.0f) {
            trainableWeightGradNonzero = true;
        }
        if (((float *)weightGradB->data)[i] != 0.0f) {
            frozenWeightGradAllZero = false;
        }
    }
    bool trainableBiasGradNonzero = false;
    bool frozenBiasGradAllZero = true;
    for (size_t i = 0; i < numBias; i++) {
        if (((float *)biasGradA->data)[i] != 0.0f) {
            trainableBiasGradNonzero = true;
        }
        if (((float *)biasGradB->data)[i] != 0.0f) {
            frozenBiasGradAllZero = false;
        }
    }
    bool propLossIdentical =
        memcmp(propLossTrainable->data, propLossFrozen->data,
               calcNumberOfBytesForData(propLossTrainable->quantization, numPropLoss)) == 0;

    TEST_ASSERT_TRUE_MESSAGE(trainableWeightGradNonzero,
                             "trainable twin weight grad must be written (nonzero)");
    TEST_ASSERT_TRUE_MESSAGE(frozenWeightGradAllZero,
                             "frozen twin weight grad must stay untouched (all-zero)");
    TEST_ASSERT_TRUE_MESSAGE(trainableBiasGradNonzero,
                             "trainable twin bias grad must be written (nonzero)");
    TEST_ASSERT_TRUE_MESSAGE(frozenBiasGradAllZero,
                             "frozen twin bias grad must stay untouched (all-zero)");
    TEST_ASSERT_TRUE_MESSAGE(propLossIdentical, "propLoss must be byte-identical between twins");
}

/* Factory-frozen layer (grads == NULL): conv1dBackward must complete
 * without dereferencing the absent grad buffers; ASan catches any NULL/OOB
 * deref. */
void testConv1dBackwardFrozenFactoryLayerRunsWithoutGradBuffers(void) {
    layer_t *layer = buildFloatConv1dWithTrainable(TRAINABLE_FALSE);

    size_t inputDims[] = {1, 2, 5};
    size_t outputDims[] = {1, 3, 3};
    tensor_t *input =
        makeFloatTensor(inputDims, 3, (float[]){1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f, 9.f, 10.f});
    tensor_t *lossGrad =
        makeFloatTensor(outputDims, 3, (float[]){1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f});
    tensor_t *propLoss = makeFloatTensor(inputDims, 3, NULL);

    conv1dBackward(layer, input, lossGrad, propLoss, NULL);

    bool gradStillNull = layer->config->conv1d->weights->grad == NULL;
    freeConv1dLayer(layer);

    TEST_ASSERT_TRUE(gradStillNull);
}

/* propLoss == NULL is a grads-only call: weight/bias grads must be computed
 * exactly as with a real propLoss, and no dx memory may be touched. Twin
 * fixture (both trainable, hand-seeded, bit-identical): twin A gets a real
 * propLoss buffer, twin B a literal NULL; the grads must match byte-for-byte
 * and twin A's propLoss must be non-degenerate. */
void testConv1dBackwardNullPropLossComputesGradsOnly(void) {
    size_t weightDims[] = {1, 1, 2};
    size_t biasDims[] = {1};
    size_t inputDims[] = {1, 1, 4};

    tensor_t *weightParamA = makeFloatTensor(weightDims, 3, (float[]){1.f, -1.f});
    tensor_t *weightGradA = gradInitFloat(weightParamA, NULL);
    parameter_t *weightsA = parameterInit(weightParamA, weightGradA);
    tensor_t *biasParamA = makeFloatTensor(biasDims, 1, (float[]){0.5f});
    tensor_t *biasGradA = gradInitFloat(biasParamA, NULL);
    parameter_t *biasA = parameterInit(biasParamA, biasGradA);
    kernel_t kernelA;
    initKernel(&kernelA, 2, VALID, 1, 1);
    quantization_t *q = quantizationInitFloat();
    layer_t *twinA = buildBorrowedConv1dLayer(weightsA, biasA, &kernelA, q);

    tensor_t *weightParamB = makeFloatTensor(weightDims, 3, (float[]){1.f, -1.f});
    tensor_t *weightGradB = gradInitFloat(weightParamB, NULL);
    parameter_t *weightsB = parameterInit(weightParamB, weightGradB);
    tensor_t *biasParamB = makeFloatTensor(biasDims, 1, (float[]){0.5f});
    tensor_t *biasGradB = gradInitFloat(biasParamB, NULL);
    parameter_t *biasB = parameterInit(biasParamB, biasGradB);
    kernel_t kernelB;
    initKernel(&kernelB, 2, VALID, 1, 1);
    layer_t *twinB = buildBorrowedConv1dLayer(weightsB, biasB, &kernelB, q);

    tensor_t *input = makeFloatTensor(inputDims, 3, (float[]){1.f, 2.f, 3.f, 4.f});
    tensor_t *lossGrad = makeFloatTensor((size_t[]){1, 1, 3}, 3, (float[]){1.f, 1.f, 1.f});
    tensor_t *propLossA = makeFloatTensor(inputDims, 3, NULL);

    conv1dBackward(twinA, input, lossGrad, propLossA, NULL);
    conv1dBackward(twinB, input, lossGrad, NULL, NULL);

    size_t numWeights = calcNumberOfElementsByTensor(weightParamA);
    size_t numBias = calcNumberOfElementsByTensor(biasParamA);
    size_t numPropLoss = calcNumberOfElementsByTensor(propLossA);

    bool weightGradsIdentical =
        memcmp(weightGradA->data, weightGradB->data,
               calcNumberOfBytesForData(weightGradA->quantization, numWeights)) == 0;
    bool biasGradsIdentical =
        memcmp(biasGradA->data, biasGradB->data,
               calcNumberOfBytesForData(biasGradA->quantization, numBias)) == 0;
    bool propLossANonDegenerate = false;
    for (size_t i = 0; i < numPropLoss; i++) {
        if (((float *)propLossA->data)[i] != 0.0f) {
            propLossANonDegenerate = true;
        }
    }

    TEST_ASSERT_TRUE_MESSAGE(
        weightGradsIdentical,
        "weight grads must be byte-identical between the real-propLoss and NULL-propLoss twins");
    TEST_ASSERT_TRUE_MESSAGE(
        biasGradsIdentical,
        "bias grads must be byte-identical between the real-propLoss and NULL-propLoss twins");
    TEST_ASSERT_TRUE_MESSAGE(propLossANonDegenerate,
                             "twin A's propLoss must be non-degenerate (nonzero), proving the "
                             "NULL round only skipped dx");
}

/* ---- Conv1d forward with a grouped SYM weight --------------------------
 *
 * Fixture: IC=2, OC=3, K=3, L=6, B=1, VALID padding, stride=1 (outLen=4),
 * int12 codes (generate_expected_conv1d_grouped.py). Both grouped-shape
 * fixtures (perChannel/general) share the SAME weight/input/bias mantissas
 * -- only the group SHAPE (numGroups/groupSize/scales) differs. */

/* Builds a SYM_INT32 (HALF_AWAY, int12) tensor with EXPLICIT int32 mantissas
 * + scale -- no absmax requantization, unlike buildSymTensor (which derives
 * both from a float source via tensorFillFromFloatBuffer). Needed here so
 * the fixture lands on EXACTLY the gold's hand-picked mantissas. */
static tensor_t *buildSymInt32TensorExact(size_t numDims, const size_t *dimsIn,
                                          const int32_t *mantissas, float scale) {
    size_t *dims = reserveMemory(numDims * sizeof(size_t));
    for (size_t i = 0; i < numDims; i++) {
        dims[i] = dimsIn[i];
    }
    size_t *order = reserveMemory(numDims * sizeof(size_t));
    setOrderOfDimsForNewTensor(numDims, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, dims, numDims, order);
    tensor_t *t = initTensor(shape, quantizationInitSymInt32(HALF_AWAY), NULL);
    size_t n = calcNumberOfElementsByShape(shape);
    for (size_t i = 0; i < n; i++) {
        ((int32_t *)t->data)[i] = mantissas[i];
    }
    ((symInt32QConfig_t *)t->quantization->qConfig)->scale = odtTestScale(scale);
    return t;
}

/*! Builds the shared grouped-SYM weight/bias/input Conv1d layer (borrowed,
 *  no grad buffers). `numGroups`/`groupSize`/`wScales` vary per fixture
 *  (perChannel vs general vs samePad); `padding` is VALID except for the SAME
 *  padding-coverage fixture; the weight/bias/input mantissas are shared. */
static layer_t *buildGroupedConv1dFixtureLayer(quantization_t *q, size_t numGroups,
                                               size_t groupSize, const float *wScales,
                                               paddingType_t padding, tensor_t **inputOut) {
    size_t weightDims[] = {(size_t)kConv1dGroupedOutChannels, (size_t)kConv1dGroupedInChannels,
                           (size_t)kConv1dGroupedKernelSize};
    size_t *ownedWeightDims = reserveMemory(3 * sizeof(size_t));
    memcpy(ownedWeightDims, weightDims, sizeof(weightDims));
    size_t *weightOrder = reserveMemory(3 * sizeof(size_t));
    setOrderOfDimsForNewTensor(3, weightOrder);
    shape_t *weightShape = reserveMemory(sizeof(shape_t));
    setShape(weightShape, ownedWeightDims, 3, weightOrder);
    tensor_t *weightsParam = initTensor(
        weightShape, quantizationInitSymGrouped(12, HALF_AWAY, numGroups, groupSize), NULL);
    size_t numWeightElems = (size_t)kConv1dGroupedOutChannels * (size_t)kConv1dGroupedInChannels *
                            (size_t)kConv1dGroupedKernelSize;
    byteConversion((uint8_t *)kConv1dGroupedWMantissas, 32, weightsParam->data, 12, numWeightElems);
    symQConfig_t *weightQC = weightsParam->quantization->qConfig;
    for (size_t g = 0; g < numGroups; g++) {
        weightQC->scales[g] = odtTestScale(wScales[g]);
    }
    parameter_t *weights = parameterInit(weightsParam, NULL);

    size_t biasDims[] = {(size_t)kConv1dGroupedOutChannels};
    tensor_t *biasParam =
        buildSymInt32TensorExact(1, biasDims, kConv1dGroupedBiasMantissas, kConv1dGroupedBiasScale);
    parameter_t *bias = parameterInit(biasParam, NULL);

    size_t inputDims[] = {(size_t)kConv1dGroupedBatch, (size_t)kConv1dGroupedInChannels,
                          (size_t)kConv1dGroupedInputLength};
    tensor_t *input =
        buildSymInt32TensorExact(3, inputDims, kConv1dGroupedXMantissas, kConv1dGroupedXScale);
    *inputOut = input;

    kernel_t *kernel = reserveMemory(sizeof(kernel_t));
    initKernel(kernel, (size_t)kConv1dGroupedKernelSize, padding, 1, 1);

    return buildBorrowedConv1dLayer(weights, bias, kernel, q);
}

/* Compares against the RAW gather-core gold EXACTLY, not with a loose
 * tolerance: the output tensor here is FLOAT32 while forwardMath stays
 * SYM_INT32 (grouped weight), so conv1dForward's executeOp epilogue takes
 * the SYM_INT32->FLOAT32 conversionMatrix cell (convertSymInt32TensorToFloat32Tensor,
 * TensorConversion.c) -- a single EXACT `(float)mantissa * scale` per
 * element, NOT the SYM_INT32->SYM_INT32 diagonal's absmax-derived fresh-scale
 * requant every other SYM forward test in this file compares through. That
 * requant is deliberately dodged here: dequantizing (mantissa*scale)
 * approximately preserves the represented real value REGARDLESS of which
 * internal scale the kernel's rescale-combines used, so a requantized
 * (or otherwise dequantized-with-a-generous-tolerance) comparison cannot
 * reliably distinguish a correct s_acc from a WRONG-but-still-sound one
 * (e.g. scales[0] instead of max).
 * The exact FLOAT32 wire has no such blind spot: it is bit-for-bit the
 * deterministic integer arithmetic generate_expected_conv1d_grouped.py's
 * conv1d_grouped_fold_ref computes (python-int MACs, one integer combine per
 * group run at A), so ANY divergence in the kernel's internal
 * arithmetic (wrong A, dropped combine, wrong rounding mode) changes the
 * compared value measurably. Still routes through
 * conv1dForward -> executeOp's grouped-operand gate, so the layer's
 * groupedSymOperandPos wiring is exercised too. */
void testConv1dForwardGroupedPerChannelMatchesGold(void) {
    quantization_t *testQ = quantizationInitSymInt32(HALF_AWAY);
    tensor_t *input = NULL;
    layer_t *conv1d = buildGroupedConv1dFixtureLayer(testQ, (size_t)kPerChannelNumGroups,
                                                     (size_t)kPerChannelGroupSize,
                                                     kPerChannelWScales, VALID, &input);

    size_t outputDims[] = {(size_t)kConv1dGroupedBatch, (size_t)kConv1dGroupedOutChannels,
                           (size_t)kPerChannelOutLen};
    tensor_t *output = makeFloatTensor(outputDims, 3, NULL);

    conv1dForward(conv1d, input, output, NULL);

    float *captured = (float *)output->data;
    for (size_t i = 0; i < kPerChannelOutMantissas_len; i++) {
        float expected = (float)kPerChannelOutMantissas[i] * kPerChannelOutScale;
        TEST_ASSERT_EQUAL_FLOAT(expected, captured[i]);
    }
}

void testConv1dForwardGroupedGeneralMatchesGold(void) {
    quantization_t *testQ = quantizationInitSymInt32(HALF_AWAY);
    tensor_t *input = NULL;
    layer_t *conv1d =
        buildGroupedConv1dFixtureLayer(testQ, (size_t)kGeneralNumGroups, (size_t)kGeneralGroupSize,
                                       kGeneralWScales, VALID, &input);

    size_t outputDims[] = {(size_t)kConv1dGroupedBatch, (size_t)kConv1dGroupedOutChannels,
                           (size_t)kGeneralOutLen};
    tensor_t *output = makeFloatTensor(outputDims, 3, NULL);

    conv1dForward(conv1d, input, output, NULL);

    float *captured = (float *)output->data;
    for (size_t i = 0; i < kGeneralOutMantissas_len; i++) {
        float expected = (float)kGeneralOutMantissas[i] * kGeneralOutScale;
        TEST_ASSERT_EQUAL_FLOAT(expected, captured[i]);
    }
}

/* Equal-scales grouped twin: mirrors
 * testMatmulGroupedEqualScalesBitIdenticalToScalar (UnitTestMatmul.c) at the
 * LAYER level. Every group's scale is the SAME power-of-two value (0.25f,
 * m = 2^14) and inScale (0.5f, kConv1dGroupedXScale) is also a power of two,
 * so the grouped kernel's integer combine is exact for every
 * partial -- round(partial * 2^14 * 2^-(15 - F)) = partial * 2^(F-1), F >= 1
 * -- at A = inScale * 2^(E + 15 - F), i.e. exactly partial * inScale * 0.25.
 * The grouped output must therefore dequantize BIT-IDENTICALLY to the scalar
 * (non-grouped, per-tensor SYM_INT32) conv1dKernelSymInt32 path run on the
 * SAME mantissas with weight scale == the common group scale (both wires
 * FLOAT32, all values exact in float32). The bias is seeded onto each
 * kernel's own accumulator grid (A for the grouped one, inScale * 0.25 =
 * 0.125 for the scalar one), so both layers share a bias with the
 * power-of-two scale 0.125: its seed is exact on both grids (b * 2^(F-1) and
 * b), keeping the bias pass under the twin check (a bias off the coarse grid
 * would legitimately round differently). */
void testConv1dForwardGroupedEqualScalesBitIdenticalToScalar(void) {
    const float commonScale = 0.25f;
    quantization_t *testQ = quantizationInitSymInt32(HALF_AWAY);

    float groupScales[3] = {commonScale, commonScale, commonScale};
    tensor_t *groupedInput = NULL;
    layer_t *groupedLayer =
        buildGroupedConv1dFixtureLayer(testQ, 3, 6, groupScales, VALID, &groupedInput);
    size_t pow2BiasDims[] = {(size_t)kConv1dGroupedOutChannels};
    parameter_t *pow2Bias = parameterInit(
        buildSymInt32TensorExact(1, pow2BiasDims, kConv1dGroupedBiasMantissas, 0.125f), NULL);
    groupedLayer->config->conv1d->bias = pow2Bias;

    size_t outputDims[] = {(size_t)kConv1dGroupedBatch, (size_t)kConv1dGroupedOutChannels,
                           (size_t)kPerChannelOutLen};
    tensor_t *groupedOutput = makeFloatTensor(outputDims, 3, NULL);
    conv1dForward(groupedLayer, groupedInput, groupedOutput, NULL);

    size_t weightDims[] = {(size_t)kConv1dGroupedOutChannels, (size_t)kConv1dGroupedInChannels,
                           (size_t)kConv1dGroupedKernelSize};
    tensor_t *scalarWeightParam =
        buildSymInt32TensorExact(3, weightDims, kConv1dGroupedWMantissas, commonScale);
    parameter_t *scalarWeights = parameterInit(scalarWeightParam, NULL);

    size_t inputDims[] = {(size_t)kConv1dGroupedBatch, (size_t)kConv1dGroupedInChannels,
                          (size_t)kConv1dGroupedInputLength};
    tensor_t *scalarInput =
        buildSymInt32TensorExact(3, inputDims, kConv1dGroupedXMantissas, kConv1dGroupedXScale);

    kernel_t *scalarKernel = reserveMemory(sizeof(kernel_t));
    initKernel(scalarKernel, (size_t)kConv1dGroupedKernelSize, VALID, 1, 1);
    layer_t *scalarLayer = buildBorrowedConv1dLayer(scalarWeights, pow2Bias, scalarKernel, testQ);

    tensor_t *scalarOutput = makeFloatTensor(outputDims, 3, NULL);
    conv1dForward(scalarLayer, scalarInput, scalarOutput, NULL);

    bool nonDegenerate = false;
    for (size_t i = 0; i < kPerChannelOutMantissas_len; i++) {
        nonDegenerate = nonDegenerate || ((float *)groupedOutput->data)[i] != 0.0f;
    }
    TEST_ASSERT_TRUE_MESSAGE(nonDegenerate, "equal-scales twin is vacuously all-zero");
    TEST_ASSERT_EQUAL_FLOAT_ARRAY((float *)scalarOutput->data, (float *)groupedOutput->data,
                                  kPerChannelOutMantissas_len);
}

/* FLOAT32-math grouped forward: conv1dForward's FLOAT32 arm must declare
 * groupedSymOperandPos, or executeOp's FLOAT32-arm gate rejects the grouped
 * weight. Same perChannel fixture as testConv1dForwardGroupedPerChannelMatchesGold
 * (buildGroupedConv1dFixtureLayer with a FLOAT32 `q` instead of SYM_INT32 --
 * the weight/bias/input tensors are STILL grouped-SYM/SYM_INT32 storage,
 * exactly like the SYM_INT32-math sibling; only forwardMath differs),
 * exercising the grouped dequant (convertSymTensorToFloat32Tensor)
 * gated by the funnel's FLOAT32-arm check instead of skipping it entirely.
 *
 * Tolerance (same 2-combines-per-output-element structure as
 * testLinearForwardGroupedFloatPathAgreesWithinTolerance's per-channel
 * fixture: groupSize==the full reduction length per output channel, so ONE
 * weight tail-combine + ONE bias-seed combine per output element, each
 * HALF_AWAY-rounding by at most 0.5 quanta): 1.0 * kPerChannelOutScale +
 * 1e-6f headroom for float32 arithmetic noise. */
void testConv1dForwardGroupedPerChannelFloatPathAgreesWithinTolerance(void) {
    quantization_t *floatQ = quantizationInitFloat();
    tensor_t *input = NULL;
    layer_t *conv1d = buildGroupedConv1dFixtureLayer(floatQ, (size_t)kPerChannelNumGroups,
                                                     (size_t)kPerChannelGroupSize,
                                                     kPerChannelWScales, VALID, &input);

    size_t outputDims[] = {(size_t)kConv1dGroupedBatch, (size_t)kConv1dGroupedOutChannels,
                           (size_t)kPerChannelOutLen};
    tensor_t *output = makeFloatTensor(outputDims, 3, NULL);

    conv1dForward(conv1d, input, output, NULL);

    float *captured = (float *)output->data;
    const float tolerance = 1.0f * kPerChannelOutScale + 1e-6f;
    for (size_t i = 0; i < kPerChannelOutMantissas_len; i++) {
        float expected = (float)kPerChannelOutMantissas[i] * kPerChannelOutScale;
        TEST_ASSERT_FLOAT_WITHIN(tolerance, expected, captured[i]);
    }
}

/* ---- Conv1d backward dx with a grouped SYM
 * weight -- the adjoint SCATTER (convTranspose1dKernelSymInt32Grouped in the
 * adjoint role; its fold path folds each lossGrad code into its weight group
 * once, at A = {loss.m, loss.e + E + 15 - F}, then plain int32 MACs).
 * Fixture: the VALID forward fixture's weight/group shapes with a seeded
 * random SYM_INT32 lossGrad [1, 3, 4] (generate_expected_conv1d_grouped.py's
 * dx fixtures, torch-autograd cross-checked there). ---- */

/*! Shared dx-fixture plumbing (mirrors UnitTestLinear.c's
 *  runGroupedDxBackward): builds the grouped VALID fixture layer, FREEZES it
 *  (the borrowed fixture parameters carry no grad buffers, and dx is the
 *  ONLY backward op that consumes the (grouped) weight tensor -- the
 *  weight/bias grad ops take {fwdIn, loss}/{loss} and are pinned by the
 *  existing SYM backward tests -- so freezing scopes these tests to the dx
 *  wire; frozen layers still propagate loss), then runs conv1dBackward
 *  with the gold lossGrad into a FLOAT32 propLoss wire and returns it. */
static tensor_t *runGroupedConv1dDxBackward(quantization_t *q, size_t numGroups, size_t groupSize,
                                            const float *wScales) {
    tensor_t *input = NULL;
    layer_t *conv1d =
        buildGroupedConv1dFixtureLayer(q, numGroups, groupSize, wScales, VALID, &input);
    conv1d->config->conv1d->frozen = true;

    size_t lossDims[] = {(size_t)kConv1dGroupedBatch, (size_t)kConv1dGroupedOutChannels,
                         (size_t)kConv1dDxFwdOutLen};
    tensor_t *lossGrad =
        buildSymInt32TensorExact(3, lossDims, kConv1dDxLossMantissas, kConv1dDxLossScale);

    size_t propLossDims[] = {(size_t)kConv1dGroupedBatch, (size_t)kConv1dGroupedInChannels,
                             (size_t)kConv1dGroupedInputLength};
    tensor_t *propLoss = makeFloatTensor(propLossDims, 3, NULL);

    conv1dBackward(conv1d, input, lossGrad, propLoss, NULL);
    return propLoss;
}

/* Exact FLOAT32-wire compare against the RAW adjoint-scatter gold (the
 * grouped forward tests' design, see
 * testConv1dForwardGroupedPerChannelMatchesGold's comment on why the exact
 * dequant wire has no wrong-but-sound-scale blind spot): propLossMath stays
 * SYM_INT32, the propLoss WIRE is FLOAT32, so the OUT_WRITE epilogue takes
 * the exact SYM_INT32->FLOAT32 cell. Routes through conv1dBackward ->
 * executeOp's grouped-operand gate, so the dx opSpec's groupedSymOperandPos
 * declaration is under test too (removing it dies with the funnel deny). */
void testConv1dBackwardGroupedDxPerChannelMatchesGold(void) {
    quantization_t *testQ = quantizationInitSymInt32(HALF_AWAY);
    tensor_t *propLoss = runGroupedConv1dDxBackward(
        testQ, (size_t)kPerChannelNumGroups, (size_t)kPerChannelGroupSize, kPerChannelWScales);

    float *captured = (float *)propLoss->data;
    for (size_t i = 0; i < kDxPerChannelOutMantissas_len; i++) {
        float expected = (float)kDxPerChannelOutMantissas[i] * kDxPerChannelOutScale;
        TEST_ASSERT_EQUAL_FLOAT(expected, captured[i]);
    }
}

void testConv1dBackwardGroupedDxGeneralMatchesGold(void) {
    quantization_t *testQ = quantizationInitSymInt32(HALF_AWAY);
    tensor_t *propLoss = runGroupedConv1dDxBackward(testQ, (size_t)kGeneralNumGroups,
                                                    (size_t)kGeneralGroupSize, kGeneralWScales);

    float *captured = (float *)propLoss->data;
    for (size_t i = 0; i < kDxGeneralOutMantissas_len; i++) {
        float expected = (float)kDxGeneralOutMantissas[i] * kDxGeneralOutScale;
        TEST_ASSERT_EQUAL_FLOAT(expected, captured[i]);
    }
}

/* Equal-scales dx twin: same argument as
 * testConv1dForwardGroupedEqualScalesBitIdenticalToScalar, transplanted to
 * the adjoint scatter. All group scales are the SAME power-of-two value
 * (0.25f, m = 2^14) and the loss scale (0.5f) is a power of two, so the
 * scatter's fold is exact for every code (x_g = x * 2^(F-1), F >= 1) and
 * x_g * w * A is exactly x * w * 0.5 * 0.25 -- the grouped scatter's dx must
 * dequantize BIT-IDENTICALLY to the scalar convTranspose1dKernelSymInt32
 * adjoint on the same mantissas with weight scale == the common group scale
 * (dx has no bias seed, whose rounding grid would differ). Both wires are
 * FLOAT32 and every value is exact in float32. */
void testConv1dBackwardGroupedDxEqualScalesBitIdenticalToScalar(void) {
    const float commonScale = 0.25f;
    quantization_t *testQ = quantizationInitSymInt32(HALF_AWAY);

    float groupScales[3] = {commonScale, commonScale, commonScale};
    tensor_t *groupedPropLoss = runGroupedConv1dDxBackward(testQ, 3, 6, groupScales);

    size_t weightDims[] = {(size_t)kConv1dGroupedOutChannels, (size_t)kConv1dGroupedInChannels,
                           (size_t)kConv1dGroupedKernelSize};
    tensor_t *scalarWeightParam =
        buildSymInt32TensorExact(3, weightDims, kConv1dGroupedWMantissas, commonScale);
    parameter_t *scalarWeights = parameterInit(scalarWeightParam, NULL);

    size_t biasDims[] = {(size_t)kConv1dGroupedOutChannels};
    tensor_t *scalarBiasParam =
        buildSymInt32TensorExact(1, biasDims, kConv1dGroupedBiasMantissas, kConv1dGroupedBiasScale);
    parameter_t *scalarBias = parameterInit(scalarBiasParam, NULL);

    size_t inputDims[] = {(size_t)kConv1dGroupedBatch, (size_t)kConv1dGroupedInChannels,
                          (size_t)kConv1dGroupedInputLength};
    tensor_t *scalarInput =
        buildSymInt32TensorExact(3, inputDims, kConv1dGroupedXMantissas, kConv1dGroupedXScale);

    kernel_t *scalarKernel = reserveMemory(sizeof(kernel_t));
    initKernel(scalarKernel, (size_t)kConv1dGroupedKernelSize, VALID, 1, 1);
    layer_t *scalarLayer = buildBorrowedConv1dLayer(scalarWeights, scalarBias, scalarKernel, testQ);
    scalarLayer->config->conv1d->frozen = true;

    size_t lossDims[] = {(size_t)kConv1dGroupedBatch, (size_t)kConv1dGroupedOutChannels,
                         (size_t)kConv1dDxFwdOutLen};
    tensor_t *lossGrad =
        buildSymInt32TensorExact(3, lossDims, kConv1dDxLossMantissas, kConv1dDxLossScale);
    tensor_t *scalarPropLoss = makeFloatTensor(inputDims, 3, NULL);
    conv1dBackward(scalarLayer, scalarInput, lossGrad, scalarPropLoss, NULL);

    bool nonDegenerate = false;
    for (size_t i = 0; i < kDxPerChannelOutMantissas_len; i++) {
        if (((float *)groupedPropLoss->data)[i] != 0.0f) {
            nonDegenerate = true;
        }
    }
    TEST_ASSERT_TRUE_MESSAGE(nonDegenerate, "grouped dx twin is vacuously all-zero");
    TEST_ASSERT_EQUAL_FLOAT_ARRAY((float *)scalarPropLoss->data, (float *)groupedPropLoss->data,
                                  kDxPerChannelOutMantissas_len);
}

/* FLOAT32 dx path on the SAME grouped-SYM weight and SYM_INT32 lossGrad
 * (only propLossMath differs): the executeOp prologue dequantizes both
 * operands (grouped weight through the group-aware SYM->FLOAT32 cell, gated
 * by the FLOAT32 arm's groupedSymOperandPos declaration -- both math arms must
 * declare the same operand position), then the float scatter computes the
 * reference value with NO per-product rounding.
 *
 * Tolerance derivation (fold error model): the SYM gold folds
 * each lossGrad code into its weight group once, at the accumulator scale A
 * (= kDxPerChannelOutScale), each fold off by <= 0.5 code, so an element is
 * off by <= 0.5*A*sum|w| over its contributing products. The generator emits
 * the largest such sum (kConv1dDxPerChannelMaxWAbsSum). dx has NO bias seed
 * (unlike the forward's +1 term). Plus 1e-6f headroom for float32 noise. */
void testConv1dBackwardGroupedDxFloatPathAgreesWithinTolerance(void) {
    quantization_t *floatQ = quantizationInitFloat();
    tensor_t *propLoss = runGroupedConv1dDxBackward(
        floatQ, (size_t)kPerChannelNumGroups, (size_t)kPerChannelGroupSize, kPerChannelWScales);

    float *captured = (float *)propLoss->data;
    const float tolerance =
        0.5f * (float)kConv1dDxPerChannelMaxWAbsSum * kDxPerChannelOutScale + 1e-6f;
    for (size_t i = 0; i < kDxPerChannelOutMantissas_len; i++) {
        float expected = (float)kDxPerChannelOutMantissas[i] * kDxPerChannelOutScale;
        TEST_ASSERT_FLOAT_WITHIN(tolerance, expected, captured[i]);
    }
}

/* ---- Grouped forward coverage for padding and group boundaries.
 * (a) SAME padding x quant-groups: groupSize=2 places a group boundary
 * between two VISITED taps INSIDE a padding-clipped window (out_pos=0 clips
 * to taps k=1,2; their w_idx 1|2 straddle the g0|g1 boundary --
 * generator-PROVED geometry, assert_same_padding_geometry) -- the
 * per-element group lookup's raison d'être: a lookup held per (oc, ic) row
 * (run-based assumption) misattributes tap k=2 and FAILS this gold. ---- */
void testConv1dForwardGroupedSamePaddingMatchesGold(void) {
    quantization_t *testQ = quantizationInitSymInt32(HALF_AWAY);
    tensor_t *input = NULL;
    layer_t *conv1d = buildGroupedConv1dFixtureLayer(
        testQ, (size_t)kSamePadNumGroups, (size_t)kSamePadGroupSize, kSamePadWScales, SAME, &input);

    size_t outputDims[] = {(size_t)kConv1dGroupedBatch, (size_t)kConv1dGroupedOutChannels,
                           (size_t)kSamePadOutLen};
    tensor_t *output = makeFloatTensor(outputDims, 3, NULL);

    conv1dForward(conv1d, input, output, NULL);

    float *captured = (float *)output->data;
    for (size_t i = 0; i < kSamePadOutMantissas_len; i++) {
        float expected = (float)kSamePadOutMantissas[i] * kSamePadOutScale;
        TEST_ASSERT_EQUAL_FLOAT(expected, captured[i]);
    }
}

/* (b) conv-groups=2 x quant-groups: weight [4, 2, 3] (24 elements), quant
 * groupSize=4 -- quant boundaries {4,8,12,16,20} vs channel-row starts
 * {6,12,18}: the two group systems disagree (generator-asserted), so a
 * kernel that bound the quant group to channel structure instead of flat
 * storage would diverge. Layer hand-wired (the borrowed builder is
 * groups=1-only). */
static layer_t *buildConvGroupsGroupedFixtureLayer(quantization_t *q, tensor_t **inputOut) {
    size_t weightDims[] = {(size_t)kCgOutChannels, (size_t)kCgInChannels / (size_t)kCgConvGroups,
                           (size_t)kCgKernelSize};
    size_t *ownedWeightDims = reserveMemory(3 * sizeof(size_t));
    memcpy(ownedWeightDims, weightDims, sizeof(weightDims));
    size_t *weightOrder = reserveMemory(3 * sizeof(size_t));
    setOrderOfDimsForNewTensor(3, weightOrder);
    shape_t *weightShape = reserveMemory(sizeof(shape_t));
    setShape(weightShape, ownedWeightDims, 3, weightOrder);
    tensor_t *weightsParam = initTensor(
        weightShape,
        quantizationInitSymGrouped(12, HALF_AWAY, (size_t)kCgNumGroups, (size_t)kCgGroupSize),
        NULL);
    byteConversion((uint8_t *)kCgWMantissas, 32, weightsParam->data, 12, kCgWMantissas_len);
    symQConfig_t *weightQC = weightsParam->quantization->qConfig;
    for (size_t g = 0; g < (size_t)kCgNumGroups; g++) {
        weightQC->scales[g] = odtTestScale(kCgWScales[g]);
    }
    parameter_t *weights = parameterInit(weightsParam, NULL);

    size_t biasDims[] = {(size_t)kCgOutChannels};
    tensor_t *biasParam = buildSymInt32TensorExact(1, biasDims, kCgBiasMantissas, kCgBiasScale);
    parameter_t *bias = parameterInit(biasParam, NULL);

    size_t inputDims[] = {(size_t)kConv1dGroupedBatch, (size_t)kCgInChannels,
                          (size_t)kCgInputLength};
    *inputOut = buildSymInt32TensorExact(3, inputDims, kCgXMantissas, kCgXScale);

    kernel_t *kernel = reserveMemory(sizeof(kernel_t));
    initKernel(kernel, (size_t)kCgKernelSize, VALID, 1, 1);

    conv1dConfig_t *cfg = reserveMemory(sizeof(conv1dConfig_t));
    initConv1dConfigWithWeightsAndBias(cfg, kernel, weights, bias, (size_t)kCgConvGroups, q, q, q,
                                       q);
    layerConfig_t *layerCfg = reserveMemory(sizeof(layerConfig_t));
    layerCfg->conv1d = cfg;
    layer_t *layer = reserveMemory(sizeof(layer_t));
    initLayer(layer, CONV1D, layerCfg);
    return layer;
}

void testConv1dForwardGroupedConvGroupsMatchesGold(void) {
    quantization_t *testQ = quantizationInitSymInt32(HALF_AWAY);
    tensor_t *input = NULL;
    layer_t *conv1d = buildConvGroupsGroupedFixtureLayer(testQ, &input);

    size_t outputDims[] = {(size_t)kConv1dGroupedBatch, (size_t)kCgOutChannels, (size_t)kCgOutLen};
    tensor_t *output = makeFloatTensor(outputDims, 3, NULL);

    conv1dForward(conv1d, input, output, NULL);

    float *captured = (float *)output->data;
    for (size_t i = 0; i < kCgOutMantissas_len; i++) {
        float expected = (float)kCgOutMantissas[i] * kCgOutScale;
        TEST_ASSERT_EQUAL_FLOAT(expected, captured[i]);
    }
}

/* ---- Grouped-ASYM Conv1d twins -------------------------------------------
 *
 * Smoke test at the Conv1d layer: after the funnel's ASYM grouped-unpack arm
 * shifts the codes (code - zp[g]) the compute path IS the grouped-SYM path
 * on the resulting mantissas, but over the ASYM image's code range
 * (+-(2^qBits - 1), twice the SYM range). Since the integer fold (dx and
 * forward) that range proves one fraction bit less, so each twin
 * is pinned to its own Python-int gold over exact FLOAT32 wires.
 * Pairwise-distinct zps keep group 1/2 sensitive to a zp[0]-everywhere
 * shift (the targeted discriminators live in
 * UnitTestExecuteOp.c/UnitTestLinear.c). */

static const uint16_t kConv1dAsymZps[3] = {10, 25, 40};

/*! Grouped-ASYM twin of buildGroupedAsymFixtureLayer's Linear analogue:
 *  same weight geometry as buildGroupedConv1dFixtureLayer's perChannel shape
 *  (numGroups=3, groupSize=6, qBits=12), codes = kConv1dGroupedWMantissas +
 *  zp[g] (|mantissa| <= 5, so codes land in [5, 45] of the 12-bit code
 *  domain). */
static layer_t *buildGroupedAsymConv1dTwinLayer(quantization_t *q, tensor_t **inputOut) {
    size_t weightDims[] = {(size_t)kConv1dGroupedOutChannels, (size_t)kConv1dGroupedInChannels,
                           (size_t)kConv1dGroupedKernelSize};
    size_t *ownedWeightDims = reserveMemory(3 * sizeof(size_t));
    memcpy(ownedWeightDims, weightDims, sizeof(weightDims));
    size_t *weightOrder = reserveMemory(3 * sizeof(size_t));
    setOrderOfDimsForNewTensor(3, weightOrder);
    shape_t *weightShape = reserveMemory(sizeof(shape_t));
    setShape(weightShape, ownedWeightDims, 3, weightOrder);
    tensor_t *weightsParam =
        initTensor(weightShape, quantizationInitAsymGrouped(12, HALF_AWAY, 3, 6), NULL);
    size_t numWeightElems = (size_t)kConv1dGroupedOutChannels * (size_t)kConv1dGroupedInChannels *
                            (size_t)kConv1dGroupedKernelSize;
    int32_t codes[18];
    for (size_t i = 0; i < numWeightElems; i++) {
        codes[i] = kConv1dGroupedWMantissas[i] + (int32_t)kConv1dAsymZps[i / 6];
    }
    byteConversion((uint8_t *)codes, 32, weightsParam->data, 12, numWeightElems);
    asymQConfig_t *weightQC = weightsParam->quantization->qConfig;
    for (size_t g = 0; g < 3; g++) {
        weightQC->scales[g] = odtTestScale(kPerChannelWScales[g]);
        weightQC->zeroPoints[g] = kConv1dAsymZps[g];
    }
    parameter_t *weights = parameterInit(weightsParam, NULL);

    size_t biasDims[] = {(size_t)kConv1dGroupedOutChannels};
    tensor_t *biasParam =
        buildSymInt32TensorExact(1, biasDims, kConv1dGroupedBiasMantissas, kConv1dGroupedBiasScale);
    parameter_t *bias = parameterInit(biasParam, NULL);

    size_t inputDims[] = {(size_t)kConv1dGroupedBatch, (size_t)kConv1dGroupedInChannels,
                          (size_t)kConv1dGroupedInputLength};
    *inputOut =
        buildSymInt32TensorExact(3, inputDims, kConv1dGroupedXMantissas, kConv1dGroupedXScale);

    kernel_t *kernel = reserveMemory(sizeof(kernel_t));
    initKernel(kernel, (size_t)kConv1dGroupedKernelSize, VALID, 1, 1);

    return buildBorrowedConv1dLayer(weights, bias, kernel, q);
}

/* Forward twin: the SYM layer reproduces kPerChannel*, the ASYM layer its
 * image-range gold kPerChannelAsym* (F one lower, generator-asserted), which
 * pins that the image range reaches the forward fold. */
void testConv1dForwardGroupedAsymMatchesItsImageRangeGold(void) {
    quantization_t *testQ = quantizationInitSymInt32(HALF_AWAY);

    tensor_t *symInput = NULL;
    layer_t *symLayer = buildGroupedConv1dFixtureLayer(testQ, (size_t)kPerChannelNumGroups,
                                                       (size_t)kPerChannelGroupSize,
                                                       kPerChannelWScales, VALID, &symInput);
    size_t outputDims[] = {(size_t)kConv1dGroupedBatch, (size_t)kConv1dGroupedOutChannels,
                           (size_t)kPerChannelOutLen};
    tensor_t *symOutput = makeFloatTensor(outputDims, 3, NULL);
    conv1dForward(symLayer, symInput, symOutput, NULL);

    tensor_t *asymInput = NULL;
    layer_t *asymLayer = buildGroupedAsymConv1dTwinLayer(testQ, &asymInput);
    tensor_t *asymOutput = makeFloatTensor(outputDims, 3, NULL);
    conv1dForward(asymLayer, asymInput, asymOutput, NULL);

    TEST_ASSERT_EQUAL_size_t(kPerChannelOutMantissas_len, kPerChannelAsymOutMantissas_len);
    for (size_t i = 0; i < kPerChannelOutMantissas_len; i++) {
        TEST_ASSERT_EQUAL_FLOAT((float)kPerChannelOutMantissas[i] * kPerChannelOutScale,
                                ((float *)symOutput->data)[i]);
        TEST_ASSERT_EQUAL_FLOAT((float)kPerChannelAsymOutMantissas[i] * kPerChannelAsymOutScale,
                                ((float *)asymOutput->data)[i]);
    }
}

/* dx twin (the adjoint scatter consumes the SAME stored weight): both layers
 * frozen (dx-only, the grouped-dx test convention above), same SYM_INT32
 * lossGrad, exact FLOAT32 dx wires. Since the fold the twins
 * are no longer bit-identical: the scatter's fold proves its fraction bits F
 * over the weight's code range, and the ASYM image (+-4095) is twice the SYM
 * range, so the ASYM twin folds with F one lower (generator-asserted). It
 * must reproduce its own Python-int gold (kDxPerChannelAsym*) exactly, and
 * the SYM twin its gold, which pins that the image range reaches the fold. */
void testConv1dBackwardGroupedAsymDxMatchesItsImageRangeGold(void) {
    quantization_t *testQ = quantizationInitSymInt32(HALF_AWAY);

    tensor_t *symPropLoss = runGroupedConv1dDxBackward(
        testQ, (size_t)kPerChannelNumGroups, (size_t)kPerChannelGroupSize, kPerChannelWScales);

    tensor_t *asymInput = NULL;
    layer_t *asymLayer = buildGroupedAsymConv1dTwinLayer(testQ, &asymInput);
    asymLayer->config->conv1d->frozen = true;

    size_t lossDims[] = {(size_t)kConv1dGroupedBatch, (size_t)kConv1dGroupedOutChannels,
                         (size_t)kConv1dDxFwdOutLen};
    tensor_t *lossGrad =
        buildSymInt32TensorExact(3, lossDims, kConv1dDxLossMantissas, kConv1dDxLossScale);
    size_t propLossDims[] = {(size_t)kConv1dGroupedBatch, (size_t)kConv1dGroupedInChannels,
                             (size_t)kConv1dGroupedInputLength};
    tensor_t *asymPropLoss = makeFloatTensor(propLossDims, 3, NULL);
    conv1dBackward(asymLayer, asymInput, lossGrad, asymPropLoss, NULL);

    bool nonDegenerate = false;
    for (size_t i = 0; i < kDxPerChannelOutMantissas_len; i++) {
        if (((float *)symPropLoss->data)[i] != 0.0f) {
            nonDegenerate = true;
        }
    }
    TEST_ASSERT_TRUE_MESSAGE(nonDegenerate, "grouped dx twin is vacuously all-zero");
    for (size_t i = 0; i < kDxPerChannelOutMantissas_len; i++) {
        TEST_ASSERT_EQUAL_FLOAT((float)kDxPerChannelOutMantissas[i] * kDxPerChannelOutScale,
                                ((float *)symPropLoss->data)[i]);
        TEST_ASSERT_EQUAL_FLOAT((float)kDxPerChannelAsymOutMantissas[i] * kDxPerChannelAsymOutScale,
                                ((float *)asymPropLoss->data)[i]);
    }
}

void setUp() {}
void tearDown() {}

/* ---- Conv1d ARITH_BFP forward arm ----------------------------------------
 *
 * Every test here hand-sets forwardMath to {ARITH_BFP, HALF_AWAY} POST-build:
 * the builders take a single FLOAT32 `q`, and pinning keeps the arm selection
 * independent of the derivation (which yields ARITH_BFP for a BFP
 * config anyway). Weights reach BFP storage the documented user way: FLOAT32
 * init + requantizeTensorInPlace (docs/conventions/arithmetic-bfp.md). */

/*! Native-fixture layer: FLOAT32 weights [2,2,3] from the generated fixture,
 *  requantized IN PLACE to the fixture's grouped BFP config; no bias (bias
 *  staging is pinned Linear-only, same funnel mechanism); VALID, stride 2. */
static layer_t *buildBfpConv1dLayer(quantization_t *floatQ) {
    size_t weightDims[] = {(size_t)kConvBfpOutChannels, (size_t)kConvBfpInChannels,
                           (size_t)kConvBfpKernelSize};
    tensor_t *weightsParam = makeFloatTensor(weightDims, 3, kConvBfpWValues);
    quantization_t *bfpTemplate = quantizationInitBfpGrouped(
        (uint8_t)kConvBfpWMantissaBits, (uint8_t)kConvBfpWExponentBits, HALF_AWAY,
        (size_t)kConvBfpWNumGroups, (size_t)kConvBfpWGroupSize);
    requantizeTensorInPlace(weightsParam, bfpTemplate);
    freeQuantization(bfpTemplate);
    parameter_t *weights = parameterInit(weightsParam, NULL);

    kernel_t *kernel = reserveMemory(sizeof(kernel_t));
    initKernel(kernel, (size_t)kConvBfpKernelSize, VALID, 1, (size_t)kConvBfpStride);

    layer_t *layer = buildBorrowedConv1dLayer(weights, NULL, kernel, floatQ);
    layer->config->conv1d->forwardMath =
        (arithmetic_t){.type = ARITH_BFP, .roundingMode = HALF_AWAY};
    return layer;
}

/* Native ARITH_BFP forward against the staged-input gold (the Linear
 * sibling's design, see testLinearForwardBfpNativeMatchesKernelGold in
 * UnitTestLinear.c): BFP-stored weights are borrowed+unpacked, the FLOAT32
 * input is staged PER-TENSOR at the WEIGHTS' widths (m=6, lossy
 * for the fixture's X values), and the FLOAT32 wire is bit-exact -->
 * EQUAL_MEMORY against generate_expected_bfp_layer_forward.py's
 * conv1d_bfp_ref output. Output sentinel-prefilled: every element must be
 * kernel-written. */
void testConv1dForwardBfpNativeMatchesKernelGold(void) {
    quantization_t *floatQ = quantizationInitFloat();
    layer_t *conv1d = buildBfpConv1dLayer(floatQ);

    size_t inputDims[] = {(size_t)kConvBfpBatch, (size_t)kConvBfpInChannels,
                          (size_t)kConvBfpInputLength};
    tensor_t *input = makeFloatTensor(inputDims, 3, kConvBfpXValues);
    size_t outputDims[] = {(size_t)kConvBfpBatch, (size_t)kConvBfpOutChannels,
                           (size_t)kConvBfpOutLen};
    tensor_t *output = makeFloatTensor(outputDims, 3, NULL);
    for (size_t i = 0; i < kConvBfpExpected_len; i++) {
        ((float *)output->data)[i] = 777.0f;
    }

    conv1dForward(conv1d, input, output, NULL);

    float captured[8]; /* kConvBfpBatch * kConvBfpOutChannels * kConvBfpOutLen */
    memcpy(captured, output->data, sizeof(captured));

    freeConv1dLayer(conv1d);
    freeTensor(output);
    freeTensor(input);
    freeQuantization(floatQ);

    TEST_ASSERT_EQUAL_MEMORY(kConvBfpExpected, captured, sizeof(captured));
}

/* Layer-level power-of-two twin (Linear sibling:
 * testLinearForwardBfpPowerOfTwoBitIdenticalToGroupedSymLayer; exactness
 * argument there): SAME mantissas under value-identical power-of-two grids
 * -> BIT-IDENTICAL FLOAT32 wires through the grouped-SYM arm and the BFP
 * arm. Weight [2,2,3] mantissas grouped {3,4}, all scales 0.25f; input
 * [1,2,6] mantissas at scale 0.5f; K=3, VALID, stride 1 -> outLen 4; no
 * bias (the SYM bias seed's non-power-of-two grid would break exactness). */
void testConv1dForwardBfpPowerOfTwoBitIdenticalToGroupedSymLayer(void) {
    static const int32_t kTwinWMantissas[12] = {4, -3, 2, -1, 5, -2, 1, 2, -4, 3, -1, 2};
    static const int32_t kTwinXMantissas[12] = {1, -2, 3, -1, 2, -3, 2, 1, -1, 3, -2, 1};
    size_t weightDims[] = {2, 2, 3};
    size_t inputDims[] = {1, 2, 6};
    size_t outputDims[] = {1, 2, 4};
    float symOut[8];
    float bfpOut[8];

    { /* SYM side: grouped-SYM weights, SYM_INT32 input, no bias. */
        quantization_t *symQ = quantizationInitSymInt32(HALF_AWAY);
        size_t *ownedWeightDims = reserveMemory(3 * sizeof(size_t));
        memcpy(ownedWeightDims, weightDims, sizeof(weightDims));
        size_t *weightOrder = reserveMemory(3 * sizeof(size_t));
        setOrderOfDimsForNewTensor(3, weightOrder);
        shape_t *weightShape = reserveMemory(sizeof(shape_t));
        setShape(weightShape, ownedWeightDims, 3, weightOrder);
        tensor_t *weightsParam =
            initTensor(weightShape, quantizationInitSymGrouped(8, HALF_AWAY, 3, 4), NULL);
        byteConversion((uint8_t *)kTwinWMantissas, 32, weightsParam->data, 8, 12);
        symQConfig_t *weightQC = weightsParam->quantization->qConfig;
        for (size_t g = 0; g < 3; g++) {
            weightQC->scales[g] = odtTestScale(0.25f);
        }
        parameter_t *weights = parameterInit(weightsParam, NULL);

        tensor_t *input = buildSymInt32TensorExact(3, inputDims, kTwinXMantissas, 0.5f);

        kernel_t *kernel = reserveMemory(sizeof(kernel_t));
        initKernel(kernel, 3, VALID, 1, 1);
        layer_t *conv1d = buildBorrowedConv1dLayer(weights, NULL, kernel, symQ);

        tensor_t *output = makeFloatTensor(outputDims, 3, NULL);
        conv1dForward(conv1d, input, output, NULL);
        memcpy(symOut, output->data, sizeof(symOut));

        freeConv1dLayer(conv1d);
        freeTensor(output);
        freeTensor(input);
        freeQuantization(symQ);
    }

    { /* BFP side: the SAME values as FLOAT32, weights requantized to grouped
       * BFP {3,4} m=8, forwardMath hand-set (pinned). */
        float wVals[12];
        for (size_t i = 0; i < 12; i++) {
            wVals[i] = (float)kTwinWMantissas[i] * 0.25f;
        }
        float xVals[12];
        for (size_t i = 0; i < 12; i++) {
            xVals[i] = (float)kTwinXMantissas[i] * 0.5f;
        }

        quantization_t *floatQ = quantizationInitFloat();
        tensor_t *weightsParam = makeFloatTensor(weightDims, 3, wVals);
        quantization_t *bfpTemplate = quantizationInitBfpGrouped(8, 8, HALF_AWAY, 3, 4);
        requantizeTensorInPlace(weightsParam, bfpTemplate);
        freeQuantization(bfpTemplate);
        parameter_t *weights = parameterInit(weightsParam, NULL);

        kernel_t *kernel = reserveMemory(sizeof(kernel_t));
        initKernel(kernel, 3, VALID, 1, 1);
        layer_t *conv1d = buildBorrowedConv1dLayer(weights, NULL, kernel, floatQ);
        conv1d->config->conv1d->forwardMath =
            (arithmetic_t){.type = ARITH_BFP, .roundingMode = HALF_AWAY};

        tensor_t *input = makeFloatTensor(inputDims, 3, xVals);
        tensor_t *output = makeFloatTensor(outputDims, 3, NULL);
        conv1dForward(conv1d, input, output, NULL);
        memcpy(bfpOut, output->data, sizeof(bfpOut));

        freeConv1dLayer(conv1d);
        freeTensor(output);
        freeTensor(input);
        freeQuantization(floatQ);
    }

    TEST_ASSERT_EQUAL_MEMORY(symOut, bfpOut, sizeof(symOut));
}

/* Rule 1 fail-fast: ARITH_BFP forward with weights left FLOAT32 dies with
 * the guided requantizeTensorInPlace message (exit(1)) in the LAYER, before
 * the funnel (harness note in UnitTestLinear.c's sibling). */
void testConv1dForwardBfpRejectsFloat32Weights(void) {
    quantization_t *floatQ = quantizationInitFloat();
    size_t weightDims[] = {(size_t)kConvBfpOutChannels, (size_t)kConvBfpInChannels,
                           (size_t)kConvBfpKernelSize};
    tensor_t *weightsParam = makeFloatTensor(weightDims, 3, kConvBfpWValues);
    parameter_t *weights = parameterInit(weightsParam, NULL);
    kernel_t *kernel = reserveMemory(sizeof(kernel_t));
    initKernel(kernel, (size_t)kConvBfpKernelSize, VALID, 1, (size_t)kConvBfpStride);
    layer_t *conv1d = buildBorrowedConv1dLayer(weights, NULL, kernel, floatQ);
    conv1d->config->conv1d->forwardMath =
        (arithmetic_t){.type = ARITH_BFP, .roundingMode = HALF_AWAY};

    size_t inputDims[] = {(size_t)kConvBfpBatch, (size_t)kConvBfpInChannels,
                          (size_t)kConvBfpInputLength};
    tensor_t *input = makeFloatTensor(inputDims, 3, kConvBfpXValues);
    size_t outputDims[] = {(size_t)kConvBfpBatch, (size_t)kConvBfpOutChannels,
                           (size_t)kConvBfpOutLen};
    tensor_t *output = makeFloatTensor(outputDims, 3, NULL);

    ASSERT_EXITS_WITH_FAILURE(conv1dForward(conv1d, input, output, NULL));

    freeConv1dLayer(conv1d);
    freeTensor(output);
    freeTensor(input);
    freeQuantization(floatQ);
}

/* ---- Conv1d ARITH_BFP backward arms --------------------------------------
 *
 * Fixture source: generate_expected_bfp_layer_forward.py's kConvBfpBwd*
 * block -- BOTH backward operands are BFP-STORED wires (the funnel's borrow
 * arm; the weightGrad/biasGrad fold contract is exercised end-to-end, not
 * through staging), under the DEDICATED backward kernel geometry (VALID,
 * stride 2, DILATION 2 -- dilation is load-bearing in the weightGrad tap
 * arithmetic). Expectations are bit-pinned via TEST_ASSERT_EQUAL_MEMORY:
 * the goldgen fixture lives in the exact float regime. */

/*! BFP-STORED tensor from goldgen codes/exponents. The funnel prologue
 *  unpackSignExtend's BFP STORAGE, so codes are PACKED here (byteConversion
 *  32 -> mantissaBits) -- the kernel-level stack idiom's unpacked int32
 *  image would be misread as packed fields at layer level. */
static tensor_t *buildBfpStoredTensor(size_t numDims, const size_t *dimsIn, const int32_t *codes,
                                      const uint8_t *exponents, uint8_t mantissaBits,
                                      uint8_t exponentBits, size_t numGroups, size_t groupSize) {
    size_t *dims = reserveMemory(numDims * sizeof(size_t));
    memcpy(dims, dimsIn, numDims * sizeof(size_t));
    size_t *order = reserveMemory(numDims * sizeof(size_t));
    setOrderOfDimsForNewTensor(numDims, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, dims, numDims, order);
    tensor_t *t = initTensor(
        shape,
        quantizationInitBfpGrouped(mantissaBits, exponentBits, HALF_AWAY, numGroups, groupSize),
        NULL);
    byteConversion((uint8_t *)codes, 32, t->data, mantissaBits, calcNumberOfElementsByShape(shape));
    bfpQConfig_t *qc = t->quantization->qConfig;
    for (size_t g = 0; g < numGroups; g++) {
        qc->exponents[g] = exponents[g];
    }
    return t;
}

/*! Backward-fixture layer: the forward fixture's weights ([2,2,3] requantized
 *  to grouped BFP {6,2} m=6 -- the rule-1 width anchor) plus a FLOAT32 bias,
 *  both WITH grad buffers, under the backward kernel geometry. All math
 *  slots start FLOAT32 (floatQ); each test pins exactly ONE slot to
 *  ARITH_BFP. */
static layer_t *buildBfpConv1dBackwardLayer(quantization_t *floatQ) {
    size_t weightDims[] = {(size_t)kConvBfpOutChannels, (size_t)kConvBfpInChannels,
                           (size_t)kConvBfpKernelSize};
    tensor_t *weightsParam = makeFloatTensor(weightDims, 3, kConvBfpWValues);
    quantization_t *bfpTemplate = quantizationInitBfpGrouped(
        (uint8_t)kConvBfpWMantissaBits, (uint8_t)kConvBfpWExponentBits, HALF_AWAY,
        (size_t)kConvBfpWNumGroups, (size_t)kConvBfpWGroupSize);
    requantizeTensorInPlace(weightsParam, bfpTemplate);
    freeQuantization(bfpTemplate);
    parameter_t *weights = parameterInit(weightsParam, gradInitFloat(weightsParam, NULL));

    size_t biasDims[] = {(size_t)kConvBfpOutChannels};
    tensor_t *biasParam = makeFloatTensor(biasDims, 1, (float[]){0.5f, -1.0f});
    parameter_t *bias = parameterInit(biasParam, gradInitFloat(biasParam, NULL));

    kernel_t *kernel = reserveMemory(sizeof(kernel_t));
    initKernel(kernel, (size_t)kConvBfpKernelSize, VALID, (size_t)kConvBfpBwdDilation,
               (size_t)kConvBfpBwdStride);
    return buildBorrowedConv1dLayer(weights, bias, kernel, floatQ);
}

static tensor_t *buildBfpBwdForwardInput(void) {
    size_t dims[] = {(size_t)kConvBfpBatch, (size_t)kConvBfpInChannels,
                     (size_t)kConvBfpBwdInputLength};
    return buildBfpStoredTensor(3, dims, kConvBfpBwdXCodes, kConvBfpBwdXExponents,
                                (uint8_t)kConvBfpBwdMantissaBits, (uint8_t)kConvBfpBwdExponentBits,
                                (size_t)kConvBfpBwdXNumGroups, (size_t)kConvBfpBwdXGroupSize);
}

static tensor_t *buildBfpBwdLossGrad(void) {
    size_t dims[] = {(size_t)kConvBfpBatch, (size_t)kConvBfpOutChannels, (size_t)kConvBfpBwdOutLen};
    return buildBfpStoredTensor(3, dims, kConvBfpBwdGyCodes, kConvBfpBwdGyExponents,
                                (uint8_t)kConvBfpBwdMantissaBits, (uint8_t)kConvBfpBwdExponentBits,
                                (size_t)kConvBfpBwdGyNumGroups, (size_t)kConvBfpBwdGyGroupSize);
}

void testConv1dBackwardBfpWeightGradMatchesGold(void) {
    quantization_t *floatQ = quantizationInitFloat();
    layer_t *conv1d = buildBfpConv1dBackwardLayer(floatQ);
    conv1d->config->conv1d->weightGradMath =
        (arithmetic_t){.type = ARITH_BFP, .roundingMode = HALF_AWAY};

    tensor_t *forwardInput = buildBfpBwdForwardInput();
    tensor_t *lossGrad = buildBfpBwdLossGrad();

    conv1dBackward(conv1d, forwardInput, lossGrad, NULL, NULL);

    float captured[12]; /* kConvBfpOutChannels * kConvBfpInChannels * kConvBfpKernelSize */
    memcpy(captured, conv1d->config->conv1d->weights->grad->data, sizeof(captured));

    freeConv1dLayer(conv1d);
    freeTensor(lossGrad);
    freeTensor(forwardInput);
    freeQuantization(floatQ);

    TEST_ASSERT_EQUAL_MEMORY(kConvBfpWgExpected, captured, sizeof(captured));
}

void testConv1dBackwardBfpBiasGradMatchesGold(void) {
    quantization_t *floatQ = quantizationInitFloat();
    layer_t *conv1d = buildBfpConv1dBackwardLayer(floatQ);
    conv1d->config->conv1d->biasGradMath =
        (arithmetic_t){.type = ARITH_BFP, .roundingMode = HALF_AWAY};

    tensor_t *forwardInput = buildBfpBwdForwardInput();
    tensor_t *lossGrad = buildBfpBwdLossGrad();

    conv1dBackward(conv1d, forwardInput, lossGrad, NULL, NULL);

    float captured[2]; /* kConvBfpOutChannels */
    memcpy(captured, conv1d->config->conv1d->bias->grad->data, sizeof(captured));

    freeConv1dLayer(conv1d);
    freeTensor(lossGrad);
    freeTensor(forwardInput);
    freeQuantization(floatQ);

    TEST_ASSERT_EQUAL_MEMORY(kConvBfpBgExpected, captured, sizeof(captured));
}

/* dx wire: the ARITH_BFP propLoss arm routes the adjoint through the integer
 * scatter kernel (convTranspose1dKernelBfpScatter, outputPadding 0).
 * Sentinel prefill pins every element as kernel-written -- including the
 * ADJOINT HOLES (stride 2 x dilation 2 reach only even input positions, so
 * every odd dx position must come back exactly 0.0, goldgen-asserted). */
void testConv1dBackwardBfpDxMatchesGold(void) {
    quantization_t *floatQ = quantizationInitFloat();
    layer_t *conv1d = buildBfpConv1dBackwardLayer(floatQ);
    conv1d->config->conv1d->propLossMath =
        (arithmetic_t){.type = ARITH_BFP, .roundingMode = HALF_AWAY};

    tensor_t *forwardInput = buildBfpBwdForwardInput();
    tensor_t *lossGrad = buildBfpBwdLossGrad();
    size_t propLossDims[] = {(size_t)kConvBfpBatch, (size_t)kConvBfpInChannels,
                             (size_t)kConvBfpBwdInputLength};
    tensor_t *propLoss = makeFloatTensor(propLossDims, 3, NULL);
    for (size_t i = 0; i < kConvBfpDxExpected_len; i++) {
        ((float *)propLoss->data)[i] = 777.0f;
    }

    conv1dBackward(conv1d, forwardInput, lossGrad, propLoss, NULL);

    float captured[18]; /* kConvBfpBatch * kConvBfpInChannels * kConvBfpBwdInputLength */
    memcpy(captured, propLoss->data, sizeof(captured));

    freeConv1dLayer(conv1d);
    freeTensor(propLoss);
    freeTensor(lossGrad);
    freeTensor(forwardInput);
    freeQuantization(floatQ);

    TEST_ASSERT_EQUAL_MEMORY(kConvBfpDxExpected, captured, sizeof(captured));
}

/* ARITH_BFP CAUSAL (forward, dW, dx) on FLOAT32 wires is bit-identical to a
 * VALID conv over the input with dilation*(K-1) zeros prepended, dx cropped to
 * the real inputs: the BFP kernels take padLeft from the same geometry as
 * FLOAT32. The FLOAT32 input and lossGrad are staged per tensor, so the
 * prepended zeros leave their exponents alone. Fixtures: 2 batches, 2 -> 3
 * channels, K=3; the layer is bias-free. */
enum { kCausalB = 2, kCausalCin = 2, kCausalCout = 3, kCausalK = 3, kCausalMaxPaddedL = 16 };

typedef struct conv1dCausalBfpCase {
    size_t length;
    size_t dilation;
    size_t stride;
    float const *input;
    float const *weight;
    float const *bias; /* gold bias, subtracted from the gold forward */
    float const *lossGrad;
    float const *goldForward;
} conv1dCausalBfpCase_t;

typedef struct conv1dCausalBfpRun {
    float forward[kCausalB * kCausalCout * kCausalMaxPaddedL];
    float weightGrad[kCausalCout * kCausalCin * kCausalK];
    float propLoss[kCausalB * kCausalCin * kCausalMaxPaddedL];
} conv1dCausalBfpRun_t;

static void runConv1dBfp(conv1dCausalBfpCase_t const *c, paddingType_t padding, size_t inputLength,
                         float const *inputData, conv1dCausalBfpRun_t *out) {
    size_t outLength = (c->length - 1) / c->stride + 1;
    quantization_t *floatQ = quantizationInitFloat();
    size_t weightDims[] = {kCausalCout, kCausalCin, kCausalK};
    tensor_t *weightsParam = makeFloatTensor(weightDims, 3, c->weight);
    quantization_t *bfp = quantizationInitBfpGrouped(8, 8, HALF_AWAY, 1, 0);
    requantizeTensorInPlace(weightsParam, bfp);
    freeQuantization(bfp);
    parameter_t *weights = parameterInit(weightsParam, gradInitFloat(weightsParam, NULL));
    kernel_t *kernel = reserveMemory(sizeof(kernel_t)); /* freeConv1dLayer frees it */
    initKernel(kernel, kCausalK, padding, c->dilation, c->stride);
    layer_t *conv1d = buildBorrowedConv1dLayer(weights, NULL, kernel, floatQ);
    arithmetic_t bfpMath = {.type = ARITH_BFP, .roundingMode = HALF_AWAY};
    conv1d->config->conv1d->forwardMath = bfpMath;
    conv1d->config->conv1d->weightGradMath = bfpMath;
    conv1d->config->conv1d->propLossMath = bfpMath;

    size_t inputDims[] = {kCausalB, kCausalCin, inputLength};
    size_t outputDims[] = {kCausalB, kCausalCout, outLength};
    tensor_t *input = makeFloatTensor(inputDims, 3, inputData);
    tensor_t *output = makeFloatTensor(outputDims, 3, NULL);
    tensor_t *lossGrad = makeFloatTensor(outputDims, 3, c->lossGrad);
    tensor_t *propLoss = makeFloatTensor(inputDims, 3, NULL);
    for (size_t i = 0; i < kCausalB * kCausalCin * inputLength; i++) {
        ((float *)propLoss->data)[i] = 777.0f; /* every dx element must be written */
    }

    conv1dForward(conv1d, input, output, NULL);
    conv1dBackward(conv1d, input, lossGrad, propLoss, NULL);

    memcpy(out->forward, output->data, kCausalB * kCausalCout * outLength * sizeof(float));
    memcpy(out->weightGrad, weights->grad->data, sizeof(out->weightGrad));
    memcpy(out->propLoss, propLoss->data, kCausalB * kCausalCin * inputLength * sizeof(float));

    freeConv1dLayer(conv1d);
    freeTensor(propLoss);
    freeTensor(lossGrad);
    freeTensor(output);
    freeTensor(input);
    freeQuantization(floatQ);
}

static void runConv1dCausalBfpAgainstLeftPaddedValid(conv1dCausalBfpCase_t c) {
    size_t pad = c.dilation * (kCausalK - 1);
    size_t paddedLength = c.length + pad;
    size_t outLength = (c.length - 1) / c.stride + 1;
    TEST_ASSERT_TRUE(paddedLength <= kCausalMaxPaddedL);
    float padded[kCausalB * kCausalCin * kCausalMaxPaddedL] = {0};
    for (size_t row = 0; row < kCausalB * kCausalCin; row++) {
        memcpy(&padded[row * paddedLength + pad], &c.input[row * c.length],
               c.length * sizeof(float));
    }
    static conv1dCausalBfpRun_t causal;
    static conv1dCausalBfpRun_t valid;
    runConv1dBfp(&c, CAUSAL, c.length, c.input, &causal);
    runConv1dBfp(&c, VALID, paddedLength, padded, &valid);

    TEST_ASSERT_EQUAL_MEMORY(valid.forward, causal.forward,
                             kCausalB * kCausalCout * outLength * sizeof(float));
    TEST_ASSERT_EQUAL_MEMORY(valid.weightGrad, causal.weightGrad, sizeof(causal.weightGrad));
    for (size_t row = 0; row < kCausalB * kCausalCin; row++) {
        TEST_ASSERT_EQUAL_MEMORY(&valid.propLoss[row * paddedLength + pad],
                                 &causal.propLoss[row * c.length], c.length * sizeof(float));
    }
    /* Not vacuous: the BFP forward tracks the FLOAT32 gold, whose bias this
     * bias-free layer leaves out. Bound: 6 taps x (|x| + |w|) ~ 4 x half a step of
     * an 8-bit per-tensor grid (~2^-7) ~ 0.1; a shifted tap is off by O(1). */
    for (size_t i = 0; i < kCausalB * kCausalCout * outLength; i++) {
        size_t oc = (i / outLength) % kCausalCout;
        TEST_ASSERT_FLOAT_WITHIN(0.15f, c.goldForward[i] - c.bias[oc], causal.forward[i]);
    }
}

#define CONV1D_CAUSAL_BFP_CASE(name, len, dil, str)                                                \
    ((conv1dCausalBfpCase_t){.length = (len),                                                      \
                             .dilation = (dil),                                                    \
                             .stride = (str),                                                      \
                             .input = input_conv1d_##name,                                         \
                             .weight = weight_conv1d_##name,                                       \
                             .bias = bias_conv1d_##name,                                           \
                             .lossGrad = lossGrad_conv1d_##name,                                   \
                             .goldForward = expectedForward_conv1d_##name})

void testConv1dCausalBfpMatchesLeftPaddedValid(void) {
    runConv1dCausalBfpAgainstLeftPaddedValid(CONV1D_CAUSAL_BFP_CASE(causalDilation2, 8, 2, 1));
}

/* Stride 2: the last input lies past the last window; VALID covers it with the
 * adjoint's outputPadding, CAUSAL must leave it 0 as well. */
void testConv1dCausalBfpStride2MatchesLeftPaddedValid(void) {
    runConv1dCausalBfpAgainstLeftPaddedValid(CONV1D_CAUSAL_BFP_CASE(causalStride2, 12, 1, 2));
}

/* ---- GROUPED + EXPLICIT-PADDED BFP weightGrad ----------------------------
 *
 * The fixtures above are conv_groups==1 and VALID, which leaves three
 * branches of Conv1d.c:weightGradKernelBfp un-golded: the g/inLo/outLo group
 * nest with its (oc*inChPerGroup + icOffset) write index, the
 * tap-membership `continue`, and the unvisited-contributor tail guard that
 * emits an exact 0.0f. This fixture exercises all three at once -- conv
 * groups 2 over 4/4 channels, EXPLICIT padding 3 with dilation 2 over K=5,
 * so the per-window valid tap sets are {2,3}/{1,2,3}/{1,2}: taps 1..3 are
 * partially clipped and taps 0 and 4 never contribute (their 16 cells are
 * goldgen-asserted 0.0). Generator: generate_expected_bfp_layer_forward.py's
 * kConvBfpGrp* block, whose ref self-checks abort rather than emit a fixture
 * that cannot see a group-base rotation or that leaves either padding branch
 * dead. */
static layer_t *buildBfpConv1dGroupedBackwardLayer(quantization_t *floatQ) {
    size_t weightDims[] = {(size_t)kConvBfpGrpOutChannels,
                           (size_t)(kConvBfpGrpInChannels / kConvBfpGrpGroups),
                           (size_t)kConvBfpGrpKernelSize};
    tensor_t *weightsParam = makeFloatTensor(weightDims, 3, kConvBfpGrpWValues);
    quantization_t *bfpTemplate = quantizationInitBfpGrouped(
        (uint8_t)kConvBfpGrpMantissaBits, (uint8_t)kConvBfpGrpExponentBits, HALF_AWAY,
        (size_t)kConvBfpGrpWNumGroups, (size_t)kConvBfpGrpWGroupSize);
    requantizeTensorInPlace(weightsParam, bfpTemplate);
    freeQuantization(bfpTemplate);
    parameter_t *weights = parameterInit(weightsParam, gradInitFloat(weightsParam, NULL));

    kernel_t *kernel = reserveMemory(sizeof(kernel_t));
    initKernelExplicit(kernel, (size_t)kConvBfpGrpKernelSize, (size_t)kConvBfpGrpPadding,
                       (size_t)kConvBfpGrpDilation, (size_t)kConvBfpGrpStride);
    return buildBorrowedConv1dLayerGrouped(weights, NULL, kernel, (size_t)kConvBfpGrpGroups,
                                           floatQ);
}

void testConv1dBackwardBfpWeightGradGroupedPaddedMatchesGold(void) {
    quantization_t *floatQ = quantizationInitFloat();
    layer_t *conv1d = buildBfpConv1dGroupedBackwardLayer(floatQ);
    conv1d->config->conv1d->weightGradMath =
        (arithmetic_t){.type = ARITH_BFP, .roundingMode = HALF_AWAY};

    size_t xDims[] = {(size_t)kConvBfpGrpBatch, (size_t)kConvBfpGrpInChannels,
                      (size_t)kConvBfpGrpInputLength};
    tensor_t *forwardInput =
        buildBfpStoredTensor(3, xDims, kConvBfpGrpXCodes, kConvBfpGrpXExponents,
                             (uint8_t)kConvBfpGrpMantissaBits, (uint8_t)kConvBfpGrpExponentBits,
                             (size_t)kConvBfpGrpXNumGroups, (size_t)kConvBfpGrpXGroupSize);
    size_t gyDims[] = {(size_t)kConvBfpGrpBatch, (size_t)kConvBfpGrpOutChannels,
                       (size_t)kConvBfpGrpOutLen};
    tensor_t *lossGrad =
        buildBfpStoredTensor(3, gyDims, kConvBfpGrpGyCodes, kConvBfpGrpGyExponents,
                             (uint8_t)kConvBfpGrpMantissaBits, (uint8_t)kConvBfpGrpExponentBits,
                             (size_t)kConvBfpGrpGyNumGroups, (size_t)kConvBfpGrpGyGroupSize);

    conv1dBackward(conv1d, forwardInput, lossGrad, NULL, NULL);

    /* kConvBfpGrpOutChannels * (kConvBfpGrpInChannels / kConvBfpGrpGroups)
     * * kConvBfpGrpKernelSize */
    float captured[40];
    memcpy(captured, conv1d->config->conv1d->weights->grad->data, sizeof(captured));

    freeConv1dLayer(conv1d);
    freeTensor(lossGrad);
    freeTensor(forwardInput);
    freeQuantization(floatQ);

    TEST_ASSERT_EQUAL_MEMORY(kConvBfpGrpWgExpected, captured, sizeof(captured));
}

/* A tap clipped in EVERY window must seed no BFP segment and keep grad 0.
 * The grouped-padded gold above clips taps 0/4 only once outPos hits
 * outputLength; this geometry (L=1, K=2, stride 2, EXPLICIT padding 1,
 * outputLength 1) empties tap 0 through the stride rounding instead: its only
 * window reads input index -1, tap 1 reads index 0. Power-of-two grids make
 * the FLOAT32 weight grad exact, so every other cell must match it bit for
 * bit. */
static void runFullyClippedTapWeightGrad(bool bfp, float *gwOut) {
    size_t const weightDims[] = {2, 2, 2};
    size_t const xDims[] = {2, 2, 1};
    size_t const gyDims[] = {2, 2, 1};
    float const wVals[] = {1.0f, -2.0f, 3.0f, 0.5f, -1.5f, 2.0f, 0.25f, -3.0f};
    float const xVals[] = {1.5f, -2.0f, 3.5f, 0.5f};
    float const gyVals[] = {-1.0f, 2.5f, 0.5f, -3.0f};

    quantization_t *floatQ = quantizationInitFloat();
    tensor_t *weightsParam = makeFloatTensor(weightDims, 3, wVals);
    if (bfp) {
        quantization_t *bfpTemplate = quantizationInitBfpGrouped(8, 8, HALF_AWAY, 2, 4);
        requantizeTensorInPlace(weightsParam, bfpTemplate);
        freeQuantization(bfpTemplate);
    }
    parameter_t *weights = parameterInit(weightsParam, gradInitFloat(weightsParam, NULL));
    kernel_t *kernel = reserveMemory(sizeof(kernel_t));
    initKernelExplicit(kernel, 2, 1, 1, 2); // size, padding, dilation, stride
    layer_t *layer = buildBorrowedConv1dLayer(weights, NULL, kernel, floatQ);
    if (bfp) {
        layer->config->conv1d->weightGradMath =
            (arithmetic_t){.type = ARITH_BFP, .roundingMode = HALF_AWAY};
    }

    tensor_t *forwardInput = makeFloatTensor(xDims, 3, xVals);
    tensor_t *lossGrad = makeFloatTensor(gyDims, 3, gyVals);

    conv1dBackward(layer, forwardInput, lossGrad, NULL, NULL);
    memcpy(gwOut, layer->config->conv1d->weights->grad->data, 8 * sizeof(float));

    freeConv1dLayer(layer);
    freeTensor(lossGrad);
    freeTensor(forwardInput);
    freeQuantization(floatQ);
}

void testConv1dBackwardBfpWeightGradFullyClippedTapIsZero(void) {
    float floatGw[8];
    float bfpGw[8];
    runFullyClippedTapWeightGrad(false, floatGw);
    runFullyClippedTapWeightGrad(true, bfpGw);

    bool nonDegenerate = false;
    for (size_t cell = 0; cell < 4; cell++) { /* (oc, ic) pairs, kernelSize 2 */
        TEST_ASSERT_EQUAL_FLOAT(0.0f, floatGw[cell * 2]);
        TEST_ASSERT_EQUAL_UINT32(0u, ((uint32_t *)bfpGw)[cell * 2]);
        if (floatGw[cell * 2 + 1] != 0.0f) {
            nonDegenerate = true;
        }
    }
    TEST_ASSERT_TRUE_MESSAGE(nonDegenerate, "fully-clipped-tap twin is vacuously all-zero");
    TEST_ASSERT_EQUAL_MEMORY(floatGw, bfpGw, sizeof(floatGw));
}

/* dx power-of-two twin (layer sibling of the forward
 * testConv1dForwardBfpPowerOfTwoBitIdenticalToGroupedSymLayer; exactness
 * argument there and in testConv1dBackwardGroupedDxEqualScalesBitIdenticalToScalar,
 * whose SYM scalar side this clones with hand-pinned power-of-two grids):
 * weight mantissas at scale 0.25f, loss at 0.5f -- every SYM product and
 * every BFP fold is exact float32 arithmetic, so the SYM adjoint's
 * dequantized FLOAT32 wire and the BFP gather's raw FLOAT32 wire must be
 * BIT-IDENTICAL. BFP side: same VALUES requantized (weights grouped {3,6}
 * m=8 mirroring the SYM twin's group shape, loss per-tensor m=8) -- the
 * requantizer derives its own power-of-two exponents, which is exactness-
 * irrelevant on these grids. */
void testConv1dBackwardBfpDxPowerOfTwoBitIdenticalToGroupedSym(void) {
    size_t weightDims[] = {(size_t)kConv1dGroupedOutChannels, (size_t)kConv1dGroupedInChannels,
                           (size_t)kConv1dGroupedKernelSize};
    size_t inputDims[] = {(size_t)kConv1dGroupedBatch, (size_t)kConv1dGroupedInChannels,
                          (size_t)kConv1dGroupedInputLength};
    size_t lossDims[] = {(size_t)kConv1dGroupedBatch, (size_t)kConv1dGroupedOutChannels,
                         (size_t)kConv1dDxFwdOutLen};
    float symOut[12]; /* batch * inChannels * inputLength */
    float bfpOut[12];

    { /* SYM side: scalar per-tensor weights at the common power-of-two scale. */
        quantization_t *symQ = quantizationInitSymInt32(HALF_AWAY);
        tensor_t *weightParam =
            buildSymInt32TensorExact(3, weightDims, kConv1dGroupedWMantissas, 0.25f);
        parameter_t *weights = parameterInit(weightParam, NULL);
        kernel_t *kernel = reserveMemory(sizeof(kernel_t));
        initKernel(kernel, (size_t)kConv1dGroupedKernelSize, VALID, 1, 1);
        layer_t *layer = buildBorrowedConv1dLayer(weights, NULL, kernel, symQ);
        layer->config->conv1d->frozen = true;

        tensor_t *input = buildSymInt32TensorExact(3, inputDims, kConv1dGroupedXMantissas, 0.5f);
        tensor_t *lossGrad = buildSymInt32TensorExact(3, lossDims, kConv1dDxLossMantissas, 0.5f);
        tensor_t *propLoss = makeFloatTensor(inputDims, 3, NULL);

        conv1dBackward(layer, input, lossGrad, propLoss, NULL);
        memcpy(symOut, propLoss->data, sizeof(symOut));

        freeConv1dLayer(layer);
        freeTensor(propLoss);
        freeTensor(lossGrad);
        freeTensor(input);
        freeQuantization(symQ);
    }

    { /* BFP side: the SAME values as FLOAT32, requantized. */
        float wVals[18];
        for (size_t i = 0; i < 18; i++) {
            wVals[i] = (float)kConv1dGroupedWMantissas[i] * 0.25f;
        }
        float xVals[12];
        for (size_t i = 0; i < 12; i++) {
            xVals[i] = (float)kConv1dGroupedXMantissas[i] * 0.5f;
        }
        float lossVals[12];
        for (size_t i = 0; i < 12; i++) {
            lossVals[i] = (float)kConv1dDxLossMantissas[i] * 0.5f;
        }

        quantization_t *floatQ = quantizationInitFloat();
        tensor_t *weightsParam = makeFloatTensor(weightDims, 3, wVals);
        quantization_t *groupedTemplate = quantizationInitBfpGrouped(8, 8, HALF_AWAY, 3, 6);
        requantizeTensorInPlace(weightsParam, groupedTemplate);
        freeQuantization(groupedTemplate);
        parameter_t *weights = parameterInit(weightsParam, NULL);
        kernel_t *kernel = reserveMemory(sizeof(kernel_t));
        initKernel(kernel, (size_t)kConv1dGroupedKernelSize, VALID, 1, 1);
        layer_t *layer = buildBorrowedConv1dLayer(weights, NULL, kernel, floatQ);
        layer->config->conv1d->frozen = true;
        layer->config->conv1d->propLossMath =
            (arithmetic_t){.type = ARITH_BFP, .roundingMode = HALF_AWAY};

        tensor_t *input = makeFloatTensor(inputDims, 3, xVals);
        tensor_t *lossGrad = makeFloatTensor(lossDims, 3, lossVals);
        quantization_t *perTensorTemplate = quantizationInitBfp(8, 8, HALF_AWAY);
        requantizeTensorInPlace(lossGrad, perTensorTemplate);
        freeQuantization(perTensorTemplate);
        tensor_t *propLoss = makeFloatTensor(inputDims, 3, NULL);

        conv1dBackward(layer, input, lossGrad, propLoss, NULL);
        memcpy(bfpOut, propLoss->data, sizeof(bfpOut));

        freeConv1dLayer(layer);
        freeTensor(propLoss);
        freeTensor(lossGrad);
        freeTensor(input);
        freeQuantization(floatQ);
    }

    bool nonDegenerate = false;
    for (size_t i = 0; i < 12; i++) {
        if (symOut[i] != 0.0f) {
            nonDegenerate = true;
        }
    }
    TEST_ASSERT_TRUE_MESSAGE(nonDegenerate, "BFP dx twin is vacuously all-zero");
    TEST_ASSERT_EQUAL_MEMORY(symOut, bfpOut, sizeof(symOut));
}

/* conv-groups=2 dx parity: the SAME kBfpConvG2* weight operand as the
 * kernel-level forward parity test (single-sourced in
 * generate_expected_bfp_conv1d.py -- hence this file's cross-directory
 * expected_bfp_conv1d.h include), pushed through the LAYER dx path:
 * conv1dBackward's ARITH_BFP propLoss arm must hand cfg->groups through to
 * the gather adjoint. Weight rebuilt the user way (FLOAT32 init +
 * requantizeTensorInPlace at the fixture's {12,2} m=4 template --
 * bit-identical codes, goldgen roundtrip-asserted); VALID unit-stride dx
 * geometry (the dx delegation's exact-inversion scope; the EXPLICIT-padded
 * forward geometry cannot invert); loss BFP-stored per-channel {4,4}.
 * Layer hand-wired (the borrowed builder is groups=1-only), frozen
 * (dx-only, no grad buffers). */
void testConv1dBackwardBfpDxConvGroups2MatchesGold(void) {
    quantization_t *floatQ = quantizationInitFloat();
    size_t weightDims[] = {(size_t)kBfpConvG2OutChannels,
                           (size_t)kBfpConvG2InChannels / (size_t)kBfpConvG2ConvGroups,
                           (size_t)kBfpConvKernelSize};
    tensor_t *weightsParam = makeFloatTensor(weightDims, 3, kBfpConvG2WValues);
    quantization_t *bfpTemplate = quantizationInitBfpGrouped(
        (uint8_t)kBfpConvG2WMantissaBits, (uint8_t)kBfpConvG2WExponentBits, HALF_AWAY,
        (size_t)kBfpConvG2WNumGroups, (size_t)kBfpConvG2WGroupSize);
    requantizeTensorInPlace(weightsParam, bfpTemplate);
    freeQuantization(bfpTemplate);
    parameter_t *weights = parameterInit(weightsParam, NULL);

    kernel_t *kernel = reserveMemory(sizeof(kernel_t));
    initKernel(kernel, (size_t)kBfpConvKernelSize, VALID, 1, 1);

    conv1dConfig_t *cfg = reserveMemory(sizeof(conv1dConfig_t));
    initConv1dConfigWithWeightsAndBias(cfg, kernel, weights, NULL, (size_t)kBfpConvG2ConvGroups,
                                       floatQ, floatQ, floatQ, floatQ);
    cfg->frozen = true;
    cfg->propLossMath = (arithmetic_t){.type = ARITH_BFP, .roundingMode = HALF_AWAY};
    layerConfig_t *layerCfg = reserveMemory(sizeof(layerConfig_t));
    layerCfg->conv1d = cfg;
    layer_t *conv1d = reserveMemory(sizeof(layer_t));
    initLayer(conv1d, CONV1D, layerCfg);

    size_t lossDims[] = {(size_t)kBfpConvBatch, (size_t)kBfpConvG2OutChannels,
                         (size_t)kBfpConvG2DxOutLen};
    tensor_t *lossGrad = buildBfpStoredTensor(
        3, lossDims, kBfpConvG2DxLossCodes, kBfpConvG2DxLossExponents,
        (uint8_t)kBfpConvG2DxLossMantissaBits, (uint8_t)kBfpConvG2DxLossExponentBits,
        (size_t)kBfpConvG2DxLossNumGroups, (size_t)kBfpConvG2DxLossGroupSize);

    size_t inputDims[] = {(size_t)kBfpConvBatch, (size_t)kBfpConvG2InChannels,
                          (size_t)kBfpConvG2DxInputLength};
    tensor_t *forwardInput = makeFloatTensor(inputDims, 3, NULL); /* frozen: dx ignores x */
    tensor_t *propLoss = makeFloatTensor(inputDims, 3, NULL);
    for (size_t i = 0; i < kBfpConvG2DxExpected_len; i++) {
        ((float *)propLoss->data)[i] = 777.0f;
    }

    conv1dBackward(conv1d, forwardInput, lossGrad, propLoss, NULL);

    float captured[24]; /* kBfpConvBatch * kBfpConvG2InChannels * kBfpConvG2DxInputLength */
    memcpy(captured, propLoss->data, sizeof(captured));

    freeConv1dLayer(conv1d);
    freeTensor(propLoss);
    freeTensor(forwardInput);
    freeTensor(lossGrad);
    freeQuantization(floatQ);

    TEST_ASSERT_EQUAL_MEMORY(kBfpConvG2DxExpected, captured, sizeof(captured));
}

/* The SR forward rounds in the OUT_WRITE epilogue of its forward op: OP 0
 * under the FORWARD phase of the layer key. The state from the Python mirror,
 * tags as numbers (FORWARD 4, OP 7, OUT 10):
 *   uv run python -c "from examples._shared.keyed_rng import fold, key_from_seed as kfs,
 *   open_stream as o; print(hex(o(fold(fold(fold(kfs(0xc0d1), 4, 0), 7, 0), 10, 0))))" */
#define CONV1D_KEYED_SEED 0xc0d1u
#define CONV1D_KEYED_OUT_STATE 0x39535df6u

/* Conv1d(2 -> 4, k = 3) over a length-6 input: 16 outputs, each rounded SR
 * into an 8-bit SYM_INT32 output by its own draw. */
void testConv1dSrForwardIsAPureFunctionOfItsForwardOpKey(void) {
    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, q);
    const rngKey_t initKey = rngFold(rngKeyFromSeed(CONV1D_KEYED_SEED), RNG_TAG_INIT, 0u);
    layer_t *layer = conv1dLayerInitOwning(&(conv1dInit_t){.inChannels = 2,
                                                           .outChannels = 4,
                                                           .kernelSize = 3,
                                                           .trainable = TRAINABLE_FALSE,
                                                           .weightInit.key = &initKey},
                                           &lq);
    freeQuantization(q);
    size_t inputDims[] = {1, 2, 6};
    tensor_t *input = makeFloatTensor(
        inputDims, 3,
        (float[]){0.5f, -1.f, 2.f, 0.25f, -0.75f, 1.5f, -2.f, 1.f, 0.125f, -0.5f, 0.75f, -1.25f});
    keyedSymForward_t f = {.layer = layer,
                           .input = input,
                           .outDims = {1, 4, 4},
                           .outRank = 3,
                           .forwardRounding = &layer->config->conv1d->forwardMath.roundingMode};

    assertKeyedSymForwardDrawsFrom(&f, CONV1D_KEYED_SEED,
                                   keyedOpOutState(CONV1D_KEYED_SEED, RNG_TAG_FORWARD, 0u),
                                   CONV1D_KEYED_OUT_STATE);

    freeTensor(input);
    freeConv1dLayer(layer);
}

/* See testLinearInitConfigClearsOwnsQuantizations. The init validates the
 * kernel against the weight's shape, so a stack shape with all three dims is enough.
 * It also clears weightNorm: every stack-built config goes through it and must run as a
 * plain conv. */
void testConv1dInitConfigClearsOwnsQuantizations(void) {
    kernel_t kernel;
    initKernel(&kernel, 2, VALID, 1, 1);
    size_t weightDims[] = {1, 1, 2};
    size_t weightOrder[] = {0, 1, 2};
    shape_t weightShape = {
        .dimensions = weightDims, .orderOfDimensions = weightOrder, .numberOfDimensions = 3};
    tensor_t weightTensor = {.shape = &weightShape};
    parameter_t weights = {.param = &weightTensor, .grad = NULL};
    conv1dConfig_t cfg;
    memset(&cfg, 0xFF, sizeof cfg);
    initConv1dConfigWithWeightsAndBias(&cfg, &kernel, &weights, NULL, 1, NULL, NULL, NULL, NULL);
    TEST_ASSERT_EQUAL_UINT8(0, *(const unsigned char *)&cfg.ownsQuantizations);
    TEST_ASSERT_NULL(cfg.weightNorm);
}

/* The conv kernels read every wire's batch/channels/length from its
 * physical dims and index it flat, so a produced wire and the consumed loss
 * must be dense identity-order tensors of exactly the expected shape. Fixtures
 * perturb the batch dim only (a wider channel would over-read the weight): a
 * wider produced wire is under-filled and a narrower loss on a frozen layer is
 * half-read, so an ungated call returns normally (child exit 0). */
void testConv1dForwardFloatRejectsWrongOutputShape(void) {
    layer_t *layer = buildFloatConv1dWithTrainable(TRAINABLE_DEFAULT); /* 2 -> 3, K=3 */
    size_t inputDims[] = {1, 2, 5};
    size_t outputDims[] = {2, 3, 3};
    tensor_t *input =
        makeFloatTensor(inputDims, 3, (float[]){1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f, 9.f, 10.f});
    tensor_t *output = makeFloatTensor(outputDims, 3, NULL);

    ASSERT_EXITS_WITH_OUTPUT(1, "Conv1d forward: output",
                             conv1dForward(layer, input, output, NULL));

    freeTensor(output);
    freeTensor(input);
    freeConv1dLayer(layer);
}

/* SYM_INT32 forward math: the gate must sit before the arithmetic dispatch. */
void testConv1dForwardSymRejectsWrongOutputShape(void) {
    size_t weightDims[] = {1, 1, 2};
    size_t inputDims[] = {1, 1, 4};
    size_t outputDims[] = {2, 1, 3};
    parameter_t *weights = buildSymParam(3, weightDims, weight_conv1dSym_singleChannelSingleBatch);
    tensor_t *input = buildSymTensor(3, inputDims, input_conv1dSym_singleChannelSingleBatch);
    tensor_t *output = buildSymTensor(3, outputDims, NULL);
    kernel_t *kernel = reserveMemory(sizeof(kernel_t));
    initKernel(kernel, 2, VALID, 1, 1);
    quantization_t *sq = quantizationInitSymInt32(HALF_AWAY);
    layer_t *layer = buildBorrowedConv1dLayer(weights, NULL, kernel, sq);

    ASSERT_EXITS_WITH_OUTPUT(1, "Conv1d forward: output",
                             conv1dForward(layer, input, output, NULL));

    freeConv1dLayer(layer);
    freeTensor(output);
    freeTensor(input);
    freeQuantization(sq);
}

void testConv1dBackwardFloatRejectsWrongPropLossShape(void) {
    layer_t *layer = buildFloatConv1dWithTrainable(TRAINABLE_FALSE); /* 2 -> 3, K=3 */
    size_t inputDims[] = {1, 2, 5};
    size_t lossDims[] = {1, 3, 3};
    size_t propLossDims[] = {2, 2, 5};
    tensor_t *forwardInput =
        makeFloatTensor(inputDims, 3, (float[]){1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f, 9.f, 10.f});
    tensor_t *lossGrad =
        makeFloatTensor(lossDims, 3, (float[]){1.f, -1.f, 2.f, -2.f, 3.f, -3.f, 4.f, -4.f, 5.f});
    tensor_t *propLoss = makeFloatTensor(propLossDims, 3, NULL);

    ASSERT_EXITS_WITH_OUTPUT(1, "Conv1d backward: propLoss",
                             conv1dBackward(layer, forwardInput, lossGrad, propLoss, NULL));

    freeTensor(propLoss);
    freeTensor(lossGrad);
    freeTensor(forwardInput);
    freeConv1dLayer(layer);
}

/* ARITH_BFP dx: the gate must sit before the BFP anchor block and the arms. */
void testConv1dBackwardBfpRejectsWrongPropLossShape(void) {
    quantization_t *floatQ = quantizationInitFloat();
    layer_t *layer = buildBfpConv1dBackwardLayer(floatQ);
    layer->config->conv1d->frozen = true;
    layer->config->conv1d->propLossMath =
        (arithmetic_t){.type = ARITH_BFP, .roundingMode = HALF_AWAY};
    tensor_t *forwardInput = buildBfpBwdForwardInput();
    tensor_t *lossGrad = buildBfpBwdLossGrad();
    size_t propLossDims[] = {(size_t)kConvBfpBatch + 1, (size_t)kConvBfpInChannels,
                             (size_t)kConvBfpBwdInputLength};
    tensor_t *propLoss = makeFloatTensor(propLossDims, 3, NULL);

    ASSERT_EXITS_WITH_OUTPUT(1, "Conv1d backward: propLoss",
                             conv1dBackward(layer, forwardInput, lossGrad, propLoss, NULL));

    freeConv1dLayer(layer);
    freeTensor(propLoss);
    freeTensor(lossGrad);
    freeTensor(forwardInput);
    freeQuantization(floatQ);
}

/* Frozen, so the weight-grad kernels (which check lossGrad on their own) never
 * run and the dx op half-reads a two-row forward from a one-row loss. */
void testConv1dBackwardFloatRejectsWrongLossShape(void) {
    layer_t *layer = buildFloatConv1dWithTrainable(TRAINABLE_FALSE); /* 2 -> 3, K=3 */
    size_t inputDims[] = {2, 2, 5};
    size_t lossDims[] = {1, 3, 3};
    tensor_t *forwardInput = makeFloatTensor(
        inputDims, 3, (float[]){1.f,  2.f,  3.f,  4.f,  5.f,  6.f,  7.f,  8.f,  9.f,  10.f,
                                -1.f, -2.f, -3.f, -4.f, -5.f, -6.f, -7.f, -8.f, -9.f, -10.f});
    tensor_t *lossGrad =
        makeFloatTensor(lossDims, 3, (float[]){1.f, -1.f, 2.f, -2.f, 3.f, -3.f, 4.f, -4.f, 5.f});
    tensor_t *propLoss = makeFloatTensor(inputDims, 3, NULL);

    ASSERT_EXITS_WITH_OUTPUT(1, "Conv1d backward: loss",
                             conv1dBackward(layer, forwardInput, lossGrad, propLoss, NULL));

    freeTensor(propLoss);
    freeTensor(lossGrad);
    freeTensor(forwardInput);
    freeConv1dLayer(layer);
}

/* ---- SYM int32 accumulator guard on the weight-grad scatter ------------- */

#define WG_MAXN 1100
static float gWgX[WG_MAXN];
static float gWgGy[WG_MAXN];

/* B batches of length len, Cin = Cout = 1, K = 1, VALID: every (batch, position)
 * pair feeds the single weight-grad element, so N = batch * len. Codes are the
 * absmax-encoded +-2047 (scale 1); gyAlternates flips every second gy. Returns
 * the dequantized weight grad. */
static float wgRun(size_t batch, size_t len, float xCode, float gyCode, bool gyAlternates) {
    for (size_t i = 0; i < batch * len; i++) {
        gWgX[i] = xCode;
        gWgGy[i] = (gyAlternates && (i % 2 == 1)) ? -gyCode : gyCode;
    }
#ifdef ODT_MEM_PROFILE
    size_t liveBefore = memProfileMark();
#endif
    size_t weightDims[] = {1, 1, 1};
    size_t inputDims[] = {batch, 1, len};
    size_t lossDims[] = {batch, 1, len};
    parameter_t *weights = buildSymParam(3, weightDims, NULL);
    tensor_t *input = buildSymTensor(3, inputDims, gWgX);
    tensor_t *lossGrad = buildSymTensor(3, lossDims, gWgGy);
    kernel_t kernel;
    initKernel(&kernel, 1, VALID, 1, 1);
    conv1dConfig_t cfg;
    quantization_t *sq = quantizationInitSymInt32(HALF_AWAY);
    initConv1dConfigWithWeightsAndBias(&cfg, &kernel, weights, NULL, 1, sq, sq, sq, sq);
    conv1dCalcWeightGradsSymInt32(&cfg, input, lossGrad, NULL);
    float result = (float)((int32_t *)weights->grad->data)[0] * symScaleOf(weights->grad);
    freeQuantization(sq);
    freeTensor(lossGrad);
    freeTensor(input);
    freeParameter(weights);
#ifdef ODT_MEM_PROFILE
    /* CI runs detect_leaks=0, so only the live-byte counter catches a dropped free. */
    TEST_ASSERT_EQUAL_size_t_MESSAGE(liveBefore, memProfileMark(), "wgRun leaked");
#endif
    return result;
}

void testConv1dWgGuardProvenSafeN511RunsExact(void) {
    /* the exact sum 511 * 2047^2 restored onto the 16-bit grad grid: the
     * canonical CEIL grid no longer maps it exactly onto qMax, so the expected
     * value is its own round trip on that grid */
    const float absMax = 511.f * 4190209.f;
    const float s = odtScaleCanonFloat(absMax / 32767.f, ODT_SCALE_CEIL);
    TEST_ASSERT_FLOAT_WITHIN(1024.f, roundf(absMax / s) * s, wgRun(1, 511, 2047.f, 2047.f, false));
}

void testConv1dWgGuardDiesAtFirstWrappingNFullScaleCodes(void) {
    /* 513 * 2047^2 > INT32_MAX: absmax-encoded codes top out at +-2047 */
    ASSERT_EXITS_WITH_OUTPUT(1, "N=513", (void)wgRun(1, 513, 2047.f, 2047.f, false));
}

void testConv1dWgGuardDiesOnNegativeOverflow(void) {
    ASSERT_EXITS_WITH_OUTPUT(1, "conv1dCalcWeightGradsSymInt32",
                             (void)wgRun(1, 513, 2047.f, -2047.f, false));
}

void testConv1dWgGuardCountsTheBatchInN(void) {
    /* 2 batches x 257 = 514 contributors per weight-grad element */
    ASSERT_EXITS_WITH_OUTPUT(1, "N=514", (void)wgRun(2, 257, 2047.f, 2047.f, false));
}

void testConv1dWgGuardCheckedPathStaysExactWhenValuesFit(void) {
    /* N = 601 > 511: unprovable, so the checked scatter runs; alternating gy keeps
     * every partial sum tiny, the net is one product (2047 * 2047). */
    TEST_ASSERT_FLOAT_WITHIN(4.f, 4190209.f, wgRun(1, 601, 2047.f, 2047.f, true));
}

/* SYM bias-grad value sum (F9 follow-up): lossGrad [batch, 1, length] of one code at
 * declared width `bits`, scale 1, through the public bias-grad entry. The epilogue
 * rescales the raw sum by 1/4 into a zero grad of scale 4 (float-exact for the sums used
 * below: every one has <= 24 significant bits), so the stored grad is sum / 4. */
static int32_t runConv1dSymBiasGradSum(size_t batch, size_t length, int32_t code, uint8_t bits) {
    size_t weightDims[] = {1, 1, 1};
    size_t biasDims[] = {1};
    size_t lossDims[] = {batch, 1, length};
    parameter_t *weights = buildSymParam(3, weightDims, NULL);
    parameter_t *bias = buildSymParam(1, biasDims, NULL);
    tensor_t *lossGrad = buildSymTensor(3, lossDims, NULL);
    for (size_t i = 0; i < batch * length; i++) {
        ((int32_t *)lossGrad->data)[i] = code;
    }
    ((symInt32QConfig_t *)lossGrad->quantization->qConfig)->qMaxBits = bits;
    ((symInt32QConfig_t *)bias->grad->quantization->qConfig)->scale = odtTestScale(4.f);

    kernel_t kernel;
    initKernel(&kernel, 1, VALID, 1, 1);
    quantization_t *sq = quantizationInitSymInt32(HALF_AWAY);
    conv1dConfig_t cfg;
    initConv1dConfigWithWeightsAndBias(&cfg, &kernel, weights, bias, 1, sq, sq, sq, sq);
    cfg.biasGradAccMode = OUT_ACC_FIXED_SCALE; /* sum / 4 needs the fixed grid */
    conv1dCalcBiasGradsSymInt32(&cfg, lossGrad, NULL);
    return ((int32_t *)bias->grad->data)[0];
}

/* 16-bit loss wire: N = batch * length = 65535 is proven (N * 2^15 <= INT32_MAX), 65536
 * takes the checked path; 65536 codes of -32768 sum to exactly INT32_MIN, so the checked
 * path must not false-abort. batch > 1 so the count really is a product. */
void testConv1dBiasGradSymSumProofBoundary16Bit(void) {
    TEST_ASSERT_EQUAL_INT32(-32768 * 65535 / 4, runConv1dSymBiasGradSum(3, 21845, -32768, 16));
    TEST_ASSERT_EQUAL_INT32(-(1 << 29), runConv1dSymBiasGradSum(4, 16384, -32768, 16));
}

/* 31-bit raw-int wire: two codes of 2^30 - 64 sum to 2^31 - 128 (float-exact, unlike
 * 2^31 - 2, which the rescale epilogue could not return exactly); three codes of
 * 2^30 - 1 wrap. */
void testConv1dBiasGradSymSumWideWireExactThenAborts(void) {
    TEST_ASSERT_EQUAL_INT32(536870880, runConv1dSymBiasGradSum(2, 1, (1 << 30) - 64, 31));
    ASSERT_EXITS_WITH_OUTPUT(1, "value sum of 31-bit",
                             (void)runConv1dSymBiasGradSum(3, 1, (1 << 30) - 1, 31));
}

/* ---- Conv1d weightGrad under ARITH_BFP: the integer scatter ----------------
 * weightGradKernelBfp walks the FLOAT32 weightGrad loop and keeps an int32 raw
 * accumulator per weight-grad element. References: BfpScatterRef.h (int64,
 * output-centric, from the definition) and, for the worst case, the exact
 * value count * 2^(2m-2) * 2^(Ex+Egy). */

static uint32_t c4Lcg(uint32_t *s) {
    *s = *s * 1664525u + 1013904223u;
    return *s >> 8;
}

typedef struct c4WgCase {
    size_t batch, cin, length, cout, groups, kernelSize, stride, dilation, padding;
    uint8_t m;
    size_t xGroupSize, gyGroupSize;
} c4WgCase_t;

/* Runs conv1dCalcWeightGradsBfp and the reference on the same BFP-stored
 * operands; `gw` / `ref` hold cout * cin/groups * K floats. */
static bfpRefStats_t c4RunBfpWeightGrad(const c4WgCase_t *c, const int32_t *xCodes,
                                        const uint8_t *xExps, const int32_t *gyCodes,
                                        const uint8_t *gyExps, float *gw, float *ref) {
    kernel_t *kernel = reserveMemory(sizeof(kernel_t));
    initKernelExplicit(kernel, c->kernelSize, c->padding, c->dilation, c->stride);
    windowGeometry1d_t geom = windowGeometry1dCalc(c->length, kernel);
    size_t cinG = c->cin / c->groups;
    size_t xElems = c->batch * c->cin * c->length;
    size_t gyElems = c->batch * c->cout * geom.outputLength;
    size_t wElems = c->cout * cinG * c->kernelSize;

    size_t wDims[] = {c->cout, cinG, c->kernelSize};
    tensor_t *weightsParam = makeFloatTensor(wDims, 3, NULL);
    quantization_t *bfpTemplate = quantizationInitBfpGrouped(8, 8, HALF_AWAY, 1, 0);
    requantizeTensorInPlace(weightsParam, bfpTemplate);
    freeQuantization(bfpTemplate);
    parameter_t *weights = parameterInit(weightsParam, gradInitFloat(weightsParam, NULL));
    quantization_t *floatQ = quantizationInitFloat();
    layer_t *conv1d = buildBorrowedConv1dLayerGrouped(weights, NULL, kernel, c->groups, floatQ);
    conv1d->config->conv1d->weightGradMath =
        (arithmetic_t){.type = ARITH_BFP, .roundingMode = HALF_AWAY};

    size_t xDims[] = {c->batch, c->cin, c->length};
    size_t gyDims[] = {c->batch, c->cout, geom.outputLength};
    tensor_t *x =
        buildBfpStoredTensor(3, xDims, xCodes, xExps, c->m, 8,
                             c->xGroupSize == 0 ? 1 : xElems / c->xGroupSize, c->xGroupSize);
    tensor_t *gy =
        buildBfpStoredTensor(3, gyDims, gyCodes, gyExps, c->m, 8,
                             c->gyGroupSize == 0 ? 1 : gyElems / c->gyGroupSize, c->gyGroupSize);

    conv1dCalcWeightGradsBfp(conv1d->config->conv1d, x, gy, NULL);
    memcpy(gw, conv1d->config->conv1d->weights->grad->data, wElems * sizeof(float));

    freeConv1dLayer(conv1d);
    freeTensor(gy);
    freeTensor(x);
    freeQuantization(floatQ);

    bfpRefGeom_t G = {.batch = c->batch,
                      .cin = c->cin,
                      .length = c->length,
                      .cout = c->cout,
                      .groups = c->groups,
                      .kernelSize = c->kernelSize,
                      .stride = c->stride,
                      .dilation = c->dilation,
                      .padLeft = geom.padLeft,
                      .outLength = geom.outputLength};
    bfpRefOperand_t xRef = {xCodes, xExps, c->xGroupSize, c->m, 8};
    bfpRefOperand_t gyRef = {gyCodes, gyExps, c->gyGroupSize, c->m, 8};
    return bfpRefConv1dWeightGrad(&G, &xRef, &gyRef, ref);
}

/* Worst case at m = 16: every code -2^15, every product +2^30, and the
 * centre tap sums batch * outputLength = 12 of them. The guard must
 * right-shift; without it the int32 accumulator overflows. */
void testConv1dBackwardBfpWeightGradWorstCaseM16IsExact(void) {
    c4WgCase_t c = {.batch = 2,
                    .cin = 2,
                    .length = 6,
                    .cout = 2,
                    .groups = 1,
                    .kernelSize = 3,
                    .stride = 1,
                    .dilation = 1,
                    .padding = 1,
                    .m = 16,
                    .xGroupSize = 0,
                    .gyGroupSize = 0};
    int32_t xCodes[24];
    int32_t gyCodes[24];
    for (size_t i = 0; i < 24; i++) {
        xCodes[i] = -32768;
        gyCodes[i] = -32768;
    }
    uint8_t xExps[] = {127 - 4};
    uint8_t gyExps[] = {127 + 1};
    float gw[12];
    float ref[12];
    bfpRefStats_t st = c4RunBfpWeightGrad(&c, xCodes, xExps, gyCodes, gyExps, gw, ref);

    TEST_ASSERT_TRUE(st.fitsInt32);
    for (size_t oc = 0; oc < 2; oc++) {
        for (size_t ic = 0; ic < 2; ic++) {
            for (size_t k = 0; k < 3; k++) {
                size_t count = 0;
                for (size_t t = 0; t < 6; t++) {
                    long long pos = (long long)(t + k) - 1;
                    count += 2 * (pos >= 0 && pos < 6);
                }
                float expected = ldexpf((float)count, 30 - 4 + 1);
                size_t idx = (oc * 2 + ic) * 3 + k;
                TEST_ASSERT_EQUAL_MEMORY(&expected, &gw[idx], sizeof(float));
                TEST_ASSERT_EQUAL_MEMORY(&expected, &ref[idx], sizeof(float));
            }
        }
    }
}

/* m = 8, conv groups 2, stride 2, dilation 2, EXPLICIT padding 2 (taps 0
 * and 2 are partly clipped), grouped operands with a wide exponent spread:
 * products far below the row top are rounded, products near it are shifted
 * left. Bit-exact against the int64 reference. */
void testConv1dBackwardBfpWeightGradMixedExponentsMatchesReference(void) {
    c4WgCase_t c = {.batch = 2,
                    .cin = 4,
                    .length = 10,
                    .cout = 4,
                    .groups = 2,
                    .kernelSize = 3,
                    .stride = 2,
                    .dilation = 2,
                    .padding = 2,
                    .m = 8,
                    .xGroupSize = 8,
                    .gyGroupSize = 5};
    int32_t xCodes[80];  /* [2, 4, 10] */
    int32_t gyCodes[40]; /* [2, 4, 5] */
    uint8_t xExps[10];
    uint8_t gyExps[8];
    uint32_t s = 777u;
    for (size_t i = 0; i < 80; i++) {
        xCodes[i] = (int32_t)(c4Lcg(&s) % 256u) - 128;
    }
    for (size_t i = 0; i < 40; i++) {
        gyCodes[i] = (int32_t)(c4Lcg(&s) % 256u) - 128;
    }
    for (size_t i = 0; i < 10; i++) {
        xExps[i] = (uint8_t)(127 - 10 + (int)(c4Lcg(&s) % 21u));
    }
    for (size_t i = 0; i < 8; i++) {
        gyExps[i] = (uint8_t)(127 - 8 + (int)(c4Lcg(&s) % 17u));
    }
    float gw[24];
    float ref[24];
    bfpRefStats_t st = c4RunBfpWeightGrad(&c, xCodes, xExps, gyCodes, gyExps, gw, ref);

    TEST_ASSERT_TRUE(st.fitsInt32);
    TEST_ASSERT_TRUE(st.rounded > 0);
    TEST_ASSERT_TRUE(st.leftShift > 0);
    TEST_ASSERT_EQUAL_MEMORY(ref, gw, sizeof(gw));
}

/* ---- Conv1d dx under ARITH_BFP: integer end to end ---------------------
 * The dx kernel emits the BFP_RAW (BfpScatterRef.h's bfpRefConv1dDxRaw) and
 * the OUT_WRITE epilogue re-blocks it into the BFP dx wire in integers, by
 * the OP's rounding mode, drawing (SR) from the op's RNG_TAG_OUT stream one
 * draw per element in element order. The re-block reference
 * (BfpScatterRef.h's bfpRefReblockRaw) is written from
 * docs/conventions/arithmetic-bfp.md section 13 (stored exponent = the
 * smallest E with absmax <= qMax 2^E, by search, not by bit length). */

typedef struct dxWireCase {
    size_t batch, cin, length, cout, groups, kernelSize, stride, dilation, padding;
    uint8_t m; /* loss and weight mantissa bits */
    size_t gyGroupSize, wGroupSize;
    uint8_t wireM;        /* dx wire mantissa bits */
    size_t wireGroupSize; /* 0 = per tensor */
} dxWireCase_t;

#define DX_WIRE_MAX 96

typedef struct dxWireResult {
    int32_t codes[DX_WIRE_MAX], refCodes[DX_WIRE_MAX];
    uint8_t stored[DX_WIRE_MAX], refStored[DX_WIRE_MAX];
    size_t n, numGroups;
    bfpRefStats_t st;
    roundingMode_t wireModeAfter;
} dxWireResult_t;

/* conv1dBackward (frozen: dx only) with BFP-stored loss and weights into a
 * BFP dx wire whose template rounds HALF_AWAY; the op rounds by `opMode`.
 * exec keyed by `seed` (the SR stream), NULL for HALF_AWAY. */
static void dxRunIntoBfpWire(const dxWireCase_t *c, const int32_t *gyCodes, const uint8_t *gyExps,
                             const int32_t *wCodes, const uint8_t *wExps, roundingMode_t opMode,
                             uint64_t seed, dxWireResult_t *r) {
    kernel_t *kernel = reserveMemory(sizeof(kernel_t));
    initKernelExplicit(kernel, c->kernelSize, c->padding, c->dilation, c->stride);
    windowGeometry1d_t geom = windowGeometry1dCalc(c->length, kernel);
    size_t cinG = c->cin / c->groups;
    size_t gyElems = c->batch * c->cout * geom.outputLength;
    size_t wElems = c->cout * cinG * c->kernelSize;
    r->n = c->batch * c->cin * c->length;
    r->numGroups = c->wireGroupSize == 0 ? 1 : r->n / c->wireGroupSize;
    TEST_ASSERT_TRUE(r->n <= DX_WIRE_MAX);

    size_t wDims[] = {c->cout, cinG, c->kernelSize};
    tensor_t *weightsParam =
        buildBfpStoredTensor(3, wDims, wCodes, wExps, c->m, 8,
                             c->wGroupSize == 0 ? 1 : wElems / c->wGroupSize, c->wGroupSize);
    parameter_t *weights = parameterInit(weightsParam, NULL);
    quantization_t *floatQ = quantizationInitFloat();
    layer_t *conv1d = buildBorrowedConv1dLayerGrouped(weights, NULL, kernel, c->groups, floatQ);
    conv1d->config->conv1d->frozen = true;
    conv1d->config->conv1d->propLossMath =
        (arithmetic_t){.type = ARITH_BFP, .roundingMode = opMode};

    size_t xDims[] = {c->batch, c->cin, c->length};
    size_t gyDims[] = {c->batch, c->cout, geom.outputLength};
    tensor_t *gy =
        buildBfpStoredTensor(3, gyDims, gyCodes, gyExps, c->m, 8,
                             c->gyGroupSize == 0 ? 1 : gyElems / c->gyGroupSize, c->gyGroupSize);
    tensor_t *x = makeFloatTensor(xDims, 3, NULL); /* frozen: dx reads only the shape */
    int32_t zeros[DX_WIRE_MAX] = {0};
    uint8_t zeroExps[DX_WIRE_MAX] = {0};
    tensor_t *dx = buildBfpStoredTensor(3, xDims, zeros, zeroExps, c->wireM, 8, r->numGroups,
                                        c->wireGroupSize);

    layerExec_t exec = {.key = rngKeyFromSeed(seed)};
    conv1dBackward(conv1d, x, gy, dx, opMode == SR_HALF_AWAY ? &exec : NULL);

    bfpQConfig_t *dxQC = dx->quantization->qConfig;
    unpackSignExtend(dx->data, c->wireM, 0, r->codes, r->n);
    memcpy(r->stored, dxQC->exponents, r->numGroups);
    r->wireModeAfter = dxQC->roundingMode;

    freeConv1dLayer(conv1d);
    freeTensor(dx);
    freeTensor(x);
    freeTensor(gy);
    freeQuantization(floatQ);

    bfpRefGeom_t G = {.batch = c->batch,
                      .cin = c->cin,
                      .length = c->length,
                      .cout = c->cout,
                      .groups = c->groups,
                      .kernelSize = c->kernelSize,
                      .stride = c->stride,
                      .dilation = c->dilation,
                      .padLeft = geom.padLeft,
                      .outLength = geom.outputLength};
    bfpRefOperand_t gyRef = {gyCodes, gyExps, c->gyGroupSize, c->m, 8};
    bfpRefOperand_t wRef = {wCodes, wExps, c->wGroupSize, c->m, 8};
    int32_t rawMant[DX_WIRE_MAX];
    int16_t rawE[DX_WIRE_MAX];
    r->st = bfpRefConv1dDxRaw(&G, &gyRef, &wRef, c->wireGroupSize, rawMant, rawE);
    /* The op's out stream: rngFold(op key, RNG_TAG_OUT, 0), op key =
     * rngFold(rngFold(exec key, RNG_TAG_BACKWARD, 0), RNG_TAG_OP, OP(3)) --
     * Conv1d's CONV1D_OP_PROP_LOSS, part of the key contract. */
    rngStream_t out = rngOpen(
        rngFold(rngFold(rngFold(exec.key, RNG_TAG_BACKWARD, 0u), RNG_TAG_OP, 3u), RNG_TAG_OUT, 0u));
    bfpRefReblockRaw(rawMant, rawE, r->n, c->wireGroupSize, c->wireM, 8,
                     opMode == SR_HALF_AWAY ? &out : NULL, r->refCodes, r->refStored);
}

static void dxSpreadOperands(uint32_t seed, size_t gyN, size_t gyGroups, size_t wN, size_t wGroups,
                             uint8_t m, int32_t *gyCodes, uint8_t *gyExps, int32_t *wCodes,
                             uint8_t *wExps) {
    uint32_t s = seed;
    uint32_t span = 1u << m;
    for (size_t i = 0; i < gyN; i++) {
        gyCodes[i] = (int32_t)(c4Lcg(&s) % span) - (int32_t)(span / 2);
    }
    for (size_t i = 0; i < wN; i++) {
        wCodes[i] = (int32_t)(c4Lcg(&s) % span) - (int32_t)(span / 2);
    }
    for (size_t i = 0; i < gyGroups; i++) {
        gyExps[i] = (uint8_t)(127 - 12 + (int)(c4Lcg(&s) % 25u));
    }
    for (size_t i = 0; i < wGroups; i++) {
        wExps[i] = (uint8_t)(127 - 6 + (int)(c4Lcg(&s) % 13u));
    }
}

/* m = 8 operands, conv groups 2, stride 2, dilation 2, EXPLICIT padding 2,
 * a 24-binade loss spread, batch 2, into an m = 6 wire: raw groups of 4
 * (inside rows and across them), 16 (across conv groups and the batch, so
 * the raw re-grids the lower rows) and per tensor. Codes and stored
 * exponents exact against the int64 scatter + the section-13 re-block. */
void testConv1dBackwardBfpDxIntoBfpWireMatchesIntegerReference(void) {
    static const size_t wireGroupSizes[] = {4, 16, 0};
    bool anyRealigned = false;
    for (size_t v = 0; v < 3; v++) {
        dxWireCase_t c = {.batch = 2,
                          .cin = 4,
                          .length = 8,
                          .cout = 4,
                          .groups = 2,
                          .kernelSize = 3,
                          .stride = 2,
                          .dilation = 2,
                          .padding = 2,
                          .m = 8,
                          .gyGroupSize = 4,
                          .wGroupSize = 6,
                          .wireM = 6,
                          .wireGroupSize = wireGroupSizes[v]};
        int32_t gyCodes[32]; /* [2, 4, 4] */
        int32_t wCodes[24];  /* [4, 2, 3] */
        uint8_t gyExps[8];
        uint8_t wExps[4];
        dxSpreadOperands(31337u, 32, 8, 24, 4, 8, gyCodes, gyExps, wCodes, wExps);
        dxWireResult_t r;
        dxRunIntoBfpWire(&c, gyCodes, gyExps, wCodes, wExps, HALF_AWAY, 0, &r);

        TEST_ASSERT_TRUE(r.st.fitsInt32);
        TEST_ASSERT_TRUE(r.st.rounded > 0);
        TEST_ASSERT_EQUAL_UINT8_ARRAY(r.refStored, r.stored, r.numGroups);
        TEST_ASSERT_EQUAL_INT32_ARRAY(r.refCodes, r.codes, r.n);
        anyRealigned = anyRealigned || r.st.realigned > 0;
    }
    TEST_ASSERT_TRUE_MESSAGE(anyRealigned, "no raw group re-grids a lower row");
}

/* Worst case at m = 16 into an m = 16 wire: every code -2^15, overlapping
 * taps (stride 1, K = 3), the m16 guard g > 0. Exact against the reference. */
void testConv1dBackwardBfpDxWorstCaseM16IntoBfpWireIsExact(void) {
    dxWireCase_t c = {.batch = 2,
                      .cin = 2,
                      .length = 6,
                      .cout = 3,
                      .groups = 1,
                      .kernelSize = 3,
                      .stride = 1,
                      .dilation = 1,
                      .padding = 1,
                      .m = 16,
                      .gyGroupSize = 0,
                      .wGroupSize = 0,
                      .wireM = 16,
                      .wireGroupSize = 4};
    int32_t gyCodes[36];
    int32_t wCodes[18];
    for (size_t i = 0; i < 36; i++) {
        gyCodes[i] = -32768;
    }
    for (size_t i = 0; i < 18; i++) {
        wCodes[i] = -32768;
    }
    uint8_t gyExps[] = {127 + 3};
    uint8_t wExps[] = {127 - 5};
    dxWireResult_t r;
    dxRunIntoBfpWire(&c, gyCodes, gyExps, wCodes, wExps, HALF_AWAY, 0, &r);

    TEST_ASSERT_TRUE(r.st.fitsInt32);
    TEST_ASSERT_EQUAL_UINT8_ARRAY(r.refStored, r.stored, r.numGroups);
    TEST_ASSERT_EQUAL_INT32_ARRAY(r.refCodes, r.codes, r.n);
    /* interior elements: 9 products of 2^30 * 2^-2 = 9 * 2^28 -> m16 code
     * 9 * 2^11 = 18432 under stored E = 17 */
    TEST_ASSERT_EQUAL_INT32(18432, r.codes[2]);
    TEST_ASSERT_EQUAL_UINT8(127 + 17, r.stored[0]);
}

/* The training-side seam: the dx wire rounds by the OP's mode (SR here),
 * not by the wire template's (HALF_AWAY, restored afterwards), drawing from
 * the op's RNG_TAG_OUT stream one draw per element in element order -- the
 * stream and order of the float re-pack the integer re-block replaced.
 * Exact against the reference fed the same stream; non-vacuous: SR differs
 * from HALF_AWAY on this data. */
void testConv1dBackwardBfpDxIntoBfpWireSrFollowsTheOpModeAndTheOutStream(void) {
    dxWireCase_t c = {.batch = 2,
                      .cin = 4,
                      .length = 8,
                      .cout = 4,
                      .groups = 2,
                      .kernelSize = 3,
                      .stride = 2,
                      .dilation = 2,
                      .padding = 2,
                      .m = 8,
                      .gyGroupSize = 4,
                      .wGroupSize = 6,
                      .wireM = 6,
                      .wireGroupSize = 16};
    int32_t gyCodes[32];
    int32_t wCodes[24];
    uint8_t gyExps[8];
    uint8_t wExps[4];
    dxSpreadOperands(4711u, 32, 8, 24, 4, 8, gyCodes, gyExps, wCodes, wExps);
    dxWireResult_t sr;
    dxRunIntoBfpWire(&c, gyCodes, gyExps, wCodes, wExps, SR_HALF_AWAY, 2026u, &sr);
    dxWireResult_t ha;
    dxRunIntoBfpWire(&c, gyCodes, gyExps, wCodes, wExps, HALF_AWAY, 0, &ha);

    TEST_ASSERT_EQUAL_INT(HALF_AWAY, sr.wireModeAfter);
    TEST_ASSERT_EQUAL_UINT8_ARRAY(sr.refStored, sr.stored, sr.numGroups);
    TEST_ASSERT_EQUAL_INT32_ARRAY(sr.refCodes, sr.codes, sr.n);
    TEST_ASSERT_FALSE_MESSAGE(memcmp(sr.codes, ha.codes, sizeof(sr.codes)) == 0,
                              "SR and HALF_AWAY agree: the SR test is vacuous");
}

/* ---- Conv1d weightGrad / biasGrad into BFP grad STORAGE: integer end to end
 * Under ARITH_BFP with a BFP grad and DYNAMIC_RESCALE, both grad kernels emit
 * BFP_RAW on the grad's geometry (BfpScatterRef.h: the int64 sums of the
 * scatter / the segment fold, then bfpRefRawFromRows' data-derived raw
 * exponent) and the funnel's BFP_RAW_BACKWARD_ACC epilogue adds it to the
 * stored grad with the integer engine (BfpAccumulateRef.h, the exact
 * reference). The runs below chain several micro-batch calls into one grad
 * and compare codes AND stored exponents after every call. */

typedef struct gaCase {
    size_t batch, cin, length, cout, groups, kernelSize, stride, dilation, padding;
    uint8_t m;                       /* operand mantissa bits (x, gy) */
    size_t xGroupSize, gyGroupSize;  /* 0 = per tensor */
    uint8_t gm, ge;                  /* grad widths */
    roundingMode_t grm;              /* grad storage rounding */
    size_t wgGroupSize, bgGroupSize; /* grad groups (0 = per tensor, gradInit) */
    uint8_t initWgE, initBgE;        /* stored exponent of the fresh (zero-code) grads */
} gaCase_t;

#define GA_MAX 256
#define GA_MAX_CALLS 4

typedef struct gaOperands {
    int32_t x[GA_MAX], gy[GA_MAX];
    uint8_t xE[GA_MAX], gyE[GA_MAX];
} gaOperands_t;

typedef struct gaResult {
    size_t wN, bN, wGroups, bGroups;
    int32_t wCodes[GA_MAX], bCodes[GA_MAX], wRef[GA_MAX], bRef[GA_MAX];
    uint8_t wE[GA_MAX], bE[GA_MAX], wRefE[GA_MAX], bRefE[GA_MAX];
    bfpRefStats_t wSt, bSt; /* summed over the calls */
} gaResult_t;

static size_t gaGroups(size_t n, size_t gsz) {
    return gsz == 0 ? 1 : n / gsz;
}

/* A BFP grad with zero codes under the stored exponent `e` (gradInit's per-
 * tensor template, or a hand-built grouped one -- the engine and the raw
 * emit are grouped-capable; the public factories are per-tensor only). */
static tensor_t *gaGrad(tensor_t *param, uint8_t m, uint8_t e, roundingMode_t rm, size_t gsz,
                        uint8_t storedE) {
    size_t n = calcNumberOfElementsByTensor(param);
    tensor_t *g;
    if (gsz == 0) {
        quantization_t *q = quantizationInitBfp(m, e, rm);
        g = gradInit(param, q, NULL);
        freeQuantization(q);
    } else {
        quantization_t *q = quantizationInitBfpGrouped(m, e, rm, n / gsz, gsz);
        g = initTensor(getShapeLike(param->shape), q, NULL);
    }
    bfpQConfig_t *qc = g->quantization->qConfig;
    for (size_t i = 0; i < qc->numGroups; i++) {
        qc->exponents[i] = storedE;
    }
    return g;
}

static void gaReadGrad(tensor_t *g, int32_t *codes, uint8_t *stored) {
    bfpQConfig_t *qc = g->quantization->qConfig;
    unpackSignExtend(g->data, qc->mantissaBits, 0, codes, calcNumberOfElementsByTensor(g));
    memcpy(stored, qc->exponents, qc->numGroups);
}

/* Runs `calls` micro-batches (ops[j]) through conv1dCalcWeightGradsBfp and
 * conv1dCalcBiasGradsBfp into one weight / bias grad pair and the reference
 * chain next to it; asserts equality after every call. key NULL = no streams
 * (HALF_AWAY grads only). */
static void gaRun(const gaCase_t *c, const gaOperands_t *ops, size_t calls, const rngKey_t *key,
                  gaResult_t *r) {
    kernel_t *kernel = reserveMemory(sizeof(kernel_t));
    initKernelExplicit(kernel, c->kernelSize, c->padding, c->dilation, c->stride);
    windowGeometry1d_t geom = windowGeometry1dCalc(c->length, kernel);
    size_t cinG = c->cin / c->groups;
    size_t xElems = c->batch * c->cin * c->length;
    size_t gyElems = c->batch * c->cout * geom.outputLength;
    r->wN = c->cout * cinG * c->kernelSize;
    r->bN = c->cout;
    r->wGroups = gaGroups(r->wN, c->wgGroupSize);
    r->bGroups = gaGroups(r->bN, c->bgGroupSize);
    TEST_ASSERT_TRUE(xElems <= GA_MAX && gyElems <= GA_MAX && r->wN <= GA_MAX);

    size_t wDims[] = {c->cout, cinG, c->kernelSize};
    tensor_t *wParam = makeFloatTensor(wDims, 3, NULL);
    quantization_t *wq = quantizationInitBfpGrouped(8, 8, HALF_AWAY, 1, 0);
    requantizeTensorInPlace(wParam, wq);
    freeQuantization(wq);
    parameter_t *weights =
        parameterInit(wParam, gaGrad(wParam, c->gm, c->ge, c->grm, c->wgGroupSize, c->initWgE));
    size_t bDims[] = {c->cout};
    tensor_t *bParam = makeFloatTensor(bDims, 1, NULL);
    parameter_t *bias =
        parameterInit(bParam, gaGrad(bParam, c->gm, c->ge, c->grm, c->bgGroupSize, c->initBgE));
    quantization_t *floatQ = quantizationInitFloat();
    layer_t *conv1d = buildBorrowedConv1dLayerGrouped(weights, bias, kernel, c->groups, floatQ);
    conv1dConfig_t *cfg = conv1d->config->conv1d;
    cfg->weightGradMath = (arithmetic_t){.type = ARITH_BFP, .roundingMode = HALF_AWAY};
    cfg->biasGradMath = (arithmetic_t){.type = ARITH_BFP, .roundingMode = HALF_AWAY};
    cfg->weightGradAccMode = OUT_ACC_DYNAMIC_RESCALE;
    cfg->biasGradAccMode = OUT_ACC_DYNAMIC_RESCALE;

    gaReadGrad(weights->grad, r->wRef, r->wRefE);
    gaReadGrad(bias->grad, r->bRef, r->bRefE);
    r->wSt = (bfpRefStats_t){.fitsInt32 = true};
    r->bSt = (bfpRefStats_t){.fitsInt32 = true};
    bfpRefGeom_t G = {.batch = c->batch,
                      .cin = c->cin,
                      .length = c->length,
                      .cout = c->cout,
                      .groups = c->groups,
                      .kernelSize = c->kernelSize,
                      .stride = c->stride,
                      .dilation = c->dilation,
                      .padLeft = geom.padLeft,
                      .outLength = geom.outputLength};
    size_t xDims[] = {c->batch, c->cin, c->length};
    size_t gyDims[] = {c->batch, c->cout, geom.outputLength};
    for (size_t j = 0; j < calls; j++) {
        const gaOperands_t *o = &ops[j];
        tensor_t *x = buildBfpStoredTensor(3, xDims, o->x, o->xE, c->m, 8,
                                           gaGroups(xElems, c->xGroupSize), c->xGroupSize);
        tensor_t *gy = buildBfpStoredTensor(3, gyDims, o->gy, o->gyE, c->m, 8,
                                            gaGroups(gyElems, c->gyGroupSize), c->gyGroupSize);
        conv1dCalcWeightGradsBfp(cfg, x, gy, key);
        conv1dCalcBiasGradsBfp(cfg, gy, key);
        freeTensor(gy);
        freeTensor(x);

        bfpRefOperand_t xRef = {o->x, o->xE, c->xGroupSize, c->m, 8};
        bfpRefOperand_t gyRef = {o->gy, o->gyE, c->gyGroupSize, c->m, 8};
        int64_t sum[GA_MAX];
        int eAcc[GA_MAX];
        int32_t mant[GA_MAX];
        int16_t rawE[GA_MAX];
        bfpRefConv1dWeightGradSums(&G, &xRef, &gyRef, sum, eAcc, &r->wSt);
        bfpRefRawFromRows(sum, eAcc, r->wN, c->wgGroupSize, mant, rawE, &r->wSt);
        rngStream_t s;
        if (key != NULL) {
            s = rngOpen(rngFold(*key, RNG_TAG_ACC, 0u));
        }
        bfpAccRefAccumulate(r->wRef, r->wRefE, mant, rawE, r->wN, c->wgGroupSize, c->gm, c->ge,
                            c->grm, key != NULL ? &s : NULL);
        bfpRefConv1dBiasGradSums(&G, &gyRef, sum, eAcc, &r->bSt);
        bfpRefRawFromRows(sum, eAcc, r->bN, c->bgGroupSize, mant, rawE, &r->bSt);
        if (key != NULL) {
            s = rngOpen(rngFold(*key, RNG_TAG_ACC, 0u));
        }
        bfpAccRefAccumulate(r->bRef, r->bRefE, mant, rawE, r->bN, c->bgGroupSize, c->gm, c->ge,
                            c->grm, key != NULL ? &s : NULL);

        gaReadGrad(weights->grad, r->wCodes, r->wE);
        gaReadGrad(bias->grad, r->bCodes, r->bE);
        TEST_ASSERT_EQUAL_UINT8_ARRAY(r->wRefE, r->wE, r->wGroups);
        TEST_ASSERT_EQUAL_INT32_ARRAY(r->wRef, r->wCodes, r->wN);
        TEST_ASSERT_EQUAL_UINT8_ARRAY(r->bRefE, r->bE, r->bGroups);
        TEST_ASSERT_EQUAL_INT32_ARRAY(r->bRef, r->bCodes, r->bN);
    }
    TEST_ASSERT_TRUE(r->wSt.fitsInt32);
    TEST_ASSERT_TRUE(r->bSt.fitsInt32);
    TEST_ASSERT_EQUAL_INT(c->grm,
                          ((bfpQConfig_t *)weights->grad->quantization->qConfig)->roundingMode);

    freeConv1dLayer(conv1d);
    freeQuantization(floatQ);
}

/* Random operand codes in the full m-bit range; stored exponents uniform in
 * bias + [lo, hi]. */
static void gaFill(gaOperands_t *o, uint32_t seed, uint8_t m, size_t xN, size_t xGroups, int xLo,
                   int xHi, size_t gyN, size_t gyGroups, int gyLo, int gyHi) {
    uint32_t s = seed;
    uint32_t span = 1u << m;
    for (size_t i = 0; i < xN; i++) {
        o->x[i] = (int32_t)(c4Lcg(&s) % span) - (int32_t)(span / 2u);
    }
    for (size_t i = 0; i < gyN; i++) {
        o->gy[i] = (int32_t)(c4Lcg(&s) % span) - (int32_t)(span / 2u);
    }
    for (size_t i = 0; i < xGroups; i++) {
        o->xE[i] = (uint8_t)(127 + xLo + (int)(c4Lcg(&s) % (uint32_t)(xHi - xLo + 1)));
    }
    for (size_t i = 0; i < gyGroups; i++) {
        o->gyE[i] = (uint8_t)(127 + gyLo + (int)(c4Lcg(&s) % (uint32_t)(gyHi - gyLo + 1)));
    }
}

/* The mixed C4 geometry (conv groups 2, stride 2, dilation 2, EXPLICIT pad
 * 2, batch 2, grouped operands with a wide exponent spread) into per-tensor
 * m8 grads, four micro-batches: the first from a fresh grad, the others on
 * the carried grid, the third with a much smaller loss (the old grid
 * dominates), the fourth much larger (the increment does). */
static const gaCase_t kGaMixed = {.batch = 2,
                                  .cin = 4,
                                  .length = 10,
                                  .cout = 4,
                                  .groups = 2,
                                  .kernelSize = 3,
                                  .stride = 2,
                                  .dilation = 2,
                                  .padding = 2,
                                  .m = 8,
                                  .xGroupSize = 8,
                                  .gyGroupSize = 5,
                                  .gm = 8,
                                  .ge = 8,
                                  .grm = HALF_AWAY,
                                  .wgGroupSize = 0,
                                  .bgGroupSize = 0,
                                  .initWgE = 127,
                                  .initBgE = 127};

static void gaMixedOperands(gaOperands_t *ops, uint32_t seed) {
    static const int gyShift[GA_MAX_CALLS] = {0, 3, -14, 12};
    for (size_t j = 0; j < GA_MAX_CALLS; j++) {
        gaFill(&ops[j], seed + 101u * (uint32_t)j, 8, 80, 10, -10, 10, 40, 8, -8 + gyShift[j],
               8 + gyShift[j]);
    }
}

void testConv1dBfpGradsIntoBfpStorageMatchIntegerReferenceOverMicroBatches(void) {
    static gaOperands_t ops[GA_MAX_CALLS];
    static gaResult_t r;
    gaMixedOperands(ops, 777u);
    gaRun(&kGaMixed, ops, GA_MAX_CALLS, NULL, &r);
    TEST_ASSERT_TRUE(r.wSt.rounded > 0);   /* in-loop alignment rounded */
    TEST_ASSERT_TRUE(r.wSt.realigned > 0); /* raw re-grid dropped a fraction */
    TEST_ASSERT_TRUE(r.wSt.leftShift > 0);
    TEST_ASSERT_TRUE(r.bSt.leftShift > 0);
}

/* Grouped grads whose groups straddle output-channel rows (weight rows are
 * cinG * K = 6 long, groups of 4; bias groups of 2), from zero codes under a
 * STALE exponent (the fresh-accumulator rule: an all-zero old side must not
 * set the working grid). */
void testConv1dBfpGradsIntoGroupedBfpStorageStraddlingRowsMatchReference(void) {
    static gaOperands_t ops[GA_MAX_CALLS];
    static gaResult_t r;
    gaCase_t c = kGaMixed;
    c.wgGroupSize = 4;
    c.bgGroupSize = 2;
    c.initWgE = 127 + 40;
    c.initBgE = 127 - 40;
    c.gm = 6;
    gaMixedOperands(ops, 4242u);
    gaRun(&c, ops, GA_MAX_CALLS, NULL, &r);
    TEST_ASSERT_TRUE(r.wSt.realigned > 0);
}

/* SR grads (the HAR template): the engine rounds by the grad's own mode,
 * drawing one uniform per element in element order from the op's ACC(0)
 * stream (the key the layer passes). Non-vacuous: HALF_AWAY grads differ. */
void testConv1dBfpGradsIntoSrBfpStorageDrawFromTheAccStream(void) {
    static gaOperands_t ops[GA_MAX_CALLS];
    static gaResult_t sr;
    static gaResult_t ha;
    gaMixedOperands(ops, 99u);
    rngKey_t key = rngKeyFromSeed(2027u);
    gaCase_t c = kGaMixed;
    c.grm = SR_HALF_AWAY;
    gaRun(&c, ops, 3, &key, &sr);
    gaRun(&kGaMixed, ops, 3, NULL, &ha);
    TEST_ASSERT_FALSE_MESSAGE(memcmp(sr.wCodes, ha.wCodes, sr.wN * sizeof(int32_t)) == 0,
                              "SR and HALF_AWAY weight grads agree: the SR test is vacuous");
}

/* The bias sum's guard is a pure-SUM guard (N 2^(m-1), not the product
 * bound N 2^(2m-2)): one loss group per code (every code its own segment).
 * Each channel's first code is a 1 at E = 0 (the row's top; a ZERO code
 * there would set nothing), the others sit 15-20 binades lower. With batch * outputLength = 10
 * codes the sum guard (-20) keeps every segment exact; the product guard
 * (-13) would round the lowest ones to a few bits -- coarser than the m16
 * grad's step. */
void testConv1dBfpBiasGradSegmentsFoldExactlyUnderTheSumGuard(void) {
    static gaOperands_t ops[2];
    static gaResult_t r;
    gaCase_t c = kGaMixed;
    c.gyGroupSize = 1;
    c.gm = 16;
    for (size_t j = 0; j < 2; j++) {
        gaFill(&ops[j], 515u + (uint32_t)j, 8, 80, 10, -2, 2, 40, 40, -20, -15);
        for (size_t oc = 0; oc < 4; oc++) {
            ops[j].gy[oc * 5] = 1; /* batch 0, outPos 0 of channel oc */
            ops[j].gyE[oc * 5] = 127;
        }
    }
    gaRun(&c, ops, 2, NULL, &r);
    TEST_ASSERT_EQUAL_size_t(0, r.bSt.rounded);
}

/* The raw exponent comes from the data, not from the rows' E_acc bounds. Two
 * output channels, per-row loss groups: channel 0's loss group is all zero
 * in the canonical zero state (stored exponent = bias, E = 0 -- what every
 * BFP pack writes for an all-zero group), channel 1's holds full-scale codes
 * 30 binades lower. By E_acc channel 0 would set the per-tensor raw exponent
 * and channel 1's sums would be re-gridded half away ~30 binades up, i.e. to
 * a few bits, coarser than the 8-bit grad step; from the data channel 1
 * carries the top and keeps every bit (no sum re-gridded). */
void testConv1dBfpWeightGradRawExponentFollowsTheDataNotTheBound(void) {
    gaCase_t c = {.batch = 1,
                  .cin = 1,
                  .length = 8,
                  .cout = 2,
                  .groups = 1,
                  .kernelSize = 3,
                  .stride = 1,
                  .dilation = 1,
                  .padding = 0,
                  .m = 8,
                  .xGroupSize = 0,
                  .gyGroupSize = 6, /* one loss group per output channel row */
                  .gm = 8,
                  .ge = 8,
                  .grm = HALF_AWAY,
                  .wgGroupSize = 0,
                  .bgGroupSize = 0,
                  .initWgE = 127,
                  .initBgE = 127};
    static gaOperands_t ops[1];
    static gaResult_t r;
    for (size_t i = 0; i < 8; i++) {
        ops[0].x[i] = 100 - (int32_t)(i * 23);
    }
    ops[0].xE[0] = 127 - 7;
    for (size_t t = 0; t < 6; t++) {
        ops[0].gy[t] = 0;                          /* channel 0: zero state */
        ops[0].gy[6 + t] = (int32_t)(t * 37) - 90; /* channel 1: full scale, low exponent */
    }
    ops[0].gyE[0] = 127;
    ops[0].gyE[1] = 127 - 30;
    gaRun(&c, ops, 1, NULL, &r);
    TEST_ASSERT_EQUAL_size_t(0, r.wSt.realigned);
    int32_t top = 0;
    for (size_t k = 0; k < 3; k++) {
        TEST_ASSERT_EQUAL_INT32(0, r.wCodes[k]);
        int32_t a = r.wCodes[3 + k] < 0 ? -r.wCodes[3 + k] : r.wCodes[3 + k];
        top = a > top ? a : top;
    }
    TEST_ASSERT_TRUE(top >= 64); /* channel 1 owns the grid: its top uses all 8 bits */
}

/* ---- Zero groups never set E_acc -------------------------------------------
 * An all-zero operand group (zero state: stored = bias, E = 0) next to live
 * codes 28 binades lower. The grads are m16 and start from zero, and every
 * exact sum fits 15 bits, so the stored grad equals the exact value iff the
 * kernel's raw kept every bit. */

static const gaCase_t kGaZg = {.batch = 1,
                               .cin = 1,
                               .length = 8,
                               .cout = 1,
                               .groups = 1,
                               .kernelSize = 3,
                               .stride = 1,
                               .dilation = 1,
                               .padding = 0,
                               .m = 8,
                               .xGroupSize = 4,
                               .gyGroupSize = 3,
                               .gm = 16,
                               .ge = 8,
                               .grm = HALF_AWAY,
                               .wgGroupSize = 0,
                               .bgGroupSize = 0,
                               .initWgE = 127,
                               .initBgE = 127};

static void zgAssertGradExact(int32_t code, uint8_t stored, int64_t exact, int exactE, size_t i) {
    TEST_ASSERT_TRUE(exact > -32768 && exact < 32768);
    assertBfpValueExact(code, (int)stored - 127, exact, exactE, i);
}

/* weightGrad: x [1, 1, 8] in groups of 4 (group 0 live at E = -6, group 1
 * all zero); loss [1, 1, 6] in groups of 3 (group 0 live at E = -28, group 1
 * all zero). Every product is at E = -34. */
void testConv1dBfpWeightGradZeroGroupsDoNotSetTheAccumulator(void) {
    static gaOperands_t ops[1];
    static gaResult_t r;
    static const int32_t x[8] = {7, -5, 3, -9, 0, 0, 0, 0};
    static const int32_t gy[6] = {113, -77, 91, 0, 0, 0};
    memcpy(ops[0].x, x, sizeof(x));
    memcpy(ops[0].gy, gy, sizeof(gy));
    ops[0].xE[0] = 127 - 6;
    ops[0].xE[1] = 127;
    ops[0].gyE[0] = 127 - 28;
    ops[0].gyE[1] = 127;
    gaRun(&kGaZg, ops, 1, NULL, &r);
    for (size_t k = 0; k < 3; k++) {
        int64_t exact = 0;
        for (size_t t = 0; t < 6; t++) {
            exact += (int64_t)gy[t] * x[t + k];
        }
        zgAssertGradExact(r.wCodes[k], r.wE[0], exact, -34, k);
    }
}

/* biasGrad: loss [2, 1, 4] in one group per batch row, row 0 all zero, row 1
 * live at E = -28. */
void testConv1dBfpBiasGradZeroGroupDoesNotSetTheAccumulator(void) {
    gaCase_t c = kGaZg;
    c.batch = 2;
    c.length = 6;
    c.xGroupSize = 0;
    c.gyGroupSize = 4;
    static gaOperands_t ops[1];
    static gaResult_t r;
    static const int32_t gy[8] = {0, 0, 0, 0, 113, -77, 91, -59};
    for (size_t i = 0; i < 12; i++) {
        ops[0].x[i] = (int32_t)(i % 5) - 2;
    }
    ops[0].xE[0] = 127;
    memcpy(ops[0].gy, gy, sizeof(gy));
    ops[0].gyE[0] = 127;
    ops[0].gyE[1] = 127 - 28;
    gaRun(&c, ops, 1, NULL, &r);
    zgAssertGradExact(r.bCodes[0], r.bE[0], 113 - 77 + 91 - 59, -28, 0);
}

/* Cancellation to the exact zero state: one product per grad element, codes
 * that fit the grad exactly, then the same micro-batch with the loss negated
 * -- every sum is exactly zero, so codes 0 and stored = bias. */
void testConv1dBfpGradsCancelToTheZeroState(void) {
    gaCase_t c = {.batch = 1,
                  .cin = 1,
                  .length = 1,
                  .cout = 2,
                  .groups = 1,
                  .kernelSize = 1,
                  .stride = 1,
                  .dilation = 1,
                  .padding = 0,
                  .m = 8,
                  .xGroupSize = 0,
                  .gyGroupSize = 0,
                  .gm = 8,
                  .ge = 8,
                  .grm = HALF_AWAY,
                  .wgGroupSize = 0,
                  .bgGroupSize = 0,
                  .initWgE = 127,
                  .initBgE = 127};
    static gaOperands_t ops[2];
    static gaResult_t r;
    ops[0].x[0] = 3;
    ops[0].xE[0] = 127 - 4;
    ops[0].gy[0] = 5;
    ops[0].gy[1] = -7;
    ops[0].gyE[0] = 127 - 9;
    ops[1] = ops[0];
    ops[1].gy[0] = -5;
    ops[1].gy[1] = 7;
    gaRun(&c, ops, 1, NULL, &r);
    /* {15, -21} * 2^-13: absmax 21 <= 127 * 2^(E + 13) first at E = -15 */
    TEST_ASSERT_EQUAL_INT32_ARRAY(((int32_t[]){60, -84}), r.wCodes, 2);
    TEST_ASSERT_EQUAL_UINT8(127 - 15, r.wE[0]);
    gaRun(&c, ops, 2, NULL, &r);
    TEST_ASSERT_EQUAL_INT32_ARRAY(((int32_t[]){0, 0}), r.wCodes, 2);
    TEST_ASSERT_EQUAL_UINT8(127, r.wE[0]);
    TEST_ASSERT_EQUAL_INT32_ARRAY(((int32_t[]){0, 0}), r.bCodes, 2);
    TEST_ASSERT_EQUAL_UINT8(127, r.bE[0]);
}

/* Exponent extremes, from fresh grads: m16 worst case (every code -2^15,
 * every product 2^30, the guard right-shifts) into an m16 grad, exact over
 * two calls; operands at the top of e = 8 (the grad saturates at the cap)
 * and at its floor (the grad flushes toward the smallest exponent). */
void testConv1dBfpGradsExponentExtremes(void) {
    gaCase_t c = {.batch = 2,
                  .cin = 2,
                  .length = 6,
                  .cout = 2,
                  .groups = 1,
                  .kernelSize = 3,
                  .stride = 1,
                  .dilation = 1,
                  .padding = 1,
                  .m = 16,
                  .xGroupSize = 0,
                  .gyGroupSize = 0,
                  .gm = 16,
                  .ge = 8,
                  .grm = HALF_AWAY,
                  .wgGroupSize = 0,
                  .bgGroupSize = 0,
                  .initWgE = 127,
                  .initBgE = 127};
    static gaOperands_t ops[2];
    static gaResult_t r;
    for (size_t i = 0; i < 24; i++) {
        ops[0].x[i] = -32768;
        ops[0].gy[i] = -32768;
    }
    ops[0].xE[0] = 127 - 4;
    ops[0].gyE[0] = 127 + 1;
    ops[1] = ops[0];
    gaRun(&c, ops, 2, NULL, &r);
    /* centre tap: 2 * 6 products of 2^30 * 2^-3 per call, two calls ->
     * 24 * 2^27 = 24576 * 2^17 at m16 (qMax 32767) */
    TEST_ASSERT_EQUAL_INT32(24576, r.wCodes[1]);
    TEST_ASSERT_EQUAL_UINT8(127 + 17, r.wE[0]);

    c.m = 8;
    c.gm = 8;
    for (size_t i = 0; i < 24; i++) {
        ops[0].x[i] = (int32_t)(i * 11 % 256) - 128;
        ops[0].gy[i] = 127 - (int32_t)(i * 5 % 256);
    }
    ops[0].xE[0] = 254;
    ops[0].gyE[0] = 250;
    gaRun(&c, ops, 1, NULL, &r);
    TEST_ASSERT_EQUAL_UINT8(254, r.wE[0]); /* capped: bias + 127 */
    ops[0].xE[0] = 1;
    ops[0].gyE[0] = 3;
    gaRun(&c, ops, 1, NULL, &r);
    TEST_ASSERT_EQUAL_UINT8(0, r.wE[0]); /* floored */
}

/* The fixed grid is a separate mode: a BFP grad under OUT_ACC_FIXED_SCALE
 * keeps the FLOAT32 raw (the float bridge) and the float fixed-grid engine
 * -- the result equals that engine fed the float reference. */
void testConv1dBfpWeightGradFixedScaleKeepsTheFloatBridge(void) {
    static gaOperands_t ops[GA_MAX_CALLS];
    gaMixedOperands(ops, 31u);
    const gaCase_t *c = &kGaMixed;
    kernel_t *kernel = reserveMemory(sizeof(kernel_t));
    initKernelExplicit(kernel, c->kernelSize, c->padding, c->dilation, c->stride);
    windowGeometry1d_t geom = windowGeometry1dCalc(c->length, kernel);
    size_t wDims[] = {c->cout, c->cin / c->groups, c->kernelSize};
    tensor_t *wParam = makeFloatTensor(wDims, 3, NULL);
    quantization_t *wq = quantizationInitBfpGrouped(8, 8, HALF_AWAY, 1, 0);
    requantizeTensorInPlace(wParam, wq);
    freeQuantization(wq);
    parameter_t *weights = parameterInit(wParam, gaGrad(wParam, 8, 8, HALF_AWAY, 0, 127));
    tensor_t *twin = gaGrad(wParam, 8, 8, HALF_AWAY, 0, 127);
    quantization_t *floatQ = quantizationInitFloat();
    layer_t *conv1d = buildBorrowedConv1dLayerGrouped(weights, NULL, kernel, c->groups, floatQ);
    conv1dConfig_t *cfg = conv1d->config->conv1d;
    cfg->weightGradMath = (arithmetic_t){.type = ARITH_BFP, .roundingMode = HALF_AWAY};
    cfg->weightGradAccMode = OUT_ACC_FIXED_SCALE;

    size_t xDims[] = {c->batch, c->cin, c->length};
    size_t gyDims[] = {c->batch, c->cout, geom.outputLength};
    tensor_t *x = buildBfpStoredTensor(3, xDims, ops[0].x, ops[0].xE, 8, 8, 10, 8);
    tensor_t *gy = buildBfpStoredTensor(3, gyDims, ops[0].gy, ops[0].gyE, 8, 8, 8, 5);
    conv1dCalcWeightGradsBfp(cfg, x, gy, NULL);

    bfpRefGeom_t G = {.batch = c->batch,
                      .cin = c->cin,
                      .length = c->length,
                      .cout = c->cout,
                      .groups = c->groups,
                      .kernelSize = c->kernelSize,
                      .stride = c->stride,
                      .dilation = c->dilation,
                      .padLeft = geom.padLeft,
                      .outLength = geom.outputLength};
    bfpRefOperand_t xRef = {ops[0].x, ops[0].xE, 8, 8, 8};
    bfpRefOperand_t gyRef = {ops[0].gy, ops[0].gyE, 5, 8, 8};
    float ref[24];
    (void)bfpRefConv1dWeightGrad(&G, &xRef, &gyRef, ref);
    accumulateFloatIntoBfpTensorFixedGrid(twin, ref, 24, NULL);
    int32_t got[24];
    int32_t want[24];
    uint8_t gotE[1];
    uint8_t wantE[1];
    gaReadGrad(weights->grad, got, gotE);
    gaReadGrad(twin, want, wantE);
    TEST_ASSERT_EQUAL_UINT8(wantE[0], gotE[0]);
    TEST_ASSERT_EQUAL_INT32_ARRAY(want, got, 24);

    freeTensor(twin);
    freeTensor(gy);
    freeTensor(x);
    freeConv1dLayer(conv1d);
    freeQuantization(floatQ);
}

/* Characterization of the SYM_BWD=1 HAR arm: integer dW/db/dx behind FLOAT32
 * wires. Twin layers from the same FLOAT32 values: (a) all-FLOAT32 reference;
 * (b) params requantized to packed SYM@8 per-tensor, all four math slots
 * {ARITH_SYM_INT32, HALF_AWAY}, outputQ = propLossQ = FLOAT32, FLOAT32 grad
 * storage (the NULL grad-storage knob default) and DYNAMIC_RESCALE acc modes
 * -- exactly what train_c_sym.c builds under SYM_BWD=1 SYM_WIRES=0. SAME
 * padding as the HAR convs. Bounds per tensor, relative to max|a|: dx 2^-5
 * (8-bit weights); dW/db 2^-9 (FLOAT32 operands staged as 12-bit SYM_INT32,
 * ODT_SYM_OPERAND_QMAXBITS). */
#define CHAR_CONV_CIN 8
#define CHAR_CONV_COUT 6
#define CHAR_CONV_K 5
#define CHAR_CONV_L 20

static void charConvFill(float *buf, size_t n, uint32_t seed, float amp) {
    uint32_t s = seed;
    for (size_t i = 0; i < n; i++) {
        s = s * 1664525u + 1013904223u;
        buf[i] = amp * ((float)(s >> 8) / 8388608.0f - 1.0f); /* [-amp, amp), off-grid */
    }
}

typedef struct charConvErr {
    float maxErr;
    float maxRef;
    bool anyDiff;
} charConvErr_t;

static charConvErr_t charConvCompare(const float *ref, const float *got, size_t n) {
    charConvErr_t e = {0.0f, 0.0f, false};
    for (size_t i = 0; i < n; i++) {
        e.maxErr = fmaxf(e.maxErr, fabsf(got[i] - ref[i]));
        e.maxRef = fmaxf(e.maxRef, fabsf(ref[i]));
        e.anyDiff = e.anyDiff || (got[i] != ref[i]);
    }
    return e;
}

static void charConvAssert(const char *name, charConvErr_t e, float relTol) {
    char msg[160];
    snprintf(msg, sizeof msg, "%s: maxErr=%.6g maxRef=%.6g rel=%.6g (tol %.6g)", name,
             (double)e.maxErr, (double)e.maxRef, (double)(e.maxErr / e.maxRef), (double)relTol);
    TEST_MESSAGE(msg);
    TEST_ASSERT_TRUE_MESSAGE(e.maxRef > 0.0f, msg);
    TEST_ASSERT_TRUE_MESSAGE(e.maxErr <= relTol * e.maxRef, msg);
    TEST_ASSERT_TRUE_MESSAGE(e.anyDiff, "(b) is bit-identical to (a): the comparison is vacuous");
}

typedef struct charConvTwin {
    layer_t *layer;
    parameter_t *weights;
    parameter_t *bias;
    tensor_t *propLoss;
} charConvTwin_t;

static charConvTwin_t charConvBuild(const float *w, const float *b, quantization_t *floatQ,
                                    bool symBwd) {
    charConvTwin_t t;
    size_t wDims[] = {CHAR_CONV_COUT, CHAR_CONV_CIN, CHAR_CONV_K};
    size_t bDims[] = {CHAR_CONV_COUT};
    tensor_t *wParam = makeFloatTensor(wDims, 3, w);
    tensor_t *wGrad = gradInitFloat(wParam, NULL);
    tensor_t *bParam = makeFloatTensor(bDims, 1, b);
    tensor_t *bGrad = gradInitFloat(bParam, NULL);
    if (symBwd) {
        quantization_t *sym8 = quantizationInitSym(8, HALF_AWAY);
        requantizeTensorInPlace(wParam, sym8);
        requantizeTensorInPlace(bParam, sym8);
        freeQuantization(sym8);
    }
    t.weights = parameterInit(wParam, wGrad);
    t.bias = parameterInit(bParam, bGrad);
    kernel_t *kernel = reserveMemory(sizeof(kernel_t)); /* freed by freeConv1dLayer */
    initKernel(kernel, CHAR_CONV_K, SAME, 1, 1);
    t.layer = buildBorrowedConv1dLayer(t.weights, t.bias, kernel, floatQ);
    if (symBwd) {
        conv1dConfig_t *cfg = t.layer->config->conv1d;
        const arithmetic_t sym = {ARITH_SYM_INT32, HALF_AWAY};
        cfg->forwardMath = sym;
        cfg->weightGradMath = sym;
        cfg->biasGradMath = sym;
        cfg->propLossMath = sym;
        cfg->weightGradAccMode = OUT_ACC_DYNAMIC_RESCALE;
        cfg->biasGradAccMode = OUT_ACC_DYNAMIC_RESCALE;
    }
    size_t xDims[] = {1, CHAR_CONV_CIN, CHAR_CONV_L};
    t.propLoss = makeFloatTensor(xDims, 3, NULL);
    return t;
}

void testConv1dBackwardSymInt32GradMathFloatWiresMatchesFloat(void) {
    float w[CHAR_CONV_COUT * CHAR_CONV_CIN * CHAR_CONV_K];
    float b[CHAR_CONV_COUT];
    float x[CHAR_CONV_CIN * CHAR_CONV_L];
    float g[CHAR_CONV_COUT * CHAR_CONV_L];
    const size_t nW = CHAR_CONV_COUT * CHAR_CONV_CIN * CHAR_CONV_K;
    charConvFill(w, nW, 21u, 0.3f);
    charConvFill(b, CHAR_CONV_COUT, 22u, 0.1f);
    charConvFill(x, CHAR_CONV_CIN * CHAR_CONV_L, 23u, 1.7f);
    charConvFill(g, CHAR_CONV_COUT * CHAR_CONV_L, 24u, 0.05f);

    quantization_t *floatQ = quantizationInitFloat();
    charConvTwin_t a = charConvBuild(w, b, floatQ, false);
    charConvTwin_t s = charConvBuild(w, b, floatQ, true);

    size_t xDims[] = {1, CHAR_CONV_CIN, CHAR_CONV_L};
    size_t gDims[] = {1, CHAR_CONV_COUT, CHAR_CONV_L};
    tensor_t *input = makeFloatTensor(xDims, 3, x);
    tensor_t *lossGrad = makeFloatTensor(gDims, 3, g);

    conv1dBackward(a.layer, input, lossGrad, a.propLoss, NULL);
    conv1dBackward(s.layer, input, lossGrad, s.propLoss, NULL);

    TEST_ASSERT_EQUAL_INT(SYM, s.weights->param->quantization->type);
    TEST_ASSERT_EQUAL_INT(FLOAT32, s.weights->grad->quantization->type);
    TEST_ASSERT_EQUAL_INT(FLOAT32, s.bias->grad->quantization->type);
    TEST_ASSERT_EQUAL_INT(FLOAT32, s.propLoss->quantization->type);

    charConvErr_t dx =
        charConvCompare((const float *)a.propLoss->data, (const float *)s.propLoss->data,
                        CHAR_CONV_CIN * CHAR_CONV_L);
    charConvErr_t dW = charConvCompare((const float *)a.weights->grad->data,
                                       (const float *)s.weights->grad->data, nW);
    charConvErr_t db = charConvCompare((const float *)a.bias->grad->data,
                                       (const float *)s.bias->grad->data, CHAR_CONV_COUT);

    freeConv1dLayer(a.layer);
    freeConv1dLayer(s.layer);
    freeTensor(a.propLoss);
    freeTensor(s.propLoss);
    freeTensor(input);
    freeTensor(lossGrad);
    freeQuantization(floatQ);

    charConvAssert("conv1d dx", dx, 1.0f / 32.0f);
    charConvAssert("conv1d dW", dW, 1.0f / 512.0f);
    charConvAssert("conv1d db", db, 1.0f / 512.0f);
}

/* Both grad accumulators re-fit their scale per add unless a caller opts the bias into
 * OUT_ACC_FIXED_SCALE: the hand-built config must match layerQuantInitUniform. */
void testConv1dConfigInitDefaultsBothGradAccModesToDynamicRescale() {
    size_t weightDims[] = {1, 1, 2};
    size_t biasDims[] = {1};
    tensor_t *w = makeFloatTensor(weightDims, 3, NULL);
    tensor_t *b = makeFloatTensor(biasDims, 1, NULL);
    kernel_t kernel;
    initKernel(&kernel, 2, VALID, 1, 1);
    conv1dConfig_t cfg;
    initConv1dConfigWithWeightsAndBias(&cfg, &kernel, parameterInit(w, gradInitFloat(w, NULL)),
                                       parameterInit(b, gradInitFloat(b, NULL)), 1, NULL, NULL,
                                       NULL, NULL);
    TEST_ASSERT_EQUAL_INT(OUT_ACC_DYNAMIC_RESCALE, cfg.weightGradAccMode);
    TEST_ASSERT_EQUAL_INT(OUT_ACC_DYNAMIC_RESCALE, cfg.biasGradAccMode);
    freeParameter(cfg.bias);
    freeParameter(cfg.weights);
}

int main() {
    UNITY_BEGIN();
    RUN_TEST(testConv1dConfigInitDefaultsBothGradAccModesToDynamicRescale);
    RUN_TEST(testConv1dWgGuardProvenSafeN511RunsExact);
    RUN_TEST(testConv1dWgGuardDiesAtFirstWrappingNFullScaleCodes);
    RUN_TEST(testConv1dWgGuardDiesOnNegativeOverflow);
    RUN_TEST(testConv1dWgGuardCountsTheBatchInN);
    RUN_TEST(testConv1dWgGuardCheckedPathStaysExactWhenValuesFit);
    RUN_TEST(testConv1dForwardMultiChannelWithBias);
    RUN_TEST(testConv1dForwardSingleChannelSingleBatch);
    RUN_TEST(testConv1dBackwardSingleChannelWithBias);
    RUN_TEST(testConv1dBackwardSamePaddingSymmetric);
    RUN_TEST(testConv1dForwardMultiBatch);
    RUN_TEST(testConv1dForwardGroupsDepthwise);
    RUN_TEST(testConv1dBackwardGroupsDepthwise);
    RUN_TEST(testConv1dForwardGroupsGrouped);
    RUN_TEST(testConv1dBackwardGroupsGrouped);
    RUN_TEST(testConv1dForwardStrideDilation);
    RUN_TEST(testConv1dForwardSamePaddingAsymmetric);
    RUN_TEST(testConv1dBackwardSamePaddingAsymmetric);
    RUN_TEST(testConv1dForwardSamePaddingWithGroups);
    RUN_TEST(testConv1dBackwardSamePaddingWithGroups);
    RUN_TEST(testConv1dForwardPointwise);
    RUN_TEST(testConv1dBackwardPointwise);
    RUN_TEST(testConv1dForwardExplicitPadding);
    RUN_TEST(testConv1dBackwardExplicitPadding);
    RUN_TEST(testConv1dBackwardValidStrideRemainderFloat);
    RUN_TEST(testConv1dBackwardValidStrideRemainderSym);
    RUN_TEST(testConv1dBackwardValidStrideRemainderBfp);
    RUN_TEST(testConv1dCausalDilation1MatchesTorch);
    RUN_TEST(testConv1dCausalDilation2MatchesTorch);
    RUN_TEST(testConv1dCausalDilation4MatchesTorch);
    RUN_TEST(testConv1dCausalStride2MatchesTorch);
    RUN_TEST(testConv1dForwardSymCausalStride2);
    RUN_TEST(testConv1dBackwardSymCausalStride2);
    RUN_TEST(testConv1dCausalBfpMatchesLeftPaddedValid);
    RUN_TEST(testConv1dCausalBfpStride2MatchesLeftPaddedValid);
    RUN_TEST(testConv1dForwardSymSingleChannelSingleBatch);
    RUN_TEST(testConv1dForwardSymSingleChannelWithBias);
    RUN_TEST(testConv1dForwardSymPointwise);
    RUN_TEST(testConv1dForwardSymExplicitPadding);
    RUN_TEST(testConv1dKernelSymScatterStrideDilation);
    RUN_TEST(testConv1dCalcWeightGradsSymGroupsGrouped);
    RUN_TEST(testConv1dCalcBiasGradsSymPointwise);
    RUN_TEST(testConv1dBackwardSymExplicitPadding);
    RUN_TEST(testConv1dBackwardSymGroupsGrouped);
    RUN_TEST(testConv1dBackwardSymStrideDilation);
    RUN_TEST(testConv1dWeightGradFloatRejectsBatchMismatch);
    RUN_TEST(testConv1dWeightGradFloatRejectsOutChannelMismatch);
    RUN_TEST(testConv1dForwardRejectsInputChannelMismatch);
    RUN_TEST(testConv1dFactoryFrozenElidesGrads);
    RUN_TEST(testConv1dFactoryDefaultAllocatesGrads);
    RUN_TEST(testConv1dBackwardFrozenTwinPropLossIdenticalGradsZero);
    RUN_TEST(testConv1dBackwardFrozenFactoryLayerRunsWithoutGradBuffers);
    RUN_TEST(testConv1dBackwardNullPropLossComputesGradsOnly);
    RUN_TEST(testConv1dForwardGroupedPerChannelMatchesGold);
    RUN_TEST(testConv1dForwardGroupedGeneralMatchesGold);
    RUN_TEST(testConv1dForwardGroupedEqualScalesBitIdenticalToScalar);
    RUN_TEST(testConv1dForwardGroupedPerChannelFloatPathAgreesWithinTolerance);
    RUN_TEST(testConv1dBackwardGroupedDxPerChannelMatchesGold);
    RUN_TEST(testConv1dBackwardGroupedDxGeneralMatchesGold);
    RUN_TEST(testConv1dBackwardGroupedDxEqualScalesBitIdenticalToScalar);
    RUN_TEST(testConv1dBackwardGroupedDxFloatPathAgreesWithinTolerance);
    RUN_TEST(testConv1dForwardGroupedSamePaddingMatchesGold);
    RUN_TEST(testConv1dForwardGroupedConvGroupsMatchesGold);
    RUN_TEST(testConv1dForwardGroupedAsymMatchesItsImageRangeGold);
    RUN_TEST(testConv1dBackwardGroupedAsymDxMatchesItsImageRangeGold);
    RUN_TEST(testConv1dForwardBfpNativeMatchesKernelGold);
    RUN_TEST(testConv1dForwardBfpPowerOfTwoBitIdenticalToGroupedSymLayer);
    RUN_TEST(testConv1dForwardBfpRejectsFloat32Weights);
    RUN_TEST(testConv1dBackwardBfpWeightGradMatchesGold);
    RUN_TEST(testConv1dBackwardBfpBiasGradMatchesGold);
    RUN_TEST(testConv1dBackwardBfpDxMatchesGold);
    RUN_TEST(testConv1dBackwardBfpWeightGradGroupedPaddedMatchesGold);
    RUN_TEST(testConv1dBackwardBfpWeightGradFullyClippedTapIsZero);
    RUN_TEST(testConv1dBackwardBfpDxPowerOfTwoBitIdenticalToGroupedSym);
    RUN_TEST(testConv1dBackwardBfpDxConvGroups2MatchesGold);
    RUN_TEST(testConv1dBackwardBfpWeightGradWorstCaseM16IsExact);
    RUN_TEST(testConv1dBackwardBfpWeightGradMixedExponentsMatchesReference);
    RUN_TEST(testConv1dBackwardBfpDxIntoBfpWireMatchesIntegerReference);
    RUN_TEST(testConv1dBackwardBfpDxWorstCaseM16IntoBfpWireIsExact);
    RUN_TEST(testConv1dBackwardBfpDxIntoBfpWireSrFollowsTheOpModeAndTheOutStream);
    RUN_TEST(testConv1dBfpGradsIntoBfpStorageMatchIntegerReferenceOverMicroBatches);
    RUN_TEST(testConv1dBfpGradsIntoGroupedBfpStorageStraddlingRowsMatchReference);
    RUN_TEST(testConv1dBfpGradsIntoSrBfpStorageDrawFromTheAccStream);
    RUN_TEST(testConv1dBfpBiasGradSegmentsFoldExactlyUnderTheSumGuard);
    RUN_TEST(testConv1dBfpWeightGradRawExponentFollowsTheDataNotTheBound);
    RUN_TEST(testConv1dBfpWeightGradZeroGroupsDoNotSetTheAccumulator);
    RUN_TEST(testConv1dBfpBiasGradZeroGroupDoesNotSetTheAccumulator);
    RUN_TEST(testConv1dBfpGradsCancelToTheZeroState);
    RUN_TEST(testConv1dBfpGradsExponentExtremes);
    RUN_TEST(testConv1dBfpWeightGradFixedScaleKeepsTheFloatBridge);
    RUN_TEST(testConv1dSrForwardIsAPureFunctionOfItsForwardOpKey);
    RUN_TEST(testConv1dInitConfigClearsOwnsQuantizations);
    RUN_TEST(testConv1dForwardFloatRejectsWrongOutputShape);
    RUN_TEST(testConv1dForwardSymRejectsWrongOutputShape);
    RUN_TEST(testConv1dBackwardFloatRejectsWrongPropLossShape);
    RUN_TEST(testConv1dBackwardBfpRejectsWrongPropLossShape);
    RUN_TEST(testConv1dBackwardFloatRejectsWrongLossShape);
    RUN_TEST(testConv1dBiasGradSymSumProofBoundary16Bit);
    RUN_TEST(testConv1dBiasGradSymSumWideWireExactThenAborts);
    RUN_TEST(testConv1dBackwardSymInt32GradMathFloatWiresMatchesFloat);
    return UNITY_END();
}
