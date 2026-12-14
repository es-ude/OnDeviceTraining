#define SOURCE_FILE "UNIT_TEST_LAYERNORM"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "Arithmetic.h"
#include "ArithmeticType.h"
#include "DyadicScale.h"
#include "Layer.h"
#include "LayerExec.h"
#include "LayerNorm.h"
#include "LayerNormApi.h"
#include "MemProfile.h"
#include "Quantization.h"
#include "QuantizationApi.h"
#include "Scratch.h"
#include "StackGrowth.h"
#include "StorageApi.h"
#include "SumErrorBound.h"
#include "Tensor.h"
#include "TensorApi.h"
#include "TensorConversion.h"
#include "TestScale.h"
#include "unity.h"

#include "DeathTest.h"
#include "KeyedDrawCheck.h"
#include "Rounding.h"
#include "expected_bfp_layernorm.h"
#include "expected_layernorm.h"
#include "expected_layernorm_sym.h"
#include "expected_layernorm_sym_bwd.h"

void setUp(void) {}
void tearDown(void) {}

/* Build a FLOAT32 tensor of the given rank with the given dims and (optional)
 * row-major data. Caller frees via freeTensor. */
static tensor_t *buildFloatTensorND(size_t numDims, const size_t *dimsIn, const float *vals) {
    size_t *dims = reserveMemory(numDims * sizeof(size_t));
    for (size_t i = 0; i < numDims; i++) {
        dims[i] = dimsIn[i];
    }
    size_t *order = reserveMemory(numDims * sizeof(size_t));
    setOrderOfDimsForNewTensor(numDims, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, dims, numDims, order);
    tensor_t *t = initTensor(shape, quantizationInitFloat(), NULL);
    if (vals != NULL) {
        tensorFillFromFloatBuffer(t, (float *)vals, calcNumberOfElementsByShape(shape));
    }
    return t;
}

/* Build a γ or β parameter_t of shape normalizedShape, filled from `vals`
 * (NULL → leave at calloc-zero). Grad is FLOAT32 zero. Caller frees via
 * freeParameter. */
static parameter_t *buildFloatParam(size_t numDims, const size_t *dimsIn, const float *vals) {
    tensor_t *p = buildFloatTensorND(numDims, dimsIn, vals);
    tensor_t *g = gradInitFloat(p, NULL);
    return parameterInit(p, g);
}

/* Build a SYM_INT32 (HALF_AWAY, qMaxBits=ODT_SYM_OPERAND_QMAXBITS=12) tensor; float vals are
 * quantized via tensorFillFromFloatBuffer -> convertFloatTensorToSymInt32Tensor (absmax -> scale,
 * round-clamp; absmax==0 -> scale 1.0). NULL vals -> zero mantissas, default scale 1.0. Caller
 * frees via freeTensor. */
static tensor_t *buildSymInt32TensorND(size_t numDims, const size_t *dimsIn, const float *vals) {
    size_t *dims = reserveMemory(numDims * sizeof(size_t));
    for (size_t i = 0; i < numDims; i++) {
        dims[i] = dimsIn[i];
    }
    size_t *order = reserveMemory(numDims * sizeof(size_t));
    setOrderOfDimsForNewTensor(numDims, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, dims, numDims, order);
    tensor_t *t = initTensor(shape, quantizationInitSymInt32(HALF_AWAY), NULL);
    if (vals != NULL) {
        tensorFillFromFloatBuffer(t, vals, calcNumberOfElementsByShape(shape));
    }
    return t;
}

/* SYM_INT32 parameter with SYM_INT32 grad (grads unused in forward-only tests). */
static parameter_t *buildSymParam(size_t numDims, const size_t *dimsIn, const float *vals) {
    tensor_t *p = buildSymInt32TensorND(numDims, dimsIn, vals);
    tensor_t *g = gradInitSymInt32(p, HALF_AWAY, NULL);
    return parameterInit(p, g);
}

static float symScaleOf(tensor_t *t) {
    return odtScaleToFloat(((symInt32QConfig_t *)t->quantization->qConfig)->scale);
}

void testCalcOutputShapeIsIdentity(void) {
    size_t inDims[] = {2, 3};
    tensor_t *in = buildFloatTensorND(2, inDims, NULL);

    size_t *odims = reserveMemory(2 * sizeof(size_t));
    size_t *oorder = reserveMemory(2 * sizeof(size_t));
    shape_t *outShape = reserveMemory(sizeof(shape_t));
    outShape->dimensions = odims;
    outShape->orderOfDimensions = oorder;
    outShape->numberOfDimensions = 0;

    layerNormConfig_t cfg = {.normalizedShape = (size_t[]){3}, .numNormDims = 1};
    layerConfig_t lcfg = {.layerNorm = &cfg};
    layer_t layer = {.type = LAYERNORM, .config = &lcfg};
    layerNormCalcOutputShape(&layer, in->shape, outShape);

    size_t nd = outShape->numberOfDimensions;
    size_t d0 = outShape->dimensions[0];
    size_t d1 = outShape->dimensions[1];

    freeReservedMemory(outShape);
    freeReservedMemory(oorder);
    freeReservedMemory(odims);
    freeTensor(in);

    TEST_ASSERT_EQUAL_UINT(2, nd);
    TEST_ASSERT_EQUAL_UINT(2, d0);
    TEST_ASSERT_EQUAL_UINT(3, d1);
}

/* Wrap a layerNormConfig in a stack layer_t. */
static layer_t makeLayerNormLayer(layerNormConfig_t *cfg, layerConfig_t *lcfg) {
    lcfg->layerNorm = cfg;
    layer_t layer = {.type = LAYERNORM, .config = lcfg};
    return layer;
}

/* Dequant-domain invariants (gamma=1, beta=0): per-group dequantized mean ~ 0,
 * per-group dequantized variance ~ var/(var+eps) (PyTorch eps behavior).
 * Affine-stable: with gamma=ones the dequantized values are unchanged by the
 * Task-3 affine stage (mantissa*2047 and scale/2047 cancel at int12, #227). */
void testSymForwardDequantInvariantsMultiGroup(void) {
    size_t dims[] = {2, 4};
    tensor_t *in =
        buildSymInt32TensorND(2, dims, (float[]){1.f, 2.f, 3.f, 4.f, 10.f, 20.f, 30.f, 40.f});
    tensor_t *out = buildSymInt32TensorND(2, dims, NULL);

    size_t ns[] = {4};
    parameter_t *gamma = buildSymParam(1, ns, (float[]){1.f, 1.f, 1.f, 1.f});
    parameter_t *beta = buildSymParam(1, ns, (float[]){0.f, 0.f, 0.f, 0.f});
    size_t *normShape = reserveMemory(sizeof(size_t));
    normShape[0] = 4;

    quantization_t *fq = quantizationInitSymInt32(HALF_AWAY);
    quantization_t *bq = quantizationInitFloat();
    layerNormConfig_t cfg;
    initLayerNormConfig(&cfg, gamma, beta, normShape, 1, 1e-5f, fq, bq);
    layerConfig_t lcfg;
    layer_t layer = makeLayerNormLayer(&cfg, &lcfg);

    layerNormForward(&layer, in, out, NULL);

    float scale = symScaleOf(out);
    int32_t *m = (int32_t *)out->data;
    float groupMean[2];
    float groupVar[2];
    for (size_t g = 0; g < 2; g++) {
        float mean = 0.f;
        for (size_t j = 0; j < 4; j++) {
            mean += (float)m[g * 4 + j] * scale;
        }
        mean /= 4.f;
        float var = 0.f;
        for (size_t j = 0; j < 4; j++) {
            float d = (float)m[g * 4 + j] * scale - mean;
            var += d * d;
        }
        groupMean[g] = mean;
        groupVar[g] = var / 4.f;
    }

    freeQuantization(bq);
    freeQuantization(fq);
    freeReservedMemory(normShape);
    freeParameter(beta);
    freeParameter(gamma);
    freeTensor(out);
    freeTensor(in);

    /* var/(var+eps): row0 1.25/(1.25+1e-5)=0.999992; row1 125/(125+1e-5)~1.0.
     * Tolerances absorb input quantization noise (s_x = 40/2047 ~ 1.95e-2 at
     * int12, #227; the scale-invariant dequant-domain mean/var still fit). */
    TEST_ASSERT_FLOAT_WITHIN(1e-3f, 0.f, groupMean[0]);
    TEST_ASSERT_FLOAT_WITHIN(1e-3f, 0.f, groupMean[1]);
    TEST_ASSERT_FLOAT_WITHIN(5e-3f, 0.999992f, groupVar[0]);
    TEST_ASSERT_FLOAT_WITHIN(5e-3f, 1.0f, groupVar[1]);
}

/* Derivation for testForwardFloatSingleGroup:
 *   input  = [1, 2, 3, 4]
 *   mean   = 2.5
 *   biased var = ((1-2.5)^2 + (2-2.5)^2 + (3-2.5)^2 + (4-2.5)^2) / 4 = 1.25
 *   invSigma = 1/sqrt(1.25 + 1e-5) ≈ 0.8944236
 *   n      = [-1.3416354, -0.4472118, +0.4472118, +1.3416354]
 *   gamma  = [2, 3, 4, 5],  beta = [1, -1, 0.5, 0]
 *   y      = gamma*n + beta = [-1.6832708, -2.3416354, +2.2888472, +6.7081771]
 */
void testForwardFloatSingleGroup(void) {
    size_t dims[] = {4};
    tensor_t *in = buildFloatTensorND(1, dims, (float[]){1.f, 2.f, 3.f, 4.f});
    tensor_t *out = buildFloatTensorND(1, dims, NULL);

    size_t ns[] = {4};
    parameter_t *gamma = buildFloatParam(1, ns, (float[]){2.f, 3.f, 4.f, 5.f});
    parameter_t *beta = buildFloatParam(1, ns, (float[]){1.f, -1.f, 0.5f, 0.f});
    size_t *normShape = reserveMemory(sizeof(size_t));
    normShape[0] = 4;

    quantization_t *fq = quantizationInitFloat();
    quantization_t *bq = quantizationInitFloat();
    layerNormConfig_t cfg;
    initLayerNormConfig(&cfg, gamma, beta, normShape, 1, 1e-5f, fq, bq);
    layerConfig_t lcfg;
    layer_t layer = makeLayerNormLayer(&cfg, &lcfg);

    layerFunctions[LAYERNORM].forward(&layer, in, out, NULL);

    float captured[4];
    for (size_t i = 0; i < 4; i++) {
        captured[i] = ((float *)out->data)[i];
    }

    freeQuantization(bq);
    freeQuantization(fq);
    freeReservedMemory(normShape);
    freeParameter(beta);
    freeParameter(gamma);
    freeTensor(out);
    freeTensor(in);

    float expected[] = {-1.6832708f, -2.3416354f, 2.2888472f, 6.7081771f};
    for (size_t i = 0; i < 4; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-4f, expected[i], captured[i]);
    }
}

/* Derivation for testForwardFloatMultiGroup:
 *   rank-2 [2,3], normalizedShape=[3], D=1 → G=2 rows.
 *   Row0=[0,1,2]: mu=1, var=2/3, sigma≈0.81652,
 *     n=[-1.22472, 0, +1.22472]; gamma=[1,2,3], beta=0
 *     → [-1.22472, 0, +3.67417]
 *   Row1=[10,10,10]: mu=10, var=0 → n=[0,0,0] → [0,0,0]
 *   Also exercises shared gamma across groups.
 */
void testForwardFloatMultiGroup(void) {
    size_t dims[] = {2, 3};
    tensor_t *in = buildFloatTensorND(2, dims, (float[]){0.f, 1.f, 2.f, 10.f, 10.f, 10.f});
    tensor_t *out = buildFloatTensorND(2, dims, NULL);

    size_t ns[] = {3};
    parameter_t *gamma = buildFloatParam(1, ns, (float[]){1.f, 2.f, 3.f});
    parameter_t *beta = buildFloatParam(1, ns, NULL);
    size_t *normShape = reserveMemory(sizeof(size_t));
    normShape[0] = 3;

    quantization_t *fq = quantizationInitFloat();
    quantization_t *bq = quantizationInitFloat();
    layerNormConfig_t cfg;
    initLayerNormConfig(&cfg, gamma, beta, normShape, 1, 1e-5f, fq, bq);
    layerConfig_t lcfg;
    layer_t layer = makeLayerNormLayer(&cfg, &lcfg);

    layerNormForward(&layer, in, out, NULL);

    float captured[6];
    for (size_t i = 0; i < 6; i++) {
        captured[i] = ((float *)out->data)[i];
    }

    freeQuantization(bq);
    freeQuantization(fq);
    freeReservedMemory(normShape);
    freeParameter(beta);
    freeParameter(gamma);
    freeTensor(out);
    freeTensor(in);

    float expected[] = {-1.22472f, 0.f, 3.67417f, 0.f, 0.f, 0.f};
    for (size_t i = 0; i < 6; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-3f, expected[i], captured[i]);
    }
}

void testForwardFloatTransposedInput(void) {
    /* Physical [3,2] buffer; after transpose logical shape is [2,3] with
     * logical row0=[0,1,2], row1=[10,10,10] (matches the multi-group test). */
    size_t pdims[] = {3, 2};
    tensor_t *in = buildFloatTensorND(2, pdims, (float[]){0.f, 10.f, 1.f, 10.f, 2.f, 10.f});
    transposeTensor(in, 0, 1); /* logical [2,3], physical unchanged */

    /* Output: same logical [2,3], same transposed layout, so dx/y scatter back
     * to matching physical offsets. */
    size_t pdimsOut[] = {3, 2};
    tensor_t *out = buildFloatTensorND(2, pdimsOut, NULL);
    transposeTensor(out, 0, 1);

    size_t ns[] = {3};
    parameter_t *gamma = buildFloatParam(1, ns, (float[]){1.f, 2.f, 3.f});
    parameter_t *beta = buildFloatParam(1, ns, NULL);
    size_t *normShape = reserveMemory(sizeof(size_t));
    normShape[0] = 3;

    quantization_t *fq = quantizationInitFloat();
    quantization_t *bq = quantizationInitFloat();
    layerNormConfig_t cfg;
    initLayerNormConfig(&cfg, gamma, beta, normShape, 1, 1e-5f, fq, bq);
    layerConfig_t lcfg;
    layer_t layer = makeLayerNormLayer(&cfg, &lcfg);

    layerNormForward(&layer, in, out, NULL);

    /* Read back logically via the same offset map the kernel used:
     * logical row0 -> [-1.22472, 0, 3.67417], row1 -> [0,0,0]. */
    float captured[6];
    float *od = (float *)out->data;
    /* physical offsets: logical (r,c) -> phys c*2 + r */
    captured[0] = od[0 * 2 + 0]; /* (0,0) */
    captured[1] = od[1 * 2 + 0]; /* (0,1) */
    captured[2] = od[2 * 2 + 0]; /* (0,2) */
    captured[3] = od[0 * 2 + 1]; /* (1,0) */
    captured[4] = od[1 * 2 + 1]; /* (1,1) */
    captured[5] = od[2 * 2 + 1]; /* (1,2) */

    freeQuantization(bq);
    freeQuantization(fq);
    freeReservedMemory(normShape);
    freeParameter(beta);
    freeParameter(gamma);
    freeTensor(out);
    freeTensor(in);

    float expected[] = {-1.22472f, 0.f, 3.67417f, 0.f, 0.f, 0.f};
    for (size_t i = 0; i < 6; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-3f, expected[i], captured[i]);
    }
}

/* x=[1,-1,1,-1]: mu=0, var=1, invSigma=1/sqrt(1+1e-5)=0.9999950, n=±0.9999950.
 * dy=[1,2,3,4]: dbeta=dy; dgamma=dy*n; dn=dy (gamma=1), meanDn=2.5,
 * meanDnN=-0.4999975, dx=invSigma*(dn-meanDn-n*meanDnN). */
void testBackwardFloatSingleGroup(void) {
    size_t dims[] = {4};
    tensor_t *fwdIn = buildFloatTensorND(1, dims, (float[]){1.f, -1.f, 1.f, -1.f});
    tensor_t *loss = buildFloatTensorND(1, dims, (float[]){1.f, 2.f, 3.f, 4.f});
    tensor_t *propLoss = buildFloatTensorND(1, dims, NULL);

    size_t ns[] = {4};
    parameter_t *gamma = buildFloatParam(1, ns, (float[]){1.f, 1.f, 1.f, 1.f});
    parameter_t *beta = buildFloatParam(1, ns, NULL); /* grads start at zero */
    size_t *normShape = reserveMemory(sizeof(size_t));
    normShape[0] = 4;

    quantization_t *fq = quantizationInitFloat();
    quantization_t *bq = quantizationInitFloat();
    layerNormConfig_t cfg;
    initLayerNormConfig(&cfg, gamma, beta, normShape, 1, 1e-5f, fq, bq);
    layerConfig_t lcfg;
    layer_t layer = makeLayerNormLayer(&cfg, &lcfg);

    layerFunctions[LAYERNORM].backward(&layer, fwdIn, loss, propLoss, NULL);

    float dx[4], dgamma[4], dbeta[4];
    for (size_t i = 0; i < 4; i++) {
        dx[i] = ((float *)propLoss->data)[i];
        dgamma[i] = ((float *)gamma->grad->data)[i];
        dbeta[i] = ((float *)beta->grad->data)[i];
    }

    freeQuantization(bq);
    freeQuantization(fq);
    freeReservedMemory(normShape);
    freeParameter(beta);
    freeParameter(gamma);
    freeTensor(propLoss);
    freeTensor(loss);
    freeTensor(fwdIn);

    float expDx[] = {-1.0f, -0.99999f, 0.99999f, 1.0f};
    float expDgamma[] = {0.999995f, -1.99999f, 2.999985f, -3.99998f};
    float expDbeta[] = {1.f, 2.f, 3.f, 4.f};
    for (size_t i = 0; i < 4; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-4f, expDx[i], dx[i]);
        TEST_ASSERT_FLOAT_WITHIN(1e-4f, expDgamma[i], dgamma[i]);
        TEST_ASSERT_FLOAT_WITHIN(1e-4f, expDbeta[i], dbeta[i]);
    }
}

/* Two groups, uniform dy: dbeta sums over groups ([2,2]); dgamma sums dy*n over
 * groups (N=2 saturation: n=[-0.999995,+0.999995] in both rows regardless of
 * the row values -> [-1.99999,+1.99999]).
 * dx = 0 exactly: uniform dy with gamma=1 makes dn constant per group, so
 * dn-meanDn = 0 and meanDnN = dn*mean(n) = 0 (holds for any N; LayerNorm
 * backward annihilates uniform upstream gradients). */
void testBackwardFloatMultiGroupAccumulatesGradients(void) {
    size_t dims[] = {2, 2};
    tensor_t *fwdIn = buildFloatTensorND(2, dims, (float[]){-1.f, 1.f, 2.f, 4.f});
    tensor_t *loss = buildFloatTensorND(2, dims, (float[]){1.f, 1.f, 1.f, 1.f});
    tensor_t *propLoss = buildFloatTensorND(2, dims, NULL);

    size_t ns[] = {2};
    parameter_t *gamma = buildFloatParam(1, ns, (float[]){1.f, 1.f});
    parameter_t *beta = buildFloatParam(1, ns, NULL);
    size_t *normShape = reserveMemory(sizeof(size_t));
    normShape[0] = 2;

    quantization_t *fq = quantizationInitFloat();
    quantization_t *bq = quantizationInitFloat();
    layerNormConfig_t cfg;
    initLayerNormConfig(&cfg, gamma, beta, normShape, 1, 1e-5f, fq, bq);
    layerConfig_t lcfg;
    layer_t layer = makeLayerNormLayer(&cfg, &lcfg);

    layerNormBackward(&layer, fwdIn, loss, propLoss, NULL);

    float dgamma[2], dbeta[2], dx[4];
    for (size_t i = 0; i < 2; i++) {
        dgamma[i] = ((float *)gamma->grad->data)[i];
        dbeta[i] = ((float *)beta->grad->data)[i];
    }
    for (size_t i = 0; i < 4; i++) {
        dx[i] = ((float *)propLoss->data)[i];
    }

    freeQuantization(bq);
    freeQuantization(fq);
    freeReservedMemory(normShape);
    freeParameter(beta);
    freeParameter(gamma);
    freeTensor(propLoss);
    freeTensor(loss);
    freeTensor(fwdIn);

    float expDgamma[] = {-1.99999f, 1.99999f};
    float expDbeta[] = {2.f, 2.f};
    for (size_t i = 0; i < 2; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-4f, expDgamma[i], dgamma[i]);
        TEST_ASSERT_FLOAT_WITHIN(1e-4f, expDbeta[i], dbeta[i]);
    }
    for (size_t i = 0; i < 4; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-4f, 0.f, dx[i]);
    }
}

/* KWT-like geometry: 9800 groups (batch x tokens) of 2 features. Every row is
 * x = {1, -1} (mean 0, variance 1 exact, so n = {invSigma, -invSigma}) with
 * dy = {0.1, -0.1}: dbeta[0] sums 9800 copies of 0.1 and dgamma[1] 9800 copies
 * of 0.1 * invSigma, the worst case for a running sum. */
#define LN_LONG_G 9800u
static float lnLongX[LN_LONG_G * 2];
static float lnLongDy[LN_LONG_G * 2];

void testBackwardFloatLongGroupAxisGradsStayWithinLogBound(void) {
    for (size_t g = 0; g < LN_LONG_G; g++) {
        lnLongX[2 * g] = 1.0f;
        lnLongX[2 * g + 1] = -1.0f;
        lnLongDy[2 * g] = 0.1f;
        lnLongDy[2 * g + 1] = -0.1f;
    }
    size_t dims[] = {LN_LONG_G, 2};
    tensor_t *fwdIn = buildFloatTensorND(2, dims, lnLongX);
    tensor_t *loss = buildFloatTensorND(2, dims, lnLongDy);
    size_t ns[] = {2};
    parameter_t *gamma = buildFloatParam(1, ns, (float[]){1.f, 1.f});
    parameter_t *beta = buildFloatParam(1, ns, NULL);
    size_t *normShape = reserveMemory(sizeof(size_t));
    normShape[0] = 2;
    quantization_t *fq = quantizationInitFloat();
    quantization_t *bq = quantizationInitFloat();
    layerNormConfig_t cfg;
    initLayerNormConfig(&cfg, gamma, beta, normShape, 1, 1e-5f, fq, bq);
    layerConfig_t lcfg;
    layer_t layer = makeLayerNormLayer(&cfg, &lcfg);

    layerNormBackward(&layer, fwdIn, loss, NULL, NULL);
    float dbeta0 = ((float *)beta->grad->data)[0];
    float dgamma1 = ((float *)gamma->grad->data)[1];

    freeQuantization(bq);
    freeQuantization(fq);
    freeReservedMemory(normShape);
    freeParameter(beta);
    freeParameter(gamma);
    freeTensor(loss);
    freeTensor(fwdIn);
    float invSigma = 1.0f / sqrtf(1.0f + 1e-5f);
    assertSumWithinLogBound((double)0.1f * LN_LONG_G, dbeta0, LN_LONG_G);
    assertSumWithinLogBound((double)(0.1f * invSigma) * LN_LONG_G, dgamma1, LN_LONG_G);
}

/* Divergent layouts: forwardInput is TRANSPOSED (physical [3,2] buffer
 * [0,1,1,3,2,8], logical [2,3] with (r,c) at buf[c*2+r]), while loss/propLoss
 * are natural [2,3]. Catches routing any offset through the wrong tensor map.
 * Logical fixture: x=[[0,1,2],[1,3,8]], dy=[[1,2,3],[-1,0.5,2]], gamma=[1,2,3],
 * beta=0, normalizedShape=[3], eps=1e-5.
 * Expected values derived one-off via PyTorch float64 autograd:
 *   uv run python -c "... F.layer_norm(x,[3],weight=g,bias=b,eps=1e-5);
 *                     y.backward(dy)"
 *   dx     = [0.4081717, -0.8164905, 0.4083187,
 *             -1.175824e-6, -3.919414e-7, 1.567765e-6]
 *   dgamma = [-0.2056869, -0.1698415, 6.391670]
 *   dbeta  = [0, 2.5, 5]  (= sum_g dy, exact) */
void testBackwardFloatDivergentLayouts(void) {
    size_t pdims[] = {3, 2};
    tensor_t *fwdIn = buildFloatTensorND(2, pdims, (float[]){0.f, 1.f, 1.f, 3.f, 2.f, 8.f});
    transposeTensor(fwdIn, 0, 1); /* logical [2,3], physical unchanged */

    size_t dims[] = {2, 3};
    tensor_t *loss = buildFloatTensorND(2, dims, (float[]){1.f, 2.f, 3.f, -1.f, 0.5f, 2.f});
    tensor_t *propLoss = buildFloatTensorND(2, dims, NULL);

    size_t ns[] = {3};
    parameter_t *gamma = buildFloatParam(1, ns, (float[]){1.f, 2.f, 3.f});
    parameter_t *beta = buildFloatParam(1, ns, NULL);
    size_t *normShape = reserveMemory(sizeof(size_t));
    normShape[0] = 3;

    quantization_t *fq = quantizationInitFloat();
    quantization_t *bq = quantizationInitFloat();
    layerNormConfig_t cfg;
    initLayerNormConfig(&cfg, gamma, beta, normShape, 1, 1e-5f, fq, bq);
    layerConfig_t lcfg;
    layer_t layer = makeLayerNormLayer(&cfg, &lcfg);

    layerNormBackward(&layer, fwdIn, loss, propLoss, NULL);

    float dx[6], dgamma[3], dbeta[3];
    for (size_t i = 0; i < 6; i++) {
        dx[i] = ((float *)propLoss->data)[i]; /* natural flat indices */
    }
    for (size_t i = 0; i < 3; i++) {
        dgamma[i] = ((float *)gamma->grad->data)[i];
        dbeta[i] = ((float *)beta->grad->data)[i];
    }

    freeQuantization(bq);
    freeQuantization(fq);
    freeReservedMemory(normShape);
    freeParameter(beta);
    freeParameter(gamma);
    freeTensor(propLoss);
    freeTensor(loss);
    freeTensor(fwdIn);

    float expDx[] = {0.4081717f,    -0.8164905f,   0.4083187f,
                     -1.175824e-6f, -3.919414e-7f, 1.567765e-6f};
    float expDgamma[] = {-0.2056869f, -0.1698415f, 6.391670f};
    float expDbeta[] = {0.f, 2.5f, 5.f};
    for (size_t i = 0; i < 6; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-4f, expDx[i], dx[i]);
    }
    for (size_t i = 0; i < 3; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-4f, expDgamma[i], dgamma[i]);
        TEST_ASSERT_FLOAT_WITHIN(1e-4f, expDbeta[i], dbeta[i]);
    }
}

/* Identity-order wires take flat offsets, permuted views the general index map; both must
 * feed the reductions the same terms in the same order, so the results are bit-identical.
 * G = 21 groups and N = 20 features both exceed the pairwise block (16), and the values
 * span 2^-6..2^6, so a changed summation order flips low bits. */
#define LN_PAR_B 3
#define LN_PAR_T 7
#define LN_PAR_N 20
#define LN_PAR_COUNT (LN_PAR_B * LN_PAR_T * LN_PAR_N)

static float lnParityValue(uint32_t *state) {
    *state = *state * 1664525u + 1013904223u;
    float unit = (float)(*state >> 8) / 16777216.0f - 0.5f;
    return ldexpf(unit, (int)((*state >> 4) % 13u) - 6);
}

/* Logical [3, 7, 20]; permuted = physical [20, 7, 3] with dims 0 and 2 swapped. */
static tensor_t *buildLnParityWire(bool permuted, const float *logicalVals) {
    size_t logicalDims[] = {LN_PAR_B, LN_PAR_T, LN_PAR_N};
    if (!permuted) {
        return buildFloatTensorND(3, logicalDims, logicalVals);
    }
    tensor_t *t = buildFloatTensorND(3, (size_t[]){LN_PAR_N, LN_PAR_T, LN_PAR_B}, NULL);
    transposeTensor(t, 0, 2);
    if (logicalVals != NULL) {
        float *d = (float *)t->data;
        for (size_t i = 0; i < LN_PAR_COUNT; i++) {
            size_t idx[3];
            calcIndicesByRawIndex(3, logicalDims, i, idx);
            d[calcElementIndexByIndices(3, t->shape->dimensions, idx,
                                        t->shape->orderOfDimensions)] = logicalVals[i];
        }
    }
    return t;
}

static void readLnParityWire(tensor_t *t, float *logicalOut) {
    size_t logicalDims[] = {LN_PAR_B, LN_PAR_T, LN_PAR_N};
    for (size_t i = 0; i < LN_PAR_COUNT; i++) {
        size_t idx[3];
        calcIndicesByRawIndex(3, logicalDims, i, idx);
        logicalOut[i] = ((float *)t->data)[calcElementIndexByIndices(3, t->shape->dimensions, idx,
                                                                     t->shape->orderOfDimensions)];
    }
}

static void runLnParity(bool permuted, const float *x, const float *dy, const float *gammaVals,
                        const float *betaVals, float *y, float *dx, float *dgamma, float *dbeta) {
    tensor_t *in = buildLnParityWire(permuted, x);
    tensor_t *out = buildLnParityWire(permuted, NULL);
    tensor_t *loss = buildLnParityWire(permuted, dy);
    tensor_t *propLoss = buildLnParityWire(permuted, NULL);
    size_t ns[] = {LN_PAR_N};
    parameter_t *gamma = buildFloatParam(1, ns, gammaVals);
    parameter_t *beta = buildFloatParam(1, ns, betaVals);
    size_t *normShape = reserveMemory(sizeof(size_t));
    normShape[0] = LN_PAR_N;
    quantization_t *fq = quantizationInitFloat();
    quantization_t *bq = quantizationInitFloat();
    layerNormConfig_t cfg;
    initLayerNormConfig(&cfg, gamma, beta, normShape, 1, 1e-5f, fq, bq);
    layerConfig_t lcfg;
    layer_t layer = makeLayerNormLayer(&cfg, &lcfg);

    layerNormForward(&layer, in, out, NULL);
    layerNormBackward(&layer, in, loss, propLoss, NULL);

    readLnParityWire(out, y);
    readLnParityWire(propLoss, dx);
    memcpy(dgamma, gamma->grad->data, LN_PAR_N * sizeof(float));
    memcpy(dbeta, beta->grad->data, LN_PAR_N * sizeof(float));

    freeQuantization(bq);
    freeQuantization(fq);
    freeReservedMemory(normShape);
    freeParameter(beta);
    freeParameter(gamma);
    freeTensor(propLoss);
    freeTensor(loss);
    freeTensor(out);
    freeTensor(in);
}

void testFloatIdentityOrderBitIdenticalToPermutedView(void) {
    static float x[LN_PAR_COUNT], dy[LN_PAR_COUNT];
    float gammaVals[LN_PAR_N], betaVals[LN_PAR_N];
    uint32_t state = 12345u;
    for (size_t i = 0; i < LN_PAR_COUNT; i++) {
        x[i] = lnParityValue(&state);
        dy[i] = lnParityValue(&state);
    }
    for (size_t j = 0; j < LN_PAR_N; j++) {
        gammaVals[j] = lnParityValue(&state);
        betaVals[j] = lnParityValue(&state);
    }

    static float yA[LN_PAR_COUNT], dxA[LN_PAR_COUNT], yB[LN_PAR_COUNT], dxB[LN_PAR_COUNT];
    float dgA[LN_PAR_N], dbA[LN_PAR_N], dgB[LN_PAR_N], dbB[LN_PAR_N];
    runLnParity(false, x, dy, gammaVals, betaVals, yA, dxA, dgA, dbA);
    runLnParity(true, x, dy, gammaVals, betaVals, yB, dxB, dgB, dbB);

    TEST_ASSERT_EQUAL_HEX32_ARRAY((uint32_t *)yB, (uint32_t *)yA, LN_PAR_COUNT);
    TEST_ASSERT_EQUAL_HEX32_ARRAY((uint32_t *)dxB, (uint32_t *)dxA, LN_PAR_COUNT);
    TEST_ASSERT_EQUAL_HEX32_ARRAY((uint32_t *)dgB, (uint32_t *)dgA, LN_PAR_N);
    TEST_ASSERT_EQUAL_HEX32_ARRAY((uint32_t *)dbB, (uint32_t *)dbA, LN_PAR_N);
}

/* #380 PR1 Task 6: a frozen twin's backward must skip the dgamma/dbeta
 * accumulate lines entirely (buffers stay all-zero) while still producing a
 * dx byte-identical to its trainable twin. Duplicates the
 * testBackwardFloatMultiGroupAccumulatesGradients fixture (dgamma/dbeta both
 * gold-verified nonzero) into two independent twins that differ only in
 * cfg.frozen -- forwardInput/loss are read-only in backward, so a single
 * shared instance of each is safe to reuse across both calls. */
void testBackwardFloatFrozenTwinDxIdenticalGradsZero(void) {
    size_t dims[] = {2, 2};
    tensor_t *fwdIn = buildFloatTensorND(2, dims, (float[]){-1.f, 1.f, 2.f, 4.f});
    tensor_t *loss = buildFloatTensorND(2, dims, (float[]){1.f, 1.f, 1.f, 1.f});
    tensor_t *propLossTrainable = buildFloatTensorND(2, dims, NULL);
    tensor_t *propLossFrozen = buildFloatTensorND(2, dims, NULL);

    size_t ns[] = {2};
    parameter_t *gammaA = buildFloatParam(1, ns, (float[]){1.f, 1.f});
    parameter_t *betaA = buildFloatParam(1, ns, NULL);
    parameter_t *gammaB = buildFloatParam(1, ns, (float[]){1.f, 1.f});
    parameter_t *betaB = buildFloatParam(1, ns, NULL);
    size_t *normShape = reserveMemory(sizeof(size_t));
    normShape[0] = 2;

    quantization_t *fq = quantizationInitFloat();
    quantization_t *bq = quantizationInitFloat();

    layerNormConfig_t cfgTrainable;
    initLayerNormConfig(&cfgTrainable, gammaA, betaA, normShape, 1, 1e-5f, fq, bq);
    layerConfig_t lcfgTrainable;
    layer_t layerTrainable = makeLayerNormLayer(&cfgTrainable, &lcfgTrainable);

    layerNormConfig_t cfgFrozen;
    initLayerNormConfig(&cfgFrozen, gammaB, betaB, normShape, 1, 1e-5f, fq, bq);
    cfgFrozen.frozen = true;
    layerConfig_t lcfgFrozen;
    layer_t layerFrozen = makeLayerNormLayer(&cfgFrozen, &lcfgFrozen);

    layerNormBackward(&layerTrainable, fwdIn, loss, propLossTrainable, NULL);
    layerNormBackward(&layerFrozen, fwdIn, loss, propLossFrozen, NULL);

    bool trainableGradNonzero = false;
    bool frozenGradAllZero = true;
    for (size_t i = 0; i < 2; i++) {
        if (((float *)gammaA->grad->data)[i] != 0.0f || ((float *)betaA->grad->data)[i] != 0.0f) {
            trainableGradNonzero = true;
        }
        if (((float *)gammaB->grad->data)[i] != 0.0f || ((float *)betaB->grad->data)[i] != 0.0f) {
            frozenGradAllZero = false;
        }
    }
    bool dxIdentical = memcmp(propLossTrainable->data, propLossFrozen->data,
                              calcNumberOfBytesForData(propLossTrainable->quantization, 4)) == 0;

    freeQuantization(bq);
    freeQuantization(fq);
    freeReservedMemory(normShape);
    freeParameter(betaB);
    freeParameter(gammaB);
    freeParameter(betaA);
    freeParameter(gammaA);
    freeTensor(propLossFrozen);
    freeTensor(propLossTrainable);
    freeTensor(loss);
    freeTensor(fwdIn);

    TEST_ASSERT_TRUE_MESSAGE(trainableGradNonzero,
                             "trainable twin dgamma/dbeta must be written (nonzero)");
    TEST_ASSERT_TRUE_MESSAGE(frozenGradAllZero,
                             "frozen twin dgamma/dbeta must stay untouched (all-zero)");
    TEST_ASSERT_TRUE_MESSAGE(dxIdentical, "dx must be byte-identical between twins");
}

void testFactoryBuildsGammaOnesBetaZerosAndForwards(void) {
    size_t normShape[] = {4};
    layerNormInit_t init = {.normalizedShape = normShape, .numNormDims = 1, .eps = 0.0f};

    quantization_t *fwdMath = quantizationInitFloat();
    quantization_t *bwdMath = quantizationInitFloat();
    quantization_t *wStore = quantizationInitFloat();
    quantization_t *bStore = quantizationInitFloat();
    layerQuant_t lq = {.forwardMath = arithmeticFromQuantization(fwdMath),
                       .propLossMath = arithmeticFromQuantization(bwdMath),
                       .outputQ = fwdMath,
                       .propLossQ = bwdMath,
                       .weightStorage = wStore,
                       .biasStorage = bStore};

    layer_t *layer = layerNormLayerInit(&init, &lq);

    bool typeOk = (layer->type == LAYERNORM);
    layerNormConfig_t *cfg = layer->config->layerNorm;
    /* eps==0 → factory substitutes default 1e-5 */
    float capturedEps = cfg->eps;
    /* gamma all ones, beta all zeros */
    float g0 = ((float *)cfg->gamma->param->data)[0];
    float g3 = ((float *)cfg->gamma->param->data)[3];
    float b0 = ((float *)cfg->beta->param->data)[0];
    bool gammaGradFloat = (cfg->gamma->grad->quantization->type == FLOAT32);
    bool betaGradFloat = (cfg->beta->grad->quantization->type == FLOAT32);
    bool fwdMapped = (cfg->outputQ == fwdMath);
    bool bwdMapped = (cfg->propLossQ == bwdMath);
    bool fwdMathOk = (cfg->forwardMath.type == ARITH_FLOAT32);
    bool propLossMathOk = (cfg->propLossMath.type == ARITH_FLOAT32);

    /* Forward: x=[1,-1,1,-1], gamma=1, beta=0 -> n ~ [+1,-1,+1,-1] (eps=1e-5). */
    size_t dims[] = {4};
    tensor_t *in = buildFloatTensorND(1, dims, (float[]){1.f, -1.f, 1.f, -1.f});
    tensor_t *out = buildFloatTensorND(1, dims, NULL);
    layerFunctions[LAYERNORM].forward(layer, in, out, NULL);
    float y0 = ((float *)out->data)[0];
    float y1 = ((float *)out->data)[1];

    freeTensor(out);
    freeTensor(in);
    freeLayerNormLayer(layer);
    freeQuantization(bStore);
    freeQuantization(wStore);
    freeQuantization(bwdMath);
    freeQuantization(fwdMath);

    TEST_ASSERT_TRUE(typeOk);
    TEST_ASSERT_FLOAT_WITHIN(1e-9f, 1e-5f, capturedEps);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, 1.f, g0);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, 1.f, g3);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, 0.f, b0);
    TEST_ASSERT_TRUE(gammaGradFloat);
    TEST_ASSERT_TRUE(betaGradFloat);
    TEST_ASSERT_TRUE(fwdMapped);
    TEST_ASSERT_TRUE(bwdMapped);
    TEST_ASSERT_TRUE(fwdMathOk);
    TEST_ASSERT_TRUE(propLossMathOk);
    TEST_ASSERT_FLOAT_WITHIN(1e-4f, 0.999995f, y0);
    TEST_ASSERT_FLOAT_WITHIN(1e-4f, -0.999995f, y1);
}

void testFactoryOwningDeepCopiesQuantizations(void) {
    size_t normShape[] = {3};
    layerNormInit_t init = {.normalizedShape = normShape, .numNormDims = 1, .eps = 1e-5f};

    quantization_t *fwdMath = quantizationInitFloat();
    quantization_t *bwdMath = quantizationInitFloat();
    quantization_t *wStore = quantizationInitFloat();
    quantization_t *bStore = quantizationInitFloat();
    layerQuant_t lq = {.forwardMath = arithmeticFromQuantization(fwdMath),
                       .propLossMath = arithmeticFromQuantization(bwdMath),
                       .outputQ = fwdMath,
                       .propLossQ = bwdMath,
                       .weightStorage = wStore,
                       .biasStorage = bStore};

    layer_t *layer = layerNormLayerInitOwning(&init, &lq);
    layerNormConfig_t *cfg = layer->config->layerNorm;

    /* Owning: outputQ/propLossQ are fresh allocations, NOT the caller's. */
    bool fwdIsCopy = (cfg->outputQ != fwdMath);
    bool bwdIsCopy = (cfg->propLossQ != bwdMath);
    bool fwdTypeOk = (cfg->outputQ->type == fwdMath->type);
    bool owns = cfg->ownsQuantizations;

    /* Caller drops its math quant configs IMMEDIATELY — the layer holds copies.
     * Storage quant is cloned into the param tensors via getQLike, so freeing the
     * caller's wStore/bStore here is also safe. */
    freeQuantization(bStore);
    freeQuantization(wStore);
    freeQuantization(bwdMath);
    freeQuantization(fwdMath);

    /* Now tear down the layer — frees gamma/beta + the OWNED forwardQ/backwardQ
     * copies. No double-free (the caller's originals are already gone and were
     * never aliased). */
    freeLayerNormLayer(layer);

    TEST_ASSERT_TRUE(fwdIsCopy);
    TEST_ASSERT_TRUE(bwdIsCopy);
    TEST_ASSERT_TRUE(fwdTypeOk);
    TEST_ASSERT_TRUE(owns);
}

void testFactoryBorrowingDoesNotFreeCallerQuantizations(void) {
    size_t normShape[] = {3};
    layerNormInit_t init = {.normalizedShape = normShape, .numNormDims = 1, .eps = 1e-5f};

    quantization_t *fwdMath = quantizationInitFloat();
    quantization_t *bwdMath = quantizationInitFloat();
    quantization_t *wStore = quantizationInitFloat();
    quantization_t *bStore = quantizationInitFloat();
    layerQuant_t lq = {.forwardMath = arithmeticFromQuantization(fwdMath),
                       .propLossMath = arithmeticFromQuantization(bwdMath),
                       .outputQ = fwdMath,
                       .propLossQ = bwdMath,
                       .weightStorage = wStore,
                       .biasStorage = bStore};

    layer_t *layer = layerNormLayerInit(&init, &lq);
    layerNormConfig_t *cfg = layer->config->layerNorm;

    /* Borrowing: verbatim pointers, no ownership. */
    bool fwdVerbatim = (cfg->outputQ == fwdMath);
    bool bwdVerbatim = (cfg->propLossQ == bwdMath);
    bool owns = cfg->ownsQuantizations;

    /* Free the layer FIRST — it must NOT touch the borrowed math quantizations. */
    freeLayerNormLayer(layer);

    /* Caller frees its own quant configs AFTER. If freeLayerNormLayer had freed
     * outputQ/propLossQ, these would be double-frees (ASan/valgrind catch them). */
    freeQuantization(bStore);
    freeQuantization(wStore);
    freeQuantization(bwdMath);
    freeQuantization(fwdMath);

    TEST_ASSERT_TRUE(fwdVerbatim);
    TEST_ASSERT_TRUE(bwdVerbatim);
    TEST_ASSERT_FALSE(owns);
}

void testFactoryRank2NormShapeAndExplicitEps(void) {
    size_t normShape[] = {2, 3};
    layerNormInit_t init = {.normalizedShape = normShape, .numNormDims = 2, .eps = 0.1f};

    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq = {.forwardMath = arithmeticFromQuantization(q),
                       .propLossMath = arithmeticFromQuantization(q),
                       .outputQ = q,
                       .propLossQ = q,
                       .weightStorage = q,
                       .biasStorage = q};

    layer_t *layer = layerNormLayerInit(&init, &lq);
    layerNormConfig_t *cfg = layer->config->layerNorm;

    size_t numNormDims = cfg->numNormDims;
    float capturedEps = cfg->eps;
    size_t ns0 = cfg->normalizedShape[0];
    size_t ns1 = cfg->normalizedShape[1];
    size_t gammaCount = calcNumberOfElementsByTensor(cfg->gamma->param);

    freeLayerNormLayer(layer);
    freeQuantization(q);

    TEST_ASSERT_EQUAL_UINT(2, numNormDims);
    TEST_ASSERT_FLOAT_WITHIN(1e-9f, 0.1f, capturedEps);
    TEST_ASSERT_EQUAL_UINT(2, ns0);
    TEST_ASSERT_EQUAL_UINT(3, ns1);
    TEST_ASSERT_EQUAL_UINT(6, gammaCount);
}

/* Run forward with explicit gamma/beta gold arrays and compare to expected y. */
static void runGoldForward(size_t numDims, const size_t *dims, const float *xVals,
                           size_t numNormDims, const size_t *normShapeIn, const float *gammaVals,
                           const float *betaVals, const float *expectedY, size_t count) {
    TEST_ASSERT_TRUE_MESSAGE(count > 0 && count <= 64, "fixture exceeds capture buffer");
    tensor_t *in = buildFloatTensorND(numDims, dims, xVals);
    tensor_t *out = buildFloatTensorND(numDims, dims, NULL);
    parameter_t *gamma = buildFloatParam(numNormDims, normShapeIn, gammaVals);
    parameter_t *beta = buildFloatParam(numNormDims, normShapeIn, betaVals);
    size_t *normShape = reserveMemory(numNormDims * sizeof(size_t));
    for (size_t i = 0; i < numNormDims; i++) {
        normShape[i] = normShapeIn[i];
    }
    quantization_t *fq = quantizationInitFloat();
    quantization_t *bq = quantizationInitFloat();
    layerNormConfig_t cfg;
    initLayerNormConfig(&cfg, gamma, beta, normShape, numNormDims, 1e-5f, fq, bq);
    layerConfig_t lcfg;
    layer_t layer = makeLayerNormLayer(&cfg, &lcfg);

    layerNormForward(&layer, in, out, NULL);

    float captured[64];
    for (size_t i = 0; i < count; i++) {
        captured[i] = ((float *)out->data)[i];
    }

    freeQuantization(bq);
    freeQuantization(fq);
    freeReservedMemory(normShape);
    freeParameter(beta);
    freeParameter(gamma);
    freeTensor(out);
    freeTensor(in);

    for (size_t i = 0; i < count; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-4f, expectedY[i], captured[i]);
    }
}

/* Run backward with gold gamma/beta + gold lossGrad; compare dx, dgamma, dbeta. */
static void runGoldBackward(size_t numDims, const size_t *dims, const float *xVals,
                            size_t numNormDims, const size_t *normShapeIn, const float *gammaVals,
                            const float *betaVals, const float *lossGradVals, const float *expDx,
                            const float *expDgamma, const float *expDbeta, size_t count,
                            size_t normCount) {
    TEST_ASSERT_TRUE_MESSAGE(count > 0 && count <= 64, "fixture exceeds capture buffer");
    TEST_ASSERT_TRUE_MESSAGE(normCount > 0 && normCount <= 64, "fixture exceeds capture buffer");
    tensor_t *fwdIn = buildFloatTensorND(numDims, dims, xVals);
    tensor_t *loss = buildFloatTensorND(numDims, dims, lossGradVals);
    tensor_t *propLoss = buildFloatTensorND(numDims, dims, NULL);
    parameter_t *gamma = buildFloatParam(numNormDims, normShapeIn, gammaVals);
    parameter_t *beta = buildFloatParam(numNormDims, normShapeIn, betaVals);
    size_t *normShape = reserveMemory(numNormDims * sizeof(size_t));
    for (size_t i = 0; i < numNormDims; i++) {
        normShape[i] = normShapeIn[i];
    }
    quantization_t *fq = quantizationInitFloat();
    quantization_t *bq = quantizationInitFloat();
    layerNormConfig_t cfg;
    initLayerNormConfig(&cfg, gamma, beta, normShape, numNormDims, 1e-5f, fq, bq);
    layerConfig_t lcfg;
    layer_t layer = makeLayerNormLayer(&cfg, &lcfg);

    layerNormBackward(&layer, fwdIn, loss, propLoss, NULL);

    float dx[64], dg[64], db[64];
    for (size_t i = 0; i < count; i++) {
        dx[i] = ((float *)propLoss->data)[i];
    }
    for (size_t i = 0; i < normCount; i++) {
        dg[i] = ((float *)gamma->grad->data)[i];
        db[i] = ((float *)beta->grad->data)[i];
    }

    freeQuantization(bq);
    freeQuantization(fq);
    freeReservedMemory(normShape);
    freeParameter(beta);
    freeParameter(gamma);
    freeTensor(propLoss);
    freeTensor(loss);
    freeTensor(fwdIn);

    for (size_t i = 0; i < count; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-4f, expDx[i], dx[i]);
    }
    for (size_t i = 0; i < normCount; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-4f, expDgamma[i], dg[i]);
        TEST_ASSERT_FLOAT_WITHIN(1e-4f, expDbeta[i], db[i]);
    }
}

/* SYM gold runner: forward over generated fixtures, then assert
 * (a) mantissas within +-mantissaTol of the float64 emulation (float32 stats
 *     noise can flip a rounding boundary; tol = 2*max|gamma_q|+1),
 * (b) output scale within scaleRelTol relative of the emulated s_y,
 * (c) dequantized output within dequantTol of F.layer_norm on the same
 *     dequantized inputs,
 * (d) for gamma=1/beta=0 fixtures: dequant within 3e-5 of PyTorch xhat (the
 *     spec-verified tolerance; generator guarantees absmax(xhat) <= 1.9), and
 * (e) per-group dequant variance within 5e-3 of var/(var+eps).
 *
 * PR1b.2 (Task 3): expMantissas/expScale/mantissaTol are now the RESTORED
 * (post-executeOp-OUT_WRITE) values, not the affine stage's raw producer
 * output — LayerNorm's SYM forward is an accumulator-range producer (same
 * class as Linear/Conv1d's matmul, Finding A), so the funnel's mandatory
 * SYM->SYM diagonal requant (requantSymInt32Tensor) now restores width at the
 * producer instead of leaving it to a downstream Quantization layer. scaleTol
 * widens beyond the old fixed 1e-4f: the restored scale is itself derived
 * from an absmax over the (float32, C-vs-Python-noisy) mantissas, so it
 * inherits the SAME per-element rounding-boundary noise the mantissas do,
 * unlike the old raw sY (a direct product of two independently-computed
 * scales, insensitive to mantissa noise). See
 * generate_expected_layernorm_sym.py's `_restore_tolerances` for the
 * empirical (perturbation-based) derivation of both. */
static void runSymGoldForward(size_t numDims, const size_t *dims, size_t numNormDims,
                              const size_t *normShapeIn, const float *xVals, const float *gammaVals,
                              const float *betaVals, const int32_t *expMantissas, float expScale,
                              int32_t mantissaTol, const float *expDequant, float dequantTol,
                              float scaleRelTol, const float *expXhat,
                              const float *expGroupVarRatio, size_t groups, size_t count) {
    TEST_ASSERT_TRUE_MESSAGE(count > 0 && count <= 64, "fixture exceeds capture buffer");
    size_t normCount = count / groups;

    tensor_t *in = buildSymInt32TensorND(numDims, dims, xVals);
    tensor_t *out = buildSymInt32TensorND(numDims, dims, NULL);
    parameter_t *gamma = buildSymParam(numNormDims, normShapeIn, gammaVals);
    parameter_t *beta = buildSymParam(numNormDims, normShapeIn, betaVals);
    size_t *normShape = reserveMemory(numNormDims * sizeof(size_t));
    for (size_t i = 0; i < numNormDims; i++) {
        normShape[i] = normShapeIn[i];
    }
    quantization_t *fq = quantizationInitSymInt32(HALF_AWAY);
    quantization_t *bq = quantizationInitFloat();
    layerNormConfig_t cfg;
    initLayerNormConfig(&cfg, gamma, beta, normShape, numNormDims, 1e-5f, fq, bq);
    layerConfig_t lcfg;
    layer_t layer = makeLayerNormLayer(&cfg, &lcfg);

    layerNormForward(&layer, in, out, NULL);

    int32_t m[64];
    for (size_t i = 0; i < count; i++) {
        m[i] = ((int32_t *)out->data)[i];
    }
    float scale = symScaleOf(out);

    freeQuantization(bq);
    freeQuantization(fq);
    freeReservedMemory(normShape);
    freeParameter(beta);
    freeParameter(gamma);
    freeTensor(out);
    freeTensor(in);

    for (size_t i = 0; i < count; i++) {
        TEST_ASSERT_INT_WITHIN(mantissaTol, expMantissas[i], m[i]);
    }
    TEST_ASSERT_FLOAT_WITHIN(expScale * scaleRelTol, expScale, scale);
    for (size_t i = 0; i < count; i++) {
        float deq = (float)m[i] * scale;
        TEST_ASSERT_FLOAT_WITHIN(dequantTol, expDequant[i], deq);
        if (expXhat != NULL) {
            /* int12 operands (#227): normalized-output LSB is s_norm <= 1.9/2047
             * (parity fixtures cap absmax(xhat) <= 1.9), so the dequant tracks
             * xhat to s_norm/2 <= 4.64e-4. Was 3e-5f under int16 (1.9/65534). */
            TEST_ASSERT_FLOAT_WITHIN(5e-4f, expXhat[i], deq);
        }
    }
    if (expGroupVarRatio != NULL) {
        for (size_t g = 0; g < groups; g++) {
            float mean = 0.f;
            for (size_t j = 0; j < normCount; j++) {
                mean += (float)m[g * normCount + j] * scale;
            }
            mean /= (float)normCount;
            float var = 0.f;
            for (size_t j = 0; j < normCount; j++) {
                float d = (float)m[g * normCount + j] * scale - mean;
                var += d * d;
            }
            var /= (float)normCount;
            TEST_ASSERT_FLOAT_WITHIN(5e-3f, expGroupVarRatio[g], var);
        }
    }
}

/* SYM backward gold runner: hand-built layer with backwardQ = SYM_INT32, fresh
 * (zero, scale-1.0) grads, backward through the vtable. Asserts:
 * (a) dgamma/dbeta grad mantissas within gradMantissaTol of the float64
 *     emulation (quantize-increment + addSymInt32TensorsInplace),
 * (b) grad scales within 1e-4 relative of the emulated scales,
 * (c) dequantized grads within gradDequantTol of float64 torch-autograd,
 * (d) when expDx != NULL: dx mantissas/scale/dequant likewise (dequant asserts
 *     are the scale-blindness catchers: a dropped s_dy/s_gamma/s_x leaves
 *     mantissas IDENTICAL and shows up only in the scale).
 * Fixtures are contiguous default-order: physical offset == g*N + j. */
static void runSymGoldBackward(
    size_t numDims, const size_t *dims, size_t numNormDims, const size_t *normShapeIn,
    const float *xVals, const float *gammaVals, const float *lossGradVals, const int32_t *expDx,
    float expDxScale, int32_t dxMantissaTol, const float *expDxDequant, float dxDequantTol,
    const int32_t *expDgamma, float expDgammaScale, const int32_t *expDbeta, float expDbetaScale,
    int32_t gradMantissaTol, const float *expDgammaDequant, const float *expDbetaDequant,
    float gradDequantTol, size_t count, size_t normCount) {
    TEST_ASSERT_TRUE_MESSAGE(count > 0 && count <= 64, "fixture exceeds capture buffer");
    TEST_ASSERT_TRUE_MESSAGE(normCount > 0 && normCount <= 64, "fixture exceeds capture buffer");

    tensor_t *fwdIn = buildSymInt32TensorND(numDims, dims, xVals);
    tensor_t *loss = buildSymInt32TensorND(numDims, dims, lossGradVals);
    tensor_t *propLoss = buildSymInt32TensorND(numDims, dims, NULL);
    parameter_t *gamma = buildSymParam(numNormDims, normShapeIn, gammaVals);
    parameter_t *beta = buildSymParam(numNormDims, normShapeIn, NULL); /* zeros; unused in bwd */
    size_t *normShape = reserveMemory(numNormDims * sizeof(size_t));
    for (size_t i = 0; i < numNormDims; i++) {
        normShape[i] = normShapeIn[i];
    }
    quantization_t *fq = quantizationInitSymInt32(HALF_AWAY);
    quantization_t *bq = quantizationInitSymInt32(HALF_AWAY);
    layerNormConfig_t cfg;
    initLayerNormConfig(&cfg, gamma, beta, normShape, numNormDims, 1e-5f, fq, bq);
    layerConfig_t lcfg;
    layer_t layer = makeLayerNormLayer(&cfg, &lcfg);

    layerFunctions[LAYERNORM].backward(&layer, fwdIn, loss, propLoss, NULL);

    int32_t dgm[64], dbm[64], dxm[64];
    for (size_t i = 0; i < normCount; i++) {
        dgm[i] = ((int32_t *)gamma->grad->data)[i];
        dbm[i] = ((int32_t *)beta->grad->data)[i];
    }
    for (size_t i = 0; i < count; i++) {
        dxm[i] = ((int32_t *)propLoss->data)[i];
    }
    float dgScale = symScaleOf(gamma->grad);
    float dbScale = symScaleOf(beta->grad);
    float dxScale = symScaleOf(propLoss);

    freeQuantization(bq);
    freeQuantization(fq);
    freeReservedMemory(normShape);
    freeParameter(beta);
    freeParameter(gamma);
    freeTensor(propLoss);
    freeTensor(loss);
    freeTensor(fwdIn);

    for (size_t i = 0; i < normCount; i++) {
        TEST_ASSERT_INT_WITHIN(gradMantissaTol, expDgamma[i], dgm[i]);
        TEST_ASSERT_INT_WITHIN(gradMantissaTol, expDbeta[i], dbm[i]);
    }
    TEST_ASSERT_FLOAT_WITHIN(expDgammaScale * 1e-4f, expDgammaScale, dgScale);
    TEST_ASSERT_FLOAT_WITHIN(expDbetaScale * 1e-4f, expDbetaScale, dbScale);
    for (size_t i = 0; i < normCount; i++) {
        TEST_ASSERT_FLOAT_WITHIN(gradDequantTol, expDgammaDequant[i], (float)dgm[i] * dgScale);
        TEST_ASSERT_FLOAT_WITHIN(gradDequantTol, expDbetaDequant[i], (float)dbm[i] * dbScale);
    }
    if (expDx != NULL) {
        for (size_t i = 0; i < count; i++) {
            TEST_ASSERT_INT_WITHIN(dxMantissaTol, expDx[i], dxm[i]);
        }
        TEST_ASSERT_FLOAT_WITHIN(expDxScale * 1e-4f, expDxScale, dxScale);
        for (size_t i = 0; i < count; i++) {
            TEST_ASSERT_FLOAT_WITHIN(dxDequantTol, expDxDequant[i], (float)dxm[i] * dxScale);
        }
    }
}

void testSymBackwardGoldMultiGroup(void) {
    size_t dims[] = {3, 4};
    size_t ns[] = {4};
    runSymGoldBackward(
        2, dims, 1, ns, input_layerNormSymBwd_bwdBase, gamma_layerNormSymBwd_bwdBase,
        lossGrad_layerNormSymBwd_bwdBase, expectedDx_layerNormSymBwd_bwdBase,
        expectedDxScale_layerNormSymBwd_bwdBase, dxMantissaTol_layerNormSymBwd_bwdBase,
        expectedDxDequant_layerNormSymBwd_bwdBase, dxDequantTol_layerNormSymBwd_bwdBase,
        expectedDgamma_layerNormSymBwd_bwdBase, expectedDgammaScale_layerNormSymBwd_bwdBase,
        expectedDbeta_layerNormSymBwd_bwdBase, expectedDbetaScale_layerNormSymBwd_bwdBase,
        gradMantissaTol_layerNormSymBwd_bwdBase, expectedDgammaDequant_layerNormSymBwd_bwdBase,
        expectedDbetaDequant_layerNormSymBwd_bwdBase, gradDequantTol_layerNormSymBwd_bwdBase, 12,
        4);
}

/* #380 PR1 Task 6: SYM twin of the frozen-backward guard. Duplicates the
 * testSymBackwardGoldMultiGroup fixture (dgamma/dbeta gold-verified nonzero,
 * scales ~7e-5/8e-5) into two independent twins differing only in
 * cfg.frozen. Pass B (dx requant + propLoss scale refresh) stays
 * unconditional per spec, so dx mantissas AND the refreshed propLoss scale
 * must be IDENTICAL between twins; the frozen twin's dgamma/dbeta must stay
 * at their fresh zero-mantissa/scale-1.0 init (the emission block never runs). */
void testSymBackwardFrozenTwinDxIdenticalGradsUntouched(void) {
    size_t dims[] = {3, 4};
    size_t ns[] = {4};
    tensor_t *fwdIn = buildSymInt32TensorND(2, dims, input_layerNormSymBwd_bwdBase);
    tensor_t *loss = buildSymInt32TensorND(2, dims, lossGrad_layerNormSymBwd_bwdBase);
    tensor_t *propLossTrainable = buildSymInt32TensorND(2, dims, NULL);
    tensor_t *propLossFrozen = buildSymInt32TensorND(2, dims, NULL);

    parameter_t *gammaA = buildSymParam(1, ns, gamma_layerNormSymBwd_bwdBase);
    parameter_t *betaA = buildSymParam(1, ns, NULL);
    parameter_t *gammaB = buildSymParam(1, ns, gamma_layerNormSymBwd_bwdBase);
    parameter_t *betaB = buildSymParam(1, ns, NULL);
    size_t *normShape = reserveMemory(sizeof(size_t));
    normShape[0] = 4;

    quantization_t *fq = quantizationInitSymInt32(HALF_AWAY);
    quantization_t *bq = quantizationInitSymInt32(HALF_AWAY);

    layerNormConfig_t cfgTrainable;
    initLayerNormConfig(&cfgTrainable, gammaA, betaA, normShape, 1, 1e-5f, fq, bq);
    layerConfig_t lcfgTrainable;
    layer_t layerTrainable = makeLayerNormLayer(&cfgTrainable, &lcfgTrainable);

    layerNormConfig_t cfgFrozen;
    initLayerNormConfig(&cfgFrozen, gammaB, betaB, normShape, 1, 1e-5f, fq, bq);
    cfgFrozen.frozen = true;
    layerConfig_t lcfgFrozen;
    layer_t layerFrozen = makeLayerNormLayer(&cfgFrozen, &lcfgFrozen);

    layerNormBackward(&layerTrainable, fwdIn, loss, propLossTrainable, NULL);
    layerNormBackward(&layerFrozen, fwdIn, loss, propLossFrozen, NULL);

    int32_t dxTrainable[12], dxFrozen[12];
    for (size_t i = 0; i < 12; i++) {
        dxTrainable[i] = ((int32_t *)propLossTrainable->data)[i];
        dxFrozen[i] = ((int32_t *)propLossFrozen->data)[i];
    }
    float scaleTrainable = symScaleOf(propLossTrainable);
    float scaleFrozen = symScaleOf(propLossFrozen);

    bool trainableGammaGradNonzero = false;
    bool trainableBetaGradNonzero = false;
    bool frozenGammaGradAllZero = true;
    bool frozenBetaGradAllZero = true;
    for (size_t i = 0; i < 4; i++) {
        if (((int32_t *)gammaA->grad->data)[i] != 0) {
            trainableGammaGradNonzero = true;
        }
        if (((int32_t *)betaA->grad->data)[i] != 0) {
            trainableBetaGradNonzero = true;
        }
        if (((int32_t *)gammaB->grad->data)[i] != 0) {
            frozenGammaGradAllZero = false;
        }
        if (((int32_t *)betaB->grad->data)[i] != 0) {
            frozenBetaGradAllZero = false;
        }
    }
    bool frozenGammaScaleUntouched = symScaleOf(gammaB->grad) == 1.0f;
    bool frozenBetaScaleUntouched = symScaleOf(betaB->grad) == 1.0f;

    freeQuantization(bq);
    freeQuantization(fq);
    freeReservedMemory(normShape);
    freeParameter(betaB);
    freeParameter(gammaB);
    freeParameter(betaA);
    freeParameter(gammaA);
    freeTensor(propLossFrozen);
    freeTensor(propLossTrainable);
    freeTensor(loss);
    freeTensor(fwdIn);

    for (size_t i = 0; i < 12; i++) {
        TEST_ASSERT_EQUAL_INT32_MESSAGE(dxTrainable[i], dxFrozen[i],
                                        "dx mantissas must be identical between twins");
    }
    TEST_ASSERT_EQUAL_FLOAT_MESSAGE(scaleTrainable, scaleFrozen,
                                    "refreshed propLoss scale must be identical between twins");
    TEST_ASSERT_TRUE_MESSAGE(trainableGammaGradNonzero,
                             "trainable twin dgamma must be written (nonzero)");
    TEST_ASSERT_TRUE_MESSAGE(trainableBetaGradNonzero,
                             "trainable twin dbeta must be written (nonzero)");
    TEST_ASSERT_TRUE_MESSAGE(frozenGammaGradAllZero,
                             "frozen twin dgamma must stay untouched (all-zero)");
    TEST_ASSERT_TRUE_MESSAGE(frozenBetaGradAllZero,
                             "frozen twin dbeta must stay untouched (all-zero)");
    TEST_ASSERT_TRUE_MESSAGE(frozenGammaScaleUntouched,
                             "frozen twin dgamma scale must stay at fresh-init 1.0");
    TEST_ASSERT_TRUE_MESSAGE(frozenBetaScaleUntouched,
                             "frozen twin dbeta scale must stay at fresh-init 1.0");
}

/* dy == 0: dx must be all-zero mantissas with the NEUTRAL scale 1.0 (the
 * absmax==0 idiom), and the fresh zero grads must stay EXACTLY zero with
 * scale 1.0 (zero increments quantize to zeros/scale-1.0 and 0+0 == 0 through
 * the strategy-A add). Zero propagates exactly through float products/sums
 * even under -ffp-contract=fast — no integer pre-check needed (unlike the
 * forward's constant-input cancellation). */
void testSymBackwardZeroLossGradEmitsZerosNeutralScale(void) {
    size_t dims[] = {2, 4};
    tensor_t *fwdIn =
        buildSymInt32TensorND(2, dims, (float[]){1.f, 2.f, 3.f, 4.f, 10.f, 20.f, 30.f, 40.f});
    tensor_t *loss = buildSymInt32TensorND(2, dims, NULL); /* zero mantissas, scale 1.0 */
    tensor_t *propLoss = buildSymInt32TensorND(2, dims, NULL);

    size_t ns[] = {4};
    parameter_t *gamma = buildSymParam(1, ns, (float[]){2.f, 1.f, -1.f, 0.5f});
    parameter_t *beta = buildSymParam(1, ns, NULL);
    size_t *normShape = reserveMemory(sizeof(size_t));
    normShape[0] = 4;

    quantization_t *fq = quantizationInitSymInt32(HALF_AWAY);
    quantization_t *bq = quantizationInitSymInt32(HALF_AWAY);
    layerNormConfig_t cfg;
    initLayerNormConfig(&cfg, gamma, beta, normShape, 1, 1e-5f, fq, bq);
    layerConfig_t lcfg;
    layer_t layer = makeLayerNormLayer(&cfg, &lcfg);

    layerNormBackward(&layer, fwdIn, loss, propLoss, NULL);

    int32_t dxm[8], dgm[4], dbm[4];
    for (size_t i = 0; i < 8; i++) {
        dxm[i] = ((int32_t *)propLoss->data)[i];
    }
    for (size_t i = 0; i < 4; i++) {
        dgm[i] = ((int32_t *)gamma->grad->data)[i];
        dbm[i] = ((int32_t *)beta->grad->data)[i];
    }
    float dxScale = symScaleOf(propLoss);
    float dgScale = symScaleOf(gamma->grad);
    float dbScale = symScaleOf(beta->grad);

    freeQuantization(bq);
    freeQuantization(fq);
    freeReservedMemory(normShape);
    freeParameter(beta);
    freeParameter(gamma);
    freeTensor(propLoss);
    freeTensor(loss);
    freeTensor(fwdIn);

    for (size_t i = 0; i < 8; i++) {
        TEST_ASSERT_EQUAL_INT(0, dxm[i]);
    }
    TEST_ASSERT_EQUAL_FLOAT(1.0f, dxScale);
    for (size_t i = 0; i < 4; i++) {
        TEST_ASSERT_EQUAL_INT(0, dgm[i]);
        TEST_ASSERT_EQUAL_INT(0, dbm[i]);
    }
    TEST_ASSERT_EQUAL_FLOAT(1.0f, dgScale);
    TEST_ASSERT_EQUAL_FLOAT(1.0f, dbScale);
}

void testSymGoldParityMultiGroup(void) {
    size_t dims[] = {3, 4};
    size_t ns[] = {4};
    runSymGoldForward(2, dims, 1, ns, input_layerNormSym_symParity, gamma_layerNormSym_symParity,
                      beta_layerNormSym_symParity, expectedMantissas_layerNormSym_symParity,
                      expectedScale_layerNormSym_symParity, mantissaTol_layerNormSym_symParity,
                      expectedDequant_layerNormSym_symParity, dequantTol_layerNormSym_symParity,
                      scaleTol_layerNormSym_symParity, expectedXhat_layerNormSym_symParity,
                      expectedGroupVarRatio_layerNormSym_symParity, 3,
                      expectedMantissas_layerNormSym_symParity_len);
}

void testSymGoldAffine(void) {
    size_t dims[] = {2, 4};
    size_t ns[] = {4};
    runSymGoldForward(2, dims, 1, ns, input_layerNormSym_symAffine, gamma_layerNormSym_symAffine,
                      beta_layerNormSym_symAffine, expectedMantissas_layerNormSym_symAffine,
                      expectedScale_layerNormSym_symAffine, mantissaTol_layerNormSym_symAffine,
                      expectedDequant_layerNormSym_symAffine, dequantTol_layerNormSym_symAffine,
                      scaleTol_layerNormSym_symAffine, NULL, NULL, 2,
                      expectedMantissas_layerNormSym_symAffine_len);
}

void testSymGoldSigmaRatio10x(void) {
    size_t dims[] = {2, 4};
    size_t ns[] = {4};
    runSymGoldForward(
        2, dims, 1, ns, input_layerNormSym_symSigmaRatio, gamma_layerNormSym_symSigmaRatio,
        beta_layerNormSym_symSigmaRatio, expectedMantissas_layerNormSym_symSigmaRatio,
        expectedScale_layerNormSym_symSigmaRatio, mantissaTol_layerNormSym_symSigmaRatio,
        expectedDequant_layerNormSym_symSigmaRatio, dequantTol_layerNormSym_symSigmaRatio,
        scaleTol_layerNormSym_symSigmaRatio, expectedXhat_layerNormSym_symSigmaRatio,
        expectedGroupVarRatio_layerNormSym_symSigmaRatio, 2,
        expectedMantissas_layerNormSym_symSigmaRatio_len);
}

/* Small-variance fixture: var (1.25e-6) is comparable to eps (1e-5), so this
 * test distinguishes sqrt(var+eps) from the wrong sqrt(var)+eps — the O(1)-
 * variance fixtures cannot (relative difference ~5e-6, below tolerance).
 *   x = [0.001, 0.002, 0.003, 0.004]: mean=0.0025, biased var=1.25e-6,
 *   invSigma = 1/sqrt(1.125e-5) = 298.142, gamma=1, beta=0
 *   y = n = [-0.447213, -0.149071, +0.149071, +0.447213]
 *   (sqrt(var)+eps would give y0 ~ -1.3298 instead). */
void testForwardFloatSmallVarianceEpsInsideSqrt(void) {
    size_t dims[] = {4};
    size_t ns[] = {4};
    float x[] = {0.001f, 0.002f, 0.003f, 0.004f};
    float gammaOnes[] = {1.f, 1.f, 1.f, 1.f};
    float betaZeros[] = {0.f, 0.f, 0.f, 0.f};
    float expected[] = {-0.447213f, -0.149071f, 0.149071f, 0.447213f};
    runGoldForward(1, dims, x, 1, ns, gammaOnes, betaZeros, expected, 4);
}

void testGoldForwardD1SingleGroup(void) {
    size_t dims[] = {5};
    size_t ns[] = {5};
    runGoldForward(1, dims, input_layerNorm_d1SingleGroup, 1, ns, gamma_layerNorm_d1SingleGroup,
                   beta_layerNorm_d1SingleGroup, expectedForward_layerNorm_d1SingleGroup,
                   expectedForward_layerNorm_d1SingleGroup_len);
}

void testGoldBackwardD1SingleGroup(void) {
    size_t dims[] = {5};
    size_t ns[] = {5};
    runGoldBackward(1, dims, input_layerNorm_d1SingleGroup, 1, ns, gamma_layerNorm_d1SingleGroup,
                    beta_layerNorm_d1SingleGroup, lossGrad_layerNorm_d1SingleGroup,
                    expectedPropLoss_layerNorm_d1SingleGroup,
                    expectedDgamma_layerNorm_d1SingleGroup, expectedDbeta_layerNorm_d1SingleGroup,
                    expectedForward_layerNorm_d1SingleGroup_len, gamma_layerNorm_d1SingleGroup_len);
}

void testGoldForwardD1MultiGroup(void) {
    size_t dims[] = {3, 4};
    size_t ns[] = {4};
    runGoldForward(2, dims, input_layerNorm_d1MultiGroup, 1, ns, gamma_layerNorm_d1MultiGroup,
                   beta_layerNorm_d1MultiGroup, expectedForward_layerNorm_d1MultiGroup,
                   expectedForward_layerNorm_d1MultiGroup_len);
}

void testGoldBackwardD1MultiGroup(void) {
    size_t dims[] = {3, 4};
    size_t ns[] = {4};
    runGoldBackward(2, dims, input_layerNorm_d1MultiGroup, 1, ns, gamma_layerNorm_d1MultiGroup,
                    beta_layerNorm_d1MultiGroup, lossGrad_layerNorm_d1MultiGroup,
                    expectedPropLoss_layerNorm_d1MultiGroup, expectedDgamma_layerNorm_d1MultiGroup,
                    expectedDbeta_layerNorm_d1MultiGroup,
                    expectedForward_layerNorm_d1MultiGroup_len, gamma_layerNorm_d1MultiGroup_len);
}

void testGoldForwardD2MultiGroup(void) {
    size_t dims[] = {2, 3, 4};
    size_t ns[] = {3, 4};
    runGoldForward(3, dims, input_layerNorm_d2MultiGroup, 2, ns, gamma_layerNorm_d2MultiGroup,
                   beta_layerNorm_d2MultiGroup, expectedForward_layerNorm_d2MultiGroup,
                   expectedForward_layerNorm_d2MultiGroup_len);
}

void testGoldBackwardD2MultiGroup(void) {
    size_t dims[] = {2, 3, 4};
    size_t ns[] = {3, 4};
    runGoldBackward(3, dims, input_layerNorm_d2MultiGroup, 2, ns, gamma_layerNorm_d2MultiGroup,
                    beta_layerNorm_d2MultiGroup, lossGrad_layerNorm_d2MultiGroup,
                    expectedPropLoss_layerNorm_d2MultiGroup, expectedDgamma_layerNorm_d2MultiGroup,
                    expectedDbeta_layerNorm_d2MultiGroup,
                    expectedForward_layerNorm_d2MultiGroup_len, gamma_layerNorm_d2MultiGroup_len);
}

void testGoldForwardFullRank(void) {
    size_t dims[] = {2, 3};
    size_t ns[] = {2, 3};
    runGoldForward(2, dims, input_layerNorm_fullRank, 2, ns, gamma_layerNorm_fullRank,
                   beta_layerNorm_fullRank, expectedForward_layerNorm_fullRank,
                   expectedForward_layerNorm_fullRank_len);
}

void testGoldBackwardFullRank(void) {
    size_t dims[] = {2, 3};
    size_t ns[] = {2, 3};
    runGoldBackward(2, dims, input_layerNorm_fullRank, 2, ns, gamma_layerNorm_fullRank,
                    beta_layerNorm_fullRank, lossGrad_layerNorm_fullRank,
                    expectedPropLoss_layerNorm_fullRank, expectedDgamma_layerNorm_fullRank,
                    expectedDbeta_layerNorm_fullRank, expectedForward_layerNorm_fullRank_len,
                    gamma_layerNorm_fullRank_len);
}

/* Width 1 has no positive code. The output requant stage catches it before the
 * normalization stage divides (the stage guard is defensive). */
void testSymForwardIntoWidth1OutputExits(void) {
    size_t dims[] = {2, 3};
    tensor_t *in = buildSymInt32TensorND(2, dims, (float[]){1.f, 2.f, 4.f, 3.f, 1.f, 5.f});
    tensor_t *out = buildSymInt32TensorND(2, dims, NULL);
    ((symInt32QConfig_t *)out->quantization->qConfig)->qMaxBits = 1;

    size_t ns[] = {3};
    parameter_t *gamma = buildSymParam(1, ns, (float[]){1.f, 1.f, 1.f});
    parameter_t *beta = buildSymParam(1, ns, (float[]){0.f, 0.f, 0.f});
    size_t *normShape = reserveMemory(sizeof(size_t));
    normShape[0] = 3;

    quantization_t *fq = quantizationInitSymInt32(HALF_AWAY);
    quantization_t *bq = quantizationInitFloat();
    layerNormConfig_t cfg;
    initLayerNormConfig(&cfg, gamma, beta, normShape, 1, 1e-5f, fq, bq);
    layerConfig_t lcfg;
    layer_t layer = makeLayerNormLayer(&cfg, &lcfg);

    ASSERT_EXITS_WITH_OUTPUT(1, "SYM width (1) has no positive code",
                             layerNormForward(&layer, in, out, NULL));
}

/* Constant input -> yhat == 0 exactly in every group (identical mantissas), so
 * the GLOBAL absmax is 0. Guard: all-zero mantissas, normalization-stage scale
 * 1.0 (convertFloatTensorToSymInt32Tensor absMax==0 idiom). */
void testSymForwardConstantInputEmitsZeros(void) {
    size_t dims[] = {2, 3};
    tensor_t *in = buildSymInt32TensorND(2, dims, (float[]){7.f, 7.f, 7.f, 7.f, 7.f, 7.f});
    tensor_t *out = buildSymInt32TensorND(2, dims, NULL);

    size_t ns[] = {3};
    parameter_t *gamma = buildSymParam(1, ns, (float[]){1.f, 1.f, 1.f});
    parameter_t *beta = buildSymParam(1, ns, (float[]){0.f, 0.f, 0.f});
    size_t *normShape = reserveMemory(sizeof(size_t));
    normShape[0] = 3;

    quantization_t *fq = quantizationInitSymInt32(HALF_AWAY);
    quantization_t *bq = quantizationInitFloat();
    layerNormConfig_t cfg;
    initLayerNormConfig(&cfg, gamma, beta, normShape, 1, 1e-5f, fq, bq);
    layerConfig_t lcfg;
    layer_t layer = makeLayerNormLayer(&cfg, &lcfg);

    layerNormForward(&layer, in, out, NULL);

    int32_t mantissas[6];
    for (size_t i = 0; i < 6; i++) {
        mantissas[i] = ((int32_t *)out->data)[i];
    }
    float scale = symScaleOf(out);

    freeQuantization(bq);
    freeQuantization(fq);
    freeReservedMemory(normShape);
    freeParameter(beta);
    freeParameter(gamma);
    freeTensor(out);
    freeTensor(in);

    for (size_t i = 0; i < 6; i++) {
        TEST_ASSERT_EQUAL_INT(0, mantissas[i]);
    }
    TEST_ASSERT_TRUE(scale > 0.0f);
}

/* The affine with gamma=ones multiplies every normalized mantissa by exactly
 * the gamma operand qMax (2047 at int12, #227) and beta=zeros -> seed=0, so
 * the affine's RAW output is qNorm*2047 EXACTLY at scale sNorm/2047.
 *
 * PR1b.2 (Task 3, re-gold — LayerNorm is an accumulator-range producer,
 * Finding A, same class as Linear/Conv1d's matmul): executeOp's OUT_WRITE
 * epilogue now restores width via the SYM->SYM diagonal requant
 * (requantSymInt32Tensor) instead of leaving the raw qNorm*2047 mantissas for
 * a downstream Quantization layer. Because the requant's absmax is computed
 * from the SAME dequantized values (qNorm*2047 * sNorm/2047 == qNorm*sNorm),
 * the restored scale becomes EXACTLY sNorm and the restored mantissas become
 * EXACTLY qNorm again — the gamma-multiply and the requant's own divide
 * cancel algebraically (qNorm*2047 * (sNorm/2047) / sNorm == qNorm). This
 * fixture is therefore a lossless round-trip BACK to the normalization
 * stage's own mantissas; assert the SAME normalization-stage invariants
 * directly on the (now-restored) output: full-range stretch (max |m| == 2047,
 * the normalized output saturates to the int12 qMax) and near-zero per-group
 * mantissa sums (Σ n == 0 exactly in real arithmetic; rounding adds <= 0.5/
 * element, so |Σ qNorm| <= N/2 = 2, asserted within the width-independent
 * [-4, 4]). */
void testSymForwardMantissaInvariantsViaOnesGamma(void) {
    size_t dims[] = {2, 4};
    tensor_t *in =
        buildSymInt32TensorND(2, dims, (float[]){1.f, 2.f, 3.f, 4.f, 10.f, 20.f, 30.f, 40.f});
    tensor_t *out = buildSymInt32TensorND(2, dims, NULL);

    size_t ns[] = {4};
    parameter_t *gamma = buildSymParam(1, ns, (float[]){1.f, 1.f, 1.f, 1.f});
    parameter_t *beta = buildSymParam(1, ns, (float[]){0.f, 0.f, 0.f, 0.f});
    size_t *normShape = reserveMemory(sizeof(size_t));
    normShape[0] = 4;

    quantization_t *fq = quantizationInitSymInt32(HALF_AWAY);
    quantization_t *bq = quantizationInitFloat();
    layerNormConfig_t cfg;
    initLayerNormConfig(&cfg, gamma, beta, normShape, 1, 1e-5f, fq, bq);
    layerConfig_t lcfg;
    layer_t layer = makeLayerNormLayer(&cfg, &lcfg);

    layerNormForward(&layer, in, out, NULL);

    int32_t m[8];
    for (size_t i = 0; i < 8; i++) {
        m[i] = ((int32_t *)out->data)[i];
    }

    freeQuantization(bq);
    freeQuantization(fq);
    freeReservedMemory(normShape);
    freeParameter(beta);
    freeParameter(gamma);
    freeTensor(out);
    freeTensor(in);

    int32_t maxAbs = 0;
    for (size_t i = 0; i < 8; i++) {
        int32_t a = (m[i] < 0) ? -m[i] : m[i];
        if (a > maxAbs) {
            maxAbs = a;
        }
    }
    TEST_ASSERT_EQUAL_INT(2047, maxAbs);
    for (size_t g = 0; g < 2; g++) {
        int32_t sum = 0;
        for (size_t j = 0; j < 4; j++) {
            sum += m[g * 4 + j];
        }
        TEST_ASSERT_TRUE(sum >= -4 && sum <= 4);
    }
}

/* Constant input + nonzero beta: y = gamma*0 + beta. Pins (a) the affine runs
 * AFTER the constant guard, (b) the beta-rescale idiom (raw beta_q would
 * dequantize to 2x the right value here since s_beta = 0.5/2047 != s_y), and
 * (c) PR1b.2's producer-restored output scale (LayerNorm's affine output is an
 * accumulator-range producer, Finding A — executeOp's OUT_WRITE epilogue
 * restores width via the SYM->SYM diagonal requant, same as Linear/Conv1d).
 *
 * Derivation of the restored scale: every grid is the canonical CEIL fit, so
 * gammaScale = G = CEIL15(1/2047) and betaScale = CEIL15(0.5/2047) = G/2
 * exactly; betaQ = round(beta/betaScale) = [2047, -1024, 512] (half-away:
 * -1023.5 -> -1024; the CEIL grid moves no code here). Pre-restoration affine
 * raw output is seed_j = round(betaQ_j * betaScale/sY) with the raw producer
 * scale sY = sNorm*gammaScale = 1.0*G (constant input -> sNorm=1): seed =
 * round(betaQ_j * 0.5) = [1024, -512, 256] (all exact, no .5 ties). The
 * requant fits its grid from max|seed_j| = 1024 at scale sY, so the restored
 * scale is CEIL15(1024 * G / 2047) (canonFitScaleFromCodes). */
void testSymForwardConstantInputAppliesBeta(void) {
    size_t dims[] = {2, 3};
    tensor_t *in = buildSymInt32TensorND(2, dims, (float[]){7.f, 7.f, 7.f, 7.f, 7.f, 7.f});
    tensor_t *out = buildSymInt32TensorND(2, dims, NULL);

    size_t ns[] = {3};
    parameter_t *gamma = buildSymParam(1, ns, (float[]){1.f, 1.f, 1.f});
    parameter_t *beta = buildSymParam(1, ns, (float[]){0.5f, -0.25f, 0.125f});
    size_t *normShape = reserveMemory(sizeof(size_t));
    normShape[0] = 3;

    quantization_t *fq = quantizationInitSymInt32(HALF_AWAY);
    quantization_t *bq = quantizationInitFloat();
    layerNormConfig_t cfg;
    initLayerNormConfig(&cfg, gamma, beta, normShape, 1, 1e-5f, fq, bq);
    layerConfig_t lcfg;
    layer_t layer = makeLayerNormLayer(&cfg, &lcfg);

    layerNormForward(&layer, in, out, NULL);

    float deq[6];
    float scale = symScaleOf(out);
    for (size_t i = 0; i < 6; i++) {
        deq[i] = (float)((int32_t *)out->data)[i] * scale;
    }

    freeQuantization(bq);
    freeQuantization(fq);
    freeReservedMemory(normShape);
    freeParameter(beta);
    freeParameter(gamma);
    freeTensor(out);
    freeTensor(in);

    const float gammaScale = odtScaleCanonFloat(1.0f / 2047.0f, ODT_SCALE_CEIL);
    float expectedScale = odtScaleToFloat(odtScaleMulRatio(
        odtScaleFromFloat(gammaScale, ODT_SCALE_NEAREST), 1024u, 2047u, ODT_SCALE_CEIL));
    TEST_ASSERT_FLOAT_WITHIN(expectedScale * 1e-4f, expectedScale, scale);
    float expBeta[] = {0.5f, -0.25f, 0.125f};
    for (size_t g = 0; g < 2; g++) {
        for (size_t j = 0; j < 3; j++) {
            /* total error <= s_beta/2 (beta storage) + s_y/2 (seed rounding) */
            TEST_ASSERT_FLOAT_WITHIN(2.0f * expectedScale, expBeta[j], deq[g * 3 + j]);
        }
    }
}

/* var ~ eps fixture: with var == eps == 1e-5
 * the reconstructed output variance is var/(var+eps) == 0.5 — the ONLY regime
 * where eps placement and the input scale are visible:
 *   sqrt(var)+eps   -> ratio ~ 0.994 (not 0.5)
 *   eps omitted     -> ratio ~ 1.0
 *   s_x dropped     -> standardization is scale-invariant, so this mutation is
 *                      invisible to every O(1)-variance test; here the
 *                      mantissa-domain variance (~1.1e4) dwarfs eps -> ~1.0.
 * d = sqrt(1.5e-5) so var = 2d^2/3 = 1e-5 exactly; N=3 (N=2 would saturate
 * xhat to +-1 regardless of data). */
void testSymForwardVarNearEpsReconstructsHalf(void) {
    float d = 0.0038729833f; /* sqrt(1.5e-5) */
    size_t dims[] = {3};
    float vals[] = {1.0f - d, 1.0f, 1.0f + d};
    tensor_t *in = buildSymInt32TensorND(1, dims, vals);
    tensor_t *out = buildSymInt32TensorND(1, dims, NULL);

    size_t ns[] = {3};
    parameter_t *gamma = buildSymParam(1, ns, (float[]){1.f, 1.f, 1.f});
    parameter_t *beta = buildSymParam(1, ns, (float[]){0.f, 0.f, 0.f});
    size_t *normShape = reserveMemory(sizeof(size_t));
    normShape[0] = 3;

    quantization_t *fq = quantizationInitSymInt32(HALF_AWAY);
    quantization_t *bq = quantizationInitFloat();
    layerNormConfig_t cfg;
    initLayerNormConfig(&cfg, gamma, beta, normShape, 1, 1e-5f, fq, bq);
    layerConfig_t lcfg;
    layer_t layer = makeLayerNormLayer(&cfg, &lcfg);

    layerNormForward(&layer, in, out, NULL);

    float scale = symScaleOf(out);
    float deq[3];
    for (size_t i = 0; i < 3; i++) {
        deq[i] = (float)((int32_t *)out->data)[i] * scale;
    }

    freeQuantization(bq);
    freeQuantization(fq);
    freeReservedMemory(normShape);
    freeParameter(beta);
    freeParameter(gamma);
    freeTensor(out);
    freeTensor(in);

    float mean = (deq[0] + deq[1] + deq[2]) / 3.f;
    float var = 0.f;
    for (size_t i = 0; i < 3; i++) {
        float dd = deq[i] - mean;
        var += dd * dd;
    }
    var /= 3.f;

    /* Input quantization perturbs d by <= s_x/2 ~ 1.5e-5 absolute (~0.4%
     * of d) -> var ratio lands at 0.5 +- ~0.02; 0.05 tolerance is ample. */
    TEST_ASSERT_FLOAT_WITHIN(0.05f, 0.5f, var);
}

/* Layout-agnosticism through quantization: same logical [2,4] content,
 * contiguous vs physically transposed ([4,2] buffer + transposeTensor), must
 * yield bit-identical mantissas at corresponding LOGICAL positions and the
 * identical output scale (same float ops in the same order). Physical [4,2]
 * buffer for logical [2,4]: buf[c*2 + r] = logical(r,c). */
void testSymForwardTransposedMatchesContiguous(void) {
    float gammaVals[] = {1.f, -0.5f, 2.f, 0.25f};
    float betaVals[] = {0.1f, -0.2f, 0.3f, -0.4f};

    size_t dims[] = {2, 4};
    tensor_t *inC =
        buildSymInt32TensorND(2, dims, (float[]){1.f, 2.f, 3.f, 4.f, 10.f, 20.f, 30.f, 40.f});
    tensor_t *outC = buildSymInt32TensorND(2, dims, NULL);

    size_t pdims[] = {4, 2};
    tensor_t *inT =
        buildSymInt32TensorND(2, pdims, (float[]){1.f, 10.f, 2.f, 20.f, 3.f, 30.f, 4.f, 40.f});
    transposeTensor(inT, 0, 1); /* logical [2,4], physical unchanged */
    tensor_t *outT = buildSymInt32TensorND(2, pdims, NULL);
    transposeTensor(outT, 0, 1);

    size_t ns[] = {4};
    parameter_t *gamma = buildSymParam(1, ns, gammaVals);
    parameter_t *beta = buildSymParam(1, ns, betaVals);
    size_t *normShape = reserveMemory(sizeof(size_t));
    normShape[0] = 4;

    quantization_t *fq = quantizationInitSymInt32(HALF_AWAY);
    quantization_t *bq = quantizationInitFloat();
    layerNormConfig_t cfg;
    initLayerNormConfig(&cfg, gamma, beta, normShape, 1, 1e-5f, fq, bq);
    layerConfig_t lcfg;
    layer_t layer = makeLayerNormLayer(&cfg, &lcfg);

    layerNormForward(&layer, inC, outC, NULL);
    layerNormForward(&layer, inT, outT, NULL);

    int32_t mC[8];
    int32_t mT[8];
    int32_t *ocd = (int32_t *)outC->data;
    int32_t *otd = (int32_t *)outT->data;
    for (size_t r = 0; r < 2; r++) {
        for (size_t c = 0; c < 4; c++) {
            mC[r * 4 + c] = ocd[r * 4 + c]; /* contiguous: phys == logical */
            mT[r * 4 + c] = otd[c * 2 + r]; /* transposed: logical (r,c) -> phys c*2+r */
        }
    }
    float scaleC = symScaleOf(outC);
    float scaleT = symScaleOf(outT);

    freeQuantization(bq);
    freeQuantization(fq);
    freeReservedMemory(normShape);
    freeParameter(beta);
    freeParameter(gamma);
    freeTensor(outT);
    freeTensor(inT);
    freeTensor(outC);
    freeTensor(inC);

    TEST_ASSERT_EQUAL_FLOAT(scaleC, scaleT);
    for (size_t i = 0; i < 8; i++) {
        TEST_ASSERT_EQUAL_INT(mC[i], mT[i]);
    }
}

void testFactorySymInt32StorageQuantizesGammaBeta(void) {
    size_t normShape[] = {4};
    layerNormInit_t init = {.normalizedShape = normShape, .numNormDims = 1, .eps = 0.0f};

    quantization_t *symQ = quantizationInitSymInt32(HALF_AWAY);
    quantization_t *bwdMath = quantizationInitFloat();
    layerQuant_t lq = {.forwardMath = arithmeticFromQuantization(symQ),
                       .propLossMath = arithmeticFromQuantization(bwdMath),
                       .outputQ = symQ,
                       .propLossQ = bwdMath,
                       .weightStorage = symQ,
                       .biasStorage = symQ};

    layer_t *layer = layerNormLayerInit(&init, &lq);
    layerNormConfig_t *cfg = layer->config->layerNorm;

    int32_t g[4];
    int32_t b[4];
    for (size_t i = 0; i < 4; i++) {
        g[i] = ((int32_t *)cfg->gamma->param->data)[i];
        b[i] = ((int32_t *)cfg->beta->param->data)[i];
    }
    float gScale = symScaleOf(cfg->gamma->param);
    float bScale = symScaleOf(cfg->beta->param);
    bool gammaGradFloat = (cfg->gamma->grad->quantization->type == FLOAT32);
    bool betaGradFloat = (cfg->beta->grad->quantization->type == FLOAT32);

    /* Forward smoke through the vtable on SYM input (factory-built params). */
    size_t dims[] = {4};
    tensor_t *in = buildSymInt32TensorND(1, dims, (float[]){1.f, 2.f, 3.f, 4.f});
    tensor_t *out = buildSymInt32TensorND(1, dims, NULL);
    layerFunctions[LAYERNORM].forward(layer, in, out, NULL);
    float outScale = symScaleOf(out);
    float deqMean = 0.f;
    for (size_t i = 0; i < 4; i++) {
        deqMean += (float)((int32_t *)out->data)[i] * outScale;
    }
    deqMean /= 4.f;

    freeTensor(out);
    freeTensor(in);
    freeLayerNormLayer(layer);
    freeQuantization(bwdMath);
    freeQuantization(symQ);

    for (size_t i = 0; i < 4; i++) {
        /* gamma=ones is OPERAND storage (default int12, #227): absmax=1 ->
         * every mantissa = qMax = 2047, scale = CEIL15(1/2047). beta=zeros -> 0,
         * scale 1. */
        TEST_ASSERT_EQUAL_INT(2047, g[i]);
        TEST_ASSERT_EQUAL_INT(0, b[i]);
    }
    TEST_ASSERT_FLOAT_WITHIN(1e-9f, odtScaleCanonFloat(1.0f / 2047.0f, ODT_SCALE_CEIL), gScale);
    TEST_ASSERT_FLOAT_WITHIN(1e-9f, 1.0f, bScale);
    TEST_ASSERT_TRUE(gammaGradFloat);
    TEST_ASSERT_TRUE(betaGradFloat);
    TEST_ASSERT_FLOAT_WITHIN(1e-3f, 0.f, deqMean);
}

void testFactoryOwningSymInt32DeepCopiesQuantizations(void) {
    size_t normShape[] = {3};
    layerNormInit_t init = {.normalizedShape = normShape, .numNormDims = 1, .eps = 1e-5f};

    quantization_t *symQ = quantizationInitSymInt32(HALF_AWAY);
    quantization_t *bwdMath = quantizationInitFloat();
    layerQuant_t lq = {.forwardMath = arithmeticFromQuantization(symQ),
                       .propLossMath = arithmeticFromQuantization(bwdMath),
                       .outputQ = symQ,
                       .propLossQ = bwdMath,
                       .weightStorage = symQ,
                       .biasStorage = symQ};

    layer_t *layer = layerNormLayerInitOwning(&init, &lq);
    layerNormConfig_t *cfg = layer->config->layerNorm;

    bool fwdIsCopy = (cfg->outputQ != symQ);
    bool fwdIsSym = (cfg->outputQ->type == SYM_INT32);
    bool fwdCfgIsCopy = (cfg->outputQ->qConfig != symQ->qConfig);
    bool owns = cfg->ownsQuantizations;

    /* Caller drops its quants immediately — the layer holds deep copies
     * (incl. the symInt32QConfig_t; double-free/UAF surfaces under CI ASan). */
    freeQuantization(bwdMath);
    freeQuantization(symQ);
    freeLayerNormLayer(layer);

    TEST_ASSERT_TRUE(fwdIsCopy);
    TEST_ASSERT_TRUE(fwdIsSym);
    TEST_ASSERT_TRUE(fwdCfgIsCopy);
    TEST_ASSERT_TRUE(owns);
}

/* Spec-mandated freeze-the-scale test: the propLoss scale is data-dependent
 * and must be RE-derived on every call. Two backwards with dy2 = 10x dy1 on
 * the same layer/propLoss; each call must match its own golds. */
void testSymBackwardPropLossScaleRefreshedEveryCall(void) {
    size_t dims[] = {2, 4};
    tensor_t *fwdIn = buildSymInt32TensorND(2, dims, input_layerNormSymBwd_bwdTwoCalls);
    tensor_t *loss1 = buildSymInt32TensorND(2, dims, lossGrad_layerNormSymBwd_bwdTwoCalls);
    tensor_t *loss2 = buildSymInt32TensorND(2, dims, lossGrad2_layerNormSymBwd_bwdTwoCalls);
    tensor_t *propLoss = buildSymInt32TensorND(2, dims, NULL);

    size_t ns[] = {4};
    parameter_t *gamma = buildSymParam(1, ns, gamma_layerNormSymBwd_bwdTwoCalls);
    parameter_t *beta = buildSymParam(1, ns, NULL);
    size_t *normShape = reserveMemory(sizeof(size_t));
    normShape[0] = 4;

    quantization_t *fq = quantizationInitSymInt32(HALF_AWAY);
    quantization_t *bq = quantizationInitSymInt32(HALF_AWAY);
    layerNormConfig_t cfg;
    initLayerNormConfig(&cfg, gamma, beta, normShape, 1, 1e-5f, fq, bq);
    layerConfig_t lcfg;
    layer_t layer = makeLayerNormLayer(&cfg, &lcfg);

    layerNormBackward(&layer, fwdIn, loss1, propLoss, NULL);
    int32_t dx1[8];
    for (size_t i = 0; i < 8; i++) {
        dx1[i] = ((int32_t *)propLoss->data)[i];
    }
    float s1 = symScaleOf(propLoss);

    layerNormBackward(&layer, fwdIn, loss2, propLoss, NULL);
    int32_t dx2[8];
    for (size_t i = 0; i < 8; i++) {
        dx2[i] = ((int32_t *)propLoss->data)[i];
    }
    float s2 = symScaleOf(propLoss);

    freeQuantization(bq);
    freeQuantization(fq);
    freeReservedMemory(normShape);
    freeParameter(beta);
    freeParameter(gamma);
    freeTensor(propLoss);
    freeTensor(loss2);
    freeTensor(loss1);
    freeTensor(fwdIn);

    for (size_t i = 0; i < 8; i++) {
        TEST_ASSERT_INT_WITHIN(dxMantissaTol_layerNormSymBwd_bwdTwoCalls,
                               expectedDx_layerNormSymBwd_bwdTwoCalls[i], dx1[i]);
        TEST_ASSERT_INT_WITHIN(dxMantissaTol_layerNormSymBwd_bwdTwoCalls,
                               expectedDx2_layerNormSymBwd_bwdTwoCalls[i], dx2[i]);
    }
    TEST_ASSERT_FLOAT_WITHIN(expectedDxScale_layerNormSymBwd_bwdTwoCalls * 1e-4f,
                             expectedDxScale_layerNormSymBwd_bwdTwoCalls, s1);
    TEST_ASSERT_FLOAT_WITHIN(expectedDxScale2_layerNormSymBwd_bwdTwoCalls * 1e-4f,
                             expectedDxScale2_layerNormSymBwd_bwdTwoCalls, s2);
}

/* Strategy-A accumulation across microbatch calls: grads after two backwards
 * must match the emulated two-call accumulation (incl. the intermediate
 * requant) and stay within the analytic dequant bound of autograd's sum. */
void testSymBackwardGradsAccumulateAcrossCalls(void) {
    size_t dims[] = {2, 4};
    tensor_t *fwdIn = buildSymInt32TensorND(2, dims, input_layerNormSymBwd_bwdTwoCalls);
    tensor_t *loss1 = buildSymInt32TensorND(2, dims, lossGrad_layerNormSymBwd_bwdTwoCalls);
    tensor_t *loss2 = buildSymInt32TensorND(2, dims, lossGrad2_layerNormSymBwd_bwdTwoCalls);
    tensor_t *propLoss = buildSymInt32TensorND(2, dims, NULL);

    size_t ns[] = {4};
    parameter_t *gamma = buildSymParam(1, ns, gamma_layerNormSymBwd_bwdTwoCalls);
    parameter_t *beta = buildSymParam(1, ns, NULL);
    size_t *normShape = reserveMemory(sizeof(size_t));
    normShape[0] = 4;

    quantization_t *fq = quantizationInitSymInt32(HALF_AWAY);
    quantization_t *bq = quantizationInitSymInt32(HALF_AWAY);
    layerNormConfig_t cfg;
    initLayerNormConfig(&cfg, gamma, beta, normShape, 1, 1e-5f, fq, bq);
    layerConfig_t lcfg;
    layer_t layer = makeLayerNormLayer(&cfg, &lcfg);

    layerNormBackward(&layer, fwdIn, loss1, propLoss, NULL);
    layerNormBackward(&layer, fwdIn, loss2, propLoss, NULL);

    int32_t dgm[4], dbm[4];
    for (size_t i = 0; i < 4; i++) {
        dgm[i] = ((int32_t *)gamma->grad->data)[i];
        dbm[i] = ((int32_t *)beta->grad->data)[i];
    }
    float dgScale = symScaleOf(gamma->grad);
    float dbScale = symScaleOf(beta->grad);

    freeQuantization(bq);
    freeQuantization(fq);
    freeReservedMemory(normShape);
    freeParameter(beta);
    freeParameter(gamma);
    freeTensor(propLoss);
    freeTensor(loss2);
    freeTensor(loss1);
    freeTensor(fwdIn);

    for (size_t i = 0; i < 4; i++) {
        TEST_ASSERT_INT_WITHIN(gradMantissaTol_layerNormSymBwd_bwdTwoCalls,
                               expectedDgammaAfter2_layerNormSymBwd_bwdTwoCalls[i], dgm[i]);
        TEST_ASSERT_INT_WITHIN(gradMantissaTol_layerNormSymBwd_bwdTwoCalls,
                               expectedDbetaAfter2_layerNormSymBwd_bwdTwoCalls[i], dbm[i]);
    }
    TEST_ASSERT_FLOAT_WITHIN(expectedDgammaScaleAfter2_layerNormSymBwd_bwdTwoCalls * 1e-4f,
                             expectedDgammaScaleAfter2_layerNormSymBwd_bwdTwoCalls, dgScale);
    TEST_ASSERT_FLOAT_WITHIN(expectedDbetaScaleAfter2_layerNormSymBwd_bwdTwoCalls * 1e-4f,
                             expectedDbetaScaleAfter2_layerNormSymBwd_bwdTwoCalls, dbScale);
    for (size_t i = 0; i < 4; i++) {
        TEST_ASSERT_FLOAT_WITHIN(gradDequantTol2_layerNormSymBwd_bwdTwoCalls,
                                 expectedDgammaDequant2_layerNormSymBwd_bwdTwoCalls[i],
                                 (float)dgm[i] * dgScale);
        TEST_ASSERT_FLOAT_WITHIN(gradDequantTol2_layerNormSymBwd_bwdTwoCalls,
                                 expectedDbetaDequant2_layerNormSymBwd_bwdTwoCalls[i],
                                 (float)dbm[i] * dbScale);
    }
}

/* var == eps == 1e-5 (codebase memory eps-mutation vacuity): the ONLY regime
 * where eps placement inside the backward's recomputed invSigma is visible —
 * O(1)-variance fixtures see a ~5e-6 relative shift (far below 1 dx-LSB).
 * Here sqrt(var)+eps vs sqrt(var+eps) shifts invSigma ~41%. */
void testSymBackwardVarNearEpsGold(void) {
    size_t dims[] = {3};
    size_t ns[] = {3};
    runSymGoldBackward(
        1, dims, 1, ns, input_layerNormSymBwd_bwdVarEps, gamma_layerNormSymBwd_bwdVarEps,
        lossGrad_layerNormSymBwd_bwdVarEps, expectedDx_layerNormSymBwd_bwdVarEps,
        expectedDxScale_layerNormSymBwd_bwdVarEps, dxMantissaTol_layerNormSymBwd_bwdVarEps,
        expectedDxDequant_layerNormSymBwd_bwdVarEps, dxDequantTol_layerNormSymBwd_bwdVarEps,
        expectedDgamma_layerNormSymBwd_bwdVarEps, expectedDgammaScale_layerNormSymBwd_bwdVarEps,
        expectedDbeta_layerNormSymBwd_bwdVarEps, expectedDbetaScale_layerNormSymBwd_bwdVarEps,
        gradMantissaTol_layerNormSymBwd_bwdVarEps, expectedDgammaDequant_layerNormSymBwd_bwdVarEps,
        expectedDbetaDequant_layerNormSymBwd_bwdVarEps, gradDequantTol_layerNormSymBwd_bwdVarEps, 3,
        3);
}

/* Layout-agnosticism: run bwdBase contiguous, then with forwardInput AND
 * propLoss physically transposed ([4,3] buffers + transposeTensor) while dy
 * stays natural — three DIVERGENT maps. Same logical iteration order => same
 * float ops => mantissas (at logical positions), scales, and grads must be
 * BIT-identical. Catches: x read through the wrong map, dy read through x's
 * map, dx scattered row-major instead of through propLoss's map.
 * (PR-1's testBackwardFloatDivergentLayouts is the float precedent.) */
void testSymBackwardDivergentLayoutsBitIdentical(void) {
    size_t dims[] = {3, 4};
    size_t ns[] = {4};

    /* --- contiguous run --- */
    tensor_t *fwdC = buildSymInt32TensorND(2, dims, input_layerNormSymBwd_bwdBase);
    tensor_t *lossC = buildSymInt32TensorND(2, dims, lossGrad_layerNormSymBwd_bwdBase);
    tensor_t *propC = buildSymInt32TensorND(2, dims, NULL);
    parameter_t *gammaC = buildSymParam(1, ns, gamma_layerNormSymBwd_bwdBase);
    parameter_t *betaC = buildSymParam(1, ns, NULL);
    size_t *normShapeC = reserveMemory(sizeof(size_t));
    normShapeC[0] = 4;
    quantization_t *fqC = quantizationInitSymInt32(HALF_AWAY);
    quantization_t *bqC = quantizationInitSymInt32(HALF_AWAY);
    layerNormConfig_t cfgC;
    initLayerNormConfig(&cfgC, gammaC, betaC, normShapeC, 1, 1e-5f, fqC, bqC);
    layerConfig_t lcfgC;
    layer_t layerC = makeLayerNormLayer(&cfgC, &lcfgC);
    layerNormBackward(&layerC, fwdC, lossC, propC, NULL);

    /* --- divergent run: x and propLoss physical [4,3], logical [3,4] --- */
    float xT[12];
    for (size_t r = 0; r < 3; r++) {
        for (size_t c = 0; c < 4; c++) {
            xT[c * 3 + r] = input_layerNormSymBwd_bwdBase[r * 4 + c];
        }
    }
    size_t pdims[] = {4, 3};
    tensor_t *fwdT = buildSymInt32TensorND(2, pdims, xT);
    transposeTensor(fwdT, 0, 1); /* logical [3,4], physical unchanged */
    tensor_t *lossT = buildSymInt32TensorND(2, dims, lossGrad_layerNormSymBwd_bwdBase);
    tensor_t *propT = buildSymInt32TensorND(2, pdims, NULL);
    transposeTensor(propT, 0, 1);
    parameter_t *gammaT = buildSymParam(1, ns, gamma_layerNormSymBwd_bwdBase);
    parameter_t *betaT = buildSymParam(1, ns, NULL);
    size_t *normShapeT = reserveMemory(sizeof(size_t));
    normShapeT[0] = 4;
    quantization_t *fqT = quantizationInitSymInt32(HALF_AWAY);
    quantization_t *bqT = quantizationInitSymInt32(HALF_AWAY);
    layerNormConfig_t cfgT;
    initLayerNormConfig(&cfgT, gammaT, betaT, normShapeT, 1, 1e-5f, fqT, bqT);
    layerConfig_t lcfgT;
    layer_t layerT = makeLayerNormLayer(&cfgT, &lcfgT);
    layerNormBackward(&layerT, fwdT, lossT, propT, NULL);

    int32_t dxC[12], dxT[12], dgC[4], dgT[4], dbC[4], dbT[4];
    int32_t *pcd = (int32_t *)propC->data;
    int32_t *ptd = (int32_t *)propT->data;
    for (size_t r = 0; r < 3; r++) {
        for (size_t c = 0; c < 4; c++) {
            dxC[r * 4 + c] = pcd[r * 4 + c]; /* contiguous: phys == logical */
            dxT[r * 4 + c] = ptd[c * 3 + r]; /* transposed: logical (r,c) -> phys c*3+r */
        }
    }
    for (size_t i = 0; i < 4; i++) {
        dgC[i] = ((int32_t *)gammaC->grad->data)[i];
        dgT[i] = ((int32_t *)gammaT->grad->data)[i];
        dbC[i] = ((int32_t *)betaC->grad->data)[i];
        dbT[i] = ((int32_t *)betaT->grad->data)[i];
    }
    float sC = symScaleOf(propC);
    float sT = symScaleOf(propT);
    float dgsC = symScaleOf(gammaC->grad);
    float dgsT = symScaleOf(gammaT->grad);

    freeQuantization(bqT);
    freeQuantization(fqT);
    freeReservedMemory(normShapeT);
    freeParameter(betaT);
    freeParameter(gammaT);
    freeTensor(propT);
    freeTensor(lossT);
    freeTensor(fwdT);
    freeQuantization(bqC);
    freeQuantization(fqC);
    freeReservedMemory(normShapeC);
    freeParameter(betaC);
    freeParameter(gammaC);
    freeTensor(propC);
    freeTensor(lossC);
    freeTensor(fwdC);

    TEST_ASSERT_EQUAL_FLOAT(sC, sT);
    TEST_ASSERT_EQUAL_FLOAT(dgsC, dgsT);
    for (size_t i = 0; i < 12; i++) {
        TEST_ASSERT_EQUAL_INT(dxC[i], dxT[i]);
    }
    for (size_t i = 0; i < 4; i++) {
        TEST_ASSERT_EQUAL_INT(dgC[i], dgT[i]);
        TEST_ASSERT_EQUAL_INT(dbC[i], dbT[i]);
    }
}

/* PR1c: default grads are FLOAT32; SYM via knob. A full-SYM profile
 * (forwardMath = propLossMath = storage = SYM_INT32) with the grad-storage
 * knob left NULL must no longer fall back to SYM_INT32 gamma/beta grads — the
 * factory default is now a hard-pinned FLOAT32, independent of propLossQ. */
void testFactoryDefaultGradStorageIsFloat32DespiteFullSymProfile(void) {
    size_t normShape[] = {4};
    layerNormInit_t init = {.normalizedShape = normShape, .numNormDims = 1, .eps = 1e-5f};

    quantization_t *symQ = quantizationInitSymInt32(HALF_AWAY);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, symQ);
    layer_t *layer = layerNormLayerInit(&init, &lq);
    layerNormConfig_t *cfg = layer->config->layerNorm;

    int gammaGradType = cfg->gamma->grad->quantization->type;
    int betaGradType = cfg->beta->grad->quantization->type;

    freeLayerNormLayer(layer);
    freeQuantization(symQ);

    TEST_ASSERT_EQUAL_INT_MESSAGE(FLOAT32, gammaGradType,
                                  "PR1c: default (NULL knob) gamma grad storage must be FLOAT32");
    TEST_ASSERT_EQUAL_INT_MESSAGE(FLOAT32, betaGradType,
                                  "PR1c: default (NULL knob) beta grad storage must be FLOAT32");
}

/* Full-SYM profile (forwardMath = backwardMath = storage = SYM_INT32) through
 * the Borrowing factory with the grad-storage knob explicitly set: gradInit
 * must yield SYM_INT32 grads when the caller opts in (PR1c: this is no longer
 * the factory default — see testFactoryDefaultGradStorageIsFloat32DespiteFullSymProfile
 * above), and a vtable backward on factory-built params must accumulate into
 * them. (The new validation rules are death paths — liveness-checked in this
 * task's inversion step, not Unity-testable.) */
void testFactoryFullSymProfileTrainsSymGrads(void) {
    size_t normShape[] = {4};
    layerNormInit_t init = {.normalizedShape = normShape, .numNormDims = 1, .eps = 1e-5f};

    quantization_t *symQ = quantizationInitSymInt32(HALF_AWAY);
    layerQuant_t lq = {.forwardMath = arithmeticFromQuantization(symQ),
                       .propLossMath = arithmeticFromQuantization(symQ),
                       .outputQ = symQ,
                       .propLossQ = symQ,
                       .weightStorage = symQ,
                       .biasStorage = symQ,
                       .weightGradStorage = symQ,
                       .biasGradStorage = symQ,
                       /* LayerNorm's true hardcode is DYNAMIC_RESCALE for BOTH
                        * gamma and beta (unlike Linear/Conv1d/Conv1dTransposed's
                        * FIXED_SCALE bias scheme) -- see LayerNorm.c
                        * initLayerNormConfig. */
                       .weightGradAccMode = OUT_ACC_DYNAMIC_RESCALE,
                       .biasGradAccMode = OUT_ACC_DYNAMIC_RESCALE};
    layer_t *layer = layerNormLayerInit(&init, &lq);
    layerNormConfig_t *cfg = layer->config->layerNorm;

    bool gradsSym = (cfg->gamma->grad->quantization->type == SYM_INT32) &&
                    (cfg->beta->grad->quantization->type == SYM_INT32);

    size_t dims[] = {2, 4};
    tensor_t *fwdIn =
        buildSymInt32TensorND(2, dims, (float[]){1.f, 2.f, 3.f, 4.f, 10.f, 20.f, 30.f, 40.f});
    tensor_t *loss = buildSymInt32TensorND(
        2, dims, (float[]){0.5f, -1.f, 0.25f, 0.75f, -0.5f, 1.5f, -0.25f, 1.f});
    tensor_t *propLoss = buildSymInt32TensorND(2, dims, NULL);

    layerFunctions[LAYERNORM].backward(layer, fwdIn, loss, propLoss, NULL);

    int32_t dbSum = 0;
    for (size_t i = 0; i < 4; i++) {
        int32_t v = ((int32_t *)cfg->beta->grad->data)[i];
        dbSum += (v < 0) ? -v : v;
    }
    float dxScale = symScaleOf(propLoss);

    freeTensor(propLoss);
    freeTensor(loss);
    freeTensor(fwdIn);
    freeLayerNormLayer(layer);
    freeQuantization(symQ);

    TEST_ASSERT_TRUE_MESSAGE(
        gradsSym, "explicit weightGradStorage/biasGradStorage knob must yield SYM_INT32 grads");
    TEST_ASSERT_TRUE_MESSAGE(dbSum > 0,
                             "backward must accumulate into the explicit-knob SYM grads");
    TEST_ASSERT_TRUE(dxScale > 0.0f && dxScale != 1.0f);
}

/* Mirror of the gamma/grad guard, one probe point down: layerNormBackwardFloat
 * writes propLoss->data (dx) via a raw float* cast too. Hand-wire propLoss as a
 * SYM_INT32-storage tensor (factory-constructible: SYM propLossQ + FLOAT32
 * propLossMath) while forwardInput/loss/gamma-param/gamma-grad/beta-grad all
 * stay FLOAT32 -- the pre-guard checks never inspect propLoss, so they let this
 * through. Mutation guard: without the propLoss dtype check, the raw float*
 * write reinterprets the int32 mantissa buffer (no overflow: same 4-byte width,
 * so no crash) and the child _exit(0)s instead of exit(1). Dropping the guard
 * flips this test GREEN->RED (exit-code mismatch, 0 != 1). */
void testBackwardFloatGuardsNonFloat32PropLoss(void) {
    size_t dims[] = {4};
    tensor_t *fwdIn = buildFloatTensorND(1, dims, (float[]){1.f, -1.f, 1.f, -1.f});
    tensor_t *loss = buildFloatTensorND(1, dims, (float[]){1.f, 2.f, 3.f, 4.f});
    tensor_t *propLoss = buildSymInt32TensorND(1, dims, NULL); /* SYM_INT32 storage */

    size_t ns[] = {4};
    parameter_t *gamma = buildFloatParam(1, ns, (float[]){1.f, 1.f, 1.f, 1.f});
    parameter_t *beta = buildFloatParam(1, ns, NULL);
    size_t *normShape = reserveMemory(sizeof(size_t));
    normShape[0] = 4;

    quantization_t *fq = quantizationInitFloat();
    quantization_t *bq = quantizationInitFloat();
    layerNormConfig_t cfg;
    initLayerNormConfig(&cfg, gamma, beta, normShape, 1, 1e-5f, fq, bq);
    layerConfig_t lcfg;
    layer_t layer = makeLayerNormLayer(&cfg, &lcfg);

    ASSERT_EXITS_WITH_FAILURE(layerNormBackward(&layer, fwdIn, loss, propLoss, NULL));

    freeQuantization(bq);
    freeQuantization(fq);
    freeReservedMemory(normShape);
    freeParameter(beta);
    freeParameter(gamma);
    freeTensor(propLoss);
    freeTensor(loss);
    freeTensor(fwdIn);
}

/* Backward addresses loss/propLoss through their OWN logical dims with forwardInput-derived
 * group indices, so both must match forwardInput's rank and logical dims (order may differ).
 * Valid [2,4] forwardInput; `loss`/`propLoss` are consumed; propLoss may be NULL. `expected`
 * is a substring of the gate's message. */
static void runBackwardShapeGuard(tensor_t *loss, tensor_t *propLoss, bool frozen,
                                  const char *expected) {
    size_t dims[] = {2, 4};
    tensor_t *fwdIn =
        buildFloatTensorND(2, dims, (float[]){1.f, -1.f, 2.f, -2.f, 3.f, -3.f, 4.f, -4.f});
    size_t ns[] = {4};
    parameter_t *gamma = buildFloatParam(1, ns, (float[]){1.f, 1.f, 1.f, 1.f});
    parameter_t *beta = buildFloatParam(1, ns, NULL);
    size_t *normShape = reserveMemory(sizeof(size_t));
    normShape[0] = 4;

    quantization_t *fq = quantizationInitFloat();
    quantization_t *bq = quantizationInitFloat();
    layerNormConfig_t cfg;
    initLayerNormConfig(&cfg, gamma, beta, normShape, 1, 1e-5f, fq, bq);
    layerConfig_t lcfg;
    layer_t layer = makeLayerNormLayer(&cfg, &lcfg);
    cfg.frozen = frozen;

    ASSERT_EXITS_WITH_OUTPUT(1, expected, layerNormBackward(&layer, fwdIn, loss, propLoss, NULL));

    freeQuantization(bq);
    freeQuantization(fq);
    freeReservedMemory(normShape);
    freeParameter(beta);
    freeParameter(gamma);
    if (propLoss != NULL) {
        freeTensor(propLoss);
    }
    freeTensor(loss);
    freeTensor(fwdIn);
}

void testBackwardRejectsLossShapeMismatch(void) {
    runBackwardShapeGuard(buildFloatTensorND(2, (size_t[]){1, 4}, NULL), NULL, false,
                          "loss logical dim 0 must be 2");
    /* The frozen dispatch passes the same gate. */
    runBackwardShapeGuard(buildFloatTensorND(2, (size_t[]){1, 4}, NULL), NULL, true,
                          "loss logical dim 0 must be 2");
    /* Same element count, different dims. */
    runBackwardShapeGuard(buildFloatTensorND(2, (size_t[]){4, 2}, NULL), NULL, false,
                          "loss logical dim 0 must be 2");
    runBackwardShapeGuard(buildFloatTensorND(2, (size_t[]){2, 4}, NULL),
                          buildFloatTensorND(2, (size_t[]){1, 4}, NULL), false,
                          "propLoss logical dim 0 must be 2");
}

/* The input's trailing logical dims must equal normalizedShape ({4}, or {2,4} when
 * numNormDims = 2), and the kernels place each element through the OUTPUT's own dims, so an
 * output whose rank or logical dims differ is an OOB write or a silent overwrite of wrapped
 * indices. Both tensors are consumed; `expected` is a substring of the gate's message. */
static void runForwardShapeGuard(tensor_t *in, tensor_t *out, size_t numNormDims,
                                 const char *expected) {
    size_t ns[] = {2, 4};
    const size_t *trailing = ns + 2 - numNormDims;
    parameter_t *gamma = buildFloatParam(numNormDims, trailing, NULL);
    parameter_t *beta = buildFloatParam(numNormDims, trailing, NULL);
    size_t *normShape = reserveMemory(numNormDims * sizeof(size_t));
    memcpy(normShape, trailing, numNormDims * sizeof(size_t));

    quantization_t *fq = quantizationInitFloat();
    quantization_t *bq = quantizationInitFloat();
    layerNormConfig_t cfg;
    initLayerNormConfig(&cfg, gamma, beta, normShape, numNormDims, 1e-5f, fq, bq);
    layerConfig_t lcfg;
    layer_t layer = makeLayerNormLayer(&cfg, &lcfg);

    ASSERT_EXITS_WITH_OUTPUT(1, expected, layerNormForward(&layer, in, out, NULL));

    freeQuantization(bq);
    freeQuantization(fq);
    freeReservedMemory(normShape);
    freeParameter(beta);
    freeParameter(gamma);
    freeTensor(out);
    freeTensor(in);
}

void testForwardRejectsShapeMismatch(void) {
    runForwardShapeGuard(buildFloatTensorND(2, (size_t[]){2, 3}, NULL),
                         buildFloatTensorND(2, (size_t[]){2, 3}, NULL), 1, "trailing dim 1 is 3");
    runForwardShapeGuard(buildFloatTensorND(1, (size_t[]){8}, NULL),
                         buildFloatTensorND(1, (size_t[]){8}, NULL), 2,
                         "numNormDims (2) exceeds input rank (1)");
    tensor_t *in = buildFloatTensorND(2, (size_t[]){2, 4}, NULL);
    runForwardShapeGuard(in, buildFloatTensorND(2, (size_t[]){2, 3}, NULL), 1,
                         "output logical dim 1 must be 4");
    /* Same element count, different dims. */
    in = buildFloatTensorND(2, (size_t[]){2, 4}, NULL);
    runForwardShapeGuard(in, buildFloatTensorND(2, (size_t[]){4, 2}, NULL), 1,
                         "output logical dim 0 must be 2");
    in = buildFloatTensorND(2, (size_t[]){2, 4}, NULL);
    runForwardShapeGuard(in, buildFloatTensorND(1, (size_t[]){8}, NULL), 1,
                         "output must have rank 2");
}

/* #465 counterpart: LayerNorm addresses the output through its OWN
 * orderOfDimensions, so a transposed output with the input's LOGICAL dims is
 * legal and must keep working -- the guard checks rank + logical dims only. */
void testForwardAcceptsTransposedOutputWithMatchingLogicalDims(void) {
    size_t dims[] = {2, 4};
    float xVals[8] = {1.f, 2.f, 3.f, 4.f, 10.f, 20.f, 30.f, 40.f};
    tensor_t *in = buildFloatTensorND(2, dims, xVals);
    tensor_t *outIdentity = buildFloatTensorND(2, dims, NULL);
    tensor_t *outTransposed = buildFloatTensorND(2, (size_t[]){4, 2}, NULL);
    transposeTensor(outTransposed, 0, 1); /* logical [2,4], order non-identity */
    size_t ns[] = {4};
    parameter_t *gamma = buildFloatParam(1, ns, (float[]){1.f, 2.f, 3.f, 4.f});
    parameter_t *beta = buildFloatParam(1, ns, (float[]){.5f, .5f, .5f, .5f});
    size_t *normShape = reserveMemory(sizeof(size_t));
    normShape[0] = 4;

    quantization_t *fq = quantizationInitFloat();
    quantization_t *bq = quantizationInitFloat();
    layerNormConfig_t cfg;
    initLayerNormConfig(&cfg, gamma, beta, normShape, 1, 1e-5f, fq, bq);
    layerConfig_t lcfg;
    layer_t layer = makeLayerNormLayer(&cfg, &lcfg);

    layerNormForward(&layer, in, outIdentity, NULL);
    layerNormForward(&layer, in, outTransposed, NULL);

    float expected[8];
    float got[8];
    for (size_t i = 0; i < 2; i++) {
        for (size_t j = 0; j < 4; j++) {
            expected[i * 4 + j] = ((float *)outIdentity->data)[i * 4 + j];
            size_t idx[] = {i, j};
            shape_t *s = outTransposed->shape;
            got[i * 4 + j] = ((float *)outTransposed->data)[calcElementIndexByIndices(
                2, s->dimensions, idx, s->orderOfDimensions)];
        }
    }

    freeQuantization(bq);
    freeQuantization(fq);
    freeReservedMemory(normShape);
    freeParameter(beta);
    freeParameter(gamma);
    freeTensor(outTransposed);
    freeTensor(outIdentity);
    freeTensor(in);

    TEST_ASSERT_EQUAL_FLOAT_ARRAY(expected, got, 8);
}

/* layerNormRequireSymWidth is static; exercise it through layerNormForward.
 * The INPUT tensor is built with qMaxBits=13, which exceeds the int12 operand
 * contract (ODT_SYM_OPERAND_QMAXBITS=12); the forward must exit(1). */
void testLayerNormSymRejectsOperandWiderThanInt12(void) {
    size_t dims[] = {2, 4};
    /* Build input with a width-13 qMaxBits — violates ODT_SYM_OPERAND_QMAXBITS. */
    size_t *inDims = reserveMemory(2 * sizeof(size_t));
    inDims[0] = 2;
    inDims[1] = 4;
    size_t *inOrder = reserveMemory(2 * sizeof(size_t));
    setOrderOfDimsForNewTensor(2, inOrder);
    shape_t *inShape = reserveMemory(sizeof(shape_t));
    setShape(inShape, inDims, 2, inOrder);
    quantization_t *wideQ = quantizationInitSymInt32WithBits(HALF_AWAY, 13);
    tensor_t *in = initTensor(inShape, wideQ, NULL);

    tensor_t *out = buildSymInt32TensorND(2, dims, NULL);

    size_t ns[] = {4};
    parameter_t *gamma = buildSymParam(1, ns, (float[]){1.f, 1.f, 1.f, 1.f});
    parameter_t *beta = buildSymParam(1, ns, (float[]){0.f, 0.f, 0.f, 0.f});
    size_t *normShape = reserveMemory(sizeof(size_t));
    normShape[0] = 4;

    quantization_t *fq = quantizationInitSymInt32(HALF_AWAY);
    quantization_t *bq = quantizationInitFloat();
    layerNormConfig_t cfg;
    initLayerNormConfig(&cfg, gamma, beta, normShape, 1, 1e-5f, fq, bq);
    layerConfig_t lcfg;
    layer_t layer = makeLayerNormLayer(&cfg, &lcfg);

    ASSERT_EXITS_WITH_FAILURE(layerNormForward(&layer, in, out, NULL));

    freeQuantization(bq);
    freeQuantization(fq);
    freeReservedMemory(normShape);
    freeParameter(beta);
    freeParameter(gamma);
    freeTensor(out);
    freeTensor(in);
}

/* #380 PR1 Task 3: create-time trainable knob (trainable_t). */
static layer_t *buildFloatLayerNormWithTrainable(trainable_t trainable) {
    size_t normShape[] = {4};
    layerNormInit_t init = {
        .normalizedShape = normShape, .numNormDims = 1, .eps = 0.0f, .trainable = trainable};

    quantization_t *q = quantizationInitFloat();
    layerQuant_t lq = {.forwardMath = arithmeticFromQuantization(q),
                       .propLossMath = arithmeticFromQuantization(q),
                       .outputQ = q,
                       .propLossQ = q,
                       .weightStorage = q,
                       .biasStorage = q};

    layer_t *layer = layerNormLayerInitOwning(&init, &lq);
    freeQuantization(q);
    return layer;
}

void testLayerNormFactoryFrozenElidesGrads(void) {
    layer_t *layer = buildFloatLayerNormWithTrainable(TRAINABLE_FALSE);
    layerNormConfig_t *cfg = layer->config->layerNorm;
    bool gammaGradNull = cfg->gamma->grad == NULL;
    bool betaGradNull = cfg->beta->grad == NULL;
    bool frozen = layerIsFrozen(layer);
    freeLayerNormLayer(layer);
    TEST_ASSERT_TRUE(gammaGradNull);
    TEST_ASSERT_TRUE(betaGradNull);
    TEST_ASSERT_TRUE(frozen);
}

void testLayerNormFactoryDefaultAllocatesGrads(void) {
    layer_t *layer = buildFloatLayerNormWithTrainable(TRAINABLE_DEFAULT);
    layerNormConfig_t *cfg = layer->config->layerNorm;
    bool gammaGradPresent = cfg->gamma->grad != NULL;
    bool betaGradPresent = cfg->beta->grad != NULL;
    bool frozen = layerIsFrozen(layer);
    freeLayerNormLayer(layer);
    TEST_ASSERT_TRUE(gammaGradPresent);
    TEST_ASSERT_TRUE(betaGradPresent);
    TEST_ASSERT_FALSE(frozen);
}

/* #380 PR1 Task 6: factory-frozen layer (grad == NULL, Task 1) -- layerNormBackward
 * must complete without dereferencing the (absent) grad buffers. Forked via the
 * death-test harness (DeathTest.h) so a missing/misplaced guard's SIGSEGV fails
 * only this test instead of taking down the whole suite. */
void testLayerNormBackwardFrozenFactoryLayerRunsWithoutGradBuffers(void) {
    layer_t *layer = buildFloatLayerNormWithTrainable(TRAINABLE_FALSE);
    bool gradStillNull = layer->config->layerNorm->gamma->grad == NULL &&
                         layer->config->layerNorm->beta->grad == NULL;

    size_t dims[] = {4};
    tensor_t *fwdIn = buildFloatTensorND(1, dims, (float[]){1.f, -1.f, 1.f, -1.f});
    tensor_t *loss = buildFloatTensorND(1, dims, (float[]){1.f, 2.f, 3.f, 4.f});
    tensor_t *propLoss = buildFloatTensorND(1, dims, NULL);

    ASSERT_EXITS_WITH(0, layerNormBackward(layer, fwdIn, loss, propLoss, NULL));

    freeTensor(propLoss);
    freeTensor(loss);
    freeTensor(fwdIn);
    freeLayerNormLayer(layer);

    TEST_ASSERT_TRUE(gradStillNull);
}

/* #380 PR2 Task 1: propLoss == NULL is a grads-only call -- dgamma/dbeta must
 * be computed exactly as with a real propLoss, and no dx memory may be
 * touched. Based on the testBackwardFloatFrozenTwinDxIdenticalGradsZero
 * fixture (dgamma/dbeta both gold-verified nonzero) into two independent
 * twins that are BOTH trainable; only the propLoss argument differs (twin A:
 * real buffer, twin B: literal NULL). loss is non-uniform per row (unlike
 * that fixture's all-ones) -- a uniform loss/gamma combination makes dx
 * identically zero (the per-group mean of the centered value is always 0),
 * which would make the propLossA non-degeneracy assertion below vacuous.
 * Pre-guard, twin B's call dereferences the NULL propLoss and crashes (RED);
 * post-guard, dgamma/dbeta match twin A's byte-for-byte and twin A's dx is
 * non-degenerate. */
void testBackwardFloatNullPropLossComputesGradsOnly(void) {
    size_t dims[] = {2, 2};
    tensor_t *fwdIn = buildFloatTensorND(2, dims, (float[]){-1.f, 1.f, 2.f, 4.f});
    tensor_t *loss = buildFloatTensorND(2, dims, (float[]){1.f, 2.f, 3.f, 4.f});
    tensor_t *propLossA = buildFloatTensorND(2, dims, NULL);

    size_t ns[] = {2};
    parameter_t *gammaA = buildFloatParam(1, ns, (float[]){1.f, 1.f});
    parameter_t *betaA = buildFloatParam(1, ns, NULL);
    parameter_t *gammaB = buildFloatParam(1, ns, (float[]){1.f, 1.f});
    parameter_t *betaB = buildFloatParam(1, ns, NULL);
    size_t *normShape = reserveMemory(sizeof(size_t));
    normShape[0] = 2;

    quantization_t *fq = quantizationInitFloat();
    quantization_t *bq = quantizationInitFloat();

    layerNormConfig_t cfgA;
    initLayerNormConfig(&cfgA, gammaA, betaA, normShape, 1, 1e-5f, fq, bq);
    layerConfig_t lcfgA;
    layer_t twinA = makeLayerNormLayer(&cfgA, &lcfgA);

    layerNormConfig_t cfgB;
    initLayerNormConfig(&cfgB, gammaB, betaB, normShape, 1, 1e-5f, fq, bq);
    layerConfig_t lcfgB;
    layer_t twinB = makeLayerNormLayer(&cfgB, &lcfgB);

    layerNormBackward(&twinA, fwdIn, loss, propLossA, NULL);
    layerNormBackward(&twinB, fwdIn, loss, NULL, NULL);

    bool gammaGradIdentical = memcmp(gammaA->grad->data, gammaB->grad->data,
                                     calcNumberOfBytesForData(gammaA->grad->quantization, 2)) == 0;
    bool betaGradIdentical = memcmp(betaA->grad->data, betaB->grad->data,
                                    calcNumberOfBytesForData(betaA->grad->quantization, 2)) == 0;
    bool propLossANonDegenerate = false;
    for (size_t i = 0; i < 4; i++) {
        if (((float *)propLossA->data)[i] != 0.0f) {
            propLossANonDegenerate = true;
        }
    }

    freeQuantization(bq);
    freeQuantization(fq);
    freeReservedMemory(normShape);
    freeParameter(betaB);
    freeParameter(gammaB);
    freeParameter(betaA);
    freeParameter(gammaA);
    freeTensor(propLossA);
    freeTensor(loss);
    freeTensor(fwdIn);

    TEST_ASSERT_TRUE_MESSAGE(
        gammaGradIdentical,
        "dgamma must be byte-identical between the real-propLoss and NULL-propLoss twins");
    TEST_ASSERT_TRUE_MESSAGE(
        betaGradIdentical,
        "dbeta must be byte-identical between the real-propLoss and NULL-propLoss twins");
    TEST_ASSERT_TRUE_MESSAGE(propLossANonDegenerate,
                             "twin A's dx must be non-degenerate (nonzero), proving the NULL "
                             "round only skipped dx");
}

/* #380 PR2 Task 1: SYM variant. Duplicates the
 * testSymBackwardFrozenTwinDxIdenticalGradsUntouched fixture into two
 * independent twins that are BOTH trainable; only the propLoss argument
 * differs. No propLoss-scale assertion here (unlike the frozen-twin SYM
 * test): when propLoss is NULL, pass B (dx requant + the propLoss scale
 * refresh) is skipped entirely for twin B -- there is nothing to compare
 * against twin A's refreshed scale. */
void testSymBackwardNullPropLossComputesGradsOnly(void) {
    size_t dims[] = {3, 4};
    size_t ns[] = {4};
    tensor_t *fwdIn = buildSymInt32TensorND(2, dims, input_layerNormSymBwd_bwdBase);
    tensor_t *loss = buildSymInt32TensorND(2, dims, lossGrad_layerNormSymBwd_bwdBase);
    tensor_t *propLossA = buildSymInt32TensorND(2, dims, NULL);

    parameter_t *gammaA = buildSymParam(1, ns, gamma_layerNormSymBwd_bwdBase);
    parameter_t *betaA = buildSymParam(1, ns, NULL);
    parameter_t *gammaB = buildSymParam(1, ns, gamma_layerNormSymBwd_bwdBase);
    parameter_t *betaB = buildSymParam(1, ns, NULL);
    size_t *normShape = reserveMemory(sizeof(size_t));
    normShape[0] = 4;

    quantization_t *fq = quantizationInitSymInt32(HALF_AWAY);
    quantization_t *bq = quantizationInitSymInt32(HALF_AWAY);

    layerNormConfig_t cfgA;
    initLayerNormConfig(&cfgA, gammaA, betaA, normShape, 1, 1e-5f, fq, bq);
    layerConfig_t lcfgA;
    layer_t twinA = makeLayerNormLayer(&cfgA, &lcfgA);

    layerNormConfig_t cfgB;
    initLayerNormConfig(&cfgB, gammaB, betaB, normShape, 1, 1e-5f, fq, bq);
    layerConfig_t lcfgB;
    layer_t twinB = makeLayerNormLayer(&cfgB, &lcfgB);

    layerNormBackward(&twinA, fwdIn, loss, propLossA, NULL);
    layerNormBackward(&twinB, fwdIn, loss, NULL, NULL);

    bool gammaGradIdentical = memcmp(gammaA->grad->data, gammaB->grad->data,
                                     calcNumberOfBytesForData(gammaA->grad->quantization, 4)) == 0;
    bool betaGradIdentical = memcmp(betaA->grad->data, betaB->grad->data,
                                    calcNumberOfBytesForData(betaA->grad->quantization, 4)) == 0;
    bool propLossANonDegenerate = false;
    for (size_t i = 0; i < 12; i++) {
        if (((int32_t *)propLossA->data)[i] != 0) {
            propLossANonDegenerate = true;
        }
    }

    freeQuantization(bq);
    freeQuantization(fq);
    freeReservedMemory(normShape);
    freeParameter(betaB);
    freeParameter(gammaB);
    freeParameter(betaA);
    freeParameter(gammaA);
    freeTensor(propLossA);
    freeTensor(loss);
    freeTensor(fwdIn);

    TEST_ASSERT_TRUE_MESSAGE(
        gammaGradIdentical,
        "dgamma must be byte-identical between the real-propLoss and NULL-propLoss twins");
    TEST_ASSERT_TRUE_MESSAGE(
        betaGradIdentical,
        "dbeta must be byte-identical between the real-propLoss and NULL-propLoss twins");
    TEST_ASSERT_TRUE_MESSAGE(propLossANonDegenerate,
                             "twin A's dx must be non-degenerate (nonzero), proving the NULL "
                             "round only skipped dx");
}

/* ---- BFP epic PR5 (R-N1/R-N2/R-N3): native ARITH_BFP forward ----
 *
 * These replace the PR2 Task 9 guard test (forward rejects ARITH_BFP): the
 * dispatch no longer fails fast on ARITH_BFP, it takes the native arm. That
 * test's sibling assertion -- a BFP forwardQ DERIVES ARITH_BFP through the
 * ordinary config path -- is inherited here: every gold test below asserts it
 * before running, so the arm cannot be reached by hand-setting alone. */

/* Packed BFP wire from explicit codes + per-group exponents (the sanctioned
 * fixture route: byteConversion pack + exponent memcpy, arithmetic-bfp.md §5.7
 * inventory). Writing the payload directly instead of quantizing keeps the
 * fixture independent of the quantizer and pins the exponents the kernel
 * borrows. initTensor is right HERE because these are PACKED wires, not the
 * funnel's unpacked scratch form. */
static tensor_t *buildBfpWireWithCodesLn(size_t const *dims, size_t numDims, uint8_t mantissaBits,
                                         uint8_t exponentBits, size_t numGroups, size_t groupSize,
                                         int32_t const *codes, uint8_t const *exponents) {
    quantization_t *q = (groupSize == 0)
                            ? quantizationInitBfp(mantissaBits, exponentBits, HALF_AWAY)
                            : quantizationInitBfpGrouped(mantissaBits, exponentBits, HALF_AWAY,
                                                         numGroups, groupSize);
    size_t *shapeDims = reserveMemory(numDims * sizeof(size_t));
    memcpy(shapeDims, dims, numDims * sizeof(size_t));
    size_t *order = reserveMemory(numDims * sizeof(size_t));
    setOrderOfDimsForNewTensor(numDims, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, shapeDims, numDims, order);
    tensor_t *t = initTensor(shape, q, NULL);
    size_t n = calcNumberOfElementsByTensor(t);
    int32_t packSrc[n]; /* byteConversion takes a mutable source */
    memcpy(packSrc, codes, n * sizeof(int32_t));
    byteConversion((uint8_t *)packSrc, 32, t->data, mantissaBits, n);
    bfpQConfig_t *qc = t->quantization->qConfig;
    memcpy(qc->exponents, exponents, qc->numGroups);
    return t;
}

/* buildBfpParamFloatGrad's codes-taking twin: a BFP-stored gamma/beta with a
 * FLOAT32 grad (the forward never touches grads). */
static parameter_t *buildBfpParamWithCodes(size_t len, uint8_t mantissaBits, uint8_t exponentBits,
                                           size_t numGroups, size_t groupSize, int32_t const *codes,
                                           uint8_t const *exponents) {
    size_t dims[1] = {len};
    tensor_t *p = buildBfpWireWithCodesLn(dims, 1, mantissaBits, exponentBits, numGroups, groupSize,
                                          codes, exponents);
    return parameterInit(p, gradInitFloat(p, NULL));
}

/* LN-A's input wire (grouped {4, 2}, four DIFFERENT stored exponents, so every
 * norm group's segment-fold crosses a block boundary). */
static tensor_t *buildLnBfpAInput(size_t const *dims) {
    return buildBfpWireWithCodesLn(dims, 2, (uint8_t)kLnBfpAXMantissaBits,
                                   (uint8_t)kLnBfpAXExponentBits, (size_t)kLnBfpAXNumGroups,
                                   (size_t)kLnBfpAXGroupSize, kLnBfpAXCodes, kLnBfpAXExponents);
}

/* A freshly zero-seeded produced wire (all-zero codes, all-bias exponents), so
 * every emitted code and exponent below comes from the OUT_WRITE epilogue and
 * not from a leftover fixture state. */
static tensor_t *buildLnBfpOutputWire(size_t const *dims) {
    return buildBfpWireWithCodesLn(dims, 2, (uint8_t)kLnBfpAOutMantissaBits,
                                   (uint8_t)kLnBfpAOutExponentBits, (size_t)kLnBfpAOutNumGroups,
                                   (size_t)kLnBfpAOutGroupSize, kLnBfpAOutZeroCodes,
                                   kLnBfpAOutZeroExponents);
}

static parameter_t *buildLnBfpAGamma(void) {
    return buildBfpParamWithCodes(4, (uint8_t)kLnBfpAGammaMantissaBits,
                                  (uint8_t)kLnBfpAGammaExponentBits, (size_t)kLnBfpAGammaNumGroups,
                                  (size_t)kLnBfpAGammaGroupSize, kLnBfpAGammaCodes,
                                  kLnBfpAGammaExponents);
}

static parameter_t *buildLnBfpABeta(void) {
    return buildBfpParamWithCodes(4, (uint8_t)kLnBfpABetaMantissaBits,
                                  (uint8_t)kLnBfpABetaExponentBits, (size_t)kLnBfpABetaNumGroups,
                                  (size_t)kLnBfpABetaGroupSize, kLnBfpABetaCodes,
                                  kLnBfpABetaExponents);
}

/* The primary oracle: all three operands BFP-STORED, so the funnel borrows
 * their grids zero-copy and the kernel folds on the fixture's own exponents.
 * Pins the mean's segment fold, the grouped gamma indexed by the INNER index
 * j (not the input's physical offset), the per-tensor beta, and the OUT_WRITE
 * epilogue's fresh exponent derivation at the NARROWER wire width (m = 6). */
void testLayerNormForwardBfpGoldAllBfpOperands(void) {
    size_t dims[2] = {(size_t)kLnBfpRows, (size_t)kLnBfpCols};
    tensor_t *in = buildLnBfpAInput(dims);
    tensor_t *out = buildLnBfpOutputWire(dims);
    parameter_t *gamma = buildLnBfpAGamma();
    parameter_t *beta = buildLnBfpABeta();
    size_t *normShape = reserveMemory(sizeof(size_t));
    normShape[0] = 4;

    layerNormConfig_t cfg;
    initLayerNormConfig(&cfg, gamma, beta, normShape, (size_t)kLnBfpNumNormDims, kLnBfpEps,
                        in->quantization, in->quantization);
    /* Derived through the ordinary config path -- pins that the flip holds. */
    TEST_ASSERT_EQUAL_INT(ARITH_BFP, cfg.forwardMath.type);
    cfg.forwardMath.roundingMode = HALF_AWAY;
    cfg.outputQ = out->quantization;
    layerConfig_t lcfg;
    layer_t layer = makeLayerNormLayer(&cfg, &lcfg);

    layerNormForward(&layer, in, out, NULL);

    /* 8 = kLnBfpRows * kLnBfpCols, 4 = kLnBfpAOutNumGroups (literal sizes: a
     * static-const bound would make these VLAs). */
    int32_t got[8];
    uint8_t gotExps[4];
    bfpQConfig_t *outQC = out->quantization->qConfig;
    unpackSignExtend(out->data, outQC->mantissaBits, 0, got, 8);
    memcpy(gotExps, outQC->exponents, outQC->numGroups);

    freeReservedMemory(normShape);
    freeParameter(beta);
    freeParameter(gamma);
    freeTensor(out);
    freeTensor(in);

    TEST_ASSERT_EQUAL_INT32_ARRAY(kLnBfpAOutCodes, got, 8);
    TEST_ASSERT_EQUAL_UINT8_ARRAY(kLnBfpAOutExponents, gotExps, 4);
}

/* R-N1 staging: FLOAT32-stored operands are quantized into per-tensor BFP
 * scratch at the ANCHOR widths -- the layer's own produced-wire config
 * (outputQ, m = 6 here), not the operand's own width and not a hardcoded 8.
 * The generator asserts that staging at m = 8 instead changes these codes, so
 * this test pins BOTH the .bfpStage wiring for all three operands AND the
 * anchor widths. */
void testLayerNormForwardBfpGoldStagedFloat32Operands(void) {
    size_t dims[2] = {(size_t)kLnBfpRows, (size_t)kLnBfpCols};
    tensor_t *out = buildLnBfpOutputWire(dims);
    tensor_t *in = buildFloatTensorND(2, dims, kLnBfpBXValues);
    size_t ns[1] = {4};
    parameter_t *gamma = buildFloatParam(1, ns, kLnBfpBGammaValues);
    parameter_t *beta = buildFloatParam(1, ns, kLnBfpBBetaValues);
    size_t *normShape = reserveMemory(sizeof(size_t));
    normShape[0] = 4;

    layerNormConfig_t cfg;
    /* The produced wire IS the config's forwardQ here, so outputQ (the staging
     * anchor) comes straight out of the ordinary config path. */
    initLayerNormConfig(&cfg, gamma, beta, normShape, (size_t)kLnBfpNumNormDims, kLnBfpEps,
                        out->quantization, out->quantization);
    TEST_ASSERT_EQUAL_INT(ARITH_BFP, cfg.forwardMath.type);
    cfg.forwardMath.roundingMode = HALF_AWAY;
    layerConfig_t lcfg;
    layer_t layer = makeLayerNormLayer(&cfg, &lcfg);

    layerNormForward(&layer, in, out, NULL);

    /* 8 = kLnBfpRows * kLnBfpCols, 4 = kLnBfpAOutNumGroups (literal sizes: a
     * static-const bound would make these VLAs). */
    int32_t got[8];
    uint8_t gotExps[4];
    bfpQConfig_t *outQC = out->quantization->qConfig;
    unpackSignExtend(out->data, outQC->mantissaBits, 0, got, 8);
    memcpy(gotExps, outQC->exponents, outQC->numGroups);

    freeReservedMemory(normShape);
    freeParameter(beta);
    freeParameter(gamma);
    freeTensor(in);
    freeTensor(out);

    TEST_ASSERT_EQUAL_INT32_ARRAY(kLnBfpBOutCodes, got, 8);
    TEST_ASSERT_EQUAL_UINT8_ARRAY(kLnBfpBOutExponents, gotExps, 4);
}

/* Fake-quant pin: the native ARITH_BFP forward and the ARITH_FLOAT32
 * (dequant-everything) forward must produce the BYTE-IDENTICAL wire on LN-A.
 * Equality holds because LN-A is grid-exact -- every dequant is a small dyadic
 * rational and every segment partial sum is exact, which the generator asserts
 * by comparing the BFP segment-fold mean against the FLOAT32 sequential-sum
 * mean bit-for-bit -- so both stats paths yield identical float32 mean/var, and
 * the per-element normalize/affine sequences of the two kernels are textually
 * parallel. Only the arithmetic slot differs between the two runs. */
void testLayerNormForwardBfpFakeQuantPinTwin(void) {
    size_t dims[2] = {(size_t)kLnBfpRows, (size_t)kLnBfpCols};
    tensor_t *in = buildLnBfpAInput(dims);
    tensor_t *outNative = buildLnBfpOutputWire(dims);
    tensor_t *outFake = buildLnBfpOutputWire(dims);
    parameter_t *gamma = buildLnBfpAGamma();
    parameter_t *beta = buildLnBfpABeta();
    size_t *normShape = reserveMemory(sizeof(size_t));
    normShape[0] = 4;

    layerNormConfig_t cfg;
    initLayerNormConfig(&cfg, gamma, beta, normShape, (size_t)kLnBfpNumNormDims, kLnBfpEps,
                        in->quantization, in->quantization);
    TEST_ASSERT_EQUAL_INT(ARITH_BFP, cfg.forwardMath.type);
    cfg.forwardMath.roundingMode = HALF_AWAY;
    cfg.outputQ = outNative->quantization;
    layerConfig_t lcfg;
    layer_t layer = makeLayerNormLayer(&cfg, &lcfg);

    layerNormForward(&layer, in, outNative, NULL);

    cfg.forwardMath = (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY};
    layerNormForward(&layer, in, outFake, NULL);

    size_t payloadBytes = calcNumberOfBytesForData(outNative->quantization, 8);
    bfpQConfig_t *nativeQC = outNative->quantization->qConfig;
    bfpQConfig_t *fakeQC = outFake->quantization->qConfig;
    bool payloadIdentical = memcmp(outNative->data, outFake->data, payloadBytes) == 0;
    bool exponentsIdentical =
        memcmp(nativeQC->exponents, fakeQC->exponents, nativeQC->numGroups) == 0;
    /* Guard against a vacuous pass: an all-zero wire would satisfy both. */
    bool nativeNonDegenerate = false;
    for (size_t i = 0; i < payloadBytes; i++) {
        if (((uint8_t *)outNative->data)[i] != 0) {
            nativeNonDegenerate = true;
        }
    }

    freeReservedMemory(normShape);
    freeParameter(beta);
    freeParameter(gamma);
    freeTensor(outFake);
    freeTensor(outNative);
    freeTensor(in);

    TEST_ASSERT_TRUE_MESSAGE(nativeNonDegenerate,
                             "the native wire must be non-degenerate for the twin to mean "
                             "anything");
    TEST_ASSERT_TRUE_MESSAGE(payloadIdentical,
                             "native ARITH_BFP and fake-quant ARITH_FLOAT32 must emit the same "
                             "packed payload on a grid-exact fixture");
    TEST_ASSERT_TRUE_MESSAGE(exponentsIdentical,
                             "native ARITH_BFP and fake-quant ARITH_FLOAT32 must derive the same "
                             "wire exponents on a grid-exact fixture");
}

/* ---- BFP epic PR5 Task 3 (R-N1/R-N4): native ARITH_BFP backward ---- */

/* LN-C's dy wire: same grid numbers as LN-A's input (m = 8, e = 8, {4, 2} --
 * the generator pins LN_C_DY_QC to those values), its own codes/exponents. */
static tensor_t *buildLnBfpCDy(size_t const *dims) {
    return buildBfpWireWithCodesLn(dims, 2, (uint8_t)kLnBfpAXMantissaBits,
                                   (uint8_t)kLnBfpAXExponentBits, (size_t)kLnBfpAXNumGroups,
                                   (size_t)kLnBfpAXGroupSize, kLnBfpCDyCodes, kLnBfpCDyExponents);
}

/* The backward oracle: all operands BFP-stored, gamma/beta with the default
 * FLOAT32 grads. dgamma/dbeta gold is EXACT (the ACC epilogue's float raw
 * added into a zeroed FLOAT32 grad is plain float32 addition), so the grads
 * are asserted byte-identical; dx goes through the OUT_WRITE pack at the
 * propLossQ geometry (m = 6, {4, 2}) and is asserted code+exponent equal. */
void testLayerNormBackwardBfpGoldAllBfpOperands(void) {
    size_t dims[2] = {(size_t)kLnBfpRows, (size_t)kLnBfpCols};
    tensor_t *in = buildLnBfpAInput(dims);
    tensor_t *loss = buildLnBfpCDy(dims);
    tensor_t *propLoss = buildLnBfpOutputWire(dims);
    parameter_t *gamma = buildLnBfpAGamma();
    parameter_t *beta = buildLnBfpABeta();
    size_t *normShape = reserveMemory(sizeof(size_t));
    normShape[0] = 4;

    layerNormConfig_t cfg;
    initLayerNormConfig(&cfg, gamma, beta, normShape, (size_t)kLnBfpNumNormDims, kLnBfpEps,
                        in->quantization, in->quantization);
    /* Derived through the ordinary config path -- pins that the flip holds. */
    TEST_ASSERT_EQUAL_INT(ARITH_BFP, cfg.propLossMath.type);
    cfg.propLossMath.roundingMode = HALF_AWAY;
    cfg.propLossQ = propLoss->quantization;
    layerConfig_t lcfg;
    layer_t layer = makeLayerNormLayer(&cfg, &lcfg);

    layerNormBackward(&layer, in, loss, propLoss, NULL);

    float gotDgamma[4];
    float gotDbeta[4];
    memcpy(gotDgamma, gamma->grad->data, sizeof(gotDgamma));
    memcpy(gotDbeta, beta->grad->data, sizeof(gotDbeta));
    /* 8 = kLnBfpRows * kLnBfpCols, 4 = kLnBfpAOutNumGroups (literal sizes: a
     * static-const bound would make these VLAs). */
    int32_t gotDx[8];
    uint8_t gotDxExps[4];
    bfpQConfig_t *plQC = propLoss->quantization->qConfig;
    unpackSignExtend(propLoss->data, plQC->mantissaBits, 0, gotDx, 8);
    memcpy(gotDxExps, plQC->exponents, plQC->numGroups);

    freeReservedMemory(normShape);
    freeParameter(beta);
    freeParameter(gamma);
    freeTensor(propLoss);
    freeTensor(loss);
    freeTensor(in);

    TEST_ASSERT_EQUAL_MEMORY(kLnBfpCDgamma, gotDgamma, 4 * sizeof(float));
    TEST_ASSERT_EQUAL_MEMORY(kLnBfpCDbeta, gotDbeta, 4 * sizeof(float));
    TEST_ASSERT_EQUAL_INT32_ARRAY(kLnBfpCDxCodes, gotDx, 8);
    TEST_ASSERT_EQUAL_UINT8_ARRAY(kLnBfpCDxExponents, gotDxExps, 4);
}

/* propLoss == NULL (#380 PR2): grads-only call -- the dx op is skipped, the
 * two grad ops still run and land the EXACT gold increments. propLossQ stays
 * the init-derived BFP config: with all-BFP operands the anchor is only
 * type-checked (nothing stages), but R-N1 still requires it. */
void testLayerNormBackwardBfpNullPropLossComputesGradsOnly(void) {
    size_t dims[2] = {(size_t)kLnBfpRows, (size_t)kLnBfpCols};
    tensor_t *in = buildLnBfpAInput(dims);
    tensor_t *loss = buildLnBfpCDy(dims);
    parameter_t *gamma = buildLnBfpAGamma();
    parameter_t *beta = buildLnBfpABeta();
    size_t *normShape = reserveMemory(sizeof(size_t));
    normShape[0] = 4;

    layerNormConfig_t cfg;
    initLayerNormConfig(&cfg, gamma, beta, normShape, (size_t)kLnBfpNumNormDims, kLnBfpEps,
                        in->quantization, in->quantization);
    TEST_ASSERT_EQUAL_INT(ARITH_BFP, cfg.propLossMath.type);
    cfg.propLossMath.roundingMode = HALF_AWAY;
    layerConfig_t lcfg;
    layer_t layer = makeLayerNormLayer(&cfg, &lcfg);

    layerNormBackward(&layer, in, loss, NULL, NULL);

    float gotDgamma[4];
    float gotDbeta[4];
    memcpy(gotDgamma, gamma->grad->data, sizeof(gotDgamma));
    memcpy(gotDbeta, beta->grad->data, sizeof(gotDbeta));

    freeReservedMemory(normShape);
    freeParameter(beta);
    freeParameter(gamma);
    freeTensor(loss);
    freeTensor(in);

    TEST_ASSERT_EQUAL_MEMORY(kLnBfpCDgamma, gotDgamma, 4 * sizeof(float));
    TEST_ASSERT_EQUAL_MEMORY(kLnBfpCDbeta, gotDbeta, 4 * sizeof(float));
}

/* frozen (#380): the two grad ops are skipped entirely -- gamma/beta carry
 * NO grad tensors here (parameterInit(p, NULL), the factory-elision shape),
 * so any grad-op dispatch would dereference NULL. The dx op still runs and
 * must hit the same gold wire (mirror of the SYM frozen-twin idiom). */
void testLayerNormBackwardBfpFrozenSkipsGrads(void) {
    size_t dims[2] = {(size_t)kLnBfpRows, (size_t)kLnBfpCols};
    tensor_t *in = buildLnBfpAInput(dims);
    tensor_t *loss = buildLnBfpCDy(dims);
    tensor_t *propLoss = buildLnBfpOutputWire(dims);
    size_t gdims[1] = {4};
    tensor_t *gammaT = buildBfpWireWithCodesLn(
        gdims, 1, (uint8_t)kLnBfpAGammaMantissaBits, (uint8_t)kLnBfpAGammaExponentBits,
        (size_t)kLnBfpAGammaNumGroups, (size_t)kLnBfpAGammaGroupSize, kLnBfpAGammaCodes,
        kLnBfpAGammaExponents);
    parameter_t *gamma = parameterInit(gammaT, NULL);
    tensor_t *betaT = buildBfpWireWithCodesLn(
        gdims, 1, (uint8_t)kLnBfpABetaMantissaBits, (uint8_t)kLnBfpABetaExponentBits,
        (size_t)kLnBfpABetaNumGroups, (size_t)kLnBfpABetaGroupSize, kLnBfpABetaCodes,
        kLnBfpABetaExponents);
    parameter_t *beta = parameterInit(betaT, NULL);
    size_t *normShape = reserveMemory(sizeof(size_t));
    normShape[0] = 4;

    layerNormConfig_t cfg;
    initLayerNormConfig(&cfg, gamma, beta, normShape, (size_t)kLnBfpNumNormDims, kLnBfpEps,
                        in->quantization, in->quantization);
    TEST_ASSERT_EQUAL_INT(ARITH_BFP, cfg.propLossMath.type);
    cfg.propLossMath.roundingMode = HALF_AWAY;
    cfg.propLossQ = propLoss->quantization;
    cfg.frozen = true;
    layerConfig_t lcfg;
    layer_t layer = makeLayerNormLayer(&cfg, &lcfg);

    layerNormBackward(&layer, in, loss, propLoss, NULL);

    int32_t gotDx[8];
    uint8_t gotDxExps[4];
    bfpQConfig_t *plQC = propLoss->quantization->qConfig;
    unpackSignExtend(propLoss->data, plQC->mantissaBits, 0, gotDx, 8);
    memcpy(gotDxExps, plQC->exponents, plQC->numGroups);

    freeReservedMemory(normShape);
    freeParameter(beta);
    freeParameter(gamma);
    freeTensor(propLoss);
    freeTensor(loss);
    freeTensor(in);

    TEST_ASSERT_EQUAL_INT32_ARRAY(kLnBfpCDxCodes, gotDx, 8);
    TEST_ASSERT_EQUAL_UINT8_ARRAY(kLnBfpCDxExponents, gotDxExps, 4);
}

/* ACC semantics across microbatch calls: a second identical backward must
 * ADD the same float increment again. inc + inc is exact in float32 (an
 * exponent bump, no rounding), so the doubled gold is asserted byte-exact. */
void testLayerNormBackwardBfpGradsAccumulateAcrossCalls(void) {
    size_t dims[2] = {(size_t)kLnBfpRows, (size_t)kLnBfpCols};
    tensor_t *in = buildLnBfpAInput(dims);
    tensor_t *loss = buildLnBfpCDy(dims);
    tensor_t *propLoss = buildLnBfpOutputWire(dims);
    parameter_t *gamma = buildLnBfpAGamma();
    parameter_t *beta = buildLnBfpABeta();
    size_t *normShape = reserveMemory(sizeof(size_t));
    normShape[0] = 4;

    layerNormConfig_t cfg;
    initLayerNormConfig(&cfg, gamma, beta, normShape, (size_t)kLnBfpNumNormDims, kLnBfpEps,
                        in->quantization, in->quantization);
    TEST_ASSERT_EQUAL_INT(ARITH_BFP, cfg.propLossMath.type);
    cfg.propLossMath.roundingMode = HALF_AWAY;
    cfg.propLossQ = propLoss->quantization;
    layerConfig_t lcfg;
    layer_t layer = makeLayerNormLayer(&cfg, &lcfg);

    layerNormBackward(&layer, in, loss, propLoss, NULL);
    layerNormBackward(&layer, in, loss, propLoss, NULL);

    float gotDgamma[4];
    float gotDbeta[4];
    memcpy(gotDgamma, gamma->grad->data, sizeof(gotDgamma));
    memcpy(gotDbeta, beta->grad->data, sizeof(gotDbeta));

    freeReservedMemory(normShape);
    freeParameter(beta);
    freeParameter(gamma);
    freeTensor(propLoss);
    freeTensor(loss);
    freeTensor(in);

    float expDgamma[4];
    float expDbeta[4];
    for (size_t i = 0; i < 4; i++) {
        expDgamma[i] = kLnBfpCDgamma[i] + kLnBfpCDgamma[i];
        expDbeta[i] = kLnBfpCDbeta[i] + kLnBfpCDbeta[i];
    }
    TEST_ASSERT_EQUAL_MEMORY(expDgamma, gotDgamma, 4 * sizeof(float));
    TEST_ASSERT_EQUAL_MEMORY(expDbeta, gotDbeta, 4 * sizeof(float));
}

/* R-P7d "narrowed, not removed": pinning propLossMath to ARITH_FLOAT32 over
 * BFP-stored wires still dies in the float arm's raw-cast guards -- the BFP
 * arm did not open a silent fall-through for mismatched storage. */
void testLayerNormBackwardFloat32PinnedStillRejectsBfpWires(void) {
    size_t dims[2] = {(size_t)kLnBfpRows, (size_t)kLnBfpCols};
    tensor_t *in = buildLnBfpAInput(dims);
    tensor_t *loss = buildLnBfpCDy(dims);
    tensor_t *propLoss = buildLnBfpOutputWire(dims);
    parameter_t *gamma = buildLnBfpAGamma();
    parameter_t *beta = buildLnBfpABeta();
    size_t *normShape = reserveMemory(sizeof(size_t));
    normShape[0] = 4;

    layerNormConfig_t cfg;
    initLayerNormConfig(&cfg, gamma, beta, normShape, (size_t)kLnBfpNumNormDims, kLnBfpEps,
                        in->quantization, in->quantization);
    cfg.propLossMath = (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY};
    layerConfig_t lcfg;
    layer_t layer = makeLayerNormLayer(&cfg, &lcfg);

    ASSERT_EXITS_WITH_FAILURE(layerNormBackward(&layer, in, loss, propLoss, NULL));

    freeReservedMemory(normShape);
    freeParameter(beta);
    freeParameter(gamma);
    freeTensor(propLoss);
    freeTensor(loss);
    freeTensor(in);
}

/* ---- BFP epic PR5 Task 6: factory gates (coherence rules + param geometry) ---- */

/* Dequant a packed BFP tensor through its OWN grid (code * 2^(E - bias)). The
 * assertion form for FACTORY-built params, whose codes and exponents come out
 * of the quantizer rather than a fixture, so nothing may be hardcoded. */
static void dequantBfpTensorLn(tensor_t *t, float *out) {
    bfpQConfig_t *qc = t->quantization->qConfig;
    size_t n = calcNumberOfElementsByTensor(t);
    int32_t codes[n];
    unpackSignExtend(t->data, qc->mantissaBits, 0, codes, n);
    size_t gsz = (qc->groupSize == 0) ? n : qc->groupSize;
    for (size_t i = 0; i < n; i++) {
        out[i] = (float)codes[i] * bfpGroupScale(qc, i / gsz);
    }
}

/* Reference LayerNorm over already-dequantized floats with gamma=1 / beta=0 --
 * the factory's own init constants, so this doubles as an end-to-end check
 * that the constant fills landed on the BFP grid. */
static void referenceNormOnesZeros(const float *xs, size_t G, size_t N, float eps, float *out) {
    for (size_t g = 0; g < G; g++) {
        float mean = 0.f;
        for (size_t j = 0; j < N; j++) {
            mean += xs[g * N + j];
        }
        mean /= (float)N;
        float var = 0.f;
        for (size_t j = 0; j < N; j++) {
            float d = xs[g * N + j] - mean;
            var += d * d;
        }
        var /= (float)N;
        float inv = 1.f / sqrtf(var + eps);
        for (size_t j = 0; j < N; j++) {
            out[g * N + j] = (xs[g * N + j] - mean) * inv;
        }
    }
}

/* The capstone shape Task 7 depends on: ONE grouped BFP config through
 * layerQuantInitUniform derives all four math slots ARITH_BFP and aliases every
 * storage slot, and the factory must accept it end to end. Pins the derived
 * param geometry ({2, 2} from 4 elements / groupSize 2), the EXACT all-ones
 * gamma (1.0 = 64 * 2^-6 at m = 8 -- a grid point, so the dequant is exact),
 * beta's absMax == 0 zero-state (codes 0, every stored exponent = bias), and a
 * native forward over a BFP wire. */
void testFactoryUniformBfpProfileBuildsAndForwards(void) {
    size_t normShape[] = {4};
    layerNormInit_t init = {.normalizedShape = normShape, .numNormDims = 1, .eps = 0.0f};

    quantization_t *bfpQ = quantizationInitBfpGrouped(8, 8, HALF_AWAY, 2, 2);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, bfpQ);

    layer_t *layer = layerNormLayerInit(&init, &lq);
    layerNormConfig_t *cfg = layer->config->layerNorm;

    tensor_t *gammaT = cfg->gamma->param;
    tensor_t *betaT = cfg->beta->param;
    bool gammaBfp = (gammaT->quantization->type == BFP);
    bool betaBfp = (betaT->quantization->type == BFP);
    bfpQConfig_t *gQC = gammaT->quantization->qConfig;
    bfpQConfig_t *bQC = betaT->quantization->qConfig;
    size_t gammaGroups = gQC->numGroups;
    size_t gammaGroupSize = gQC->groupSize;

    float gammaVals[4];
    float betaVals[4];
    dequantBfpTensorLn(gammaT, gammaVals);
    dequantBfpTensorLn(betaT, betaVals);
    bool betaZeroState = true;
    for (size_t g = 0; g < bQC->numGroups; g++) {
        if (bQC->exponents[g] != (uint8_t)bfpExponentBias(bQC)) {
            betaZeroState = false;
        }
    }

    /* Forward over BFP wires: shape {4} == normalizedShape, so G = 1, N = 4. */
    size_t dims[] = {4};
    tensor_t *in = buildBfpWireWithCodesLn(dims, 1, 8, 8, 2, 2, (int32_t[]){1, 3, 2, -1},
                                           (uint8_t[]){127, 128});
    tensor_t *out = buildBfpWireWithCodesLn(dims, 1, 8, 8, 2, 2, (int32_t[]){0, 0, 0, 0},
                                            (uint8_t[]){127, 127});
    layerNormForward(layer, in, out, NULL);

    bool outBfp = (out->quantization->type == BFP);
    float xs[4];
    float ys[4];
    dequantBfpTensorLn(in, xs);
    dequantBfpTensorLn(out, ys);
    float expected[4];
    referenceNormOnesZeros(xs, 1, 4, 1e-5f, expected);
    bool outNonDegenerate = false;
    for (size_t i = 0; i < 4; i++) {
        if (ys[i] != 0.f) {
            outNonDegenerate = true;
        }
    }

    freeTensor(out);
    freeTensor(in);
    freeLayerNormLayer(layer);
    freeQuantization(bfpQ);

    TEST_ASSERT_TRUE_MESSAGE(gammaBfp, "uniform BFP profile must give gamma BFP storage");
    TEST_ASSERT_TRUE_MESSAGE(betaBfp, "uniform BFP profile must give beta BFP storage");
    TEST_ASSERT_EQUAL_UINT_MESSAGE(2, gammaGroups, "gamma numGroups is DERIVED from 4 / 2");
    TEST_ASSERT_EQUAL_UINT_MESSAGE(2, gammaGroupSize, "gamma groupSize comes from the template");
    for (size_t i = 0; i < 4; i++) {
        /* BIT-exact, not a tolerance: 1.0 is a BFP grid point at m = 8
         * (code 64, stored exponent bias - 6) and 0.0 is the zero-state. */
        TEST_ASSERT_TRUE_MESSAGE(gammaVals[i] == 1.f, "gamma must dequant to EXACTLY 1.0");
        TEST_ASSERT_TRUE_MESSAGE(betaVals[i] == 0.f, "beta must dequant to EXACTLY 0.0");
    }
    TEST_ASSERT_TRUE_MESSAGE(betaZeroState, "all-zero beta must hit the absMax == 0 zero-state");
    TEST_ASSERT_TRUE(outBfp);
    TEST_ASSERT_TRUE_MESSAGE(outNonDegenerate, "the produced wire must not be all-zero");
    for (size_t i = 0; i < 4; i++) {
        TEST_ASSERT_FLOAT_WITHIN(0.02f, expected[i], ys[i]);
    }
}

/* R-N6: a grouped BFP storage template's numGroups is a shape-agnostic guess
 * (one layerQuant_t is shared across a whole model), so only its groupSize is
 * honored and numGroups is derived from THIS parameter's element count.
 * Passing the template's numGroups through would die at initTensor's attach
 * validation instead. */
void testFactoryBfpGammaGeometryDerivedFromParamLength(void) {
    /* (a) a {4, 3} template (a 12-element guess) against a 6-element param. */
    size_t shape6[] = {6};
    layerNormInit_t init6 = {.normalizedShape = shape6, .numNormDims = 1, .eps = 1e-5f};
    quantization_t *tmplA = quantizationInitBfpGrouped(8, 8, HALF_AWAY, 4, 3);
    layerQuant_t lqA;
    layerQuantInitUniform(&lqA, tmplA);
    layer_t *layerA = layerNormLayerInit(&init6, &lqA);
    bfpQConfig_t *gA = layerA->config->layerNorm->gamma->param->quantization->qConfig;
    size_t groupsA = gA->numGroups;
    size_t sizeA = gA->groupSize;
    freeLayerNormLayer(layerA);
    freeQuantization(tmplA);

    /* (b) groupSize == the param's element count -> the {1, N} shape is
     * normalized to the per-tensor sentinel {1, 0} (initBfpQConfigGrouped
     * rejects {1, N} outright). */
    size_t shape4[] = {4};
    layerNormInit_t init4 = {.normalizedShape = shape4, .numNormDims = 1, .eps = 1e-5f};
    quantization_t *tmplB = quantizationInitBfpGrouped(8, 8, HALF_AWAY, 3, 4);
    layerQuant_t lqB;
    layerQuantInitUniform(&lqB, tmplB);
    layer_t *layerB = layerNormLayerInit(&init4, &lqB);
    bfpQConfig_t *gB = layerB->config->layerNorm->gamma->param->quantization->qConfig;
    size_t groupsB = gB->numGroups;
    size_t sizeB = gB->groupSize;
    freeLayerNormLayer(layerB);
    freeQuantization(tmplB);

    /* (c) a groupSize that does not divide the param length has no derivable
     * geometry at all -- guided death in the factory. */
    quantization_t *tmplC = quantizationInitBfpGrouped(8, 8, HALF_AWAY, 2, 5);
    layerQuant_t lqC;
    layerQuantInitUniform(&lqC, tmplC);
    ASSERT_EXITS_WITH_FAILURE(layerNormLayerInit(&init6, &lqC));
    freeQuantization(tmplC);

    TEST_ASSERT_EQUAL_UINT_MESSAGE(2, groupsA, "numGroups must be derived (6 / 3), not the guess");
    TEST_ASSERT_EQUAL_UINT(3, sizeA);
    TEST_ASSERT_EQUAL_UINT_MESSAGE(1, groupsB, "groupSize == N must normalize to per-tensor");
    TEST_ASSERT_EQUAL_UINT(0, sizeB);
}

/* Rule 3/6's FLOAT32 half: BFP wires with FLOAT32-stored gamma/beta is a legal
 * profile -- the params stage into BFP scratch at the wire anchor. Forward AND
 * backward must both run through the factory-built layer. */
void testFactoryWiresOnlyBfpProfileBuilds(void) {
    size_t normShape[] = {4};
    layerNormInit_t init = {.normalizedShape = normShape, .numNormDims = 1, .eps = 1e-5f};

    quantization_t *bfpQ = quantizationInitBfp(8, 8, HALF_AWAY);
    quantization_t *floatQ = quantizationInitFloat();
    arithmetic_t bfpMath = {.type = ARITH_BFP, .roundingMode = HALF_AWAY};
    layerQuant_t lq = {.forwardMath = bfpMath,
                       .weightGradMath = bfpMath,
                       .biasGradMath = bfpMath,
                       .propLossMath = bfpMath,
                       .outputQ = bfpQ,
                       .propLossQ = bfpQ,
                       .weightStorage = floatQ,
                       .biasStorage = floatQ,
                       .weightGradAccMode = OUT_ACC_DYNAMIC_RESCALE,
                       .biasGradAccMode = OUT_ACC_DYNAMIC_RESCALE};

    layer_t *layer = layerNormLayerInit(&init, &lq);
    layerNormConfig_t *cfg = layer->config->layerNorm;
    bool gammaFloat = (cfg->gamma->param->quantization->type == FLOAT32);
    bool betaFloat = (cfg->beta->param->quantization->type == FLOAT32);

    size_t dims[2] = {2, 4};
    tensor_t *in = buildBfpWireWithCodesLn(dims, 2, 8, 8, 1, 0,
                                           (int32_t[]){1, 3, 2, -1, 5, -3, 4, 2}, (uint8_t[]){127});
    tensor_t *out = buildBfpWireWithCodesLn(dims, 2, 8, 8, 1, 0,
                                            (int32_t[]){0, 0, 0, 0, 0, 0, 0, 0}, (uint8_t[]){127});
    tensor_t *dy = buildBfpWireWithCodesLn(
        dims, 2, 8, 8, 1, 0, (int32_t[]){1, -2, 3, 1, -3, 5, 2, -1}, (uint8_t[]){127});
    tensor_t *dx = buildBfpWireWithCodesLn(dims, 2, 8, 8, 1, 0, (int32_t[]){0, 0, 0, 0, 0, 0, 0, 0},
                                           (uint8_t[]){127});

    layerNormForward(layer, in, out, NULL);
    layerNormBackward(layer, in, dy, dx, NULL);

    float xs[8];
    float ys[8];
    float dxs[8];
    dequantBfpTensorLn(in, xs);
    dequantBfpTensorLn(out, ys);
    dequantBfpTensorLn(dx, dxs);
    float expected[8];
    referenceNormOnesZeros(xs, 2, 4, 1e-5f, expected);
    bool dxNonDegenerate = false;
    bool gradsNonZero = false;
    for (size_t i = 0; i < 8; i++) {
        if (dxs[i] != 0.f) {
            dxNonDegenerate = true;
        }
    }
    for (size_t i = 0; i < 4; i++) {
        if (((float *)cfg->gamma->grad->data)[i] != 0.f ||
            ((float *)cfg->beta->grad->data)[i] != 0.f) {
            gradsNonZero = true;
        }
    }

    freeTensor(dx);
    freeTensor(dy);
    freeTensor(out);
    freeTensor(in);
    freeLayerNormLayer(layer);
    freeQuantization(floatQ);
    freeQuantization(bfpQ);

    TEST_ASSERT_TRUE(gammaFloat);
    TEST_ASSERT_TRUE(betaFloat);
    for (size_t i = 0; i < 8; i++) {
        TEST_ASSERT_FLOAT_WITHIN(0.02f, expected[i], ys[i]);
    }
    TEST_ASSERT_TRUE_MESSAGE(dxNonDegenerate, "the BFP backward must write a non-zero dx wire");
    TEST_ASSERT_TRUE_MESSAGE(gradsNonZero, "the BFP backward must accumulate non-zero grads");
}

/* Rule 3: the BFP forward reads gamma/beta as BFP scratch (borrowed or
 * staged from FLOAT32); SYM_INT32 mantissas have no route into it. */
void testFactoryRejectsSymGammaUnderBfpForward(void) {
    size_t normShape[] = {4};
    layerNormInit_t init = {.normalizedShape = normShape, .numNormDims = 1, .eps = 1e-5f};

    quantization_t *bfpQ = quantizationInitBfp(8, 8, HALF_AWAY);
    quantization_t *symQ = quantizationInitSymInt32(HALF_AWAY);
    arithmetic_t bfpMath = {.type = ARITH_BFP, .roundingMode = HALF_AWAY};
    layerQuant_t lq = {.forwardMath = bfpMath,
                       .propLossMath = bfpMath,
                       .outputQ = bfpQ,
                       .propLossQ = bfpQ,
                       .weightStorage = symQ,
                       .biasStorage = bfpQ,
                       .weightGradAccMode = OUT_ACC_DYNAMIC_RESCALE,
                       .biasGradAccMode = OUT_ACC_DYNAMIC_RESCALE};

    ASSERT_EXITS_WITH_FAILURE(layerNormLayerInit(&init, &lq));

    freeQuantization(symQ);
    freeQuantization(bfpQ);
}

/* Rule 4 (the DELIBERATE asymmetry against the GEMM family): "FLOAT32 math over
 * BFP params" is a trap for the norms -- their FLOAT32 backward raw-casts gamma
 * and rejects non-FLOAT32, so the profile would forward fine and die at the
 * first backward. Unconstructible by design. */
void testFactoryRejectsFloat32MathOverBfpParams(void) {
    size_t normShape[] = {4};
    layerNormInit_t init = {.normalizedShape = normShape, .numNormDims = 1, .eps = 1e-5f};

    quantization_t *bfpQ = quantizationInitBfp(8, 8, HALF_AWAY);
    quantization_t *floatQ = quantizationInitFloat();
    arithmetic_t floatMath = {.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY};
    layerQuant_t lq = {.forwardMath = floatMath,
                       .propLossMath = floatMath,
                       .outputQ = floatQ,
                       .propLossQ = floatQ,
                       .weightStorage = bfpQ,
                       .biasStorage = bfpQ};

    ASSERT_EXITS_WITH_FAILURE(layerNormLayerInit(&init, &lq));

    /* The variant ONLY rule 4 catches: a native ARITH_BFP backward over BFP
     * wires satisfies rules 6 and 7, so nothing but rule 4 stops the FLOAT32
     * FORWARD from raw-casting the same BFP gamma. */
    layerQuant_t lqBfpBackward = {.forwardMath = floatMath,
                                  .propLossMath = {.type = ARITH_BFP, .roundingMode = HALF_AWAY},
                                  .outputQ = bfpQ,
                                  .propLossQ = bfpQ,
                                  .weightStorage = bfpQ,
                                  .biasStorage = bfpQ,
                                  .weightGradAccMode = OUT_ACC_DYNAMIC_RESCALE,
                                  .biasGradAccMode = OUT_ACC_DYNAMIC_RESCALE};

    ASSERT_EXITS_WITH_FAILURE(layerNormLayerInit(&init, &lqBfpBackward));

    freeQuantization(floatQ);
    freeQuantization(bfpQ);
}

/* Rule 7 (the ONLY rule that catches this one): FLOAT32-stored params under a
 * native BFP forward is fine, but pinning the BACKWARD to ARITH_FLOAT32 over
 * BFP wires hands the raw-casting float backward a packed dx wire. Rules 3, 4
 * and 6 all pass here -- deleting rule 7 makes this test fail. */
void testFactoryRejectsFloat32BackwardOverBfpWires(void) {
    size_t normShape[] = {4};
    layerNormInit_t init = {.normalizedShape = normShape, .numNormDims = 1, .eps = 1e-5f};

    quantization_t *bfpQ = quantizationInitBfp(8, 8, HALF_AWAY);
    quantization_t *floatQ = quantizationInitFloat();
    layerQuant_t lq = {.forwardMath = {.type = ARITH_BFP, .roundingMode = HALF_AWAY},
                       .propLossMath = {.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY},
                       .outputQ = bfpQ,
                       .propLossQ = bfpQ,
                       .weightStorage = floatQ,
                       .biasStorage = floatQ};

    ASSERT_EXITS_WITH_FAILURE(layerNormLayerInit(&init, &lq));

    freeQuantization(floatQ);
    freeQuantization(bfpQ);
}

/* Rule 8: the factory adds NO grad gate of its own -- a grouped BFP grad
 * template dies in gradInit's existing per-tensor-only carrier gate. This test
 * pins that gate THROUGH the factory path. */
void testFactoryRejectsGroupedBfpGradTemplate(void) {
    size_t normShape[] = {4};
    layerNormInit_t init = {.normalizedShape = normShape, .numNormDims = 1, .eps = 1e-5f};

    quantization_t *bfpQ = quantizationInitBfp(8, 8, HALF_AWAY);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, bfpQ);
    quantization_t *groupedGradQ = quantizationInitBfpGrouped(8, 8, SR_HALF_AWAY, 2, 2);
    lq.weightGradStorage = groupedGradQ;

    ASSERT_EXITS_WITH_FAILURE(layerNormLayerInit(&init, &lq));

    freeQuantization(groupedGradQ);
    freeQuantization(bfpQ);
}

/* Rule 8's positive half: a PER-TENSOR BFP grad template flows straight
 * through, keeping its OWN widths (m = 6 here, not the param's 8) and landing
 * in the fresh zero state (all-zero codes, every exponent = bias). */
void testFactoryBfpGradStorageBuildsPerTensor(void) {
    size_t normShape[] = {4};
    layerNormInit_t init = {.normalizedShape = normShape, .numNormDims = 1, .eps = 1e-5f};

    quantization_t *bfpQ = quantizationInitBfp(8, 8, HALF_AWAY);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, bfpQ);
    quantization_t *gradQ = quantizationInitBfp(6, 8, HALF_AWAY);
    lq.weightGradStorage = gradQ;
    lq.biasGradStorage = gradQ;

    layer_t *layer = layerNormLayerInit(&init, &lq);
    layerNormConfig_t *cfg = layer->config->layerNorm;

    bool gammaGradBfp = (cfg->gamma->grad->quantization->type == BFP);
    bool betaGradBfp = (cfg->beta->grad->quantization->type == BFP);
    bfpQConfig_t *ggQC = cfg->gamma->grad->quantization->qConfig;
    size_t gradGroups = ggQC->numGroups;
    size_t gradGroupSize = ggQC->groupSize;
    uint8_t gradMantissaBits = ggQC->mantissaBits;
    bool gradZeroState = (ggQC->exponents[0] == (uint8_t)bfpExponentBias(ggQC));
    float gradVals[4];
    dequantBfpTensorLn(cfg->gamma->grad, gradVals);

    freeLayerNormLayer(layer);
    freeQuantization(gradQ);
    freeQuantization(bfpQ);

    TEST_ASSERT_TRUE(gammaGradBfp);
    TEST_ASSERT_TRUE(betaGradBfp);
    TEST_ASSERT_EQUAL_UINT(1, gradGroups);
    TEST_ASSERT_EQUAL_UINT(0, gradGroupSize);
    TEST_ASSERT_EQUAL_UINT8_MESSAGE(6, gradMantissaBits,
                                    "the grad template's OWN width must survive the clone");
    TEST_ASSERT_TRUE_MESSAGE(gradZeroState, "a fresh BFP grad must carry the bias exponent");
    for (size_t i = 0; i < 4; i++) {
        TEST_ASSERT_EQUAL_FLOAT(0.f, gradVals[i]);
    }
}

/* The Owning twin over a BFP profile: deepCopyQuantization's BFP arm must
 * deep-copy the heap exponents array, so dropping the caller's config right
 * after init leaves the layer intact (and freeing it later is not a
 * double-free). */
void testFactoryOwningBfpDeepCopiesQuantizations(void) {
    size_t normShape[] = {4};
    layerNormInit_t init = {.normalizedShape = normShape, .numNormDims = 1, .eps = 1e-5f};

    quantization_t *bfpQ = quantizationInitBfpGrouped(8, 8, HALF_AWAY, 2, 2);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, bfpQ);

    layer_t *layer = layerNormLayerInitOwning(&init, &lq);
    layerNormConfig_t *cfg = layer->config->layerNorm;

    bool outIsCopy = (cfg->outputQ != bfpQ);
    bool plIsCopy = (cfg->propLossQ != bfpQ);
    bool outBfp = (cfg->outputQ->type == BFP);
    bool owns = cfg->ownsQuantizations;
    bfpQConfig_t *srcQC = bfpQ->qConfig;
    bfpQConfig_t *outQC = cfg->outputQ->qConfig;
    bool exponentsDeepCopied = (outQC->exponents != srcQC->exponents);
    size_t copiedGroups = outQC->numGroups;

    /* Caller drops its config IMMEDIATELY -- the layer holds copies. */
    freeQuantization(bfpQ);

    /* Params still readable afterwards: their storage quant came through
     * normParamQLike, not from the caller's allocation. */
    float gammaVals[4];
    dequantBfpTensorLn(cfg->gamma->param, gammaVals);

    freeLayerNormLayer(layer);

    TEST_ASSERT_TRUE(outIsCopy);
    TEST_ASSERT_TRUE(plIsCopy);
    TEST_ASSERT_TRUE(outBfp);
    TEST_ASSERT_TRUE(owns);
    TEST_ASSERT_TRUE_MESSAGE(exponentsDeepCopied, "the BFP exponents array must not be aliased");
    TEST_ASSERT_EQUAL_UINT(2, copiedGroups);
    for (size_t i = 0; i < 4; i++) {
        TEST_ASSERT_EQUAL_FLOAT(1.f, gammaVals[i]);
    }
}

/* ---- keyed draws: the forward op and the dx requant ---- */

/* The states from the Python mirror, tags as numbers (FORWARD 4, BACKWARD 5,
 * OP 7, OUT 10, NORM_DX 16):
 *   uv run python -c "from examples._shared.keyed_rng import fold, key_from_seed as kfs,
 *   open_stream as o; print(hex(o(fold(fold(fold(kfs(0x1a01), 4, 0), 7, 0), 10, 0))),
 *   hex(o(fold(fold(kfs(0x1a02), 5, 0), 16, 0))))" */
#define LAYERNORM_KEYED_SEED 0x1a01u
#define LAYERNORM_KEYED_OUT_STATE 0x54b4864bu
#define LAYERNORM_DX_SEED 0x1a02u
#define LAYERNORM_DX_STREAM_STATE 0x17b56df4u

/* LayerNorm over the last 4 of a [4, 4] input: 16 outputs, each rounded SR into
 * an 8-bit SYM_INT32 output by its own draw (OP 0 under FORWARD). */
void testLayerNormSrForwardIsAPureFunctionOfItsForwardOpKey(void) {
    layer_t *layer = buildFloatLayerNormWithTrainable(TRAINABLE_FALSE);
    size_t dims[] = {4, 4};
    float values[16];
    for (size_t i = 0; i < 16; i++) {
        values[i] = 0.37f * (float)((i * 7) % 16) - 3.1f;
    }
    tensor_t *input = buildFloatTensorND(2, dims, values);
    keyedSymForward_t f = {.layer = layer,
                           .input = input,
                           .outDims = {4, 4},
                           .outRank = 2,
                           .forwardRounding = &layer->config->layerNorm->forwardMath.roundingMode};

    assertKeyedSymForwardDrawsFrom(&f, LAYERNORM_KEYED_SEED,
                                   keyedOpOutState(LAYERNORM_KEYED_SEED, RNG_TAG_FORWARD, 0u),
                                   LAYERNORM_KEYED_OUT_STATE);

    freeTensor(input);
    freeLayerNormLayer(layer);
}

#define NORM_DX_N 16

/* x = +-1 at scale 1 (mean 0, variance 1, eps 0: unit statistics), gamma = 1,
 * and dy in +-pairs with zero mean and zero correlation with x, so dx = dy
 * exactly. dy at scale 0.25 with |dy| <= 63.5 gives the dx scale 63.5 / 127 =
 * 0.5: dx lands on code dyCode / 2 before rounding, half a code for every odd
 * dyCode, and each half code goes up or down with its own draw. */
static const int32_t kNormDxX[NORM_DX_N] = {1, 1, -1, -1, 1, 1, -1, -1, 1, 1, -1, -1, 1, 1, -1, -1};
static const int32_t kNormDxDy[NORM_DX_N] = {254, -254, 77, -77, 13,  -13,  201, -201,
                                             55,  -55,  3,  -3,  149, -149, 99,  -99};

/* A SYM_INT32 tensor of NORM_DX_N exact codes (NULL: zeros) at the given scale. */
static tensor_t *buildSymCodes(size_t numDims, const size_t *dimsIn, const int32_t *codes,
                               float scale, roundingMode_t mode, uint8_t bits) {
    size_t *dims = reserveMemory(numDims * sizeof(size_t));
    memcpy(dims, dimsIn, numDims * sizeof(size_t));
    size_t *order = reserveMemory(numDims * sizeof(size_t));
    setOrderOfDimsForNewTensor(numDims, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, dims, numDims, order);
    tensor_t *t = initTensor(shape, quantizationInitSymInt32WithBits(mode, bits), NULL);
    if (codes != NULL) {
        memcpy(t->data, codes, NORM_DX_N * sizeof(int32_t));
    }
    ((symInt32QConfig_t *)t->quantization->qConfig)->scale = odtTestScale(scale);
    return t;
}

/* The SYM dx requant draws from the NORM_DX stream of the BACKWARD phase: the
 * layer's dx equals roundByMode run on a stream opened from that chain. */
void testLayerNormSymDxRoundsWithItsNormDxStream(void) {
    size_t dims[] = {1, NORM_DX_N};
    size_t ns[] = {NORM_DX_N};
    tensor_t *x = buildSymCodes(2, dims, kNormDxX, 1.0f, HALF_AWAY, 12);
    tensor_t *dy = buildSymCodes(2, dims, kNormDxDy, 0.25f, HALF_AWAY, 12);
    tensor_t *dx = buildSymCodes(2, dims, NULL, 1.0f, SR_HALF_AWAY, 8);
    parameter_t *gamma = buildSymParam(1, ns, NULL);
    parameter_t *beta = buildSymParam(1, ns, NULL);
    for (size_t j = 0; j < NORM_DX_N; j++) {
        ((int32_t *)gamma->param->data)[j] = 1;
    }
    ((symInt32QConfig_t *)gamma->param->quantization->qConfig)->scale = odtTestScale(1.0f);
    size_t *normShape = reserveMemory(sizeof(size_t));
    normShape[0] = NORM_DX_N;
    quantization_t *fq = quantizationInitSymInt32(HALF_AWAY);
    quantization_t *bq = quantizationInitSymInt32(HALF_AWAY);
    layerNormConfig_t cfg;
    initLayerNormConfig(&cfg, gamma, beta, normShape, 1, 0.0f, fq, bq);
    cfg.frozen = true;
    layerConfig_t lcfg;
    layer_t layer = makeLayerNormLayer(&cfg, &lcfg);
    const layerExec_t exec = {.key = rngKeyFromSeed(LAYERNORM_DX_SEED)};

    layerFunctions[LAYERNORM].backward(&layer, x, dy, dx, &exec);

    rngStream_t s = keyedPurposeStream(LAYERNORM_DX_SEED, RNG_TAG_BACKWARD, RNG_TAG_NORM_DX);
    int32_t expected[NORM_DX_N];
    int32_t halfAway[NORM_DX_N];
    for (size_t i = 0; i < NORM_DX_N; i++) {
        expected[i] = roundByMode(0.5f * (float)kNormDxDy[i], SR_HALF_AWAY, &s);
        halfAway[i] = roundByMode(0.5f * (float)kNormDxDy[i], HALF_AWAY, NULL);
    }
    int32_t got[NORM_DX_N];
    memcpy(got, dx->data, sizeof(got));
    float dxScale = symScaleOf(dx);
    freeQuantization(bq);
    freeQuantization(fq);
    freeReservedMemory(normShape);
    freeParameter(beta);
    freeParameter(gamma);
    freeTensor(dx);
    freeTensor(dy);
    freeTensor(x);

    TEST_ASSERT_EQUAL_HEX32(
        LAYERNORM_DX_STREAM_STATE,
        keyedPurposeStream(LAYERNORM_DX_SEED, RNG_TAG_BACKWARD, RNG_TAG_NORM_DX).state);
    TEST_ASSERT_FALSE_MESSAGE(memcmp(expected, halfAway, sizeof(expected)) == 0,
                              "guard: the fixture's dx draws");
    TEST_ASSERT_EQUAL_FLOAT(0.5f, dxScale);
    TEST_ASSERT_EQUAL_INT32_ARRAY(expected, got, NORM_DX_N);
}

/* ---- SR code stays on the grid (#511 follow-up) ---- */

/* The seed under which op 0 of FORWARD opens its kernel stream on a near-1 draw
 * (or the NORM_DX stream of BACKWARD does): searched, since the key is a hash chain. */
static uint32_t layerNormKernelStateOfSeed(uint64_t seed) {
    return keyedOpKernelState(seed, RNG_TAG_FORWARD, 0u);
}

static uint32_t layerNormNormDxStateOfSeed(uint64_t seed) {
    return keyedPurposeStream(seed, RNG_TAG_BACKWARD, RNG_TAG_NORM_DX).state;
}

/* x = +-1 at scale 1 over one group of 16 (mean 0, variance 1, eps 0): every
 * normalized value is +-1 and absmax 1. The canonical CEIL grid sNorm sits
 * just above 1/qMax, so K = 1/sNorm sits just below qMax (2046.88) and element
 * 0, drawn with a near-1 u, rounds DOWN to 2046 -- inside the grid, never past
 * qMax. Saturated SR stays on the grid. The integer clamp after the round is
 * defensive, so this is a behavioural pin and no longer distinguishes clamp
 * presence. The kernel's raw output is q * gammaCode (beta 0), read off the
 * SYM->SYM epilogue cell. */
void testLayerNormSymForwardSrKeepsSaturatedCodeOnTheGrid(void) {
    size_t dims[] = {1, NORM_DX_N};
    size_t ns[] = {NORM_DX_N};
    float ones[NORM_DX_N];
    for (size_t j = 0; j < NORM_DX_N; j++) {
        ones[j] = 1.0f;
    }
    tensor_t *x = buildSymCodes(2, dims, kNormDxX, 1.0f, HALF_AWAY, 12);
    tensor_t *out = buildSymCodes(2, dims, NULL, 1.0f, HALF_AWAY, 12);
    parameter_t *gamma = buildSymParam(1, ns, ones);
    parameter_t *beta = buildSymParam(1, ns, NULL);
    size_t *normShape = reserveMemory(sizeof(size_t));
    normShape[0] = NORM_DX_N;
    quantization_t *fq = quantizationInitSymInt32(SR_HALF_AWAY);
    quantization_t *bq = quantizationInitSymInt32(HALF_AWAY);
    layerNormConfig_t cfg;
    initLayerNormConfig(&cfg, gamma, beta, normShape, 1, 0.0f, fq, bq);
    layerConfig_t lcfg;
    layer_t layer = makeLayerNormLayer(&cfg, &lcfg);
    const uint64_t seed =
        keyedFindSeedWithFirstDraw(layerNormKernelStateOfSeed, KEYED_NEAR_ONE_DRAW);
    const layerExec_t exec = {.key = rngKeyFromSeed(seed)};
    const int32_t gammaCode = ((int32_t *)gamma->param->data)[0];

    keyedRawCaptureInstall(SYM_INT32, SYM_INT32);
    layerFunctions[LAYERNORM].forward(&layer, x, out, &exec);
    keyedRawCaptureRestore();
    const int32_t raw0 = keyedRawCapture()->codes[0];
    const size_t rawN = keyedRawCapture()->n;

    freeQuantization(bq);
    freeQuantization(fq);
    freeReservedMemory(normShape);
    freeParameter(beta);
    freeParameter(gamma);
    freeTensor(out);
    freeTensor(x);

    TEST_ASSERT_EQUAL_size_t(NORM_DX_N, rawN);
    const float stretch = 1.0f / odtScaleCanonFloat(1.0f / 2047.0f, ODT_SCALE_CEIL);
    TEST_ASSERT_TRUE(stretch < 2047.0f && stretch > 2046.0f);
    TEST_ASSERT_EQUAL_INT32_MESSAGE(2046 * gammaCode, raw0,
                                    "element 0 rounds down onto the grid, under qMax");
}

/* x = +-1, gamma = 1 and dy in +-pairs, so dx = dy exactly; dy[0] = 2047 at
 * scale 1 gives the dx scale 1 and dx[0] exactly qMax. Its NORM_DX draw is
 * near 1. Saturated SR stays on qMax; the integer clamp is defensive under exact
 * SR, so this is a behavioural pin and no longer distinguishes clamp presence. */
static const int32_t kNormDxDySat[NORM_DX_N] = {2047, -2047, 77, -77, 13,  -13,  201, -201,
                                                55,   -55,   3,  -3,  149, -149, 99,  -99};

void testLayerNormSymDxSrKeepsSaturatedCodeOnTheGrid(void) {
    size_t dims[] = {1, NORM_DX_N};
    size_t ns[] = {NORM_DX_N};
    tensor_t *x = buildSymCodes(2, dims, kNormDxX, 1.0f, HALF_AWAY, 12);
    tensor_t *dy = buildSymCodes(2, dims, kNormDxDySat, 1.0f, HALF_AWAY, 12);
    tensor_t *dx = buildSymCodes(2, dims, NULL, 1.0f, SR_HALF_AWAY, 12);
    parameter_t *gamma = buildSymParam(1, ns, NULL);
    parameter_t *beta = buildSymParam(1, ns, NULL);
    for (size_t j = 0; j < NORM_DX_N; j++) {
        ((int32_t *)gamma->param->data)[j] = 1;
    }
    ((symInt32QConfig_t *)gamma->param->quantization->qConfig)->scale = odtTestScale(1.0f);
    size_t *normShape = reserveMemory(sizeof(size_t));
    normShape[0] = NORM_DX_N;
    quantization_t *fq = quantizationInitSymInt32(HALF_AWAY);
    quantization_t *bq = quantizationInitSymInt32(HALF_AWAY);
    layerNormConfig_t cfg;
    initLayerNormConfig(&cfg, gamma, beta, normShape, 1, 0.0f, fq, bq);
    cfg.frozen = true;
    layerConfig_t lcfg;
    layer_t layer = makeLayerNormLayer(&cfg, &lcfg);
    const uint64_t seed =
        keyedFindSeedWithFirstDraw(layerNormNormDxStateOfSeed, KEYED_NEAR_ONE_DRAW);
    const layerExec_t exec = {.key = rngKeyFromSeed(seed)};

    layerFunctions[LAYERNORM].backward(&layer, x, dy, dx, &exec);

    const int32_t dx0 = ((int32_t *)dx->data)[0];
    const float dxScale = symScaleOf(dx);
    freeQuantization(bq);
    freeQuantization(fq);
    freeReservedMemory(normShape);
    freeParameter(beta);
    freeParameter(gamma);
    freeTensor(dx);
    freeTensor(dy);
    freeTensor(x);

    TEST_ASSERT_EQUAL_FLOAT(1.0f, dxScale);
    TEST_ASSERT_EQUAL_INT32_MESSAGE(2047, dx0, "dx[0] stays on qMax");
}

/* An ARITH_BFP slot stages FLOAT32 operands at its produced-wire config, so that config must
 * be BFP -- also for a backward run only grads-only, and for a frozen layer. */
void testFactoryRejectsBfpMathWithoutBfpWireAnchor(void) {
    layerNormInit_t init = {.normalizedShape = (size_t[]){4}, .numNormDims = 1, .eps = 1e-5f};
    quantization_t *floatQ = quantizationInitFloat();
    arithmetic_t bfpMath = {.type = ARITH_BFP, .roundingMode = HALF_AWAY};
    layerQuant_t lq;

    layerQuantInitUniform(&lq, floatQ);
    lq.forwardMath = bfpMath;
    ASSERT_EXITS_WITH_OUTPUT(1, "layerNormLayerInit: ARITH_BFP forwardMath",
                             layerNormLayerInit(&init, &lq));

    layerQuantInitUniform(&lq, floatQ);
    lq.propLossMath = bfpMath;
    ASSERT_EXITS_WITH_OUTPUT(1, "layerNormLayerInitOwning: ARITH_BFP propLossMath",
                             layerNormLayerInitOwning(&init, &lq));
    init.trainable = TRAINABLE_FALSE;
    ASSERT_EXITS_WITH_OUTPUT(1, "layerNormLayerInit: ARITH_BFP propLossMath",
                             layerNormLayerInit(&init, &lq));

    freeQuantization(floatQ);
}

/* The FLOAT32 backward adds into the grads through a raw float * cast, so a trainable layer
 * needs FLOAT32 grad storage; a frozen one has no grads and builds. */
void testFactoryRejectsNonFloat32GradStorageUnderFloat32Backward(void) {
    layerNormInit_t init = {.normalizedShape = (size_t[]){4}, .numNormDims = 1, .eps = 1e-5f};
    quantization_t *floatQ = quantizationInitFloat();
    quantization_t *symQ = quantizationInitSymInt32(HALF_AWAY);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);

    lq.weightGradStorage = symQ;
    ASSERT_EXITS_WITH_OUTPUT(1, "FLOAT32 gamma/beta grad storage", layerNormLayerInit(&init, &lq));
    lq.weightGradStorage = NULL;
    lq.biasGradStorage = symQ;
    ASSERT_EXITS_WITH_OUTPUT(1, "FLOAT32 gamma/beta grad storage", layerNormLayerInit(&init, &lq));

    init.trainable = TRAINABLE_FALSE;
    layer_t *frozen = layerNormLayerInit(&init, &lq);
    freeLayerNormLayer(frozen);

    freeQuantization(symQ);
    freeQuantization(floatQ);
}

/* OUT_WRITE is the zero value, so an unset mode would overwrite the grads of a SYM/BFP
 * backward. The FLOAT32 backward ignores the modes and a frozen layer has no grads: both
 * build with them unset. */
void testFactoryRejectsUnsetGradAccModeUnderQuantizedBackward(void) {
    layerNormInit_t init = {.normalizedShape = (size_t[]){4}, .numNormDims = 1, .eps = 1e-5f};
    quantization_t *symQ = quantizationInitSymInt32(HALF_AWAY);
    quantization_t *floatQ = quantizationInitFloat();
    layerQuant_t lq;

    layerQuantInitUniform(&lq, symQ);
    lq.weightGradAccMode = OUT_WRITE;
    ASSERT_EXITS_WITH_OUTPUT(1, "weightGradAccMode: not a valid grad accumulate mode",
                             layerNormLayerInit(&init, &lq));
    layerQuantInitUniform(&lq, symQ);
    lq.biasGradAccMode = OUT_WRITE;
    ASSERT_EXITS_WITH_OUTPUT(1, "biasGradAccMode: not a valid grad accumulate mode",
                             layerNormLayerInit(&init, &lq));

    lq.weightGradAccMode = OUT_WRITE;
    init.trainable = TRAINABLE_FALSE;
    layer_t *frozen = layerNormLayerInit(&init, &lq);
    freeLayerNormLayer(frozen);

    layerQuantInitUniform(&lq, floatQ);
    lq.weightGradAccMode = OUT_WRITE;
    lq.biasGradAccMode = OUT_WRITE;
    init.trainable = TRAINABLE_DEFAULT;
    layer_t *floatBackward = layerNormLayerInit(&init, &lq);
    freeLayerNormLayer(floatBackward);

    freeQuantization(floatQ);
    freeQuantization(symQ);
}

void testFactoryRejectsUnsupportedArithmetic(void) {
    layerNormInit_t init = {.normalizedShape = (size_t[]){4}, .numNormDims = 1, .eps = 1e-5f};
    quantization_t *floatQ = quantizationInitFloat();
    arithmetic_t unknown = {.type = (arithmeticType_t)(ARITH_BFP + 1), .roundingMode = HALF_AWAY};
    layerQuant_t lq;

    layerQuantInitUniform(&lq, floatQ);
    lq.forwardMath = unknown;
    ASSERT_EXITS_WITH_OUTPUT(1, "must be ARITH_FLOAT32, ARITH_SYM_INT32 or ARITH_BFP",
                             layerNormLayerInit(&init, &lq));
    layerQuantInitUniform(&lq, floatQ);
    lq.propLossMath = unknown;
    ASSERT_EXITS_WITH_OUTPUT(1, "must be ARITH_FLOAT32, ARITH_SYM_INT32 or ARITH_BFP",
                             layerNormLayerInit(&init, &lq));

    freeQuantization(floatQ);
}

/* SYM forwardMath needs SYM gamma/beta, and a SYM backward needs a SYM forward: both read
 * the operands as int32 mantissas. */
void testFactoryRejectsSymMathWithoutSymOperands(void) {
    layerNormInit_t init = {.normalizedShape = (size_t[]){4}, .numNormDims = 1, .eps = 1e-5f};
    quantization_t *floatQ = quantizationInitFloat();
    arithmetic_t symMath = {.type = ARITH_SYM_INT32, .roundingMode = HALF_AWAY};
    layerQuant_t lq;

    layerQuantInitUniform(&lq, floatQ);
    lq.forwardMath = symMath;
    ASSERT_EXITS_WITH_OUTPUT(1, "SYM_INT32 forwardMath requires", layerNormLayerInit(&init, &lq));
    layerQuantInitUniform(&lq, floatQ);
    lq.propLossMath = symMath;
    ASSERT_EXITS_WITH_OUTPUT(1, "SYM_INT32 propLossMath requires", layerNormLayerInit(&init, &lq));

    freeQuantization(floatQ);
}

/* The SYM_INT32 backward raw-casts forwardInput, loss and propLoss to int32 mantissas. */
static void runSymBackwardWithFloatWire(int which, const char *expected) {
    layerNormInit_t init = {.normalizedShape = (size_t[]){4}, .numNormDims = 1, .eps = 1e-5f};
    quantization_t *symQ = quantizationInitSymInt32(HALF_AWAY);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, symQ);
    layer_t *layer = layerNormLayerInit(&init, &lq);
    size_t dims[] = {2, 4};
    float vals[8] = {1.f, -1.f, 2.f, -2.f, 3.f, -3.f, 4.f, -4.f};
    tensor_t *wires[3];
    for (int w = 0; w < 3; w++) {
        wires[w] =
            w == which ? buildFloatTensorND(2, dims, vals) : buildSymInt32TensorND(2, dims, vals);
    }

    ASSERT_EXITS_WITH_OUTPUT(1, expected,
                             layerNormBackward(layer, wires[0], wires[1], wires[2], NULL));

    for (int w = 0; w < 3; w++) {
        freeTensor(wires[w]);
    }
    freeLayerNormLayer(layer);
    freeQuantization(symQ);
}

void testSymBackwardRejectsFloat32Wires(void) {
    runSymBackwardWithFloatWire(0, "forwardInput must be SYM_INT32");
    runSymBackwardWithFloatWire(1, "loss must be SYM_INT32");
    runSymBackwardWithFloatWire(2, "propLoss must be SYM_INT32");
}

/* The affine product q*gamma_q needs int12 operands: the backward entry bounds gamma and every
 * SYM wire. */
static void runSymBackwardWithWideOperand(bool wideGamma, const char *expected) {
    layerNormInit_t init = {.normalizedShape = (size_t[]){4}, .numNormDims = 1, .eps = 1e-5f};
    quantization_t *symQ = quantizationInitSymInt32(HALF_AWAY);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, symQ);
    layer_t *layer = layerNormLayerInit(&init, &lq);
    layerNormConfig_t *cfg = layer->config->layerNorm;
    size_t dims[] = {2, 4};
    float vals[8] = {1.f, -1.f, 2.f, -2.f, 3.f, -3.f, 4.f, -4.f};
    tensor_t *fwdIn = buildSymInt32TensorND(2, dims, vals);
    tensor_t *loss = buildSymInt32TensorND(2, dims, vals);
    tensor_t *propLoss = buildSymInt32TensorND(2, dims, NULL);
    symInt32QConfig_t *wideQc =
        wideGamma ? cfg->gamma->param->quantization->qConfig : loss->quantization->qConfig;
    wideQc->qMaxBits = ODT_SYM_OPERAND_QMAXBITS + 1;

    ASSERT_EXITS_WITH_OUTPUT(1, expected, layerNormBackward(layer, fwdIn, loss, propLoss, NULL));

    freeTensor(propLoss);
    freeTensor(loss);
    freeTensor(fwdIn);
    freeLayerNormLayer(layer);
    freeQuantization(symQ);
}

/* gamma may be requantized after construction (requantizeTensorInPlace), so the SYM backward
 * checks its storage type at entry like the wires. */
void testSymBackwardRejectsARequantizedFloat32Gamma(void) {
    layerNormInit_t init = {.normalizedShape = (size_t[]){4}, .numNormDims = 1, .eps = 1e-5f};
    quantization_t *symQ = quantizationInitSymInt32(HALF_AWAY);
    quantization_t *floatQ = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, symQ);
    layer_t *layer = layerNormLayerInit(&init, &lq);
    requantizeTensorInPlace(layer->config->layerNorm->gamma->param, floatQ);
    size_t dims[] = {2, 4};
    float vals[8] = {1.f, -1.f, 2.f, -2.f, 3.f, -3.f, 4.f, -4.f};
    tensor_t *wires[3];
    for (int w = 0; w < 3; w++) {
        wires[w] = buildSymInt32TensorND(2, dims, vals);
    }

    ASSERT_EXITS_WITH_OUTPUT(1, "gamma must be SYM_INT32",
                             layerNormBackward(layer, wires[0], wires[1], wires[2], NULL));

    for (int w = 0; w < 3; w++) {
        freeTensor(wires[w]);
    }
    freeLayerNormLayer(layer);
    freeQuantization(floatQ);
    freeQuantization(symQ);
}

void testSymBackwardRejectsWideGammaAndLoss(void) {
    runSymBackwardWithWideOperand(true, "gamma qMaxBits");
    runSymBackwardWithWideOperand(false, "loss qMaxBits");
}

/* The FLOAT32 backward raw-casts forwardInput, loss and gamma; SYM forward + FLOAT32 backward
 * is the inference-only profile and lands here. which: 0 forwardInput, 1 loss, 2 gamma. */
static void runBackwardFloatWithSymOperand(int which) {
    size_t dims[] = {2, 4};
    float vals[8] = {1.f, -1.f, 2.f, -2.f, 3.f, -3.f, 4.f, -4.f};
    tensor_t *fwdIn =
        which == 0 ? buildSymInt32TensorND(2, dims, vals) : buildFloatTensorND(2, dims, vals);
    tensor_t *loss =
        which == 1 ? buildSymInt32TensorND(2, dims, vals) : buildFloatTensorND(2, dims, vals);
    tensor_t *propLoss = buildFloatTensorND(2, dims, NULL);
    size_t ns[] = {4};
    float ones[4] = {1.f, 1.f, 1.f, 1.f};
    parameter_t *gamma = which == 2 ? buildSymParam(1, ns, ones) : buildFloatParam(1, ns, ones);
    parameter_t *beta = buildFloatParam(1, ns, NULL);
    size_t *normShape = reserveMemory(sizeof(size_t));
    normShape[0] = 4;
    quantization_t *fq = quantizationInitFloat();
    quantization_t *bq = quantizationInitFloat();
    layerNormConfig_t cfg;
    initLayerNormConfig(&cfg, gamma, beta, normShape, 1, 1e-5f, fq, bq);
    layerConfig_t lcfg;
    layer_t layer = makeLayerNormLayer(&cfg, &lcfg);

    ASSERT_EXITS_WITH_OUTPUT(1, "FLOAT32 backward requires FLOAT32 tensors",
                             layerNormBackward(&layer, fwdIn, loss, propLoss, NULL));

    freeQuantization(bq);
    freeQuantization(fq);
    freeReservedMemory(normShape);
    freeParameter(beta);
    freeParameter(gamma);
    freeTensor(propLoss);
    freeTensor(loss);
    freeTensor(fwdIn);
}

void testBackwardFloatGuardsSymOperands(void) {
    for (int which = 0; which < 3; which++) {
        runBackwardFloatWithSymOperand(which);
    }
}

/* ---- scratch region ------------------------------------------------------------------------ */

/* KWT's LayerNorm form: [B, T, C] normalized over C, so G = B * T groups of N = C. */
enum { LN_SC_B = 2, LN_SC_C = 8 };
typedef enum { LN_SC_FLOAT32, LN_SC_SYM, LN_SC_BFP, LN_SC_ARMS } lnScArm_t;
static const char *const lnScArmName[LN_SC_ARMS] = {"FLOAT32", "SYM_INT32", "BFP"};

static quantization_t *lnScQ(lnScArm_t arm) {
    switch (arm) {
    case LN_SC_SYM:
        return quantizationInitSymInt32(HALF_AWAY);
    case LN_SC_BFP:
        return quantizationInitBfp(8, 8, HALF_AWAY);
    default:
        return quantizationInitFloat();
    }
}

typedef struct lnScCase {
    layer_t *layer;
    quantization_t *q;
    tensor_t *x, *y, *dy, *dx;
    size_t count;
    odtScratch_t *region;
} lnScCase_t;

static tensor_t *lnScWire(lnScArm_t arm, size_t t, const float *vals) {
    size_t *dims = reserveMemory(3 * sizeof(size_t));
    dims[0] = LN_SC_B;
    dims[1] = t;
    dims[2] = LN_SC_C;
    size_t *order = reserveMemory(3 * sizeof(size_t));
    setOrderOfDimsForNewTensor(3, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, dims, 3, order);
    tensor_t *w = initTensor(shape, lnScQ(arm), NULL);
    if (vals != NULL) {
        tensorFillFromFloatBuffer(w, vals, calcNumberOfElementsByTensor(w));
    }
    return w;
}

static void lnScBuild(lnScCase_t *c, lnScArm_t arm, size_t t, odtScratch_t *region) {
    static size_t normShape[1] = {LN_SC_C};
    layerNormInit_t init = {.normalizedShape = normShape, .numNormDims = 1, .eps = 1e-5f};
    c->q = lnScQ(arm);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, c->q);
    c->layer = layerNormLayerInit(&init, &lq);
    c->count = LN_SC_B * t * LN_SC_C;
    c->region = region;
    float *x = reserveMemory(c->count * sizeof(float));
    float *g = reserveMemory(c->count * sizeof(float));
    for (size_t i = 0; i < c->count; i++) {
        x[i] = 0.017f * (float)((i * 29) % 173) - 1.4f;
        g[i] = 0.011f * (float)((i * 41) % 157) - 0.8f;
    }
    c->x = lnScWire(arm, t, x);
    c->dy = lnScWire(arm, t, g);
    c->y = lnScWire(arm, t, NULL);
    c->dx = lnScWire(arm, t, NULL);
    freeReservedMemory(x);
    freeReservedMemory(g);
}

static void lnScFree(lnScCase_t *c) {
    freeLayerNormLayer(c->layer);
    freeQuantization(c->q);
    freeTensor(c->x);
    freeTensor(c->y);
    freeTensor(c->dy);
    freeTensor(c->dx);
}

/* Runs on measurePeakStackBytes's thread too: no Unity assert here. */
static void lnScRun(void *arg) {
    lnScCase_t *c = arg;
    const layerExec_t exec = {.keyless = true, .scratch = c->region};
    const layerExec_t *ex = c->region != NULL ? &exec : NULL;
    layerNormForward(c->layer, c->x, c->y, ex);
    layerNormBackward(c->layer, c->x, c->dy, c->dx, ex);
}

/* Same stored bytes and the same grid: SYM scale or BFP exponents. */
static void lnScAssertSameWire(const char *what, tensor_t *a, tensor_t *b, size_t count) {
    TEST_ASSERT_EQUAL_MEMORY_MESSAGE(a->data, b->data,
                                     calcNumberOfBytesForData(a->quantization, count), what);
    if (a->quantization->type == SYM_INT32) {
        const symInt32QConfig_t *qa = a->quantization->qConfig;
        const symInt32QConfig_t *qb = b->quantization->qConfig;
        TEST_ASSERT_EQUAL_MEMORY_MESSAGE(&qa->scale, &qb->scale, sizeof qa->scale, what);
    } else if (a->quantization->type == BFP) {
        const bfpQConfig_t *qa = a->quantization->qConfig;
        const bfpQConfig_t *qb = b->quantization->qConfig;
        TEST_ASSERT_EQUAL_UINT8_ARRAY_MESSAGE(qa->exponents, qb->exponents, qa->numGroups, what);
    }
}

static _Alignas(ODT_SCRATCH_ALIGN) uint8_t g_lnRegion[1u << 21];

/* Forward plus backward with the region in a keyless context gives the stack run's output, dx
 * and grads, and hands the region back. FLOAT32 runs the flat-offset fast path, and there the
 * stats (mean, 1/sigma and the variance under them, G floats each) are the only take. */
void testLayerNormWithScratchMatchesStackRun(void) {
    enum { T = 5 };
    for (int arm = 0; arm < LN_SC_ARMS; arm++) {
        odtScratch_t s;
        odtScratchInit(&s, g_lnRegion, sizeof g_lnRegion);
        lnScCase_t onStack;
        lnScCase_t inRegion;
        lnScBuild(&onStack, (lnScArm_t)arm, T, NULL);
        lnScBuild(&inRegion, (lnScArm_t)arm, T, &s);

        lnScRun(&onStack);
        lnScRun(&inRegion);

        const char *name = lnScArmName[arm];
        lnScAssertSameWire(name, onStack.y, inRegion.y, onStack.count);
        lnScAssertSameWire(name, onStack.dx, inRegion.dx, onStack.count);
        const layerNormConfig_t *a = onStack.layer->config->layerNorm;
        const layerNormConfig_t *b = inRegion.layer->config->layerNorm;
        lnScAssertSameWire(name, a->gamma->grad, b->gamma->grad, LN_SC_C);
        lnScAssertSameWire(name, a->beta->grad, b->beta->grad, LN_SC_C);
        TEST_ASSERT_EQUAL_size_t_MESSAGE(0, s.top, name);
        if (arm == LN_SC_FLOAT32) {
            TEST_ASSERT_EQUAL_size_t_MESSAGE(3 * odtScratchRound(LN_SC_B * T * sizeof(float)),
                                             s.peak, name);
        } else {
            TEST_ASSERT_TRUE_MESSAGE(s.peak > 0, name);
        }
        lnScFree(&onStack);
        lnScFree(&inRegion);
        odtScratchDeinit(&s);
    }
}

/* A zero loss grad takes the SYM backward's early exit (all-zero dx, neutral scale): it hands the
 * region back there too. */
void testLayerNormSymZeroGradBackwardHandsTheRegionBack(void) {
    odtScratch_t s;
    odtScratchInit(&s, g_lnRegion, sizeof g_lnRegion);
    lnScCase_t c;
    lnScBuild(&c, LN_SC_SYM, 5, &s);
    memset(c.dy->data, 0, c.count * sizeof(int32_t));

    lnScRun(&c);

    TEST_ASSERT_EQUAL_size_t(0, s.top);
    TEST_ASSERT_TRUE(s.peak > 0);
    TEST_ASSERT_EACH_EQUAL_INT32(0, c.dx->data, c.count);
    lnScFree(&c);
    odtScratchDeinit(&s);
}

/* With a region the forward and backward frames do not grow with the sequence: T = 64 vs 4096
 * (G = 128 vs 8192), under every arm: the BFP kernels hold their stats in the region too. */
void testLayerNormStackDoesNotGrowWithTheSequenceLength(void) {
    const size_t lengths[2] = {64, 4096};
    size_t peak[LN_SC_ARMS][2];
    for (int arm = 0; arm < LN_SC_ARMS; arm++) {
        for (size_t k = 0; k < 2; k++) {
            odtScratch_t s;
            odtScratchInit(&s, g_lnRegion, sizeof g_lnRegion);
            lnScCase_t c;
            lnScBuild(&c, (lnScArm_t)arm, lengths[k], &s);
            peak[arm][k] = measurePeakStackBytes(lnScRun, &c, 1u << 20);
            TEST_ASSERT_EQUAL_size_t(0, s.top);
            lnScFree(&c);
            odtScratchDeinit(&s);
        }
    }
    ODT_SKIP_STACK_GROWTH_UNDER_ASAN();
    for (int arm = 0; arm < LN_SC_ARMS; arm++) {
        TEST_ASSERT_INT_WITHIN_MESSAGE(64, 0, (int)peak[arm][1] - (int)peak[arm][0],
                                       lnScArmName[arm]);
    }
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(testLayerNormWithScratchMatchesStackRun);
    RUN_TEST(testLayerNormSymZeroGradBackwardHandsTheRegionBack);
    RUN_TEST(testLayerNormStackDoesNotGrowWithTheSequenceLength);
    RUN_TEST(testLayerNormSymForwardSrKeepsSaturatedCodeOnTheGrid);
    RUN_TEST(testLayerNormSymDxSrKeepsSaturatedCodeOnTheGrid);
    RUN_TEST(testCalcOutputShapeIsIdentity);
    RUN_TEST(testForwardFloatSingleGroup);
    RUN_TEST(testForwardFloatMultiGroup);
    RUN_TEST(testForwardFloatTransposedInput);
    RUN_TEST(testBackwardFloatSingleGroup);
    RUN_TEST(testBackwardFloatMultiGroupAccumulatesGradients);
    RUN_TEST(testBackwardFloatLongGroupAxisGradsStayWithinLogBound);
    RUN_TEST(testBackwardFloatDivergentLayouts);
    RUN_TEST(testFloatIdentityOrderBitIdenticalToPermutedView);
    RUN_TEST(testBackwardFloatFrozenTwinDxIdenticalGradsZero);
    RUN_TEST(testFactoryBuildsGammaOnesBetaZerosAndForwards);
    RUN_TEST(testFactoryOwningDeepCopiesQuantizations);
    RUN_TEST(testFactoryBorrowingDoesNotFreeCallerQuantizations);
    RUN_TEST(testFactoryRank2NormShapeAndExplicitEps);
    RUN_TEST(testForwardFloatSmallVarianceEpsInsideSqrt);
    RUN_TEST(testGoldForwardD1SingleGroup);
    RUN_TEST(testGoldBackwardD1SingleGroup);
    RUN_TEST(testGoldForwardD1MultiGroup);
    RUN_TEST(testGoldBackwardD1MultiGroup);
    RUN_TEST(testGoldForwardD2MultiGroup);
    RUN_TEST(testGoldBackwardD2MultiGroup);
    RUN_TEST(testGoldForwardFullRank);
    RUN_TEST(testGoldBackwardFullRank);
    RUN_TEST(testSymForwardDequantInvariantsMultiGroup);
    RUN_TEST(testSymForwardIntoWidth1OutputExits);
    RUN_TEST(testSymForwardConstantInputEmitsZeros);
    RUN_TEST(testSymForwardMantissaInvariantsViaOnesGamma);
    RUN_TEST(testSymForwardConstantInputAppliesBeta);
    RUN_TEST(testSymGoldParityMultiGroup);
    RUN_TEST(testSymGoldAffine);
    RUN_TEST(testSymGoldSigmaRatio10x);
    RUN_TEST(testSymForwardVarNearEpsReconstructsHalf);
    RUN_TEST(testSymForwardTransposedMatchesContiguous);
    RUN_TEST(testFactorySymInt32StorageQuantizesGammaBeta);
    RUN_TEST(testFactoryOwningSymInt32DeepCopiesQuantizations);
    RUN_TEST(testSymBackwardGoldMultiGroup);
    RUN_TEST(testSymBackwardFrozenTwinDxIdenticalGradsUntouched);
    RUN_TEST(testSymBackwardZeroLossGradEmitsZerosNeutralScale);
    RUN_TEST(testSymBackwardPropLossScaleRefreshedEveryCall);
    RUN_TEST(testSymBackwardGradsAccumulateAcrossCalls);
    RUN_TEST(testSymBackwardVarNearEpsGold);
    RUN_TEST(testSymBackwardDivergentLayoutsBitIdentical);
    RUN_TEST(testFactoryDefaultGradStorageIsFloat32DespiteFullSymProfile);
    RUN_TEST(testFactoryFullSymProfileTrainsSymGrads);
    RUN_TEST(testBackwardFloatGuardsNonFloat32PropLoss);
    RUN_TEST(testBackwardRejectsLossShapeMismatch);
    RUN_TEST(testLayerNormSymRejectsOperandWiderThanInt12);
    RUN_TEST(testForwardRejectsShapeMismatch);
    RUN_TEST(testForwardAcceptsTransposedOutputWithMatchingLogicalDims);
    RUN_TEST(testLayerNormFactoryFrozenElidesGrads);
    RUN_TEST(testLayerNormFactoryDefaultAllocatesGrads);
    RUN_TEST(testLayerNormBackwardFrozenFactoryLayerRunsWithoutGradBuffers);
    RUN_TEST(testBackwardFloatNullPropLossComputesGradsOnly);
    RUN_TEST(testSymBackwardNullPropLossComputesGradsOnly);
    RUN_TEST(testLayerNormForwardBfpGoldAllBfpOperands);
    RUN_TEST(testLayerNormForwardBfpGoldStagedFloat32Operands);
    RUN_TEST(testLayerNormForwardBfpFakeQuantPinTwin);
    RUN_TEST(testLayerNormBackwardBfpGoldAllBfpOperands);
    RUN_TEST(testLayerNormBackwardBfpNullPropLossComputesGradsOnly);
    RUN_TEST(testLayerNormBackwardBfpFrozenSkipsGrads);
    RUN_TEST(testLayerNormBackwardBfpGradsAccumulateAcrossCalls);
    RUN_TEST(testLayerNormBackwardFloat32PinnedStillRejectsBfpWires);
    RUN_TEST(testFactoryUniformBfpProfileBuildsAndForwards);
    RUN_TEST(testFactoryBfpGammaGeometryDerivedFromParamLength);
    RUN_TEST(testFactoryWiresOnlyBfpProfileBuilds);
    RUN_TEST(testFactoryRejectsSymGammaUnderBfpForward);
    RUN_TEST(testFactoryRejectsFloat32MathOverBfpParams);
    RUN_TEST(testFactoryRejectsFloat32BackwardOverBfpWires);
    RUN_TEST(testFactoryRejectsGroupedBfpGradTemplate);
    RUN_TEST(testFactoryBfpGradStorageBuildsPerTensor);
    RUN_TEST(testFactoryOwningBfpDeepCopiesQuantizations);
    RUN_TEST(testLayerNormSrForwardIsAPureFunctionOfItsForwardOpKey);
    RUN_TEST(testLayerNormSymDxRoundsWithItsNormDxStream);
    RUN_TEST(testFactoryRejectsBfpMathWithoutBfpWireAnchor);
    RUN_TEST(testFactoryRejectsNonFloat32GradStorageUnderFloat32Backward);
    RUN_TEST(testFactoryRejectsUnsetGradAccModeUnderQuantizedBackward);
    RUN_TEST(testFactoryRejectsUnsupportedArithmetic);
    RUN_TEST(testFactoryRejectsSymMathWithoutSymOperands);
    RUN_TEST(testSymBackwardRejectsFloat32Wires);
    RUN_TEST(testSymBackwardRejectsWideGammaAndLoss);
    RUN_TEST(testSymBackwardRejectsARequantizedFloat32Gamma);
    RUN_TEST(testBackwardFloatGuardsSymOperands);
    return UNITY_END();
}
