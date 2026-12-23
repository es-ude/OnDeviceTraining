#define SOURCE_FILE "ODT_CONV1D"

#include "Conv1d.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

#include "BfpKernelSupport.h"
#include "CheckedSize.h"
#include "Common.h"
#include "Conv1dKernel.h"
#include "Conv1dWeightNorm.h"
#include "ConvTranspose1dKernel.h"
#include "ExecuteOp.h"
#include "Layer.h"
#include "LayerExec.h"
#include "LayerWireGuards.h"
#include "Mul.h"
#include "Quantization.h"
#include "Reduce.h"
#include "ScaleCanon.h"
#include "Scratch.h"
#include "SlidingWindow1d.h"
#include "SymAccumGuard.h"
#include "SymGroupedWeight.h"
#include "Tensor.h"

void conv1dValidateConfig(const conv1dConfig_t *cfg, const char *who) {
    const kernel_t *kernel = cfg->kernel;
    const size_t *weightDims = cfg->weights->param->shape->dimensions;
    if (kernel->stride == 0 || kernel->dilation == 0) {
        PRINT_ERROR("%s: stride (%zu) and dilation (%zu) must be >= 1", who, kernel->stride,
                    kernel->dilation);
        exit(1);
    }
    if (cfg->groups == 0) {
        PRINT_ERROR("%s: groups must be >= 1", who);
        exit(1);
    }
    if (weightDims[0] % cfg->groups != 0) {
        PRINT_ERROR("%s: outChannels (%zu) must be divisible by groups (%zu)", who, weightDims[0],
                    cfg->groups);
        exit(1);
    }
    if (kernel->size != weightDims[2]) {
        PRINT_ERROR("%s: kernel->size (%zu) must equal weight kernelSize (%zu)", who, kernel->size,
                    weightDims[2]);
        exit(1);
    }
    if (cfg->bias != NULL && calcNumberOfElementsByTensor(cfg->bias->param) != weightDims[0]) {
        PRINT_ERROR("%s: bias length (%zu) must equal outChannels (%zu)", who,
                    calcNumberOfElementsByTensor(cfg->bias->param), weightDims[0]);
        exit(1);
    }
}

void initConv1dConfigWithWeightsAndBias(conv1dConfig_t *conv1dConfig, kernel_t *kernel,
                                        parameter_t *weights, parameter_t *bias, size_t groups,
                                        quantization_t *forwardQ, quantization_t *weightGradQ,
                                        quantization_t *biasGradQ, quantization_t *propLossQ) {
    conv1dConfig->kernel = kernel;
    conv1dConfig->weights = weights;
    conv1dConfig->bias = bias;
    conv1dConfig->groups = groups;
    conv1dConfig->forwardMath = arithmeticFromQuantizationOrDefault(forwardQ);
    conv1dConfig->weightGradMath = arithmeticFromQuantizationOrDefault(weightGradQ);
    conv1dConfig->biasGradMath = arithmeticFromQuantizationOrDefault(biasGradQ);
    conv1dConfig->propLossMath = arithmeticFromQuantizationOrDefault(propLossQ);
    conv1dConfig->outputQ = forwardQ;
    conv1dConfig->propLossQ = propLossQ;
    conv1dConfig->ownsQuantizations = false;
    conv1dConfig->weightGradAccMode = OUT_ACC_DYNAMIC_RESCALE;
    conv1dConfig->biasGradAccMode = OUT_ACC_DYNAMIC_RESCALE;
    conv1dConfig->frozen = false;
    conv1dConfig->weightNorm = NULL;
    conv1dValidateConfig(conv1dConfig, "Conv1d");
}

/* Carries the layer geometry plus, for a grouped SYM/ASYM weight, the stored
 * weight's group metadata, because executeOp's unpacked scratch does not retain
 * its per-group scales. The F and S arms of the forward and dx carry
 * groupedOperand = 2 (the weight is inputs[1]): dx reads the weight in its
 * stored flat layout, so the same groups apply. */
typedef struct conv1dForwardCtx {
    const conv1dConfig_t *cfg;
    const symGroupedWeight_t *groupedWeight; /* NULL unless the weight is grouped SYM or ASYM
                                                (then STACK storage of the frame, see
                                                symGroupedWeightOrNull) */
    size_t dxOutputPadding; /* dx only: VALID input positions past the last window */
} conv1dForwardCtx_t;

/* Forward operands are {input, weights} or {input, weights, bias}; a missing
 * bias is omitted, not NULL-padded. */
static void forwardKernelFloat(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                               const void *ctx, rngStream_t *rs) {
    (void)auxOut;
    const conv1dForwardCtx_t *fctx = ctx;
    const conv1dConfig_t *cfg = fctx->cfg;
    tensor_t *bias = (n > 2) ? ops[2] : NULL;
    conv1dKernelFloat32(ops[0], ops[1], bias, cfg->kernel, cfg->groups, rawOut);
}
static void forwardKernelSym(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                             const void *ctx, rngStream_t *rs) {
    (void)auxOut;
    const conv1dForwardCtx_t *fctx = ctx;
    const conv1dConfig_t *cfg = fctx->cfg;
    tensor_t *bias = (n > 2) ? ops[2] : NULL;
    if (fctx->groupedWeight != NULL) {
        conv1dKernelSymInt32Grouped(ops[0], ops[1], bias, cfg->kernel, cfg->groups, rawOut,
                                    fctx->groupedWeight, rs);
    } else {
        conv1dKernelSymInt32(ops[0], ops[1], bias, cfg->kernel, cfg->groups, rawOut, rs);
    }
}
/* BFP operands arrive unpacked and carry their own block metadata, so only the
 * geometry comes from ctx; groupedWeight is always NULL for BFP weights.
 * rawOut is the BFP_RAW the forward opts into (the arm's rawOut), folded in
 * int32 by the kernel; the OUT_WRITE epilogue re-blocks or dequantizes it. */
static void forwardKernelBfpRaw(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                                const void *ctx, rngStream_t *rs) {
    (void)auxOut;
    (void)rs; /* SR belongs to the re-block, never to the fold */
    const conv1dForwardCtx_t *fctx = ctx;
    const conv1dConfig_t *cfg = fctx->cfg;
    tensor_t *bias = (n > 2) ? ops[2] : NULL;
    conv1dKernelBfpRaw(ops[0], ops[1], bias, cfg->kernel, cfg->groups, rawOut);
}

static const opDesc_t conv1dForwardOp = {
    .name = "Conv1d forward",
    .arm = {[ARITH_FLOAT32] = {.fn = forwardKernelFloat, .groupedOperand = 2},
            [ARITH_SYM_INT32] = {.fn = forwardKernelSym, .groupedOperand = 2},
            [ARITH_BFP] = {.fn = forwardKernelBfpRaw, .rawOut = BFP_RAW_FORWARD}},
    .stage = OP_STAGE_AT_ANCHOR,
};

/* OP(k) of each funnel op of this layer, for layerExecOpKey. Part of the
 * value contract: append, never renumber. */
enum {
    CONV1D_OP_FORWARD = 0,
    CONV1D_OP_WEIGHT_GRAD = 1,
    CONV1D_OP_BIAS_GRAD = 2,
    CONV1D_OP_PROP_LOSS = 3,
    CONV1D_OP_WN_WEIGHT = 4,
    CONV1D_OP_WN_G_GRAD = 5,
    CONV1D_OP_WN_V_GRAD = 6,
};

/* Weight norm's own math: FLOAT32, whatever the conv's slots say. */
static const arithmetic_t WEIGHT_NORM_MATH = {.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY};

static void conv1dForwardOps(layer_t *layer, tensor_t *input, tensor_t *output,
                             const layerExec_t *exec) {
    rngKey_t opKey;
    conv1dConfig_t *cfg = layer->config->conv1d;
    tensor_t *weightTensor = cfg->weights->param;
    tensor_t *biasTensor = cfg->bias ? cfg->bias->param : NULL;

    symQConfig_t asymWeightView; /* lifetime: this frame (SymGroupedWeight.h view doc) */
    symGroupedWeight_t groupedWeightCtx;
    const symGroupedWeight_t *groupedWeight =
        symGroupedWeightOrNull(weightTensor, &asymWeightView, &groupedWeightCtx);
    conv1dForwardCtx_t fctx = {.cfg = cfg, .groupedWeight = groupedWeight};

    size_t outDims[3];
    size_t outOrder[3];
    shape_t outExpected = {.dimensions = outDims, .orderOfDimensions = outOrder};
    conv1dCalcOutputShape(layer, input->shape, &outExpected);
    layerRequireDenseWire(output, &outExpected, "Conv1d forward", "output");

    const bfpQConfig_t *bfpAnchor = NULL;
    if (cfg->forwardMath.type == ARITH_BFP) {
        /* BFP-stored weights set the widths at which FLOAT32-stored input and
         * bias are staged; BFP-stored operands are borrowed unstaged. */
        if (weightTensor->quantization->type != BFP) {
            PRINT_ERROR("Conv1d: ARITH_BFP forward requires BFP-stored weights (FLOAT32-init + "
                        "requantizeTensorInPlace, see docs/conventions/arithmetic-bfp.md); got "
                        "dtype %d",
                        (int)weightTensor->quantization->type);
            exit(1);
        }
        bfpAnchor = weightTensor->quantization->qConfig;
    }

    /* w from v and g before every forward, eval included, so a forward never sees a w older than
     * the last update. */
    if (cfg->weightNorm != NULL) {
        executeOpDesc(&conv1dWeightNormWeightOp,
                      &(opBind_t){
                          .inputs = {cfg->weightNorm->v->param, cfg->weightNorm->g->param},
                          .nInputs = 2,
                          .arithmetic = WEIGHT_NORM_MATH,
                          .mode = OUT_WRITE,
                          .key = layerExecOpKey(exec, RNG_TAG_FORWARD, CONV1D_OP_WN_WEIGHT, &opKey),
                          .scratch = layerExecScratch(exec),
                      },
                      weightTensor);
    }

    executeOpDesc(&conv1dForwardOp,
                  &(opBind_t){
                      .inputs = {input, weightTensor, biasTensor},
                      .nInputs = biasTensor != NULL ? 3 : 2,
                      .arithmetic = cfg->forwardMath,
                      .mode = OUT_WRITE,
                      .bfpAnchor = bfpAnchor,
                      .ctx = &fctx,
                      .key = layerExecOpKey(exec, RNG_TAG_FORWARD, CONV1D_OP_FORWARD, &opKey),
                      .scratch = layerExecScratch(exec),
                  },
                  output);
}

void conv1dForward(layer_t *layer, tensor_t *input, tensor_t *output, const layerExec_t *exec) {
    conv1dForwardOps(layer, input, output, exec);
}

/* Gradient adapters take ctx = conv1dConfig_t* for the geometry. FLOAT32/SYM
 * weight gradients (and their BFP twin, on int32 accumulators) accumulate into
 * uninitialized executeOp scratch, so clear it first. SYM weight gradients set
 * the scale s_in*s_loss; SYM bias gradients keep the loss scale and leave the
 * rescale to the executeOp accumulate epilogue. */
static void weightGradKernelFloat(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                                  const void *ctx, rngStream_t *rs) {
    (void)n;
    (void)auxOut;
    const conv1dConfig_t *cfg = ctx;
    tensor_t *forwardInput = ops[0];
    tensor_t *lossGrad = ops[1];

    size_t batch = forwardInput->shape->dimensions[0];
    size_t inChannels = forwardInput->shape->dimensions[1];
    size_t inputLength = forwardInput->shape->dimensions[2];
    size_t outChannels = lossGrad->shape->dimensions[1];
    size_t outputLength = lossGrad->shape->dimensions[2];
    size_t kernelSize = cfg->weights->param->shape->dimensions[2];

    size_t groups = cfg->groups;
    size_t inChPerGroup = inChannels / groups;
    size_t outChPerGroup = outChannels / groups;

    windowGeometry1d_t geom = windowGeometry1dCalc(inputLength, cfg->kernel);

    float const *xArr = (float const *)forwardInput->data;
    float const *gyArr = (float const *)lossGrad->data;
    float *gwArr = (float *)rawOut->data;
    memset(gwArr, 0,
           calcNumberOfBytesForData(rawOut->quantization, calcNumberOfElementsByTensor(rawOut)));

    for (size_t b = 0; b < batch; b++) {
        for (size_t g = 0; g < groups; g++) {
            size_t inLo = g * inChPerGroup;
            size_t outLo = g * outChPerGroup;

            for (size_t ocOffset = 0; ocOffset < outChPerGroup; ocOffset++) {
                size_t oc = outLo + ocOffset;
                for (size_t outPos = 0; outPos < outputLength; outPos++) {
                    windowSlice1d_t slice = windowSlice1dAt(&geom, outPos);
                    float gy = gyArr[(b * outChannels + oc) * outputLength + outPos];

                    for (size_t icOffset = 0; icOffset < inChPerGroup; icOffset++) {
                        size_t ic = inLo + icOffset;
                        for (size_t i = 0; i < slice.validCount; i++) {
                            size_t inputIdx = slice.firstValidInputIdx + i * geom.dilation;
                            size_t kernelIdx = slice.firstValidKernelOffset + i;

                            float xv = xArr[(b * inChannels + ic) * inputLength + inputIdx];
                            gwArr[(oc * inChPerGroup + icOffset) * kernelSize + kernelIdx] +=
                                xv * gy;
                        }
                    }
                }
            }
        }
    }
}

static void biasGradKernelFloat(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                                const void *ctx, rngStream_t *rs) {
    (void)n;
    (void)auxOut;
    (void)ctx;
    tensor_t *lossGrad = ops[0];

    size_t batch = lossGrad->shape->dimensions[0];
    size_t outChannels = lossGrad->shape->dimensions[1];
    size_t outputLength = lossGrad->shape->dimensions[2];

    channelSumFloat32((const float *)lossGrad->data, batch, outChannels, outputLength,
                      (float *)rawOut->data);
}

/* Weight-grad scatter, instantiated twice by weightGradKernelSym with `checked`
 * a compile-time constant: false is a plain multiply-accumulate, true routes
 * every accumulate through the SYM accumulator guard (SymAccumGuard.h). */
SYM_ACCUM_ALWAYS_INLINE void
conv1dWeightGradSymScatter(size_t batch, size_t groups, size_t inChPerGroup, size_t outChPerGroup,
                           size_t inChannels, size_t outChannels, size_t inputLength,
                           size_t outputLength, size_t kernelSize, const windowGeometry1d_t *geomIn,
                           const int32_t *xArr, const int32_t *gyArr, int32_t *interData,
                           const bool checked, const symAccumSite_t *site) {
    const windowGeometry1d_t geom = *geomIn;
    for (size_t b = 0; b < batch; b++) {
        for (size_t g = 0; g < groups; g++) {
            size_t inLo = g * inChPerGroup;
            size_t outLo = g * outChPerGroup;

            for (size_t ocOffset = 0; ocOffset < outChPerGroup; ocOffset++) {
                size_t oc = outLo + ocOffset;
                for (size_t outPos = 0; outPos < outputLength; outPos++) {
                    windowSlice1d_t slice = windowSlice1dAt(&geom, outPos);
                    int32_t gy = gyArr[(b * outChannels + oc) * outputLength + outPos];

                    for (size_t icOffset = 0; icOffset < inChPerGroup; icOffset++) {
                        size_t ic = inLo + icOffset;
                        for (size_t i = 0; i < slice.validCount; i++) {
                            size_t inputIdx = slice.firstValidInputIdx + i * geom.dilation;
                            size_t kernelIdx = slice.firstValidKernelOffset + i;

                            int32_t xv = xArr[(b * inChannels + ic) * inputLength + inputIdx];
                            size_t gwIdx = (oc * inChPerGroup + icOffset) * kernelSize + kernelIdx;
                            interData[gwIdx] = symMac(interData[gwIdx], xv, gy, checked, site);
                        }
                    }
                }
            }
        }
    }
}

#define CONV1D_WG_PARAMS                                                                           \
    size_t batch, size_t groups, size_t inChPerGroup, size_t outChPerGroup, size_t inChannels,     \
        size_t outChannels, size_t inputLength, size_t outputLength, size_t kernelSize,            \
        const windowGeometry1d_t *geomIn, const int32_t *xArr, const int32_t *gyArr,               \
        int32_t *interData, const symAccumSite_t *site
#define CONV1D_WG_ARGS(checked)                                                                    \
    batch, groups, inChPerGroup, outChPerGroup, inChannels, outChannels, inputLength,              \
        outputLength, kernelSize, geomIn, xArr, gyArr, interData, checked, site

SYM_ACCUM_NOINLINE void conv1dWeightGradSymScatterSafe(CONV1D_WG_PARAMS) {
    conv1dWeightGradSymScatter(CONV1D_WG_ARGS(false));
}

SYM_ACCUM_NOINLINE void conv1dWeightGradSymScatterChecked(CONV1D_WG_PARAMS) {
    conv1dWeightGradSymScatter(CONV1D_WG_ARGS(true));
}

static void weightGradKernelSym(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                                const void *ctx, rngStream_t *rs) {
    (void)n;
    (void)auxOut;
    const conv1dConfig_t *cfg = ctx;
    tensor_t *forwardInput = ops[0];
    tensor_t *lossGrad = ops[1];

    size_t batch = forwardInput->shape->dimensions[0];
    size_t inChannels = forwardInput->shape->dimensions[1];
    size_t inputLength = forwardInput->shape->dimensions[2];
    size_t outChannels = lossGrad->shape->dimensions[1];
    size_t outputLength = lossGrad->shape->dimensions[2];
    size_t kernelSize = cfg->weights->param->shape->dimensions[2];

    size_t groups = cfg->groups;
    size_t inChPerGroup = inChannels / groups;
    size_t outChPerGroup = outChannels / groups;

    windowGeometry1d_t geom = windowGeometry1dCalc(inputLength, cfg->kernel);

    float inScale =
        loadCanonScale(&((symInt32QConfig_t *)forwardInput->quantization->qConfig)->scale);
    float lossScale =
        loadCanonScale(&((symInt32QConfig_t *)lossGrad->quantization->qConfig)->scale);

    int32_t *interData = (int32_t *)rawOut->data;
    memset(interData, 0,
           calcNumberOfBytesForData(rawOut->quantization, calcNumberOfElementsByTensor(rawOut)));
    storeCanonScale(&((symInt32QConfig_t *)rawOut->quantization->qConfig)->scale,
                    canonProductScale(inScale, lossScale, ODT_SCALE_NEAREST));

    int32_t const *xArr = (int32_t const *)forwardInput->data;
    int32_t const *gyArr = (int32_t const *)lossGrad->data;

    /* Each weight-grad element receives one product per (batch, outPos) pair,
     * so N = batch * outputLength; no seed (interData starts zeroed). */
    uint8_t xBits = ((symInt32QConfig_t *)forwardInput->quantization->qConfig)->qMaxBits;
    uint8_t gyBits = ((symInt32QConfig_t *)lossGrad->quantization->qConfig)->qMaxBits;
    symAccumSite_t site = symAccumSiteInit("conv1dCalcWeightGradsSymInt32 (batch*outputLength)",
                                           batch * outputLength, xBits, gyBits, 0);
    if (symAccumProvenSafe(&site)) {
        conv1dWeightGradSymScatterSafe(batch, groups, inChPerGroup, outChPerGroup, inChannels,
                                       outChannels, inputLength, outputLength, kernelSize, &geom,
                                       xArr, gyArr, interData, &site);
    } else {
        conv1dWeightGradSymScatterChecked(batch, groups, inChPerGroup, outChPerGroup, inChannels,
                                          outChannels, inputLength, outputLength, kernelSize, &geom,
                                          xArr, gyArr, interData, &site);
    }
}

/* What the scatter walk of weightGradBfpScatter reads (eAccOf from its
 * pre-pass). */
typedef struct conv1dWgBfpScatterWalk {
    size_t batch, groups, inChannels, inputLength, outChannels, outputLength, kernelSize;
    size_t inChPerGroup, outChPerGroup;
    windowGeometry1d_t geom;
    const bfpQConfig_t *xQC;
    const bfpQConfig_t *gyQC;
    int32_t xExpBias, gyExpBias;
    const int32_t *xArr;
    const int32_t *gyArr;
    const int *eAccOf; /* [outChannels] */
    int32_t *acc;
} conv1dWgBfpScatterWalk_t;

/* The MAC walk (BFP_WALK_NOINLINE: no VLA in this frame). */
BFP_WALK_NOINLINE void weightGradBfpScatterWalk(const conv1dWgBfpScatterWalk_t *p) {
    size_t batch = p->batch, groups = p->groups, inChannels = p->inChannels;
    size_t inputLength = p->inputLength, outChannels = p->outChannels;
    size_t outputLength = p->outputLength, kernelSize = p->kernelSize;
    size_t inChPerGroup = p->inChPerGroup, outChPerGroup = p->outChPerGroup;
    windowGeometry1d_t geom = p->geom;
    const bfpQConfig_t *xQC = p->xQC;
    const bfpQConfig_t *gyQC = p->gyQC;
    int32_t xExpBias = p->xExpBias, gyExpBias = p->gyExpBias;
    int32_t const *xArr = p->xArr;
    int32_t const *gyArr = p->gyArr;
    const int *eAccOf = p->eAccOf;
    int32_t *acc = p->acc;

    bfpGroupRange_t xRange = {0};
    bfpGroupRange_t gyRange = {0};

    for (size_t b = 0; b < batch; b++) {
        for (size_t g = 0; g < groups; g++) {
            size_t inLo = g * inChPerGroup;
            size_t outLo = g * outChPerGroup;

            for (size_t ocOffset = 0; ocOffset < outChPerGroup; ocOffset++) {
                size_t oc = outLo + ocOffset;
                for (size_t outPos = 0; outPos < outputLength; outPos++) {
                    windowSlice1d_t slice = windowSlice1dAt(&geom, outPos);
                    size_t gyIdx = (b * outChannels + oc) * outputLength + outPos;
                    int32_t gy = gyArr[gyIdx];
                    int gyShift =
                        eAccOf[oc] -
                        ((int)gyQC->exponents[bfpGroupAt(&gyRange, gyQC, gyIdx)] - gyExpBias);

                    for (size_t icOffset = 0; icOffset < inChPerGroup; icOffset++) {
                        size_t ic = inLo + icOffset;
                        for (size_t i = 0; i < slice.validCount; i++) {
                            size_t inputIdx = slice.firstValidInputIdx + i * geom.dilation;
                            size_t kernelIdx = slice.firstValidKernelOffset + i;

                            size_t xIdx = (b * inChannels + ic) * inputLength + inputIdx;
                            int shift =
                                gyShift -
                                ((int)xQC->exponents[bfpGroupAt(&xRange, xQC, xIdx)] - xExpBias);
                            acc[(oc * inChPerGroup + icOffset) * kernelSize + kernelIdx] +=
                                bfpAlignPartial(mulInt32s(xArr[xIdx], gy), shift);
                        }
                    }
                }
            }
        }
    }
}

/* weightGradKernelFloat's loop with an int32 raw accumulator per gw element
 * (acc, gwElems entries). Every product x * gy enters as product *
 * 2^-(E_acc - Ex - Egy) (bfpAlignPartial: exact left shift or half-away right
 * shift), E_acc fixed per output channel before the walk (eAccOf, one entry
 * per output channel): max over the batch of the input rows' max exponent
 * (the channel's conv group) + the loss row's max exponent, each over the
 * groups holding a nonzero code (a zero group never sets E_acc; nothing
 * set: 0), plus the guard of bfpFoldGuardBits over N = batch * (most output
 * positions one tap reaches). So no accumulator can leave int32; every product is its own
 * one-product segment. Shared by both weightGrad kernels below, which
 * differ only in what they make of the finished sums. */
static void weightGradBfpScatter(const conv1dConfig_t *cfg, tensor_t *forwardInput,
                                 tensor_t *lossGrad, int32_t *acc, size_t gwElems, int *eAccOf) {
    size_t batch = forwardInput->shape->dimensions[0];
    size_t inChannels = forwardInput->shape->dimensions[1];
    size_t inputLength = forwardInput->shape->dimensions[2];
    size_t outChannels = lossGrad->shape->dimensions[1];
    size_t outputLength = lossGrad->shape->dimensions[2];
    size_t kernelSize = cfg->weights->param->shape->dimensions[2];

    size_t groups = cfg->groups;
    size_t inChPerGroup = inChannels / groups;
    size_t outChPerGroup = outChannels / groups;

    windowGeometry1d_t geom = windowGeometry1dCalc(inputLength, cfg->kernel);

    bfpQConfig_t *xQC = forwardInput->quantization->qConfig;
    bfpQConfig_t *gyQC = lossGrad->quantization->qConfig;

    for (size_t oc = 0; oc < outChannels; oc++) {
        eAccOf[oc] = 0; /* a channel without products keeps 0 */
    }
    memset(acc, 0, gwElems * sizeof(int32_t));
    if (gwElems == 0) {
        return;
    }

    size_t maxTaps = 0;
    for (size_t k = 0; k < kernelSize; k++) {
        size_t tapLo;
        size_t tapHi;
        windowTapOutputRange1d(&geom, k, &tapLo, &tapHi);
        maxTaps = tapHi - tapLo > maxTaps ? tapHi - tapLo : maxTaps;
    }
    int guard = bfpFoldGuardBits(batch * maxTaps, xQC->mantissaBits, gyQC->mantissaBits, 0,
                                 "conv1dCalcWeightGradsBfp");

    int32_t const *xArr = (int32_t const *)forwardInput->data;
    int32_t const *gyArr = (int32_t const *)lossGrad->data;
    int32_t xExpBias = bfpExponentBias(xQC);
    int32_t gyExpBias = bfpExponentBias(gyQC);

    /* Pre-pass (stack tables sized by the topology): E_acc per output
     * channel. */
    if (batch > 0 && inputLength > 0 && outputLength > 0) {
        int xMaxOf[batch * groups];
        bfpRowCursor_t xc = {.group = 0, .groupEnd = xQC->groupSize};
        for (size_t b = 0; b < batch; b++) {
            for (size_t g = 0; g < groups; g++) {
                xMaxOf[b * groups + g] = bfpRowMaxExponent(
                    &xc, xQC, xExpBias, xArr, (b * inChannels + g * inChPerGroup) * inputLength,
                    inChPerGroup * inputLength);
            }
        }
        int eTop[outChannels];
        bfpRowCursor_t gc = {.group = 0, .groupEnd = gyQC->groupSize};
        for (size_t b = 0; b < batch; b++) {
            size_t cg = 0; /* oc's conv group, by cursor (no division) */
            size_t cgEnd = outChPerGroup;
            for (size_t oc = 0; oc < outChannels; oc++) {
                if (oc >= cgEnd) {
                    cg++;
                    cgEnd += outChPerGroup;
                }
                int e = bfpLiveExpSum(bfpRowMaxExponent(&gc, gyQC, gyExpBias, gyArr,
                                                        (b * outChannels + oc) * outputLength,
                                                        outputLength),
                                      xMaxOf[b * groups + cg]);
                eTop[oc] = (b == 0 || e > eTop[oc]) ? e : eTop[oc];
            }
        }
        for (size_t oc = 0; oc < outChannels; oc++) {
            eAccOf[oc] = bfpLiveTopOrZero(eTop[oc]) + guard;
        }
    }

    conv1dWgBfpScatterWalk_t walk = {.batch = batch,
                                     .groups = groups,
                                     .inChannels = inChannels,
                                     .inputLength = inputLength,
                                     .outChannels = outChannels,
                                     .outputLength = outputLength,
                                     .kernelSize = kernelSize,
                                     .inChPerGroup = inChPerGroup,
                                     .outChPerGroup = outChPerGroup,
                                     .geom = geom,
                                     .xQC = xQC,
                                     .gyQC = gyQC,
                                     .xExpBias = xExpBias,
                                     .gyExpBias = gyExpBias,
                                     .xArr = xArr,
                                     .gyArr = gyArr,
                                     .eAccOf = eAccOf,
                                     .acc = acc};
    weightGradBfpScatterWalk(&walk);
}

/* FLOAT32 grads and the fixed grid (BFP_RAW_NONE): the scatter's sums become
 * the float acc * 2^E_acc in place -- the bridge into the FLOAT32 raw. */
static void weightGradKernelBfp(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                                const void *ctx, rngStream_t *rs) {
    (void)n;
    (void)auxOut;
    (void)rs;
    const conv1dConfig_t *cfg = ctx;
    size_t outChannels = ops[1]->shape->dimensions[1];
    int eAccOf[outChannels > 0 ? outChannels : 1];
    size_t gwElems = calcNumberOfElementsByTensor(rawOut);
    int32_t *acc = (int32_t *)rawOut->data;
    weightGradBfpScatter(cfg, ops[0], ops[1], acc, gwElems, eAccOf);
    if (gwElems == 0) {
        return;
    }
    size_t rowLen = gwElems / outChannels;
    for (size_t oc = 0; oc < outChannels; oc++) {
        for (size_t j = 0; j < rowLen; j++) {
            float v = ldexpf((float)acc[oc * rowLen + j], eAccOf[oc]);
            memcpy(&acc[oc * rowLen + j], &v, sizeof(v));
        }
    }
}

/* BFP grads under DYNAMIC_RESCALE (BFP_RAW_BACKWARD_ACC): the scatter's sums
 * become the BFP_RAW on the grad's geometry (bfpRawEmitFromRows: one
 * exponent per grad group from the data, rows = output channels of cinG * K
 * sums each), integer only; the funnel accumulates it into the grad. */
static void weightGradKernelBfpRaw(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                                   const void *ctx, rngStream_t *rs) {
    (void)n;
    (void)auxOut;
    (void)rs;
    if (rawOut->quantization->type != BFP_RAW) {
        PRINT_ERROR("Conv1d backward (BFP weightGrad): the integer kernel needs a BFP_RAW raw "
                    "(opSpec_t.bfpRawOut = BFP_RAW_BACKWARD_ACC)");
        exit(1);
    }
    const conv1dConfig_t *cfg = ctx;
    size_t outChannels = ops[1]->shape->dimensions[1];
    int eAccOf[outChannels > 0 ? outChannels : 1];
    size_t gwElems = calcNumberOfElementsByTensor(rawOut);
    int32_t *acc = (int32_t *)rawOut->data;
    weightGradBfpScatter(cfg, ops[0], ops[1], acc, gwElems, eAccOf);
    bfpRawEmitFromRows(acc, gwElems, eAccOf, gwElems > 0 ? gwElems / outChannels : 0,
                       rawOut->quantization->qConfig, "conv1dCalcWeightGradsBfp");
}

static const opDesc_t conv1dWeightGradOp = {
    .name = "Conv1d backward (weightGrad)",
    .arm = {[ARITH_FLOAT32] = {.fn = weightGradKernelFloat},
            [ARITH_SYM_INT32] = {.fn = weightGradKernelSym},
            [ARITH_BFP] = {.fn = weightGradKernelBfp, .fnRawAcc = weightGradKernelBfpRaw}},
    .stage = OP_STAGE_AT_ANCHOR,
};

/* A weight-normed conv's dW is the input of its v and g grads, written fresh by every backward:
 * only those two accumulate. A plain conv accumulates dW under its own mode. */
static outputMode_t conv1dWeightGradMode(const conv1dConfig_t *cfg) {
    return cfg->weightNorm != NULL ? OUT_WRITE : cfg->weightGradAccMode;
}

/* Runs the weight-grad op under the config's own weightGradMath, whichever
 * entry called it. The BFP width anchor is the weight's qConfig, read
 * unchecked: an ARITH_BFP slot needs BFP-stored weights, which conv1dBackward
 * checks and a direct caller must guarantee. */
static void conv1dWeightGradEmit(const conv1dConfig_t *cfg, tensor_t *forwardInput,
                                 tensor_t *lossGrad, const rngKey_t *key, odtScratch_t *scratch) {
    executeOpDesc(&conv1dWeightGradOp,
                  &(opBind_t){
                      .inputs = {forwardInput, lossGrad},
                      .nInputs = 2,
                      .arithmetic = cfg->weightGradMath,
                      .mode = conv1dWeightGradMode(cfg),
                      .bfpAnchor = cfg->weightGradMath.type == ARITH_BFP
                                       ? cfg->weights->param->quantization->qConfig
                                       : NULL,
                      .ctx = cfg,
                      .key = key,
                      .scratch = scratch,
                  },
                  cfg->weights->grad);
}

void conv1dCalcWeightGradsSymInt32(conv1dConfig_t *cfg, tensor_t *forwardInput, tensor_t *lossGrad,
                                   const rngKey_t *key) {
    conv1dWeightGradEmit(cfg, forwardInput, lossGrad, key, NULL);
}

void conv1dCalcWeightGradsBfp(conv1dConfig_t *cfg, tensor_t *forwardInput, tensor_t *lossGrad,
                              const rngKey_t *key) {
    conv1dWeightGradEmit(cfg, forwardInput, lossGrad, key, NULL);
}

/* Per-channel sum of loss codes over batch * outputLength terms. The loop body
 * is instantiated twice (SymAccumGuard.h): unchanged when the loss wire's
 * declared width proves the sum fits int32, overflow-checked otherwise. */
SYM_ACCUM_ALWAYS_INLINE void biasGradSumLoopsSym(const int32_t *gyArr, int32_t *rawArr,
                                                 size_t batch, size_t outChannels,
                                                 size_t outputLength, const bool checked,
                                                 const symAccumSite_t *site) {
    for (size_t oc = 0; oc < outChannels; oc++) {
        int32_t sum = 0;
        for (size_t b = 0; b < batch; b++) {
            for (size_t outPos = 0; outPos < outputLength; outPos++) {
                sum = symAdd(sum, gyArr[(b * outChannels + oc) * outputLength + outPos], checked,
                             site);
            }
        }
        rawArr[oc] = sum;
    }
}

SYM_ACCUM_NOINLINE void biasGradSumLoopsSymSafe(const int32_t *gyArr, int32_t *rawArr, size_t batch,
                                                size_t outChannels, size_t outputLength,
                                                const symAccumSite_t *site) {
    biasGradSumLoopsSym(gyArr, rawArr, batch, outChannels, outputLength, false, site);
}

SYM_ACCUM_NOINLINE void biasGradSumLoopsSymChecked(const int32_t *gyArr, int32_t *rawArr,
                                                   size_t batch, size_t outChannels,
                                                   size_t outputLength,
                                                   const symAccumSite_t *site) {
    biasGradSumLoopsSym(gyArr, rawArr, batch, outChannels, outputLength, true, site);
}

static void biasGradKernelSym(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                              const void *ctx, rngStream_t *rs) {
    (void)n;
    (void)auxOut;
    (void)ctx;
    tensor_t *lossGrad = ops[0];

    size_t batch = lossGrad->shape->dimensions[0];
    size_t outChannels = lossGrad->shape->dimensions[1];
    size_t outputLength = lossGrad->shape->dimensions[2];

    int32_t const *gyArr = (int32_t const *)lossGrad->data;
    int32_t *rawArr = (int32_t *)rawOut->data;
    float lossScale =
        loadCanonScale(&((symInt32QConfig_t *)lossGrad->quantization->qConfig)->scale);

    /* int32 accumulator (NO int64). The loss wire's declared qMaxBits bounds each
     * code, so N * 2^(q-1) <= INT32_MAX proves the sum safe (16-bit wire:
     * N <= 65535); otherwise the checked twin aborts on the first real overflow.
     * checkedMulSize: a wrapped count must not select the unchecked loop. */
    size_t terms;
    if (!checkedMulSize(batch, outputLength, &terms)) {
        PRINT_ERROR("Conv1d biasGrad: batch %zu * outputLength %zu overflows size_t", batch,
                    outputLength);
        exit(1);
    }
    uint8_t lossBits = ((symInt32QConfig_t *)lossGrad->quantization->qConfig)->qMaxBits;
    symAccumSite_t site = symAccumSiteInitSum("Conv1d biasGrad", terms, lossBits);
    if (symAccumProvenSafe(&site)) {
        biasGradSumLoopsSymSafe(gyArr, rawArr, batch, outChannels, outputLength, &site);
    } else {
        biasGradSumLoopsSymChecked(gyArr, rawArr, batch, outChannels, outputLength, &site);
    }
    storeCanonScale(&((symInt32QConfig_t *)rawOut->quantization->qConfig)->scale, lossScale);
}

/* Per-oc sum of BFP loss mantissas over b outer / outPos inner: an int32
 * partial per same-group segment, folded losslessly by a power-of-two shift on
 * each group change and at the tail. Sums need bfpValidateSumHeadroom, not the
 * product bound. */
static void biasGradKernelBfp(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                              const void *ctx, rngStream_t *rs) {
    (void)n;
    (void)auxOut;
    (void)ctx;
    tensor_t *lossGrad = ops[0];

    size_t batch = lossGrad->shape->dimensions[0];
    size_t outChannels = lossGrad->shape->dimensions[1];
    size_t outputLength = lossGrad->shape->dimensions[2];

    bfpQConfig_t *gyQC = lossGrad->quantization->qConfig;
    bfpValidateSumHeadroom(gyQC, batch * outputLength, "conv1dCalcBiasGradsBfp");

    int32_t expBias = bfpExponentBias(gyQC);
    bfpGroupRange_t gyRange = {0};
    int32_t const *gyArr = (int32_t const *)lossGrad->data;
    float *out = (float *)rawOut->data;

    for (size_t oc = 0; oc < outChannels; oc++) {
        float acc = 0.0f;
        int32_t partial = 0;
        size_t currentGroup = 0;
        for (size_t b = 0; b < batch; b++) {
            for (size_t outPos = 0; outPos < outputLength; outPos++) {
                size_t idx = (b * outChannels + oc) * outputLength + outPos;
                size_t g = bfpGroupAt(&gyRange, gyQC, idx);
                if (b == 0 && outPos == 0) {
                    currentGroup = g;
                } else if (g != currentGroup) {
                    acc += ldexpf((float)partial, (int)gyQC->exponents[currentGroup] - expBias);
                    partial = 0;
                    currentGroup = g;
                }
                partial += gyArr[idx];
            }
        }
        if (batch > 0 && outputLength > 0) {
            acc += ldexpf((float)partial, (int)gyQC->exponents[currentGroup] - expBias);
        }
        out[oc] = acc;
    }
}

/* biasGradKernelBfp's walk and segments with an int32 destination instead
 * of the float fold (BFP grads under DYNAMIC_RESCALE, BFP_RAW_BACKWARD_ACC):
 * each same-group segment's exact code sum enters as partial *
 * 2^-(E_acc - E_segment) (bfpAlignPartial), E_acc per output channel = max
 * over the batch of the loss row's max exponent over its nonzero codes
 * (none: 0) + the guard of a pure sum of
 * batch * outputLength codes (bfpSumFoldGuardBits: the fold proof with the
 * second factor 1), so no destination can leave int32. Then the BFP_RAW on
 * the grad's geometry (bfpRawEmitFromRows, rows of one sum). */
static void biasGradKernelBfpRaw(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                                 const void *ctx, rngStream_t *rs) {
    (void)n;
    (void)auxOut;
    (void)rs;
    const conv1dConfig_t *cfg = ctx;
    tensor_t *lossGrad = ops[0];

    size_t batch = lossGrad->shape->dimensions[0];
    size_t outChannels = lossGrad->shape->dimensions[1];
    size_t outputLength = lossGrad->shape->dimensions[2];
    size_t biasOutChannels = cfg->bias->param->shape->dimensions[0];

    if (outChannels != biasOutChannels) {
        PRINT_ERROR("Conv1d backward (biasGrad): lossGrad outChannels (%zu) does not match "
                    "bias Cout (%zu)",
                    outChannels, biasOutChannels);
        exit(1);
    }
    if (rawOut->quantization->type != BFP_RAW) {
        PRINT_ERROR("Conv1d backward (BFP biasGrad): the integer kernel needs a BFP_RAW raw "
                    "(opSpec_t.bfpRawOut = BFP_RAW_BACKWARD_ACC)");
        exit(1);
    }

    bfpQConfig_t *gyQC = lossGrad->quantization->qConfig;
    validateBfpQConfigShape(gyQC, calcNumberOfElementsByShape(lossGrad->shape));
    bfpValidateSumHeadroom(gyQC, batch * outputLength, "conv1dCalcBiasGradsBfp");

    int32_t expBias = bfpExponentBias(gyQC);
    int32_t const *gyArr = (int32_t const *)lossGrad->data;
    int32_t *acc = (int32_t *)rawOut->data;

    int eAccOf[outChannels > 0 ? outChannels : 1];
    for (size_t oc = 0; oc < outChannels; oc++) {
        eAccOf[oc] = 0;
    }
    if (batch > 0 && outputLength > 0) {
        int guard =
            bfpSumFoldGuardBits(batch * outputLength, gyQC->mantissaBits, "conv1dCalcBiasGradsBfp");
        bfpRowCursor_t gc = {.group = 0, .groupEnd = gyQC->groupSize};
        for (size_t b = 0; b < batch; b++) {
            for (size_t oc = 0; oc < outChannels; oc++) {
                int e = bfpRowMaxExponent(&gc, gyQC, expBias, gyArr,
                                          (b * outChannels + oc) * outputLength, outputLength);
                eAccOf[oc] = (b == 0 || e > eAccOf[oc]) ? e : eAccOf[oc];
            }
        }
        for (size_t oc = 0; oc < outChannels; oc++) {
            eAccOf[oc] = bfpLiveTopOrZero(eAccOf[oc]) + guard;
        }
    }

    bfpGroupRange_t gyRange = {0};
    for (size_t oc = 0; oc < outChannels; oc++) {
        int32_t sum = 0;
        int32_t partial = 0;
        size_t currentGroup = 0;
        for (size_t b = 0; b < batch; b++) {
            for (size_t outPos = 0; outPos < outputLength; outPos++) {
                size_t idx = (b * outChannels + oc) * outputLength + outPos;
                size_t g = bfpGroupAt(&gyRange, gyQC, idx);
                if (b == 0 && outPos == 0) {
                    currentGroup = g;
                } else if (g != currentGroup) {
                    sum += bfpAlignPartial(
                        partial, eAccOf[oc] - ((int)gyQC->exponents[currentGroup] - expBias));
                    partial = 0;
                    currentGroup = g;
                }
                partial += gyArr[idx];
            }
        }
        if (batch > 0 && outputLength > 0) {
            sum += bfpAlignPartial(partial,
                                   eAccOf[oc] - ((int)gyQC->exponents[currentGroup] - expBias));
        }
        acc[oc] = sum;
    }
    bfpRawEmitFromRows(acc, outChannels, eAccOf, 1, rawOut->quantization->qConfig,
                       "conv1dCalcBiasGradsBfp");
}

static const opDesc_t conv1dBiasGradOp = {
    .name = "Conv1d backward (biasGrad)",
    .arm = {[ARITH_FLOAT32] = {.fn = biasGradKernelFloat},
            [ARITH_SYM_INT32] = {.fn = biasGradKernelSym},
            [ARITH_BFP] = {.fn = biasGradKernelBfp, .fnRawAcc = biasGradKernelBfpRaw}},
    .stage = OP_STAGE_AT_ANCHOR,
};

/* The bias-grad twin of conv1dWeightGradEmit (biasGradMath; the same anchor
 * rule); the config must have a bias. */
static void conv1dBiasGradEmit(const conv1dConfig_t *cfg, tensor_t *lossGrad, const rngKey_t *key,
                               odtScratch_t *scratch) {
    executeOpDesc(&conv1dBiasGradOp,
                  &(opBind_t){
                      .inputs = {lossGrad},
                      .nInputs = 1,
                      .arithmetic = cfg->biasGradMath,
                      .mode = cfg->biasGradAccMode,
                      .bfpAnchor = cfg->biasGradMath.type == ARITH_BFP
                                       ? cfg->weights->param->quantization->qConfig
                                       : NULL,
                      .ctx = cfg,
                      .key = key,
                      .scratch = scratch,
                  },
                  cfg->bias->grad);
}

void conv1dCalcBiasGradsSymInt32(conv1dConfig_t *cfg, tensor_t *lossGrad, const rngKey_t *key) {
    conv1dBiasGradEmit(cfg, lossGrad, key, NULL);
}

void conv1dCalcBiasGradsBfp(conv1dConfig_t *cfg, tensor_t *lossGrad, const rngKey_t *key) {
    conv1dBiasGradEmit(cfg, lossGrad, key, NULL);
}

/* dx adapters (ctx = conv1dForwardCtx_t*): dL/dx is the convTranspose1d of
 * lossGrad with the Conv1d weight [oc][ic][K]. Every arithmetic uses a scatter
 * core (BFP its integer twin). The scatter index (ic*outChPerGroup + ocOffset)*K
 * + k is exactly the Conv1d weight's flat storage index here, so a grouped
 * weight's quantization groups apply unchanged. */
static void propLossKernelFloat(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                                const void *ctx, rngStream_t *rs) {
    (void)n;
    (void)auxOut;
    const conv1dForwardCtx_t *fctx = ctx;
    const conv1dConfig_t *cfg = fctx->cfg;
    convTranspose1dKernelFloat32(ops[0], ops[1], NULL, cfg->kernel, cfg->groups,
                                 fctx->dxOutputPadding, rawOut);
}

static void propLossKernelSym(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                              const void *ctx, rngStream_t *rs) {
    (void)n;
    (void)auxOut;
    const conv1dForwardCtx_t *fctx = ctx;
    const conv1dConfig_t *cfg = fctx->cfg;
    if (fctx->groupedWeight != NULL) {
        convTranspose1dKernelSymInt32Grouped(ops[0], ops[1], NULL, cfg->kernel, cfg->groups,
                                             fctx->dxOutputPadding, rawOut, fctx->groupedWeight,
                                             rs);
    } else {
        convTranspose1dKernelSymInt32(ops[0], ops[1], NULL, cfg->kernel, cfg->groups,
                                      fctx->dxOutputPadding, rawOut, rs);
    }
}

/* dx on the FLOAT32 scatter loop with integer accumulators into the BFP_RAW
 * (convTranspose1dKernelBfpScatter); groupedWeight is always NULL for BFP
 * weights. */
static void propLossKernelBfp(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                              const void *ctx, rngStream_t *rs) {
    (void)n;
    (void)auxOut;
    const conv1dForwardCtx_t *fctx = ctx;
    const conv1dConfig_t *cfg = fctx->cfg;
    convTranspose1dKernelBfpScatter(ops[0], ops[1], cfg->kernel, cfg->groups, fctx->dxOutputPadding,
                                    rawOut);
}

/* BFP dx is integer end to end: the kernel emits the BFP_RAW, the epilogue
 * re-blocks it into the dx wire by the op's mode (arithmetic-bfp.md §14). */
static const opDesc_t conv1dPropLossOp = {
    .name = "Conv1d backward (propLoss)",
    .arm = {[ARITH_FLOAT32] = {.fn = propLossKernelFloat, .groupedOperand = 2},
            [ARITH_SYM_INT32] = {.fn = propLossKernelSym, .groupedOperand = 2},
            [ARITH_BFP] = {.fn = propLossKernelBfp, .rawOut = BFP_RAW_BACKWARD_DX}},
    .stage = OP_STAGE_AT_ANCHOR,
};

static void conv1dBackwardOps(layer_t *layer, tensor_t *forwardInput, tensor_t *lossGrad,
                              tensor_t *propLoss, const layerExec_t *exec) {
    rngKey_t opKey;
    conv1dConfig_t *cfg = layer->config->conv1d;
    tensor_t *weightTensor = cfg->weights->param;

    size_t lossDims[3];
    size_t lossOrder[3];
    shape_t lossExpected = {.dimensions = lossDims, .orderOfDimensions = lossOrder};
    conv1dCalcOutputShape(layer, forwardInput->shape, &lossExpected);
    layerRequireDenseWire(lossGrad, &lossExpected, "Conv1d backward", "loss");
    if (propLoss != NULL) {
        size_t inOrder[3] = {0, 1, 2};
        shape_t inExpected = {.numberOfDimensions = 3,
                              .dimensions = forwardInput->shape->dimensions,
                              .orderOfDimensions = inOrder};
        layerRequireDenseWire(propLoss, &inExpected, "Conv1d backward", "propLoss");
    }

    /* BFP-stored weights set the staging widths for FLOAT32-stored operands.
     * Every declared ARITH_BFP slot is checked, whether or not its op runs. */
    bool anyBfpBackward = cfg->weightGradMath.type == ARITH_BFP ||
                          cfg->biasGradMath.type == ARITH_BFP ||
                          cfg->propLossMath.type == ARITH_BFP;
    const bfpQConfig_t *bfpAnchor = NULL;
    if (anyBfpBackward) {
        if (weightTensor->quantization->type != BFP) {
            PRINT_ERROR("Conv1d backward: ARITH_BFP math slots require BFP-stored weights (the "
                        "width anchor for FLOAT32-operand staging; FLOAT32-init + "
                        "requantizeTensorInPlace, see docs/conventions/arithmetic-bfp.md); got "
                        "dtype %d",
                        (int)weightTensor->quantization->type);
            exit(1);
        }
        bfpAnchor = weightTensor->quantization->qConfig;
    }

    if (!cfg->frozen) {
        conv1dWeightGradEmit(cfg, forwardInput, lossGrad,
                             layerExecOpKey(exec, RNG_TAG_BACKWARD, CONV1D_OP_WEIGHT_GRAD, &opKey),
                             layerExecScratch(exec));
        if (cfg->weightNorm != NULL) {
            tensor_t *dW = cfg->weights->grad;
            parameter_t *v = cfg->weightNorm->v;
            parameter_t *g = cfg->weightNorm->g;
            executeOpDesc(
                &conv1dWeightNormGGradOp,
                &(opBind_t){
                    .inputs = {dW, v->param},
                    .nInputs = 2,
                    .arithmetic = WEIGHT_NORM_MATH,
                    .mode = cfg->weightGradAccMode,
                    .key = layerExecOpKey(exec, RNG_TAG_BACKWARD, CONV1D_OP_WN_G_GRAD, &opKey),
                    .scratch = layerExecScratch(exec),
                },
                g->grad);
            executeOpDesc(
                &conv1dWeightNormVGradOp,
                &(opBind_t){
                    .inputs = {dW, v->param, g->param},
                    .nInputs = 3,
                    .arithmetic = WEIGHT_NORM_MATH,
                    .mode = cfg->weightGradAccMode,
                    .key = layerExecOpKey(exec, RNG_TAG_BACKWARD, CONV1D_OP_WN_V_GRAD, &opKey),
                    .scratch = layerExecScratch(exec),
                },
                v->grad);
        }
        if (cfg->bias) {
            conv1dBiasGradEmit(cfg, lossGrad,
                               layerExecOpKey(exec, RNG_TAG_BACKWARD, CONV1D_OP_BIAS_GRAD, &opKey),
                               layerExecScratch(exec));
        }
    }

    /* NULL propLoss requests parameter gradients only. */
    if (propLoss != NULL) {
        /* Same grouped-weight wiring as the forward, on every arm. */
        symQConfig_t asymWeightView; /* lifetime: this frame (SymGroupedWeight.h view doc) */
        symGroupedWeight_t groupedWeightCtx;
        const symGroupedWeight_t *groupedWeight =
            symGroupedWeightOrNull(weightTensor, &asymWeightView, &groupedWeightCtx);
        /* A VALID stride can leave (L - effectiveK) % stride trailing input
         * positions no window reached; the adjoint pads them (gradient 0). */
        size_t dxOutputPadding = 0;
        if (cfg->kernel->paddingType == VALID) {
            dxOutputPadding =
                forwardInput->shape->dimensions[2] -
                convTranspose1dOutputLength(lossExpected.dimensions[2], cfg->kernel, 0);
        }
        conv1dForwardCtx_t fctx = {
            .cfg = cfg, .groupedWeight = groupedWeight, .dxOutputPadding = dxOutputPadding};

        executeOpDesc(
            &conv1dPropLossOp,
            &(opBind_t){
                .inputs = {lossGrad, weightTensor},
                .nInputs = 2,
                .arithmetic = cfg->propLossMath,
                .mode = OUT_WRITE,
                .bfpAnchor = bfpAnchor,
                .ctx = &fctx,
                .key = layerExecOpKey(exec, RNG_TAG_BACKWARD, CONV1D_OP_PROP_LOSS, &opKey),
                .scratch = layerExecScratch(exec),
            },
            propLoss);
    }
}

void conv1dBackward(layer_t *layer, tensor_t *forwardInput, tensor_t *lossGrad, tensor_t *propLoss,
                    const layerExec_t *exec) {
    conv1dBackwardOps(layer, forwardInput, lossGrad, propLoss, exec);
}

/* The width anchor of the binds below. The funnel reads it only under ARITH_BFP, where the walk
 * requires BFP-stored weights, so it equals the walk's anchor for every op that runs. ctx is left
 * out: the funnel reads it only through an arm's kernelScratch, and these arms have none. */
static const bfpQConfig_t *conv1dSizingAnchor(const tensor_t *weights) {
    return weights->quantization->type == BFP ? weights->quantization->qConfig : NULL;
}

size_t conv1dForwardScratchBytes(layer_t *layer, tensor_t *const *in, uint8_t k, tensor_t *out) {
    (void)k;
    const conv1dConfig_t *cfg = layer->config->conv1d;
    tensor_t *weights = cfg->weights->param;
    tensor_t *bias = cfg->bias != NULL ? cfg->bias->param : NULL;
    size_t bytes = executeOpDescScratchBytes(&conv1dForwardOp,
                                             &(opBind_t){
                                                 .inputs = {in[0], weights, bias},
                                                 .nInputs = bias != NULL ? 3 : 2,
                                                 .arithmetic = cfg->forwardMath,
                                                 .mode = OUT_WRITE,
                                                 .bfpAnchor = conv1dSizingAnchor(weights),
                                             },
                                             out);
    if (cfg->weightNorm != NULL) {
        bytes = odtScratchMax(
            bytes, executeOpDescScratchBytes(
                       &conv1dWeightNormWeightOp,
                       &(opBind_t){
                           .inputs = {cfg->weightNorm->v->param, cfg->weightNorm->g->param},
                           .nInputs = 2,
                           .arithmetic = WEIGHT_NORM_MATH,
                           .mode = OUT_WRITE,
                       },
                       weights));
    }
    return bytes;
}

size_t conv1dBackwardScratchBytes(layer_t *layer, tensor_t *const *in, uint8_t k, tensor_t *dy,
                                  tensor_t *const *dx, const uint8_t *dxMode) {
    (void)k;
    (void)dxMode;
    const conv1dConfig_t *cfg = layer->config->conv1d;
    tensor_t *weights = cfg->weights->param;
    const bfpQConfig_t *bfpAnchor = conv1dSizingAnchor(weights);
    size_t bytes = 0;
    if (!cfg->frozen) {
        bytes = executeOpDescScratchBytes(&conv1dWeightGradOp,
                                          &(opBind_t){
                                              .inputs = {in[0], dy},
                                              .nInputs = 2,
                                              .arithmetic = cfg->weightGradMath,
                                              .mode = conv1dWeightGradMode(cfg),
                                              .bfpAnchor = bfpAnchor,
                                          },
                                          cfg->weights->grad);
        if (cfg->weightNorm != NULL) {
            tensor_t *dW = cfg->weights->grad;
            parameter_t *v = cfg->weightNorm->v;
            parameter_t *g = cfg->weightNorm->g;
            bytes =
                odtScratchMax(bytes, executeOpDescScratchBytes(&conv1dWeightNormGGradOp,
                                                               &(opBind_t){
                                                                   .inputs = {dW, v->param},
                                                                   .nInputs = 2,
                                                                   .arithmetic = WEIGHT_NORM_MATH,
                                                                   .mode = cfg->weightGradAccMode,
                                                               },
                                                               g->grad));
            bytes = odtScratchMax(bytes,
                                  executeOpDescScratchBytes(&conv1dWeightNormVGradOp,
                                                            &(opBind_t){
                                                                .inputs = {dW, v->param, g->param},
                                                                .nInputs = 3,
                                                                .arithmetic = WEIGHT_NORM_MATH,
                                                                .mode = cfg->weightGradAccMode,
                                                            },
                                                            v->grad));
        }
        if (cfg->bias != NULL) {
            bytes =
                odtScratchMax(bytes, executeOpDescScratchBytes(&conv1dBiasGradOp,
                                                               &(opBind_t){
                                                                   .inputs = {dy},
                                                                   .nInputs = 1,
                                                                   .arithmetic = cfg->biasGradMath,
                                                                   .mode = cfg->biasGradAccMode,
                                                                   .bfpAnchor = bfpAnchor,
                                                               },
                                                               cfg->bias->grad));
        }
    }
    if (dx[0] != NULL) {
        bytes = odtScratchMax(bytes, executeOpDescScratchBytes(&conv1dPropLossOp,
                                                               &(opBind_t){
                                                                   .inputs = {dy, weights},
                                                                   .nInputs = 2,
                                                                   .arithmetic = cfg->propLossMath,
                                                                   .mode = OUT_WRITE,
                                                                   .bfpAnchor = bfpAnchor,
                                                               },
                                                               dx[0]));
    }
    return bytes;
}

void conv1dCalcOutputShape(layer_t *conv1dLayer, shape_t *inputShape, shape_t *outputShape) {
    if (inputShape->numberOfDimensions != 3) {
        PRINT_ERROR("Conv1d expects 3D input [batch, channel, length], got %zuD",
                    inputShape->numberOfDimensions);
        exit(1);
    }

    conv1dConfig_t *cfg = conv1dLayer->config->conv1d;
    size_t inChannels = inputShape->dimensions[1];
    size_t weightInChannels = cfg->weights->param->shape->dimensions[1] * cfg->groups;
    if (inChannels != weightInChannels) {
        PRINT_ERROR("Conv1d: input channels (%zu) must equal weight in-channels-per-group * "
                    "groups (%zu)",
                    inChannels, weightInChannels);
        exit(1);
    }
    size_t batchSize = inputShape->dimensions[0];
    size_t inputLength = inputShape->dimensions[2];
    size_t outChannels = cfg->weights->param->shape->dimensions[0];

    windowGeometry1d_t geom = windowGeometry1dCalc(inputLength, cfg->kernel);

    outputShape->dimensions[0] = batchSize;
    outputShape->dimensions[1] = outChannels;
    outputShape->dimensions[2] = geom.outputLength;
    outputShape->numberOfDimensions = inputShape->numberOfDimensions;

    setOrderOfDimsForNewTensor(inputShape->numberOfDimensions, outputShape->orderOfDimensions);
}
