#define SOURCE_FILE "LINEAR"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "Arithmetic.h"
#include "ArithmeticType.h"
#include "BfpKernelSupport.h"
#include "Common.h"
#include "ExecuteOp.h"
#include "Layer.h"
#include "LayerExec.h"
#include "LayerWireGuards.h"
#include "Linear.h"
#include "Matmul.h"
#include "Reduce.h"
#include "Rounding.h"
#include "ScaleCanon.h"
#include "Scratch.h"
#include "SymAccumGuard.h"
#include "SymGroupedWeight.h"

void linearValidateConfig(const linearConfig_t *cfg, const char *who) {
    size_t outFeatures = cfg->weights->param->shape->dimensions[0];
    if (cfg->bias != NULL && calcNumberOfElementsByTensor(cfg->bias->param) != outFeatures) {
        PRINT_ERROR("%s: bias length (%zu) must equal outFeatures (%zu)", who,
                    calcNumberOfElementsByTensor(cfg->bias->param), outFeatures);
        exit(1);
    }
}

/* Leading axes are rows. A rank > 2 wire reaches the kernels as the [rows, features] matrix its
 * identity-order storage already is, sharing data and quantization; the caller must have
 * established identity order (the dense-wire gates, or linearCalcOutputShape for the input). A
 * rank-2 wire passes through untouched, so a transposed rank-2 input stays order-aware. */
typedef struct {
    tensor_t tensor;
    shape_t shape;
    size_t dims[2];
    size_t order[2];
} linearRowsView_t;

static tensor_t *linearRowsOf(tensor_t *t, linearRowsView_t *view) {
    size_t rank = t->shape->numberOfDimensions;
    if (rank == 2) {
        return t;
    }
    size_t rows = 1;
    for (size_t d = 0; d + 1 < rank; d++) {
        rows *= t->shape->dimensions[d];
    }
    view->dims[0] = rows;
    view->dims[1] = t->shape->dimensions[rank - 1];
    setOrderOfDimsForNewTensor(2, view->order);
    view->shape = (shape_t){
        .numberOfDimensions = 2, .dimensions = view->dims, .orderOfDimensions = view->order};
    view->tensor = *t;
    view->tensor.shape = &view->shape;
    return &view->tensor;
}

void linearForwardFloat(tensor_t *w, tensor_t *b, tensor_t *input, tensor_t *output) {
    transposeTensor(w, 0, 1);
    matmulFloat32TensorsWithBias(input, w, output, b);
    transposeTensor(w, 0, 1);
}

void linearForwardSymInt32(tensor_t *w, tensor_t *b, tensor_t *input, tensor_t *output,
                           rngStream_t *rs) {
    transposeTensor(w, 0, 1);
    matmulSymInt32TensorsWithBias(input, w, output, b, rs);
    transposeTensor(w, 0, 1);
}

/* Grouped scratch uses groupedWeight's scales and code range; groups follow physical storage
 * across the transpose. */
void linearForwardSymInt32Grouped(tensor_t *w, tensor_t *b, tensor_t *input, tensor_t *output,
                                  const symGroupedWeight_t *groupedWeight, rngStream_t *rs) {
    transposeTensor(w, 0, 1);
    matmulSymInt32TensorsGroupedWeight(input, w, b, output, groupedWeight, rs);
    transposeTensor(w, 0, 1);
}

/* All operands are the executeOp prologue's unpacked-BFP scratch (int32
 * mantissa codes under a live bfpQConfig_t — borrowed exponents for
 * BFP-stored sources, funnel-staged for FLOAT32 ones); `output` is the
 * BFP_RAW raw (integer-only forward, arithmetic-bfp.md §13). Same transpose
 * dance as linearForwardSymInt32Grouped: BFP groups bind to STORAGE order,
 * which transposeTensor exposes zero-copy as the physically-innermost axis
 * for the reduction (the row-top pre-pass of matmulBfpRawTensors relies on
 * that to walk weight rows as contiguous runs). */
void linearForwardBfpRaw(tensor_t *w, tensor_t *b, tensor_t *input, tensor_t *output) {
    transposeTensor(w, 0, 1);
    matmulBfpRawTensors(input, w, b, output);
    transposeTensor(w, 0, 1);
}

/* Funnel forward kernel adapters — operands are {input, weights} or
 * {input, weights, bias} (bias omitted, not NULL-padded, when the layer has
 * no bias); ctx unused (matmul infers geometry from the tensors themselves),
 * EXCEPT linearForwardKernelSym: ctx carries the stored weight's
 * symGroupedWeight_t* (non-NULL) iff it is grouped SYM or ASYM (the
 * descriptor declares the weight at grouped operand 2, so the prologue unpacks
 * it there) — that routes to the grouped matmul entry instead of the scalar one. */
static void linearForwardKernelFloat(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                                     const void *ctx, rngStream_t *rs) {
    (void)auxOut;
    (void)ctx;
    tensor_t *bias = (n > 2) ? ops[2] : NULL;
    linearForwardFloat(ops[1], bias, ops[0], rawOut);
}
static void linearForwardKernelSym(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                                   const void *ctx, rngStream_t *rs) {
    (void)auxOut;
    tensor_t *bias = (n > 2) ? ops[2] : NULL;
    const symGroupedWeight_t *groupedWeight = (const symGroupedWeight_t *)ctx;
    if (groupedWeight != NULL) {
        linearForwardSymInt32Grouped(ops[1], bias, ops[0], rawOut, groupedWeight, rs);
    } else {
        linearForwardSymInt32(ops[1], bias, ops[0], rawOut, rs);
    }
}
static void linearForwardKernelBfpRaw(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                                      const void *ctx, rngStream_t *rs) {
    (void)auxOut;
    (void)ctx;
    tensor_t *bias = (n > 2) ? ops[2] : NULL;
    linearForwardBfpRaw(ops[1], bias, ops[0], rawOut);
}

static const opDesc_t linearForwardOp = {
    .name = "Linear forward",
    .arm = {[ARITH_FLOAT32] = {.fn = linearForwardKernelFloat, .groupedOperand = 2},
            [ARITH_SYM_INT32] = {.fn = linearForwardKernelSym, .groupedOperand = 2},
            [ARITH_BFP] = {.fn = linearForwardKernelBfpRaw, .rawOut = BFP_RAW_FORWARD}},
    .stage = OP_STAGE_AT_ANCHOR,
};

/* OP(k) of each funnel op of this layer, for layerExecOpKey. Part of the
 * value contract: append, never renumber. */
enum {
    LINEAR_OP_FORWARD = 0,
    LINEAR_OP_WEIGHT_GRAD = 1,
    LINEAR_OP_BIAS_GRAD = 2,
    LINEAR_OP_PROP_LOSS = 3,
};

static void linearForwardOps(layer_t *linearLayer, tensor_t *input, tensor_t *output,
                             const layerExec_t *exec) {
    rngKey_t opKey;
    linearConfig_t *linearConfig = linearLayer->config->linear;

    tensor_t *weights = getParamFromParameter(linearConfig->weights);
    tensor_t *bias = linearConfig->bias != NULL ? getParamFromParameter(linearConfig->bias) : NULL;

    size_t rank = input->shape->numberOfDimensions;
    size_t outDims[rank > 2 ? rank : 2];
    size_t outOrder[rank > 2 ? rank : 2];
    shape_t outExpected = {.dimensions = outDims, .orderOfDimensions = outOrder};
    linearCalcOutputShape(linearLayer, input->shape, &outExpected);
    layerRequireDenseWire(output, &outExpected, "Linear forward", "output");
    linearRowsView_t inRows;
    linearRowsView_t outRows;
    input = linearRowsOf(input, &inRows);
    output = linearRowsOf(output, &outRows);

    /* BFP-stored weights anchor FLOAT32 operand staging widths. */
    const bfpQConfig_t *bfpAnchor = NULL;
    if (linearConfig->forwardMath.type == ARITH_BFP) {
        if (weights->quantization->type != BFP) {
            PRINT_ERROR("Linear: ARITH_BFP forward requires BFP-stored weights (FLOAT32-init + "
                        "requantizeTensorInPlace, see docs/conventions/arithmetic-bfp.md); got "
                        "dtype %d",
                        (int)weights->quantization->type);
            exit(1);
        }
        bfpAnchor = weights->quantization->qConfig;
    }

    /* NULL for a BFP weight, so the BFP arm keeps a NULL ctx. */
    symQConfig_t asymWeightView; /* lifetime: this frame (SymGroupedWeight.h view doc) */
    symGroupedWeight_t groupedWeightCtx;
    const symGroupedWeight_t *groupedWeight =
        symGroupedWeightOrNull(weights, &asymWeightView, &groupedWeightCtx);

    executeOpDesc(&linearForwardOp,
                  &(opBind_t){
                      .inputs = {input, weights, bias},
                      .nInputs = bias != NULL ? 3 : 2,
                      .arithmetic = linearConfig->forwardMath,
                      .mode = OUT_WRITE,
                      .bfpAnchor = bfpAnchor,
                      .ctx = groupedWeight,
                      .key = layerExecOpKey(exec, RNG_TAG_FORWARD, LINEAR_OP_FORWARD, &opKey),
                      .scratch = layerExecScratch(exec),
                  },
                  output);
}

void linearForward(layer_t *linearLayer, tensor_t *input, tensor_t *output,
                   const layerExec_t *exec) {
    linearForwardOps(linearLayer, input, output, exec);
}

void linearCalcWeightGradsFloat32(tensor_t *forwardInput, tensor_t *loss, tensor_t *weightGrads) {
    transposeTensor(loss, 0, 1);
    matmulFloat32Tensors(loss, forwardInput, weightGrads);
    transposeTensor(loss, 0, 1);
}

void linearCalcBiasGradsFloat32(tensor_t *loss, tensor_t *biasGrad) {
    /* Raw emit: per-feature batch sums of loss values; the executeOp epilogue adds. */
    size_t numFeatures = calcNumberOfElementsByTensor(biasGrad);
    size_t numLoss = calcNumberOfElementsByTensor(loss);
    size_t batch = numLoss / numFeatures;
    channelSumFloat32((const float *)loss->data, batch, numFeatures, 1, (float *)biasGrad->data);
}

void linearCalcPropLossFloat32(tensor_t *loss, tensor_t *weights, tensor_t *propLoss) {
    matmulFloat32Tensors(loss, weights, propLoss);
}

void linearCalcWeightGradsSymInt32(tensor_t *loss, tensor_t *forwardInput, tensor_t *weightGrads) {
    transposeTensor(loss, 1, 0);
    matmulSymInt32Tensors(loss, forwardInput, weightGrads);
    transposeTensor(loss, 1, 0);
}

/* Per-feature batch sum of loss codes. The loop body is instantiated twice
 * (SymAccumGuard.h): unchanged when the loss wire's declared width proves the
 * sum fits int32, overflow-checked otherwise. */
SYM_ACCUM_ALWAYS_INLINE void linearBiasGradSumLoops(const int32_t *l, int32_t *bg,
                                                    size_t numFeatures, size_t batch,
                                                    const bool checked,
                                                    const symAccumSite_t *site) {
    for (size_t f = 0; f < numFeatures; f++) {
        int32_t sum = 0;
        for (size_t n = 0; n < batch; n++) {
            sum = symAdd(sum, l[n * numFeatures + f], checked, site);
        }
        bg[f] = sum;
    }
}

SYM_ACCUM_NOINLINE void linearBiasGradSumLoopsSafe(const int32_t *l, int32_t *bg,
                                                   size_t numFeatures, size_t batch,
                                                   const symAccumSite_t *site) {
    linearBiasGradSumLoops(l, bg, numFeatures, batch, false, site);
}

SYM_ACCUM_NOINLINE void linearBiasGradSumLoopsChecked(const int32_t *l, int32_t *bg,
                                                      size_t numFeatures, size_t batch,
                                                      const symAccumSite_t *site) {
    linearBiasGradSumLoops(l, bg, numFeatures, batch, true, site);
}

void linearCalcBiasGradsSymInt32(tensor_t *biasGrads, tensor_t *loss) {
    /* Raw emit: per-feature batch sums of loss mantissas, at the LOSS scale.
     * The executeOp OUT_ACC_FIXED_SCALE epilogue rescales into the persistent
     * grad's existing scale and integer-adds (Deutel-adjacent ODT scheme). */
    size_t numFeatures = calcNumberOfElementsByTensor(biasGrads);
    size_t numLoss = calcNumberOfElementsByTensor(loss);
    size_t batch = numLoss / numFeatures;
    int32_t *bg = (int32_t *)biasGrads->data;
    int32_t *l = (int32_t *)loss->data;
    /* int32 accumulator. N * 2^(qMaxBits-1) <= INT32_MAX proves the batch sum safe; otherwise
     * the checked twin aborts on the first real overflow. */
    uint8_t lossBits = ((symInt32QConfig_t *)loss->quantization->qConfig)->qMaxBits;
    symAccumSite_t site = symAccumSiteInitSum("linearCalcBiasGradsSymInt32", batch, lossBits);
    if (symAccumProvenSafe(&site)) {
        linearBiasGradSumLoopsSafe(l, bg, numFeatures, batch, &site);
    } else {
        linearBiasGradSumLoopsChecked(l, bg, numFeatures, batch, &site);
    }
    /* Stamp the loss scale and the sum's static width: on a user tensor this output can
     * re-enter a SYM op, whose overflow proof reads the declared width. */
    symInt32QConfig_t *bgQC = biasGrads->quantization->qConfig;
    storeCanonScale(&bgQC->scale,
                    loadCanonScale(&((symInt32QConfig_t *)loss->quantization->qConfig)->scale));
    bgQC->qMaxBits = symAccumResultBits(&site);
}

void linearCalcPropLossSymInt32(tensor_t *weights, tensor_t *loss, tensor_t *propLoss) {
    matmulSymInt32Tensors(loss, weights, propLoss);
}

/* dx uses stored weights without transposition; group lookup follows each visited storage
 * index. */
void linearCalcPropLossSymInt32Grouped(tensor_t *weights, tensor_t *loss, tensor_t *propLoss,
                                       const symGroupedWeight_t *groupedWeight, rngStream_t *rs) {
    matmulSymInt32TensorsGroupedWeight(loss, weights, NULL, propLoss, groupedWeight, rs);
}

/* BFP matmul honors transpose views; restore the shared shape after weight-gradient
 * computation. The float-fold weightGrad serves FLOAT32 grads and the fixed grid; the integer
 * ones BFP grads under DYNAMIC_RESCALE and every dx. */
void linearCalcWeightGradsBfp(tensor_t *loss, tensor_t *forwardInput, tensor_t *weightGrads) {
    transposeTensor(loss, 0, 1);
    matmulBfpTensors(loss, forwardInput, NULL, weightGrads);
    transposeTensor(loss, 0, 1);
}

void linearCalcWeightGradsBfpRaw(tensor_t *loss, tensor_t *forwardInput, tensor_t *weightGrads) {
    transposeTensor(loss, 0, 1);
    matmulBfpRawTensors(loss, forwardInput, NULL, weightGrads);
    transposeTensor(loss, 0, 1);
}

void linearCalcPropLossBfp(tensor_t *loss, tensor_t *weights, tensor_t *propLoss) {
    matmulBfpRawTensors(loss, weights, NULL, propLoss);
}

/* Per-feature batch sum of BFP loss mantissas: int32 partial per same-group
 * visited segment (the walk strides by numFeatures, so groups may change every
 * step), lossless power-of-two fold on group change + tail. Sum headroom via
 * bfpValidateSumHeadroom (the product bound does not apply to sums). */
void linearCalcBiasGradsBfp(tensor_t *loss, tensor_t *biasGrad) {
    size_t numFeatures = calcNumberOfElementsByTensor(biasGrad);
    size_t numLoss = calcNumberOfElementsByTensor(loss);
    size_t batch = numLoss / numFeatures;
    const bfpQConfig_t *qC = loss->quantization->qConfig;
    bfpValidateSumHeadroom(qC, batch, "linearCalcBiasGradsBfp");
    int32_t expBias = bfpExponentBias(qC);
    bfpGroupRange_t qRange = {0};
    const int32_t *codes = (const int32_t *)loss->data;
    float *out = (float *)biasGrad->data;
    for (size_t f = 0; f < numFeatures; f++) {
        float acc = 0.f;
        int32_t partial = 0;
        size_t currentGroup = 0;
        for (size_t n = 0; n < batch; n++) {
            size_t idx = n * numFeatures + f;
            size_t g = bfpGroupAt(&qRange, qC, idx);
            if (n == 0) {
                currentGroup = g;
            } else if (g != currentGroup) {
                acc += ldexpf((float)partial, (int)qC->exponents[currentGroup] - expBias);
                partial = 0;
                currentGroup = g;
            }
            partial += codes[idx];
        }
        if (batch > 0) {
            acc += ldexpf((float)partial, (int)qC->exponents[currentGroup] - expBias);
        }
        out[f] = acc;
    }
}

/* linearCalcBiasGradsBfp's walk (feature outer, batch inner) and segments
 * with an int32 destination instead of the float fold: each same-group
 * segment's exact code sum enters as partial * 2^-(E_acc - E_segment)
 * (bfpAlignPartial), E_acc per feature = max over the batch of its NONZERO
 * codes' group exponents (none: 0) + the guard of a pure sum of `batch`
 * codes (bfpSumFoldGuardBits), so no destination can leave int32. Then the
 * BFP_RAW on the grad's geometry with the exponent from the data
 * (bfpRawEmitFromRows, rows of one sum): a loose feature bound never
 * re-grids the other features. */
void linearCalcBiasGradsBfpRaw(tensor_t *loss, tensor_t *biasGrad) {
    if (loss->quantization->type != BFP) {
        PRINT_ERROR("linearCalcBiasGradsBfpRaw: loss must be BFP (unpacked scratch form)");
        exit(1);
    }
    if (biasGrad->quantization->type != BFP_RAW) {
        PRINT_ERROR("linearCalcBiasGradsBfpRaw: output must be BFP_RAW (opSpec_t.bfpRawOut = "
                    "BFP_RAW_BACKWARD_ACC)");
        exit(1);
    }
    size_t numFeatures = calcNumberOfElementsByTensor(biasGrad);
    size_t numLoss = calcNumberOfElementsByTensor(loss);
    if (numFeatures == 0 || numLoss % numFeatures != 0) {
        PRINT_ERROR("linearCalcBiasGradsBfpRaw: loss elements %zu not divisible by features %zu",
                    numLoss, numFeatures);
        exit(1);
    }
    size_t batch = numLoss / numFeatures;
    const bfpQConfig_t *qC = loss->quantization->qConfig;
    validateBfpQConfigShape(qC, numLoss);
    bfpValidateSumHeadroom(qC, batch, "linearCalcBiasGradsBfpRaw");
    int32_t expBias = bfpExponentBias(qC);
    const int32_t *codes = (const int32_t *)loss->data;
    int32_t *acc = (int32_t *)biasGrad->data;

    /* Pre-pass in storage order (one cursor, no division): E_acc per feature,
     * from its nonzero codes only (a zero code never sets it). */
    int eAccOf[numFeatures];
    for (size_t f = 0; f < numFeatures; f++) {
        eAccOf[f] = batch > 0 ? BFP_NO_LIVE_EXP : 0; /* a feature without codes keeps 0 */
    }
    if (batch > 0) {
        int guard = bfpSumFoldGuardBits(batch, qC->mantissaBits, "linearCalcBiasGradsBfpRaw");
        bfpRowCursor_t c = {.group = 0, .groupEnd = qC->groupSize};
        for (size_t n = 0; n < batch; n++) {
            for (size_t f = 0; f < numFeatures; f++) {
                int e = bfpRowMaxExponent(&c, qC, expBias, codes, n * numFeatures + f, 1);
                eAccOf[f] = e > eAccOf[f] ? e : eAccOf[f];
            }
        }
        for (size_t f = 0; f < numFeatures; f++) {
            eAccOf[f] = bfpLiveTopOrZero(eAccOf[f]) + guard;
        }
    }

    bfpGroupRange_t qRange = {0};
    for (size_t f = 0; f < numFeatures; f++) {
        int32_t sum = 0;
        int32_t partial = 0;
        size_t currentGroup = 0;
        for (size_t n = 0; n < batch; n++) {
            size_t idx = n * numFeatures + f;
            size_t g = bfpGroupAt(&qRange, qC, idx);
            if (n == 0) {
                currentGroup = g;
            } else if (g != currentGroup) {
                sum += bfpAlignPartial(partial,
                                       eAccOf[f] - ((int)qC->exponents[currentGroup] - expBias));
                partial = 0;
                currentGroup = g;
            }
            partial += codes[idx];
        }
        if (batch > 0) {
            sum +=
                bfpAlignPartial(partial, eAccOf[f] - ((int)qC->exponents[currentGroup] - expBias));
        }
        acc[f] = sum;
    }
    bfpRawEmitFromRows(acc, numFeatures, eAccOf, 1, biasGrad->quantization->qConfig,
                       "linearCalcBiasGradsBfpRaw");
}

/* Funnel backward kernel adapters — ops convention: weight-grad {loss, fwdIn},
 * bias-grad {loss}, propLoss {loss, weightsParam}. auxOut unused; ctx unused
 * EXCEPT propLossKernelSym, which mirrors linearForwardKernelSym: ctx carries
 * the stored weight's symGroupedWeight_t* (non-NULL iff grouped SYM or ASYM;
 * the descriptor declares the weight at grouped operand 2, so the prologue
 * unpacks it there) and routes to the grouped matmul entry. */
static void weightGradKernelFloat(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                                  const void *ctx, rngStream_t *rs) {
    (void)n;
    (void)auxOut;
    (void)ctx;
    linearCalcWeightGradsFloat32(ops[1], ops[0], rawOut);
}
static void weightGradKernelSym(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                                const void *ctx, rngStream_t *rs) {
    (void)n;
    (void)auxOut;
    (void)ctx;
    linearCalcWeightGradsSymInt32(ops[0], ops[1], rawOut);
}
static void biasGradKernelFloat(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                                const void *ctx, rngStream_t *rs) {
    (void)n;
    (void)auxOut;
    (void)ctx;
    linearCalcBiasGradsFloat32(ops[0], rawOut);
}
static void biasGradKernelSym(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                              const void *ctx, rngStream_t *rs) {
    (void)n;
    (void)auxOut;
    (void)ctx;
    linearCalcBiasGradsSymInt32(rawOut, ops[0]);
}
static void propLossKernelFloat(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                                const void *ctx, rngStream_t *rs) {
    (void)n;
    (void)auxOut;
    (void)ctx;
    linearCalcPropLossFloat32(ops[0], ops[1], rawOut);
}
static void propLossKernelSym(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                              const void *ctx, rngStream_t *rs) {
    (void)n;
    (void)auxOut;
    const symGroupedWeight_t *groupedWeight = (const symGroupedWeight_t *)ctx;
    if (groupedWeight != NULL) {
        linearCalcPropLossSymInt32Grouped(ops[1], ops[0], rawOut, groupedWeight, rs);
    } else {
        linearCalcPropLossSymInt32(ops[1], ops[0], rawOut);
    }
}
static void weightGradKernelBfp(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                                const void *ctx, rngStream_t *rs) {
    (void)n;
    (void)auxOut;
    (void)ctx;
    linearCalcWeightGradsBfp(ops[0], ops[1], rawOut);
}
static void biasGradKernelBfp(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                              const void *ctx, rngStream_t *rs) {
    (void)n;
    (void)auxOut;
    (void)ctx;
    linearCalcBiasGradsBfp(ops[0], rawOut);
}
static void weightGradKernelBfpRaw(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                                   const void *ctx, rngStream_t *rs) {
    (void)n;
    (void)auxOut;
    (void)ctx;
    linearCalcWeightGradsBfpRaw(ops[0], ops[1], rawOut);
}
static void biasGradKernelBfpRaw(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                                 const void *ctx, rngStream_t *rs) {
    (void)n;
    (void)auxOut;
    (void)ctx;
    linearCalcBiasGradsBfpRaw(ops[0], rawOut);
}
static void propLossKernelBfp(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                              const void *ctx, rngStream_t *rs) {
    (void)n;
    (void)auxOut;
    (void)ctx;
    linearCalcPropLossBfp(ops[0], ops[1], rawOut);
}

static const opDesc_t linearWeightGradOp = {
    .name = "Linear backward (weightGrad)",
    .arm = {[ARITH_FLOAT32] = {.fn = weightGradKernelFloat},
            [ARITH_SYM_INT32] = {.fn = weightGradKernelSym},
            [ARITH_BFP] = {.fn = weightGradKernelBfp, .fnRawAcc = weightGradKernelBfpRaw}},
    .stage = OP_STAGE_AT_ANCHOR,
};

static const opDesc_t linearBiasGradOp = {
    .name = "Linear backward (biasGrad)",
    .arm = {[ARITH_FLOAT32] = {.fn = biasGradKernelFloat},
            [ARITH_SYM_INT32] = {.fn = biasGradKernelSym},
            [ARITH_BFP] = {.fn = biasGradKernelBfp, .fnRawAcc = biasGradKernelBfpRaw}},
    .stage = OP_STAGE_AT_ANCHOR,
};

/* ARITH_BFP dx is integer end to end: the BFP_RAW, re-blocked into a BFP dx
 * wire (or dequantized into a FLOAT32 one). */
static const opDesc_t linearPropLossOp = {
    .name = "Linear backward (propLoss)",
    .arm = {[ARITH_FLOAT32] = {.fn = propLossKernelFloat, .groupedOperand = 2},
            [ARITH_SYM_INT32] = {.fn = propLossKernelSym, .groupedOperand = 2},
            [ARITH_BFP] = {.fn = propLossKernelBfp, .rawOut = BFP_RAW_BACKWARD_DX}},
    .stage = OP_STAGE_AT_ANCHOR,
};

static void linearBackwardOps(layer_t *linearLayer, tensor_t *forwardInput, tensor_t *loss,
                              tensor_t *propLoss, const layerExec_t *exec) {
    rngKey_t opKey;
    linearConfig_t *cfg = linearLayer->config->linear;
    tensor_t *weights = getParamFromParameter(cfg->weights);

    size_t rank = forwardInput->shape->numberOfDimensions;
    size_t lossDims[rank > 2 ? rank : 2];
    size_t lossOrder[rank > 2 ? rank : 2];
    shape_t lossExpected = {.dimensions = lossDims, .orderOfDimensions = lossOrder};
    linearCalcOutputShape(linearLayer, forwardInput->shape, &lossExpected);
    /* Dense, not logical: Matmul (weight-grad, dx) would honour a transposed
     * loss view, but the bias-grad kernels sum it by raw flat index. */
    layerRequireDenseWire(loss, &lossExpected, "Linear backward", "loss");
    linearRowsView_t propLossRows;
    if (propLoss != NULL) {
        size_t inDims[rank];
        size_t inOrder[rank];
        for (size_t d = 0; d < rank; d++) {
            inDims[d] = getDimensionsByIndex(forwardInput, d);
        }
        setOrderOfDimsForNewTensor(rank, inOrder);
        shape_t inExpected = {
            .numberOfDimensions = rank, .dimensions = inDims, .orderOfDimensions = inOrder};
        layerRequireDenseWire(propLoss, &inExpected, "Linear backward", "propLoss");
        propLoss = linearRowsOf(propLoss, &propLossRows);
    }
    /* N*T token rows then sum into dW and db like N*T samples: the raw per-row grads. */
    linearRowsView_t inRows;
    linearRowsView_t lossRows;
    forwardInput = linearRowsOf(forwardInput, &inRows);
    loss = linearRowsOf(loss, &lossRows);

    /* BFP-stored weights anchor FLOAT32 operand staging widths; only ops that run need them. */
    bool runsGrads = !cfg->frozen;
    bool anyBfpBackward = (runsGrads && cfg->weightGradMath.type == ARITH_BFP) ||
                          (runsGrads && cfg->bias != NULL && cfg->biasGradMath.type == ARITH_BFP) ||
                          (propLoss != NULL && cfg->propLossMath.type == ARITH_BFP);
    const bfpQConfig_t *bfpAnchor = NULL;
    if (anyBfpBackward) {
        if (weights->quantization->type != BFP) {
            PRINT_ERROR("Linear backward: ARITH_BFP math slots require BFP-stored weights (the "
                        "width anchor for FLOAT32-operand staging; FLOAT32-init + "
                        "requantizeTensorInPlace, see docs/conventions/arithmetic-bfp.md); got "
                        "dtype %d",
                        (int)weights->quantization->type);
            exit(1);
        }
        bfpAnchor = weights->quantization->qConfig;
    }

    if (runsGrads) {
        tensor_t *weightGrad = getGradFromParameter(cfg->weights);
        executeOpDesc(
            &linearWeightGradOp,
            &(opBind_t){
                .inputs = {loss, forwardInput},
                .nInputs = 2,
                .arithmetic = cfg->weightGradMath,
                .mode = cfg->weightGradAccMode,
                .bfpAnchor = bfpAnchor,
                .key = layerExecOpKey(exec, RNG_TAG_BACKWARD, LINEAR_OP_WEIGHT_GRAD, &opKey),
                .scratch = layerExecScratch(exec),
            },
            weightGrad);

        if (cfg->bias != NULL) {
            tensor_t *biasGrad = getGradFromParameter(cfg->bias);
            executeOpDesc(
                &linearBiasGradOp,
                &(opBind_t){
                    .inputs = {loss},
                    .nInputs = 1,
                    .arithmetic = cfg->biasGradMath,
                    .mode = cfg->biasGradAccMode,
                    .bfpAnchor = bfpAnchor,
                    .key = layerExecOpKey(exec, RNG_TAG_BACKWARD, LINEAR_OP_BIAS_GRAD, &opKey),
                    .scratch = layerExecScratch(exec),
                },
                biasGrad);
        }
    }

    /* NULL propLoss requests parameter gradients only. */
    if (propLoss != NULL) {
        symQConfig_t asymWeightView; /* lifetime: this frame (SymGroupedWeight.h view doc) */
        symGroupedWeight_t groupedWeightCtx;
        const symGroupedWeight_t *groupedWeight =
            symGroupedWeightOrNull(weights, &asymWeightView, &groupedWeightCtx);

        executeOpDesc(
            &linearPropLossOp,
            &(opBind_t){
                .inputs = {loss, weights},
                .nInputs = 2,
                .arithmetic = cfg->propLossMath,
                .mode = OUT_WRITE,
                .bfpAnchor = bfpAnchor,
                .ctx = groupedWeight,
                .key = layerExecOpKey(exec, RNG_TAG_BACKWARD, LINEAR_OP_PROP_LOSS, &opKey),
                .scratch = layerExecScratch(exec),
            },
            propLoss);
    }
}

void linearBackward(layer_t *linearLayer, tensor_t *forwardInput, tensor_t *loss,
                    tensor_t *propLoss, const layerExec_t *exec) {
    linearBackwardOps(linearLayer, forwardInput, loss, propLoss, exec);
}

/* The width anchor of the binds below. The funnel reads it only under ARITH_BFP, where the walk
 * requires BFP-stored weights, so it equals the walk's anchor for every op that runs. ctx is left
 * out: the funnel reads it only through an arm's kernelScratch, and these arms have none. */
static const bfpQConfig_t *linearSizingAnchor(const tensor_t *weights) {
    return weights->quantization->type == BFP ? weights->quantization->qConfig : NULL;
}

size_t linearForwardScratchBytes(layer_t *layer, tensor_t *const *in, uint8_t k, tensor_t *out) {
    (void)k;
    const linearConfig_t *cfg = layer->config->linear;
    tensor_t *weights = cfg->weights->param;
    tensor_t *bias = cfg->bias != NULL ? cfg->bias->param : NULL;
    return executeOpDescScratchBytes(&linearForwardOp,
                                     &(opBind_t){
                                         .inputs = {in[0], weights, bias},
                                         .nInputs = bias != NULL ? 3 : 2,
                                         .arithmetic = cfg->forwardMath,
                                         .mode = OUT_WRITE,
                                         .bfpAnchor = linearSizingAnchor(weights),
                                     },
                                     out);
}

size_t linearBackwardScratchBytes(layer_t *layer, tensor_t *const *in, uint8_t k, tensor_t *dy,
                                  tensor_t *const *dx, const uint8_t *dxMode) {
    (void)k;
    (void)dxMode;
    const linearConfig_t *cfg = layer->config->linear;
    tensor_t *weights = cfg->weights->param;
    const bfpQConfig_t *bfpAnchor = linearSizingAnchor(weights);
    size_t bytes = 0;
    if (!cfg->frozen) {
        bytes = executeOpDescScratchBytes(&linearWeightGradOp,
                                          &(opBind_t){
                                              .inputs = {dy, in[0]},
                                              .nInputs = 2,
                                              .arithmetic = cfg->weightGradMath,
                                              .mode = cfg->weightGradAccMode,
                                              .bfpAnchor = bfpAnchor,
                                          },
                                          cfg->weights->grad);
        if (cfg->bias != NULL) {
            bytes =
                odtScratchMax(bytes, executeOpDescScratchBytes(&linearBiasGradOp,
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
        bytes = odtScratchMax(bytes, executeOpDescScratchBytes(&linearPropLossOp,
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

static bool linearAllMathFloat32(const linearConfig_t *cfg) {
    return cfg->forwardMath.type == ARITH_FLOAT32 && cfg->weightGradMath.type == ARITH_FLOAT32 &&
           cfg->biasGradMath.type == ARITH_FLOAT32 && cfg->propLossMath.type == ARITH_FLOAT32;
}

/* Every forward, backward and buffer setup passes through here, so the rank > 2 limits are
 * checked once for all of them. */
void linearCalcOutputShape(layer_t *linearLayer, shape_t *inputShape, shape_t *outputShape) {
    size_t rank = inputShape->numberOfDimensions;
    if (rank < 2) {
        PRINT_ERROR("Linear layer expects an input of rank >= 2, got rank %zu", rank);
        exit(1);
    }

    linearConfig_t *cfg = linearLayer->config->linear;
    if (rank > 2) {
        /* The SYM and BFP kernels take rank-2 operands only. */
        if (!linearAllMathFloat32(cfg)) {
            PRINT_ERROR("Linear: rank > 2 needs ARITH_FLOAT32");
            exit(1);
        }
        /* No strides: only identity order makes the storage the [rows, features] matrix. */
        for (size_t d = 0; d < rank; d++) {
            if (inputShape->orderOfDimensions[d] != d) {
                PRINT_ERROR("Linear: a rank > 2 input must be in identity axis order (axis %zu "
                            "holds %zu)",
                            d, inputShape->orderOfDimensions[d]);
                exit(1);
            }
        }
    }

    /* Logical, not physical: Matmul reads a rank-2 input order-aware, and the
     * backward propLoss gate takes the input's logical dims too. */
    tensor_t inputView = {.shape = inputShape};
    shape_t *weightShape = cfg->weights->param->shape;
    size_t outFeatures = weightShape->dimensions[0];
    size_t inFeatures = weightShape->dimensions[1];
    size_t gotFeatures = getDimensionsByIndex(&inputView, rank - 1);
    if (gotFeatures != inFeatures) {
        PRINT_ERROR("Linear: input must have %zu features (logical dim %zu), got %zu", inFeatures,
                    rank - 1, gotFeatures);
        exit(1);
    }

    for (size_t d = 0; d + 1 < rank; d++) {
        outputShape->dimensions[d] = getDimensionsByIndex(&inputView, d);
    }
    outputShape->dimensions[rank - 1] = outFeatures;
    outputShape->numberOfDimensions = rank;
    setOrderOfDimsForNewTensor(rank, outputShape->orderOfDimensions);
}
