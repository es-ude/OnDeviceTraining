#define SOURCE_FILE "LAYERNORM"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "LayerNorm.h"

#include "Add.h"
#include "Arithmetic.h"
#include "ArithmeticType.h"
#include "BfpKernelSupport.h"
#include "Common.h"
#include "Div.h"
#include "ExecuteOp.h"
#include "Layer.h"
#include "LayerExec.h"
#include "LayerWireGuards.h"
#include "Mul.h"
#include "NormConfigGuard.h"
#include "PairwiseSum.h"
#include "Quantization.h"
#include "Reduce.h"
#include "Rounding.h"
#include "ScaleCanon.h"
#include "Scratch.h"
#include "Sub.h"
#include "SymGridBounds.h"
#include "Tensor.h"
#include "TensorConversion.h"

void initLayerNormConfig(layerNormConfig_t *cfg, parameter_t *gamma, parameter_t *beta,
                         size_t *normalizedShape, size_t numNormDims, float eps,
                         quantization_t *forwardQ, quantization_t *backwardQ) {
    cfg->gamma = gamma;
    cfg->beta = beta;
    cfg->normalizedShape = normalizedShape;
    cfg->numNormDims = numNormDims;
    cfg->eps = eps;
    cfg->forwardMath = arithmeticFromQuantizationOrDefault(forwardQ);
    cfg->propLossMath = arithmeticFromQuantizationOrDefault(backwardQ);
    cfg->outputQ = forwardQ;
    cfg->propLossQ = backwardQ;
    cfg->ownsQuantizations = false;

    /* Both grads default to dynamic rescaling; the factory overrides them from layerQuant_t. */
    cfg->weightGradAccMode = OUT_ACC_DYNAMIC_RESCALE;
    cfg->biasGradAccMode = OUT_ACC_DYNAMIC_RESCALE;
    cfg->frozen = false;
}

/* Compute G (groups) and N (per-group element count) from a logical shape:
 *   N = product of the last numNormDims logical dims
 *   G = total / N
 * Logical dim sizes honor orderOfDimensions via getDimensionsByIndex. */
static void layerNormGroupSizes(tensor_t *t, size_t numNormDims, size_t *outG, size_t *outN) {
    size_t rank = t->shape->numberOfDimensions;
    size_t total = calcNumberOfElementsByTensor(t);
    size_t n = 1;
    for (size_t d = rank - numNormDims; d < rank; d++) {
        n *= getDimensionsByIndex(t, d);
    }
    *outN = n;
    *outG = (n == 0) ? 0 : total / n;
}

void layerNormValidateConfig(const layerNormConfig_t *cfg, const char *who) {
    size_t count = 1;
    for (size_t d = 0; d < cfg->numNormDims; d++) {
        count *= cfg->normalizedShape[d];
    }
    size_t gammaCount = calcNumberOfElementsByTensor(cfg->gamma->param);
    size_t betaCount = calcNumberOfElementsByTensor(cfg->beta->param);
    if (gammaCount != count || betaCount != count) {
        PRINT_ERROR("%s: normalizedShape (%zu elements) must match gamma (%zu) and beta (%zu)", who,
                    count, gammaCount, betaCount);
        exit(1);
    }
    normValidateAffineCoherence(cfg->gamma, cfg->beta, cfg->forwardMath.type,
                                cfg->propLossMath.type, cfg->outputQ, cfg->propLossQ,
                                cfg->weightGradAccMode, cfg->biasGradAccMode, cfg->frozen, who);
}

/* Logical size of dim `index`. orderOfDimensions must be a permutation: the caller builds it with
 * setOrderOfDimsForNewTensor or a transpose; the deserializer checks a loaded one. */
static size_t layerNormLogicalDim(const shape_t *s, size_t index) {
    size_t d = 0;
    while (s->orderOfDimensions[d] != index) {
        d++;
    }
    return s->dimensions[d];
}

/* The kernels address every wire through its own orderOfDimensions, so a wire needs the
 * input's logical dims, not its layout. */
static void layerNormRequireWires(const tensor_t *input, tensor_t *const *wires,
                                  const char *const *names, size_t nWires, const char *where) {
    size_t rank = input->shape->numberOfDimensions;
    size_t logicalDims[rank];
    for (size_t d = 0; d < rank; d++) {
        logicalDims[d] = layerNormLogicalDim(input->shape, d);
    }
    shape_t logical = {.numberOfDimensions = rank, .dimensions = logicalDims};
    for (size_t w = 0; w < nWires; w++) {
        if (wires[w] != NULL) {
            layerRequireLogicalShape(wires[w], &logical, where, names[w]);
        }
    }
}

/* Physical flat offset of logical element (group g, inner j) in tensor t.
 * The logical multi-index is built by decomposing g over the leading
 * (rank - D) dims and j over the last D dims, then mapped through
 * calcElementIndexByIndices (which applies orderOfDimensions). */
static size_t layerNormPhysOffset(tensor_t *t, size_t numNormDims, size_t g, size_t j) {
    size_t rank = t->shape->numberOfDimensions;
    size_t idx[rank];

    /* Decompose j over the last D logical dims (row-major within the group). */
    size_t rem = j;
    for (size_t d = rank; d-- > rank - numNormDims;) {
        size_t dimSize = getDimensionsByIndex(t, d);
        idx[d] = rem % dimSize;
        rem /= dimSize;
    }
    /* Decompose g over the leading (rank - D) logical dims. */
    rem = g;
    for (size_t d = rank - numNormDims; d-- > 0;) {
        size_t dimSize = getDimensionsByIndex(t, d);
        idx[d] = rem % dimSize;
        rem /= dimSize;
    }
    return calcElementIndexByIndices(rank, t->shape->dimensions, idx, t->shape->orderOfDimensions);
}

static bool layerNormIsIdentityOrder(const tensor_t *t) {
    for (size_t d = 0; d < t->shape->numberOfDimensions; d++) {
        if (t->shape->orderOfDimensions[d] != d) {
            return false;
        }
    }
    return true;
}

/* layerNormPhysOffset for a wire whose identity flag the caller computed once per kernel call:
 * an identity-order wire is row-major, so (g, j) sits at g*N + j. Only the address changes,
 * never which terms a loop visits or their order, so both branches give bit-identical sums. */
static inline size_t layerNormOffset(tensor_t *t, bool identity, size_t numNormDims, size_t N,
                                     size_t g, size_t j) {
    return identity ? g * N + j : layerNormPhysOffset(t, numNormDims, g, j);
}

/* mean, 1/sigma and the biased variance under them, G floats each: the stats a LayerNorm pass
 * holds while it walks its groups. */
typedef struct layerNormStats {
    float *mean;
    float *invSigma;
    float *var;
    size_t mark;
} layerNormStats_t;

/* The region bytes the stats of G groups take: one take, rounded per row. */
static size_t layerNormStatsBytes(size_t G) {
    return 3 * odtScratchRound(G * sizeof(float));
}

/* Points st at one take of layerNormStatsBytes(G) from scratch, or at stack (3 G floats the
 * caller declared) when scratch is NULL. Every open is closed before its caller returns. */
static void layerNormStatsOpen(layerNormStats_t *st, odtScratch_t *scratch, size_t G,
                               float *stack) {
    if (scratch == NULL) {
        *st = (layerNormStats_t){.mean = stack, .invSigma = stack + G, .var = stack + 2 * G};
        return;
    }
    size_t row = odtScratchRound(G * sizeof(float));
    st->mark = odtScratchMark(scratch);
    uint8_t *block = odtScratchTake(scratch, 3 * row, "LayerNorm stats");
    st->mean = (float *)block;
    st->invSigma = (float *)(block + row);
    st->var = (float *)(block + 2 * row);
}

static void layerNormStatsClose(const layerNormStats_t *st, odtScratch_t *scratch) {
    if (scratch != NULL) {
        odtScratchRelease(scratch, st->mark);
    }
}

/* All-groups stats via the Reduce arithmetic module: fills st->mean[G] and
 * st->invSigma[G] (st->var[G] holds the variance) for the WHOLE tensor with one pass each of
 * meanOverTrailingAxes* + varianceBiasedOverTrailingAxes* (k = numNormDims
 * collapses the trailing D norm dims into the G leading blocks; Reduce's block
 * order == layerNormPhysOffset's group order, so mean[g]/invSigma[g] index the
 * same group g the layer iterates), then invSigma[g] = 1/sqrt(var[g]+eps).
 * Variance is BIASED (÷N, NOT N-1); eps is INSIDE the sqrt.
 *
 * ONE helper for every dtype, forward AND backward, so the passes can never
 * desync on the stats definition. The path is chosen by input dtype: SYM_INT32
 * dequants and centers in float inside Reduce (guarded qMaxBits <= 16).
 *
 * Memory: the 3*G floats of st (layerNormStatsOpen), computed once and shared
 * across both passes; the price of keeping the statistics math in the arithmetic
 * module. Callers MUST guarantee G > 0 (the stack form and Reduce's block loop
 * are undefined at G == 0). */
static void layerNormAllGroupStats(tensor_t *t, size_t numNormDims, size_t G, float eps,
                                   const layerNormStats_t *st) {
    float *mean = st->mean;
    float *invSigma = st->invSigma;
    float *var = st->var;
    size_t statsDims[1] = {G};
    size_t statsOrder[1] = {0};
    shape_t statsShape;
    setShape(&statsShape, statsDims, 1, statsOrder);
    quantization_t statsQ;
    initFloat32Quantization(&statsQ);

    tensor_t meanT;
    setTensorValues(&meanT, (uint8_t *)mean, &statsShape, &statsQ, NULL);
    tensor_t varT;
    setTensorValues(&varT, (uint8_t *)var, &statsShape, &statsQ, NULL);

    switch (t->quantization->type) {
    case SYM_INT32:
        meanOverTrailingAxesSymInt32(t, numNormDims, &meanT);
        varianceBiasedOverTrailingAxesSymInt32(t, numNormDims, &meanT, &varT);
        break;
    case BFP:
        meanOverTrailingAxesBfp(t, numNormDims, &meanT);
        varianceBiasedOverTrailingAxesBfp(t, numNormDims, &meanT, &varT);
        break;
    default: /* FLOAT32: the entry gates admit no other operand dtype */
        meanOverTrailingAxesFloat32(t, numNormDims, &meanT);
        varianceBiasedOverTrailingAxesFloat32(t, numNormDims, &meanT, &varT);
        break;
    }
    for (size_t g = 0; g < G; g++) {
        invSigma[g] = rsqrtFloat32(var[g], eps); /* eps INSIDE sqrt */
    }
}

/* The affine product q*gamma_q (out[off]*gammaQ[j]) needs the int12 operand bound; the
 * mantissa-sum behind the stats is a value-sum the Reduce module bounds itself. */
static void layerNormRequireSymWidth(const tensor_t *t, const char *what) {
    symInt32QConfig_t *qc = t->quantization->qConfig;
    if (qc->qMaxBits > ODT_SYM_OPERAND_QMAXBITS) {
        PRINT_ERROR("LayerNorm SYM_INT32: %s qMaxBits (%u) exceeds operand contract (%u)", what,
                    (unsigned)qc->qMaxBits, (unsigned)ODT_SYM_OPERAND_QMAXBITS);
        exit(1);
    }
}

static void layerNormRequireSymWire(const tensor_t *t, const char *what) {
    if (t->quantization->type != SYM_INT32) {
        PRINT_ERROR("LayerNorm SYM_INT32 backward: %s must be SYM_INT32", what);
        exit(1);
    }
    layerNormRequireSymWidth(t, what);
}

/* Affine y = gamma*n + beta as a SEPARATE quantized elementwise stage, applied
 * in-place over the freshly written normalized mantissas (it destroys
 * the abs-max=qMax / var~1 invariants and has its own requantization + output
 * scale). Lives in LayerNorm.c, NOT arithmetic/: it needs broadcast over
 * groups (gamma_j shared by all G groups) and the layout-agnostic logical
 * index map — the flat equal-count arithmetic elementwise ops can express
 * neither. Scale bookkeeping:
 *   s_y    = s_norm * s_gamma                  (product of the two scales)
 *   seed_j = round(beta_q,j * s_beta / s_y)    (bias-rescale idiom,
 *            matmulSymInt32TensorsWithBias — a raw beta_q add would silently
 *            drop beta under dynamic per-tensor scales)
 *   y_q    = q * gamma_q,j + seed_j            (the product q*gamma_q <= qMax^2
 *            fits int32, but the rescaled seed is DATA-DEPENDENT and unbounded:
 *            |seed| ~ |beta| * qMax^2 / (absmax_n * absmax_gamma).
 *            rescaleIntoAccumulatorScale fails fast outside the safe envelope
 *            instead of casting an out-of-range float to int32 (UB). int32 is
 *            safe only while the rescaled seed leaves one worst-case int12xint12
 *            product (2047*2047 ≈ 4.2e6) of int32 headroom for the
 *            gamma-product, i.e. |beta| <~ absmax_n * absmax_gamma.)
 * gamma/beta are contiguous default-order rank-D tensors -> flat index j. This
 * writes a RAW, unrestored y_q (accumulator-range, same class as Linear/Conv's
 * matmul output) into rawOut's own scale field — the executeOp
 * OUT_WRITE epilogue (caller, layerNormForwardOps) restores width at the
 * producer via the SYM->SYM diagonal requant. */
static void layerNormAffineSymInt32(size_t numNormDims, tensor_t *gamma, tensor_t *beta,
                                    tensor_t *output, float sNorm, rngStream_t *rs) {
    int32_t *out = (int32_t *)output->data;
    int32_t *gammaQ = (int32_t *)gamma->data;
    int32_t *betaQ = (int32_t *)beta->data;
    symInt32QConfig_t *outQC = output->quantization->qConfig;
    symInt32QConfig_t *gammaQC = gamma->quantization->qConfig;
    symInt32QConfig_t *betaQC = beta->quantization->qConfig;
    const float betaScale = loadCanonScale(&betaQC->scale);

    /* stored product of two stored scales: rounded once from the exact
     * mantissa product; the beta seeds below rescale onto this same value */
    const float sY = canonProductScale(sNorm, loadCanonScale(&gammaQC->scale), ODT_SCALE_NEAREST);

    size_t G, N;
    layerNormGroupSizes(output, numNormDims, &G, &N);

    /* rescaleIntoAccumulatorScale refolds beta from its own scale into the output
     * (gamma-product) scale sY per element, with the int32-overflow guard. */
    for (size_t g = 0; g < G; g++) {
        for (size_t j = 0; j < N; j++) {
            size_t off = layerNormPhysOffset(output, numNormDims, g, j);
            int32_t seed =
                rescaleIntoAccumulatorScale(betaQ[j], betaScale, sY, outQC->roundingMode, rs);
            out[off] = out[off] * gammaQ[j] + seed;
        }
    }
    storeCanonScale(&outQC->scale, sY);
}

/* SYM_INT32 forward (scale-folding scheme):
 * pass 1: per-group float stats + GLOBAL absmax of the normalized values.
 *         Multi-group REQUIRES the per-group 1/sigma_g to hit the DATA — one
 *         per-tensor scale cannot encode G different sigmas; only the global
 *         stretch lives in the scale.
 * pass 2: normalize the stored per-group stats, stretch by K = qMax/absmax,
 *         round-clamp. Stats come ONCE from the Reduce module into the region (or the
 *         stack; layerNormAllGroupStats) and both passes read them. Stats
 *         are computed only when !allConstant (the constant/zero-absmax branch
 *         never reads them).
 * Output scale s_norm = 1/K, then the affine stage folds in gamma/beta and
 * writes the (raw, unrestored) producer scale. gamma/beta are funnel operands,
 * not read via cfg — cfg carries only eps/numNormDims geometry. */
static void layerNormForwardSymInt32(const layerNormConfig_t *cfg, tensor_t *gamma, tensor_t *beta,
                                     tensor_t *input, tensor_t *output, odtScratch_t *scratch,
                                     rngStream_t *rs) {
    layerNormRequireSymWidth(input, "input");
    layerNormRequireSymWidth(output, "output");
    layerNormRequireSymWidth(gamma, "gamma");
    layerNormRequireSymWidth(beta, "beta");

    symInt32QConfig_t *inQC = input->quantization->qConfig;
    symInt32QConfig_t *outQC = output->quantization->qConfig;
    int32_t *in = (int32_t *)input->data;
    int32_t *out = (int32_t *)output->data;
    float inScale = loadCanonScale(&inQC->scale);
    const float qMax = powf(2, (float)outQC->qMaxBits - 1) - 1;
    const float qMin = -powf(2, (float)outQC->qMaxBits - 1);

    size_t G, N;
    layerNormGroupSizes(input, cfg->numNormDims, &G, &N);

    if (G == 0 || N == 0) {
        storeCanonScale(&outQC->scale, 1.0f); /* nothing to normalize; neutral scale */
        return;
    }

    /* Integer range pre-check: if every mantissa is identical (global int32 min
     * == max), every group's centered value is exactly zero in integer space.
     * A float absMax==0.0f check alone is fragile here: gcc's default
     * -ffp-contract=fast may fuse (float)in[off]*inScale - mean into an fma,
     * so the product is not rounded before the subtraction and the cancellation
     * x*s - mean is NOT guaranteed to be exactly 0 even when all mantissas are
     * equal. The integer check is portable and catches this common case. */
    int32_t intMin = in[layerNormPhysOffset(input, cfg->numNormDims, 0, 0)];
    int32_t intMax = intMin;
    bool allConstant = true;
    for (size_t g = 0; g < G; g++) {
        for (size_t j = 0; j < N; j++) {
            int32_t v = in[layerNormPhysOffset(input, cfg->numNormDims, g, j)];
            if (v < intMin) {
                intMin = v;
                allConstant = false;
            }
            if (v > intMax) {
                intMax = v;
                allConstant = false;
            }
        }
    }

    /* Pass 1: global absmax of n = (x_q*s_x - mu)/sigma over all groups.
     * Skipped when allConstant — absMax stays 0.0f, caught by the unified guard
     * below; stats are only computed on this branch (mean/invSigma are dead
     * in the constant/zero-absmax branch). They are held either way, so the
     * take does not depend on the data. */
    float statsStack[scratch != NULL ? 1 : 3 * G];
    layerNormStats_t st;
    layerNormStatsOpen(&st, scratch, G, statsStack);
    const float *mean = st.mean;
    const float *invSigma = st.invSigma;
    float absMax = 0.0f;
    if (!allConstant) {
        layerNormAllGroupStats(input, cfg->numNormDims, G, cfg->eps, &st);
        for (size_t g = 0; g < G; g++) {
            for (size_t j = 0; j < N; j++) {
                size_t off = layerNormPhysOffset(input, cfg->numNormDims, g, j);
                float a = fabsf(((float)in[off] * inScale - mean[g]) * invSigma[g]);
                if (a > absMax) {
                    absMax = a;
                }
            }
        }
    }

    float sNorm;
    if (allConstant || absMax == 0.0f) {
        /* Constant input (integer fast-path) OR exact float cancellation
         * (groups internally constant, products exactly representable):
         * emit all-zero mantissas with scale 1.0 — mirrors the absMax==0
         * idiom in convertFloatTensorToSymInt32Tensor. */
        sNorm = 1.0f;
        for (size_t g = 0; g < G; g++) {
            for (size_t j = 0; j < N; j++) {
                out[layerNormPhysOffset(output, cfg->numNormDims, g, j)] = 0;
            }
        }
    } else {
        (void)symGridBoundsForDerivedScaleOrExit(outQC->qMaxBits, "layerNormForwardSymInt32");
        /* the canonical fitted grid first (CEIL); the stretch K is its float
         * reciprocal, so the codes land on exactly that grid */
        sNorm = canonFitScale(absMax, qMax);
        float K = 1.0f / sNorm;

        /* Pass 2: normalize the stored stats, quantize. */
        for (size_t g = 0; g < G; g++) {
            for (size_t j = 0; j < N; j++) {
                size_t inOff = layerNormPhysOffset(input, cfg->numNormDims, g, j);
                float n = ((float)in[inOff] * inScale - mean[g]) * invSigma[g];
                size_t outOff = layerNormPhysOffset(output, cfg->numNormDims, g, j);
                /* defensive integer clamp: exact SR never moves an exactly representable qMax/qMin;
                 * kept for inexact float grid bounds */
                out[outOff] =
                    clampInt32(roundByMode(clamp(n * K, qMin, qMax), outQC->roundingMode, rs),
                               (int32_t)qMin, (int32_t)qMax);
            }
        }
    }

    layerNormStatsClose(&st, scratch);

    layerNormAffineSymInt32(cfg->numNormDims, gamma, beta, output, sNorm, rs);
}

/* ARITH_BFP forward: stats in float32 from exact (mantissa, E) dequants via the
 * Reduce BFP arms; normalize + affine in float -- the SYM integer-affine/beta-seed
 * bookkeeping has no BFP analog (a BFP scale is 2^E). Raw out is FLOAT32; the
 * OUT_WRITE epilogue packs the BFP wire with fresh exponents. Operands arrive in
 * the funnel's unpacked-BFP scratch form (borrowed or staged). */
static void layerNormForwardBfp(const layerNormConfig_t *cfg, tensor_t *gamma, tensor_t *beta,
                                tensor_t *input, tensor_t *rawOut, odtScratch_t *scratch) {
    size_t G;
    size_t N;
    layerNormGroupSizes(input, cfg->numNormDims, &G, &N);
    if (G == 0 || N == 0) {
        return;
    }
    const bfpQConfig_t *xQC = input->quantization->qConfig;
    const bfpQConfig_t *gQC = gamma->quantization->qConfig;
    const bfpQConfig_t *bQC = beta->quantization->qConfig;

    float statsStack[scratch != NULL ? 1 : 3 * G];
    layerNormStats_t st;
    layerNormStatsOpen(&st, scratch, G, statsStack);
    layerNormAllGroupStats(input, cfg->numNormDims, G, cfg->eps, &st);
    const float *mean = st.mean;
    const float *invSigma = st.invSigma;

    const int32_t xBias = bfpExponentBias(xQC);
    const int32_t gBias = bfpExponentBias(gQC);
    const int32_t bBias = bfpExponentBias(bQC);
    int32_t const *xArr = (int32_t const *)input->data;
    int32_t const *gArr = (int32_t const *)gamma->data;
    int32_t const *bArr = (int32_t const *)beta->data;
    float *yArr = (float *)rawOut->data;
    for (size_t g = 0; g < G; g++) {
        for (size_t j = 0; j < N; j++) {
            size_t off = layerNormPhysOffset(input, cfg->numNormDims, g, j);
            float x = ldexpf((float)xArr[off], (int)xQC->exponents[bfpGroupOf(xQC, off)] - xBias);
            float nval = mulFloat32s(subFloat32s(x, mean[g]), invSigma[g]);
            float gv = ldexpf((float)gArr[j], (int)gQC->exponents[bfpGroupOf(gQC, j)] - gBias);
            float bv = ldexpf((float)bArr[j], (int)bQC->exponents[bfpGroupOf(bQC, j)] - bBias);
            size_t outOff = layerNormPhysOffset(rawOut, cfg->numNormDims, g, j);
            yArr[outOff] = addFloat32s(mulFloat32s(gv, nval), bv);
        }
    }
    layerNormStatsClose(&st, scratch);
}

static void layerNormForwardFloat(const layerNormConfig_t *cfg, tensor_t *gamma, tensor_t *beta,
                                  tensor_t *input, tensor_t *output, odtScratch_t *scratch) {
    float *in = (float *)input->data;
    float *out = (float *)output->data;
    float *g = (float *)gamma->data;
    float *b = (float *)beta->data;

    size_t G, N;
    layerNormGroupSizes(input, cfg->numNormDims, &G, &N);
    if (G == 0 || N == 0) {
        return; /* nothing to normalize (empty group geometry) */
    }

    const bool inId = layerNormIsIdentityOrder(input);
    const bool outId = layerNormIsIdentityOrder(output);
    float statsStack[scratch != NULL ? 1 : 3 * G];
    layerNormStats_t st;
    layerNormStatsOpen(&st, scratch, G, statsStack);
    layerNormAllGroupStats(input, cfg->numNormDims, G, cfg->eps, &st);
    const float *mean = st.mean;
    const float *invSigma = st.invSigma;

    for (size_t grp = 0; grp < G; grp++) {
        for (size_t j = 0; j < N; j++) {
            size_t off = layerNormOffset(input, inId, cfg->numNormDims, N, grp, j);
            float nval = mulFloat32s(subFloat32s(in[off], mean[grp]), invSigma[grp]);
            size_t outOff = layerNormOffset(output, outId, cfg->numNormDims, N, grp, j);
            out[outOff] = addFloat32s(mulFloat32s(g[j], nval), b[j]);
        }
    }
    layerNormStatsClose(&st, scratch);
}

/* The ctx of the forward and the BFP backward ops, built per call: the config carries the
 * eps/normalizedShape/numNormDims geometry (not a tensor, so it cannot travel through the
 * funnel's operand array), and scratch is where the kernel holds its stats (NULL = the stack).
 * Per call, so the shared config never carries call state. */
typedef struct layerNormOpCtx {
    const layerNormConfig_t *cfg;
    odtScratch_t *scratch;
} layerNormOpCtx_t;

/* The kernelScratch of every op whose kernel holds the stats of operand 0's groups. */
static size_t layerNormStatsKernelScratch(tensor_t *const *operands, size_t n, const void *ctx) {
    (void)n;
    const layerNormOpCtx_t *c = ctx;
    size_t G;
    size_t N;
    layerNormGroupSizes(operands[0], c->cfg->numNormDims, &G, &N);
    return (G == 0 || N == 0) ? 0 : layerNormStatsBytes(G);
}

/* Funnel forward kernel adapters — operands {input, gamma, beta}. The SYM
 * kernel emits a RAW, unrestored producer scale: the OUT_WRITE epilogue
 * (layerNormForward) restores width via the SYM->SYM diagonal requant, same
 * as Linear/Conv1d's matmul-family forwards. */
static void layerNormForwardKernelFloat(tensor_t **ops, size_t n, tensor_t *rawOut,
                                        tensor_t *auxOut, const void *ctx, rngStream_t *rs) {
    (void)n;
    (void)auxOut;
    const layerNormOpCtx_t *c = ctx;
    layerNormForwardFloat(c->cfg, ops[1], ops[2], ops[0], rawOut, c->scratch);
}
static void layerNormForwardKernelSym(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                                      const void *ctx, rngStream_t *rs) {
    (void)n;
    (void)auxOut;
    const layerNormOpCtx_t *c = ctx;
    layerNormForwardSymInt32(c->cfg, ops[1], ops[2], ops[0], rawOut, c->scratch, rs);
}
static void layerNormForwardKernelBfp(tensor_t **operands, size_t nOperands, tensor_t *rawOut,
                                      tensor_t *auxOut, const void *ctx, rngStream_t *rs) {
    (void)nOperands;
    (void)auxOut;
    const layerNormOpCtx_t *c = ctx;
    layerNormForwardBfp(c->cfg, operands[1], operands[2], operands[0], rawOut, c->scratch);
}

static const opDesc_t layerNormForwardOp = {
    .name = "LayerNorm forward",
    .arm = {[ARITH_FLOAT32] = {.fn = layerNormForwardKernelFloat,
                               .kernelScratch = layerNormStatsKernelScratch},
            [ARITH_SYM_INT32] = {.fn = layerNormForwardKernelSym,
                                 .kernelScratch = layerNormStatsKernelScratch},
            [ARITH_BFP] = {.fn = layerNormForwardKernelBfp,
                           .kernelScratch = layerNormStatsKernelScratch}},
    .stage = OP_STAGE_AT_ANCHOR,
};

/* OP(k) of each funnel op of this layer, for layerExecOpKey. Part of the
 * value contract: append, never renumber. */
enum {
    LAYERNORM_OP_FORWARD = 0,
    LAYERNORM_OP_GAMMA_GRAD = 1,
    LAYERNORM_OP_BETA_GRAD = 2,
    LAYERNORM_OP_PROP_LOSS = 3,
};

static void layerNormForwardOps(layer_t *layer, tensor_t *input, tensor_t *output,
                                const layerExec_t *exec) {
    rngKey_t opKey;
    layerNormConfig_t *cfg = layer->config->layerNorm;
    size_t rank = input->shape->numberOfDimensions;
    size_t outDims[rank];
    size_t outOrder[rank];
    shape_t outShape = {.dimensions = outDims, .orderOfDimensions = outOrder};
    layerNormCalcOutputShape(layer, input->shape, &outShape);
    layerNormRequireWires(input, (tensor_t *[]){output}, (const char *[]){"output"}, 1,
                          "LayerNorm forward");

    const bfpQConfig_t *anchor = cfg->forwardMath.type == ARITH_BFP ? cfg->outputQ->qConfig : NULL;
    const layerNormOpCtx_t ctx = {.cfg = cfg, .scratch = layerExecScratch(exec)};
    executeOpDesc(
        &layerNormForwardOp,
        &(opBind_t){
            .inputs = {input, getParamFromParameter(cfg->gamma), getParamFromParameter(cfg->beta)},
            .nInputs = 3,
            .arithmetic = cfg->forwardMath,
            .mode = OUT_WRITE,
            .bfpAnchor = anchor,
            .ctx = &ctx,
            .key = layerExecOpKey(exec, RNG_TAG_FORWARD, LAYERNORM_OP_FORWARD, &opKey),
            .scratch = layerExecScratch(exec),
        },
        output);
}

void layerNormForward(layer_t *layer, tensor_t *input, tensor_t *output, const layerExec_t *exec) {
    layerNormForwardOps(layer, input, output, exec);
}

static void layerNormBackwardFloat(layerNormConfig_t *cfg, tensor_t *forwardInput, tensor_t *loss,
                                   tensor_t *propLoss, odtScratch_t *scratch) {
    float *x = (float *)forwardInput->data;
    float *dy = (float *)loss->data;
    /* propLoss == NULL is a grads-only call: the dx scatter below is skipped. */
    float *dx = (propLoss != NULL) ? (float *)propLoss->data : NULL;
    float *gamma = (float *)cfg->gamma->param->data;
    const bool frozen = cfg->frozen;
    /* A frozen layer has no grad tensors. */
    float *dgamma = frozen ? NULL : (float *)cfg->gamma->grad->data; /* accumulated += */
    float *dbeta = frozen ? NULL : (float *)cfg->beta->grad->data;   /* accumulated += */

    size_t G, N;
    layerNormGroupSizes(forwardInput, cfg->numNormDims, &G, &N);
    if (G == 0 || N == 0) {
        return; /* empty group geometry: no grad increments, nothing to scatter */
    }

    const bool xId = layerNormIsIdentityOrder(forwardInput);
    const bool dyId = layerNormIsIdentityOrder(loss);
    const bool dxId = (propLoss != NULL) && layerNormIsIdentityOrder(propLoss);

    /* Stats from the forward's helper feed both the grad pass and the dx scatter,
     * so neither can desync from the forward. */
    float statsStack[scratch != NULL ? 1 : 3 * G];
    layerNormStats_t st;
    layerNormStatsOpen(&st, scratch, G, statsStack);
    layerNormAllGroupStats(forwardInput, cfg->numNormDims, G, cfg->eps, &st);
    const float *mean = st.mean;
    const float *invSigma = st.invSigma;

    /* dgamma/dbeta sum over the groups (batch x tokens): one pairwise sum per
     * feature j, so the column pass runs before the per-group passes. */
    for (size_t j = 0; !frozen && j < N; j++) {
        pairwiseSumFloat32_t accDb;
        pairwiseSumFloat32_t accDg;
        pairwiseSumInitFloat32(&accDb);
        pairwiseSumInitFloat32(&accDg);
        for (size_t g = 0; g < G; g++) {
            size_t xoff = layerNormOffset(forwardInput, xId, cfg->numNormDims, N, g, j);
            size_t dyoff = layerNormOffset(loss, dyId, cfg->numNormDims, N, g, j);
            float nval = (x[xoff] - mean[g]) * invSigma[g];
            float dyv = dy[dyoff];
            pairwiseSumAddFloat32(&accDb, dyv);
            pairwiseSumAddFloat32(&accDg, dyv * nval);
        }
        dbeta[j] += pairwiseSumResultFloat32(&accDb);
        dgamma[j] += pairwiseSumResultFloat32(&accDg);
    }

    for (size_t g = 0; g < G; g++) {
        /* Pass over the group: the two reductions meanDn, meanDnN. */
        pairwiseSumFloat32_t accDn;
        pairwiseSumFloat32_t accDnN;
        pairwiseSumInitFloat32(&accDn);
        pairwiseSumInitFloat32(&accDnN);
        for (size_t j = 0; j < N; j++) {
            size_t xoff = layerNormOffset(forwardInput, xId, cfg->numNormDims, N, g, j);
            size_t dyoff = layerNormOffset(loss, dyId, cfg->numNormDims, N, g, j);
            float nval = (x[xoff] - mean[g]) * invSigma[g];
            float dn = dy[dyoff] * gamma[j];
            pairwiseSumAddFloat32(&accDn, dn);
            pairwiseSumAddFloat32(&accDnN, dn * nval);
        }
        float meanDn = pairwiseSumResultFloat32(&accDn) / (float)N;
        float meanDnN = pairwiseSumResultFloat32(&accDnN) / (float)N;

        /* dx overwrites the same physical offset its x came from. */
        if (dx != NULL) {
            for (size_t j = 0; j < N; j++) {
                size_t xoff = layerNormOffset(forwardInput, xId, cfg->numNormDims, N, g, j);
                size_t dyoff = layerNormOffset(loss, dyId, cfg->numNormDims, N, g, j);
                float nval = (x[xoff] - mean[g]) * invSigma[g];
                float dn = dy[dyoff] * gamma[j];
                float dxv = invSigma[g] * (dn - meanDn - nval * meanDnN);
                size_t dxoff = layerNormOffset(propLoss, dxId, cfg->numNormDims, N, g, j);
                dx[dxoff] = dxv;
            }
        }
    }
    layerNormStatsClose(&st, scratch);
}

/* SYM_INT32 backward. mu/sigma are computed ONCE from forwardInput through
 * layerNormAllGroupStats — the SAME shared Reduce helper the forward uses, so
 * backward can never desync from the forward definition — into the region (or
 * the stack) that both passes read, held across the grad accumulates. dy and gamma are
 * dequantized per element via their own scales (float math; dy/gamma mantissas
 * are never integer-summed — only forwardInput is subject to the int32
 * mantissa-sum bound).
 * pass A: grad increments (SUM over groups) + global |dx| absmax.
 * pass B: recompute dx from the same stored stats and quantize into propLoss via
 *         the convertFloatTensorToSymInt32Tensor idiom (scale = absmax/qMax,
 *         round-clamp; absmax==0 -> zeros, scale 1.0). The propLoss scale is
 *         data-dependent and REFRESHED ON EVERY CALL. */
static void layerNormBackwardSymInt32(layerNormConfig_t *cfg, tensor_t *forwardInput,
                                      tensor_t *loss, tensor_t *propLoss, const layerExec_t *exec) {
    rngKey_t opKey;

    int32_t *xq = (int32_t *)forwardInput->data;
    int32_t *dyq = (int32_t *)loss->data;
    int32_t *gammaQ = (int32_t *)cfg->gamma->param->data;
    int32_t *dxq = (propLoss != NULL) ? (int32_t *)propLoss->data : NULL;
    float inScale =
        loadCanonScale(&((symInt32QConfig_t *)forwardInput->quantization->qConfig)->scale);
    float dyScale = loadCanonScale(&((symInt32QConfig_t *)loss->quantization->qConfig)->scale);
    float gammaScale =
        loadCanonScale(&((symInt32QConfig_t *)cfg->gamma->param->quantization->qConfig)->scale);
    symInt32QConfig_t *plQC =
        (propLoss != NULL) ? (symInt32QConfig_t *)propLoss->quantization->qConfig : NULL;

    size_t G, N;
    layerNormGroupSizes(forwardInput, cfg->numNormDims, &G, &N);
    if (G == 0 || N == 0) {
        if (propLoss != NULL) {
            storeCanonScale(&plQC->scale, 1.0f); /* nothing to do; neutral scale */
        }
        return;
    }

    float dgammaInc[N];
    float dbetaInc[N];
    for (size_t j = 0; j < N; j++) {
        dgammaInc[j] = 0.0f;
        dbetaInc[j] = 0.0f;
    }

    odtScratch_t *scratch = layerExecScratch(exec);
    float statsStack[scratch != NULL ? 1 : 3 * G];
    layerNormStats_t st;
    layerNormStatsOpen(&st, scratch, G, statsStack);
    layerNormAllGroupStats(forwardInput, cfg->numNormDims, G, cfg->eps, &st);
    const float *mean = st.mean;
    const float *invSigma = st.invSigma;

    float absMax = 0.0f;
    /* Pass A: grad increments (SUM over groups) + global |dx| absmax. */
    for (size_t g = 0; g < G; g++) {
        float meanDn = 0.0f;
        float meanDnN = 0.0f;
        for (size_t j = 0; j < N; j++) {
            size_t xoff = layerNormPhysOffset(forwardInput, cfg->numNormDims, g, j);
            size_t dyoff = layerNormPhysOffset(loss, cfg->numNormDims, g, j);
            float nval = ((float)xq[xoff] * inScale - mean[g]) * invSigma[g];
            float dyv = (float)dyq[dyoff] * dyScale;
            dbetaInc[j] += dyv;         /* SUM over groups */
            dgammaInc[j] += dyv * nval; /* SUM over groups */
            float dn = dyv * ((float)gammaQ[j] * gammaScale);
            meanDn += dn;
            meanDnN += dn * nval;
        }
        meanDn /= (float)N;
        meanDnN /= (float)N;
        for (size_t j = 0; j < N; j++) {
            size_t xoff = layerNormPhysOffset(forwardInput, cfg->numNormDims, g, j);
            size_t dyoff = layerNormPhysOffset(loss, cfg->numNormDims, g, j);
            float nval = ((float)xq[xoff] * inScale - mean[g]) * invSigma[g];
            float dn = ((float)dyq[dyoff] * dyScale) * ((float)gammaQ[j] * gammaScale);
            float a = fabsf(invSigma[g] * (dn - meanDn - nval * meanDnN));
            if (a > absMax) {
                absMax = a;
            }
        }
    }

    if (!cfg->frozen) {
        quantization_t incQ;
        initFloat32Quantization(&incQ);
        tensor_t dgammaT;
        setTensorValues(&dgammaT, (uint8_t *)dgammaInc, cfg->gamma->grad->shape, &incQ,
                        cfg->gamma->grad->sparsity);
        tensor_t dbetaT;
        setTensorValues(&dbetaT, (uint8_t *)dbetaInc, cfg->beta->grad->shape, &incQ,
                        cfg->beta->grad->sparsity);
        executeOpDesc(
            &executeOpAccumulateOp,
            &(opBind_t){
                .inputs = {&dgammaT},
                .nInputs = 1,
                .arithmetic = {ARITH_FLOAT32, HALF_AWAY},
                .mode = cfg->weightGradAccMode,
                .key = layerExecOpKey(exec, RNG_TAG_BACKWARD, LAYERNORM_OP_GAMMA_GRAD, &opKey),
                .scratch = layerExecScratch(exec),
            },
            cfg->gamma->grad);
        executeOpDesc(
            &executeOpAccumulateOp,
            &(opBind_t){
                .inputs = {&dbetaT},
                .nInputs = 1,
                .arithmetic = {ARITH_FLOAT32, HALF_AWAY},
                .mode = cfg->biasGradAccMode,
                .key = layerExecOpKey(exec, RNG_TAG_BACKWARD, LAYERNORM_OP_BETA_GRAD, &opKey),
                .scratch = layerExecScratch(exec),
            },
            cfg->beta->grad);
    }

    /* dx requant: convertFloatTensorToSymInt32Tensor idiom (whole-tensor
     * absmax -> scale -> round-clamp). NO integer dy==0 pre-check is needed
     * (unlike the forward's constant-input case): the only realistic
     * absmax==0 source is dy == 0, and zero PROPAGATES exactly through
     * products and sums even under -ffp-contract=fast, so the float check is
     * reliable here.
     * propLoss == NULL (grads-only call) skips pass B. */
    if (propLoss != NULL) {
        rngStream_t dxStorage;
        rngStream_t *dxStream =
            layerExecPurposeStream(exec, RNG_TAG_BACKWARD, RNG_TAG_NORM_DX, &dxStorage);
        const float qMax = powf(2, (float)plQC->qMaxBits - 1) - 1;
        const float qMin = -powf(2, (float)plQC->qMaxBits - 1);

        if (absMax == 0.0f) {
            for (size_t g = 0; g < G; g++) {
                for (size_t j = 0; j < N; j++) {
                    dxq[layerNormPhysOffset(propLoss, cfg->numNormDims, g, j)] = 0;
                }
            }
            storeCanonScale(&plQC->scale, 1.0f);
            layerNormStatsClose(&st, scratch);
            return;
        }

        (void)symGridBoundsForDerivedScaleOrExit(plQC->qMaxBits, "layerNormBackwardSymInt32");
        const float dxScale = canonFitScale(absMax, qMax);
        /* Pass B: recompute dx from the stored stats and quantize. The dx
         * expression is textually IDENTICAL to pass A's absmax expression so
         * gcc's -ffp-contract=fast contracts both the same way; the clamp
         * absorbs any residual divergence. The propLoss scale is
         * data-dependent and REFRESHED ON EVERY CALL — a stale scale
         * silently corrupts the downstream layer. */
        for (size_t g = 0; g < G; g++) {
            float meanDn = 0.0f;
            float meanDnN = 0.0f;
            for (size_t j = 0; j < N; j++) {
                size_t xoff = layerNormPhysOffset(forwardInput, cfg->numNormDims, g, j);
                size_t dyoff = layerNormPhysOffset(loss, cfg->numNormDims, g, j);
                float nval = ((float)xq[xoff] * inScale - mean[g]) * invSigma[g];
                float dyv = (float)dyq[dyoff] * dyScale;
                float dn = dyv * ((float)gammaQ[j] * gammaScale);
                meanDn += dn;
                meanDnN += dn * nval;
            }
            meanDn /= (float)N;
            meanDnN /= (float)N;
            for (size_t j = 0; j < N; j++) {
                size_t xoff = layerNormPhysOffset(forwardInput, cfg->numNormDims, g, j);
                size_t dyoff = layerNormPhysOffset(loss, cfg->numNormDims, g, j);
                float nval = ((float)xq[xoff] * inScale - mean[g]) * invSigma[g];
                float dn = ((float)dyq[dyoff] * dyScale) * ((float)gammaQ[j] * gammaScale);
                float dxv = invSigma[g] * (dn - meanDn - nval * meanDnN);
                size_t dxoff = layerNormPhysOffset(propLoss, cfg->numNormDims, g, j);
                /* defensive integer clamp: exact SR never moves an exactly representable qMax/qMin;
                 * kept for inexact float grid bounds */
                dxq[dxoff] = clampInt32(
                    roundByMode(clamp(dxv / dxScale, qMin, qMax), plQC->roundingMode, dxStream),
                    (int32_t)qMin, (int32_t)qMax);
            }
        }
        storeCanonScale(&plQC->scale, dxScale);
    }
    layerNormStatsClose(&st, scratch);
}

/* dbeta_j = sum over blocks g of dy[g,j]: a pure mantissa VALUE-sum walked
 * j-outer/g-inner (the strided walk typically closes a same-exponent segment
 * every element -- it degrades to per-element folds, never wrong). Raw out is
 * beta-shaped FLOAT32 and memset here: the funnel's raw is uninitialized
 * scratch. */
static void layerNormCalcBetaGradsBfp(const layerNormConfig_t *cfg, tensor_t *loss,
                                      tensor_t *rawOut) {
    size_t G;
    size_t N;
    layerNormGroupSizes(loss, cfg->numNormDims, &G, &N);
    float *out = (float *)rawOut->data;
    memset(out, 0, N * sizeof(float));
    if (G == 0 || N == 0) {
        return;
    }
    const bfpQConfig_t *dyQC = loss->quantization->qConfig;
    bfpValidateSumHeadroom(dyQC, G, "LayerNorm dbeta BFP");
    const int32_t dyBias = bfpExponentBias(dyQC);
    int32_t const *dyArr = (int32_t const *)loss->data;
    for (size_t j = 0; j < N; j++) {
        float acc = 0.0f;
        int32_t partial = 0;
        size_t currentGroup = 0;
        for (size_t g = 0; g < G; g++) {
            size_t off = layerNormPhysOffset(loss, cfg->numNormDims, g, j);
            size_t grp = bfpGroupOf(dyQC, off);
            if (g == 0) {
                currentGroup = grp;
            } else if (grp != currentGroup) {
                acc = addFloat32s(
                    acc, ldexpf((float)partial, (int)dyQC->exponents[currentGroup] - dyBias));
                partial = 0;
                currentGroup = grp;
            }
            partial = addInt32s(partial, dyArr[off]);
        }
        acc = addFloat32s(acc, ldexpf((float)partial, (int)dyQC->exponents[currentGroup] - dyBias));
        out[j] = acc;
    }
}

/* dgamma_j = sum over blocks g of dy[g,j] * n[g,j]. n is float, so the
 * accumulation is per-element float32 -- a mixed (mantissa x float) product
 * has no same-exponent int32 partial. The dgamma and dx ops each recompute the
 * stats. */
static void layerNormCalcGammaGradsBfp(const layerNormConfig_t *cfg, tensor_t *forwardInput,
                                       tensor_t *loss, tensor_t *rawOut, odtScratch_t *scratch) {
    size_t G;
    size_t N;
    layerNormGroupSizes(forwardInput, cfg->numNormDims, &G, &N);
    float *out = (float *)rawOut->data;
    memset(out, 0, N * sizeof(float));
    if (G == 0 || N == 0) {
        return;
    }
    const bfpQConfig_t *xQC = forwardInput->quantization->qConfig;
    const bfpQConfig_t *dyQC = loss->quantization->qConfig;

    float statsStack[scratch != NULL ? 1 : 3 * G];
    layerNormStats_t st;
    layerNormStatsOpen(&st, scratch, G, statsStack);
    layerNormAllGroupStats(forwardInput, cfg->numNormDims, G, cfg->eps, &st);
    const float *mean = st.mean;
    const float *invSigma = st.invSigma;

    const int32_t xBias = bfpExponentBias(xQC);
    const int32_t dyBias = bfpExponentBias(dyQC);
    int32_t const *xArr = (int32_t const *)forwardInput->data;
    int32_t const *dyArr = (int32_t const *)loss->data;
    for (size_t g = 0; g < G; g++) {
        for (size_t j = 0; j < N; j++) {
            size_t off = layerNormPhysOffset(forwardInput, cfg->numNormDims, g, j);
            size_t dyOff = layerNormPhysOffset(loss, cfg->numNormDims, g, j);
            float x = ldexpf((float)xArr[off], (int)xQC->exponents[bfpGroupOf(xQC, off)] - xBias);
            float nval = mulFloat32s(subFloat32s(x, mean[g]), invSigma[g]);
            float dy =
                ldexpf((float)dyArr[dyOff], (int)dyQC->exponents[bfpGroupOf(dyQC, dyOff)] - dyBias);
            out[j] = addFloat32s(out[j], mulFloat32s(dy, nval));
        }
    }
    layerNormStatsClose(&st, scratch);
}

/* dx = invSigma * (dn - meanDn - n*meanDnN), all in the FLOAT32 raw from
 * exact dequants; the OUT_WRITE epilogue packs the propLoss wire. Every
 * element is written, so no memset. */
static void layerNormCalcPropLossBfp(const layerNormConfig_t *cfg, tensor_t *forwardInput,
                                     tensor_t *loss, tensor_t *gamma, tensor_t *rawOut,
                                     odtScratch_t *scratch) {
    size_t G;
    size_t N;
    layerNormGroupSizes(forwardInput, cfg->numNormDims, &G, &N);
    if (G == 0 || N == 0) {
        return;
    }
    const bfpQConfig_t *xQC = forwardInput->quantization->qConfig;
    const bfpQConfig_t *dyQC = loss->quantization->qConfig;
    const bfpQConfig_t *gQC = gamma->quantization->qConfig;

    float statsStack[scratch != NULL ? 1 : 3 * G];
    layerNormStats_t st;
    layerNormStatsOpen(&st, scratch, G, statsStack);
    layerNormAllGroupStats(forwardInput, cfg->numNormDims, G, cfg->eps, &st);
    const float *mean = st.mean;
    const float *invSigma = st.invSigma;

    const int32_t xBias = bfpExponentBias(xQC);
    const int32_t dyBias = bfpExponentBias(dyQC);
    const int32_t gBias = bfpExponentBias(gQC);
    int32_t const *xArr = (int32_t const *)forwardInput->data;
    int32_t const *dyArr = (int32_t const *)loss->data;
    int32_t const *gArr = (int32_t const *)gamma->data;
    float *dxArr = (float *)rawOut->data;
    for (size_t g = 0; g < G; g++) {
        float sumDn = 0.0f;
        float sumDnN = 0.0f;
        for (size_t j = 0; j < N; j++) {
            size_t off = layerNormPhysOffset(forwardInput, cfg->numNormDims, g, j);
            size_t dyOff = layerNormPhysOffset(loss, cfg->numNormDims, g, j);
            float x = ldexpf((float)xArr[off], (int)xQC->exponents[bfpGroupOf(xQC, off)] - xBias);
            float nval = mulFloat32s(subFloat32s(x, mean[g]), invSigma[g]);
            float dy =
                ldexpf((float)dyArr[dyOff], (int)dyQC->exponents[bfpGroupOf(dyQC, dyOff)] - dyBias);
            float gv = ldexpf((float)gArr[j], (int)gQC->exponents[bfpGroupOf(gQC, j)] - gBias);
            float dn = mulFloat32s(dy, gv);
            sumDn = addFloat32s(sumDn, dn);
            sumDnN = addFloat32s(sumDnN, mulFloat32s(dn, nval));
        }
        float meanDn = divFloat32s(sumDn, (float)N);
        float meanDnN = divFloat32s(sumDnN, (float)N);
        for (size_t j = 0; j < N; j++) {
            size_t off = layerNormPhysOffset(forwardInput, cfg->numNormDims, g, j);
            size_t dyOff = layerNormPhysOffset(loss, cfg->numNormDims, g, j);
            float x = ldexpf((float)xArr[off], (int)xQC->exponents[bfpGroupOf(xQC, off)] - xBias);
            float nval = mulFloat32s(subFloat32s(x, mean[g]), invSigma[g]);
            float dy =
                ldexpf((float)dyArr[dyOff], (int)dyQC->exponents[bfpGroupOf(dyQC, dyOff)] - dyBias);
            float gv = ldexpf((float)gArr[j], (int)gQC->exponents[bfpGroupOf(gQC, j)] - gBias);
            float dn = mulFloat32s(dy, gv);
            size_t outOff = layerNormPhysOffset(rawOut, cfg->numNormDims, g, j);
            dxArr[outOff] = mulFloat32s(
                invSigma[g], subFloat32s(subFloat32s(dn, meanDn), mulFloat32s(nval, meanDnN)));
        }
    }
    layerNormStatsClose(&st, scratch);
}

/* Funnel backward kernel adapters for the ARITH_BFP arm -- dgamma
 * {forwardInput, loss}, dbeta {loss}, dx {forwardInput, loss, gamma}. */
static void layerNormDgammaKernelBfp(tensor_t **operands, size_t nOperands, tensor_t *rawOut,
                                     tensor_t *auxOut, const void *ctx, rngStream_t *rs) {
    (void)nOperands;
    (void)auxOut;
    const layerNormOpCtx_t *c = ctx;
    layerNormCalcGammaGradsBfp(c->cfg, operands[0], operands[1], rawOut, c->scratch);
}
static void layerNormDbetaKernelBfp(tensor_t **operands, size_t nOperands, tensor_t *rawOut,
                                    tensor_t *auxOut, const void *ctx, rngStream_t *rs) {
    (void)nOperands;
    (void)auxOut;
    const layerNormOpCtx_t *c = ctx;
    layerNormCalcBetaGradsBfp(c->cfg, operands[0], rawOut);
}
static void layerNormDxKernelBfp(tensor_t **operands, size_t nOperands, tensor_t *rawOut,
                                 tensor_t *auxOut, const void *ctx, rngStream_t *rs) {
    (void)nOperands;
    (void)auxOut;
    const layerNormOpCtx_t *c = ctx;
    layerNormCalcPropLossBfp(c->cfg, operands[0], operands[1], operands[2], rawOut, c->scratch);
}

static const opDesc_t layerNormGammaGradOp = {
    .name = "LayerNorm backward (gammaGrad)",
    .arm = {[ARITH_BFP] = {.fn = layerNormDgammaKernelBfp,
                           .kernelScratch = layerNormStatsKernelScratch}},
    .stage = OP_STAGE_AT_ANCHOR,
};
static const opDesc_t layerNormBetaGradOp = {
    .name = "LayerNorm backward (betaGrad)",
    .arm = {[ARITH_BFP] = {.fn = layerNormDbetaKernelBfp}},
    .stage = OP_STAGE_AT_ANCHOR,
};
static const opDesc_t layerNormPropLossOp = {
    .name = "LayerNorm backward (propLoss)",
    .arm = {[ARITH_BFP] = {.fn = layerNormDxKernelBfp,
                           .kernelScratch = layerNormStatsKernelScratch}},
    .stage = OP_STAGE_AT_ANCHOR,
};

void layerNormBackward(layer_t *layer, tensor_t *forwardInput, tensor_t *loss, tensor_t *propLoss,
                       const layerExec_t *exec) {
    rngKey_t opKey;
    layerNormConfig_t *cfg = layer->config->layerNorm;
    size_t rank = forwardInput->shape->numberOfDimensions;
    size_t outDims[rank];
    size_t outOrder[rank];
    shape_t outShape = {.dimensions = outDims, .orderOfDimensions = outOrder};
    layerNormCalcOutputShape(layer, forwardInput->shape, &outShape);
    layerNormRequireWires(forwardInput, (tensor_t *[]){loss, propLoss},
                          (const char *[]){"loss", "propLoss"}, 2, "LayerNorm backward");
    switch (cfg->propLossMath.type) {
    case ARITH_FLOAT32:
        /* The FLOAT32 backward raw-casts its operands; SYM forward + FLOAT32 backward is the
         * inference-only profile and lands here. */
        if (forwardInput->quantization->type != FLOAT32 || loss->quantization->type != FLOAT32 ||
            cfg->gamma->param->quantization->type != FLOAT32) {
            PRINT_ERROR("LayerNorm backward: FLOAT32 backward requires FLOAT32 tensors "
                        "(SYM_INT32 forwardMath + FLOAT32 backwardMath is inference-only; "
                        "use SYM_INT32 backwardMath to train)");
            exit(1);
        }
        if (propLoss != NULL && propLoss->quantization->type != FLOAT32) {
            PRINT_ERROR("LayerNorm backward: FLOAT32 backward writes propLoss (dx) via a raw "
                        "float* cast -- got propLoss dtype %d",
                        (int)propLoss->quantization->type);
            exit(1);
        }
        layerNormBackwardFloat(cfg, forwardInput, loss, propLoss, layerExecScratch(exec));
        break;
    case ARITH_SYM_INT32:
        /* The SYM_INT32 backward raw-casts its runtime wires to int32 mantissas. */
        layerNormRequireSymWire(forwardInput, "forwardInput");
        layerNormRequireSymWire(loss, "loss");
        if (propLoss != NULL) {
            layerNormRequireSymWire(propLoss, "propLoss");
        }
        layerNormRequireSymWire(cfg->gamma->param, "gamma");
        layerNormBackwardSymInt32(cfg, forwardInput, loss, propLoss, exec);
        break;
    case ARITH_BFP: {
        /* propLossQ anchors ALL THREE backward ops' staging, even when
         * the propLoss TENSOR is NULL (the grad ops still stage at it). */
        const bfpQConfig_t *anchor = cfg->propLossQ->qConfig;
        tensor_t *gammaT = getParamFromParameter(cfg->gamma);
        const layerNormOpCtx_t ctx = {.cfg = cfg, .scratch = layerExecScratch(exec)};
        if (!cfg->frozen) {
            executeOpDesc(&layerNormGammaGradOp,
                          &(opBind_t){.inputs = {forwardInput, loss},
                                      .nInputs = 2,
                                      .arithmetic = cfg->propLossMath,
                                      .mode = cfg->weightGradAccMode,
                                      .bfpAnchor = anchor,
                                      .ctx = &ctx,
                                      .key = layerExecOpKey(exec, RNG_TAG_BACKWARD,
                                                            LAYERNORM_OP_GAMMA_GRAD, &opKey),
                                      .scratch = layerExecScratch(exec)},
                          cfg->gamma->grad);
            executeOpDesc(&layerNormBetaGradOp,
                          &(opBind_t){.inputs = {loss},
                                      .nInputs = 1,
                                      .arithmetic = cfg->propLossMath,
                                      .mode = cfg->biasGradAccMode,
                                      .bfpAnchor = anchor,
                                      .ctx = &ctx,
                                      .key = layerExecOpKey(exec, RNG_TAG_BACKWARD,
                                                            LAYERNORM_OP_BETA_GRAD, &opKey),
                                      .scratch = layerExecScratch(exec)},
                          cfg->beta->grad);
        }
        if (propLoss != NULL) {
            executeOpDesc(&layerNormPropLossOp,
                          &(opBind_t){.inputs = {forwardInput, loss, gammaT},
                                      .nInputs = 3,
                                      .arithmetic = cfg->propLossMath,
                                      .mode = OUT_WRITE,
                                      .bfpAnchor = anchor,
                                      .ctx = &ctx,
                                      .key = layerExecOpKey(exec, RNG_TAG_BACKWARD,
                                                            LAYERNORM_OP_PROP_LOSS, &opKey),
                                      .scratch = layerExecScratch(exec)},
                          propLoss);
        }
        break;
    }
    }
}

/* gamma/beta hold prod(normalizedShape) elements, so the input's trailing logical dims must
 * equal normalizedShape or forward reads them, and backward writes their grads, out of
 * bounds. The output keeps the input's layout. */
void layerNormCalcOutputShape(layer_t *layer, shape_t *inputShape, shape_t *outputShape) {
    const layerNormConfig_t *cfg = layer->config->layerNorm;
    size_t rank = inputShape->numberOfDimensions;
    if (cfg->numNormDims > rank) {
        PRINT_ERROR("LayerNorm: numNormDims (%zu) exceeds input rank (%zu)", cfg->numNormDims,
                    rank);
        exit(1);
    }
    for (size_t d = 0; d < cfg->numNormDims; d++) {
        size_t inputDim = layerNormLogicalDim(inputShape, rank - cfg->numNormDims + d);
        if (inputDim != cfg->normalizedShape[d]) {
            PRINT_ERROR("LayerNorm: input trailing dim %zu is %zu but normalizedShape[%zu] is %zu",
                        rank - cfg->numNormDims + d, inputDim, d, cfg->normalizedShape[d]);
            exit(1);
        }
    }
    memcpy(outputShape->dimensions, inputShape->dimensions,
           inputShape->numberOfDimensions * sizeof(size_t));
    memcpy(outputShape->orderOfDimensions, inputShape->orderOfDimensions,
           inputShape->numberOfDimensions * sizeof(size_t));
    outputShape->numberOfDimensions = inputShape->numberOfDimensions;
}

/* The bytes of the SYM arm's accumulate of one FLOAT32 grad increment into grad. The increment
 * header carries no data: sizing reads shapes and dtypes only. */
static size_t layerNormAccumulateBytes(tensor_t *grad, outputMode_t mode) {
    quantization_t incQ;
    initFloat32Quantization(&incQ);
    tensor_t inc;
    setTensorValues(&inc, NULL, grad->shape, &incQ, grad->sparsity);
    return executeOpDescScratchBytes(
        &executeOpAccumulateOp,
        &(opBind_t){
            .inputs = {&inc}, .nInputs = 1, .arithmetic = {ARITH_FLOAT32, HALF_AWAY}, .mode = mode},
        grad);
}

/* The binds carry the walk's per-call ctx with no region: kernelScratch reads cfg from it and
 * owns the stats the forward and BFP kernels hold, so they are never added here. */
size_t layerNormForwardScratchBytes(layer_t *layer, tensor_t *const *in, uint8_t k, tensor_t *out) {
    (void)k;
    const layerNormConfig_t *cfg = layer->config->layerNorm;
    const layerNormOpCtx_t ctx = {.cfg = cfg, .scratch = NULL};
    return executeOpDescScratchBytes(
        &layerNormForwardOp,
        &(opBind_t){
            .inputs = {in[0], getParamFromParameter(cfg->gamma), getParamFromParameter(cfg->beta)},
            .nInputs = 3,
            .arithmetic = cfg->forwardMath,
            .mode = OUT_WRITE,
            .bfpAnchor = cfg->forwardMath.type == ARITH_BFP ? cfg->outputQ->qConfig : NULL,
            .ctx = &ctx,
        },
        out);
}

/* FLOAT32 and SYM hold the stats in the body across the whole call, frozen or grads-only too;
 * only SYM runs funnel ops under them (the two grad accumulates). */
size_t layerNormBackwardScratchBytes(layer_t *layer, tensor_t *const *in, uint8_t k, tensor_t *dy,
                                     tensor_t *const *dx, const uint8_t *dxMode) {
    (void)k;
    (void)dxMode;
    const layerNormConfig_t *cfg = layer->config->layerNorm;
    if (cfg->propLossMath.type != ARITH_BFP) {
        size_t G;
        size_t N;
        layerNormGroupSizes(in[0], cfg->numNormDims, &G, &N);
        if (G == 0 || N == 0) {
            return 0;
        }
        size_t ops = 0;
        if (cfg->propLossMath.type == ARITH_SYM_INT32 && !cfg->frozen) {
            ops = odtScratchMax(layerNormAccumulateBytes(cfg->gamma->grad, cfg->weightGradAccMode),
                                layerNormAccumulateBytes(cfg->beta->grad, cfg->biasGradAccMode));
        }
        return layerNormStatsBytes(G) + ops;
    }
    const bfpQConfig_t *anchor = cfg->propLossQ->qConfig;
    const layerNormOpCtx_t ctx = {.cfg = cfg, .scratch = NULL};
    size_t bytes = 0;
    if (!cfg->frozen) {
        bytes = odtScratchMax(executeOpDescScratchBytes(&layerNormGammaGradOp,
                                                        &(opBind_t){.inputs = {in[0], dy},
                                                                    .nInputs = 2,
                                                                    .arithmetic = cfg->propLossMath,
                                                                    .mode = cfg->weightGradAccMode,
                                                                    .bfpAnchor = anchor,
                                                                    .ctx = &ctx},
                                                        cfg->gamma->grad),
                              executeOpDescScratchBytes(&layerNormBetaGradOp,
                                                        &(opBind_t){.inputs = {dy},
                                                                    .nInputs = 1,
                                                                    .arithmetic = cfg->propLossMath,
                                                                    .mode = cfg->biasGradAccMode,
                                                                    .bfpAnchor = anchor,
                                                                    .ctx = &ctx},
                                                        cfg->beta->grad));
    }
    if (dx[0] != NULL) {
        bytes = odtScratchMax(
            bytes, executeOpDescScratchBytes(
                       &layerNormPropLossOp,
                       &(opBind_t){.inputs = {in[0], dy, getParamFromParameter(cfg->gamma)},
                                   .nInputs = 3,
                                   .arithmetic = cfg->propLossMath,
                                   .mode = OUT_WRITE,
                                   .bfpAnchor = anchor,
                                   .ctx = &ctx},
                       dx[0]));
    }
    return bytes;
}
