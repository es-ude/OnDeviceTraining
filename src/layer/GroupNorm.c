#define SOURCE_FILE "GROUPNORM"

#include <math.h> /* powf: one-time config-derived range constants only (orchestration);
                   * ldexpf: exact BFP mantissa*2^E dequant (no rounding) */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "GroupNorm.h"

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
#include "MinMax.h"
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

void initGroupNormConfig(groupNormConfig_t *cfg, parameter_t *gamma, parameter_t *beta,
                         size_t numGroups, size_t numChannels, float eps, quantization_t *forwardQ,
                         quantization_t *backwardQ) {
    cfg->gamma = gamma;
    cfg->beta = beta;
    cfg->numGroups = numGroups;
    cfg->numChannels = numChannels;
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

void groupNormValidateConfig(const groupNormConfig_t *cfg, const char *who) {
    if (cfg->numGroups == 0 || cfg->numChannels % cfg->numGroups != 0) {
        PRINT_ERROR("%s: numGroups (%zu) must be > 0 and divide numChannels (%zu)", who,
                    cfg->numGroups, cfg->numChannels);
        exit(1);
    }
    size_t gammaCount = calcNumberOfElementsByTensor(cfg->gamma->param);
    size_t betaCount = calcNumberOfElementsByTensor(cfg->beta->param);
    if (gammaCount != cfg->numChannels || betaCount != cfg->numChannels) {
        PRINT_ERROR("%s: numChannels (%zu) must match gamma (%zu) and beta (%zu)", who,
                    cfg->numChannels, gammaCount, betaCount);
        exit(1);
    }
    normValidateAffineCoherence(cfg->gamma, cfg->beta, cfg->forwardMath.type,
                                cfg->propLossMath.type, cfg->outputQ, cfg->propLossQ,
                                cfg->weightGradAccMode, cfg->biasGradAccMode, cfg->frozen, who);
}

/* Group geometry from a validated [B,C,T] input: cpg = C/G channels per group,
 * K = B*G blocks, N = cpg*T elements per block. */
static void groupNormGroupGeom(tensor_t *input, const groupNormConfig_t *cfg, size_t *K, size_t *N,
                               size_t *cpg, size_t *B, size_t *T) {
    *B = input->shape->dimensions[0];
    *T = input->shape->dimensions[2];
    *cpg = cfg->numChannels / cfg->numGroups;
    *K = *B * cfg->numGroups;
    *N = *cpg * *T;
}

/* All-blocks stats via the Reduce arithmetic module: fills mean[K] and
 * invSigma[K] (caller stack scratch, K = B*G) with one pass each of
 * meanOverTrailingAxes* + varianceBiasedOverTrailingAxes*, then invSigma[k] =
 * 1/sqrt(var[k]+eps). Variance is BIASED (÷N, NOT N-1); eps is INSIDE the sqrt.
 *
 * The reduction input is a stack [B,G,cpg,T] ALIAS view over t's data: the
 * rank-3/identity-order guard makes the physical layout logical row-major, so
 * splitting C into (G,cpg) is a pure relabeling of the same bytes and k=2
 * collapses (cpg,T) per (b,g) block. Reduce writes blocks row-major over the
 * leading [B,G] dims — the same k = b*G + g order the kernels iterate, so
 * mean[k]/invSigma[k] index the block the layer is processing.
 *
 * ONE helper for every dtype, forward AND backward, so the passes can never
 * desync on the stats definition. Callers MUST guarantee K > 0 && N > 0 (the
 * stats VLAs and Reduce's block loop are undefined at 0). */
static void groupNormAllGroupStats(tensor_t *t, const groupNormConfig_t *cfg, size_t B, size_t cpg,
                                   size_t T, size_t K, float eps, float *mean, float *invSigma) {
    size_t viewDims[4] = {B, cfg->numGroups, cpg, T};
    size_t viewOrder[4] = {0, 1, 2, 3};
    shape_t viewShape;
    setShape(&viewShape, viewDims, 4, viewOrder);
    tensor_t view;
    setTensorValues(&view, t->data, &viewShape, t->quantization, NULL);

    size_t statsDims[1] = {K};
    size_t statsOrder[1] = {0};
    shape_t statsShape;
    setShape(&statsShape, statsDims, 1, statsOrder);
    quantization_t statsQ;
    initFloat32Quantization(&statsQ);

    float var[K];
    tensor_t meanT;
    setTensorValues(&meanT, (uint8_t *)mean, &statsShape, &statsQ, NULL);
    tensor_t varT;
    setTensorValues(&varT, (uint8_t *)var, &statsShape, &statsQ, NULL);

    switch (t->quantization->type) {
    case SYM_INT32:
        meanOverTrailingAxesSymInt32(&view, 2, &meanT);
        varianceBiasedOverTrailingAxesSymInt32(&view, 2, &meanT, &varT);
        break;
    case BFP:
        /* The view ALIASES both t's data and t's quantization (setTensorValues
         * above), so the Reduce BFP arms fold on the operand's own grid. That
         * is sound here because the view only RELABELS dims: the layer's
         * rank-3/identity-order gate makes the storage layout row-major, and
         * the [B,G,cpg,T] split of C keeps that, so a view element's flat
         * index EQUALS its storage index and bfpGroupOf(qC, off) resolves the
         * exponent group the code was actually packed into. */
        meanOverTrailingAxesBfp(&view, 2, &meanT);
        varianceBiasedOverTrailingAxesBfp(&view, 2, &meanT, &varT);
        break;
    default: /* FLOAT32: the entry gates admit no other operand dtype */
        meanOverTrailingAxesFloat32(&view, 2, &meanT);
        varianceBiasedOverTrailingAxesFloat32(&view, 2, &meanT, &varT);
        break;
    }
    for (size_t k = 0; k < K; k++) {
        invSigma[k] = rsqrtFloat32(var[k], eps); /* eps INSIDE sqrt */
    }
}

static void groupNormForwardFloat(groupNormConfig_t *cfg, tensor_t *gamma, tensor_t *beta,
                                  tensor_t *input, tensor_t *output) {
    float *in = (float *)input->data;
    float *out = (float *)output->data;
    float *g = (float *)gamma->data;
    float *bt = (float *)beta->data;

    size_t K;
    size_t N;
    size_t cpg;
    size_t B;
    size_t T;
    groupNormGroupGeom(input, cfg, &K, &N, &cpg, &B, &T);
    if (K == 0 || N == 0) {
        return; /* nothing to normalize (empty group geometry) */
    }

    float mean[K];
    float invSigma[K];
    groupNormAllGroupStats(input, cfg, B, cpg, T, K, cfg->eps, mean, invSigma);

    size_t G = cfg->numGroups;
    for (size_t b = 0; b < B; b++) {
        for (size_t grp = 0; grp < G; grp++) {
            size_t k = b * G + grp;
            size_t base = (b * cfg->numChannels + grp * cpg) * T;
            for (size_t j = 0; j < N; j++) {
                /* Per-CHANNEL affine: c indexes gamma/beta[C], NOT the inner
                 * j (LayerNorm's per-element indexing) — channel of inner
                 * index j is g*cpg + j/T (j spans cpg channels × T steps). */
                size_t c = grp * cpg + j / T;
                size_t off = base + j;
                float nval = mulFloat32s(subFloat32s(in[off], mean[k]), invSigma[k]);
                out[off] = addFloat32s(mulFloat32s(g[c], nval), bt[c]);
            }
        }
    }
}

/* The affine product q*gamma_q (out[off]*gammaQ[c]) needs the int12 operand bound; the
 * mantissa-sum behind the stats is a value-sum the Reduce module bounds itself. */
static void groupNormRequireSymWidth(const tensor_t *t, const char *what) {
    symInt32QConfig_t *qc = t->quantization->qConfig;
    if (qc->qMaxBits > ODT_SYM_OPERAND_QMAXBITS) {
        PRINT_ERROR("GroupNorm SYM_INT32: %s qMaxBits (%u) exceeds operand contract (%u)", what,
                    (unsigned)qc->qMaxBits, (unsigned)ODT_SYM_OPERAND_QMAXBITS);
        exit(1);
    }
}

static void groupNormRequireSymWire(const tensor_t *t, const char *what) {
    if (t->quantization->type != SYM_INT32) {
        PRINT_ERROR("GroupNorm SYM_INT32 backward: %s must be SYM_INT32", what);
        exit(1);
    }
    groupNormRequireSymWidth(t, what);
}

/* Affine y = gamma*n + beta as a SEPARATE quantized elementwise stage, applied
 * in-place over the freshly written normalized mantissas (it destroys the
 * abs-max=qMax / var~1 invariants and has its own requantization + output
 * scale). Per-CHANNEL: gamma_c/beta_c are indexed by c = g*cpg + j/T (NOT
 * flat j, LayerNorm's per-element scheme) and broadcast over T and the batch.
 * Scale bookkeeping (as LayerNorm's):
 *   s_y    = s_norm * s_gamma                  (product idiom)
 *   seed_c = round(beta_q,c * s_beta / s_y)    (bias-rescale idiom — a raw
 *            beta_q add would silently drop beta under dynamic scales)
 *   y_q    = q * gamma_q,c + seed_c            (the product q*gamma_q <= qMax^2
 *            fits int32, but the rescaled seed is DATA-DEPENDENT and unbounded:
 *            rescaleIntoAccumulatorScale fails fast outside the safe envelope
 *            instead of casting an out-of-range float to int32 (UB); safe while
 *            |beta| <~ absmax_n * absmax_gamma.)
 * This writes a RAW, unrestored y_q (accumulator-range, same class as
 * Linear/Conv's matmul output) into the raw output's own scale field — the
 * executeOp OUT_WRITE epilogue (caller, groupNormForwardOps) restores width at
 * the producer via the SYM->SYM diagonal requant. */
static void groupNormAffineSymInt32(groupNormConfig_t *cfg, tensor_t *gamma, tensor_t *beta,
                                    tensor_t *output, float sNorm, rngStream_t *rs) {
    int32_t *out = (int32_t *)output->data;
    int32_t *gammaQ = (int32_t *)gamma->data;
    int32_t *betaQ = (int32_t *)beta->data;
    symInt32QConfig_t *outQC = output->quantization->qConfig;
    symInt32QConfig_t *gammaQC = gamma->quantization->qConfig;
    symInt32QConfig_t *betaQC = beta->quantization->qConfig;

    /* stored product of two stored scales: rounded once from the exact
     * mantissa product; the beta seeds below rescale onto this same value */
    const float sY = canonProductScale(sNorm, loadCanonScale(&gammaQC->scale), ODT_SCALE_NEAREST);

    size_t K;
    size_t N;
    size_t cpg;
    size_t B;
    size_t T;
    groupNormGroupGeom(output, cfg, &K, &N, &cpg, &B, &T);

    /* seed_c depends only on the channel, so it is computed once per channel. The
     * caller's K > 0 && N > 0 early-out guarantees C >= 1 for the VLA. */
    size_t C = cfg->numChannels;
    const float betaScale = loadCanonScale(&betaQC->scale);
    int32_t seed[C];
    for (size_t c = 0; c < C; c++) {
        seed[c] = rescaleIntoAccumulatorScale(betaQ[c], betaScale, sY, outQC->roundingMode, rs);
    }

    size_t G = cfg->numGroups;
    for (size_t b = 0; b < B; b++) {
        for (size_t grp = 0; grp < G; grp++) {
            size_t base = (b * cfg->numChannels + grp * cpg) * T;
            for (size_t j = 0; j < N; j++) {
                size_t c = grp * cpg + j / T;
                size_t off = base + j;
                out[off] = addInt32s(mulInt32s(out[off], gammaQ[c]), seed[c]);
            }
        }
    }
    storeCanonScale(&outQC->scale, sY);
}

/* SYM_INT32 forward (LayerNorm's scale-folding scheme):
 * pass 1: per-block float stats + GLOBAL absmax of the normalized values.
 *         Multi-block REQUIRES the per-block 1/sigma_k to hit the DATA — one
 *         per-tensor scale cannot encode K different sigmas; only the global
 *         stretch lives in the scale.
 * pass 2: normalize from the same stored stats, stretch by qMax/absmax,
 *         round-clamp. Stats come ONCE from the Reduce module into K-float
 *         stack scratch (groupNormAllGroupStats) and both passes read them.
 * Output scale s_norm = 1/stretch, then the affine stage folds in gamma/beta
 * and writes the (raw, unrestored) producer scale. gamma/beta are funnel
 * operands (inputs = {input, gamma, beta}), not read via cfg — cfg carries
 * only eps/numGroups/numChannels geometry. */
static void groupNormForwardSymInt32(groupNormConfig_t *cfg, tensor_t *gamma, tensor_t *beta,
                                     tensor_t *input, tensor_t *output, rngStream_t *rs) {
    groupNormRequireSymWidth(input, "input");
    groupNormRequireSymWidth(output, "output");
    groupNormRequireSymWidth(gamma, "gamma");
    groupNormRequireSymWidth(beta, "beta");

    symInt32QConfig_t *inQC = input->quantization->qConfig;
    symInt32QConfig_t *outQC = output->quantization->qConfig;
    int32_t *in = (int32_t *)input->data;
    int32_t *out = (int32_t *)output->data;
    float inScale = loadCanonScale(&inQC->scale);
    /* One-time range constants from the layer's static qMaxBits knob — powf,
     * the int decrement and the negation are ORCHESTRATION on config, not
     * runtime-data math; the -1 on the max is still routed through
     * subFloat32s (trivially wrappable). */
    const float qHalfRange = powf(2, (float)(outQC->qMaxBits - 1));
    const float qMax = subFloat32s(qHalfRange, 1.0f);
    const float qMin = -qHalfRange;

    size_t K;
    size_t N;
    size_t cpg;
    size_t B;
    size_t T;
    groupNormGroupGeom(input, cfg, &K, &N, &cpg, &B, &T);

    if (K == 0 || N == 0) {
        storeCanonScale(&outQC->scale, 1.0f); /* nothing to normalize; neutral scale */
        return;
    }

    /* Identity-order guard (groupNormCalcOutputShape, forward entry) makes
     * whole-tensor flat scans valid: total == B*C*T contiguous elements. */
    size_t total = K * N;

    /* Integer range pre-check: if every mantissa is identical (global int32 min
     * == max), every block's centered value is exactly zero in integer space.
     * A float absMax==0.0f check alone is fragile here: gcc's default
     * -ffp-contract=fast may fuse (float)in[off]*inScale - mean into an fma,
     * so the product is not rounded before the subtraction and the cancellation
     * x*s - mean is NOT guaranteed to be exactly 0 even when all mantissas are
     * equal. The integer check is portable and catches this common case. */
    int32_t intMin = in[0];
    int32_t intMax = intMin;
    bool allConstant = true;
    for (size_t i = 0; i < total; i++) {
        int32_t v = in[i];
        if (v < intMin) {
            intMin = v;
            allConstant = false;
        }
        if (v > intMax) {
            intMax = v;
            allConstant = false;
        }
    }

    /* Pass 1: global absmax of n = (x_q*s_x - mu)/sigma over all blocks.
     * Skipped when allConstant — absMax stays 0.0f, caught by the unified
     * guard below; stats are only materialized on this branch (mean/invSigma
     * are dead in the constant/zero-absmax branch). Recompute-over-store scan
     * via absFloat32/maxFloat32s — no stored buffer exists for the
     * buffer-based findAbsMaxFloat. */
    float mean[K];
    float invSigma[K];
    float absMax = 0.0f;
    size_t G = cfg->numGroups;
    if (!allConstant) {
        groupNormAllGroupStats(input, cfg, B, cpg, T, K, cfg->eps, mean, invSigma);
        for (size_t b = 0; b < B; b++) {
            for (size_t grp = 0; grp < G; grp++) {
                size_t k = b * G + grp;
                size_t base = (b * cfg->numChannels + grp * cpg) * T;
                for (size_t j = 0; j < N; j++) {
                    size_t off = base + j;
                    float n = mulFloat32s(
                        subFloat32s(mulFloat32s((float)in[off], inScale), mean[k]), invSigma[k]);
                    absMax = maxFloat32s(absMax, absFloat32(n));
                }
            }
        }
    }

    float sNorm;
    if (allConstant || absMax == 0.0f) {
        /* Constant input (integer fast-path) OR exact float cancellation
         * (blocks internally constant, products exactly representable):
         * emit all-zero mantissas with scale 1.0 — mirrors the absMax==0
         * idiom in convertFloatTensorToSymInt32Tensor. */
        sNorm = 1.0f;
        for (size_t i = 0; i < total; i++) {
            out[i] = 0;
        }
    } else {
        (void)symGridBoundsForDerivedScaleOrExit(outQC->qMaxBits, "groupNormForwardSymInt32");
        /* the canonical fitted grid first (CEIL); the stretch is its float
         * reciprocal, so the codes land on exactly that grid */
        sNorm = canonFitScale(absMax, qMax);
        float stretch = divFloat32s(1.0f, sNorm);

        /* Pass 2: normalize from the same stored stats, quantize. The n
         * expression is IDENTICAL to pass 1's absmax expression (and both are
         * scalar-op calls, so no -ffp-contract divergence between passes);
         * the clamp absorbs any residual boundary case. */
        for (size_t b = 0; b < B; b++) {
            for (size_t grp = 0; grp < G; grp++) {
                size_t k = b * G + grp;
                size_t base = (b * cfg->numChannels + grp * cpg) * T;
                for (size_t j = 0; j < N; j++) {
                    size_t off = base + j;
                    float n = mulFloat32s(
                        subFloat32s(mulFloat32s((float)in[off], inScale), mean[k]), invSigma[k]);
                    /* defensive integer clamp: exact SR never moves an exactly representable
                     * qMax/qMin; kept for inexact float grid bounds */
                    out[off] = clampInt32(roundByMode(clamp(mulFloat32s(n, stretch), qMin, qMax),
                                                      outQC->roundingMode, rs),
                                          (int32_t)qMin, (int32_t)qMax);
                }
            }
        }
    }

    groupNormAffineSymInt32(cfg, gamma, beta, output, sNorm, rs);
}

/* ARITH_BFP forward: BFP stats via the [B,G,cpg,T] alias view, per-channel float
 * affine into a FLOAT32 raw; OUT_WRITE packs the wire. The SYM path's
 * integer-affine/beta-seed bookkeeping has no BFP analog (a BFP scale is 2^E).
 * Operands arrive in the funnel's unpacked-BFP scratch form (borrowed or staged). */
static void groupNormForwardBfp(const groupNormConfig_t *cfg, tensor_t *gamma, tensor_t *beta,
                                tensor_t *input, tensor_t *rawOut) {
    size_t K;
    size_t N;
    size_t cpg;
    size_t B;
    size_t T;
    groupNormGroupGeom(input, cfg, &K, &N, &cpg, &B, &T);
    if (K == 0 || N == 0) {
        return;
    }
    const bfpQConfig_t *xQC = input->quantization->qConfig;
    const bfpQConfig_t *gQC = gamma->quantization->qConfig;
    const bfpQConfig_t *bQC = beta->quantization->qConfig;

    float mean[K];
    float invSigma[K];
    groupNormAllGroupStats(input, cfg, B, cpg, T, K, cfg->eps, mean, invSigma);

    const int32_t xBias = bfpExponentBias(xQC);
    const int32_t gBias = bfpExponentBias(gQC);
    const int32_t bBias = bfpExponentBias(bQC);
    int32_t const *xArr = (int32_t const *)input->data;
    int32_t const *gArr = (int32_t const *)gamma->data;
    int32_t const *bArr = (int32_t const *)beta->data;
    float *yArr = (float *)rawOut->data;
    /* Flat contiguous walk (identity order enforced by the layer's shape
     * gate): block k = (b, grp), base = (b*C + grp*cpg)*T, element
     * off = base + j, channel c = grp*cpg + j/T. cfg->numGroups is the LAYER's
     * channel-group count -- unrelated to any bfpQConfig_t's numGroups, which
     * is the exponent-block count and is only ever reached through
     * bfpGroupOf(). */
    for (size_t b = 0; b < B; b++) {
        for (size_t grp = 0; grp < cfg->numGroups; grp++) {
            size_t k = b * cfg->numGroups + grp;
            size_t base = (b * cfg->numChannels + grp * cpg) * T;
            for (size_t j = 0; j < N; j++) {
                size_t off = base + j;
                size_t c = grp * cpg + j / T;
                float x =
                    ldexpf((float)xArr[off], (int)xQC->exponents[bfpGroupOf(xQC, off)] - xBias);
                float nval = mulFloat32s(subFloat32s(x, mean[k]), invSigma[k]);
                float gv = ldexpf((float)gArr[c], (int)gQC->exponents[bfpGroupOf(gQC, c)] - gBias);
                float bv = ldexpf((float)bArr[c], (int)bQC->exponents[bfpGroupOf(bQC, c)] - bBias);
                yArr[off] = addFloat32s(mulFloat32s(gv, nval), bv);
            }
        }
    }
}

static void groupNormForwardKernelBfp(tensor_t **operands, size_t nOperands, tensor_t *rawOut,
                                      tensor_t *auxOut, const void *ctx, rngStream_t *rs) {
    (void)nOperands;
    (void)auxOut;
    const groupNormConfig_t *cfg = ctx;
    groupNormForwardBfp(cfg, operands[1], operands[2], operands[0], rawOut);
}

/* Funnel forward kernel adapters — operands {input, gamma, beta}; ctx =
 * cfg (eps/numGroups/numChannels geometry, not a tensor so it cannot travel
 * through the funnel's operand array). The SYM kernel emits a RAW, unrestored
 * producer scale: the OUT_WRITE epilogue (groupNormForwardOps) restores width
 * via the SYM->SYM diagonal requant, same as Linear/Conv1d's matmul-family
 * forwards. */
static void groupNormForwardKernelFloat(tensor_t **ops, size_t n, tensor_t *rawOut,
                                        tensor_t *auxOut, const void *ctx, rngStream_t *rs) {
    (void)n;
    (void)auxOut;
    groupNormForwardFloat((groupNormConfig_t *)ctx, ops[1], ops[2], ops[0], rawOut);
}
static void groupNormForwardKernelSym(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                                      const void *ctx, rngStream_t *rs) {
    (void)n;
    (void)auxOut;
    groupNormForwardSymInt32((groupNormConfig_t *)ctx, ops[1], ops[2], ops[0], rawOut, rs);
}

static const opDesc_t groupNormForwardOp = {
    .name = "GroupNorm forward",
    .arm = {[ARITH_FLOAT32] = {.fn = groupNormForwardKernelFloat},
            [ARITH_SYM_INT32] = {.fn = groupNormForwardKernelSym},
            [ARITH_BFP] = {.fn = groupNormForwardKernelBfp}},
    .stage = OP_STAGE_AT_ANCHOR,
};

/* OP(k) of each funnel op of this layer, for layerExecOpKey. Part of the
 * value contract: append, never renumber. */
enum {
    GROUPNORM_OP_FORWARD = 0,
    GROUPNORM_OP_GAMMA_GRAD = 1,
    GROUPNORM_OP_BETA_GRAD = 2,
    GROUPNORM_OP_PROP_LOSS = 3,
};

static void groupNormForwardOps(layer_t *layer, tensor_t *input, tensor_t *output,
                                const layerExec_t *exec) {
    rngKey_t opKey;
    groupNormConfig_t *cfg = layer->config->groupNorm;
    size_t outDims[3];
    size_t outOrder[3];
    shape_t outExpected = {.dimensions = outDims, .orderOfDimensions = outOrder};
    groupNormCalcOutputShape(layer, input->shape, &outExpected);
    layerRequireDenseWire(output, &outExpected, "GroupNorm forward", "output");

    const bfpQConfig_t *anchor = cfg->forwardMath.type == ARITH_BFP ? cfg->outputQ->qConfig : NULL;
    executeOpDesc(
        &groupNormForwardOp,
        &(opBind_t){
            .inputs = {input, getParamFromParameter(cfg->gamma), getParamFromParameter(cfg->beta)},
            .nInputs = 3,
            .arithmetic = cfg->forwardMath,
            .mode = OUT_WRITE,
            .bfpAnchor = anchor,
            .ctx = cfg,
            .key = layerExecOpKey(exec, RNG_TAG_FORWARD, GROUPNORM_OP_FORWARD, &opKey),
            .scratch = layerExecScratch(exec),
        },
        output);
}

void groupNormForward(layer_t *layer, tensor_t *input, tensor_t *output, const layerExec_t *exec) {
    groupNormForwardOps(layer, input, output, exec);
}

static void groupNormBackwardFloat(groupNormConfig_t *cfg, tensor_t *forwardInput, tensor_t *loss,
                                   tensor_t *propLoss) {
    float *x = (float *)forwardInput->data;
    float *dy = (float *)loss->data;
    /* propLoss == NULL is a grads-only call: the dx scatter below is skipped. */
    float *dx = (propLoss != NULL) ? (float *)propLoss->data : NULL;
    float *gamma = (float *)cfg->gamma->param->data;
    const bool frozen = cfg->frozen;
    /* A frozen layer has no grad tensors. */
    float *dgamma = frozen ? NULL : (float *)cfg->gamma->grad->data; /* accumulated += */
    float *dbeta = frozen ? NULL : (float *)cfg->beta->grad->data;   /* accumulated += */

    size_t K;
    size_t N;
    size_t cpg;
    size_t B;
    size_t T;
    groupNormGroupGeom(forwardInput, cfg, &K, &N, &cpg, &B, &T);
    if (K == 0 || N == 0) {
        return; /* empty group geometry: no grad increments, nothing to scatter */
    }

    /* Stats recomputed from forwardInput (no cache) through the SAME shared
     * Reduce helper the forward uses, so backward can never desync on the
     * stats definition; mean[k]/invSigma[k] feed both the grad pass and the
     * dx scatter. */
    float mean[K];
    float invSigma[K];
    groupNormAllGroupStats(forwardInput, cfg, B, cpg, T, K, cfg->eps, mean, invSigma);

    size_t G = cfg->numGroups;
    size_t C = cfg->numChannels;
    /* dgamma/dbeta per CHANNEL, summed over batch and spatial steps: one
     * pairwise sum per channel, so the channel pass runs before the block passes. */
    for (size_t c = 0; !frozen && c < C; c++) {
        size_t grp = c / cpg;
        pairwiseSumFloat32_t accDb;
        pairwiseSumFloat32_t accDg;
        pairwiseSumInitFloat32(&accDb);
        pairwiseSumInitFloat32(&accDg);
        for (size_t b = 0; b < B; b++) {
            size_t k = b * G + grp;
            size_t base = (b * C + c) * T;
            for (size_t t = 0; t < T; t++) {
                float nval = mulFloat32s(subFloat32s(x[base + t], mean[k]), invSigma[k]);
                pairwiseSumAddFloat32(&accDb, dy[base + t]);
                pairwiseSumAddFloat32(&accDg, mulFloat32s(dy[base + t], nval));
            }
        }
        dbeta[c] = addFloat32s(dbeta[c], pairwiseSumResultFloat32(&accDb));
        dgamma[c] = addFloat32s(dgamma[c], pairwiseSumResultFloat32(&accDg));
    }

    for (size_t b = 0; b < B; b++) {
        for (size_t grp = 0; grp < G; grp++) {
            size_t k = b * G + grp;
            size_t base = (b * C + grp * cpg) * T;

            /* Pass over the block: the two block reductions meanDn, meanDnN. */
            pairwiseSumFloat32_t accDn;
            pairwiseSumFloat32_t accDnN;
            pairwiseSumInitFloat32(&accDn);
            pairwiseSumInitFloat32(&accDnN);
            for (size_t j = 0; j < N; j++) {
                size_t c = grp * cpg + j / T;
                size_t off = base + j;
                float nval = mulFloat32s(subFloat32s(x[off], mean[k]), invSigma[k]);
                float dn = mulFloat32s(dy[off], gamma[c]);
                pairwiseSumAddFloat32(&accDn, dn);
                pairwiseSumAddFloat32(&accDnN, mulFloat32s(dn, nval));
            }
            float meanDn = divFloat32s(pairwiseSumResultFloat32(&accDn), (float)N);
            float meanDnN = divFloat32s(pairwiseSumResultFloat32(&accDnN), (float)N);

            /* dx overwrites the same physical offset its x came from. */
            if (dx != NULL) {
                for (size_t j = 0; j < N; j++) {
                    size_t c = grp * cpg + j / T;
                    size_t off = base + j;
                    float nval = mulFloat32s(subFloat32s(x[off], mean[k]), invSigma[k]);
                    float dn = mulFloat32s(dy[off], gamma[c]);
                    dx[off] = mulFloat32s(invSigma[k], subFloat32s(subFloat32s(dn, meanDn),
                                                                   mulFloat32s(nval, meanDnN)));
                }
            }
        }
    }
}

/* SYM_INT32 backward (LayerNorm's scheme with per-channel grads).
 * mu/sigma are computed ONCE from forwardInput through groupNormAllGroupStats
 * — the SAME shared Reduce helper the forward uses, so backward can never
 * desync from the forward definition — into K-float stack scratch that both
 * passes read. dy and gamma are dequantized per element via their own scales
 * (float math; dy/gamma mantissas are never integer-summed — only
 * forwardInput is subject to the int32 mantissa-sum bound).
 * pass A: per-CHANNEL grad increments (dgammaInc/dbetaInc[C], summed over
 *         batch, in-group channels and T) + global |dx| absmax
 *         (recompute-over-store via absFloat32/maxFloat32s — no stored
 *         buffer exists for the buffer-based findAbsMaxFloat).
 * The increments then funnel through executeOpIdentityKernel under
 * weightGradAccMode/biasGradAccMode into the grad tensors (any storage dtype).
 * pass B: recompute dx from the same stored stats and quantize into propLoss
 *         via the convertFloatTensorToSymInt32Tensor idiom (scale =
 *         absmax/qMax, round-clamp; absmax==0 -> zeros, scale 1.0). The
 *         propLoss scale is data-dependent and REFRESHED ON EVERY CALL. */
static void groupNormBackwardSymInt32(groupNormConfig_t *cfg, tensor_t *forwardInput,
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

    size_t K;
    size_t N;
    size_t cpg;
    size_t B;
    size_t T;
    groupNormGroupGeom(forwardInput, cfg, &K, &N, &cpg, &B, &T);
    if (K == 0 || N == 0) {
        if (propLoss != NULL) {
            storeCanonScale(&plQC->scale, 1.0f); /* nothing to do; neutral scale */
        }
        return;
    }

    size_t C = cfg->numChannels;
    float dgammaInc[C]; /* per-CHANNEL (length C, NOT N): summed over b, in- */
    float dbetaInc[C];  /* group channel position and t before the funnel add */
    for (size_t c = 0; c < C; c++) {
        dgammaInc[c] = 0.0f;
        dbetaInc[c] = 0.0f;
    }

    float mean[K];
    float invSigma[K];
    groupNormAllGroupStats(forwardInput, cfg, B, cpg, T, K, cfg->eps, mean, invSigma);

    size_t G = cfg->numGroups;
    float absMax = 0.0f;
    /* Pass A: grad increments (SUM into the per-channel scratch) + global
     * |dx| absmax. */
    for (size_t b = 0; b < B; b++) {
        for (size_t grp = 0; grp < G; grp++) {
            size_t k = b * G + grp;
            size_t base = (b * C + grp * cpg) * T;
            float meanDn = 0.0f;
            float meanDnN = 0.0f;
            for (size_t j = 0; j < N; j++) {
                size_t c = grp * cpg + j / T;
                size_t off = base + j;
                float nval = mulFloat32s(subFloat32s(mulFloat32s((float)xq[off], inScale), mean[k]),
                                         invSigma[k]);
                float dyv = mulFloat32s((float)dyq[off], dyScale);
                dbetaInc[c] = addFloat32s(dbetaInc[c], dyv);
                dgammaInc[c] = addFloat32s(dgammaInc[c], mulFloat32s(dyv, nval));
                float dn = mulFloat32s(dyv, mulFloat32s((float)gammaQ[c], gammaScale));
                meanDn = addFloat32s(meanDn, dn);
                meanDnN = addFloat32s(meanDnN, mulFloat32s(dn, nval));
            }
            meanDn = divFloat32s(meanDn, (float)N);
            meanDnN = divFloat32s(meanDnN, (float)N);
            for (size_t j = 0; j < N; j++) {
                size_t c = grp * cpg + j / T;
                size_t off = base + j;
                float nval = mulFloat32s(subFloat32s(mulFloat32s((float)xq[off], inScale), mean[k]),
                                         invSigma[k]);
                float dn = mulFloat32s(mulFloat32s((float)dyq[off], dyScale),
                                       mulFloat32s((float)gammaQ[c], gammaScale));
                float a = absFloat32(mulFloat32s(
                    invSigma[k], subFloat32s(subFloat32s(dn, meanDn), mulFloat32s(nval, meanDnN))));
                absMax = maxFloat32s(absMax, a);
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
                .key = layerExecOpKey(exec, RNG_TAG_BACKWARD, GROUPNORM_OP_GAMMA_GRAD, &opKey),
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
                .key = layerExecOpKey(exec, RNG_TAG_BACKWARD, GROUPNORM_OP_BETA_GRAD, &opKey),
                .scratch = layerExecScratch(exec),
            },
            cfg->beta->grad);
    }

    /* dx requant: convertFloatTensorToSymInt32Tensor idiom (whole-tensor
     * absmax -> scale -> round-clamp). NO integer dy==0 pre-check is needed
     * (unlike the forward's constant-input case): the only realistic
     * absmax==0 source is dy == 0, and zero PROPAGATES exactly through
     * products and sums — the float check is reliable here.
     * propLoss == NULL (grads-only call) skips pass B. */
    if (propLoss != NULL) {
        rngStream_t dxStorage;
        rngStream_t *dxStream =
            layerExecPurposeStream(exec, RNG_TAG_BACKWARD, RNG_TAG_NORM_DX, &dxStorage);
        /* One-time config-derived range constants — orchestration (see forward). */
        const float qHalfRange = powf(2, (float)(plQC->qMaxBits - 1));
        const float qMax = subFloat32s(qHalfRange, 1.0f);
        const float qMin = -qHalfRange;

        if (absMax == 0.0f) {
            size_t total = K * N;
            for (size_t i = 0; i < total; i++) {
                dxq[i] = 0;
            }
            storeCanonScale(&plQC->scale, 1.0f);
            return;
        }

        (void)symGridBoundsForDerivedScaleOrExit(plQC->qMaxBits, "groupNormBackwardSymInt32");
        const float dxScale = canonFitScale(absMax, qMax);
        /* Pass B: recompute dx from the stored stats and quantize. The dx
         * expression is IDENTICAL to pass A's absmax expression (all
         * scalar-op calls, no contraction divergence); the clamp absorbs
         * any residual boundary case. The propLoss scale is data-dependent
         * and REFRESHED ON EVERY CALL — a stale scale silently corrupts the
         * downstream layer. */
        for (size_t b = 0; b < B; b++) {
            for (size_t grp = 0; grp < G; grp++) {
                size_t k = b * G + grp;
                size_t base = (b * C + grp * cpg) * T;
                float meanDn = 0.0f;
                float meanDnN = 0.0f;
                for (size_t j = 0; j < N; j++) {
                    size_t c = grp * cpg + j / T;
                    size_t off = base + j;
                    float nval = mulFloat32s(
                        subFloat32s(mulFloat32s((float)xq[off], inScale), mean[k]), invSigma[k]);
                    float dyv = mulFloat32s((float)dyq[off], dyScale);
                    float dn = mulFloat32s(dyv, mulFloat32s((float)gammaQ[c], gammaScale));
                    meanDn = addFloat32s(meanDn, dn);
                    meanDnN = addFloat32s(meanDnN, mulFloat32s(dn, nval));
                }
                meanDn = divFloat32s(meanDn, (float)N);
                meanDnN = divFloat32s(meanDnN, (float)N);
                for (size_t j = 0; j < N; j++) {
                    size_t c = grp * cpg + j / T;
                    size_t off = base + j;
                    float nval = mulFloat32s(
                        subFloat32s(mulFloat32s((float)xq[off], inScale), mean[k]), invSigma[k]);
                    float dn = mulFloat32s(mulFloat32s((float)dyq[off], dyScale),
                                           mulFloat32s((float)gammaQ[c], gammaScale));
                    float dxv = mulFloat32s(invSigma[k], subFloat32s(subFloat32s(dn, meanDn),
                                                                     mulFloat32s(nval, meanDnN)));
                    /* defensive integer clamp: exact SR never moves an exactly representable
                     * qMax/qMin; kept for inexact float grid bounds */
                    dxq[off] = clampInt32(roundByMode(clamp(divFloat32s(dxv, dxScale), qMin, qMax),
                                                      plQC->roundingMode, dxStream),
                                          (int32_t)qMin, (int32_t)qMax);
                }
            }
        }
        storeCanonScale(&plQC->scale, dxScale);
    }
}

/* dbeta_c = sum over (b, t) of dy[b,c,t]: a pure mantissa VALUE-sum. Within
 * one (b,c) row the T elements are storage-contiguous -- real same-exponent
 * segments, so the int32 segment-fold does actual work here (unlike
 * LayerNorm's strided dbeta). Raw is [C] FLOAT32 and memset here: the funnel's
 * raw is uninitialized scratch. */
static void groupNormCalcBetaGradsBfp(const groupNormConfig_t *cfg, tensor_t *loss,
                                      tensor_t *rawOut) {
    size_t K;
    size_t N;
    size_t cpg;
    size_t B;
    size_t T;
    groupNormGroupGeom(loss, cfg, &K, &N, &cpg, &B, &T);
    float *out = (float *)rawOut->data;
    memset(out, 0, cfg->numChannels * sizeof(float));
    if (K == 0 || N == 0) {
        return;
    }
    const bfpQConfig_t *dyQC = loss->quantization->qConfig;
    bfpValidateSumHeadroom(dyQC, B * T, "GroupNorm dbeta BFP");
    const int32_t dyBias = bfpExponentBias(dyQC);
    int32_t const *dyArr = (int32_t const *)loss->data;
    for (size_t c = 0; c < cfg->numChannels; c++) {
        float acc = 0.0f;
        int32_t partial = 0;
        size_t currentGroup = 0;
        bool haveSeg = false;
        for (size_t b = 0; b < B; b++) {
            for (size_t t = 0; t < T; t++) {
                size_t off = (b * cfg->numChannels + c) * T + t;
                size_t grp = bfpGroupOf(dyQC, off);
                if (!haveSeg) {
                    currentGroup = grp;
                    haveSeg = true;
                } else if (grp != currentGroup) {
                    acc = addFloat32s(
                        acc, ldexpf((float)partial, (int)dyQC->exponents[currentGroup] - dyBias));
                    partial = 0;
                    currentGroup = grp;
                }
                partial = addInt32s(partial, dyArr[off]);
            }
        }
        if (haveSeg) {
            acc = addFloat32s(acc,
                              ldexpf((float)partial, (int)dyQC->exponents[currentGroup] - dyBias));
        }
        out[c] = acc;
    }
}

/* dgamma_c = sum over (b, t) of dy[b,c,t] * n[b,c,t]. n is float, so the
 * accumulation is per-element float32 (no int32 partial for a mixed
 * mantissa-x-float product). The dgamma and dx ops each recompute the stats. */
static void groupNormCalcGammaGradsBfp(const groupNormConfig_t *cfg, tensor_t *forwardInput,
                                       tensor_t *loss, tensor_t *rawOut) {
    size_t K;
    size_t N;
    size_t cpg;
    size_t B;
    size_t T;
    groupNormGroupGeom(forwardInput, cfg, &K, &N, &cpg, &B, &T);
    float *out = (float *)rawOut->data;
    memset(out, 0, cfg->numChannels * sizeof(float));
    if (K == 0 || N == 0) {
        return;
    }
    const bfpQConfig_t *xQC = forwardInput->quantization->qConfig;
    const bfpQConfig_t *dyQC = loss->quantization->qConfig;

    float mean[K];
    float invSigma[K];
    groupNormAllGroupStats(forwardInput, cfg, B, cpg, T, K, cfg->eps, mean, invSigma);

    const int32_t xBias = bfpExponentBias(xQC);
    const int32_t dyBias = bfpExponentBias(dyQC);
    int32_t const *xArr = (int32_t const *)forwardInput->data;
    int32_t const *dyArr = (int32_t const *)loss->data;
    for (size_t b = 0; b < B; b++) {
        for (size_t grp = 0; grp < cfg->numGroups; grp++) {
            size_t k = b * cfg->numGroups + grp;
            size_t base = (b * cfg->numChannels + grp * cpg) * T;
            for (size_t j = 0; j < N; j++) {
                size_t off = base + j;
                size_t c = grp * cpg + j / T;
                float x =
                    ldexpf((float)xArr[off], (int)xQC->exponents[bfpGroupOf(xQC, off)] - xBias);
                float nval = mulFloat32s(subFloat32s(x, mean[k]), invSigma[k]);
                float dy =
                    ldexpf((float)dyArr[off], (int)dyQC->exponents[bfpGroupOf(dyQC, off)] - dyBias);
                out[c] = addFloat32s(out[c], mulFloat32s(dy, nval));
            }
        }
    }
}

/* dx = invSigma * (dn - meanDn - n*meanDnN) with dn = dy * gamma_c, all in
 * the FLOAT32 raw from exact dequants; OUT_WRITE packs the propLoss wire.
 * Every element is written -- no memset. */
static void groupNormCalcPropLossBfp(const groupNormConfig_t *cfg, tensor_t *forwardInput,
                                     tensor_t *loss, tensor_t *gamma, tensor_t *rawOut) {
    size_t K;
    size_t N;
    size_t cpg;
    size_t B;
    size_t T;
    groupNormGroupGeom(forwardInput, cfg, &K, &N, &cpg, &B, &T);
    if (K == 0 || N == 0) {
        return;
    }
    const bfpQConfig_t *xQC = forwardInput->quantization->qConfig;
    const bfpQConfig_t *dyQC = loss->quantization->qConfig;
    const bfpQConfig_t *gQC = gamma->quantization->qConfig;

    float mean[K];
    float invSigma[K];
    groupNormAllGroupStats(forwardInput, cfg, B, cpg, T, K, cfg->eps, mean, invSigma);

    const int32_t xBias = bfpExponentBias(xQC);
    const int32_t dyBias = bfpExponentBias(dyQC);
    const int32_t gBias = bfpExponentBias(gQC);
    int32_t const *xArr = (int32_t const *)forwardInput->data;
    int32_t const *dyArr = (int32_t const *)loss->data;
    int32_t const *gArr = (int32_t const *)gamma->data;
    float *dxArr = (float *)rawOut->data;
    for (size_t b = 0; b < B; b++) {
        for (size_t grp = 0; grp < cfg->numGroups; grp++) {
            size_t k = b * cfg->numGroups + grp;
            size_t base = (b * cfg->numChannels + grp * cpg) * T;
            float sumDn = 0.0f;
            float sumDnN = 0.0f;
            for (size_t j = 0; j < N; j++) {
                size_t off = base + j;
                size_t c = grp * cpg + j / T;
                float x =
                    ldexpf((float)xArr[off], (int)xQC->exponents[bfpGroupOf(xQC, off)] - xBias);
                float nval = mulFloat32s(subFloat32s(x, mean[k]), invSigma[k]);
                float dy =
                    ldexpf((float)dyArr[off], (int)dyQC->exponents[bfpGroupOf(dyQC, off)] - dyBias);
                float gv = ldexpf((float)gArr[c], (int)gQC->exponents[bfpGroupOf(gQC, c)] - gBias);
                float dn = mulFloat32s(dy, gv);
                sumDn = addFloat32s(sumDn, dn);
                sumDnN = addFloat32s(sumDnN, mulFloat32s(dn, nval));
            }
            float meanDn = divFloat32s(sumDn, (float)N);
            float meanDnN = divFloat32s(sumDnN, (float)N);
            for (size_t j = 0; j < N; j++) {
                size_t off = base + j;
                size_t c = grp * cpg + j / T;
                float x =
                    ldexpf((float)xArr[off], (int)xQC->exponents[bfpGroupOf(xQC, off)] - xBias);
                float nval = mulFloat32s(subFloat32s(x, mean[k]), invSigma[k]);
                float dy =
                    ldexpf((float)dyArr[off], (int)dyQC->exponents[bfpGroupOf(dyQC, off)] - dyBias);
                float gv = ldexpf((float)gArr[c], (int)gQC->exponents[bfpGroupOf(gQC, c)] - gBias);
                float dn = mulFloat32s(dy, gv);
                dxArr[off] = mulFloat32s(
                    invSigma[k], subFloat32s(subFloat32s(dn, meanDn), mulFloat32s(nval, meanDnN)));
            }
        }
    }
}

/* Funnel backward kernel adapters for the ARITH_BFP arm -- dgamma
 * {forwardInput, loss}, dbeta {loss}, dx {forwardInput, loss, gamma}. */
static void groupNormDgammaKernelBfp(tensor_t **operands, size_t nOperands, tensor_t *rawOut,
                                     tensor_t *auxOut, const void *ctx, rngStream_t *rs) {
    (void)nOperands;
    (void)auxOut;
    const groupNormConfig_t *cfg = ctx;
    groupNormCalcGammaGradsBfp(cfg, operands[0], operands[1], rawOut);
}
static void groupNormDbetaKernelBfp(tensor_t **operands, size_t nOperands, tensor_t *rawOut,
                                    tensor_t *auxOut, const void *ctx, rngStream_t *rs) {
    (void)nOperands;
    (void)auxOut;
    const groupNormConfig_t *cfg = ctx;
    groupNormCalcBetaGradsBfp(cfg, operands[0], rawOut);
}
static void groupNormDxKernelBfp(tensor_t **operands, size_t nOperands, tensor_t *rawOut,
                                 tensor_t *auxOut, const void *ctx, rngStream_t *rs) {
    (void)nOperands;
    (void)auxOut;
    const groupNormConfig_t *cfg = ctx;
    groupNormCalcPropLossBfp(cfg, operands[0], operands[1], operands[2], rawOut);
}

static const opDesc_t groupNormGammaGradOp = {
    .name = "GroupNorm backward (gammaGrad)",
    .arm = {[ARITH_BFP] = {.fn = groupNormDgammaKernelBfp}},
    .stage = OP_STAGE_AT_ANCHOR,
};
static const opDesc_t groupNormBetaGradOp = {
    .name = "GroupNorm backward (betaGrad)",
    .arm = {[ARITH_BFP] = {.fn = groupNormDbetaKernelBfp}},
    .stage = OP_STAGE_AT_ANCHOR,
};
static const opDesc_t groupNormPropLossOp = {
    .name = "GroupNorm backward (propLoss)",
    .arm = {[ARITH_BFP] = {.fn = groupNormDxKernelBfp}},
    .stage = OP_STAGE_AT_ANCHOR,
};

void groupNormBackward(layer_t *layer, tensor_t *forwardInput, tensor_t *loss, tensor_t *propLoss,
                       const layerExec_t *exec) {
    rngKey_t opKey;
    groupNormConfig_t *cfg = layer->config->groupNorm;
    size_t wireDims[3];
    size_t wireOrder[3];
    shape_t wireExpected = {.dimensions = wireDims, .orderOfDimensions = wireOrder};
    groupNormCalcOutputShape(layer, forwardInput->shape, &wireExpected);
    layerRequireDenseWire(loss, &wireExpected, "GroupNorm backward", "loss");
    if (propLoss != NULL) {
        layerRequireDenseWire(propLoss, &wireExpected, "GroupNorm backward", "propLoss");
    }
    switch (cfg->propLossMath.type) {
    case ARITH_FLOAT32:
        /* The FLOAT32 backward raw-casts its operands; SYM forward + FLOAT32 backward is the
         * inference-only profile and lands here. */
        if (forwardInput->quantization->type != FLOAT32 || loss->quantization->type != FLOAT32 ||
            cfg->gamma->param->quantization->type != FLOAT32) {
            PRINT_ERROR("GroupNorm backward: FLOAT32 backward requires FLOAT32 tensors "
                        "(SYM_INT32 forwardMath + FLOAT32 backwardMath is inference-only; "
                        "use SYM_INT32 backwardMath to train)");
            exit(1);
        }
        if (propLoss != NULL && propLoss->quantization->type != FLOAT32) {
            PRINT_ERROR("GroupNorm backward: FLOAT32 backward writes propLoss (dx) via a raw "
                        "float* cast -- got propLoss dtype %d",
                        (int)propLoss->quantization->type);
            exit(1);
        }
        groupNormBackwardFloat(cfg, forwardInput, loss, propLoss);
        break;
    case ARITH_SYM_INT32:
        /* The SYM_INT32 backward raw-casts its runtime wires to int32 mantissas. */
        groupNormRequireSymWire(forwardInput, "forwardInput");
        groupNormRequireSymWire(loss, "loss");
        if (propLoss != NULL) {
            groupNormRequireSymWire(propLoss, "propLoss");
        }
        groupNormRequireSymWire(cfg->gamma->param, "gamma");
        groupNormBackwardSymInt32(cfg, forwardInput, loss, propLoss, exec);
        break;
    case ARITH_BFP: {
        /* propLossQ anchors ALL THREE backward ops' staging, even when
         * the propLoss TENSOR is NULL (the grad ops still stage at it). */
        const bfpQConfig_t *anchor = cfg->propLossQ->qConfig;
        tensor_t *gammaT = getParamFromParameter(cfg->gamma);
        if (!cfg->frozen) {
            executeOpDesc(&groupNormGammaGradOp,
                          &(opBind_t){.inputs = {forwardInput, loss},
                                      .nInputs = 2,
                                      .arithmetic = cfg->propLossMath,
                                      .mode = cfg->weightGradAccMode,
                                      .bfpAnchor = anchor,
                                      .ctx = cfg,
                                      .key = layerExecOpKey(exec, RNG_TAG_BACKWARD,
                                                            GROUPNORM_OP_GAMMA_GRAD, &opKey),
                                      .scratch = layerExecScratch(exec)},
                          cfg->gamma->grad);
            executeOpDesc(&groupNormBetaGradOp,
                          &(opBind_t){.inputs = {loss},
                                      .nInputs = 1,
                                      .arithmetic = cfg->propLossMath,
                                      .mode = cfg->biasGradAccMode,
                                      .bfpAnchor = anchor,
                                      .ctx = cfg,
                                      .key = layerExecOpKey(exec, RNG_TAG_BACKWARD,
                                                            GROUPNORM_OP_BETA_GRAD, &opKey),
                                      .scratch = layerExecScratch(exec)},
                          cfg->beta->grad);
        }
        if (propLoss != NULL) {
            executeOpDesc(&groupNormPropLossOp,
                          &(opBind_t){.inputs = {forwardInput, loss, gammaT},
                                      .nInputs = 3,
                                      .arithmetic = cfg->propLossMath,
                                      .mode = OUT_WRITE,
                                      .bfpAnchor = anchor,
                                      .ctx = cfg,
                                      .key = layerExecOpKey(exec, RNG_TAG_BACKWARD,
                                                            GROUPNORM_OP_PROP_LOSS, &opKey),
                                      .scratch = layerExecScratch(exec)},
                          propLoss);
        }
        break;
    }
    }
}

/* Identity order makes element (b,c,t) sit at ((b*C)+c)*T + t, which every flat offset and
 * the [B,G,cpg,T] alias view rely on; the channel match keeps gamma/beta and their grads in
 * bounds. */
void groupNormCalcOutputShape(layer_t *layer, shape_t *inputShape, shape_t *outputShape) {
    const groupNormConfig_t *cfg = layer->config->groupNorm;
    if (inputShape->numberOfDimensions != 3) {
        PRINT_ERROR("GroupNorm: input must be rank-3 [B,C,T] (got rank %zu)",
                    inputShape->numberOfDimensions);
        exit(1);
    }
    for (size_t d = 0; d < 3; d++) {
        if (inputShape->orderOfDimensions[d] != d) {
            PRINT_ERROR("GroupNorm: input must be identity-order (dim %zu is order %zu)", d,
                        inputShape->orderOfDimensions[d]);
            exit(1);
        }
    }
    if (inputShape->dimensions[1] != cfg->numChannels) {
        PRINT_ERROR("GroupNorm: input channel dim is %zu but numChannels is %zu",
                    inputShape->dimensions[1], cfg->numChannels);
        exit(1);
    }
    memcpy(outputShape->dimensions, inputShape->dimensions, 3 * sizeof(size_t));
    setOrderOfDimsForNewTensor(3, outputShape->orderOfDimensions);
    outputShape->numberOfDimensions = 3;
}

/* The bytes of the SYM arm's accumulate of one FLOAT32 grad increment into grad. The increment
 * header carries no data: sizing reads shapes and dtypes only. */
static size_t groupNormAccumulateBytes(tensor_t *grad, outputMode_t mode) {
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

/* The stats live on the stack, O(B * groups): only the funnel ops take from a region. ctx is
 * the walk's (the config); no arm reads it through a kernelScratch. */
size_t groupNormForwardScratchBytes(layer_t *layer, tensor_t *const *in, uint8_t k, tensor_t *out) {
    (void)k;
    const groupNormConfig_t *cfg = layer->config->groupNorm;
    return executeOpDescScratchBytes(
        &groupNormForwardOp,
        &(opBind_t){
            .inputs = {in[0], getParamFromParameter(cfg->gamma), getParamFromParameter(cfg->beta)},
            .nInputs = 3,
            .arithmetic = cfg->forwardMath,
            .mode = OUT_WRITE,
            .bfpAnchor = cfg->forwardMath.type == ARITH_BFP ? cfg->outputQ->qConfig : NULL,
            .ctx = cfg,
        },
        out);
}

/* FLOAT32 runs no funnel op; SYM accumulates the two grads; BFP runs up to three ops. */
size_t groupNormBackwardScratchBytes(layer_t *layer, tensor_t *const *in, uint8_t k, tensor_t *dy,
                                     tensor_t *const *dx, const uint8_t *dxMode) {
    (void)k;
    (void)dxMode;
    const groupNormConfig_t *cfg = layer->config->groupNorm;
    switch (cfg->propLossMath.type) {
    case ARITH_FLOAT32:
        return 0;
    case ARITH_SYM_INT32: {
        size_t K;
        size_t N;
        size_t cpg;
        size_t B;
        size_t T;
        groupNormGroupGeom(in[0], cfg, &K, &N, &cpg, &B, &T);
        if (K == 0 || N == 0 || cfg->frozen) {
            return 0;
        }
        return odtScratchMax(groupNormAccumulateBytes(cfg->gamma->grad, cfg->weightGradAccMode),
                             groupNormAccumulateBytes(cfg->beta->grad, cfg->biasGradAccMode));
    }
    default:
        break;
    }
    const bfpQConfig_t *anchor = cfg->propLossQ->qConfig;
    size_t bytes = 0;
    if (!cfg->frozen) {
        bytes = odtScratchMax(executeOpDescScratchBytes(&groupNormGammaGradOp,
                                                        &(opBind_t){.inputs = {in[0], dy},
                                                                    .nInputs = 2,
                                                                    .arithmetic = cfg->propLossMath,
                                                                    .mode = cfg->weightGradAccMode,
                                                                    .bfpAnchor = anchor,
                                                                    .ctx = cfg},
                                                        cfg->gamma->grad),
                              executeOpDescScratchBytes(&groupNormBetaGradOp,
                                                        &(opBind_t){.inputs = {dy},
                                                                    .nInputs = 1,
                                                                    .arithmetic = cfg->propLossMath,
                                                                    .mode = cfg->biasGradAccMode,
                                                                    .bfpAnchor = anchor,
                                                                    .ctx = cfg},
                                                        cfg->beta->grad));
    }
    if (dx[0] != NULL) {
        bytes = odtScratchMax(
            bytes, executeOpDescScratchBytes(
                       &groupNormPropLossOp,
                       &(opBind_t){.inputs = {in[0], dy, getParamFromParameter(cfg->gamma)},
                                   .nInputs = 3,
                                   .arithmetic = cfg->propLossMath,
                                   .mode = OUT_WRITE,
                                   .bfpAnchor = anchor,
                                   .ctx = cfg},
                       dx[0]));
    }
    return bytes;
}
