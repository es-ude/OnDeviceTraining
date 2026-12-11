#define SOURCE_FILE "ADD_LAYER"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "AddLayer.h"
#include "BfpKernelSupport.h"
#include "Common.h"
#include "DyadicScale.h"
#include "ExecuteOp.h"
#include "Layer.h"
#include "LayerExec.h"
#include "Quantization.h"
#include "Scratch.h"
#include "SymGroupFold.h"

/* OP(k) of each funnel op of this layer, for layerExecOpKey. Part of the
 * value contract: append, never renumber. */
enum {
    ADD_OP_FORWARD = 0,
    ADD_OP_DX = 1,
};

static bool isAddMath(arithmeticType_t t) {
    return t == ARITH_FLOAT32 || t == ARITH_SYM_INT32 || t == ARITH_BFP;
}

static void requireAddWire(const quantization_t *q, const char *field, const char *who) {
    if (q == NULL) {
        PRINT_ERROR("%s: %s must be set", who, field);
        exit(1);
    }
    switch (q->type) {
    case FLOAT32:
    case SYM_INT32:
    case SYM:
    case ASYM:
    case BFP:
        break;
    default:
        PRINT_ERROR("%s: ADD wires are FLOAT32, SYM_INT32, SYM, ASYM or BFP (%s has dtype %d)", who,
                    field, (int)q->type);
        exit(1);
    }
}

void addValidateConfig(const addConfig_t *cfg, const char *who) {
    if (!isAddMath(cfg->forwardMath.type) || !isAddMath(cfg->propLossMath.type)) {
        PRINT_ERROR("%s: forwardMath and propLossMath must be ARITH_FLOAT32, ARITH_SYM_INT32 or "
                    "ARITH_BFP (got %d, %d)",
                    who, (int)cfg->forwardMath.type, (int)cfg->propLossMath.type);
        exit(1);
    }
    requireAddWire(cfg->outputQ, "outputQ", who);
    requireAddWire(cfg->propLossQ, "propLossQ", who);
    /* The BFP raw has an epilogue into a BFP or FLOAT32 wire only. */
    if (cfg->forwardMath.type == ARITH_BFP && cfg->outputQ->type != BFP &&
        cfg->outputQ->type != FLOAT32) {
        PRINT_ERROR("%s: ARITH_BFP forwardMath writes outputQ, which must be BFP or FLOAT32 (got "
                    "dtype %d)",
                    who, (int)cfg->outputQ->type);
        exit(1);
    }
    /* The backward WRITE also stages a FLOAT32 dy on propLossQ's BFP widths (bfpWireAnchor). */
    if (cfg->propLossMath.type == ARITH_BFP && cfg->propLossQ->type != BFP) {
        PRINT_ERROR("%s: ARITH_BFP propLossMath needs a BFP propLossQ (got dtype %d); use "
                    "ARITH_FLOAT32 propLossMath for a FLOAT32 dx",
                    who, (int)cfg->propLossQ->type);
        exit(1);
    }
}

static void addFloatKernel(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                           const void *ctx, rngStream_t *rs) {
    (void)n;
    (void)auxOut;
    (void)ctx;
    (void)rs;
    const float *a = (const float *)ops[0]->data;
    const float *b = (const float *)ops[1]->data;
    float *raw = (float *)rawOut->data;
    size_t count = calcNumberOfElementsByTensor(rawOut);
    for (size_t i = 0; i < count; i++) {
        raw[i] = a[i] + b[i];
    }
}

void addSymInt32Kernel(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                       const void *ctx, rngStream_t *rs) {
    (void)n;
    (void)auxOut;
    (void)ctx;
    symInt32QConfig_t *rawQC = rawOut->quantization->qConfig;
    const roundingMode_t mode = rawQC->roundingMode; /* the raw carries the op's mode */
    odtScale_t s[2];
    uint8_t bits = 0;
    for (size_t i = 0; i < 2; i++) {
        const symInt32QConfig_t *qc = ops[i]->quantization->qConfig;
        if (qc->qMaxBits > ODT_GROUP_FOLD_MAX_X_BITS) {
            PRINT_ERROR("addSymInt32Kernel: input %zu is %u bits wide; the ADD fold caps operands "
                        "at %d bits (docs/conventions/arithmetic-sym.md)",
                        i, (unsigned)qc->qMaxBits, ODT_GROUP_FOLD_MAX_X_BITS);
            exit(1);
        }
        s[i] = odtScaleLoad(&qc->scale);
        bits = qc->qMaxBits > bits ? qc->qMaxBits : bits;
    }
    /* A = 2^(ceil(log2 max(s0, s1)) - F): canonical m in [2^14, 2^15), so the ceiling is
     * e + 14 for m = 2^14 (an exact power of two) and e + 15 otherwise. */
    const odtScale_t top = odtScaleCmp(s[1], s[0]) > 0 ? s[1] : s[0];
    const int32_t ceilLog2 = (int32_t)top.e + 14 + (top.m != ODT_SCALE_M_MIN ? 1 : 0);
    const int32_t accE = ceilLog2 - ODT_GROUP_FOLD_FRAC_BITS_MAX - 14;
    if (accE < ODT_SCALE_E_MIN || accE > ODT_SCALE_E_MAX) {
        PRINT_ERROR("addSymInt32Kernel: the shared scale 2^%d is outside the canonical range",
                    (int)(ceilLog2 - ODT_GROUP_FOLD_FRAC_BITS_MAX));
        exit(1);
    }
    /* x * s_i / A = x * m_i * 2^-(ceilLog2 - F - e_i); s_i <= 2^ceilLog2 with m_i >= 2^14 makes
     * the shift >= 14 - F > 0, so |x'| <= |x| * 2^F (< 2^23 at 16 bits). */
    uint32_t shift[2];
    for (size_t i = 0; i < 2; i++) {
        shift[i] = (uint32_t)(ceilLog2 - ODT_GROUP_FOLD_FRAC_BITS_MAX - (int32_t)s[i].e);
    }
    const int32_t *x0 = (const int32_t *)ops[0]->data;
    const int32_t *x1 = (const int32_t *)ops[1]->data;
    int32_t *raw = (int32_t *)rawOut->data;
    size_t count = calcNumberOfElementsByTensor(rawOut);
    for (size_t k = 0; k < count; k++) {
        const int32_t a = symMulShiftRound(x0[k], s[0].m, shift[0], mode, rs);
        raw[k] = a + symMulShiftRound(x1[k], s[1].m, shift[1], mode, rs);
    }
    odtScaleStore(&rawQC->scale, (odtScale_t){.m = ODT_SCALE_M_MIN, .e = (int16_t)accE});
    rawQC->qMaxBits = (uint8_t)(bits + ODT_GROUP_FOLD_FRAC_BITS_MAX + 1);
}

/* Unbiased exponent of a NONZERO code at idx; the caches keep the division off same-group runs. */
static int bfpCodeExponent(bfpGroupRange_t *r, const bfpQConfig_t *qc, int32_t bias, size_t idx) {
    return (int)qc->exponents[bfpGroupAt(r, qc, idx)] - (int)bias;
}

void addBfpRawKernel(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut, const void *ctx,
                     rngStream_t *rs) {
    (void)n;
    (void)auxOut;
    (void)ctx;
    (void)rs;
    const bfpQConfig_t *qa = ops[0]->quantization->qConfig;
    const bfpQConfig_t *qb = ops[1]->quantization->qConfig;
    bfpRawQConfig_t *rawQC = rawOut->quantization->qConfig;
    size_t count = calcNumberOfElementsByTensor(rawOut);
    size_t groupLen = bfpRawRequireOutput(rawQC, count, "addBfpRawKernel");
    if (count == 0) {
        return;
    }
    const int32_t biasA = bfpExponentBias(qa);
    const int32_t biasB = bfpExponentBias(qb);
    const uint8_t mMax = qa->mantissaBits > qb->mantissaBits ? qa->mantissaBits : qb->mantissaBits;
    const int headroom = 30 - (int)mMax;
    const int32_t *a = (const int32_t *)ops[0]->data;
    const int32_t *b = (const int32_t *)ops[1]->data;
    int32_t *raw = (int32_t *)rawOut->data;
    bfpGroupRange_t ra = {0}, rb = {0};
    for (size_t g = 0, start = 0; start < count; g++, start += groupLen) {
        size_t end = start + groupLen < count ? start + groupLen : count;
        int top = BFP_NO_LIVE_EXP;
        for (size_t i = start; i < end; i++) {
            if (a[i] != 0) {
                int e = bfpCodeExponent(&ra, qa, biasA, i);
                top = e > top ? e : top;
            }
            if (b[i] != 0) {
                int e = bfpCodeExponent(&rb, qb, biasB, i);
                top = e > top ? e : top;
            }
        }
        /* Every |code| <= 2^(m-1) sits at most `headroom` binades above E_t, so each term is
         * < 2^30 and the sum < 2^31. A zero code adds 0 whatever its exponent. */
        const int eT = bfpLiveTopOrZero(top) - headroom;
        for (size_t i = start; i < end; i++) {
            int32_t ta =
                a[i] == 0 ? 0 : bfpAlignPartial(a[i], eT - bfpCodeExponent(&ra, qa, biasA, i));
            int32_t tb =
                b[i] == 0 ? 0 : bfpAlignPartial(b[i], eT - bfpCodeExponent(&rb, qb, biasB, i));
            raw[i] = ta + tb;
        }
        rawQC->exponents[g] = (int16_t)eT;
    }
}

/* dy -> BFP_RAW on the dx geometry, the Quantization layer's BFP -> BFP dx rule
 * (bfpRawEmitFromGroupExponents): every code shifted exactly onto its raw group's 2^E_t, so the
 * funnel's re-block rounds once, onto the dx grid, by the op's mode. */
static void addBfpDxCopyKernel(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                               const void *ctx, rngStream_t *rs) {
    (void)n;
    (void)auxOut;
    (void)ctx;
    (void)rs;
    tensor_t *dy = ops[0];
    size_t count = calcNumberOfElementsByTensor(dy);
    const bfpQConfig_t *qC = dy->quantization->qConfig;
    bfpRawQConfig_t *rawQC = rawOut->quantization->qConfig;
    bfpRawRequireOutput(rawQC, count, "ADD backward BFP");
    if (count == 0) {
        return;
    }
    int32_t *mant = (int32_t *)rawOut->data;
    memcpy(mant, dy->data, count * sizeof(int32_t));
    bfpRawEmitFromGroupExponents(mant, count, qC->exponents, bfpExponentBias(qC),
                                 qC->groupSize == 0 ? count : qC->groupSize, rawQC,
                                 "ADD backward BFP");
}

static const opDesc_t addForwardOp = {
    .name = "ADD forward",
    .arm = {[ARITH_FLOAT32] = {.fn = addFloatKernel},
            [ARITH_SYM_INT32] = {.fn = addSymInt32Kernel},
            [ARITH_BFP] = {.fn = addBfpRawKernel, .rawOut = BFP_RAW_FORWARD}},
    .stage = OP_STAGE_AT_ANCHOR,
};

/* The identity kernel cannot read unpacked BFP, so ARITH_BFP copies through its own kernel. */
static const opDesc_t addDxOp = {
    .name = "ADD backward (propLoss)",
    .arm = {[ARITH_FLOAT32] = {.fn = executeOpIdentityKernel},
            [ARITH_SYM_INT32] = {.fn = executeOpIdentityKernel},
            [ARITH_BFP] = {.fn = addBfpDxCopyKernel, .rawOut = BFP_RAW_BACKWARD_DX}},
    .stage = OP_STAGE_ON_TARGET_GRID,
};

/* BFP_RAW_BACKWARD_DX, not _FORWARD: a FLOAT32 src stages at the target's widths. The target is
 * input 0, unpacked into scratch before the epilogue writes it. */
static const opDesc_t addAccumulateBfpOp = {
    .name = "ADD accumulate (BFP)",
    .arm = {[ARITH_BFP] = {.fn = addBfpRawKernel, .rawOut = BFP_RAW_BACKWARD_DX}},
    .stage = OP_STAGE_ON_TARGET_GRID,
};

/* SYM_INT32, SYM, ASYM targets: the SYM fold; the OUT_WRITE requant re-fits the target's scale. */
static const opDesc_t addAccumulateSymOp = {
    .name = "ADD accumulate (SYM)",
    .arm = {[ARITH_SYM_INT32] = {.fn = addSymInt32Kernel}},
    .stage = OP_STAGE_AT_ANCHOR,
};

static void addForwardOps(layer_t *layer, tensor_t *const *in, uint8_t k, tensor_t *out,
                          const layerExec_t *exec) {
    (void)k;
    addConfig_t *cfg = layer->config->add;
    rngKey_t opKey;
    /* ARITH_BFP: both inputs are BFP-stored (the remat wire table refuses any other input at
     * init), so nothing stages. */
    executeOpDesc(&addForwardOp,
                  &(opBind_t){
                      .inputs = {in[0], in[1]},
                      .nInputs = 2,
                      .arithmetic = cfg->forwardMath,
                      .mode = OUT_WRITE,
                      .key = layerExecOpKey(exec, RNG_TAG_FORWARD, ADD_OP_FORWARD, &opKey),
                      .scratch = layerExecScratch(exec),
                  },
                  out);
}

void addForward(layer_t *layer, tensor_t *const *in, uint8_t k, tensor_t *out,
                const layerExec_t *exec) {
    addForwardOps(layer, in, k, out, exec);
}

void addAccumulate(tensor_t *src, tensor_t *target, odtScratch_t *scratch) {
    switch (target->quantization->type) {
    case FLOAT32:
        executeOpDesc(&executeOpAccumulateOp,
                      &(opBind_t){
                          .inputs = {src},
                          .nInputs = 1,
                          .arithmetic = {ARITH_FLOAT32, HALF_AWAY},
                          .mode = OUT_ACC_DYNAMIC_RESCALE,
                          .scratch = scratch,
                      },
                      target);
        return;
    case BFP:
        executeOpDesc(&addAccumulateBfpOp,
                      &(opBind_t){
                          .inputs = {target, src},
                          .nInputs = 2,
                          .arithmetic = {ARITH_BFP, HALF_AWAY},
                          .mode = OUT_WRITE,
                          .scratch = scratch,
                      },
                      target);
        return;
    default:
        executeOpDesc(&addAccumulateSymOp,
                      &(opBind_t){
                          .inputs = {target, src},
                          .nInputs = 2,
                          .arithmetic = {ARITH_SYM_INT32, HALF_AWAY},
                          .mode = OUT_WRITE,
                          .scratch = scratch,
                      },
                      target);
        return;
    }
}

static void addBackwardOps(layer_t *layer, tensor_t *const *in, uint8_t k, tensor_t *dy,
                           tensor_t *const *dx, const uint8_t *dxMode, const layerExec_t *exec) {
    (void)in;
    const addConfig_t *cfg = layer->config->add;
    rngKey_t opKey;
    for (uint8_t i = 0; i < k; i++) {
        if (dx[i] == NULL) {
            continue;
        }
        if (dxMode[i] == OP_MODE_ACC) {
            addAccumulate(dy, dx[i], layerExecScratch(exec));
            continue;
        }
        /* A FLOAT32 dy stages on dx's own grid, or at propLossQ's widths into a FLOAT32 dx. */
        const bfpQConfig_t *bfpAnchor = NULL;
        if (cfg->propLossMath.type == ARITH_BFP && dy->quantization->type == FLOAT32 &&
            dx[i]->quantization->type != BFP) {
            bfpAnchor = bfpWireAnchor(cfg->propLossQ, "ADD backward");
        }
        executeOpDesc(&addDxOp,
                      &(opBind_t){
                          .inputs = {dy},
                          .nInputs = 1,
                          .arithmetic = cfg->propLossMath,
                          .mode = OUT_WRITE,
                          .bfpAnchor = bfpAnchor,
                          .key = layerExecOpKey(exec, RNG_TAG_BACKWARD, ADD_OP_DX, &opKey),
                          .scratch = layerExecScratch(exec),
                      },
                      dx[i]);
    }
}

void addBackward(layer_t *layer, tensor_t *const *in, uint8_t k, tensor_t *dy, tensor_t *const *dx,
                 const uint8_t *dxMode, const layerExec_t *exec) {
    addBackwardOps(layer, in, k, dy, dx, dxMode, exec);
}

size_t addForwardScratchBytes(layer_t *layer, tensor_t *const *in, uint8_t k, tensor_t *out) {
    (void)k;
    return executeOpDescScratchBytes(&addForwardOp,
                                     &(opBind_t){
                                         .inputs = {in[0], in[1]},
                                         .nInputs = 2,
                                         .arithmetic = layer->config->add->forwardMath,
                                         .mode = OUT_WRITE,
                                     },
                                     out);
}

size_t addAccumulateScratchBytes(const tensor_t *src, const tensor_t *target) {
    /* The binds hold mutable pointers; sizing never writes through them. */
    tensor_t *s = (tensor_t *)src;
    tensor_t *t = (tensor_t *)target;
    switch (target->quantization->type) {
    case FLOAT32:
        return executeOpDescScratchBytes(&executeOpAccumulateOp,
                                         &(opBind_t){
                                             .inputs = {s},
                                             .nInputs = 1,
                                             .arithmetic = {ARITH_FLOAT32, HALF_AWAY},
                                             .mode = OUT_ACC_DYNAMIC_RESCALE,
                                         },
                                         target);
    case BFP:
        return executeOpDescScratchBytes(&addAccumulateBfpOp,
                                         &(opBind_t){
                                             .inputs = {t, s},
                                             .nInputs = 2,
                                             .arithmetic = {ARITH_BFP, HALF_AWAY},
                                             .mode = OUT_WRITE,
                                         },
                                         target);
    default:
        return executeOpDescScratchBytes(&addAccumulateSymOp,
                                         &(opBind_t){
                                             .inputs = {t, s},
                                             .nInputs = 2,
                                             .arithmetic = {ARITH_SYM_INT32, HALF_AWAY},
                                             .mode = OUT_WRITE,
                                         },
                                         target);
    }
}

size_t addBackwardScratchBytes(layer_t *layer, tensor_t *const *in, uint8_t k, tensor_t *dy,
                               tensor_t *const *dx, const uint8_t *dxMode) {
    (void)in;
    const addConfig_t *cfg = layer->config->add;
    size_t bytes = 0;
    for (uint8_t i = 0; i < k; i++) {
        if (dx[i] == NULL) {
            continue;
        }
        if (dxMode[i] == OP_MODE_ACC) {
            bytes = odtScratchMax(bytes, addAccumulateScratchBytes(dy, dx[i]));
            continue;
        }
        const bfpQConfig_t *bfpAnchor = NULL;
        if (cfg->propLossMath.type == ARITH_BFP && dy->quantization->type == FLOAT32 &&
            dx[i]->quantization->type != BFP) {
            bfpAnchor = bfpWireAnchor(cfg->propLossQ, "ADD backward");
        }
        bytes = odtScratchMax(bytes, executeOpDescScratchBytes(&addDxOp,
                                                               &(opBind_t){
                                                                   .inputs = {dy},
                                                                   .nInputs = 1,
                                                                   .arithmetic = cfg->propLossMath,
                                                                   .mode = OUT_WRITE,
                                                                   .bfpAnchor = bfpAnchor,
                                                               },
                                                               dx[i]));
    }
    return bytes;
}

/* Truncates silently: the text only feeds an error message. */
static void formatDims(const shape_t *s, char *buf, size_t cap) {
    size_t used = 0;
    buf[0] = '\0';
    for (size_t i = 0; i < s->numberOfDimensions; i++) {
        int w = snprintf(buf + used, cap - used, i == 0 ? "%zu" : ", %zu", s->dimensions[i]);
        if (w < 0 || (size_t)w >= cap - used) {
            return;
        }
        used += (size_t)w;
    }
}

static bool sameShape(const shape_t *a, const shape_t *b) {
    if (a->numberOfDimensions != b->numberOfDimensions) {
        return false;
    }
    for (size_t i = 0; i < a->numberOfDimensions; i++) {
        if (a->dimensions[i] != b->dimensions[i] ||
            a->orderOfDimensions[i] != b->orderOfDimensions[i]) {
            return false;
        }
    }
    return true;
}

void addShape(layer_t *layer, const shape_t *const *in, uint8_t k, shape_t *out) {
    (void)layer;
    (void)k;
    if (!sameShape(in[0], in[1])) {
        char a[64], b[64];
        formatDims(in[0], a, sizeof(a));
        formatDims(in[1], b, sizeof(b));
        PRINT_ERROR("addShape: input shapes differ: [%s] vs [%s]; ADD does not broadcast", a, b);
        exit(1);
    }
    out->numberOfDimensions = in[0]->numberOfDimensions;
    for (size_t i = 0; i < out->numberOfDimensions; i++) {
        out->dimensions[i] = in[0]->dimensions[i];
        out->orderOfDimensions[i] = in[0]->orderOfDimensions[i];
    }
}
