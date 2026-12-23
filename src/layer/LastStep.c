#define SOURCE_FILE "LAST_STEP"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "BfpKernelSupport.h"
#include "CodeWire.h"
#include "Common.h"
#include "LastStep.h"
#include "Layer.h"
#include "LayerExec.h"
#include "LayerWireGuards.h"
#include "Quantization.h"
#include "RNG.h"
#include "Rounding.h"
#include "Tensor.h"
#include "TensorConversion.h"

void lastStepCalcOutputShape(layer_t *layer, shape_t *inputShape, shape_t *outputShape) {
    (void)layer;
    if (inputShape->numberOfDimensions != 3) {
        PRINT_ERROR("LastStep: input must be rank 3 [N, C, T], got rank %zu",
                    inputShape->numberOfDimensions);
        exit(1);
    }
    if (inputShape->dimensions[2] == 0) {
        PRINT_ERROR("LastStep: input [N, C, T] has no time step (T = 0)");
        exit(1);
    }
    outputShape->numberOfDimensions = 2;
    outputShape->dimensions[0] = inputShape->dimensions[0];
    outputShape->dimensions[1] = inputShape->dimensions[1];
    setOrderOfDimsForNewTensor(2, outputShape->orderOfDimensions);
}

typedef enum {
    LAST_STEP_NO_CLASS,
    LAST_STEP_FLOAT32,
    LAST_STEP_SYM_CLASS,
    LAST_STEP_BFP
} lastStepClass_t;

static lastStepClass_t lastStepClassOf(qtype_t type) {
    if (type == FLOAT32) {
        return LAST_STEP_FLOAT32;
    }
    if (type == BFP) {
        return LAST_STEP_BFP;
    }
    return codeWireIsSymClass(type) ? LAST_STEP_SYM_CLASS : LAST_STEP_NO_CLASS;
}

/* Exits unless src and dst are of one class: FLOAT32, the SYM class or BFP. A SYM-class pair must
 * also be per tensor and agree on ASYM (the copy keeps the zero point). Code widths are table
 * init's check (requireTransparentCopyWidth, both directions). */
static lastStepClass_t lastStepRequireWires(const tensor_t *src, const tensor_t *dst,
                                            const char *direction) {
    lastStepClass_t c = lastStepClassOf(src->quantization->type);
    if (c == LAST_STEP_NO_CLASS || c != lastStepClassOf(dst->quantization->type)) {
        PRINT_ERROR("LastStep: input and output wires must share a dtype class (FLOAT32; "
                    "SYM_INT32, SYM or ASYM; BFP) -- the %s wires have dtypes %d and %d",
                    direction, (int)src->quantization->type, (int)dst->quantization->type);
        exit(1);
    }
    if (c == LAST_STEP_SYM_CLASS) {
        codeWireRequire(src, "LastStep", 0);
        codeWireRequire(dst, "LastStep", 1);
        codeWireRequirePair(src, dst, "LastStep");
    }
    return c;
}

/* Both directions copy picks = |src| / srcStride values: pick k reads source element
 * srcOffset + k * srcStride and lands on the last element of its span of |dst| / picks
 * destination elements; the other elements of dst take the zero of its dtype. The forward passes
 * (T - 1, T) and reads x [N, C, T] into y [N, C] (span 1); the backward passes (0, 1) and writes
 * dy [N, C] into step T - 1 of dx [N, C, T] (span T). Returns the span. */
static size_t lastStepSpan(const tensor_t *src, size_t srcStride, const tensor_t *dst,
                           size_t *picks) {
    *picks = calcNumberOfElementsByTensor((tensor_t *)src) / srcStride;
    return calcNumberOfElementsByTensor((tensor_t *)dst) / *picks;
}

static void lastStepCopyFloats(const tensor_t *src, size_t srcOffset, size_t srcStride,
                               tensor_t *dst) {
    size_t picks;
    size_t span = lastStepSpan(src, srcStride, dst, &picks);
    const float *from = (const float *)src->data + srcOffset;
    float *to = (float *)dst->data + (span - 1);
    if (span > 1) {
        memset(dst->data, 0, picks * span * sizeof(float));
    }
    for (size_t k = 0; k < picks; k++) {
        to[k * span] = from[k * srcStride];
    }
}

/* The code of element e of a per-tensor SYM-class wire, at any element (codeWireLoad reads
 * byte-aligned runs only). */
static int32_t lastStepCodeAt(const tensor_t *t, size_t e) {
    if (t->quantization->type == SYM_INT32) {
        return ((const int32_t *)t->data)[e];
    }
    uint8_t bits = codeWireBits(t);
    size_t bit = e * bits;
    int32_t code;
    if (t->quantization->type == SYM) {
        unpackSignExtend(t->data + bit / 8u, bits, bit % 8u, &code, 1);
    } else {
        unpackZeroExtend(t->data + bit / 8u, bits, bit % 8u, &code, 1);
    }
    return code;
}

/* Codes copied verbatim and the grid carried (scale, ASYM zero point), so the elements no pick
 * reaches hold dst's zero code. dst is written in chunks, src read code by code; the two must
 * not share storage. */
static void lastStepCopyCodes(const tensor_t *src, size_t srcOffset, size_t srcStride,
                              tensor_t *dst) {
    size_t picks;
    size_t span = lastStepSpan(src, srcStride, dst, &picks);
    size_t n = picks * span;
    codeWireCopyGrid(src, dst);
    int32_t zero = codeWireZero(dst);
    int32_t buf[ODT_CONVERSION_CHUNK_ELEMS];
    size_t k = 0;
    size_t next = span - 1; /* the destination element of pick k */
    for (size_t off = 0; off < n; off += ODT_CONVERSION_CHUNK_ELEMS) {
        size_t count = codeWireChunk(n, off);
        int32_t *out = codeWireTarget(dst, off, buf);
        for (size_t i = 0; i < count; i++) {
            if (off + i == next) {
                out[i] = lastStepCodeAt(src, srcOffset + k * srcStride);
                k++;
                next += span;
            } else {
                out[i] = zero;
            }
        }
        codeWireCommit(dst, off, count, out);
    }
}

/* The picked codes of a BFP source, read in increasing element order, each with the unbiased
 * exponent of its group; the group cursor replaces a division per pick. */
typedef struct lastStepBfpPicks {
    const tensor_t *src;
    const bfpQConfig_t *qc;
    size_t groupSize;
    size_t group;
    size_t groupEnd;
    int32_t bias;
} lastStepBfpPicks_t;

static void lastStepBfpPicksInit(lastStepBfpPicks_t *p, const tensor_t *src) {
    p->src = src;
    p->qc = src->quantization->qConfig;
    p->groupSize =
        p->qc->groupSize == 0 ? calcNumberOfElementsByTensor((tensor_t *)src) : p->qc->groupSize;
    p->group = 0;
    p->groupEnd = p->groupSize;
    p->bias = bfpExponentBias(p->qc);
}

/* Element e's code and its group's unbiased exponent; e must not decrease between calls. */
static int32_t lastStepBfpPick(lastStepBfpPicks_t *p, size_t e, int *exponent) {
    while (e >= p->groupEnd) {
        p->group++;
        p->groupEnd += p->groupSize;
    }
    size_t bit = e * p->qc->mantissaBits;
    int32_t code;
    unpackSignExtend(p->src->data + bit / 8u, p->qc->mantissaBits, bit % 8u, &code, 1);
    *exponent = (int)p->qc->exponents[p->group] - (int)p->bias;
    return code;
}

/* code * 2^-shift on the destination grid, clamped to [-negCap, posCap]: shift >= 0 rounds by rm
 * on the magnitude (bfpQrRound; u is the pick's draw, ignored under HALF_AWAY), shift < 0 is an
 * exact left shift that saturates (only the exponent cap regime gets there with a code too
 * large). */
static int32_t lastStepShiftCode(int32_t code, int shift, roundingMode_t rm, uint32_t u,
                                 uint32_t posCap, uint32_t negCap) {
    if (shift < 0 && code != 0) {
        uint32_t mag = code < 0 ? 0u - (uint32_t)code : (uint32_t)code;
        uint32_t cap = code < 0 ? negCap : posCap;
        if (shift <= -31 || mag > (cap >> (unsigned)-shift)) {
            return code < 0 ? (int32_t)(0u - cap) : (int32_t)cap;
        }
    }
    return bfpQrRound(bfpQrOfTerm(code, shift), rm, u, posCap, negCap);
}

/* The two wires' groups differ (a pick's source group says nothing about its destination
 * group), so the picks are re-blocked in integers, by arithmetic-bfp.md §13's rule with one source
 * exponent per pick instead of one per group. Pass 1: each destination group's stored exponent is
 * the largest that deriveBfpRawStoredExponent gives a nonzero pick landing in it (the rule is
 * monotone, so that is the rule applied to the group's absMax); a group no nonzero pick reaches
 * gets the zero state. Pass 2: every pick shifted from its source exponent onto its group's and
 * rounded by dst's roundingMode, one draw per pick from the convert stream of phaseTag
 * (RNG_TAG_FORWARD or RNG_TAG_BACKWARD), none for the other codes, which are 0. Each side keeps
 * its own widths. src and dst must not share payload or exponents: pass 2 re-reads src under its
 * own exponents. */
static void lastStepReblockBfp(const tensor_t *src, size_t srcOffset, size_t srcStride,
                               tensor_t *dst, const layerExec_t *exec, uint32_t phaseTag) {
    size_t picks;
    size_t span = lastStepSpan(src, srcStride, dst, &picks);
    size_t n = picks * span;
    bfpQConfig_t *dstQC = dst->quantization->qConfig;
    const size_t dstGroup = dstQC->groupSize == 0 ? n : dstQC->groupSize;
    const uint8_t mantissaBits = dstQC->mantissaBits;
    const int32_t bias = bfpExponentBias(dstQC);
    /* The float authority's cap: the largest stored exponent whose scale is a finite float. */
    int cap = (int)((1u << dstQC->exponentBits) - 1u);
    if (cap > (int)bias + 127) {
        cap = (int)bias + 127;
    }

    lastStepBfpPicks_t in;
    lastStepBfpPicksInit(&in, src);
    size_t g = 0;
    size_t groupEnd = dstGroup;
    int stored = -1; /* the group's largest pick exponent so far; -1: no nonzero pick yet */
    size_t next = span - 1;
    for (size_t k = 0; k < picks; k++, next += span) {
        while (next >= groupEnd) {
            dstQC->exponents[g++] = (uint8_t)(stored < 0 ? bias : stored);
            stored = -1;
            groupEnd += dstGroup;
        }
        int exponent;
        int32_t code = lastStepBfpPick(&in, srcOffset + k * srcStride, &exponent);
        if (code != 0) {
            uint32_t mag = code < 0 ? 0u - (uint32_t)code : (uint32_t)code;
            int pick = deriveBfpRawStoredExponent(mag, exponent, mantissaBits, bias, cap);
            if (pick > stored) {
                stored = pick;
            }
        }
    }
    for (; g < dstQC->numGroups; g++) {
        dstQC->exponents[g] = (uint8_t)(stored < 0 ? bias : stored);
        stored = -1;
    }

    const roundingMode_t rm = dstQC->roundingMode;
    rngStream_t storage;
    rngStream_t *rs = layerExecPurposeStream(exec, phaseTag, RNG_TAG_CONVERT, &storage);
    if (rm == SR_HALF_AWAY && rs == NULL) {
        roundByModeMissingStream();
    }
    const uint32_t posCap = (1u << (mantissaBits - 1)) - 1u;
    const uint32_t negCap = 1u << (mantissaBits - 1);
    lastStepBfpPicksInit(&in, src);
    int32_t codes[ODT_CONVERSION_CHUNK_ELEMS];
    g = 0;
    groupEnd = dstGroup;
    size_t k = 0;
    next = span - 1; /* the destination element of pick k */
    for (size_t off = 0; off < n; off += ODT_CONVERSION_CHUNK_ELEMS) {
        size_t count = codeWireChunk(n, off);
        for (size_t i = 0; i < count; i++) {
            if (off + i != next) {
                codes[i] = 0;
                continue;
            }
            while (next >= groupEnd) {
                g++;
                groupEnd += dstGroup;
            }
            int exponent;
            int32_t code = lastStepBfpPick(&in, srcOffset + k * srcStride, &exponent);
            uint32_t u = rm == SR_HALF_AWAY ? rngNextU32(rs) : 0u;
            int shift = (int)dstQC->exponents[g] - (int)bias - exponent;
            codes[i] = lastStepShiftCode(code, shift, rm, u, posCap, negCap);
            k++;
            next += span;
        }
        byteConversion((uint8_t *)codes, 32, dst->data + off * mantissaBits / 8u, mantissaBits,
                       count);
    }
}

static void lastStepCopy(lastStepClass_t c, const tensor_t *src, size_t srcOffset, size_t srcStride,
                         tensor_t *dst, const layerExec_t *exec, uint32_t phaseTag) {
    if (c == LAST_STEP_FLOAT32) {
        lastStepCopyFloats(src, srcOffset, srcStride, dst);
    } else if (c == LAST_STEP_SYM_CLASS) {
        lastStepCopyCodes(src, srcOffset, srcStride, dst);
    } else {
        lastStepReblockBfp(src, srcOffset, srcStride, dst, exec, phaseTag);
    }
}

void lastStepForward(layer_t *layer, tensor_t *input, tensor_t *output, const layerExec_t *exec) {
    size_t outDims[2];
    size_t outOrder[2];
    shape_t outExpected = {.dimensions = outDims, .orderOfDimensions = outOrder};
    lastStepCalcOutputShape(layer, input->shape, &outExpected);
    lastStepClass_t c = lastStepRequireWires(input, output, "forward");
    layerRequireDenseWire(input, input->shape, "LastStep forward", "input");
    layerRequireDenseWire(output, &outExpected, "LastStep forward", "output");

    size_t steps = input->shape->dimensions[2];
    lastStepCopy(c, input, steps - 1, steps, output, exec, RNG_TAG_FORWARD);
}

void lastStepBackward(layer_t *layer, tensor_t *forwardInput, tensor_t *lossGrad,
                      tensor_t *propLoss, const layerExec_t *exec) {
    (void)forwardInput;
    size_t dyDims[2];
    size_t dyOrder[2];
    shape_t dyExpected = {.dimensions = dyDims, .orderOfDimensions = dyOrder};
    lastStepCalcOutputShape(layer, propLoss->shape, &dyExpected);
    lastStepClass_t c = lastStepRequireWires(lossGrad, propLoss, "backward");
    layerRequireDenseWire(propLoss, propLoss->shape, "LastStep backward", "propLoss");
    layerRequireDenseWire(lossGrad, &dyExpected, "LastStep backward", "loss");

    lastStepCopy(c, lossGrad, 0, 1, propLoss, exec, RNG_TAG_BACKWARD);
}
