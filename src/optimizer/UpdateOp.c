#define SOURCE_FILE "UPDATE-OP"

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "Common.h"
#include "ExecuteOp.h"
#include "Quantization.h"
#include "RNG.h"
#include "Rounding.h"
#include "ScaleCanon.h"
#include "SymGridBounds.h"
#include "Tensor.h"
#include "TensorConversion.h"
#include "UpdateOp.h"

/* Elements per chunk. The funnel's OUT_WRITE packs (packFloatBufferAsSym, quantizeFloatToAsym,
 * packFloatBufferAsBfp) pack in chunks of this size from offset 0, so the chunked packs make the
 * same byteConversion calls; a multiple of 8, so every chunk starts on a byte and no chunk's write
 * touches another chunk's codes. */
#define UPDATE_OP_CHUNK ODT_CONVERSION_CHUNK_ELEMS

/* Codes unpacked per call when an operand is read from an element offset. */
#define UPDATE_OP_DECODE 64

/* The group count of a SYM or ASYM operand, 1 for any other dtype: a grouped BFP operand is legal
 * at any position (executeOp accepts it there, decodeRange reads it per group). */
static size_t numGroupsOf(const tensor_t *t) {
    switch (t->quantization->type) {
    case SYM:
        return ((const symQConfig_t *)t->quantization->qConfig)->numGroups;
    case ASYM:
        return ((const asymQConfig_t *)t->quantization->qConfig)->numGroups;
    default:
        return 1;
    }
}

/* The index of the op's first FLOAT32 operand, nInputs if it has none. */
static size_t firstFloatOperand(const opSpec_t *spec) {
    size_t i = 0;
    while (i < spec->nInputs && spec->inputs[i]->quantization->type != FLOAT32) {
        i++;
    }
    return i;
}

static bool chunkable(const opSpec_t *spec, tensor_t *target) {
    qtype_t targetType = target->quantization->type;
    if (targetType != FLOAT32 && targetType != SYM && targetType != ASYM && targetType != BFP) {
        return false;
    }
    /* The chunked path hands the kernel a FLOAT32 view of the auxOut, and a measuring pass sinks
     * it into a FLOAT32 operand's idle row (initChunkViews). */
    if (spec->auxOut != NULL &&
        (spec->auxOut->quantization->type != FLOAT32 || firstFloatOperand(spec) == spec->nInputs)) {
        return false;
    }
    if (calcNumberOfElementsByTensor(target) == 0) {
        return false;
    }
    bool packed = targetType != FLOAT32;
    for (size_t i = 0; i < spec->nInputs; i++) {
        qtype_t type = spec->inputs[i]->quantization->type;
        if (type != FLOAT32 && type != SYM && type != ASYM && type != BFP) {
            return false;
        }
        /* A grouped SYM or ASYM operand where the op declares none: executeOp fails fast on it,
         * leave it to executeOp. */
        if (numGroupsOf(spec->inputs[i]) > 1 && spec->groupedSymOperandPos != i + 1) {
            return false;
        }
        packed = packed || type != FLOAT32;
    }
    return packed;
}

/* The scale of group g of a SYM, ASYM or BFP operand, as its config holds it now. */
static float operandGroupScale(const tensor_t *t, size_t g) {
    switch (t->quantization->type) {
    case SYM:
        return loadCanonScale(&((const symQConfig_t *)t->quantization->qConfig)->scales[g]);
    case ASYM:
        return loadCanonScale(&((const asymQConfig_t *)t->quantization->qConfig)->scales[g]);
    default:
        return bfpGroupScale(t->quantization->qConfig, g);
    }
}

/* The zero point of group g: an ASYM operand's, 0 for SYM and BFP. */
static int32_t operandGroupZeroPoint(const tensor_t *t, size_t g) {
    if (t->quantization->type != ASYM) {
        return 0;
    }
    return (int32_t)((const asymQConfig_t *)t->quantization->qConfig)->zeroPoints[g];
}

/* Elements [off, off + count) of a SYM, ASYM or BFP operand as floats, each under its group's grid
 * as its config holds it now: the expressions of convertSymTensorToFloat32Tensor,
 * convertAsymTensorToFloatTensor and dequantChunkToFloat's BFP arm, which the funnel stages with.
 * Read from bit off * bits, so a range may start mid-byte. */
static void decodeRange(const tensor_t *t, size_t off, size_t count, float *out) {
    size_t bits;
    size_t numGroups;
    size_t groupSize;
    switch (t->quantization->type) {
    case SYM: {
        const symQConfig_t *qc = t->quantization->qConfig;
        bits = qc->qBits;
        numGroups = qc->numGroups;
        groupSize = qc->groupSize;
        break;
    }
    case ASYM: {
        const asymQConfig_t *qc = t->quantization->qConfig;
        bits = qc->qBits;
        numGroups = qc->numGroups;
        groupSize = qc->groupSize;
        break;
    }
    default: {
        const bfpQConfig_t *qc = t->quantization->qConfig;
        bits = qc->mantissaBits;
        numGroups = qc->numGroups;
        groupSize = qc->groupSize;
        break;
    }
    }
    /* ASYM codes are unsigned and offset by the zero point; SYM and BFP codes are signed. */
    const bool asym = t->quantization->type == ASYM;

    size_t g = numGroups == 1 ? 0 : off / groupSize;
    size_t groupEnd = numGroups == 1 ? SIZE_MAX : (g + 1) * groupSize;
    float scale = operandGroupScale(t, g);
    int32_t zp = operandGroupZeroPoint(t, g);
    int32_t codes[UPDATE_OP_DECODE];
    for (size_t done = 0; done < count;) {
        size_t piece = count - done < UPDATE_OP_DECODE ? count - done : UPDATE_OP_DECODE;
        size_t first = off + done;
        size_t bit = first * bits;
        if (asym) {
            unpackZeroExtend(t->data + bit / 8, bits, bit % 8, codes, piece);
        } else {
            unpackSignExtend(t->data + bit / 8, bits, bit % 8, codes, piece);
        }
        size_t i = 0;
        while (i < piece) {
            if (first + i == groupEnd) {
                g++;
                groupEnd += groupSize;
                scale = operandGroupScale(t, g);
                zp = operandGroupZeroPoint(t, g);
            }
            size_t runEnd = groupEnd - first < piece ? groupEnd - first : piece;
            if (asym) {
                for (; i < runEnd; i++) {
                    out[done + i] = (float)(codes[i] - zp) * scale;
                }
            } else {
                for (; i < runEnd; i++) {
                    out[done + i] = (float)codes[i] * scale;
                }
            }
        }
        done += piece;
    }
}

/* What the kernel sees of elements [off, off + count): 1-D FLOAT32 views. */
typedef struct {
    size_t dims[1];
    size_t order[1];
    shape_t shape;
    quantization_t floatQ;
    tensor_t operand[EXECUTE_OP_MAX_INPUTS];
    tensor_t *ops[EXECUTE_OP_MAX_INPUTS];
    tensor_t raw;
    tensor_t aux;
    float *auxSink;
} chunkViews_t;

/* auxSink, for an op with an auxOut, is the row of its first FLOAT32 operand (chunkable
 * guarantees one). computeRaw reads a FLOAT32 operand in place and decodes only packed operands
 * into their rows, so that row is never one the kernel reads in the same call. A decoded
 * operand's row would be: a kernel that writes aux[i] before it reads its operands at i would
 * then read its own aux output in a measuring pass. */
static void initChunkViews(const opSpec_t *spec, float rows[EXECUTE_OP_MAX_INPUTS][UPDATE_OP_CHUNK],
                           chunkViews_t *v) {
    v->dims[0] = 0;
    v->order[0] = 0;
    setShape(&v->shape, v->dims, 1, v->order);
    initFloat32Quantization(&v->floatQ);
    for (size_t i = 0; i < spec->nInputs; i++) {
        setTensorValues(&v->operand[i], NULL, &v->shape, &v->floatQ, NULL);
        v->ops[i] = &v->operand[i];
    }
    setTensorValues(&v->raw, NULL, &v->shape, &v->floatQ, NULL);
    setTensorValues(&v->aux, NULL, &v->shape, &v->floatQ, NULL);
    v->auxSink = spec->auxOut != NULL ? rows[firstFloatOperand(spec)] : NULL;
}

/* The op's raw values of elements [off, off + count) (count <= UPDATE_OP_CHUNK) into rawOut:
 * FLOAT32 operands are read in place, packed ones decoded into their row. The kernel's auxOut
 * goes to the op's auxOut when writeAux, else to auxSink. A measuring pass must not write the
 * real auxOut: the writing pass recomputes the raw from the same operands, and an auxOut may be
 * one of them (the fused momentum op reads the old state and writes the new one there), so an
 * early write would feed the new value into the raw that is stored. */
static void computeRaw(const opSpec_t *spec, chunkViews_t *v,
                       float rows[EXECUTE_OP_MAX_INPUTS][UPDATE_OP_CHUNK], size_t off, size_t count,
                       float *rawOut, bool writeAux) {
    v->dims[0] = count;
    for (size_t i = 0; i < spec->nInputs; i++) {
        const tensor_t *in = spec->inputs[i];
        if (in->quantization->type == FLOAT32) {
            v->operand[i].data = (uint8_t *)((float *)in->data + off);
        } else {
            decodeRange(in, off, count, rows[i]);
            v->operand[i].data = (uint8_t *)rows[i];
        }
    }
    v->raw.data = (uint8_t *)rawOut;
    tensor_t *aux = NULL;
    if (spec->auxOut != NULL) {
        v->aux.data =
            writeAux ? (uint8_t *)((float *)spec->auxOut->data + off) : (uint8_t *)v->auxSink;
        aux = &v->aux;
    }
    spec->kernel(v->ops, spec->nInputs, &v->raw, aux, spec->ctx, NULL);
}

/* The absmax of the raw over [start, end), recomputed chunk by chunk: findAbsMaxFloat's rule
 * (seeded with the first element, then every strictly larger |v|), so NaNs land as they do there.
 * requireFinite, for a BFP target, first checks every element as packFloatBufferAsBfp's absmax
 * pass does: a non-finite raw value exits with requireFiniteBfpSource's message before its group
 * is written. */
static float rawAbsMax(const opSpec_t *spec, chunkViews_t *v,
                       float rows[EXECUTE_OP_MAX_INPUTS][UPDATE_OP_CHUNK], float *raw, size_t start,
                       size_t end, bool requireFinite) {
    float absMax = 0.f;
    for (size_t off = start; off < end; off += UPDATE_OP_CHUNK) {
        size_t count = end - off < UPDATE_OP_CHUNK ? end - off : UPDATE_OP_CHUNK;
        computeRaw(spec, v, rows, off, count, raw, false);
        if (requireFinite) {
            for (size_t i = 0; i < count; i++) {
                requireFiniteBfpSource(raw[i], off + i, "executeUpdateOp", "raw");
            }
        }
        size_t i = 0;
        if (off == start) {
            absMax = fabsf(raw[0]);
            i = 1;
        }
        for (; i < count; i++) {
            if (fabsf(raw[i]) > absMax) {
                absMax = fabsf(raw[i]);
            }
        }
    }
    return absMax;
}

/* The min and max of the raw over [start, end), recomputed chunk by chunk: findMinFloat's and
 * findMaxFloat's rule (both seeded with the first element, then every strictly smaller or larger
 * value), so NaNs land as they do there. */
static void rawMinMax(const opSpec_t *spec, chunkViews_t *v,
                      float rows[EXECUTE_OP_MAX_INPUTS][UPDATE_OP_CHUNK], float *raw, size_t start,
                      size_t end, float *mnOut, float *mxOut) {
    float mn = 0.f;
    float mx = 0.f;
    for (size_t off = start; off < end; off += UPDATE_OP_CHUNK) {
        size_t count = end - off < UPDATE_OP_CHUNK ? end - off : UPDATE_OP_CHUNK;
        computeRaw(spec, v, rows, off, count, raw, false);
        size_t i = 0;
        if (off == start) {
            mn = raw[0];
            mx = raw[0];
            i = 1;
        }
        for (; i < count; i++) {
            if (raw[i] < mn) {
                mn = raw[i];
            }
            if (raw[i] > mx) {
                mx = raw[i];
            }
        }
    }
    *mnOut = mn;
    *mxOut = mx;
}

/* Out of line: the chunk buffers live only on this path, never under executeOp's own staging. */
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static void executeUpdateOpChunked(const opSpec_t *spec, tensor_t *target) {
    const size_t n = calcNumberOfElementsByTensor(target);
    float rows[EXECUTE_OP_MAX_INPUTS][UPDATE_OP_CHUNK];
    float raw[UPDATE_OP_CHUNK];
    int32_t codes[UPDATE_OP_CHUNK];
    chunkViews_t v;
    initChunkViews(spec, rows, &v);

    if (target->quantization->type == FLOAT32) {
        /* The funnel's aliased raw: the kernel writes the target itself, elementwise. */
        for (size_t off = 0; off < n; off += UPDATE_OP_CHUNK) {
            size_t count = n - off < UPDATE_OP_CHUNK ? n - off : UPDATE_OP_CHUNK;
            computeRaw(spec, &v, rows, off, count, (float *)target->data + off, true);
        }
        return;
    }

    /* A packed target is packed as the funnel's OUT_WRITE pack packs it, under the op's rounding
     * (the funnel swaps it into the target's slot): per target group a first pass fits the grid
     * to the raw, then one rounding per element in element order from the OUT stream. A group's
     * new scale is stored once its last element is read, so every element is read under its old
     * scale; the same holds for an ASYM group's scale and zero point and a BFP group's exponent. */
    const roundingMode_t rm = spec->arithmetic.roundingMode;
    rngStream_t outStorage;
    rngStream_t *rs = NULL;
    if (spec->key != NULL) {
        outStorage = rngOpen(rngFold(*spec->key, RNG_TAG_OUT, 0u));
        rs = &outStorage;
    }

    if (target->quantization->type == BFP) {
        /* packFloatBufferAsBfp: the exponent from the raw absmax, codes clamped in the float
         * domain before the round. The shape check guards the exponents[g] writes against a
         * field-assigned config, as in every funnel BFP pack. */
        bfpQConfig_t *qc = target->quantization->qConfig;
        validateBfpQConfigShape(qc, n);
        const float qMax = (float)((1u << (qc->mantissaBits - 1u)) - 1u);
        const float qMin = -(float)(1u << (qc->mantissaBits - 1u));
        const int32_t bias = bfpExponentBias(qc);
        const uint8_t maxStored = (uint8_t)((1u << qc->exponentBits) - 1u);
        const size_t groupLen = qc->numGroups == 1 ? n : qc->groupSize;
        size_t g = 0;
        size_t groupStart = 0;
        size_t groupEnd = groupLen;
        uint8_t exponent = 0;
        float scale = 1.f;
        for (size_t off = 0; off < n; off += UPDATE_OP_CHUNK) {
            const size_t count = n - off < UPDATE_OP_CHUNK ? n - off : UPDATE_OP_CHUNK;
            const size_t chunkEnd = off + count;
            size_t idx = off;
            while (idx < chunkEnd) {
                if (idx == groupStart) {
                    deriveBfpStoredExponent(
                        rawAbsMax(spec, &v, rows, raw, groupStart, groupEnd, true), qMax, bias,
                        maxStored, &exponent);
                    /* bfpGroupScale of the exponent the group will store */
                    scale = ldexpf(1.f, (int)exponent - bias);
                }
                const size_t runEnd = groupEnd < chunkEnd ? groupEnd : chunkEnd;
                computeRaw(spec, &v, rows, idx, runEnd - idx, raw, true);
                for (size_t i = 0; i < runEnd - idx; i++) {
                    const float q = clamp(raw[i] / scale, qMin, qMax);
                    codes[idx - off + i] =
                        clampInt32(roundByMode(q, rm, rs), (int32_t)qMin, (int32_t)qMax);
                }
                if (runEnd == groupEnd) {
                    qc->exponents[g] = exponent;
                    g++;
                    groupStart = groupEnd;
                    groupEnd += groupLen;
                }
                idx = runEnd;
            }
            byteConversion((uint8_t *)codes, 32, target->data + off * qc->mantissaBits / 8,
                           qc->mantissaBits, count);
        }
        return;
    }

    if (target->quantization->type == ASYM) {
        /* quantizeFloatToAsym: the grid from the raw min and max (asymGroupGrid), code =
         * round(raw / scale) + zero point, clamped to [0, qMax]. */
        asymQConfig_t *qc = target->quantization->qConfig;
        const int32_t qMax = (int32_t)((1u << qc->qBits) - 1u);
        /* The funnel fits every group's grid, zero point draws included, before it rounds any
         * code. Under SR each round draws once, so the zero points take the stream's first
         * numGroups draws from a copy and the codes start after them, as there. */
        rngStream_t zpStorage;
        rngStream_t *zpStream = rs;
        if (rs != NULL && rm == SR_HALF_AWAY) {
            zpStorage = *rs;
            zpStream = &zpStorage;
            for (size_t k = 0; k < qc->numGroups; k++) {
                (void)rngNextU32(rs);
            }
        }
        const size_t groupLen = qc->numGroups == 1 ? n : qc->groupSize;
        size_t g = 0;
        size_t groupStart = 0;
        size_t groupEnd = groupLen;
        float scale = 1.f;
        uint16_t zeroPoint = 0;
        for (size_t off = 0; off < n; off += UPDATE_OP_CHUNK) {
            const size_t count = n - off < UPDATE_OP_CHUNK ? n - off : UPDATE_OP_CHUNK;
            const size_t chunkEnd = off + count;
            size_t idx = off;
            while (idx < chunkEnd) {
                if (idx == groupStart) {
                    float mn;
                    float mx;
                    rawMinMax(spec, &v, rows, raw, groupStart, groupEnd, &mn, &mx);
                    asymGroupGrid(mn, mx, qc->qBits, rm, zpStream, &scale, &zeroPoint);
                }
                const size_t runEnd = groupEnd < chunkEnd ? groupEnd : chunkEnd;
                computeRaw(spec, &v, rows, idx, runEnd - idx, raw, true);
                for (size_t i = 0; i < runEnd - idx; i++) {
                    codes[idx - off + i] = clampInt32(
                        roundByMode(raw[i] / scale, rm, rs) + (int32_t)zeroPoint, 0, qMax);
                }
                if (runEnd == groupEnd) {
                    storeCanonScale(&qc->scales[g], scale);
                    qc->zeroPoints[g] = zeroPoint;
                    g++;
                    groupStart = groupEnd;
                    groupEnd += groupLen;
                }
                idx = runEnd;
            }
            byteConversion((uint8_t *)codes, 32, target->data + off * qc->qBits / 8, qc->qBits,
                           count);
        }
        return;
    }

    /* packFloatBufferAsSym: the scale fitted to the raw absmax. */
    symQConfig_t *qc = target->quantization->qConfig;
    const symGridBounds_t grid = symGridBoundsOrExit(qc->qBits, "executeUpdateOp");
    const size_t groupLen = qc->numGroups == 1 ? n : qc->groupSize;
    size_t g = 0;
    size_t groupStart = 0;
    size_t groupEnd = groupLen;
    float scale = 1.f;
    for (size_t off = 0; off < n; off += UPDATE_OP_CHUNK) {
        const size_t count = n - off < UPDATE_OP_CHUNK ? n - off : UPDATE_OP_CHUNK;
        const size_t chunkEnd = off + count;
        size_t idx = off;
        while (idx < chunkEnd) {
            if (idx == groupStart) {
                scale = canonFitScale(rawAbsMax(spec, &v, rows, raw, groupStart, groupEnd, false),
                                      (float)grid.hi);
            }
            const size_t runEnd = groupEnd < chunkEnd ? groupEnd : chunkEnd;
            computeRaw(spec, &v, rows, idx, runEnd - idx, raw, true);
            for (size_t i = 0; i < runEnd - idx; i++) {
                codes[idx - off + i] =
                    clampInt32(roundByMode(raw[i] / scale, rm, rs), grid.lo, grid.hi);
            }
            if (runEnd == groupEnd) {
                storeCanonScale(&qc->scales[g], scale);
                g++;
                groupStart = groupEnd;
                groupEnd += groupLen;
            }
            idx = runEnd;
        }
        byteConversion((uint8_t *)codes, 32, target->data + off * qc->qBits / 8, qc->qBits, count);
    }
}

void executeUpdateOp(const opSpec_t *spec, tensor_t *target) {
    if (chunkable(spec, target)) {
        executeUpdateOpChunked(spec, target);
        return;
    }
    executeOp(spec, target);
}
