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

/* Elements per chunk. The funnel's OUT_WRITE pack (packFloatBufferAsSym) packs in chunks of this
 * size from offset 0, so the chunked pack makes the same byteConversion calls; a multiple of 8, so
 * every chunk starts on a byte and no chunk's write touches another chunk's codes. */
#define UPDATE_OP_CHUNK ODT_CONVERSION_CHUNK_ELEMS

/* Codes unpacked per call when an operand is read from an element offset. */
#define UPDATE_OP_DECODE 64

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

static bool chunkable(const opSpec_t *spec, tensor_t *target) {
    qtype_t targetType = target->quantization->type;
    if (targetType != FLOAT32 && targetType != SYM) {
        return false;
    }
    if (calcNumberOfElementsByTensor(target) == 0) {
        return false;
    }
    bool packed = targetType == SYM;
    for (size_t i = 0; i < spec->nInputs; i++) {
        qtype_t type = spec->inputs[i]->quantization->type;
        if (type != FLOAT32 && type != SYM && type != ASYM) {
            return false;
        }
        /* executeOp fails fast on it: leave it to executeOp. */
        if (numGroupsOf(spec->inputs[i]) > 1 && spec->groupedSymOperandPos != i + 1) {
            return false;
        }
        packed = packed || type != FLOAT32;
    }
    return packed;
}

/* The scale and zero point of group g of a SYM or ASYM operand, as its config holds them now. */
static float operandGroupScale(const tensor_t *t, size_t g) {
    if (t->quantization->type == SYM) {
        return loadCanonScale(&((const symQConfig_t *)t->quantization->qConfig)->scales[g]);
    }
    return loadCanonScale(&((const asymQConfig_t *)t->quantization->qConfig)->scales[g]);
}

static int32_t operandGroupZeroPoint(const tensor_t *t, size_t g) {
    if (t->quantization->type == SYM) {
        return 0;
    }
    return (int32_t)((const asymQConfig_t *)t->quantization->qConfig)->zeroPoints[g];
}

/* Elements [off, off + count) of a SYM or ASYM operand as floats, each under its group's grid:
 * the expressions of convertSymTensorToFloat32Tensor and convertAsymTensorToFloatTensor, which
 * the funnel stages with. Read from bit off * qBits, so a range may start mid-byte. */
static void decodeRange(const tensor_t *t, size_t off, size_t count, float *out) {
    const bool sym = t->quantization->type == SYM;
    const symQConfig_t *symQC = t->quantization->qConfig;
    const asymQConfig_t *asymQC = t->quantization->qConfig;
    const size_t bits = sym ? symQC->qBits : asymQC->qBits;
    const size_t numGroups = sym ? symQC->numGroups : asymQC->numGroups;
    const size_t groupSize = sym ? symQC->groupSize : asymQC->groupSize;

    size_t g = numGroups == 1 ? 0 : off / groupSize;
    size_t groupEnd = numGroups == 1 ? SIZE_MAX : (g + 1) * groupSize;
    float scale = operandGroupScale(t, g);
    int32_t zp = operandGroupZeroPoint(t, g);
    int32_t codes[UPDATE_OP_DECODE];
    for (size_t done = 0; done < count;) {
        size_t piece = count - done < UPDATE_OP_DECODE ? count - done : UPDATE_OP_DECODE;
        size_t first = off + done;
        size_t bit = first * bits;
        if (sym) {
            unpackSignExtend(t->data + bit / 8, bits, bit % 8, codes, piece);
        } else {
            unpackZeroExtend(t->data + bit / 8, bits, bit % 8, codes, piece);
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
            if (sym) {
                for (; i < runEnd; i++) {
                    out[done + i] = (float)codes[i] * scale;
                }
            } else {
                for (; i < runEnd; i++) {
                    out[done + i] = (float)(codes[i] - zp) * scale;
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
} chunkViews_t;

static void initChunkViews(const opSpec_t *spec, chunkViews_t *v) {
    v->dims[0] = 0;
    v->order[0] = 0;
    setShape(&v->shape, v->dims, 1, v->order);
    initFloat32Quantization(&v->floatQ);
    for (size_t i = 0; i < spec->nInputs; i++) {
        setTensorValues(&v->operand[i], NULL, &v->shape, &v->floatQ, NULL);
        v->ops[i] = &v->operand[i];
    }
    setTensorValues(&v->raw, NULL, &v->shape, &v->floatQ, NULL);
}

/* The op's raw values of elements [off, off + count) (count <= UPDATE_OP_CHUNK) into rawOut:
 * FLOAT32 operands are read in place, packed ones decoded into their row. Writes nothing else. */
static void computeRaw(const opSpec_t *spec, chunkViews_t *v,
                       float rows[EXECUTE_OP_MAX_INPUTS][UPDATE_OP_CHUNK], size_t off, size_t count,
                       float *rawOut) {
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
    spec->kernel(v->ops, spec->nInputs, &v->raw, NULL, spec->ctx, NULL);
}

/* The absmax of the raw over [start, end), recomputed chunk by chunk: findAbsMaxFloat's rule
 * (seeded with the first element, then every strictly larger |v|), so NaNs land as they do there.
 */
static float rawAbsMax(const opSpec_t *spec, chunkViews_t *v,
                       float rows[EXECUTE_OP_MAX_INPUTS][UPDATE_OP_CHUNK], float *raw, size_t start,
                       size_t end) {
    float absMax = 0.f;
    for (size_t off = start; off < end; off += UPDATE_OP_CHUNK) {
        size_t count = end - off < UPDATE_OP_CHUNK ? end - off : UPDATE_OP_CHUNK;
        computeRaw(spec, v, rows, off, count, raw);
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

/* Out of line: the chunk buffers live only on this path, never under executeOp's own staging. */
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static void executeUpdateOpChunked(const opSpec_t *spec, tensor_t *target) {
    const size_t n = calcNumberOfElementsByTensor(target);
    float rows[EXECUTE_OP_MAX_INPUTS][UPDATE_OP_CHUNK];
    float raw[UPDATE_OP_CHUNK];
    chunkViews_t v;
    initChunkViews(spec, &v);

    if (target->quantization->type == FLOAT32) {
        /* The funnel's aliased raw: the kernel writes the target itself, elementwise. */
        for (size_t off = 0; off < n; off += UPDATE_OP_CHUNK) {
            size_t count = n - off < UPDATE_OP_CHUNK ? n - off : UPDATE_OP_CHUNK;
            computeRaw(spec, &v, rows, off, count, (float *)target->data + off);
        }
        return;
    }

    /* packFloatBufferAsSym under the op's rounding (the funnel swaps it into the target's slot):
     * per target group the scale fitted to the raw absmax, then one rounding per element in
     * element order from the OUT stream. A group's new scale is stored once its last element is
     * read, so every element is read under its old scale. */
    symQConfig_t *qc = target->quantization->qConfig;
    const symGridBounds_t grid = symGridBoundsOrExit(qc->qBits, "executeUpdateOp");
    const roundingMode_t rm = spec->arithmetic.roundingMode;
    rngStream_t outStorage;
    rngStream_t *rs = NULL;
    if (spec->key != NULL) {
        outStorage = rngOpen(rngFold(*spec->key, RNG_TAG_OUT, 0u));
        rs = &outStorage;
    }
    const size_t groupLen = qc->numGroups == 1 ? n : qc->groupSize;
    size_t g = 0;
    size_t groupStart = 0;
    size_t groupEnd = groupLen;
    float scale = 1.f;
    int32_t codes[UPDATE_OP_CHUNK];
    for (size_t off = 0; off < n; off += UPDATE_OP_CHUNK) {
        const size_t count = n - off < UPDATE_OP_CHUNK ? n - off : UPDATE_OP_CHUNK;
        const size_t chunkEnd = off + count;
        size_t idx = off;
        while (idx < chunkEnd) {
            if (idx == groupStart) {
                scale = canonFitScale(rawAbsMax(spec, &v, rows, raw, groupStart, groupEnd),
                                      (float)grid.hi);
            }
            const size_t runEnd = groupEnd < chunkEnd ? groupEnd : chunkEnd;
            computeRaw(spec, &v, rows, idx, runEnd - idx, raw);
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
