#ifndef ODT_CODE_WIRE_H
#define ODT_CODE_WIRE_H

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "Common.h"
#include "Quantization.h"
#include "ScaleCanon.h"
#include "Tensor.h"
#include "TensorConversion.h"

/* The code domain of the SYM class: SYM_INT32 (int32 codes), packed SYM (signed qBits codes) and
 * ASYM (unsigned qBits codes, value = (code - z) * s). The scale-transparent layers (Relu, Relu6,
 * Dropout) rewrite codes and carry the grid through these helpers, so a packed wire costs its
 * packed width and needs no element-sized scratch, while a SYM_INT32 wire is read and written in
 * place. Per-tensor wires only (codeWireRequire). Callers stream in chunks of
 * ODT_CONVERSION_CHUNK_ELEMS from offset 0, so every chunk starts on a byte. An in-place alias (dx
 * over dy) is safe only when both wires have one code width: each chunk then writes just the bytes
 * it read. A wider destination overwrites source bytes no chunk has read yet, so the caller must
 * not alias such a pair (the remat plan aliases only equal-dtype, equal-size FLOAT32 and SYM_INT32
 * wires). */

static inline bool codeWireIsSymClass(qtype_t type) {
    return type == SYM_INT32 || type == SYM || type == ASYM;
}

/* The code of value 0: the ASYM zero point, else 0. */
static inline int32_t codeWireZero(const tensor_t *t) {
    if (t->quantization->type != ASYM) {
        return 0;
    }
    return (int32_t)((const asymQConfig_t *)t->quantization->qConfig)->zeroPoints[0];
}

/* The largest code an ASYM wire holds, 2^qBits - 1; INT32_MAX for the signed dtypes, whose clamps
 * never reach their top. */
static inline int32_t codeWireTopCode(const tensor_t *t) {
    if (t->quantization->type != ASYM) {
        return INT32_MAX;
    }
    return (int32_t)((1u << ((const asymQConfig_t *)t->quantization->qConfig)->qBits) - 1u);
}

static inline float codeWireScale(const tensor_t *t) {
    const void *qc = t->quantization->qConfig;
    switch (t->quantization->type) {
    case SYM_INT32:
        return loadCanonScale(&((const symInt32QConfig_t *)qc)->scale);
    case SYM:
        return loadCanonScale(&((const symQConfig_t *)qc)->scales[0]);
    default:
        return loadCanonScale(&((const asymQConfig_t *)qc)->scales[0]);
    }
}

static inline void codeWireSetScale(tensor_t *t, float s) {
    void *qc = t->quantization->qConfig;
    switch (t->quantization->type) {
    case SYM_INT32:
        storeCanonScale(&((symInt32QConfig_t *)qc)->scale, s);
        return;
    case SYM:
        storeCanonScale(&((symQConfig_t *)qc)->scales[0], s);
        return;
    default:
        storeCanonScale(&((asymQConfig_t *)qc)->scales[0], s);
        return;
    }
}

/* dst takes src's grid: the scale, and for an ASYM pair the zero point. */
static inline void codeWireCopyGrid(const tensor_t *src, tensor_t *dst) {
    codeWireSetScale(dst, codeWireScale(src));
    if (dst->quantization->type == ASYM) {
        ((asymQConfig_t *)dst->quantization->qConfig)->zeroPoints[0] =
            ((const asymQConfig_t *)src->quantization->qConfig)->zeroPoints[0];
    }
}

static inline uint8_t codeWireBits(const tensor_t *t) {
    const void *qc = t->quantization->qConfig;
    switch (t->quantization->type) {
    case SYM:
        return ((const symQConfig_t *)qc)->qBits;
    case ASYM:
        return ((const asymQConfig_t *)qc)->qBits;
    default:
        return 32u;
    }
}

/* Codes [off, off + count) as int32: a SYM_INT32 wire's own storage (no copy), else unpacked into
 * buf (sign-extended for SYM, zero-extended for ASYM). */
static inline const int32_t *codeWireLoad(const tensor_t *t, size_t off, size_t count,
                                          int32_t *buf) {
    uint8_t bits = codeWireBits(t);
    const uint8_t *src = t->data + off * bits / 8u;
    switch (t->quantization->type) {
    case SYM_INT32:
        return (const int32_t *)src;
    case SYM:
        unpackSignExtend(src, bits, 0, buf, count);
        return buf;
    default:
        unpackZeroExtend(src, bits, 0, buf, count);
        return buf;
    }
}

/* Where the codes of [off, ...) are written: a SYM_INT32 wire's own storage, else buf, which
 * codeWireCommit then packs. buf may be the buffer a load of the same chunk filled: the callers
 * read and write each index once, in that order. */
static inline int32_t *codeWireTarget(tensor_t *t, size_t off, int32_t *buf) {
    return t->quantization->type == SYM_INT32 ? (int32_t *)t->data + off : buf;
}

/* Packs the codes codeWireTarget handed out into a packed wire, keeping their low qBits (the
 * caller's codes fit); a SYM_INT32 wire already holds them. */
static inline void codeWireCommit(tensor_t *t, size_t off, size_t count, int32_t *codes) {
    if (t->quantization->type == SYM_INT32) {
        return;
    }
    uint8_t bits = codeWireBits(t);
    byteConversion((uint8_t *)codes, 32, t->data + off * bits / 8u, bits, count);
}

static inline size_t codeWireChunk(size_t n, size_t off) {
    return n - off < ODT_CONVERSION_CHUNK_ELEMS ? n - off : ODT_CONVERSION_CHUNK_ELEMS;
}

/* Exits unless t is a per-tensor SYM-class wire. */
static inline void codeWireRequire(const tensor_t *t, const char *where, size_t index) {
    qtype_t type = t->quantization->type;
    if (!codeWireIsSymClass(type)) {
        PRINT_ERROR("%s: ARITH_SYM_INT32 reads the SYM class (SYM_INT32, SYM, ASYM), wire %zu has "
                    "dtype %d",
                    where, index, (int)type);
        exit(1);
    }
    size_t groups = type == SYM    ? ((const symQConfig_t *)t->quantization->qConfig)->numGroups
                    : type == ASYM ? ((const asymQConfig_t *)t->quantization->qConfig)->numGroups
                                   : 1u;
    if (groups != 1u) {
        PRINT_ERROR("%s: wire %zu is grouped (%zu groups); a code-domain layer reads per-tensor "
                    "wires only",
                    where, index, groups);
        exit(1);
    }
}

/* A code copy from src into dst keeps the zero point, so an ASYM wire pairs only with an ASYM
 * one; SYM_INT32 and SYM both have zero point 0 and pair freely. Widths are table init's check
 * (requireTransparentCopyWidth). */
static inline void codeWireRequirePair(const tensor_t *src, const tensor_t *dst,
                                       const char *where) {
    if ((src->quantization->type == ASYM) != (dst->quantization->type == ASYM)) {
        PRINT_ERROR("%s: an ASYM wire pairs only with an ASYM wire (its codes carry a zero point), "
                    "got dtypes %d and %d",
                    where, (int)src->quantization->type, (int)dst->quantization->type);
        exit(1);
    }
}

#endif /* ODT_CODE_WIRE_H */
