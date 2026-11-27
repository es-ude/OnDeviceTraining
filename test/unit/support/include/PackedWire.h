#ifndef ODT_TEST_PACKED_WIRE_H
#define ODT_TEST_PACKED_WIRE_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "Quantization.h"
#include "Tensor.h"
#include "TensorConversion.h"
#include "TestScale.h"
#include "unity.h"

/* A rank-1 per-tensor packed SYM or ASYM wire on the stack, for layer tests that feed codes
 * straight into an out-of-funnel layer. The bytes, the shape and the qConfig live in the
 * struct, so nothing is freed. */
#define PACKED_WIRE_MAX_ELEMS 64u

typedef struct packedWire {
    size_t dims[1];
    size_t order[1];
    shape_t shape;
    odtScale_t scale;
    uint16_t zeroPoint;
    symQConfig_t symQc;
    asymQConfig_t asymQc;
    quantization_t q;
    tensor_t t;
    uint8_t bytes[PACKED_WIRE_MAX_ELEMS * 2u];
} packedWire_t;

/* n codes packed at qBits (SYM: two's complement, ASYM: unsigned) at scale s; zeroPoint is
 * ASYM's and ignored for SYM. s must be canonical (odtTestScale). */
static inline tensor_t *packedWireInit(packedWire_t *w, qtype_t type, uint8_t qBits,
                                       const int32_t *codes, size_t n, float s,
                                       uint16_t zeroPoint) {
    TEST_ASSERT_TRUE(n <= PACKED_WIRE_MAX_ELEMS && qBits <= 16u);
    TEST_ASSERT_TRUE(type == SYM || type == ASYM);
    w->dims[0] = n;
    w->order[0] = 0;
    w->shape =
        (shape_t){.dimensions = w->dims, .numberOfDimensions = 1, .orderOfDimensions = w->order};
    w->scale = odtTestScale(s);
    w->zeroPoint = zeroPoint;
    if (type == SYM) {
        w->symQc = (symQConfig_t){.scales = &w->scale,
                                  .numGroups = 1,
                                  .groupSize = 0,
                                  .roundingMode = HALF_AWAY,
                                  .qBits = qBits};
        initSymQuantization(&w->symQc, &w->q);
    } else {
        w->asymQc = (asymQConfig_t){.scales = &w->scale,
                                    .zeroPoints = &w->zeroPoint,
                                    .numGroups = 1,
                                    .groupSize = 0,
                                    .qBits = qBits,
                                    .roundingMode = HALF_AWAY};
        initAsymQuantization(&w->asymQc, &w->q);
    }
    memset(w->bytes, 0, sizeof w->bytes);
    int32_t copy[PACKED_WIRE_MAX_ELEMS];
    memcpy(copy, codes, n * sizeof(int32_t));
    byteConversion((uint8_t *)copy, 32, w->bytes, qBits, n);
    setTensorValues(&w->t, w->bytes, &w->shape, &w->q, NULL);
    return &w->t;
}

/* The wire's n codes, widened to int32 (sign-extended for SYM, zero-extended for ASYM). */
static inline void packedWireCodes(const packedWire_t *w, int32_t *out) {
    if (w->q.type == SYM) {
        unpackSignExtend(w->bytes, w->symQc.qBits, 0, out, w->dims[0]);
    } else {
        unpackZeroExtend(w->bytes, w->asymQc.qBits, 0, out, w->dims[0]);
    }
}

static inline float packedWireScale(const packedWire_t *w) {
    return odtScaleToFloat(w->scale);
}

#endif /* ODT_TEST_PACKED_WIRE_H */
