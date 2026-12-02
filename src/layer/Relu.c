#define SOURCE_FILE "RELU"

#include <stdlib.h>
#include <string.h>

#include "ArithmeticType.h"
#include "BfpKernelSupport.h"
#include "CodeWire.h"
#include "Common.h"
#include "Comparison.h"
#include "DTypes.h"
#include "Layer.h"
#include "Quantization.h"
#include "Relu.h"
#include "Rounding.h"
#include "ScaleCanon.h"
#include "Tensor.h"
#include "TensorConversion.h"

static bool reluIsArithmetic(arithmeticType_t type) {
    return type == ARITH_FLOAT32 || type == ARITH_SYM_INT32 || type == ARITH_BFP;
}

void reluValidateConfig(const reluConfig_t *cfg, const char *who) {
    if (!reluIsArithmetic(cfg->forwardMath.type) || !reluIsArithmetic(cfg->propLossMath.type)) {
        PRINT_ERROR("%s: forwardMath and propLossMath must be ARITH_FLOAT32, ARITH_SYM_INT32 or "
                    "ARITH_BFP (got %d, %d)",
                    who, (int)cfg->forwardMath.type, (int)cfg->propLossMath.type);
        exit(1);
    }
}

/* This path operates directly on storage; admit compatible wire dtypes before applying it. Each
 * arithmetic reads its own storage dtype: FLOAT32 floats, the SYM class (SYM_INT32, SYM, ASYM)
 * as codes, BFP packed codes. The last two wires are the code copy's source and destination. */
static void reluRequireWireTypes(tensor_t *const *wires, size_t n, arithmeticType_t math,
                                 const char *where) {
    if (math == ARITH_SYM_INT32) {
        for (size_t w = 0; w < n; w++) {
            codeWireRequire(wires[w], where, w);
        }
        codeWireRequirePair(wires[n - 2u], wires[n - 1u], where);
        return;
    }
    static const qtype_t wireType[] = {[ARITH_FLOAT32] = FLOAT32, [ARITH_BFP] = BFP};
    for (size_t w = 0; w < n; w++) {
        if (wires[w]->quantization->type != wireType[math]) {
            PRINT_ERROR("%s: arithmetic %d requires dtype %d wires, wire %zu has dtype %d", where,
                        (int)math, (int)wireType[math], w, (int)wires[w]->quantization->type);
            exit(1);
        }
    }
}

/* Clamps every code below the zero code up to it; the output keeps the input's grid. */
static void reluForwardCodes(tensor_t *input, tensor_t *output) {
    size_t n = calcNumberOfElementsByTensor(input);
    int32_t zero = codeWireZero(input);
    int32_t buf[ODT_CONVERSION_CHUNK_ELEMS];
    for (size_t off = 0; off < n; off += ODT_CONVERSION_CHUNK_ELEMS) {
        size_t count = codeWireChunk(n, off);
        const int32_t *in = codeWireLoad(input, off, count, buf);
        int32_t *out = codeWireTarget(output, off, buf);
        for (size_t i = 0; i < count; i++) {
            out[i] = in[i] < zero ? zero : in[i];
        }
        codeWireCommit(output, off, count, out);
    }
    codeWireCopyGrid(input, output);
}

void reluForward(layer_t *reluLayer, tensor_t *input, tensor_t *output, const layerExec_t *exec) {
    reluConfig_t *reluConfig = reluLayer->config->relu;
    arithmeticType_t math = reluConfig->forwardMath.type;
    reluRequireWireTypes((tensor_t *[]){input, output}, 2, math, "ReLU forward");

    switch (math) {
    case ARITH_FLOAT32:
        gteFloatValue(input, 0, 0, output);
        break;
    case ARITH_SYM_INT32:
        reluForwardCodes(input, output);
        break;
    case ARITH_BFP:
        bfpRequireSameGeometry(input->quantization->qConfig, calcNumberOfElementsByTensor(input),
                               output->quantization->qConfig, calcNumberOfElementsByTensor(output),
                               "ReLU forward BFP");
        gteBfpZero(input, output);
        break;
    }
}

/* ---- RELU6 ------------------------------------------------------------------------------ */

#define RELU6_CEILING 6

static void relu6ForwardFloat(tensor_t *input, tensor_t *output) {
    size_t numberOfElements = calcNumberOfElementsByTensor(input);
    const float *in = (const float *)input->data;
    float *out = (float *)output->data;
    for (size_t i = 0; i < numberOfElements; i++) {
        float v = in[i];
        out[i] = v < 0.f ? 0.f : (v > (float)RELU6_CEILING ? (float)RELU6_CEILING : v);
    }
}

/* The code of 6 on the grid of scale s. A tiny s puts 6 / s past int32, so it saturates in float
 * before the conversion; a ceiling above the wire's qMax then never fires. */
static int32_t relu6SymCeiling(float scale) {
    float c = (float)RELU6_CEILING / scale;
    if (c >= 2147483648.0f) {
        return INT32_MAX;
    }
    return roundHalfAway(c);
}

/* The code of 6 in a block of exponent E: an exact left shift for E <= 0, a half-away right shift
 * for E > 0. When 6 lies above the block's range the ceiling saturates at qMax + 1, so the forward
 * clamps nothing and the backward (x < ceiling) keeps the block maximum, whose value is below 6.
 * mantissaBits <= 16, so from a shift of 16 on the code exceeds every qMax and is never formed. */
static int32_t relu6BfpCeiling(const bfpQConfig_t *qC, size_t group) {
    int32_t qMax = (int32_t)((1u << (qC->mantissaBits - 1u)) - 1u);
    int e = (int)qC->exponents[group] - (int)bfpExponentBias(qC);
    int32_t c;
    if (e > 0) {
        c = bfpShrHalfAway(RELU6_CEILING, (unsigned)e);
    } else if (-e >= 16) {
        return qMax + 1;
    } else {
        c = (int32_t)RELU6_CEILING << (unsigned)(-e);
    }
    return c > qMax ? qMax + 1 : c;
}

/* Clamps codes per block at that block's ceiling and copies the exponents (the grid stays valid,
 * as for Relu). The ceiling is recomputed only when the walk enters a new block. */
static void relu6ForwardBfp(tensor_t *input, tensor_t *output) {
    size_t numberOfElements = calcNumberOfElementsByTensor(input);
    const bfpQConfig_t *inQC = input->quantization->qConfig;
    bfpQConfig_t *outQC = output->quantization->qConfig;

    bfpGroupRange_t range = {0};
    size_t ceilingGroup = SIZE_MAX;
    int32_t ceiling = 0;
    int32_t codes[ODT_CONVERSION_CHUNK_ELEMS];
    for (size_t off = 0; off < numberOfElements; off += ODT_CONVERSION_CHUNK_ELEMS) {
        size_t count = numberOfElements - off < ODT_CONVERSION_CHUNK_ELEMS
                           ? numberOfElements - off
                           : ODT_CONVERSION_CHUNK_ELEMS;
        unpackSignExtend((const uint8_t *)input->data + off * inQC->mantissaBits / 8,
                         inQC->mantissaBits, 0, codes, count);
        for (size_t i = 0; i < count; i++) {
            size_t group = bfpGroupAt(&range, inQC, off + i);
            if (group != ceilingGroup) {
                ceilingGroup = group;
                ceiling = relu6BfpCeiling(inQC, group);
            }
            if (codes[i] < 0) {
                codes[i] = 0;
            } else if (codes[i] > ceiling) {
                codes[i] = ceiling;
            }
        }
        byteConversion((uint8_t *)codes, 32,
                       (uint8_t *)output->data + off * outQC->mantissaBits / 8, outQC->mantissaBits,
                       count);
    }
    memcpy(outQC->exponents, inQC->exponents, inQC->numGroups);
}

/* Clamps codes to [z, z + c6], c6 the code of 6 on the input's scale; z + c6 saturates at the
 * top code, where the ceiling never fires. The output keeps the input's grid. */
static void relu6ForwardCodes(tensor_t *input, tensor_t *output) {
    size_t n = calcNumberOfElementsByTensor(input);
    int32_t zero = codeWireZero(input);
    int32_t top = codeWireTopCode(input);
    int32_t c6 = relu6SymCeiling(codeWireScale(input));
    int32_t ceiling = c6 > top - zero ? top : zero + c6;
    int32_t buf[ODT_CONVERSION_CHUNK_ELEMS];
    for (size_t off = 0; off < n; off += ODT_CONVERSION_CHUNK_ELEMS) {
        size_t count = codeWireChunk(n, off);
        const int32_t *in = codeWireLoad(input, off, count, buf);
        int32_t *out = codeWireTarget(output, off, buf);
        for (size_t i = 0; i < count; i++) {
            out[i] = in[i] < zero ? zero : (in[i] > ceiling ? ceiling : in[i]);
        }
        codeWireCommit(output, off, count, out);
    }
    codeWireCopyGrid(input, output);
}

void relu6Forward(layer_t *layer, tensor_t *input, tensor_t *output, const layerExec_t *exec) {
    arithmeticType_t math = layer->config->relu->forwardMath.type;
    reluRequireWireTypes((tensor_t *[]){input, output}, 2, math, "ReLU6 forward");

    switch (math) {
    case ARITH_FLOAT32:
        relu6ForwardFloat(input, output);
        break;
    case ARITH_SYM_INT32:
        relu6ForwardCodes(input, output);
        break;
    case ARITH_BFP:
        bfpRequireSameGeometry(input->quantization->qConfig, calcNumberOfElementsByTensor(input),
                               output->quantization->qConfig, calcNumberOfElementsByTensor(output),
                               "ReLU6 forward BFP");
        relu6ForwardBfp(input, output);
        break;
    }
}

/* ---- Relu-family backward ----------------------------------------------------------------
 * dx = dy where the forward input passes the mask, else dy's zero. The mask reads the forward
 * input in its own dtype; the copy runs in dy's, and dx carries dy's config (remat D63), so
 * neither follows propLossMath. dx may share dy's bytes when both have one code width (FLOAT32,
 * or SYM-class codes of one width; see CodeWire.h); a wider dx must not alias dy. A BFP pair
 * needs one geometry and disjoint storage. */

typedef struct reluMask {
    const tensor_t *x;
    bool hasCeiling;
    int32_t zero;    /* SYM class: the forward input's zero code */
    int32_t ceiling; /* SYM class: the code distance of 6 above zero; BFP: per block */
    bfpGroupRange_t range;
    size_t ceilingGroup;
} reluMask_t;

static reluMask_t reluMaskInit(const tensor_t *x, bool hasCeiling, const char *where) {
    reluMask_t mk = {.x = x, .hasCeiling = hasCeiling, .ceilingGroup = SIZE_MAX};
    qtype_t type = x->quantization->type;
    if (codeWireIsSymClass(type)) {
        codeWireRequire(x, where, 0);
        mk.zero = codeWireZero(x);
        mk.ceiling = hasCeiling ? relu6SymCeiling(codeWireScale(x)) : 0;
    } else if (type != FLOAT32 && type != BFP) {
        PRINT_ERROR("%s: the forward input is FLOAT32, the SYM class or BFP, got dtype %d", where,
                    (int)type);
        exit(1);
    }
    return mk;
}

/* keep[i] for elements off .. off + count - 1; count <= ODT_CONVERSION_CHUNK_ELEMS. */
static void reluMaskChunk(reluMask_t *mk, size_t off, size_t count, bool *keep) {
    const tensor_t *x = mk->x;
    switch (x->quantization->type) {
    case FLOAT32: {
        const float *v = (const float *)x->data + off;
        for (size_t i = 0; i < count; i++) {
            keep[i] = v[i] > 0.f && (!mk->hasCeiling || v[i] < (float)RELU6_CEILING);
        }
        return;
    }
    case BFP: {
        const bfpQConfig_t *qC = x->quantization->qConfig;
        int32_t codes[ODT_CONVERSION_CHUNK_ELEMS];
        unpackSignExtend((const uint8_t *)x->data + off * qC->mantissaBits / 8, qC->mantissaBits, 0,
                         codes, count);
        for (size_t i = 0; i < count; i++) {
            bool below = true;
            if (mk->hasCeiling) {
                size_t group = bfpGroupAt(&mk->range, qC, off + i);
                if (group != mk->ceilingGroup) {
                    mk->ceilingGroup = group;
                    mk->ceiling = relu6BfpCeiling(qC, group);
                }
                below = codes[i] < mk->ceiling;
            }
            keep[i] = codes[i] > 0 && below;
        }
        return;
    }
    default: { /* the SYM class */
        int32_t buf[ODT_CONVERSION_CHUNK_ELEMS];
        const int32_t *codes = codeWireLoad(x, off, count, buf);
        for (size_t i = 0; i < count; i++) {
            int32_t above = codes[i] - mk->zero; /* |codes| <= 2^16 for ASYM: no overflow */
            keep[i] = above > 0 && (!mk->hasCeiling || above < mk->ceiling);
        }
        return;
    }
    }
}

static bool reluSameDomain(qtype_t a, qtype_t b) {
    return a == b || (codeWireIsSymClass(a) && codeWireIsSymClass(b));
}

/* Plain ReLU with BFP x and dy. Out of line so the integer-only training path can be checked
 * apart from the float and ReLU6 arms of reluBackwardGeneral. The caller validates the wires. */
static __attribute__((noinline)) void reluBackwardBfp(const tensor_t *x, const tensor_t *dy,
                                                      tensor_t *dx, size_t n) {
    const bfpQConfig_t *xQC = x->quantization->qConfig;
    const bfpQConfig_t *dyQC = dy->quantization->qConfig;
    const bfpQConfig_t *dxQC = dx->quantization->qConfig;
    bool keep[ODT_CONVERSION_CHUNK_ELEMS];
    int32_t buf[ODT_CONVERSION_CHUNK_ELEMS];
    for (size_t off = 0; off < n; off += ODT_CONVERSION_CHUNK_ELEMS) {
        size_t count = codeWireChunk(n, off);
        unpackSignExtend((const uint8_t *)x->data + off * xQC->mantissaBits / 8, xQC->mantissaBits,
                         0, buf, count);
        for (size_t i = 0; i < count; i++) {
            keep[i] = buf[i] > 0;
        }
        unpackSignExtend((const uint8_t *)dy->data + off * dyQC->mantissaBits / 8,
                         dyQC->mantissaBits, 0, buf, count);
        for (size_t i = 0; i < count; i++) {
            buf[i] = keep[i] ? buf[i] : 0;
        }
        byteConversion((uint8_t *)buf, 32, (uint8_t *)dx->data + off * dxQC->mantissaBits / 8,
                       dxQC->mantissaBits, count);
    }
    memcpy(((bfpQConfig_t *)dxQC)->exponents, dyQC->exponents, dyQC->numGroups);
}

/* Every other dtype pair, and ReLU6. Out of line so its float arms stay out of the caller. */
static __attribute__((noinline)) void reluBackwardGeneral(tensor_t *x, tensor_t *dy, tensor_t *dx,
                                                          size_t n, bool hasCeiling,
                                                          const char *where) {
    qtype_t type = dy->quantization->type;
    reluMask_t mk = reluMaskInit(x, hasCeiling, where);
    int32_t dyZero = codeWireIsSymClass(type) ? codeWireZero(dy) : 0;
    bool keep[ODT_CONVERSION_CHUNK_ELEMS];
    int32_t buf[ODT_CONVERSION_CHUNK_ELEMS];
    for (size_t off = 0; off < n; off += ODT_CONVERSION_CHUNK_ELEMS) {
        size_t count = codeWireChunk(n, off);
        reluMaskChunk(&mk, off, count, keep);
        if (type == FLOAT32) {
            const float *g = (const float *)dy->data + off;
            float *out = (float *)dx->data + off;
            for (size_t i = 0; i < count; i++) {
                out[i] = keep[i] ? g[i] : 0.f;
            }
        } else if (type == BFP) {
            const bfpQConfig_t *dyQC = dy->quantization->qConfig;
            const bfpQConfig_t *dxQC = dx->quantization->qConfig;
            unpackSignExtend((const uint8_t *)dy->data + off * dyQC->mantissaBits / 8,
                             dyQC->mantissaBits, 0, buf, count);
            for (size_t i = 0; i < count; i++) {
                buf[i] = keep[i] ? buf[i] : 0;
            }
            byteConversion((uint8_t *)buf, 32, (uint8_t *)dx->data + off * dxQC->mantissaBits / 8,
                           dxQC->mantissaBits, count);
        } else {
            const int32_t *g = codeWireLoad(dy, off, count, buf);
            int32_t *out = codeWireTarget(dx, off, buf);
            for (size_t i = 0; i < count; i++) {
                out[i] = keep[i] ? g[i] : dyZero;
            }
            codeWireCommit(dx, off, count, out);
        }
    }
    if (type == BFP) {
        const bfpQConfig_t *dyQC = dy->quantization->qConfig;
        memcpy(((bfpQConfig_t *)dx->quantization->qConfig)->exponents, dyQC->exponents,
               dyQC->numGroups);
    } else if (type != FLOAT32) {
        codeWireCopyGrid(dy, dx);
    }
}

static void reluFamilyBackward(tensor_t *x, tensor_t *dy, tensor_t *dx, bool hasCeiling,
                               const char *where) {
    size_t n = calcNumberOfElementsByTensor(x);
    qtype_t type = dy->quantization->type;
    if (!reluSameDomain(type, dx->quantization->type)) {
        PRINT_ERROR("%s: dy and dx must share a dtype (the SYM class pairs as codes), got dtypes "
                    "%d and %d",
                    where, (int)type, (int)dx->quantization->type);
        exit(1);
    }
    if (calcNumberOfElementsByTensor(dy) != n) {
        PRINT_ERROR("%s: dy has %zu elements, the forward input %zu", where,
                    calcNumberOfElementsByTensor(dy), n);
        exit(1);
    }
    if (codeWireIsSymClass(type)) {
        codeWireRequire(dy, where, 1);
        codeWireRequire(dx, where, 2);
        codeWireRequirePair(dy, dx, where);
    } else if (type == BFP) {
        bfpRequireSameGeometry(dy->quantization->qConfig, n, dx->quantization->qConfig,
                               calcNumberOfElementsByTensor(dx), where);
    } else if (type != FLOAT32) {
        PRINT_ERROR("%s: dy is FLOAT32, the SYM class or BFP, got dtype %d", where, (int)type);
        exit(1);
    }
    if (type == BFP && x->quantization->type == BFP && !hasCeiling) {
        reluBackwardBfp(x, dy, dx, n);
        return;
    }
    reluBackwardGeneral(x, dy, dx, n, hasCeiling, where);
}

void reluBackward(layer_t *reluLayer, tensor_t *forwardInput, tensor_t *loss, tensor_t *propLoss,
                  const layerExec_t *exec) {
    (void)reluLayer;
    (void)exec;
    reluFamilyBackward(forwardInput, loss, propLoss, false, "ReLU backward");
}

void relu6Backward(layer_t *layer, tensor_t *forwardInput, tensor_t *loss, tensor_t *propLoss,
                   const layerExec_t *exec) {
    (void)layer;
    (void)exec;
    reluFamilyBackward(forwardInput, loss, propLoss, true, "ReLU6 backward");
}

void reluCalcOutputShape(layer_t *reluLayer, shape_t *inputShape, shape_t *outputShape) {
    memcpy(outputShape->dimensions, inputShape->dimensions,
           inputShape->numberOfDimensions * sizeof(size_t));
    memcpy(outputShape->orderOfDimensions, inputShape->orderOfDimensions,
           inputShape->numberOfDimensions * sizeof(size_t));
    outputShape->numberOfDimensions = inputShape->numberOfDimensions;
}
