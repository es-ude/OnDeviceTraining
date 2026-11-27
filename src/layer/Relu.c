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

/* Alias-capable: propLoss may share loss's bytes (same-index read-then-write),
 * as an in-place dx plan binds them. */
static void reluBackwardFloat(tensor_t *forwardInput, tensor_t *loss, tensor_t *propLoss) {
    size_t numberOfElements = calcNumberOfElementsByTensor(forwardInput);

    float *inputArray = (float *)forwardInput->data;
    float *gradOutArray = (float *)loss->data;
    float *gradInArray = (float *)propLoss->data;

    for (size_t i = 0; i < numberOfElements; i++) {
        if (inputArray[i] <= 0) {
            gradInArray[i] = 0;
        } else {
            gradInArray[i] = gradOutArray[i];
        }
    }
}

/* The SYM-class backward of the Relu family: dx = dy where the forward input's code lies strictly
 * above its zero code (and, with a ceiling, strictly below zero + ceiling), else dy's zero code; dx
 * takes dy's grid. Alias-capable: propLoss may share loss's bytes, and each wire keeps its own
 * qConfig. The forward input may be on any SYM-class grid. */
static void reluFamilyBackwardCodes(tensor_t *forwardInput, tensor_t *loss, tensor_t *propLoss,
                                    bool hasCeiling, int32_t ceiling) {
    size_t n = calcNumberOfElementsByTensor(forwardInput);
    int32_t xZero = codeWireZero(forwardInput);
    int32_t dyZero = codeWireZero(loss);
    int32_t xBuf[ODT_CONVERSION_CHUNK_ELEMS];
    int32_t dyBuf[ODT_CONVERSION_CHUNK_ELEMS];
    for (size_t off = 0; off < n; off += ODT_CONVERSION_CHUNK_ELEMS) {
        size_t count = codeWireChunk(n, off);
        const int32_t *x = codeWireLoad(forwardInput, off, count, xBuf);
        const int32_t *dy = codeWireLoad(loss, off, count, dyBuf);
        int32_t *dx = codeWireTarget(propLoss, off, dyBuf);
        for (size_t i = 0; i < count; i++) {
            int32_t above = x[i] - xZero; /* |codes| <= 2^16 for ASYM: no overflow */
            dx[i] = (above <= 0 || (hasCeiling && above >= ceiling)) ? dyZero : dy[i];
        }
        codeWireCommit(propLoss, off, count, dx);
    }
    codeWireCopyGrid(loss, propLoss);
}

/* Uses forward-input signs only (code <= 0 iff value <= 0); loss and destination must share BFP
 * geometry and disjoint storage. forwardInput may carry any grid of the same length. Kept codes
 * and loss's exponents are carried verbatim: zeroing codes only shrinks a block's absmax. */
static void reluBackwardBfp(tensor_t *forwardInput, tensor_t *loss, tensor_t *propLoss) {
    size_t numberOfElements = calcNumberOfElementsByTensor(forwardInput);
    const bfpQConfig_t *inQC = forwardInput->quantization->qConfig;
    const bfpQConfig_t *lossQC = loss->quantization->qConfig;
    bfpQConfig_t *propLossQC = propLoss->quantization->qConfig;

    int32_t inCodes[ODT_CONVERSION_CHUNK_ELEMS];
    int32_t lossCodes[ODT_CONVERSION_CHUNK_ELEMS];
    for (size_t off = 0; off < numberOfElements; off += ODT_CONVERSION_CHUNK_ELEMS) {
        size_t count = numberOfElements - off < ODT_CONVERSION_CHUNK_ELEMS
                           ? numberOfElements - off
                           : ODT_CONVERSION_CHUNK_ELEMS;
        unpackSignExtend((const uint8_t *)forwardInput->data + off * inQC->mantissaBits / 8,
                         inQC->mantissaBits, 0, inCodes, count);
        unpackSignExtend((const uint8_t *)loss->data + off * lossQC->mantissaBits / 8,
                         lossQC->mantissaBits, 0, lossCodes, count);
        for (size_t i = 0; i < count; i++) {
            if (inCodes[i] <= 0) {
                lossCodes[i] = 0;
            }
        }
        byteConversion((uint8_t *)lossCodes, 32,
                       (uint8_t *)propLoss->data + off * propLossQC->mantissaBits / 8,
                       propLossQC->mantissaBits, count);
    }
    memcpy(propLossQC->exponents, lossQC->exponents, lossQC->numGroups);
}

void reluBackward(layer_t *reluLayer, tensor_t *forwardInput, tensor_t *loss, tensor_t *propLoss,
                  const layerExec_t *exec) {
    reluConfig_t *reluConfig = reluLayer->config->relu;
    arithmeticType_t math = reluConfig->propLossMath.type;
    reluRequireWireTypes((tensor_t *[]){forwardInput, loss, propLoss}, 3, math, "ReLU backward");

    switch (math) {
    case ARITH_FLOAT32:
        reluBackwardFloat(forwardInput, loss, propLoss);
        break;
    case ARITH_SYM_INT32:
        reluFamilyBackwardCodes(forwardInput, loss, propLoss, false, 0);
        break;
    case ARITH_BFP: {
        size_t numberOfElements = calcNumberOfElementsByTensor(forwardInput);
        bfpRequireElementCount(calcNumberOfElementsByTensor(loss), numberOfElements,
                               "ReLU backward BFP (loss vs forwardInput)");
        bfpRequireSameGeometry(
            loss->quantization->qConfig, numberOfElements, propLoss->quantization->qConfig,
            calcNumberOfElementsByTensor(propLoss), "ReLU backward BFP (loss -> propLoss)");
        reluBackwardBfp(forwardInput, loss, propLoss);
        break;
    }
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

/* Alias-capable: propLoss may share loss's bytes (same-index read-then-write). */
static void relu6BackwardFloat(tensor_t *forwardInput, tensor_t *loss, tensor_t *propLoss) {
    size_t numberOfElements = calcNumberOfElementsByTensor(forwardInput);
    const float *x = (const float *)forwardInput->data;
    const float *dy = (const float *)loss->data;
    float *dx = (float *)propLoss->data;
    for (size_t i = 0; i < numberOfElements; i++) {
        dx[i] = (x[i] > 0.f && x[i] < (float)RELU6_CEILING) ? dy[i] : 0.f;
    }
}

/* The mask is 0 < x_code < ceiling, the ceiling taken per block of forwardInput's own grid (which
 * may differ from loss's). loss and propLoss share BFP geometry and disjoint storage; kept codes
 * and loss's exponents are carried verbatim. */
static void relu6BackwardBfp(tensor_t *forwardInput, tensor_t *loss, tensor_t *propLoss) {
    size_t numberOfElements = calcNumberOfElementsByTensor(forwardInput);
    const bfpQConfig_t *inQC = forwardInput->quantization->qConfig;
    const bfpQConfig_t *lossQC = loss->quantization->qConfig;
    bfpQConfig_t *propLossQC = propLoss->quantization->qConfig;

    bfpGroupRange_t range = {0};
    size_t ceilingGroup = SIZE_MAX;
    int32_t ceiling = 0;
    int32_t inCodes[ODT_CONVERSION_CHUNK_ELEMS];
    int32_t lossCodes[ODT_CONVERSION_CHUNK_ELEMS];
    for (size_t off = 0; off < numberOfElements; off += ODT_CONVERSION_CHUNK_ELEMS) {
        size_t count = numberOfElements - off < ODT_CONVERSION_CHUNK_ELEMS
                           ? numberOfElements - off
                           : ODT_CONVERSION_CHUNK_ELEMS;
        unpackSignExtend((const uint8_t *)forwardInput->data + off * inQC->mantissaBits / 8,
                         inQC->mantissaBits, 0, inCodes, count);
        unpackSignExtend((const uint8_t *)loss->data + off * lossQC->mantissaBits / 8,
                         lossQC->mantissaBits, 0, lossCodes, count);
        for (size_t i = 0; i < count; i++) {
            size_t group = bfpGroupAt(&range, inQC, off + i);
            if (group != ceilingGroup) {
                ceilingGroup = group;
                ceiling = relu6BfpCeiling(inQC, group);
            }
            if (inCodes[i] <= 0 || inCodes[i] >= ceiling) {
                lossCodes[i] = 0;
            }
        }
        byteConversion((uint8_t *)lossCodes, 32,
                       (uint8_t *)propLoss->data + off * propLossQC->mantissaBits / 8,
                       propLossQC->mantissaBits, count);
    }
    memcpy(propLossQC->exponents, lossQC->exponents, lossQC->numGroups);
}

void relu6Backward(layer_t *layer, tensor_t *forwardInput, tensor_t *loss, tensor_t *propLoss,
                   const layerExec_t *exec) {
    arithmeticType_t math = layer->config->relu->propLossMath.type;
    reluRequireWireTypes((tensor_t *[]){forwardInput, loss, propLoss}, 3, math, "ReLU6 backward");

    switch (math) {
    case ARITH_FLOAT32:
        relu6BackwardFloat(forwardInput, loss, propLoss);
        break;
    case ARITH_SYM_INT32: /* the ceiling from the forward input's scale */
        reluFamilyBackwardCodes(forwardInput, loss, propLoss, true,
                                relu6SymCeiling(codeWireScale(forwardInput)));
        break;
    case ARITH_BFP: {
        size_t numberOfElements = calcNumberOfElementsByTensor(forwardInput);
        bfpRequireElementCount(calcNumberOfElementsByTensor(loss), numberOfElements,
                               "ReLU6 backward BFP (loss vs forwardInput)");
        bfpRequireSameGeometry(
            loss->quantization->qConfig, numberOfElements, propLoss->quantization->qConfig,
            calcNumberOfElementsByTensor(propLoss), "ReLU6 backward BFP (loss -> propLoss)");
        relu6BackwardBfp(forwardInput, loss, propLoss);
        break;
    }
    }
}

void reluCalcOutputShape(layer_t *reluLayer, shape_t *inputShape, shape_t *outputShape) {
    memcpy(outputShape->dimensions, inputShape->dimensions,
           inputShape->numberOfDimensions * sizeof(size_t));
    memcpy(outputShape->orderOfDimensions, inputShape->orderOfDimensions,
           inputShape->numberOfDimensions * sizeof(size_t));
    outputShape->numberOfDimensions = inputShape->numberOfDimensions;
}
