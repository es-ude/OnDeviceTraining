#define SOURCE_FILE "CROSS_ENTROPY"

#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "BfpKernelSupport.h"
#include "Common.h"
#include "CrossEntropy.h"
#include "ExecuteOp.h"
#include "LayerExec.h"
#include "LossFunctionInternal.h"
#include "Scratch.h"
#include "TensorConversion.h"
#include "TensorRows.h"

#include <math.h>

float crossEntropyForwardFloat(tensor_t *softmaxOutput, tensor_t *distribution,
                               reduction_t reduction) {
    size_t n = calcNumberOfElementsByTensor(softmaxOutput);
    float *p = (float *)softmaxOutput->data;
    float *y = (float *)distribution->data;

    float loss = 0.f;
    for (size_t i = 0; i < n; i++) {
        float pi = p[i];

        if (!isfinite(pi)) {
            /* A diverged model (NaN/Inf logits) must not take the process
             * down: return NaN so the training loop can see the divergence
             * (trainingRunOptions_t.stopOnNonFiniteLoss) and the harness can
             * log it. Printed once per process, not per call: at batch 1 this
             * runs thousands of times per epoch. */
            static int reported = 0;
            if (!reported) {
                PRINT_ERROR("crossEntropyForward: non-finite softmax output at element %zu "
                            "(%f); returning NaN loss",
                            i, (double)pi);
                reported = 1;
            }
            return NAN;
        }

        pi = fmaxf(pi, 1e-7f);
        loss += y[i] * -logf(pi);
    }

    /* Rank < 2 only via a direct arm call (the dispatchers reject it): no
     * batch axis, so MEAN is the raw sum. */
    if (reduction == REDUCTION_MEAN && softmaxOutput->shape->numberOfDimensions >= 2) {
        size_t microbatch = softmaxOutput->shape->dimensions[0];
        return loss / (float)microbatch;
    }
    return loss;
}

/* Fake-quant forward: dequantize both operands into FLOAT32 rows in scratch, or on the stack
 * when scratch is NULL (convertTensor handles any source dtype; a FLOAT32 label passes through as
 * a copy), and run the float core on those views. They share softmaxOutput's shape/sparsity
 * pointers, so the core's microbatch MEAN branch sees the real dimensions[0]. */
static float crossEntropyForwardFakeQuant(tensor_t *softmaxOutput, tensor_t *distribution,
                                          reduction_t reduction, odtScratch_t *scratch) {
    size_t inputSize = calcNumberOfElementsByTensor(softmaxOutput);

    size_t stackBytes = scratch != NULL ? 1 : inputSize * sizeof(float);
    uint8_t softmaxOutputStack[stackBytes];
    uint8_t distributionStack[stackBytes];
    uint8_t *softmaxOutputFloatData = softmaxOutputStack;
    uint8_t *distributionFloatData = distributionStack;
    size_t mark = 0;
    if (scratch != NULL) {
        size_t row = odtScratchRound(inputSize * sizeof(float));
        mark = odtScratchMark(scratch);
        softmaxOutputFloatData = odtScratchTake(scratch, 2 * row, "crossEntropyForward");
        distributionFloatData = softmaxOutputFloatData + row;
    }

    tensor_t softmaxOutputFloat;
    quantization_t softmaxOutputFloatQ;
    initFloat32Quantization(&softmaxOutputFloatQ);
    setTensorValuesForConversion(softmaxOutputFloatData, &softmaxOutputFloatQ, softmaxOutput,
                                 &softmaxOutputFloat);
    convertTensor(softmaxOutput, &softmaxOutputFloat, NULL);

    tensor_t distributionFloat;
    quantization_t distributionFloatQ;
    initFloat32Quantization(&distributionFloatQ);
    setTensorValuesForConversion(distributionFloatData, &distributionFloatQ, distribution,
                                 &distributionFloat);
    convertTensor(distribution, &distributionFloat, NULL);

    float loss = crossEntropyForwardFloat(&softmaxOutputFloat, &distributionFloat, reduction);
    if (scratch != NULL) {
        odtScratchRelease(scratch, mark);
    }
    return loss;
}

/* The loss VALUE is monitoring only (logged, the divergence check): no
 * gradient is computed from it, so it stays float on every head -- also for
 * the integer head, whose gradient is crossEntropySoftmaxBackwardKernelBfp. */
float crossEntropyForward(tensor_t *softmaxOutput, tensor_t *distribution, reduction_t reduction,
                          const layerExec_t *exec) {
    requireBatchedOutput(softmaxOutput, "model output", "crossEntropyForward");
    requireOperandMatchesOutput(softmaxOutput, distribution, "distribution", "crossEntropyForward");
    switch (softmaxOutput->quantization->type) {
    case FLOAT32:
        /* The float arm raw-casts BOTH operands: a quantized label next to a
         * FLOAT32 output goes through the dequantizing arm instead. */
        if (distribution->quantization->type == FLOAT32) {
            return crossEntropyForwardFloat(softmaxOutput, distribution, reduction);
        }
        return crossEntropyForwardFakeQuant(softmaxOutput, distribution, reduction,
                                            layerExecScratch(exec));
    case SYM_INT32:
    case BFP:
        return crossEntropyForwardFakeQuant(softmaxOutput, distribution, reduction,
                                            layerExecScratch(exec));
    default:
        PRINT_ERROR("crossEntropyForward: model-output dtype %d not supported "
                    "(FLOAT32/SYM_INT32/BFP)",
                    (int)softmaxOutput->quantization->type);
        exit(1);
    }
}

/* Out of line (BFP_WALK_NOINLINE) so the dispatcher's own body holds no
 * float: the bfp-census checks it as a `self` root and this arm as the float
 * head's island. */
BFP_WALK_NOINLINE void crossEntropySoftmaxBackwardFloat(tensor_t *softmaxOutput,
                                                        tensor_t *distribution, tensor_t *loss) {
    size_t totalInputSize = calcNumberOfElementsByTensor(softmaxOutput);

    float *softmaxOutputFloat = (float *)softmaxOutput->data;
    float *distributionFloat = (float *)distribution->data;
    float *lossFloat = (float *)loss->data;

    for (size_t i = 0; i < totalInputSize; i++) {
        lossFloat[i] = softmaxOutputFloat[i] - distributionFloat[i];
    }
}

/* Convert operands to float and requantize the fused gradient into the result grid using rs.
 * The three float rows live in scratch, or on the stack when scratch is NULL. */
static void crossEntropySoftmaxBackwardFakeQuant(tensor_t *softmaxOutput, tensor_t *distribution,
                                                 tensor_t *loss, rngStream_t *rs,
                                                 odtScratch_t *scratch) {
    size_t inputSize = calcNumberOfElementsByTensor(softmaxOutput);

    size_t stackBytes = scratch != NULL ? 1 : inputSize * sizeof(float);
    uint8_t softmaxOutputStack[stackBytes];
    uint8_t distributionStack[stackBytes];
    uint8_t lossStack[stackBytes];
    uint8_t *softmaxOutputFloatData = softmaxOutputStack;
    uint8_t *distributionFloatData = distributionStack;
    uint8_t *lossFloatData = lossStack;
    size_t mark = 0;
    if (scratch != NULL) {
        size_t row = odtScratchRound(inputSize * sizeof(float));
        mark = odtScratchMark(scratch);
        softmaxOutputFloatData = odtScratchTake(scratch, 3 * row, "crossEntropySoftmaxBackward");
        distributionFloatData = softmaxOutputFloatData + row;
        lossFloatData = softmaxOutputFloatData + 2 * row;
    }

    tensor_t softmaxOutputFloat;
    quantization_t softmaxOutputFloatQ;
    initFloat32Quantization(&softmaxOutputFloatQ);
    setTensorValuesForConversion(softmaxOutputFloatData, &softmaxOutputFloatQ, softmaxOutput,
                                 &softmaxOutputFloat);
    convertTensor(softmaxOutput, &softmaxOutputFloat, NULL);

    tensor_t distributionFloat;
    quantization_t distributionFloatQ;
    initFloat32Quantization(&distributionFloatQ);
    setTensorValuesForConversion(distributionFloatData, &distributionFloatQ, distribution,
                                 &distributionFloat);
    convertTensor(distribution, &distributionFloat, NULL);

    /* Write-only: the float core overwrites every element, so the
     * pre-call contents of `loss` are never dequantized. */
    tensor_t lossFloat;
    quantization_t lossFloatQ;
    initFloat32Quantization(&lossFloatQ);
    setTensorValuesForConversion(lossFloatData, &lossFloatQ, loss, &lossFloat);

    crossEntropySoftmaxBackwardFloat(&softmaxOutputFloat, &distributionFloat, &lossFloat);

    convertTensor(&lossFloat, loss, rs);
    if (scratch != NULL) {
        odtScratchRelease(scratch, mark);
    }
}

/* OP(k) of the funnel op of the loss boundary, for layerExecOpKey (the
 * context is the layer position after the last layer). Part of the value
 * contract: append, never renumber. */
enum {
    CROSS_ENTROPY_OP_GRAD = 0,
};

/* A FLOAT32 one-hot label element by its bit pattern -- 1.0f is the class,
 * +-0.0f is not, anything else fails fast -- so the integer head needs no
 * float compare. */
static bool ceLabelIsOne(const float *y, size_t i) {
    /* the bits through a union (defined in C; a plain word load, no float op
     * and no memcpy call on the M0+ build) */
    union {
        float f;
        uint32_t u;
    } label = {.f = y[i]};
    uint32_t bits = label.u;
    if (bits == 0x3F800000u) {
        return true;
    }
    if ((bits & 0x7FFFFFFFu) == 0u) {
        return false;
    }
    PRINT_ERROR("crossEntropySoftmaxBackward: the integer head's label element %zu (bits 0x%08lx) "
                "is not one-hot (0 or 1): soft labels need the float head",
                i, (unsigned long)bits);
    exit(1);
}

/* A BFP one-hot label element -- its unpacked code c on its group grid 2^e --
 * in integers: exactly 1.0 (e <= 0 and c == 2^-e) is the class, code 0 is
 * not, anything else fails fast. */
static bool ceBfpLabelIsOne(int32_t c, int e, size_t i) {
    if (c == 0) {
        return false;
    }
    if (e <= 0 && e > -31 && c == ((int32_t)1 << (unsigned)(-e))) {
        return true;
    }
    PRINT_ERROR("crossEntropySoftmaxBackward: the integer head's label element %zu (code %ld on "
                "2^%d) is not one-hot (0 or 1): soft labels need the float head",
                i, (long)c, e);
    exit(1);
}

/* The label is one-hot per CLASS ROW, not only per element: a row with two
 * exact ones would make p - y the gradient of another loss, a row with none
 * has no class. A class row is the Softmax's row (tensorRowGeometry, #152:
 * axis 0, spanning every trailing dim; rank 1 = one row), so the label and
 * the probabilities it is subtracted from are partitioned alike. One pass,
 * counters only (no division): every element is 0 or 1, every row holds
 * exactly one 1. yCodes / yQC: a BFP label (unpacked codes, group grid by
 * cursor); else y. */
static void ceRequireOneHotRows(const tensor_t *label, const float *y, const int32_t *yCodes,
                                const bfpQConfig_t *yQC, int32_t yBias, size_t yGroupSize) {
    size_t rows;
    size_t rowLen;
    tensorRowGeometry(label, "crossEntropySoftmaxBackward (label)", &rows, &rowLen);
    size_t yGroup = 0, yGroupEnd = yGroupSize;
    size_t i = 0;
    for (size_t row = 0; row < rows; row++) {
        size_t ones = 0;
        for (size_t k = 0; k < rowLen; k++, i++) {
            if (i == yGroupEnd) {
                yGroup++;
                yGroupEnd += yGroupSize;
            }
            bool one = (y != NULL)
                           ? ceLabelIsOne(y, i)
                           : ceBfpLabelIsOne(yCodes[i], (int)yQC->exponents[yGroup] - yBias, i);
            ones += one ? 1u : 0u;
        }
        if (ones != 1) {
            PRINT_ERROR("crossEntropySoftmaxBackward: the integer head's label row %zu holds %zu "
                        "ones, a one-hot needs exactly one 1.0 per class row",
                        row, ones);
            exit(1);
        }
    }
}

/* The integer term of element i: p's code c on its group grid E_g, minus 1.0
 * at the label. The label's grid is E = clamp(E_g, -30, 0) so that 1.0 =
 * 2^-E is an int32: exact for E_g in [-30, 0] (also when 1.0 is code
 * 2^(m-1), one beyond the m-bit maximum). Below 2^-30 the label's p must lie
 * ON the 2^-30 grid (c's low -30 - E_g bits zero) -- every p of the integer
 * Softmax does (Q30, re-blocked onto a finer group by exact left shifts) --
 * and is shifted there exactly; a finer fraction fails fast instead of
 * being dropped before the SR re-block. E_g > 0 is the zero-code case only
 * (a nonzero code there is p > 1). |term| <= 2^30 + 2^15 < 2^31. */
static inline int32_t ceTermOf(int32_t c, int eG, bool one, size_t i, int *e) {
    if (!one) {
        *e = eG;
        return c;
    }
    if (eG > 0) {
        if (c != 0) {
            PRINT_ERROR("crossEntropySoftmaxBackward: the integer head's p at the label element "
                        "%zu is a probability above 1 (code %ld on 2^%d)",
                        i, (long)c, eG);
            exit(1);
        }
        *e = 0;
        return -1;
    }
    if (eG < -30) {
        unsigned k = (unsigned)(-30 - eG);
        uint32_t mag = c < 0 ? 0u - (uint32_t)c : (uint32_t)c;
        if (k >= 32u ? mag != 0u : (mag & ((1u << k) - 1u)) != 0u) {
            PRINT_ERROR("crossEntropySoftmaxBackward: the integer head's p at the label element "
                        "%zu (code %ld on 2^%d) is not on the 2^-30 grid: p - 1 is exact only "
                        "there (the integer Softmax's Q30 output always is)",
                        i, (long)c, eG);
            exit(1);
        }
        *e = -30;
        return bfpShrHalfAway(c, k) - ((int32_t)1 << 30); /* exact: no dropped bit */
    }
    *e = eG;
    return c - ((int32_t)1 << (unsigned)(-eG));
}

void crossEntropySoftmaxBackwardKernelBfp(tensor_t **ops, size_t n, tensor_t *rawOut,
                                          tensor_t *auxOut, const void *ctx, rngStream_t *rs) {
    (void)auxOut;
    (void)rs;
    const char *what = "crossEntropySoftmaxBackward (integer head)";
    tensor_t *p = ops[0];
    size_t count = calcNumberOfElementsByTensor(p);
    if (p->quantization->type != BFP || rawOut->quantization->type != BFP_RAW ||
        calcNumberOfElementsByTensor(rawOut) != count) {
        PRINT_ERROR("%s: needs a BFP p (unpacked scratch) and a BFP_RAW output of the same "
                    "element count, got dtypes %d -> %d",
                    what, (int)p->quantization->type, (int)rawOut->quantization->type);
        exit(1);
    }
    /* The label: a FLOAT32 one-hot in the context (read by bit pattern), or a
     * BFP one-hot as the second operand (unpacked codes, own group exponents). */
    const tensor_t *label = (n == 2) ? ops[1] : ctx;
    const qtype_t labelType = (n == 2) ? BFP : FLOAT32;
    if (label == NULL || label->quantization->type != labelType ||
        calcNumberOfElementsByTensor((tensor_t *)label) != count) {
        PRINT_ERROR("%s: the integer head needs a FLOAT32 one-hot label (context) or a BFP one "
                    "(second operand) of p's element count, got dtype %d",
                    what, label == NULL ? -1 : (int)label->quantization->type);
        exit(1);
    }
    const bfpQConfig_t *yQC = (n == 2) ? label->quantization->qConfig : NULL;
    if (yQC != NULL) {
        validateBfpQConfigShape(yQC, count);
    }
    const bfpQConfig_t *qC = p->quantization->qConfig;
    validateBfpQConfigShape(qC, count);
    bfpRawQConfig_t *rawQC = rawOut->quantization->qConfig;
    size_t gsz = bfpRawRequireOutput(rawQC, count, what);
    if (count == 0) {
        return;
    }
    const int32_t expBias = bfpExponentBias(qC);
    const int32_t *codes = (const int32_t *)p->data;
    const float *y = (yQC == NULL) ? (const float *)label->data : NULL;
    const int32_t *yCodes = (yQC != NULL) ? (const int32_t *)label->data : NULL;
    const int32_t yBias = (yQC != NULL) ? bfpExponentBias(yQC) : 0;
    int32_t *mant = (int32_t *)rawOut->data;
    int16_t *rawE = rawQC->exponents;
    const size_t pGroupSize = qC->groupSize == 0 ? count : qC->groupSize;
    const size_t yGroupSize = (yQC == NULL || yQC->groupSize == 0) ? count : yQC->groupSize;
    ceRequireOneHotRows(label, y, yCodes, yQC, yBias, yGroupSize);

    /* Per raw target group, two passes over its terms (recomputed, no
     * table): the data rule E_t = max over its nonzero terms of E +
     * bitlen(|term|), minus 31 (bfpRawEmitFromRows' rule), then every term
     * onto 2^E_t -- left exact, right half away only for a term more than 31
     * binades below the group's top. p's and a BFP label's groups by cursor:
     * no division. */
    size_t pGroup = 0;
    size_t pGroupEnd = pGroupSize;
    size_t yGroup = 0;
    size_t yGroupEnd = yGroupSize;
    for (size_t t = 0, start = 0; start < count; t++, start += gsz) {
        size_t stop = start + gsz;
        size_t g0 = pGroup;
        size_t g0End = pGroupEnd;
        size_t y0 = yGroup;
        size_t y0End = yGroupEnd;
        for (int pass = 0; pass < 2; pass++) {
            pGroup = g0;
            pGroupEnd = g0End;
            yGroup = y0;
            yGroupEnd = y0End;
            int top = INT_MIN;
            for (size_t i = start; i < stop; i++) {
                if (i == pGroupEnd) {
                    pGroup++;
                    pGroupEnd += pGroupSize;
                }
                if (i == yGroupEnd) {
                    yGroup++;
                    yGroupEnd += yGroupSize;
                }
                bool one = (y != NULL)
                               ? ceLabelIsOne(y, i)
                               : ceBfpLabelIsOne(yCodes[i], (int)yQC->exponents[yGroup] - yBias, i);
                int e;
                int32_t v = ceTermOf(codes[i], (int)qC->exponents[pGroup] - expBias, one, i, &e);
                if (pass == 0) {
                    if (v != 0) {
                        uint32_t mag = v < 0 ? 0u - (uint32_t)v : (uint32_t)v;
                        int eTop = e + (int)bfpBitLength32(mag);
                        top = eTop > top ? eTop : top;
                    }
                } else {
                    mant[i] = v == 0 ? 0 : bfpAlignPartial(v, (int)rawE[t] - e);
                }
            }
            if (pass == 0) {
                rawE[t] = (int16_t)(top == INT_MIN ? 0 : top - 31);
            }
        }
    }
}

/* No template: p is BFP and a FLOAT32 label rides in the context, so nothing stages. */
static const opDesc_t crossEntropyGradOp = {
    .name = "CrossEntropy backward (propLoss)",
    .arm = {[ARITH_BFP] = {.fn = crossEntropySoftmaxBackwardKernelBfp,
                           .rawOut = BFP_RAW_BACKWARD_DX}},
    .stage = OP_STAGE_AT_ANCHOR,
};

/* The integer head (ruling R2): p - y with no float. One funnel op: p is
 * borrowed as unpacked codes, a FLOAT32 label rides in the kernel context (no
 * staging) and a BFP label is the second operand (unpacked like p: a dataset
 * converted to BFP offline, no float on this path at all), the raw is
 * BFP_RAW_BACKWARD_DX on the loss-grad wire's geometry,
 * and the OUT_WRITE epilogue re-blocks it by the WIRE's rounding mode (the
 * template of the Softmax's propLossQ: SR under SR), drawing from this op's
 * OUT stream -- the training-side seam rule of every dx wire. */
static void crossEntropySoftmaxBackwardBfp(tensor_t *softmaxOutput, tensor_t *distribution,
                                           tensor_t *loss, const layerExec_t *exec) {
    if (loss->quantization->type != BFP) {
        PRINT_ERROR("crossEntropySoftmaxBackward: a BFP softmax output selects the integer head, "
                    "and the integer head needs a BFP loss-grad wire, got dtype %d (a float head "
                    "has a FLOAT32 softmax output)",
                    (int)loss->quantization->type);
        exit(1);
    }
    qtype_t labelType = distribution->quantization->type;
    if (labelType != FLOAT32 && labelType != BFP) {
        PRINT_ERROR("crossEntropySoftmaxBackward: the integer head needs a FLOAT32 or BFP one-hot "
                    "label, got dtype %d",
                    (int)labelType);
        exit(1);
    }
    bool bfpLabel = (labelType == BFP);
    const bfpQConfig_t *target = loss->quantization->qConfig;
    rngKey_t opKey;
    executeOpDesc(&crossEntropyGradOp,
                  &(opBind_t){
                      .inputs = {softmaxOutput, distribution},
                      .nInputs = bfpLabel ? 2 : 1,
                      .arithmetic = {.type = ARITH_BFP, .roundingMode = target->roundingMode},
                      .mode = OUT_WRITE,
                      .ctx = bfpLabel ? NULL : distribution,
                      .key = layerExecOpKey(exec, RNG_TAG_BACKWARD, CROSS_ENTROPY_OP_GRAD, &opKey),
                      .scratch = layerExecScratch(exec),
                  },
                  loss);
}

/* The combined Softmax + CrossEntropy gradient p - y: the training loop skips
 * the model's last layer (which must be the Softmax: the CE combined-gradient
 * skip in modelGradFlags, checked at the remat table init) and
 * seeds the backward with this -- on the Softmax's dx wire (its propLossQ)
 * for a head with any BFP, else on the model output's own wire (the remat
 * wire table, crossEntropyHeadDeclaresBfp).
 * The model's HEAD -- the Softmax forward plus this gradient -- is declared
 * by the Softmax's config and validated at init (requireCrossEntropyHead,
 * arithmetic-bfp.md section 14); the arm here follows p's dtype:
 *   - BFP p (head bfp): the integer p - y above, no float.
 *   - FLOAT32 p (head float, and every FLOAT32 model): the float island --
 *     p - y in float, then ONE conversion into the grad wire's own dtype and
 *     config (convertTensor, drawing from the RNG_TAG_LOSS stream under SR,
 *     rounding by the wire template's mode). The float arm raw-casts all
 *     three operands, so it runs only when all three are FLOAT32; a
 *     quantized label or grad wire takes the converting arm, so a float can
 *     never be written into a packed payload.
 *   - SYM_INT32 / ASYM p: the dequantizing island (fake-quant), unchanged. */
void crossEntropySoftmaxBackward(tensor_t *softmaxOutput, tensor_t *distribution, tensor_t *loss,
                                 const layerExec_t *exec) {
    requireBatchedOutput(softmaxOutput, "model output", "crossEntropySoftmaxBackward");
    requireOperandMatchesOutput(softmaxOutput, distribution, "distribution",
                                "crossEntropySoftmaxBackward");
    requireOperandMatchesOutput(softmaxOutput, loss, "loss (grad wire)",
                                "crossEntropySoftmaxBackward");
    rngStream_t lossStorage;
    switch (softmaxOutput->quantization->type) {
    case FLOAT32:
        if (distribution->quantization->type == FLOAT32 && loss->quantization->type == FLOAT32) {
            crossEntropySoftmaxBackwardFloat(softmaxOutput, distribution, loss);
            break;
        }
        crossEntropySoftmaxBackwardFakeQuant(
            softmaxOutput, distribution, loss,
            layerExecPurposeStream(exec, RNG_TAG_BACKWARD, RNG_TAG_LOSS, &lossStorage),
            layerExecScratch(exec));
        break;
    case BFP:
        crossEntropySoftmaxBackwardBfp(softmaxOutput, distribution, loss, exec);
        break;
    case SYM_INT32:
    case ASYM:
        crossEntropySoftmaxBackwardFakeQuant(
            softmaxOutput, distribution, loss,
            layerExecPurposeStream(exec, RNG_TAG_BACKWARD, RNG_TAG_LOSS, &lossStorage),
            layerExecScratch(exec));
        break;
    default:
        PRINT_ERROR("crossEntropySoftmaxBackward: model-output dtype %d not supported "
                    "(FLOAT32/SYM_INT32/ASYM/BFP)",
                    (int)softmaxOutput->quantization->type);
        exit(1);
    }
}

float computeMeanScaleCE(size_t totalSamples, tensor_t *modelOutput) {
    (void)modelOutput;
    return 1.0f / (float)totalSamples;
}

size_t computeMeanDivisorCE(size_t totalSamples, tensor_t *modelOutput) {
    (void)modelOutput;
    return totalSamples;
}

/* The fake-quant arms' float rows, each rounded on its own. */
static size_t ceFloatRows(const tensor_t *t, size_t rows) {
    return rows * odtScratchRound(calcNumberOfElementsByTensor((tensor_t *)t) * sizeof(float));
}

/* Only a FLOAT32 head with a FLOAT32 label stays off the fake-quant arm; an unknown label may be
 * quantized. */
size_t crossEntropyForwardScratchBytes(const tensor_t *softmaxOutput,
                                       const tensor_t *distribution) {
    if (softmaxOutput->quantization->type == FLOAT32 && distribution != NULL &&
        distribution->quantization->type == FLOAT32) {
        return 0;
    }
    return ceFloatRows(softmaxOutput, 2);
}

/* The BFP head is the integer funnel op: a FLOAT32 one-hot rides in ctx, a BFP one is its second
 * operand. An unknown label sizes as the BFP one, the larger: every operand of an ARITH_BFP op
 * stages by its element count, which the label shares with the output, so the output header
 * stands in for it. ctx is left out: no arm reads it through a kernelScratch. */
size_t crossEntropySoftmaxBackwardScratchBytes(const tensor_t *softmaxOutput,
                                               const tensor_t *distribution, const tensor_t *loss) {
    switch (softmaxOutput->quantization->type) {
    case FLOAT32:
        if (distribution != NULL && distribution->quantization->type == FLOAT32 &&
            loss->quantization->type == FLOAT32) {
            return 0;
        }
        return ceFloatRows(softmaxOutput, 3);
    case BFP: {
        bool bfpLabel = distribution == NULL || distribution->quantization->type == BFP;
        const bfpQConfig_t *target = loss->quantization->qConfig;
        /* The binds hold mutable pointers; sizing never writes through them. */
        tensor_t *p = (tensor_t *)softmaxOutput;
        tensor_t *y = distribution != NULL ? (tensor_t *)distribution : p;
        return executeOpDescScratchBytes(
            &crossEntropyGradOp,
            &(opBind_t){
                .inputs = {p, y},
                .nInputs = bfpLabel ? 2 : 1,
                .arithmetic = {.type = ARITH_BFP, .roundingMode = target->roundingMode},
                .mode = OUT_WRITE,
            },
            loss);
    }
    default:
        return ceFloatRows(softmaxOutput, 3);
    }
}
