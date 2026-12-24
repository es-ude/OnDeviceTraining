#define SOURCE_FILE "EXECUTE-OP-UTEST"
#include <stdint.h>
#include <string.h>

#include "Add.h"
#include "ArithmeticType.h"
#include "Common.h"
#include "DeathTest.h"
#include "ExecuteOp.h"
#include "MemProfile.h"
#include "Quantization.h"
#include "QuantizationApi.h"
#include "RNG.h"
#include "Rounding.h"
#include "ScaleCanon.h"
#include "Scratch.h"
#include "StackGrowth.h"
#include "StorageApi.h"
#include "Tensor.h"
#include "TensorApi.h"
#include "TensorConversion.h"
#include "TestScale.h"
#include "unity.h"

void setUp() {}
void tearDown() {}

/* ---- helpers -------------------------------------------------------- */

static tensor_t *buildSym(size_t n, const int32_t *mantissas, float scale) {
    size_t *dims = reserveMemory(sizeof(size_t));
    dims[0] = n;
    size_t *order = reserveMemory(sizeof(size_t));
    setOrderOfDimsForNewTensor(1, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, dims, 1, order);
    tensor_t *t = initTensor(shape, quantizationInitSymInt32(HALF_AWAY), NULL);
    for (size_t i = 0; i < n; i++) {
        ((int32_t *)t->data)[i] = mantissas[i];
    }
    ((symInt32QConfig_t *)t->quantization->qConfig)->scale = odtTestScale(scale);
    return t;
}

static tensor_t *buildFloat(size_t n, const float *values) {
    size_t *dims = reserveMemory(sizeof(size_t));
    dims[0] = n;
    size_t *order = reserveMemory(sizeof(size_t));
    setOrderOfDimsForNewTensor(1, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, dims, 1, order);
    tensor_t *t = initTensor(shape, quantizationInitFloat(), NULL);
    tensorFillFromFloatBuffer(t, (float *)values, n);
    return t;
}

/* SYM_INT32 (HALF_AWAY, default qMaxBits=ODT_SYM_OPERAND_QMAXBITS) tensor
 * seeded from float values via tensorFillFromFloatBuffer ->
 * convertFloatTensorToSymInt32Tensor (absmax -> scale, round-clamp) — the
 * same idiom buildSymInt32TensorND uses in the other funnel-consumer test
 * files (UnitTestLayerNorm.c, UnitTestGroupNorm.c, UnitTestReduce.c). */
static tensor_t *buildSymInt32Tensor1dFromFloats(size_t n, const float *values) {
    size_t *dims = reserveMemory(sizeof(size_t));
    dims[0] = n;
    size_t *order = reserveMemory(sizeof(size_t));
    setOrderOfDimsForNewTensor(1, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, dims, 1, order);
    tensor_t *t = initTensor(shape, quantizationInitSymInt32(HALF_AWAY), NULL);
    tensorFillFromFloatBuffer(t, (float *)values, n);
    return t;
}

/* Packed sub-byte SYM tensor, distinct from buildSym's
 * SYM_INT32 compute format above. Mantissas are packed verbatim via
 * byteConversion (the same seeding idiom UnitTestTensorConversion.c uses for
 * the primitives this task wires up); all-zero mantissas reproduce the
 * post-initTensor / post-optimizerZeroGrad fresh-accumulator state. */
static tensor_t *buildPackedSym(size_t n, const int32_t *mantissas, uint8_t qBits, float scale) {
    size_t *dims = reserveMemory(sizeof(size_t));
    dims[0] = n;
    size_t *order = reserveMemory(sizeof(size_t));
    setOrderOfDimsForNewTensor(1, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, dims, 1, order);
    tensor_t *t = initTensor(shape, quantizationInitSym(qBits, HALF_AWAY), NULL);
    byteConversion((uint8_t *)mantissas, 32, t->data, qBits, n);
    ((symQConfig_t *)t->quantization->qConfig)->scales[0] =
        odtScaleFromFloat(scale, ODT_SCALE_NEAREST);
    return t;
}

/* Packed ASYM tensor; codes are non-negative, no sign-extend
 * needed on the seeding side (byteConversion narrows verbatim). zeroPoint is
 * the CODE-domain uint16: dequant = (code - zeroPoint)*scale. */
static tensor_t *buildAsymPacked(size_t n, const int32_t *codes, uint8_t qBits, float scale,
                                 uint16_t zeroPoint) {
    size_t *dims = reserveMemory(sizeof(size_t));
    dims[0] = n;
    size_t *order = reserveMemory(sizeof(size_t));
    setOrderOfDimsForNewTensor(1, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, dims, 1, order);
    tensor_t *t = initTensor(shape, quantizationInitAsym(qBits, HALF_AWAY), NULL);
    byteConversion((uint8_t *)codes, 32, t->data, qBits, n);
    asymQConfig_t *qc = t->quantization->qConfig;
    qc->scales[0] = odtTestScale(scale);
    qc->zeroPoints[0] = zeroPoint;
    return t;
}

/* Sign-extends packed SYM mantissas for in-test readback (byteConversion
 * zero-fills on widen); mirrors UnitTestTensorConversion.c's helper of the
 * same name. */
static void symTestUnpackSignExtend(const uint8_t *packed, size_t qBits, int32_t *out, size_t n) {
    byteConversion((uint8_t *)packed, qBits, (uint8_t *)out, 32, n);
    const int32_t signBit = (int32_t)1 << (qBits - 1);
    const int32_t mask = (int32_t)(((uint32_t)1 << qBits) - 1u);
    for (size_t i = 0; i < n; i++) {
        int32_t v = out[i] & mask;
        out[i] = (v ^ signBit) - signBit;
    }
}

/* ---- tests ---------------------------------------------------------- */

/* Prologue no-op: dtype matches the arithmetic -> the source is passed
 * through untouched (data AND scale unchanged after the call). */
void testProloguePassesMatchingOperandThroughUntouched(void) {
    tensor_t *in = buildSym(3, (int32_t[]){100, -200, 300}, 0.0078125f);
    tensor_t *out = buildSym(3, (int32_t[]){0, 0, 0}, 1.0f);
    quantization_t arith;
    symInt32QConfig_t arithQC;
    initSymInt32QConfig(HALF_AWAY, &arithQC);
    initSymInt32Quantization(&arithQC, &arith);

    executeOp(
        &(opSpec_t){
            .kernel = executeOpIdentityKernel,
            .inputs = (tensor_t *[]){in},
            .nInputs = 1,
            .arithmetic = arithmeticFromQuantization(&arith),
            .mode = OUT_WRITE,
        },
        out);

    int32_t srcM0 = ((int32_t *)in->data)[0];
    float srcScale = odtScaleToFloat(((symInt32QConfig_t *)in->quantization->qConfig)->scale);
    freeTensor(out);
    freeTensor(in);
    TEST_ASSERT_EQUAL_INT(100, srcM0);
    TEST_ASSERT_FLOAT_WITHIN(1e-9f, 0.0078125f, srcScale);
}

/* Prologue conversion: a FLOAT32 operand entering SYM arithmetic is
 * quantized into transient scratch; the result equals running the same
 * kernel on a pre-converted operand, and the float source is untouched. */
void testPrologueConvertsFloatOperandIntoSymArithmetic(void) {
    tensor_t *in = buildFloat(3, (float[]){0.5f, -1.0f, 1.5f});
    tensor_t *out = buildSym(3, (int32_t[]){0, 0, 0}, 1.0f);
    quantization_t arith;
    symInt32QConfig_t arithQC;
    initSymInt32QConfig(HALF_AWAY, &arithQC);
    initSymInt32Quantization(&arithQC, &arith);

    executeOp(
        &(opSpec_t){
            .kernel = executeOpIdentityKernel,
            .inputs = (tensor_t *[]){in},
            .nInputs = 1,
            .arithmetic = arithmeticFromQuantization(&arith),
            .mode = OUT_WRITE,
        },
        out);

    /* Reference: quantize the float input to int12 SYM directly, then requant
     * to the target exactly as the epilogue's OUT_WRITE diagonal does. */
    tensor_t *ref = buildSym(3, (int32_t[]){0, 0, 0}, 1.0f);
    tensor_t *inSym = buildSym(3, (int32_t[]){0, 0, 0}, 1.0f);
    convertTensor(in, inSym, NULL);
    conversionMatrix[SYM_INT32][SYM_INT32](inSym, ref, NULL);

    int32_t got[3];
    int32_t want[3];
    for (size_t i = 0; i < 3; i++) {
        got[i] = ((int32_t *)out->data)[i];
        want[i] = ((int32_t *)ref->data)[i];
    }
    float gotScale = odtScaleToFloat(((symInt32QConfig_t *)out->quantization->qConfig)->scale);
    float wantScale = odtScaleToFloat(((symInt32QConfig_t *)ref->quantization->qConfig)->scale);
    float srcV0 = ((float *)in->data)[0];
    freeTensor(inSym);
    freeTensor(ref);
    freeTensor(out);
    freeTensor(in);
    TEST_ASSERT_EQUAL_INT32_ARRAY(want, got, 3);
    TEST_ASSERT_EQUAL_FLOAT(wantScale, gotScale);
    TEST_ASSERT_EQUAL_FLOAT(0.5f, srcV0); /* source untouched */
}

static void probeSum3Kernel(tensor_t **operands, size_t nOperands, tensor_t *rawOut,
                            tensor_t *auxOut, const void *ctx, rngStream_t *rs) {
    (void)auxOut;
    (void)ctx;
    size_t n = calcNumberOfElementsByTensor(rawOut);
    float *out = (float *)rawOut->data;
    for (size_t i = 0; i < n; i++) {
        out[i] = 0.f;
        for (size_t k = 0; k < nOperands; k++) {
            out[i] += ((const float *)operands[k]->data)[i];
        }
    }
}

/* inputs: FLOAT32 (passthrough), SYM_INT32 (row), SYM_INT32 (row) under
 * ARITH_FLOAT32 -> result = elementwise sum of dequantized values. Pins the
 * prologue's conversion correctness across MULTIPLE rows -- the offset
 * arithmetic of the Task-2 rewrite lives or dies here. `b`/`c` are seeded
 * so every mantissa round-trips losslessly at default qMaxBits=12 (absmax
 * element is 2047 times a dyadic quantum -- 2^-10 for b, 2^-11 for c -- so
 * the fitted grid is exactly that quantum; b's third element is 512 quanta)
 * -- so the sums below are exact, not just "close". */
void testExecuteOpConvertsOnlyMismatchedOperands(void) {
    tensor_t *a = buildFloat(3, (float[]){0.5f, 1.0f, -1.5f});
    tensor_t *b =
        buildSymInt32Tensor1dFromFloats(3, (float[]){1.9990234375f, -1.9990234375f, 0.5f});
    tensor_t *c = buildSymInt32Tensor1dFromFloats(
        3, (float[]){0.99951171875f, 0.99951171875f, 0.99951171875f});
    tensor_t *out = buildFloat(3, (float[]){0, 0, 0});
    executeOp(
        &(opSpec_t){.kernel = probeSum3Kernel,
                    .inputs = (tensor_t *[]){a, b, c},
                    .nInputs = 3,
                    .arithmetic = (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY},
                    .mode = OUT_WRITE,
                    .auxOut = NULL},
        out);
    float r0 = ((float *)out->data)[0], r1 = ((float *)out->data)[1], r2 = ((float *)out->data)[2];
    freeTensor(a);
    freeTensor(b);
    freeTensor(c);
    freeTensor(out);
    TEST_ASSERT_FLOAT_WITHIN(1e-5f, 3.49853515625f, r0);
    TEST_ASSERT_FLOAT_WITHIN(1e-5f, 0.00048828125f, r1);
    TEST_ASSERT_FLOAT_WITHIN(1e-5f, -0.00048828125f, r2);
}

/* OUT_WRITE SYM->SYM must be bit-identical to requantSymInt32Tensor (the
 * conversionMatrix diagonal) — NOT convertTensor's same-type memmove. Uses
 * accumulator-range mantissas so the memmove-vs-requant difference is huge. */
void testOutWriteSymToSymBitEqualsDiagonalRequant(void) {
    tensor_t *in = buildSym(3, (int32_t[]){1500000, -750000, 250000},
                            0.0001220703125f); /* 2^-13, a canonical scale */
    tensor_t *out = buildSym(3, (int32_t[]){0, 0, 0}, 1.0f);
    quantization_t arith;
    symInt32QConfig_t arithQC;
    initSymInt32QConfig(HALF_AWAY, &arithQC);
    initSymInt32Quantization(&arithQC, &arith);

    executeOp(
        &(opSpec_t){
            .kernel = executeOpIdentityKernel,
            .inputs = (tensor_t *[]){in},
            .nInputs = 1,
            .arithmetic = arithmeticFromQuantization(&arith),
            .mode = OUT_WRITE,
        },
        out);

    tensor_t *ref = buildSym(3, (int32_t[]){0, 0, 0}, 1.0f);
    conversionMatrix[SYM_INT32][SYM_INT32](in, ref, NULL);

    int32_t got[3];
    int32_t want[3];
    for (size_t i = 0; i < 3; i++) {
        got[i] = ((int32_t *)out->data)[i];
        want[i] = ((int32_t *)ref->data)[i];
    }
    float gotScale = odtScaleToFloat(((symInt32QConfig_t *)out->quantization->qConfig)->scale);
    float wantScale = odtScaleToFloat(((symInt32QConfig_t *)ref->quantization->qConfig)->scale);
    freeTensor(ref);
    freeTensor(out);
    freeTensor(in);
    TEST_ASSERT_EQUAL_INT32_ARRAY(want, got, 3);
    TEST_ASSERT_EQUAL_FLOAT(wantScale, gotScale);
}

/* OUT_WRITE SYM->FLOAT32 equals convertTensor (dequantization). */
void testOutWriteSymToFloatEqualsConvertTensor(void) {
    tensor_t *in = buildSym(2, (int32_t[]){12000, -6000}, 0.5f);
    tensor_t *out = buildFloat(2, (float[]){0.f, 0.f});
    quantization_t arith;
    symInt32QConfig_t arithQC;
    initSymInt32QConfig(HALF_AWAY, &arithQC);
    initSymInt32Quantization(&arithQC, &arith);

    executeOp(
        &(opSpec_t){
            .kernel = executeOpIdentityKernel,
            .inputs = (tensor_t *[]){in},
            .nInputs = 1,
            .arithmetic = arithmeticFromQuantization(&arith),
            .mode = OUT_WRITE,
        },
        out);

    float got0 = ((float *)out->data)[0];
    float got1 = ((float *)out->data)[1];
    freeTensor(out);
    freeTensor(in);
    TEST_ASSERT_EQUAL_FLOAT(6000.0f, got0); /* 12000 * 0.5 — anti-vacuity */
    TEST_ASSERT_EQUAL_FLOAT(-3000.0f, got1);
}

/* Exact float accumulation: pre-seeded target, accumulate twice, exact sums.
 * Catches overwrite-instead-of-add and wrong-target mutations. */
void testAccDynamicIntoFloatIsExactAndAccumulates(void) {
    tensor_t *inc = buildFloat(3, (float[]){0.25f, -0.5f, 1.0f});
    tensor_t *grad = buildFloat(3, (float[]){1.0f, 1.0f, 1.0f});
    quantization_t floatArith;
    initFloat32Quantization(&floatArith);

    executeOp(
        &(opSpec_t){
            .kernel = executeOpIdentityKernel,
            .inputs = (tensor_t *[]){inc},
            .nInputs = 1,
            .arithmetic = arithmeticFromQuantization(&floatArith),
            .mode = OUT_ACC_DYNAMIC_RESCALE,
        },
        grad);
    executeOp(
        &(opSpec_t){
            .kernel = executeOpIdentityKernel,
            .inputs = (tensor_t *[]){inc},
            .nInputs = 1,
            .arithmetic = arithmeticFromQuantization(&floatArith),
            .mode = OUT_ACC_DYNAMIC_RESCALE,
        },
        grad);

    float g0 = ((float *)grad->data)[0];
    float g1 = ((float *)grad->data)[1];
    float g2 = ((float *)grad->data)[2];
    freeTensor(grad);
    freeTensor(inc);
    TEST_ASSERT_EQUAL_FLOAT(1.5f, g0); /* 1.0 + 2*0.25 — exact */
    TEST_ASSERT_EQUAL_FLOAT(0.0f, g1);
    TEST_ASSERT_EQUAL_FLOAT(3.0f, g2);
}

/* OUT_ACC_FIXED_SCALE on a FLOAT32 target collapses to the same exact add. */
void testAccFixedIntoFloatCollapsesToExactAdd(void) {
    tensor_t *inc = buildFloat(2, (float[]){0.5f, -0.25f});
    tensor_t *grad = buildFloat(2, (float[]){2.0f, 2.0f});
    quantization_t floatArith;
    initFloat32Quantization(&floatArith);

    executeOp(
        &(opSpec_t){
            .kernel = executeOpIdentityKernel,
            .inputs = (tensor_t *[]){inc},
            .nInputs = 1,
            .arithmetic = arithmeticFromQuantization(&floatArith),
            .mode = OUT_ACC_FIXED_SCALE,
        },
        grad);

    float g0 = ((float *)grad->data)[0];
    float g1 = ((float *)grad->data)[1];
    freeTensor(grad);
    freeTensor(inc);
    TEST_ASSERT_EQUAL_FLOAT(2.5f, g0);
    TEST_ASSERT_EQUAL_FLOAT(1.75f, g1);
}

/* Dynamic SYM+SYM must be bit-identical to addSymInt32TensorsInplace. */
void testAccDynamicSymIntoSymBitEqualsAddSymInplace(void) {
    tensor_t *inc = buildSym(3, (int32_t[]){1000, -2000, 500}, 0.0009765625f);
    tensor_t *grad = buildSym(3, (int32_t[]){10, 20, 30}, 0.046875f);
    tensor_t *refInc = buildSym(3, (int32_t[]){1000, -2000, 500}, 0.0009765625f);
    tensor_t *refGrad = buildSym(3, (int32_t[]){10, 20, 30}, 0.046875f);
    quantization_t arith;
    symInt32QConfig_t arithQC;
    initSymInt32QConfig(HALF_AWAY, &arithQC);
    initSymInt32Quantization(&arithQC, &arith);

    executeOp(
        &(opSpec_t){
            .kernel = executeOpIdentityKernel,
            .inputs = (tensor_t *[]){inc},
            .nInputs = 1,
            .arithmetic = arithmeticFromQuantization(&arith),
            .mode = OUT_ACC_DYNAMIC_RESCALE,
        },
        grad);
    addSymInt32TensorsInplace(refGrad, refInc, NULL, NULL);

    int32_t got[3];
    int32_t want[3];
    for (size_t i = 0; i < 3; i++) {
        got[i] = ((int32_t *)grad->data)[i];
        want[i] = ((int32_t *)refGrad->data)[i];
    }
    float gotScale = odtScaleToFloat(((symInt32QConfig_t *)grad->quantization->qConfig)->scale);
    float wantScale = odtScaleToFloat(((symInt32QConfig_t *)refGrad->quantization->qConfig)->scale);
    freeTensor(refGrad);
    freeTensor(refInc);
    freeTensor(grad);
    freeTensor(inc);
    TEST_ASSERT_EQUAL_INT32_ARRAY(want, got, 3);
    TEST_ASSERT_EQUAL_FLOAT(wantScale, gotScale);
}

/* Dynamic FLOAT32 intermediate + SYM target: the increment is quantized to
 * operand-width SYM (roundingMode from the TARGET) then Strategy-A-added —
 * bit-identical to the LayerNorm.c:446-463 reference emulated here. */
void testAccDynamicFloatIncIntoSymTargetMatchesLayerNormReference(void) {
    float incVals[3] = {0.3f, -0.7f, 0.1f};
    tensor_t *inc = buildFloat(3, incVals);
    tensor_t *grad = buildSym(3, (int32_t[]){40, -80, 120}, 0.015625f);
    quantization_t floatArith;
    initFloat32Quantization(&floatArith);

    executeOp(
        &(opSpec_t){
            .kernel = executeOpIdentityKernel,
            .inputs = (tensor_t *[]){inc},
            .nInputs = 1,
            .arithmetic = arithmeticFromQuantization(&floatArith),
            .mode = OUT_ACC_DYNAMIC_RESCALE,
        },
        grad);

    /* Reference: exact LayerNorm.c:446-463 sequence on a twin. */
    tensor_t *refGrad = buildSym(3, (int32_t[]){40, -80, 120}, 0.015625f);
    tensor_t *refIncFloat = buildFloat(3, incVals);
    tensor_t *refIncSym = buildSym(3, (int32_t[]){0, 0, 0}, 1.0f); /* int12 shell, HALF_AWAY */
    convertTensor(refIncFloat, refIncSym, NULL);
    addSymInt32TensorsInplace(refGrad, refIncSym, NULL, NULL);

    int32_t got[3];
    int32_t want[3];
    for (size_t i = 0; i < 3; i++) {
        got[i] = ((int32_t *)grad->data)[i];
        want[i] = ((int32_t *)refGrad->data)[i];
    }
    float gotScale = odtScaleToFloat(((symInt32QConfig_t *)grad->quantization->qConfig)->scale);
    float wantScale = odtScaleToFloat(((symInt32QConfig_t *)refGrad->quantization->qConfig)->scale);
    freeTensor(refIncSym);
    freeTensor(refIncFloat);
    freeTensor(refGrad);
    freeTensor(grad);
    freeTensor(inc);
    TEST_ASSERT_EQUAL_INT32_ARRAY(want, got, 3);
    TEST_ASSERT_EQUAL_FLOAT(wantScale, gotScale);
}

/* Fixed-scale SYM+SYM reproduces linearCalcBiasGradsSymInt32's semantics via
 * rescaleIntoAccumulatorScale(interm[i], intermScale, targetScale, HALF_AWAY),
 * NO clamp; the target's roundingMode here is HALF_AWAY (default of buildSym),
 * so this pins the bit-identical case (roundHalfAway ==
 * the pre-migration bare roundf for these inputs). Hand-computed: interm
 * {700, -300} @ 2^-7 into target {5, -5} @ 2^-6: 700*2^-7/2^-6 = 350 (exact)
 * -> 355; -300*2^-7/2^-6 = -150 (exact) -> -155. Target scale must stay
 * EXACTLY 2^-6 (never re-derived). */
void testAccFixedSymIntoSymRescalesIntoExistingScale(void) {
    tensor_t *inc = buildSym(2, (int32_t[]){700, -300}, 0.0078125f);
    tensor_t *grad = buildSym(2, (int32_t[]){5, -5}, 0.015625f);
    quantization_t arith;
    symInt32QConfig_t arithQC;
    initSymInt32QConfig(HALF_AWAY, &arithQC);
    initSymInt32Quantization(&arithQC, &arith);

    executeOp(
        &(opSpec_t){
            .kernel = executeOpIdentityKernel,
            .inputs = (tensor_t *[]){inc},
            .nInputs = 1,
            .arithmetic = arithmeticFromQuantization(&arith),
            .mode = OUT_ACC_FIXED_SCALE,
        },
        grad);

    int32_t g0 = ((int32_t *)grad->data)[0];
    int32_t g1 = ((int32_t *)grad->data)[1];
    float gScale = odtScaleToFloat(((symInt32QConfig_t *)grad->quantization->qConfig)->scale);
    freeTensor(grad);
    freeTensor(inc);
    TEST_ASSERT_EQUAL_INT(355, g0);
    TEST_ASSERT_EQUAL_INT(-155, g1);
    TEST_ASSERT_FLOAT_WITHIN(1e-9f, 0.015625f, gScale);
}

/* The fixed scale never re-fits, so a SYM_INT32 target's codes can outgrow int32
 * (momentum folding shrinks that scale every update). The add must stop, not wrap:
 * a wrapped code flips the gradient's sign. The increment (100*2^-6/2^-6 = 100) is
 * far inside rescaleIntoAccumulatorScale's envelope, so only the add can fail. */
void testAccFixedSymIntoSymInt32OverflowAborts(void) {
    tensor_t *inc = buildSym(1, (int32_t[]){100}, 0.015625f);
    tensor_t *grad = buildSym(1, (int32_t[]){INT32_MAX - 50}, 0.015625f);
    quantization_t arith;
    symInt32QConfig_t arithQC;
    initSymInt32QConfig(HALF_AWAY, &arithQC);
    initSymInt32Quantization(&arithQC, &arith);

    ASSERT_EXITS_WITH_OUTPUT(1, "SYM int32 accumulator overflow",
                             executeOp(
                                 &(opSpec_t){
                                     .kernel = executeOpIdentityKernel,
                                     .inputs = (tensor_t *[]){inc},
                                     .nInputs = 1,
                                     .arithmetic = arithmeticFromQuantization(&arith),
                                     .mode = OUT_ACC_FIXED_SCALE,
                                 },
                                 grad));

    freeTensor(grad);
    freeTensor(inc);
}

/* The first fixed-grid accumulate derives the grid of a fresh SYM@8 target; the
 * second carries it. inc2 shrinks the element that set the grid, so a mutant that
 * re-derives dynamically lands on a visibly smaller scale. Oracle: a twin driven
 * directly through accumulateFloatIntoSymTensorFixedGrid, bit-identical. */
void testAccFixedIntoPackedSymDerivesThenCarriesGrid(void) {
    size_t n = 3;
    tensor_t *target = buildPackedSym(n, (int32_t[]){0, 0, 0}, 8, 1.0f);
    tensor_t *ref = buildPackedSym(n, (int32_t[]){0, 0, 0}, 8, 1.0f);
    tensor_t *inc1T = buildFloat(n, (float[]){2.0f, -0.9f, 0.37f});
    quantization_t floatArith;
    initFloat32Quantization(&floatArith);

    executeOp(
        &(opSpec_t){
            .kernel = executeOpIdentityKernel,
            .inputs = (tensor_t *[]){inc1T},
            .nInputs = 1,
            .arithmetic = arithmeticFromQuantization(&floatArith),
            .mode = OUT_ACC_FIXED_SCALE,
        },
        target);
    float inc1[] = {2.0f, -0.9f, 0.37f};
    accumulateFloatIntoSymTensorFixedGrid(ref, inc1, n, NULL);
    float scaleAfterCall1 =
        odtScaleToFloat(((symQConfig_t *)target->quantization->qConfig)->scales[0]);

    tensor_t *inc2T = buildFloat(n, (float[]){-1.8f, 0.05f, -0.1f});
    executeOp(
        &(opSpec_t){
            .kernel = executeOpIdentityKernel,
            .inputs = (tensor_t *[]){inc2T},
            .nInputs = 1,
            .arithmetic = arithmeticFromQuantization(&floatArith),
            .mode = OUT_ACC_FIXED_SCALE,
        },
        target);
    float inc2[] = {-1.8f, 0.05f, -0.1f};
    accumulateFloatIntoSymTensorFixedGrid(ref, inc2, n, NULL);

    int32_t got[3];
    int32_t want[3];
    symTestUnpackSignExtend(target->data, 8, got, n);
    symTestUnpackSignExtend(ref->data, 8, want, n);
    float gotScale = odtScaleToFloat(((symQConfig_t *)target->quantization->qConfig)->scales[0]);
    float wantScale = odtScaleToFloat(((symQConfig_t *)ref->quantization->qConfig)->scales[0]);
    freeTensor(inc2T);
    freeTensor(inc1T);
    freeTensor(ref);
    freeTensor(target);
    TEST_ASSERT_EQUAL_INT32_ARRAY(want, got, n);
    TEST_ASSERT_EQUAL_FLOAT(wantScale, gotScale);
    TEST_ASSERT_EQUAL_FLOAT(scaleAfterCall1, gotScale); /* carried, not re-derived */
}

/* The float-bridge closure: a SYM_INT32 intermediate must reach
 * the SAME packed-SYM result as a value-identical FLOAT32 intermediate, for
 * BOTH FIXED_SCALE (tested here) since the epilogue dequantizes either
 * representation before calling the primitive. Fixture chosen so the
 * SYM_INT32 intermediate's dequant (mantissa*scale) is bit-exact against the
 * FLOAT32 sibling's literals (5*0.25=1.25, -2*0.25=-0.5, 8*0.25=2.0 -- all
 * exact binary fractions), so the two targets must end up byte-for-byte and
 * scale-for-scale identical, not merely within tolerance.
 * Mutation guard: dropping the SYM_INT32 branch (e.g. always treating the
 * intermediate as FLOAT32, misreading its raw int32 bits as float) makes
 * targetViaSymInt32 diverge from targetViaFloat -- RED. */
void testAccFixedSymPackedAcceptsSymInt32IntermediateBitIdenticalToFloatBridge(void) {
    size_t n = 3;
    int32_t seedMant[] = {10, -20, 5};
    tensor_t *targetViaFloat = buildPackedSym(n, seedMant, 8, 0.05f);
    tensor_t *targetViaSymInt32 = buildPackedSym(n, seedMant, 8, 0.05f);

    tensor_t *incFloat = buildFloat(n, (float[]){1.25f, -0.5f, 2.0f});
    quantization_t floatArith;
    initFloat32Quantization(&floatArith);
    executeOp(
        &(opSpec_t){
            .kernel = executeOpIdentityKernel,
            .inputs = (tensor_t *[]){incFloat},
            .nInputs = 1,
            .arithmetic = arithmeticFromQuantization(&floatArith),
            .mode = OUT_ACC_FIXED_SCALE,
        },
        targetViaFloat);

    tensor_t *incSymInt32 = buildSym(n, (int32_t[]){5, -2, 8}, 0.25f);
    quantization_t symArith;
    symInt32QConfig_t symArithQC;
    initSymInt32QConfig(HALF_AWAY, &symArithQC);
    initSymInt32Quantization(&symArithQC, &symArith);
    executeOp(
        &(opSpec_t){
            .kernel = executeOpIdentityKernel,
            .inputs = (tensor_t *[]){incSymInt32},
            .nInputs = 1,
            .arithmetic = arithmeticFromQuantization(&symArith),
            .mode = OUT_ACC_FIXED_SCALE,
        },
        targetViaSymInt32);

    int32_t gotFloat[3];
    int32_t gotSymInt32[3];
    symTestUnpackSignExtend(targetViaFloat->data, 8, gotFloat, n);
    symTestUnpackSignExtend(targetViaSymInt32->data, 8, gotSymInt32, n);
    float scaleFloat =
        odtScaleToFloat(((symQConfig_t *)targetViaFloat->quantization->qConfig)->scales[0]);
    float scaleSymInt32 =
        odtScaleToFloat(((symQConfig_t *)targetViaSymInt32->quantization->qConfig)->scales[0]);
    freeTensor(incSymInt32);
    freeTensor(incFloat);
    freeTensor(targetViaSymInt32);
    freeTensor(targetViaFloat);
    TEST_ASSERT_EQUAL_INT32_ARRAY(gotFloat, gotSymInt32, n);
    TEST_ASSERT_EQUAL_FLOAT(scaleFloat, scaleSymInt32);
}

/* DYNAMIC_RESCALE on a packed SYM target must match
 * accumulateFloatIntoSymTensorRescale exactly and must actually RE-DERIVE the
 * grid from the new absmax (not carry the old one) -- the defining
 * difference from the FIXED_SCALE arm above. Seed scale 0.1 is small; the
 * increment (+-50) dwarfs the seed values, so a correctly re-derived scale
 * must land close to 50.4/127 (~0.397), several times the old 0.1 --
 * anti-vacuity against a mutant that carries the old scale instead. */
void testAccDynamicSymPackedRederivesScaleMatchesRescalePrimitive(void) {
    size_t n = 2;
    int32_t seedMant[] = {4, -2};
    tensor_t *target = buildPackedSym(n, seedMant, 8, 0.1f);
    tensor_t *ref = buildPackedSym(n, seedMant, 8, 0.1f);
    tensor_t *inc = buildFloat(n, (float[]){50.0f, -50.0f});
    quantization_t floatArith;
    initFloat32Quantization(&floatArith);

    executeOp(
        &(opSpec_t){
            .kernel = executeOpIdentityKernel,
            .inputs = (tensor_t *[]){inc},
            .nInputs = 1,
            .arithmetic = arithmeticFromQuantization(&floatArith),
            .mode = OUT_ACC_DYNAMIC_RESCALE,
        },
        target);
    float incVals[] = {50.0f, -50.0f};
    accumulateFloatIntoSymTensorRescale(ref, incVals, n, NULL);

    int32_t got[2];
    int32_t want[2];
    symTestUnpackSignExtend(target->data, 8, got, n);
    symTestUnpackSignExtend(ref->data, 8, want, n);
    float gotScale = odtScaleToFloat(((symQConfig_t *)target->quantization->qConfig)->scales[0]);
    float wantScale = odtScaleToFloat(((symQConfig_t *)ref->quantization->qConfig)->scales[0]);
    freeTensor(inc);
    freeTensor(ref);
    freeTensor(target);
    TEST_ASSERT_EQUAL_INT32_ARRAY(want, got, n);
    TEST_ASSERT_EQUAL_FLOAT(wantScale, gotScale);
    TEST_ASSERT_TRUE(gotScale > 3.0f * 0.1f); /* re-derived (~0.397), not carried at 0.1 */
}

/* DYNAMIC_RESCALE analog of
 * testAccFixedSymPackedAcceptsSymInt32IntermediateBitIdenticalToFloatBridge:
 * a SYM_INT32 intermediate must reach the SAME packed-SYM result as a
 * value-identical FLOAT32 intermediate under OUT_ACC_DYNAMIC_RESCALE too.
 * The FIXED_SCALE bridge test never reaches accumulateTensorIntoSymRescale
 * (the tensor-typed streamed entry point for this mode); this is its only
 * executeOp-level coverage. Fixture identical to the FIXED_SCALE bridge test
 * (5*0.25=1.25, -2*0.25=-0.5, 8*0.25=2.0 -- exact binary fractions).
 * Mutation guard: dropping the SYM_INT32 branch (e.g. always treating the
 * intermediate as FLOAT32, misreading its raw int32 bits as float) makes
 * targetViaSymInt32 diverge from targetViaFloat -- RED. */
void testAccDynamicSymPackedAcceptsSymInt32IntermediateBitIdenticalToFloatBridge(void) {
    size_t n = 3;
    int32_t seedMant[] = {10, -20, 5};
    tensor_t *targetViaFloat = buildPackedSym(n, seedMant, 8, 0.05f);
    tensor_t *targetViaSymInt32 = buildPackedSym(n, seedMant, 8, 0.05f);

    tensor_t *incFloat = buildFloat(n, (float[]){1.25f, -0.5f, 2.0f});
    quantization_t floatArith;
    initFloat32Quantization(&floatArith);
    executeOp(
        &(opSpec_t){
            .kernel = executeOpIdentityKernel,
            .inputs = (tensor_t *[]){incFloat},
            .nInputs = 1,
            .arithmetic = arithmeticFromQuantization(&floatArith),
            .mode = OUT_ACC_DYNAMIC_RESCALE,
        },
        targetViaFloat);

    tensor_t *incSymInt32 = buildSym(n, (int32_t[]){5, -2, 8}, 0.25f);
    quantization_t symArith;
    symInt32QConfig_t symArithQC;
    initSymInt32QConfig(HALF_AWAY, &symArithQC);
    initSymInt32Quantization(&symArithQC, &symArith);
    executeOp(
        &(opSpec_t){
            .kernel = executeOpIdentityKernel,
            .inputs = (tensor_t *[]){incSymInt32},
            .nInputs = 1,
            .arithmetic = arithmeticFromQuantization(&symArith),
            .mode = OUT_ACC_DYNAMIC_RESCALE,
        },
        targetViaSymInt32);

    int32_t gotFloat[3];
    int32_t gotSymInt32[3];
    symTestUnpackSignExtend(targetViaFloat->data, 8, gotFloat, n);
    symTestUnpackSignExtend(targetViaSymInt32->data, 8, gotSymInt32, n);
    float scaleFloat =
        odtScaleToFloat(((symQConfig_t *)targetViaFloat->quantization->qConfig)->scales[0]);
    float scaleSymInt32 =
        odtScaleToFloat(((symQConfig_t *)targetViaSymInt32->quantization->qConfig)->scales[0]);
    freeTensor(incSymInt32);
    freeTensor(incFloat);
    freeTensor(targetViaSymInt32);
    freeTensor(targetViaFloat);
    TEST_ASSERT_EQUAL_INT32_ARRAY(gotFloat, gotSymInt32, n);
    TEST_ASSERT_EQUAL_FLOAT(scaleFloat, scaleSymInt32);
}

/* ASYM DYNAMIC_RESCALE happy path (the only supported ASYM accumulate
 * mode) must match accumulateFloatIntoAsymTensorRescale exactly (fresh
 * affine grid every store). Fixture matches the ASYM-rescale
 * fixture: ASYM@5 codes {12,16,20,24} @
 * scale=0.25/zeroPoint=+4 (code-domain) dequant to {2,3,4,5}. */
void testAccDynamicAsymPackedMatchesRescalePrimitive(void) {
    size_t n = 4;
    int32_t seedCodes[] = {12, 16, 20, 24};
    tensor_t *target = buildAsymPacked(n, seedCodes, 5, 0.25f, 4);
    tensor_t *ref = buildAsymPacked(n, seedCodes, 5, 0.25f, 4);
    tensor_t *inc = buildFloat(n, (float[]){1.0f, -0.5f, 2.0f, 0.25f});
    quantization_t floatArith;
    initFloat32Quantization(&floatArith);

    executeOp(
        &(opSpec_t){
            .kernel = executeOpIdentityKernel,
            .inputs = (tensor_t *[]){inc},
            .nInputs = 1,
            .arithmetic = arithmeticFromQuantization(&floatArith),
            .mode = OUT_ACC_DYNAMIC_RESCALE,
        },
        target);
    float incVals[] = {1.0f, -0.5f, 2.0f, 0.25f};
    accumulateFloatIntoAsymTensorRescale(ref, incVals, n, NULL);

    int32_t got[4];
    int32_t want[4];
    byteConversion(target->data, 5, (uint8_t *)got, 32,
                   n); /* asym codes: non-negative, no sign-extend */
    byteConversion(ref->data, 5, (uint8_t *)want, 32, n);
    float gotScale = odtScaleToFloat(((asymQConfig_t *)target->quantization->qConfig)->scales[0]);
    float wantScale = odtScaleToFloat(((asymQConfig_t *)ref->quantization->qConfig)->scales[0]);
    uint16_t gotZp = ((asymQConfig_t *)target->quantization->qConfig)->zeroPoints[0];
    uint16_t wantZp = ((asymQConfig_t *)ref->quantization->qConfig)->zeroPoints[0];
    freeTensor(inc);
    freeTensor(ref);
    freeTensor(target);
    TEST_ASSERT_EQUAL_INT32_ARRAY(want, got, n);
    TEST_ASSERT_EQUAL_FLOAT(wantScale, gotScale);
    TEST_ASSERT_EQUAL_INT32(wantZp, gotZp);
}

/* SYM_INT32 intermediate bridging analog of the SYM DYNAMIC_RESCALE bridge
 * test above, for ASYM targets -- exercises accumulateTensorIntoAsymRescale,
 * the tensor-typed streamed entry point (the FLOAT32-intermediate coverage
 * above never reaches this branch). Fixture: incSymInt32 dequantizes
 * bit-exact to the same values as incFloat (4*0.25=1.0, -2*0.25=-0.5,
 * 8*0.25=2.0, 1*0.25=0.25 -- exact binary fractions).
 * Mutation guard: dropping the SYM_INT32 branch makes targetViaSymInt32
 * diverge from targetViaFloat -- RED. */
void testAccDynamicAsymPackedAcceptsSymInt32IntermediateBitIdenticalToFloatBridge(void) {
    size_t n = 4;
    int32_t seedCodes[] = {12, 16, 20, 24};
    tensor_t *targetViaFloat = buildAsymPacked(n, seedCodes, 5, 0.25f, 4);
    tensor_t *targetViaSymInt32 = buildAsymPacked(n, seedCodes, 5, 0.25f, 4);

    tensor_t *incFloat = buildFloat(n, (float[]){1.0f, -0.5f, 2.0f, 0.25f});
    quantization_t floatArith;
    initFloat32Quantization(&floatArith);
    executeOp(
        &(opSpec_t){
            .kernel = executeOpIdentityKernel,
            .inputs = (tensor_t *[]){incFloat},
            .nInputs = 1,
            .arithmetic = arithmeticFromQuantization(&floatArith),
            .mode = OUT_ACC_DYNAMIC_RESCALE,
        },
        targetViaFloat);

    tensor_t *incSymInt32 = buildSym(n, (int32_t[]){4, -2, 8, 1}, 0.25f);
    quantization_t symArith;
    symInt32QConfig_t symArithQC;
    initSymInt32QConfig(HALF_AWAY, &symArithQC);
    initSymInt32Quantization(&symArithQC, &symArith);
    executeOp(
        &(opSpec_t){
            .kernel = executeOpIdentityKernel,
            .inputs = (tensor_t *[]){incSymInt32},
            .nInputs = 1,
            .arithmetic = arithmeticFromQuantization(&symArith),
            .mode = OUT_ACC_DYNAMIC_RESCALE,
        },
        targetViaSymInt32);

    int32_t gotFloat[4];
    int32_t gotSymInt32[4];
    byteConversion(targetViaFloat->data, 5, (uint8_t *)gotFloat, 32, n);
    byteConversion(targetViaSymInt32->data, 5, (uint8_t *)gotSymInt32, 32, n);
    float scaleFloat =
        odtScaleToFloat(((asymQConfig_t *)targetViaFloat->quantization->qConfig)->scales[0]);
    float scaleSymInt32 =
        odtScaleToFloat(((asymQConfig_t *)targetViaSymInt32->quantization->qConfig)->scales[0]);
    uint16_t zpFloat = ((asymQConfig_t *)targetViaFloat->quantization->qConfig)->zeroPoints[0];
    uint16_t zpSymInt32 =
        ((asymQConfig_t *)targetViaSymInt32->quantization->qConfig)->zeroPoints[0];
    freeTensor(incSymInt32);
    freeTensor(incFloat);
    freeTensor(targetViaSymInt32);
    freeTensor(targetViaFloat);
    TEST_ASSERT_EQUAL_INT32_ARRAY(gotFloat, gotSymInt32, n);
    TEST_ASSERT_EQUAL_FLOAT(scaleFloat, scaleSymInt32);
    TEST_ASSERT_EQUAL_INT32(zpFloat, zpSymInt32);
}

/* Grad-width contract moved from layerNormValidateSymGrad: SYM targets wider
 * than ODT_SYM_GRAD_QMAXBITS abort. */
void testAccIntoTooWideSymTargetAborts(void) {
    tensor_t *inc = buildFloat(2, (float[]){1.f, 2.f});
    tensor_t *grad = buildSym(2, (int32_t[]){0, 0}, 1.0f);
    ((symInt32QConfig_t *)grad->quantization->qConfig)->qMaxBits = 24; /* > 16 */
    quantization_t floatArith;
    initFloat32Quantization(&floatArith);

    ASSERT_EXITS_WITH_FAILURE(executeOp(
        &(opSpec_t){
            .kernel = executeOpIdentityKernel,
            .inputs = (tensor_t *[]){inc},
            .nInputs = 1,
            .arithmetic = arithmeticFromQuantization(&floatArith),
            .mode = OUT_ACC_DYNAMIC_RESCALE,
        },
        grad));

    freeTensor(grad);
    freeTensor(inc);
}

/* The same ODT_SYM_GRAD_QMAXBITS(16) contract applies to packed SYM targets
 * (the mirror of the existing SYM_INT32 guard). qBits=17 packs and
 * unpacks fine on its own (packChunkGuarded allows up to 31) -- only the grad
 * contract rejects it. */
void testAccIntoTooWidePackedSymTargetAborts(void) {
    size_t n = 2;
    tensor_t *target = buildPackedSym(n, (int32_t[]){0, 0}, 17, 1.0f); /* 17 > 16 */
    tensor_t *inc = buildFloat(n, (float[]){1.f, 2.f});
    quantization_t floatArith;
    initFloat32Quantization(&floatArith);

    ASSERT_EXITS_WITH_FAILURE(executeOp(
        &(opSpec_t){
            .kernel = executeOpIdentityKernel,
            .inputs = (tensor_t *[]){inc},
            .nInputs = 1,
            .arithmetic = arithmeticFromQuantization(&floatArith),
            .mode = OUT_ACC_FIXED_SCALE,
        },
        target));

    freeTensor(target);
    freeTensor(inc);
}

/* no fit-preserving ASYM pack exists, so OUT_ACC_FIXED_SCALE on an ASYM
 * target must abort rather than silently behave like DYNAMIC_RESCALE.
 * Mutation guard: dropping this guard (falling through to the rescale path)
 * lets the child exit 0 -- RED. */
void testAccFixedScaleOnAsymTargetAborts(void) {
    size_t n = 2;
    tensor_t *target = buildAsymPacked(n, (int32_t[]){0, 0}, 8, 1.0f, 0);
    tensor_t *inc = buildFloat(n, (float[]){1.f, -1.f});
    quantization_t floatArith;
    initFloat32Quantization(&floatArith);

    ASSERT_EXITS_WITH_FAILURE(executeOp(
        &(opSpec_t){
            .kernel = executeOpIdentityKernel,
            .inputs = (tensor_t *[]){inc},
            .nInputs = 1,
            .arithmetic = arithmeticFromQuantization(&floatArith),
            .mode = OUT_ACC_FIXED_SCALE,
        },
        target));

    freeTensor(target);
    freeTensor(inc);
}

/* Stack BFP target for the accumulateOut arm: codes packed
 * verbatim at mantissaBits, exponents/geometry field-assigned -- the seeding
 * idiom of the BFP operand tests below and UnitTestTensorConversion.c. */
static void buildBfpTarget(tensor_t *t, uint8_t *data, shape_t *shape, quantization_t *q,
                           bfpQConfig_t *qc, const int32_t *codes, size_t n) {
    initBfpQuantization(qc, q);
    byteConversion((uint8_t *)codes, 32, data, qc->mantissaBits, n);
    setTensorValues(t, data, shape, q, NULL);
}

/* DYNAMIC_RESCALE into a BFP-stored grad target: the epilogue must re-derive
 * every group's exponent from the decoded-plus-increment absmax (the
 * RederivesExponents engine fixture, all steps exact): group0 stored
 * 127 -> 126, group1 125 -> 127 (over a power-of-two boundary), codes
 * {20,-6,16,-4}. Mutation guard: dispatching the FixedGrid twin instead
 * carries the old grid -> group1's value 16 at scale 0.25 is code 64,
 * overflowing 6 bits -> abort, RED by crash. */
void testAccDynamicIntoBfpTargetRederivesExponents(void) {
    size_t n = 4;
    size_t dims[] = {4};
    size_t order[] = {0};
    shape_t shape = {.dimensions = dims, .numberOfDimensions = 1, .orderOfDimensions = order};
    uint8_t exponents[2] = {127, 125};
    bfpQConfig_t qc = {.exponents = exponents,
                       .numGroups = 2,
                       .groupSize = 2,
                       .roundingMode = HALF_AWAY,
                       .mantissaBits = 6,
                       .exponentBits = 8};
    quantization_t q;
    uint8_t data[3];
    tensor_t target;
    buildBfpTarget(&target, data, &shape, &q, &qc, (int32_t[]){8, -4, 16, 8}, n);

    tensor_t *inc = buildFloat(n, (float[]){2.f, 1.f, 12.f, -6.f});
    quantization_t floatArith;
    initFloat32Quantization(&floatArith);
    executeOp(
        &(opSpec_t){
            .kernel = executeOpIdentityKernel,
            .inputs = (tensor_t *[]){inc},
            .nInputs = 1,
            .arithmetic = arithmeticFromQuantization(&floatArith),
            .mode = OUT_ACC_DYNAMIC_RESCALE,
        },
        &target);

    int32_t got[4];
    symTestUnpackSignExtend(data, 6, got, n);
    freeTensor(inc);
    TEST_ASSERT_EQUAL_UINT8(126, exponents[0]);
    TEST_ASSERT_EQUAL_UINT8(127, exponents[1]);
    int32_t expected[4] = {20, -6, 16, -4};
    TEST_ASSERT_EQUAL_INT32_ARRAY(expected, got, n);
}

/* FIXED_SCALE into a zero-state BFP target (the packed-SYM
 * DerivesThenCarriesGrid clone): call 1 derives the per-group grid from the
 * increment ({127,129}), call 2 must CARRY it verbatim. Both calls are
 * checked byte-for-byte against the float primitive. Anti-vacuity of the
 * carried-grid assert: call 2's group1 sums SHRINK to absmax 4, so a
 * mode-swap mutant (Rescale dispatched instead) re-derives stored 127 and
 * codes {4,0} where carry keeps 129 and {1,0} -- rederive does NOT coincide
 * with carry here (a first-draft inc2 where they coincided was vacuous;
 * house throwaway-harness cross-check). */
void testAccFixedIntoBfpTargetCarriesGrid(void) {
    size_t n = 4;
    size_t dims[] = {4};
    size_t order[] = {0};
    shape_t shape = {.dimensions = dims, .numberOfDimensions = 1, .orderOfDimensions = order};
    uint8_t exponents[2] = {127, 127};
    bfpQConfig_t qc = {.exponents = exponents,
                       .numGroups = 2,
                       .groupSize = 2,
                       .roundingMode = HALF_AWAY,
                       .mantissaBits = 4,
                       .exponentBits = 8};
    quantization_t q;
    uint8_t data[2];
    tensor_t target;
    buildBfpTarget(&target, data, &shape, &q, &qc, (int32_t[]){0, 0, 0, 0}, n);

    uint8_t refExponents[2] = {127, 127};
    bfpQConfig_t refQC = {.exponents = refExponents,
                          .numGroups = 2,
                          .groupSize = 2,
                          .roundingMode = HALF_AWAY,
                          .mantissaBits = 4,
                          .exponentBits = 8};
    quantization_t refQ;
    uint8_t refData[2];
    tensor_t ref;
    buildBfpTarget(&ref, refData, &shape, &refQ, &refQC, (int32_t[]){0, 0, 0, 0}, n);

    quantization_t floatArith;
    initFloat32Quantization(&floatArith);
    tensor_t *inc1T = buildFloat(n, (float[]){6.f, 1.f, 28.f, -7.f});
    executeOp(
        &(opSpec_t){
            .kernel = executeOpIdentityKernel,
            .inputs = (tensor_t *[]){inc1T},
            .nInputs = 1,
            .arithmetic = arithmeticFromQuantization(&floatArith),
            .mode = OUT_ACC_FIXED_SCALE,
        },
        &target);
    float inc1[] = {6.f, 1.f, 28.f, -7.f};
    accumulateFloatIntoBfpTensorFixedGrid(&ref, inc1, n, NULL);
    uint8_t expAfterCall1[2] = {exponents[0], exponents[1]};

    tensor_t *inc2T = buildFloat(n, (float[]){1.f, -1.f, -24.f, 8.f});
    executeOp(
        &(opSpec_t){
            .kernel = executeOpIdentityKernel,
            .inputs = (tensor_t *[]){inc2T},
            .nInputs = 1,
            .arithmetic = arithmeticFromQuantization(&floatArith),
            .mode = OUT_ACC_FIXED_SCALE,
        },
        &target);
    float inc2[] = {1.f, -1.f, -24.f, 8.f};
    accumulateFloatIntoBfpTensorFixedGrid(&ref, inc2, n, NULL);

    int32_t got[4];
    symTestUnpackSignExtend(data, 4, got, n);
    freeTensor(inc2T);
    freeTensor(inc1T);
    TEST_ASSERT_EQUAL_UINT8_ARRAY(refExponents, exponents, 2);
    TEST_ASSERT_EQUAL_UINT8_ARRAY(refData, data, 2);
    TEST_ASSERT_EQUAL_UINT8(expAfterCall1[0], exponents[0]); /* carried, not re-derived */
    TEST_ASSERT_EQUAL_UINT8(expAfterCall1[1], exponents[1]);
    TEST_ASSERT_EQUAL_UINT8(127, exponents[0]);
    TEST_ASSERT_EQUAL_UINT8(129, exponents[1]);
    int32_t expected[4] = {7, 0, 1, 0};
    TEST_ASSERT_EQUAL_INT32_ARRAY(expected, got, n);
}

/* The BFP arm's tensor-typed branch: an ARITH_SYM_INT32 raw intermediate
 * (identity kernel propagates mantissas {8,4,48,-24} AND scale 0.25 -- exact
 * dequant image {2,1,12,-6}) must reach the SAME result as the tensor twin
 * primitive on identical data -- the RederivesExponents golds. Mutation
 * guard: a mode-swap in the tensor-typed branch (FixedGrid dispatched under
 * DYNAMIC) carries the old grid -> group1 value 16 at scale 0.25 is code 64
 * -> 6-bit overflow abort, RED by crash. */
void testAccDynamicSymInt32IntermediateIntoBfpTargetMatchesTensorTwin(void) {
    size_t n = 4;
    size_t dims[] = {4};
    size_t order[] = {0};
    shape_t shape = {.dimensions = dims, .numberOfDimensions = 1, .orderOfDimensions = order};
    uint8_t exponents[2] = {127, 125};
    bfpQConfig_t qc = {.exponents = exponents,
                       .numGroups = 2,
                       .groupSize = 2,
                       .roundingMode = HALF_AWAY,
                       .mantissaBits = 6,
                       .exponentBits = 8};
    quantization_t q;
    uint8_t data[3];
    tensor_t target;
    buildBfpTarget(&target, data, &shape, &q, &qc, (int32_t[]){8, -4, 16, 8}, n);

    uint8_t refExponents[2] = {127, 125};
    bfpQConfig_t refQC = {.exponents = refExponents,
                          .numGroups = 2,
                          .groupSize = 2,
                          .roundingMode = HALF_AWAY,
                          .mantissaBits = 6,
                          .exponentBits = 8};
    quantization_t refQ;
    uint8_t refData[3];
    tensor_t ref;
    buildBfpTarget(&ref, refData, &shape, &refQ, &refQC, (int32_t[]){8, -4, 16, 8}, n);

    tensor_t *incSymInt32 = buildSym(n, (int32_t[]){8, 4, 48, -24}, 0.25f);
    quantization_t symArith;
    symInt32QConfig_t symArithQC;
    initSymInt32QConfig(HALF_AWAY, &symArithQC);
    initSymInt32Quantization(&symArithQC, &symArith);
    executeOp(
        &(opSpec_t){
            .kernel = executeOpIdentityKernel,
            .inputs = (tensor_t *[]){incSymInt32},
            .nInputs = 1,
            .arithmetic = arithmeticFromQuantization(&symArith),
            .mode = OUT_ACC_DYNAMIC_RESCALE,
        },
        &target);
    accumulateTensorIntoBfpRescale(&ref, incSymInt32, NULL);

    int32_t got[4];
    symTestUnpackSignExtend(data, 6, got, n);
    freeTensor(incSymInt32);
    TEST_ASSERT_EQUAL_UINT8_ARRAY(refExponents, exponents, 2);
    TEST_ASSERT_EQUAL_UINT8_ARRAY(refData, data, 3);
    TEST_ASSERT_EQUAL_UINT8(126, exponents[0]); /* the RederivesExponents golds */
    TEST_ASSERT_EQUAL_UINT8(127, exponents[1]);
    int32_t expected[4] = {20, -6, 16, -4};
    TEST_ASSERT_EQUAL_INT32_ARRAY(expected, got, n);
}

/* The 4th cell of the BFP accumulateOut dispatch matrix (TENSOR intermediate
 * x OUT_ACC_FIXED_SCALE), the one the three tests above leave unpinned: an
 * ARITH_SYM_INT32 raw intermediate under FIXED_SCALE must reach the
 * FixedGrid tensor twin. Two calls on a zero-state target (the CarriesGrid
 * shape, mantissas * 0.25 = its float literals exactly): call 1 derives
 * {127,129} from the increment alone, call 2 must CARRY that grid -- its
 * group1 sums SHRINK to absmax 4, so a mode-swap mutant (Rescale dispatched
 * in this cell) re-derives stored 127 and codes {4,0} where carry keeps 129
 * and {1,0} (CarriesGrid's anti-vacuity inc2; call 1 alone cannot see the
 * swap because fresh-derive and rescale coincide on an all-zero target).
 * Byte-for-byte against the tensor twin primitive on identical data. */
void testAccFixedSymInt32IntermediateIntoBfpTargetCarriesGrid(void) {
    size_t n = 4;
    size_t dims[] = {4};
    size_t order[] = {0};
    shape_t shape = {.dimensions = dims, .numberOfDimensions = 1, .orderOfDimensions = order};
    uint8_t exponents[2] = {127, 127};
    bfpQConfig_t qc = {.exponents = exponents,
                       .numGroups = 2,
                       .groupSize = 2,
                       .roundingMode = HALF_AWAY,
                       .mantissaBits = 4,
                       .exponentBits = 8};
    quantization_t q;
    uint8_t data[2];
    tensor_t target;
    buildBfpTarget(&target, data, &shape, &q, &qc, (int32_t[]){0, 0, 0, 0}, n);

    uint8_t refExponents[2] = {127, 127};
    bfpQConfig_t refQC = {.exponents = refExponents,
                          .numGroups = 2,
                          .groupSize = 2,
                          .roundingMode = HALF_AWAY,
                          .mantissaBits = 4,
                          .exponentBits = 8};
    quantization_t refQ;
    uint8_t refData[2];
    tensor_t ref;
    buildBfpTarget(&ref, refData, &shape, &refQ, &refQC, (int32_t[]){0, 0, 0, 0}, n);

    quantization_t symArith;
    symInt32QConfig_t symArithQC;
    initSymInt32QConfig(HALF_AWAY, &symArithQC);
    initSymInt32Quantization(&symArithQC, &symArith);

    tensor_t *inc1 = buildSym(n, (int32_t[]){24, 4, 112, -28}, 0.25f);
    executeOp(
        &(opSpec_t){
            .kernel = executeOpIdentityKernel,
            .inputs = (tensor_t *[]){inc1},
            .nInputs = 1,
            .arithmetic = arithmeticFromQuantization(&symArith),
            .mode = OUT_ACC_FIXED_SCALE,
        },
        &target);
    accumulateTensorIntoBfpFixedGrid(&ref, inc1, NULL);
    uint8_t expAfterCall1[2] = {exponents[0], exponents[1]};

    tensor_t *inc2 = buildSym(n, (int32_t[]){4, -4, -96, 32}, 0.25f);
    executeOp(
        &(opSpec_t){
            .kernel = executeOpIdentityKernel,
            .inputs = (tensor_t *[]){inc2},
            .nInputs = 1,
            .arithmetic = arithmeticFromQuantization(&symArith),
            .mode = OUT_ACC_FIXED_SCALE,
        },
        &target);
    accumulateTensorIntoBfpFixedGrid(&ref, inc2, NULL);

    int32_t got[4];
    symTestUnpackSignExtend(data, 4, got, n);
    freeTensor(inc2);
    freeTensor(inc1);
    TEST_ASSERT_EQUAL_UINT8_ARRAY(refExponents, exponents, 2);
    TEST_ASSERT_EQUAL_UINT8_ARRAY(refData, data, 2);
    TEST_ASSERT_EQUAL_UINT8(expAfterCall1[0], exponents[0]); /* carried, not re-derived */
    TEST_ASSERT_EQUAL_UINT8(expAfterCall1[1], exponents[1]);
    TEST_ASSERT_EQUAL_UINT8(127, exponents[0]);
    TEST_ASSERT_EQUAL_UINT8(129, exponents[1]);
    int32_t expected[4] = {7, 0, 1, 0};
    TEST_ASSERT_EQUAL_INT32_ARRAY(expected, got, n);
}

/* ---- opSpec_t: ctx / auxOut / FIXED_SCALE roundingMode --- */

typedef struct {
    float addend;
} testCtx_t;

/* Adapter proving ctx actually reaches the kernel: adds ctx->addend to every
 * element of operand 0 into rawOut. If the funnel dropped/NULLed ctx this
 * would crash (NULL deref) or - if silently defaulted - would leave the
 * output un-added; the pinned +10 catches either regression. */
static void kernelAddsCtx(tensor_t **ops, size_t nOps, tensor_t *rawOut, tensor_t *auxOut,
                          const void *ctx, rngStream_t *rs) {
    (void)nOps;
    (void)auxOut;
    const testCtx_t *c = (const testCtx_t *)ctx;
    size_t n = calcNumberOfElementsByTensor(ops[0]);
    float *src = (float *)ops[0]->data;
    float *dst = (float *)rawOut->data;
    for (size_t i = 0; i < n; i++) {
        dst[i] = src[i] + c->addend;
    }
}

void testCtxReachesKernel(void) {
    tensor_t *in = buildFloat(2, (float[]){1.0f, -2.0f});
    tensor_t *out = buildFloat(2, (float[]){0.f, 0.f});
    quantization_t floatArith;
    initFloat32Quantization(&floatArith);
    testCtx_t ctx = {.addend = 10.0f};

    executeOp(
        &(opSpec_t){
            .kernel = kernelAddsCtx,
            .ctx = &ctx,
            .inputs = (tensor_t *[]){in},
            .nInputs = 1,
            .arithmetic = arithmeticFromQuantization(&floatArith),
            .mode = OUT_WRITE,
        },
        out);

    float got0 = ((float *)out->data)[0];
    float got1 = ((float *)out->data)[1];
    freeTensor(out);
    freeTensor(in);
    TEST_ASSERT_EQUAL_FLOAT(11.0f, got0); /* 1.0 + ctx->addend(10) */
    TEST_ASSERT_EQUAL_FLOAT(8.0f, got1);  /* -2.0 + 10 */
}

#define AUX_SENTINEL_SCALE 0.77734375f /* 199 * 2^-8, canonical */

/* Adapter writing distinct values into rawOut and auxOut, plus a sentinel SYM
 * scale on auxOut that no funnel machinery would ever produce on its own
 * (AUX_SENTINEL_SCALE). auxOut is a DIFFERENT dtype (SYM_INT32) from the FLOAT32
 * arithmetic/target here specifically so that, if a future edit accidentally
 * routed auxOut through writeOut/accumulateOut (funnel-converting it), the
 * requant would recompute its scale from the data's absmax and destroy the
 * sentinel - this test would then fail. */
static void kernelWritesAuxVerbatim(tensor_t **ops, size_t nOps, tensor_t *rawOut, tensor_t *auxOut,
                                    const void *ctx, rngStream_t *rs) {
    (void)nOps;
    (void)ctx;
    size_t n = calcNumberOfElementsByTensor(ops[0]);
    float *src = (float *)ops[0]->data;
    float *dst = (float *)rawOut->data;
    int32_t *aux = (int32_t *)auxOut->data;
    for (size_t i = 0; i < n; i++) {
        dst[i] = src[i];
        aux[i] = (int32_t)(i + 7); /* sentinel indices, unrelated to op values */
    }
    ((symInt32QConfig_t *)auxOut->quantization->qConfig)->scale = odtTestScale(AUX_SENTINEL_SCALE);
}

void testAuxOutIsKernelWrittenVerbatimAndNeverFunnelConverted(void) {
    tensor_t *in = buildFloat(2, (float[]){3.0f, -4.0f});
    tensor_t *out = buildFloat(2, (float[]){0.f, 0.f});
    tensor_t *aux = buildSym(2, (int32_t[]){0, 0}, 1.0f);
    quantization_t floatArith;
    initFloat32Quantization(&floatArith);

    executeOp(
        &(opSpec_t){
            .kernel = kernelWritesAuxVerbatim,
            .inputs = (tensor_t *[]){in},
            .nInputs = 1,
            .arithmetic = arithmeticFromQuantization(&floatArith),
            .mode = OUT_WRITE,
            .auxOut = aux,
        },
        out);

    float outGot0 = ((float *)out->data)[0];
    float outGot1 = ((float *)out->data)[1];
    int32_t auxGot0 = ((int32_t *)aux->data)[0];
    int32_t auxGot1 = ((int32_t *)aux->data)[1];
    float auxScale = odtScaleToFloat(((symInt32QConfig_t *)aux->quantization->qConfig)->scale);
    freeTensor(aux);
    freeTensor(out);
    freeTensor(in);
    TEST_ASSERT_EQUAL_FLOAT(3.0f, outGot0); /* target: untouched by auxOut content */
    TEST_ASSERT_EQUAL_FLOAT(-4.0f, outGot1);
    TEST_ASSERT_EQUAL_INT32(7, auxGot0); /* auxOut: kernel's verbatim write survives */
    TEST_ASSERT_EQUAL_INT32(8, auxGot1);
    TEST_ASSERT_FLOAT_WITHIN(1e-9f, AUX_SENTINEL_SCALE, auxScale); /* sentinel scale untouched */
}

/* OUT_ACC_FIXED_SCALE must consult the TARGET's roundingMode via
 * rescaleIntoAccumulatorScale, not a bare roundf (which is HALF_AWAY-only and
 * ignores SR jitter entirely). Values are chosen so the pre-rescale ratio
 * lands exactly on a HALF_AWAY tie (705*2^-7/2^-6 = 352.5, -705*... = -352.5).
 * SR_HALF_AWAY lifts a magnitude iff u < frac (the exact SR law), so element 1
 * (frac 0.5, draw 0.794 >= 0.5) provably diverges from HALF_AWAY; element 0
 * (draw 0.0817 < 0.5) lifts to the same 353 as HALF_AWAY and only pins the
 * stream order (draw 0 belongs to element 0).
 *
 * The rescale draws twice (one per element, in element order) from the op
 * key's ACC(0) stream, fold(key, ACC = 11, 0), key = rngKeyFromSeed(31):
 *   uv run python -c "from examples._shared.keyed_rng import (fold, key_from_seed as kfs,
 *   open_stream as o, next_unit_float as u); s = o(fold(kfs(31), 11, 0)); s, j0 = u(s); print(
 *   j0, u(s)[1])"
 * prints j0 = 0.0817152..., j1 = 0.7940227... :
 *   HALF_AWAY:   round(352.5)  = 353 ;  round(-352.5) = -353  (the OLD bare-
 *                roundf behavior this test would still show if the epilogue
 *                ignored the target's roundingMode - anti-vacuity, element 1)
 *   SR_HALF_AWAY: 352.5:  t = 352, frac 0.5, j0 = 0.0817 < 0.5 -> lift -> 353
 *                 -352.5: t = -352, frac -0.5, j1 = 0.794 >= 0.5 -> no
 *                         lower -> -352
 * Target scale must stay EXACTLY 2^-6 (never re-derived), matching
 * testAccFixedSymIntoSymRescalesIntoExistingScale's HALF_AWAY pin (the
 * "bit-identical for HALF_AWAY" case). */
#define SR_GOLD_KEY_SEED 31u

void testAccFixedScaleHonorsTargetSrRoundingMode(void) {
    tensor_t *inc = buildSym(2, (int32_t[]){705, -705}, 0.0078125f);
    tensor_t *grad = buildSym(2, (int32_t[]){0, 0}, 0.015625f);
    ((symInt32QConfig_t *)grad->quantization->qConfig)->roundingMode = SR_HALF_AWAY;
    quantization_t arith;
    symInt32QConfig_t arithQC;
    initSymInt32QConfig(HALF_AWAY, &arithQC); /* arithmetic's own roundingMode is
                                               * irrelevant to FIXED_SCALE's
                                               * epilogue rescale (target's is
                                               * what counts) */
    initSymInt32Quantization(&arithQC, &arith);
    const rngKey_t key = rngKeyFromSeed(SR_GOLD_KEY_SEED);

    executeOp(
        &(opSpec_t){
            .kernel = executeOpIdentityKernel,
            .inputs = (tensor_t *[]){inc},
            .nInputs = 1,
            .arithmetic = arithmeticFromQuantization(&arith),
            .key = &key,
            .mode = OUT_ACC_FIXED_SCALE,
        },
        grad);

    int32_t g0 = ((int32_t *)grad->data)[0];
    int32_t g1 = ((int32_t *)grad->data)[1];
    float gScale = odtScaleToFloat(((symInt32QConfig_t *)grad->quantization->qConfig)->scale);
    freeTensor(grad);
    freeTensor(inc);
    TEST_ASSERT_EQUAL_INT(353, g0);
    TEST_ASSERT_EQUAL_INT_MESSAGE(-352, g1, "SR (-352), not HALF_AWAY (-353)");
    TEST_ASSERT_FLOAT_WITHIN(1e-9f, 0.015625f, gScale);
}

/* ---- writesInPlaceSafe / rawData aliasing (OUT_WRITE only,
 * FLOAT32 arithmetic + FLOAT32 target) ------------------------------------ */

/* probeAddOneKernel is elementwise (reads in[i] before writing out[i]). */
static const void *g_probeRawOutData;
static void probeAddOneKernel(tensor_t **operands, size_t nOperands, tensor_t *rawOut,
                              tensor_t *auxOut, const void *ctx, rngStream_t *rs) {
    (void)nOperands;
    (void)auxOut;
    (void)ctx;
    g_probeRawOutData = rawOut->data;
    size_t n = calcNumberOfElementsByTensor(rawOut);
    const float *in = (const float *)operands[0]->data;
    float *out = (float *)rawOut->data;
    for (size_t i = 0; i < n; i++) {
        out[i] = in[i] + 1.0f;
    }
}

void testExecuteOpAliasesTargetForMatchingFloatWrite(void) {
    /* FLOAT32 arithmetic, FLOAT32 target, OUT_WRITE, target not an input:
     * the kernel must receive target->data directly (no rawData staging). */
    tensor_t *in = buildFloat(4, (float[]){1, 2, 3, 4});
    tensor_t *out = buildFloat(4, (float[]){0, 0, 0, 0});
    executeOp(
        &(opSpec_t){.kernel = probeAddOneKernel,
                    .ctx = NULL,
                    .inputs = (tensor_t *[]){in},
                    .nInputs = 1,
                    .arithmetic = (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY},
                    .mode = OUT_WRITE,
                    .auxOut = NULL},
        out);
    /* CAPTURE -> free -> assert per file convention. */
    const void *rawPtr = g_probeRawOutData;
    float o1 = ((float *)out->data)[1];
    freeTensor(in);
    /* assert BEFORE freeing out so the pointer comparison target is stable */
    TEST_ASSERT_EQUAL_PTR(out->data, rawPtr);
    TEST_ASSERT_EQUAL_FLOAT(3.0f, o1);
    freeTensor(out);
}

void testExecuteOpDoesNotAliasWhenTargetIsAnInput(void) {
    /* target == inputs[0], flag NOT set -> funnel must stage via rawData. */
    tensor_t *t = buildFloat(4, (float[]){1, 2, 3, 4});
    executeOp(
        &(opSpec_t){.kernel = probeAddOneKernel,
                    .inputs = (tensor_t *[]){t},
                    .nInputs = 1,
                    .arithmetic = (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY},
                    .mode = OUT_WRITE,
                    .auxOut = NULL},
        t);
    const void *rawPtr = g_probeRawOutData;
    float v2 = ((float *)t->data)[2];
    TEST_ASSERT_TRUE_MESSAGE(rawPtr != t->data, "unsafe self-target must stage through rawData");
    TEST_ASSERT_EQUAL_FLOAT(4.0f, v2);
    freeTensor(t);
}

void testExecuteOpAliasesSelfTargetWithWritesInPlaceSafe(void) {
    /* Same self-target op, flag SET (kernel is elementwise) -> direct write. */
    tensor_t *t = buildFloat(4, (float[]){1, 2, 3, 4});
    executeOp(
        &(opSpec_t){.kernel = probeAddOneKernel,
                    .inputs = (tensor_t *[]){t},
                    .nInputs = 1,
                    .arithmetic = (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY},
                    .mode = OUT_WRITE,
                    .auxOut = NULL,
                    .writesInPlaceSafe = true},
        t);
    const void *rawPtr = g_probeRawOutData;
    float v2 = ((float *)t->data)[2];
    TEST_ASSERT_EQUAL_PTR(t->data, rawPtr);
    TEST_ASSERT_EQUAL_FLOAT(4.0f, v2);
    freeTensor(t);
}

void testExecuteOpNeverAliasesSymTarget(void) {
    /* SYM_INT32 target under ARITH_FLOAT32: epilogue must width-restore via
     * the conversionMatrix — aliasing would skip it. Assert staging happens. */
    tensor_t *in = buildFloat(4, (float[]){1, 2, 3, 4});
    tensor_t *out = buildSym(4, (int32_t[]){0, 0, 0, 0}, 1.0f);
    executeOp(
        &(opSpec_t){.kernel = probeAddOneKernel,
                    .inputs = (tensor_t *[]){in},
                    .nInputs = 1,
                    .arithmetic = (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY},
                    .mode = OUT_WRITE,
                    .auxOut = NULL,
                    .writesInPlaceSafe = true},
        out);
    const void *rawPtr = g_probeRawOutData;
    freeTensor(in);
    TEST_ASSERT_TRUE_MESSAGE(rawPtr != out->data, "non-FLOAT32 target must never alias");
    freeTensor(out);
}

/* ---- OUT_WRITE epilogue rounding is operation-owned ------------- */

/* The OUT_WRITE requant into a quantized target must round by the OP's
 * arithmetic.roundingMode, NOT the target's storage qConfig (which stays
 * authoritative for bare conversions, ACC grids and serialization — and must
 * be RESTORED after the call). Fixture puts element 0 at frac 0.25 (below the
 * HALF_AWAY tie, so a low draw lifts under SR but HALF_AWAY rounds down):
 * floats {352.25, -2047.0} -> absMax 2047 -> scale = 2047/2047 = 1.0f
 * EXACTLY, so the requant ratios are 352.25 and -2047.0 (integral).
 * The epilogue draws from the op key's OUT(0) stream, fold(key, OUT = 10, 0),
 * key = rngKeyFromSeed(31):
 *   uv run python -c "from examples._shared.keyed_rng import (fold, key_from_seed as kfs,
 *   open_stream as o, next_unit_float as u); s = o(fold(kfs(31), 10, 0)); s, j0 = u(s); print(
 *   j0, u(s)[1])"
 * prints j0 = 0.0749632..., j1 = 0.2810223... :
 *   SR_HALF_AWAY: 352.25: t = 352, frac 0.25, j0 = 0.0750 < 0.25 -> lift -> 353
 *                 -2047.0: t = -2047, frac 0 -> -2047 (the draw is spent, no move)
 *   HALF_AWAY:    round(352.25) = 352 (what the target's config would give —
 *                 anti-vacuity: the two modes provably diverge on element 0) */
void testOutWriteEpilogueRoundsByArithmeticNotTargetQConfig(void) {
    tensor_t *in = buildFloat(2, (float[]){352.25f, -2047.0f});
    tensor_t *out = buildSym(2, (int32_t[]){0, 0}, 1.0f); /* storage: HALF_AWAY */
    const rngKey_t key = rngKeyFromSeed(SR_GOLD_KEY_SEED);

    executeOp(
        &(opSpec_t){
            .kernel = executeOpIdentityKernel,
            .inputs = (tensor_t *[]){in},
            .nInputs = 1,
            .arithmetic = (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = SR_HALF_AWAY},
            .key = &key,
            .mode = OUT_WRITE,
        },
        out);

    int32_t got0 = ((int32_t *)out->data)[0];
    int32_t got1 = ((int32_t *)out->data)[1];
    float gotScale = odtScaleToFloat(((symInt32QConfig_t *)out->quantization->qConfig)->scale);
    roundingMode_t storageModeAfter =
        ((symInt32QConfig_t *)out->quantization->qConfig)->roundingMode;
    freeTensor(out);
    freeTensor(in);
    TEST_ASSERT_EQUAL_INT_MESSAGE(353, got0,
                                  "OUT_WRITE must round by the op's SR mode, "
                                  "not the target's HALF_AWAY storage config");
    TEST_ASSERT_EQUAL_INT(-2047, got1);
    TEST_ASSERT_EQUAL_FLOAT(1.0f, gotScale);
    TEST_ASSERT_EQUAL_INT_MESSAGE(HALF_AWAY, storageModeAfter,
                                  "the target's storage roundingMode must be restored "
                                  "(it is serialized into checkpoints)");
}

/* Inverse direction: a deterministic op must stay deterministic even when the
 * target's storage config says SR — the storage mode never leaks into the op
 * (the both-directions pin at the funnel level). Fixture: the 352.5
 * tie (HALF_AWAY 353, deterministic by construction); with
 * the target's SR config in charge (the OLD semantics) element 0 would round
 * stochastically, and without a key it would stop with the named error: the
 * key-less op reaching 353 is the proof that it never draws. */
void testOutWriteDetArithmeticOverridesSrTargetQConfig(void) {
    tensor_t *in = buildFloat(2, (float[]){352.5f, -2047.0f});
    tensor_t *out = buildSym(2, (int32_t[]){0, 0}, 1.0f);
    ((symInt32QConfig_t *)out->quantization->qConfig)->roundingMode = SR_HALF_AWAY;

    executeOp(
        &(opSpec_t){
            .kernel = executeOpIdentityKernel,
            .inputs = (tensor_t *[]){in},
            .nInputs = 1,
            .arithmetic = (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY},
            .mode = OUT_WRITE,
        },
        out);

    int32_t got0 = ((int32_t *)out->data)[0];
    int32_t got1 = ((int32_t *)out->data)[1];
    roundingMode_t storageModeAfter =
        ((symInt32QConfig_t *)out->quantization->qConfig)->roundingMode;
    freeTensor(out);
    freeTensor(in);
    TEST_ASSERT_EQUAL_INT_MESSAGE(353, got0,
                                  "a HALF_AWAY op must not pick up the "
                                  "target's SR storage config");
    TEST_ASSERT_EQUAL_INT(-2047, got1);
    TEST_ASSERT_EQUAL_INT(SR_HALF_AWAY, storageModeAfter); /* restored */
}

/* Same contract through writeOut's OTHER branch, the SYM->SYM conversionMatrix
 * diagonal (requantSymInt32Tensor): mantissas {1409, 8188} @ 0.25 dequantize to
 * {352.25, 2047.0} -> absMax 2047 -> scale 1.0f exactly, requant ratio
 * 1409*(0.25/1.0) = 352.25 (frac 0.25) for element 0. The same OUT(0)
 * stream as testOutWriteEpilogueRoundsByArithmeticNotTargetQConfig (j0 =
 * 0.0749632...): C law t = 352, j0 < 0.25 -> lift -> SR 353 vs the target
 * config's HALF_AWAY 352. */
void testOutWriteSymDiagonalRoundsByArithmetic(void) {
    tensor_t *in = buildSym(2, (int32_t[]){1409, 8188}, 0.25f);
    tensor_t *out = buildSym(2, (int32_t[]){0, 0}, 1.0f); /* storage: HALF_AWAY */
    const rngKey_t key = rngKeyFromSeed(SR_GOLD_KEY_SEED);

    executeOp(
        &(opSpec_t){
            .kernel = executeOpIdentityKernel,
            .inputs = (tensor_t *[]){in},
            .nInputs = 1,
            .arithmetic = (arithmetic_t){.type = ARITH_SYM_INT32, .roundingMode = SR_HALF_AWAY},
            .key = &key,
            .mode = OUT_WRITE,
        },
        out);

    int32_t got0 = ((int32_t *)out->data)[0];
    int32_t got1 = ((int32_t *)out->data)[1];
    float gotScale = odtScaleToFloat(((symInt32QConfig_t *)out->quantization->qConfig)->scale);
    roundingMode_t storageModeAfter =
        ((symInt32QConfig_t *)out->quantization->qConfig)->roundingMode;
    freeTensor(out);
    freeTensor(in);
    TEST_ASSERT_EQUAL_INT_MESSAGE(353, got0,
                                  "the SYM->SYM diagonal requant must round "
                                  "by the op's SR mode too");
    TEST_ASSERT_EQUAL_INT(2047, got1);
    TEST_ASSERT_EQUAL_FLOAT(1.0f, gotScale);
    TEST_ASSERT_EQUAL_INT(HALF_AWAY, storageModeAfter); /* restored */
}

/* The rounding swap must also reach a BFP target's
 * storage slot, or the optimizer's writeBackRounding (and any other
 * OUT_WRITE op rounding) silently drops onto the target's OWN storage
 * roundingMode instead. Fixture: intermediate floats {3.5, 7.0} into a
 * per-tensor BFP target (m=4, e=8). Group absMax = 7.0 (element 1) -> qMax=7
 * (m=4) -> derived E=0, scale=1.0f EXACTLY, so element 0's quotient 3.5/1.0
 * is a TRUE HALF_AWAY tie: the op's HALF_AWAY rounding must give mantissa 4
 * deterministically. The target's OWN storage config is SR_HALF_AWAY: had it
 * leaked through (storageRoundingSlot returning NULL for BFP, op rounding
 * ignored), this key-less op would stop with the named SR error instead. */
void testOutWriteBfpTargetUsesOpRoundingAndRestoresSlot(void) {
    tensor_t *in = buildFloat(2, (float[]){3.5f, 7.0f});

    uint8_t exponents[1] = {9}; /* sentinel, must be overwritten */
    bfpQConfig_t outQC = {.exponents = exponents,
                          .numGroups = 1,
                          .groupSize = 0,
                          .roundingMode = SR_HALF_AWAY, /* storage mode */
                          .mantissaBits = 4,
                          .exponentBits = 8};
    quantization_t outQ;
    initBfpQuantization(&outQC, &outQ);
    size_t dims[] = {2};
    size_t order[] = {0};
    shape_t shape = {.dimensions = dims, .numberOfDimensions = 1, .orderOfDimensions = order};
    uint8_t outData[calcNumberOfBytesForData(&outQ, 2)];
    tensor_t out;
    setTensorValues(&out, outData, &shape, &outQ, NULL);

    executeOp(
        &(opSpec_t){
            .kernel = executeOpIdentityKernel,
            .inputs = (tensor_t *[]){in},
            .nInputs = 1,
            .arithmetic = (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY},
            .mode = OUT_WRITE,
        },
        &out);

    int32_t mant[2];
    unpackSignExtend(out.data, 4, 0, mant, 2);
    roundingMode_t storageModeAfter = outQC.roundingMode;
    uint8_t exponentAfter = outQC.exponents[0];
    freeTensor(in);

    TEST_ASSERT_EQUAL_INT_MESSAGE(4, mant[0],
                                  "BFP OUT_WRITE must round by the op's HALF_AWAY mode, "
                                  "not the target's SR_HALF_AWAY storage config");
    TEST_ASSERT_EQUAL_INT(7, mant[1]);
    TEST_ASSERT_EQUAL_UINT8_MESSAGE(127, exponentAfter,
                                    "exponent derived fresh from absMax 7 -> qMax 7 -> E=0");
    TEST_ASSERT_EQUAL_INT_MESSAGE(SR_HALF_AWAY, storageModeAfter,
                                  "the target's storage roundingMode must be restored "
                                  "(it is serialized into checkpoints)");
}

/* Counter-pin: executeConvert is a BARE storage-to-storage conversion — a
 * conversion node's rounding IS a storage encode, so the TARGET's qConfig
 * roundingMode applies there (unlike the OUT_WRITE epilogue above). Same
 * fixture, SR on the storage config. A bare conversion draws from the stream
 * it is handed, here rngOpen(rngKeyFromSeed(31)):
 *   uv run python -c "from examples._shared.keyed_rng import (key_from_seed as kfs,
 *   open_stream as o, next_unit_float as u); s = o(kfs(31)); s, j0 = u(s); print(j0, u(s)[1])"
 * prints j0 = 0.1786224..., j1 = 0.0632895...: 352.25 -> t = 352, frac 0.25,
 * j0 < 0.25 -> lift -> 353 (HALF_AWAY: 352); -2047.0 -> frac 0 -> -2047. */
void testExecuteConvertKeepsTargetStorageRounding(void) {
    tensor_t *in = buildFloat(2, (float[]){352.25f, -2047.0f});
    tensor_t *out = buildSym(2, (int32_t[]){0, 0}, 1.0f);
    ((symInt32QConfig_t *)out->quantization->qConfig)->roundingMode = SR_HALF_AWAY;
    rngStream_t rs = rngOpen(rngKeyFromSeed(SR_GOLD_KEY_SEED));

    executeConvert(in, out, &rs);

    int32_t got0 = ((int32_t *)out->data)[0];
    int32_t got1 = ((int32_t *)out->data)[1];
    freeTensor(out);
    freeTensor(in);
    TEST_ASSERT_EQUAL_INT_MESSAGE(353, got0,
                                  "bare conversion keeps storage-owned "
                                  "rounding (the target's SR mode applies)");
    TEST_ASSERT_EQUAL_INT(-2047, got1);
}

/* executeConvert SYM->SYM must requant through the conversionMatrix diagonal
 * (matches writeOut's OUT_WRITE trap) — raw accumulator-range mantissas come
 * out width-restored, bit-identical to conversionMatrix[SYM_INT32][SYM_INT32],
 * and the source is left untouched. */
void testExecuteConvertSymToSymRequantsThroughDiagonal(void) {
    tensor_t *in = buildSym(4, (int32_t[]){100000, -250000, 4095, 0}, 0.5f);
    tensor_t *out = buildSym(4, (int32_t[]){0, 0, 0, 0}, 1.0f);
    tensor_t *gold = buildSym(4, (int32_t[]){0, 0, 0, 0}, 1.0f);

    conversionMatrix[SYM_INT32][SYM_INT32](in, gold, NULL);
    executeConvert(in, out, NULL);

    int32_t got[4];
    int32_t want[4];
    for (size_t i = 0; i < 4; i++) {
        got[i] = ((int32_t *)out->data)[i];
        want[i] = ((int32_t *)gold->data)[i];
    }
    float gotScale = odtScaleToFloat(((symInt32QConfig_t *)out->quantization->qConfig)->scale);
    float wantScale = odtScaleToFloat(((symInt32QConfig_t *)gold->quantization->qConfig)->scale);
    int32_t srcM0 = ((int32_t *)in->data)[0];
    freeTensor(gold);
    freeTensor(out);
    freeTensor(in);
    TEST_ASSERT_EQUAL_INT32_ARRAY(want, got, 4);
    TEST_ASSERT_EQUAL_FLOAT(wantScale, gotScale);
    TEST_ASSERT_EQUAL_INT32(100000, srcM0); /* source untouched */
}

/* executeConvert FLOAT32->SYM must match convertTensor exactly (the funnel's
 * storage-to-storage conversion is not a different code path from the
 * existing quantizer). */
void testExecuteConvertFloatToSymMatchesConvertTensor(void) {
    tensor_t *in = buildFloat(3, (float[]){1.5f, -3.25f, 0.75f});
    tensor_t *out = buildSym(3, (int32_t[]){0, 0, 0}, 1.0f);
    tensor_t *gold = buildSym(3, (int32_t[]){0, 0, 0}, 1.0f);

    convertTensor(in, gold, NULL);
    executeConvert(in, out, NULL);

    int32_t got[3];
    int32_t want[3];
    for (size_t i = 0; i < 3; i++) {
        got[i] = ((int32_t *)out->data)[i];
        want[i] = ((int32_t *)gold->data)[i];
    }
    freeTensor(gold);
    freeTensor(out);
    freeTensor(in);
    TEST_ASSERT_EQUAL_INT32_ARRAY(want, got, 3);
}

/* executeConvert BFP->BFP must route through the conversionMatrix[BFP][BFP]
 * diagonal, exactly parallel to the SYM_INT32 test above. The fixture makes
 * the two candidate paths unambiguous: src m=8 per-tensor vs dst m=4 grouped
 * {2,4} -- convertTensor's same-type branch would DIE on the width guard
 * (8 != 4 bits), and a stale-exponent copy could only yield the source's
 * stored 126; the diagonal instead derives BOTH target exponents FRESH from
 * the source VALUES on the TARGET's geometry (testRequantBfpReblocksToTarget-
 * Geometry's hand-derived gold: {127, 129}, mantissas {6,1,-2,0,7,-2,1,4}).
 * Stack fixtures, NOT because a heap tensor would leak --
 * freeQuantization's BFP arm (TensorApi.c) already frees exponents[] cleanly
 * through freeTensor/freeQuantization, same as SYM. The actual reason:
 * executeConvert operates on tensor_t values directly, no layer/wire
 * allocation is involved here at all, so the stack-fixture idiom is simply
 * the lightest-weight way to build the two operand tensors -- it carries no
 * BFP-specific limitation. */
void testExecuteConvertBfpToBfpRoutesDiagonal(void) {
    size_t n = 8;
    size_t dims[] = {8};
    size_t order[] = {0};
    shape_t shape = {.dimensions = dims, .numberOfDimensions = 1, .orderOfDimensions = order};

    int32_t goldMant[8] = {12, 2, -4, 0, 56, -14, 6, 28};
    uint8_t inExponents[1] = {126}; /* E=-1, scale 0.5 -> values {6,1,-2,0,28,-7,3,14} */
    bfpQConfig_t inQC = {.exponents = inExponents,
                         .numGroups = 1,
                         .groupSize = 0,
                         .roundingMode = SR_HALF_AWAY, /* never read: dequant is rounding-free */
                         .mantissaBits = 8,
                         .exponentBits = 8};
    quantization_t inQ;
    initBfpQuantization(&inQC, &inQ);
    uint8_t inData[calcNumberOfBytesForData(&inQ, n)];
    byteConversion((uint8_t *)goldMant, 32, inData, 8, n);
    tensor_t src;
    setTensorValues(&src, inData, &shape, &inQ, NULL);

    uint8_t outExponents[2] = {9, 9}; /* sentinels != expected {127, 129} */
    bfpQConfig_t outQC = {.exponents = outExponents,
                          .numGroups = 2,
                          .groupSize = 4,
                          .roundingMode = HALF_AWAY,
                          .mantissaBits = 4,
                          .exponentBits = 8};
    quantization_t outQ;
    initBfpQuantization(&outQC, &outQ);
    uint8_t outData[calcNumberOfBytesForData(&outQ, n)];
    tensor_t dst;
    setTensorValues(&dst, outData, &shape, &outQ, NULL);

    executeConvert(&src, &dst, NULL);

    TEST_ASSERT_EQUAL_UINT8_MESSAGE(127, outQC.exponents[0],
                                    "diagonal must derive the target exponent FRESH "
                                    "(a same-type copy would die or carry stored 126)");
    TEST_ASSERT_EQUAL_UINT8(129, outQC.exponents[1]);
    int32_t mant[8];
    unpackSignExtend(dst.data, 4, 0, mant, 8);
    int32_t expected[8] = {6, 1, -2, 0, 7, -2, 1, 4};
    TEST_ASSERT_EQUAL_INT32_ARRAY(expected, mant, 8);
}

/* ---- funnel grouped-operand gate ------------- */

/* Packed grouped SYM tensor: mantissas packed verbatim (byteConversion),
 * per-group scales written directly (quantizationInitSymGrouped
 * allocates scales[numGroups], initialized to 1.f each — overwritten here). */
static tensor_t *buildPackedSymGrouped(size_t n, const int32_t *mantissas, uint8_t qBits,
                                       size_t numGroups, size_t groupSize, const float *scales) {
    size_t *dims = reserveMemory(sizeof(size_t));
    dims[0] = n;
    size_t *order = reserveMemory(sizeof(size_t));
    setOrderOfDimsForNewTensor(1, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, dims, 1, order);
    tensor_t *t =
        initTensor(shape, quantizationInitSymGrouped(qBits, HALF_AWAY, numGroups, groupSize), NULL);
    byteConversion((uint8_t *)mantissas, 32, t->data, qBits, n);
    symQConfig_t *qc = t->quantization->qConfig;
    for (size_t g = 0; g < numGroups; g++) {
        qc->scales[g] = odtScaleFromFloat(scales[g], ODT_SCALE_NEAREST);
    }
    return t;
}

/* Default-deny death test: a grouped SYM input (numGroups=2) reaching an
 * ARITH_SYM_INT32 op WITHOUT a matching groupedSymOperandPos must fail-fast,
 * not silently misinterpret the operand via the SYM->SYM_INT32
 * conversionMatrix cell (which itself fail-fasts on grouped sources)
 * or any other path. */
void testExecuteOpRejectsGroupedSymOperandByDefault(void) {
    ASSERT_EXITS_WITH_FAILURE({
        tensor_t *in = buildPackedSymGrouped(8, (int32_t[]){1, -2, 3, -4, 5, -6, 7, -8}, 6, 2, 4,
                                             (float[]){0.1f, 0.2f});
        tensor_t *out = buildSym(8, (int32_t[]){0, 0, 0, 0, 0, 0, 0, 0}, 1.0f);
        quantization_t arith;
        symInt32QConfig_t arithQC;
        initSymInt32QConfig(HALF_AWAY, &arithQC);
        initSymInt32Quantization(&arithQC, &arith);

        executeOp(
            &(opSpec_t){
                .kernel = executeOpIdentityKernel,
                .inputs = (tensor_t *[]){in},
                .nInputs = 1,
                .arithmetic = arithmeticFromQuantization(&arith),
                .mode = OUT_WRITE,
                /* groupedSymOperandPos intentionally NOT set (zero-init = deny) */
            },
            out);
    });
}

/* A grouped SYM input at a position OTHER than the one
 * declared must still fail-fast — an opt-in for SOME position must not be
 * read as a blanket opt-in for grouped operands anywhere in the operand
 * list. groupedSymOperandPos=2 declares inputs[1] as the only allowed
 * grouped position; the (single) actual input here is inputs[0] (position
 * 1), so this must deny exactly like the zero-init case above. */
void testExecuteOpRejectsGroupedSymOperandAtWrongPosition(void) {
    ASSERT_EXITS_WITH_FAILURE({
        tensor_t *in = buildPackedSymGrouped(8, (int32_t[]){1, -2, 3, -4, 5, -6, 7, -8}, 6, 2, 4,
                                             (float[]){0.1f, 0.2f});
        tensor_t *out = buildSym(8, (int32_t[]){0, 0, 0, 0, 0, 0, 0, 0}, 1.0f);
        quantization_t arith;
        symInt32QConfig_t arithQC;
        initSymInt32QConfig(HALF_AWAY, &arithQC);
        initSymInt32Quantization(&arithQC, &arith);

        executeOp(
            &(opSpec_t){
                .kernel = executeOpIdentityKernel,
                .inputs = (tensor_t *[]){in},
                .nInputs = 1,
                .arithmetic = arithmeticFromQuantization(&arith),
                .mode = OUT_WRITE,
                .groupedSymOperandPos = 2, /* declares inputs[1] (nonexistent here) —
                                            * inputs[0] being grouped must still deny */
            },
            out);
    });
}

static int32_t g_capturedGroupedMantissas[8];
static float g_capturedGroupedScale;
static uint8_t g_capturedGroupedQMaxBits;

static void captureGroupedOperandKernel(tensor_t **operands, size_t nOperands, tensor_t *rawOut,
                                        tensor_t *auxOut, const void *ctx, rngStream_t *rs) {
    (void)nOperands;
    (void)auxOut;
    (void)ctx;
    size_t n = calcNumberOfElementsByTensor(operands[0]);
    for (size_t i = 0; i < n; i++) {
        g_capturedGroupedMantissas[i] = ((int32_t *)operands[0]->data)[i];
    }
    symInt32QConfig_t *qc = operands[0]->quantization->qConfig;
    g_capturedGroupedScale = odtScaleToFloat(qc->scale);
    g_capturedGroupedQMaxBits = qc->qMaxBits;
    /* rawOut written deterministically (zero) -- this test only inspects the
     * PROLOGUE's scratch, not the epilogue. */
    size_t outN = calcNumberOfElementsByTensor(rawOut);
    for (size_t i = 0; i < outN; i++) {
        ((int32_t *)rawOut->data)[i] = 0;
    }
}

/* Allowed path: groupedSymOperandPos=1 (declares inputs[0]) unpacks the
 * grouped SYM operand into scratch — mantissas equal the packed codes
 * (sign-extended), scratch scale is poisoned to 1.0f (never a real scale),
 * qMaxBits carries the source's qBits. */
void testExecuteOpUnpacksGroupedSymWhenAllowed(void) {
    int32_t mantissas[] = {1, -2, 3, -4, 5, -6, 7, -8};
    tensor_t *in = buildPackedSymGrouped(8, mantissas, 6, 2, 4, (float[]){0.1f, 0.2f});
    tensor_t *out = buildSym(8, (int32_t[]){0, 0, 0, 0, 0, 0, 0, 0}, 1.0f);
    quantization_t arith;
    symInt32QConfig_t arithQC;
    initSymInt32QConfig(HALF_AWAY, &arithQC);
    initSymInt32Quantization(&arithQC, &arith);

    executeOp(
        &(opSpec_t){
            .kernel = captureGroupedOperandKernel,
            .inputs = (tensor_t *[]){in},
            .nInputs = 1,
            .arithmetic = arithmeticFromQuantization(&arith),
            .mode = OUT_WRITE,
            .groupedSymOperandPos = 1,
        },
        out);

    freeTensor(out);
    freeTensor(in);
    TEST_ASSERT_EQUAL_INT32_ARRAY(mantissas, g_capturedGroupedMantissas, 8);
    TEST_ASSERT_EQUAL_FLOAT(1.0f, g_capturedGroupedScale);
    TEST_ASSERT_EQUAL_UINT8(6, g_capturedGroupedQMaxBits);
}

/* The grouped-operand deny gate must apply under
 * ARITH_FLOAT32 too, not just ARITH_SYM_INT32 — otherwise a grouped
 * SYM operand reaching an ARITH_FLOAT32 op would silently succeed (the
 * FLOAT32 prologue's convertTensor call dispatches to the group-aware
 * convertSymTensorToFloat32Tensor cell regardless of any gate), letting
 * FLOAT32-math ops (e.g. an optimizer update or a FLOAT32-math backward dx)
 * quietly dequantize a grouped weight/param that the contract says must be
 * denied outside the two declared gather-forward call sites. No position
 * declared here (zero-init deny), so this must fail-fast exactly like the
 * SYM_INT32 default-deny sibling above. */
void testExecuteOpRejectsGroupedSymOperandUnderFloat32ByDefault(void) {
    ASSERT_EXITS_WITH_FAILURE({
        tensor_t *in = buildPackedSymGrouped(8, (int32_t[]){1, -2, 3, -4, 5, -6, 7, -8}, 6, 2, 4,
                                             (float[]){0.1f, 0.2f});
        tensor_t *out = buildFloat(8, (float[]){0, 0, 0, 0, 0, 0, 0, 0});

        executeOp(
            &(opSpec_t){
                .kernel = executeOpIdentityKernel,
                .inputs = (tensor_t *[]){in},
                .nInputs = 1,
                .arithmetic = (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY},
                .mode = OUT_WRITE,
                /* groupedSymOperandPos intentionally NOT set (zero-init = deny) */
            },
            out);
    });
}

/* ---- funnel grouped-ASYM operand gate --------- */

/* Packed grouped ASYM tensor: codes packed verbatim (byteConversion,
 * non-negative, no sign bit), per-group scales AND code-domain zeroPoints
 * written directly (quantizationInitAsymGrouped allocates both
 * arrays). Mirrors buildPackedSymGrouped above. */
static tensor_t *buildPackedAsymGrouped(size_t n, const int32_t *codes, uint8_t qBits,
                                        size_t numGroups, size_t groupSize, const float *scales,
                                        const uint16_t *zeroPoints) {
    size_t *dims = reserveMemory(sizeof(size_t));
    dims[0] = n;
    size_t *order = reserveMemory(sizeof(size_t));
    setOrderOfDimsForNewTensor(1, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, dims, 1, order);
    tensor_t *t = initTensor(
        shape, quantizationInitAsymGrouped(qBits, HALF_AWAY, numGroups, groupSize), NULL);
    byteConversion((uint8_t *)codes, 32, t->data, qBits, n);
    asymQConfig_t *qc = t->quantization->qConfig;
    for (size_t g = 0; g < numGroups; g++) {
        qc->scales[g] = odtScaleFromFloat(scales[g], ODT_SCALE_NEAREST);
        qc->zeroPoints[g] = zeroPoints[g];
    }
    return t;
}

/* Shared grouped-ASYM gate fixture: 2 groups of 4, qBits=6 (codes in [0, 63]),
 * PAIRWISE-DISTINCT zeroPoints (a zp[g] -> zp[0] shift bug must change the
 * mantissas) chosen so the shifted mantissas carry BOTH signs in BOTH groups. */
static const int32_t kAsymGateCodes[8] = {21, 5, 60, 12, 63, 0, 50, 30};
static const uint16_t kAsymGateZps[2] = {20, 41};
static const float kAsymGateScales[2] = {0.1f, 0.2f};
/* mantissas = code - zp[i/4]: {1, -15, 40, -8} (zp 20) ++ {22, -41, 9, -11}
 * (zp 41). */
static const int32_t kAsymGateMantissas[8] = {1, -15, 40, -8, 22, -41, 9, -11};

/* Default-deny death test, ASYM twin of
 * testExecuteOpRejectsGroupedSymOperandByDefault: a grouped ASYM input
 * reaching an ARITH_SYM_INT32 op WITHOUT a matching groupedSymOperandPos must
 * fail-fast. (The conversion cell would also refuse it; the exit-code harness
 * cannot tell which check fired.) */
void testExecuteOpRejectsGroupedAsymOperandByDefault(void) {
    ASSERT_EXITS_WITH_FAILURE({
        tensor_t *in =
            buildPackedAsymGrouped(8, kAsymGateCodes, 6, 2, 4, kAsymGateScales, kAsymGateZps);
        tensor_t *out = buildSym(8, (int32_t[]){0, 0, 0, 0, 0, 0, 0, 0}, 1.0f);
        quantization_t arith;
        symInt32QConfig_t arithQC;
        initSymInt32QConfig(HALF_AWAY, &arithQC);
        initSymInt32Quantization(&arithQC, &arith);

        executeOp(
            &(opSpec_t){
                .kernel = executeOpIdentityKernel,
                .inputs = (tensor_t *[]){in},
                .nInputs = 1,
                .arithmetic = arithmeticFromQuantization(&arith),
                .mode = OUT_WRITE,
                /* groupedSymOperandPos intentionally NOT set (zero-init = deny) */
            },
            out);
    });
}

/* Wrong-position deny, ASYM twin of
 * testExecuteOpRejectsGroupedSymOperandAtWrongPosition: declaring SOME
 * position must not read as a blanket ASYM opt-in either. */
void testExecuteOpRejectsGroupedAsymOperandAtWrongPosition(void) {
    ASSERT_EXITS_WITH_FAILURE({
        tensor_t *in =
            buildPackedAsymGrouped(8, kAsymGateCodes, 6, 2, 4, kAsymGateScales, kAsymGateZps);
        tensor_t *out = buildSym(8, (int32_t[]){0, 0, 0, 0, 0, 0, 0, 0}, 1.0f);
        quantization_t arith;
        symInt32QConfig_t arithQC;
        initSymInt32QConfig(HALF_AWAY, &arithQC);
        initSymInt32Quantization(&arithQC, &arith);

        executeOp(
            &(opSpec_t){
                .kernel = executeOpIdentityKernel,
                .inputs = (tensor_t *[]){in},
                .nInputs = 1,
                .arithmetic = arithmeticFromQuantization(&arith),
                .mode = OUT_WRITE,
                .groupedSymOperandPos = 2, /* declares inputs[1] (nonexistent here) --
                                            * inputs[0] being grouped must still deny */
            },
            out);
    });
}

/* Under ARITH_FLOAT32 the ASYM->FLOAT32 cell is group-aware, so without the
 * gate a grouped ASYM operand at a non-declared position would dequantize
 * silently. Same deny semantics as the SYM sibling
 * testExecuteOpRejectsGroupedSymOperandUnderFloat32ByDefault. */
void testExecuteOpRejectsGroupedAsymOperandUnderFloat32ByDefault(void) {
    ASSERT_EXITS_WITH_FAILURE({
        tensor_t *in =
            buildPackedAsymGrouped(8, kAsymGateCodes, 6, 2, 4, kAsymGateScales, kAsymGateZps);
        tensor_t *out = buildFloat(8, (float[]){0, 0, 0, 0, 0, 0, 0, 0});

        executeOp(
            &(opSpec_t){
                .kernel = executeOpIdentityKernel,
                .inputs = (tensor_t *[]){in},
                .nInputs = 1,
                .arithmetic = (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY},
                .mode = OUT_WRITE,
                /* groupedSymOperandPos intentionally NOT set (zero-init = deny) */
            },
            out);
    });
}

/* Allowed path, ASYM twin of testExecuteOpUnpacksGroupedSymWhenAllowed: the
 * declared grouped ASYM operand is zero-extended and SHIFTED into the
 * signed-mantissa image (mantissa[i] == code[i] - zp[i / groupSize] -- the
 * pairwise-distinct fixture zps make a zp[0]-everywhere shift visibly wrong
 * in group 1), scratch scale is poisoned to 1.0f, qMaxBits carries the
 * source's qBits (the same contract as the SYM arm). */
void testExecuteOpUnpacksGroupedAsymWhenAllowed(void) {
    tensor_t *in =
        buildPackedAsymGrouped(8, kAsymGateCodes, 6, 2, 4, kAsymGateScales, kAsymGateZps);
    tensor_t *out = buildSym(8, (int32_t[]){0, 0, 0, 0, 0, 0, 0, 0}, 1.0f);
    quantization_t arith;
    symInt32QConfig_t arithQC;
    initSymInt32QConfig(HALF_AWAY, &arithQC);
    initSymInt32Quantization(&arithQC, &arith);

    executeOp(
        &(opSpec_t){
            .kernel = captureGroupedOperandKernel,
            .inputs = (tensor_t *[]){in},
            .nInputs = 1,
            .arithmetic = arithmeticFromQuantization(&arith),
            .mode = OUT_WRITE,
            .groupedSymOperandPos = 1,
        },
        out);

    freeTensor(out);
    freeTensor(in);
    TEST_ASSERT_EQUAL_INT32_ARRAY(kAsymGateMantissas, g_capturedGroupedMantissas, 8);
    TEST_ASSERT_EQUAL_FLOAT(1.0f, g_capturedGroupedScale);
    TEST_ASSERT_EQUAL_UINT8(6, g_capturedGroupedQMaxBits);
}

/* ---- ARITH_BFP prologue/raw arms + bfpStage ------ */

/* Shared capture globals for the ARITH_BFP probe kernels (assert-after-free
 * discipline: heap targets are freed before Unity's longjmp-prone asserts). */
static const uint8_t *g_bfpCapExponentsPtr;
static uint8_t g_bfpCapExponents[2];
static int32_t g_bfpCapCodes[8];
static roundingMode_t g_bfpCapRounding;
static int g_bfpCapQType;
static size_t g_bfpCapNumGroups;
static size_t g_bfpCapGroupSize;
static uint8_t g_bfpCapMantissaBits;
static int g_bfpCapRawQType;

static void captureBfpOperandKernel(tensor_t **operands, size_t nOperands, tensor_t *rawOut,
                                    tensor_t *auxOut, const void *ctx, rngStream_t *rs) {
    (void)nOperands;
    (void)auxOut;
    (void)ctx;
    g_bfpCapQType = (int)operands[0]->quantization->type;
    bfpQConfig_t *qc = operands[0]->quantization->qConfig;
    g_bfpCapExponentsPtr = qc->exponents;
    for (size_t g = 0; g < qc->numGroups && g < 2; g++) {
        g_bfpCapExponents[g] = qc->exponents[g];
    }
    g_bfpCapRounding = qc->roundingMode;
    g_bfpCapNumGroups = qc->numGroups;
    g_bfpCapGroupSize = qc->groupSize;
    g_bfpCapMantissaBits = qc->mantissaBits;
    size_t n = calcNumberOfElementsByTensor(operands[0]);
    for (size_t i = 0; i < n && i < 8; i++) {
        g_bfpCapCodes[i] = ((int32_t *)operands[0]->data)[i];
    }
    g_bfpCapRawQType = (int)rawOut->quantization->type;
    /* raw is FLOAT32 under ARITH_BFP; write it fully so the epilogue
     * never reads uninitialized stack. */
    size_t outN = calcNumberOfElementsByTensor(rawOut);
    for (size_t i = 0; i < outN; i++) {
        ((float *)rawOut->data)[i] = 0.f;
    }
}

/* (a) A BFP-STORED operand reaches the kernel in unpacked-BFP scratch form:
 * ->data is int32 SIGN-EXTENDED mantissas (negative codes pin sign-extend
 * over zero-extend), ->quantization is BFP whose exponents array is BORROWED
 * from the source config (pointer equality — zero-copy, prologue never
 * copies or rewrites the exponents). Grouped {2,4} fixture WITHOUT any
 * groupedSymOperandPos declaration: BFP blocking is per-operand-legal under
 * ARITH_BFP and must bypass the grouped-SYM/ASYM carrier gate entirely. */
void testExecuteOpBfpStoredOperandUnpacksAndBorrows(void) {
    size_t n = 8;
    size_t dims[] = {8};
    size_t order[] = {0};
    shape_t shape = {.dimensions = dims, .numberOfDimensions = 1, .orderOfDimensions = order};

    int32_t goldMant[8] = {6, 1, -2, 0, 7, -2, 1, 4}; /* the :5363 requant fixture */
    uint8_t srcExponents[2] = {127, 129};
    bfpQConfig_t srcQC = {.exponents = srcExponents,
                          .numGroups = 2,
                          .groupSize = 4,
                          .roundingMode = HALF_AWAY,
                          .mantissaBits = 4,
                          .exponentBits = 8};
    quantization_t srcQ;
    initBfpQuantization(&srcQC, &srcQ);
    uint8_t srcData[calcNumberOfBytesForData(&srcQ, n)];
    byteConversion((uint8_t *)goldMant, 32, srcData, 4, n);
    tensor_t src;
    setTensorValues(&src, srcData, &shape, &srcQ, NULL);

    tensor_t *out = buildFloat(8, (float[]){0, 0, 0, 0, 0, 0, 0, 0});

    executeOp(
        &(opSpec_t){
            .kernel = captureBfpOperandKernel,
            .inputs = (tensor_t *[]){&src},
            .nInputs = 1,
            .arithmetic = (arithmetic_t){.type = ARITH_BFP, .roundingMode = HALF_AWAY},
            .mode = OUT_WRITE,
            /* no groupedSymOperandPos, no bfpStage — grouped BFP needs neither */
        },
        out);

    freeTensor(out);
    TEST_ASSERT_EQUAL_INT(BFP, g_bfpCapQType);
    TEST_ASSERT_EQUAL_PTR(srcExponents, g_bfpCapExponentsPtr); /* borrow, not copy */
    TEST_ASSERT_EQUAL_UINT8(127, g_bfpCapExponents[0]);
    TEST_ASSERT_EQUAL_UINT8(129, g_bfpCapExponents[1]);
    TEST_ASSERT_EQUAL_INT32_ARRAY(goldMant, g_bfpCapCodes, 8);
    TEST_ASSERT_EQUAL_size_t(2, g_bfpCapNumGroups);
    TEST_ASSERT_EQUAL_size_t(4, g_bfpCapGroupSize);
    TEST_ASSERT_EQUAL_UINT8(4, g_bfpCapMantissaBits);
}

/* (b) A FLOAT32-STORED operand is staged fresh through the bfpStage geometry
 * template: the {100,-50,25,0}/m=4 gold — stored exponent 131 (E=+4,
 * scale 16), codes {6,-3,2,0}. The template contributes GEOMETRY+WIDTHS
 * only: its exponents pointer is ignored (funnel-owned scratch backing, so
 * the captured pointer differs and the template's sentinel survives) and its
 * roundingMode is ignored in favor of the OP's arithmetic.roundingMode
 * (template says SR, captured mode must be the op's HALF_AWAY — asserted on
 * the MODE, not the codes, because 100/16, -50/16, 25/16 are all fractional
 * and would make a codes-only assertion stochastic under the bug). */
void testExecuteOpFloat32OperandStagedToBfpCodes(void) {
    tensor_t *in = buildFloat(4, (float[]){100.f, -50.f, 25.f, 0.f});
    tensor_t *out = buildFloat(4, (float[]){0, 0, 0, 0});
    uint8_t templateSentinel[1] = {9};
    bfpQConfig_t stage = {.exponents = templateSentinel,
                          .numGroups = 1,
                          .groupSize = 0,
                          .roundingMode = SR_HALF_AWAY, /* must be ignored */
                          .mantissaBits = 4,
                          .exponentBits = 8};

    executeOp(
        &(opSpec_t){
            .kernel = captureBfpOperandKernel,
            .inputs = (tensor_t *[]){in},
            .nInputs = 1,
            .arithmetic = (arithmetic_t){.type = ARITH_BFP, .roundingMode = HALF_AWAY},
            .mode = OUT_WRITE,
            .bfpStage = {&stage},
        },
        out);

    freeTensor(out);
    freeTensor(in);
    TEST_ASSERT_EQUAL_INT(BFP, g_bfpCapQType);
    TEST_ASSERT_EQUAL_UINT8(131, g_bfpCapExponents[0]);
    int32_t expected[4] = {6, -3, 2, 0};
    TEST_ASSERT_EQUAL_INT32_ARRAY(expected, g_bfpCapCodes, 4);
    TEST_ASSERT_EQUAL_INT(HALF_AWAY, (int)g_bfpCapRounding);    /* op's, not template's */
    TEST_ASSERT_TRUE(g_bfpCapExponentsPtr != templateSentinel); /* funnel-owned */
    TEST_ASSERT_EQUAL_UINT8(9, templateSentinel[0]);            /* never written */
    TEST_ASSERT_EQUAL_size_t(1, g_bfpCapNumGroups);
    TEST_ASSERT_EQUAL_size_t(0, g_bfpCapGroupSize);
    TEST_ASSERT_EQUAL_UINT8(4, g_bfpCapMantissaBits);
}

static const uint8_t *g_bfpCap2ExponentsPtr[2];
static uint8_t g_bfpCap2Exponents[2][2];
static int32_t g_bfpCap2Codes[2][8];
static size_t g_bfpCap2NumGroups[2];

static void captureTwoBfpOperandsKernel(tensor_t **operands, size_t nOperands, tensor_t *rawOut,
                                        tensor_t *auxOut, const void *ctx, rngStream_t *rs) {
    (void)auxOut;
    (void)ctx;
    for (size_t k = 0; k < nOperands && k < 2; k++) {
        bfpQConfig_t *qc = operands[k]->quantization->qConfig;
        g_bfpCap2ExponentsPtr[k] = qc->exponents;
        g_bfpCap2NumGroups[k] = qc->numGroups;
        for (size_t g = 0; g < qc->numGroups && g < 2; g++) {
            g_bfpCap2Exponents[k][g] = qc->exponents[g];
        }
        size_t n = calcNumberOfElementsByTensor(operands[k]);
        for (size_t i = 0; i < n && i < 8; i++) {
            g_bfpCap2Codes[k][i] = ((int32_t *)operands[k]->data)[i];
        }
    }
    size_t outN = calcNumberOfElementsByTensor(rawOut);
    for (size_t i = 0; i < outN; i++) {
        ((float *)rawOut->data)[i] = 0.f;
    }
}

/* Grouped stage template under real staging: TWO FLOAT32-stored
 * operands in ONE call — operand 0 under a GROUPED {2,4} template, operand 1
 * under {1,0} — so the stage-exponent VLA sizing (sum of the templates'
 * numGroups) and the per-operand slice advance are both load-bearing.
 * Hand-derived golds (m=4 -> qMax 7, e=8 -> bias 127, HALF_AWAY):
 *   op0 group0 {6,1,-2,0}: absMax 6, 6/7 in (1/2, 1] -> E=0 -> stored 127,
 *     scale 1, codes {6,1,-2,0} exact;
 *   op0 group1 {28,-7,3,14}: absMax 28, 28/7 = 4 = 2^2 (snap-up boundary)
 *     -> E=+2 -> stored 129, scale 4, codes {7, -1.75->-2, 0.75->1, 3.5->4};
 *   op1 {100,-50,25,0}: absMax 100, 100/7 ~ 14.29 in (2^3, 2^4] -> E=+4 ->
 *     stored 131, scale 16, codes {6.25->6, -3.125->-3, 1.5625->2, 0}.
 * All three stored exponents are pairwise distinct, so any slice mix-up is
 * visible in the values; the distinct-address assert additionally kills a
 * dropped stageOffset advance (both operands would alias the same funnel
 * slice AND op1's staging would overwrite op0's exponent). An undersized
 * VLA (totalStageExponents miscounted, e.g. counting a grouped template as
 * 1) is a stack OOB WRITE past the VLA end — locally that scribble can go
 * unnoticed by these asserts; the CI ASan job (unit_test_asan) is the
 * intended catcher for that mutation class. */
void testExecuteOpStagesGroupedAndPerTensorOperandsDistinctSlices(void) {
    tensor_t *a = buildFloat(8, (float[]){6.f, 1.f, -2.f, 0.f, 28.f, -7.f, 3.f, 14.f});
    tensor_t *b = buildFloat(4, (float[]){100.f, -50.f, 25.f, 0.f});
    tensor_t *out = buildFloat(8, (float[]){0, 0, 0, 0, 0, 0, 0, 0});
    uint8_t sentinelsA[2] = {9, 9};
    bfpQConfig_t stageA = {.exponents = sentinelsA,
                           .numGroups = 2,
                           .groupSize = 4,
                           .roundingMode = HALF_AWAY,
                           .mantissaBits = 4,
                           .exponentBits = 8};
    uint8_t sentinelB[1] = {9};
    bfpQConfig_t stageB = {.exponents = sentinelB,
                           .numGroups = 1,
                           .groupSize = 0,
                           .roundingMode = HALF_AWAY,
                           .mantissaBits = 4,
                           .exponentBits = 8};

    executeOp(
        &(opSpec_t){
            .kernel = captureTwoBfpOperandsKernel,
            .inputs = (tensor_t *[]){a, b},
            .nInputs = 2,
            .arithmetic = (arithmetic_t){.type = ARITH_BFP, .roundingMode = HALF_AWAY},
            .mode = OUT_WRITE,
            .bfpStage = {&stageA, &stageB},
        },
        out);

    freeTensor(out);
    freeTensor(b);
    freeTensor(a);
    TEST_ASSERT_EQUAL_size_t(2, g_bfpCap2NumGroups[0]);
    TEST_ASSERT_EQUAL_size_t(1, g_bfpCap2NumGroups[1]);
    TEST_ASSERT_EQUAL_UINT8(127, g_bfpCap2Exponents[0][0]);
    TEST_ASSERT_EQUAL_UINT8(129, g_bfpCap2Exponents[0][1]);
    int32_t expectedA[8] = {6, 1, -2, 0, 7, -2, 1, 4};
    TEST_ASSERT_EQUAL_INT32_ARRAY(expectedA, g_bfpCap2Codes[0], 8);
    TEST_ASSERT_EQUAL_UINT8(131, g_bfpCap2Exponents[1][0]);
    int32_t expectedB[4] = {6, -3, 2, 0};
    TEST_ASSERT_EQUAL_INT32_ARRAY(expectedB, g_bfpCap2Codes[1], 4);
    /* distinct funnel slices — a dropped stageOffset advance aliases these */
    TEST_ASSERT_TRUE(g_bfpCap2ExponentsPtr[0] != g_bfpCap2ExponentsPtr[1]);
}

/* (d) death: SYM_INT32-stored operand under ARITH_BFP (v1 accepts FLOAT32 or
 * BFP storage only; anything else must convert explicitly first). */
void testExecuteOpBfpRejectsSymStoredOperand(void) {
    ASSERT_EXITS_WITH_FAILURE({
        tensor_t *in = buildSym(4, (int32_t[]){10, -20, 30, -40}, 0.125f);
        tensor_t *out = buildFloat(4, (float[]){0, 0, 0, 0});
        executeOp(
            &(opSpec_t){
                .kernel = captureBfpOperandKernel,
                .inputs = (tensor_t *[]){in},
                .nInputs = 1,
                .arithmetic = (arithmetic_t){.type = ARITH_BFP, .roundingMode = HALF_AWAY},
                .mode = OUT_WRITE,
            },
            out);
    });
}

/* (e) death: grouped stage template whose numGroups*groupSize != n. */
/* (f) SR staging draws from the op key's STAGE(0) stream, fold(key, STAGE = 8,
 * 0): the quotients v / 2 at the derived scale 2 (stored exponent 128, the
 * derivation itself is rounding-free) round to these codes for key
 * rngKeyFromSeed(31), by the C law (t = trunc(q), frac = q - t exact in float; lift the
 * magnitude iff u < |frac|, i.e. t + (u < frac) for q >= 0, t - (u < -frac) for q < 0;
 * then the [-8, 7] clamp):
 *   uv run python -c "import itertools, math; from examples._shared.keyed_rng import (
 *   fold, key_from_seed as kfs, open_stream as o, next_unit_float as u); us = [(s >> 8) /
 *   2**24 for s in list(itertools.accumulate(range(8), lambda s, _: u(s)[0], initial=o(
 *   fold(kfs(31), 8, 0))))[1:]]; c = lambda q, v: (lambda t: t - (v < t - q) if q < t else
 *   t + (v < q - t))(math.trunc(q)); print([max(-8, min(7, c(q, v))) for q, v in zip((7,
 *   1.75, -0.875, 1.3125, 3.5, -5.25, 0.4375, 2.625), us)])"
 * prints [7, 1, -1, 1, 4, -6, 1, 3]; HALF_AWAY gives 7 2 -1 1 4 -5 0 3 (elements 1, 5, 6
 * differ). The same key
 * twice gives the same codes, a different key (32) different ones. Kills a
 * hardcoded-HALF_AWAY staging mutation. */
void testExecuteOpBfpStagingSrDrawsFromTheStageStream(void) {
    float vals[8] = {14.f, 3.5f, -1.75f, 2.625f, 7.f, -10.5f, 0.875f, 5.25f};
    tensor_t *in = buildFloat(8, vals);
    tensor_t *out = buildFloat(8, (float[]){0, 0, 0, 0, 0, 0, 0, 0});
    uint8_t templateSentinel[1] = {0};
    bfpQConfig_t stage = {.exponents = templateSentinel,
                          .numGroups = 1,
                          .groupSize = 0,
                          .roundingMode = HALF_AWAY, /* ignored either way */
                          .mantissaBits = 4,
                          .exponentBits = 8};
    const rngKey_t key = rngKeyFromSeed(SR_GOLD_KEY_SEED);
    const rngKey_t otherKey = rngKeyFromSeed(SR_GOLD_KEY_SEED + 1u);
    opSpec_t srSpec = {
        .kernel = captureBfpOperandKernel,
        .inputs = (tensor_t *[]){in},
        .nInputs = 1,
        .arithmetic = (arithmetic_t){.type = ARITH_BFP, .roundingMode = SR_HALF_AWAY},
        .key = &key,
        .mode = OUT_WRITE,
        .bfpStage = {&stage},
    };

    executeOp(&srSpec, out);
    int32_t sr1[8];
    memcpy(sr1, g_bfpCapCodes, sizeof(sr1));
    uint8_t srExponent = g_bfpCapExponents[0];

    executeOp(&srSpec, out);
    int32_t sr2[8];
    memcpy(sr2, g_bfpCapCodes, sizeof(sr2));

    opSpec_t otherSpec = srSpec;
    otherSpec.key = &otherKey;
    executeOp(&otherSpec, out);
    int32_t other[8];
    memcpy(other, g_bfpCapCodes, sizeof(other));

    opSpec_t refSpec = srSpec;
    refSpec.arithmetic = (arithmetic_t){.type = ARITH_BFP, .roundingMode = HALF_AWAY};
    executeOp(&refSpec, out);
    int32_t ref[8];
    memcpy(ref, g_bfpCapCodes, sizeof(ref));

    freeTensor(out);
    freeTensor(in);
    TEST_ASSERT_EQUAL_UINT8(128, srExponent);
    TEST_ASSERT_EQUAL_INT32_ARRAY(((int32_t[]){7, 1, -1, 1, 4, -6, 1, 3}), sr1, 8);
    TEST_ASSERT_EQUAL_INT32_ARRAY(sr1, sr2, 8);
    TEST_ASSERT_FALSE(memcmp(sr1, other, sizeof sr1) == 0);
    TEST_ASSERT_EQUAL_INT32_ARRAY(((int32_t[]){7, 2, -1, 1, 4, -5, 0, 3}), ref, 8);
}

static void writeKnownFloatsKernel(tensor_t **operands, size_t nOperands, tensor_t *rawOut,
                                   tensor_t *auxOut, const void *ctx, rngStream_t *rs) {
    (void)operands;
    (void)nOperands;
    (void)auxOut;
    (void)ctx;
    g_bfpCapRawQType = (int)rawOut->quantization->type;
    float vals[4] = {100.f, -50.f, 25.f, 0.f};
    for (size_t i = 0; i < 4; i++) {
        ((float *)rawOut->data)[i] = vals[i];
    }
}

/* (g) The raw intermediate under ARITH_BFP is FLOAT32 and the OUT_WRITE
 * epilogue packs a BFP target through the [FLOAT32][BFP] cell: the probe
 * writes the {100,-50,25,0} into rawOut, the m=4 target must come out
 * as stored exponent 131 + packed codes {6,-3,2,0} (composition test — the
 * cell itself is covered elsewhere). */
void testExecuteOpBfpRawIsFloat32AndPacksTarget(void) {
    size_t n = 4;
    size_t dims[] = {4};
    size_t order[] = {0};
    shape_t shape = {.dimensions = dims, .numberOfDimensions = 1, .orderOfDimensions = order};

    int32_t srcMant[4] = {1, 1, 1, 1}; /* content irrelevant: probe ignores operands */
    uint8_t srcExponents[1] = {127};
    bfpQConfig_t srcQC = {.exponents = srcExponents,
                          .numGroups = 1,
                          .groupSize = 0,
                          .roundingMode = HALF_AWAY,
                          .mantissaBits = 4,
                          .exponentBits = 8};
    quantization_t srcQ;
    initBfpQuantization(&srcQC, &srcQ);
    uint8_t srcData[calcNumberOfBytesForData(&srcQ, n)];
    byteConversion((uint8_t *)srcMant, 32, srcData, 4, n);
    tensor_t src;
    setTensorValues(&src, srcData, &shape, &srcQ, NULL);

    uint8_t outExponents[1] = {9}; /* sentinel != expected 131 */
    bfpQConfig_t outQC = {.exponents = outExponents,
                          .numGroups = 1,
                          .groupSize = 0,
                          .roundingMode = HALF_AWAY,
                          .mantissaBits = 4,
                          .exponentBits = 8};
    quantization_t outQ;
    initBfpQuantization(&outQC, &outQ);
    uint8_t outData[calcNumberOfBytesForData(&outQ, n)];
    tensor_t dst;
    setTensorValues(&dst, outData, &shape, &outQ, NULL);

    executeOp(
        &(opSpec_t){
            .kernel = writeKnownFloatsKernel,
            .inputs = (tensor_t *[]){&src},
            .nInputs = 1,
            .arithmetic = (arithmetic_t){.type = ARITH_BFP, .roundingMode = HALF_AWAY},
            .mode = OUT_WRITE,
        },
        &dst);

    TEST_ASSERT_EQUAL_INT(FLOAT32, g_bfpCapRawQType);
    TEST_ASSERT_EQUAL_UINT8(131, outExponents[0]);
    int32_t mant[4];
    unpackSignExtend(dst.data, 4, 0, mant, 4);
    int32_t expected[4] = {6, -3, 2, 0};
    TEST_ASSERT_EQUAL_INT32_ARRAY(expected, mant, 4);
}

/* Body extracted to a function: the death-test macro takes ONE argument, so
 * braced initializers would split its argument list. */
static void symArithmeticBfpStoredOperandBody(void) {
    size_t n = 4;
    size_t dims[] = {4};
    size_t order[] = {0};
    shape_t shape = {.dimensions = dims, .numberOfDimensions = 1, .orderOfDimensions = order};
    int32_t srcMant[4] = {6, -3, 2, 0};
    uint8_t srcExponents[1] = {131};
    bfpQConfig_t srcQC = {.exponents = srcExponents,
                          .numGroups = 1,
                          .groupSize = 0,
                          .roundingMode = HALF_AWAY,
                          .mantissaBits = 4,
                          .exponentBits = 8};
    quantization_t srcQ;
    initBfpQuantization(&srcQC, &srcQ);
    uint8_t srcData[calcNumberOfBytesForData(&srcQ, n)];
    byteConversion((uint8_t *)srcMant, 32, srcData, 4, n);
    tensor_t src;
    setTensorValues(&src, srcData, &shape, &srcQ, NULL);

    tensor_t *out = buildSym(4, (int32_t[]){0, 0, 0, 0}, 1.0f);
    executeOp(
        &(opSpec_t){
            .kernel = executeOpIdentityKernel,
            .inputs = (tensor_t *[]){&src},
            .nInputs = 1,
            .arithmetic = (arithmetic_t){.type = ARITH_SYM_INT32, .roundingMode = HALF_AWAY},
            .mode = OUT_WRITE,
        },
        out);
}

/* (h) deny direction: a BFP-STORED operand under ARITH_SYM_INT32
 * must fail-fast — the [BFP][SYM_INT32] cell would silently collapse the
 * operand's group structure to a single scalar grid. */
void testExecuteOpSymArithmeticRejectsBfpStoredOperand(void) {
    ASSERT_EXITS_WITH_FAILURE(symArithmeticBfpStoredOperandBody());
}

/* (h) keep direction: a GROUPED BFP-stored operand under
 * ARITH_FLOAT32 keeps working through the group-aware BFP->FLOAT32 dequant
 * (the fake-quant path). */
void testExecuteOpFloatArithmeticStillDequantsGroupedBfp(void) {
    size_t n = 8;
    size_t dims[] = {8};
    size_t order[] = {0};
    shape_t shape = {.dimensions = dims, .numberOfDimensions = 1, .orderOfDimensions = order};

    int32_t goldMant[8] = {6, 1, -2, 0, 7, -2, 1, 4};
    uint8_t srcExponents[2] = {127, 129}; /* group scales 1 and 4 */
    bfpQConfig_t srcQC = {.exponents = srcExponents,
                          .numGroups = 2,
                          .groupSize = 4,
                          .roundingMode = HALF_AWAY,
                          .mantissaBits = 4,
                          .exponentBits = 8};
    quantization_t srcQ;
    initBfpQuantization(&srcQC, &srcQ);
    uint8_t srcData[calcNumberOfBytesForData(&srcQ, n)];
    byteConversion((uint8_t *)goldMant, 32, srcData, 4, n);
    tensor_t src;
    setTensorValues(&src, srcData, &shape, &srcQ, NULL);

    tensor_t *out = buildFloat(8, (float[]){0, 0, 0, 0, 0, 0, 0, 0});

    executeOp(
        &(opSpec_t){
            .kernel = executeOpIdentityKernel,
            .inputs = (tensor_t *[]){&src},
            .nInputs = 1,
            .arithmetic = (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY},
            .mode = OUT_WRITE,
            /* no groupedSymOperandPos: BFP never uses the SYM/ASYM carrier gate */
        },
        out);

    float got[8];
    memcpy(got, out->data, sizeof(got));
    freeTensor(out);
    float expected[8] = {6.f, 1.f, -2.f, 0.f, 28.f, -8.f, 4.f, 16.f};
    for (size_t i = 0; i < 8; i++) {
        TEST_ASSERT_EQUAL_FLOAT(expected[i], got[i]);
    }
}

/* ---- the funnel's keyed sub-streams ---- */

/* The expected stream states come from the Python mirror, not from the C key
 * chain, with the tag values spelled as numbers (STAGE 8, KERNEL 9, OUT 10,
 * ACC 11). From the repository root:
 *   uv run python -c "from examples._shared.keyed_rng import (fold, key_from_seed,
 *   open_stream); k = key_from_seed(2024); print([hex(open_stream(fold(k, t, i)))
 *   for (t, i) in ((8, 1), (9, 0), (10, 0), (11, 0), (11, 1), (8, 0))])"
 * Each check also compares with the explicit rngFold chain, so a wrong tag
 * value and a wrong wiring fail differently. */
#define FUNNEL_TEST_SEED 2024u
#define FUNNEL_STAGE1_STATE 0x606fec86u
#define FUNNEL_KERNEL0_STATE 0x780e2145u
#define FUNNEL_OUT0_STATE 0xcc59e4b1u
#define FUNNEL_ACC0_STATE 0x3ecc80e6u
#define FUNNEL_ACC1_STATE 0xac44fd15u
#define FUNNEL_STAGE0_STATE 0x72195ec4u
#define FUNNEL_MAX_RECORDS 4

typedef struct {
    bool hasStream;
    uint32_t state;
} funnelRecord_t;

static funnelRecord_t funnelRecords[FUNNEL_MAX_RECORDS];
static size_t funnelRecordCount;
static conversionFunction_t funnelSavedCells[8][8];

static void funnelRecord(const rngStream_t *rs) {
    if (funnelRecordCount < FUNNEL_MAX_RECORDS) {
        funnelRecords[funnelRecordCount].hasStream = rs != NULL;
        funnelRecords[funnelRecordCount].state = (rs != NULL) ? rs->state : 0u;
    }
    funnelRecordCount++;
}

/* Records the stream, then runs the real cell, so the op completes normally. */
static void funnelRecordingCell(tensor_t *inputTensor, tensor_t *outputTensor, rngStream_t *rs) {
    funnelRecord(rs);
    funnelSavedCells[inputTensor->quantization->type][outputTensor->quantization->type](
        inputTensor, outputTensor, rs);
}

/* FLOAT32 copy of operand 0 into rawOut; records the kernel's stream. */
static void funnelRecordingKernel(tensor_t **ops, size_t nOps, tensor_t *rawOut, tensor_t *auxOut,
                                  const void *ctx, rngStream_t *rs) {
    (void)nOps;
    (void)auxOut;
    (void)ctx;
    size_t n = calcNumberOfElementsByTensor(rawOut);
    for (size_t i = 0; i < n; i++) {
        ((float *)rawOut->data)[i] = ((float *)ops[0]->data)[i];
    }
    funnelRecord(rs);
}

static void funnelInstallCell(qtype_t from, qtype_t to) {
    funnelSavedCells[from][to] = conversionMatrix[from][to];
    conversionMatrix[from][to] = funnelRecordingCell;
}

static void funnelRestoreCell(qtype_t from, qtype_t to) {
    conversionMatrix[from][to] = funnelSavedCells[from][to];
}

static void assertFunnelStream(size_t record, uint32_t pythonState, uint32_t tag, uint32_t index) {
    rngKey_t key = rngKeyFromSeed(FUNNEL_TEST_SEED);
    TEST_ASSERT_TRUE(funnelRecords[record].hasStream);
    TEST_ASSERT_EQUAL_HEX32(rngOpen(rngFold(key, tag, index)).state, funnelRecords[record].state);
    TEST_ASSERT_EQUAL_HEX32(pythonState, funnelRecords[record].state);
}

static tensor_t *buildInt32(size_t n, const int32_t *values) {
    size_t *dims = reserveMemory(sizeof(size_t));
    dims[0] = n;
    size_t *order = reserveMemory(sizeof(size_t));
    setOrderOfDimsForNewTensor(1, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, dims, 1, order);
    tensor_t *t = initTensor(shape, quantizationInitInt32(), NULL);
    for (size_t i = 0; i < n; i++) {
        ((int32_t *)t->data)[i] = values[i];
    }
    return t;
}

static const arithmetic_t funnelFloatArith = {.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY};

/* An INT32 operand under FLOAT32 arithmetic is staged through [INT32][FLOAT32]
 * with STAGE(i) of its operand index (1 here), then the kernel runs with
 * KERNEL(0); the FLOAT32 target is written in place, so no epilogue runs. */
void testExecuteOpOpensTheStageAndKernelStreamsFromTheOpKey(void) {
    tensor_t *a = buildFloat(2, (float[]){1.0f, 2.0f});
    tensor_t *b = buildInt32(2, (int32_t[]){3, 4});
    tensor_t *out = buildFloat(2, (float[]){0.f, 0.f});
    rngKey_t key = rngKeyFromSeed(FUNNEL_TEST_SEED);
    funnelRecordCount = 0;
    funnelInstallCell(INT32, FLOAT32);

    executeOp(&(opSpec_t){.kernel = funnelRecordingKernel,
                          .inputs = (tensor_t *[]){a, b},
                          .nInputs = 2,
                          .arithmetic = funnelFloatArith,
                          .key = &key,
                          .mode = OUT_WRITE},
              out);

    funnelRestoreCell(INT32, FLOAT32);
    freeTensor(out);
    freeTensor(b);
    freeTensor(a);
    TEST_ASSERT_EQUAL_UINT32(2u, (uint32_t)funnelRecordCount);
    assertFunnelStream(0, FUNNEL_STAGE1_STATE, RNG_TAG_STAGE, 1u);
    assertFunnelStream(1, FUNNEL_KERNEL0_STATE, RNG_TAG_KERNEL, 0u);
}

/* A FLOAT32 intermediate written into a SYM_INT32 target goes through
 * [FLOAT32][SYM_INT32] with OUT(0), after the kernel ran with KERNEL(0). */
void testExecuteOpOpensTheOutStreamFromTheOpKey(void) {
    tensor_t *a = buildFloat(2, (float[]){1.0f, -2.0f});
    tensor_t *out = buildSym(2, (int32_t[]){0, 0}, 1.0f);
    rngKey_t key = rngKeyFromSeed(FUNNEL_TEST_SEED);
    funnelRecordCount = 0;
    funnelInstallCell(FLOAT32, SYM_INT32);

    executeOp(&(opSpec_t){.kernel = funnelRecordingKernel,
                          .inputs = (tensor_t *[]){a},
                          .nInputs = 1,
                          .arithmetic = funnelFloatArith,
                          .key = &key,
                          .mode = OUT_WRITE},
              out);

    funnelRestoreCell(FLOAT32, SYM_INT32);
    freeTensor(out);
    freeTensor(a);
    TEST_ASSERT_EQUAL_UINT32(2u, (uint32_t)funnelRecordCount);
    assertFunnelStream(0, FUNNEL_KERNEL0_STATE, RNG_TAG_KERNEL, 0u);
    assertFunnelStream(1, FUNNEL_OUT0_STATE, RNG_TAG_OUT, 0u);
}

/* A FLOAT32 operand under SYM_INT32 arithmetic is staged through
 * [FLOAT32][SYM_INT32] with STAGE(i) of its operand index (0 here). The
 * identity kernel carries the staged codes into the raw, and the FLOAT32
 * target takes them back through [SYM_INT32][FLOAT32], which is not recorded:
 * the staging is the only call the recorded cell sees. */
void testExecuteOpOpensTheSymInt32StageStreamFromTheOpKey(void) {
    tensor_t *a = buildFloat(2, (float[]){1.0f, -2.0f});
    tensor_t *out = buildFloat(2, (float[]){0.f, 0.f});
    rngKey_t key = rngKeyFromSeed(FUNNEL_TEST_SEED);
    funnelRecordCount = 0;
    funnelInstallCell(FLOAT32, SYM_INT32);

    executeOp(&(opSpec_t){.kernel = executeOpIdentityKernel,
                          .inputs = (tensor_t *[]){a},
                          .nInputs = 1,
                          .arithmetic =
                              (arithmetic_t){.type = ARITH_SYM_INT32, .roundingMode = HALF_AWAY},
                          .key = &key,
                          .mode = OUT_WRITE},
              out);

    funnelRestoreCell(FLOAT32, SYM_INT32);
    freeTensor(out);
    freeTensor(a);
    TEST_ASSERT_EQUAL_UINT32(1u, (uint32_t)funnelRecordCount);
    assertFunnelStream(0, FUNNEL_STAGE0_STATE, RNG_TAG_STAGE, 0u);
}

/* The dynamic-rescale ACC of a FLOAT32 intermediate into a SYM_INT32 target
 * makes two rounding passes, each with its own stream: the increment's
 * conversion with ACC(0), then addSymInt32TensorsInplace's requantization
 * with ACC(1). Both go through [FLOAT32][SYM_INT32]. */
void testExecuteOpOpensOneAccStreamPerRoundingPass(void) {
    tensor_t *a = buildFloat(2, (float[]){0.5f, -1.0f});
    tensor_t *acc = buildSym(2, (int32_t[]){4, -2}, 0.25f);
    rngKey_t key = rngKeyFromSeed(FUNNEL_TEST_SEED);
    funnelRecordCount = 0;
    funnelInstallCell(FLOAT32, SYM_INT32);

    executeOp(&(opSpec_t){.kernel = funnelRecordingKernel,
                          .inputs = (tensor_t *[]){a},
                          .nInputs = 1,
                          .arithmetic = funnelFloatArith,
                          .key = &key,
                          .mode = OUT_ACC_DYNAMIC_RESCALE},
              acc);

    funnelRestoreCell(FLOAT32, SYM_INT32);
    freeTensor(acc);
    freeTensor(a);
    TEST_ASSERT_EQUAL_UINT32(3u, (uint32_t)funnelRecordCount);
    assertFunnelStream(1, FUNNEL_ACC0_STATE, RNG_TAG_ACC, 0u);
    assertFunnelStream(2, FUNNEL_ACC1_STATE, RNG_TAG_ACC, 1u);
}

/* Without an op key every phase gets a NULL stream: the staging, the kernel
 * and the OUT_WRITE epilogue. */
void testExecuteOpWithoutAKeyHandsEveryPhaseANullStream(void) {
    tensor_t *a = buildFloat(2, (float[]){1.0f, 2.0f});
    tensor_t *b = buildInt32(2, (int32_t[]){3, 4});
    tensor_t *out = buildSym(2, (int32_t[]){0, 0}, 1.0f);
    funnelRecordCount = 0;
    funnelInstallCell(INT32, FLOAT32);
    funnelInstallCell(FLOAT32, SYM_INT32);

    executeOp(&(opSpec_t){.kernel = funnelRecordingKernel,
                          .inputs = (tensor_t *[]){a, b},
                          .nInputs = 2,
                          .arithmetic = funnelFloatArith,
                          .mode = OUT_WRITE},
              out);

    funnelRestoreCell(FLOAT32, SYM_INT32);
    funnelRestoreCell(INT32, FLOAT32);
    freeTensor(out);
    freeTensor(b);
    freeTensor(a);
    TEST_ASSERT_EQUAL_UINT32(3u, (uint32_t)funnelRecordCount);
    for (size_t r = 0; r < 3; r++) {
        TEST_ASSERT_FALSE(funnelRecords[r].hasStream);
    }
}

/* ---- executeConvert hands its stream to the matrix cell on every route ---- */

static rngStream_t *routeCellStream;
static uint32_t routeCellCalls;

static void routeRecordingCell(tensor_t *inputTensor, tensor_t *outputTensor, rngStream_t *rs) {
    (void)inputTensor;
    (void)outputTensor;
    routeCellStream = rs;
    routeCellCalls++;
}

/* executeConvert reaches a matrix cell on three routes: the SYM_INT32 and BFP
 * diagonals (called directly, so a same-type pair requantizes instead of
 * copying) and convertTensor for every other pair. Each route must hand the
 * caller's stream through unchanged. */
void testExecuteConvertHandsTheStreamToTheCellOnEveryRoute(void) {
    static const char *const routes[3] = {"SYM_INT32 diagonal", "BFP diagonal", "convertTensor"};
    int32_t inData[1] = {0};
    int32_t outData[1] = {0};
    size_t dims[] = {1};
    size_t order[] = {0};
    shape_t shape = {.dimensions = dims, .numberOfDimensions = 1, .orderOfDimensions = order};
    symInt32QConfig_t symInQC;
    symInt32QConfig_t symOutQC;
    initSymInt32QConfig(HALF_AWAY, &symInQC);
    initSymInt32QConfig(HALF_AWAY, &symOutQC);
    bfpQConfig_t bfpInQC = {0};
    bfpQConfig_t bfpOutQC = {0};
    quantization_t inQ[3];
    quantization_t outQ[3];
    initSymInt32Quantization(&symInQC, &inQ[0]);
    initSymInt32Quantization(&symOutQC, &outQ[0]);
    initBfpQuantization(&bfpInQC, &inQ[1]);
    initBfpQuantization(&bfpOutQC, &outQ[1]);
    initInt32Quantization(&inQ[2]);
    initFloat32Quantization(&outQ[2]);
    rngStream_t stream = rngOpen(rngKeyFromSeed(5u));

    for (size_t r = 0; r < 3; r++) {
        tensor_t in;
        tensor_t out;
        setTensorValues(&in, (uint8_t *)inData, &shape, &inQ[r], NULL);
        setTensorValues(&out, (uint8_t *)outData, &shape, &outQ[r], NULL);
        conversionFunction_t *cell = &conversionMatrix[inQ[r].type][outQ[r].type];
        conversionFunction_t saved = *cell;
        *cell = routeRecordingCell;
        routeCellStream = NULL;
        routeCellCalls = 0;

        executeConvert(&in, &out, &stream);

        *cell = saved;
        TEST_ASSERT_EQUAL_UINT32_MESSAGE(1u, routeCellCalls, routes[r]);
        TEST_ASSERT_EQUAL_PTR_MESSAGE(&stream, routeCellStream, routes[r]);
    }
}

/* ---- Integer-only BFP forward: the per-op bfpRawOut flag ------- */

static int g_rawCapQType;
static size_t g_rawCapNumGroups;
static size_t g_rawCapGroupSize;
static const int32_t *g_rawProbeMant;
static const int16_t *g_rawProbeE;

/* Probe: records the raw's dtype and geometry, then writes the test's known
 * mantissas and UNBIASED raw exponents into it (a kernel's forward contract). */
static void writeKnownRawKernel(tensor_t **operands, size_t nOperands, tensor_t *rawOut,
                                tensor_t *auxOut, const void *ctx, rngStream_t *rs) {
    (void)operands;
    (void)nOperands;
    (void)auxOut;
    (void)ctx;
    (void)rs;
    g_rawCapQType = (int)rawOut->quantization->type;
    if (rawOut->quantization->type != BFP_RAW) {
        return; /* the assert after the call reports it */
    }
    bfpRawQConfig_t *qc = rawOut->quantization->qConfig;
    g_rawCapNumGroups = qc->numGroups;
    g_rawCapGroupSize = qc->groupSize;
    size_t n = calcNumberOfElementsByTensor(rawOut);
    for (size_t i = 0; i < n; i++) {
        ((int32_t *)rawOut->data)[i] = g_rawProbeMant[i];
    }
    for (size_t g = 0; g < qc->numGroups; g++) {
        qc->exponents[g] = g_rawProbeE[g];
    }
}

/* bfpRawOut under ARITH_BFP: the raw is BFP_RAW on the TARGET's geometry
 * ({2,4} here) and the OUT_WRITE epilogue is the integer re-block -- group 0
 * (absmax 60 at m=4 -> /16, stored 131) rounds, group 1 (absmax 3 -> *2,
 * stored 126) shifts left exactly. The flag unset keeps the FLOAT32 raw
 * (testExecuteOpBfpRawIsFloat32AndPacksTarget). */
void testExecuteOpBfpRawOutReblocksOnTargetGeometry(void) {
    size_t n = 8;
    size_t dims[] = {8};
    size_t order[] = {0};
    shape_t shape = {.dimensions = dims, .numberOfDimensions = 1, .orderOfDimensions = order};

    uint8_t srcExponents[1] = {127};
    bfpQConfig_t srcQC = {.exponents = srcExponents,
                          .numGroups = 1,
                          .groupSize = 0,
                          .roundingMode = HALF_AWAY,
                          .mantissaBits = 4,
                          .exponentBits = 8};
    quantization_t srcQ;
    uint8_t srcData[4];
    tensor_t src;
    buildBfpTarget(&src, srcData, &shape, &srcQ, &srcQC, (int32_t[]){1, 1, 1, 1, 1, 1, 1, 1}, n);

    uint8_t outExponents[2] = {9, 9};
    bfpQConfig_t outQC = {.exponents = outExponents,
                          .numGroups = 2,
                          .groupSize = 4,
                          .roundingMode = HALF_AWAY,
                          .mantissaBits = 4,
                          .exponentBits = 8};
    quantization_t outQ;
    initBfpQuantization(&outQC, &outQ);
    uint8_t outData[4];
    tensor_t dst;
    setTensorValues(&dst, outData, &shape, &outQ, NULL);

    g_rawProbeMant = (int32_t[]){60, 24, -24, 8, 3, -1, 2, 0};
    g_rawProbeE = (int16_t[]){0, 0};
    g_rawCapQType = -1;
    executeOp(
        &(opSpec_t){
            .kernel = writeKnownRawKernel,
            .inputs = (tensor_t *[]){&src},
            .nInputs = 1,
            .arithmetic = (arithmetic_t){.type = ARITH_BFP, .roundingMode = HALF_AWAY},
            .mode = OUT_WRITE,
            .bfpRawOut = BFP_RAW_FORWARD,
        },
        &dst);

    TEST_ASSERT_EQUAL_INT(BFP_RAW, g_rawCapQType);
    TEST_ASSERT_EQUAL_size_t(2, g_rawCapNumGroups);
    TEST_ASSERT_EQUAL_size_t(4, g_rawCapGroupSize);
    TEST_ASSERT_EQUAL_UINT8(131, outExponents[0]);
    TEST_ASSERT_EQUAL_UINT8(126, outExponents[1]);
    int32_t mant[8];
    unpackSignExtend(dst.data, 4, 0, mant, 8);
    TEST_ASSERT_EQUAL_INT32_ARRAY(((int32_t[]){4, 2, -2, 1, 6, -2, 4, 0}), mant, 8);
}

/* A FLOAT32 target has no groups: the raw is per-tensor ({1,0}, one
 * exponent) and the epilogue is the exact loss-facing dequant. */
void testExecuteOpBfpRawOutFloat32TargetDequantsPerTensorRaw(void) {
    size_t n = 4;
    size_t dims[] = {4};
    size_t order[] = {0};
    shape_t shape = {.dimensions = dims, .numberOfDimensions = 1, .orderOfDimensions = order};

    uint8_t srcExponents[1] = {127};
    bfpQConfig_t srcQC = {.exponents = srcExponents,
                          .numGroups = 1,
                          .groupSize = 0,
                          .roundingMode = HALF_AWAY,
                          .mantissaBits = 4,
                          .exponentBits = 8};
    quantization_t srcQ;
    uint8_t srcData[2];
    tensor_t src;
    buildBfpTarget(&src, srcData, &shape, &srcQ, &srcQC, (int32_t[]){1, 1, 1, 1}, n);

    quantization_t floatQ;
    initFloat32Quantization(&floatQ);
    float out[4] = {9.f, 9.f, 9.f, 9.f};
    tensor_t dst;
    setTensorValues(&dst, (uint8_t *)out, &shape, &floatQ, NULL);

    g_rawProbeMant = (int32_t[]){5, -7, 0, 3};
    g_rawProbeE = (int16_t[]){-3};
    g_rawCapQType = -1;
    g_rawCapNumGroups = 99;
    g_rawCapGroupSize = 99;
    executeOp(
        &(opSpec_t){
            .kernel = writeKnownRawKernel,
            .inputs = (tensor_t *[]){&src},
            .nInputs = 1,
            .arithmetic = (arithmetic_t){.type = ARITH_BFP, .roundingMode = HALF_AWAY},
            .mode = OUT_WRITE,
            .bfpRawOut = BFP_RAW_FORWARD,
        },
        &dst);

    TEST_ASSERT_EQUAL_INT(BFP_RAW, g_rawCapQType);
    TEST_ASSERT_EQUAL_size_t(1, g_rawCapNumGroups);
    TEST_ASSERT_EQUAL_size_t(0, g_rawCapGroupSize);
    float expected[4] = {0.625f, -0.875f, 0.f, 0.375f};
    TEST_ASSERT_EQUAL_MEMORY(expected, out, sizeof expected);
}

/* The op-rounding swap reaches the integer re-block: the target's storage mode is SR but the
 * op rounds HALF_AWAY with no key (NULL streams) -- an SR re-block would die
 * without a stream; the swapped slot gives the deterministic HALF_AWAY codes
 * and is restored afterwards. */
void testExecuteOpBfpRawOutRoundsByTheOpAndRestoresTheSlot(void) {
    size_t n = 4;
    size_t dims[] = {4};
    size_t order[] = {0};
    shape_t shape = {.dimensions = dims, .numberOfDimensions = 1, .orderOfDimensions = order};

    uint8_t srcExponents[1] = {127};
    bfpQConfig_t srcQC = {.exponents = srcExponents,
                          .numGroups = 1,
                          .groupSize = 0,
                          .roundingMode = HALF_AWAY,
                          .mantissaBits = 4,
                          .exponentBits = 8};
    quantization_t srcQ;
    uint8_t srcData[2];
    tensor_t src;
    buildBfpTarget(&src, srcData, &shape, &srcQ, &srcQC, (int32_t[]){1, 1, 1, 1}, n);

    uint8_t outExponents[1] = {9};
    bfpQConfig_t outQC = {.exponents = outExponents,
                          .numGroups = 1,
                          .groupSize = 0,
                          .roundingMode = SR_HALF_AWAY,
                          .mantissaBits = 4,
                          .exponentBits = 8};
    quantization_t outQ;
    initBfpQuantization(&outQC, &outQ);
    uint8_t outData[2];
    tensor_t dst;
    setTensorValues(&dst, outData, &shape, &outQ, NULL);

    g_rawProbeMant = (int32_t[]){60, 24, -24, 8};
    g_rawProbeE = (int16_t[]){0};
    executeOp(
        &(opSpec_t){
            .kernel = writeKnownRawKernel,
            .inputs = (tensor_t *[]){&src},
            .nInputs = 1,
            .arithmetic = (arithmetic_t){.type = ARITH_BFP, .roundingMode = HALF_AWAY},
            .mode = OUT_WRITE,
            .bfpRawOut = BFP_RAW_FORWARD,
        },
        &dst);

    TEST_ASSERT_EQUAL_UINT8(131, outExponents[0]);
    int32_t mant[4];
    unpackSignExtend(dst.data, 4, 0, mant, 4);
    TEST_ASSERT_EQUAL_INT32_ARRAY(((int32_t[]){4, 2, -2, 1}), mant, 4);
    TEST_ASSERT_EQUAL_INT(SR_HALF_AWAY, outQC.roundingMode);
}

/* The flag is a forward BFP contract: under any other arithmetic, with an
 * ACC epilogue (backward keeps its FLOAT32 raw), or into a target without a
 * BFP_RAW cell it fails fast. */
void testExecuteOpBfpRawOutUnderFloatArithmeticDies(void) {
    ASSERT_EXITS_WITH_FAILURE({
        tensor_t *in = buildFloat(2, (float[]){1.f, 2.f});
        tensor_t *out = buildFloat(2, (float[]){0.f, 0.f});
        executeOp(
            &(opSpec_t){
                .kernel = executeOpIdentityKernel,
                .inputs = (tensor_t *[]){in},
                .nInputs = 1,
                .arithmetic = (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY},
                .mode = OUT_WRITE,
                .bfpRawOut = BFP_RAW_FORWARD,
            },
            out);
    });
}

static void bfpRawOutIntoTargetBody(bfpRawContract_t contract, outputMode_t mode,
                                    quantization_t *targetQ, uint8_t *targetData) {
    size_t n = 4;
    size_t dims[] = {4};
    size_t order[] = {0};
    shape_t shape = {.dimensions = dims, .numberOfDimensions = 1, .orderOfDimensions = order};
    uint8_t srcExponents[1] = {127};
    bfpQConfig_t srcQC = {.exponents = srcExponents,
                          .numGroups = 1,
                          .groupSize = 0,
                          .roundingMode = HALF_AWAY,
                          .mantissaBits = 4,
                          .exponentBits = 8};
    quantization_t srcQ;
    uint8_t srcData[2];
    tensor_t src;
    buildBfpTarget(&src, srcData, &shape, &srcQ, &srcQC, (int32_t[]){1, 1, 1, 1}, n);
    tensor_t dst;
    setTensorValues(&dst, targetData, &shape, targetQ, NULL);
    g_rawProbeMant = (int32_t[]){60, 24, -24, 8};
    g_rawProbeE = (int16_t[]){0};
    executeOp(
        &(opSpec_t){
            .kernel = writeKnownRawKernel,
            .inputs = (tensor_t *[]){&src},
            .nInputs = 1,
            .arithmetic = (arithmetic_t){.type = ARITH_BFP, .roundingMode = HALF_AWAY},
            .mode = mode,
            .bfpRawOut = contract,
        },
        &dst);
}

static void bfpRawOutAccModeBody(bfpRawContract_t contract) {
    uint8_t outExponents[1] = {127};
    bfpQConfig_t outQC = {.exponents = outExponents,
                          .numGroups = 1,
                          .groupSize = 0,
                          .roundingMode = HALF_AWAY,
                          .mantissaBits = 4,
                          .exponentBits = 8};
    quantization_t outQ;
    initBfpQuantization(&outQC, &outQ);
    uint8_t outData[2] = {0, 0};
    bfpRawOutIntoTargetBody(contract, OUT_ACC_DYNAMIC_RESCALE, &outQ, outData);
}

void testExecuteOpBfpRawOutWithAccModeDies(void) {
    ASSERT_EXITS_WITH_FAILURE(bfpRawOutAccModeBody(BFP_RAW_FORWARD));
}

/* The dx contract is OUT_WRITE only too: accumulating grads keep the FLOAT32
 * raw until they get their own contract. */
void testExecuteOpBfpRawBackwardDxWithAccModeDies(void) {
    ASSERT_EXITS_WITH_OUTPUT(1, "bfpRawOut needs the OUT_WRITE epilogue",
                             bfpRawOutAccModeBody(BFP_RAW_BACKWARD_DX));
}

static void bfpRawOutUnknownContractBody(void) {
    uint8_t outExponents[1] = {127};
    bfpQConfig_t outQC = {.exponents = outExponents,
                          .numGroups = 1,
                          .groupSize = 0,
                          .roundingMode = HALF_AWAY,
                          .mantissaBits = 4,
                          .exponentBits = 8};
    quantization_t outQ;
    initBfpQuantization(&outQC, &outQ);
    uint8_t outData[2] = {0, 0};
    bfpRawOutIntoTargetBody((bfpRawContract_t)7, OUT_WRITE, &outQ, outData);
}

void testExecuteOpBfpRawOutUnknownContractDies(void) {
    ASSERT_EXITS_WITH_OUTPUT(1, "unknown bfpRawOut contract", bfpRawOutUnknownContractBody());
}

static void bfpRawOutSymInt32TargetBody(void) {
    symInt32QConfig_t outQC;
    initSymInt32QConfig(HALF_AWAY, &outQC);
    quantization_t outQ;
    initSymInt32Quantization(&outQC, &outQ);
    int32_t outData[4] = {0, 0, 0, 0};
    bfpRawOutIntoTargetBody(BFP_RAW_FORWARD, OUT_WRITE, &outQ, (uint8_t *)outData);
}

void testExecuteOpBfpRawOutIntoSymInt32TargetDies(void) {
    ASSERT_EXITS_WITH_FAILURE(bfpRawOutSymInt32TargetBody());
}

/* ---- Integer-only BFP forward: no float staging into a BFP wire -- */

/* One FLOAT32-stored operand staged per-tensor at m=4 ({100,-50,25,0} ->
 * exponent 131, codes {6,-3,2,0}) under ARITH_BFP, OUT_WRITE into `dst`.
 * `contract` selects the raw: BFP_RAW (the probe kernel) under either raw
 * contract, the FLOAT32 raw (the operand-capturing kernel) under NONE. */
static void floatStagedOpBody(bfpRawContract_t contract, tensor_t *dst) {
    tensor_t *in = buildFloat(4, (float[]){100.f, -50.f, 25.f, 0.f});
    bfpQConfig_t stage = {.exponents = NULL,
                          .numGroups = 1,
                          .groupSize = 0,
                          .roundingMode = HALF_AWAY,
                          .mantissaBits = 4,
                          .exponentBits = 8};
    g_rawProbeMant = (int32_t[]){5, -7, 0, 3};
    g_rawProbeE = (int16_t[]){-3};
    g_bfpCapCodes[0] = 0;
    executeOp(
        &(opSpec_t){
            .kernel = contract != BFP_RAW_NONE ? writeKnownRawKernel : captureBfpOperandKernel,
            .inputs = (tensor_t *[]){in},
            .nInputs = 1,
            .arithmetic = (arithmetic_t){.type = ARITH_BFP, .roundingMode = HALF_AWAY},
            .mode = OUT_WRITE,
            .bfpStage = {&stage},
            .bfpRawOut = contract,
        },
        dst);
    freeTensor(in);
}

static void bfpWireTarget(tensor_t *dst, shape_t *shape, quantization_t *q, bfpQConfig_t *qc,
                          uint8_t *exponents, uint8_t *data) {
    *qc = (bfpQConfig_t){.exponents = exponents,
                         .numGroups = 1,
                         .groupSize = 0,
                         .roundingMode = HALF_AWAY,
                         .mantissaBits = 4,
                         .exponentBits = 8};
    initBfpQuantization(qc, q);
    setTensorValues(dst, data, shape, q, NULL);
}

static void forwardFloatStagingIntoBfpWireBody(void) {
    size_t dims[] = {4};
    size_t order[] = {0};
    shape_t shape = {.dimensions = dims, .numberOfDimensions = 1, .orderOfDimensions = order};
    uint8_t exponents[1] = {9};
    uint8_t data[2];
    bfpQConfig_t qc;
    quantization_t q;
    tensor_t dst;
    bfpWireTarget(&dst, &shape, &q, &qc, exponents, data);
    floatStagedOpBody(BFP_RAW_FORWARD, &dst);
}

/* The integer forward (bfpRawOut) writing a BFP wire must find every operand
 * already BFP-stored: a FLOAT32 operand there means float re-entered the
 * forward after the input quantization layer. */
void testExecuteOpForwardFloatStagingIntoBfpWireDies(void) {
    ASSERT_EXITS_WITH_FAILURE(forwardFloatStagingIntoBfpWireBody());
}

/* FLOAT32 wires (the HAR arm A): the forward still stages its float operand. */
void testExecuteOpForwardFloatStagingIntoFloat32WireStillStages(void) {
    tensor_t *out = buildFloat(4, (float[]){9.f, 9.f, 9.f, 9.f});
    floatStagedOpBody(BFP_RAW_FORWARD, out);
    float got[4];
    memcpy(got, out->data, sizeof got);
    freeTensor(out);
    float expected[4] = {0.625f, -0.875f, 0.f, 0.375f};
    TEST_ASSERT_EQUAL_MEMORY(expected, got, sizeof expected);
}

/* A backward op without a raw contract keeps staging FLOAT32 operands into
 * BFP wires. */
void testExecuteOpBackwardFloatStagingIntoBfpWireStillStages(void) {
    size_t dims[] = {4};
    size_t order[] = {0};
    shape_t shape = {.dimensions = dims, .numberOfDimensions = 1, .orderOfDimensions = order};
    uint8_t exponents[1] = {9};
    uint8_t data[2];
    bfpQConfig_t qc;
    quantization_t q;
    tensor_t dst;
    bfpWireTarget(&dst, &shape, &q, &qc, exponents, data);
    floatStagedOpBody(BFP_RAW_NONE, &dst);
    TEST_ASSERT_EQUAL_INT32_ARRAY(((int32_t[]){6, -3, 2, 0}), g_bfpCapCodes, 4);
}

/* The dx contract (Conv1d dx): the kernel gets a BFP_RAW on the wire's
 * geometry, a FLOAT32-stored operand still stages (the forward-only ban does
 * not apply), and the epilogue is the integer re-block -- {5,-7,0,3} * 2^-3
 * at m = 4: absmax 7 fits qMax 7 with s = 0, so stored = -3 + bias = 124 and
 * the codes pass unchanged. */
void testExecuteOpBackwardDxRawStagesFloatAndReblocksIntoBfpWire(void) {
    size_t dims[] = {4};
    size_t order[] = {0};
    shape_t shape = {.dimensions = dims, .numberOfDimensions = 1, .orderOfDimensions = order};
    uint8_t exponents[1] = {9};
    uint8_t data[2];
    bfpQConfig_t qc;
    quantization_t q;
    tensor_t dst;
    bfpWireTarget(&dst, &shape, &q, &qc, exponents, data);
    g_rawCapQType = -1;
    floatStagedOpBody(BFP_RAW_BACKWARD_DX, &dst);
    TEST_ASSERT_EQUAL_INT(BFP_RAW, g_rawCapQType);
    TEST_ASSERT_EQUAL_size_t(1, g_rawCapNumGroups);
    TEST_ASSERT_EQUAL_UINT8(124, exponents[0]);
    int32_t mant[4];
    unpackSignExtend(dst.data, 4, 0, mant, 4);
    TEST_ASSERT_EQUAL_INT32_ARRAY(((int32_t[]){5, -7, 0, 3}), mant, 4);
}

/* Into a FLOAT32 dx target the dx raw is per tensor and dequantized. */
void testExecuteOpBackwardDxRawIntoFloat32TargetDequants(void) {
    tensor_t *out = buildFloat(4, (float[]){9.f, 9.f, 9.f, 9.f});
    g_rawCapNumGroups = 99;
    floatStagedOpBody(BFP_RAW_BACKWARD_DX, out);
    float got[4];
    memcpy(got, out->data, sizeof got);
    freeTensor(out);
    TEST_ASSERT_EQUAL_size_t(1, g_rawCapNumGroups);
    float expected[4] = {0.625f, -0.875f, 0.f, 0.375f};
    TEST_ASSERT_EQUAL_MEMORY(expected, got, sizeof expected);
}

/* ---- The grad-accumulate raw contract (BFP_RAW_BACKWARD_ACC) -------------
 * A weight / bias grad kernel emits BFP_RAW on the grad's geometry and the
 * DYNAMIC_RESCALE epilogue is the integer engine accumulateBfpRawIntoBfpRescale,
 * rounding by the grad's own storage mode from the op's ACC(0) stream. */

#define ACC_RAW_N 8

/* Old grad {2, 4} at m = 6 (codes, stored exponents) plus a probe raw whose
 * sums carry fractions on the new grid, so SR draws decide codes. */
static const int32_t kAccRawOld[ACC_RAW_N] = {20, -6, 3, 0, 1, -31, 0, 7};
static const uint8_t kAccRawOldE[2] = {120, 117};
static const int32_t kAccRawMant[ACC_RAW_N] = {524291, -524288, 262144, 786432, 8, -24, 40, 12};
static const int16_t kAccRawE[2] = {-27, -14};

static void accRawGradTarget(tensor_t *t, shape_t *shape, quantization_t *q, bfpQConfig_t *qc,
                             uint8_t *exponents, uint8_t *data, roundingMode_t rm) {
    memcpy(exponents, kAccRawOldE, sizeof kAccRawOldE);
    *qc = (bfpQConfig_t){.exponents = exponents,
                         .numGroups = 2,
                         .groupSize = 4,
                         .roundingMode = rm,
                         .mantissaBits = 6,
                         .exponentBits = 8};
    buildBfpTarget(t, data, shape, q, qc, kAccRawOld, ACC_RAW_N);
}

/* One ACC op with a FLOAT32-stored operand (staged: the forward-only ban does
 * not apply to the grad contract) into `dst`. */
static void accRawOpBody(bfpRawContract_t contract, outputMode_t mode, const rngKey_t *key,
                         tensor_t *dst) {
    tensor_t *in = buildFloat(4, (float[]){100.f, -50.f, 25.f, 0.f});
    bfpQConfig_t stage = {.exponents = NULL,
                          .numGroups = 1,
                          .groupSize = 0,
                          .roundingMode = HALF_AWAY,
                          .mantissaBits = 4,
                          .exponentBits = 8};
    g_rawProbeMant = kAccRawMant;
    g_rawProbeE = kAccRawE;
    executeOp(
        &(opSpec_t){
            .kernel = writeKnownRawKernel,
            .inputs = (tensor_t *[]){in},
            .nInputs = 1,
            .arithmetic = (arithmetic_t){.type = ARITH_BFP, .roundingMode = HALF_AWAY},
            .key = key,
            .mode = mode,
            .bfpStage = {&stage},
            .bfpRawOut = contract,
        },
        dst);
    freeTensor(in);
}

/* The funnel's result equals the engine run directly on a twin target with
 * the same raw and the stream ACC(0) of the op key, under the grad's SR (the
 * op's HALF_AWAY does not apply to an ACC epilogue); the probe sees BFP_RAW on
 * the grad's {2, 4}. Non-vacuous: the KERNEL(0) stream gives other codes. */
void testExecuteOpBackwardAccRawRunsTheIntegerEngineOnTheAccStream(void) {
    size_t dims[] = {ACC_RAW_N};
    size_t order[] = {0};
    shape_t shape = {.dimensions = dims, .numberOfDimensions = 1, .orderOfDimensions = order};
    rngKey_t key = rngKeyFromSeed(FUNNEL_TEST_SEED);

    uint8_t gotE[2];
    uint8_t gotData[ACC_RAW_N];
    bfpQConfig_t gotQC;
    quantization_t gotQ;
    tensor_t got;
    accRawGradTarget(&got, &shape, &gotQ, &gotQC, gotE, gotData, SR_HALF_AWAY);
    g_rawCapQType = -1;
    accRawOpBody(BFP_RAW_BACKWARD_ACC, OUT_ACC_DYNAMIC_RESCALE, &key, &got);
    TEST_ASSERT_EQUAL_INT(BFP_RAW, g_rawCapQType);
    TEST_ASSERT_EQUAL_size_t(2, g_rawCapNumGroups);
    TEST_ASSERT_EQUAL_size_t(4, g_rawCapGroupSize);
    TEST_ASSERT_EQUAL_INT(SR_HALF_AWAY, gotQC.roundingMode);

    int32_t rawMant[ACC_RAW_N];
    int16_t rawE[2];
    memcpy(rawMant, kAccRawMant, sizeof rawMant);
    memcpy(rawE, kAccRawE, sizeof rawE);
    bfpRawQConfig_t rawQC = {.exponents = rawE, .numGroups = 2, .groupSize = 4};
    quantization_t rawQ;
    initBfpRawQuantization(&rawQC, &rawQ);
    tensor_t raw;
    setTensorValues(&raw, (uint8_t *)rawMant, &shape, &rawQ, NULL);

    int32_t gotCodes[ACC_RAW_N];
    unpackSignExtend(got.data, 6, 0, gotCodes, ACC_RAW_N);
    for (int pass = 0; pass < 2; pass++) {
        uint8_t refE[2];
        uint8_t refData[ACC_RAW_N];
        bfpQConfig_t refQC;
        quantization_t refQ;
        tensor_t ref;
        accRawGradTarget(&ref, &shape, &refQ, &refQC, refE, refData, SR_HALF_AWAY);
        rngStream_t s = rngOpen(rngFold(key, pass == 0 ? RNG_TAG_ACC : RNG_TAG_KERNEL, 0u));
        accumulateBfpRawIntoBfpRescale(&ref, &raw, &s);
        int32_t refCodes[ACC_RAW_N];
        unpackSignExtend(ref.data, 6, 0, refCodes, ACC_RAW_N);
        if (pass == 0) {
            TEST_ASSERT_EQUAL_UINT8_ARRAY(refE, gotE, 2);
            TEST_ASSERT_EQUAL_INT32_ARRAY(refCodes, gotCodes, ACC_RAW_N);
        } else {
            TEST_ASSERT_TRUE(memcmp(refCodes, gotCodes, sizeof refCodes) != 0);
        }
    }
}

static void accRawIntoBfpBody(bfpRawContract_t contract, outputMode_t mode) {
    size_t dims[] = {ACC_RAW_N};
    size_t order[] = {0};
    shape_t shape = {.dimensions = dims, .numberOfDimensions = 1, .orderOfDimensions = order};
    uint8_t e[2];
    uint8_t data[ACC_RAW_N];
    bfpQConfig_t qc;
    quantization_t q;
    tensor_t t;
    accRawGradTarget(&t, &shape, &q, &qc, e, data, HALF_AWAY);
    accRawOpBody(contract, mode, NULL, &t);
}

static void accRawIntoFloatBody(void) {
    tensor_t *out = buildFloat(ACC_RAW_N, (float[]){0, 0, 0, 0, 0, 0, 0, 0});
    accRawOpBody(BFP_RAW_BACKWARD_ACC, OUT_ACC_DYNAMIC_RESCALE, NULL, out);
}

static void accRawFixedBody(void) {
    accRawIntoBfpBody(BFP_RAW_BACKWARD_ACC, OUT_ACC_FIXED_SCALE);
}

static void accRawWriteBody(void) {
    accRawIntoBfpBody(BFP_RAW_BACKWARD_ACC, OUT_WRITE);
}

/* The grad contract accumulates into BFP storage under DYNAMIC_RESCALE only:
 * the fixed grid is a separate mode (keeps the FLOAT32 raw), a FLOAT32 grad
 * keeps the FLOAT32 raw (the layer selects NONE there), OUT_WRITE is the
 * other contracts' epilogue, and the forward / dx contracts still refuse
 * an ACC epilogue. */
void testExecuteOpBackwardAccRawMisuseDies(void) {
    ASSERT_EXITS_WITH_OUTPUT(1, "BFP_RAW_BACKWARD_ACC needs OUT_ACC_DYNAMIC_RESCALE",
                             accRawFixedBody());
    ASSERT_EXITS_WITH_OUTPUT(1, "BFP_RAW_BACKWARD_ACC needs OUT_ACC_DYNAMIC_RESCALE",
                             accRawWriteBody());
    ASSERT_EXITS_WITH_OUTPUT(1, "BFP_RAW_BACKWARD_ACC accumulates into BFP storage only",
                             accRawIntoFloatBody());
}

/* ---- descriptor entry: executeOpDesc against the hand-built opSpec_t ---- */

/* Each twin runs the same inputs once through executeOpDesc and once through a hand-built
 * opSpec_t, into fresh equal targets. A field resolveOp drops or derives
 * wrongly shows up in the target or in what the capture kernel saw. */

#define OPDESC_TEST_SEED 77u

static const int32_t kOpDescZero8[8] = {0, 0, 0, 0, 0, 0, 0, 0};
/* Fractional on every grid below, so the rounding mode and the key decide the codes. */
static const float kOpDescFloatA[8] = {14.f, 3.5f, -1.75f, 2.625f, 7.f, -10.5f, 0.875f, 5.25f};
static const float kOpDescFloatB[8] = {100.f, -50.f, 25.f, 3.f, -7.5f, 12.25f, 0.6f, -33.f};

static void assertSymTargetsEqual(tensor_t *a, tensor_t *b) {
    size_t n = calcNumberOfElementsByTensor(a);
    TEST_ASSERT_EQUAL_INT32_ARRAY(a->data, b->data, n);
    symInt32QConfig_t *qcA = a->quantization->qConfig;
    symInt32QConfig_t *qcB = b->quantization->qConfig;
    TEST_ASSERT_EQUAL_MEMORY(&qcA->scale, &qcB->scale, sizeof qcA->scale);
}

static void assertFloatTargetsEqual(tensor_t *a, tensor_t *b) {
    TEST_ASSERT_EQUAL_MEMORY(a->data, b->data, calcNumberOfElementsByTensor(a) * sizeof(float));
}

/* What captureBfpOperandKernel saw, copied out of its globals between the two runs. */
typedef struct {
    int qType;
    size_t numGroups;
    size_t groupSize;
    uint8_t mantissaBits;
    roundingMode_t rounding;
    uint8_t exponents[2];
    int32_t codes[8];
} opDescBfpCapture_t;

static void resetBfpCapture(void) {
    g_bfpCapQType = -1;
    g_bfpCapNumGroups = 0;
    g_bfpCapGroupSize = 0;
    g_bfpCapMantissaBits = 0;
    memset(g_bfpCapExponents, 0, sizeof g_bfpCapExponents);
    memset(g_bfpCapCodes, 0, sizeof g_bfpCapCodes);
}

static opDescBfpCapture_t takeBfpCapture(void) {
    opDescBfpCapture_t c = {.qType = g_bfpCapQType,
                            .numGroups = g_bfpCapNumGroups,
                            .groupSize = g_bfpCapGroupSize,
                            .mantissaBits = g_bfpCapMantissaBits,
                            .rounding = g_bfpCapRounding};
    memcpy(c.exponents, g_bfpCapExponents, sizeof c.exponents);
    memcpy(c.codes, g_bfpCapCodes, sizeof c.codes);
    resetBfpCapture();
    return c;
}

static void assertBfpCapturesEqual(const opDescBfpCapture_t *a, const opDescBfpCapture_t *b) {
    TEST_ASSERT_EQUAL_INT(a->qType, b->qType);
    TEST_ASSERT_EQUAL_size_t(a->numGroups, b->numGroups);
    TEST_ASSERT_EQUAL_size_t(a->groupSize, b->groupSize);
    TEST_ASSERT_EQUAL_UINT8(a->mantissaBits, b->mantissaBits);
    TEST_ASSERT_EQUAL_INT(a->rounding, b->rounding);
    TEST_ASSERT_EQUAL_UINT8_ARRAY(a->exponents, b->exponents, 2);
    TEST_ASSERT_EQUAL_INT32_ARRAY(a->codes, b->codes, 8);
}

/* What captureTwoBfpOperandsKernel saw. */
typedef struct {
    size_t numGroups[2];
    uint8_t exponents[2][2];
    int32_t codes[2][8];
} opDescTwoBfpCapture_t;

static opDescTwoBfpCapture_t takeTwoBfpCapture(void) {
    opDescTwoBfpCapture_t c;
    memcpy(c.numGroups, g_bfpCap2NumGroups, sizeof c.numGroups);
    memcpy(c.exponents, g_bfpCap2Exponents, sizeof c.exponents);
    memcpy(c.codes, g_bfpCap2Codes, sizeof c.codes);
    memset(g_bfpCap2NumGroups, 0, sizeof g_bfpCap2NumGroups);
    memset(g_bfpCap2Exponents, 0, sizeof g_bfpCap2Exponents);
    memset(g_bfpCap2Codes, 0, sizeof g_bfpCap2Codes);
    return c;
}

static void assertTwoBfpCapturesEqual(const opDescTwoBfpCapture_t *a,
                                      const opDescTwoBfpCapture_t *b) {
    for (size_t k = 0; k < 2; k++) {
        TEST_ASSERT_EQUAL_size_t(a->numGroups[k], b->numGroups[k]);
        TEST_ASSERT_EQUAL_UINT8_ARRAY(a->exponents[k], b->exponents[k], 2);
        TEST_ASSERT_EQUAL_INT32_ARRAY(a->codes[k], b->codes[k], 8);
    }
}

/* A {2,4} BFP target at m = 6 on caller storage, all codes zero. */
static void opDescBfpTarget(tensor_t *t, shape_t *shape, quantization_t *q, bfpQConfig_t *qc,
                            uint8_t *exponents, uint8_t *data) {
    exponents[0] = 127;
    exponents[1] = 127;
    *qc = (bfpQConfig_t){.exponents = exponents,
                         .numGroups = 2,
                         .groupSize = 4,
                         .roundingMode = HALF_AWAY,
                         .mantissaBits = 6,
                         .exponentBits = 8};
    buildBfpTarget(t, data, shape, q, qc, kOpDescZero8, 8);
}

static void assertBfpTargetsEqual(const tensor_t *a, const tensor_t *b) {
    const bfpQConfig_t *qcA = a->quantization->qConfig;
    const bfpQConfig_t *qcB = b->quantization->qConfig;
    TEST_ASSERT_EQUAL_UINT8_ARRAY(qcA->exponents, qcB->exponents, qcA->numGroups);
    TEST_ASSERT_EQUAL_MEMORY(
        a->data, b->data,
        calcNumberOfBytesForData(a->quantization, qcA->numGroups * qcA->groupSize));
}

/* The FLOAT32 and SYM_INT32 arms under SR with a key: STAGE(0) (SYM arm), the identity
 * kernel and the OUT(0) requant into the SYM_INT32 target all see the bind's key and
 * rounding. */
void testExecuteOpDescTwinRunFloatAndSymArms(void) {
    const opDesc_t desc = {.name = "test op",
                           .arm = {[ARITH_FLOAT32] = {.fn = executeOpIdentityKernel},
                                   [ARITH_SYM_INT32] = {.fn = executeOpIdentityKernel}}};
    const rngKey_t key = rngKeyFromSeed(OPDESC_TEST_SEED);
    const arithmeticType_t types[2] = {ARITH_FLOAT32, ARITH_SYM_INT32};
    for (size_t t = 0; t < 2; t++) {
        const arithmetic_t arith = {.type = types[t], .roundingMode = SR_HALF_AWAY};
        tensor_t *in = buildFloat(8, kOpDescFloatB);
        tensor_t *viaDesc = buildSym(8, kOpDescZero8, 1.0f);
        tensor_t *viaSpec = buildSym(8, kOpDescZero8, 1.0f);

        executeOpDesc(
            &desc,
            &(opBind_t){
                .inputs = {in}, .nInputs = 1, .arithmetic = arith, .mode = OUT_WRITE, .key = &key},
            viaDesc);
        executeOp(&(opSpec_t){.kernel = executeOpIdentityKernel,
                              .inputs = (tensor_t *[]){in},
                              .nInputs = 1,
                              .arithmetic = arith,
                              .key = &key,
                              .mode = OUT_WRITE},
                  viaSpec);

        assertSymTargetsEqual(viaDesc, viaSpec);
        freeTensor(viaSpec);
        freeTensor(viaDesc);
        freeTensor(in);
    }
}

/* AT_ANCHOR: each FLOAT32 operand stages per tensor {1,0} at the anchor's widths; the
 * anchor's own grouped geometry is not used. SR draws come from STAGE(0) and STAGE(1). */
void testExecuteOpDescTwinRunStagesFloatOperandsAtTheAnchor(void) {
    const opDesc_t desc = {.name = "test op",
                           .arm = {[ARITH_BFP] = {.fn = captureTwoBfpOperandsKernel}},
                           .stage = OP_STAGE_AT_ANCHOR};
    const bfpQConfig_t anchor = {.exponents = NULL,
                                 .numGroups = 2,
                                 .groupSize = 4,
                                 .roundingMode = HALF_AWAY,
                                 .mantissaBits = 4,
                                 .exponentBits = 8};
    const bfpQConfig_t perTensor = {.exponents = NULL,
                                    .numGroups = 1,
                                    .groupSize = 0,
                                    .roundingMode = HALF_AWAY,
                                    .mantissaBits = 4,
                                    .exponentBits = 8};
    const rngKey_t key = rngKeyFromSeed(OPDESC_TEST_SEED);
    const arithmetic_t arith = {.type = ARITH_BFP, .roundingMode = SR_HALF_AWAY};
    tensor_t *a = buildFloat(8, kOpDescFloatA);
    tensor_t *b = buildFloat(8, kOpDescFloatB);
    tensor_t *viaDesc = buildFloat(8, (const float[8]){0});
    tensor_t *viaSpec = buildFloat(8, (const float[8]){0});

    takeTwoBfpCapture();
    executeOpDesc(&desc,
                  &(opBind_t){.inputs = {a, b},
                              .nInputs = 2,
                              .arithmetic = arith,
                              .mode = OUT_WRITE,
                              .bfpAnchor = &anchor,
                              .key = &key},
                  viaDesc);
    opDescTwoBfpCapture_t gotDesc = takeTwoBfpCapture();
    executeOp(&(opSpec_t){.kernel = captureTwoBfpOperandsKernel,
                          .inputs = (tensor_t *[]){a, b},
                          .nInputs = 2,
                          .arithmetic = arith,
                          .key = &key,
                          .mode = OUT_WRITE,
                          .bfpStage = {&perTensor, &perTensor}},
              viaSpec);
    opDescTwoBfpCapture_t gotSpec = takeTwoBfpCapture();

    TEST_ASSERT_EQUAL_size_t(1, gotDesc.numGroups[0]);
    TEST_ASSERT_EQUAL_size_t(1, gotDesc.numGroups[1]);
    assertTwoBfpCapturesEqual(&gotSpec, &gotDesc);
    assertFloatTargetsEqual(viaDesc, viaSpec);
    freeTensor(viaSpec);
    freeTensor(viaDesc);
    freeTensor(b);
    freeTensor(a);
}

/* ON_TARGET_GRID into a BFP target: the operand stages on the target's own grid, never on
 * the anchor (a valid but different per-tensor m = 4 grid here). */
void testExecuteOpDescTwinRunStagesOnTheBfpTargetGrid(void) {
    const opDesc_t desc = {.name = "test op",
                           .arm = {[ARITH_BFP] = {.fn = captureBfpOperandKernel}},
                           .stage = OP_STAGE_ON_TARGET_GRID};
    const bfpQConfig_t anchor = {.exponents = NULL,
                                 .numGroups = 1,
                                 .groupSize = 0,
                                 .roundingMode = HALF_AWAY,
                                 .mantissaBits = 4,
                                 .exponentBits = 8};
    const rngKey_t key = rngKeyFromSeed(OPDESC_TEST_SEED);
    const arithmetic_t arith = {.type = ARITH_BFP, .roundingMode = SR_HALF_AWAY};
    size_t dims[] = {8};
    size_t order[] = {0};
    shape_t shape = {.dimensions = dims, .numberOfDimensions = 1, .orderOfDimensions = order};
    tensor_t viaDesc, viaSpec;
    quantization_t qDesc, qSpec;
    bfpQConfig_t qcDesc, qcSpec;
    uint8_t eDesc[2], eSpec[2], dDesc[8], dSpec[8];
    opDescBfpTarget(&viaDesc, &shape, &qDesc, &qcDesc, eDesc, dDesc);
    opDescBfpTarget(&viaSpec, &shape, &qSpec, &qcSpec, eSpec, dSpec);
    tensor_t *in = buildFloat(8, kOpDescFloatA);

    resetBfpCapture();
    executeOpDesc(&desc,
                  &(opBind_t){.inputs = {in},
                              .nInputs = 1,
                              .arithmetic = arith,
                              .mode = OUT_WRITE,
                              .bfpAnchor = &anchor,
                              .key = &key},
                  &viaDesc);
    opDescBfpCapture_t gotDesc = takeBfpCapture();
    executeOp(&(opSpec_t){.kernel = captureBfpOperandKernel,
                          .inputs = (tensor_t *[]){in},
                          .nInputs = 1,
                          .arithmetic = arith,
                          .key = &key,
                          .mode = OUT_WRITE,
                          .bfpStage = {&qcSpec}},
              &viaSpec);
    opDescBfpCapture_t gotSpec = takeBfpCapture();

    TEST_ASSERT_EQUAL_size_t(2, gotDesc.numGroups);
    TEST_ASSERT_EQUAL_UINT8(6, gotDesc.mantissaBits);
    assertBfpCapturesEqual(&gotSpec, &gotDesc);
    assertBfpTargetsEqual(&viaDesc, &viaSpec);
    freeTensor(in);
}

/* ON_TARGET_GRID into a FLOAT32 target: the operand stages on the anchor verbatim, its
 * grouped {2,4} geometry included (unlike AT_ANCHOR's per-tensor {1,0}). */
void testExecuteOpDescTwinRunStagesOnTheAnchorGridForAFloatTarget(void) {
    const opDesc_t desc = {.name = "test op",
                           .arm = {[ARITH_BFP] = {.fn = captureBfpOperandKernel}},
                           .stage = OP_STAGE_ON_TARGET_GRID};
    const bfpQConfig_t anchor = {.exponents = NULL,
                                 .numGroups = 2,
                                 .groupSize = 4,
                                 .roundingMode = HALF_AWAY,
                                 .mantissaBits = 4,
                                 .exponentBits = 8};
    const rngKey_t key = rngKeyFromSeed(OPDESC_TEST_SEED);
    const arithmetic_t arith = {.type = ARITH_BFP, .roundingMode = SR_HALF_AWAY};
    tensor_t *in = buildFloat(8, kOpDescFloatB);
    tensor_t *viaDesc = buildFloat(8, (const float[8]){0});
    tensor_t *viaSpec = buildFloat(8, (const float[8]){0});

    resetBfpCapture();
    executeOpDesc(&desc,
                  &(opBind_t){.inputs = {in},
                              .nInputs = 1,
                              .arithmetic = arith,
                              .mode = OUT_WRITE,
                              .bfpAnchor = &anchor,
                              .key = &key},
                  viaDesc);
    opDescBfpCapture_t gotDesc = takeBfpCapture();
    executeOp(&(opSpec_t){.kernel = captureBfpOperandKernel,
                          .inputs = (tensor_t *[]){in},
                          .nInputs = 1,
                          .arithmetic = arith,
                          .key = &key,
                          .mode = OUT_WRITE,
                          .bfpStage = {&anchor}},
              viaSpec);
    opDescBfpCapture_t gotSpec = takeBfpCapture();

    TEST_ASSERT_EQUAL_size_t(2, gotDesc.numGroups);
    assertBfpCapturesEqual(&gotSpec, &gotDesc);
    assertFloatTargetsEqual(viaDesc, viaSpec);
    freeTensor(viaSpec);
    freeTensor(viaDesc);
    freeTensor(in);
}

static int g_opDescKernelRan; /* 1: the arm's fn, 2: its fnRawAcc */
static int g_opDescRawQType;

static void opDescRecordFnKernel(tensor_t **operands, size_t nOperands, tensor_t *rawOut,
                                 tensor_t *auxOut, const void *ctx, rngStream_t *rs) {
    g_opDescKernelRan = 1;
    g_opDescRawQType = (int)rawOut->quantization->type;
    captureBfpOperandKernel(operands, nOperands, rawOut, auxOut, ctx, rs);
}

static void opDescRecordRawAccKernel(tensor_t **operands, size_t nOperands, tensor_t *rawOut,
                                     tensor_t *auxOut, const void *ctx, rngStream_t *rs) {
    g_opDescKernelRan = 2;
    g_opDescRawQType = (int)rawOut->quantization->type;
    writeKnownRawKernel(operands, nOperands, rawOut, auxOut, ctx, rs);
}

/* withRawAcc false: a BFP grad arm that has no raw-ACC kernel (fnRawAcc NULL). */
static void opDescRunRawAccCase(tensor_t *target, outputMode_t mode, bool withRawAcc) {
    const opDesc_t desc = {
        .name = "test op",
        .arm = {[ARITH_BFP] = {.fn = opDescRecordFnKernel,
                               .fnRawAcc = withRawAcc ? opDescRecordRawAccKernel : NULL,
                               .rawOut = BFP_RAW_NONE}},
        .stage = OP_STAGE_AT_ANCHOR};
    const bfpQConfig_t anchor = {.exponents = NULL,
                                 .numGroups = 1,
                                 .groupSize = 0,
                                 .roundingMode = HALF_AWAY,
                                 .mantissaBits = 4,
                                 .exponentBits = 8};
    tensor_t *in = buildFloat(8, kOpDescFloatA);
    g_rawProbeMant = kAccRawMant;
    g_rawProbeE = kAccRawE;
    g_opDescKernelRan = 0;
    g_opDescRawQType = -1;
    executeOpDesc(&desc,
                  &(opBind_t){.inputs = {in},
                              .nInputs = 1,
                              .arithmetic = {.type = ARITH_BFP, .roundingMode = HALF_AWAY},
                              .mode = mode,
                              .bfpAnchor = &anchor},
                  target);
    freeTensor(in);
}

static void opDescRawAccLessArmIntoBfpGrad(void) {
    size_t dims[] = {ACC_RAW_N};
    size_t order[] = {0};
    shape_t shape = {.dimensions = dims, .numberOfDimensions = 1, .orderOfDimensions = order};
    uint8_t e[2];
    uint8_t data[ACC_RAW_N];
    bfpQConfig_t qc;
    quantization_t q;
    tensor_t grad;
    accRawGradTarget(&grad, &shape, &q, &qc, e, data, HALF_AWAY);
    opDescRunRawAccCase(&grad, OUT_ACC_DYNAMIC_RESCALE, false);
}

/* The raw-ACC kernel and its BFP_RAW_BACKWARD_ACC contract are chosen exactly for a BFP
 * target under DYNAMIC_RESCALE; the fixed grid and a FLOAT32 grad keep fn and the FLOAT32
 * raw, and so does an arm without a raw-ACC kernel (run through a fork first, so a NULL
 * kernel call fails by name). The BFP x DYNAMIC case runs first: a flipped predicate sends
 * the others into the funnel's ACC-contract exits. */
void testExecuteOpDescPicksRawAccKernelOnlyForBfpTargetUnderDynamicRescale(void) {
    size_t dims[] = {ACC_RAW_N};
    size_t order[] = {0};
    shape_t shape = {.dimensions = dims, .numberOfDimensions = 1, .orderOfDimensions = order};
    const outputMode_t modes[2] = {OUT_ACC_DYNAMIC_RESCALE, OUT_ACC_FIXED_SCALE};
    for (size_t m = 0; m < 2; m++) {
        uint8_t e[2];
        uint8_t data[ACC_RAW_N];
        bfpQConfig_t qc;
        quantization_t q;
        tensor_t grad;
        accRawGradTarget(&grad, &shape, &q, &qc, e, data, HALF_AWAY);
        opDescRunRawAccCase(&grad, modes[m], true);
        TEST_ASSERT_EQUAL_INT(m == 0 ? 2 : 1, g_opDescKernelRan);
        TEST_ASSERT_EQUAL_INT(m == 0 ? BFP_RAW : FLOAT32, g_opDescRawQType);
    }
    for (size_t m = 0; m < 2; m++) {
        tensor_t *grad = buildFloat(ACC_RAW_N, (const float[ACC_RAW_N]){0});
        opDescRunRawAccCase(grad, modes[m], true);
        TEST_ASSERT_EQUAL_INT(1, g_opDescKernelRan);
        TEST_ASSERT_EQUAL_INT(FLOAT32, g_opDescRawQType);
        freeTensor(grad);
    }
    ASSERT_EXITS_WITH(0, opDescRawAccLessArmIntoBfpGrad());
    opDescRawAccLessArmIntoBfpGrad();
    TEST_ASSERT_EQUAL_INT(1, g_opDescKernelRan);
    TEST_ASSERT_EQUAL_INT(FLOAT32, g_opDescRawQType);
}

/* The SYM arm's view of a GEMM-style weight at inputs[1]. */
static void opDescIdentityOfOperand1Kernel(tensor_t **operands, size_t nOperands, tensor_t *rawOut,
                                           tensor_t *auxOut, const void *ctx, rngStream_t *rs) {
    executeOpIdentityKernel(operands + 1, nOperands - 1, rawOut, auxOut, ctx, rs);
}

static void opDescCaptureGroupedOperand1Kernel(tensor_t **operands, size_t nOperands,
                                               tensor_t *rawOut, tensor_t *auxOut, const void *ctx,
                                               rngStream_t *rs) {
    captureGroupedOperandKernel(operands + 1, nOperands - 1, rawOut, auxOut, ctx, rs);
}

/* The GEMM arms declare position 2 statically; for an ungrouped SYM weight that runs exactly
 * like position 0, under both FLOAT32 and SYM_INT32. */
void testExecuteOpDescGroupedPositionIsInertForUngroupedOperand(void) {
    const opDesc_t desc = {
        .name = "test op",
        .arm = {[ARITH_FLOAT32] = {.fn = probeSum3Kernel, .groupedOperand = 2},
                [ARITH_SYM_INT32] = {.fn = opDescIdentityOfOperand1Kernel, .groupedOperand = 2}}};
    const arithmeticType_t types[2] = {ARITH_FLOAT32, ARITH_SYM_INT32};
    for (size_t t = 0; t < 2; t++) {
        const arithmetic_t arith = {.type = types[t], .roundingMode = HALF_AWAY};
        tensor_t *x = buildFloat(8, kOpDescFloatA);
        tensor_t *w = buildPackedSym(8, (const int32_t[8]){1, -2, 3, -4, 5, -6, 7, -8}, 6, 0.25f);
        tensor_t *viaDesc = types[t] == ARITH_FLOAT32 ? buildFloat(8, (const float[8]){0})
                                                      : buildSym(8, kOpDescZero8, 1.0f);
        tensor_t *viaSpec = types[t] == ARITH_FLOAT32 ? buildFloat(8, (const float[8]){0})
                                                      : buildSym(8, kOpDescZero8, 1.0f);

        executeOpDesc(
            &desc,
            &(opBind_t){.inputs = {x, w}, .nInputs = 2, .arithmetic = arith, .mode = OUT_WRITE},
            viaDesc);
        executeOp(&(opSpec_t){.kernel = desc.arm[types[t]].fn,
                              .inputs = (tensor_t *[]){x, w},
                              .nInputs = 2,
                              .arithmetic = arith,
                              .mode = OUT_WRITE,
                              .groupedSymOperandPos = 0},
                  viaSpec);

        if (types[t] == ARITH_FLOAT32) {
            assertFloatTargetsEqual(viaDesc, viaSpec);
        } else {
            assertSymTargetsEqual(viaDesc, viaSpec);
        }
        freeTensor(viaSpec);
        freeTensor(viaDesc);
        freeTensor(w);
        freeTensor(x);
    }
}

static const int32_t kOpDescGroupedCodes[8] = {1, -2, 3, -4, 5, -6, 7, -8};

static const opDesc_t opDescGroupedWeightOp = {
    .name = "test op",
    .arm = {[ARITH_FLOAT32] = {.fn = probeSum3Kernel, .groupedOperand = 2},
            [ARITH_SYM_INT32] = {.fn = opDescCaptureGroupedOperand1Kernel, .groupedOperand = 2}}};

/* One run of the grouped-weight op through executeOpDesc; the funnel exits if the resolved
 * position does not declare inputs[1]. */
static void opDescGroupedWeightRun(arithmeticType_t type, tensor_t *target) {
    tensor_t *x = buildFloat(8, kOpDescFloatA);
    tensor_t *w = buildPackedSymGrouped(8, kOpDescGroupedCodes, 6, 2, 4, (float[]){0.1f, 0.2f});
    executeOpDesc(&opDescGroupedWeightOp,
                  &(opBind_t){.inputs = {x, w},
                              .nInputs = 2,
                              .arithmetic = {.type = type, .roundingMode = HALF_AWAY},
                              .mode = OUT_WRITE},
                  target);
    freeTensor(w);
    freeTensor(x);
}

static void opDescGroupedWeightRunsBody(arithmeticType_t type) {
    tensor_t *target = buildFloat(8, (const float[8]){0});
    opDescGroupedWeightRun(type, target);
    freeTensor(target);
}

/* A grouped SYM weight at inputs[1] runs under the static position 2 on both arms: the
 * FLOAT32 arm dequantizes it per group, the SYM_INT32 kernel receives the unpacked codes
 * with the poisoned scale 1 and the weight's qBits, as through the hand spec. */
void testExecuteOpDescTwinRunGroupedSymWeight(void) {
    ASSERT_EXITS_WITH(0, opDescGroupedWeightRunsBody(ARITH_FLOAT32));
    ASSERT_EXITS_WITH(0, opDescGroupedWeightRunsBody(ARITH_SYM_INT32));

    tensor_t *x = buildFloat(8, kOpDescFloatA);
    tensor_t *w = buildPackedSymGrouped(8, kOpDescGroupedCodes, 6, 2, 4, (float[]){0.1f, 0.2f});
    const arithmetic_t floatArith = {.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY};
    tensor_t *floatDesc = buildFloat(8, (const float[8]){0});
    tensor_t *floatSpec = buildFloat(8, (const float[8]){0});
    opDescGroupedWeightRun(ARITH_FLOAT32, floatDesc);
    executeOp(&(opSpec_t){.kernel = probeSum3Kernel,
                          .inputs = (tensor_t *[]){x, w},
                          .nInputs = 2,
                          .arithmetic = floatArith,
                          .mode = OUT_WRITE,
                          .groupedSymOperandPos = 2},
              floatSpec);
    assertFloatTargetsEqual(floatDesc, floatSpec);

    const arithmetic_t symArith = {.type = ARITH_SYM_INT32, .roundingMode = HALF_AWAY};
    tensor_t *symDesc = buildSym(8, kOpDescZero8, 1.0f);
    tensor_t *symSpec = buildSym(8, kOpDescZero8, 1.0f);
    memset(g_capturedGroupedMantissas, 0, sizeof g_capturedGroupedMantissas);
    g_capturedGroupedQMaxBits = 0;
    opDescGroupedWeightRun(ARITH_SYM_INT32, symDesc);
    int32_t descMant[8];
    memcpy(descMant, g_capturedGroupedMantissas, sizeof descMant);
    float descScale = g_capturedGroupedScale;
    uint8_t descQMaxBits = g_capturedGroupedQMaxBits;
    executeOp(&(opSpec_t){.kernel = opDescCaptureGroupedOperand1Kernel,
                          .inputs = (tensor_t *[]){x, w},
                          .nInputs = 2,
                          .arithmetic = symArith,
                          .mode = OUT_WRITE,
                          .groupedSymOperandPos = 2},
              symSpec);

    TEST_ASSERT_EQUAL_INT32_ARRAY(kOpDescGroupedCodes, descMant, 8);
    TEST_ASSERT_EQUAL_FLOAT(1.0f, descScale);
    TEST_ASSERT_EQUAL_UINT8(6, descQMaxBits);
    TEST_ASSERT_EQUAL_INT32_ARRAY(g_capturedGroupedMantissas, descMant, 8);
    assertSymTargetsEqual(symDesc, symSpec);
    freeTensor(symSpec);
    freeTensor(symDesc);
    freeTensor(floatSpec);
    freeTensor(floatDesc);
    freeTensor(w);
    freeTensor(x);
}

/* ON_TARGET_GRID into a BFP target with no anchor: legal, the target grid is the source. */
static void opDescNullAnchorTargetGridRun(tensor_t *in, tensor_t *target) {
    const opDesc_t desc = {.name = "test op",
                           .arm = {[ARITH_BFP] = {.fn = captureBfpOperandKernel}},
                           .stage = OP_STAGE_ON_TARGET_GRID};
    executeOpDesc(&desc,
                  &(opBind_t){.inputs = {in},
                              .nInputs = 1,
                              .arithmetic = {.type = ARITH_BFP, .roundingMode = HALF_AWAY},
                              .mode = OUT_WRITE,
                              .bfpAnchor = NULL},
                  target);
}

static void opDescNullAnchorTargetGridBody(void) {
    size_t dims[] = {8};
    size_t order[] = {0};
    shape_t shape = {.dimensions = dims, .numberOfDimensions = 1, .orderOfDimensions = order};
    tensor_t target;
    quantization_t q;
    bfpQConfig_t qc;
    uint8_t e[2], d[8];
    opDescBfpTarget(&target, &shape, &q, &qc, e, d);
    tensor_t *in = buildFloat(8, kOpDescFloatA);
    opDescNullAnchorTargetGridRun(in, &target);
    freeTensor(in);
}

/* A NULL anchor adds no exit: AT_ANCHOR with BFP-stored operands only stages nothing, and
 * ON_TARGET_GRID into a BFP target stages on the target grid. Both match the hand spec. */
void testExecuteOpDescNullAnchorAddsNoExit(void) {
    ASSERT_EXITS_WITH(0, opDescNullAnchorTargetGridBody());

    size_t dims[] = {8};
    size_t order[] = {0};
    shape_t shape = {.dimensions = dims, .numberOfDimensions = 1, .orderOfDimensions = order};
    const arithmetic_t arith = {.type = ARITH_BFP, .roundingMode = HALF_AWAY};

    uint8_t eA[1] = {128}, eB[2] = {126, 129}, dA[8], dB[8];
    bfpQConfig_t qcA = {.exponents = eA,
                        .numGroups = 1,
                        .groupSize = 0,
                        .roundingMode = HALF_AWAY,
                        .mantissaBits = 4,
                        .exponentBits = 8};
    bfpQConfig_t qcB = {.exponents = eB,
                        .numGroups = 2,
                        .groupSize = 4,
                        .roundingMode = HALF_AWAY,
                        .mantissaBits = 4,
                        .exponentBits = 8};
    quantization_t qA, qB;
    tensor_t a, b;
    buildBfpTarget(&a, dA, &shape, &qA, &qcA, (const int32_t[8]){7, -1, 0, 3, -8, 2, 5, -4}, 8);
    buildBfpTarget(&b, dB, &shape, &qB, &qcB, (const int32_t[8]){-3, 6, 1, -7, 4, 0, -2, 7}, 8);
    const opDesc_t atAnchor = {.name = "test op",
                               .arm = {[ARITH_BFP] = {.fn = captureTwoBfpOperandsKernel}},
                               .stage = OP_STAGE_AT_ANCHOR};
    tensor_t *outDesc = buildFloat(8, (const float[8]){0});
    tensor_t *outSpec = buildFloat(8, (const float[8]){0});
    takeTwoBfpCapture();
    executeOpDesc(&atAnchor,
                  &(opBind_t){.inputs = {&a, &b},
                              .nInputs = 2,
                              .arithmetic = arith,
                              .mode = OUT_WRITE,
                              .bfpAnchor = NULL},
                  outDesc);
    opDescTwoBfpCapture_t gotDesc = takeTwoBfpCapture();
    executeOp(&(opSpec_t){.kernel = captureTwoBfpOperandsKernel,
                          .inputs = (tensor_t *[]){&a, &b},
                          .nInputs = 2,
                          .arithmetic = arith,
                          .mode = OUT_WRITE},
              outSpec);
    opDescTwoBfpCapture_t gotSpec = takeTwoBfpCapture();
    assertTwoBfpCapturesEqual(&gotSpec, &gotDesc);
    assertFloatTargetsEqual(outDesc, outSpec);
    freeTensor(outSpec);
    freeTensor(outDesc);

    tensor_t gridDesc, gridSpec;
    quantization_t qDesc, qSpec;
    bfpQConfig_t qcDesc, qcSpec;
    uint8_t eDesc[2], eSpec[2], dDesc[8], dSpec[8];
    opDescBfpTarget(&gridDesc, &shape, &qDesc, &qcDesc, eDesc, dDesc);
    opDescBfpTarget(&gridSpec, &shape, &qSpec, &qcSpec, eSpec, dSpec);
    tensor_t *in = buildFloat(8, kOpDescFloatA);
    resetBfpCapture();
    opDescNullAnchorTargetGridRun(in, &gridDesc);
    opDescBfpCapture_t gridGotDesc = takeBfpCapture();
    executeOp(&(opSpec_t){.kernel = captureBfpOperandKernel,
                          .inputs = (tensor_t *[]){in},
                          .nInputs = 1,
                          .arithmetic = arith,
                          .mode = OUT_WRITE,
                          .bfpStage = {&qcSpec}},
              &gridSpec);
    opDescBfpCapture_t gridGotSpec = takeBfpCapture();
    assertBfpCapturesEqual(&gridGotSpec, &gridGotDesc);
    assertBfpTargetsEqual(&gridDesc, &gridSpec);
    freeTensor(in);
}

typedef enum {
    OPDESC_PASS_CTX,
    OPDESC_PASS_AUX,
    OPDESC_PASS_IN_PLACE,
    OPDESC_PASS_RAW_OUT
} opDescPassField_t;

typedef struct {
    float out[2];
    int32_t aux[2];
    float auxScale;
    bool aliased;
    float inPlace2;
    int rawQType;
    size_t rawNumGroups;
} opDescPassResult_t;

/* One op whose effect shows whether resolveOp carried one field over: the bind's ctx and
 * auxOut, the descriptor's writesInPlaceSafe, the arm's rawOut contract. */
static void opDescPassThroughRun(opDescPassField_t field, opDescPassResult_t *r) {
    static const testCtx_t ctx = {.addend = 10.0f};
    static const bfpQConfig_t anchor = {.numGroups = 1, .mantissaBits = 4, .exponentBits = 8};
    const opDesc_t desc = {
        .name = "test op",
        .arm = {[ARITH_FLOAT32] = {.fn = field == OPDESC_PASS_CTX   ? kernelAddsCtx
                                         : field == OPDESC_PASS_AUX ? kernelWritesAuxVerbatim
                                                                    : probeAddOneKernel},
                [ARITH_BFP] = {.fn = writeKnownRawKernel, .rawOut = BFP_RAW_BACKWARD_DX}},
        .writesInPlaceSafe = field == OPDESC_PASS_IN_PLACE};
    size_t dims[] = {8};
    size_t order[] = {0};
    shape_t shape = {.dimensions = dims, .numberOfDimensions = 1, .orderOfDimensions = order};
    tensor_t bfpTarget;
    quantization_t q;
    bfpQConfig_t qc;
    uint8_t e[2], d[8];
    opDescBfpTarget(&bfpTarget, &shape, &q, &qc, e, d);
    tensor_t *in = field == OPDESC_PASS_RAW_OUT
                       ? buildFloat(8, kOpDescFloatA)
                       : buildFloat(4, (const float[4]){1.f, -2.f, 3.f, 4.f});
    tensor_t *floatOut = buildFloat(4, (const float[4]){0});
    tensor_t *aux = buildSym(4, (const int32_t[4]){0}, 1.0f);
    tensor_t *target = field == OPDESC_PASS_RAW_OUT    ? &bfpTarget
                       : field == OPDESC_PASS_IN_PLACE ? in
                                                       : floatOut;
    g_rawProbeMant = (const int32_t[8]){60, 24, -24, 8, 3, -1, 2, 0};
    g_rawProbeE = (const int16_t[2]){0, 0};
    g_rawCapQType = -1;
    g_rawCapNumGroups = 0;
    g_probeRawOutData = NULL;
    executeOpDesc(
        &desc,
        &(opBind_t){
            .inputs = {in},
            .nInputs = 1,
            .arithmetic = {field == OPDESC_PASS_RAW_OUT ? ARITH_BFP : ARITH_FLOAT32, HALF_AWAY},
            .mode = OUT_WRITE,
            .bfpAnchor = &anchor,
            .ctx = &ctx,
            .auxOut = field == OPDESC_PASS_AUX ? aux : NULL},
        target);
    memcpy(r->out, floatOut->data, sizeof r->out);
    memcpy(r->aux, aux->data, sizeof r->aux);
    r->auxScale = odtScaleToFloat(((symInt32QConfig_t *)aux->quantization->qConfig)->scale);
    r->aliased = g_probeRawOutData == in->data;
    r->inPlace2 = ((float *)in->data)[2];
    r->rawQType = g_rawCapQType;
    r->rawNumGroups = g_rawCapNumGroups;
    freeTensor(aux);
    freeTensor(floatOut);
    freeTensor(in);
}

static void opDescPassThroughBody(opDescPassField_t field) {
    opDescPassResult_t r;
    opDescPassThroughRun(field, &r);
}

/* The fields no staging or kernel choice depends on still reach executeOp: ctx and auxOut
 * from the bind, writesInPlaceSafe from the descriptor, the arm's rawOut contract. Each run
 * first goes through a fork, so a dropped pointer fails by name rather than crashing. */
void testExecuteOpDescPassesBindAndArmFieldsThrough(void) {
    for (int f = OPDESC_PASS_CTX; f <= OPDESC_PASS_RAW_OUT; f++) {
        ASSERT_EXITS_WITH(0, opDescPassThroughBody((opDescPassField_t)f));
    }
    opDescPassResult_t r;
    opDescPassThroughRun(OPDESC_PASS_CTX, &r);
    TEST_ASSERT_EQUAL_FLOAT(11.0f, r.out[0]);
    TEST_ASSERT_EQUAL_FLOAT(8.0f, r.out[1]);

    opDescPassThroughRun(OPDESC_PASS_AUX, &r);
    TEST_ASSERT_EQUAL_INT32(7, r.aux[0]);
    TEST_ASSERT_EQUAL_INT32(8, r.aux[1]);
    TEST_ASSERT_EQUAL_FLOAT(AUX_SENTINEL_SCALE, r.auxScale);

    opDescPassThroughRun(OPDESC_PASS_IN_PLACE, &r);
    TEST_ASSERT_TRUE_MESSAGE(r.aliased, "writesInPlaceSafe lets a self-target write in place");
    TEST_ASSERT_EQUAL_FLOAT(4.0f, r.inPlace2);

    opDescPassThroughRun(OPDESC_PASS_RAW_OUT, &r);
    TEST_ASSERT_EQUAL_INT(BFP_RAW, r.rawQType);
    TEST_ASSERT_EQUAL_size_t(2, r.rawNumGroups);
}

static void opDescMissingArmBody(arithmeticType_t type) {
    const opDesc_t desc = {.name = "test op",
                           .arm = {[ARITH_FLOAT32] = {.fn = executeOpIdentityKernel}}};
    tensor_t *in = buildFloat(2, (const float[2]){1.f, 2.f});
    tensor_t *out = buildFloat(2, (const float[2]){0});
    executeOpDesc(&desc,
                  &(opBind_t){.inputs = {in},
                              .nInputs = 1,
                              .arithmetic = {.type = type, .roundingMode = HALF_AWAY},
                              .mode = OUT_WRITE},
                  out);
}

/* The one check for a scheme an op does not implement: a NULL arm or an out-of-range scheme
 * exits naming the op and the scheme. */
void testExecuteOpDescMissingArmExitsNamingOpAndScheme(void) {
    ASSERT_EXITS_WITH_OUTPUT(1, "test op: arithmetic ARITH_SYM_INT32 not implemented by this op",
                             opDescMissingArmBody(ARITH_SYM_INT32));
    ASSERT_EXITS_WITH_OUTPUT(1, "test op: arithmetic ARITH_BFP not implemented by this op",
                             opDescMissingArmBody(ARITH_BFP));
    ASSERT_EXITS_WITH_OUTPUT(1, "test op: arithmetic 3 not implemented by this op",
                             opDescMissingArmBody((arithmeticType_t)3));
}

/* The shared accumulate descriptor runs the hand-built FLOAT32 identity accumulate. */
void testExecuteOpAccumulateOpMatchesTheIdentityAccumulate(void) {
    tensor_t *src = buildFloat(4, (const float[4]){0.5f, -1.25f, 3.f, 0.125f});
    tensor_t *viaDesc = buildFloat(4, (const float[4]){1.f, 2.f, -3.f, 0.25f});
    tensor_t *viaSpec = buildFloat(4, (const float[4]){1.f, 2.f, -3.f, 0.25f});

    executeOpDesc(&executeOpAccumulateOp,
                  &(opBind_t){.inputs = {src},
                              .nInputs = 1,
                              .arithmetic = {ARITH_FLOAT32, HALF_AWAY},
                              .mode = OUT_ACC_DYNAMIC_RESCALE},
                  viaDesc);
    executeOp(&(opSpec_t){.kernel = executeOpIdentityKernel,
                          .inputs = (tensor_t *[]){src},
                          .nInputs = 1,
                          .arithmetic = {ARITH_FLOAT32, HALF_AWAY},
                          .mode = OUT_ACC_DYNAMIC_RESCALE},
              viaSpec);

    assertFloatTargetsEqual(viaDesc, viaSpec);
    TEST_ASSERT_EQUAL_FLOAT(1.5f, ((float *)viaDesc->data)[0]);
    freeTensor(viaSpec);
    freeTensor(viaDesc);
    freeTensor(src);
}

/* ---- the caller's scratch region ------------------------------------------ */

/* One case per staging class the funnel has. Odd lengths make every 4 B/elem
 * row round up, so a missed or doubled rounding shows in the literal sizes. */
typedef enum scClass {
    SC_PACKED_SYM,         /* two packed SYM8 operands under SYM_INT32, OUT_WRITE into SYM8 */
    SC_BFP_DX,             /* FLOAT32 staged to grouped BFP, BACKWARD_DX raw into a grouped wire */
    SC_FLOAT_ACC,          /* FLOAT32 ACC into a FLOAT32 grad: only the raw is staged */
    SC_FLOAT_INTO_SYM_ACC, /* FLOAT32 raw ACC into SYM_INT32: the incSym + addSym takes */
    SC_PACKED_SYM_SR,      /* SC_PACKED_SYM under SR with a key */
    SC_CLASSES
} scClass_t;

static const char *const scClassName[SC_CLASSES] = {"packed SYM", "BFP dx", "FLOAT32 ACC",
                                                    "FLOAT32 into SYM_INT32 ACC", "packed SYM SR"};

#define SC_N 39u
#define SC_GROUP 13u

/* At n = 39 a 4 B/elem row is 156 B, rounded to 160 B:
 *   packed SYM:  two operand rows + raw                              = 3 * 160
 *   BFP dx:      operand row + 3 stage exps (8) + 3 raw exps (8) + raw = 160 + 8 + 8 + 160
 *   FLOAT32 ACC: raw                                                  = 160
 *   into SYM:    raw + incSym row + addSym's two rows                 = 4 * 160 */
static const size_t scExpectedBytes[SC_CLASSES] = {480u, 336u, 160u, 640u, 480u};

_Alignas(ODT_SCRATCH_ALIGN) static uint8_t g_scRegion[320u << 10];

typedef struct scCase {
    tensor_t *in[2];
    tensor_t *target;
    bfpQConfig_t stage;
    rngKey_t key;
    opSpec_t spec;
} scCase_t;

static tensor_t *scTensor(size_t n, quantization_t *q, uint32_t seed) {
    size_t *dims = reserveMemory(sizeof(size_t));
    dims[0] = n;
    size_t *order = reserveMemory(sizeof(size_t));
    setOrderOfDimsForNewTensor(1, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, dims, 1, order);
    tensor_t *t = initTensor(shape, q, NULL);
    float *values = reserveMemory(n * sizeof(float));
    uint32_t r = seed;
    for (size_t i = 0; i < n; i++) {
        r = r * 1664525u + 1013904223u;
        values[i] = ((float)(r >> 8) / (float)(1u << 24)) * 2.f - 1.f;
    }
    tensorFillFromFloatBuffer(t, values, n);
    freeReservedMemory(values);
    return t;
}

/* Elementwise and deterministic in every raw format the classes produce. */
static void scKernel(tensor_t **ops, size_t nOps, tensor_t *rawOut, tensor_t *auxOut,
                     const void *ctx, rngStream_t *rs) {
    (void)nOps;
    (void)auxOut;
    (void)ctx;
    (void)rs;
    size_t n = calcNumberOfElementsByTensor(rawOut);
    switch (rawOut->quantization->type) {
    case FLOAT32: {
        const float *a = (const float *)ops[0]->data;
        float *o = (float *)rawOut->data;
        for (size_t i = 0; i < n; i++) {
            o[i] = 0.5f * a[i] + 0.25f;
        }
        break;
    }
    case SYM_INT32: {
        const int32_t *a = (const int32_t *)ops[0]->data;
        const int32_t *b = (const int32_t *)ops[1]->data;
        int32_t *o = (int32_t *)rawOut->data;
        for (size_t i = 0; i < n; i++) {
            o[i] = a[i] - 2 * b[i];
        }
        symInt32QConfig_t *aQC = ops[0]->quantization->qConfig;
        storeCanonScale(&((symInt32QConfig_t *)rawOut->quantization->qConfig)->scale,
                        loadCanonScale(&aQC->scale));
        break;
    }
    case BFP_RAW: {
        const int32_t *a = (const int32_t *)ops[0]->data;
        int32_t *o = (int32_t *)rawOut->data;
        for (size_t i = 0; i < n; i++) {
            o[i] = 3 * a[i];
        }
        bfpRawQConfig_t *qc = rawOut->quantization->qConfig;
        for (size_t g = 0; g < qc->numGroups; g++) {
            qc->exponents[g] = (int16_t)(-6 - (int)(g % 3));
        }
        break;
    }
    default:
        TEST_FAIL_MESSAGE("scKernel: unexpected raw dtype");
    }
}

/* Builds the case in place: spec points into *c. */
static void scBuild(scCase_t *c, scClass_t cls, size_t n, size_t groupSize) {
    memset(c, 0, sizeof *c);
    c->spec.kernel = scKernel;
    c->spec.inputs = c->in;
    switch (cls) {
    case SC_PACKED_SYM:
    case SC_PACKED_SYM_SR: {
        roundingMode_t rm = cls == SC_PACKED_SYM_SR ? SR_HALF_AWAY : HALF_AWAY;
        c->in[0] = scTensor(n, quantizationInitSym(8, HALF_AWAY), 1u);
        c->in[1] = scTensor(n, quantizationInitSym(8, HALF_AWAY), 2u);
        c->target = scTensor(n, quantizationInitSym(8, HALF_AWAY), 3u);
        c->spec.nInputs = 2;
        c->spec.arithmetic = (arithmetic_t){.type = ARITH_SYM_INT32, .roundingMode = rm};
        c->spec.mode = OUT_WRITE;
        if (cls == SC_PACKED_SYM_SR) {
            c->key = rngKeyFromSeed(5u);
            c->spec.key = &c->key;
        }
        break;
    }
    case SC_BFP_DX:
        c->in[0] = scTensor(n, quantizationInitFloat(), 4u);
        c->target =
            scTensor(n, quantizationInitBfpGrouped(8, 8, HALF_AWAY, n / groupSize, groupSize), 5u);
        c->stage = (bfpQConfig_t){.exponents = NULL,
                                  .numGroups = n / groupSize,
                                  .groupSize = groupSize,
                                  .roundingMode = HALF_AWAY,
                                  .mantissaBits = 8,
                                  .exponentBits = 8};
        c->spec.nInputs = 1;
        c->spec.arithmetic = (arithmetic_t){.type = ARITH_BFP, .roundingMode = HALF_AWAY};
        c->spec.mode = OUT_WRITE;
        c->spec.bfpStage[0] = &c->stage;
        c->spec.bfpRawOut = BFP_RAW_BACKWARD_DX;
        break;
    case SC_FLOAT_ACC:
    case SC_FLOAT_INTO_SYM_ACC:
        c->in[0] = scTensor(n, quantizationInitFloat(), 6u);
        c->target = scTensor(
            n, cls == SC_FLOAT_ACC ? quantizationInitFloat() : quantizationInitSymInt32(HALF_AWAY),
            7u);
        c->spec.nInputs = 1;
        c->spec.arithmetic = (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY};
        c->spec.mode = OUT_ACC_DYNAMIC_RESCALE;
        break;
    default:
        TEST_FAIL_MESSAGE("scBuild: unknown class");
    }
}

static void scFree(scCase_t *c) {
    for (size_t i = 0; i < c->spec.nInputs; i++) {
        freeTensor(c->in[i]);
    }
    freeTensor(c->target);
}

static void scAssertSameTarget(tensor_t *expected, tensor_t *actual, const char *what) {
    size_t n = calcNumberOfElementsByTensor(expected);
    TEST_ASSERT_EQUAL_MEMORY_MESSAGE(expected->data, actual->data,
                                     calcNumberOfBytesForData(expected->quantization, n), what);
    switch (expected->quantization->type) {
    case SYM: {
        symQConfig_t *e = expected->quantization->qConfig;
        symQConfig_t *a = actual->quantization->qConfig;
        TEST_ASSERT_EQUAL_MEMORY_MESSAGE(e->scales, a->scales, e->numGroups * sizeof *e->scales,
                                         what);
        break;
    }
    case SYM_INT32: {
        symInt32QConfig_t *e = expected->quantization->qConfig;
        symInt32QConfig_t *a = actual->quantization->qConfig;
        TEST_ASSERT_EQUAL_MEMORY_MESSAGE(&e->scale, &a->scale, sizeof e->scale, what);
        break;
    }
    case BFP: {
        bfpQConfig_t *e = expected->quantization->qConfig;
        bfpQConfig_t *a = actual->quantization->qConfig;
        TEST_ASSERT_EQUAL_MEMORY_MESSAGE(e->exponents, a->exponents, e->numGroups, what);
        break;
    }
    default:
        break;
    }
}

/* The region only moves where the bytes live: every staging class gives the
 * stack run's bytes, takes exactly what it planned and gives all of it back. */
void testScratchRunIsBitIdenticalToStackRunForEveryStagingClass(void) {
    for (int cls = 0; cls < SC_CLASSES; cls++) {
        scCase_t onStack;
        scCase_t inRegion;
        scBuild(&onStack, (scClass_t)cls, SC_N, SC_GROUP);
        scBuild(&inRegion, (scClass_t)cls, SC_N, SC_GROUP);
        size_t planned = executeOpScratchBytes(&inRegion.spec, inRegion.target);
        TEST_ASSERT_EQUAL_size_t_MESSAGE(scExpectedBytes[cls], planned, scClassName[cls]);

        odtScratch_t s;
        odtScratchInit(&s, g_scRegion, planned);
        inRegion.spec.scratch = &s;
        executeOp(&onStack.spec, onStack.target);
        executeOp(&inRegion.spec, inRegion.target);

        scAssertSameTarget(onStack.target, inRegion.target, scClassName[cls]);
        TEST_ASSERT_EQUAL_size_t_MESSAGE(planned, s.peak, scClassName[cls]);
        TEST_ASSERT_EQUAL_size_t_MESSAGE(0, s.top, scClassName[cls]);
        scFree(&onStack);
        scFree(&inRegion);
        odtScratchDeinit(&s);
    }
}

/* Runs on measurePeakStackBytes's thread: no Unity assert may fire here. */
static void scRunOnce(void *arg) {
    scCase_t *c = arg;
    executeOp(&c->spec, c->target);
}

/* With a region no staging buffer is left on the stack: the funnel's frame does
 * not grow with the operand length. */
void testExecuteOpStackDoesNotGrowWithLengthUnderARegion(void) {
    const size_t lengths[2] = {64u, 16384u};
    size_t peak[SC_CLASSES][2];
    for (int cls = 0; cls < SC_CLASSES; cls++) {
        for (size_t k = 0; k < 2; k++) {
            scCase_t c;
            scBuild(&c, (scClass_t)cls, lengths[k], 16u);
            odtScratch_t s;
            odtScratchInit(&s, g_scRegion, sizeof g_scRegion);
            c.spec.scratch = &s;
            peak[cls][k] = measurePeakStackBytes(scRunOnce, &c, 1u << 20);
            TEST_ASSERT_EQUAL_size_t_MESSAGE(0, s.top, scClassName[cls]);
            scFree(&c);
            odtScratchDeinit(&s);
        }
    }
    ODT_SKIP_STACK_GROWTH_UNDER_ASAN();
    for (int cls = 0; cls < SC_CLASSES; cls++) {
        TEST_ASSERT_INT_WITHIN_MESSAGE(64, 0, (int)peak[cls][1] - (int)peak[cls][0],
                                       scClassName[cls]);
    }
}

/* The common FLOAT32 forward writes straight into its target: it plans nothing
 * and runs on an empty region. */
void testExecuteOpScratchBytesIsZeroForAnAliasedFloatWrite(void) {
    tensor_t *in = buildFloat(4, (float[]){1, 2, 3, 4});
    tensor_t *out = buildFloat(4, (float[]){0, 0, 0, 0});
    odtScratch_t s;
    odtScratchInit(&s, NULL, 0);
    opSpec_t spec = {.kernel = probeAddOneKernel,
                     .inputs = (tensor_t *[]){in},
                     .nInputs = 1,
                     .arithmetic = {.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY},
                     .mode = OUT_WRITE,
                     .scratch = &s};
    size_t planned = executeOpScratchBytes(&spec, out);
    executeOp(&spec, out);
    float o1 = ((float *)out->data)[1];
    freeTensor(in);
    freeTensor(out);
    TEST_ASSERT_EQUAL_size_t(0, planned);
    TEST_ASSERT_EQUAL_size_t(0, s.peak);
    TEST_ASSERT_EQUAL_FLOAT(3.0f, o1);
}

/* A planner sizes ops on headers whose data is not placed yet (NULL). A
 * self-target still stages its raw, so the size must not hinge on the data
 * pointer: the same tensor_t is the alias, NULL == NULL is not. */
void testExecuteOpScratchBytesCountsASelfTargetRaw(void) {
    tensor_t *t = buildFloat(4, (float[]){1, 2, 3, 4});
    tensor_t header = *t;
    header.data = NULL;
    size_t planned = executeOpScratchBytes(
        &(opSpec_t){.kernel = probeAddOneKernel,
                    .inputs = (tensor_t *[]){&header},
                    .nInputs = 1,
                    .arithmetic = {.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY},
                    .mode = OUT_WRITE},
        &header);

    _Alignas(ODT_SCRATCH_ALIGN) uint8_t buf[16];
    odtScratch_t s;
    odtScratchInit(&s, buf, sizeof buf);
    executeOp(&(opSpec_t){.kernel = probeAddOneKernel,
                          .inputs = (tensor_t *[]){t},
                          .nInputs = 1,
                          .arithmetic = {.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY},
                          .mode = OUT_WRITE,
                          .scratch = &s},
              t);
    float v2 = ((float *)t->data)[2];
    freeTensor(t);
    TEST_ASSERT_EQUAL_size_t(16, planned);
    TEST_ASSERT_EQUAL_size_t(planned, s.peak);
    TEST_ASSERT_EQUAL_FLOAT(4.0f, v2);
}

#define SC_KERNEL_RAN_EXIT 2

static void scKernelExits(tensor_t **ops, size_t nOps, tensor_t *rawOut, tensor_t *auxOut,
                          const void *ctx, rngStream_t *rs) {
    (void)ops;
    (void)nOps;
    (void)rawOut;
    (void)auxOut;
    (void)ctx;
    (void)rs;
    _exit(SC_KERNEL_RAN_EXIT);
}

static void scTooSmallBody(void) {
    scCase_t c;
    scBuild(&c, SC_PACKED_SYM, SC_N, SC_GROUP);
    c.spec.kernel = scKernelExits;
    odtScratch_t s;
    odtScratchInit(&s, g_scRegion, scExpectedBytes[SC_PACKED_SYM] - ODT_SCRATCH_ALIGN);
    c.spec.scratch = &s;
    executeOp(&c.spec, c.target);
}

/* A region one granule short dies naming the op, before the kernel runs (the
 * kernel would exit 2). */
void testScratchTooSmallExitsBeforeTheKernel(void) {
    ASSERT_EXITS_WITH_OUTPUT(1, "executeOp: scratch take", scTooSmallBody());
}

/* The class as a descriptor op: the one arm of the case's arithmetic, staged on the target grid
 * (for the BFP dx class the target's geometry is the hand-built stage template). */
static void scDescOf(const scCase_t *c, opDesc_t *desc, opBind_t *bind) {
    memset(desc, 0, sizeof *desc);
    desc->name = "scratch class op";
    desc->arm[c->spec.arithmetic.type] = (opArm_t){.fn = scKernel, .rawOut = c->spec.bfpRawOut};
    desc->stage = OP_STAGE_ON_TARGET_GRID;
    memset(bind, 0, sizeof *bind);
    for (size_t i = 0; i < c->spec.nInputs; i++) {
        bind->inputs[i] = c->in[i];
    }
    bind->nInputs = (uint8_t)c->spec.nInputs;
    bind->arithmetic = c->spec.arithmetic;
    bind->mode = c->spec.mode;
    bind->key = c->spec.key;
}

/* The bind carries the region into the op: every staging class run through executeOpDesc on a
 * region of exactly its size gives the stack run's bytes and gives all of it back. */
void testExecuteOpDescScratchRunIsBitIdenticalToStackRun(void) {
    for (int cls = 0; cls < SC_CLASSES; cls++) {
        scCase_t onStack;
        scCase_t inRegion;
        scBuild(&onStack, (scClass_t)cls, SC_N, SC_GROUP);
        scBuild(&inRegion, (scClass_t)cls, SC_N, SC_GROUP);
        opDesc_t desc;
        opBind_t stackBind;
        opBind_t regionBind;
        scDescOf(&onStack, &desc, &stackBind);
        scDescOf(&inRegion, &desc, &regionBind);
        size_t planned = executeOpDescScratchBytes(&desc, &regionBind, inRegion.target);
        TEST_ASSERT_EQUAL_size_t_MESSAGE(scExpectedBytes[cls], planned, scClassName[cls]);

        odtScratch_t s;
        odtScratchInit(&s, g_scRegion, planned);
        regionBind.scratch = &s;
        executeOpDesc(&desc, &stackBind, onStack.target);
        executeOpDesc(&desc, &regionBind, inRegion.target);

        scAssertSameTarget(onStack.target, inRegion.target, scClassName[cls]);
        TEST_ASSERT_EQUAL_size_t_MESSAGE(planned, s.peak, scClassName[cls]);
        TEST_ASSERT_EQUAL_size_t_MESSAGE(0, s.top, scClassName[cls]);
        scFree(&onStack);
        scFree(&inRegion);
        odtScratchDeinit(&s);
    }
}

/* An arm with fnRawAcc runs under BFP_RAW_BACKWARD_ACC into a BFP grad under dynamic rescale, so
 * its size carries the raw's exponent row: 8 staged floats (32) + 1 stage exponent (8) + 2 raw
 * exponents (8) + 8 raw mantissas (32) = 80, where the fn arm's FLOAT32 raw needs 72. */
void testExecuteOpDescScratchBytesFollowsTheRawAccArm(void) {
    size_t dims[] = {ACC_RAW_N};
    size_t order[] = {0};
    shape_t shape = {.dimensions = dims, .numberOfDimensions = 1, .orderOfDimensions = order};
    uint8_t e[2];
    uint8_t data[ACC_RAW_N];
    bfpQConfig_t qc;
    quantization_t q;
    tensor_t grad;
    accRawGradTarget(&grad, &shape, &q, &qc, e, data, HALF_AWAY);
    tensor_t *in = buildFloat(8, kOpDescFloatA);
    const bfpQConfig_t anchor = {.exponents = NULL,
                                 .numGroups = 1,
                                 .groupSize = 0,
                                 .roundingMode = HALF_AWAY,
                                 .mantissaBits = 4,
                                 .exponentBits = 8};
    const arithmetic_t arith = {.type = ARITH_BFP, .roundingMode = HALF_AWAY};
    const opBind_t bind = {.inputs = {in},
                           .nInputs = 1,
                           .arithmetic = arith,
                           .mode = OUT_ACC_DYNAMIC_RESCALE,
                           .bfpAnchor = &anchor};
    const opDesc_t withRawAcc = {
        .name = "test op",
        .arm = {[ARITH_BFP] = {.fn = opDescRecordFnKernel, .fnRawAcc = opDescRecordRawAccKernel}},
        .stage = OP_STAGE_AT_ANCHOR};
    const opDesc_t fnOnly = {.name = "test op",
                             .arm = {[ARITH_BFP] = {.fn = opDescRecordFnKernel}},
                             .stage = OP_STAGE_AT_ANCHOR};
    size_t viaRawAcc = executeOpDescScratchBytes(&withRawAcc, &bind, &grad);
    size_t viaFn = executeOpDescScratchBytes(&fnOnly, &bind, &grad);
    size_t handBuilt = executeOpScratchBytes(&(opSpec_t){.kernel = opDescRecordRawAccKernel,
                                                         .inputs = (tensor_t *[]){in},
                                                         .nInputs = 1,
                                                         .arithmetic = arith,
                                                         .mode = OUT_ACC_DYNAMIC_RESCALE,
                                                         .bfpStage = {&anchor},
                                                         .bfpRawOut = BFP_RAW_BACKWARD_ACC},
                                             &grad);
    freeTensor(in);
    TEST_ASSERT_EQUAL_size_t(80, handBuilt);
    TEST_ASSERT_EQUAL_size_t(handBuilt, viaRawAcc);
    TEST_ASSERT_EQUAL_size_t(72, viaFn);
}

#define SC_KERNEL_TAKE 24u

typedef struct scKernelCtx {
    odtScratch_t *scratch;
} scKernelCtx_t;

static size_t scKernelScratch(tensor_t *const *operands, size_t n, const void *ctx) {
    (void)operands;
    (void)n;
    (void)ctx;
    return SC_KERNEL_TAKE;
}

/* scKernel with a take of its own from the ctx's region, held while it computes. */
static void scKernelTakingFromCtx(tensor_t **ops, size_t nOps, tensor_t *rawOut, tensor_t *auxOut,
                                  const void *ctx, rngStream_t *rs) {
    odtScratch_t *s = ((const scKernelCtx_t *)ctx)->scratch;
    size_t mark = odtScratchMark(s);
    memset(odtScratchTake(s, SC_KERNEL_TAKE, "scKernelTakingFromCtx"), 0xA5, SC_KERNEL_TAKE);
    scKernel(ops, nOps, rawOut, auxOut, ctx, rs);
    odtScratchRelease(s, mark);
}

/* A kernel's own take sits on top of the funnel's staging, and is gone before the ACC epilogue
 * nests its rows: FLOAT32 ACC (raw 160) needs 160 + 24, while the into-SYM ACC (640, of which
 * 480 nest after the kernel) stays at 640. Each runs on a region of exactly that size. */
void testExecuteOpDescScratchBytesAddsTheKernelScratch(void) {
    const scClass_t classes[2] = {SC_FLOAT_ACC, SC_FLOAT_INTO_SYM_ACC};
    const size_t expected[2] = {160u + SC_KERNEL_TAKE, 640u};
    for (size_t k = 0; k < 2; k++) {
        scCase_t c;
        scBuild(&c, classes[k], SC_N, SC_GROUP);
        opDesc_t desc;
        opBind_t bind;
        scDescOf(&c, &desc, &bind);
        desc.arm[ARITH_FLOAT32].fn = scKernelTakingFromCtx;
        desc.arm[ARITH_FLOAT32].kernelScratch = scKernelScratch;
        odtScratch_t s;
        scKernelCtx_t ctx = {.scratch = &s};
        bind.ctx = &ctx;
        size_t planned = executeOpDescScratchBytes(&desc, &bind, c.target);
        TEST_ASSERT_EQUAL_size_t_MESSAGE(expected[k], planned, scClassName[classes[k]]);

        odtScratchInit(&s, g_scRegion, planned);
        bind.scratch = &s;
        executeOpDesc(&desc, &bind, c.target);
        TEST_ASSERT_EQUAL_size_t_MESSAGE(planned, s.peak, scClassName[classes[k]]);
        TEST_ASSERT_EQUAL_size_t_MESSAGE(0, s.top, scClassName[classes[k]]);
        scFree(&c);
        odtScratchDeinit(&s);
    }
}

static bool g_measureSpyRan;

static void measureSpyKernel(tensor_t **ops, size_t nOps, tensor_t *rawOut, tensor_t *auxOut,
                             const void *ctx, rngStream_t *rs) {
    g_measureSpyRan = true;
    scKernel(ops, nOps, rawOut, auxOut, ctx, rs);
}

/* Runs class cls through executeOpDesc on the measuring region s. */
static void measureClassOp(scClass_t cls, odtScratch_t *s) {
    scCase_t c;
    scBuild(&c, cls, SC_N, SC_GROUP);
    opDesc_t desc;
    opBind_t bind;
    scDescOf(&c, &desc, &bind);
    bind.scratch = s;
    executeOpDesc(&desc, &bind, c.target);
    scFree(&c);
}

/* In measure state the op raises peak to its size and returns before staging and the kernel. The
 * packed SYM class stages both operands and its raw, and the target keeps its bytes and scale. */
void testExecuteOpDescInMeasureStateSkipsStagingAndKernel(void) {
    scCase_t c;
    scCase_t untouched;
    scBuild(&c, SC_PACKED_SYM, SC_N, SC_GROUP);
    scBuild(&untouched, SC_PACKED_SYM, SC_N, SC_GROUP);
    opDesc_t desc;
    opBind_t bind;
    scDescOf(&c, &desc, &bind);
    desc.arm[ARITH_SYM_INT32].fn = measureSpyKernel;
    odtScratch_t s;
    odtScratchInitMeasure(&s);
    bind.scratch = &s;
    g_measureSpyRan = false;

    executeOpDesc(&desc, &bind, c.target);

    size_t planned = executeOpDescScratchBytes(&desc, &bind, c.target);
    TEST_ASSERT_FALSE(g_measureSpyRan);
    scAssertSameTarget(untouched.target, c.target, "the target after a measured op");
    TEST_ASSERT_EQUAL_size_t(scExpectedBytes[SC_PACKED_SYM], planned);
    TEST_ASSERT_EQUAL_size_t(planned, s.peak);
    TEST_ASSERT_EQUAL_size_t(0, s.top);
    scFree(&c);
    scFree(&untouched);
}

/* Ops in sequence share the region: the measured peak is the larger op, in either order. */
void testExecuteOpDescInMeasureStateKeepsTheMaxOfOpsInSequence(void) {
    const scClass_t orders[2][2] = {{SC_FLOAT_ACC, SC_PACKED_SYM}, {SC_PACKED_SYM, SC_FLOAT_ACC}};
    for (size_t k = 0; k < 2; k++) {
        odtScratch_t s;
        odtScratchInitMeasure(&s);
        measureClassOp(orders[k][0], &s);
        measureClassOp(orders[k][1], &s);
        TEST_ASSERT_EQUAL_size_t(scExpectedBytes[SC_PACKED_SYM], s.peak);
        TEST_ASSERT_EQUAL_size_t(0, s.top);
    }
}

/* A take inside the kernel never happens in measure state, so the arm's kernelScratch is what
 * puts it in the peak: FLOAT32 ACC (raw 160) + the kernel's 24. */
void testExecuteOpDescInMeasureStateCountsKernelScratch(void) {
    scCase_t c;
    scBuild(&c, SC_FLOAT_ACC, SC_N, SC_GROUP);
    opDesc_t desc;
    opBind_t bind;
    scDescOf(&c, &desc, &bind);
    desc.arm[ARITH_FLOAT32].fn = scKernelTakingFromCtx;
    desc.arm[ARITH_FLOAT32].kernelScratch = scKernelScratch;
    odtScratch_t s;
    odtScratchInitMeasure(&s);
    scKernelCtx_t ctx = {.scratch = &s};
    bind.ctx = &ctx;
    bind.scratch = &s;

    executeOpDesc(&desc, &bind, c.target);

    scFree(&c);
    TEST_ASSERT_EQUAL_size_t(160u + SC_KERNEL_TAKE, s.peak);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(testProloguePassesMatchingOperandThroughUntouched);
    RUN_TEST(testPrologueConvertsFloatOperandIntoSymArithmetic);
    RUN_TEST(testExecuteOpConvertsOnlyMismatchedOperands);
    RUN_TEST(testOutWriteSymToSymBitEqualsDiagonalRequant);
    RUN_TEST(testOutWriteSymToFloatEqualsConvertTensor);
    RUN_TEST(testAccDynamicIntoFloatIsExactAndAccumulates);
    RUN_TEST(testAccFixedIntoFloatCollapsesToExactAdd);
    RUN_TEST(testAccDynamicSymIntoSymBitEqualsAddSymInplace);
    RUN_TEST(testAccDynamicFloatIncIntoSymTargetMatchesLayerNormReference);
    RUN_TEST(testAccFixedSymIntoSymRescalesIntoExistingScale);
    RUN_TEST(testAccFixedSymIntoSymInt32OverflowAborts);
    RUN_TEST(testAccFixedIntoPackedSymDerivesThenCarriesGrid);
    RUN_TEST(testAccFixedSymPackedAcceptsSymInt32IntermediateBitIdenticalToFloatBridge);
    RUN_TEST(testAccDynamicSymPackedRederivesScaleMatchesRescalePrimitive);
    RUN_TEST(testAccDynamicSymPackedAcceptsSymInt32IntermediateBitIdenticalToFloatBridge);
    RUN_TEST(testAccDynamicAsymPackedMatchesRescalePrimitive);
    RUN_TEST(testAccDynamicAsymPackedAcceptsSymInt32IntermediateBitIdenticalToFloatBridge);
    RUN_TEST(testAccIntoTooWideSymTargetAborts);
    RUN_TEST(testAccIntoTooWidePackedSymTargetAborts);
    RUN_TEST(testAccFixedScaleOnAsymTargetAborts);
    RUN_TEST(testAccDynamicIntoBfpTargetRederivesExponents);
    RUN_TEST(testAccFixedIntoBfpTargetCarriesGrid);
    RUN_TEST(testAccDynamicSymInt32IntermediateIntoBfpTargetMatchesTensorTwin);
    RUN_TEST(testAccFixedSymInt32IntermediateIntoBfpTargetCarriesGrid);
    RUN_TEST(testCtxReachesKernel);
    RUN_TEST(testAuxOutIsKernelWrittenVerbatimAndNeverFunnelConverted);
    RUN_TEST(testAccFixedScaleHonorsTargetSrRoundingMode);
    RUN_TEST(testOutWriteEpilogueRoundsByArithmeticNotTargetQConfig);
    RUN_TEST(testOutWriteDetArithmeticOverridesSrTargetQConfig);
    RUN_TEST(testOutWriteSymDiagonalRoundsByArithmetic);
    RUN_TEST(testOutWriteBfpTargetUsesOpRoundingAndRestoresSlot);
    RUN_TEST(testExecuteConvertKeepsTargetStorageRounding);
    RUN_TEST(testExecuteConvertSymToSymRequantsThroughDiagonal);
    RUN_TEST(testExecuteConvertFloatToSymMatchesConvertTensor);
    RUN_TEST(testExecuteConvertBfpToBfpRoutesDiagonal);
    RUN_TEST(testExecuteOpAliasesTargetForMatchingFloatWrite);
    RUN_TEST(testExecuteOpDoesNotAliasWhenTargetIsAnInput);
    RUN_TEST(testExecuteOpAliasesSelfTargetWithWritesInPlaceSafe);
    RUN_TEST(testExecuteOpNeverAliasesSymTarget);
    RUN_TEST(testExecuteOpRejectsGroupedSymOperandByDefault);
    RUN_TEST(testExecuteOpRejectsGroupedSymOperandAtWrongPosition);
    RUN_TEST(testExecuteOpUnpacksGroupedSymWhenAllowed);
    RUN_TEST(testExecuteOpRejectsGroupedSymOperandUnderFloat32ByDefault);
    RUN_TEST(testExecuteOpRejectsGroupedAsymOperandByDefault);
    RUN_TEST(testExecuteOpRejectsGroupedAsymOperandAtWrongPosition);
    RUN_TEST(testExecuteOpRejectsGroupedAsymOperandUnderFloat32ByDefault);
    RUN_TEST(testExecuteOpUnpacksGroupedAsymWhenAllowed);
    RUN_TEST(testExecuteOpSymArithmeticRejectsBfpStoredOperand);
    RUN_TEST(testExecuteOpFloatArithmeticStillDequantsGroupedBfp);
    RUN_TEST(testExecuteOpBfpRejectsSymStoredOperand);
    RUN_TEST(testExecuteOpBfpStoredOperandUnpacksAndBorrows);
    RUN_TEST(testExecuteOpFloat32OperandStagedToBfpCodes);
    RUN_TEST(testExecuteOpStagesGroupedAndPerTensorOperandsDistinctSlices);
    RUN_TEST(testExecuteOpBfpStagingSrDrawsFromTheStageStream);
    RUN_TEST(testExecuteOpBfpRawIsFloat32AndPacksTarget);
    RUN_TEST(testExecuteOpBfpRawOutReblocksOnTargetGeometry);
    RUN_TEST(testExecuteOpBfpRawOutFloat32TargetDequantsPerTensorRaw);
    RUN_TEST(testExecuteOpBfpRawOutRoundsByTheOpAndRestoresTheSlot);
    RUN_TEST(testExecuteOpBfpRawOutUnderFloatArithmeticDies);
    RUN_TEST(testExecuteOpBfpRawOutWithAccModeDies);
    RUN_TEST(testExecuteOpBfpRawOutIntoSymInt32TargetDies);
    RUN_TEST(testExecuteOpForwardFloatStagingIntoBfpWireDies);
    RUN_TEST(testExecuteOpForwardFloatStagingIntoFloat32WireStillStages);
    RUN_TEST(testExecuteOpBackwardFloatStagingIntoBfpWireStillStages);
    RUN_TEST(testExecuteOpBackwardDxRawStagesFloatAndReblocksIntoBfpWire);
    RUN_TEST(testExecuteOpBackwardDxRawIntoFloat32TargetDequants);
    RUN_TEST(testExecuteOpBfpRawBackwardDxWithAccModeDies);
    RUN_TEST(testExecuteOpBackwardAccRawRunsTheIntegerEngineOnTheAccStream);
    RUN_TEST(testExecuteOpBackwardAccRawMisuseDies);
    RUN_TEST(testExecuteOpBfpRawOutUnknownContractDies);
    RUN_TEST(testExecuteConvertHandsTheStreamToTheCellOnEveryRoute);
    RUN_TEST(testExecuteOpOpensTheStageAndKernelStreamsFromTheOpKey);
    RUN_TEST(testExecuteOpOpensTheOutStreamFromTheOpKey);
    RUN_TEST(testExecuteOpOpensTheSymInt32StageStreamFromTheOpKey);
    RUN_TEST(testExecuteOpOpensOneAccStreamPerRoundingPass);
    RUN_TEST(testExecuteOpWithoutAKeyHandsEveryPhaseANullStream);
    RUN_TEST(testExecuteOpDescTwinRunFloatAndSymArms);
    RUN_TEST(testExecuteOpDescTwinRunStagesFloatOperandsAtTheAnchor);
    RUN_TEST(testExecuteOpDescTwinRunStagesOnTheBfpTargetGrid);
    RUN_TEST(testExecuteOpDescTwinRunStagesOnTheAnchorGridForAFloatTarget);
    RUN_TEST(testExecuteOpDescPicksRawAccKernelOnlyForBfpTargetUnderDynamicRescale);
    RUN_TEST(testExecuteOpDescGroupedPositionIsInertForUngroupedOperand);
    RUN_TEST(testExecuteOpDescTwinRunGroupedSymWeight);
    RUN_TEST(testExecuteOpDescNullAnchorAddsNoExit);
    RUN_TEST(testExecuteOpDescPassesBindAndArmFieldsThrough);
    RUN_TEST(testExecuteOpDescMissingArmExitsNamingOpAndScheme);
    RUN_TEST(testExecuteOpAccumulateOpMatchesTheIdentityAccumulate);
    RUN_TEST(testScratchRunIsBitIdenticalToStackRunForEveryStagingClass);
    RUN_TEST(testExecuteOpStackDoesNotGrowWithLengthUnderARegion);
    RUN_TEST(testExecuteOpScratchBytesIsZeroForAnAliasedFloatWrite);
    RUN_TEST(testExecuteOpScratchBytesCountsASelfTargetRaw);
    RUN_TEST(testScratchTooSmallExitsBeforeTheKernel);
    RUN_TEST(testExecuteOpDescScratchRunIsBitIdenticalToStackRun);
    RUN_TEST(testExecuteOpDescScratchBytesFollowsTheRawAccArm);
    RUN_TEST(testExecuteOpDescScratchBytesAddsTheKernelScratch);
    RUN_TEST(testExecuteOpDescInMeasureStateSkipsStagingAndKernel);
    RUN_TEST(testExecuteOpDescInMeasureStateKeepsTheMaxOfOpsInSequence);
    RUN_TEST(testExecuteOpDescInMeasureStateCountsKernelScratch);
    return UNITY_END();
}
