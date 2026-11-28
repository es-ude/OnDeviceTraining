#define SOURCE_FILE "UNIT_TEST_ADD_API"

#include <stddef.h>

#include "AddApi.h"
#include "AddLayer.h"
#include "ArithmeticType.h"
#include "DeathTest.h"
#include "Layer.h"
#include "LayerConfigAccess.h"
#include "LayerQuant.h"
#include "Model.h"
#include "Optimizer.h"
#include "Quantization.h"
#include "QuantizationApi.h"
#include "TensorApi.h"
#include "unity.h"

void setUp(void) {}
void tearDown(void) {}

void testAddLayerInitDefaultsToFloat32(void) {
    layer_t *a = addLayerInit(NULL);
    TEST_ASSERT_EQUAL_INT(ADD, a->type);
    TEST_ASSERT_EQUAL_INT(FLOAT32, layerOutputQ(a)->type);
    TEST_ASSERT_EQUAL_INT(FLOAT32, backwardWireQ(a)->type);
    TEST_ASSERT_EQUAL_INT(ARITH_FLOAT32, layerForwardMath(a).type);
    TEST_ASSERT_NULL(layerNonFloat32Field(a));
    TEST_ASSERT_FALSE(layerForwardUpdatesState(a));
    TEST_ASSERT_EQUAL_size_t(6u, layerForwardCost(a, 6u, 6u));
    TEST_ASSERT_FALSE(layerParameters(a, &(parameter_t *){0}, &(parameter_t *){0}));
    TEST_ASSERT_EQUAL_size_t(0u, calcTotalNumberOfStates(&MODEL_CHAIN((layer_t *[]){a}, 1)));
    freeAddLayer(a);
}

/* The caller keeps ownership: freeAddLayer must leave the borrowed configs alive. */
void testAddLayerInitBorrowsTheCallersWires(void) {
    quantization_t *out = quantizationInitFloat(), *grad = quantizationInitFloat();
    layer_t *a = addLayerInit(&(layerQuant_t){.outputQ = out, .propLossQ = grad});
    TEST_ASSERT_EQUAL_PTR(out, layerOutputQ(a));
    TEST_ASSERT_EQUAL_PTR(grad, backwardWireQ(a));
    freeAddLayer(a);
    TEST_ASSERT_EQUAL_INT(FLOAT32, out->type);
    freeQuantization(out);
    freeQuantization(grad);
}

/* Every profile a residual block runs on: SYM_INT32 math on SYM_INT32, SYM and ASYM wires, and
 * BFP math on a BFP wire or a FLOAT32 export wire. */
void testAddLayerInitAdmitsSymInt32AndBfpProfiles(void) {
    quantization_t *s = quantizationInitSymInt32WithBits(HALF_AWAY, 8),
                   *p = quantizationInitSym(8, HALF_AWAY), *a = quantizationInitAsym(8, HALF_AWAY),
                   *b = quantizationInitBfp(8, 8, HALF_AWAY), *f = quantizationInitFloat();
    const arithmetic_t sym = {ARITH_SYM_INT32, SR_HALF_AWAY}, bfp = {ARITH_BFP, HALF_AWAY};
    const layerQuant_t profiles[] = {
        {.forwardMath = sym, .propLossMath = sym, .outputQ = s, .propLossQ = s},
        {.forwardMath = sym, .propLossMath = sym, .outputQ = p, .propLossQ = a},
        {.forwardMath = bfp, .propLossMath = bfp, .outputQ = b, .propLossQ = b},
        {.forwardMath = bfp, .propLossMath = bfp, .outputQ = f, .propLossQ = b},
    };
    for (size_t i = 0; i < sizeof(profiles) / sizeof(profiles[0]); i++) {
        layerQuant_t lq = profiles[i];
        layer_t *layer = addLayerInit(&lq);
        TEST_ASSERT_EQUAL_INT(lq.forwardMath.type, layerForwardMath(layer).type);
        TEST_ASSERT_EQUAL_INT(lq.propLossMath.roundingMode,
                              layer->config->add->propLossMath.roundingMode);
        TEST_ASSERT_EQUAL_PTR(lq.outputQ, layerOutputQ(layer));
        TEST_ASSERT_NOT_NULL(layerNonFloat32Field(layer));
        freeAddLayer(layer);
    }
    freeQuantization(s);
    freeQuantization(p);
    freeQuantization(a);
    freeQuantization(b);
    freeQuantization(f);
}

void testAddLayerInitRejectsABoolWire(void) {
    quantization_t *f = quantizationInitFloat(), *bit = quantizationInitBool();
    ASSERT_EXITS_WITH_OUTPUT(1, "addLayerInit: ADD wires are FLOAT32, SYM_INT32, SYM, ASYM or BFP",
                             addLayerInit(&(layerQuant_t){.outputQ = f, .propLossQ = bit}));
    ASSERT_EXITS_WITH_OUTPUT(1, "addLayerInit: outputQ must be set",
                             addLayerInit(&(layerQuant_t){.propLossQ = f}));
    freeQuantization(f);
    freeQuantization(bit);
}

/* ARITH_BFP emits a BFP raw, which has an epilogue into a BFP or FLOAT32 wire only; its dx
 * wire must be BFP. */
void testAddLayerInitRejectsBfpMathIntoASymInt32Wire(void) {
    quantization_t *b = quantizationInitBfp(8, 8, HALF_AWAY),
                   *s = quantizationInitSymInt32WithBits(HALF_AWAY, 8);
    const arithmetic_t bfp = {ARITH_BFP, HALF_AWAY};
    ASSERT_EXITS_WITH_OUTPUT(
        1, "addLayerInit: ARITH_BFP forwardMath writes outputQ, which must be BFP or FLOAT32",
        addLayerInit(&(layerQuant_t){.forwardMath = bfp, .outputQ = s, .propLossQ = b}));
    ASSERT_EXITS_WITH_OUTPUT(
        1, "addLayerInit: ARITH_BFP propLossMath needs a BFP propLossQ",
        addLayerInit(&(layerQuant_t){.propLossMath = bfp, .outputQ = b, .propLossQ = s}));
    freeQuantization(b);
    freeQuantization(s);
}

/* A FLOAT32 dy into a FLOAT32 dx under ARITH_BFP has no BFP grid to stage on: refused at init,
 * not at the first backward. */
void testAddLayerInitRejectsBfpPropLossMathIntoAFloat32Wire(void) {
    quantization_t *b = quantizationInitBfp(8, 8, HALF_AWAY), *f = quantizationInitFloat();
    const arithmetic_t bfp = {ARITH_BFP, HALF_AWAY};
    ASSERT_EXITS_WITH_OUTPUT(
        1, "addLayerInit: ARITH_BFP propLossMath needs a BFP propLossQ",
        addLayerInit(&(layerQuant_t){.propLossMath = bfp, .outputQ = b, .propLossQ = f}));
    freeQuantization(b);
    freeQuantization(f);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(testAddLayerInitDefaultsToFloat32);
    RUN_TEST(testAddLayerInitBorrowsTheCallersWires);
    RUN_TEST(testAddLayerInitAdmitsSymInt32AndBfpProfiles);
    RUN_TEST(testAddLayerInitRejectsABoolWire);
    RUN_TEST(testAddLayerInitRejectsBfpMathIntoASymInt32Wire);
    RUN_TEST(testAddLayerInitRejectsBfpPropLossMathIntoAFloat32Wire);
    return UNITY_END();
}
