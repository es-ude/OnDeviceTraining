#include "Div.h"
#include "MemProfile.h"
#include "Quantization.h"
#include "StackGrowth.h"
#include "Tensor.h"
#include "TestScale.h"
#include "unity.h"

/* The stored quotient scale is a / b rounded ONCE onto the 15-bit dyadic grid
 * (NEAREST): 0.5 / 0.75 = 2/3 = 21845.33 * 2^-15 -> 21845 * 2^-15, not the
 * float32 quotient 0.6666667 stored raw. */
void testDivSymInt32ScaleIsCanonicalQuotient() {
    int32_t aData[] = {6, -9};
    int32_t bData[] = {2, 3};
    int32_t outData[] = {0, 0};
    size_t dims[] = {2};
    size_t orderOfDims[] = {0};
    shape_t shape = {.dimensions = dims, .orderOfDimensions = orderOfDims, .numberOfDimensions = 1};

    symInt32QConfig_t aQC;
    initSymInt32QConfig(HALF_AWAY, &aQC);
    aQC.scale = odtTestScale(0.5f);
    quantization_t aQ;
    initSymInt32Quantization(&aQC, &aQ);
    tensor_t aTensor;
    setTensorValues(&aTensor, (uint8_t *)aData, &shape, &aQ, NULL);

    symInt32QConfig_t bQC;
    initSymInt32QConfig(HALF_AWAY, &bQC);
    bQC.scale = odtTestScale(0.75f);
    quantization_t bQ;
    initSymInt32Quantization(&bQC, &bQ);
    tensor_t bTensor;
    setTensorValues(&bTensor, (uint8_t *)bData, &shape, &bQ, NULL);

    symInt32QConfig_t outQC;
    initSymInt32QConfig(HALF_AWAY, &outQC);
    quantization_t outQ;
    initSymInt32Quantization(&outQC, &outQ);
    tensor_t outTensor;
    setTensorValues(&outTensor, (uint8_t *)outData, &shape, &outQ, NULL);

    divSymInt32Tensors(&aTensor, &bTensor, &outTensor);

    int32_t expected[] = {3, -3};
    TEST_ASSERT_EQUAL_INT32_ARRAY(expected, outData, 2);
    TEST_ASSERT_TRUE(odtScaleToFloat(outQC.scale) == 21845.0f / 32768.0f);
}

/* Truncating division per element, written in place over the dividend. */
void testDivSymInt32TensorsInPlaceOverTheDividend(void) {
    int32_t aData[4] = {7, -7, 100, -128};
    int32_t bData[4] = {2, 2, -3, 5};
    size_t dims[] = {4};
    size_t orderOfDims[] = {0};
    shape_t shape = {.dimensions = dims, .orderOfDimensions = orderOfDims, .numberOfDimensions = 1};
    symInt32QConfig_t aQC, bQC;
    initSymInt32QConfig(HALF_AWAY, &aQC);
    initSymInt32QConfig(HALF_AWAY, &bQC);
    aQC.scale = odtTestScale(0.5f);
    bQC.scale = odtTestScale(0.75f);
    quantization_t aQ, bQ;
    initSymInt32Quantization(&aQC, &aQ);
    initSymInt32Quantization(&bQC, &bQ);
    tensor_t a, b;
    setTensorValues(&a, (uint8_t *)aData, &shape, &aQ, NULL);
    setTensorValues(&b, (uint8_t *)bData, &shape, &bQ, NULL);
    divSymInt32Tensors(&a, &b, &a);
    const int32_t expected[4] = {3, -3, -33, -25};
    TEST_ASSERT_EQUAL_INT32_ARRAY(expected, aData, 4);
    TEST_ASSERT_TRUE(odtScaleToFloat(aQC.scale) == 21845.0f / 32768.0f);
}

#define DIV_STACK_LONG 16384u

typedef struct divStackCase {
    tensor_t a, b, out;
    shape_t shape;
    size_t dims[1], order[1];
    symInt32QConfig_t qc[3];
    quantization_t q[3];
} divStackCase_t;

static void divStackRun(void *arg) {
    divStackCase_t *c = arg;
    divSymInt32Tensors(&c->a, &c->b, &c->out);
}

static int32_t g_divCodes[3 * DIV_STACK_LONG];

static size_t divStackPeak(size_t n) {
    static divStackCase_t c;
    for (size_t i = 0; i < 3 * n; i++) {
        g_divCodes[i] = (int32_t)(i % 7) + 1;
    }
    c.dims[0] = n;
    c.order[0] = 0;
    setShape(&c.shape, c.dims, 1, c.order);
    tensor_t *ts[3] = {&c.a, &c.b, &c.out};
    for (size_t k = 0; k < 3; k++) {
        initSymInt32QConfig(HALF_AWAY, &c.qc[k]);
        c.qc[k].scale = odtTestScale(0.5f);
        initSymInt32Quantization(&c.qc[k], &c.q[k]);
        setTensorValues(ts[k], (uint8_t *)(g_divCodes + k * n), &c.shape, &c.q[k], NULL);
    }
    return measurePeakStackBytes(divStackRun, &c, 1u << 20);
}

void testDivSymInt32StackDoesNotGrowWithLength(void) {
    size_t small = divStackPeak(64);
    size_t large = divStackPeak(DIV_STACK_LONG);
    ODT_SKIP_STACK_GROWTH_UNDER_ASAN();
    TEST_ASSERT_INT_WITHIN(64, 0, (int)large - (int)small);
}

void setUp() {}
void tearDown() {}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(testDivSymInt32ScaleIsCanonicalQuotient);
    RUN_TEST(testDivSymInt32TensorsInPlaceOverTheDividend);
    RUN_TEST(testDivSymInt32StackDoesNotGrowWithLength);
    return UNITY_END();
}
