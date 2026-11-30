#include "Add.h"
#include "DTypes.h"
#include "QuantizationApi.h"
#include "Scratch.h"
#include "StorageApi.h"
#include "Tensor.h"
#include "TensorApi.h"
#include "TensorConversion.h"
#include "TestScale.h"
#include "unity.h"

void setUp() {}
void tearDown() {}

void testAddFloat32TensorsInplace() {
    size_t numberOfElements = 24;

    float aData[] = {0.f,  1.f,  2.f,  3.f,  4.f,  5.f,  6.f,  7.f,  8.f,  9.f,  10.f, 11.f,
                     12.f, 13.f, 14.f, 15.f, 16.f, 17.f, 18.f, 19.f, 20.f, 21.f, 22.f, 23.f};
    uint8_t *aDataBytes = (uint8_t *)aData;
    size_t aNumberOfDims = 3;
    size_t aDims[] = {2, 3, 4};
    size_t aOrderOfDims[] = {0, 1, 2};
    shape_t aShape = {.dimensions = aDims,
                      .numberOfDimensions = aNumberOfDims,
                      .orderOfDimensions = aOrderOfDims};

    quantization_t aQ;
    initFloat32Quantization(&aQ);

    tensor_t aTensor;
    setTensorValues(&aTensor, aDataBytes, &aShape, &aQ, NULL);

    float bData[] = {0.f,  1.f,  2.f,  3.f,  4.f,  5.f,  6.f,  7.f,  8.f,  9.f,  10.f, 11.f,
                     12.f, 13.f, 14.f, 15.f, 16.f, 17.f, 18.f, 19.f, 20.f, 21.f, 22.f, 23.f};
    uint8_t *bDataBytes = (uint8_t *)bData;
    size_t bNumberOfDims = 3;
    size_t bDims[] = {2, 3, 4};
    size_t bOrderOfDims[] = {1, 0, 2};
    shape_t bShape = {.dimensions = bDims,
                      .numberOfDimensions = bNumberOfDims,
                      .orderOfDimensions = bOrderOfDims};

    quantization_t bQ;
    initFloat32Quantization(&bQ);

    tensor_t bTensor;
    setTensorValues(&bTensor, bDataBytes, &bShape, &bQ, NULL);

    transposeTensor(&bTensor, 0, 1);

    addFloat32TensorsInplace(&aTensor, &bTensor);

    float expected[] = {0.f,  2.f,  4.f,  6.f,  8.f,  10.f, 12.f, 14.f, 16.f, 18.f, 20.f, 22.f,
                        24.f, 26.f, 28.f, 30.f, 32.f, 34.f, 36.f, 38.f, 40.f, 42.f, 44.f, 46.f};

    TEST_ASSERT_EQUAL_FLOAT_ARRAY(expected, aTensor.data, numberOfElements);
}

void testAddSymInt32TensorsInplace() {
    size_t numberOfValues = 6;

    symInt32QConfig_t aQC;
    initSymInt32QConfig(HALF_AWAY, &aQC);
    aQC.scale = odtTestScale(1.f);
    quantization_t aQ;
    initSymInt32Quantization(&aQC, &aQ);

    int32_t aData[] = {1, 2, 3, 4, 5, 6};
    uint8_t *aDataBytes = (uint8_t *)aData;
    tensor_t aTensor;

    size_t dims[] = {numberOfValues};
    size_t numberOfDims = 1;
    size_t orderOfDims[] = {0};
    shape_t shape = {
        .dimensions = dims, .numberOfDimensions = numberOfDims, .orderOfDimensions = orderOfDims};

    setTensorValues(&aTensor, aDataBytes, &shape, &aQ, NULL);

    symInt32QConfig_t bQC;
    initSymInt32QConfig(HALF_AWAY, &bQC);
    bQC.scale = odtTestScale(2.f);
    quantization_t bQ;
    initSymInt32Quantization(&bQC, &bQ);

    int32_t bData[] = {1, 2, 3, 4, 5, 6};
    uint8_t *bDataBytes = (uint8_t *)bData;
    tensor_t bTensor;

    setTensorValues(&bTensor, bDataBytes, &shape, &bQ, NULL);

    addSymInt32TensorsInplace(&aTensor, &bTensor, NULL, NULL);

    size_t *outputDims = reserveMemory(1 * sizeof(size_t));
    outputDims[0] = numberOfValues;
    size_t *outputOrder = reserveMemory(1 * sizeof(size_t));
    setOrderOfDimsForNewTensor(1, outputOrder);
    shape_t *outputShape = reserveMemory(sizeof(shape_t));
    setShape(outputShape, outputDims, 1, outputOrder);
    tensor_t *floatTensor = initTensor(outputShape, quantizationInitFloat(), NULL);
    convertTensor(&aTensor, floatTensor, NULL);

    float captured[numberOfValues];
    for (size_t i = 0; i < numberOfValues; i++) {
        captured[i] = ((float *)floatTensor->data)[i];
    }

    freeTensor(floatTensor);

    float_t expected[] = {3, 6, 9, 12, 15, 18};
    for (size_t i = 0; i < numberOfValues; i++) {
        TEST_ASSERT_FLOAT_WITHIN(0.1f, expected[i], captured[i]);
    }
}

/* The funnel's SYM ACC reaches this add with its region: the two float rows move
 * there, and the result stays the stack run's to the bit. */
void testAddSymInt32InplaceWithScratchMatchesStackRun(void) {
    size_t dims[] = {7};
    size_t order[] = {0};
    shape_t shape = {.dimensions = dims, .numberOfDimensions = 1, .orderOfDimensions = order};

    symInt32QConfig_t bQC;
    initSymInt32QConfig(HALF_AWAY, &bQC);
    bQC.scale = odtTestScale(0.75f);
    quantization_t bQ;
    initSymInt32Quantization(&bQC, &bQ);
    int32_t bData[] = {-9, 4, 13, 0, -2, 7, 11};
    tensor_t b;
    setTensorValues(&b, (uint8_t *)bData, &shape, &bQ, NULL);

    symInt32QConfig_t stackQC;
    symInt32QConfig_t regionQC;
    initSymInt32QConfig(HALF_AWAY, &stackQC);
    stackQC.scale = odtTestScale(0.5f);
    regionQC = stackQC;
    quantization_t stackQ;
    quantization_t regionQ;
    initSymInt32Quantization(&stackQC, &stackQ);
    initSymInt32Quantization(&regionQC, &regionQ);
    int32_t stackData[] = {3, -1, 8, 5, -12, 0, 6};
    int32_t regionData[] = {3, -1, 8, 5, -12, 0, 6};
    tensor_t onStack;
    tensor_t inRegion;
    setTensorValues(&onStack, (uint8_t *)stackData, &shape, &stackQ, NULL);
    setTensorValues(&inRegion, (uint8_t *)regionData, &shape, &regionQ, NULL);

    _Alignas(ODT_SCRATCH_ALIGN) uint8_t buf[64];
    odtScratch_t s;
    odtScratchInit(&s, buf, sizeof buf);
    addSymInt32TensorsInplace(&onStack, &b, NULL, NULL);
    addSymInt32TensorsInplace(&inRegion, &b, &s, NULL);

    TEST_ASSERT_EQUAL_INT32_ARRAY(stackData, regionData, 7);
    TEST_ASSERT_EQUAL_MEMORY(&stackQC.scale, &regionQC.scale, sizeof stackQC.scale);
    /* two float rows of 7 elements: 28 B each, rounded to 32 */
    TEST_ASSERT_EQUAL_size_t(64, addSymInt32TensorsInplaceScratchBytes(&inRegion));
    TEST_ASSERT_EQUAL_size_t(64, s.peak);
    TEST_ASSERT_EQUAL_size_t(0, s.top);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(testAddFloat32TensorsInplace);
    RUN_TEST(testAddSymInt32TensorsInplace);
    RUN_TEST(testAddSymInt32InplaceWithScratchMatchesStackRun);
    return UNITY_END();
}
