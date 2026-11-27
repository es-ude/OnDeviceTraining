#include <stdbool.h>
#include <stdint.h>

#include "SlidingWindow1d.h"
#include "SlidingWindow2d.h"
#include "unity.h"

void setUp() {}
void tearDown() {}

static kernel_t axis(size_t size, size_t stride, paddingType_t paddingType, size_t padding) {
    return (kernel_t){.size = size,
                      .paddingType = paddingType,
                      .stride = stride,
                      .dilation = 1,
                      .padding = padding};
}

static void assertGeometry1dEqual(windowGeometry1d_t expected, windowGeometry1d_t actual) {
    TEST_ASSERT_EQUAL_size_t(expected.inputLength, actual.inputLength);
    TEST_ASSERT_EQUAL_size_t(expected.outputLength, actual.outputLength);
    TEST_ASSERT_EQUAL_size_t(expected.kernelSize, actual.kernelSize);
    TEST_ASSERT_EQUAL_size_t(expected.stride, actual.stride);
    TEST_ASSERT_EQUAL_size_t(expected.dilation, actual.dilation);
    TEST_ASSERT_EQUAL_size_t(expected.padLeft, actual.padLeft);
    TEST_ASSERT_EQUAL_size_t(expected.padRight, actual.padRight);
}

void testWindowGeometry2dSameStride2EvenInputPadsAfterOnly() {
    kernel2d_t kernel = {.h = axis(3, 2, SAME, 0), .w = axis(3, 2, SAME, 0)};
    windowGeometry2d_t g = windowGeometry2dCalc(8, 6, &kernel);

    TEST_ASSERT_EQUAL_size_t(4, g.h.outputLength);
    TEST_ASSERT_EQUAL_size_t(3, g.w.outputLength);
    TEST_ASSERT_EQUAL_size_t(0, g.h.padLeft);
    TEST_ASSERT_EQUAL_size_t(1, g.h.padRight);
    TEST_ASSERT_EQUAL_size_t(0, g.w.padLeft);
    TEST_ASSERT_EQUAL_size_t(1, g.w.padRight);
}

void testWindowGeometry2dExplicitStride2IsSymmetric() {
    kernel2d_t kernel = {.h = axis(3, 2, EXPLICIT, 1), .w = axis(3, 2, EXPLICIT, 1)};
    windowGeometry2d_t g = windowGeometry2dCalc(8, 6, &kernel);

    TEST_ASSERT_EQUAL_size_t(4, g.h.outputLength);
    TEST_ASSERT_EQUAL_size_t(3, g.w.outputLength);
    TEST_ASSERT_EQUAL_size_t(1, g.h.padLeft);
    TEST_ASSERT_EQUAL_size_t(1, g.h.padRight);
    TEST_ASSERT_EQUAL_size_t(1, g.w.padLeft);
    TEST_ASSERT_EQUAL_size_t(1, g.w.padRight);
}

void testWindowGeometry2dAxesAreIndependent() {
    kernel2d_t kernel = {.h = axis(5, 1, SAME, 0), .w = axis(1, 2, VALID, 0)};
    windowGeometry2d_t g = windowGeometry2dCalc(7, 9, &kernel);

    assertGeometry1dEqual(windowGeometry1dCalc(7, &kernel.h), g.h);
    assertGeometry1dEqual(windowGeometry1dCalc(9, &kernel.w), g.w);
}

void testWindowSlice2dAtCornerClipsBothAxes() {
    kernel2d_t kernel = {.h = axis(3, 1, SAME, 0), .w = axis(3, 1, SAME, 0)};
    windowGeometry2d_t g = windowGeometry2dCalc(5, 4, &kernel);
    windowSlice2d_t s = windowSlice2dAt(&g, 0, 0);

    TEST_ASSERT_EQUAL_size_t(0, s.h.firstValidInputIdx);
    TEST_ASSERT_EQUAL_size_t(1, s.h.firstValidKernelOffset);
    TEST_ASSERT_EQUAL_size_t(2, s.h.validCount);
    TEST_ASSERT_EQUAL_size_t(0, s.w.firstValidInputIdx);
    TEST_ASSERT_EQUAL_size_t(1, s.w.firstValidKernelOffset);
    TEST_ASSERT_EQUAL_size_t(2, s.w.validCount);
}

int main() {
    UNITY_BEGIN();
    RUN_TEST(testWindowGeometry2dSameStride2EvenInputPadsAfterOnly);
    RUN_TEST(testWindowGeometry2dExplicitStride2IsSymmetric);
    RUN_TEST(testWindowGeometry2dAxesAreIndependent);
    RUN_TEST(testWindowSlice2dAtCornerClipsBothAxes);
    return UNITY_END();
}
