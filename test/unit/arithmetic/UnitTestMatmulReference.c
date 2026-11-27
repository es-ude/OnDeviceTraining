#include <stddef.h>

#include "Matmul.h"
#include "MatmulReference.h"
#include "Tensor.h"
#include "unity.h"

void setUp() {}
void tearDown() {}

#define ROWS 5
#define INNER 7
#define COLS 3

/* Integer operands whose partial sums pass 2^24, where the float spacing is 2:
 * any change of the per-element k order moves the bits of some output. */
static const float aLogical[ROWS][INNER] = {
    {16777216.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f},
    {-16777216.0f, 3.0f, -1.0f, 2.0f, 1.0f, -2.0f, 1.0f},
    {8388608.0f, 8388608.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f},
    {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f},
    {16777216.0f, -16777216.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f},
};
static const float bLogical[INNER][COLS] = {
    {1.0f, 2.0f, 1.0f}, {1.0f, 1.0f, 3.0f}, {1.0f, 1.0f, 1.0f}, {1.0f, 3.0f, 1.0f},
    {1.0f, 1.0f, 1.0f}, {1.0f, 1.0f, 2.0f}, {1.0f, 1.0f, 1.0f},
};

typedef struct {
    size_t dims[2];
    size_t order[2];
    shape_t shape;
    quantization_t q;
    tensor_t tensor;
} floatMatrix_t;

static void floatMatrixInit(floatMatrix_t *m, float *data, size_t rows, size_t cols) {
    m->dims[0] = rows;
    m->dims[1] = cols;
    m->order[0] = 0;
    m->order[1] = 1;
    m->shape =
        (shape_t){.dimensions = m->dims, .orderOfDimensions = m->order, .numberOfDimensions = 2};
    m->q = (quantization_t){.type = FLOAT32};
    m->tensor = (tensor_t){
        .data = (uint8_t *)data, .shape = &m->shape, .quantization = &m->q, .sparsity = NULL};
}

static void assertReferenceMatchesMatmul(tensor_t *a, tensor_t *b, tensor_t *bias) {
    float refData[ROWS * COLS];
    float mainData[ROWS * COLS];
    floatMatrix_t refOut, mainOut;
    floatMatrixInit(&refOut, refData, ROWS, COLS);
    floatMatrixInit(&mainOut, mainData, ROWS, COLS);

    matmulFloat32Reference(a, b, &refOut.tensor, bias);
    if (bias != NULL) {
        matmulFloat32TensorsWithBias(a, b, &mainOut.tensor, bias);
    } else {
        matmulFloat32Tensors(a, b, &mainOut.tensor);
    }
    TEST_ASSERT_EQUAL_MEMORY(mainData, refData, sizeof(refData));
}

void testMatmulReferenceIsBitIdenticalToMatmulFloat32Tensors() {
    float aData[ROWS * INNER], aTData[INNER * ROWS];
    float bData[INNER * COLS], bTData[COLS * INNER];
    for (size_t r = 0; r < ROWS; r++) {
        for (size_t k = 0; k < INNER; k++) {
            aData[r * INNER + k] = aLogical[r][k];
            aTData[k * ROWS + r] = aLogical[r][k];
        }
    }
    for (size_t k = 0; k < INNER; k++) {
        for (size_t c = 0; c < COLS; c++) {
            bData[k * COLS + c] = bLogical[k][c];
            bTData[c * INNER + k] = bLogical[k][c];
        }
    }
    float biasData[COLS] = {1.0f, -3.0f, 2.0f};
    size_t biasDims[] = {COLS};
    size_t biasOrder[] = {0};
    shape_t biasShape = {
        .dimensions = biasDims, .orderOfDimensions = biasOrder, .numberOfDimensions = 1};
    quantization_t biasQ = {.type = FLOAT32};
    tensor_t bias = {
        .data = (uint8_t *)biasData, .shape = &biasShape, .quantization = &biasQ, .sparsity = NULL};

    floatMatrix_t a, b, aT, bT;
    floatMatrixInit(&a, aData, ROWS, INNER);
    floatMatrixInit(&b, bData, INNER, COLS);
    floatMatrixInit(&aT, aTData, INNER, ROWS);
    floatMatrixInit(&bT, bTData, COLS, INNER);
    transposeTensor(&aT.tensor, 0, 1);
    transposeTensor(&bT.tensor, 0, 1);

    assertReferenceMatchesMatmul(&a.tensor, &b.tensor, NULL);
    assertReferenceMatchesMatmul(&a.tensor, &b.tensor, &bias);
    assertReferenceMatchesMatmul(&aT.tensor, &b.tensor, NULL);
    assertReferenceMatchesMatmul(&a.tensor, &bT.tensor, &bias);
}

int main() {
    UNITY_BEGIN();
    RUN_TEST(testMatmulReferenceIsBitIdenticalToMatmulFloat32Tensors);
    return UNITY_END();
}
