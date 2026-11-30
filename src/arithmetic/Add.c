#define SOURCE_FILE "ADD"

#ifdef TRACK_INSTRUCTIONS
#define ADD_FUNC_INT addIntsWithInstructionCounter
#define ADD_FUNC_FLOAT addFloatsWithInstructionCounter
#else
#define ADD_FUNC_INT addInts
#define ADD_FUNC_FLOAT addFloats
#endif

#include "Add.h"
#include "Arithmetic.h"
#include "Common.h"
#include "DTypes.h"
#include "Scratch.h"
#include "Tensor.h"
#include "TensorConversion.h"

size_t addInstructionCounter = 0;

int32_t addInts(int32_t a, int32_t b) {
    return a + b;
}

int32_t addIntsWithInstructionCounter(int32_t a, int32_t b) {
    ++addInstructionCounter;
    return a + b;
}

int32_t addInt32s(int32_t a, int32_t b) {
    return ADD_FUNC_INT(a, b);
}

float addFloats(float a, float b) {
    return a + b;
}

float addFloatsWithInstructionCounter(float a, float b) {
    ++addInstructionCounter;
    return a + b;
}

float addFloat32s(float a, float b) {
    return ADD_FUNC_FLOAT(a, b);
}

void addFloat32TensorsInplace(tensor_t *a, tensor_t *b) {
    floatPointWiseArithmeticInplace(a, b, ADD_FUNC_FLOAT);
}

size_t addSymInt32TensorsInplaceScratchBytes(const tensor_t *a) {
    size_t row = odtScratchRound(calcNumberOfElementsByTensor((tensor_t *)a) * sizeof(float));
    return 2 * row;
}

void addSymInt32TensorsInplace(tensor_t *aTensor, tensor_t *bTensor, odtScratch_t *scratch,
                               rngStream_t *rs) {
    size_t numberOfValues = calcNumberOfElementsByTensor(aTensor);

    quantization_t floatQ;
    initFloat32Quantization(&floatQ);

    size_t stackBytes = scratch != NULL ? 1 : numberOfValues * sizeof(float);
    uint8_t aStack[stackBytes];
    uint8_t bStack[stackBytes];
    uint8_t *aFloatData = aStack;
    uint8_t *bFloatData = bStack;
    size_t mark = 0;
    if (scratch != NULL) {
        size_t row = addSymInt32TensorsInplaceScratchBytes(aTensor) / 2;
        mark = odtScratchMark(scratch);
        aFloatData = odtScratchTake(scratch, 2 * row, "addSymInt32TensorsInplace");
        bFloatData = row > 0 ? aFloatData + row : NULL;
    }

    tensor_t aFloat;
    setTensorValuesForConversion(aFloatData, &floatQ, aTensor, &aFloat);
    convertTensor(aTensor, &aFloat, rs);

    tensor_t bFloat;
    setTensorValuesForConversion(bFloatData, &floatQ, bTensor, &bFloat);
    convertTensor(bTensor, &bFloat, rs);

    addFloat32TensorsInplace(&aFloat, &bFloat);

    convertTensor(&aFloat, aTensor, rs);
    if (scratch != NULL) {
        odtScratchRelease(scratch, mark);
    }
}

size_t getAddInstructionCounter() {
    return addInstructionCounter;
}
