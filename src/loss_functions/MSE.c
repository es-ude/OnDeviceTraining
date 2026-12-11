#define SOURCE_FILE "MSE"

#include <Mul.h>
#include <stdio.h>
#include <stdlib.h>

#include "Common.h"
#include "LayerExec.h"
#include "LossFunctionInternal.h"
#include "MSE.h"
#include "Scratch.h"
#include "Sub.h"
#include "Tensor.h"
#include "TensorConversion.h"

float mseLossForwardFloat(tensor_t *output, tensor_t *label, reduction_t reduction) {
    size_t size = calcNumberOfElementsByTensor(output);

    float *outputFloat = (float *)output->data;
    float *labelFloat = (float *)label->data;

    float sum = 0.0f;
    for (size_t i = 0; i < size; ++i) {
        float delta = outputFloat[i] - labelFloat[i];
        sum += delta * delta;
    }

    if (reduction == REDUCTION_MEAN) {
        return sum / (float)size;
    }
    return sum;
}

/* Fake-quant arm, dtype-generic: convertTensor dequantizes every operand into
 * FLOAT32 rows in scratch, or on the stack when scratch is NULL (sharing the operand's shape).
 * The loop deliberately repeats mseLossForwardFloat's instead of calling it: under
 * -ffp-contract=fast the compiler can contract the two loops differently (host clang does), so a
 * call would change the fake-quant loss in the last bit. */
static float mseLossForwardFakeQuant(tensor_t *output, tensor_t *label, reduction_t reduction,
                                     odtScratch_t *scratch) {
    size_t size = calcNumberOfElementsByTensor(output);

    size_t stackFloats = scratch != NULL ? 1 : size;
    float outputStack[stackFloats];
    float labelStack[stackFloats];
    float *outputFloatData = outputStack;
    float *labelFloatData = labelStack;
    size_t mark = 0;
    if (scratch != NULL) {
        size_t row = odtScratchRound(size * sizeof(float));
        mark = odtScratchMark(scratch);
        outputFloatData = (float *)odtScratchTake(scratch, 2 * row, "mseLossForward");
        labelFloatData = (float *)((uint8_t *)outputFloatData + row);
    }

    tensor_t outputFloat;
    quantization_t outputFloatQ;
    initFloat32Quantization(&outputFloatQ);
    setTensorValuesForConversion((uint8_t *)outputFloatData, &outputFloatQ, output, &outputFloat);
    convertTensor(output, &outputFloat, NULL);

    tensor_t labelFloat;
    quantization_t labelFloatQ;
    initFloat32Quantization(&labelFloatQ);
    setTensorValuesForConversion((uint8_t *)labelFloatData, &labelFloatQ, label, &labelFloat);
    convertTensor(label, &labelFloat, NULL);

    float *outputFloatArr = (float *)outputFloat.data;
    float *labelFloatArr = (float *)labelFloat.data;

    float sum = 0.0f;

    for (size_t i = 0; i < size; ++i) {
        float delta = outputFloatArr[i] - labelFloatArr[i];
        sum += delta * delta;
    }
    if (scratch != NULL) {
        odtScratchRelease(scratch, mark);
    }

    if (reduction == REDUCTION_MEAN) {
        return sum / (float)size;
    }
    return sum;
}

float mseLossForward(tensor_t *output, tensor_t *label, reduction_t reduction,
                     const layerExec_t *exec) {
    requireBatchedOutput(output, "model output", "mseLossForward");
    requireOperandMatchesOutput(output, label, "label", "mseLossForward");
    switch (output->quantization->type) {
    case FLOAT32:
        requireFloat32Operand(label, "label", "mseLossForward");
        return mseLossForwardFloat(output, label, reduction);
    case SYM_INT32:
    case BFP:
        return mseLossForwardFakeQuant(output, label, reduction, layerExecScratch(exec));
    default:
        PRINT_ERROR("mseLossForward: model-output dtype %d not supported "
                    "(FLOAT32/SYM_INT32/BFP)",
                    (int)output->quantization->type);
        exit(1);
    }
}

void mseLossBackwardFloat(tensor_t *modelOutput, tensor_t *label, tensor_t *result) {
    size_t numberOfElements = calcNumberOfElementsByTensor(modelOutput);
    float *modelOutputArray = (float *)modelOutput->data;
    float *labelArray = (float *)label->data;
    float *resultArray = (float *)result->data;

    for (size_t i = 0; i < numberOfElements; i++) {
        resultArray[i] = 2.0f * (modelOutputArray[i] - labelArray[i]);
    }
}

/* Backward twin of mseLossForwardFakeQuant: the float core writes a write-only row, and the
 * final convertTensor requantizes the raw grad into the result's own grid, drawing from rs. The
 * three rows live in scratch, or on the stack when scratch is NULL. */
static void mseLossBackwardFakeQuant(tensor_t *modelOutput, tensor_t *label, tensor_t *result,
                                     rngStream_t *rs, odtScratch_t *scratch) {
    size_t numberOfElements = calcNumberOfElementsByTensor(modelOutput);

    size_t stackBytes = scratch != NULL ? 1 : numberOfElements * sizeof(float);
    uint8_t modelOutputStack[stackBytes];
    uint8_t labelStack[stackBytes];
    uint8_t resultStack[stackBytes];
    uint8_t *modelOutputFloatData = modelOutputStack;
    uint8_t *labelFloatData = labelStack;
    uint8_t *resultFloatData = resultStack;
    size_t mark = 0;
    if (scratch != NULL) {
        size_t row = odtScratchRound(numberOfElements * sizeof(float));
        mark = odtScratchMark(scratch);
        modelOutputFloatData = odtScratchTake(scratch, 3 * row, "mseLossBackward");
        labelFloatData = modelOutputFloatData + row;
        resultFloatData = modelOutputFloatData + 2 * row;
    }

    tensor_t modelOutputFloat;
    quantization_t modelOutputFloatQ;
    initFloat32Quantization(&modelOutputFloatQ);
    setTensorValuesForConversion(modelOutputFloatData, &modelOutputFloatQ, modelOutput,
                                 &modelOutputFloat);
    convertTensor(modelOutput, &modelOutputFloat, NULL);

    tensor_t labelFloat;
    quantization_t labelFloatQ;
    initFloat32Quantization(&labelFloatQ);
    setTensorValuesForConversion(labelFloatData, &labelFloatQ, label, &labelFloat);
    convertTensor(label, &labelFloat, NULL);

    tensor_t resultFloat;
    quantization_t resultFloatQ;
    initFloat32Quantization(&resultFloatQ);
    setTensorValuesForConversion(resultFloatData, &resultFloatQ, result, &resultFloat);

    mseLossBackwardFloat(&modelOutputFloat, &labelFloat, &resultFloat);

    convertTensor(&resultFloat, result, rs);
    if (scratch != NULL) {
        odtScratchRelease(scratch, mark);
    }
}

void mseLossBackward(tensor_t *modelOutput, tensor_t *label, tensor_t *result,
                     const layerExec_t *exec) {
    requireBatchedOutput(modelOutput, "model output", "mseLossBackward");
    requireOperandMatchesOutput(modelOutput, label, "label", "mseLossBackward");
    requireOperandMatchesOutput(modelOutput, result, "result (grad wire)", "mseLossBackward");
    qtype_t modelOutputQType = modelOutput->quantization->type;
    rngStream_t lossStorage;

    switch (modelOutputQType) {
    case FLOAT32:
        requireFloat32Operand(label, "label", "mseLossBackward");
        requireFloat32Operand(result, "result (grad wire)", "mseLossBackward");
        mseLossBackwardFloat(modelOutput, label, result);
        break;
    case SYM_INT32:
    case BFP:
        mseLossBackwardFakeQuant(
            modelOutput, label, result,
            layerExecPurposeStream(exec, RNG_TAG_BACKWARD, RNG_TAG_LOSS, &lossStorage),
            layerExecScratch(exec));
        break;
    default:
        PRINT_ERROR("mseLossBackward: model-output dtype %d not supported "
                    "(FLOAT32/SYM_INT32/BFP)",
                    (int)modelOutputQType);
        exit(1);
    }
}

float computeMeanScaleMSE(size_t totalSamples, tensor_t *modelOutput) {
    requireBatchedOutput(modelOutput, "label view", "computeMeanScaleMSE");
    size_t microbatch = modelOutput->shape->dimensions[0];
    size_t numFeaturesPerSample = calcNumberOfElementsByTensor(modelOutput) / microbatch;
    return 1.0f / (float)(totalSamples * numFeaturesPerSample);
}

size_t computeMeanDivisorMSE(size_t totalSamples, tensor_t *modelOutput) {
    requireBatchedOutput(modelOutput, "label view", "computeMeanDivisorMSE");
    size_t microbatch = modelOutput->shape->dimensions[0];
    return totalSamples * (calcNumberOfElementsByTensor(modelOutput) / microbatch);
}

/* The fake-quant arms' float rows, each rounded on its own. */
static size_t mseFloatRows(const tensor_t *t, size_t rows) {
    return rows * odtScratchRound(calcNumberOfElementsByTensor((tensor_t *)t) * sizeof(float));
}

size_t mseLossForwardScratchBytes(const tensor_t *output, const tensor_t *label) {
    (void)label;
    return output->quantization->type == FLOAT32 ? 0 : mseFloatRows(output, 2);
}

size_t mseLossBackwardScratchBytes(const tensor_t *modelOutput, const tensor_t *label,
                                   const tensor_t *result) {
    (void)label;
    (void)result;
    return modelOutput->quantization->type == FLOAT32 ? 0 : mseFloatRows(modelOutput, 3);
}
