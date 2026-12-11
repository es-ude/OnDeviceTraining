#define SOURCE_FILE "LOSS_FUNCTION"

#include "LossFunction.h"
#include "CrossEntropy.h"
#include "MSE.h"

lossFunctions_t lossFunctions[] = {
    [MSE] = {.forward = mseLossForward,
             .backward = mseLossBackward,
             .computeMeanScale = computeMeanScaleMSE,
             .computeMeanDivisor = computeMeanDivisorMSE,
             .forwardScratch = mseLossForwardScratchBytes,
             .backwardScratch = mseLossBackwardScratchBytes},
    [CROSS_ENTROPY] = {.forward = crossEntropyForward,
                       .backward = crossEntropySoftmaxBackward,
                       .computeMeanScale = computeMeanScaleCE,
                       .computeMeanDivisor = computeMeanDivisorCE,
                       .forwardScratch = crossEntropyForwardScratchBytes,
                       .backwardScratch = crossEntropySoftmaxBackwardScratchBytes},
};

lossConfig_t defaultLossConfig(lossFuncType_t funcType) {
    lossConfig_t cfg;
    cfg.funcType = funcType;
    cfg.backwardReduction = REDUCTION_MEAN;
    cfg.classWeights = NULL;
    return cfg;
}
