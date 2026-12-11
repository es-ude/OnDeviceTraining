#ifndef MSE_H
#define MSE_H

#include "LossFunction.h"
#include "Tensor.h"

float mseLossForward(tensor_t *output, tensor_t *label, reduction_t reduction,
                     const layerExec_t *exec);

void mseLossBackwardFloat(tensor_t *modelOutput, tensor_t *label, tensor_t *result);

void mseLossBackward(tensor_t *modelOutput, tensor_t *label, tensor_t *result,
                     const layerExec_t *exec);

/* The lossFunctions_t sizing functions (the contract is on lossFwdScratchFn_t). The label never
 * changes the size: a FLOAT32 head accepts a FLOAT32 label only. */
size_t mseLossForwardScratchBytes(const tensor_t *output, const tensor_t *label);
size_t mseLossBackwardScratchBytes(const tensor_t *modelOutput, const tensor_t *label,
                                   const tensor_t *result);

/* Per-loss MEAN-reduction scale factor (PyTorch parity).
 *
 * Returns 1 / (totalSamples * numFeaturesPerSample) for MSE, where
 * numFeaturesPerSample is derived from the model output's shape:
 * numElements(modelOutput) / dimensions[0]. Fails fast unless modelOutput
 * has rank >= 2 and at least one element, so dimensions[0] is
 * never 0.
 *
 * Caller must check backwardReduction == REDUCTION_MEAN before invoking. */
float computeMeanScaleMSE(size_t totalSamples, tensor_t *modelOutput);
/* The integer mean divisor totalSamples * F; computeMeanScaleMSE = 1.0f / (float)it. */
size_t computeMeanDivisorMSE(size_t totalSamples, tensor_t *modelOutput);

#endif // MSE_H
