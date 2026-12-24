#ifndef TRAINING_EPOCH_DEFAULT_H
#define TRAINING_EPOCH_DEFAULT_H

#include "TrainingLoopApi.h"

/*! One epoch: datasetSize / batchSize macro batches, each trained by
 *  trainingBatchDefault in chunks of microBatchSize rows (0 means 1), then
 *  mean-scaled (backwardReduction == REDUCTION_MEAN), stepped via
 *  optimizerStep and zeroed. Under momentum folding (optimizerSetMomentumFold)
 *  the mean scale becomes optimizerSetFoldDivisor (the loss's mean divisor, 1
 *  under REDUCTION_SUM) and the zeroing becomes optimizerFoldDecay, so the
 *  buffer carries the momentum into the next batch; a batch size that changes
 *  between steps then fails fast. dataLoader->batchSize must be divisible by
 *  microBatchSize, and at microBatchSize > 1 the model must be FLOAT32-only
 *  (trainingRun checks both; a direct caller must too). Fails fast when no batch can
 *  be formed. Returns the mean of the per-batch losses. Derives each batch's
 *  step key and each optimizer update's key from call->rng (call NULLable).
 *  perStepLr (NULLable) is stepped right after every optimizerStep, so update j
 *  runs at the LR the scheduler wrote before it; pass NULL to step per epoch. */
float trainingEpochDefault(const model_t *model, lossConfig_t lossConfig, dataLoader_t *dataLoader,
                           optimizer_t *optimizer, calculateGradsFn_t calculateGradsFn,
                           reduction_t forwardReduction, size_t microBatchSize,
                           const trainingCall_t *call, lrScheduler_t *perStepLr);

#endif // TRAINING_EPOCH_DEFAULT_H
