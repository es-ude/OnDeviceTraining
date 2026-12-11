#ifndef LOSSFUNCTION_H
#define LOSSFUNCTION_H

#include <stddef.h>

#include "LossType.h"
#include "Tensor.h"

/* Pointer-only use: the identical typedef lives in LayerExec.h (C11 allows the
 * repetition), so this header needs no RNG include path. */
typedef struct layerExec layerExec_t;

typedef enum reduction { REDUCTION_SUM, REDUCTION_MEAN } reduction_t;

typedef struct lossConfig {
    lossFuncType_t funcType;
    reduction_t backwardReduction;
    tensor_t *classWeights; /* not consumed: weighted loss is unsupported */
} lossConfig_t;

/* Convenience initializer. Returns {funcType, REDUCTION_MEAN, NULL}.
 * forwardReduction is intentionally NOT a config field — it is a per-call parameter
 * on aggregators. trainingRun hardcodes REDUCTION_MEAN to keep train/eval comparability. */
lossConfig_t defaultLossConfig(lossFuncType_t funcType);

/*! Per-microbatch forward.
 *
 * Reduction-aware; PyTorch-parity for both MEAN and SUM.
 *
 * \param modelOutput  Tensor of shape [B, ...], rank >= 2 with at least one
 *                     element (B = microbatch dim). Always explicit: the
 *                     training loop passes [1, ...] views (microBatchSize 1)
 *                     or [m, ...] stacks; see docs/conventions/loss.md,
 *                     "Microbatch shape".
 * \param label        Same rank and dimensions as modelOutput (enforced).
 * \param reduction    REDUCTION_MEAN ⇒ per-microbatch mean over own elements;
 *                     REDUCTION_SUM  ⇒ per-microbatch raw sum.
 * \return Per-microbatch scalar loss value.
 *
 * Contract, enforced by every dispatcher: modelOutput has rank >= 2
 * and at least one element, and the label has modelOutput's rank and dimensions
 * (orderOfDimensions is not compared). MSE: a FLOAT32 modelOutput requires FLOAT32
 * label and backward result storage; CrossEntropy dequantizes another label dtype and
 * requantizes its gradient into another result dtype. All microbatches in one macro batch
 * must have equal B (uniform microbatch size assumption — see
 * docs/conventions/loss.md, "Loss API: microbatch contracts"). */
typedef float (*lossFwdFn_t)(tensor_t *modelOutput, tensor_t *label, reduction_t reduction,
                             const layerExec_t *exec);

/*! Per-microbatch backward.
 *
 * Writes raw per-element gradient (no batchSize/reduction divisor).
 * Macro-batch scaling is applied at the optimizer step via
 * scaleOptimizerGradientsMean(optimizer, computeMeanDivisor(...), updateKey) in
 * trainingEpochDefault when backwardReduction == REDUCTION_MEAN.
 *
 * \param modelOutput  Same shape contract as forward.
 * \param label        Same rank and dimensions as modelOutput (enforced).
 * \param result       Output buffer (same shape) for the raw per-element grad.
 * \param exec         The context of the layer position after the last layer
 *                     (the layer key); NULL = no randomness. */
typedef void (*lossBwdFn_t)(tensor_t *modelOutput, tensor_t *label, tensor_t *result,
                            const layerExec_t *exec);

/* Per-loss MEAN-reduction scale factor (PyTorch parity).
 * Only called when backwardReduction == REDUCTION_MEAN.
 * Each loss family derives numFeaturesPerSample from the model output
 * shape itself (B = dimensions[0], F = numElements / B), so the caller
 * does not need to know about microbatch-vs-feature dimensions:
 *   MSE: 1 / (totalSamples × F)
 *   CE:  1 / totalSamples (modelOutput unused)
 *
 * Contract on modelOutput: a `[B, ...]` tensor (rank >= 2, at least one
 * element) whose dims[0] is the batch axis; computeMeanScaleMSE fails fast
 * otherwise, computeMeanScaleCE never reads it. The in-tree callers
 * (trainingEpochDefault, examples/kws_raw/trace_c.c) do not pass the model
 * output itself -- they pass the batchViewOf view of the first sample's
 * label, so for MSE this is dims[0] of the LABEL's [1, ...]
 * view, not the model's output tensor. */
typedef float (*computeMeanScaleFn_t)(size_t totalSamples, tensor_t *modelOutput);

/* The same mean as an INTEGER divisor D (MSE: totalSamples x F, CE:
 * totalSamples; computeMeanScale = 1.0f / (float)D, bit for bit), same
 * modelOutput contract. trainingEpochDefault hands it to
 * scaleOptimizerGradientsMean, whose BFP arm derives 1/D in integer
 * arithmetic (bfpScalarFromCount) instead of from the float. */
typedef size_t (*computeMeanDivisorFn_t)(size_t totalSamples, tensor_t *modelOutput);

/* The sizing functions of a loss: the exact peak bytes the matching forward or backward call
 * takes from its region (exec->scratch) for these headers, under the contract on
 * opForwardScratchFn_t (OpTable.h): pure, headers only, callable at any time.
 * - label known: exact for that label.
 * - label NULL (unknown: a scheduler's init sees none): the bound over the label dtypes this
 *   loss accepts for this output dtype (a FLOAT32 MSE head accepts FLOAT32 only: 0).
 * - No loss runs (inference() on a DAG, an eval-only scheduler without a loss): the caller does
 *   not call them; the step takes 0. */
typedef size_t (*lossFwdScratchFn_t)(const tensor_t *modelOutput, const tensor_t *label);
typedef size_t (*lossBwdScratchFn_t)(const tensor_t *modelOutput, const tensor_t *label,
                                     const tensor_t *result);

typedef struct lossFunctions {
    lossFwdFn_t forward;
    lossBwdFn_t backward;
    computeMeanScaleFn_t computeMeanScale;
    computeMeanDivisorFn_t computeMeanDivisor;
    lossFwdScratchFn_t forwardScratch;
    lossBwdScratchFn_t backwardScratch;
} lossFunctions_t;

extern lossFunctions_t lossFunctions[];

#endif // LOSSFUNCTION_H
