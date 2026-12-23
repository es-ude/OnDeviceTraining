#ifndef LR_SCHEDULER_H
#define LR_SCHEDULER_H

#include <stddef.h>

#include "Optimizer.h"

/*! Learning-rate schedulers with PyTorch-parity semantics.
 *
 * Caller-owned struct, zero allocation. `baseLr` is captured ONCE at init
 * (via the optimizer vtable's getLr); every lrSchedulerStep() computes the
 * closed form FROM baseLr and overwrites the optimizer LR absolutely —
 * never compounding on the possibly-mutated current value.
 *
 * Stepping is boundary-agnostic: trainingRun steps once per epoch (after
 * the epoch callback), or once per optimizer step with
 * trainingRunOptions_t.lrStepPerOptimizerStep; hand-rolled loops may call
 * lrSchedulerStep() at any boundary. `lastEpoch` counts step() calls,
 * exactly like PyTorch's last_epoch. After init (lastEpoch == 0) the LR
 * equals baseLr for STEP_LR, EXPONENTIAL_LR, and COSINE_ANNEALING_LR,
 * matching PyTorch after construction. LINEAR_WARMUP_LR and
 * WARMUP_COSINE_LR write their lastEpoch-0 value through setLr at init
 * instead: baseLr*startFactor and 0 — see their init doc comments.
 *
 * Schedule scalars are computed in double (pow/cos) and cast to float only
 * when written through setLr — mirroring PyTorch's float64 scheduler math
 * feeding float32 kernels. */

typedef enum {
    STEP_LR,
    EXPONENTIAL_LR,
    COSINE_ANNEALING_LR,
    LINEAR_WARMUP_LR,
    WARMUP_COSINE_LR
} lrSchedulerType_t;

typedef struct lrScheduler {
    lrSchedulerType_t type;
    optimizer_t *optimizer;
    float baseLr;
    size_t lastEpoch;
    union {
        struct {
            size_t stepSize;
            float gamma;
        } stepLr;
        struct {
            float gamma;
        } exponentialLr;
        struct {
            size_t tMax;
            float etaMin;
        } cosineAnnealingLr;
        struct {
            size_t warmupEpochs;
            float startFactor;
            /* Caller-owned, NULLABLE. If NULL, LR holds at baseLr once
             * lastEpoch >= warmupEpochs (torch LinearLR-alone parity). Must
             * already be initialized (its own ...Init call made) BEFORE
             * linearWarmupLrInit — see that function's doc comment.
             * `struct lrScheduler *`, not `lrScheduler_t *`: the typedef
             * name isn't complete yet at this point in its own definition. */
            struct lrScheduler *main;
        } linearWarmupLr;
        struct {
            size_t warmupSteps;
            size_t totalSteps;
        } warmupCosineLr;
    } params;
} lrScheduler_t;

typedef float (*computeLrFn_t)(const lrScheduler_t *sched);

typedef struct lrSchedulerFunctions {
    computeLrFn_t computeLr;
} lrSchedulerFunctions_t;

extern lrSchedulerFunctions_t lrSchedulerFunctions[];

/*! lr = baseLr * gamma^floor(lastEpoch / stepSize)  (torch StepLR) */
void stepLrInit(lrScheduler_t *sched, optimizer_t *optimizer, size_t stepSize, float gamma);

/*! lr = baseLr * gamma^lastEpoch  (torch ExponentialLR) */
void exponentialLrInit(lrScheduler_t *sched, optimizer_t *optimizer, float gamma);

/*! lr = etaMin + (baseLr - etaMin) * (1 + cos(pi * lastEpoch / tMax)) / 2
 *  (torch CosineAnnealingLR closed form; periodic past tMax).
 *  With parameter groups, the scheduler sets the base LR and each group runs
 *  at lr * its lrMultiplier, so etaMin is scaled per group too -- unlike torch,
 *  where every group decays to the same etaMin. */
void cosineAnnealingLrInit(lrScheduler_t *sched, optimizer_t *optimizer, size_t tMax, float etaMin);

/*! lr = baseLr * (startFactor + (1 - startFactor) * lastEpoch / warmupEpochs) during warmup.
 *  Warm up from baseLr*startFactor to baseLr, then evaluate mainSched at the local
 *  post-warmup epoch (lastEpoch - warmupEpochs), or hold baseLr when NULL (torch
 *  SequentialLR(LinearLR, mainSched) parity). Requires warmupEpochs >= 1, finite
 *  startFactor in [0, 1], and mainSched wired to the same optimizer. Initialize mainSched
 *  first, against the same optimizer, so it captures the original LR; this order is not
 *  checked. Initialization immediately writes the warmup LR.
 *  At startFactor 0 the first update runs at LR 0, so step it per optimizer step: stepped per
 *  epoch, the whole first epoch trains nothing. torch's LinearLR needs start_factor > 0; a
 *  PyTorch twin uses LambdaLR there. */
void linearWarmupLrInit(lrScheduler_t *sched, optimizer_t *optimizer, size_t warmupEpochs,
                        float startFactor, lrScheduler_t *mainSched);

/*! lr = baseLr * (min(1, lastEpoch / warmupSteps) * (cos(pi * lastEpoch / totalSteps) + 1) / 2)
 *  (torch LambdaLR with that factor; the Keyword Transformer recipe). Meant to be stepped once
 *  per optimizer step (trainingRunOptions_t.lrStepPerOptimizerStep): update j then runs at
 *  lr(j), so update 0 runs at LR 0. Init writes lr(0) = 0 through setLr. Requires
 *  1 <= warmupSteps <= totalSteps. Not clamped: past totalSteps the cosine climbs again, so
 *  size totalSteps to the run's optimizer-step count. */
void warmupCosineLrInit(lrScheduler_t *sched, optimizer_t *optimizer, size_t warmupSteps,
                        size_t totalSteps);

/*! lastEpoch++ -> computeLr -> setLr through the optimizer vtable. */
void lrSchedulerStep(lrScheduler_t *sched);

#endif // LR_SCHEDULER_H
