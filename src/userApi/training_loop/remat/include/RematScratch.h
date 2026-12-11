#ifndef ODT_REMAT_SCRATCH_H
#define ODT_REMAT_SCRATCH_H

#include <stdbool.h>
#include <stddef.h>

#include "LossFunction.h"
#include "Model.h"
#include "RematPlan.h"
#include "RematScheduler.h"
#include "Tensor.h"

/* The scheduler's scratch sizing, shared by the inits (rematPlanScratchBytes) and the drivers'
 * per-step verify. Every size is one a step's call takes from &s->scratch. */

/* The bytes step st takes on operands op. lt NULL: no loss runs, so LOSS_* steps take 0; else
 * the loss's sizing function with label (NULL: the label unknown, the bound over the labels the
 * loss accepts). measure: a FORWARD, REFORWARD or BACKWARD step whose row has its direction's
 * measurable bit is sized by running its walk (op*ScratchBytesMeasured); every other step by
 * its function. SUM steps are addAccumulate's. */
size_t rematStepScratchBytes(const model_t *m, const lossFuncType_t *lt, const rematStep_t *st,
                             const rematOperands_t *op, const tensor_t *label, bool measure);

/* On an eval-only scheduler: exits naming both types unless lt is the loss its block was sized
 * for (NULL: none). A training scheduler keys its loss at the bind instead, so nothing happens. */
void rematRequireEvalLoss(const rematScheduler_t *s, const lossFuncType_t *lt, const char *caller);

#ifdef ODT_REMAT_VERIFY
/* After the step ran and before rematDone folds its peak: exits naming the step kind, the
 * layer, the planned and the observed bytes unless the region's peak is exactly need. */
void rematScratchVerifyStep(const rematScheduler_t *s, const rematStep_t *st, size_t need);
#endif

#endif // ODT_REMAT_SCRATCH_H
