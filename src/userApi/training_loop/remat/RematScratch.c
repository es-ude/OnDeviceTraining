#define SOURCE_FILE "REMAT_SCRATCH"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "AddLayer.h"
#include "Common.h"
#include "LossFunction.h"
#include "Model.h"
#include "OpTable.h"
#include "RematPlan.h"
#include "RematScheduler.h"
#include "RematScratch.h"
#include "Scratch.h"
#include "Tensor.h"

#ifdef ODT_REMAT_VERIFY
static const char *stepKindName(uint8_t kind) {
    switch (kind) {
    case REMAT_STEP_FORWARD:
        return "FORWARD";
    case REMAT_STEP_LOSS_FORWARD:
        return "LOSS_FORWARD";
    case REMAT_STEP_LOSS_BACKWARD:
        return "LOSS_BACKWARD";
    case REMAT_STEP_BACKWARD:
        return "BACKWARD";
    case REMAT_STEP_REFORWARD:
        return "REFORWARD";
    default:
        return "SUM";
    }
}
#endif

size_t rematStepScratchBytes(const model_t *m, const lossFuncType_t *lt, const rematStep_t *st,
                             const rematOperands_t *op, const tensor_t *label, bool measure) {
    switch (st->kind) {
    case REMAT_STEP_FORWARD:
    case REMAT_STEP_REFORWARD: {
        layer_t *layer = m->layers[st->layer];
        if (measure && (opFunctions[layer->type].measurable & OP_MEASURE_FORWARD) != 0u) {
            return opForwardScratchBytesMeasured(layer, op->in, op->k, op->out);
        }
        return opForwardScratchBytes(layer, op->in, op->k, op->out);
    }
    case REMAT_STEP_BACKWARD: {
        layer_t *layer = m->layers[st->layer];
        if (measure && (opFunctions[layer->type].measurable & OP_MEASURE_BACKWARD) != 0u) {
            return opBackwardScratchBytesMeasured(layer, op->in, op->k, op->dy, op->dx, op->dxMode);
        }
        return opBackwardScratchBytes(layer, op->in, op->k, op->dy, op->dx, op->dxMode);
    }
    case REMAT_STEP_LOSS_FORWARD:
        return lt == NULL ? 0u : lossFunctions[*lt].forwardScratch(op->in[0], label);
    case REMAT_STEP_LOSS_BACKWARD:
        return lt == NULL ? 0u : lossFunctions[*lt].backwardScratch(op->in[0], label, op->out);
    default: /* REMAT_STEP_SUM */
        return addAccumulateScratchBytes(op->in[0], op->out);
    }
}

/* "no loss" or "loss type N", for the eval loss message. */
static void lossName(char *buf, size_t n, bool has, lossFuncType_t lt) {
    if (has) {
        snprintf(buf, n, "loss type %u", (unsigned)lt);
    } else {
        snprintf(buf, n, "no loss");
    }
}

void rematRequireEvalLoss(const rematScheduler_t *s, const lossFuncType_t *lt, const char *caller) {
    if (!s->wires->evalOnly) {
        return;
    }
    bool runs = lt != NULL;
    if (runs == s->hasEvalLoss && (!runs || *lt == s->evalLossType)) {
        return;
    }
    char sized[24];
    char called[24];
    lossName(sized, sizeof sized, s->hasEvalLoss, s->evalLossType);
    lossName(called, sizeof called, runs, runs ? *lt : MSE);
    PRINT_ERROR("%s: eval-only scheduler sized for %s, the call runs %s; init it with that loss "
                "(rematHeapInitEval)",
                caller, sized, called);
    exit(1);
}

/* The max over a program's steps. Under ODT_REMAT_VERIFY a measured size must equal the
 * function's, step by step. */
static size_t programScratchBytes(const rematScheduler_t *s, const model_t *m,
                                  const lossFuncType_t *lt, const rematProgram_t *p) {
    size_t need = 0;
    for (size_t k = 0; k < p->numSteps; k++) {
        const rematStep_t *st = &p->steps[k];
        rematOperands_t op;
        rematStepOperands(s->wires, p, st, &op);
        size_t bytes = rematStepScratchBytes(m, lt, st, &op, NULL, s->measureScratch);
#ifdef ODT_REMAT_VERIFY
        size_t byFunction =
            s->measureScratch ? rematStepScratchBytes(m, lt, st, &op, NULL, false) : bytes;
        if (byFunction != bytes) {
            PRINT_ERROR("rematPlanScratchBytes: remat[%s] step %s (layer %u) measured %zu B, its "
                        "sizing function says %zu B",
                        s->fns->name, stepKindName(st->kind), (unsigned)st->layer, bytes,
                        byFunction);
            exit(1);
        }
#endif
        need = odtScratchMax(need, bytes);
    }
    return need;
}

size_t rematPlanScratchBytes(rematScheduler_t *s, const model_t *m, const lossFuncType_t *lt,
                             const tensor_t *inputLike) {
    if (s->fns == NULL || s->wires == NULL || s->plan == NULL) {
        PRINT_ERROR("rematPlanScratchBytes: scheduler not initialised (never initialised, or "
                    "deinitialised)");
        exit(1);
    }
    if (s->inCall) {
        PRINT_ERROR("rematPlanScratchBytes: inside a call of scheduler '%s' (between rematBegin "
                    "and rematEnd)",
                    s->fns->name);
        exit(1);
    }
    rematWireTable_t *t = s->wires;
    if (t->evalOnly) {
        rematRequireEvalLoss(s, lt, "rematPlanScratchBytes");
    } else if (lt == NULL) {
        PRINT_ERROR("rematPlanScratchBytes: training scheduler '%s' runs a loss; pass its type",
                    s->fns->name);
        exit(1);
    }
    /* The bind restarts the table's live accounting, which the report reads between calls. */
    size_t observedPeakLiveBytes = t->observedPeakLiveBytes;
    rematMode_t mode = t->evalOnly ? REMAT_MODE_EVAL : REMAT_MODE_TRAIN;
    /* An eval-only bind keys no loss type, so any value does. */
    rematWireTableBind(t, m, lt != NULL ? *lt : MSE, mode, (tensor_t *)inputLike);
    size_t need = 0;
    if (mode == REMAT_MODE_TRAIN) {
        rematWireTableDeriveInherited(t);
        need = programScratchBytes(s, m, lt, &s->plan->train);
    }
    need = odtScratchMax(need, programScratchBytes(s, m, lt, &s->plan->eval));
    rematWireTableUnbind(t);
    t->observedPeakLiveBytes = observedPeakLiveBytes;
    return need;
}

#ifdef ODT_REMAT_VERIFY
void rematScratchVerifyStep(const rematScheduler_t *s, const rematStep_t *st, size_t need) {
    if (s->scratch.peak != need) {
        PRINT_ERROR("remat[%s]: scratch verify: step %s (layer %u) planned %zu B, observed %zu B",
                    s->fns->name, stepKindName(st->kind), (unsigned)st->layer, need,
                    s->scratch.peak);
        exit(1);
    }
}
#endif
