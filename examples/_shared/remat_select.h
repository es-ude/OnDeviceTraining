#ifndef EXAMPLES_SHARED_REMAT_SELECT_H
#define EXAMPLES_SHARED_REMAT_SELECT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "Layer.h"
#include "LossFunction.h"
#include "Model.h"
#include "RematScheduler.h"
#include "Tensor.h"

/* The examples' start-up choice of the training call's memory scheme (#4).
 * REMAT_STORAGE (arena | heap) picks the storage scheme, REMAT_PLAN the plan,
 * DRY_PLAN=1 prints the plan and stops. REMAT_BUDGET_B=<bytes> (with
 * REMAT_STORAGE=arena) stops the run when the scheduler is built, before its
 * first training call, if the arena is larger. DUMP_PROBLEM=1, on its own,
 * writes the model as the planner's problem file (JSON on stdout, its hash on
 * stderr) and stops; the planner answers with a REMAT_PLAN and a
 * REMAT_BUDGET_B. REMAT_PLAN is store_all | liveness, or a recompute plan
 * that keeps some activations and recomputes the others in
 * the backward pass: retain:<j>[,<j>...] keeps the outputs ACT j of the
 * listed layers (1 <= j <= n, ascending); retain:sqrt keeps ACT j for every
 * j < n divisible by k = ceil(sqrt(n)) (Chen et al. 2016, "Training deep nets
 * with sublinear memory cost"); retain:speed keeps the output of every Linear,
 * Conv1d and Conv1dTransposed layer (the outputs of the expensive ops, the
 * "speed" choice of the cybertronai gradient-checkpointing package). Both
 * presets also keep what the plan may not drop: every ACT a node other than
 * the next one reads, and every tracked BatchNorm1d's output. A
 * recompute plan always keeps ACT n too: the loss reads it right after the
 * last forward writes it, so dropping it saves nothing. Any of them may end
 * in +inplace (liveness+inplace, retain:3,7+inplace): a ReLU, Dropout or
 * Flatten backward then writes its gradient into the bytes of the gradient
 * it reads, where both have one dtype (FLOAT32 or SYM_INT32) and one size;
 * the gradients stay the same bytes, the peak may fall. With none of the
 * variables set a trainer passes no scheduler, so the training call runs its
 * own default plan. A trainer keeps the scheduler on main's stack and deinits
 * it at the end. */
#define REMAT_SELECT_MAX_LAYERS 64u

typedef enum rematRetainForm {
    REMAT_RETAIN_LIST = 0, /* retain:<j>[,<j>...] */
    REMAT_RETAIN_SQRT,     /* retain:sqrt */
    REMAT_RETAIN_SPEED,    /* retain:speed */
} rematRetainForm_t;

typedef struct rematSelection {
    bool chosen;        /* any of the five variables is set */
    bool dryPlan;       /* DRY_PLAN=1 */
    bool dumpProblem;   /* DUMP_PROBLEM=1 */
    size_t budgetBytes; /* REMAT_BUDGET_B; 0 = unset */
    rematSchedulerType_t storage;
    rematPlanSpec_t plan;         /* plan.retain stays NULL: rematSelectInit resolves the mask */
    size_t modelSize;             /* the n rematSelectFromEnv checked the plan against */
    rematRetainForm_t retainForm; /* REMAT_PLAN_RETAIN_LIST only */
    bool retain[REMAT_SELECT_MAX_LAYERS + 1u]; /* retain:<j>...: the listed ACTs and ACT n */
} rematSelection_t;

/* A missing REMAT_STORAGE means heap, a missing REMAT_PLAN the training
 * call's default plan, a missing REMAT_BUDGET_B no budget; an empty value of
 * any of the five variables counts as missing, as for LOG_PATH and
 * BIT_PARITY. An unknown value, a retain list that is not ascending in
 * 1..modelSize, a recompute plan for a model of more than
 * REMAT_SELECT_MAX_LAYERS layers, a REMAT_BUDGET_B that is not a byte count in
 * 1..SIZE_MAX or comes without REMAT_STORAGE=arena, and a DUMP_PROBLEM=1 next
 * to any other of the variables print the reason to stderr and return false;
 * call it before any data is loaded, with the model's layer count. */
bool rematSelectFromEnv(rematSelection_t *sel, size_t modelSize);

/* The mask a recompute plan gets, m->numLayers + 1 entries: retain:<j>... as
 * listed (it reads nothing of m but numLayers, so it accepts a NULL
 * m->layers; a list that drops a buffer C must keep stops at init with C's
 * reason), retain:sqrt and retain:speed resolved against the model, each
 * plus every ACT a node other than the next one reads (read from the wiring)
 * and every output of a layer whose forward updates state (a tracked,
 * unfrozen BatchNorm1d); retain[m->numLayers] is always true. */
void rematSelectRetainMask(const rematSelection_t *sel, const model_t *m, bool *retain);

/* Builds the chosen scheduler into s, keyed to inputLike (the [1, ...sample
 * shape] view of one training sample). A recompute plan
 * read for another layer count prints the mismatch and returns false before
 * s is touched. With REMAT_BUDGET_B set, an arena larger than the budget (the
 * arena only, not the metadata) prints both numbers to stderr, deinits s and
 * returns false; an arena equal to it fits. */
bool rematSelectInit(rematScheduler_t *s, const rematSelection_t *sel, const char *example,
                     const model_t *m, lossConfig_t loss, const tensor_t *inputLike);

/* The one-line plan report of DRY_PLAN=1: the plan as selected, then the
 * scheduler's numbers. */
void rematSelectPrintPlan(FILE *f, const char *example, const rematSelection_t *sel,
                          const rematScheduler_t *s);

/* The run log's config keys of a chosen scheme, each preceded by ", "
 * ("remat_storage", "remat_plan"); nothing when none was chosen. A retain
 * list is logged with ACT n added (retain:3,7,12); the presets by name. With
 * REMAT_BUDGET_B set, "wire_budget_b" (the budget) and "wire_cost_model"
 * ("mac", the unit of the plan's cost numbers) follow. */
void rematSelectPrintConfigKeys(FILE *f, const rematSelection_t *sel);

/* FNV-1a 64 of bytes[0..n), continued from state; a hash starts from
 * REMAT_PROBLEM_HASH_BASIS. The problem hash is this over every byte the dump
 * writes, its final newline included, so a planner recomputes it from the
 * file's bytes. */
#define REMAT_PROBLEM_HASH_BASIS UINT64_C(0xcbf29ce484222325)
uint64_t rematSelectProblemHash(uint64_t state, const char *bytes, size_t n);

/* DUMP_PROBLEM=1: the model as the planner's problem, schema version 0, one
 * JSON line to json: the input's shape (batch 1) and dtype, the loss, and per
 * layer its type, frozen flag, output shape at batch 1, output and gradient
 * dtypes as written in its config, and the cost operand the forward-cost
 * class reads beyond the element counts (macPerElement for Conv1d and Linear,
 * kernel for the pools), and, for non-chain models only, as its last key the
 * buffer ids it reads, inputs (0 = the model input, j + 1 = node j). Then
 * "PROBLEM_HASH fnv1a64=<16 hex digits>\n" to hashLine. It writes the layer
 * types and dtypes the example trainers use (Conv1d, ReLU, MaxPool1d,
 * AvgPool1d, AdaptiveAvgPool1d, BatchNorm1d, Dropout, Flatten, Linear,
 * Softmax, Add; FLOAT32), with a BatchNorm1d's trackRunningStats as
 * configured (every other type writes false); a BatchNorm1d without affine
 * parameters has no C reference run and is refused, naming the node;
 * everything else is refused by name: it, an input not at batch 1 or of rank
 * above 8, and an unknown loss print the reason to stderr and return false
 * before a byte is written. A failed write of the problem prints its reason
 * and returns false without the hash line; a failed write of the hash line
 * returns false with no message (the trainers write it to stderr, so no
 * stream is left to name it on). A malformed wiring is a caller error, not a
 * refusal: it exits naming rematSelectDumpProblem, after the refusals above
 * and before a byte is written. */
bool rematSelectDumpProblem(FILE *json, FILE *hashLine, const model_t *m, lossConfig_t loss,
                            const tensor_t *inputLike);

#endif // EXAMPLES_SHARED_REMAT_SELECT_H
