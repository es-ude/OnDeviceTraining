#ifndef ODT_REMAT_SCHEDULER_H
#define ODT_REMAT_SCHEDULER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "Layer.h"
#include "LossFunction.h"
#include "Model.h"
#include "Scratch.h"
#include "Tensor.h"

/* The remat scheduler's public header: the step, policy, spec and walk types
 * the static plan shares, and the scheduler with its rows (ARENA, HEAP), its
 * const vtable and the rematBegin/Next/Done/End dispatch. */

/* APPEND-ONLY: stored in plan tables and in caller step lists (REMAT_PLAN_SEQUENCE). */
typedef enum rematStepKind {
    REMAT_STEP_FORWARD = 0,   /* layer l: ACT l -> ACT l+1 */
    REMAT_STEP_LOSS_FORWARD,  /* layer == n: output snapshot + loss of ACT n; forward->backward
                                 boundary */
    REMAT_STEP_LOSS_BACKWARD, /* layer == n: ACT n -> GRAD n (the seed) */
    REMAT_STEP_BACKWARD,      /* layer l: (ACT l, the gradient of its output buffer) -> GRAD l;
                                 no dx where its input needs no gradient (grads only) */
    REMAT_STEP_REFORWARD,     /* layer l, during the backward phase: ACT l -> ACT l+1 again, with
                                 FORWARD(l)'s key, for a pending backward step that reads it */
    REMAT_STEP_SUM,           /* layer l: right after BACKWARD(l) wrote its input's gradient to a
                                 PART (l is a later, non-accumulating contributor), adds the PART
                                 into that buffer's GRAD */
} rematStepKind_t;

/* One record, three roles: plan-table entry, the value a row's next() fills
 * in, and the record of a caller's step list. No tensor pointers: the operand
 * slice belongs to the plan, and a row copies the record whole without reading
 * it. A caller's step list sets kind and layer only. The explicit reserved
 * byte keeps the record free of implicit padding on every target. */
typedef struct rematStep {
    uint8_t kind;      /* rematStepKind_t */
    uint8_t numReads;  /* operand slice: the reads first ... */
    uint8_t numWrites; /* ... then the writes */
    uint8_t reserved;  /* 0 */
    uint16_t layer;    /* model index; == modelSize for LOSS_*; the table's wire-count guard
                          implies modelSize < UINT16_MAX */
    uint16_t operands; /* offset into the program's operand pool */
} rematStep_t;
_Static_assert(sizeof(rematStep_t) == 8, "fixed-width step record");

typedef enum rematPlanPolicy {
    REMAT_PLAN_STORE_ALL = 0,
    REMAT_PLAN_LIVENESS,
    REMAT_PLAN_SEQUENCE, /* the caller's TRAIN step list, verbatim; its ranges come from a scan */
    REMAT_PLAN_RETAIN_LIST, /* the ACTs to keep; the plan recomputes the others where read */
} rematPlanPolicy_t;

/* NULL, or a zero-initialised struct, means STORE_ALL (the trainingRunOptions_t
 * zero-initialisation idiom). sequence and sequenceLen belong to
 * REMAT_PLAN_SEQUENCE, retain to REMAT_PLAN_RETAIN_LIST; any other policy with
 * one of them set exits. sequence must point at sequenceLen readable records
 * (C cannot detect a shorter buffer), and 1 <= sequenceLen <= min(UINT16_MAX,
 * 2n + 2 + n(n+1)/2) for a model of n layers. Its records set kind and layer
 * only (zero-initialise them): one with a non-zero numReads, numWrites,
 * reserved or operands exits. retain points at n + 1 flags, retain[j] for ACT
 * j (retain[0] is ignored: the input is the caller's). Both buffers must stay
 * readable and unchanged while the init runs; the plan copies the steps and
 * keeps neither buffer. A dropped ACT that a backward step
 * reads is recomputed just before that step from the nearest ACT below it
 * that is present; the build exits where no REFORWARD may run (a loss
 * backward and no backward layer step) and where that would recompute a
 * BatchNorm1d whose training forward updates its running statistics. On a
 * DAG, retain must keep every ACT j < n that a node other than node j reads
 * (rule F), or the build exits naming it; a SEQUENCE is not bound by F.
 * inPlaceDx exits on a DAG; on a chain, under every policy, it lets the
 * backward of a ReLU, ReLU6, Dropout or Flatten write its dx into the bytes of the
 * gradient it reads when both wires have one dtype, FLOAT32 or SYM_INT32,
 * and equal bytes (BFP wires
 * never share bytes); the plan then keeps one range per chain of such steps.
 * It is a request, not a promise: a step that does not qualify keeps its own
 * bytes, and a model without such a step gets the steps and ranges it gets
 * without inPlaceDx.
 * measureScratch sizes the scratch block by running each pure layer walk on a measuring region
 * instead of calling its sizing function (opFunctions_t.measurable; every other step uses its
 * function). Same size, a cross-check for the functions; a measured init skips executeOp's own
 * operand and target checks, so it does not validate the configs. */
typedef struct rematPlanSpec {
    rematPlanPolicy_t policy;
    const rematStep_t *sequence;
    size_t sequenceLen;
    const bool *retain;
    bool inPlaceDx;
    bool measureScratch;
} rematPlanSpec_t;

/* Which of the plan's programs a call walks. TRAIN = 0: a zero-initialised
 * value means training. */
typedef enum rematMode { REMAT_MODE_TRAIN = 0, REMAT_MODE_EVAL } rematMode_t;

/* The static-plan cursor: step index, next range to open (begin order), next
 * range to close (endOrder). Defined here because the scheduler struct embeds
 * it. */
typedef struct rematWalk {
    size_t step, open, close;
} rematWalk_t;

typedef enum rematSchedulerType {
    REMAT_ARENA = 0,
    REMAT_HEAP
} rematSchedulerType_t; /* APPEND-ONLY */

typedef struct rematWireTable rematWireTable_t; /* RematPlan.h (internal) */
typedef struct rematPlan rematPlan_t;           /* RematPlan.h (internal) */
typedef struct rematScheduler rematScheduler_t;

typedef void (*rematBeginFn_t)(rematScheduler_t *s); /* runs AFTER the shared bind */
typedef bool (*rematNextFn_t)(rematScheduler_t *s, rematStep_t *step); /* false = stream complete */
typedef void (*rematDoneFn_t)(rematScheduler_t *s, const rematStep_t *step);
typedef void (*rematEndFn_t)(rematScheduler_t *s);
typedef void (*rematDeinitFn_t)(rematScheduler_t *s); /* row-private blocks only */

/* Every slot is mandatory for every row (the Optimizer.h wording). */
typedef struct rematSchedulerFunctions {
    const char *name; /* "arena" | "heap": every violation message names the row */
    rematBeginFn_t begin;
    rematNextFn_t next;
    rematDoneFn_t done;
    rematEndFn_t end;
    rematDeinitFn_t deinit;
} rematSchedulerFunctions_t;

/* Indexed by rematSchedulerType_t. const on purpose: flash-resident on the
 * MCU and no mutable module global -- a deliberate deviation from the
 * non-const optimizerFunctions[] / layerFunctions[] / lossFunctions[]. */
extern const rematSchedulerFunctions_t rematSchedulerFunctions[];

/* Caller-owned (stack, static or a struct field); ONE per concurrently
 * running training stream. */
struct rematScheduler {
    rematSchedulerType_t type;
    /* &rematSchedulerFunctions[type], set by the row's init. A test may point
     * its own instance at a decorator table; the driver validates a
     * wrong table like a correct one. */
    const rematSchedulerFunctions_t *fns;
    rematWireTable_t *wires; /* shared buffer table: one reserveMemory block */
    rematPlan_t *plan;       /* shared static plan: one reserveMemory block, placement-free */
    bool inCall;             /* rematBegin..rematEnd; a re-entry guard, NOT a lock */
    rematMode_t mode;        /* the program this call walks: set by rematBegin/rematBeginEval */
    rematWalk_t walk;        /* the static-plan cursor of the current call */
    /* The call protocol, owned by the dispatch for every row: next() handed
     * out `handed`, and done() has not answered it yet. */
    bool handedOut;
    rematStep_t handed;
    union {
        /* ARENA-private (offsets never leave the row). Two blocks: offsets
         * first, placed into and verified, then the arena data block. */
        struct {
            uint8_t *base;          /* the resident arena data block */
            size_t bytes;           /* its size; non-zero from the verified placement on */
            size_t *offsets;        /* [numRanges] */
            size_t peakPlacedBytes; /* the peak of the placed (8-rounded) sums */
        } arena;
    } row;
    /* The one transient region every step of a call takes from: sized at init for the plan's
     * worst step, reserved beside the arena (base NULL when no step takes anything). */
    odtScratch_t scratch;
    size_t observedPeakScratchBytes; /* the current or last call's, folded in by rematDone */
    bool measureScratch;             /* the spec's, for rematPlanScratchBytes */
    /* Eval-only (rematHeapInitEval): the loss the block was sized for; the bind keys no loss
     * there, so the eval driver checks it (rematRequireEvalLoss). */
    bool hasEvalLoss;
    lossFuncType_t evalLossType;
};

/* One init per row (the LrScheduler idiom). A model the table cannot describe,
 * or whose size arithmetic overflows, exits naming it. ARENA also exits on a
 * plan above ODT_REMAT_MAX_RANGES ranges. A successful init reserves exactly
 * its report's arenaBytes + metadataBytes + scratchBytes: the scratch block is
 * sized by rematPlanScratchBytes, from the parameter and grad storage and the
 * BFP group geometry as they are at init, which the bind does not key (see
 * below).
 * Every row (the eval one included) checks the layer configs' arithmetic and wire
 * rules once, here. A bind re-checks the model and wire keys (size, loss, each
 * wire's dtype, bytes and group capacity), not those rules: a changed arithmetic or
 * grouping under an unchanged key goes unseen. After changing a layer's config,
 * deinit and init the scheduler again before the next call. */
void rematArenaInit(rematScheduler_t *s, const model_t *m, lossConfig_t loss,
                    const tensor_t *inputLike, const rematPlanSpec_t *spec);
/* The peer row: table, plan and the scratch block at init; one exactly-sized block per
 * range, reserved when the range opens and freed when it closes. */
void rematHeapInit(rematScheduler_t *s, const model_t *m, lossConfig_t loss,
                   const tensor_t *inputLike, const rematPlanSpec_t *spec);
/* The inference scheduler: a HEAP row for a model without a loss or gradients (a DAG
 * included), so it builds only the ACT wires and the EVAL program. Only rematBeginEval runs on
 * it (rematBegin exits); the loss type it is given is not keyed by the bind. lossType: the loss
 * a caller will run on it, NULL = none (inference); its scratch block is sized for that loss,
 * and a call that runs another loss exits. The caller has validated the
 * model (modelRequireValid, as the inference entries do); it refuses the merge wires
 * rematWireTableInitEval refuses and otherwise initialises like rematHeapInit, always sizing by
 * the functions; its report has the TRAIN numbers 0 and metadataBytes as usual. */
void rematHeapInitEval(rematScheduler_t *s, const model_t *m, const tensor_t *inputLike,
                       const lossFuncType_t *lossType);
/* The scratch need of the plan built at init, against the configs and headers as they are now,
 * in s's sizing mode: binds the table to inputLike, derives the inherited headers, sizes every
 * TRAIN (if any) and EVAL step with the label unknown, and restores the table; the max. Init
 * calls it. A caller may call it again between calls after a change the bind does not key (a
 * requantized parameter, a BFP group size), to learn the size a re-init would reserve; this
 * scheduler keeps its block. A keyed change (shape, frozen, wire dtype, loss) exits at the bind,
 * as a call would, except that an eval-only scheduler binds in EVAL: an inputLike with a smaller
 * dims[0] is admitted and the result is the need at its dims[0]. lt: the scheduler's loss (required
 * on a training scheduler); on an eval-only one the loss it was sized for, NULL for none. Changes
 * no scheduler field and reserves nothing; exits inside a call. */
size_t rematPlanScratchBytes(rematScheduler_t *s, const model_t *m, const lossFuncType_t *lt,
                             const tensor_t *inputLike);
/* NULL-safe and idempotent: the row's blocks (fns->deinit), the scratch block,
 * then the plan and the table. Exits inside a call. */
void rematSchedulerDeinit(rematScheduler_t *s);

/* Feeds the harness keys. A zeroed or deinitialised scheduler reports every
 * field 0. */
typedef struct rematReport {
    rematSchedulerType_t type;
    rematPlanPolicy_t policy;
    size_t numSteps;
    /* Both of the TRAIN program, exact bytes, ACT 0 excluded: the wires peak
     * (the POET x-axis, wires_peak_b) and that of its ACT wires alone
     * (activations_peak_b). */
    size_t peakLiveBytes;
    size_t activationsPeakBytes;
    size_t observedPeakLiveBytes; /* SDK accounting over the last call, every row (P8) */
    /* The three arena fields are 0 under HEAP, which places each range in its own block. */
    size_t arenaBytes;    /* = peakLiveBytes + arenaPadBytes + arenaGapBytes */
    size_t arenaPadBytes; /* peakPlacedBytes - peakLiveBytes (alignment) -> arena_pad_b */
    size_t arenaGapBytes; /* arenaBytes - peakPlacedBytes (placement gap) -> arena_gap_b */
    size_t metadataBytes; /* table block + plan block + the offsets block -> wire_metadata_b */
    /* The TRAIN program's REFORWARD steps (-> refwd_steps) and the forward cost
     * (layerForwardCost, a multiply-accumulate count) of its FORWARD steps
     * (-> forward_cost) and of its REFORWARD steps (-> recompute_cost). */
    size_t refwdSteps;
    size_t forwardCost;
    size_t recomputeCost;
    size_t scratchBytes;             /* the scratch block, the worst step's need at init */
    size_t observedPeakScratchBytes; /* the largest step's take in the last call */
} rematReport_t;
void rematSchedulerReport(const rematScheduler_t *s, rematReport_t *out);

/* THE entry points (the optimizerStep precedent): only drivers call them; raw
 * fns-> calls only in unit tests. rematBegin binds the table (key check,
 * per-bind derivation, ACT 0 = input) before the row's begin; rematEnd
 * unbinds it after the row's end. rematBegin exits on an eval-only
 * scheduler (rematHeapInitEval). Both begins zero the call's observed scratch
 * peak; rematDone folds each step's peak into it. A driver hands every step
 * &s->scratch. */
void rematBegin(rematScheduler_t *s, const model_t *m, lossConfig_t loss, tensor_t *input);
/* An evaluation call on the same instance: the same guards and key check, then
 * the plan's EVAL program (FORWARD and LOSS_FORWARD only); no GRAD header is
 * written. The key check also admits any smaller dims[0] than the key's and runs
 * that shorter input as the no-scheduler path would; trainingRun's stacks lead with their rows,
 * so for them it is an evaluation tail (rematWireTableBind). The eval caller has only
 * the loss type, which is all the bind keys. On an eval-only scheduler lossType is not keyed: an
 * inference caller without a loss passes any value. */
void rematBeginEval(rematScheduler_t *s, const model_t *m, lossFuncType_t lossType,
                    tensor_t *input);
bool rematNext(rematScheduler_t *s, rematStep_t *step);
void rematDone(rematScheduler_t *s, const rematStep_t *step);
void rematEnd(rematScheduler_t *s);

#endif // ODT_REMAT_SCHEDULER_H
