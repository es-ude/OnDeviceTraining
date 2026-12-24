#ifndef OPTIMIZER_H
#define OPTIMIZER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "Layer.h"
#include "Model.h"
#include "Quantization.h"
#include "Tensor.h"

typedef struct sgd sgd_t;
typedef struct adamW adamW_t;
/* Pointer-only use: the identical typedef lives in RNG.h (C11 allows the
 * repetition), so this header needs no RNG include path. */
typedef struct rngKey rngKey_t;

typedef struct states {
    tensor_t **stateBuffers;
    size_t statesPerParameter;
} states_t;

typedef union optimImpl {
    sgd_t *sgd;
    adamW_t *adamW;
} optimImpl_t;

typedef enum { SGD_M, ADAM_W } optimizerType_t;

/* How SGD-M keeps its momentum. MFOLD_B: no momentum state; the grad buffer is decayed by
 * the momentum after each step instead of zeroed and the step divides by the batch's mean
 * divisor N. Set only through optimizerSetMomentumFold. */
typedef enum { MFOLD_OFF = 0, MFOLD_B = 1 } momentumFold_t;

typedef struct optimizer {
    optimizerType_t type;
    optimImpl_t *impl;
    parameter_t **parameter;
    states_t **states;
    size_t sizeStates;
    /* Rounding for TRAINING write-backs -- the step functions set this
     * as the update ops' operation-owned arithmetic.roundingMode, so
     * every OUT_WRITE requant of param/state storage rounds with THIS mode
     * instead of the tensor's own qConfig roundingMode (which stays
     * authoritative for storage/inference encodes and is what serialization
     * persists). Factories default SR_HALF_AWAY so sub-ULP updates on
     * quantized storage escape the fixed-scale dead-zone in expectation;
     * deterministic HALF_AWAY is an explicit opt-out. Zero-init yields
     * HALF_AWAY (enum value 0, pinned by the serial format) -- hand-assembled
     * optimizers must set the field explicitly. */
    roundingMode_t writeBackRounding;
    /* Parameter groups: parameter i takes the settings block
     * impl->sgd[groupOf[i]] / impl->adamW[groupOf[i]]. NULL puts every
     * parameter in group 0; numGroups 0 or 1 means one group. Set only by the
     * add-group entries (sgdMAddGroup, adamWAddGroup), before training. */
    uint8_t *groupOf;
    size_t numGroups;
    momentumFold_t momentumFold;
    size_t foldDivisor; /* N under MFOLD_B: fixed by the first optimizerSetFoldDivisor */
} optimizer_t;

/* Pointer-only use, like rngKey_t: the identical typedef lives in
 * ParameterWalk.h, which a selector that reads the ref's fields includes. */
typedef struct paramRef paramRef_t;

/* Chooses the parameters an add-group call moves into its new group. */
typedef bool (*paramSelectFn_t)(const paramRef_t *ref, void *ctx);

/* updateKey: NULLable, borrowed for the call; the key of this update (see
 * optimizerStep). */
typedef void (*stepFn_t)(optimizer_t *optim, const rngKey_t *updateKey);
typedef void (*zeroFn_t)(optimizer_t *optim);
/* Optimizer-agnostic LR access for the scheduler. LR stays in the impl
 * structs; these accessors are the only sanctioned cross-impl path.
 * MANDATORY for every row: trainingRun reads getLr once per epoch for every
 * caller (epochInfo_t.learningRate), so a NULL slot crashes on the
 * first epoch even without a scheduler -- docs/conventions/optimizer-step.md. */
typedef float (*getLrFn_t)(optimizer_t *optim);
typedef void (*setLrFn_t)(optimizer_t *optim, float learningRate);

typedef struct optimizerFunctions {
    stepFn_t step;
    zeroFn_t zero;
    getLrFn_t getLr;
    setLrFn_t setLr;
} optimizerFunctions_t;

extern optimizerFunctions_t optimizerFunctions[];

/* optimizer-agnostic: reads only optim->parameter; every vtable row points
 * here unless an impl needs custom zeroing. */
void optimizerZeroGrad(optimizer_t *optimizer);

/* The explicit opt-out from the factories' seeded-SR training
 * write-back default. Call with HALF_AWAY (or HALF_EVEN) for deterministic write-backs
 * (bit-parity twins, storage round-trip tests) -- stating it in one call
 * instead of silently inheriting a non-learning default is the point. */
void optimizerSetWriteBackRounding(optimizer_t *optimizer, roundingMode_t writeBackRounding);

/* THE public step entry: runs the vtable step bracketed by the
 * ODT_EVENT_OPTIMIZER_BEGIN/END phase-hook events (OdtHook.h). Reach for
 * this -- not optimizerFunctions[type].step() -- from any training loop or
 * benchmark that an external profiler may observe: the raw vtable call runs
 * the identical update but fires no events. Grad zeroing stays a separate
 * call (optimizerFunctions[type].zero / optimizerZeroGrad); it is not part
 * of the measured phase. trainingEpochDefault (hence trainingRun) steps
 * through here.
 * updateKey is the key of this update (trainingRngUpdateKey); each update op
 * of parameter p draws under it folded with (PARAM, p), then (OP, k). NULL
 * means the caller supplies no randomness. With a key, more than 2^32
 * parameters stop the program with a named error before the step begins. */
void optimizerStep(optimizer_t *optimizer, const rngKey_t *updateKey);

size_t calcTotalNumberOfStates(const model_t *m);

#endif // OPTIMIZER_H
