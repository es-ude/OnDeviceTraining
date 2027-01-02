#define SOURCE_FILE "SGD"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#include "ArithmeticType.h"
#include "BfpKernelSupport.h"
#include "Common.h"
#include "ExecuteOp.h"
#include "OptimizerKeys.h"
#include "RNG.h"
#include "Sgd.h"
#include "Tensor.h"
#include "TensorConversion.h"
#include "UpdateOp.h"

/* Config time: the learning rate and its integer encoding for the integer
 * parameter update on BFP parameters (non-finite: no encoding, that update
 * fails fast; the float update ops do not use it). */
static void sgdSetLearningRate(sgd_t *sgd, float learningRate) {
    sgd->learningRate = learningRate;
    sgd->learningRateQ = 0;
    sgd->learningRateE = 0;
    sgd->learningRateIntValid = false;
    if (isfinite(learningRate)) {
        const bfpScalar_t lr = bfpScalarFromFloat(learningRate, "SGD learningRate");
        sgd->learningRateQ = lr.q;
        sgd->learningRateE = lr.e;
        sgd->learningRateIntValid = true;
    }
}

void sgdInit(sgd_t *sgd, float learningRate, float momentumFactor, float weightDecay,
             arithmetic_t updateMath) {
    /* The step trusts this: its kernels raw-cast operand data to float*. */
    if (updateMath.type != ARITH_FLOAT32) {
        PRINT_ERROR("SGD updateMath: only ARITH_FLOAT32 is implemented "
                    "(integer-arithmetic update numerics not yet designed)");
        exit(1);
    }
    sgdSetLearningRate(sgd, learningRate);
    sgd->lrMultiplier = 1.0f;
    sgd->momentumFactor = momentumFactor;
    sgd->weightDecay = weightDecay;
    sgd->updateMath = updateMath;
    sgd->momentumIsZero = momentumFactor == 0.0f;
    sgd->weightDecayIsNonzero = weightDecay != 0.0f;
    /* Config time (float is allowed here, never in the training-step roots):
     * the momentum for the integer store on BFP state, encoded once. */
    sgd->momentumQ = 0;
    sgd->momentumE = 0;
    sgd->momentumIntValid = false;
    if (momentumFactor > 0.0f && momentumFactor <= 1.0f) {
        const bfpScalar_t mu = bfpScalarFromFloat(momentumFactor, "SGD momentumFactor");
        sgd->momentumQ = mu.q;
        sgd->momentumE = mu.e;
        sgd->momentumIntValid = true;
    }
}

void sgdInitGroup(sgd_t *group, const sgd_t *base, float lrMultiplier, float weightDecay) {
    *group = *base;
    group->lrMultiplier = lrMultiplier;
    group->weightDecay = weightDecay;
    group->weightDecayIsNonzero = weightDecay != 0.0f;
    sgdSetLearningRate(group, base->learningRate * lrMultiplier);
}

static sgd_t *sgdGroupOf(const optimizer_t *optim, size_t i) {
    return &optim->impl->sgd[optim->groupOf == NULL ? 0 : optim->groupOf[i]];
}

typedef struct {
    float lr, weightDecay;
} sgdUpdateCtx_t; /* plain SGD */
typedef struct {
    float momentum, weightDecay;
} sgdMStateCtx_t; /* momentum: state */
typedef struct {
    float lr;
} sgdMParamCtx_t; /* momentum: param */
typedef struct {
    float momentum, weightDecay, lr;
} sgdMFusedCtx_t; /* momentum: state and param in one op */

/* executeOp update kernels. The update arithmetic comes from the sgd_t's
 * updateMath knob; only ARITH_FLOAT32 is implemented (sgdInit rejects the
 * rest), so the funnel prologue dequants every operand to
 * float and the OUT_WRITE epilogue requants rawOut into the target's own
 * dtype -- per-parameter dtype dispatch without a qtype switch here.
 * Rounding ownership: the OUT_WRITE epilogue rounds by the op's
 * arithmetic.roundingMode, so each step function overrides it with
 * optim->writeBackRounding on every param/state write-back -- that is where
 * a SYM param's SR_HALF_AWAY dead-zone escape lives. The
 * tensors' own qConfig roundingMode stays untouched (storage/serialization).
 * Momentum runs a state op and then a param op; with a FLOAT32 state and grad
 * the two collapse into one op (sgdMFusedKernel) so a quantized param is
 * read by one op per step instead of two. A quantized state keeps the two
 * ops: the param op must read the state from its re-quantized codes.
 * The stateless op, the two momentum ops and the fused op run through
 * executeUpdateOp: the funnel's result, chunk by chunk, so packed SYM, ASYM
 * and BFP targets and operands cost a fixed stack instead of full-tensor
 * copies (UpdateOp.h). */

/* operands {param, grad} -> rawOut = param - lr*(grad + wd*param) */
static void sgdUpdateKernel(tensor_t **op, size_t n, tensor_t *rawOut, tensor_t *aux,
                            const void *ctxv, rngStream_t *rs) {
    (void)n;
    (void)aux;
    const sgdUpdateCtx_t *ctx = ctxv;
    size_t numberOfValues = calcNumberOfElementsByTensor(rawOut);
    float *param = (float *)op[0]->data;
    float *grad = (float *)op[1]->data;
    float *out = (float *)rawOut->data;
    for (size_t i = 0; i < numberOfValues; i++) {
        float g = grad[i] + ctx->weightDecay * param[i];
        out[i] = param[i] - ctx->lr * g;
    }
}

/* operands {state, grad, param} -> rawOut = mom*state + grad + wd*param */
static void sgdMStateKernel(tensor_t **op, size_t n, tensor_t *rawOut, tensor_t *aux,
                            const void *ctxv, rngStream_t *rs) {
    (void)n;
    (void)aux;
    const sgdMStateCtx_t *ctx = ctxv;
    size_t numberOfValues = calcNumberOfElementsByTensor(rawOut);
    float *state = (float *)op[0]->data;
    float *grad = (float *)op[1]->data;
    float *param = (float *)op[2]->data;
    float *out = (float *)rawOut->data;
    for (size_t i = 0; i < numberOfValues; i++) {
        float g = grad[i] + ctx->weightDecay * param[i];
        out[i] = ctx->momentum * state[i] + g;
    }
}

/* operands {param, state} -> rawOut = param - lr*state */
static void sgdMParamKernel(tensor_t **op, size_t n, tensor_t *rawOut, tensor_t *aux,
                            const void *ctxv, rngStream_t *rs) {
    (void)n;
    (void)aux;
    const sgdMParamCtx_t *ctx = ctxv;
    size_t numberOfValues = calcNumberOfElementsByTensor(rawOut);
    float *param = (float *)op[0]->data;
    float *state = (float *)op[1]->data;
    float *out = (float *)rawOut->data;
    for (size_t i = 0; i < numberOfValues; i++) {
        out[i] = param[i] - ctx->lr * state[i];
    }
}

/* operands {param, state, grad}; aux is the FLOAT32 state, written in place:
 * aux = mom*state + grad + wd*param, rawOut = param - lr*aux. The expressions
 * and their order are sgdMStateKernel's then sgdMParamKernel's, so the result
 * is bit-identical to the two ops. Elementwise: element i is read before it
 * is written, so aux and rawOut may alias the state and param operands. */
static void sgdMFusedKernel(tensor_t **op, size_t n, tensor_t *rawOut, tensor_t *aux,
                            const void *ctxv, rngStream_t *rs) {
    (void)n;
    const sgdMFusedCtx_t *ctx = ctxv;
    size_t numberOfValues = calcNumberOfElementsByTensor(rawOut);
    float *param = (float *)op[0]->data;
    float *state = (float *)op[1]->data;
    float *grad = (float *)op[2]->data;
    float *stateOut = (float *)aux->data;
    float *out = (float *)rawOut->data;
    for (size_t i = 0; i < numberOfValues; i++) {
        float p = param[i];
        float g = grad[i] + ctx->weightDecay * p;
        float s = ctx->momentum * state[i] + g;
        stateOut[i] = s;
        out[i] = p - ctx->lr * s;
    }
}

/* The update ops' OP(k) under (PARAM, p), one numbering for both paths (the
 * stateless path runs only the param write). Part of the value contract:
 * append, never renumber. */
enum { SGD_OP_STATE = 0, SGD_OP_PARAM = 1 };

/* The OUT stream of update op `op` of parameter `paramIndex` -- the stream the
 * funnel's OUT_WRITE re-pack of that op opens -- or NULL without an update
 * key. */
static rngStream_t *sgdOpOutStream(const rngKey_t *updateKey, uint32_t paramIndex, uint32_t op,
                                   rngStream_t *storage) {
    rngKey_t opKey;
    const rngKey_t *key = optimizerUpdateOpKey(updateKey, paramIndex, op, &opKey);
    if (key == NULL) {
        return NULL;
    }
    *storage = rngOpen(rngFold(*key, RNG_TAG_OUT, 0u));
    return storage;
}

/* Cold and out of line: keeps the formatted float of the message out of the
 * step's own frame (the census reads sgdStepM's own call sites). */
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline, cold))
#endif
static void sgdRejectIntegerWeightDecay(const sgd_t *sgd) {
    PRINT_ERROR("SGD: nonzero weightDecay (%g) is not implemented by the integer update on "
                "BFP storage -- fails fast instead of dropping it",
                (double)sgd->weightDecay);
    exit(1);
}

/* The state op when the gradient AND the state are BFP: the integer momentum
 * store v' = mu * v + g (momentumStoreBfpInPlace; arithmetic-bfp.md §15.7) in
 * place of the float kernel, the same formula and order (no dampening, no
 * Nesterov; coupled weight decay is rejected by the caller). Same RNG
 * contract as the funnel op it replaces: the OUT stream of the state op's
 * key, one draw per element in element order -- the draw count of the
 * OUT_WRITE re-pack -- so every other op's stream is untouched. Rounds by
 * the optimizer's write-back mode. Out of line: its own census root,
 * integer only. */
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static void sgdMomentumStoreBfp(const sgd_t *sgd, tensor_t *state, const tensor_t *grad,
                                uint32_t paramIndex, roundingMode_t rm, const rngKey_t *updateKey) {
    if (!sgd->momentumIntValid) {
        PRINT_ERROR("SGD: the integer momentum store on BFP state needs 0 < momentumFactor "
                    "<= 1 (the float momentum op is not a fallback for BFP state)");
        exit(1);
    }
    rngStream_t stream;
    momentumStoreBfpInPlace(state, grad, (bfpScalar_t){.q = sgd->momentumQ, .e = sgd->momentumE},
                            rm, sgdOpOutStream(updateKey, paramIndex, SGD_OP_STATE, &stream));
}

/* The param op when the parameter and its update are BFP: the integer update
 * param' = param - lr * update (paramUpdateBfpInPlace; arithmetic-bfp.md
 * §15.7) in place of the float kernel. `update` is the STORED new momentum
 * (after the state op's own rounding: the float op's order) or, without
 * momentum, the gradient. Same RNG contract as the funnel op it replaces: the
 * OUT stream of the param op's key, one draw per element in element order.
 * Rounds by the optimizer's write-back mode. Out of line: its own
 * census root, integer only. */
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static void sgdParamUpdateBfp(const sgd_t *sgd, tensor_t *param, const tensor_t *update,
                              uint32_t paramIndex, roundingMode_t rm, const rngKey_t *updateKey) {
    if (!sgd->learningRateIntValid) {
        PRINT_ERROR("SGD: the integer parameter update on BFP parameters needs a finite "
                    "learningRate (the float update op is not a fallback for BFP parameters)");
        exit(1);
    }
    rngStream_t stream;
    paramUpdateBfpInPlace(param, update,
                          (bfpScalar_t){.q = sgd->learningRateQ, .e = sgd->learningRateE}, rm,
                          sgdOpOutStream(updateKey, paramIndex, SGD_OP_PARAM, &stream));
}

/* The step under MFOLD_B: the gradient buffer already holds N times the momentum
 * (mu * B + this batch's raw sum), so each parameter takes the momentum param op with the
 * buffer in the state's operand slot and lr / N. Out of line: sgdStepM is a census `self`
 * root, and the float lr / N must stay out of its body. */
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static void sgdStepFolded(optimizer_t *optim, arithmetic_t updateMath, const rngKey_t *updateKey) {
    if (optim->foldDivisor == 0) {
        PRINT_ERROR("sgdStepM: momentum folding has no batch divisor yet (call "
                    "optimizerSetFoldDivisor before the first step)");
        exit(1);
    }
    for (size_t i = 0; i < optim->sizeStates; i++) {
        parameter_t *p = optim->parameter[i];
        const sgd_t *sgd = sgdGroupOf(optim, i);
        sgdMParamCtx_t pc = {.lr = sgd->learningRate / (float)optim->foldDivisor};
        rngKey_t paramKey;
        executeUpdateOp(
            &(opSpec_t){
                .kernel = sgdMParamKernel,
                .ctx = &pc,
                .inputs = (tensor_t *[]){p->param, p->grad},
                .nInputs = 2,
                .arithmetic = updateMath,
                .key = optimizerUpdateOpKey(updateKey, (uint32_t)i, SGD_OP_PARAM, &paramKey),
                .mode = OUT_WRITE,
                .auxOut = NULL,
                .writesInPlaceSafe = true,
                /* param, inputs[0], is the only operand that may be grouped. */
                .groupedSymOperandPos = 1,
            },
            p->param);
    }
}

void sgdStepM(optimizer_t *optim, const rngKey_t *updateKey) {
    /* Momentum and updateMath are optimizer-wide: group 0 holds them. */
    const sgd_t *base = optim->impl->sgd;

    /* Training write-backs round by the OPTIMIZER's knob -- the update
     * ops run with writeBackRounding as their operation-owned rounding. */
    arithmetic_t updateMath = base->updateMath;
    updateMath.roundingMode = optim->writeBackRounding;

    if (optim->momentumFold == MFOLD_B) {
        sgdStepFolded(optim, updateMath, updateKey);
        return;
    }

    /* momentumFactor == 0: momentum state is semantically nonexistent --
     * the factory allocates no state buffers in this mode (optim->states
     * may be NULL), so run the stateless single-op update instead of the
     * two-op momentum path. Mathematically identical at momentum == 0:
     * state would be exactly grad + wd*param, and param -= lr*state
     * collapses to param -= lr*(grad + wd*param). */
    if (base->momentumIsZero) {
        for (size_t i = 0; i < optim->sizeStates; i++) {
            parameter_t *p = optim->parameter[i];
            const sgd_t *sgd = sgdGroupOf(optim, i);
            /* BFP parameter on a BFP gradient: the integer update w - lr * g */
            if (p->param->quantization->type == BFP && p->grad->quantization->type == BFP) {
                if (sgd->weightDecayIsNonzero) {
                    sgdRejectIntegerWeightDecay(sgd);
                }
                sgdParamUpdateBfp(sgd, p->param, p->grad, (uint32_t)i, optim->writeBackRounding,
                                  updateKey);
                continue;
            }
            sgdUpdateCtx_t ctx = {.lr = sgd->learningRate, .weightDecay = sgd->weightDecay};
            rngKey_t opKey;
            /* All three update kernels are elementwise (read i before
             * write i), so the FLOAT32 fast paths may write params/state in place
             * instead of staging through rawData. */
            executeUpdateOp(
                &(opSpec_t){
                    .kernel = sgdUpdateKernel,
                    .ctx = &ctx,
                    .inputs = (tensor_t *[]){p->param, p->grad},
                    .nInputs = 2,
                    .arithmetic = updateMath,
                    .key = optimizerUpdateOpKey(updateKey, (uint32_t)i, SGD_OP_PARAM, &opKey),
                    .mode = OUT_WRITE,
                    .auxOut = NULL,
                    .writesInPlaceSafe = true,
                    /* param, inputs[0], is the only operand that may be grouped. */
                    .groupedSymOperandPos = 1,
                },
                p->param);
        }
        return;
    }

    for (size_t i = 0; i < optim->sizeStates; i++) {
        parameter_t *p = optim->parameter[i];
        const sgd_t *sgd = sgdGroupOf(optim, i);
        tensor_t *state = optim->states[i]->stateBuffers[0];

        /* FLOAT32 state and grad: one op under the PARAM op's key, the new
         * state written as its auxOut. The state write never rounds (auxOut
         * is not converted), so the param write-back draws from the same OUT
         * stream as in the two-op path below. A quantized grad keeps the two
         * ops: on executeOp's fallback (a SYM_INT32 grad or param) one op
         * would stage param, grad and raw at once. */
        if (state->quantization->type == FLOAT32 && p->grad->quantization->type == FLOAT32) {
            sgdMFusedCtx_t fc = {.momentum = sgd->momentumFactor,
                                 .weightDecay = sgd->weightDecay,
                                 .lr = sgd->learningRate};
            rngKey_t fusedKey;
            executeUpdateOp(
                &(opSpec_t){
                    .kernel = sgdMFusedKernel,
                    .ctx = &fc,
                    .inputs = (tensor_t *[]){p->param, state, p->grad},
                    .nInputs = 3,
                    .arithmetic = updateMath,
                    .key = optimizerUpdateOpKey(updateKey, (uint32_t)i, SGD_OP_PARAM, &fusedKey),
                    .mode = OUT_WRITE,
                    .auxOut = state,
                    .writesInPlaceSafe = true,
                    /* param is inputs[0] here. */
                    .groupedSymOperandPos = 1,
                },
                p->param);
            continue;
        }

        /* BFP state on a BFP gradient: the integer momentum store, then -- for a
         * BFP parameter -- the integer parameter update from the STORED v' */
        const bool integerState =
            state->quantization->type == BFP && p->grad->quantization->type == BFP;
        if (integerState) {
            if (sgd->weightDecayIsNonzero) {
                sgdRejectIntegerWeightDecay(sgd);
            }
            sgdMomentumStoreBfp(sgd, state, p->grad, (uint32_t)i, optim->writeBackRounding,
                                updateKey);
        } else {
            sgdMStateCtx_t sc = {.momentum = sgd->momentumFactor, .weightDecay = sgd->weightDecay};
            rngKey_t stateKey;
            executeUpdateOp(
                &(opSpec_t){
                    .kernel = sgdMStateKernel,
                    .ctx = &sc,
                    .inputs = (tensor_t *[]){state, p->grad, p->param},
                    .nInputs = 3,
                    .arithmetic = updateMath,
                    .key = optimizerUpdateOpKey(updateKey, (uint32_t)i, SGD_OP_STATE, &stateKey),
                    .mode = OUT_WRITE,
                    .auxOut = NULL,
                    .writesInPlaceSafe = true,
                    /* param, inputs[2], is the only operand that may be grouped:
                     * state and grad are per-tensor. */
                    .groupedSymOperandPos = 3,
                },
                state);
        }

        if (integerState && p->param->quantization->type == BFP) {
            sgdParamUpdateBfp(sgd, p->param, state, (uint32_t)i, optim->writeBackRounding,
                              updateKey);
            continue;
        }
        sgdMParamCtx_t pc = {.lr = sgd->learningRate};
        rngKey_t paramKey;
        executeUpdateOp(
            &(opSpec_t){
                .kernel = sgdMParamKernel,
                .ctx = &pc,
                .inputs = (tensor_t *[]){p->param, state},
                .nInputs = 2,
                .arithmetic = updateMath,
                .key = optimizerUpdateOpKey(updateKey, (uint32_t)i, SGD_OP_PARAM, &paramKey),
                .mode = OUT_WRITE,
                .auxOut = NULL,
                .writesInPlaceSafe = true,
                /* param, inputs[0], is the only operand that may be grouped. */
                .groupedSymOperandPos = 1,
            },
            p->param);
    }
}

float sgdGetLr(optimizer_t *optimizer) {
    return optimizer->impl->sgd[0].learningRate;
}

void sgdSetLr(optimizer_t *optimizer, float learningRate) {
    sgd_t *groups = optimizer->impl->sgd;
    /* Group 0 takes learningRate unmultiplied, so a single-group optimizer
     * (and a hand-built sgd_t) sees exactly the value it was handed. */
    sgdSetLearningRate(&groups[0], learningRate);
    for (size_t g = 1; g < optimizer->numGroups; g++) {
        sgdSetLearningRate(&groups[g], learningRate * groups[g].lrMultiplier);
    }
}
