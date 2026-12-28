#ifndef OPTIMIZER_API_H
#define OPTIMIZER_API_H

#include "Model.h"
#include "Optimizer.h"

/* No standalone `SGD` factory: sgdMCreateOptim() with momentumFactor == 0
 * IS plain SGD -- one stateless update op per parameter, no state buffers. */

/* Scales every tracked gradient in place by `factor` (the macro-batch mean scale or a clip
 * coefficient). A non-positive or non-finite factor only warns for FLOAT32 grads, which carry
 * it on; a SYM_INT32/SYM/ASYM scale fold fails fast (a stored scale is a positive dyadic value),
 * and so does a BFP grad (its grid has no non-finite code).
 * updateKey is the key of the update the gradients belong to (the key
 * optimizerStep gets next); parameter p's BFP rescale draws under it folded
 * with (PARAM, p), then (SCALE, 0). NULL means the caller supplies no
 * randomness. With a key, more than 2^32 parameters stop the program with a
 * named error before any gradient changes. */
void scaleOptimizerGradients(optimizer_t *optimizer, float factor, const rngKey_t *updateKey);

/* The macro-batch MEAN scale by 1 / divisor, from the INTEGER divisor (the
 * loss family's computeMeanDivisor: totalSamples, or totalSamples x F for
 * MSE). trainingEpochDefault calls it once per macro-batch, after the last
 * micro-batch's accumulation and before optimizerStep; optimizerZeroGrad
 * follows the step, so the next batch starts from zero. Non-BFP grads take
 * scaleOptimizerGradients's fold with 1.0f / (float)divisor -- bit for bit the
 * float entry with computeMeanScale. A BFP grad takes the integer path:
 * bfpScalarFromCount(divisor) once per call (exact for a power of two), then
 * scaleBfpTensorByScalarInPlace on parameter p's SCALE stream (the stream the
 * float entry draws from); a power-of-two divisor on a tight grid only lowers
 * the exponents. Fails fast: divisor 0 (or >= 2^31 with a BFP grad), more
 * than 2^32 parameters under a key, SR BFP grads without a key. */
void scaleOptimizerGradientsMean(optimizer_t *optimizer, size_t divisor, const rngKey_t *updateKey);

/* Call after accumulation and mean scaling, before stepping
 * (torch.nn.utils.clip_grad_norm_ parity). Supports FLOAT32/SYM_INT32 gradients; maxNorm must
 * be positive and finite. Returns the pre-clip global L2 norm over all gradients jointly.
 * Applies maxNorm/(norm+1e-6) only when below one; otherwise gradients stay byte-identical. */
float optimizerClipGradNorm(optimizer_t *optimizer, float maxNorm);

/* slots must hold calcTotalNumberOfStates() pointers; collection excludes frozen parameters and
 * running buffers. */
void collectTrainableParameters(const model_t *m, parameter_t **slots);

/* Tells an all-frozen model (rejected by the factories) from a parameterless one (allowed):
 * both collect zero parameters. */
bool modelHasFrozenLayer(const model_t *m);

/* Reject missing or unsupported gradient storage during optimizer construction. A tracked grad's
 * storage (dtype, grouping) is fixed once the optimizer exists; requantizing or regrouping it
 * later is out of contract. */
void validateOptimizerGradStorage(optimizer_t *optim, const char *factoryName);

/* Builds statesPerParameter zeroed state tensors per collected parameter, each at the
 * parameter's shape with its own clone of momentQuant. Moment storage must be per-tensor: a
 * grouped SYM/ASYM/BFP template fails fast, checked only when there is a parameter to build
 * a state for. Call after collectTrainableParameters. */
states_t **initMomentStates(optimizer_t *optim, size_t statesPerParameter,
                            quantization_t *momentQuant, const char *factoryName);

/* The ready-made group rule: biases and norm-layer scale/shift (PARAM_ROLE_BIAS,
 * PARAM_ROLE_NORM_SCALE, PARAM_ROLE_NORM_SHIFT) -- the parameters that usually
 * get no weight decay. Neither this rule nor paramSelectNoDecay picks weight norm's g
 * (PARAM_ROLE_WEIGHT_NORM_G), so g stays with the weights and decays like its v
 * (examples/har_tcn trains at weight decay 0 and never meets the choice). ctx is unused. */
bool paramSelectNormOrBias(const paramRef_t *ref, void *ctx);

/* The transformer no-decay group (ViT/KWT): paramSelectNormOrBias plus the class token and
 * position table (PARAM_ROLE_EMBEDDING), so only weight matrices (and weight norm's g) decay.
 * Use it for a model with a ClsPosEmbed layer; paramSelectNormOrBias would put the embeddings
 * in the decayed group. ctx is unused. */
bool paramSelectNoDecay(const paramRef_t *ref, void *ctx);

/* The type-independent half of sgdMAddGroup/adamWAddGroup: fails fast (exit 1)
 * on a non-finite or non-positive lrMultiplier, a full group table (256), a
 * model that is not the one the optimizer was built from, a selected parameter
 * already in a non-zero group, or an empty selection. Otherwise moves the
 * selected parameters into the next group index and returns it; the caller
 * then appends that group's settings block and bumps numGroups. */
size_t assignParameterGroup(optimizer_t *optim, const model_t *m, paramSelectFn_t select, void *ctx,
                            float lrMultiplier, const char *what);

/* Momentum folding: MFOLD_B frees the SGD-M momentum state and lets the gradient buffer carry
 * the momentum, for a training loop that cannot afford a state tensor per parameter. The factory
 * allocates the state first and this setter frees it, so the state must still fit at creation:
 * the heap peak drops only where the training transients that come later (activations, dx,
 * scratch) outgrow the state. Call once, after creating the optimizer and adding all parameter
 * groups, before the first step, on zero gradients (fresh, or after optimizerZeroGrad). Returns
 * the freed state payload bytes (0 for MFOLD_OFF, which changes nothing: an explicit OFF trains
 * bit-identically to never calling).
 * Every gradient dtype folds: FLOAT32 (the decay multiplies), SYM_INT32, SYM and ASYM (the decay
 * folds the momentum into the per-tensor scale; codes and zero point stay), BFP (the integer
 * momentum scalar on the parameter's SCALE stream, the stream the skipped mean scale leaves
 * unused). A packed or BFP buffer holds the momentum at the gradient's precision, on a grid sized
 * to the momentum, so each batch's increments round on that coarser grid (deterministic rounding
 * can absorb small ones).
 * The folded step is always the FLOAT32 param op (updateMath) with the gradient buffer as its
 * operand, never the integer BFP parameter update. That op stays on executeUpdateOp's chunked
 * path (fixed stack) only for a FLOAT32 or SYM parameter with a FLOAT32, SYM or ASYM gradient,
 * at least one of the two packed; an all-FLOAT32 op runs through executeOp and stages nothing.
 * Every other pair (a SYM_INT32 or BFP gradient, a SYM_INT32, ASYM or BFP parameter) runs
 * through executeOp and stages full-tensor FLOAT32 copies on the stack, so the step's stack
 * grows with the largest parameter tensor and can exceed the unfolded run's.
 * Fold a SYM_INT32/SYM/ASYM/BFP gradient only if its layer accumulates with
 * OUT_ACC_DYNAMIC_RESCALE (re-fits the grid on every add). Under OUT_ACC_FIXED_SCALE the decay
 * shrinks the never re-fitted grid every update, so the codes grow by up to 1/momentum per
 * update until a check stops the run: a SYM_INT32 gradient at the int32 accumulator check in
 * executeOp, a packed SYM gradient at the pack's range check, an ASYM gradient at once (executeOp
 * rejects FIXED_SCALE for ASYM), and a BFP gradient at the fixed-grid accumulate's mantissa
 * overflow check (it carries the exponents the decay re-derived). The accumulate mode lives in
 * the layer, out of the optimizer's sight, so the setter does not check it.
 * Fails fast (exit 1) for MFOLD_B on: an optimizer that is not SGD_M, momentum 0 (no state to
 * fold), a nonzero weight decay in any group, a second call, a nonzero gradient, a BFP gradient
 * with a momentum outside (0, 1] (no integer decay scalar), and a BFP parameter on a BFP
 * gradient with a BFP state (the factory's integer update, which the folded step does not have).
 * MFOLD_OFF on a folded optimizer fails as a second call; sgdMAddGroup on a folded optimizer
 * fails too.
 * The batch's mean divisor N must stay constant for the run (optimizerSetFoldDivisor checks it).
 * Out of contract once folded, and not checked: optimizerClipGradNorm and
 * scaleOptimizerGradients(Mean) on the folded buffer, optimizerZeroGrad (it drops the momentum).
 * trainingEpochDefault drives the folded loop; a direct caller accumulates the raw gradient sum,
 * calls optimizerSetFoldDivisor, optimizerStep, then optimizerFoldDecay. */
size_t optimizerSetMomentumFold(optimizer_t *optim, momentumFold_t mode);

/* The batch's mean divisor N of a folded optimizer, called before every step (the folded step
 * scales the learning rate by 1/N and fails fast while no N is set). N == 0, or an N different
 * from the first one, fails fast: the buffer holds N times the momentum, so a batch-size
 * schedule or a short last batch would rescale it silently. trainingEpochDefault calls it with
 * the loss's mean divisor under REDUCTION_MEAN and 1 under REDUCTION_SUM. An optimizer not
 * folded by optimizerSetMomentumFold(MFOLD_B) fails fast (exit 1). */
void optimizerSetFoldDivisor(optimizer_t *optim, size_t divisor);

/* Replaces the gradient zeroing after the step of a folded optimizer: decays every gradient by
 * the momentum (group 0's), so the next accumulation adds the new batch on top of the decayed
 * buffer. A SYM_INT32/SYM/ASYM scale leaving the dyadic range stops in odtScaleMul (never
 * clamped). updateKey is the key of the update just stepped (NULLable, but an SR BFP gradient
 * needs it: its decay draws from the SCALE stream); with a key, more than 2^32 parameters stop
 * the program with a named error. An optimizer not folded by optimizerSetMomentumFold(MFOLD_B)
 * fails fast (exit 1): on an unfolded one the decay would silently shrink live gradients. */
void optimizerFoldDecay(optimizer_t *optim, const rngKey_t *updateKey);

/* Frees one parameter's state tensors, their array and the states_t itself. */
void freeState(states_t *state);

/* A layer owns its parameters, and a parameter_t belongs to exactly one layer (no sharing or
 * tying between layers). The optimizer borrows the trainable ones from creation until
 * freeOptim; do not step or use it after any of its layers is freed. The trainable set is fixed
 * at creation. Frees the optimizer's own state tensors, arrays and implementation storage and
 * never touches a parameter, so the model stays usable (a new optimizer can be built over it)
 * and the optimizer may be freed before or after the layers. Teardown of a trained model:
 * freeOptim and free<Type>Layer for every layer, frozen or not. */
void freeOptim(optimizer_t *optim);

#endif // OPTIMIZER_API_H
