#ifndef ODT_LAST_STEP_H
#define ODT_LAST_STEP_H

#include <stdbool.h>

#include "Layer.h"
#include "Tensor.h"

/* The causal TCN head's pick: [N, C, T] -> [N, C], time step T - 1 of every channel (a causal
 * stack's latest output). A copy outside the executeOp funnel, like SelectToken: no arithmetic
 * slots. Declare outputQ in the input's dtype class. A SYM-class output carries the input's codes
 * and grid, so declare it at least as wide as the input (table init checks both directions); a
 * BFP output is re-blocked onto its own groups, so per tensor fits an [N, C] that the input's
 * group size does not divide. */
typedef struct lastStepConfig {
    quantization_t *outputQ;
    quantization_t *propLossQ;
    bool ownsQuantizations;
} lastStepConfig_t;

/* Both wires dense and of one dtype class, else it exits naming LastStep: FLOAT32 (copied), the
 * SYM class (per tensor; codes copied, scale and ASYM zero point carried) or BFP (re-blocked in
 * integers: fresh exponents per output group, each picked code shifted onto its group and rounded
 * by the output's roundingMode, one draw per pick from exec's forward convert stream under SR;
 * the widths of the two wires may differ). */
void lastStepForward(layer_t *layer, tensor_t *input, tensor_t *output, const layerExec_t *exec);

/* dx = 0 except time step T - 1 of each channel, which takes dy; the whole dx buffer is written,
 * so it may start as garbage. The dtype rules are the forward's, with dy as input and dx as
 * output: a SYM-class dx holds its zero code (the ASYM zero point it takes from dy) off the last
 * step, a BFP dx re-derives each group's exponent from the dy values that land in it (a group
 * none reaches holds zeros at the zero state; SR draws from exec's backward convert stream, none
 * for the zeros). The geometry comes from propLoss, which is
 * required; forwardInput is never read and may be NULL (OP_READS_NEVER). */
void lastStepBackward(layer_t *layer, tensor_t *forwardInput, tensor_t *lossGrad,
                      tensor_t *propLoss, const layerExec_t *exec);

/* [N, C, T] -> [N, C]; exits unless the input is rank 3 with T > 0. Reads no config, so
 * layer->config may be NULL. */
void lastStepCalcOutputShape(layer_t *layer, shape_t *inputShape, shape_t *outputShape);

#endif // ODT_LAST_STEP_H
