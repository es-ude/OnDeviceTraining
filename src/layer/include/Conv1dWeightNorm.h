#ifndef ODT_CONV1D_WEIGHT_NORM_H
#define ODT_CONV1D_WEIGHT_NORM_H

#include <stddef.h>

#include "ExecuteOp.h"
#include "Layer.h"

/* Weight normalization of a Conv1d (Salimans & Kingma, arXiv:1602.07868; PyTorch's weight_norm at
 * dim 0): per output channel o the conv weight is w_o = g_o * v_o / ||v_o||, and v and g are what
 * trains. A row of v is everything of output channel o, [Cin / groups, K]. The norm has no eps, as
 * in PyTorch: a zero row of v gives inf or NaN in w and in both grads.
 *
 * The three ops have a FLOAT32 arm only and take no ctx: rows and row length come from the
 * operand shapes. Each recomputes ||v_o|| per call. */
typedef struct conv1dWeightNorm {
    parameter_t *v; /* direction: shape and storage of the conv weight */
    parameter_t *g; /* magnitude: FLOAT32 [outChannels] */
} conv1dWeightNorm_t;

/* inputs {v, g} -> w: w_o = v_o * (g_o / ||v_o||). */
extern const opDesc_t conv1dWeightNormWeightOp;
/* inputs {dW, v} -> g->grad: dg_o = sum(dW_o * v_o) / ||v_o||. */
extern const opDesc_t conv1dWeightNormGGradOp;
/* inputs {dW, v, g} -> v->grad:
 * dv_o = (g_o / ||v_o||) * (dW_o - (sum(dW_o * v_o) / ||v_o||^2) * v_o). */
extern const opDesc_t conv1dWeightNormVGradOp;

/* ||row||_2 of n floats, accumulated in float. The ops and the factory's g = ||v|| share it, so
 * a fresh layer's first forward gives w equal to v bit for bit. */
float conv1dWeightNormRowNorm(const float *row, size_t n);

#endif // ODT_CONV1D_WEIGHT_NORM_H
