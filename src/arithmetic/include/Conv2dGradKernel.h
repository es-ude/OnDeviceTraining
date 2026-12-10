#ifndef ODT_CONV2D_GRAD_KERNEL_H
#define ODT_CONV2D_GRAD_KERNEL_H

#include <stdlib.h>

#include "Kernel.h"
#include "SymGroupedWeight.h"
#include "Tensor.h"

typedef struct rngStream rngStream_t; /* pointer-only, as in Conv2dKernel.h */

/* Conv2d backward kernels; layouts and trust contract as in Conv2dKernel.h,
 * with lossGrad shaped like the forward output [batch, out_channels, Ho, Wo].
 * Every kernel overwrites its whole output (executeOp scratch arrives
 * uninitialized), so a caller that accumulates across calls does so outside. */

/*! dL/dx as a scatter of lossGrad through the forward windows (the twin is the
 *  convTranspose1dKernelFloat32 scatter that Conv1d's dx uses). The forward
 *  geometry comes from dx's own [batch, in_channels, H, W], so a VALID stride
 *  remainder needs no output-padding parameter: input positions no window
 *  reached stay 0. */
void conv2dDxKernelFloat32(tensor_t const *lossGrad, tensor_t const *weight,
                           kernel2d_t const *kernel, size_t groups, tensor_t *dx);

/*! dL/dW into gradOut [out_channels, in_channels/groups, kH, kW]. */
void conv2dWeightGradKernelFloat32(tensor_t const *input, tensor_t const *lossGrad,
                                   kernel2d_t const *kernel, size_t groups, tensor_t *gradOut);

/*! dL/db into gradOut [out_channels]: lossGrad summed over batch, H and W. */
void conv2dBiasGradKernelFloat32(tensor_t const *lossGrad, tensor_t *gradOut);

/*! SYM_INT32 dx: the exact integer scatter of conv2dDxKernelFloat32's walk
 *  (the twin is convTranspose1dKernelSymInt32 in Conv1d's dx role). Raw codes
 *  at scale s_loss*s_w, qMaxBits = the proven width of (Cout/g)*kH*kW
 *  products. `rs` is unused (nothing rounds); it keeps the grouped signature. */
void conv2dDxKernelSymInt32(tensor_t const *lossGrad, tensor_t const *weight,
                            kernel2d_t const *kernel, size_t groups, tensor_t *dx, rngStream_t *rs);

/*! Grouped-weight SYM_INT32 dx; the twin and its contract are
 *  convTranspose1dKernelSymInt32Grouped's in Conv1d's dx role: each dy code is
 *  folded once per group piece it meets (SymGroupFold.h) and its products are
 *  plain MACs at A, N = (Cout/g)*kH*kW; a loss wider than 16 bits takes the
 *  legacy per-product float rescale. The scatter reads the weight in Conv2d's
 *  own storage order, so the stored groups apply unchanged. No bias. */
void conv2dDxKernelSymInt32Grouped(tensor_t const *lossGrad, tensor_t const *weight,
                                   kernel2d_t const *kernel, size_t groups, tensor_t *dx,
                                   const symGroupedWeight_t *groupedWeight, rngStream_t *rs);

/*! SYM_INT32 dL/dW: exact integer scatter at scale s_in*s_loss. Each element
 *  takes one product per (batch, oh, ow), so the guard's N is batch*Ho*Wo
 *  (site "conv2dCalcWeightGradsSymInt32 (batch*outH*outW)"). The grad scratch
 *  keeps its width: the dynamic-rescale epilogue reads only the scale. */
void conv2dWeightGradKernelSymInt32(tensor_t const *input, tensor_t const *lossGrad,
                                    kernel2d_t const *kernel, size_t groups, tensor_t *gradOut);

/*! SYM_INT32 dL/db: the per-channel sum of dy codes at the loss scale; the
 *  executeOp accumulate epilogue rescales it onto the bias grad. */
void conv2dBiasGradKernelSymInt32(tensor_t const *lossGrad, tensor_t *gradOut);

/*! BFP dx (arithmetic-bfp.md section 14, opSpec_t.bfpRawOut =
 *  BFP_RAW_BACKWARD_DX): conv2dDxKernelFloat32's scatter on int32
 *  accumulators into the BFP_RAW `dx` (the twin is
 *  convTranspose1dKernelBfpScatter in Conv1d's dx role). E_acc per (batch,
 *  conv group) = the largest loss-row + weight-row top over the group's loss
 *  channels + the guard over N = Cout/g * (the most taps meeting on one dx
 *  position, per axis); each product is aligned on its own. A post-pass gives
 *  each raw group the largest E_acc of the rows it covers and re-grids the
 *  finished sums of lower rows once (HALF_AWAY). */
void conv2dDxKernelBfpRaw(tensor_t const *lossGrad, tensor_t const *weight,
                          kernel2d_t const *kernel, size_t groups, tensor_t *dx);

/*! BFP dL/dW into a FLOAT32 raw `gradOut` (FLOAT32 grads, or a BFP grad under
 *  the fixed grid): the integer scatter of conv2dWeightGradKernelBfpRaw, each
 *  sum then float(sum) * 2^E_acc in place. */
void conv2dWeightGradKernelBfp(tensor_t const *input, tensor_t const *lossGrad,
                               kernel2d_t const *kernel, size_t groups, tensor_t *gradOut);

/*! BFP dL/dW into the BFP_RAW `gradOut` (BFP grads under DYNAMIC_RESCALE,
 *  BFP_RAW_BACKWARD_ACC; the twin is Conv1d's weightGradKernelBfpRaw):
 *  conv2dWeightGradKernelFloat32's scatter on int32 accumulators, E_acc per
 *  output channel = max over the batch of the conv group's input rows' top +
 *  the loss row's top, plus the guard over N = batch * (most output rows one
 *  kh reaches) * (most output columns one kw reaches) -- equal to B*Ho*Wo
 *  when some tap reaches every output on each axis (an even kernel has no
 *  centre tap). The raw exponents come from the data
 *  (bfpRawEmitFromRows). */
void conv2dWeightGradKernelBfpRaw(tensor_t const *input, tensor_t const *lossGrad,
                                  kernel2d_t const *kernel, size_t groups, tensor_t *gradOut);

/*! BFP dL/db into a FLOAT32 raw: per channel the exact int32 code sum of each
 *  same-group run (batch outer, positions inner), folded in float. The
 *  headroom check is bfpValidateSumHeadroom over batch*Ho*Wo codes. */
void conv2dBiasGradKernelBfp(tensor_t const *lossGrad, tensor_t *gradOut);

/*! BFP dL/db into the BFP_RAW `gradOut` (BFP grads under DYNAMIC_RESCALE):
 *  conv2dBiasGradKernelBfp's runs aligned into an int32 per channel on E_acc =
 *  the channel's top over the batch + the pure-sum guard over batch*Ho*Wo
 *  codes, then the raw emit (rows of one sum). */
void conv2dBiasGradKernelBfpRaw(tensor_t const *lossGrad, tensor_t *gradOut);

#endif // ODT_CONV2D_GRAD_KERNEL_H
