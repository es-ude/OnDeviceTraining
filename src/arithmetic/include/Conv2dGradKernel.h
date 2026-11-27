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
 *  OUT_ACC_FIXED_SCALE epilogue rescales it onto the bias grad. */
void conv2dBiasGradKernelSymInt32(tensor_t const *lossGrad, tensor_t *gradOut);

#endif // ODT_CONV2D_GRAD_KERNEL_H
