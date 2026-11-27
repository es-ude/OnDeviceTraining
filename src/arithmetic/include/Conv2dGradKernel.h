#ifndef ODT_CONV2D_GRAD_KERNEL_H
#define ODT_CONV2D_GRAD_KERNEL_H

#include <stdlib.h>

#include "Kernel.h"
#include "Tensor.h"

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

#endif // ODT_CONV2D_GRAD_KERNEL_H
