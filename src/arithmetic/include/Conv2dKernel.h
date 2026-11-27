#ifndef ODT_CONV2D_KERNEL_H
#define ODT_CONV2D_KERNEL_H

#include <stdlib.h>

#include "Kernel.h"
#include "Tensor.h"

/* Shared contract of the Conv2d kernels (also Conv2dGradKernel.h): these are
 * executeOp kernels, so they trust the shapes and dtypes the layer validated at
 * init. Tensors are NCHW contiguous:
 *   input  [batch, in_channels, H, W]
 *   weight [out_channels, in_channels/groups, kH, kW]  (PyTorch layout)
 *   bias   [out_channels] or NULL
 *   output [batch, out_channels, Ho, Wo], pre-allocated
 * `groups` divides in_channels and out_channels (depthwise: groups =
 * in_channels). Correlation, not flipped. Each kernel is its Conv1d twin's
 * loop nest with every length loop split into (h, then w) and every tap loop
 * into (kh, then kw), so H = 1, kH = 1 visits the products in Conv1d's order. */

/*! FLOAT32 forward; the twin is conv1dKernelFloat32. */
void conv2dKernelFloat32(tensor_t const *input, tensor_t const *weight, tensor_t const *bias,
                         kernel2d_t const *kernel, size_t groups, tensor_t *output);

#endif // ODT_CONV2D_KERNEL_H
