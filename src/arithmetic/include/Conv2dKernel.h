#ifndef ODT_CONV2D_KERNEL_H
#define ODT_CONV2D_KERNEL_H

#include <stdlib.h>

#include "Kernel.h"
#include "SymGroupedWeight.h"
#include "Tensor.h"

/* Pointer-only use: the identical typedef lives in RNG.h (C11 allows the
 * repetition). */
typedef struct rngStream rngStream_t;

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

/*! SYM_INT32 forward; the twin is conv1dKernelSymInt32 and the contract is
 *  its own: int32 accumulator, per-output-channel bias seed rescaled into the
 *  product scale s_in*s_w (one draw per channel under SR), raw accumulator
 *  codes out with qMaxBits = the proven width of N = (Cin/g)*kH*kW products
 *  plus the seeds. The funnel epilogue restores the declared wire width. */
void conv2dKernelSymInt32(tensor_t const *input, tensor_t const *weight, tensor_t const *bias,
                          kernel2d_t const *kernel, size_t groups, tensor_t *output,
                          rngStream_t *rs);

/*! Grouped-weight SYM_INT32 forward; the twin and its contract are
 *  conv1dKernelSymInt32Grouped's (per-group integer combine at the
 *  accumulator scale A, legacy float rescale for inputs wider than 16 bits),
 *  with N = (Cin/g)*kH*kW and the groups bound to the flat
 *  ((oc*Cin/g + ic)*kH + kh)*kW + kw storage the walk visits in increasing
 *  order. `weight` is the funnel's unpacked scratch; scales and the code domain
 *  come from `groupedWeight`. */
void conv2dKernelSymInt32Grouped(tensor_t const *input, tensor_t const *weight,
                                 tensor_t const *bias, kernel2d_t const *kernel, size_t groups,
                                 tensor_t *output, const symGroupedWeight_t *groupedWeight,
                                 rngStream_t *rs);

/*! BFP integer forward (arithmetic-bfp.md section 13, opSpec_t.bfpRawOut =
 *  BFP_RAW_FORWARD); the twin and its contract are conv1dKernelBfpRaw's:
 *  operands in the funnel's unpacked BFP scratch form, `output` a BFP_RAW
 *  (int32 mantissas, one unbiased exponent per raw target group). Per output
 *  one int32 partial per segment, a segment closing on EITHER operand's group
 *  change and at the int32 run limit, aligned onto E_acc = the largest row top
 *  over the raw group + the guard over N = (Cin/g)*kH*kW products and the
 *  bias. Segments run on across the kh rows and input channels of one output,
 *  so H = 1, kH = 1 closes them where Conv1d does. Never rounds by SR. */
void conv2dKernelBfpRaw(tensor_t const *input, tensor_t const *weight, tensor_t const *bias,
                        kernel2d_t const *kernel, size_t groups, tensor_t *output);

#endif // ODT_CONV2D_KERNEL_H
