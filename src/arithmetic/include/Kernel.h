#ifndef ODT_KERNEL_H
#define ODT_KERNEL_H

#include <stdlib.h>

/*! Append-only: the value is the serial wire tag.
 *  CAUSAL pads dilation * (size - 1) zeros on the left only, so output t reads
 *  inputs <= t * stride and the output length is ceil(L / stride) (= L at
 *  stride 1) -- the padding a TCN on streaming data needs. It is PyTorch's
 *  F.pad(x, (dilation * (size - 1), 0)) followed by conv1d(padding=0), at any
 *  stride. Conv1d only; the other window layers reject it. */
typedef enum { VALID, SAME, EXPLICIT, CAUSAL } paddingType_t;

typedef struct kernel {
    size_t size;
    paddingType_t paddingType; /*! Default is 0 (VALID) */
    size_t stride;             /*! Default is 1 */
    size_t dilation;           /*! Default is 1 */
    size_t padding; /*! Symmetric pad per side; used only when paddingType == EXPLICIT. */
} kernel_t;

/*! Per-axis 2D window: each axis keeps its own size, stride, padding and
 *  dilation, so SAME/EXPLICIT/VALID behave on each axis exactly as in 1D. */
typedef struct kernel2d {
    kernel_t h;
    kernel_t w;
} kernel2d_t;

void initKernel(kernel_t *kernel, size_t size, paddingType_t paddingType, size_t dilation,
                size_t stride);

/*! Initialize a kernel with EXPLICIT symmetric integer padding (PyTorch-style:
 *  `padding` zeros are prepended and appended before the windowed op). Sets
 *  paddingType = EXPLICIT and stores the pad amount. Unlike SAME — which picks
 *  the MINIMAL padding that preserves ceil(L/stride) and may split it
 *  asymmetrically — EXPLICIT pads exactly `padding` on each side, so a stride>1
 *  conv can reproduce a PyTorch conv trained with `padding=N` bit-for-bit. */
void initKernelExplicit(kernel_t *kernel, size_t size, size_t padding, size_t dilation,
                        size_t stride);

#endif // ODT_KERNEL_H
