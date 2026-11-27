#ifndef ODT_SLIDING_WINDOW_2D_H
#define ODT_SLIDING_WINDOW_2D_H

#include <stdlib.h>

#include "Kernel.h"
#include "SlidingWindow1d.h"

/* 2D windows are the product of two independent 1D windows: every field is
 * windowGeometry1dCalc / windowSlice1dAt on that axis, never computed here. */
typedef struct windowGeometry2d {
    windowGeometry1d_t h;
    windowGeometry1d_t w;
} windowGeometry2d_t;

typedef struct windowSlice2d {
    windowSlice1d_t h;
    windowSlice1d_t w;
} windowSlice2d_t;

windowGeometry2d_t windowGeometry2dCalc(size_t inputH, size_t inputW, kernel2d_t const *kernel);

windowSlice2d_t windowSlice2dAt(windowGeometry2d_t const *g, size_t outH, size_t outW);

#endif // ODT_SLIDING_WINDOW_2D_H
