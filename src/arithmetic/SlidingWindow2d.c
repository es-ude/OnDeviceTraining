#define SOURCE_FILE "ODT_SLIDING_WINDOW_2D"

#include "SlidingWindow2d.h"

windowGeometry2d_t windowGeometry2dCalc(size_t inputH, size_t inputW, kernel2d_t const *kernel) {
    return (windowGeometry2d_t){.h = windowGeometry1dCalc(inputH, &kernel->h),
                                .w = windowGeometry1dCalc(inputW, &kernel->w)};
}

windowSlice2d_t windowSlice2dAt(windowGeometry2d_t const *g, size_t outH, size_t outW) {
    return (windowSlice2d_t){.h = windowSlice1dAt(&g->h, outH), .w = windowSlice1dAt(&g->w, outW)};
}
