#define SOURCE_FILE "ODT_CONV2D_KERNEL"

#include "Conv2dKernel.h"

#include "BfpKernelSupport.h"
#include "Common.h"
#include "Mul.h"
#include "Rounding.h"
#include "ScaleCanon.h"
#include "SlidingWindow2d.h"
#include "SymAccumGuard.h"
#include "SymGroupCursor.h"
#include "SymGroupFold.h"

void conv2dKernelFloat32(tensor_t const *input, tensor_t const *weight, tensor_t const *bias,
                         kernel2d_t const *kernel, size_t groups, tensor_t *output) {
    size_t const batch = input->shape->dimensions[0];
    size_t const inChannels = input->shape->dimensions[1];
    size_t const inH = input->shape->dimensions[2];
    size_t const inW = input->shape->dimensions[3];
    size_t const outChannels = output->shape->dimensions[1];
    size_t const outH = output->shape->dimensions[2];
    size_t const outW = output->shape->dimensions[3];
    size_t const kH = weight->shape->dimensions[2];
    size_t const kW = weight->shape->dimensions[3];

    size_t const inChPerGroup = inChannels / groups;
    size_t const outChPerGroup = outChannels / groups;
    windowGeometry2d_t const geom = windowGeometry2dCalc(inH, inW, kernel);

    float const *xArr = (float const *)input->data;
    float const *wArr = (float const *)weight->data;
    float const *bArr = bias ? (float const *)bias->data : NULL;
    float *yArr = (float *)output->data;

    for (size_t b = 0; b < batch; b++) {
        for (size_t g = 0; g < groups; g++) {
            size_t inLo = g * inChPerGroup;
            size_t outLo = g * outChPerGroup;

            for (size_t ocOffset = 0; ocOffset < outChPerGroup; ocOffset++) {
                size_t oc = outLo + ocOffset;
                for (size_t oh = 0; oh < outH; oh++) {
                    for (size_t ow = 0; ow < outW; ow++) {
                        windowSlice2d_t slice = windowSlice2dAt(&geom, oh, ow);
                        float sum = bArr ? bArr[oc] : 0.0f;

                        for (size_t icOffset = 0; icOffset < inChPerGroup; icOffset++) {
                            size_t ic = inLo + icOffset;
                            float const *xPlane = xArr + (b * inChannels + ic) * inH * inW;
                            float const *wTaps = wArr + (oc * inChPerGroup + icOffset) * kH * kW;
                            for (size_t i = 0; i < slice.h.validCount; i++) {
                                size_t ih = slice.h.firstValidInputIdx + i * geom.h.dilation;
                                size_t kh = slice.h.firstValidKernelOffset + i;
                                for (size_t j = 0; j < slice.w.validCount; j++) {
                                    size_t iw = slice.w.firstValidInputIdx + j * geom.w.dilation;
                                    size_t kw = slice.w.firstValidKernelOffset + j;
                                    sum += xPlane[ih * inW + iw] * wTaps[kh * kW + kw];
                                }
                            }
                        }

                        yArr[((b * outChannels + oc) * outH + oh) * outW + ow] = sum;
                    }
                }
            }
        }
    }
}

/* Conv shape and operand views shared by the SYM gather nests below. */
typedef struct conv2dSymView {
    size_t batch, inChannels, inH, inW, outChannels, outH, outW, kH, kW;
    size_t groups, inChPerGroup, outChPerGroup;
    const windowGeometry2d_t *geom;
    const int32_t *xArr;
    const int32_t *wArr;
    int32_t *yArr;
    const int32_t *seed;
} conv2dSymView_t;

#define CONV2D_SYM_VIEW_LOCALS(v)                                                                  \
    const size_t batch = (v)->batch, groups = (v)->groups, inChPerGroup = (v)->inChPerGroup;       \
    const size_t outChPerGroup = (v)->outChPerGroup, outChannels = (v)->outChannels;               \
    const size_t inChannels = (v)->inChannels, inH = (v)->inH, inW = (v)->inW;                     \
    const size_t outH = (v)->outH, outW = (v)->outW, kH = (v)->kH, kW = (v)->kW;                   \
    const windowGeometry2d_t geom = *(v)->geom;                                                    \
    const int32_t *xArr = (v)->xArr, *wArr = (v)->wArr, *seed = (v)->seed;                         \
    int32_t *yArr = (v)->yArr

static conv2dSymView_t conv2dSymViewOf(tensor_t const *input, tensor_t const *weight, size_t groups,
                                       tensor_t *output, const windowGeometry2d_t *geom,
                                       const int32_t *seed) {
    conv2dSymView_t v = {.batch = input->shape->dimensions[0],
                         .inChannels = input->shape->dimensions[1],
                         .inH = input->shape->dimensions[2],
                         .inW = input->shape->dimensions[3],
                         .outChannels = output->shape->dimensions[1],
                         .outH = output->shape->dimensions[2],
                         .outW = output->shape->dimensions[3],
                         .kH = weight->shape->dimensions[2],
                         .kW = weight->shape->dimensions[3],
                         .groups = groups,
                         .geom = geom,
                         .xArr = (const int32_t *)input->data,
                         .wArr = (const int32_t *)weight->data,
                         .yArr = (int32_t *)output->data,
                         .seed = seed};
    v.inChPerGroup = v.inChannels / groups;
    v.outChPerGroup = v.outChannels / groups;
    return v;
}

/* Instantiated twice by conv2dKernelSymInt32 with `checked` a compile-time
 * constant (SymAccumGuard.h): plain MACs, or every accumulate guarded. */
SYM_ACCUM_ALWAYS_INLINE void conv2dSymLoops(const conv2dSymView_t *v, const bool checked,
                                            const symAccumSite_t *site) {
    CONV2D_SYM_VIEW_LOCALS(v);

    for (size_t b = 0; b < batch; b++) {
        for (size_t g = 0; g < groups; g++) {
            size_t inLo = g * inChPerGroup;
            size_t outLo = g * outChPerGroup;

            for (size_t ocOffset = 0; ocOffset < outChPerGroup; ocOffset++) {
                size_t oc = outLo + ocOffset;
                for (size_t oh = 0; oh < outH; oh++) {
                    for (size_t ow = 0; ow < outW; ow++) {
                        windowSlice2d_t slice = windowSlice2dAt(&geom, oh, ow);
                        int32_t sum = seed[oc];

                        for (size_t icOffset = 0; icOffset < inChPerGroup; icOffset++) {
                            size_t ic = inLo + icOffset;
                            const int32_t *xPlane = xArr + (b * inChannels + ic) * inH * inW;
                            const int32_t *wTaps = wArr + (oc * inChPerGroup + icOffset) * kH * kW;
                            for (size_t i = 0; i < slice.h.validCount; i++) {
                                size_t ih = slice.h.firstValidInputIdx + i * geom.h.dilation;
                                size_t kh = slice.h.firstValidKernelOffset + i;
                                for (size_t j = 0; j < slice.w.validCount; j++) {
                                    size_t iw = slice.w.firstValidInputIdx + j * geom.w.dilation;
                                    size_t kw = slice.w.firstValidKernelOffset + j;
                                    sum = symMac(sum, xPlane[ih * inW + iw], wTaps[kh * kW + kw],
                                                 checked, site);
                                }
                            }
                        }

                        yArr[((b * outChannels + oc) * outH + oh) * outW + ow] = sum;
                    }
                }
            }
        }
    }
}

SYM_ACCUM_NOINLINE void conv2dSymLoopsSafe(const conv2dSymView_t *v, const symAccumSite_t *site) {
    conv2dSymLoops(v, false, site);
}

SYM_ACCUM_NOINLINE void conv2dSymLoopsChecked(const conv2dSymView_t *v,
                                              const symAccumSite_t *site) {
    conv2dSymLoops(v, true, site);
}

void conv2dKernelSymInt32(tensor_t const *input, tensor_t const *weight, tensor_t const *bias,
                          kernel2d_t const *kernel, size_t groups, tensor_t *output,
                          rngStream_t *rs) {
    size_t const outChannels = output->shape->dimensions[1];
    windowGeometry2d_t const geom =
        windowGeometry2dCalc(input->shape->dimensions[2], input->shape->dimensions[3], kernel);

    float inScale = loadCanonScale(&((symInt32QConfig_t *)input->quantization->qConfig)->scale);
    float wScale = loadCanonScale(&((symInt32QConfig_t *)weight->quantization->qConfig)->scale);
    /* the stored product scale; the bias seed is refolded onto this same value */
    const float outputScale = canonProductScale(inScale, wScale, ODT_SCALE_NEAREST);

    int32_t seed[outChannels];
    if (bias != NULL) {
        int32_t const *bArr = (int32_t const *)bias->data;
        symInt32QConfig_t *biasQC = (symInt32QConfig_t *)bias->quantization->qConfig;
        const float biasScale = loadCanonScale(&biasQC->scale);
        for (size_t oc = 0; oc < outChannels; oc++) {
            seed[oc] = rescaleIntoAccumulatorScale(bArr[oc], biasScale, outputScale,
                                                   biasQC->roundingMode, rs);
        }
    } else {
        for (size_t oc = 0; oc < outChannels; oc++) {
            seed[oc] = 0;
        }
    }

    conv2dSymView_t view = conv2dSymViewOf(input, weight, groups, output, &geom, seed);
    /* Per output element: at most (Cin/g)*kH*kW products (padding only shrinks
     * it), on top of the bias seed. */
    uint8_t xBits = ((symInt32QConfig_t *)input->quantization->qConfig)->qMaxBits;
    uint8_t wBits = ((symInt32QConfig_t *)weight->quantization->qConfig)->qMaxBits;
    symAccumSite_t site = symAccumSiteInit("conv2dKernelSymInt32",
                                           view.inChPerGroup * view.kH * view.kW, xBits, wBits, 0);
    symAccumSiteSetSeeds(&site, seed, outChannels);
    if (symAccumProvenSafe(&site)) {
        conv2dSymLoopsSafe(&view, &site);
    } else {
        conv2dSymLoopsChecked(&view, &site);
    }

    symInt32QConfig_t *outputQC = (symInt32QConfig_t *)output->quantization->qConfig;
    storeCanonScale(&outputQC->scale, outputScale);
    outputQC->qMaxBits = symAccumResultBits(&site);
}

/* Channel-aligned legacy loop (groupSize a multiple of the (Cin/g)*kH*kW
 * row): one group, and one float factor, per output channel; one combine per
 * output element, skipped (no SR draw) when the window has no valid tap. */
SYM_ACCUM_ALWAYS_INLINE void
conv2dSymGroupedAlignedLoops(const conv2dSymView_t *v, const symQConfig_t *weightGroups,
                             float inScale, float sAcc, roundingMode_t roundingMode,
                             rngStream_t *rs, const bool checked, const symAccumSite_t *partialSite,
                             const symAccumSite_t *accSite) {
    CONV2D_SYM_VIEW_LOCALS(v);
    const size_t rowLength = inChPerGroup * kH * kW;
    const size_t groupSize = weightGroups->groupSize;

    for (size_t b = 0; b < batch; b++) {
        for (size_t g = 0; g < groups; g++) {
            size_t inLo = g * inChPerGroup;
            size_t outLo = g * outChPerGroup;

            for (size_t ocOffset = 0; ocOffset < outChPerGroup; ocOffset++) {
                size_t oc = outLo + ocOffset;
                size_t wBase = oc * rowLength;
                const float factor =
                    inScale * loadCanonScale(&weightGroups->scales[wBase / groupSize]);

                for (size_t oh = 0; oh < outH; oh++) {
                    for (size_t ow = 0; ow < outW; ow++) {
                        windowSlice2d_t slice = windowSlice2dAt(&geom, oh, ow);
                        int32_t acc = seed[oc];
                        int32_t partial = 0;

                        for (size_t icOffset = 0; icOffset < inChPerGroup; icOffset++) {
                            const int32_t *xPlane =
                                xArr + (b * inChannels + inLo + icOffset) * inH * inW;
                            const int32_t *wTaps = wArr + wBase + icOffset * kH * kW;
                            for (size_t i = 0; i < slice.h.validCount; i++) {
                                size_t ih = slice.h.firstValidInputIdx + i * geom.h.dilation;
                                size_t kh = slice.h.firstValidKernelOffset + i;
                                for (size_t j = 0; j < slice.w.validCount; j++) {
                                    size_t iw = slice.w.firstValidInputIdx + j * geom.w.dilation;
                                    size_t kw = slice.w.firstValidKernelOffset + j;
                                    partial = symMac(partial, xPlane[ih * inW + iw],
                                                     wTaps[kh * kW + kw], checked, partialSite);
                                }
                            }
                        }
                        if (slice.h.validCount > 0 && slice.w.validCount > 0) {
                            acc = symAdd(acc,
                                         rescalePartialIntoAccumulatorScale(partial, factor, sAcc,
                                                                            roundingMode, rs),
                                         checked, accSite);
                        }

                        yArr[((b * outChannels + oc) * outH + oh) * outW + ow] = acc;
                    }
                }
            }
        }
    }
}

/* Legacy grouped gather (conv1dSymGroupedLoops' cursor walk): each (ic, kh)
 * row's valid taps are one contiguous weight run, split where the cursor's
 * group ends; a group change combines the finished partial into sAcc. */
SYM_ACCUM_ALWAYS_INLINE void
conv2dSymGroupedLoops(const conv2dSymView_t *v, const symQConfig_t *weightGroups, float inScale,
                      float sAcc, roundingMode_t roundingMode, rngStream_t *rs, const bool checked,
                      const symAccumSite_t *partialSite, const symAccumSite_t *accSite) {
    CONV2D_SYM_VIEW_LOCALS(v);
    const size_t groupSize = weightGroups->groupSize;
    const size_t rowLength = inChPerGroup * kH * kW;
    if (groupSize % rowLength == 0) {
        conv2dSymGroupedAlignedLoops(v, weightGroups, inScale, sAcc, roundingMode, rs, checked,
                                     partialSite, accSite);
        return;
    }
    const size_t dilW = geom.w.dilation;
    symGroupCursor_t cursor = {0};

    for (size_t b = 0; b < batch; b++) {
        for (size_t g = 0; g < groups; g++) {
            size_t inLo = g * inChPerGroup;
            size_t outLo = g * outChPerGroup;

            for (size_t ocOffset = 0; ocOffset < outChPerGroup; ocOffset++) {
                size_t oc = outLo + ocOffset;
                size_t wBase = oc * rowLength;

                for (size_t oh = 0; oh < outH; oh++) {
                    for (size_t ow = 0; ow < outW; ow++) {
                        windowSlice2d_t slice = windowSlice2dAt(&geom, oh, ow);
                        int32_t acc = seed[oc];
                        int32_t partial = 0;
                        bool visited = false;

                        for (size_t icOffset = 0; icOffset < inChPerGroup; icOffset++) {
                            size_t xPlane = (b * inChannels + inLo + icOffset) * inH * inW;
                            for (size_t i = 0; i < slice.h.validCount; i++) {
                                size_t ih = slice.h.firstValidInputIdx + i * geom.h.dilation;
                                size_t kh = slice.h.firstValidKernelOffset + i;
                                size_t xIdx = xPlane + ih * inW + slice.w.firstValidInputIdx;
                                size_t wIdx = wBase + (icOffset * kH + kh) * kW +
                                              slice.w.firstValidKernelOffset;
                                size_t wRowEnd = wIdx + slice.w.validCount;
                                while (wIdx < wRowEnd) {
                                    if (!symGroupCursorHolds(&cursor, wIdx)) {
                                        if (visited) {
                                            acc = symAdd(
                                                acc,
                                                rescalePartialIntoAccumulatorScale(
                                                    partial,
                                                    inScale *
                                                        loadCanonScale(
                                                            &weightGroups->scales[cursor.group]),
                                                    sAcc, roundingMode, rs),
                                                checked, accSite);
                                            partial = 0;
                                        }
                                        symGroupCursorSeek(&cursor, wIdx, groupSize);
                                    }
                                    visited = true;
                                    size_t runEnd = cursor.end < wRowEnd ? cursor.end : wRowEnd;
                                    for (; wIdx < runEnd; wIdx++, xIdx += dilW) {
                                        partial = symMac(partial, xArr[xIdx], wArr[wIdx], checked,
                                                         partialSite);
                                    }
                                }
                            }
                        }
                        /* Tail combine: the last group visited. */
                        if (visited) {
                            acc = symAdd(
                                acc,
                                rescalePartialIntoAccumulatorScale(
                                    partial,
                                    inScale * loadCanonScale(&weightGroups->scales[cursor.group]),
                                    sAcc, roundingMode, rs),
                                checked, accSite);
                        }

                        yArr[((b * outChannels + oc) * outH + oh) * outW + ow] = acc;
                    }
                }
            }
        }
    }
}

#define CONV2D_GROUPED_PARAMS                                                                      \
    const conv2dSymView_t *v, const symQConfig_t *weightGroups, float inScale, float sAcc,         \
        roundingMode_t roundingMode, rngStream_t *rs, const symAccumSite_t *partialSite,           \
        const symAccumSite_t *accSite
#define CONV2D_GROUPED_ARGS(checked)                                                               \
    v, weightGroups, inScale, sAcc, roundingMode, rs, checked, partialSite, accSite

SYM_ACCUM_NOINLINE void conv2dSymGroupedLoopsSafe(CONV2D_GROUPED_PARAMS) {
    conv2dSymGroupedLoops(CONV2D_GROUPED_ARGS(false));
}

SYM_ACCUM_NOINLINE void conv2dSymGroupedLoopsChecked(CONV2D_GROUPED_PARAMS) {
    conv2dSymGroupedLoops(CONV2D_GROUPED_ARGS(true));
}

/* Fold path, channel-aligned groups: one integer combine per output element
 * (SymGroupFold.h), unchecked by the entry's proof of the widened site. */
SYM_ACCUM_ALWAYS_INLINE void
conv2dSymGroupedFoldAligned(const conv2dSymView_t *v, const symQConfig_t *weightGroups,
                            const symGroupFold_t *fold, roundingMode_t roundingMode,
                            rngStream_t *rs, const symAccumSite_t *partialSite,
                            const symAccumSite_t *accSite) {
    CONV2D_SYM_VIEW_LOCALS(v);
    const size_t rowLength = inChPerGroup * kH * kW;
    const size_t groupSize = weightGroups->groupSize;

    for (size_t b = 0; b < batch; b++) {
        for (size_t g = 0; g < groups; g++) {
            size_t inLo = g * inChPerGroup;
            size_t outLo = g * outChPerGroup;

            for (size_t ocOffset = 0; ocOffset < outChPerGroup; ocOffset++) {
                size_t oc = outLo + ocOffset;
                size_t wBase = oc * rowLength;
                const odtScale_t s = odtScaleLoad(&weightGroups->scales[wBase / groupSize]);
                const uint32_t shift = symGroupFoldShift(fold, s);

                for (size_t oh = 0; oh < outH; oh++) {
                    for (size_t ow = 0; ow < outW; ow++) {
                        windowSlice2d_t slice = windowSlice2dAt(&geom, oh, ow);
                        int32_t acc = seed[oc];
                        int32_t partial = 0;

                        for (size_t icOffset = 0; icOffset < inChPerGroup; icOffset++) {
                            const int32_t *xPlane =
                                xArr + (b * inChannels + inLo + icOffset) * inH * inW;
                            const int32_t *wTaps = wArr + wBase + icOffset * kH * kW;
                            for (size_t i = 0; i < slice.h.validCount; i++) {
                                size_t ih = slice.h.firstValidInputIdx + i * geom.h.dilation;
                                size_t kh = slice.h.firstValidKernelOffset + i;
                                for (size_t j = 0; j < slice.w.validCount; j++) {
                                    size_t iw = slice.w.firstValidInputIdx + j * geom.w.dilation;
                                    size_t kw = slice.w.firstValidKernelOffset + j;
                                    partial = symMac(partial, xPlane[ih * inW + iw],
                                                     wTaps[kh * kW + kw], false, partialSite);
                                }
                            }
                        }
                        if (slice.h.validCount > 0 && slice.w.validCount > 0) {
                            acc =
                                symAdd(acc, symMulShiftRound(partial, s.m, shift, roundingMode, rs),
                                       false, accSite);
                        }

                        yArr[((b * outChannels + oc) * outH + oh) * outW + ow] = acc;
                    }
                }
            }
        }
    }
}

/* Fold path, groups that do not line up with a weight row: the row is
 * (Cin/g)*kH sub-rows of kW taps, (ic, kh) in storage order, and its group
 * pieces sit at fixed (sub-row, tap) positions (symGroupRowWalk). Every window
 * walks them in ascending order and combines a piece once iff it had a valid
 * tap; a sub-row whose kh lies outside the window's valid rows has none. The
 * (ic, kh) of a sub-row is tracked by counting, so no divide per piece. */
SYM_ACCUM_ALWAYS_INLINE void
conv2dSymGroupedFoldSegments(const conv2dSymView_t *v, const symQConfig_t *weightGroups,
                             const symGroupFold_t *fold, roundingMode_t roundingMode,
                             rngStream_t *rs, const symAccumSite_t *partialSite,
                             const symAccumSite_t *accSite) {
    CONV2D_SYM_VIEW_LOCALS(v);
    const size_t rowLength = inChPerGroup * kH * kW;
    const size_t dilH = geom.h.dilation, dilW = geom.w.dilation;
    const symGroupRowWalk_t walk =
        symGroupRowWalkInit(weightGroups->groupSize, kW, inChPerGroup * kH);

    for (size_t b = 0; b < batch; b++) {
        for (size_t g = 0; g < groups; g++) {
            size_t inLo = g * inChPerGroup;
            size_t outLo = g * outChPerGroup;

            for (size_t ocOffset = 0; ocOffset < outChPerGroup; ocOffset++) {
                size_t oc = outLo + ocOffset;
                size_t wBase = oc * rowLength;
                const symGroupRowPiece_t first = symGroupRowFirstPiece(&walk, wBase);

                for (size_t oh = 0; oh < outH; oh++) {
                    for (size_t ow = 0; ow < outW; ow++) {
                        windowSlice2d_t slice = windowSlice2dAt(&geom, oh, ow);
                        int32_t acc = seed[oc];
                        const size_t khLo = slice.h.firstValidKernelOffset;
                        const size_t khHi = khLo + slice.h.validCount;
                        const size_t kValidLo = slice.w.firstValidKernelOffset;
                        const size_t kValidHi = kValidLo + slice.w.validCount;
                        const size_t xBase = (b * inChannels + inLo) * inH * inW +
                                             slice.h.firstValidInputIdx * inW +
                                             slice.w.firstValidInputIdx;
                        symGroupRowPiece_t p = first;
                        size_t row = 0, ic = 0, kh = 0; /* sub-row and its (ic, kh) */

                        do {
                            int32_t partial = 0;
                            bool hasTap = false;
                            /* a piece ending at tap 0 of chHi takes nothing from it */
                            const size_t rowEnd = p.kHi > 0 ? p.chHi + 1 : p.chHi;
                            for (; row < p.chLo; row++) {
                                if (++kh == kH) {
                                    kh = 0;
                                    ic++;
                                }
                            }
                            for (size_t r = row, rIc = ic, rKh = kh; r < rowEnd; r++) {
                                if (rKh >= khLo && rKh < khHi) {
                                    size_t kLo = r == p.chLo ? p.kLo : 0;
                                    size_t kHi = r == p.chHi ? p.kHi : kW;
                                    kLo = kLo > kValidLo ? kLo : kValidLo;
                                    kHi = kHi < kValidHi ? kHi : kValidHi;
                                    if (kLo < kHi) {
                                        hasTap = true;
                                        size_t xIdx = xBase + rIc * inH * inW +
                                                      (rKh - khLo) * dilH * inW +
                                                      (kLo - kValidLo) * dilW;
                                        size_t wIdx = wBase + r * kW + kLo;
                                        for (size_t k = kLo; k < kHi; k++, wIdx++, xIdx += dilW) {
                                            partial = symMac(partial, xArr[xIdx], wArr[wIdx], false,
                                                             partialSite);
                                        }
                                    }
                                }
                                if (++rKh == kH) {
                                    rKh = 0;
                                    rIc++;
                                }
                            }
                            if (hasTap) {
                                const odtScale_t s = odtScaleLoad(&weightGroups->scales[p.group]);
                                acc = symAdd(acc,
                                             symMulShiftRound(partial, s.m,
                                                              symGroupFoldShift(fold, s),
                                                              roundingMode, rs),
                                             false, accSite);
                            }
                        } while (symGroupRowNextPiece(&walk, &p));

                        yArr[((b * outChannels + oc) * outH + oh) * outW + ow] = acc;
                    }
                }
            }
        }
    }
}

SYM_ACCUM_NOINLINE void
conv2dSymGroupedFoldLoops(const conv2dSymView_t *v, const symQConfig_t *weightGroups,
                          const symGroupFold_t *fold, roundingMode_t roundingMode, rngStream_t *rs,
                          const symAccumSite_t *partialSite, const symAccumSite_t *accSite) {
    if (weightGroups->groupSize % (v->inChPerGroup * v->kH * v->kW) == 0) {
        conv2dSymGroupedFoldAligned(v, weightGroups, fold, roundingMode, rs, partialSite, accSite);
    } else {
        conv2dSymGroupedFoldSegments(v, weightGroups, fold, roundingMode, rs, partialSite, accSite);
    }
}

/* Per-output-channel bias seed at the accumulator scale (NULL bias -> all
 * zero); one SR draw per channel, before any combine. */
static void conv2dGroupedBiasSeeds(const tensor_t *bias, size_t outChannels, float accScale,
                                   rngStream_t *rs, int32_t *seed) {
    if (bias == NULL) {
        for (size_t oc = 0; oc < outChannels; oc++) {
            seed[oc] = 0;
        }
        return;
    }
    int32_t const *bArr = (int32_t const *)bias->data;
    symInt32QConfig_t *biasQC = (symInt32QConfig_t *)bias->quantization->qConfig;
    const float biasScale = loadCanonScale(&biasQC->scale);
    for (size_t oc = 0; oc < outChannels; oc++) {
        seed[oc] =
            rescaleIntoAccumulatorScale(bArr[oc], biasScale, accScale, biasQC->roundingMode, rs);
    }
}

void conv2dKernelSymInt32Grouped(tensor_t const *input, tensor_t const *weight,
                                 tensor_t const *bias, kernel2d_t const *kernel, size_t groups,
                                 tensor_t *output, const symGroupedWeight_t *groupedWeight,
                                 rngStream_t *rs) {
    size_t const outChannels = output->shape->dimensions[1];
    windowGeometry2d_t const geom =
        windowGeometry2dCalc(input->shape->dimensions[2], input->shape->dimensions[3], kernel);
    const symQConfig_t *weightGroups = groupedWeight->groups;
    symInt32QConfig_t *inQC = (symInt32QConfig_t *)input->quantization->qConfig;
    /* the scratch weight's config carries the op's rounding mode */
    symInt32QConfig_t *wQC = (symInt32QConfig_t *)weight->quantization->qConfig;

    int32_t seed[outChannels];
    conv2dSymView_t view = conv2dSymViewOf(input, weight, groups, output, &geom, seed);

    /* N = (Cin/g)*kH*kW products per output element, at most min(groupSize, N)
     * of them per raw partial; the weight range is its code domain's
     * (SymGroupedWeight.h). */
    size_t nTerms = view.inChPerGroup * view.kH * view.kW;
    int32_t xMin, xMax, wMin, wMax;
    symAccumWidthRange(inQC->qMaxBits, &xMin, &xMax);
    symGroupedWeightRange(groupedWeight, &wMin, &wMax);
    size_t partialTerms = weightGroups->groupSize < nTerms ? weightGroups->groupSize : nTerms;
    symAccumSite_t partialSite = symAccumSiteInitRanges(
        "conv2dKernelSymInt32Grouped (raw group partial)", partialTerms, xMin, xMax, wMin, wMax, 0);

    /* The integer combine unless the input is wider than 16 bits or no F >= 1
     * is provable (the bias seed takes part in the proof): then legacy float. */
    const odtScale_t inScaleD = odtScaleLoad(&inQC->scale);
    const uint64_t seedAtFracMax =
        bias != NULL ? symGroupFoldBiasSeedAtFracMax(
                           (const int32_t *)bias->data, outChannels,
                           odtScaleLoad(&((symInt32QConfig_t *)bias->quantization->qConfig)->scale),
                           weightGroups, inScaleD)
                     : 0u;
    const symGroupFold_t fold =
        symGroupFoldInit(weightGroups, inScaleD, inQC->qMaxBits, nTerms, wMin, wMax, seedAtFracMax);
    if (!fold.legacy) {
        conv2dGroupedBiasSeeds(bias, outChannels, odtScaleToFloat(fold.accScale), rs, seed);
        const int32_t widen = (int32_t)1 << fold.fracBits;
        /* Re-check the widened site with the seed bound and with the actual
         * seeds before the unchecked loops (setup-time only). */
        symAccumSite_t proven =
            symAccumSiteInitRanges("conv2dKernelSymInt32Grouped (fold accumulator)", nTerms,
                                   xMin * widen - 1, xMax * widen + 1, wMin, wMax, fold.maxAbsSeed);
        symAccumSite_t accSite =
            symAccumSiteInitRanges("conv2dKernelSymInt32Grouped (fold accumulator)", nTerms,
                                   xMin * widen - 1, xMax * widen + 1, wMin, wMax, 0);
        symAccumSiteSetSeeds(&accSite, seed, outChannels);
        if (!symAccumProvenSafe(&proven) || !symAccumProvenSafe(&accSite) ||
            !symAccumProvenSafe(&partialSite)) {
            PRINT_ERROR("conv2dKernelSymInt32Grouped: fold site not proven (F=%u)",
                        (unsigned)fold.fracBits);
            exit(1);
        }
        conv2dSymGroupedFoldLoops(&view, weightGroups, &fold, wQC->roundingMode, rs, &partialSite,
                                  &accSite);

        symInt32QConfig_t *outputQC = (symInt32QConfig_t *)output->quantization->qConfig;
        odtScaleStore(&outputQC->scale, fold.accScale);
        outputQC->qMaxBits = symAccumResultBits(&accSite);
        return;
    }

    /* Legacy float path: s_acc = s_in * max_g(scales[g]), CEIL so every group
     * factor stays <= 1 (the rescaled site's proof). */
    float inScale = loadCanonScale(&inQC->scale);
    float maxScale = loadCanonScale(&weightGroups->scales[0]);
    for (size_t g = 1; g < weightGroups->numGroups; g++) {
        const float groupScale = loadCanonScale(&weightGroups->scales[g]);
        if (groupScale > maxScale) {
            maxScale = groupScale;
        }
    }
    const float sAcc = canonProductScale(inScale, maxScale, ODT_SCALE_CEIL);
    conv2dGroupedBiasSeeds(bias, outChannels, sAcc, rs, seed);

    symAccumSite_t accSite = symAccumSiteInitRangesRescaled(
        "conv2dKernelSymInt32Grouped (rescaled accumulator)", nTerms, xMin, xMax, wMin, wMax, 0);
    symAccumSiteSetSeeds(&accSite, seed, outChannels);
    if (symAccumProvenSafe(&accSite)) {
        conv2dSymGroupedLoopsSafe(&view, weightGroups, inScale, sAcc, wQC->roundingMode, rs,
                                  &partialSite, &accSite);
    } else {
        conv2dSymGroupedLoopsChecked(&view, weightGroups, inScale, sAcc, wQC->roundingMode, rs,
                                     &partialSite, &accSite);
    }

    symInt32QConfig_t *outputQC = (symInt32QConfig_t *)output->quantization->qConfig;
    storeCanonScale(&outputQC->scale, sAcc);
    outputQC->qMaxBits = symAccumResultBits(&accSite);
}

/* ---- Integer-only forward (arithmetic-bfp.md section 13): conv2dKernelBfpRaw ---- */

/* The row maxima of the pre-pass, read per output row (b, oc); INT16_MIN
 * marks a run without nonzero codes. */
typedef struct conv2dBfpRowTops {
    const int16_t *inMaxByBatchGroup; /* [batch * groups]: input planes of a conv group */
    const int16_t *wMax;              /* [outChannels]: the weight row */
    const int16_t *biasE;             /* [outChannels] or NULL */
    const int32_t *biasCodes;         /* [outChannels] or NULL: a zero bias sets nothing */
    const uint16_t *convGroupOf;      /* [outChannels] */
    size_t groups;
} conv2dBfpRowTops_t;

/* The row's top, or BFP_NO_LIVE_EXP when nothing in it is nonzero. */
static int conv2dBfpRowTop(const conv2dBfpRowTops_t *t, size_t b, size_t oc) {
    int e =
        bfpLiveExpSum(bfpLiveExpFrom16(t->inMaxByBatchGroup[b * t->groups + t->convGroupOf[oc]]),
                      bfpLiveExpFrom16(t->wMax[oc]));
    if (t->biasE != NULL && t->biasCodes[oc] != 0 && t->biasE[oc] > e) {
        e = t->biasE[oc];
    }
    return e;
}

/* What the walk of conv2dKernelBfpRaw reads; the tables are the pre-pass's. */
typedef struct conv2dBfpRawWalk {
    size_t batch, groups, inChannels, inH, inW, outChannels, outH, outW, kH, kW;
    size_t inChPerGroup, outChPerGroup, gsz, segmentLimit;
    windowGeometry2d_t geom;
    const bfpQConfig_t *inQC;
    const bfpQConfig_t *wQC;
    int32_t inExpBias, wExpBias;
    const int32_t *xArr;
    const int32_t *wArr;
    const int32_t *bArr;  /* NULL without bias */
    const int16_t *biasE; /* [outChannels] */
    const int16_t *rawE;  /* E_acc per raw target group */
    int32_t *mant;
} conv2dBfpRawWalk_t;

/* The MAC walk (BFP_WALK_NOINLINE: no VLA in this frame). conv1dKernelBfpRawWalk
 * with the tap loop split into kh rows of contiguous kw taps; a run never
 * spans a kh row (the indices jump there), but the segment state does. */
BFP_WALK_NOINLINE void conv2dKernelBfpRawWalk(const conv2dBfpRawWalk_t *p) {
    size_t batch = p->batch, groups = p->groups, inChannels = p->inChannels;
    size_t inH = p->inH, inW = p->inW, outChannels = p->outChannels;
    size_t outH = p->outH, outW = p->outW, kH = p->kH, kW = p->kW;
    size_t inChPerGroup = p->inChPerGroup, outChPerGroup = p->outChPerGroup;
    size_t gsz = p->gsz, segmentLimit = p->segmentLimit;
    windowGeometry2d_t geom = p->geom;
    const bfpQConfig_t *inQC = p->inQC;
    const bfpQConfig_t *wQC = p->wQC;
    int32_t inExpBias = p->inExpBias, wExpBias = p->wExpBias;
    int32_t const *xArr = p->xArr;
    int32_t const *wArr = p->wArr;
    int32_t const *bArr = p->bArr;
    const int16_t *biasE = p->biasE;
    const int16_t *rawE = p->rawE;
    int32_t *mant = p->mant;

    bfpGroupRange_t inRange = {0};
    bfpGroupRange_t wRange = {0};
    size_t targetGroup = 0;
    size_t targetEnd = gsz;
    int eAcc = rawE[0];
    /* Bias as one more segment, hoisted: realigned only when the channel or
     * the target group's exponent changes. */
    int32_t biasSeed = 0;
    size_t seedOc = SIZE_MAX;
    int seedE = INT_MIN;

    for (size_t b = 0; b < batch; b++) {
        for (size_t g = 0; g < groups; g++) {
            size_t inLo = g * inChPerGroup;
            size_t outLo = g * outChPerGroup;

            for (size_t ocOffset = 0; ocOffset < outChPerGroup; ocOffset++) {
                size_t oc = outLo + ocOffset;
                size_t wBase = oc * inChPerGroup * kH * kW;

                for (size_t oh = 0; oh < outH; oh++) {
                    for (size_t ow = 0; ow < outW; ow++) {
                        windowSlice2d_t slice = windowSlice2dAt(&geom, oh, ow);
                        size_t outIdx = ((b * outChannels + oc) * outH + oh) * outW + ow;
                        if (outIdx >= targetEnd) {
                            targetGroup++;
                            targetEnd += gsz;
                            eAcc = rawE[targetGroup];
                        }
                        if (bArr != NULL && (oc != seedOc || eAcc != seedE)) {
                            biasSeed = bfpAlignPartial(bArr[oc], eAcc - biasE[oc]);
                            seedOc = oc;
                            seedE = eAcc;
                        }
                        int32_t acc = biasSeed;
                        int32_t partial = 0;
                        size_t segCount = 0;
                        size_t currentInGroup = 0;
                        size_t currentWGroup = SIZE_MAX;

                        for (size_t icOffset = 0; icOffset < inChPerGroup; icOffset++) {
                            size_t xPlane = (b * inChannels + inLo + icOffset) * inH * inW;
                            size_t wTaps = wBase + icOffset * kH * kW;
                            for (size_t i = 0; i < slice.h.validCount; i++) {
                                size_t ih = slice.h.firstValidInputIdx + i;
                                size_t kh = slice.h.firstValidKernelOffset + i;
                                size_t xRow = xPlane + ih * inW + slice.w.firstValidInputIdx;
                                size_t wRow = wTaps + kh * kW + slice.w.firstValidKernelOffset;
                                size_t j = 0;
                                while (j < slice.w.validCount) {
                                    size_t inGroup = bfpGroupAt(&inRange, inQC, xRow + j);
                                    size_t wGroup = bfpGroupAt(&wRange, wQC, wRow + j);

                                    if (currentWGroup == SIZE_MAX) {
                                        currentInGroup = inGroup;
                                        currentWGroup = wGroup;
                                    } else if (inGroup != currentInGroup ||
                                               wGroup != currentWGroup ||
                                               segCount == segmentLimit) {
                                        /* A segment closes on EITHER operand's
                                         * group change or at the int32 limit:
                                         * its partial is aligned to E_acc. */
                                        acc += bfpAlignPartial(
                                            partial,
                                            eAcc -
                                                ((int)inQC->exponents[currentInGroup] - inExpBias +
                                                 (int)wQC->exponents[currentWGroup] - wExpBias));
                                        partial = 0;
                                        segCount = 0;
                                        currentInGroup = inGroup;
                                        currentWGroup = wGroup;
                                    }

                                    /* The kw taps from j that stay in both
                                     * cached groups and under the segment limit
                                     * need no lookup and no segment check. */
                                    size_t run = bfpTapsBelow(wRow + j, wRange.end, 1,
                                                              slice.w.validCount - j);
                                    run = bfpTapsBelow(xRow + j, inRange.end, 1, run);
                                    if (run > segmentLimit - segCount) {
                                        run = segmentLimit - segCount;
                                    }
                                    segCount += run;
                                    for (size_t runEnd = j + run; j < runEnd; j++) {
                                        partial += mulInt32s(xArr[xRow + j], wArr[wRow + j]);
                                    }
                                }
                            }
                        }
                        if (currentWGroup != SIZE_MAX) {
                            acc += bfpAlignPartial(
                                partial, eAcc - ((int)inQC->exponents[currentInGroup] - inExpBias +
                                                 (int)wQC->exponents[currentWGroup] - wExpBias));
                        }

                        mant[outIdx] = acc;
                    }
                }
            }
        }
    }
}

/* Contract in Conv2dKernel.h. conv1dKernelBfpRaw's pre-pass with the input
 * row of (b, ic) spanning H*W and the output row of (b, oc) Ho*Wo. */
void conv2dKernelBfpRaw(tensor_t const *input, tensor_t const *weight, tensor_t const *bias,
                        kernel2d_t const *kernel, size_t groups, tensor_t *output) {
    size_t batch = input->shape->dimensions[0];
    size_t inChannels = input->shape->dimensions[1];
    size_t inH = input->shape->dimensions[2];
    size_t inW = input->shape->dimensions[3];
    size_t outChannels = output->shape->dimensions[1];
    size_t outH = output->shape->dimensions[2];
    size_t outW = output->shape->dimensions[3];
    size_t kH = weight->shape->dimensions[2];
    size_t kW = weight->shape->dimensions[3];

    size_t inChPerGroup = inChannels / groups;
    size_t outChPerGroup = outChannels / groups;
    size_t inPlane = inH * inW;
    size_t outPlane = outH * outW;

    bfpQConfig_t *inQC = input->quantization->qConfig;
    bfpQConfig_t *wQC = weight->quantization->qConfig;
    bfpQConfig_t *biasQC = bias != NULL ? bias->quantization->qConfig : NULL;
    windowGeometry2d_t geom = windowGeometry2dCalc(inH, inW, kernel);

    size_t outElems = batch * outChannels * outPlane;
    bfpRawQConfig_t *rawQC = output->quantization->qConfig;
    size_t gsz = bfpRawRequireOutput(rawQC, outElems, "conv2dKernelBfpRaw");
    int16_t *rawE = rawQC->exponents;
    if (outElems == 0) {
        return;
    }

    /* Static headroom proof over the nominal reduction (padded taps are a
     * superset of the visited ones); over-long runs split at the segment limit. */
    size_t reductionLen = inChPerGroup * kH * kW;
    int guard = bfpFoldGuardBits(reductionLen, inQC->mantissaBits, wQC->mantissaBits,
                                 biasQC != NULL ? biasQC->mantissaBits : 0, "conv2dKernelBfpRaw");
    size_t segmentLimit = bfpSegmentLimit(inQC->mantissaBits, wQC->mantissaBits);

    int32_t const *xArr = (int32_t const *)input->data;
    int32_t const *wArr = (int32_t const *)weight->data;
    int32_t const *bArr = bias != NULL ? (int32_t const *)bias->data : NULL;
    int32_t *mant = (int32_t *)output->data;

    int32_t inExpBias = bfpExponentBias(inQC);
    int32_t wExpBias = bfpExponentBias(wQC);

    /* Pre-pass (one read per operand code, stack tables sized by batch and
     * channels, never by H or W): per (batch, conv group) the input planes'
     * max exponent, per output channel the weight row's max and the bias
     * exponent, each over the groups holding a nonzero code. */
    int16_t inMaxByBatchGroup[batch * groups];
    int16_t wMax[outChannels];
    int16_t biasE[outChannels];
    uint16_t convGroupOf[outChannels];
    {
        bfpRowCursor_t c = {.group = 0, .groupEnd = inQC->groupSize};
        size_t row = 0;
        for (size_t b = 0; b < batch; b++) {
            for (size_t cg = 0; cg < groups; cg++) {
                int e = BFP_NO_LIVE_EXP;
                for (size_t icOffset = 0; icOffset < inChPerGroup; icOffset++) {
                    int er = bfpRowMaxExponent(&c, inQC, inExpBias, xArr, row * inPlane, inPlane);
                    if (er > e) {
                        e = er;
                    }
                    row++;
                }
                inMaxByBatchGroup[b * groups + cg] = bfpLiveExpTo16(e);
            }
        }
    }
    {
        bfpRowCursor_t c = {.group = 0, .groupEnd = wQC->groupSize};
        bfpGroupRange_t biasRange = {0};
        size_t cg = 0;
        size_t cgEnd = outChPerGroup;
        for (size_t oc = 0; oc < outChannels; oc++) {
            if (oc >= cgEnd) {
                cg++;
                cgEnd += outChPerGroup;
            }
            convGroupOf[oc] = (uint16_t)cg;
            wMax[oc] = bfpLiveExpTo16(
                bfpRowMaxExponent(&c, wQC, wExpBias, wArr, oc * reductionLen, reductionLen));
            biasE[oc] = biasQC != NULL
                            ? (int16_t)((int)biasQC->exponents[bfpGroupAt(&biasRange, biasQC, oc)] -
                                        bfpExponentBias(biasQC))
                            : 0;
        }
    }
    conv2dBfpRowTops_t tops = {.inMaxByBatchGroup = inMaxByBatchGroup,
                               .wMax = wMax,
                               .biasE = biasQC != NULL ? biasE : NULL,
                               .biasCodes = biasQC != NULL ? bArr : NULL,
                               .convGroupOf = convGroupOf,
                               .groups = groups};

    /* E_acc per raw target group: the max row top over the output rows the
     * group covers (it may straddle channels and batches), plus g. */
    {
        size_t rowB = 0, rowOc = 0;
        size_t rowEnd = outPlane;
        for (size_t t = 0; t < rawQC->numGroups; t++) {
            size_t tStart = t * gsz;
            size_t tEnd = tStart + gsz;
            while (tStart >= rowEnd) {
                if (++rowOc == outChannels) {
                    rowOc = 0;
                    rowB++;
                }
                rowEnd += outPlane;
            }
            int eTop = conv2dBfpRowTop(&tops, rowB, rowOc);
            size_t rB = rowB, rOc = rowOc, rEnd = rowEnd;
            while (tEnd > rEnd) {
                if (++rOc == outChannels) {
                    rOc = 0;
                    rB++;
                }
                rEnd += outPlane;
                int e = conv2dBfpRowTop(&tops, rB, rOc);
                if (e > eTop) {
                    eTop = e;
                }
            }
            rawE[t] = (int16_t)(bfpLiveTopOrZero(eTop) + guard);
        }
    }

    conv2dBfpRawWalk_t walk = {.batch = batch,
                               .groups = groups,
                               .inChannels = inChannels,
                               .inH = inH,
                               .inW = inW,
                               .outChannels = outChannels,
                               .outH = outH,
                               .outW = outW,
                               .kH = kH,
                               .kW = kW,
                               .inChPerGroup = inChPerGroup,
                               .outChPerGroup = outChPerGroup,
                               .gsz = gsz,
                               .segmentLimit = segmentLimit,
                               .geom = geom,
                               .inQC = inQC,
                               .wQC = wQC,
                               .inExpBias = inExpBias,
                               .wExpBias = wExpBias,
                               .xArr = xArr,
                               .wArr = wArr,
                               .bArr = bArr,
                               .biasE = biasE,
                               .rawE = rawE,
                               .mant = mant};
    conv2dKernelBfpRawWalk(&walk);
}
