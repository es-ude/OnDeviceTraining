#define SOURCE_FILE "ODT_CONV2D_KERNEL"

#include "Conv2dKernel.h"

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
