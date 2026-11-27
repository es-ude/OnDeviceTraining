#define SOURCE_FILE "ODT_CONV2D_GRAD_KERNEL"

#include "Conv2dGradKernel.h"

#include <string.h>

#include "BfpKernelSupport.h"
#include "CheckedSize.h"
#include "Common.h"
#include "Mul.h"
#include "Rounding.h"
#include "ScaleCanon.h"
#include "SlidingWindow2d.h"
#include "SymAccumGuard.h"
#include "SymGroupCursor.h"
#include "SymGroupFold.h"

static void clearFloat(tensor_t *t) {
    float *arr = (float *)t->data;
    size_t const n = calcNumberOfElementsByTensor(t);
    for (size_t i = 0; i < n; i++) {
        arr[i] = 0.0f;
    }
}

void conv2dDxKernelFloat32(tensor_t const *lossGrad, tensor_t const *weight,
                           kernel2d_t const *kernel, size_t groups, tensor_t *dx) {
    size_t const batch = lossGrad->shape->dimensions[0];
    size_t const outChannels = lossGrad->shape->dimensions[1];
    size_t const outH = lossGrad->shape->dimensions[2];
    size_t const outW = lossGrad->shape->dimensions[3];
    size_t const inChannels = dx->shape->dimensions[1];
    size_t const inH = dx->shape->dimensions[2];
    size_t const inW = dx->shape->dimensions[3];
    size_t const kH = weight->shape->dimensions[2];
    size_t const kW = weight->shape->dimensions[3];

    size_t const inChPerGroup = inChannels / groups;
    size_t const outChPerGroup = outChannels / groups;
    windowGeometry2d_t const geom = windowGeometry2dCalc(inH, inW, kernel);
    size_t const strideH = geom.h.stride, strideW = geom.w.stride;
    size_t const dilH = geom.h.dilation, dilW = geom.w.dilation;

    float const *gyArr = (float const *)lossGrad->data;
    float const *wArr = (float const *)weight->data;
    float *dxArr = (float *)dx->data;
    clearFloat(dx);

    for (size_t b = 0; b < batch; b++) {
        for (size_t g = 0; g < groups; g++) {
            size_t inLo = g * inChPerGroup;
            size_t outLo = g * outChPerGroup;

            for (size_t ocOffset = 0; ocOffset < outChPerGroup; ocOffset++) {
                size_t oc = outLo + ocOffset;
                for (size_t oh = 0; oh < outH; oh++) {
                    size_t khLo, khHi;
                    convTValidTapRange(oh, strideH, dilH, geom.h.padLeft, inH, kH, &khLo, &khHi);
                    size_t ihFirst = oh * strideH + khLo * dilH - geom.h.padLeft;

                    for (size_t ow = 0; ow < outW; ow++) {
                        float gy = gyArr[((b * outChannels + oc) * outH + oh) * outW + ow];
                        size_t kwLo, kwHi;
                        convTValidTapRange(ow, strideW, dilW, geom.w.padLeft, inW, kW, &kwLo,
                                           &kwHi);
                        size_t iwFirst = ow * strideW + kwLo * dilW - geom.w.padLeft;

                        for (size_t icOffset = 0; icOffset < inChPerGroup; icOffset++) {
                            size_t ic = inLo + icOffset;
                            float *dxPlane = dxArr + (b * inChannels + ic) * inH * inW;
                            float const *wTaps = wArr + (oc * inChPerGroup + icOffset) * kH * kW;
                            size_t ih = ihFirst;
                            for (size_t kh = khLo; kh < khHi; kh++, ih += dilH) {
                                size_t iw = iwFirst;
                                for (size_t kw = kwLo; kw < kwHi; kw++, iw += dilW) {
                                    dxPlane[ih * inW + iw] += gy * wTaps[kh * kW + kw];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

void conv2dWeightGradKernelFloat32(tensor_t const *input, tensor_t const *lossGrad,
                                   kernel2d_t const *kernel, size_t groups, tensor_t *gradOut) {
    size_t const batch = input->shape->dimensions[0];
    size_t const inChannels = input->shape->dimensions[1];
    size_t const inH = input->shape->dimensions[2];
    size_t const inW = input->shape->dimensions[3];
    size_t const outChannels = lossGrad->shape->dimensions[1];
    size_t const outH = lossGrad->shape->dimensions[2];
    size_t const outW = lossGrad->shape->dimensions[3];
    size_t const kH = gradOut->shape->dimensions[2];
    size_t const kW = gradOut->shape->dimensions[3];

    size_t const inChPerGroup = inChannels / groups;
    size_t const outChPerGroup = outChannels / groups;
    windowGeometry2d_t const geom = windowGeometry2dCalc(inH, inW, kernel);

    float const *xArr = (float const *)input->data;
    float const *gyArr = (float const *)lossGrad->data;
    float *gwArr = (float *)gradOut->data;
    clearFloat(gradOut);

    for (size_t b = 0; b < batch; b++) {
        for (size_t g = 0; g < groups; g++) {
            size_t inLo = g * inChPerGroup;
            size_t outLo = g * outChPerGroup;

            for (size_t ocOffset = 0; ocOffset < outChPerGroup; ocOffset++) {
                size_t oc = outLo + ocOffset;
                for (size_t oh = 0; oh < outH; oh++) {
                    for (size_t ow = 0; ow < outW; ow++) {
                        windowSlice2d_t slice = windowSlice2dAt(&geom, oh, ow);
                        float gy = gyArr[((b * outChannels + oc) * outH + oh) * outW + ow];

                        for (size_t icOffset = 0; icOffset < inChPerGroup; icOffset++) {
                            size_t ic = inLo + icOffset;
                            float const *xPlane = xArr + (b * inChannels + ic) * inH * inW;
                            float *gwTaps = gwArr + (oc * inChPerGroup + icOffset) * kH * kW;
                            for (size_t i = 0; i < slice.h.validCount; i++) {
                                size_t ih = slice.h.firstValidInputIdx + i * geom.h.dilation;
                                size_t kh = slice.h.firstValidKernelOffset + i;
                                for (size_t j = 0; j < slice.w.validCount; j++) {
                                    size_t iw = slice.w.firstValidInputIdx + j * geom.w.dilation;
                                    size_t kw = slice.w.firstValidKernelOffset + j;
                                    gwTaps[kh * kW + kw] += xPlane[ih * inW + iw] * gy;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

void conv2dBiasGradKernelFloat32(tensor_t const *lossGrad, tensor_t *gradOut) {
    size_t const batch = lossGrad->shape->dimensions[0];
    size_t const outChannels = lossGrad->shape->dimensions[1];
    size_t const outH = lossGrad->shape->dimensions[2];
    size_t const outW = lossGrad->shape->dimensions[3];

    float const *gyArr = (float const *)lossGrad->data;
    float *gbArr = (float *)gradOut->data;

    for (size_t oc = 0; oc < outChannels; oc++) {
        float sum = 0.0f;
        for (size_t b = 0; b < batch; b++) {
            float const *gyPlane = gyArr + (b * outChannels + oc) * outH * outW;
            for (size_t oh = 0; oh < outH; oh++) {
                for (size_t ow = 0; ow < outW; ow++) {
                    sum += gyPlane[oh * outW + ow];
                }
            }
        }
        gbArr[oc] = sum;
    }
}

/* Shape and operand views of the SYM dx scatter: gy [batch, outChannels, outH,
 * outW] scattered through the Conv2d weight into dx [batch, inChannels, inH,
 * inW]. */
typedef struct conv2dDxSymView {
    size_t batch, inChannels, inH, inW, outChannels, outH, outW, kH, kW;
    size_t inChPerGroup, outChPerGroup, groups;
    windowGeometry2d_t geom;
    const int32_t *gyArr;
    const int32_t *wArr;
    int32_t *dxArr;
} conv2dDxSymView_t;

#define CONV2D_DX_VIEW_LOCALS(v)                                                                   \
    const size_t batch = (v)->batch, groups = (v)->groups, inChPerGroup = (v)->inChPerGroup;       \
    const size_t outChPerGroup = (v)->outChPerGroup, outChannels = (v)->outChannels;               \
    const size_t inChannels = (v)->inChannels, inH = (v)->inH, inW = (v)->inW;                     \
    const size_t outH = (v)->outH, outW = (v)->outW, kH = (v)->kH, kW = (v)->kW;                   \
    const windowGeometry2d_t geom = (v)->geom;                                                     \
    const size_t strideH = geom.h.stride, strideW = geom.w.stride;                                 \
    const size_t dilH = geom.h.dilation, dilW = geom.w.dilation;                                   \
    const int32_t *gyArr = (v)->gyArr, *wArr = (v)->wArr;                                          \
    int32_t *dxArr = (v)->dxArr

/* Zeroes dx: every scatter accumulates with +=. */
static conv2dDxSymView_t conv2dDxSymViewOf(tensor_t const *lossGrad, tensor_t const *weight,
                                           kernel2d_t const *kernel, size_t groups, tensor_t *dx) {
    conv2dDxSymView_t v = {.batch = lossGrad->shape->dimensions[0],
                           .outChannels = lossGrad->shape->dimensions[1],
                           .outH = lossGrad->shape->dimensions[2],
                           .outW = lossGrad->shape->dimensions[3],
                           .inChannels = dx->shape->dimensions[1],
                           .inH = dx->shape->dimensions[2],
                           .inW = dx->shape->dimensions[3],
                           .kH = weight->shape->dimensions[2],
                           .kW = weight->shape->dimensions[3],
                           .groups = groups,
                           .gyArr = (const int32_t *)lossGrad->data,
                           .wArr = (const int32_t *)weight->data,
                           .dxArr = (int32_t *)dx->data};
    v.inChPerGroup = v.inChannels / groups;
    v.outChPerGroup = v.outChannels / groups;
    v.geom = windowGeometry2dCalc(v.inH, v.inW, kernel);
    size_t const n = calcNumberOfElementsByTensor(dx);
    for (size_t i = 0; i < n; i++) {
        v.dxArr[i] = 0;
    }
    return v;
}

/* Instantiated twice by conv2dDxKernelSymInt32 (SymAccumGuard.h). */
SYM_ACCUM_ALWAYS_INLINE void conv2dDxSymScatter(const conv2dDxSymView_t *v, const bool checked,
                                                const symAccumSite_t *site) {
    CONV2D_DX_VIEW_LOCALS(v);

    for (size_t b = 0; b < batch; b++) {
        for (size_t g = 0; g < groups; g++) {
            size_t inLo = g * inChPerGroup;
            size_t outLo = g * outChPerGroup;

            for (size_t ocOffset = 0; ocOffset < outChPerGroup; ocOffset++) {
                size_t oc = outLo + ocOffset;
                for (size_t oh = 0; oh < outH; oh++) {
                    size_t khLo, khHi;
                    convTValidTapRange(oh, strideH, dilH, geom.h.padLeft, inH, kH, &khLo, &khHi);
                    size_t ihFirst = oh * strideH + khLo * dilH - geom.h.padLeft;

                    for (size_t ow = 0; ow < outW; ow++) {
                        int32_t gy = gyArr[((b * outChannels + oc) * outH + oh) * outW + ow];
                        size_t kwLo, kwHi;
                        convTValidTapRange(ow, strideW, dilW, geom.w.padLeft, inW, kW, &kwLo,
                                           &kwHi);
                        size_t iwFirst = ow * strideW + kwLo * dilW - geom.w.padLeft;

                        for (size_t icOffset = 0; icOffset < inChPerGroup; icOffset++) {
                            int32_t *dxPlane =
                                dxArr + (b * inChannels + inLo + icOffset) * inH * inW;
                            const int32_t *wTaps = wArr + (oc * inChPerGroup + icOffset) * kH * kW;
                            size_t ih = ihFirst;
                            for (size_t kh = khLo; kh < khHi; kh++, ih += dilH) {
                                size_t iw = iwFirst;
                                for (size_t kw = kwLo; kw < kwHi; kw++, iw += dilW) {
                                    size_t i = ih * inW + iw;
                                    dxPlane[i] =
                                        symMac(dxPlane[i], gy, wTaps[kh * kW + kw], checked, site);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

SYM_ACCUM_NOINLINE void conv2dDxSymScatterSafe(const conv2dDxSymView_t *v,
                                               const symAccumSite_t *site) {
    conv2dDxSymScatter(v, false, site);
}

SYM_ACCUM_NOINLINE void conv2dDxSymScatterChecked(const conv2dDxSymView_t *v,
                                                  const symAccumSite_t *site) {
    conv2dDxSymScatter(v, true, site);
}

void conv2dDxKernelSymInt32(tensor_t const *lossGrad, tensor_t const *weight,
                            kernel2d_t const *kernel, size_t groups, tensor_t *dx,
                            rngStream_t *rs) {
    (void)rs; /* exact integer scatter: nothing rounds */
    conv2dDxSymView_t view = conv2dDxSymViewOf(lossGrad, weight, kernel, groups, dx);

    float lossScale =
        loadCanonScale(&((symInt32QConfig_t *)lossGrad->quantization->qConfig)->scale);
    float wScale = loadCanonScale(&((symInt32QConfig_t *)weight->quantization->qConfig)->scale);

    /* At most (Cout/g)*kH*kW products reach one dx element; no seed. */
    uint8_t gyBits = ((symInt32QConfig_t *)lossGrad->quantization->qConfig)->qMaxBits;
    uint8_t wBits = ((symInt32QConfig_t *)weight->quantization->qConfig)->qMaxBits;
    symAccumSite_t site = symAccumSiteInit(
        "conv2dDxKernelSymInt32", view.outChPerGroup * view.kH * view.kW, gyBits, wBits, 0);
    if (symAccumProvenSafe(&site)) {
        conv2dDxSymScatterSafe(&view, &site);
    } else {
        conv2dDxSymScatterChecked(&view, &site);
    }

    symInt32QConfig_t *dxQC = (symInt32QConfig_t *)dx->quantization->qConfig;
    storeCanonScale(&dxQC->scale, canonProductScale(lossScale, wScale, ODT_SCALE_NEAREST));
    dxQC->qMaxBits = symAccumResultBits(&site);
}

/* Legacy grouped scatter (convTSymGroupedScatter): every product rescaled
 * into sAcc on its own; each (ic, kh) row's valid taps are a contiguous weight
 * run, split where the cursor's group ends. */
SYM_ACCUM_ALWAYS_INLINE void
conv2dDxSymGroupedScatter(const conv2dDxSymView_t *v, const symQConfig_t *weightGroups,
                          float inScale, float sAcc, roundingMode_t roundingMode, rngStream_t *rs,
                          const bool checked, const symAccumSite_t *site) {
    CONV2D_DX_VIEW_LOCALS(v);
    const size_t groupSize = weightGroups->groupSize;
    symGroupCursor_t cursor = {0};
    float factor = 0.0f; /* inScale * scales[cursor.group], refreshed on a cursor move */

    for (size_t b = 0; b < batch; b++) {
        for (size_t g = 0; g < groups; g++) {
            size_t inLo = g * inChPerGroup;
            size_t outLo = g * outChPerGroup;

            for (size_t ocOffset = 0; ocOffset < outChPerGroup; ocOffset++) {
                size_t oc = outLo + ocOffset;
                for (size_t oh = 0; oh < outH; oh++) {
                    size_t khLo, khHi;
                    convTValidTapRange(oh, strideH, dilH, geom.h.padLeft, inH, kH, &khLo, &khHi);
                    size_t ihFirst = oh * strideH + khLo * dilH - geom.h.padLeft;

                    for (size_t ow = 0; ow < outW; ow++) {
                        int32_t gy = gyArr[((b * outChannels + oc) * outH + oh) * outW + ow];
                        size_t kwLo, kwHi;
                        convTValidTapRange(ow, strideW, dilW, geom.w.padLeft, inW, kW, &kwLo,
                                           &kwHi);
                        size_t iwFirst = ow * strideW + kwLo * dilW - geom.w.padLeft;

                        for (size_t icOffset = 0; icOffset < inChPerGroup; icOffset++) {
                            int32_t *dxPlane =
                                dxArr + (b * inChannels + inLo + icOffset) * inH * inW;
                            size_t ih = ihFirst;
                            for (size_t kh = khLo; kh < khHi; kh++, ih += dilH) {
                                size_t wIdx =
                                    ((oc * inChPerGroup + icOffset) * kH + kh) * kW + kwLo;
                                size_t wEnd = wIdx + (kwHi - kwLo);
                                size_t dIdx = ih * inW + iwFirst;
                                while (wIdx < wEnd) {
                                    if (!symGroupCursorHolds(&cursor, wIdx)) {
                                        symGroupCursorSeek(&cursor, wIdx, groupSize);
                                        factor = inScale * loadCanonScale(
                                                               &weightGroups->scales[cursor.group]);
                                    }
                                    size_t runEnd = cursor.end < wEnd ? cursor.end : wEnd;
                                    for (; wIdx < runEnd; wIdx++, dIdx += dilW) {
                                        int32_t product = symProduct(gy, wArr[wIdx], checked, site);
                                        dxPlane[dIdx] =
                                            symAdd(dxPlane[dIdx],
                                                   rescalePartialIntoAccumulatorScale(
                                                       product, factor, sAcc, roundingMode, rs),
                                                   checked, site);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#define CONV2D_DX_GROUPED_PARAMS                                                                   \
    const conv2dDxSymView_t *v, const symQConfig_t *weightGroups, float inScale, float sAcc,       \
        roundingMode_t roundingMode, rngStream_t *rs, const symAccumSite_t *site
#define CONV2D_DX_GROUPED_ARGS(checked)                                                            \
    v, weightGroups, inScale, sAcc, roundingMode, rs, checked, site

SYM_ACCUM_NOINLINE void conv2dDxSymGroupedScatterSafe(CONV2D_DX_GROUPED_PARAMS) {
    conv2dDxSymGroupedScatter(CONV2D_DX_GROUPED_ARGS(false));
}

SYM_ACCUM_NOINLINE void conv2dDxSymGroupedScatterChecked(CONV2D_DX_GROUPED_PARAMS) {
    conv2dDxSymGroupedScatter(CONV2D_DX_GROUPED_ARGS(true));
}

/* Fold path, channel-aligned groups (groupSize a multiple of one output
 * channel's (Cin/g)*kH*kW block): one group per output channel, so each dy
 * code is folded once and every product of its window is a plain MAC. A zero
 * code or a window with no tap folds nothing and takes no SR draw.
 * Unchecked by the entry's proof of the widened site (convTSymGroupedFold*). */
SYM_ACCUM_ALWAYS_INLINE void
conv2dDxSymGroupedFoldAligned(const conv2dDxSymView_t *v, const symQConfig_t *weightGroups,
                              const symGroupFold_t *fold, roundingMode_t roundingMode,
                              rngStream_t *rs, const symAccumSite_t *site) {
    CONV2D_DX_VIEW_LOCALS(v);
    const size_t blockSize = inChPerGroup * kH * kW;
    const size_t groupSize = weightGroups->groupSize;

    for (size_t b = 0; b < batch; b++) {
        for (size_t g = 0; g < groups; g++) {
            size_t inLo = g * inChPerGroup;
            size_t outLo = g * outChPerGroup;

            for (size_t ocOffset = 0; ocOffset < outChPerGroup; ocOffset++) {
                size_t oc = outLo + ocOffset;
                const odtScale_t s =
                    odtScaleLoad(&weightGroups->scales[oc * blockSize / groupSize]);
                const uint32_t shift = symGroupFoldShift(fold, s);
                for (size_t oh = 0; oh < outH; oh++) {
                    size_t khLo, khHi;
                    convTValidTapRange(oh, strideH, dilH, geom.h.padLeft, inH, kH, &khLo, &khHi);
                    size_t ihFirst = oh * strideH + khLo * dilH - geom.h.padLeft;

                    for (size_t ow = 0; ow < outW; ow++) {
                        int32_t gy = gyArr[((b * outChannels + oc) * outH + oh) * outW + ow];
                        size_t kwLo, kwHi;
                        convTValidTapRange(ow, strideW, dilW, geom.w.padLeft, inW, kW, &kwLo,
                                           &kwHi);
                        if (gy == 0 || khLo >= khHi || kwLo >= kwHi) {
                            continue;
                        }
                        const int32_t gyG = symMulShiftRound(gy, s.m, shift, roundingMode, rs);
                        size_t iwFirst = ow * strideW + kwLo * dilW - geom.w.padLeft;

                        for (size_t icOffset = 0; icOffset < inChPerGroup; icOffset++) {
                            int32_t *dxPlane =
                                dxArr + (b * inChannels + inLo + icOffset) * inH * inW;
                            const int32_t *wTaps = wArr + (oc * inChPerGroup + icOffset) * kH * kW;
                            size_t ih = ihFirst;
                            for (size_t kh = khLo; kh < khHi; kh++, ih += dilH) {
                                size_t iw = iwFirst;
                                for (size_t kw = kwLo; kw < kwHi; kw++, iw += dilW) {
                                    size_t i = ih * inW + iw;
                                    dxPlane[i] =
                                        symMac(dxPlane[i], gyG, wTaps[kh * kW + kw], false, site);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/* Fold path, groups that split an output channel's block: the block is
 * (Cin/g)*kH sub-rows of kW taps, (ic, kh) in storage order, walked in
 * ascending group pieces (symGroupRowWalk); a dy code is folded once per piece
 * with a valid tap there, and all MACs of the piece reuse it. Sub-rows whose
 * kh misses the valid range have no tap; (ic, kh) is tracked by counting. */
SYM_ACCUM_ALWAYS_INLINE void
conv2dDxSymGroupedFoldSegments(const conv2dDxSymView_t *v, const symQConfig_t *weightGroups,
                               const symGroupFold_t *fold, roundingMode_t roundingMode,
                               rngStream_t *rs, const symAccumSite_t *site) {
    CONV2D_DX_VIEW_LOCALS(v);
    const size_t blockSize = inChPerGroup * kH * kW;
    const symGroupRowWalk_t walk =
        symGroupRowWalkInit(weightGroups->groupSize, kW, inChPerGroup * kH);

    for (size_t b = 0; b < batch; b++) {
        for (size_t g = 0; g < groups; g++) {
            size_t inLo = g * inChPerGroup;
            size_t outLo = g * outChPerGroup;

            for (size_t ocOffset = 0; ocOffset < outChPerGroup; ocOffset++) {
                size_t oc = outLo + ocOffset;
                size_t wBase = oc * blockSize;
                const symGroupRowPiece_t first = symGroupRowFirstPiece(&walk, wBase);
                for (size_t oh = 0; oh < outH; oh++) {
                    size_t khLo, khHi;
                    convTValidTapRange(oh, strideH, dilH, geom.h.padLeft, inH, kH, &khLo, &khHi);
                    size_t ihFirst = oh * strideH + khLo * dilH - geom.h.padLeft;

                    for (size_t ow = 0; ow < outW; ow++) {
                        int32_t gy = gyArr[((b * outChannels + oc) * outH + oh) * outW + ow];
                        if (gy == 0) {
                            continue;
                        }
                        size_t kValidLo, kValidHi;
                        convTValidTapRange(ow, strideW, dilW, geom.w.padLeft, inW, kW, &kValidLo,
                                           &kValidHi);
                        if (khLo >= khHi || kValidLo >= kValidHi) {
                            continue;
                        }
                        const size_t dBase = (b * inChannels + inLo) * inH * inW + ihFirst * inW +
                                             ow * strideW + kValidLo * dilW - geom.w.padLeft;
                        symGroupRowPiece_t p = first;
                        size_t row = 0, ic = 0, kh = 0; /* sub-row and its (ic, kh) */

                        do {
                            int32_t gyG = 0;
                            bool folded = false;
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
                                        if (!folded) {
                                            const odtScale_t s =
                                                odtScaleLoad(&weightGroups->scales[p.group]);
                                            gyG = symMulShiftRound(gy, s.m,
                                                                   symGroupFoldShift(fold, s),
                                                                   roundingMode, rs);
                                            folded = true;
                                        }
                                        size_t dIdx = dBase + rIc * inH * inW +
                                                      (rKh - khLo) * dilH * inW +
                                                      (kLo - kValidLo) * dilW;
                                        size_t wIdx = wBase + r * kW + kLo;
                                        for (size_t k = kLo; k < kHi; k++, wIdx++, dIdx += dilW) {
                                            dxArr[dIdx] =
                                                symMac(dxArr[dIdx], gyG, wArr[wIdx], false, site);
                                        }
                                    }
                                }
                                if (++rKh == kH) {
                                    rKh = 0;
                                    rIc++;
                                }
                            }
                        } while (symGroupRowNextPiece(&walk, &p));
                    }
                }
            }
        }
    }
}

SYM_ACCUM_NOINLINE void conv2dDxSymGroupedFoldScatter(const conv2dDxSymView_t *v,
                                                      const symQConfig_t *weightGroups,
                                                      const symGroupFold_t *fold,
                                                      roundingMode_t roundingMode, rngStream_t *rs,
                                                      const symAccumSite_t *site) {
    if (weightGroups->groupSize % (v->inChPerGroup * v->kH * v->kW) == 0) {
        conv2dDxSymGroupedFoldAligned(v, weightGroups, fold, roundingMode, rs, site);
    } else {
        conv2dDxSymGroupedFoldSegments(v, weightGroups, fold, roundingMode, rs, site);
    }
}

void conv2dDxKernelSymInt32Grouped(tensor_t const *lossGrad, tensor_t const *weight,
                                   kernel2d_t const *kernel, size_t groups, tensor_t *dx,
                                   const symGroupedWeight_t *groupedWeight, rngStream_t *rs) {
    conv2dDxSymView_t view = conv2dDxSymViewOf(lossGrad, weight, kernel, groups, dx);
    const symQConfig_t *weightGroups = groupedWeight->groups;
    symInt32QConfig_t *inQC = (symInt32QConfig_t *)lossGrad->quantization->qConfig;
    /* the scratch weight's config carries the op's rounding mode */
    symInt32QConfig_t *wQC = (symInt32QConfig_t *)weight->quantization->qConfig;
    symInt32QConfig_t *dxQC = (symInt32QConfig_t *)dx->quantization->qConfig;

    /* At most (Cout/g)*kH*kW products reach one dx element; the scatter is
     * seedless. The weight range is its code domain's (SymGroupedWeight.h). */
    int32_t xMin, xMax, wMin, wMax;
    symAccumWidthRange(inQC->qMaxBits, &xMin, &xMax);
    symGroupedWeightRange(groupedWeight, &wMin, &wMax);
    const size_t nMax = view.outChPerGroup * view.kH * view.kW;

    const odtScale_t inScaleD = odtScaleLoad(&inQC->scale);
    const symGroupFold_t fold =
        symGroupFoldInit(weightGroups, inScaleD, inQC->qMaxBits, nMax, wMin, wMax, 0u);
    if (!fold.legacy) {
        const int32_t widen = (int32_t)1 << fold.fracBits;
        symAccumSite_t site =
            symAccumSiteInitRanges("conv2dDxKernelSymInt32Grouped", nMax, xMin * widen - 1,
                                   xMax * widen + 1, wMin, wMax, 0);
        /* the init proved this site; re-check before the unchecked MACs */
        if (!symAccumProvenSafe(&site)) {
            PRINT_ERROR("conv2dDxKernelSymInt32Grouped: fold site not proven (F=%u)",
                        (unsigned)fold.fracBits);
            exit(1);
        }
        conv2dDxSymGroupedFoldScatter(&view, weightGroups, &fold, wQC->roundingMode, rs, &site);
        odtScaleStore(&dxQC->scale, fold.accScale);
        dxQC->qMaxBits = symAccumResultBits(&site);
        return;
    }

    /* Legacy float path: sAcc = s_loss * max_g(scales[g]), CEIL so every group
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

    symAccumSite_t site = symAccumSiteInitRangesRescaled("conv2dDxKernelSymInt32Grouped", nMax,
                                                         xMin, xMax, wMin, wMax, 0);
    if (symAccumProvenSafe(&site)) {
        conv2dDxSymGroupedScatterSafe(&view, weightGroups, inScale, sAcc, wQC->roundingMode, rs,
                                      &site);
    } else {
        conv2dDxSymGroupedScatterChecked(&view, weightGroups, inScale, sAcc, wQC->roundingMode, rs,
                                         &site);
    }
    storeCanonScale(&dxQC->scale, sAcc);
    dxQC->qMaxBits = symAccumResultBits(&site);
}

/* Weight-grad scatter, instantiated twice by conv2dWeightGradKernelSymInt32. */
typedef struct conv2dWgSymView {
    size_t batch, inChannels, inH, inW, outChannels, outH, outW, kH, kW;
    size_t inChPerGroup, outChPerGroup, groups;
    windowGeometry2d_t geom;
    const int32_t *xArr;
    const int32_t *gyArr;
    int32_t *gwArr;
} conv2dWgSymView_t;

SYM_ACCUM_ALWAYS_INLINE void conv2dWgSymScatter(const conv2dWgSymView_t *v, const bool checked,
                                                const symAccumSite_t *site) {
    const size_t batch = v->batch, groups = v->groups, inChPerGroup = v->inChPerGroup;
    const size_t outChPerGroup = v->outChPerGroup, outChannels = v->outChannels;
    const size_t inChannels = v->inChannels, inH = v->inH, inW = v->inW;
    const size_t outH = v->outH, outW = v->outW, kH = v->kH, kW = v->kW;
    const windowGeometry2d_t geom = v->geom;
    const int32_t *xArr = v->xArr, *gyArr = v->gyArr;
    int32_t *gwArr = v->gwArr;

    for (size_t b = 0; b < batch; b++) {
        for (size_t g = 0; g < groups; g++) {
            size_t inLo = g * inChPerGroup;
            size_t outLo = g * outChPerGroup;

            for (size_t ocOffset = 0; ocOffset < outChPerGroup; ocOffset++) {
                size_t oc = outLo + ocOffset;
                for (size_t oh = 0; oh < outH; oh++) {
                    for (size_t ow = 0; ow < outW; ow++) {
                        windowSlice2d_t slice = windowSlice2dAt(&geom, oh, ow);
                        int32_t gy = gyArr[((b * outChannels + oc) * outH + oh) * outW + ow];

                        for (size_t icOffset = 0; icOffset < inChPerGroup; icOffset++) {
                            const int32_t *xPlane =
                                xArr + (b * inChannels + inLo + icOffset) * inH * inW;
                            int32_t *gwTaps = gwArr + (oc * inChPerGroup + icOffset) * kH * kW;
                            for (size_t i = 0; i < slice.h.validCount; i++) {
                                size_t ih = slice.h.firstValidInputIdx + i * geom.h.dilation;
                                size_t kh = slice.h.firstValidKernelOffset + i;
                                for (size_t j = 0; j < slice.w.validCount; j++) {
                                    size_t iw = slice.w.firstValidInputIdx + j * geom.w.dilation;
                                    size_t k = kh * kW + slice.w.firstValidKernelOffset + j;
                                    gwTaps[k] =
                                        symMac(gwTaps[k], xPlane[ih * inW + iw], gy, checked, site);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

SYM_ACCUM_NOINLINE void conv2dWgSymScatterSafe(const conv2dWgSymView_t *v,
                                               const symAccumSite_t *site) {
    conv2dWgSymScatter(v, false, site);
}

SYM_ACCUM_NOINLINE void conv2dWgSymScatterChecked(const conv2dWgSymView_t *v,
                                                  const symAccumSite_t *site) {
    conv2dWgSymScatter(v, true, site);
}

void conv2dWeightGradKernelSymInt32(tensor_t const *input, tensor_t const *lossGrad,
                                    kernel2d_t const *kernel, size_t groups, tensor_t *gradOut) {
    conv2dWgSymView_t view = {.batch = input->shape->dimensions[0],
                              .inChannels = input->shape->dimensions[1],
                              .inH = input->shape->dimensions[2],
                              .inW = input->shape->dimensions[3],
                              .outChannels = lossGrad->shape->dimensions[1],
                              .outH = lossGrad->shape->dimensions[2],
                              .outW = lossGrad->shape->dimensions[3],
                              .kH = gradOut->shape->dimensions[2],
                              .kW = gradOut->shape->dimensions[3],
                              .groups = groups,
                              .xArr = (const int32_t *)input->data,
                              .gyArr = (const int32_t *)lossGrad->data,
                              .gwArr = (int32_t *)gradOut->data};
    view.inChPerGroup = view.inChannels / groups;
    view.outChPerGroup = view.outChannels / groups;
    view.geom = windowGeometry2dCalc(view.inH, view.inW, kernel);
    size_t const n = calcNumberOfElementsByTensor(gradOut);
    for (size_t i = 0; i < n; i++) {
        view.gwArr[i] = 0;
    }

    float inScale = loadCanonScale(&((symInt32QConfig_t *)input->quantization->qConfig)->scale);
    float lossScale =
        loadCanonScale(&((symInt32QConfig_t *)lossGrad->quantization->qConfig)->scale);
    storeCanonScale(&((symInt32QConfig_t *)gradOut->quantization->qConfig)->scale,
                    canonProductScale(inScale, lossScale, ODT_SCALE_NEAREST));

    /* One product per (batch, oh, ow) reaches each weight-grad element: at a
     * real feature map B*Ho*Wo is thousands of terms, far past any 1D length. */
    uint8_t xBits = ((symInt32QConfig_t *)input->quantization->qConfig)->qMaxBits;
    uint8_t gyBits = ((symInt32QConfig_t *)lossGrad->quantization->qConfig)->qMaxBits;
    symAccumSite_t site = symAccumSiteInit("conv2dCalcWeightGradsSymInt32 (batch*outH*outW)",
                                           view.batch * view.outH * view.outW, xBits, gyBits, 0);
    if (symAccumProvenSafe(&site)) {
        conv2dWgSymScatterSafe(&view, &site);
    } else {
        conv2dWgSymScatterChecked(&view, &site);
    }
}

/* Per-channel sum of dy codes, instantiated twice (SymAccumGuard.h). */
SYM_ACCUM_ALWAYS_INLINE void conv2dBiasGradSumLoops(const int32_t *gyArr, int32_t *gbArr,
                                                    size_t batch, size_t outChannels, size_t plane,
                                                    const bool checked,
                                                    const symAccumSite_t *site) {
    for (size_t oc = 0; oc < outChannels; oc++) {
        int32_t sum = 0;
        for (size_t b = 0; b < batch; b++) {
            const int32_t *gyPlane = gyArr + (b * outChannels + oc) * plane;
            for (size_t p = 0; p < plane; p++) {
                sum = symAdd(sum, gyPlane[p], checked, site);
            }
        }
        gbArr[oc] = sum;
    }
}

SYM_ACCUM_NOINLINE void conv2dBiasGradSumLoopsSafe(const int32_t *gyArr, int32_t *gbArr,
                                                   size_t batch, size_t outChannels, size_t plane,
                                                   const symAccumSite_t *site) {
    conv2dBiasGradSumLoops(gyArr, gbArr, batch, outChannels, plane, false, site);
}

SYM_ACCUM_NOINLINE void conv2dBiasGradSumLoopsChecked(const int32_t *gyArr, int32_t *gbArr,
                                                      size_t batch, size_t outChannels,
                                                      size_t plane, const symAccumSite_t *site) {
    conv2dBiasGradSumLoops(gyArr, gbArr, batch, outChannels, plane, true, site);
}

void conv2dBiasGradKernelSymInt32(tensor_t const *lossGrad, tensor_t *gradOut) {
    size_t const batch = lossGrad->shape->dimensions[0];
    size_t const outChannels = lossGrad->shape->dimensions[1];
    size_t const plane = lossGrad->shape->dimensions[2] * lossGrad->shape->dimensions[3];

    /* N = batch*outH*outW codes per channel, proven over the loss wire's
     * declared width; checkedMulSize: a wrapped count must not pick the
     * unchecked loop. */
    size_t terms;
    if (!checkedMulSize(batch, plane, &terms)) {
        PRINT_ERROR("Conv2d biasGrad: batch %zu * outH*outW %zu overflows size_t", batch, plane);
        exit(1);
    }
    symInt32QConfig_t *lossQC = (symInt32QConfig_t *)lossGrad->quantization->qConfig;
    symAccumSite_t site = symAccumSiteInitSum("Conv2d biasGrad", terms, lossQC->qMaxBits);
    const int32_t *gyArr = (const int32_t *)lossGrad->data;
    int32_t *gbArr = (int32_t *)gradOut->data;
    if (symAccumProvenSafe(&site)) {
        conv2dBiasGradSumLoopsSafe(gyArr, gbArr, batch, outChannels, plane, &site);
    } else {
        conv2dBiasGradSumLoopsChecked(gyArr, gbArr, batch, outChannels, plane, &site);
    }
    storeCanonScale(&((symInt32QConfig_t *)gradOut->quantization->qConfig)->scale,
                    loadCanonScale(&lossQC->scale));
}

/* ---- Integer BFP backward (arithmetic-bfp.md section 14) ---------------- */

/* Taps that meet tap k on one dx position, maximised over k: k' with
 * (k - k') a multiple of the stride (dilation 1). The per-axis twin of
 * convT1dMaxTapOverlap; the 2D count is the product of the two axes'. */
static size_t conv2dMaxTapOverlap1d(size_t kernelSize, size_t stride) {
    size_t best = 0;
    for (size_t k = 0; k < kernelSize; k++) {
        size_t n = 0;
        for (size_t j = 0; j < kernelSize; j++) {
            size_t gap = k > j ? k - j : j - k;
            n += gap % stride == 0;
        }
        best = n > best ? n : best;
    }
    return best;
}

/* What the dx scatter walk reads; eAccOf is the pre-pass's table. */
typedef struct conv2dDxBfpWalk {
    size_t batch, groups, inChannels, inH, inW, outChannels, outH, outW, kH, kW;
    size_t inChPerGroup, outChPerGroup;
    int guard;
    windowGeometry2d_t geom;
    const bfpQConfig_t *gyQC;
    const bfpQConfig_t *wQC;
    int32_t gyExpBias, wExpBias;
    const int32_t *gyArr;
    const int32_t *wArr;
    const int *eAccOf; /* [batch * groups] */
    int32_t *acc;
} conv2dDxBfpWalk_t;

/* The MAC walk (BFP_WALK_NOINLINE: no VLA in this frame): conv2dDxKernelFloat32's
 * loops, every product aligned onto its (batch, conv group)'s E_acc. */
BFP_WALK_NOINLINE void conv2dDxKernelBfpWalk(const conv2dDxBfpWalk_t *p) {
    size_t batch = p->batch, groups = p->groups, inChannels = p->inChannels;
    size_t inH = p->inH, inW = p->inW, outChannels = p->outChannels;
    size_t outH = p->outH, outW = p->outW, kH = p->kH, kW = p->kW;
    size_t inChPerGroup = p->inChPerGroup, outChPerGroup = p->outChPerGroup;
    windowGeometry2d_t geom = p->geom;
    const bfpQConfig_t *gyQC = p->gyQC;
    const bfpQConfig_t *wQC = p->wQC;
    int32_t gyExpBias = p->gyExpBias, wExpBias = p->wExpBias;
    int32_t const *gyArr = p->gyArr;
    int32_t const *wArr = p->wArr;
    int32_t *acc = p->acc;
    size_t const strideH = geom.h.stride, strideW = geom.w.stride;

    bfpGroupRange_t gyRange = {0};
    bfpGroupRange_t wRange = {0};

    for (size_t b = 0; b < batch; b++) {
        for (size_t g = 0; g < groups; g++) {
            size_t inLo = g * inChPerGroup;
            size_t outLo = g * outChPerGroup;
            int eAcc = p->eAccOf[b * groups + g];
            if (eAcc == BFP_NO_LIVE_EXP) {
                eAcc = p->guard; /* every product is zero: any finite grid holds them */
            }

            for (size_t ocOffset = 0; ocOffset < outChPerGroup; ocOffset++) {
                size_t oc = outLo + ocOffset;
                for (size_t oh = 0; oh < outH; oh++) {
                    size_t khLo, khHi;
                    convTValidTapRange(oh, strideH, 1, geom.h.padLeft, inH, kH, &khLo, &khHi);
                    size_t ihFirst = oh * strideH + khLo - geom.h.padLeft;

                    for (size_t ow = 0; ow < outW; ow++) {
                        size_t gyIdx = ((b * outChannels + oc) * outH + oh) * outW + ow;
                        int32_t gy = gyArr[gyIdx];
                        int gyShift =
                            eAcc -
                            ((int)gyQC->exponents[bfpGroupAt(&gyRange, gyQC, gyIdx)] - gyExpBias);
                        size_t kwLo, kwHi;
                        convTValidTapRange(ow, strideW, 1, geom.w.padLeft, inW, kW, &kwLo, &kwHi);
                        size_t iwFirst = ow * strideW + kwLo - geom.w.padLeft;

                        for (size_t icOffset = 0; icOffset < inChPerGroup; icOffset++) {
                            size_t ic = inLo + icOffset;
                            int32_t *dxPlane = acc + (b * inChannels + ic) * inH * inW;
                            size_t wTaps = (oc * inChPerGroup + icOffset) * kH * kW;
                            size_t ih = ihFirst;
                            for (size_t kh = khLo; kh < khHi; kh++, ih++) {
                                size_t iw = iwFirst;
                                for (size_t kw = kwLo; kw < kwHi; kw++, iw++) {
                                    size_t wIdx = wTaps + kh * kW + kw;
                                    int shift =
                                        gyShift -
                                        ((int)wQC->exponents[bfpGroupAt(&wRange, wQC, wIdx)] -
                                         wExpBias);
                                    dxPlane[ih * inW + iw] +=
                                        bfpAlignPartial(mulInt32s(gy, wArr[wIdx]), shift);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/* Contract in Conv2dGradKernel.h. */
void conv2dDxKernelBfpRaw(tensor_t const *lossGrad, tensor_t const *weight,
                          kernel2d_t const *kernel, size_t groups, tensor_t *dx) {
    size_t const batch = lossGrad->shape->dimensions[0];
    size_t const outChannels = lossGrad->shape->dimensions[1];
    size_t const outH = lossGrad->shape->dimensions[2];
    size_t const outW = lossGrad->shape->dimensions[3];
    size_t const inChannels = dx->shape->dimensions[1];
    size_t const inH = dx->shape->dimensions[2];
    size_t const inW = dx->shape->dimensions[3];
    size_t const kH = weight->shape->dimensions[2];
    size_t const kW = weight->shape->dimensions[3];

    size_t const inChPerGroup = inChannels / groups;
    size_t const outChPerGroup = outChannels / groups;
    size_t const inPlane = inH * inW;
    size_t const outPlane = outH * outW;
    windowGeometry2d_t const geom = windowGeometry2dCalc(inH, inW, kernel);

    bfpQConfig_t *gyQC = lossGrad->quantization->qConfig;
    bfpQConfig_t *wQC = weight->quantization->qConfig;

    size_t totalOut = batch * inChannels * inPlane;
    bfpRawQConfig_t *rawQC = dx->quantization->qConfig;
    size_t gsz = bfpRawRequireOutput(rawQC, totalOut, "conv2dDxKernelBfpRaw");
    int16_t *rawE = rawQC->exponents;
    int32_t *acc = (int32_t *)dx->data;
    for (size_t i = 0; i < totalOut; i++) {
        acc[i] = 0;
    }
    if (totalOut == 0) {
        return;
    }

    int guard = bfpFoldGuardBits(outChPerGroup * conv2dMaxTapOverlap1d(kH, geom.h.stride) *
                                     conv2dMaxTapOverlap1d(kW, geom.w.stride),
                                 gyQC->mantissaBits, wQC->mantissaBits, 0, "conv2dDxKernelBfpRaw");

    int32_t const *gyArr = (int32_t const *)lossGrad->data;
    int32_t const *wArr = (int32_t const *)weight->data;
    int32_t gyExpBias = bfpExponentBias(gyQC);
    int32_t wExpBias = bfpExponentBias(wQC);

    /* Pre-pass (stack tables sized by batch and channels): E_acc per (batch,
     * conv group) = max over the group's loss channels of loss-plane max +
     * weight-row max, plus the guard, each over the groups holding a nonzero
     * code; BFP_NO_LIVE_EXP when every product of the group is zero. */
    int eAccOf[batch * groups];
    for (size_t i = 0; i < batch * groups; i++) {
        eAccOf[i] = 0;
    }
    size_t wRowLen = inChPerGroup * kH * kW;
    if (outChannels > 0 && outPlane > 0 && wRowLen > 0) {
        int wRowMax[outChannels];
        bfpRowCursor_t wc = {.group = 0, .groupEnd = wQC->groupSize};
        for (size_t oc = 0; oc < outChannels; oc++) {
            wRowMax[oc] = bfpRowMaxExponent(&wc, wQC, wExpBias, wArr, oc * wRowLen, wRowLen);
        }
        bfpRowCursor_t yc = {.group = 0, .groupEnd = gyQC->groupSize};
        for (size_t b = 0; b < batch; b++) {
            for (size_t g = 0; g < groups; g++) {
                int eTop = BFP_NO_LIVE_EXP;
                for (size_t ocOffset = 0; ocOffset < outChPerGroup; ocOffset++) {
                    size_t oc = g * outChPerGroup + ocOffset;
                    int e = bfpLiveExpSum(bfpRowMaxExponent(&yc, gyQC, gyExpBias, gyArr,
                                                            (b * outChannels + oc) * outPlane,
                                                            outPlane),
                                          wRowMax[oc]);
                    eTop = e > eTop ? e : eTop;
                }
                eAccOf[b * groups + g] = eTop == BFP_NO_LIVE_EXP ? BFP_NO_LIVE_EXP : eTop + guard;
            }
        }
    }

    conv2dDxBfpWalk_t walk = {.batch = batch,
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
                              .guard = guard,
                              .geom = geom,
                              .gyQC = gyQC,
                              .wQC = wQC,
                              .gyExpBias = gyExpBias,
                              .wExpBias = wExpBias,
                              .gyArr = gyArr,
                              .wArr = wArr,
                              .eAccOf = eAccOf,
                              .acc = acc};
    conv2dDxKernelBfpWalk(&walk);

    /* The raw (one exponent per TARGET group): a target group may straddle dx
     * rows of different (batch, conv group), so its exponent is the max E_acc
     * over the rows it covers, and each finished sum on a lower row is
     * re-gridded to it once (HALF_AWAY right shift; it only shrinks). A row
     * without products sets nothing and is not re-gridded (its sums are 0);
     * a group of such rows takes the zero state's 0 + g. */
    size_t t = 0;
    size_t tEnd = gsz;
    int eT = BFP_NO_LIVE_EXP;
    for (size_t b = 0; b < batch; b++) {
        size_t cg = 0;
        size_t cgEnd = inChPerGroup;
        for (size_t ic = 0; ic < inChannels; ic++) {
            if (ic >= cgEnd) {
                cg++;
                cgEnd += inChPerGroup;
            }
            int eRow = eAccOf[b * groups + cg];
            size_t rowEnd = (b * inChannels + ic + 1) * inPlane;
            for (;;) {
                eT = eRow > eT ? eRow : eT;
                if (tEnd > rowEnd) {
                    break; /* the group goes on into the next row */
                }
                rawE[t++] = (int16_t)(eT == BFP_NO_LIVE_EXP ? guard : eT);
                eT = BFP_NO_LIVE_EXP;
                if (tEnd >= rowEnd) {
                    tEnd += gsz;
                    break; /* the next group starts with the next row */
                }
                tEnd += gsz;
            }
        }
    }

    t = 0;
    tEnd = gsz;
    for (size_t b = 0; b < batch; b++) {
        size_t cg = 0;
        size_t cgEnd = inChPerGroup;
        for (size_t ic = 0; ic < inChannels; ic++) {
            if (ic >= cgEnd) {
                cg++;
                cgEnd += inChPerGroup;
            }
            int eRow = eAccOf[b * groups + cg];
            size_t idx = (b * inChannels + ic) * inPlane;
            size_t rowEnd = idx + inPlane;
            while (idx < rowEnd) {
                if (idx >= tEnd) {
                    t++;
                    tEnd += gsz;
                }
                size_t runEnd = tEnd < rowEnd ? tEnd : rowEnd;
                int k = eRow == BFP_NO_LIVE_EXP ? 0 : (int)rawE[t] - eRow;
                if (k != 0) {
                    for (size_t i = idx; i < runEnd; i++) {
                        acc[i] = bfpAlignPartial(acc[i], k);
                    }
                }
                idx = runEnd;
            }
        }
    }
}

/* What the weight-grad scatter walk reads (eAccOf from its pre-pass). */
typedef struct conv2dWgBfpWalk {
    size_t batch, groups, inChannels, inH, inW, outChannels, outH, outW, kH, kW;
    size_t inChPerGroup, outChPerGroup;
    windowGeometry2d_t geom;
    const bfpQConfig_t *xQC;
    const bfpQConfig_t *gyQC;
    int32_t xExpBias, gyExpBias;
    const int32_t *xArr;
    const int32_t *gyArr;
    const int *eAccOf; /* [outChannels] */
    int32_t *acc;
} conv2dWgBfpWalk_t;

/* The MAC walk (BFP_WALK_NOINLINE: no VLA in this frame):
 * conv2dWeightGradKernelFloat32's loops, every product aligned onto its
 * output channel's E_acc. */
BFP_WALK_NOINLINE void conv2dWeightGradBfpWalk(const conv2dWgBfpWalk_t *p) {
    size_t batch = p->batch, groups = p->groups, inChannels = p->inChannels;
    size_t inH = p->inH, inW = p->inW, outChannels = p->outChannels;
    size_t outH = p->outH, outW = p->outW, kH = p->kH, kW = p->kW;
    size_t inChPerGroup = p->inChPerGroup, outChPerGroup = p->outChPerGroup;
    windowGeometry2d_t geom = p->geom;
    const bfpQConfig_t *xQC = p->xQC;
    const bfpQConfig_t *gyQC = p->gyQC;
    int32_t xExpBias = p->xExpBias, gyExpBias = p->gyExpBias;
    int32_t const *xArr = p->xArr;
    int32_t const *gyArr = p->gyArr;
    int32_t *acc = p->acc;

    bfpGroupRange_t xRange = {0};
    bfpGroupRange_t gyRange = {0};

    for (size_t b = 0; b < batch; b++) {
        for (size_t g = 0; g < groups; g++) {
            size_t inLo = g * inChPerGroup;
            size_t outLo = g * outChPerGroup;

            for (size_t ocOffset = 0; ocOffset < outChPerGroup; ocOffset++) {
                size_t oc = outLo + ocOffset;
                for (size_t oh = 0; oh < outH; oh++) {
                    for (size_t ow = 0; ow < outW; ow++) {
                        windowSlice2d_t slice = windowSlice2dAt(&geom, oh, ow);
                        size_t gyIdx = ((b * outChannels + oc) * outH + oh) * outW + ow;
                        int32_t gy = gyArr[gyIdx];
                        int gyShift =
                            p->eAccOf[oc] -
                            ((int)gyQC->exponents[bfpGroupAt(&gyRange, gyQC, gyIdx)] - gyExpBias);

                        for (size_t icOffset = 0; icOffset < inChPerGroup; icOffset++) {
                            size_t ic = inLo + icOffset;
                            size_t xPlane = (b * inChannels + ic) * inH * inW;
                            int32_t *gwTaps = acc + (oc * inChPerGroup + icOffset) * kH * kW;
                            for (size_t i = 0; i < slice.h.validCount; i++) {
                                size_t ih = slice.h.firstValidInputIdx + i;
                                size_t kh = slice.h.firstValidKernelOffset + i;
                                for (size_t j = 0; j < slice.w.validCount; j++) {
                                    size_t iw = slice.w.firstValidInputIdx + j;
                                    size_t kw = slice.w.firstValidKernelOffset + j;
                                    size_t xIdx = xPlane + ih * inW + iw;
                                    int shift =
                                        gyShift -
                                        ((int)xQC->exponents[bfpGroupAt(&xRange, xQC, xIdx)] -
                                         xExpBias);
                                    gwTaps[kh * kW + kw] +=
                                        bfpAlignPartial(mulInt32s(xArr[xIdx], gy), shift);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/* The most output positions one tap reaches on an axis. */
static size_t conv2dMaxTapReach1d(const windowGeometry1d_t *geom) {
    size_t best = 0;
    for (size_t k = 0; k < geom->kernelSize; k++) {
        size_t lo, hi;
        windowTapOutputRange1d(geom, k, &lo, &hi);
        best = hi - lo > best ? hi - lo : best;
    }
    return best;
}

/* The scatter both weight-grad kernels share: the int32 sums in acc (gradOut's
 * own buffer, cleared here) and eAccOf[oc] = max over the batch of (the conv
 * group's input planes' top + the loss plane's top), each over the groups
 * holding a nonzero code (nothing: 0), plus the guard over N = batch * reachH *
 * reachW. No sum can leave int32. */
static void conv2dWeightGradBfpScatter(tensor_t const *input, tensor_t const *lossGrad,
                                       kernel2d_t const *kernel, size_t groups, int32_t *acc,
                                       size_t gwElems, int *eAccOf) {
    size_t const batch = input->shape->dimensions[0];
    size_t const inChannels = input->shape->dimensions[1];
    size_t const inH = input->shape->dimensions[2];
    size_t const inW = input->shape->dimensions[3];
    size_t const outChannels = lossGrad->shape->dimensions[1];
    size_t const outH = lossGrad->shape->dimensions[2];
    size_t const outW = lossGrad->shape->dimensions[3];
    size_t const inChPerGroup = inChannels / groups;
    size_t const outChPerGroup = outChannels / groups;
    size_t const kH = kernel->h.size;
    size_t const kW = kernel->w.size;
    size_t const inPlane = inH * inW;
    size_t const outPlane = outH * outW;
    windowGeometry2d_t const geom = windowGeometry2dCalc(inH, inW, kernel);

    bfpQConfig_t *xQC = input->quantization->qConfig;
    bfpQConfig_t *gyQC = lossGrad->quantization->qConfig;

    for (size_t oc = 0; oc < outChannels; oc++) {
        eAccOf[oc] = 0; /* a channel without products keeps 0 */
    }
    for (size_t i = 0; i < gwElems; i++) {
        acc[i] = 0;
    }
    if (gwElems == 0) {
        return;
    }

    size_t terms;
    if (!checkedMulSize(batch, conv2dMaxTapReach1d(&geom.h) * conv2dMaxTapReach1d(&geom.w),
                        &terms)) {
        PRINT_ERROR("conv2dWeightGradKernelBfp(Raw): the term count overflows size_t");
        exit(1);
    }
    int guard = bfpFoldGuardBits(terms, xQC->mantissaBits, gyQC->mantissaBits, 0,
                                 "conv2dWeightGradKernelBfp(Raw)");

    int32_t const *xArr = (int32_t const *)input->data;
    int32_t const *gyArr = (int32_t const *)lossGrad->data;
    int32_t xExpBias = bfpExponentBias(xQC);
    int32_t gyExpBias = bfpExponentBias(gyQC);

    /* Pre-pass (stack tables sized by batch and channels): E_acc per output
     * channel. */
    if (batch > 0 && inPlane > 0 && outPlane > 0) {
        int xMaxOf[batch * groups];
        bfpRowCursor_t xc = {.group = 0, .groupEnd = xQC->groupSize};
        for (size_t b = 0; b < batch; b++) {
            for (size_t g = 0; g < groups; g++) {
                xMaxOf[b * groups + g] = bfpRowMaxExponent(
                    &xc, xQC, xExpBias, xArr, (b * inChannels + g * inChPerGroup) * inPlane,
                    inChPerGroup * inPlane);
            }
        }
        int eTop[outChannels];
        bfpRowCursor_t gc = {.group = 0, .groupEnd = gyQC->groupSize};
        for (size_t b = 0; b < batch; b++) {
            size_t cg = 0; /* oc's conv group, by cursor (no division) */
            size_t cgEnd = outChPerGroup;
            for (size_t oc = 0; oc < outChannels; oc++) {
                if (oc >= cgEnd) {
                    cg++;
                    cgEnd += outChPerGroup;
                }
                int e =
                    bfpLiveExpSum(bfpRowMaxExponent(&gc, gyQC, gyExpBias, gyArr,
                                                    (b * outChannels + oc) * outPlane, outPlane),
                                  xMaxOf[b * groups + cg]);
                eTop[oc] = (b == 0 || e > eTop[oc]) ? e : eTop[oc];
            }
        }
        for (size_t oc = 0; oc < outChannels; oc++) {
            eAccOf[oc] = bfpLiveTopOrZero(eTop[oc]) + guard;
        }
    }

    conv2dWgBfpWalk_t walk = {.batch = batch,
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
                              .geom = geom,
                              .xQC = xQC,
                              .gyQC = gyQC,
                              .xExpBias = xExpBias,
                              .gyExpBias = gyExpBias,
                              .xArr = xArr,
                              .gyArr = gyArr,
                              .eAccOf = eAccOf,
                              .acc = acc};
    conv2dWeightGradBfpWalk(&walk);
}

/* Contract in Conv2dGradKernel.h: the sums become float(acc) * 2^E_acc in place. */
void conv2dWeightGradKernelBfp(tensor_t const *input, tensor_t const *lossGrad,
                               kernel2d_t const *kernel, size_t groups, tensor_t *gradOut) {
    size_t const outChannels = lossGrad->shape->dimensions[1];
    int eAccOf[outChannels > 0 ? outChannels : 1];
    size_t const gwElems = calcNumberOfElementsByTensor(gradOut);
    int32_t *acc = (int32_t *)gradOut->data;
    conv2dWeightGradBfpScatter(input, lossGrad, kernel, groups, acc, gwElems, eAccOf);
    if (gwElems == 0) {
        return;
    }
    size_t const rowLen = gwElems / outChannels;
    for (size_t oc = 0; oc < outChannels; oc++) {
        for (size_t j = 0; j < rowLen; j++) {
            float v = ldexpf((float)acc[oc * rowLen + j], eAccOf[oc]);
            memcpy(&acc[oc * rowLen + j], &v, sizeof(v));
        }
    }
}

/* Contract in Conv2dGradKernel.h: rows = output channels of (Cin/g)*kH*kW sums. */
void conv2dWeightGradKernelBfpRaw(tensor_t const *input, tensor_t const *lossGrad,
                                  kernel2d_t const *kernel, size_t groups, tensor_t *gradOut) {
    size_t const outChannels = lossGrad->shape->dimensions[1];
    int eAccOf[outChannels > 0 ? outChannels : 1];
    size_t const gwElems = calcNumberOfElementsByTensor(gradOut);
    int32_t *acc = (int32_t *)gradOut->data;
    conv2dWeightGradBfpScatter(input, lossGrad, kernel, groups, acc, gwElems, eAccOf);
    bfpRawEmitFromRows(acc, gwElems, eAccOf, gwElems > 0 ? gwElems / outChannels : 0,
                       gradOut->quantization->qConfig, "conv2dWeightGradKernelBfpRaw");
}

/* Contract in Conv2dGradKernel.h. Per channel b outer, positions inner: an
 * int32 partial per same-group run, folded by a power-of-two scale on each
 * group change and at the tail. */
void conv2dBiasGradKernelBfp(tensor_t const *lossGrad, tensor_t *gradOut) {
    size_t const batch = lossGrad->shape->dimensions[0];
    size_t const outChannels = lossGrad->shape->dimensions[1];
    size_t const outPlane = lossGrad->shape->dimensions[2] * lossGrad->shape->dimensions[3];

    bfpQConfig_t *gyQC = lossGrad->quantization->qConfig;
    bfpValidateSumHeadroom(gyQC, batch * outPlane, "conv2dBiasGradKernelBfp");

    int32_t expBias = bfpExponentBias(gyQC);
    bfpGroupRange_t gyRange = {0};
    int32_t const *gyArr = (int32_t const *)lossGrad->data;
    float *out = (float *)gradOut->data;

    for (size_t oc = 0; oc < outChannels; oc++) {
        float acc = 0.0f;
        int32_t partial = 0;
        size_t currentGroup = 0;
        for (size_t b = 0; b < batch; b++) {
            for (size_t pos = 0; pos < outPlane; pos++) {
                size_t idx = (b * outChannels + oc) * outPlane + pos;
                size_t g = bfpGroupAt(&gyRange, gyQC, idx);
                if (b == 0 && pos == 0) {
                    currentGroup = g;
                } else if (g != currentGroup) {
                    acc += ldexpf((float)partial, (int)gyQC->exponents[currentGroup] - expBias);
                    partial = 0;
                    currentGroup = g;
                }
                partial += gyArr[idx];
            }
        }
        if (batch > 0 && outPlane > 0) {
            acc += ldexpf((float)partial, (int)gyQC->exponents[currentGroup] - expBias);
        }
        out[oc] = acc;
    }
}

/* Contract in Conv2dGradKernel.h. */
void conv2dBiasGradKernelBfpRaw(tensor_t const *lossGrad, tensor_t *gradOut) {
    size_t const batch = lossGrad->shape->dimensions[0];
    size_t const outChannels = lossGrad->shape->dimensions[1];
    size_t const outPlane = lossGrad->shape->dimensions[2] * lossGrad->shape->dimensions[3];

    bfpQConfig_t *gyQC = lossGrad->quantization->qConfig;
    bfpValidateSumHeadroom(gyQC, batch * outPlane, "conv2dBiasGradKernelBfpRaw");

    int32_t expBias = bfpExponentBias(gyQC);
    int32_t const *gyArr = (int32_t const *)lossGrad->data;
    int32_t *acc = (int32_t *)gradOut->data;

    int eAccOf[outChannels > 0 ? outChannels : 1];
    for (size_t oc = 0; oc < outChannels; oc++) {
        eAccOf[oc] = 0;
    }
    if (batch > 0 && outPlane > 0) {
        int guard =
            bfpSumFoldGuardBits(batch * outPlane, gyQC->mantissaBits, "conv2dBiasGradKernelBfpRaw");
        bfpRowCursor_t gc = {.group = 0, .groupEnd = gyQC->groupSize};
        for (size_t b = 0; b < batch; b++) {
            for (size_t oc = 0; oc < outChannels; oc++) {
                int e = bfpRowMaxExponent(&gc, gyQC, expBias, gyArr,
                                          (b * outChannels + oc) * outPlane, outPlane);
                eAccOf[oc] = (b == 0 || e > eAccOf[oc]) ? e : eAccOf[oc];
            }
        }
        for (size_t oc = 0; oc < outChannels; oc++) {
            eAccOf[oc] = bfpLiveTopOrZero(eAccOf[oc]) + guard;
        }
    }

    bfpGroupRange_t gyRange = {0};
    for (size_t oc = 0; oc < outChannels; oc++) {
        int32_t sum = 0;
        int32_t partial = 0;
        size_t currentGroup = 0;
        for (size_t b = 0; b < batch; b++) {
            for (size_t pos = 0; pos < outPlane; pos++) {
                size_t idx = (b * outChannels + oc) * outPlane + pos;
                size_t g = bfpGroupAt(&gyRange, gyQC, idx);
                if (b == 0 && pos == 0) {
                    currentGroup = g;
                } else if (g != currentGroup) {
                    sum += bfpAlignPartial(
                        partial, eAccOf[oc] - ((int)gyQC->exponents[currentGroup] - expBias));
                    partial = 0;
                    currentGroup = g;
                }
                partial += gyArr[idx];
            }
        }
        if (batch > 0 && outPlane > 0) {
            sum += bfpAlignPartial(partial,
                                   eAccOf[oc] - ((int)gyQC->exponents[currentGroup] - expBias));
        }
        acc[oc] = sum;
    }
    bfpRawEmitFromRows(acc, outChannels, eAccOf, 1, gradOut->quantization->qConfig,
                       "conv2dBiasGradKernelBfpRaw");
}
