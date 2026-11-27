#define SOURCE_FILE "ODT_CONV2D_GRAD_KERNEL"

#include "Conv2dGradKernel.h"

#include "SlidingWindow2d.h"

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
