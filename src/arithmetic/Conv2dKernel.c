#define SOURCE_FILE "ODT_CONV2D_KERNEL"

#include "Conv2dKernel.h"

#include "SlidingWindow2d.h"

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
