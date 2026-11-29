#ifndef CONV2DAPI_H
#define CONV2DAPI_H

#include "Kernel.h"
#include "Layer.h"

#include "LayerCommon.h"
#include "LayerQuant.h"

_Static_assert(VALID == 0,
               "paddingType_t::VALID must be enum value 0 so .padding zero-init defaults to VALID");

/*! Conv2d factory configuration: a square kernel, stride and padding on both axes, no dilation.
 *  Per-axis geometry goes through initConv2dConfigWithWeightsAndBias (Conv2d.h). Build via
 *  designated initializer:
 *
 *      const rngKey_t key = rngFold(rngKeyFromSeed(seed), RNG_TAG_INIT, layerIndex);
 *      conv2dLayerInit(&(conv2dInit_t){
 *          .inChannels = 3, .outChannels = 16, .kernelSize = 3,
 *          .stride = 2, .padding = EXPLICIT, .paddingAmount = 1,
 *          .weightInit.key = &key,
 *      }, lq);
 *
 *  REQUIRED fields fire PRINT_ERROR + exit(1) if zero, and weightInit.key must be set: the
 *  random weight draw exits without a stream. Defaults below are applied when the field is
 *  zero-init (compound-literal omission). */
typedef struct conv2dInit {
    /* REQUIRED */
    size_t inChannels;
    size_t outChannels;
    size_t kernelSize;
    /* OPTIONAL — zero-init defaults */
    size_t stride; /* 0 → 1 */
    /* 0 → VALID. EXPLICIT with paddingAmount = kernelSize / 2 reproduces PyTorch's
     * padding=k//2. SAME is TF-minimal: at stride 2 on an even input it pads bottom/right only
     * and reads other pixels than PyTorch, so torch weights need EXPLICIT. CAUSAL is
     * rejected (Conv1d only). */
    paddingType_t padding;
    size_t paddingAmount;    /* symmetric pad per side; used ONLY when padding == EXPLICIT */
    size_t groups;           /* 0 → 1; groups == inChannels == outChannels is depthwise */
    bias_t bias;             /* BIAS_DEFAULT (0) → resolves to true (PyTorch parity) */
    weightInit_t weightInit; /* zero-init → INIT_DEFAULT (PyTorch kaiming a=√5) */
    trainable_t trainable;   /* zero-init → TRAINABLE_DEFAULT (trainable) */
} conv2dInit_t;

/*! Arithmetic slots are copied by value. Borrowing keeps the outputQ and
 *  propLossQ pointers, which must outlive the layer; use it when those
 *  configurations are shared across layers. Parameter quantizations are owned
 *  independently. */
layer_t *conv2dLayerInit(conv2dInit_t *init, layerQuant_t *lq);

/*! Owning variant: deep-copies outputQ and propLossQ, so the caller may drop
 *  `lq` and every quantization it points to right after the call. */
layer_t *conv2dLayerInitOwning(conv2dInit_t *init, layerQuant_t *lq);

/*! Frees everything the factory allocated, plus outputQ/propLossQ when the
 *  layer owns them. */
void freeConv2dLayer(layer_t *layer);

#endif // CONV2DAPI_H
