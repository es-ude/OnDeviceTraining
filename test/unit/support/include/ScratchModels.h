#ifndef ODT_TEST_SCRATCH_MODELS_H
#define ODT_TEST_SCRATCH_MODELS_H

/*
 * The models the scheduler scratch tests share (test-only). Build each in place and never copy
 * it: the model points into the struct's arrays, and the layers borrow its quantizations.
 *
 * Block: one inverted residual block, x [C, H, H] per sample, 3 classes under cross-entropy.
 *   n0 Conv2d C->C k1   n1 Conv2d C->E k1   n2 ReLU6   n3 depthwise E k3 p1 gE   n4 ReLU6
 *   n5 Conv2d E->C k1   n6 ADD(n0, n5)      n7 GlobalAvgPool2d   n8 Flatten
 *   n9 Linear C->3 (FLOAT32, its dx on the arm's wire)   n10 Softmax (FLOAT32)
 * Arms: FLOAT32; packed SYM8 wires and per-channel weights under SYM_INT32 math, biases
 * SYM_INT32 @16; BFP m8 g16 wires and per-channel weights under BFP math, biases BFP m16. The
 * quantized arms put the input on the first wire's grid.
 *
 * KWT: a tiny FLOAT32 keyword transformer, x [B, 4, frames], T = frames + 1 tokens, 3 classes
 * under cross-entropy: Conv1d 4->8 k1, ClsPosEmbed, two blocks of (MHA, ADD, LayerNorm, Linear
 * 8->16, GELU, Linear 16->8, ADD, LayerNorm), SelectToken 0, Linear 8->3, Softmax.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "AddApi.h"
#include "BatchView.h"
#include "ClsPosEmbedApi.h"
#include "Conv1dApi.h"
#include "Conv2d.h"
#include "Conv2dApi.h"
#include "FlattenApi.h"
#include "GeluApi.h"
#include "GlobalPool2dApi.h"
#include "Layer.h"
#include "LayerNormApi.h"
#include "LayerQuant.h"
#include "LinearApi.h"
#include "Model.h"
#include "ModelGraphApi.h"
#include "MultiHeadAttentionApi.h"
#include "QuantizationApi.h"
#include "RNG.h"
#include "ReluApi.h"
#include "SelectTokenApi.h"
#include "SoftmaxApi.h"
#include "StorageApi.h"
#include "Tensor.h"
#include "TensorApi.h"
#include "unity.h"

typedef enum smArm { SM_FLOAT32 = 0, SM_SYM8, SM_BFP } smArm_t;

static inline quantization_t *smFloatQ(void) {
    static quantization_t q = {.type = FLOAT32, .qConfig = NULL};
    return &q;
}

/* A FLOAT32 tensor of the given dims, filled with a fixed pattern in [-1, 1). */
static inline tensor_t *smTensor(const size_t *dims, size_t rank) {
    size_t *d = reserveMemory(rank * sizeof(size_t));
    memcpy(d, dims, rank * sizeof(size_t));
    size_t *o = reserveMemory(rank * sizeof(size_t));
    setOrderOfDimsForNewTensor(rank, o);
    shape_t *s = reserveMemory(sizeof(shape_t));
    setShape(s, d, rank, o);
    tensor_t *t = initTensor(s, quantizationInitFloat(), NULL);
    size_t n = calcNumberOfElementsByTensor(t);
    float *buf = reserveMemory(n * sizeof(float));
    uint32_t r = 12345u;
    for (size_t i = 0; i < n; i++) {
        r = r * 1664525u + 1013904223u;
        buf[i] = ((float)(r >> 8) / (float)(1u << 24)) * 2.f - 1.f;
    }
    tensorFillFromFloatBuffer(t, buf, n);
    freeReservedMemory(buf);
    return t;
}

/* A one-hot label [rows, classes], class 1 set in every row. */
static inline tensor_t *smLabel(size_t rows, size_t classes) {
    tensor_t *y = smTensor((size_t[]){rows, classes}, 2);
    float *v = reserveMemory(rows * classes * sizeof(float));
    for (size_t i = 0; i < rows * classes; i++) {
        v[i] = (i % classes == 1u) ? 1.f : 0.f;
    }
    tensorFillFromFloatBuffer(y, v, rows * classes);
    freeReservedMemory(v);
    return y;
}

static inline void smFreeLayer(layer_t *layer) {
    switch (layer->type) {
    case CONV1D:
        freeConv1dLayer(layer);
        break;
    case CONV2D:
        freeConv2dLayer(layer);
        break;
    case LINEAR:
        freeLinearLayer(layer);
        break;
    case RELU:
    case RELU6:
        freeReluLayer(layer);
        break;
    case ADD:
        freeAddLayer(layer);
        break;
    case GLOBAL_AVGPOOL2D:
        freeGlobalAvgPool2dLayer(layer);
        break;
    case FLATTEN:
        freeFlattenLayer(layer);
        break;
    case SOFTMAX:
        freeSoftmaxLayer(layer);
        break;
    case CLS_POS_EMBED:
        freeClsPosEmbedLayer(layer);
        break;
    case MULTI_HEAD_ATTENTION:
        freeMhaLayer(layer);
        break;
    case LAYERNORM:
        freeLayerNormLayer(layer);
        break;
    case GELU:
        freeGeluLayer(layer);
        break;
    case SELECT_TOKEN:
        freeSelectTokenLayer(layer);
        break;
    default:
        TEST_FAIL_MESSAGE("smFreeLayer: a layer type no scratch model builds");
    }
}

#define SM_BLOCK_NODES 11
#define SM_BLOCK_EDGES 12

typedef struct smBlock {
    layer_t *layers[SM_BLOCK_NODES];
    uint16_t inputStart[SM_BLOCK_NODES + 1];
    uint16_t inputIds[SM_BLOCK_EDGES];
    graphBuilder_t g;
    model_t m;
    smArm_t arm;
    arithmetic_t math;
    quantization_t *act;   /* every [C|E, H, H] wire and its dx */
    quantization_t *small; /* the pool output and the head's dx */
    quantization_t *bias;  /* NULL: FLOAT32 params */
    tensor_t *x;           /* [1, C, H, H] */
    tensor_t *y;           /* [1, 3] */
} smBlock_t;

static inline layerQuant_t smBlockWires(const smBlock_t *f, quantization_t *out) {
    layerQuant_t lq;
    layerQuantInitUniform(&lq, out);
    lq.forwardMath = lq.weightGradMath = lq.biasGradMath = lq.propLossMath = f->math;
    lq.propLossQ = out;
    return lq;
}

/* FLOAT32 init plus requantizeTensorInPlace onto one group per output channel. */
static inline layer_t *smBlockConv(const smBlock_t *f, size_t in, size_t out, size_t k,
                                   size_t groups, uint32_t node) {
    layerQuant_t lq = smBlockWires(f, f->act);
    lq.weightStorage = lq.biasStorage = smFloatQ();
    lq.weightGradStorage = lq.biasGradStorage = smFloatQ();
    const rngKey_t key = rngFold(rngKeyFromSeed(7u), RNG_TAG_INIT, node);
    layer_t *layer = conv2dLayerInit(&(conv2dInit_t){.inChannels = in,
                                                     .outChannels = out,
                                                     .kernelSize = k,
                                                     .stride = 1,
                                                     .padding = k > 1 ? EXPLICIT : VALID,
                                                     .paddingAmount = k / 2,
                                                     .groups = groups,
                                                     .weightInit.key = &key},
                                     &lq);
    size_t rowLen = in / groups * k * k;
    quantization_t *wq = NULL;
    if (f->arm == SM_SYM8) {
        wq = quantizationInitSymGrouped(8, HALF_AWAY, out, rowLen);
    } else if (f->arm == SM_BFP) {
        wq = quantizationInitBfpGrouped(8, 8, HALF_AWAY, out, rowLen);
    }
    if (wq != NULL) {
        requantizeTensorInPlace(layer->config->conv2d->weights->param, wq);
        requantizeTensorInPlace(layer->config->conv2d->bias->param, f->bias);
        freeQuantization(wq);
    }
    return layer;
}

static inline void smBlockBuild(smBlock_t *f, smArm_t arm, size_t C, size_t E, size_t H) {
    *f = (smBlock_t){.arm = arm};
    switch (arm) {
    case SM_FLOAT32:
        f->math = (arithmetic_t){ARITH_FLOAT32, HALF_AWAY};
        f->act = quantizationInitFloat();
        f->small = quantizationInitFloat();
        break;
    case SM_SYM8:
        f->math = (arithmetic_t){ARITH_SYM_INT32, HALF_AWAY};
        f->act = quantizationInitSym(8, HALF_AWAY);
        f->small = quantizationInitSym(8, HALF_AWAY);
        f->bias = quantizationInitSymInt32WithBits(HALF_AWAY, 16);
        break;
    case SM_BFP:
        f->math = (arithmetic_t){ARITH_BFP, HALF_AWAY};
        f->act = quantizationInitBfpGrouped(8, 8, HALF_AWAY, C * H * H / 16u, 16);
        f->small = quantizationInitBfp(8, 8, HALF_AWAY);
        f->bias = quantizationInitBfp(16, 8, HALF_AWAY);
        break;
    }
    layerQuant_t wE = smBlockWires(f, f->act);
    layerQuant_t wPool = smBlockWires(f, f->small);
    wPool.propLossQ = f->act;
    layerQuant_t head;
    layerQuantInitUniform(&head, smFloatQ());
    layerQuant_t headLq;
    layerQuantInitUniform(&headLq, smFloatQ());
    headLq.propLossQ = f->small;
    const rngKey_t key = rngFold(rngKeyFromSeed(7u), RNG_TAG_INIT, 99u);
    graphBegin(&f->g, f->layers, f->inputStart, f->inputIds, SM_BLOCK_NODES, SM_BLOCK_EDGES);
    uint16_t h0 = graphNode(&f->g, smBlockConv(f, C, C, 1, 1, 0), GRAPH_INPUT);
    uint16_t h1 = graphNode(&f->g, smBlockConv(f, C, E, 1, 1, 1), h0);
    uint16_t h2 = graphNode(&f->g, relu6LayerInit(&wE), h1);
    uint16_t h3 = graphNode(&f->g, smBlockConv(f, E, E, 3, E, 3), h2);
    uint16_t h4 = graphNode(&f->g, relu6LayerInit(&wE), h3);
    uint16_t h5 = graphNode(&f->g, smBlockConv(f, E, C, 1, 1, 5), h4);
    uint16_t h6 = graphMerge(&f->g, addLayerInit(&wE), h0, h5);
    uint16_t h7 = graphNode(&f->g, globalAvgPool2dLayerInit(&wPool), h6);
    uint16_t h8 = graphNode(&f->g, flattenLayerInit(), h7);
    uint16_t h9 = graphNode(
        &f->g,
        linearLayerInit(&(linearInit_t){.inFeatures = C, .outFeatures = 3, .weightInit.key = &key},
                        &headLq),
        h8);
    (void)graphNode(&f->g, softmaxLayerInit(&head), h9);
    f->m = graphFinish(&f->g);

    f->x = smTensor((size_t[]){1, C, H, H}, 4);
    if (arm != SM_FLOAT32) {
        requantizeTensorInPlace(f->x, f->act);
    }
    f->y = smLabel(1, 3);
}

static inline void smBlockFree(smBlock_t *f) {
    for (size_t j = 0; j < f->m.numLayers; j++) {
        smFreeLayer(f->layers[j]);
    }
    freeTensor(f->x);
    freeTensor(f->y);
    freeQuantization(f->act);
    freeQuantization(f->small);
    if (f->bias != NULL) {
        freeQuantization(f->bias);
    }
}

#define SM_KWT_CIN 4
#define SM_KWT_DIM 8
#define SM_KWT_MLP 16
#define SM_KWT_CLASSES 3
#define SM_KWT_BLOCKS 2
#define SM_KWT_NODES 21
#define SM_KWT_EDGES 25

typedef struct smKwt {
    layer_t *layers[SM_KWT_NODES];
    uint16_t inputStart[SM_KWT_NODES + 1];
    uint16_t inputIds[SM_KWT_EDGES];
    graphBuilder_t g;
    model_t m;
    rngKey_t key;
    tensor_t *x; /* [batch, 4, frames] */
    tensor_t *y; /* [batch, 3] */
} smKwt_t;

static inline uint16_t smKwtBlock(smKwt_t *f, layerQuant_t *lq, uint16_t h, size_t frames,
                                  size_t batch) {
    uint16_t a = graphNode(&f->g,
                           mhaLayerInit(&(mhaInit_t){.embedDim = SM_KWT_DIM,
                                                     .numHeads = 2,
                                                     .seqLen = frames + 1,
                                                     .maxRows = batch,
                                                     .weightInit.key = &f->key},
                                        lq),
                           h);
    uint16_t r1 = graphMerge(&f->g, addLayerInit(lq), h, a);
    layerNormInit_t ln = {
        .normalizedShape = (size_t[]){SM_KWT_DIM}, .numNormDims = 1, .eps = 1e-6f};
    uint16_t n1 = graphNode(&f->g, layerNormLayerInit(&ln, lq), r1);
    uint16_t up = graphNode(&f->g,
                            linearLayerInit(&(linearInit_t){.inFeatures = SM_KWT_DIM,
                                                            .outFeatures = SM_KWT_MLP,
                                                            .weightInit.key = &f->key},
                                            lq),
                            n1);
    uint16_t act = graphNode(&f->g, geluLayerInit(lq), up);
    uint16_t down = graphNode(&f->g,
                              linearLayerInit(&(linearInit_t){.inFeatures = SM_KWT_MLP,
                                                              .outFeatures = SM_KWT_DIM,
                                                              .weightInit.key = &f->key},
                                              lq),
                              act);
    uint16_t r2 = graphMerge(&f->g, addLayerInit(lq), n1, down);
    return graphNode(&f->g, layerNormLayerInit(&ln, lq), r2);
}

static inline void smKwtBuild(smKwt_t *f, size_t frames, size_t batch) {
    f->key = rngFold(rngKeyFromSeed(18u), RNG_TAG_INIT, 0u);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, smFloatQ());
    graphBegin(&f->g, f->layers, f->inputStart, f->inputIds, SM_KWT_NODES, SM_KWT_EDGES);
    uint16_t h = graphNode(&f->g,
                           conv1dLayerInit(&(conv1dInit_t){.inChannels = SM_KWT_CIN,
                                                           .outChannels = SM_KWT_DIM,
                                                           .kernelSize = 1,
                                                           .weightInit.key = &f->key},
                                           &lq),
                           GRAPH_INPUT);
    h = graphNode(&f->g,
                  clsPosEmbedLayerInit(&(clsPosEmbedInit_t){.embedDim = SM_KWT_DIM,
                                                            .numTokens = frames,
                                                            .weightInit.key = &f->key},
                                       &lq),
                  h);
    for (size_t b = 0; b < SM_KWT_BLOCKS; b++) {
        h = smKwtBlock(f, &lq, h, frames, batch);
    }
    h = graphNode(&f->g, selectTokenLayerInit(0, &lq), h);
    h = graphNode(&f->g,
                  linearLayerInit(&(linearInit_t){.inFeatures = SM_KWT_DIM,
                                                  .outFeatures = SM_KWT_CLASSES,
                                                  .weightInit.key = &f->key},
                                  &lq),
                  h);
    (void)graphNode(&f->g, softmaxLayerInit(&lq), h);
    f->m = graphFinish(&f->g);
    f->x = smTensor((size_t[]){batch, SM_KWT_CIN, frames}, 3);
    f->y = smLabel(batch, SM_KWT_CLASSES);
}

static inline void smKwtFree(smKwt_t *f) {
    for (size_t j = 0; j < f->m.numLayers; j++) {
        smFreeLayer(f->layers[j]);
    }
    freeTensor(f->x);
    freeTensor(f->y);
}

#endif /* ODT_TEST_SCRATCH_MODELS_H */
