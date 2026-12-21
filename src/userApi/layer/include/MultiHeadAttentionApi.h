#ifndef ODT_MULTI_HEAD_ATTENTION_API_H
#define ODT_MULTI_HEAD_ATTENTION_API_H

#include <stdbool.h>
#include <stddef.h>

#include "Layer.h"
#include "LayerCommon.h"
#include "LayerQuant.h"

typedef struct mhaInit {
    /* REQUIRED, > 0. numHeads must divide embedDim. maxRows is the largest batch (samples, not
     * token rows) the layer will see: max(training micro-batch, evaluation micro-batch). */
    size_t embedDim, numHeads, seqLen, maxRows;
    bool qkvBias;        /* false (zero-init): no Q/K/V bias, the KWT form */
    bias_t outBias;      /* BIAS_DEFAULT -> true */
    bool recomputeProbs; /* see mhaConfig_t.recomputeProbs */
    /* INIT_DEFAULT is Linear's default per projection (uniform(+/-1/sqrt(D)) for each of the four
     * D x D blocks and both biases), not torch nn.MultiheadAttention's Xavier. INIT_KAIMING_UNIFORM
     * and INIT_XAVIER_UNIFORM use fan_in = fan_out = D per block; INIT_TRUNC_NORMAL zeroes the
     * biases. .key is required: Q/K/V draws from its (PARAM, 0/1) streams, the out projection from
     * those of the key folded with (PARAM, 2). */
    weightInit_t weightInit;
    trainable_t trainable; /* zero-init -> TRAINABLE_DEFAULT (trainable) */
} mhaInit_t;

/*! Borrowing factory: keeps lq->outputQ / lq->propLossQ, which must outlive the layer. Reads the
 *  four math slots, both accumulate modes (trainable only), lq->weightStorage, lq->biasStorage
 *  (when a bias exists; FLOAT32 storage: random init) and the grad storage knobs (FLOAT32 when
 *  NULL). Allocates the parameters and the saved-state buffers for maxRows samples, FLOAT32:
 *  4 T D floats per sample, plus h T T in store mode. The backward's buffers come from the
 *  call's scratch region, not from here. Exits on a bad init or lq;
 *  only ARITH_FLOAT32 runs so far (a SYM_INT32 or BFP slot builds, its forward or backward
 *  exits). */
layer_t *mhaLayerInit(mhaInit_t *init, layerQuant_t *lq);

/*! Owning factory: as mhaLayerInit, but deep-copies both quantizations; freeMhaLayer frees the
 *  copies. */
layer_t *mhaLayerInitOwning(mhaInit_t *init, layerQuant_t *lq);

/*! Frees the parameters, the buffers and the wrappers; an owning layer also frees outputQ /
 *  propLossQ. */
void freeMhaLayer(layer_t *layer);

#endif // ODT_MULTI_HEAD_ATTENTION_API_H
