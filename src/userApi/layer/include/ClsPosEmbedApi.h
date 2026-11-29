#ifndef ODT_CLS_POS_EMBED_API_H
#define ODT_CLS_POS_EMBED_API_H

#include <stddef.h>

#include "Layer.h"
#include "LayerCommon.h"
#include "LayerQuant.h"

typedef struct clsPosEmbedInit {
    size_t embedDim;  /* REQUIRED, > 0: D, the channels of the [N, D, T] input */
    size_t numTokens; /* REQUIRED, > 0: T, the input tokens without the class token */
    /* INIT_DEFAULT -> INIT_TRUNC_NORMAL (std 0.02, cut at 2 std; the ViT/KWT init); no other
     * scheme. .key is required: the class token draws from its (PARAM, 0) stream, posEmbed from
     * that of the key folded with (PARAM, 1), so the two never share draws. */
    weightInit_t weightInit;
    trainable_t trainable; /* zero-init -> TRAINABLE_DEFAULT (trainable) */
} clsPosEmbedInit_t;

/*! Borrowing factory: keeps lq->outputQ / lq->propLossQ, which must outlive the layer. Reads
 *  lq->forwardMath / propLossMath, allocates classToken [D] and posEmbed [T + 1, D] in
 *  lq->weightStorage (FLOAT32: random init) and, unless frozen, their grads in
 *  lq->weightGradStorage, FLOAT32 when NULL. Exits on a bad init or lq; only ARITH_FLOAT32
 *  runs so far (a SYM_INT32 or BFP slot builds, its forward or backward exits). */
layer_t *clsPosEmbedLayerInit(clsPosEmbedInit_t *init, layerQuant_t *lq);

/*! Owning factory: as clsPosEmbedLayerInit, but deep-copies both quantizations, so the caller
 *  may drop them at once; freeClsPosEmbedLayer frees the copies. */
layer_t *clsPosEmbedLayerInitOwning(clsPosEmbedInit_t *init, layerQuant_t *lq);

/* Loading trained values: layerLoadWeights(layer, classToken, posEmbed) takes weightData =
 * the class token [D] and biasData = the position table [T + 1, D], row-major. */

/*! Frees both parameters and the wrappers; an owning layer also frees outputQ / propLossQ. */
void freeClsPosEmbedLayer(layer_t *layer);

#endif // ODT_CLS_POS_EMBED_API_H
