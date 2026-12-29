#ifndef LAYER_WEIGHTS_INTERNAL_H
#define LAYER_WEIGHTS_INTERNAL_H

#include "Layer.h"

/* Shared by the two public weight loaders (layerLoadWeights,
 * modelLoadStateDict) and layerReadWeights: each validates its request at its
 * own entry, then loads through layerLoadTargetsFill (or reads), which trusts it. */

typedef struct {
    parameter_t *weights; /* weights, or gamma for the norm layers */
    parameter_t *bias;    /* bias or beta; NULL for a bias-free layer */
} layerLoadTargets_t;

/*! Both NULL for a layer without loadable parameters (incl. BatchNorm1d
 *  without affine). Exits on a weight-normed Conv1d, whose pair holds only
 *  the derived w: every entry reaches this before it touches a buffer.
 *  `access` ("load" or "read") is the entry's direction, for that message. */
layerLoadTargets_t layerLoadTargets(const layer_t *layer, const char *access);

/*! NULL when the buffers fit the targets, else why not: weightData is
 *  required, biasData exactly when the layer has a bias/beta. */
const char *layerLoadTargetsProblem(layerLoadTargets_t targets, const float *weightData,
                                    const float *biasData);

/*! Caller guarantees targets.weights != NULL and a NULL
 *  layerLoadTargetsProblem for these buffers. */
void layerLoadTargetsFill(layerLoadTargets_t targets, const float *weightData,
                          const float *biasData);

#endif /* LAYER_WEIGHTS_INTERNAL_H */
