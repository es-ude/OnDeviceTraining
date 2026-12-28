#ifndef DATALOADERAPI_H
#define DATALOADERAPI_H

#include "DataLoader.h"

/*!
 * Creates a loader over a caller-owned dataset of datasetSize samples: every
 * fetch calls getSample(id, datasetCtx). datasetCtx is borrowed; the dataset
 * must stay valid and its size fixed while the loader lives. Requires
 * batchSize >= 1, dropLast = true and a datasetSize whose index array
 * (datasetSize size_t words) fits size_t; each violation exits. transform and
 * targetTransform are stored but never called.
 *
 * Call order: a shuffle = true loader starts in the identity order and serves it
 * until dataLoaderShuffle sets its keyed order. trainingRun shuffles its loaders
 * itself; a caller that fetches from a shuffle = true loader directly (getBatch,
 * trainingEpochDefault, an evaluation entry point) calls dataLoaderShuffle first,
 * with a key from the trainingRng helpers (trainingRngShuffleKey).
 *
 * Release with freeDataLoader.
 */
dataLoader_t *dataLoaderInit(getSampleFn_t getSample, void *datasetCtx, size_t datasetSize,
                             uint16_t batchSize, transformFn_t transform,
                             transformFn_t targetTransform, bool shuffle, bool dropLast);

/*! Frees the sample wrapper; its tensors remain dataset-owned. */
void freeSample(sample_t *sample);

/*! Frees the batch and its pointer array. Release each sample wrapper separately
 * (freeSample); the tensors remain dataset-owned. */
void freeBatch(batch_t *batch);

/*! Releases the loader-owned indices and the loader. */
void freeDataLoader(dataLoader_t *dataloader);

#endif // DATALOADERAPI_H
