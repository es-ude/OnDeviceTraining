#ifndef NPYLOADERAPI_H
#define NPYLOADERAPI_H

#include "Dataset.h"

/*!
 * Loads a dataset .npy file: interprets the leading dimension as the sample count and
 * returns one tensor per sample in its remaining natural shape ([N, C, L] gives N
 * tensors of [C, L]). A '|u1' payload is widened to FLOAT32 (value = byte). Rejects malformed files
 * (see npyReadHeader), scalar datasets and empty arrays with exit(1) and a message naming the path.
 * Release with freeTensorArray.
 */
tensorArray_t *npyLoad(char *path);

/*!
 * Use for weights/parameters: returns one owned contiguous tensor preserving every
 * on-disk dimension, the leading one included; '|u1' is widened as in npyLoad. Scalars are
 * supported; malformed files and empty arrays are rejected like npyLoad. Release with freeTensor.
 */
tensor_t *npyLoadFlat(char *path);

/*!
 * Use on images loaded with npyLoad from a '|u1' file, before training, to reproduce
 * torchvision ToTensor + Normalize bit for bit: every value becomes
 * ((x / divisor) - mean[c]) / std[c] in float32, in that order, with c the index along
 * each sample's dim 0 ([C, ...] samples; divisor 255 for bytes). mean and std hold
 * numChannels entries. Exits unless every sample is FLOAT32 with dim 0 == numChannels.
 */
void npyNormalizeChannels(tensorArray_t *items, float divisor, const float *mean, const float *std,
                          size_t numChannels);

/*! Returns an owned sample wrapper borrowing the dataset's tensors; index must exist in
 * both the item and the label array. Release with freeSample. */
sample_t *npyGetSample(dataset_t *dataset, size_t index);

/*! The loader's getSampleFn_t over a dataset_t * ctx: pass npyDatasetSample, &ds,
 * ds.items->size to dataLoaderInit. Serves what npyGetSample serves. */
sample_t *npyDatasetSample(size_t id, void *dataset);

/*! Destroys an npyLoad-owned array and every tensor it contains; do not pass stack or
 * static containers. */
void freeTensorArray(tensorArray_t *tensorArr);

#endif // NPYLOADERAPI_H
