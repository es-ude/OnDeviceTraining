#ifndef ENV5_RUNTIME_ADD_H
#define ENV5_RUNTIME_ADD_H

#include "Tensor.h"
#include <stddef.h>
#include <stdint.h>

/* Pointer-only use: the identical typedef lives in RNG.h (C11 allows the
 * repetition), so this header needs no RNG include path. */
typedef struct rngStream rngStream_t;
typedef struct odtScratch odtScratch_t;

float addFloat32s(float a, float b);
int32_t addInt32s(int32_t a, int32_t b);

/*! Writes a + b into a. Both tensors must have the same logical shape (rank and dims);
 *  their axis orders may differ. */
void addFloat32TensorsInplace(tensor_t *a, tensor_t *b);

/*!
 * Writes a + b into aTensor: both are dequantized with their own scales, added in
 * float, and requantized into aTensor's grid. Both tensors must have the same logical
 * shape (rank and dims). The two float rows are taken from scratch when it is given
 * (addSymInt32TensorsInplaceScratchBytes of them), else they sit on the stack.
 */
void addSymInt32TensorsInplace(tensor_t *aTensor, tensor_t *bTensor, odtScratch_t *scratch,
                               rngStream_t *rs);

/*! The scratch bytes addSymInt32TensorsInplace takes for a: reads its shape only. */
size_t addSymInt32TensorsInplaceScratchBytes(const tensor_t *a);

/*! Number of adds counted so far; only counts when built with TRACK_INSTRUCTIONS. */
size_t getAddInstructionCounter();

#endif // ENV5_RUNTIME_ADD_H
