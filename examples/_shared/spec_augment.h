#ifndef SPEC_AUGMENT_H
#define SPEC_AUGMENT_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "Tensor.h"

/* The C reader and applier of a SpecAugment mask stream that examples/_shared/spec_augment.py
 * writes: '<i4' [epochs, n, 8], row (t0, tw, t1, tw1, f0, fw, f1, fw1) per (epoch, sample id),
 * each pair the first index and width of a stripe set to +0.0. The draws, the reference they
 * follow and the key path are documented there. Training samples only; evaluation is never
 * masked. */

#define SPEC_AUG_ROW 8u

typedef struct specAugStream {
    FILE *f;
    long dataOffset;
    size_t epochs, n;
    int32_t *epochRows; /* [n * SPEC_AUG_ROW], the rows of loadedEpoch */
    size_t loadedEpoch;
} specAugStream_t;

/* Opens the stream and loads epoch 0. Exits with a named error unless the file is '<i4'
 * [E, expectN, 8] with E >= minEpochs: a stream written for another training split or a
 * shorter run would mask the wrong samples silently. */
void specAugOpen(specAugStream_t *s, const char *path, size_t minEpochs, size_t expectN);

/* Reads epoch `epoch`'s rows (one fseek and one n * 32-byte read); call it once at the start of
 * every training epoch, before its first sample is fetched. */
void specAugLoadEpoch(specAugStream_t *s, size_t epoch);

/* dst = src with the sample's 2 time and 2 frequency masks of the loaded epoch applied; layout
 * [F, T] (MFCC x frames). dst == src masks in place; otherwise the two must not overlap. Exits
 * with a named error when sampleId >= n or a stripe leaves the [F, T] sample (the rows are
 * file input). */
void specAugApply(const specAugStream_t *s, size_t sampleId, const float *src, float *dst, size_t F,
                  size_t T);

void specAugClose(specAugStream_t *s);

/* Scratch for the masked training samples a getSample callback returns. A returned sample must
 * stay intact until the loader has consumed the whole macro batch: DataLoaderApi.c getBatch
 * fetches all batchSize samples before any is read, and trainingBatchDefault (StackGather)
 * copies them chunk by chunk afterwards, keeping sample 0's tensor for the whole call. So the
 * ring needs one slot per sample of the largest batch the loader returns (batchSize, the macro
 * batch, not the micro-batch; the largest size if a batch-size scheduler grows it, plus any
 * samples a replay wrapper appends through the same callback). trainingEpochDefault consumes
 * batch i before it fetches batch i + 1, so slot k is reused by the slots-th call after it. A
 * getSample callback that masks uses one ring per training loader. */
typedef struct specAugRing {
    tensor_t *slots;
    float *data; /* [count, F, T] */
    size_t count, F, T, next;
} specAugRing_t;

void specAugRingInit(specAugRing_t *r, size_t slots, size_t F, size_t T);

/* The masked copy of training sample `sampleId` (`item`, a dataset-owned FLOAT32 [F, T] tensor
 * of the ring's F and T) in the next slot. The slot shares item's shape and quantization, which
 * must outlive it; its data stays valid for `slots` - 1 further calls. */
tensor_t *specAugRingMask(specAugRing_t *r, const specAugStream_t *s, size_t sampleId,
                          const tensor_t *item);

void specAugRingFree(specAugRing_t *r);

#endif // SPEC_AUGMENT_H
