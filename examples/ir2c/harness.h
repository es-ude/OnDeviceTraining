#ifndef IR2C_HARNESS_H
#define IR2C_HARNESS_H

#include <stdbool.h>
#include <stdint.h>

#include "Dataset.h"
#include "Tensor.h"
#include "TrainingLoopApi.h"

/* What the harnesses of the generated programs share (see README.md): the HAR splits, the
 * HAR_TRAIN knob, the printed lines and the prediction file. */

/* HAR_TRAIN: unset, "" or "1" -> true; "0" -> false; anything else exits 1 naming HAR_TRAIN. */
bool harnessTrainKnob(void);

/* One split, <HAR_DATA_DIR>/<split>_{x,y}.npy, as npyLoad reads it: the labels stay class
 * indices, which the generated Init checks and encodes. Free it with harnessFreeSplit. */
dataset_t harnessLoadSplit(const char *split);
void harnessFreeSplit(dataset_t *split);

/* An epochCallbackFn_t printing train_c.c's epoch line without the wall time, so a generated run
 * and the hand-written trainer compare number by number. ctx is NULL or a label (a C string) the
 * line starts with, which tells the instances of one run apart. */
void harnessPrintEpoch(epochInfo_t info, epochStats_t evalStats, void *ctx);

/* train_c.c's FINAL line, after label unless label is NULL. */
void harnessPrintFinal(const char *label, epochStats_t test);

/* A generated <p>Predict with its instance passed as void *. */
typedef int32_t (*harnessPredictFn_t)(void *instance, const tensor_t *item);

/* Writes predict(instance, item) of every item as an int32 .npy at path. Returns 0, also when path
 * is NULL or "" (nothing asked for), and non-zero after printing why the file was not written. */
int harnessWritePredictions(const char *path, harnessPredictFn_t predict, void *instance,
                            const tensorArray_t *items);

#endif // IR2C_HARNESS_H
