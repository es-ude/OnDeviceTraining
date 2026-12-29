#define SOURCE_FILE "ir2c_har_main"

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "NPYLoaderApi.h"
#include "StorageApi.h"
#include "TrainingLoopApi.h"

#include "har.h"
#include "har_env.h"
#include "npy_writer.h"

/* The harness of the generated HAR program (see README.md). It loads the splits from
 * HAR_DATA_DIR, trains, evaluates and prints the epoch and FINAL lines of
 * examples/har_classifier/train_c.c without the wall time, so both runs compare number by number.
 * HAR_TRAIN=0 skips training and evaluation, for a program generated with kept weights.
 * PREDICT_OUT=<file> writes harPredict of every test item as an int32 .npy. */

/* HAR_TRAIN: unset, "" or "1" -> true; "0" -> false; anything else exits 1 naming HAR_TRAIN. */
static bool harTrainKnob(void) {
    const char *v = getenv("HAR_TRAIN");
    if (v == NULL || v[0] == '\0' || strcmp(v, "1") == 0) {
        return true;
    }
    if (strcmp(v, "0") == 0) {
        return false;
    }
    fprintf(stderr, "ERROR: HAR_TRAIN=%s not supported (only: 0, 1)\n", v);
    exit(1);
}

/* One split as npyLoad reads it: the labels stay class indices, harInit checks and encodes them. */
static dataset_t loadSplit(const char *split) {
    char path[1024];
    harSplitPath(path, sizeof(path), split, "x");
    tensorArray_t *items = npyLoad(path);
    harSplitPath(path, sizeof(path), split, "y");
    return (dataset_t){.items = items, .labels = npyLoad(path)};
}

static void freeSplit(dataset_t *split) {
    freeTensorArray(split->items);
    freeTensorArray(split->labels);
}

static void printEpoch(epochInfo_t info, epochStats_t evalStats, void *ctx) {
    (void)ctx;
    printf("epoch %zu: train_loss=%.4f val_loss=%.4f val_acc=%.4f\n", info.epoch,
           (double)info.trainLoss, (double)evalStats.loss, (double)evalStats.accuracy);
    fflush(stdout); /* a long run shows each epoch as it ends */
}

static int writePredictions(har_t *har, const tensorArray_t *items, const char *path) {
    int32_t *predictions = reserveMemory(items->size * sizeof(int32_t));
    for (size_t i = 0; i < items->size; ++i) {
        predictions[i] = harPredict(har, items->array[i]);
    }
    const size_t shape[] = {items->size};
    const int rc = npyWriteInt32(path, predictions, shape, 1);
    freeReservedMemory(predictions);
    if (rc != 0) {
        fprintf(stderr, "ERROR: cannot write %s (npyWriteInt32 rc=%d)\n", path, rc);
    }
    return rc;
}

int main(void) {
    const bool train = harTrainKnob();
    dataset_t trainSplit = loadSplit("train");
    dataset_t valSplit = loadSplit("val");
    dataset_t testSplit = loadSplit("test");
    const harData_t data = {.train = &trainSplit, .val = &valSplit, .test = &testSplit};

    har_t har;
    harInit(&har, &data);
    if (train) {
        harTrain(&har, printEpoch, NULL);
        const epochStats_t test = harEvaluate(&har);
        printf("FINAL test_loss=%.4f test_acc=%.4f\n", (double)test.loss, (double)test.accuracy);
    }
    int status = 0;
    const char *predictOut = getenv("PREDICT_OUT");
    if (predictOut != NULL && predictOut[0] != '\0' &&
        writePredictions(&har, testSplit.items, predictOut) != 0) {
        status = 1;
    }
    harFree(&har);
    freeSplit(&testSplit);
    freeSplit(&valSplit);
    freeSplit(&trainSplit);
    return status;
}
