#define SOURCE_FILE "ir2c_harness"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "NPYLoaderApi.h"
#include "StorageApi.h"

#include "har_env.h"
#include "harness.h"
#include "npy_writer.h"

bool harnessTrainKnob(void) {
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

dataset_t harnessLoadSplit(const char *split) {
    char path[1024];
    harSplitPath(path, sizeof(path), split, "x");
    tensorArray_t *items = npyLoad(path);
    harSplitPath(path, sizeof(path), split, "y");
    return (dataset_t){.items = items, .labels = npyLoad(path)};
}

void harnessFreeSplit(dataset_t *split) {
    freeTensorArray(split->items);
    freeTensorArray(split->labels);
}

static void printLabel(const char *label) {
    if (label != NULL) {
        printf("%s ", label);
    }
}

void harnessPrintEpoch(epochInfo_t info, epochStats_t evalStats, void *ctx) {
    printLabel(ctx);
    printf("epoch %zu: train_loss=%.4f val_loss=%.4f val_acc=%.4f\n", info.epoch,
           (double)info.trainLoss, (double)evalStats.loss, (double)evalStats.accuracy);
    fflush(stdout); /* a long run shows each epoch as it ends */
}

void harnessPrintFinal(const char *label, epochStats_t test) {
    printLabel(label);
    printf("FINAL test_loss=%.4f test_acc=%.4f\n", (double)test.loss, (double)test.accuracy);
}

int harnessWritePredictions(const char *path, harnessPredictFn_t predict, void *instance,
                            const tensorArray_t *items) {
    if (path == NULL || path[0] == '\0') {
        return 0;
    }
    int32_t *predictions = reserveMemory(items->size * sizeof(int32_t));
    for (size_t i = 0; i < items->size; ++i) {
        predictions[i] = predict(instance, items->array[i]);
    }
    const size_t shape[] = {items->size};
    const int rc = npyWriteInt32(path, predictions, shape, 1);
    freeReservedMemory(predictions);
    if (rc != 0) {
        fprintf(stderr, "ERROR: cannot write %s (npyWriteInt32 rc=%d)\n", path, rc);
    }
    return rc;
}
