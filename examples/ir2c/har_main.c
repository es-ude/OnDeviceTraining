#define SOURCE_FILE "ir2c_har_main"

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>

#include "har.h"
#include "harness.h"

/* The harness of the generated HAR program (see README.md). It loads the splits from
 * HAR_DATA_DIR, trains, evaluates and prints the epoch and FINAL lines of
 * examples/har_classifier/train_c.c without the wall time, so both runs compare number by number.
 * HAR_TRAIN=0 skips training and evaluation, for a program generated with kept weights.
 * PREDICT_OUT=<file> writes harPredict of every test item as an int32 .npy. */

static int32_t predict(void *har, const tensor_t *item) {
    return harPredict(har, item);
}

int main(void) {
    const bool train = harnessTrainKnob();
    dataset_t trainSplit = harnessLoadSplit("train");
    dataset_t valSplit = harnessLoadSplit("val");
    dataset_t testSplit = harnessLoadSplit("test");
    const harData_t data = {.train = &trainSplit, .val = &valSplit, .test = &testSplit};

    har_t har;
    harInit(&har, &data);
    if (train) {
        harTrain(&har, harnessPrintEpoch, NULL);
        harnessPrintFinal(NULL, harEvaluate(&har));
    }
    const int status =
        harnessWritePredictions(getenv("PREDICT_OUT"), predict, &har, testSplit.items) != 0;
    harFree(&har);
    harnessFreeSplit(&testSplit);
    harnessFreeSplit(&valSplit);
    harnessFreeSplit(&trainSplit);
    return status;
}
