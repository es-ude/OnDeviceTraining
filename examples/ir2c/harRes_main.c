#define SOURCE_FILE "ir2c_harRes_main"

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>

#include "harRes.h"
#include "harness.h"

/* The harness of the generated residual HAR program (see README.md), har_main.c's twin: it
 * prints the epoch and FINAL lines of examples/har_classifier/train_c_residual.c without the wall
 * time. HAR_TRAIN=0 skips training and evaluation, for a program generated with kept weights.
 * PREDICT_OUT=<file> writes harResPredict of every test item as an int32 .npy. */

static int32_t predict(void *harRes, const tensor_t *item) {
    return harResPredict(harRes, item);
}

int main(void) {
    const bool train = harnessTrainKnob();
    dataset_t trainSplit = harnessLoadSplit("train");
    dataset_t valSplit = harnessLoadSplit("val");
    dataset_t testSplit = harnessLoadSplit("test");
    const harResData_t data = {.train = &trainSplit, .val = &valSplit, .test = &testSplit};

    harRes_t harRes;
    harResInit(&harRes, &data);
    if (train) {
        harResTrain(&harRes, harnessPrintEpoch, NULL);
        harnessPrintFinal(NULL, harResEvaluate(&harRes));
    }
    const int status =
        harnessWritePredictions(getenv("PREDICT_OUT"), predict, &harRes, testSplit.items) != 0;
    harResFree(&harRes);
    harnessFreeSplit(&testSplit);
    harnessFreeSplit(&valSplit);
    harnessFreeSplit(&trainSplit);
    return status;
}
