#define SOURCE_FILE "ir2c_harFt_main"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "harFt.h"
#include "harness.h"

/* The harness of the generated finetune HAR program (see README.md). It trains both stages and
 * prints the lines of examples/har_classifier/train_c_finetune.c without the wall time: every
 * epoch as "stage<k> epoch ...", after each stage "STAGE<k> test_loss=... test_acc=...". One
 * harFtTrain call runs both stages, so the STAGE1 line comes from the epoch callback after
 * stage 1's last epoch: the test evaluation draws no rng and leaves the model as it is, so stage 2
 * trains as it would without it. PREDICT_OUT=<file> writes harFtPredict of every test item after
 * stage 2 as an int32 .npy. A stage stopped on a non-finite loss ends the run there: the harness
 * names that stage on stderr and exits 1, with no later STAGE line and no predictions. */

static void printStage(size_t stage, epochStats_t test) {
    printf("STAGE%zu test_loss=%.4f test_acc=%.4f\n", stage, (double)test.loss,
           (double)test.accuracy);
    fflush(stdout);
}

/* ctx is the instance: its stage field names the stage the epoch belongs to. */
static void onEpoch(epochInfo_t info, epochStats_t evalStats, void *ctx) {
    harFt_t *harFt = ctx;
    char label[32];
    snprintf(label, sizeof(label), "stage%zu", harFt->stage);
    harnessPrintEpoch(info, evalStats, label);
    if (harFt->stage == 1 && info.epoch + 1 == HARFT_STAGE1_EPOCHS) {
        printStage(1, harFtEvaluate(harFt));
    }
}

static int32_t predict(void *harFt, const tensor_t *item) {
    return harFtPredict(harFt, item);
}

int main(void) {
    dataset_t trainSplit = harnessLoadSplit("train");
    dataset_t valSplit = harnessLoadSplit("val");
    dataset_t testSplit = harnessLoadSplit("test");
    const harFtData_t data = {.train = &trainSplit, .val = &valSplit, .test = &testSplit};

    /* static: the instance carries a copy of every weight (HARFT_CARRY_FLOATS) */
    static harFt_t harFt;
    harFtInit(&harFt, &data);
    int status = 1;
    if (harFtTrain(&harFt, onEpoch, &harFt).stoppedOnNonFiniteLoss) {
        /* harFt.stage is the stage that stopped: harFtTrain returns before the next one */
        fprintf(stderr, "ERROR: harFtTrain stopped in stage %zu on a non-finite loss\n",
                harFt.stage);
    } else {
        printStage(2, harFtEvaluate(&harFt));
        status =
            harnessWritePredictions(getenv("PREDICT_OUT"), predict, &harFt, testSplit.items) != 0;
    }
    harFtFree(&harFt);
    harnessFreeSplit(&testSplit);
    harnessFreeSplit(&valSplit);
    harnessFreeSplit(&trainSplit);
    return status;
}
