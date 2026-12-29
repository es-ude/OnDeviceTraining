#define SOURCE_FILE "ir2c_alt_main"

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "har.h"
#include "harness.h"

/* Two instances of the one generated program har (see README.md), a and b, which differ in their
 * data: a trains on the train split, b on the val split, so their states part from the first
 * step. b also evaluates on the val split, the cheapest one. ALT_RUN picks the run:
 *   a, b  that instance alone: two consecutive harTrain calls;
 *   ab    both, alternating: harTrain(a), harTrain(b), harTrain(a), harTrain(b).
 * Then each instance prints its FINAL line and its test loss exactly (%a), and PREDICT_OUT_A /
 * PREDICT_OUT_B write its test predictions. Every line starts with the instance's name. With no
 * file-scope state in the generated C, each instance of the ab run prints its solo run's lines. */

static int32_t predict(void *har, const tensor_t *item) {
    return harPredict(har, item);
}

/* ALT_RUN: "a", "b" or "ab"; anything else, unset included, exits 1 naming ALT_RUN. */
static void altRunKnob(bool *runA, bool *runB) {
    const char *v = getenv("ALT_RUN");
    *runA = v != NULL && (strcmp(v, "a") == 0 || strcmp(v, "ab") == 0);
    *runB = v != NULL && (strcmp(v, "b") == 0 || strcmp(v, "ab") == 0);
    if (!*runA && !*runB) {
        fprintf(stderr, "ERROR: ALT_RUN=%s not supported (only: a, b, ab)\n", v ? v : "(unset)");
        exit(1);
    }
}

static int finish(har_t *har, const char *name, const char *predictOutVar,
                  const tensorArray_t *testItems) {
    const epochStats_t test = harEvaluate(har);
    harnessPrintFinal(name, test);
    printf("%s test_loss_exact=%a\n", name, (double)test.loss);
    return harnessWritePredictions(getenv(predictOutVar), predict, har, testItems);
}

int main(void) {
    bool runA, runB;
    altRunKnob(&runA, &runB);
    dataset_t trainSplit = harnessLoadSplit("train");
    dataset_t valSplit = harnessLoadSplit("val");
    dataset_t testSplit = harnessLoadSplit("test");
    const harData_t dataA = {.train = &trainSplit, .val = &valSplit, .test = &testSplit};
    const harData_t dataB = {.train = &valSplit, .val = &valSplit, .test = &testSplit};

    har_t a, b;
    if (runA) {
        harInit(&a, &dataA);
    }
    if (runB) {
        harInit(&b, &dataB);
    }
    for (int call = 0; call < 2; ++call) {
        if (runA) {
            harTrain(&a, harnessPrintEpoch, "a");
        }
        if (runB) {
            harTrain(&b, harnessPrintEpoch, "b");
        }
    }
    int status = 0;
    if (runA) {
        status |= finish(&a, "a", "PREDICT_OUT_A", testSplit.items) != 0;
        harFree(&a);
    }
    if (runB) {
        status |= finish(&b, "b", "PREDICT_OUT_B", testSplit.items) != 0;
        harFree(&b);
    }
    harnessFreeSplit(&testSplit);
    harnessFreeSplit(&valSplit);
    harnessFreeSplit(&trainSplit);
    return status;
}
