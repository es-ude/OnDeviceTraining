#define SOURCE_FILE "ir2c_two_main"

#include <stdlib.h>

#include "har.h"
#include "harRes.h"
#include "harness.h"

/* Two generated programs, har and harRes, in one binary (see README.md): that it links shows
 * their symbols do not clash. Both instances train over the same borrowed splits, one after the
 * other, then each prints its FINAL line; every line starts with the program's name. */

int main(void) {
    dataset_t trainSplit = harnessLoadSplit("train");
    dataset_t valSplit = harnessLoadSplit("val");
    dataset_t testSplit = harnessLoadSplit("test");
    const harData_t harData = {.train = &trainSplit, .val = &valSplit, .test = &testSplit};
    const harResData_t harResData = {.train = &trainSplit, .val = &valSplit, .test = &testSplit};

    har_t har;
    harRes_t harRes;
    harInit(&har, &harData);
    harResInit(&harRes, &harResData);
    harTrain(&har, harnessPrintEpoch, "har");
    harResTrain(&harRes, harnessPrintEpoch, "harRes");
    harnessPrintFinal("har", harEvaluate(&har));
    harnessPrintFinal("harRes", harResEvaluate(&harRes));

    harResFree(&harRes);
    harFree(&har);
    harnessFreeSplit(&testSplit);
    harnessFreeSplit(&valSplit);
    harnessFreeSplit(&trainSplit);
    return EXIT_SUCCESS;
}
