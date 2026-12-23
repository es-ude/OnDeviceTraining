#ifndef MBV2_RUN_H
#define MBV2_RUN_H

#include <stdbool.h>
#include <stddef.h>
#include <time.h>

#include "Dataset.h"
#include "mbv2_model.h"

/* What every mode of train_c_mbv2 shares: its configuration from the MBV2_* environment
 * variables, the data files, and the output-directory and clock helpers. */

/* SGD momentum and weight decay (upstream transfer.yaml). */
#define MBV2_MOMENTUM 0.9f
#define MBV2_WEIGHT_DECAY 0.0f

typedef struct runConfig {
    const char *root;
    const char *dataset;
    mbv2Arm_t arm;
    const char *armName;
    mbv2Scheme_t scheme;
    const char *schemeName;
    unsigned seed;
    size_t batch;      /* rows per optimizer update */
    size_t microBatch; /* rows per forward/backward call; training: divides batch */
    size_t epochs;
    size_t warmupEpochs;
    float dropoutP;
    double lr; /* the base LR as parsed (the twin's value); 0 = not given, never in training */
    const char *outDir;
    const char *weightsDir; /* NULL = MBV2_ROOT/weights/<classes> */
    const char *archPath;   /* NULL = <weights>/arch.txt */
    size_t forwardDump;     /* 0 = off */
    bool smoke;
    bool train; /* neither check mode above */
    bool stepTrace;
    bool mem; /* a training run of one short epoch that reports its memory */
} runConfig_t;

typedef struct evalSplit {
    tensorArray_t *items;  /* FLOAT32 [3, H, W], normalised */
    tensorArray_t *labels; /* FLOAT32 one-hot [classes] */
    size_t classes;
    size_t inputHW;
} evalSplit_t;

/*! Reads and checks every MBV2_* variable once; a bad or missing one exits 1 naming it. */
runConfig_t mbv2ReadConfig(void);

/*! mkdir -p */
void mbv2EnsureDir(const char *dir);

double mbv2SecondsSince(const struct timespec *t0);

/*! <dir>/test.npy (uint8 [N, 3, H, H]) and test_y.npy (float32 one-hot [N, classes]); the label
 *  width gives the class count, the images the input size. Release with mbv2FreeSplit. */
evalSplit_t mbv2LoadTestSplit(const char *dir);

/*! Frees every row after the first `rows` (no-op on a shorter split). Widened to FLOAT32 a whole
 *  test split takes over 1 GiB, so a run keeps only the rows it scores every epoch. */
void mbv2KeepFirstRows(evalSplit_t *split, size_t rows);

void mbv2FreeSplit(evalSplit_t *split);

/*! <dir>/train_s<seed>_e<EE>.npy and its _y.npy, checked against the test split's geometry.
 *  Prints "epoch_file <epoch> <name> fnv1a64=<hash of the image file's bytes>", so a log shows
 *  which stream it trained on. Release both with freeTensorArray. */
void mbv2LoadTrainEpoch(const char *dir, unsigned seed, size_t epoch, const evalSplit_t *test,
                        tensorArray_t **items, tensorArray_t **labels);

#endif /* MBV2_RUN_H */
