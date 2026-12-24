#ifndef HAR_ENV_H
#define HAR_ENV_H

#include <stdbool.h>
#include <stddef.h>

#include "Dataset.h"
#include "Optimizer.h"

/* The data-split and momentum-folding knobs the HAR SGD trainers share, and their split check.
 * Each knob call re-reads the environment, so call harNoVal() and harMomentumFold() once at the
 * top of main(): a bad value then stops the run before any file is opened or any log is started. */

/* NO_VAL: unset, "" or "0" -> false; "1" -> true; anything else exits 1 naming NO_VAL.
 * True means the run has no val split: it opens no val_* file and evaluates nothing per epoch. */
bool harNoVal(void);

/* HAR_DATA_DIR: unset or "" -> "examples/har_classifier/data"; otherwise the value as given
 * (relative paths resolve against the cwd, which is the repo root in every documented run). */
const char *harDataDir(void);

/* dst = "<harDataDir()>/<split>_<xy>.npy"; exits 1 on truncation (snprintf result >= cap), so a
 * long HAR_DATA_DIR never opens a shortened path. */
void harSplitPath(char *dst, size_t cap, const char *split, const char *xy);

/* MFOLD: unset or "" -> *isSet = false, MFOLD_OFF; "off" -> set, MFOLD_OFF; "b" -> set, MFOLD_B;
 * anything else exits 1 naming MFOLD. A trainer calls optimizerSetMomentumFold only when
 * *isSet, so an unset MFOLD leaves its default path untouched. */
momentumFold_t harMomentumFold(bool *isSet);

/* The MFOLD value a log echoes for mode: "off" or "b". */
const char *harMomentumFoldName(momentumFold_t mode);

/* Checks one split as npyLoad read it from <split>_x.npy and <split>_y.npy, before its labels are
 * one-hot encoded: both files hold the same number of samples (the loader fetches item and label
 * by one index) and every label is one INT32 in [0, numClasses) (any other value would encode as
 * an all-zero target and train silently). Exits 1 naming the split and the first defect. The BFP
 * trainer's --write-bfp-data calls it before bfpDatasetOneHotLabels, which re-checks the labels;
 * the duplicate keeps one error message for every trainer. */
void harRequireSplit(const tensorArray_t *items, const tensorArray_t *labelsRaw, size_t numClasses,
                     const char *split);

#endif // HAR_ENV_H
