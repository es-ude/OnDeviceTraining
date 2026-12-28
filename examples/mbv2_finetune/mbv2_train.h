#ifndef MBV2_TRAIN_H
#define MBV2_TRAIN_H

#include "mbv2_model.h"
#include "mbv2_run.h"

/*! The fine-tuning run, the C side of train_pytorch.py: trainingRun over the pre-shuffled file of
 *  each epoch, with the upstream warm-up + cosine LR stepped per update. Writes
 *  <outDir>/c.json (the log schema of examples/_shared/log_schema.py) and, with stepTrace,
 *  <outDir>/step_losses.npy (float32, one batch-mean loss per update).
 *
 *  Divergence: the float32 arm finishes the epoch whose loss turned non-finite and records the run
 *  as diverged (final.diverged 1, exit 0). A quantized arm exits 1 on a non-finite gradient; c.json
 *  stays cut off.
 *
 *  With cfg->mem the run is one epoch of 4 updates, on the first 4 batches of epoch 0's file,
 *  measured without the monitor evaluation that follows it. It scores no test split and adds the
 *  "memory" block to c.json (mbv2_mem.h).
 *
 *  cfg must come from a training-mode mbv2ReadConfig; test is the full test split of dataDir and
 *  is cut to the rows the per-epoch monitor scores; testBytes is its heap size, a memProfileMark
 *  right after the load. Frees its optimizer before it returns; mm keeps the trained
 *  parameters until mbv2Free. */
void mbv2Train(mbv2Model_t *mm, const runConfig_t *cfg, evalSplit_t *test, size_t testBytes,
               const char *dataDir);

#endif /* MBV2_TRAIN_H */
