#ifndef ODT_LAYER_EXEC_H
#define ODT_LAYER_EXEC_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "RNG.h"

typedef struct odtScratch odtScratch_t;

/* What a layer or loss call receives besides its tensors: the layer key and the scratch region.
 * The callee folds its own phase from the key, so a backward can reach its forward's key when it
 * replays a forward draw. A NULL context means the caller supplies no randomness and no region.
 * Read during the call only.
 *
 * keyless: zero-init false, so a {.key = k} literal stays keyed. A keyless context carries only a
 * scratch region: every key and stream accessor returns NULL for it, as for a NULL context.
 * scratch: where the call's transient buffers live (released before it returns); NULL keeps them
 * on the stack. */
typedef struct layerExec {
    rngKey_t key;
    bool keyless;
    odtScratch_t *scratch;
} layerExec_t;

/* NULL iff exec is NULL or keyless; otherwise *storage = rngFold(exec->key, phaseTag, 0) and the
 * result is storage. The caller owns storage (a stack rngKey_t), so a key pointer it hands on
 * never dangles. */
const rngKey_t *layerExecPhaseKey(const layerExec_t *exec, uint32_t phaseTag, rngKey_t *storage);

/* The key of the layer's opIndex-th funnel op in phase phaseTag, for
 * opBind_t.key: NULL iff layerExecPhaseKey is; otherwise *storage =
 * rngFold(rngFold(exec->key, phaseTag, 0), RNG_TAG_OP, opIndex) and the
 * result is storage. opIndex is the layer's OP(k) constant. */
const rngKey_t *layerExecOpKey(const layerExec_t *exec, uint32_t phaseTag, uint32_t opIndex,
                               rngKey_t *storage);

/* The stream of one draw site that does not go through the funnel (a Dropout
 * mask, a requantizing convert, a loss gradient): NULL iff layerExecPhaseKey is;
 * otherwise *storage = rngOpen(rngFold(rngFold(exec->key, phaseTag, 0),
 * purposeTag, 0)) and the result is storage. Open it once per call, before
 * the loop that draws from it. */
rngStream_t *layerExecPurposeStream(const layerExec_t *exec, uint32_t phaseTag, uint32_t purposeTag,
                                    rngStream_t *storage);

/* The context of model index layerIndex (the loss is index n) in the call keyed callKey, with
 * the call's region scratch: NULL iff callKey and scratch are both NULL. Otherwise it writes all
 * of *storage and returns storage: key = rngFold(*callKey, RNG_TAG_LAYER, layerIndex), or keyless
 * when callKey is NULL. An index above UINT32_MAX stops the program with a named error. */
const layerExec_t *layerExecForLayer(const rngKey_t *callKey, size_t layerIndex,
                                     odtScratch_t *scratch, layerExec_t *storage);

/* The context a walk runs under when it is measured: keyed with rngKeyFromSeed(0), region s
 * (a region in the measure state). Writes all of *storage and returns storage. Key derivation is
 * pure, so a walk that derives op keys or opens a stream under it draws nothing. */
const layerExec_t *layerExecForMeasure(odtScratch_t *s, layerExec_t *storage);

/* The region of a layer or loss call, NULL for a NULL context. */
odtScratch_t *layerExecScratch(const layerExec_t *exec);

#endif
