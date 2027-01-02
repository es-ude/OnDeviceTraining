#ifndef MBV2_MEM_H
#define MBV2_MEM_H

#include <stddef.h>
#include <stdio.h>

#include "Optimizer.h"
#include "RematScheduler.h"
#include "mbv2_model.h"

/* The memory report of an MBV2_MEM=1 run. All fields are bytes except rssPeakKb. The log keys are
 * MemoryLog's in examples/_shared/log_schema.py. */
typedef struct mbv2MemReport {
    /* Analytic: what the model, the optimizer and the training call's plan need. params and bias
     * cover every layer, frozen ones included, with their scales and exponents. */
    size_t params; /* weights */
    size_t bias;
    size_t grads;
    size_t optState;     /* the momentum buffers */
    size_t io;           /* one sample as the first conv reads it, plus its FLOAT32 label */
    rematReport_t remat; /* LIVENESS, the plan the run uses */
    rematReport_t storeAll;
    /* The arena's share of io: a quantized arm's packed input wire holds the sample too. The bytes
     * by which the arena's peak would drop without that wire; 0 where the peak lies elsewhere. The
     * wire's exponents or scales are in the wire metadata, not here. */
    size_t ioArenaOverlap;

    /* Measured. */
    size_t dataset;     /* the monitor rows and the train epoch, live during the run */
    size_t loaderIndex; /* the loaders' index arrays, 8 bytes per row */
    size_t heapPeak;    /* of the training steps; loading and evaluation are left out */
    /* The packing buffer of the head's FLOAT32 matmul, part of heapPeak: the largest one of a
     * training step, and only 64-bit hosts reserve it. 0 in a build without it. */
    size_t hostPack;
    /* Call frames and what the meter's thread needs by itself. A training call takes its kernel
     * temporaries from the scratch region instead. The optimizer step has no such region: it
     * updates a SYM or BFP parameter chunk by chunk on a fixed stack, but stages a SYM_INT32 conv
     * bias (sym8, asym8a) and its new values as float copies on the stack, so in those arms the
     * step's share of this peak grows with the largest trained conv bias. */
    size_t stackPeak;
    size_t stackRegion;
    size_t rssPeakKb; /* of the whole process, the painted stack region included */
} mbv2MemReport_t;

/*! Fills params, bias, grads, optState and io. Call before freeOptim. */
void mbv2MemSizes(mbv2MemReport_t *r, const mbv2Model_t *mm, const optimizer_t *sgd, size_t inputHW,
                  size_t classes);

/*! Fills remat and ioArenaOverlap from the LIVENESS scheduler the run used. */
void mbv2MemPlan(mbv2MemReport_t *r, const mbv2Model_t *mm, const rematScheduler_t *remat);

/*! Runs fn(arg) on a painted stack and fills heapPeak, stackPeak, stackRegion and rssPeakKb. The
 *  heap peak is the highest level while fn runs, whatever the program held before. fn must free
 *  everything it reserves and nothing it did not. Afterwards the heap counter no longer knows the
 *  older blocks, so take every memProfileMark before this. ODT_MEM_PROFILE builds only. */
void mbv2MemMeasure(mbv2MemReport_t *r, void (*fn)(void *), void *arg);

/*! Measures hostPack on the head's forward and input-gradient products. Restarts the heap counters,
 * so call it after mbv2MemMeasure. */
void mbv2MemHostPack(mbv2MemReport_t *r, const mbv2Model_t *mm);

/*! The "memory" object of the log, and the same figures on stdout. */
void mbv2MemWrite(const mbv2MemReport_t *r, FILE *log);

#endif /* MBV2_MEM_H */
