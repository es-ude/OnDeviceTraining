#define SOURCE_FILE "mbv2_finetune_mem"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "GemmFloat32.h"
#include "Layer.h"
#include "LayerConfigAccess.h"
#include "MemProfile.h"
#include "RematPlan.h"
#include "StorageApi.h"
#include "Tensor.h"
#include "mbv2_mem.h"

#define STACK_REGION ((size_t)256 << 20)

/* ---- analytic ------------------------------------------------------------------------------- */

/* Values plus the scales, zero points or exponents that go with them. */
static size_t storedBytes(quantization_t *q, size_t elements) {
    size_t side = 0;
    switch (q->type) {
    case FLOAT32:
        break;
    case SYM_INT32:
        side = sizeof(odtScale_t);
        break;
    case SYM:
        side = ((const symQConfig_t *)q->qConfig)->numGroups * sizeof(odtScale_t);
        break;
    case ASYM:
        side = ((const asymQConfig_t *)q->qConfig)->numGroups *
               (sizeof(odtScale_t) + sizeof(uint16_t));
        break;
    case BFP:
        side = ((const bfpQConfig_t *)q->qConfig)->numGroups;
        break;
    default:
        fprintf(stderr, "ERROR: the memory report has no size rule for dtype %d\n", (int)q->type);
        exit(1);
    }
    return calcNumberOfBytesForData(q, elements) + side;
}

static size_t tensorStoredBytes(tensor_t *t) {
    return storedBytes(t->quantization, calcNumberOfElementsByTensor(t));
}

void mbv2MemSizes(mbv2MemReport_t *r, const mbv2Model_t *mm, const optimizer_t *sgd, size_t inputHW,
                  size_t classes) {
    r->params = r->bias = r->grads = r->optState = 0;
    /* The layers, not the optimizer's list: that one holds no frozen parameter. */
    for (size_t j = 0; j < mm->m.numLayers; ++j) {
        parameter_t *w;
        parameter_t *b;
        if (layerParameters(mm->m.layers[j], &w, &b)) {
            r->params += tensorStoredBytes(w->param);
            r->bias += tensorStoredBytes(b->param);
        }
    }
    for (size_t i = 0; i < sgd->sizeStates; ++i) {
        r->grads += tensorStoredBytes(sgd->parameter[i]->grad);
        const states_t *s = sgd->states[i];
        for (size_t k = 0; k < s->statesPerParameter; ++k) {
            r->optState += tensorStoredBytes(s->stateBuffers[k]);
        }
    }
    quantization_t f32 = {.type = FLOAT32};
    layer_t *first = mm->m.layers[0];
    quantization_t *inputQ = first->type == QUANTIZATION ? layerOutputQ(first) : &f32;
    r->io = storedBytes(inputQ, 3 * inputHW * inputHW) + storedBytes(&f32, classes);
}

/* The highest level of live wires over the training call, wire `skip` left out. */
static size_t livePeakWithout(const rematScheduler_t *remat, uint16_t skip) {
    const rematProgram_t *p = rematPlanProgram(remat->plan, REMAT_MODE_TRAIN);
    size_t peak = 0;
    for (size_t step = 0; step < p->numSteps; ++step) {
        size_t live = 0;
        for (size_t i = 0; i < p->numRanges; ++i) {
            const rematRange_t *range = &p->ranges[i];
            if (range->wire != skip && range->begin <= step && step <= range->end) {
                live += rematWireBytes(remat->wires, range->wire);
            }
        }
        peak = live > peak ? live : peak;
    }
    return peak;
}

void mbv2MemPlan(mbv2MemReport_t *r, const mbv2Model_t *mm, const rematScheduler_t *remat) {
    rematSchedulerReport(remat, &r->remat);
    r->ioArenaOverlap = 0;
    if (mm->m.layers[0]->type == QUANTIZATION) {
        const uint16_t packedInput = rematActId(remat->wires, 1);
        r->ioArenaOverlap = r->remat.peakLiveBytes - livePeakWithout(remat, packedInput);
    }
}

/* ---- measured ------------------------------------------------------------------------------- */

void mbv2MemMeasure(mbv2MemReport_t *r, void (*fn)(void *), void *arg) {
    /* The profiler's peak covers the whole program, loading the data and the weights included.
     * Counting from zero here makes the peak cover the training steps only. */
    const size_t liveBefore = memProfileMark();
    memProfileReset();
    r->stackRegion = STACK_REGION;
    r->stackPeak = measurePeakStackBytes(fn, arg, STACK_REGION);
    if (memProfileCurrentBytes() != 0) {
        fprintf(stderr, "ERROR: the measured run left the heap unbalanced, its peak is unusable\n");
        exit(1);
    }
    r->heapPeak = liveBefore + memProfilePeakBytes();
    r->rssPeakKb = memProfileRssPeakKb();
}

void mbv2MemHostPack(mbv2MemReport_t *r, const mbv2Model_t *mm) {
    const tensor_t *head = NULL; /* the last layer's weights, FLOAT32 [classes, features] */
    for (size_t j = 0; j < mm->m.numLayers; ++j) {
        parameter_t *w;
        parameter_t *b;
        if (layerParameters(mm->m.layers[j], &w, &b)) {
            head = w->param;
        }
    }
    const size_t classes = head->shape->dimensions[0];
    const size_t features = head->shape->dimensions[1];
    const float *weights = (const float *)head->data;
    /* Reset before `out` exists, so its free leaves the counter at 0 instead of wrapping it. */
    memProfileReset();
    const size_t outBytes = (classes + features) * sizeof(float);
    float *out = reserveMemory(outBytes);
    /* One row of weights stands in for the features and the logit gradients: only the sizes
     * matter. Which product packs more depends on the host's cache blocks. */
    const gemmOperand_t row = {.data = weights, .ld = features, .transposed = false};
    gemmOperand_t w = {.data = weights, .ld = features, .transposed = true};
    gemmFloat32(row, w, out, classes, 1, classes, features, NULL); /* forward */
    w.transposed = false;
    gemmFloat32(row, w, out, features, 1, features, classes, NULL); /* input gradient */
    /* `out` is live throughout, so the peak holds it once on top of the packing. */
    r->hostPack = memProfilePeakBytes() - outBytes;
    freeReservedMemory(out);
}

/* ---- log ------------------------------------------------------------------------------------ */

void mbv2MemWrite(const mbv2MemReport_t *r, FILE *log) {
    const size_t trainHeapPeak = r->heapPeak - r->dataset - r->loaderIndex;
    /* The scratch region is a heap block of its own next to the arena: trainHeapPeak holds it
     * already, so it is a line of mcuTotal and not added to ramTotal. */
    const size_t mcuTotal = r->params + r->bias + r->grads + r->optState + r->remat.arenaBytes +
                            r->remat.scratchBytes + r->remat.metadataBytes + r->io;
    const size_t ramTotal = trainHeapPeak + r->io + r->stackPeak;
    const long gap = (long)trainHeapPeak - (long)mcuTotal;
    fprintf(log,
            "{\"params_b\": %zu, \"bias_b\": %zu, \"grads_b\": %zu, \"optstate_b\": %zu, "
            "\"arena_b\": %zu, \"scratch_b\": %zu, \"wire_metadata_b\": %zu, \"io_b\": %zu, "
            "\"mcu_total_b\": %zu, "
            "\"wires_peak_b\": %zu, \"activations_peak_b\": %zu, "
            "\"store_all_arena_b\": %zu, \"store_all_wires_peak_b\": %zu, "
            "\"store_all_activations_peak_b\": %zu, \"store_all_scratch_b\": %zu, "
            "\"dataset_b\": %zu, \"loader_index_b\": %zu, \"heap_peak_b\": %zu, "
            "\"train_heap_peak_b\": %zu, \"stack_peak_b\": %zu, \"stack_region_b\": %zu, "
            "\"io_arena_overlap_b\": %zu, \"host_pack_b\": %zu, "
            "\"rss_peak_kb\": %zu, \"reconciliation_gap_b\": %ld, \"ram_total_b\": %zu}",
            r->params, r->bias, r->grads, r->optState, r->remat.arenaBytes, r->remat.scratchBytes,
            r->remat.metadataBytes, r->io, mcuTotal, r->remat.peakLiveBytes,
            r->remat.activationsPeakBytes, r->storeAll.arenaBytes, r->storeAll.peakLiveBytes,
            r->storeAll.activationsPeakBytes, r->storeAll.scratchBytes, r->dataset, r->loaderIndex,
            r->heapPeak, trainHeapPeak, r->stackPeak, r->stackRegion, r->ioArenaOverlap,
            r->hostPack, r->rssPeakKb, gap, ramTotal);
    printf("MEMORY ram_total_b=%zu train_heap_peak_b=%zu io_b=%zu stack_peak_b=%zu "
           "mcu_total_b=%zu reconciliation_gap_b=%ld io_arena_overlap_b=%zu host_pack_b=%zu\n",
           ramTotal, trainHeapPeak, r->io, r->stackPeak, mcuTotal, gap, r->ioArenaOverlap,
           r->hostPack);
}
