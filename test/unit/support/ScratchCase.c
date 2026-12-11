#define SOURCE_FILE "SCRATCH_CASE"

#include <stdio.h>
#include <string.h>

#include "OpTable.h"
#include "QuantizationApi.h"
#include "RNG.h"
#include "Scratch.h"
#include "ScratchCase.h"
#include "StorageApi.h"
#include "TensorApi.h"
#include "unity.h"

const scArm_t SC_ARMS[SC_ARM_COUNT] = {
    {.name = "F32", .arith = ARITH_FLOAT32, .wire = FLOAT32, .param = FLOAT32, .grad = FLOAT32},
    {.name = "SYM32@8g",
     .arith = ARITH_SYM_INT32,
     .wire = SYM_INT32,
     .param = SYM,
     .grad = FLOAT32,
     .groupedWeight = true},
    {.name = "SYM8P", .arith = ARITH_SYM_INT32, .wire = SYM, .param = SYM, .grad = SYM},
    {.name = "ASYM8", .arith = ARITH_SYM_INT32, .wire = ASYM, .param = ASYM, .grad = FLOAT32},
    {.name = "FQ-SYM8P", .arith = ARITH_FLOAT32, .wire = SYM, .param = SYM, .grad = FLOAT32},
    {.name = "BFP-m8g16", .arith = ARITH_BFP, .wire = BFP, .param = BFP, .grad = BFP},
};

const bool SC_BOOLS[2] = {false, true};

#define SC_BITS 8u
#define SC_BIAS_BITS 16u
#define SC_BFP_GROUP 16u

/* ---- building blocks ---- */

const scArm_t *scArmNamed(const char *name) {
    for (size_t a = 0; a < SC_ARM_COUNT; a++) {
        if (strcmp(SC_ARMS[a].name, name) == 0) {
            return &SC_ARMS[a];
        }
    }
    TEST_FAIL_MESSAGE(name);
    return NULL;
}

size_t scGroupsOf(const scratchCase_t *c) {
    return c->groups == SC_DEPTHWISE ? c->channelsIn : c->groups;
}

quantization_t *scWireQ(const scArm_t *arm, size_t n) {
    switch (arm->wire) {
    case FLOAT32:
        return quantizationInitFloat();
    case SYM_INT32:
        return quantizationInitSymInt32WithBits(HALF_AWAY, SC_BITS);
    case SYM:
        return quantizationInitSym(SC_BITS, HALF_AWAY);
    case ASYM:
        return quantizationInitAsym(SC_BITS, HALF_AWAY);
    case BFP:
        if (n % SC_BFP_GROUP == 0 && n / SC_BFP_GROUP > 1) {
            return quantizationInitBfpGrouped(SC_BITS, 8, HALF_AWAY, n / SC_BFP_GROUP,
                                              SC_BFP_GROUP);
        }
        return quantizationInitBfp(SC_BITS, 8, HALF_AWAY);
    default:
        TEST_FAIL_MESSAGE("scWireQ: no wire template for this dtype");
        return NULL;
    }
}

quantization_t *scWeightQ(const scArm_t *arm, size_t rows, size_t n) {
    bool grouped = rows > 1 && (arm->groupedWeight || arm->param == BFP);
    switch (arm->param) {
    case FLOAT32:
        return quantizationInitFloat();
    case SYM:
        return grouped ? quantizationInitSymGrouped(SC_BITS, HALF_AWAY, rows, n / rows)
                       : quantizationInitSym(SC_BITS, HALF_AWAY);
    case ASYM:
        return quantizationInitAsym(SC_BITS, HALF_AWAY);
    case BFP:
        return grouped ? quantizationInitBfpGrouped(SC_BITS, 8, HALF_AWAY, rows, n / rows)
                       : quantizationInitBfp(SC_BITS, 8, HALF_AWAY);
    default:
        TEST_FAIL_MESSAGE("scWeightQ: no weight template for this dtype");
        return NULL;
    }
}

quantization_t *scBiasQ(const scArm_t *arm) {
    switch (arm->arith) {
    case ARITH_SYM_INT32:
        return quantizationInitSymInt32WithBits(HALF_AWAY, SC_BIAS_BITS);
    case ARITH_BFP:
        return quantizationInitBfp(SC_BIAS_BITS, 8, HALF_AWAY);
    default:
        return arm->param == SYM ? quantizationInitSym(SC_BITS, HALF_AWAY)
                                 : quantizationInitFloat();
    }
}

quantization_t *scGradQ(const scArm_t *arm) {
    switch (arm->grad) {
    case SYM:
        return quantizationInitSym(SC_BITS, HALF_AWAY);
    case BFP:
        return quantizationInitBfp(SC_BITS, 8, HALF_AWAY);
    default:
        return NULL;
    }
}

tensor_t *scTensor(const size_t *dims, size_t rank, quantization_t *q, uint32_t seed) {
    tensor_t *t = initTensor(buildOwnedShape(dims, rank), quantizationInitFloat(), NULL);
    size_t n = calcNumberOfElementsByTensor(t);
    float *v = (float *)t->data;
    uint32_t r = seed * 2654435761u + 1u;
    for (size_t i = 0; i < n; i++) {
        r = r * 1664525u + 1013904223u;
        v[i] = seed == 0 ? 0.0f : (float)((int32_t)(r >> 24) - 128) / 64.0f;
    }
    if (q->type != FLOAT32) {
        requantizeTensorInPlace(t, q);
    }
    return t;
}

void scLayerQuant(const scArm_t *arm, layerQuant_t *lq) {
    quantization_t *wire = scWireQ(arm, 1);
    *lq = (layerQuant_t){
        .forwardMath = {arm->arith, HALF_AWAY},
        .weightGradMath = {arm->arith, HALF_AWAY},
        .biasGradMath = {arm->arith, HALF_AWAY},
        .propLossMath = {arm->arith, HALF_AWAY},
        .outputQ = wire,
        .propLossQ = wire,
        .weightStorage = quantizationInitFloat(),
        .biasStorage = quantizationInitFloat(),
        .weightGradStorage = scGradQ(arm),
        .biasGradStorage = scGradQ(arm),
        .weightGradAccMode = OUT_ACC_DYNAMIC_RESCALE,
        .biasGradAccMode =
            arm->arith == ARITH_SYM_INT32 ? OUT_ACC_FIXED_SCALE : OUT_ACC_DYNAMIC_RESCALE,
    };
}

void scLayerQuantFree(layerQuant_t *lq) {
    freeQuantization(lq->outputQ);
    freeQuantization(lq->weightStorage);
    freeQuantization(lq->biasStorage);
    if (lq->weightGradStorage != NULL) {
        freeQuantization(lq->weightGradStorage);
        freeQuantization(lq->biasGradStorage);
    }
}

void scRequantize(tensor_t *t, quantization_t *q) {
    if (q->type != FLOAT32) {
        requantizeTensorInPlace(t, q);
    }
    freeQuantization(q);
}

tensor_t *scWire(const scArm_t *arm, const size_t *dims, size_t rank, uint32_t seed) {
    size_t n = 1;
    for (size_t d = 0; d < rank; d++) {
        n *= dims[d];
    }
    quantization_t *q = scWireQ(arm, n);
    tensor_t *t = scTensor(dims, rank, q, seed);
    freeQuantization(q);
    return t;
}

size_t scOutDims(layer_t *layer, tensor_t *x, size_t *dims) {
    size_t order[8];
    shape_t out = {.dimensions = dims, .orderOfDimensions = order};
    const shape_t *in = x->shape;
    opFunctions[layer->type].shape(layer, &in, 1, &out);
    return out.numberOfDimensions;
}

static bool seenBefore(tensor_t *const *list, size_t n, const tensor_t *t) {
    for (size_t i = 0; i < n; i++) {
        if (list[i] == t) {
            return true;
        }
    }
    return false;
}

void scFloatWire(scFixture_t *f, tensor_t *t, uint32_t seed) {
    quantization_t *q = quantizationInitFloat();
    tensor_t *w = scTensor(t->shape->dimensions, t->shape->numberOfDimensions, q, seed);
    freeQuantization(q);
    tensor_t **slots[] = {&f->in[0], &f->in[1], &f->out, &f->dy, &f->dx[0], &f->dx[1]};
    for (size_t i = 0; i < sizeof slots / sizeof slots[0]; i++) {
        if (*slots[i] == t) {
            *slots[i] = w;
        }
    }
    for (size_t i = 0; i < f->nWatch; i++) {
        if (f->watch[i] == t) {
            f->watch[i] = w;
        }
    }
    freeTensor(t);
}

void scFreeWires(scFixture_t *f) {
    tensor_t *all[] = {f->in[0], f->in[1], f->out, f->dy, f->dx[0], f->dx[1]};
    enum { N = sizeof all / sizeof all[0] };
    for (size_t i = 0; i < N; i++) {
        if (all[i] != NULL && !seenBefore(all, i, all[i])) {
            freeTensor(all[i]);
        }
    }
    for (size_t i = 0; i < 2; i++) {
        if (f->keep[i] != NULL) {
            freeQuantization(f->keep[i]);
        }
    }
}

void scWatch(scFixture_t *f, tensor_t *t) {
    if (t == NULL || seenBefore(f->watch, f->nWatch, t)) {
        return;
    }
    TEST_ASSERT_TRUE_MESSAGE(f->nWatch < SC_MAX_TENSORS, "scWatch: watch list full");
    f->watch[f->nWatch++] = t;
}

void scWatchState(scFixture_t *f, const void *bytes, size_t n, const char *name) {
    TEST_ASSERT_TRUE_MESSAGE(f->nState < SC_MAX_STATE, "scWatchState: state list full");
    f->state[f->nState++] = (scState_t){.bytes = bytes, .n = n, .name = name};
}

const rngKey_t *scInitKey(void) {
    static rngKey_t key;
    key = rngFold(rngKeyFromSeed(0x5ca7u), RNG_TAG_INIT, 0u);
    return &key;
}

/* ---- snapshots ---- */

typedef struct blob {
    uint8_t *bytes;
    size_t len, cap;
} blob_t;

/* Grows by reserve, copy, release (StorageApi cannot resize). Every blob is freed before checkCase
 * reads the live byte count, so the snapshots do not count as a leak. */
static void blobPut(blob_t *b, const void *p, size_t n) {
    if (b->len + n > b->cap) {
        b->cap = (b->len + n) * 2u + 64u;
        uint8_t *grown = reserveMemory(b->cap);
        if (b->len > 0) {
            memcpy(grown, b->bytes, b->len);
        }
        freeReservedMemory(b->bytes);
        b->bytes = grown;
    }
    if (n > 0) {
        memcpy(b->bytes + b->len, p, n);
    }
    b->len += n;
}

/* The values a tensor holds: its data and the grid of its qConfig, field by field (struct
 * padding is not part of a value). */
static void blobTensor(blob_t *b, tensor_t *t) {
    quantization_t *q = t->quantization;
    size_t n = calcNumberOfElementsByTensor(t);
    blobPut(b, &q->type, sizeof q->type);
    blobPut(b, t->data, calcNumberOfBytesForData(q, n));
    switch (q->type) {
    case SYM_INT32: {
        const symInt32QConfig_t *qc = q->qConfig;
        blobPut(b, &qc->scale, sizeof qc->scale);
        blobPut(b, &qc->qMaxBits, sizeof qc->qMaxBits);
        break;
    }
    case SYM: {
        const symQConfig_t *qc = q->qConfig;
        blobPut(b, qc->scales, qc->numGroups * sizeof qc->scales[0]);
        break;
    }
    case ASYM: {
        const asymQConfig_t *qc = q->qConfig;
        blobPut(b, qc->scales, qc->numGroups * sizeof qc->scales[0]);
        blobPut(b, qc->zeroPoints, qc->numGroups * sizeof qc->zeroPoints[0]);
        break;
    }
    case BFP: {
        const bfpQConfig_t *qc = q->qConfig;
        blobPut(b, qc->exponents, qc->numGroups);
        break;
    }
    default:
        break;
    }
}

static blob_t snapshot(const scFixture_t *f) {
    blob_t b = {0};
    for (size_t i = 0; i < f->nWatch; i++) {
        blobTensor(&b, f->watch[i]);
    }
    for (size_t i = 0; i < f->nState; i++) {
        blobPut(&b, f->state[i].bytes, f->state[i].n);
    }
    return b;
}

/* The first state entry whose bytes differ from the snapshot before, or NULL. */
static const char *changedState(const scFixture_t *f, const blob_t *before) {
    size_t off = before->len;
    for (size_t i = f->nState; i-- > 0;) {
        off -= f->state[i].n;
    }
    for (size_t i = 0; i < f->nState; i++) {
        if (memcmp(before->bytes + off, f->state[i].bytes, f->state[i].n) != 0) {
            return f->state[i].name;
        }
        off += f->state[i].n;
    }
    return NULL;
}

static bool blobEqual(const blob_t *a, const blob_t *b) {
    return a->len == b->len && (a->len == 0 || memcmp(a->bytes, b->bytes, a->len) == 0);
}

/* ---- the case ---- */

typedef enum { LEG_FORWARD, LEG_BACKWARD } leg_t;

static size_t legBytes(scFixture_t *f, leg_t leg) {
    if (leg == LEG_FORWARD) {
        return f->forwardBytes != NULL ? f->forwardBytes(f)
                                       : opForwardScratchBytes(f->layer, f->in, f->k, f->out);
    }
    return f->backwardBytes != NULL
               ? f->backwardBytes(f)
               : opBackwardScratchBytes(f->layer, f->in, f->k, f->dy, f->dx, f->dxMode);
}

static void legRun(scFixture_t *f, leg_t leg, const layerExec_t *exec) {
    if (leg == LEG_FORWARD) {
        if (f->forward != NULL) {
            f->forward(f, exec);
        } else {
            opFunctions[f->layer->type].forward(f->layer, f->in, f->k, f->out, exec);
        }
        return;
    }
    if (f->backward != NULL) {
        f->backward(f, exec);
    } else {
        opFunctions[f->layer->type].backward(f->layer, f->in, f->k, f->dy, f->dx, f->dxMode, exec);
    }
}

static rngKey_t caseKey(void) {
    return rngKeyFromSeed(0x5c4a7c4u);
}

static bool fail(const char *family, leg_t leg, const scratchCase_t *c, char *msg, size_t n,
                 const char *what) {
    char d[256];
    scratchCaseDescribe(c, d, sizeof d);
    snprintf(msg, n, "%s %s %s: %s", family, leg == LEG_FORWARD ? "fwd" : "bwd", d, what);
    return false;
}

/* What a step between the snapshot before and now changed: a state entry's name, "a tensor", or
 * NULL. Frees before. */
static const char *canaryChange(const scFixture_t *f, blob_t *before) {
    blob_t after = snapshot(f);
    const char *state = changedState(f, before);
    bool untouched = blobEqual(before, &after);
    freeReservedMemory(before->bytes);
    freeReservedMemory(after.bytes);
    if (state != NULL) {
        return state;
    }
    return untouched ? NULL : "a tensor";
}

/* The row's bit for this leg; 0 for a layer-less fixture. */
static uint8_t rowMeasureBit(const scFixture_t *f, leg_t leg) {
    if (f->layer == NULL) {
        return 0;
    }
    return opFunctions[f->layer->type].measurable &
           (leg == LEG_FORWARD ? OP_MEASURE_FORWARD : OP_MEASURE_BACKWARD);
}

/* The leg runs the op row, not a hook, so its measured size is the planned one. */
static bool legUsesRow(const scFixture_t *f, leg_t leg) {
    return leg == LEG_FORWARD ? f->forwardBytes == NULL && f->forward == NULL
                              : f->backwardBytes == NULL && f->backward == NULL;
}

static size_t legMeasured(scFixture_t *f, leg_t leg) {
    if (leg == LEG_FORWARD) {
        return opForwardScratchBytesMeasured(f->layer, f->in, f->k, f->out);
    }
    return opBackwardScratchBytesMeasured(f->layer, f->in, f->k, f->dy, f->dx, f->dxMode);
}

/* The legs of a case whose row bit is set, and those the measure leg sized. */
typedef struct scLegs {
    size_t measurable, measured;
} scLegs_t;

/* Sizes one leg twice and checks that sizing is repeatable and touched nothing. A measurable leg
 * on the op row is then sized by running its walk on a measuring region, which must give the
 * planned size and touch nothing; it runs before the real call, so a write the call would repeat
 * still shows. Last, the leg runs over a backed region of 2 * planned + 4096 B and the recorded
 * peak is checked. */
static bool checkLeg(const scFamily_t *fam, const scratchCase_t *c, scFixture_t *f, leg_t leg,
                     char *msg, size_t n, scLegs_t *legs) {
    char what[160];
    blob_t before = snapshot(f);
    size_t planned = legBytes(f, leg);
    size_t again = legBytes(f, leg);
    const char *changed = canaryChange(f, &before);
    if (planned != again) {
        snprintf(what, sizeof what, "planned=%zu then %zu: sizing is not repeatable", planned,
                 again);
        return fail(fam->name, leg, c, msg, n, what);
    }
    if (changed != NULL) {
        snprintf(what, sizeof what, "sizing changed %s (canary)", changed);
        return fail(fam->name, leg, c, msg, n, what);
    }

    if (rowMeasureBit(f, leg) != 0) {
        legs->measurable++;
    }
    if (rowMeasureBit(f, leg) != 0 && legUsesRow(f, leg)) {
        before = snapshot(f);
        size_t measured = legMeasured(f, leg);
        changed = canaryChange(f, &before);
        if (changed != NULL) {
            snprintf(what, sizeof what, "measuring changed %s (canary)", changed);
            return fail(fam->name, leg, c, msg, n, what);
        }
        if (measured != planned) {
            snprintf(what, sizeof what, "planned=%zu measured=%zu", planned, measured);
            return fail(fam->name, leg, c, msg, n, what);
        }
        legs->measured++;
    }

    size_t cap = 2u * planned + 4096u;
    uint8_t *base = reserveMemory(cap);
    odtScratch_t s;
    odtScratchInit(&s, base, cap);
    const layerExec_t exec = {.key = caseKey(), .scratch = &s};
    legRun(f, leg, &exec);
    odtScratchDeinit(&s);
    freeReservedMemory(base);
    if (s.peak != planned || s.top != 0) {
        snprintf(what, sizeof what, "planned=%zu recorded=%zu top=%zu", planned, s.peak, s.top);
        return fail(fam->name, leg, c, msg, n, what);
    }
    return true;
}

static bool checkCase(const scFamily_t *fam, const scratchCase_t *c, char *msg, size_t n,
                      scLegs_t *legs) {
    size_t liveBefore = memProfileCurrentBytes();
    scFixture_t f = {0};
    fam->build(c, &f);
    bool ok = checkLeg(fam, c, &f, LEG_FORWARD, msg, n, legs);
    if (ok && c->train) {
        ok = checkLeg(fam, c, &f, LEG_BACKWARD, msg, n, legs);
    }
    if (ok) {
        scFixture_t twin = {0};
        fam->build(c, &twin);
        const layerExec_t exec = {.key = caseKey(), .scratch = NULL};
        legRun(&twin, LEG_FORWARD, &exec);
        if (c->train) {
            legRun(&twin, LEG_BACKWARD, &exec);
        }
        blob_t a = snapshot(&f);
        blob_t b = snapshot(&twin);
        if (!blobEqual(&a, &b)) {
            ok = fail(fam->name, c->train ? LEG_BACKWARD : LEG_FORWARD, c, msg, n,
                      "the run without a region wrote other bytes (twin)");
        }
        freeReservedMemory(a.bytes);
        freeReservedMemory(b.bytes);
        fam->release(&twin);
    }
    fam->release(&f);
    if (ok && memProfileCurrentBytes() != liveBefore) {
        ok = fail(fam->name, c->train ? LEG_BACKWARD : LEG_FORWARD, c, msg, n,
                  "the case leaks reserved memory");
    }
    return ok;
}

bool scratchCheckCase(const scFamily_t *fam, const scratchCase_t *c, char *msg, size_t n) {
    scLegs_t legs = {0};
    return checkCase(fam, c, msg, n, &legs);
}

void scratchCaseDescribe(const scratchCase_t *c, char *buf, size_t n) {
    snprintf(buf, n,
             "arm=%s B=%zu Cin=%zu Cout=%zu L=%zu H=%zu k=%zu s=%zu g=%zu pad=%d bias=%d "
             "frozen=%d dx=%d train=%d inPlace=%d rank=%zu heads=%zu slots=%d,%d dxMode=%d,%d",
             c->arm->name, c->batch, c->channelsIn, c->channelsOut, c->length, c->height, c->kernel,
             c->stride, scGroupsOf(c), (int)c->padding, c->bias, c->frozen, c->withDx, c->train,
             c->inPlace, c->rank, c->heads, (int)c->slotWire[0], (int)c->slotWire[1], c->dxMode[0],
             c->dxMode[1]);
}

void scratchPrintCount(const char *family, const scCount_t *n) {
    printf("%s: %zu cases (", family, n->total);
    for (size_t a = 0; a < SC_ARM_COUNT; a++) {
        printf("%s%s %zu", a > 0 ? ", " : "", SC_ARMS[a].name, n->perArm[a]);
    }
    printf("), %zu legs measured\n", n->measured);
}

/* ---- the cross product ---- */

typedef void (*axisSet_t)(scratchCase_t *c, const scratchAxes_t *ax, size_t i);

#define SC_AXIS_SET(field, values)                                                                 \
    static void set_##field(scratchCase_t *c, const scratchAxes_t *ax, size_t i) {                 \
        c->field = ax->values[i];                                                                  \
    }
SC_AXIS_SET(batch, batches)
SC_AXIS_SET(channelsIn, channelsIns)
SC_AXIS_SET(channelsOut, channelsOuts)
SC_AXIS_SET(length, lengths)
SC_AXIS_SET(height, heights)
SC_AXIS_SET(kernel, kernels)
SC_AXIS_SET(stride, strides)
SC_AXIS_SET(groups, groups)
SC_AXIS_SET(heads, heads)
SC_AXIS_SET(rank, ranks)
SC_AXIS_SET(outLength, outLengths)
SC_AXIS_SET(padding, paddings)
SC_AXIS_SET(arity, arities)
SC_AXIS_SET(bias, biases)
SC_AXIS_SET(frozen, frozens)
SC_AXIS_SET(withDx, withDxs)
SC_AXIS_SET(train, trains)
SC_AXIS_SET(inPlace, inPlaces)

static void set_arm(scratchCase_t *c, const scratchAxes_t *ax, size_t i) {
    c->arm = ax->nArms > 0 ? ax->arms[i] : &SC_ARMS[i];
}
static void set_slotWire(scratchCase_t *c, const scratchAxes_t *ax, size_t i) {
    c->slotWire[0] = ax->slotWires[i][0];
    c->slotWire[1] = ax->slotWires[i][1];
}
static void set_dxMode(scratchCase_t *c, const scratchAxes_t *ax, size_t i) {
    c->dxMode[0] = ax->dxModes[i][0];
    c->dxMode[1] = ax->dxModes[i][1];
}

typedef struct axis {
    size_t n;
    axisSet_t set;
} axis_t;

scCount_t scratchRunFamily(const scFamily_t *fam, const scratchAxes_t *ax) {
    const axis_t axes[] = {
        {ax->nArms > 0 ? ax->nArms : SC_ARM_COUNT, set_arm},
        {ax->nBatches, set_batch},
        {ax->nChannelsIns, set_channelsIn},
        {ax->nChannelsOuts, set_channelsOut},
        {ax->nLengths, set_length},
        {ax->nHeights, set_height},
        {ax->nKernels, set_kernel},
        {ax->nStrides, set_stride},
        {ax->nGroups, set_groups},
        {ax->nHeads, set_heads},
        {ax->nRanks, set_rank},
        {ax->nOutLengths, set_outLength},
        {ax->nPaddings, set_padding},
        {ax->nArities, set_arity},
        {ax->nSlotWires, set_slotWire},
        {ax->nDxModes, set_dxMode},
        {ax->nBiases, set_bias},
        {ax->nFrozens, set_frozen},
        {ax->nWithDxs, set_withDx},
        {ax->nTrains, set_train},
        {ax->nInPlaces, set_inPlace},
    };
    enum { NAXES = sizeof axes / sizeof axes[0] };
    size_t idx[NAXES] = {0};
    scCount_t count = {0};
    scLegs_t legs = {0};
    char msg[512];
    for (;;) {
        scratchCase_t c = {0};
        for (size_t a = 0; a < NAXES; a++) {
            if (axes[a].n > 0) {
                axes[a].set(&c, ax, idx[a]);
            }
        }
        if (fam->supports(&c)) {
            if (!checkCase(fam, &c, msg, sizeof msg, &legs)) {
                TEST_FAIL_MESSAGE(msg);
            }
            count.total++;
            count.perArm[c.arm - SC_ARMS]++;
        }
        size_t a = 0;
        while (a < NAXES) {
            if (axes[a].n > 0 && ++idx[a] < axes[a].n) {
                break;
            }
            idx[a] = 0;
            a++;
        }
        if (a == NAXES) {
            if (legs.measurable > 0 && legs.measured == 0) {
                snprintf(msg, sizeof msg, "%s: %zu measurable legs ran and none was measured",
                         fam->name, legs.measurable);
                TEST_FAIL_MESSAGE(msg);
            }
            count.measured = legs.measured;
            return count;
        }
    }
}
