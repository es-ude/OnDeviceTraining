#define SOURCE_FILE "UNIT_TEST_LAYER_SCRATCH_ADD"

#include <string.h>

#include "AddApi.h"
#include "AddLayer.h"
#include "QuantizationApi.h"
#include "ScratchCase.h"
#include "TensorApi.h"
#include "unity.h"

void setUp(void) {}
void tearDown(void) {}

/* A wire of dtype type, at the arm's widths for that dtype. */
static tensor_t *slotWire(qtype_t type, const size_t *dims, uint32_t seed) {
    const scArm_t *as = type == FLOAT32     ? scArmNamed("F32")
                        : type == SYM_INT32 ? scArmNamed("SYM32@8g")
                        : type == SYM       ? scArmNamed("SYM8P")
                        : type == ASYM      ? scArmNamed("ASYM8")
                                            : scArmNamed("BFP-m8g16");
    return scWire(as, dims, 2, seed);
}

static bool isSymFamily(qtype_t t) {
    return t == SYM_INT32 || t == SYM || t == ASYM;
}

/* ---- ADD ---- */

/* ARITH_BFP reads BFP slots only; otherwise a slot is FLOAT32 or of the SYM family. In place
 * (out = in[0], dx[0] = dy) needs slot 0 on the arm's wire. */
static bool addSupports(const scratchCase_t *c) {
    if (!c->train && (c->dxMode[0] != OP_MODE_WRITE || c->dxMode[1] != OP_MODE_WRITE)) {
        return false;
    }
    if (c->inPlace && c->slotWire[0] != c->arm->wire) {
        return false;
    }
    if (strcmp(c->arm->name, "FQ-SYM8P") == 0) {
        return false; /* SYM8P's wires under FLOAT32 math: the F32 arm's mixed slots cover it */
    }
    for (size_t i = 0; i < 2; i++) {
        bool bfp = c->slotWire[i] == BFP;
        if (bfp != (c->arm->arith == ARITH_BFP)) {
            return false;
        }
        if (!bfp && c->slotWire[i] != FLOAT32 && !isSymFamily(c->slotWire[i])) {
            return false;
        }
    }
    return true;
}

static void addBuild(const scratchCase_t *c, scFixture_t *f) {
    const arithmetic_t math = {c->arm->arith, HALF_AWAY};
    f->keep[0] = scWireQ(c->arm, 1);
    f->layer = addLayerInit(&(layerQuant_t){
        .forwardMath = math, .propLossMath = math, .outputQ = f->keep[0], .propLossQ = f->keep[0]});
    const size_t dims[2] = {c->batch, c->length};
    f->k = 2;
    f->in[0] = slotWire(c->slotWire[0], dims, 1u);
    f->in[1] = slotWire(c->slotWire[1], dims, 2u);
    f->out = c->inPlace ? f->in[0] : scWire(c->arm, dims, 2, 0u);
    f->dy = scWire(c->arm, dims, 2, 3u);
    for (size_t i = 0; i < 2; i++) {
        f->dxMode[i] = c->dxMode[i];
        f->dx[i] = c->inPlace && i == 0
                       ? f->dy
                       : slotWire(c->slotWire[i], dims, c->dxMode[i] == OP_MODE_ACC ? 4u + i : 0u);
        scWatch(f, f->in[i]);
        scWatch(f, f->dx[i]);
    }
    scWatch(f, f->out);
    scWatch(f, f->dy);
}

static void addRelease(scFixture_t *f) {
    scFreeWires(f);
    freeAddLayer(f->layer);
}

static const scFamily_t addFamily = {
    .name = "ADD", .supports = addSupports, .build = addBuild, .release = addRelease};

static const qtype_t SLOTS[][2] = {
    {FLOAT32, FLOAT32}, {FLOAT32, SYM},         {SYM, SYM},
    {SYM, ASYM},        {ASYM, ASYM},           {ASYM, FLOAT32},
    {SYM_INT32, SYM},   {SYM_INT32, SYM_INT32}, {BFP, BFP},
};
static const uint8_t MODES[][2] = {{OP_MODE_WRITE, OP_MODE_WRITE},
                                   {OP_MODE_WRITE, OP_MODE_ACC},
                                   {OP_MODE_ACC, OP_MODE_WRITE},
                                   {OP_MODE_ACC, OP_MODE_ACC}};

static void assertArmRuns(const scCount_t *n, const char *name) {
    TEST_ASSERT_TRUE_MESSAGE(n->perArm[scArmNamed(name) - SC_ARMS] > 0, name);
}

void testAddScratchFunctionsMatchRecordedPeak(void) {
    scratchAxes_t ax = {
        .batches = (const size_t[]){1, 3},
        .nBatches = 2,
        .lengths = (const size_t[]){7, 32},
        .nLengths = 2,
        .slotWires = SLOTS,
        .nSlotWires = sizeof SLOTS / sizeof SLOTS[0],
        .dxModes = MODES,
        .nDxModes = 4,
        .inPlaces = SC_BOOLS,
        .nInPlaces = 2,
        .trains = SC_BOOLS,
        .nTrains = 2,
    };
    scCount_t n = scratchRunFamily(&addFamily, &ax);
    scratchPrintCount("ADD", &n);
    TEST_ASSERT_TRUE(n.total >= 756);
    assertArmRuns(&n, "F32");
    assertArmRuns(&n, "SYM32@8g");
    assertArmRuns(&n, "SYM8P");
    assertArmRuns(&n, "ASYM8");
    assertArmRuns(&n, "BFP-m8g16");
}

/* Under ARITH_BFP a FLOAT32 dy stages onto a BFP dx's grid, or at propLossQ's widths into a
 * FLOAT32 dx, which adds the anchor's exponent bytes. The inputs stay BFP; slotWire[i] is dx[i]'s
 * dtype. */
static bool addFloatDySupports(const scratchCase_t *c) {
    return c->train && (c->slotWire[0] == BFP || c->slotWire[0] == FLOAT32) &&
           (c->slotWire[1] == BFP || c->slotWire[1] == FLOAT32);
}

static void addFloatDyBuild(const scratchCase_t *c, scFixture_t *f) {
    scratchCase_t bfpInputs = *c;
    bfpInputs.slotWire[0] = BFP;
    bfpInputs.slotWire[1] = BFP;
    addBuild(&bfpInputs, f);
    scFloatWire(f, f->dy, 3u);
    for (size_t i = 0; i < 2; i++) {
        if (c->slotWire[i] == FLOAT32) {
            scFloatWire(f, f->dx[i], c->dxMode[i] == OP_MODE_ACC ? 4u + i : 0u);
        }
    }
}

void testAddBfpSizesTheStageOfAFloat32Dy(void) {
    const scFamily_t family = {.name = "ADD+f32dy",
                               .supports = addFloatDySupports,
                               .build = addFloatDyBuild,
                               .release = addRelease};
    const scArm_t *const bfp[] = {scArmNamed("BFP-m8g16")};
    static const qtype_t DX_SLOTS[][2] = {{BFP, BFP}, {FLOAT32, FLOAT32}, {BFP, FLOAT32}};
    scratchAxes_t ax = {
        .arms = bfp,
        .nArms = 1,
        .batches = (const size_t[]){1, 3},
        .nBatches = 2,
        .lengths = (const size_t[]){7, 32},
        .nLengths = 2,
        .slotWires = DX_SLOTS,
        .nSlotWires = 3,
        .dxModes = MODES,
        .nDxModes = 4,
        .trains = (const bool[]){true},
        .nTrains = 1,
    };
    scCount_t n = scratchRunFamily(&family, &ax);
    TEST_ASSERT_EQUAL_size_t(48, n.total);
}

/* ---- addAccumulate: the target is the arm's wire, the source slotWire[0] ---- */

static bool accSupports(const scratchCase_t *c) {
    qtype_t target = c->arm->wire;
    qtype_t src = c->slotWire[0];
    if (strcmp(c->arm->name, "FQ-SYM8P") == 0) {
        return false; /* the SYM8P target again */
    }
    if (target == FLOAT32) {
        return true;
    }
    if (target == BFP) {
        return src == BFP || src == FLOAT32;
    }
    return src == FLOAT32 || isSymFamily(src);
}

static size_t accBytes(scFixture_t *f) {
    return addAccumulateScratchBytes(f->in[1], f->in[0]);
}

static void accRun(scFixture_t *f, const layerExec_t *exec) {
    addAccumulate(f->in[1], f->in[0], layerExecScratch(exec));
}

static void accBuild(const scratchCase_t *c, scFixture_t *f) {
    const size_t dims[2] = {c->batch, c->length};
    f->k = 2;
    f->in[0] = scWire(c->arm, dims, 2, 1u);
    f->in[1] = slotWire(c->slotWire[0], dims, 2u);
    f->forwardBytes = accBytes;
    f->forward = accRun;
    scWatch(f, f->in[0]);
    scWatch(f, f->in[1]);
}

static void accRelease(scFixture_t *f) {
    scFreeWires(f);
}

static const scFamily_t accFamily = {
    .name = "addAccumulate", .supports = accSupports, .build = accBuild, .release = accRelease};

void testAddAccumulateScratchFunctionMatchesRecordedPeak(void) {
    static const qtype_t SOURCES[][2] = {
        {FLOAT32, FLOAT32}, {SYM_INT32, FLOAT32}, {SYM, FLOAT32}, {ASYM, FLOAT32}, {BFP, FLOAT32}};
    scratchAxes_t ax = {
        .batches = (const size_t[]){1},
        .nBatches = 1,
        .lengths = (const size_t[]){7, 32},
        .nLengths = 2,
        .slotWires = SOURCES,
        .nSlotWires = 5,
    };
    scCount_t n = scratchRunFamily(&accFamily, &ax);
    scratchPrintCount("addAccumulate", &n);
    TEST_ASSERT_TRUE(n.total >= 34);
    assertArmRuns(&n, "F32");
    assertArmRuns(&n, "SYM8P");
    assertArmRuns(&n, "BFP-m8g16");
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(testAddScratchFunctionsMatchRecordedPeak);
    RUN_TEST(testAddBfpSizesTheStageOfAFloat32Dy);
    RUN_TEST(testAddAccumulateScratchFunctionMatchesRecordedPeak);
    return UNITY_END();
}
