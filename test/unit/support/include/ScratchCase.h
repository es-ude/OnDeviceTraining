#ifndef ODT_TEST_SCRATCH_CASE_H
#define ODT_TEST_SCRATCH_CASE_H

/*
 * Measured-vs-formula harness for the scratch sizing functions (test-only).
 *
 * A family builds one real layer per case; scratchCheckCase sizes each call through the public
 * entry, runs it over a backed recording region and asserts that the recorded peak equals the
 * size, that sizing touched nothing, and that the same call with no region writes the same bytes.
 * scratchRunFamily runs the cross product of a family's axes through it.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "ArithmeticType.h"
#include "Kernel.h"
#include "Layer.h"
#include "LayerExec.h"
#include "LayerQuant.h"
#include "Quantization.h"
#include "Tensor.h"

/* A named arm: what executes and how wires, parameters and grads are stored. Widths and groups
 * are fixed per arm:
 *   F32        FLOAT32 everywhere.
 *   SYM32@8g   SYM_INT32 math and 8-bit SYM_INT32 wires; the weight SYM 8 with one group per
 *              weight row (groupedWeight); bias SYM_INT32 16-bit; FLOAT32 grads.
 *   SYM8P      SYM_INT32 math, packed SYM 8 wires, weight and grads; bias SYM_INT32 16-bit.
 *   ASYM8      SYM_INT32 math, packed ASYM 8 wires and weight; bias SYM_INT32 16-bit; FLOAT32
 *              grads.
 *   FQ-SYM8P   FLOAT32 math (fake quant) over packed SYM 8 wires, weight and bias; FLOAT32 grads.
 *   BFP-m8g16  BFP math, m8 e8 wires in groups of 16 where the element count splits into at
 *              least two of them (else per tensor); the weight m8 with one group per weight row;
 *              bias m16 per tensor; per-tensor m8 grads.
 * Non-GEMM families ignore groupedWeight. */
typedef struct scArm {
    const char *name;
    arithmeticType_t arith;
    qtype_t wire, param, grad;
    bool groupedWeight;
} scArm_t;

#define SC_ARM_COUNT 6u
extern const scArm_t SC_ARMS[SC_ARM_COUNT]; /* the six arms above, in this order */

/* The groups axis value that means groups = channelsIn. */
#define SC_DEPTHWISE ((size_t)0)

typedef struct scratchCase {
    const scArm_t *arm;
    size_t batch, channelsIn, channelsOut, length, height; /* height 0 = rank-3 layer */
    size_t kernel, stride, groups, heads;
    size_t rank;      /* Linear rank 2/3 (length = T), Softmax rank 2/4 (length = row) */
    size_t outLength; /* AdaptiveAvgPool1d */
    paddingType_t padding;
    uint8_t arity;       /* ADD */
    qtype_t slotWire[2]; /* ADD per-slot wire dtype; QuantizationLayer: [0] from, [1] to */
    uint8_t dxMode[2];   /* ADD per-slot OP_MODE_WRITE/ACC */
    bool bias, frozen, withDx, train, inPlace;
} scratchCase_t;

/* One array per field, each value a case of the cross product; an empty axis keeps the field's
 * default (0, false, VALID), except an empty arm axis, which means every arm of SC_ARMS. */
typedef struct scratchAxes {
    const scArm_t *const *arms;
    size_t nArms;
    const size_t *batches, *channelsIns, *channelsOuts, *lengths, *heights;
    size_t nBatches, nChannelsIns, nChannelsOuts, nLengths, nHeights;
    const size_t *kernels, *strides, *groups, *heads, *ranks, *outLengths;
    size_t nKernels, nStrides, nGroups, nHeads, nRanks, nOutLengths;
    const paddingType_t *paddings;
    size_t nPaddings;
    const uint8_t *arities;
    size_t nArities;
    const qtype_t (*slotWires)[2];
    size_t nSlotWires;
    const uint8_t (*dxModes)[2];
    size_t nDxModes;
    const bool *biases, *frozens, *withDxs, *trains, *inPlaces;
    size_t nBiases, nFrozens, nWithDxs, nTrains, nInPlaces;
} scratchAxes_t;

/* {false, true}, for a flag axis. */
extern const bool SC_BOOLS[2];

#define SC_MAX_TENSORS 16u
#define SC_MAX_STATE 4u

/* Layer state outside the watched tensors' values (BatchNorm's running statistics and
 * numBatchesTracked): bytes the canary and the twin compare, named in the canary's message. */
typedef struct scState {
    const void *bytes;
    size_t n;
    const char *name;
} scState_t;

typedef struct scFixture scFixture_t;

/* The layer, the headers and data of one call, and the hooks that size and run it. A family's
 * build fills it; its release frees what build allocated. */
struct scFixture {
    layer_t *layer;
    uint8_t k; /* inputs of the call */
    tensor_t *in[2];
    tensor_t *out;
    tensor_t *dy;
    tensor_t *dx[2]; /* NULL: no dx on that slot */
    uint8_t dxMode[2];
    /* Every distinct tensor the canary snapshots and the twin compares: wires, parameters,
     * grads. */
    tensor_t *watch[SC_MAX_TENSORS];
    size_t nWatch;
    scState_t state[SC_MAX_STATE];
    size_t nState;
    /* Templates a borrowing factory keeps; scFreeWires frees them. */
    quantization_t *keep[2];
    /* NULL: the layer's op row, through opForwardScratchBytes / opBackwardScratchBytes and the
     * row's forward / backward. A family that sizes or runs something else sets the pair it
     * needs. */
    size_t (*forwardBytes)(scFixture_t *f);
    void (*forward)(scFixture_t *f, const layerExec_t *exec);
    size_t (*backwardBytes)(scFixture_t *f);
    void (*backward)(scFixture_t *f, const layerExec_t *exec);
};

typedef struct scFamily {
    const char *name;
    bool (*supports)(const scratchCase_t *c);              /* the factory's gates as a predicate */
    void (*build)(const scratchCase_t *c, scFixture_t *f); /* fixed seed: two builds are equal */
    void (*release)(scFixture_t *f);
} scFamily_t;

/* measured: the legs also sized by running their walk on a measuring region. */
typedef struct scCount {
    size_t total, perArm[SC_ARM_COUNT], measured;
} scCount_t;

/* One case: false on any mismatch, with the failure text written to msg. Forward cases
 * (train == false) run the forward; training cases run forward then backward, each sized and
 * recorded on its own. A leg that runs the layer's op row (no hook) and whose row bit says it is
 * measurable is also sized by op*ScratchBytesMeasured, which must equal the planned size and
 * touch nothing. */
bool scratchCheckCase(const scFamily_t *fam, const scratchCase_t *c, char *msg, size_t n);

/* Runs every supported case of the cross product (odometer order) through scratchCheckCase;
 * the first false fails the Unity test with its msg. It also fails when the family ran a
 * measurable leg and measured none. */
scCount_t scratchRunFamily(const scFamily_t *fam, const scratchAxes_t *ax);

void scratchCaseDescribe(const scratchCase_t *c, char *buf, size_t n);

/* One line: the family's case count, total and per arm, and its measured legs. */
void scratchPrintCount(const char *family, const scCount_t *n);

/* ---- building blocks for families ---- */

/* The arm of SC_ARMS with this name; fails the test for an unknown one. */
const scArm_t *scArmNamed(const char *name);

/* The groups value of c (SC_DEPTHWISE resolved). */
size_t scGroupsOf(const scratchCase_t *c);

/* The arm's wire template for a tensor of n elements; the caller frees it. */
quantization_t *scWireQ(const scArm_t *arm, size_t n);

/* The arm's storage template for a weight [rows, ...] of n elements (grouped per row where the
 * arm says so), for its bias, and for its grads (NULL: FLOAT32, the factory default). */
quantization_t *scWeightQ(const scArm_t *arm, size_t rows, size_t n);
quantization_t *scBiasQ(const scArm_t *arm);
quantization_t *scGradQ(const scArm_t *arm);

/* A dense tensor of dims stored in q (cloned), filled from a pattern of seed (0: zeros). */
tensor_t *scTensor(const size_t *dims, size_t rank, quantization_t *q, uint32_t seed);

/* The four math slots at the arm's arithmetic, both wires per tensor at the arm's wire dtype,
 * FLOAT32 parameter storage (the factories random-init floats; scRequantize stores them in the
 * arm's dtype), the arm's grad storage, and the accumulate modes the GEMM family uses for the
 * arm. The caller frees the returned templates with scLayerQuantFree. */
void scLayerQuant(const scArm_t *arm, layerQuant_t *lq);
void scLayerQuantFree(layerQuant_t *lq);

/* Requantizes a parameter tensor into q and frees q. */
void scRequantize(tensor_t *t, quantization_t *q);

/* A dense wire of dims at the arm's wire dtype, filled from seed (0: zeros). */
tensor_t *scWire(const scArm_t *arm, const size_t *dims, size_t rank, uint32_t seed);

/* The layer's output dims for input x through its op row's shape function; returns the rank. */
size_t scOutDims(layer_t *layer, tensor_t *x, size_t *dims);

/* Frees the distinct tensors among in, out, dy and dx, and the kept templates. */
void scFreeWires(scFixture_t *f);

/* Replaces wire t of f (in, out, dy or dx, wherever it appears) by a FLOAT32 wire of the same
 * dims filled from seed, in the watch list too, and frees t. */
void scFloatWire(scFixture_t *f, tensor_t *t, uint32_t seed);

/* Appends t to f's watch list once (NULL is skipped). */
void scWatch(scFixture_t *f, tensor_t *t);

/* Appends n bytes of layer state at bytes, named name, to f's state list. */
void scWatchState(scFixture_t *f, const void *bytes, size_t n, const char *name);

/* The init key of a family's factory call. */
const rngKey_t *scInitKey(void);

#endif /* ODT_TEST_SCRATCH_CASE_H */
