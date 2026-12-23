#ifndef MBV2_MODEL_H
#define MBV2_MODEL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "Layer.h"
#include "Model.h"
#include "ModelGraphApi.h"
#include "Quantization.h"
#include "Tensor.h"

/* The BN-folded MobileNetV2 of export_weights.py, built from its arch.txt (format in
 * mbv2_twin.py) for one arithmetic arm and one update scheme. */

#define MBV2_MAX_BLOCKS 32

/* Name of the leading QUANTIZATION node the quantized arms put in front of first_conv; the
 * other node names are mbv2_twin.py's. */
#define MBV2_INPUT_QUANT_NAME "input_quant"

typedef enum { MBV2_FLOAT32, MBV2_SYM8, MBV2_SYM8W_ASYM8A, MBV2_BFP } mbv2Arm_t;

/* MBV2_FULL trains every layer. MBV2_LAST2 freezes the first conv and every block before
 * numBlocks - 2; the last two blocks, the last conv and the head train. */
typedef enum { MBV2_FULL, MBV2_LAST2 } mbv2Scheme_t;

typedef struct mbv2Block {
    size_t k;
    size_t stride;
    size_t expand;
    size_t inC;
    size_t outC;
    bool residual;
} mbv2Block_t;

typedef struct mbv2Arch {
    size_t firstOut;
    size_t numBlocks;
    mbv2Block_t blocks[MBV2_MAX_BLOCKS];
    size_t lastOut;
} mbv2Arch_t;

/* Wire templates: per arm one activation and one dx template, plus under BFP one per distinct
 * wire size and rounding (activation wires round half away, dx wires stochastically). */
#define MBV2_MAX_OWNED_Q (4 * MBV2_MAX_BLOCKS + 16)

/* Build in place and never copy: the model points into the arrays. */
typedef struct mbv2Model {
    model_t m;
    layer_t **layers;
    uint16_t *inputStart;
    uint16_t *inputIds;
    graphBuilder_t g;
    const char **nodeNames;
    mbv2Arm_t arm;
    tensor_t *dropoutMask; /* NULL without a Dropout node */
    quantization_t *ownedQ[MBV2_MAX_OWNED_Q];
    size_t ownedQElems[MBV2_MAX_OWNED_Q]; /* the BFP templates' element count, else 0 */
    roundingMode_t ownedQRounding[MBV2_MAX_OWNED_Q];
    size_t numOwnedQ;
    /* Set it once freeOptim has freed the trainable parameters; mbv2Free then frees only the
     * frozen layers' parameters. */
    bool trainableParamsFreed;
} mbv2Model_t;

/*! Reads and validates arch.txt once; any malformed or inconsistent line exits 1 with
 *  "<path>:<line>: ...". */
void mbv2ReadArch(const char *path, mbv2Arch_t *out);

/*! Builds the graph for inputs [3, inputHW, inputHW] with FLOAT32 parameter storage in every
 *  arm (the random init values are placeholders: call mbv2LoadParams before any use). A Dropout
 *  node exists only when dropoutP > 0; its mask holds microBatch rows, so train with exactly
 *  that micro-batch. Under MBV2_BFP every wire must hold a multiple of 16 elements per sample
 *  (one BFP group is 16); a wire that does not exits 1 naming the node. The quantized arms run
 *  at micro-batch 1 only (BFP templates are sized for one sample). */
void mbv2Build(mbv2Model_t *out, const mbv2Arch_t *a, size_t classes, size_t inputHW, mbv2Arm_t arm,
               mbv2Scheme_t scheme, float dropoutP, size_t microBatch);

/*! Loads pNN.{weight,bias}.npy (float32, torch layout) into every parameter layer, frozen ones
 *  included: the convs from backboneDir, the head from headDir. Then the quantized arms
 *  requantize the conv weights (per output channel) and biases in place; the head stays
 *  FLOAT32. Exits 1 on a missing file or a shape mismatch. */
void mbv2LoadParams(mbv2Model_t *mm, const char *backboneDir, const char *headDir);

/*! The elements of every trainable weight and bias. */
size_t mbv2CountTrainable(const mbv2Model_t *mm);

void mbv2Free(mbv2Model_t *mm);

#endif /* MBV2_MODEL_H */
