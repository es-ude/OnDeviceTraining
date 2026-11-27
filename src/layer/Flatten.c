#define SOURCE_FILE "FLATTEN"

#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

#include "BfpKernelSupport.h"
#include "CodeWire.h"
#include "Common.h"
#include "Flatten.h"
#include "Quantization.h"

/* Flatten copies bytes without reblocking or requantizing, so both wires need one dtype, and a
 * packed one one width (SYM / ASYM qBits, per-tensor) or one BFP grid; SYM_INT32 widths are table
 * init's check (requireTransparentCopyWidth). */
static void requireMatchingWires(tensor_t *a, tensor_t *b, const char *what) {
    qtype_t type = a->quantization->type;
    if (type != b->quantization->type) {
        PRINT_ERROR("%s: it copies bytes, so both wires need one dtype -- got dtypes %d and %d; "
                    "insert a Quantization layer to change dtype",
                    what, (int)type, (int)b->quantization->type);
        exit(1);
    }
    if (type == BFP) {
        bfpRequireSameGeometry(a->quantization->qConfig, calcNumberOfElementsByTensor(a),
                               b->quantization->qConfig, calcNumberOfElementsByTensor(b), what);
    } else if (type == SYM || type == ASYM) {
        codeWireRequire(a, what, 0);
        codeWireRequire(b, what, 1);
        if (codeWireBits(a) != codeWireBits(b)) {
            PRINT_ERROR("%s: its %s wires differ in width (%u and %u bits)", what,
                        type == SYM ? "SYM" : "ASYM", (unsigned)codeWireBits(a),
                        (unsigned)codeWireBits(b));
            exit(1);
        }
    }
}

/* The destination takes the source's grid: a SYM-class scale (and zero point) or BFP exponents.
 * An aliased exponent array is skipped (memcpy onto itself is undefined). */
static void copyGrid(const tensor_t *src, tensor_t *dst) {
    qtype_t type = src->quantization->type;
    if (codeWireIsSymClass(type)) {
        codeWireCopyGrid(src, dst);
    } else if (type == BFP) {
        const bfpQConfig_t *srcQC = src->quantization->qConfig;
        bfpQConfig_t *dstQC = dst->quantization->qConfig;
        if (dstQC->exponents != srcQC->exponents) {
            memcpy(dstQC->exponents, srcQC->exponents, srcQC->numGroups);
        }
    }
}

void flattenForward(layer_t *flattenLayer, tensor_t *input, tensor_t *output,
                    const layerExec_t *exec) {
    (void)flattenLayer;
    requireMatchingWires(input, output, "Flatten forward (input -> output)");

    size_t numberOfElements = calcNumberOfElementsByTensor(input);
    size_t numberOfBytes = calcNumberOfBytesForData(input->quantization, numberOfElements);
    memcpy(output->data, input->data, numberOfBytes);
    copyGrid(input, output);
}

void flattenBackward(layer_t *flattenLayer, tensor_t *forwardInput, tensor_t *loss,
                     tensor_t *propLoss, const layerExec_t *exec) {
    (void)flattenLayer;
    (void)forwardInput; /* never dereferenced -> not guarded */
    requireMatchingWires(loss, propLoss, "Flatten backward (loss -> propLoss)");

    size_t numberOfElements = calcNumberOfElementsByTensor(loss);
    size_t numberOfBytes = calcNumberOfBytesForData(loss->quantization, numberOfElements);
    /* propLoss may be bound over loss's bytes (an in-place dx plan does so). A
     * copy onto itself is the identity, and memcpy's restrict parameters make
     * memcpy(p, p, n) undefined, so each copy is skipped on its own alias (the
     * Dropout verbatim-carry idiom). */
    if (propLoss->data != loss->data) {
        memcpy(propLoss->data, loss->data, numberOfBytes);
    }

    copyGrid(loss, propLoss);
}

void flattenCalcOutputShape(layer_t *flattenLayer, shape_t *inputShape, shape_t *outputShape) {
    (void)flattenLayer;

    size_t batch = inputShape->dimensions[0];
    size_t features = 1;
    for (size_t i = 1; i < inputShape->numberOfDimensions; i++) {
        features *= inputShape->dimensions[i];
    }

    // Precondition: caller allocates outputShape->dimensions and
    // ->orderOfDimensions with >= 2 slots, regardless of input rank.
    outputShape->dimensions[0] = batch;
    outputShape->dimensions[1] = features;
    outputShape->numberOfDimensions = 2;
    setOrderOfDimsForNewTensor(outputShape->numberOfDimensions, outputShape->orderOfDimensions);
}
