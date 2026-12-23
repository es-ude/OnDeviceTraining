#define SOURCE_FILE "INFERENCE_Api"

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "AdaptiveAvgPool1d.h"
#include "AvgPool1d.h"
#include "BatchView.h"
#include "CheckedSize.h"
#include "Common.h"
#include "Conv1d.h"
#include "Conv1dTransposed.h"
#include "Dropout.h"
#include "InferenceApi.h"
#include "Layer.h"
#include "LayerConfigAccess.h"
#include "LayerExec.h"
#include "LayerNorm.h"
#include "Linear.h"
#include "MaxPool1d.h"
#include "Model.h"
#include "OpTable.h"
#include "QuantizationLayer.h"
#include "Relu.h"
#include "RematCheck.h"
#include "RematScheduler.h"
#include "RematScratch.h"
#include "Scratch.h"
#include "Softmax.h"
#include "StorageApi.h"
#include "Tensor.h"
#include "TensorApi.h"
#include "TensorConversion.h"

/* The per-tensor half of the remat wire rule (requireWireDtype in RematWireTable.c): a grouped
 * SYM/ASYM template carries no geometry for this wire's element count. */
static void requirePerTensorPackedWire(const quantization_t *wireQ, size_t layerIndex) {
    size_t groups = wireQ->type == SYM ? ((const symQConfig_t *)wireQ->qConfig)->numGroups
                                       : ((const asymQConfig_t *)wireQ->qConfig)->numGroups;
    if (groups != 1u) {
        PRINT_ERROR("initBufferOutput: layer %zu's output wire is a grouped %s template (%zu "
                    "groups); SYM/ASYM activation wires are per-tensor",
                    layerIndex, wireQ->type == SYM ? "SYM" : "ASYM", groups);
        exit(1);
    }
}

// Initializes buffer to match output; layerIndex names the layer in a setup exit
static void initBufferOutput(tensor_t *buffer, layer_t *currentLayer, size_t layerIndex,
                             shape_t *inputShape, sparsity_t *inputSparsity,
                             quantization_t *inputQ) {
    layerType_t currentLayerType = currentLayer->type;
    quantization_t *currentQ = layerOutputQ(currentLayer);
    if (currentQ == NULL) {
        // Flatten has no per-layer quantization; output dtype equals input dtype.
        currentQ = inputQ;
    }
    requireTransparentCopyWidth(currentLayer, layerIndex, "forward", inputQ, currentQ);

    size_t sizeDims = inputShape->numberOfDimensions;
    /* Flatten yields rank 2 from any input rank (a [rows] stack of rank-0 samples included);
     * every other layer keeps or lowers its input rank, so max(rank, 2) slots hold any output
     * shape, as tableInit's maxRank. */
    size_t slots = sizeDims > 2u ? sizeDims : 2u;

    shape_t *outShape = reserveMemory(sizeof(shape_t));
    size_t *outDims = reserveMemory(slots * sizeof(size_t));
    size_t *outOrder = reserveMemory(slots * sizeof(size_t));

    outShape->dimensions = outDims;
    outShape->numberOfDimensions = sizeDims;
    outShape->orderOfDimensions = outOrder;

    calcOutputShapeFn_t calcOutputShape = layerFunctions[currentLayerType].calcOutputShape;
    calcOutputShape(currentLayer, inputShape, outShape);

    size_t numValues = calcNumberOfElementsByShape(outShape);
    size_t sizeData = calcNumberOfBytesForData(currentQ, numValues);
    uint8_t *data = reserveMemory(sizeData);

    quantization_t *q;
    switch (currentQ->type) {
    case FLOAT32:
    case SYM_INT32:
        q = getQLike(currentQ);
        break;
    case SYM:
    case ASYM:
        requirePerTensorPackedWire(currentQ, layerIndex);
        q = getQLike(currentQ);
        break;
    case BFP: {
        q = reserveMemory(sizeof(quantization_t));
        /* numGroups derives from this wire's element count; the exponents
         * start at the zero state. */
        bfpQConfig_t *currentBfpQC = currentQ->qConfig;
        bfpQConfig_t *bfpQC = reserveMemory(sizeof(bfpQConfig_t));
        /* groupSize == wire elements -> per-tensor {1,0}, see rematBfpWireGrouping. */
        if (currentBfpQC->groupSize == 0 || currentBfpQC->groupSize == numValues) {
            initBfpQConfig(currentBfpQC->mantissaBits, currentBfpQC->exponentBits,
                           currentBfpQC->roundingMode, bfpQC);
        } else {
            if (numValues % currentBfpQC->groupSize != 0) {
                PRINT_ERROR("initBufferOutput: BFP wire groupSize %zu does not divide the wire's "
                            "%zu elements -- pick a divisor or a per-tensor {1,0} template",
                            currentBfpQC->groupSize, numValues);
                exit(1);
            }
            initBfpQConfigGrouped(currentBfpQC->mantissaBits, currentBfpQC->exponentBits,
                                  currentBfpQC->roundingMode, numValues / currentBfpQC->groupSize,
                                  currentBfpQC->groupSize, bfpQC);
        }
        initBfpQuantization(bfpQC, q);
        break;
    }
    default:
        PRINT_ERROR("Unknown QType!");
        exit(1);
    }

    setTensorValues(buffer, data, outShape, q, inputSparsity);
}

// Initializes buffer to match given input
static void initBufferInput(tensor_t *input, tensor_t *buffer) {
    quantization_t *currentQ = input->quantization;

    size_t sizeDims = input->shape->numberOfDimensions;

    shape_t *outShape = reserveMemory(sizeof(shape_t));
    size_t *outDims = reserveMemory(sizeDims * sizeof(size_t));
    size_t *outOrder = reserveMemory(sizeDims * sizeof(size_t));

    outShape->dimensions = outDims;
    outShape->numberOfDimensions = sizeDims;
    outShape->orderOfDimensions = outOrder;

    size_t numValues = calcNumberOfElementsByTensor(input);
    size_t sizeData = calcNumberOfBytesForData(currentQ, numValues);
    uint8_t *data = reserveMemory(sizeData);

    /* getQLike clones the geometry; copyTensor below writes the input's grid values into it. */
    quantization_t *q;
    switch (currentQ->type) {
    case FLOAT32:
    case SYM_INT32:
    case SYM:
    case ASYM:
        q = getQLike(currentQ);
        break;
    case BFP: {
        /* Validate the input grouping before sizing the copy destination;
         * preserve its exponent values. */
        q = reserveMemory(sizeof(quantization_t));
        bfpQConfig_t *currentBfpQC = currentQ->qConfig;
        validateBfpQConfigShape(currentBfpQC, numValues);
        bfpQConfig_t *bfpQC = reserveMemory(sizeof(bfpQConfig_t));
        if (currentBfpQC->groupSize == 0) {
            initBfpQConfig(currentBfpQC->mantissaBits, currentBfpQC->exponentBits,
                           currentBfpQC->roundingMode, bfpQC);
        } else {
            initBfpQConfigGrouped(currentBfpQC->mantissaBits, currentBfpQC->exponentBits,
                                  currentBfpQC->roundingMode, numValues / currentBfpQC->groupSize,
                                  currentBfpQC->groupSize, bfpQC);
        }
        memcpy(bfpQC->exponents, currentBfpQC->exponents, bfpQC->numGroups * sizeof(uint8_t));
        initBfpQuantization(bfpQC, q);
        break;
    }
    default:
        PRINT_ERROR("Unknown QType!");
        exit(1);
    }

    setTensorValues(buffer, data, outShape, q, input->sparsity);

    copyTensor(buffer, input);
}

static void deInitBuffer(tensor_t *buffer) {
    freeData(buffer);
    freeShape(buffer->shape);
    freeQuantization(buffer->quantization);
}

/* A chain call's region for one layer or the loss: need bytes reserved beside that call's output
 * buffer, or an empty region when it takes nothing, so a take its function did not size exits by
 * name. chainScratchFree releases it after the call. */
static void chainScratchReserve(odtScratch_t *sc, size_t need) {
    odtScratchInit(sc, need > 0u ? reserveMemory(need) : NULL, need);
}

static void chainScratchFree(odtScratch_t *sc) {
    odtScratchDeinit(sc);
    freeReservedMemory(sc->base);
}

/* Runs the chain's layers on input, each forward on the block its sizing function asks for;
 * *outputLast gets the last layer's output buffer, which the caller deinits. The caller has
 * validated m. */
static void chainForward(const model_t *m, tensor_t *input, const rngKey_t *callKey,
                         tensor_t *outputLast) {
    tensor_t outputNext;
    initBufferInput(input, &outputNext);

    for (size_t i = 0; i < m->numLayers; i++) {
        layer_t *currentLayer = m->layers[i];
        tensor_t outputCurr;
        initBufferOutput(&outputCurr, currentLayer, i, outputNext.shape, outputNext.sparsity,
                         outputNext.quantization);
        odtScratch_t sc;
        chainScratchReserve(&sc, layerForwardScratchBytes(currentLayer, &outputNext, &outputCurr));
        layerExec_t ex;
        layerFunctions[currentLayer->type].forward(currentLayer, &outputNext, &outputCurr,
                                                   layerExecForLayer(callKey, i, &sc, &ex));
        chainScratchFree(&sc);

        deInitBuffer(&outputNext);
        outputNext = outputCurr;
    }
    *outputLast = outputNext;
}

/* The chain forward behind inference and inferenceBatched; the caller has validated m. */
static tensor_t *inferChain(const model_t *m, tensor_t *input) {
    tensor_t outputLast;
    chainForward(m, input, NULL, &outputLast);
    tensor_t *output = getTensorLike(&outputLast);
    convertTensor(&outputLast, output, NULL);
    deInitBuffer(&outputLast);
    return output;
}

/* The eval half of the validating interpreter (CalculateGradsSequential.c):
 * the scheduler hands out FORWARD and LOSS_FORWARD steps of its EVAL program,
 * the checker validates each before it runs, and ACT 0 is the caller's input,
 * borrowed, not copied. No hook fires and no training-mode flag changes.
 * Returns a copy of the model output; with a label, *loss gets the loss,
 * which runs before that copy is allocated (a label whose shape differs from
 * the output exits first). A NULL label runs no loss and leaves *loss
 * alone, which only an eval-only scheduler admits (its bind keys no loss). */
static tensor_t *forwardOnScheduler(const model_t *m, rematScheduler_t *s, tensor_t *input,
                                    tensor_t *label, lossFuncType_t funcType,
                                    reduction_t forwardReduction, const rngKey_t *callKey,
                                    float *loss) {
#ifdef ODT_REMAT_CHECK
    uint32_t producedGen[rematCheckNumWires(s)];
    uint16_t pending[rematCheckNumWires(s)];
#else
    uint32_t *producedGen = NULL;
    uint16_t *pending = NULL;
#endif
    rematCheck_t chk;
    rematCheckInit(&chk, s, m, REMAT_MODE_EVAL, producedGen, pending);
    rematBeginEval(s, m, funcType, input);
    tensor_t *output = NULL;
    for (;;) {
        rematStep_t st;
        if (!rematNext(s, &st)) {
            break;
        }
        rematOperands_t op;
        rematCheckStep(&chk, &st, &op);
        /* From the checked step's layer index only, as in the training driver. */
        layerExec_t exStorage;
        const layerExec_t *ex = layerExecForLayer(callKey, st.layer, &s->scratch, &exStorage);
#ifdef ODT_REMAT_VERIFY
        size_t need = rematStepScratchBytes(m, label != NULL ? &funcType : NULL, &st, &op, label,
                                            /*measure=*/false);
#endif
        switch (st.kind) {
        case REMAT_STEP_FORWARD: {
            layer_t *layer = m->layers[st.layer];
            opFunctions[layer->type].forward(layer, op.in, op.k, op.out, ex);
            break;
        }
        case REMAT_STEP_LOSS_FORWARD:
            /* All of it before rematDone releases ACT n. */
            if (label != NULL) {
                rematRequireEvalLoss(s, &funcType, "inferenceWithLoss");
                *loss = lossFunctions[funcType].forward(op.in[0], label, forwardReduction, ex);
            }
            output = getTensorLike(op.in[0]);
            convertTensor(op.in[0], output, NULL);
            break;
        default:
            /* The validator names it first when compiled in. */
            PRINT_ERROR("remat[%s]: unknown step kind for eval (kind %u, layer %u)", s->fns->name,
                        (unsigned)st.kind, (unsigned)st.layer);
            exit(1);
        }
#ifdef ODT_REMAT_VERIFY
        rematScratchVerifyStep(s, &st, need);
#endif
        rematDone(s, &st);
    }
    rematCheckFinish(&chk);
    rematEnd(s);
    rematCheckReleased(&chk);
    return output;
}

/* The key-less, loss-free forward of a non-chain model on s; the caller has validated m. */
static tensor_t *inferenceDagOnScheduler(const model_t *m, rematScheduler_t *s, tensor_t *input) {
    return forwardOnScheduler(m, s, input, NULL, MSE, REDUCTION_MEAN, NULL, NULL);
}

tensor_t *inference(const model_t *m, tensor_t *input) {
    modelRequireValid(m, "inference");
    if (modelIsChain(m)) {
        return inferChain(m, input);
    }
    rematScheduler_t s;
    rematHeapInitEval(&s, m, input, NULL);
    tensor_t *output = inferenceDagOnScheduler(m, &s, input);
    rematSchedulerDeinit(&s);
    return output;
}

tensor_t **inferenceBatched(const model_t *m, batch_t *batch) {
    modelRequireValid(m, "inferenceBatched");
    size_t arrBytes;
    if (!checkedMulSize(batch->size, sizeof(tensor_t *), &arrBytes)) {
        PRINT_ERROR("inferenceBatched: batch size %zu overflows the output array size",
                    batch->size);
        exit(1);
    }
    tensor_t **tensorArr = reserveMemory(arrBytes);

    /* batch_t consumer: each sample is natural-shape, both forwards take [B, ...]. */
    if (modelIsChain(m)) {
        for (size_t i = 0; i < batch->size; i++) {
            batchView_t itemView;
            tensorArr[i] = inferChain(m, batchViewOf(&itemView, batch->samples[i]->item));
        }
        return tensorArr;
    }
    if (batch->size == 0) {
        return tensorArr;
    }
    /* One scheduler per call, keyed on the first sample: every other sample must match its
     * shape and dtype or exits at bind. */
    batchView_t keyView;
    rematScheduler_t s;
    rematHeapInitEval(&s, m, batchViewOf(&keyView, batch->samples[0]->item), NULL);
    for (size_t i = 0; i < batch->size; i++) {
        batchView_t itemView;
        tensorArr[i] =
            inferenceDagOnScheduler(m, &s, batchViewOf(&itemView, batch->samples[i]->item));
    }
    rematSchedulerDeinit(&s);
    return tensorArr;
}

/* Evaluate loss before allocating output statistics; size the retained output
 * from the produced tensor. */
static inferenceStats_t *reserveInferenceStats(tensor_t *producedOutput) {
    inferenceStats_t *inferenceStats = reserveMemory(sizeof(inferenceStats_t));
    inferenceStats->output = getTensorLike(producedOutput);
    return inferenceStats;
}

void freeInferenceStats(inferenceStats_t *inferenceStats) {
    freeTensor(inferenceStats->output);
    freeReservedMemory(inferenceStats);
}

static inferenceStats_t *inferenceOnScheduler(const model_t *m, tensor_t *input, tensor_t *label,
                                              lossFuncType_t funcType, reduction_t forwardReduction,
                                              rematScheduler_t *s, const rngKey_t *callKey) {
    float loss;
    tensor_t *output =
        forwardOnScheduler(m, s, input, label, funcType, forwardReduction, callKey, &loss);
    inferenceStats_t *inferenceStats = reserveMemory(sizeof(inferenceStats_t));
    inferenceStats->output = output;
    inferenceStats->loss = loss;
    return inferenceStats;
}

inferenceStats_t *inferenceWithLoss(const model_t *m, tensor_t *input, tensor_t *label,
                                    lossFuncType_t funcType, reduction_t forwardReduction,
                                    const trainingCall_t *call) {
    if (label == NULL) {
        PRINT_ERROR("inferenceWithLoss: label is NULL -- the loss needs one; inference() runs a "
                    "forward without a label");
        exit(1);
    }
    const rngKey_t *callKey = (call != NULL) ? call->key : NULL;
    if (call != NULL && call->remat != NULL) {
        return inferenceOnScheduler(m, input, label, funcType, forwardReduction, call->remat,
                                    callKey);
    }
    modelRequireValid(m, "inferenceWithLoss");
    if (!modelIsChain(m)) {
        rematScheduler_t s;
        rematHeapInitEval(&s, m, input, &funcType);
        inferenceStats_t *inferenceStats =
            inferenceOnScheduler(m, input, label, funcType, forwardReduction, &s, callKey);
        rematSchedulerDeinit(&s);
        return inferenceStats;
    }
    tensor_t outputNext;
    chainForward(m, input, callKey, &outputNext);

    lossFunctions_t lossFns = lossFunctions[funcType];
    odtScratch_t sc;
    chainScratchReserve(&sc, lossFns.forwardScratch(&outputNext, label));
    layerExec_t lossExec;
    float loss = lossFns.forward(&outputNext, label, forwardReduction,
                                 layerExecForLayer(callKey, m->numLayers, &sc, &lossExec));
    chainScratchFree(&sc);

    inferenceStats_t *inferenceStats = reserveInferenceStats(&outputNext);
    convertTensor(&outputNext, inferenceStats->output, NULL);
    inferenceStats->loss = loss;

    deInitBuffer(&outputNext);
    return inferenceStats;
}
