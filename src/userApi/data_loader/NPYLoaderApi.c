#define SOURCE_FILE "NPY_LOADER_API"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "CheckedSize.h"
#include "Common.h"
#include "Dataset.h"
#include "NPYLoader.h"
#include "Quantization.h"
#include "QuantizationApi.h"
#include "StorageApi.h"
#include "Tensor.h"
#include "TensorApi.h"

/* A '|u1' file has no UINT8 qtype to land in: its bytes are widened to FLOAT32. */
static quantization_t *initQByDType(dtype_t dtype) {
    switch (dtype) {
    case FLOAT_32:
    case UINT_8:
        return quantizationInitFloat();
    case INT_32:
        return quantizationInitInt32();
    }
    PRINT_ERROR("npyLoad: unknown dtype %d", (int)dtype);
    exit(1);
}

/* Reads numberOfValues on-disk elements into t->data. A u1 payload is read into the
 * front of the FLOAT32 buffer and widened back to front, so float i (bytes 4i..4i+3)
 * only overwrites bytes that were already widened. */
static void readValues(FILE *f, const char *path, dtype_t dtype, tensor_t *t,
                       size_t numberOfValues) {
    size_t onDiskBytes = dtype == UINT_8 ? 1u : calcBytesPerElement(t->quantization);
    size_t n = fread(t->data, onDiskBytes, numberOfValues, f);
    if (n != numberOfValues) {
        PRINT_ERROR("npyLoad: fread read %zu of %zu values from %s", n, numberOfValues, path);
        exit(1);
    }
    if (dtype == UINT_8) {
        const uint8_t *bytes = (const uint8_t *)t->data;
        float *values = (float *)t->data;
        for (size_t i = numberOfValues; i-- > 0;) {
            values[i] = (float)bytes[i];
        }
    }
}

tensorArray_t *npyLoad(char *path) {
    FILE *f = openNPYFile(path);

    npyHeader_t header;
    npyReadHeader(f, path, &header);

    /* Order matters: (2^61, 0) passes the sample check and must still stop at the
     * element check before numberOfTensors sizes a reservation. */
    if (header.numberOfDims < 1) {
        PRINT_ERROR("npyLoad: %s has a 0-d shape; need a leading sample dimension", path);
        exit(1);
    }
    if (header.dims[0] < 1) {
        PRINT_ERROR("npyLoad: %s has zero samples", path);
        exit(1);
    }
    if (header.numberOfElements < 1) {
        PRINT_ERROR("npyLoad: %s has zero elements", path);
        exit(1);
    }

    quantization_t *q = initQByDType(header.dtype);

    size_t numberOfTensors = header.dims[0];
    size_t sampleNumberOfDims = header.numberOfDims - 1;
    size_t numberOfValuesInRow = header.numberOfElements / numberOfTensors;

    size_t arrayBytes;
    if (!checkedMulSize(numberOfTensors, sizeof(tensor_t *), &arrayBytes)) {
        PRINT_ERROR("npyLoad: %s: sample count overflows the tensor array size", path);
        exit(1);
    }
    tensorArray_t *tensorArr = reserveMemory(sizeof(tensorArray_t));
    tensor_t **arr = reserveMemory(arrayBytes);
    tensorArr->array = arr;
    tensorArr->size = numberOfTensors;

    for (size_t i = 0; i < numberOfTensors; i++) {
        shape_t *shape = buildOwnedShape(header.dims + 1, sampleNumberOfDims);
        /* Each tensor owns a separate quantization. */
        quantization_t *rowQ = getQLike(q);

        tensor_t *t = initTensor(shape, rowQ, NULL);
        tensorArr->array[i] = t;

        readValues(f, path, header.dtype, t, numberOfValuesInRow);
    }

    freeQuantization(q);

    fclose(f);

    return tensorArr;
}

tensor_t *npyLoadFlat(char *path) {
    FILE *f = openNPYFile(path);

    npyHeader_t header;
    npyReadHeader(f, path, &header);

    if (header.numberOfElements < 1) {
        PRINT_ERROR("npyLoadFlat: %s has zero elements", path);
        exit(1);
    }

    quantization_t *q = initQByDType(header.dtype);

    tensor_t *t = initTensor(buildOwnedShape(header.dims, header.numberOfDims), q, NULL);

    readValues(f, path, header.dtype, t, header.numberOfElements);

    fclose(f);

    return t;
}

void npyNormalizeChannels(tensorArray_t *items, float divisor, const float *mean, const float *std,
                          size_t numChannels) {
    for (size_t s = 0; s < items->size; s++) {
        tensor_t *t = items->array[s];
        if (t->quantization->type != FLOAT32) {
            PRINT_ERROR("npyNormalizeChannels: sample %zu is not FLOAT32", s);
            exit(1);
        }
        if (t->shape->numberOfDimensions < 1 || t->shape->dimensions[0] != numChannels) {
            PRINT_ERROR("npyNormalizeChannels: sample %zu has %zu channels, expected %zu", s,
                        t->shape->numberOfDimensions < 1 ? (size_t)0 : t->shape->dimensions[0],
                        numChannels);
            exit(1);
        }
    }

    for (size_t s = 0; s < items->size; s++) {
        tensor_t *t = items->array[s];
        float *x = (float *)t->data;
        size_t perChannel = calcNumberOfElementsByTensor(t) / numChannels;
        for (size_t c = 0; c < numChannels; c++) {
            float *channel = x + c * perChannel;
            for (size_t i = 0; i < perChannel; i++) {
                /* Divide, do not multiply by 1/divisor: torchvision divides, and the
                 * two differ in the last bit for some bytes. */
                channel[i] = ((channel[i] / divisor) - mean[c]) / std[c];
            }
        }
    }
}

sample_t *npyGetSample(dataset_t *dataset, size_t index) {
    sample_t *sample = reserveMemory(sizeof(sample_t));
    sample->item = dataset->items->array[index];
    sample->label = dataset->labels->array[index];

    return sample;
}

sample_t *npyDatasetSample(size_t id, void *dataset) {
    return npyGetSample((dataset_t *)dataset, id);
}

void freeTensorArray(tensorArray_t *tensorArr) {
    for (size_t i = 0; i < tensorArr->size; i++) {
        freeTensor(tensorArr->array[i]);
    }
    freeReservedMemory(tensorArr->array);
    freeReservedMemory(tensorArr);
}
