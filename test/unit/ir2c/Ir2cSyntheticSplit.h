#ifndef IR2C_SYNTHETIC_SPLIT_H
#define IR2C_SYNTHETIC_SPLIT_H

#include <stddef.h>
#include <stdint.h>

#include "Dataset.h"
#include "NPYLoaderApi.h"
#include "QuantizationApi.h"
#include "StorageApi.h"
#include "Tensor.h"
#include "TensorApi.h"

/* A split for the tiny goldens of odt.ir2c (items FLOAT32 [2, 4], two classes), as the caller
 * of a generated program hands it over: class-index labels. Free with freeTensorArray on both
 * arrays. */

static inline tensor_t *ir2cFloatItem(size_t seed) {
    const size_t dims[] = {2, 4};
    tensor_t *item = initTensor(buildOwnedShape(dims, 2), quantizationInitFloat(), NULL);
    float *data = (float *)item->data;
    for (size_t i = 0; i < 8; i++) {
        data[i] = (float)((seed * 5 + i * 3) % 11) / 4.0f - 1.25f;
    }
    return item;
}

static inline tensor_t *ir2cClassLabel(int32_t cls) {
    const size_t one = 1;
    tensor_t *label = initTensor(buildOwnedShape(&one, 1), quantizationInitInt32(), NULL);
    ((int32_t *)label->data)[0] = cls;
    return label;
}

static inline dataset_t ir2cSplit(size_t size, size_t seed) {
    tensorArray_t *items = reserveMemory(sizeof(tensorArray_t));
    tensorArray_t *labels = reserveMemory(sizeof(tensorArray_t));
    items->array = reserveMemory(size * sizeof(tensor_t *));
    labels->array = reserveMemory(size * sizeof(tensor_t *));
    items->size = labels->size = size;
    for (size_t i = 0; i < size; i++) {
        items->array[i] = ir2cFloatItem(seed + i);
        labels->array[i] = ir2cClassLabel((int32_t)((seed + i) % 2));
    }
    return (dataset_t){.items = items, .labels = labels};
}

#endif // IR2C_SYNTHETIC_SPLIT_H
