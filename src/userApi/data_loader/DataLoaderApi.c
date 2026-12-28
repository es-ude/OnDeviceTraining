#define SOURCE_FILE "DATA_LOADER_API"

#include <stdlib.h>

#include "CheckedSize.h"
#include "Common.h"
#include "DataLoader.h"
#include "DataLoaderApi.h"
#include "StorageApi.h"

static batch_t *getBatch(dataLoader_t *dataLoader, size_t index, const rngKey_t *stepKey);

dataLoader_t *dataLoaderInit(getSampleFn_t getSample, void *datasetCtx, size_t datasetSize,
                             uint16_t batchSize, transformFn_t transform,
                             transformFn_t targetTransform, bool shuffle, bool dropLast) {

    if (dropLast == false) {
        PRINT_ERROR("dropLast == false is not supported!");
        exit(1);
    }
    if (batchSize == 0) {
        /* Every consumer computes datasetSize / batchSize. */
        PRINT_ERROR("dataLoaderInit: batchSize must be >= 1");
        exit(1);
    }
    size_t indexBytes;
    if (!checkedMulSize(datasetSize, sizeof(size_t), &indexBytes)) {
        PRINT_ERROR("dataLoaderInit: datasetSize %zu overflows the index array's byte count",
                    datasetSize);
        exit(1);
    }

    dataLoader_t *dataLoader = reserveMemory(sizeof(dataLoader_t));

    size_t *indices = reserveMemory(indexBytes);

    initDataLoader(dataLoader, getSample, datasetCtx, datasetSize, getBatch, batchSize, transform,
                   targetTransform, shuffle, indices, dropLast);

    return dataLoader;
}

void freeSample(sample_t *sample) {
    freeReservedMemory(sample);
}

void freeBatch(batch_t *batch) {
    freeReservedMemory(batch->samples);
    freeReservedMemory(batch);
}

void freeDataLoader(dataLoader_t *dataloader) {
    freeReservedMemory(dataloader->indices);
    freeReservedMemory(dataloader);
}

static sample_t *getSampleByIndex(dataLoader_t *dataLoader, size_t index) {
    size_t shuffledIndex = dataLoader->indices[index];
    return dataLoader->getSample(shuffledIndex, dataLoader->datasetCtx);
}

static batch_t *getBatch(dataLoader_t *dataLoader, size_t index, const rngKey_t *stepKey) {
    (void)stepKey;
    batch_t *batch = reserveMemory(sizeof(batch_t));

    size_t batchSize = dataLoader->batchSize;
    batch->size = batchSize;
    batch->samples = reserveMemory(batchSize * sizeof(sample_t *));

    size_t sampleIndex = index * batchSize;

    for (size_t i = 0; i < batchSize; i++) {
        batch->samples[i] = getSampleByIndex(dataLoader, sampleIndex + i);
    }

    return batch;
}
