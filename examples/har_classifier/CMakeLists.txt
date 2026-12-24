# Shared memory instrumentation consumed by BOTH HAR trainers. HAR-local (keeps
# the topology-specific activation/IO model out of examples_shared) and DRY (one
# translation unit, both binaries link it). Public link deps propagate the header
# include paths (Optimizer/TrainingLoopApi) to consumers.
add_library(har_mem_instrument STATIC mem_instrument.c)
target_include_directories(har_mem_instrument PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(har_mem_instrument PUBLIC
        Scratch
        StorageApi
        TensorApi
        MemProfile
        Tensor
        Quantization
        Optimizer
        OptimizerApi
        CalculateGradsSequential
        TrainingLoopApi
        RNG
        Layer
        MaxPool1d
        LossFunction
        DataLoader
        InferenceApi
        Rounding
        Common
        examples_shared
        RematScheduler
)

# The data-split and momentum-folding knobs (NO_VAL, HAR_DATA_DIR, MFOLD) of the HAR SGD
# trainers and their split check. Tensor provides calcNumberOfElementsByTensor; the other
# libraries provide only include paths (momentumFold_t lives in Optimizer.h, tensorArray_t in
# DataLoader's Dataset.h).
add_library(har_env STATIC har_env.c)
target_include_directories(har_env PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(har_env PRIVATE Optimizer Layer Tensor Quantization Rounding RNG LossType
        DataLoader)

add_executable(train_c_har_classifier train_c.c)
target_link_libraries(train_c_har_classifier PRIVATE har_env)

target_link_libraries(train_c_har_classifier PRIVATE
        Scratch
        DataLoaderApi
        DataLoader
        NPYLoaderApi
        NPYLoader

        Layer

        Conv1dApi
        Conv1d

        LinearApi
        Linear

        ReluApi
        Relu

        FlattenApi
        Flatten

        Pool1dApi
        MaxPool1d
        AvgPool1d

        QuantizationApi
        Quantization

        TensorApi
        Tensor
        Rounding

        TrainingLoopApi
        CalculateGradsSequential
        TrainingBatchDefault
        TrainingEpochDefault
        Optimizer
        LrScheduler
        BsScheduler

        LossFunction
        CrossEntropy

        SoftmaxApi
        Softmax

        Sgd
        SgdApi
        OptimizerApi

        InferenceApi

        StateDictApi
        LayerWeightsApi
        LayerQuant
        LayerCommon
        Distributions

        Common
        StorageApi
        RNG

        examples_shared
        har_mem_instrument
        RematScheduler
)

add_executable(train_c_har_classifier_adamw train_c_adamw.c)

target_link_libraries(train_c_har_classifier_adamw PRIVATE
        DataLoaderApi
        DataLoader
        NPYLoaderApi
        NPYLoader

        Layer

        Conv1dApi
        Conv1d

        LinearApi
        Linear

        ReluApi
        Relu

        FlattenApi
        Flatten

        Pool1dApi
        MaxPool1d
        AvgPool1d

        QuantizationApi
        Quantization

        TensorApi
        Tensor
        Rounding

        TrainingLoopApi
        CalculateGradsSequential
        TrainingBatchDefault
        TrainingEpochDefault
        Optimizer

        LossFunction
        CrossEntropy

        SoftmaxApi
        Softmax

        Sgd
        AdamW
        AdamWApi

        InferenceApi

        StateDictApi
        LayerWeightsApi
        LayerQuant
        LayerCommon
        Distributions

        Common
        StorageApi
        RNG

        examples_shared
        har_mem_instrument
)

add_executable(train_c_har_classifier_finetune train_c_finetune.c)

target_link_libraries(train_c_har_classifier_finetune PRIVATE
        Scratch
        DataLoaderApi
        DataLoader
        NPYLoaderApi
        NPYLoader

        Layer

        Conv1dApi
        Conv1d

        LinearApi
        Linear

        ReluApi
        Relu

        FlattenApi
        Flatten

        Pool1dApi
        MaxPool1d
        AvgPool1d

        QuantizationApi
        Quantization

        TensorApi
        Tensor
        Rounding

        TrainingLoopApi
        CalculateGradsSequential
        TrainingBatchDefault
        TrainingEpochDefault
        Optimizer
        OptimizerApi

        LossFunction
        CrossEntropy

        SoftmaxApi
        Softmax

        Sgd
        SgdApi

        InferenceApi

        StateDictApi
        LayerWeightsApi
        LayerQuant
        LayerCommon
        Distributions

        Serialize
        Deserialize
        SerialWire

        Common
        StorageApi
        RNG

        examples_shared
        har_mem_instrument
        RematScheduler
)

add_executable(train_c_continual train_c_continual.c)

target_link_libraries(train_c_continual PRIVATE
        DataLoaderApi
        DataLoader
        NPYLoaderApi
        NPYLoader

        Layer

        Conv1dApi
        Conv1d

        LinearApi
        Linear

        ReluApi
        Relu

        FlattenApi
        Flatten

        Pool1dApi
        MaxPool1d
        AvgPool1d

        QuantizationApi
        Quantization

        TensorApi
        Tensor
        Rounding

        TrainingLoopApi
        CalculateGradsSequential
        TrainingBatchDefault
        TrainingEpochDefault
        Optimizer

        LossFunction
        CrossEntropy

        SoftmaxApi
        Softmax

        Sgd
        SgdApi

        InferenceApi

        StateDictApi
        LayerWeightsApi
        LayerQuant
        LayerCommon
        Distributions

        Common
        StorageApi
        RNG

        PpcaReplay
        PpcaReplayApi
        PpcaReplaySerialize
        Axpby
        RowBroadcast
        JacobiEig
        ExecuteOp
        TensorConversion
        ArithmeticType

        examples_shared
        har_mem_instrument
)

add_executable(train_c_har_classifier_sym train_c_sym.c)
target_link_libraries(train_c_har_classifier_sym PRIVATE har_env)

target_link_libraries(train_c_har_classifier_sym PRIVATE
        DataLoaderApi
        DataLoader
        NPYLoaderApi
        NPYLoader

        Layer

        Conv1dApi
        Conv1d

        LinearApi
        Linear

        ReluApi
        Relu

        FlattenApi
        Flatten

        Pool1dApi
        MaxPool1d
        AvgPool1d

        ArithmeticType

        QuantizationApi
        Quantization

        TensorApi
        Tensor
        TensorConversion
        Rounding

        TrainingLoopApi
        CalculateGradsSequential
        TrainingBatchDefault
        TrainingEpochDefault
        Optimizer
        LrScheduler

        LossFunction
        CrossEntropy

        SoftmaxApi
        Softmax

        Sgd
        SgdApi

        InferenceApi

        StateDictApi
        LayerWeightsApi
        LayerQuant
        LayerCommon
        Distributions

        Serialize
        Deserialize
        SerialWire

        Common
        StorageApi
        RNG

        examples_shared
        har_mem_instrument
)

# The packed SYM/ASYM trainer: train_c_sym's library set (that order links under GNU ld in CI).
add_executable(train_c_sym_packed train_c_sym_packed.c)
target_link_libraries(train_c_sym_packed PRIVATE har_env)

target_link_libraries(train_c_sym_packed PRIVATE
        DataLoaderApi
        DataLoader
        NPYLoaderApi
        NPYLoader

        Layer

        Conv1dApi
        Conv1d

        LinearApi
        Linear

        ReluApi
        Relu

        FlattenApi
        Flatten

        Pool1dApi
        MaxPool1d
        AvgPool1d

        ArithmeticType

        QuantizationApi
        Quantization

        TensorApi
        Tensor
        TensorConversion
        Rounding

        TrainingLoopApi
        CalculateGradsSequential
        TrainingBatchDefault
        TrainingEpochDefault
        Optimizer
        LrScheduler

        LossFunction
        CrossEntropy

        SoftmaxApi
        Softmax

        Sgd
        SgdApi
        OptimizerApi

        InferenceApi

        StateDictApi
        LayerWeightsApi
        LayerQuant
        LayerCommon
        Distributions

        Serialize
        Deserialize
        SerialWire

        Common
        StorageApi
        RNG

        examples_shared
        har_mem_instrument
)

add_executable(train_c_har_classifier_bfp train_c_bfp.c)
target_link_libraries(train_c_har_classifier_bfp PRIVATE har_env)

target_link_libraries(train_c_har_classifier_bfp PRIVATE
        DataLoaderApi
        DataLoader
        NPYLoaderApi
        NPYLoader

        Layer

        Conv1dApi
        Conv1d

        LinearApi
        Linear

        ReluApi
        Relu

        FlattenApi
        Flatten

        Pool1dApi
        MaxPool1d
        AvgPool1d

        QuantLayerApi
        QuantizationLayer

        ArithmeticType

        QuantizationApi
        Quantization

        TensorApi
        Tensor
        TensorConversion
        Rounding

        TrainingLoopApi
        CalculateGradsSequential
        TrainingBatchDefault
        TrainingEpochDefault
        Optimizer
        LrScheduler

        LossFunction
        CrossEntropy

        SoftmaxApi
        Softmax

        Sgd
        SgdApi
        OptimizerApi

        InferenceApi

        StateDictApi
        LayerWeightsApi
        LayerQuant
        LayerCommon
        Distributions

        Serialize
        Deserialize
        SerialWire

        Common
        StorageApi
        RNG

        examples_shared
        har_mem_instrument
)

add_executable(train_c_har_residual train_c_residual.c)

target_link_libraries(train_c_har_residual PRIVATE
        Scratch
        DataLoaderApi
        DataLoader
        NPYLoaderApi
        NPYLoader

        Layer
        Model
        OpTable
        ModelGraphApi

        AddApi
        AddLayer

        Conv1dApi
        Conv1d

        LinearApi
        Linear

        ReluApi
        Relu

        FlattenApi
        Flatten

        Pool1dApi
        MaxPool1d
        AvgPool1d

        QuantizationApi
        Quantization

        TensorApi
        Tensor
        Rounding

        TrainingLoopApi
        CalculateGradsSequential
        TrainingBatchDefault
        TrainingEpochDefault
        Optimizer
        LrScheduler
        BsScheduler

        LossFunction
        CrossEntropy

        SoftmaxApi
        Softmax

        Sgd
        SgdApi

        InferenceApi

        StateDictApi
        LayerWeightsApi
        LayerQuant
        LayerCommon
        Distributions

        Common
        StorageApi
        RNG

        examples_shared
        RematScheduler
)
