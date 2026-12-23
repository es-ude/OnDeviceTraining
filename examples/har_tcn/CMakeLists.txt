add_executable(train_c_har_tcn train_c.c)

target_link_libraries(train_c_har_tcn PRIVATE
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

        BatchNorm1dApi
        BatchNorm1d

        DropoutApi
        Dropout

        LinearApi
        Linear

        ReluApi
        Relu

        FlattenApi
        Flatten

        GroupNormApi
        GroupNorm

        LastStepApi
        LastStep

        QuantLayerApi
        QuantizationLayer

        AdaptivePool1dApi
        AdaptiveAvgPool1d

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
        ParameterWalk
        LrScheduler

        LossFunction
        CrossEntropy

        SoftmaxApi
        Softmax

        Sgd
        SgdApi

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
        RematScheduler
)
