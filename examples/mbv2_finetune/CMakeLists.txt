add_executable(train_c_mbv2 train_c.c mbv2_run.c mbv2_train.c mbv2_mem.c
        mbv2_model.c)

target_link_libraries(train_c_mbv2 PRIVATE
        DataLoaderApi
        DataLoader
        NPYLoaderApi
        NPYLoader

        Layer
        LayerConfigAccess
        Model
        OpTable
        ModelGraphApi

        AddApi
        AddLayer

        Conv2dApi
        Conv2d

        QuantLayerApi
        QuantizationLayer

        DropoutApi
        Dropout

        LinearApi
        Linear

        ReluApi
        Relu

        FlattenApi
        Flatten

        GlobalPool2dApi
        GlobalAvgPool2d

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
        OptimizerApi
        ParameterWalk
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

        Common
        StorageApi
        MemProfile
        RematScheduler
        RematPlan
        GemmFloat32
        RNG

        examples_shared
)
