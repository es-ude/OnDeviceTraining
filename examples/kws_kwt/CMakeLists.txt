add_executable(train_c_kws_kwt train_c.c)

target_link_libraries(train_c_kws_kwt PRIVATE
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

        ClsPosEmbedApi
        ClsPosEmbed

        MultiHeadAttentionApi
        MultiHeadAttention

        LayerNormApi
        LayerNorm

        LinearApi
        Linear

        GeluApi
        Gelu

        SelectTokenApi
        SelectToken

        SoftmaxApi
        Softmax

        QuantizationApi
        Quantization

        TensorApi
        Tensor
        Rounding

        TrainingLoopApi
        CalculateGradsSequential
        TrainingBatchDefault
        TrainingEpochDefault
        RematScheduler
        RematPlan
        Optimizer
        OptimizerApi
        ParameterWalk
        LrScheduler

        LossFunction
        CrossEntropy

        AdamW
        AdamWApi

        InferenceApi

        LayerQuant
        LayerCommon
        Distributions

        Common
        StorageApi
        RNG

        examples_shared
)
