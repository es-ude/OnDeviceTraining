add_library(Conv1dApi Conv1dApi.c)
target_include_directories(Conv1dApi PUBLIC include)
target_link_libraries(Conv1dApi PRIVATE
        ArithmeticType
        Common
        Conv1d
        Conv1dWeightNorm
        ExecuteOp
        Distributions
        Kernel
        Layer
        LayerCommon
        LayerQuant
        Quantization
        QuantizationApi
        Rounding
        StorageApi
        Tensor
        TensorApi
)

add_library(Conv2dApi Conv2dApi.c)
target_include_directories(Conv2dApi PUBLIC include)
target_link_libraries(Conv2dApi PRIVATE
        ArithmeticType
        Common
        Conv2d
        Distributions
        ExecuteOp
        Kernel
        Layer
        LayerCommon
        LayerQuant
        Quantization
        QuantizationApi
        Rounding
        StorageApi
        Tensor
        TensorApi
)

add_library(LinearApi LinearApi.c)
target_include_directories(LinearApi PUBLIC include)
target_link_libraries(LinearApi PRIVATE
        ArithmeticType
        Tensor
        TensorApi
        QuantizationApi
        Rounding
        Layer
        Linear
        LayerCommon
        LayerQuant
        Distributions
        Common
        StorageApi
)

add_library(AddApi AddApi.c)
target_include_directories(AddApi PUBLIC include)
target_link_libraries(AddApi PRIVATE
        AddLayer
        Layer
        LayerQuant
        StorageApi
        TensorApi
        QuantizationApi
        ArithmeticType
        ExecuteOp
        Quantization
        Rounding
        Tensor
        Common
)

add_library(ReluApi ReluApi.c)
target_include_directories(ReluApi PUBLIC include)
target_link_libraries(ReluApi PRIVATE
        ArithmeticType
        Tensor
        Rounding
        Layer
        Relu
        LayerQuant
        Quantization
        Common
        StorageApi
        TensorApi
)

add_library(SoftmaxApi SoftmaxApi.c)
target_include_directories(SoftmaxApi PUBLIC include)
target_link_libraries(SoftmaxApi PRIVATE
        ArithmeticType
        BfpSoftmaxExp
        Common
        Layer
        LayerQuant
        Quantization
        Rounding
        Softmax
        StorageApi
        Tensor
        TensorApi
)

add_library(FlattenApi FlattenApi.c)
target_include_directories(FlattenApi PUBLIC include)
target_link_libraries(FlattenApi PRIVATE
        Tensor
        Rounding
        Layer
        Common
        StorageApi
)

add_library(Conv1dTransposedApi Conv1dTransposedApi.c)
target_include_directories(Conv1dTransposedApi PUBLIC include)
target_link_libraries(Conv1dTransposedApi PRIVATE
        ArithmeticType
        Common
        Conv1dTransposed
        Distributions
        Kernel
        Layer
        LayerCommon
        LayerQuant
        Quantization
        QuantizationApi
        Rounding
        StorageApi
        Tensor
        TensorApi
)

add_library(Pool1dApi Pool1dApi.c)
target_include_directories(Pool1dApi PUBLIC include)
target_link_libraries(Pool1dApi PRIVATE
        ArithmeticType
        AvgPool1d
        Common
        Kernel
        Layer
        LayerQuant
        MaxPool1d
        Quantization
        QuantizationApi
        Rounding
        SlidingWindow1d
        StorageApi
        Tensor
        TensorApi
)

add_library(AdaptivePool1dApi AdaptivePool1dApi.c)
target_include_directories(AdaptivePool1dApi PUBLIC include)
target_link_libraries(AdaptivePool1dApi PRIVATE
        AdaptiveAvgPool1d
        ArithmeticType
        Common
        Layer
        LayerQuant
        Quantization
        QuantizationApi
        Rounding
        StorageApi
        TensorApi
)

add_library(ClsPosEmbedApi ClsPosEmbedApi.c)
target_include_directories(ClsPosEmbedApi PUBLIC include)
target_link_libraries(ClsPosEmbedApi PRIVATE
        ArithmeticType
        ClsPosEmbed
        Common
        Distributions
        Layer
        LayerCommon
        LayerQuant
        Quantization
        QuantizationApi
        RNG
        StorageApi
        Tensor
        TensorApi
)

add_library(MultiHeadAttentionApi MultiHeadAttentionApi.c)
target_include_directories(MultiHeadAttentionApi PUBLIC include)
target_link_libraries(MultiHeadAttentionApi PRIVATE
        ArithmeticType
        Common
        ExecuteOp
        Layer
        LayerCommon
        LayerQuant
        MultiHeadAttention
        Quantization
        QuantizationApi
        RNG
        StorageApi
        Tensor
        TensorApi
)

add_library(SelectTokenApi SelectTokenApi.c)
target_include_directories(SelectTokenApi PUBLIC include)
target_link_libraries(SelectTokenApi PRIVATE
        Common
        Layer
        LayerQuant
        Quantization
        SelectToken
        StorageApi
        Tensor
        TensorApi
)

add_library(LastStepApi LastStepApi.c)
target_include_directories(LastStepApi PUBLIC include)
target_link_libraries(LastStepApi PRIVATE
        Common
        LastStep
        Layer
        LayerQuant
        Quantization
        StorageApi
        Tensor
        TensorApi
)

add_library(GeluApi GeluApi.c)
target_include_directories(GeluApi PUBLIC include)
target_link_libraries(GeluApi PRIVATE
        ArithmeticType
        Common
        Gelu
        Layer
        LayerQuant
        Quantization
        StorageApi
        Tensor
        TensorApi
)

add_library(GlobalPool2dApi GlobalPool2dApi.c)
target_include_directories(GlobalPool2dApi PUBLIC include)
target_link_libraries(GlobalPool2dApi PRIVATE
        ArithmeticType
        Common
        GlobalAvgPool2d
        Layer
        LayerQuant
        Quantization
        QuantizationApi
        StorageApi
        Tensor
        TensorApi
)

add_library(DropoutApi DropoutApi.c)
target_include_directories(DropoutApi PUBLIC include)
target_link_libraries(DropoutApi PRIVATE
        Tensor
        Layer
        Dropout
        ArithmeticType
        Common
        Rounding
        StorageApi
        TensorApi
)

add_library(LayerNormApi LayerNormApi.c)
target_include_directories(LayerNormApi PUBLIC include)
target_link_libraries(LayerNormApi PRIVATE
        ArithmeticType
        Tensor
        TensorApi
        QuantizationApi
        Rounding
        Layer
        LayerCommon
        LayerNorm
        LayerQuant
        Common
        StorageApi
)

add_library(GroupNormApi GroupNormApi.c)
target_include_directories(GroupNormApi PUBLIC include)
target_link_libraries(GroupNormApi PRIVATE
        ArithmeticType
        Tensor
        TensorApi
        QuantizationApi
        Rounding
        Layer
        GroupNorm
        LayerCommon
        LayerQuant
        Common
        StorageApi
)

add_library(BatchNorm1dApi BatchNorm1dApi.c)
target_include_directories(BatchNorm1dApi PUBLIC include)
target_link_libraries(BatchNorm1dApi PRIVATE
        ArithmeticType
        Tensor
        TensorApi
        QuantizationApi
        Rounding
        Layer
        BatchNorm1d
        LayerCommon
        LayerQuant
        Common
        StorageApi
        m
)

add_library(QuantLayerApi QuantLayerApi.c)
target_include_directories(QuantLayerApi PUBLIC include)
target_link_libraries(QuantLayerApi PRIVATE
        Common
        Layer
        LayerQuant
        Quantization
        QuantizationLayer
        Rounding
        StorageApi
        Tensor
        TensorApi
)
