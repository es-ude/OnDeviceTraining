add_library(SerialWire SerialWire.c)
target_include_directories(SerialWire PUBLIC include)
target_link_libraries(SerialWire PRIVATE
        Common
)

add_library(Serialize Serialize.c)
target_include_directories(Serialize PUBLIC include)
target_link_libraries(Serialize PRIVATE
        LossType
        Model
        DyadicScale
        Common
        SerialWire
        Tensor
        Quantization
        Rounding
        ArithmeticType

        Layer

        AdaptiveAvgPool1d
        GlobalAvgPool2d
        Gelu
        ClsPosEmbed
        SelectToken
        MultiHeadAttention
        LastStep
        AddLayer
        AvgPool1d
        BatchNorm1d
        Conv1d
        Conv1dTransposed
        Conv2d
        Dropout
        GroupNorm
        Kernel
        LayerNorm
        Linear
        MaxPool1d
        QuantizationLayer
)

add_library(Deserialize Deserialize.c)
target_include_directories(Deserialize PUBLIC include)
target_link_libraries(Deserialize PRIVATE
        LossType
        Model
        DyadicScale
        Common
        SerialWire
        Tensor
        Quantization
        Rounding
        ArithmeticType
        StorageApi

        Layer

        AdaptiveAvgPool1d
        GlobalAvgPool2d
        Gelu
        ClsPosEmbed
        SelectToken
        MultiHeadAttention
        LastStep
        AddLayer
        AvgPool1d
        BatchNorm1d
        Conv1d
        Conv1dTransposed
        Conv2d
        Dropout
        GroupNorm
        Kernel
        LayerNorm
        Linear
        MaxPool1d
        QuantizationLayer
)