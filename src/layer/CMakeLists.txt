add_library(Conv1dWeightNorm Conv1dWeightNorm.c)
target_include_directories(Conv1dWeightNorm PUBLIC include)
target_link_libraries(Conv1dWeightNorm PRIVATE
        ArithmeticType
        Common
        ExecuteOp
        Quantization
        Rounding
        Tensor
        m
)

add_library(Conv1d Conv1d.c)
target_include_directories(Conv1d PUBLIC include)
target_link_libraries(Conv1d PRIVATE
        Conv1dWeightNorm
        Scratch
        Reduce
        DyadicScale
        SymAccumGuard
        SymGroupedWeight
        LayerExec
        RNG
        DTypes
        Tensor
        Arithmetic
        ArithmeticType
        ExecuteOp
        Mul
        Quantization
        Common
        Kernel
        SlidingWindow1d
        Conv1dKernel
        ConvTranspose1dKernel
)

add_library(Conv2d Conv2d.c)
target_include_directories(Conv2d PUBLIC include)
target_link_libraries(Conv2d PRIVATE
        Scratch
        LayerExec
        RNG
        DTypes
        Tensor
        Arithmetic
        ArithmeticType
        ExecuteOp
        Quantization
        Common
        Kernel
        SlidingWindow1d
        SlidingWindow2d
        SymGroupedWeight
        Conv2dKernel
)

add_library(Conv1dTransposed Conv1dTransposed.c)
target_include_directories(Conv1dTransposed PUBLIC include)
target_link_libraries(Conv1dTransposed PRIVATE
        Scratch
        Reduce
        DyadicScale
        SymAccumGuard
        SymGroupedWeight
        LayerExec
        RNG
        DTypes
        Tensor
        Arithmetic
        ArithmeticType
        ExecuteOp
        Mul
        Quantization
        Common
        Kernel
        SlidingWindow1d
        Conv1dKernel
        ConvTranspose1dKernel
)

add_library(MaxPool1d MaxPool1d.c)
target_include_directories(MaxPool1d PUBLIC include)
target_link_libraries(MaxPool1d PRIVATE
        DyadicScale
        LayerExec
        RNG
        DTypes
        Tensor
        Quantization
        Arithmetic
        ArithmeticType
        ExecuteOp
        Common
        Kernel
        SlidingWindow1d
        # Forward grows argmaxIndices on demand using reserveMemory.
        StorageApi
        m
)

add_library(AvgPool1d AvgPool1d.c)
target_include_directories(AvgPool1d PUBLIC include)
target_link_libraries(AvgPool1d PRIVATE
        DyadicScale
        LayerExec
        RNG
        DTypes
        Tensor
        Quantization
        Arithmetic
        ArithmeticType
        ExecuteOp
        Common
        Kernel
        SlidingWindow1d
        m
)

add_library(AdaptiveAvgPool1d AdaptiveAvgPool1d.c)
target_include_directories(AdaptiveAvgPool1d PUBLIC include)
target_link_libraries(AdaptiveAvgPool1d PRIVATE
        DyadicScale
        LayerExec
        RNG
        DTypes
        Tensor
        Quantization
        Arithmetic
        ArithmeticType
        ExecuteOp
        Common
        AdaptiveWindow1d
        m
)

add_library(GlobalAvgPool2d GlobalAvgPool2d.c)
target_include_directories(GlobalAvgPool2d PUBLIC include)
target_link_libraries(GlobalAvgPool2d PRIVATE
        Arithmetic
        ArithmeticType
        AvgPool1d
        Common
        Kernel
        Quantization
        RNG
        Rounding
        Tensor
)

add_library(Gelu Gelu.c)
target_include_directories(Gelu PUBLIC include)
target_link_libraries(Gelu PRIVATE
        ArithmeticType
        Common
        ExecuteOp
        LayerExec
        RNG
        Tensor
        m
)

add_library(ClsPosEmbed ClsPosEmbed.c)
target_include_directories(ClsPosEmbed PUBLIC include)
target_link_libraries(ClsPosEmbed PRIVATE
        Scratch
        Arithmetic
        ArithmeticType
        Common
        ExecuteOp
        LayerExec
        RNG
        Tensor
)

add_library(SelectToken SelectToken.c)
target_include_directories(SelectToken PUBLIC include)
target_link_libraries(SelectToken PRIVATE
        Arithmetic
        Common
        RNG
        Tensor
)

add_library(LastStep LastStep.c)
target_include_directories(LastStep PUBLIC include)
target_link_libraries(LastStep PRIVATE
        Arithmetic
        Common
        DTypes
        DyadicScale
        LayerExec
        Quantization
        RNG
        Rounding
        Tensor
        TensorConversion
)

add_library(MultiHeadAttention MultiHeadAttention.c)
target_include_directories(MultiHeadAttention PUBLIC include)
target_link_libraries(MultiHeadAttention PRIVATE
        Scratch
        Arithmetic
        ArithmeticType
        AttentionKernel
        Common
        ExecuteOp
        GemmFloat32
        LayerExec
        Reduce
        RNG
        Tensor
        m
)

add_library(Dropout Dropout.c)
target_include_directories(Dropout PUBLIC include)
target_link_libraries(Dropout PRIVATE
        DyadicScale
        DTypes
        Tensor
        TensorConversion
        Quantization
        Layer
        ArithmeticType
        Common
        Bernoulli
        Rounding
        LayerExec
        RNG
        m
)

add_library(LayerNorm LayerNorm.c)
target_include_directories(LayerNorm PUBLIC include)
target_link_libraries(LayerNorm PRIVATE
        Scratch
        PairwiseSum
        DyadicScale
        LayerExec
        RNG
        DTypes
        Tensor
        TensorConversion
        Quantization
        Add
        Sub
        Mul
        Div
        Reduce
        Arithmetic
        ArithmeticType
        ExecuteOp
        Rounding
        Layer
        Common
)

add_library(GroupNorm GroupNorm.c)
target_include_directories(GroupNorm PUBLIC include)
target_link_libraries(GroupNorm PRIVATE
        Scratch
        PairwiseSum
        DyadicScale
        LayerExec
        RNG
        DTypes
        Tensor
        Quantization
        Add
        Sub
        Mul
        Div
        MinMax
        Reduce
        Arithmetic
        ArithmeticType
        ExecuteOp
        Rounding
        Layer
        Common
)

add_library(BatchNorm1d BatchNorm1d.c)
target_include_directories(BatchNorm1d PUBLIC include)
target_link_libraries(BatchNorm1d PRIVATE
        LayerExec
        PairwiseSum
        RNG
        DTypes
        Tensor
        Quantization
        Add
        Sub
        Mul
        Div
        Reduce
        Arithmetic
        ArithmeticType
        ExecuteOp
        Rounding
        Layer
        Common
)

add_library(LayerExec LayerExec.c)
target_include_directories(LayerExec PUBLIC include)
target_link_libraries(LayerExec PRIVATE
        RNG
        Common
)

add_library(Layer Layer.c)
target_include_directories(Layer PUBLIC include)
target_link_libraries(Layer PRIVATE
        DTypes
        Tensor
        Arithmetic
        ArithmeticType
        Common
        ExecuteOp
        Linear
        Relu
        Conv1d
        Conv1dTransposed
        Conv2d
        MaxPool1d
        AvgPool1d
        AdaptiveAvgPool1d
        GlobalAvgPool2d
        Gelu
        ClsPosEmbed
        SelectToken
        MultiHeadAttention
        LastStep
        Softmax
        Flatten
        QuantizationLayer
        Dropout
        LayerNorm
        GroupNorm
        BatchNorm1d
        Rounding
)

add_library(Model Model.c)
target_include_directories(Model PUBLIC include)
target_link_libraries(Model PRIVATE
        OpTable
        LossType
        Layer
        Common
        Tensor
        Rounding
        StorageApi
)

add_library(OpTable OpTable.c)
target_include_directories(OpTable PUBLIC include)
target_link_libraries(OpTable PRIVATE
        LayerExec
        Scratch
        Linear
        Conv1d
        Conv1dTransposed
        Conv2d
        Gelu
        ClsPosEmbed
        MultiHeadAttention
        AddLayer
        MaxPool1d
        AvgPool1d
        AdaptiveAvgPool1d
        GlobalAvgPool2d
        Softmax
        QuantizationLayer
        LayerNorm
        GroupNorm
        BatchNorm1d
        ExecuteOp
        Kernel
        SymGroupedWeight
        SymAccumGuard
        Mul
        BfpSoftmaxExp
        RNG
        ArithmeticType
        Layer
        Tensor
        Quantization
        DyadicScale
        Rounding
        Common
)

add_library(Linear Linear.c)
target_include_directories(Linear PUBLIC include)
target_link_libraries(Linear PRIVATE
        Scratch
        Reduce
        DyadicScale
        Matmul
        SymAccumGuard
        SymGroupedWeight
        LayerExec
        RNG
        DTypes
        Tensor
        Arithmetic
        ArithmeticType
        ExecuteOp
        Quantization
        Layer
        Common
)

add_library(QuantizationLayer QuantizationLayer.c)
target_include_directories(QuantizationLayer PUBLIC include)
target_link_libraries(QuantizationLayer PRIVATE
        Common
        Quantization
        ArithmeticType
        Rounding
        Tensor
        ExecuteOp
        LayerExec
        RNG
)

add_library(AddLayer AddLayer.c)
target_include_directories(AddLayer PUBLIC include)
target_link_libraries(AddLayer PRIVATE
        Scratch
        Layer
        LayerExec
        RNG
        DTypes
        Tensor
        Quantization
        ArithmeticType
        ExecuteOp
        SymGroupFold
        DyadicScale
        Rounding
        Common
)

add_library(Relu Relu.c)
target_include_directories(Relu PUBLIC include)
target_link_libraries(Relu PRIVATE
        DyadicScale
        DTypes
        Tensor
        TensorConversion
        Quantization
        Arithmetic
        ArithmeticType
        Comparison
        Layer
        Common
        Rounding
)

add_library(Softmax Softmax.c)
target_include_directories(Softmax PUBLIC include)
target_link_libraries(Softmax PRIVATE
        Scratch
        LayerExec
        RNG
        DTypes
        Tensor
        Arithmetic
        ArithmeticType
        BfpSoftmaxExp
        ExecuteOp
        Quantization
        Layer
        Common
)

add_library(Flatten Flatten.c)
target_include_directories(Flatten PUBLIC include)
target_link_libraries(Flatten PRIVATE
        DyadicScale
        DTypes
        Tensor
        TensorConversion
        Quantization
        Arithmetic
        Layer
        Common
        Rounding
)

add_library(CommonLayerLibs INTERFACE)
target_link_libraries(CommonLayerLibs INTERFACE
        Layer
        Linear
        Relu
        Conv1d
        Conv1dTransposed
        Conv2d
        MaxPool1d
        AvgPool1d
        AdaptiveAvgPool1d
        GlobalAvgPool2d
        Gelu
        ClsPosEmbed
        SelectToken
        MultiHeadAttention
        LastStep
        Softmax
        Flatten
        QuantizationLayer
        Dropout
        LayerNorm
        GroupNorm
        BatchNorm1d
        AddLayer
        Rounding
        Tensor
        Sgd
        Common
)

