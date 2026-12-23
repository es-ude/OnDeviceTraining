add_library(Optimizer Optimizer.c)
target_include_directories(Optimizer PUBLIC include)
target_link_libraries(Optimizer PRIVATE
        LossType
        DyadicScale
        Quantization
        Rounding
        Layer
        ParameterWalk
        Tensor
        Common
        OdtHook
        # The vtable rows reference sgdStepM/sgdGetLr/sgdSetLr and
        # adamWStep/adamWGetLr/adamWSetLr. Both libraries are linked HERE so no
        # Optimizer consumer has to list them after Optimizer itself: CMake
        # propagates static-lib PRIVATE deps to final links, after the
        # library, which is the order GNU ld needs.
        Sgd
        AdamW
)

# The one trainable-parameter walk (optimizer order + roles). Its own library so Optimizer
# and OptimizerApi both link it without either depending on the other.
add_library(ParameterWalk ParameterWalk.c)
target_include_directories(ParameterWalk PUBLIC include)
target_link_libraries(ParameterWalk PRIVATE
        LossType
        Layer
        Linear
        Conv1d
        Conv1dTransposed
        Conv2d
        LayerNorm
        GroupNorm
        BatchNorm1d
        ClsPosEmbed
        MultiHeadAttention
        ArithmeticType
        ExecuteOp
        Quantization
        Rounding
        Tensor
        Common
)

add_library(OptimizerKeys OptimizerKeys.c)
target_include_directories(OptimizerKeys PUBLIC include)
target_link_libraries(OptimizerKeys PRIVATE
        RNG
)

# UpdateOp.c: the update ops' chunked, fixed-stack path (UpdateOp.h), its own translation unit so
# the kernels it runs are the bodies executeOp runs.
add_library(Sgd Sgd.c UpdateOp.c)
target_include_directories(Sgd PUBLIC include)
target_link_libraries(Sgd PRIVATE
        LossType
        OptimizerKeys
        RNG
        DTypes
        Tensor
        # the integer momentum store on BFP state (momentumStoreBfpInPlace), and the chunked
        # update ops' unpack and pack
        TensorConversion
        Quantization
        Rounding
        DyadicScale
        Arithmetic
        ArithmeticType
        ExecuteOp
        Layer
        Common
        m # bfpScalarFromFloat (frexpf, roundf) at sgdInit
)

add_library(AdamW AdamW.c)
target_include_directories(AdamW PUBLIC include)
target_link_libraries(AdamW PRIVATE
        LossType
        OptimizerKeys
        RNG
        DTypes
        Tensor
        Mul
        PointwiseFused
        ArithmeticType
        ExecuteOp
        Layer
        Common
        m
)
# The double scalar composition (1-beta, 1-lr*wd, -(lr/bc1)) is the
# torch-parity contract. GCC ignores `#pragma STDC FP_CONTRACT` and its
# default (-ffp-contract=fast) would contract 1.0 - lr*wd into fma on ARM
# (PointwiseFused precedent, verified arm-none-eabi-gcc 10.3 / Cortex-M4F).
target_compile_options(AdamW PRIVATE -ffp-contract=off)

add_library(LrScheduler LrScheduler.c)
target_include_directories(LrScheduler PUBLIC include)
target_link_libraries(LrScheduler PRIVATE
        LossType
        Optimizer
        # #327: PRIVATE-everywhere convention (docs/conventions) - Optimizer.h
        # transitively includes Layer.h/Tensor.h/Quantization.h/Rounding.h;
        # Optimizer's own links to those are PRIVATE, so consumers must list
        # the header-owning targets too (same precedent as Sgd's own deps).
        Layer
        Tensor
        Arithmetic
        Rounding
        Common
        m
)

add_library(BsScheduler BsScheduler.c)
target_include_directories(BsScheduler PUBLIC include)
target_link_libraries(BsScheduler PRIVATE
        LossType
        Optimizer
        DataLoader
        # #327 PRIVATE-everywhere convention (docs/conventions): Optimizer.h and
        # DataLoader.h transitively include Layer.h/Tensor.h/Dataset.h/
        # Quantization.h/Rounding.h; their owners' links are PRIVATE, so this
        # consumer lists the header-owning targets itself (LrScheduler precedent).
        Layer
        Tensor
        Arithmetic
        Rounding
        Common
        m
)
