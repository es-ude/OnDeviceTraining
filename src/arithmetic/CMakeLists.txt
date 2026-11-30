add_library(Scratch Scratch.c)
target_include_directories(Scratch PUBLIC include)
target_link_libraries(Scratch PRIVATE Common)

add_library(Add Add.c)
target_include_directories(Add PUBLIC include)
target_link_libraries(Add PRIVATE
        Scratch
        Tensor
        DTypes
        Arithmetic
        TensorConversion
        Common
        Rounding
)

add_library(Arithmetic Arithmetic.c)
target_include_directories(Arithmetic PUBLIC include)
target_link_libraries(Arithmetic PRIVATE
        Tensor
        DTypes
        Common
        Rounding
)

add_library(ArithmeticType ArithmeticType.c)
target_include_directories(ArithmeticType PUBLIC include)
target_link_libraries(ArithmeticType PRIVATE
        Quantization
        Rounding
)

add_library(AttentionKernel AttentionKernel.c)
target_include_directories(AttentionKernel PUBLIC include)
target_link_libraries(AttentionKernel PRIVATE
        GemmFloat32
        m
)

add_library(Axpby Axpby.c)
target_include_directories(Axpby PUBLIC include)
target_link_libraries(Axpby PRIVATE
        Tensor
        DTypes
        Arithmetic
        Common
        Rounding
)

add_library(BfpSoftmaxExp BfpSoftmaxExp.c)
target_include_directories(BfpSoftmaxExp PUBLIC include)
target_link_libraries(BfpSoftmaxExp PRIVATE
        RNG
        Common
)

add_library(Comparison Comparison.c)
target_include_directories(Comparison PUBLIC include)
target_link_libraries(Comparison PRIVATE
        Tensor
        DTypes
        TensorConversion
        Quantization
        Common
        Rounding
)

add_library(Distributions Distributions.c)
target_include_directories(Distributions PUBLIC include)
target_link_libraries(Distributions PUBLIC RNG PRIVATE
        Common
        m
        Tensor
        DTypes
        Quantization
        Rounding
)

add_library(Div Div.c)
target_include_directories(Div PUBLIC include)
target_link_libraries(Div PRIVATE
        DyadicScale
        Tensor
        DTypes
        Common
        Rounding
)

add_library(JacobiEig JacobiEig.c)
target_include_directories(JacobiEig PUBLIC include)
target_link_libraries(JacobiEig PRIVATE
        m
        Common
        Tensor
        Reduce
        Rounding
)

add_library(Kernel Kernel.c)
target_include_directories(Kernel PUBLIC include)
target_link_libraries(Kernel PRIVATE
        Tensor
        DTypes
        Arithmetic
        Common
        Layer
)

add_library(GemmFloat32 GemmFloat32.c)
target_include_directories(GemmFloat32 PUBLIC include)
target_link_libraries(GemmFloat32 PRIVATE StorageApi)
# Off 64-bit hosts only. AUTO leaves the choice to GemmFloat32.c (the tile on a Cortex-M core with
# an FPU); ON and OFF force the tile or the direct loop.
# ODT_GEMM_TILE_MODE is the validated, upper-cased value from OdtOptions.cmake.
if(ODT_GEMM_TILE_MODE STREQUAL "ON")
    target_compile_definitions(GemmFloat32 PRIVATE ODT_GEMM_TILE=1)
elseif(ODT_GEMM_TILE_MODE STREQUAL "OFF")
    target_compile_definitions(GemmFloat32 PRIVATE ODT_GEMM_TILE=0)
endif()
# The bit-identity to matmulFloat32Reference needs separate rounding of a*b: a host preset's
# -ffp-contract=fast would fuse acc += a*b into an FMA on arm64 hosts (x86-64 has no FMA by default).
# ODT_GEMM_FP_CONTRACT (examples_release_v3 only) allows the fusion and gives up the bit identity.
if(NOT ODT_GEMM_FP_CONTRACT)
    set_source_files_properties(GemmFloat32.c PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
endif()

add_library(Matmul Matmul.c)
target_include_directories(Matmul PUBLIC include)
target_link_libraries(Matmul PRIVATE
        GemmFloat32
        DyadicScale
        SymAccumGuard
        SymGroupedWeight
        Common
        Tensor
        DTypes
        Mul
        Rounding
        Quantization
        m
)

# Never linked by a layer: only the tests, the bench and the ODT_MATMUL_REFERENCE route use it.
add_library(MatmulReference MatmulReference.c)
target_include_directories(MatmulReference PUBLIC include)
target_link_libraries(MatmulReference PRIVATE
        Arithmetic
        Mul
        Common
        Tensor
        DTypes
        Quantization
        Rounding
)
if(ODT_MATMUL_REFERENCE)
    target_link_libraries(Matmul PRIVATE MatmulReference)
    target_compile_definitions(Matmul PRIVATE ODT_MATMUL_REFERENCE)
endif()

add_library(Mul Mul.c)
target_include_directories(Mul PUBLIC include)
target_link_libraries(Mul PRIVATE
        DyadicScale
        SymAccumGuard
        Tensor
        DTypes
        Arithmetic
        Common
        Rounding
)

add_library(MinMax MinMax.c)
target_include_directories(MinMax PUBLIC include)
target_link_libraries(MinMax PRIVATE
        Tensor
        DTypes
        Common
)

add_library(Reduce Reduce.c)
target_include_directories(Reduce PUBLIC include)
target_link_libraries(Reduce PRIVATE m Common DyadicScale Div Sub Add Mul Square Arithmetic PairwiseSum Tensor DTypes Quantization Rounding)

add_library(RowBroadcast RowBroadcast.c)
target_include_directories(RowBroadcast PUBLIC include)
target_link_libraries(RowBroadcast PRIVATE
        Common
        Tensor
        DTypes
        Quantization
        Rounding
)

add_library(Rounding Rounding.c)
target_include_directories(Rounding PUBLIC include)
# RNG PUBLIC (as on Distributions): Rounding.h inlines the SR draw, so every includer needs RNG.h
target_link_libraries(Rounding PUBLIC RNG PRIVATE
        m
        Common
)


add_library(Square Square.c)
target_include_directories(Square PUBLIC include)
target_link_libraries(Square PRIVATE Common)

add_library(Sub Sub.c)
target_include_directories(Sub PUBLIC include)
target_link_libraries(Sub PRIVATE Common)

add_library(SlidingWindow1d SlidingWindow1d.c)
target_include_directories(SlidingWindow1d PUBLIC include)
target_link_libraries(SlidingWindow1d PRIVATE
        Kernel
        Common
)

add_library(SlidingWindow2d SlidingWindow2d.c)
target_include_directories(SlidingWindow2d PUBLIC include)
target_link_libraries(SlidingWindow2d PRIVATE
        SlidingWindow1d
        Common
)

add_library(AdaptiveWindow1d AdaptiveWindow1d.c)
target_include_directories(AdaptiveWindow1d PUBLIC include)
target_link_libraries(AdaptiveWindow1d PRIVATE
        Common
)

add_library(Conv1dKernel Conv1dKernel.c)
target_include_directories(Conv1dKernel PUBLIC include)
target_link_libraries(Conv1dKernel PRIVATE
        DyadicScale
        SymAccumGuard
        SymGroupFold
        SymGroupedWeight
        Tensor
        Kernel
        SlidingWindow1d
        Mul
        Rounding
        Quantization
        Common
        m
)

add_library(Conv2dKernel Conv2dKernel.c Conv2dGradKernel.c)
target_include_directories(Conv2dKernel PUBLIC include)
target_link_libraries(Conv2dKernel PRIVATE
        Reduce
        DyadicScale
        SymAccumGuard
        SymGroupFold
        SymGroupedWeight
        Tensor
        Kernel
        SlidingWindow2d
        SlidingWindow1d
        Mul
        Rounding
        Quantization
        Common
        m
)

add_library(ConvTranspose1dKernel ConvTranspose1dKernel.c)
target_include_directories(ConvTranspose1dKernel PUBLIC include)
target_link_libraries(ConvTranspose1dKernel PRIVATE
        DyadicScale
        SymAccumGuard
        SymGroupFold
        SymGroupedWeight
        Tensor
        Kernel
        SlidingWindow1d
        Mul
        Rounding
        Quantization
        Common
        m
)

add_library(ExecuteOp ExecuteOp.c)
target_include_directories(ExecuteOp PUBLIC include)
target_link_libraries(ExecuteOp PRIVATE
        Scratch
        DyadicScale
        Tensor
        Quantization
        ArithmeticType
        TensorConversion
        Add
        Rounding
        RNG
        Common
)

add_library(PointwiseFused PointwiseFused.c)
target_include_directories(PointwiseFused PUBLIC include)
target_link_libraries(PointwiseFused PRIVATE
        Tensor
        Common
        m
        Rounding
)
# Rounding order is the torch-parity contract. The in-source pragma is NOT
# enough: GCC ignores `#pragma STDC FP_CONTRACT` and its default
# (-ffp-contract=fast) fuses a+t*c into vfma on ARM (verified on
# arm-none-eabi-gcc 10.3 / Cortex-M4F) — invisible on x86-64 CI, which
# cannot contract without -mfma. The flag binds on both GCC and Clang.
target_compile_options(PointwiseFused PRIVATE -ffp-contract=off)
# Latent instruction counters (ODT_MEM_PROFILE pattern, src/userApi/CMakeLists.txt:43):
# the define must sit on the LIBRARY (a test-target define is inert); PUBLIC so
# guarded test TUs inherit it through the link edge.
target_compile_definitions(PointwiseFused PUBLIC
        $<$<BOOL:${ODT_TRACK_INSTRUCTIONS}>:TRACK_INSTRUCTIONS>)

# Header-only cascade (pairwise) float32 sum of the FLOAT32 reductions.
add_library(PairwiseSum INTERFACE)
target_include_directories(PairwiseSum INTERFACE include)

# Header-only SYM int32 accumulator guard (static bound + checked accumulate).
add_library(SymAccumGuard INTERFACE)
target_include_directories(SymAccumGuard INTERFACE include)
target_link_libraries(SymAccumGuard INTERFACE Mul Tensor DTypes Common)

# Grouped-scale SYM fold: int32-only multiply-shift + per-kernel group-fold setup.
add_library(SymGroupFold SymGroupFold.c)
target_include_directories(SymGroupFold PUBLIC include)
target_link_libraries(SymGroupFold PRIVATE
        DyadicScale
        SymAccumGuard
        Quantization
        RNG
        Common
)

# Header-only grouped-weight ctx of the SYM GEMM-family kernels (group config +
# code domain, the layers' builder and the kernels' operand range).
add_library(SymGroupedWeight INTERFACE)
target_include_directories(SymGroupedWeight INTERFACE include)
target_link_libraries(SymGroupedWeight INTERFACE SymAccumGuard Tensor Quantization Common)
