find_package(Python3 REQUIRED COMPONENTS Interpreter)

set(GEN_CONV1D_KERNEL_HEADER ${CMAKE_CURRENT_BINARY_DIR}/expected_conv1d_kernel.h)
add_custom_command(
        OUTPUT ${GEN_CONV1D_KERNEL_HEADER}
        COMMAND uv run ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_conv1d_kernel.py
                --out ${GEN_CONV1D_KERNEL_HEADER}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_conv1d_kernel.py
        COMMENT "Generating expected_conv1d_kernel.h via PyTorch"
        VERBATIM
)
add_custom_target(generate_expected_conv1d_kernel
        DEPENDS ${GEN_CONV1D_KERNEL_HEADER})

set(GEN_CONVT_1D_KERNEL_HEADER ${CMAKE_CURRENT_BINARY_DIR}/expected_conv_transpose_1d_kernel.h)
add_custom_command(
        OUTPUT ${GEN_CONVT_1D_KERNEL_HEADER}
        COMMAND uv run ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_conv_transpose_1d_kernel.py
                --out ${GEN_CONVT_1D_KERNEL_HEADER}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_conv_transpose_1d_kernel.py
        COMMENT "Generating expected_conv_transpose_1d_kernel.h via PyTorch"
        VERBATIM
)
add_custom_target(generate_expected_conv_transpose_1d_kernel
        DEPENDS ${GEN_CONVT_1D_KERNEL_HEADER})

set(GEN_CONVT1D_GROUPED_FOLD_HEADER ${CMAKE_CURRENT_BINARY_DIR}/expected_convT1d_grouped_fold.h)
add_custom_command(
        OUTPUT ${GEN_CONVT1D_GROUPED_FOLD_HEADER}
        COMMAND uv run ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_convT1d_grouped_fold.py
                --out ${GEN_CONVT1D_GROUPED_FOLD_HEADER}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_convT1d_grouped_fold.py
                ${CMAKE_CURRENT_SOURCE_DIR}/../goldgen/sym_gold.py
                ${CMAKE_CURRENT_SOURCE_DIR}/../goldgen/dyadic_scale.py
        COMMENT "Generating expected_convT1d_grouped_fold.h (Python-int fold reference)"
        VERBATIM
)
add_custom_target(generate_expected_convT1d_grouped_fold
        DEPENDS ${GEN_CONVT1D_GROUPED_FOLD_HEADER})

set(GEN_CONV1D_GROUPED_FOLD_HEADER ${CMAKE_CURRENT_BINARY_DIR}/expected_conv1d_grouped_fold.h)
add_custom_command(
        OUTPUT ${GEN_CONV1D_GROUPED_FOLD_HEADER}
        COMMAND uv run ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_conv1d_grouped_fold.py
                --out ${GEN_CONV1D_GROUPED_FOLD_HEADER}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_conv1d_grouped_fold.py
                ${CMAKE_CURRENT_SOURCE_DIR}/../goldgen/sym_gold.py
                ${CMAKE_CURRENT_SOURCE_DIR}/../goldgen/dyadic_scale.py
        COMMENT "Generating expected_conv1d_grouped_fold.h (Python-int fold reference)"
        VERBATIM
)
add_custom_target(generate_expected_conv1d_grouped_fold
        DEPENDS ${GEN_CONV1D_GROUPED_FOLD_HEADER})

set(GEN_GROUP_MATMUL_HEADER ${CMAKE_CURRENT_BINARY_DIR}/expected_group_matmul.h)
add_custom_command(
        OUTPUT ${GEN_GROUP_MATMUL_HEADER}
        COMMAND uv run ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_group_matmul.py
                --out ${GEN_GROUP_MATMUL_HEADER}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_group_matmul.py
                ${CMAKE_CURRENT_SOURCE_DIR}/../goldgen/sym_gold.py
                ${CMAKE_CURRENT_SOURCE_DIR}/../goldgen/dyadic_scale.py
        COMMENT "Generating expected_group_matmul.h via PyTorch"
        VERBATIM
)
add_custom_target(generate_expected_group_matmul
        DEPENDS ${GEN_GROUP_MATMUL_HEADER})

set(GEN_BFP_MATMUL_HEADER ${CMAKE_CURRENT_BINARY_DIR}/expected_bfp_matmul.h)
add_custom_command(
        OUTPUT ${GEN_BFP_MATMUL_HEADER}
        COMMAND uv run ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_bfp_matmul.py
                --out ${GEN_BFP_MATMUL_HEADER}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_bfp_matmul.py
                ${CMAKE_CURRENT_SOURCE_DIR}/../goldgen/sym_gold.py
                ${CMAKE_CURRENT_SOURCE_DIR}/../goldgen/dyadic_scale.py
        COMMENT "Generating expected_bfp_matmul.h via NumPy emulation"
        VERBATIM
)
add_custom_target(generate_expected_bfp_matmul
        DEPENDS ${GEN_BFP_MATMUL_HEADER})

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        Add
        MORE_LIBS
        Scratch
        odt_test_scale
        DyadicScale
        Tensor
        TensorApi
        Quantization
        QuantizationApi
        Arithmetic
        StorageApi
        odt_test_death
)

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        Arithmetic
        MORE_LIBS
        Rounding
        Add
        Tensor
        Quantization
        odt_test_assert
)

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        ArithmeticType
        MORE_LIBS
        odt_test_scale
        DyadicScale
        Quantization
        Rounding
        Common
)

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        Axpby
        MORE_LIBS
        Tensor
        TensorApi
        QuantizationApi
        StorageApi
        odt_test_death
)

set(GEN_BFP_SOFTMAX_CORE_HEADER ${CMAKE_CURRENT_BINARY_DIR}/expected_bfp_softmax_core.h)
add_custom_command(
        OUTPUT ${GEN_BFP_SOFTMAX_CORE_HEADER}
        COMMAND uv run ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_bfp_softmax_core.py
                --out ${GEN_BFP_SOFTMAX_CORE_HEADER}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_bfp_softmax_core.py
        COMMENT "Generating expected_bfp_softmax_core.h via integer emulation"
        VERBATIM
)
add_custom_target(generate_expected_bfp_softmax_core
        DEPENDS ${GEN_BFP_SOFTMAX_CORE_HEADER})

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        BfpSoftmaxExp
        MORE_LIBS
        RNG
        m
        odt_test_death
)
add_dependencies(UnitTestBfpSoftmaxExp generate_expected_bfp_softmax_core)
target_include_directories(UnitTestBfpSoftmaxExp PRIVATE ${CMAKE_CURRENT_BINARY_DIR})

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        Distributions
        MORE_LIBS
        MinMax
        RNG
        Common
        TensorApi
        QuantizationApi
        StorageApi
        Tensor
        odt_test_death
)

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        Div
        MORE_LIBS
        Rounding
        odt_test_scale
        DyadicScale
        Tensor
        MemProfile
        odt_test_stack_growth
        StorageApi
)

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        JacobiEig
        MORE_LIBS
        m
        Tensor
        TensorApi
        QuantizationApi
        StorageApi
        Reduce
        MinMax
        odt_test_death
)

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        MinMax
        MORE_LIBS
        Tensor
        DTypes
        m
)

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        Matmul
        MORE_LIBS
        odt_test_scale
        Arithmetic
        DyadicScale
        TensorConversion
        SymAccumGuard
        SymGroupedWeight
        Tensor
        Quantization
        RNG
        Common
        odt_test_death
        odt_test_bfp_raw_fixture
        m
)
add_dependencies(UnitTestMatmul generate_expected_group_matmul generate_expected_bfp_matmul)
target_include_directories(UnitTestMatmul PRIVATE ${CMAKE_CURRENT_BINARY_DIR})

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        GemmFloat32
        MORE_LIBS
        Matmul
        StorageApi
        MatmulReference
        Tensor
        Quantization
        DTypes
        Rounding
        RNG
        Common
        m
)

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        MatmulReference
        MORE_LIBS
        Matmul
        Tensor
        Quantization
        DTypes
        Rounding
        RNG
        Common
)

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        Mul
        MORE_LIBS
        Rounding
        odt_test_scale
        DyadicScale
        Arithmetic
        Tensor
        Quantization
        MemProfile
        odt_test_stack_growth
        StorageApi
)

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        Reduce
        MORE_LIBS
        m
        Tensor
        TensorApi
        QuantizationApi
        Arithmetic
        StorageApi
        MinMax
        Common
        odt_test_death
        odt_test_sum_bound
)

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        RowBroadcast
        MORE_LIBS
        Tensor
        TensorApi
        QuantizationApi
        StorageApi
        odt_test_death
)

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        Rounding
        MORE_LIBS
        Tensor
        RNG
        odt_test_death
        odt_test_rng_pin
)

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        SlidingWindow1d
        MORE_LIBS
        Kernel
)

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        AdaptiveWindow1d
)

set(GEN_BFP_CONV1D_HEADER ${CMAKE_CURRENT_BINARY_DIR}/expected_bfp_conv1d.h)
add_custom_command(
        OUTPUT ${GEN_BFP_CONV1D_HEADER}
        COMMAND uv run ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_bfp_conv1d.py
                --out ${GEN_BFP_CONV1D_HEADER}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_bfp_conv1d.py
                ${CMAKE_CURRENT_SOURCE_DIR}/../goldgen/sym_gold.py
                ${CMAKE_CURRENT_SOURCE_DIR}/../goldgen/dyadic_scale.py
        COMMENT "Generating expected_bfp_conv1d.h via NumPy emulation"
        VERBATIM
)
add_custom_target(generate_expected_bfp_conv1d
        DEPENDS ${GEN_BFP_CONV1D_HEADER})

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        Conv1dKernel
        MORE_LIBS
        odt_test_scale
        DyadicScale
        SlidingWindow1d
        RNG
        Kernel
        Matmul
        SymAccumGuard
        SymGroupedWeight
        Tensor
        TensorApi
        Quantization
        QuantizationApi
        StorageApi
        odt_test_death
        odt_test_bfp_raw_fixture
)
add_dependencies(UnitTestConv1dKernel generate_expected_conv1d_kernel
        generate_expected_bfp_conv1d generate_expected_conv1d_grouped_fold)
target_include_directories(UnitTestConv1dKernel PRIVATE ${CMAKE_CURRENT_BINARY_DIR})

set(GEN_BFP_CONVT1D_HEADER ${CMAKE_CURRENT_BINARY_DIR}/expected_bfp_convT1d.h)
add_custom_command(
        OUTPUT ${GEN_BFP_CONVT1D_HEADER}
        COMMAND uv run ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_bfp_convT1d.py
                --out ${GEN_BFP_CONVT1D_HEADER}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_bfp_convT1d.py
                ${CMAKE_CURRENT_SOURCE_DIR}/../goldgen/sym_gold.py
                ${CMAKE_CURRENT_SOURCE_DIR}/../goldgen/dyadic_scale.py
        COMMENT "Generating expected_bfp_convT1d.h via NumPy emulation"
        VERBATIM
)
add_custom_target(generate_expected_bfp_convT1d
        DEPENDS ${GEN_BFP_CONVT1D_HEADER})

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        ConvTranspose1dKernel
        MORE_LIBS
        odt_test_scale
        DyadicScale
        Kernel
        RNG
        SymAccumGuard
        SymGroupedWeight
        Tensor
        TensorApi
        Quantization
        QuantizationApi
        StorageApi
        odt_test_death
        odt_test_bfp_raw_fixture
        odt_test_bfp_scatter_ref
)
add_dependencies(UnitTestConvTranspose1dKernel generate_expected_conv_transpose_1d_kernel
        generate_expected_bfp_convT1d generate_expected_convT1d_grouped_fold)
target_include_directories(UnitTestConvTranspose1dKernel PRIVATE ${CMAKE_CURRENT_BINARY_DIR})

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        ExecuteOp
        MORE_LIBS
        odt_test_scale
        DyadicScale
        Tensor
        TensorApi
        TensorConversion
        Quantization
        QuantizationApi
        Add
        Arithmetic
        ArithmeticType
        Rounding
        RNG
        Scratch
        MemProfile
        odt_test_stack_growth
        StorageApi
        Common
        odt_test_death
)

add_elastic_ai_unit_test(LIB_UNDER_TEST Scratch MORE_LIBS odt_test_death Common)

set(GEN_POINTWISE_FUSED_HEADER ${CMAKE_CURRENT_BINARY_DIR}/expected_pointwise_fused.h)
add_custom_command(
        OUTPUT ${GEN_POINTWISE_FUSED_HEADER}
        COMMAND uv run ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_pointwise_fused.py
                --out ${GEN_POINTWISE_FUSED_HEADER}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_pointwise_fused.py
        COMMENT "Generating expected_pointwise_fused.h via PyTorch"
        VERBATIM
)
add_custom_target(generate_expected_pointwise_fused
        DEPENDS ${GEN_POINTWISE_FUSED_HEADER})

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        PointwiseFused
        MORE_LIBS
        Rounding
        Tensor
        Common
        odt_test_death
)
add_dependencies(UnitTestPointwiseFused generate_expected_pointwise_fused)
target_include_directories(UnitTestPointwiseFused PRIVATE ${CMAKE_CURRENT_BINARY_DIR})

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        SymAccumGuard
        MORE_LIBS
        Rounding
        Common
        odt_test_death
)

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        SymGroupFold
        MORE_LIBS
        Quantization
        DyadicScale
        RNG
        Common
        odt_test_death
)

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        SymGroupedWeight
        MORE_LIBS
        Rounding
        odt_test_scale
        DyadicScale
        Common
        odt_test_death
)

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        SlidingWindow2d
        MORE_LIBS
        SlidingWindow1d
)

set(GEN_CONV2D_KERNEL_HEADER ${CMAKE_CURRENT_BINARY_DIR}/expected_conv2d_kernel.h)
add_custom_command(
        OUTPUT ${GEN_CONV2D_KERNEL_HEADER}
        COMMAND uv run ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_conv2d_kernel.py
                --out ${GEN_CONV2D_KERNEL_HEADER}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_conv2d_kernel.py
        COMMENT "Generating expected_conv2d_kernel.h via PyTorch"
        VERBATIM
)
add_custom_target(generate_expected_conv2d_kernel
        DEPENDS ${GEN_CONV2D_KERNEL_HEADER})

set(GEN_CONV2D_SYM_HEADER ${CMAKE_CURRENT_BINARY_DIR}/expected_conv2d_sym.h)
add_custom_command(
        OUTPUT ${GEN_CONV2D_SYM_HEADER}
        COMMAND uv run ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_conv2d_sym.py
                --out ${GEN_CONV2D_SYM_HEADER}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_conv2d_sym.py
                ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_conv2d_kernel.py
                ${CMAKE_CURRENT_SOURCE_DIR}/../goldgen/sym_gold.py
                ${CMAKE_CURRENT_SOURCE_DIR}/../goldgen/dyadic_scale.py
        COMMENT "Generating expected_conv2d_sym.h"
        VERBATIM
)
add_custom_target(generate_expected_conv2d_sym
        DEPENDS ${GEN_CONV2D_SYM_HEADER})

set(GEN_BFP_CONV2D_HEADER ${CMAKE_CURRENT_BINARY_DIR}/expected_bfp_conv2d.h)
add_custom_command(
        OUTPUT ${GEN_BFP_CONV2D_HEADER}
        COMMAND uv run ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_bfp_conv2d.py
                --out ${GEN_BFP_CONV2D_HEADER}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_bfp_conv2d.py
                ${CMAKE_CURRENT_SOURCE_DIR}/../goldgen/sym_gold.py
        COMMENT "Generating expected_bfp_conv2d.h"
        VERBATIM
)
add_custom_target(generate_expected_bfp_conv2d
        DEPENDS ${GEN_BFP_CONV2D_HEADER})

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        Conv2dKernel
        MORE_LIBS
        odt_test_scale
        odt_test_death
        DyadicScale
        SlidingWindow2d
        SlidingWindow1d
        SymAccumGuard
        SymGroupedWeight
        Kernel
        Tensor
        TensorApi
        Quantization
        QuantizationApi
        StorageApi
)
add_dependencies(UnitTestConv2dKernel generate_expected_conv2d_kernel generate_expected_conv2d_sym
        generate_expected_bfp_conv2d)
target_include_directories(UnitTestConv2dKernel PRIVATE ${CMAKE_CURRENT_BINARY_DIR})

set(GEN_ATTENTION_HEADER ${CMAKE_CURRENT_BINARY_DIR}/expected_attention.h)
add_custom_command(
        OUTPUT ${GEN_ATTENTION_HEADER}
        COMMAND uv run ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_attention.py
                --out ${GEN_ATTENTION_HEADER}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_attention.py
        COMMENT "Generating expected_attention.h via PyTorch"
        VERBATIM
)
add_custom_target(generate_expected_attention
        DEPENDS ${GEN_ATTENTION_HEADER})

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        AttentionKernel
        MORE_LIBS
        GemmFloat32
        StorageApi
        Common
        m
)
add_dependencies(UnitTestAttentionKernel generate_expected_attention)
target_include_directories(UnitTestAttentionKernel PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
