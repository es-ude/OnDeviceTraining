find_package(Python3 REQUIRED COMPONENTS Interpreter)

set(GEN_CONV1D_HEADER ${CMAKE_CURRENT_BINARY_DIR}/expected_conv1d.h)
add_custom_command(
        OUTPUT ${GEN_CONV1D_HEADER}
        COMMAND uv run ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_conv1d.py
                --out ${GEN_CONV1D_HEADER}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_conv1d.py
                ${CMAKE_CURRENT_SOURCE_DIR}/../goldgen/sym_gold.py
                ${CMAKE_CURRENT_SOURCE_DIR}/../goldgen/dyadic_scale.py
        COMMENT "Generating expected_conv1d.h via PyTorch"
        VERBATIM
)
add_custom_target(generate_expected_conv1d
        DEPENDS ${GEN_CONV1D_HEADER})

set(GEN_CONV1D_GROUPED_HEADER ${CMAKE_CURRENT_BINARY_DIR}/expected_conv1d_grouped.h)
add_custom_command(
        OUTPUT ${GEN_CONV1D_GROUPED_HEADER}
        COMMAND uv run ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_conv1d_grouped.py
                --out ${GEN_CONV1D_GROUPED_HEADER}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_conv1d_grouped.py
                ${CMAKE_CURRENT_SOURCE_DIR}/../goldgen/sym_gold.py
                ${CMAKE_CURRENT_SOURCE_DIR}/../goldgen/dyadic_scale.py
        COMMENT "Generating expected_conv1d_grouped.h via PyTorch"
        VERBATIM
)
add_custom_target(generate_expected_conv1d_grouped
        DEPENDS ${GEN_CONV1D_GROUPED_HEADER})

set(GEN_CONV1D_TRANSPOSED_HEADER ${CMAKE_CURRENT_BINARY_DIR}/expected_conv1d_transposed.h)
add_custom_command(
        OUTPUT ${GEN_CONV1D_TRANSPOSED_HEADER}
        COMMAND uv run ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_conv1d_transposed.py
                --out ${GEN_CONV1D_TRANSPOSED_HEADER}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_conv1d_transposed.py
                ${CMAKE_CURRENT_SOURCE_DIR}/../goldgen/sym_gold.py
                ${CMAKE_CURRENT_SOURCE_DIR}/../goldgen/dyadic_scale.py
        COMMENT "Generating expected_conv1d_transposed.h via PyTorch"
        VERBATIM
)
add_custom_target(generate_expected_conv1d_transposed
        DEPENDS ${GEN_CONV1D_TRANSPOSED_HEADER})

set(GEN_CONVT1D_GROUPED_HEADER ${CMAKE_CURRENT_BINARY_DIR}/expected_convT1d_grouped.h)
add_custom_command(
        OUTPUT ${GEN_CONVT1D_GROUPED_HEADER}
        COMMAND uv run ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_convT1d_grouped.py
                --out ${GEN_CONVT1D_GROUPED_HEADER}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_convT1d_grouped.py
                ${CMAKE_CURRENT_SOURCE_DIR}/../goldgen/sym_gold.py
                ${CMAKE_CURRENT_SOURCE_DIR}/../goldgen/dyadic_scale.py
        COMMENT "Generating expected_convT1d_grouped.h via PyTorch"
        VERBATIM
)
add_custom_target(generate_expected_convT1d_grouped
        DEPENDS ${GEN_CONVT1D_GROUPED_HEADER})

set(GEN_LINEAR_GROUPED_ASYM_HEADER ${CMAKE_CURRENT_BINARY_DIR}/expected_linear_grouped_asym.h)
add_custom_command(
        OUTPUT ${GEN_LINEAR_GROUPED_ASYM_HEADER}
        COMMAND uv run ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_linear_grouped_asym.py
                --out ${GEN_LINEAR_GROUPED_ASYM_HEADER}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_linear_grouped_asym.py
                ${CMAKE_CURRENT_SOURCE_DIR}/../goldgen/sym_gold.py
                ${CMAKE_CURRENT_SOURCE_DIR}/../goldgen/dyadic_scale.py
        COMMENT "Generating expected_linear_grouped_asym.h via PyTorch"
        VERBATIM
)
add_custom_target(generate_expected_linear_grouped_asym
        DEPENDS ${GEN_LINEAR_GROUPED_ASYM_HEADER})

# BFP epic PR2 (Task 7): ONE fixture header for the three GEMM-family layer
# forward tests (Linear/Conv1d/ConvT1d share the binary dir; each test target
# below adds its own dependency on this one generate target).
set(GEN_BFP_LAYER_FORWARD_HEADER ${CMAKE_CURRENT_BINARY_DIR}/expected_bfp_layer_forward.h)
add_custom_command(
        OUTPUT ${GEN_BFP_LAYER_FORWARD_HEADER}
        COMMAND uv run ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_bfp_layer_forward.py
                --out ${GEN_BFP_LAYER_FORWARD_HEADER}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_bfp_layer_forward.py
                ${CMAKE_CURRENT_SOURCE_DIR}/../goldgen/sym_gold.py
                ${CMAKE_CURRENT_SOURCE_DIR}/../goldgen/dyadic_scale.py
        COMMENT "Generating expected_bfp_layer_forward.h via PyTorch"
        VERBATIM
)
add_custom_target(generate_expected_bfp_layer_forward
        DEPENDS ${GEN_BFP_LAYER_FORWARD_HEADER})

# BFP epic PR4 (R-P3): Dropout's float-bridge gold (mask + 1/(1-p) + fresh
# per-group exponents). MSE-style hand-written expectations cannot cover this
# -- the exponent re-derivation must come from the bit-exact NumPy twin.
set(GEN_BFP_DROPOUT_HEADER ${CMAKE_CURRENT_BINARY_DIR}/expected_bfp_dropout.h)
add_custom_command(
        OUTPUT ${GEN_BFP_DROPOUT_HEADER}
        COMMAND uv run ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_bfp_dropout.py
                --out ${GEN_BFP_DROPOUT_HEADER}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_bfp_dropout.py
                ${CMAKE_CURRENT_SOURCE_DIR}/../goldgen/sym_gold.py
                ${CMAKE_CURRENT_SOURCE_DIR}/../goldgen/dyadic_scale.py
        COMMENT "Generating expected_bfp_dropout.h via PyTorch"
        VERBATIM
)
add_custom_target(generate_expected_bfp_dropout
        DEPENDS ${GEN_BFP_DROPOUT_HEADER})

set(GEN_MAX_POOL_1D_HEADER ${CMAKE_CURRENT_BINARY_DIR}/expected_max_pool_1d.h)
add_custom_command(
        OUTPUT ${GEN_MAX_POOL_1D_HEADER}
        COMMAND uv run ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_max_pool_1d.py
                --out ${GEN_MAX_POOL_1D_HEADER}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_max_pool_1d.py
                ${CMAKE_CURRENT_SOURCE_DIR}/../goldgen/sym_gold.py
                ${CMAKE_CURRENT_SOURCE_DIR}/../goldgen/dyadic_scale.py
        COMMENT "Generating expected_max_pool_1d.h via PyTorch"
        VERBATIM
)
add_custom_target(generate_expected_max_pool_1d
        DEPENDS ${GEN_MAX_POOL_1D_HEADER})

set(GEN_AVG_POOL_1D_HEADER ${CMAKE_CURRENT_BINARY_DIR}/expected_avg_pool_1d.h)
add_custom_command(
        OUTPUT ${GEN_AVG_POOL_1D_HEADER}
        COMMAND uv run ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_avg_pool_1d.py
                --out ${GEN_AVG_POOL_1D_HEADER}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_avg_pool_1d.py
                ${CMAKE_CURRENT_SOURCE_DIR}/../goldgen/sym_gold.py
                ${CMAKE_CURRENT_SOURCE_DIR}/../goldgen/dyadic_scale.py
        COMMENT "Generating expected_avg_pool_1d.h via PyTorch"
        VERBATIM
)
add_custom_target(generate_expected_avg_pool_1d
        DEPENDS ${GEN_AVG_POOL_1D_HEADER})

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        Conv1d
        MORE_LIBS
        odt_test_scale
        CommonLayerLibs
        DyadicScale
        TensorApi
        QuantizationApi
        Conv1dApi
        LayerQuant
        Conv1dKernel
        ConvTranspose1dKernel
        Kernel
        Quantization
        StorageApi
        LayerExec
        RNG
        TensorConversion
        odt_test_death
        odt_test_layer_builders
        odt_test_keyed_draw
        odt_test_bfp_scatter_ref
)
add_dependencies(UnitTestConv1d generate_expected_conv1d)
add_dependencies(UnitTestConv1d generate_expected_conv1d_grouped)
add_dependencies(UnitTestConv1d generate_expected_bfp_layer_forward)
# #416 (BFP PR3): the layer-level conv-groups=2 dx test consumes the SAME
# operand fixture as the kernel-level parity test, single-sourced in the
# arithmetic generator's header (two generators re-embedding the values
# would silently drift apart) -- dependency and include dir stay PAIRED or
# parallel builds race a missing header.
add_dependencies(UnitTestConv1d generate_expected_bfp_conv1d)
target_include_directories(UnitTestConv1d PRIVATE ${CMAKE_CURRENT_BINARY_DIR}
        ${CMAKE_CURRENT_BINARY_DIR}/../arithmetic)

set(GEN_CONV1D_WEIGHT_NORM_HEADER ${CMAKE_CURRENT_BINARY_DIR}/expected_conv1d_weight_norm.h)
add_custom_command(
        OUTPUT ${GEN_CONV1D_WEIGHT_NORM_HEADER}
        COMMAND uv run ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_conv1d_weight_norm.py
                --out ${GEN_CONV1D_WEIGHT_NORM_HEADER}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_conv1d_weight_norm.py
        COMMENT "Generating expected_conv1d_weight_norm.h via PyTorch"
        VERBATIM
)
add_custom_target(generate_expected_conv1d_weight_norm
        DEPENDS ${GEN_CONV1D_WEIGHT_NORM_HEADER})

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        Conv1dWeightNorm
        MORE_LIBS
        CommonLayerLibs
        Conv1d
        Conv1dApi
        LayerQuant
        Kernel
        Quantization
        QuantizationApi
        RNG
        StorageApi
        Tensor
        TensorApi
        odt_test_death
)
add_dependencies(UnitTestConv1dWeightNorm generate_expected_conv1d_weight_norm)
target_include_directories(UnitTestConv1dWeightNorm PRIVATE ${CMAKE_CURRENT_BINARY_DIR})

set(GEN_LINEAR_RANK3_HEADER ${CMAKE_CURRENT_BINARY_DIR}/expected_linear_rank3.h)
add_custom_command(
        OUTPUT ${GEN_LINEAR_RANK3_HEADER}
        COMMAND uv run ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_linear_rank3.py
                --out ${GEN_LINEAR_RANK3_HEADER}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_linear_rank3.py
        COMMENT "Generating expected_linear_rank3.h via PyTorch"
        VERBATIM
)
add_custom_target(generate_expected_linear_rank3
        DEPENDS ${GEN_LINEAR_RANK3_HEADER})

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        Conv2d
        MORE_LIBS
        Scratch
        odt_test_scale
        DyadicScale
        CommonLayerLibs
        Conv2dApi
        Conv2dKernel
        SlidingWindow2d
        Conv1dKernel
        ConvTranspose1dKernel
        SlidingWindow1d
        Kernel
        LayerQuant
        LayerCommon
        LayerWeightsApi
        TensorApi
        Tensor
        QuantizationApi
        Quantization
        StorageApi
        RNG
        Rounding
        odt_test_death
        odt_test_layer_builders
)
# The layer test reuses the kernel golds of the arithmetic test (one generator, one header).
add_dependencies(UnitTestConv2d generate_expected_conv2d_kernel generate_expected_conv2d_sym
        generate_expected_bfp_conv2d)
target_include_directories(UnitTestConv2d PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/../arithmetic)

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        Linear
        MORE_LIBS
        odt_test_scale
        DyadicScale
        CommonLayerLibs
        TensorApi
        QuantizationApi
        LinearApi
        InferenceApi
        LossFunction
        DataLoader
        LayerQuant
        LayerWeightsApi
        Quantization
        Rounding
        StorageApi
        Add
        Distributions
        RNG
        LayerExec
        OptimizerApi
        SgdApi
        Sgd
        Optimizer
        SymAccumGuard
        TrainingLoopApi
        CalculateGradsSequential
        DataLoaderApi
        LayerNormApi
        FlattenApi
        SoftmaxApi
        odt_test_assert
        odt_test_death
        odt_test_layer_builders
        odt_test_bfp_raw_fixture
        odt_test_bfp_scatter_ref
)
add_dependencies(UnitTestLinear generate_expected_linear_grouped_asym)
add_dependencies(UnitTestLinear generate_expected_linear_rank3)
add_dependencies(UnitTestLinear generate_expected_bfp_layer_forward)
target_include_directories(UnitTestLinear PRIVATE ${CMAKE_CURRENT_BINARY_DIR})

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        Relu
        MORE_LIBS
        odt_test_scale
        odt_test_packed_wire
        TensorConversion
        DyadicScale
        ArithmeticType
        CommonLayerLibs
        ReluApi
        TensorApi
        QuantizationApi
        LayerQuant
        Quantization
        Rounding
        StorageApi
        odt_test_death
)

# BFP epic PR6 Task 2 (ruling P6-1): softmax backward's Jacobian formula
# needs the softmax OUTPUT s, but the training loop hands every backward the
# layer's INPUT (logits) -- the C arms recompute s internally, and this
# goldgen pins that recompute's formula via torch.autograd (float backward +
# SYM_INT32 section) plus a loop-contract e2e (Linear->Softmax->MSE weight
# grad, UnitTestMultiLayerTraining).
set(GEN_SOFTMAX_HEADER ${CMAKE_CURRENT_BINARY_DIR}/expected_softmax.h)
add_custom_command(
        OUTPUT ${GEN_SOFTMAX_HEADER}
        COMMAND uv run ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_softmax.py
                --out ${GEN_SOFTMAX_HEADER}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_softmax.py
                ${CMAKE_CURRENT_SOURCE_DIR}/../goldgen/sym_gold.py
                ${CMAKE_CURRENT_SOURCE_DIR}/../goldgen/dyadic_scale.py
        COMMENT "Generating expected_softmax.h via PyTorch"
        VERBATIM
)
add_custom_target(generate_expected_softmax
        DEPENDS ${GEN_SOFTMAX_HEADER})

# BFP epic PR6 Task 4: native ARITH_BFP softmax forward gold. The knob-
# discriminating integer pipeline (I-BERT i-exp on block mantissas) and the
# wire-anchored m=6 staging are bit-exact targets -- only the Python twin can
# supply them.
set(GEN_BFP_SOFTMAX_HEADER ${CMAKE_CURRENT_BINARY_DIR}/expected_bfp_softmax.h)
add_custom_command(
        OUTPUT ${GEN_BFP_SOFTMAX_HEADER}
        COMMAND uv run ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_bfp_softmax.py
                --out ${GEN_BFP_SOFTMAX_HEADER}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_bfp_softmax.py
                ${CMAKE_CURRENT_SOURCE_DIR}/../goldgen/sym_gold.py
                ${CMAKE_CURRENT_SOURCE_DIR}/../goldgen/dyadic_scale.py
        COMMENT "Generating expected_bfp_softmax.h via PyTorch"
        VERBATIM
)
add_custom_target(generate_expected_bfp_softmax
        DEPENDS ${GEN_BFP_SOFTMAX_HEADER})

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        Softmax
        MORE_LIBS
        Scratch
        MemProfile
        odt_test_stack_growth
        ArithmeticType
        CommonLayerLibs
        TensorApi
        SoftmaxApi
        QuantizationApi
        LayerQuant
        Quantization
        Rounding
        RNG
        StorageApi
        BfpSoftmaxExp
        LayerExec
        TensorConversion
        odt_test_death
        odt_test_keyed_draw
        odt_test_bfp_raw_fixture
)
add_dependencies(UnitTestSoftmax generate_expected_softmax)
add_dependencies(UnitTestSoftmax generate_expected_bfp_softmax)
target_include_directories(UnitTestSoftmax PRIVATE ${CMAKE_CURRENT_BINARY_DIR})

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        Flatten
        MORE_LIBS
        odt_test_scale
        odt_test_packed_wire
        TensorConversion
        Quantization
        DyadicScale
        CommonLayerLibs
        FlattenApi
        TensorApi
        QuantizationApi
        StorageApi
        odt_test_death
)

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        Conv1dTransposed
        MORE_LIBS
        odt_test_scale
        CommonLayerLibs
        DyadicScale
        TensorApi
        QuantizationApi
        Conv1dTransposedApi
        LayerQuant
        Conv1dKernel
        ConvTranspose1dKernel
        Kernel
        StorageApi
        LayerExec
        RNG
        TensorConversion
        odt_test_death
        odt_test_keyed_draw
)
add_dependencies(UnitTestConv1dTransposed generate_expected_conv1d_transposed)
add_dependencies(UnitTestConv1dTransposed generate_expected_convT1d_grouped)
add_dependencies(UnitTestConv1dTransposed generate_expected_bfp_layer_forward)
# #416 (BFP PR3): the layer-level conv-groups=2 dx test consumes the SAME
# operand fixture as the kernel-level parity test, single-sourced in the
# arithmetic generator's header (two generators re-embedding the values
# would silently drift apart) -- dependency and include dir stay PAIRED or
# parallel builds race a missing header.
add_dependencies(UnitTestConv1dTransposed generate_expected_bfp_convT1d)
target_include_directories(UnitTestConv1dTransposed PRIVATE ${CMAKE_CURRENT_BINARY_DIR}
        ${CMAKE_CURRENT_BINARY_DIR}/../arithmetic)

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        MaxPool1d
        MORE_LIBS
        odt_test_packed_wire
        CommonLayerLibs
        TensorApi
        QuantizationApi
        StorageApi
        LayerExec
        RNG
        TensorConversion
        odt_test_death
        odt_test_keyed_draw
        odt_test_bfp_raw_fixture
)
add_dependencies(UnitTestMaxPool1d generate_expected_max_pool_1d)
target_include_directories(UnitTestMaxPool1d PRIVATE ${CMAKE_CURRENT_BINARY_DIR})

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        AvgPool1d
        MORE_LIBS
        odt_test_packed_wire
        CommonLayerLibs
        TensorApi
        QuantizationApi
        StorageApi
        LayerExec
        RNG
        TensorConversion
        odt_test_death
        odt_test_keyed_draw
        odt_test_bfp_raw_fixture
)
add_dependencies(UnitTestAvgPool1d generate_expected_avg_pool_1d)
target_include_directories(UnitTestAvgPool1d PRIVATE ${CMAKE_CURRENT_BINARY_DIR})

set(GEN_ADAPTIVE_AVG_POOL_1D_HEADER ${CMAKE_CURRENT_BINARY_DIR}/expected_adaptive_avg_pool_1d.h)
add_custom_command(
        OUTPUT ${GEN_ADAPTIVE_AVG_POOL_1D_HEADER}
        COMMAND uv run ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_adaptive_avg_pool_1d.py
                --out ${GEN_ADAPTIVE_AVG_POOL_1D_HEADER}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_adaptive_avg_pool_1d.py
                ${CMAKE_CURRENT_SOURCE_DIR}/../goldgen/sym_gold.py
                ${CMAKE_CURRENT_SOURCE_DIR}/../goldgen/dyadic_scale.py
        COMMENT "Generating expected_adaptive_avg_pool_1d.h via PyTorch"
        VERBATIM
)
add_custom_target(generate_expected_adaptive_avg_pool_1d
        DEPENDS ${GEN_ADAPTIVE_AVG_POOL_1D_HEADER})

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        AdaptiveAvgPool1d
        MORE_LIBS
        odt_test_packed_wire
        CommonLayerLibs
        TensorApi
        QuantizationApi
        StorageApi
        LayerExec
        RNG
        TensorConversion
        odt_test_death
        odt_test_keyed_draw
)
add_dependencies(UnitTestAdaptiveAvgPool1d generate_expected_adaptive_avg_pool_1d)
target_include_directories(UnitTestAdaptiveAvgPool1d PRIVATE ${CMAKE_CURRENT_BINARY_DIR})

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        GlobalAvgPool2d
        MORE_LIBS
        CommonLayerLibs
        GlobalPool2dApi
        LayerQuant
        Quantization
        QuantizationApi
        TensorApi
        StorageApi
        DyadicScale
        Common
        odt_test_assert
        odt_test_death
)

set(GEN_GELU_HEADER ${CMAKE_CURRENT_BINARY_DIR}/expected_gelu.h)
add_custom_command(
        OUTPUT ${GEN_GELU_HEADER}
        COMMAND uv run ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_gelu.py
                --out ${GEN_GELU_HEADER}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_gelu.py
        COMMENT "Generating expected_gelu.h via PyTorch"
        VERBATIM
)
add_custom_target(generate_expected_gelu
        DEPENDS ${GEN_GELU_HEADER})

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        Gelu
        MORE_LIBS
        CommonLayerLibs
        GeluApi
        LayerQuant
        Quantization
        QuantizationApi
        TensorApi
        StorageApi
        Common
)
add_dependencies(UnitTestGelu generate_expected_gelu)
target_include_directories(UnitTestGelu PRIVATE ${CMAKE_CURRENT_BINARY_DIR})

set(GEN_CLS_POS_EMBED_HEADER ${CMAKE_CURRENT_BINARY_DIR}/expected_cls_pos_embed.h)
add_custom_command(
        OUTPUT ${GEN_CLS_POS_EMBED_HEADER}
        COMMAND uv run ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_cls_pos_embed.py
                --out ${GEN_CLS_POS_EMBED_HEADER}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_cls_pos_embed.py
        COMMENT "Generating expected_cls_pos_embed.h via PyTorch"
        VERBATIM
)
add_custom_target(generate_expected_cls_pos_embed
        DEPENDS ${GEN_CLS_POS_EMBED_HEADER})

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        ClsPosEmbed
        MORE_LIBS
        CommonLayerLibs
        ClsPosEmbedApi
        LayerQuant
        Quantization
        QuantizationApi
        RNG
        TensorApi
        StorageApi
        Common
        odt_test_death
)
add_dependencies(UnitTestClsPosEmbed generate_expected_cls_pos_embed)
target_include_directories(UnitTestClsPosEmbed PRIVATE ${CMAKE_CURRENT_BINARY_DIR})

set(GEN_MHA_HEADER ${CMAKE_CURRENT_BINARY_DIR}/expected_mha.h)
add_custom_command(
        OUTPUT ${GEN_MHA_HEADER}
        COMMAND uv run ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_mha.py
                --out ${GEN_MHA_HEADER}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_mha.py
        COMMENT "Generating expected_mha.h via PyTorch"
        VERBATIM
)
add_custom_target(generate_expected_mha
        DEPENDS ${GEN_MHA_HEADER})

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        MultiHeadAttention
        MORE_LIBS
        Scratch
        LayerExec
        CommonLayerLibs
        MultiHeadAttentionApi
        LayerQuant
        Quantization
        QuantizationApi
        RNG
        TensorApi
        StorageApi
        Common
        odt_test_death
)
add_dependencies(UnitTestMultiHeadAttention generate_expected_mha)
target_include_directories(UnitTestMultiHeadAttention PRIVATE ${CMAKE_CURRENT_BINARY_DIR})

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        SelectToken
        MORE_LIBS
        CommonLayerLibs
        SelectTokenApi
        LayerQuant
        Quantization
        QuantizationApi
        TensorApi
        StorageApi
        Common
        odt_test_death
)

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        LastStep
        MORE_LIBS
        odt_test_scale
        odt_test_packed_wire
        CommonLayerLibs
        DyadicScale
        LastStepApi
        LayerExec
        LayerQuant
        Quantization
        QuantizationApi
        RNG
        Tensor
        TensorApi
        TensorConversion
        StorageApi
        Common
        odt_test_death
        odt_test_keyed_draw
)

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        Dropout
        MORE_LIBS
        odt_test_scale
        odt_test_packed_wire
        CommonLayerLibs
        DyadicScale
        Bernoulli
        RNG
        LayerExec
        TensorApi
        QuantizationApi
        LayerQuant
        Quantization
        Rounding
        StorageApi
        DropoutApi
        TensorConversion
        odt_test_death
        odt_test_keyed_draw
)
add_dependencies(UnitTestDropout generate_expected_bfp_dropout)
target_include_directories(UnitTestDropout PRIVATE ${CMAKE_CURRENT_BINARY_DIR})

set(GEN_LAYERNORM_HEADER ${CMAKE_CURRENT_BINARY_DIR}/expected_layernorm.h)
add_custom_command(
        OUTPUT ${GEN_LAYERNORM_HEADER}
        COMMAND uv run ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_layernorm.py
                --out ${GEN_LAYERNORM_HEADER}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_layernorm.py
        COMMENT "Generating expected_layernorm.h via PyTorch"
        VERBATIM
)
add_custom_target(generate_expected_layernorm
        DEPENDS ${GEN_LAYERNORM_HEADER})

set(GEN_LAYERNORM_SYM_HEADER ${CMAKE_CURRENT_BINARY_DIR}/expected_layernorm_sym.h)
add_custom_command(
        OUTPUT ${GEN_LAYERNORM_SYM_HEADER}
        COMMAND uv run ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_layernorm_sym.py
                --out ${GEN_LAYERNORM_SYM_HEADER}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_layernorm_sym.py
                ${CMAKE_CURRENT_SOURCE_DIR}/../goldgen/sym_gold.py
                ${CMAKE_CURRENT_SOURCE_DIR}/../goldgen/dyadic_scale.py
        COMMENT "Generating expected_layernorm_sym.h via PyTorch"
        VERBATIM
)
add_custom_target(generate_expected_layernorm_sym
        DEPENDS ${GEN_LAYERNORM_SYM_HEADER})

set(GEN_LAYERNORM_SYM_BWD_HEADER ${CMAKE_CURRENT_BINARY_DIR}/expected_layernorm_sym_bwd.h)
add_custom_command(
        OUTPUT ${GEN_LAYERNORM_SYM_BWD_HEADER}
        COMMAND uv run ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_layernorm_sym_bwd.py
                --out ${GEN_LAYERNORM_SYM_BWD_HEADER}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_layernorm_sym_bwd.py
                ${CMAKE_CURRENT_SOURCE_DIR}/../goldgen/dyadic_scale.py
        COMMENT "Generating expected_layernorm_sym_bwd.h via PyTorch"
        VERBATIM
)
add_custom_target(generate_expected_layernorm_sym_bwd
        DEPENDS ${GEN_LAYERNORM_SYM_BWD_HEADER})

# BFP epic PR5 (R-N1/R-N2/R-N3): LayerNorm's native ARITH_BFP gold. Stats
# segment-folds, wire-anchored staging and the OUT_WRITE exponent re-derivation
# are all bit-exact targets -- only the np.float32 twin can supply them.
set(GEN_BFP_LAYERNORM_HEADER ${CMAKE_CURRENT_BINARY_DIR}/expected_bfp_layernorm.h)
add_custom_command(
        OUTPUT ${GEN_BFP_LAYERNORM_HEADER}
        COMMAND uv run ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_bfp_layernorm.py
                --out ${GEN_BFP_LAYERNORM_HEADER}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_bfp_layernorm.py
                ${CMAKE_CURRENT_SOURCE_DIR}/../goldgen/sym_gold.py
                ${CMAKE_CURRENT_SOURCE_DIR}/../goldgen/dyadic_scale.py
        COMMENT "Generating expected_bfp_layernorm.h via PyTorch"
        VERBATIM
)
add_custom_target(generate_expected_bfp_layernorm
        DEPENDS ${GEN_BFP_LAYERNORM_HEADER})

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        LayerNorm
        MORE_LIBS
        Scratch
        MemProfile
        odt_test_stack_growth
        LayerExec
        odt_test_scale
        odt_test_sum_bound
        ArithmeticType
        CommonLayerLibs
        TensorApi
        QuantizationApi
        LayerNormApi
        LayerQuant
        Quantization
        Rounding
        Arithmetic
        StorageApi
        LayerExec
        RNG
        TensorConversion
        DyadicScale
        odt_test_death
        odt_test_keyed_draw
)
add_dependencies(UnitTestLayerNorm generate_expected_layernorm)
add_dependencies(UnitTestLayerNorm generate_expected_layernorm_sym)
add_dependencies(UnitTestLayerNorm generate_expected_layernorm_sym_bwd)
add_dependencies(UnitTestLayerNorm generate_expected_bfp_layernorm)
target_include_directories(UnitTestLayerNorm PRIVATE ${CMAKE_CURRENT_BINARY_DIR})

set(GEN_GROUPNORM_HEADER ${CMAKE_CURRENT_BINARY_DIR}/expected_groupnorm.h)
add_custom_command(
        OUTPUT ${GEN_GROUPNORM_HEADER}
        COMMAND uv run ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_groupnorm.py
                --out ${GEN_GROUPNORM_HEADER}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_groupnorm.py
        COMMENT "Generating expected_groupnorm.h via PyTorch"
        VERBATIM
)
add_custom_target(generate_expected_groupnorm
        DEPENDS ${GEN_GROUPNORM_HEADER})

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        GroupNorm
        MORE_LIBS
        odt_test_scale
        odt_test_sum_bound
        ArithmeticType
        CommonLayerLibs
        TensorApi
        QuantizationApi
        GroupNormApi
        LayerQuant
        Quantization
        Rounding
        Arithmetic
        StorageApi
        Reduce
        LayerExec
        RNG
        TensorConversion
        DyadicScale
        odt_test_death
        odt_test_keyed_draw
)
add_dependencies(UnitTestGroupNorm generate_expected_groupnorm)
target_include_directories(UnitTestGroupNorm PRIVATE ${CMAKE_CURRENT_BINARY_DIR})

set(GEN_BATCHNORM1D_HEADER ${CMAKE_CURRENT_BINARY_DIR}/expected_batchnorm1d.h)
add_custom_command(
        OUTPUT ${GEN_BATCHNORM1D_HEADER}
        COMMAND uv run ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_batchnorm1d.py
                --out ${GEN_BATCHNORM1D_HEADER}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_batchnorm1d.py
        COMMENT "Generating expected_batchnorm1d.h via PyTorch"
        VERBATIM
)
add_custom_target(generate_expected_batchnorm1d DEPENDS ${GEN_BATCHNORM1D_HEADER})

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        BatchNorm1d
        MORE_LIBS
        ArithmeticType
        BatchNorm1dApi
        CommonLayerLibs
        LayerCommon
        TensorApi
        QuantizationApi
        LayerQuant
        Quantization
        Rounding
        Arithmetic
        StorageApi
        Reduce
        odt_test_death
        odt_test_sum_bound
)
add_dependencies(UnitTestBatchNorm1d generate_expected_batchnorm1d)
target_include_directories(UnitTestBatchNorm1d PRIVATE ${CMAKE_CURRENT_BINARY_DIR})

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        QuantizationLayer
        MORE_LIBS
        odt_test_scale
        DyadicScale
        LayerExec
        RNG
        CommonLayerLibs
        TensorApi
        TensorConversion
        QuantizationApi
        LayerQuant
        QuantLayerApi
        Quantization
        Rounding
        StorageApi
        odt_test_death
        odt_test_keyed_draw
        odt_test_bfp_raw_fixture
)

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        AddLayer
        MORE_LIBS
        Scratch
        Layer
        OpTable
        Tensor
        TensorApi
        Quantization
        QuantizationApi
        DyadicScale
        TensorConversion
        ExecuteOp
        ArithmeticType
        LayerExec
        RNG
        StorageApi
        Common
        odt_test_death
        odt_test_assert
        odt_test_keyed_draw
        odt_test_bfp_raw_fixture
        m
)

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        LayerExec
        MORE_LIBS
        RNG
        Scratch
        odt_test_death
)

# Layer.c's model-walk helper layerParameters.
# Stack-built fixtures only -- no factory or *Api library is needed.
add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        Layer
        MORE_LIBS
        CommonLayerLibs
        # #327: PRIVATE-everywhere convention - the layer config headers include
        # ArithmeticType.h/ExecuteOp.h/Kernel.h, so list their owning targets.
        ArithmeticType
        ExecuteOp
        Kernel
        odt_test_death
)

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        Model
        MORE_LIBS
        CommonLayerLibs
        OpTable
        AddApi
        AddLayer
        LinearApi
        ReluApi
        ModelGraphApi
        LayerQuant
        LayerCommon
        RNG
        Quantization
        Tensor
        LossType
        Layer
        StorageApi
        odt_test_death
        odt_test_dag_fixtures
)

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        OpTable
        MORE_LIBS
        CommonLayerLibs
        ArithmeticType
        ExecuteOp
        Kernel
)

# The scratch sizing functions against the peak a real call records (ScratchCase.h), one binary
# per family group. No library under test: each family builds layers through their factories.
add_executable(UnitTestLayerScratchGemm UnitTestLayerScratchGemm.c)
target_link_libraries(UnitTestLayerScratchGemm PRIVATE
        unity
        odt_test_scratch_case
        OpTable
        CommonLayerLibs
        LinearApi
        Conv1dApi
        Conv1dTransposedApi
        Conv2dApi
        LayerQuant
        LayerCommon
        LayerExec
        Kernel
        ArithmeticType
        Quantization
        QuantizationApi
        TensorApi
        Tensor
        RNG
)
__register_target_as_unit_test(UnitTestLayerScratchGemm)

add_executable(UnitTestLayerScratchAdd UnitTestLayerScratchAdd.c)
target_link_libraries(UnitTestLayerScratchAdd PRIVATE
        unity
        odt_test_scratch_case
        OpTable
        CommonLayerLibs
        AddApi
        AddLayer
        LayerQuant
        LayerExec
        Kernel
        ArithmeticType
        Quantization
        QuantizationApi
        Tensor
        TensorApi
        RNG
)
__register_target_as_unit_test(UnitTestLayerScratchAdd)

add_executable(UnitTestLayerScratchKwt UnitTestLayerScratchKwt.c)
target_link_libraries(UnitTestLayerScratchKwt PRIVATE
        unity
        odt_test_scratch_case
        OpTable
        CommonLayerLibs
        MultiHeadAttentionApi
        GeluApi
        ClsPosEmbedApi
        LayerQuant
        LayerCommon
        LayerExec
        Kernel
        ArithmeticType
        Quantization
        Tensor
        RNG
)
__register_target_as_unit_test(UnitTestLayerScratchKwt)

add_executable(UnitTestLayerScratchPoolNorm UnitTestLayerScratchPoolNorm.c)
target_link_libraries(UnitTestLayerScratchPoolNorm PRIVATE
        unity
        odt_test_scratch_case
        odt_test_death
        OpTable
        CommonLayerLibs
        Pool1dApi
        AdaptivePool1dApi
        SoftmaxApi
        QuantLayerApi
        LayerNormApi
        GroupNormApi
        BatchNorm1dApi
        GlobalPool2dApi
        ReluApi
        FlattenApi
        DropoutApi
        SelectTokenApi
        LastStepApi
        Scratch
        StorageApi
        LayerQuant
        LayerExec
        Kernel
        ArithmeticType
        Quantization
        QuantizationApi
        Tensor
        TensorApi
        RNG
)
__register_target_as_unit_test(UnitTestLayerScratchPoolNorm)
