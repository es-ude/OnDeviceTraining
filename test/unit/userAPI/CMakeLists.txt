add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        StorageApi
        MORE_LIBS
        odt_test_death
)


add_elastic_ai_unit_test(LIB_UNDER_TEST MemProfile MORE_LIBS StorageApi)


add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        LayerQuant
        MORE_LIBS
        ArithmeticType
        Common
        QuantizationApi
        Quantization
        Rounding
        TensorApi
        StorageApi
)


add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        LayerWeightsApi
        MORE_LIBS
        Common
        RNG
        LinearApi
        Conv1dApi
        ReluApi
        Relu
        Conv1dTransposedApi
        LayerNormApi
        QuantizationApi
        LayerQuant
        LayerCommon
        Quantization
        Rounding
        Linear
        Conv1d
        Conv1dTransposed
        LayerNorm
        Kernel
        Tensor
        TensorApi
        DyadicScale
        odt_test_death
        odt_test_layer_builders
)


add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        StateDictApi
        MORE_LIBS
        LossType
        Conv1dApi
        Conv1d
        Kernel
        ArithmeticType
        MultiHeadAttentionApi
        MultiHeadAttention
        Common
        RNG
        LinearApi
        ReluApi
        LayerNormApi
        LayerQuant
        QuantizationApi
        LayerWeightsApi
        LayerCommon
        Quantization
        Rounding
        Linear
        Relu
        LayerNorm
        Tensor
        TensorApi
        odt_test_death
)


add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        InferenceApi
        MORE_LIBS
        Scratch
        StorageApi
        AddApi
        AddLayer
        ModelGraphApi
        Model
        OpTable
        RematScheduler
        LayerExec
        RNG
        CommonLayerLibs
        DropoutApi
        TensorApi
        LinearApi
        LayerWeightsApi
        ReluApi
        Pool1dApi
        Kernel
        LayerNormApi
        LayerNorm
        LayerQuant
        ArithmeticType
        Quantization
        QuantizationApi
        LossFunction
        DataLoader
        odt_test_death
        odt_test_layer_builders
        odt_test_dag_fixtures
)


add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        TrainingLoopApi
        MORE_LIBS
        Scratch
        RNG
        RematScheduler
        RematPlan
        TrainingEpochDefault
        TrainingBatchDefault
        CalculateGradsSequential
        CommonLayerLibs
        TensorApi
        LinearApi
        FlattenApi
        Conv1dApi
        AdaptivePool1dApi
        ArithmeticType
        ReluApi
        SgdApi
        QuantizationApi
        LossFunction
        InferenceApi
        DataLoader
        DataLoaderApi
        StorageApi
        LrScheduler
        BsScheduler
        OptimizerApi
        Sgd
        Optimizer
        odt_test_death
        odt_test_layer_builders
        odt_test_assert
)

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        Conv1dApi
        MORE_LIBS
        ArithmeticType
        Common
        LayerQuant
        LayerCommon
        QuantizationApi
        Quantization
        Rounding
        Conv1d
        Distributions
        RNG
        Kernel
        Tensor
        TensorApi
        odt_test_death
)

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        ClsPosEmbedApi
        MORE_LIBS
        ClsPosEmbed
        CommonLayerLibs
        LayerQuant
        LayerCommon
        QuantizationApi
        Quantization
        Distributions
        RNG
        Tensor
        TensorApi
        StorageApi
        Common
)

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        MultiHeadAttentionApi
        MORE_LIBS
        MultiHeadAttention
        CommonLayerLibs
        Model
        LossType
        Optimizer
        ParameterWalk
        LayerQuant
        LayerCommon
        QuantizationApi
        Quantization
        RNG
        Tensor
        TensorApi
        StorageApi
        Common
)

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        Conv2dApi
        MORE_LIBS
        ArithmeticType
        Common
        CommonLayerLibs
        Conv2d
        LayerQuant
        LayerCommon
        LossType
        Model
        Optimizer
        OptimizerApi
        QuantizationApi
        Quantization
        Rounding
        Distributions
        RNG
        Kernel
        Tensor
        TensorApi
        odt_test_assert
        odt_test_death
)

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        Conv1dTransposedApi
        MORE_LIBS
        ArithmeticType
        Common
        LayerQuant
        LayerCommon
        QuantizationApi
        Quantization
        Rounding
        Conv1dTransposed
        Distributions
        RNG
        Kernel
        Tensor
        TensorApi
        odt_test_death
)

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        Pool1dApi
        MORE_LIBS
        ArithmeticType
        Common
        LayerQuant
        QuantizationApi
        Quantization
        Rounding
        MaxPool1d
        AvgPool1d
        Kernel
        Tensor
        TensorApi
        StorageApi
        InferenceApi
        LossFunction
        DataLoader
        odt_test_death
)

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        AdaptivePool1dApi
        MORE_LIBS
        ArithmeticType
        Common
        LayerQuant
        QuantizationApi
        Quantization
        Rounding
        AdaptiveAvgPool1d
        TensorApi
        odt_test_death
)

add_executable(UnitTestDropoutIntegration UnitTestDropoutIntegration.c)
target_link_libraries(UnitTestDropoutIntegration PRIVATE
        unity
        TrainingLoopApi
        CalculateGradsSequential
        CommonLayerLibs
        DropoutApi
        Dropout
        Bernoulli
        RNG
        OptimizerApi
        SgdApi
        Sgd
        Optimizer
        StateDictApi
        LayerQuant
        LayerCommon
        LinearApi
        TensorApi
        QuantizationApi
        LossFunction
        InferenceApi
        DataLoader
        DataLoaderApi
        StorageApi
        Serialize
        Deserialize
        odt_test_layer_builders
)
__register_target_as_unit_test(UnitTestDropoutIntegration)

add_executable(UnitTestLayerNormIntegration UnitTestLayerNormIntegration.c)
target_link_libraries(UnitTestLayerNormIntegration PRIVATE
        unity
        TrainingLoopApi
        RNG
        CalculateGradsSequential
        CommonLayerLibs
        LayerNormApi
        LayerNorm
        OptimizerApi
        SgdApi
        Sgd
        Optimizer
        LayerQuant
        LayerCommon
        LinearApi
        TensorApi
        QuantizationApi
        LossFunction
        InferenceApi
        DataLoader
        StorageApi
)
__register_target_as_unit_test(UnitTestLayerNormIntegration)

add_executable(UnitTestGroupNormIntegration UnitTestGroupNormIntegration.c)
target_link_libraries(UnitTestGroupNormIntegration PRIVATE
        unity
        TrainingLoopApi
        RNG
        TrainingEpochDefault
        TrainingBatchDefault
        CalculateGradsSequential
        CommonLayerLibs
        GroupNormApi
        GroupNorm
        Reduce
        Conv1dApi
        Conv1d
        AdaptivePool1dApi
        FlattenApi
        SoftmaxApi
        ReluApi
        LinearApi
        OptimizerApi
        SgdApi
        Sgd
        Optimizer
        StateDictApi
        LayerQuant
        LayerCommon
        TensorApi
        QuantizationApi
        LossFunction
        InferenceApi
        DataLoader
        DataLoaderApi
        StorageApi
)
__register_target_as_unit_test(UnitTestGroupNormIntegration)

# #460: Ghost-BN cadence through trainingBatchDefault vs a PyTorch
# chunked reference -- mirrors generate_expected_microbatch.py's
# CMake wiring (:571-580).
set(GEN_BN_CADENCE_HEADER ${CMAKE_CURRENT_BINARY_DIR}/expected_bn_cadence.h)
add_custom_command(
        OUTPUT ${GEN_BN_CADENCE_HEADER}
        COMMAND uv run ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_bn_cadence.py
                --out ${GEN_BN_CADENCE_HEADER}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_bn_cadence.py
        COMMENT "Generating expected_bn_cadence.h via PyTorch"
        VERBATIM
)
add_custom_target(generate_expected_bn_cadence DEPENDS ${GEN_BN_CADENCE_HEADER})

add_executable(UnitTestBatchNorm1dIntegration UnitTestBatchNorm1dIntegration.c)
target_link_libraries(UnitTestBatchNorm1dIntegration PRIVATE
        unity
        TrainingLoopApi
        RNG
        TrainingEpochDefault
        TrainingBatchDefault
        CalculateGradsSequential
        CommonLayerLibs
        BatchNorm1dApi
        BatchNorm1d
        Reduce
        FlattenApi
        LinearApi
        LayerConfigAccess
        LayerWeightsApi
        OptimizerApi
        SgdApi
        Sgd
        Optimizer
        StateDictApi
        LayerQuant
        LayerCommon
        TensorApi
        QuantizationApi
        LossFunction
        InferenceApi
        DataLoader
        DataLoaderApi
        StorageApi
        odt_test_death
        odt_test_layer_builders
)
add_dependencies(UnitTestBatchNorm1dIntegration generate_expected_bn_cadence)
target_include_directories(UnitTestBatchNorm1dIntegration PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
__register_target_as_unit_test(UnitTestBatchNorm1dIntegration)

add_executable(UnitTestAdaptiveAvgPool1dIntegration UnitTestAdaptiveAvgPool1dIntegration.c)
target_link_libraries(UnitTestAdaptiveAvgPool1dIntegration PRIVATE
        unity
        TrainingLoopApi
        RNG
        CalculateGradsSequential
        CommonLayerLibs
        AdaptivePool1dApi
        OptimizerApi
        SgdApi
        Sgd
        Optimizer
        StateDictApi
        LayerQuant
        TensorApi
        QuantizationApi
        LossFunction
        InferenceApi
        DataLoader
        StorageApi
)
__register_target_as_unit_test(UnitTestAdaptiveAvgPool1dIntegration)

add_executable(UnitTestMultiLayerTraining UnitTestMultiLayerTraining.c)
target_link_libraries(UnitTestMultiLayerTraining PRIVATE
        unity
        Pool1dApi
        AdaptivePool1dApi
        TrainingLoopApi
        TrainingEpochDefault
        TrainingBatchDefault
        CalculateGradsSequential
        CommonLayerLibs
        TensorApi
        LinearApi
        Conv1dApi
        Conv1d
        LayerNormApi
        LayerNorm
        GroupNormApi
        GroupNorm
        Reduce
        FlattenApi
        LayerQuant
        ArithmeticType
        ReluApi
        SoftmaxApi
        Softmax
        OptimizerApi
        SgdApi
        QuantizationApi
        LossFunction
        InferenceApi
        DataLoader
        DataLoaderApi
        RNG
        StorageApi
        odt_test_death
        odt_test_layer_builders
)
# BFP epic PR6 Task 2 (P6-1 loop-contract e2e): the Linear->Softmax->MSE
# weight-grad fixture is single-sourced in the Softmax goldgen header (layer/
# generate_expected_softmax.py) so the C consumer here and UnitTestSoftmax
# never drift apart.
add_dependencies(UnitTestMultiLayerTraining generate_expected_softmax)
target_include_directories(UnitTestMultiLayerTraining PRIVATE
        ${CMAKE_CURRENT_BINARY_DIR}/../layer)
__register_target_as_unit_test(UnitTestMultiLayerTraining)

add_executable(UnitTestMnistSmoke UnitTestMnistSmoke.c)
target_link_libraries(UnitTestMnistSmoke PRIVATE
        unity
        TrainingLoopApi
        RNG
        TrainingEpochDefault
        TrainingBatchDefault
        CalculateGradsSequential
        CommonLayerLibs
        TensorApi
        LinearApi
        LayerQuant
        ReluApi
        SoftmaxApi
        OptimizerApi
        SgdApi
        QuantizationApi
        LossFunction
        InferenceApi
        DataLoader
        DataLoaderApi
        StorageApi
        odt_test_layer_builders
)
__register_target_as_unit_test(UnitTestMnistSmoke)

add_executable(UnitTestFlattenIntegration UnitTestFlattenIntegration.c)
target_link_libraries(UnitTestFlattenIntegration PRIVATE
        unity
        TrainingLoopApi
        RNG
        CalculateGradsSequential
        CommonLayerLibs
        FlattenApi
        LinearApi
        SoftmaxApi
        LayerQuant
        SgdApi
        TensorApi
        QuantizationApi
        LossFunction
        InferenceApi
        DataLoader
        StorageApi
)
__register_target_as_unit_test(UnitTestFlattenIntegration)

add_executable(UnitTestBiaslessConvOptim UnitTestBiaslessConvOptim.c)
target_link_libraries(UnitTestBiaslessConvOptim PRIVATE
        LossType
        unity
        Conv1dApi
        Conv1d
        Conv1dTransposedApi
        Conv1dTransposed
        ConvTranspose1dKernel
        Conv1dKernel
        SlidingWindow1d
        LinearApi
        Linear
        OptimizerApi
        SgdApi
        Sgd
        Optimizer
        ArithmeticType
        Common
        LayerQuant
        LayerCommon
        QuantizationApi
        Quantization
        Rounding
        Distributions
        RNG
        Kernel
        Tensor
        TensorApi
        StorageApi
)
__register_target_as_unit_test(UnitTestBiaslessConvOptim)

add_executable(UnitTestOptimizerScaling UnitTestOptimizerScaling.c)
target_link_libraries(UnitTestOptimizerScaling PRIVATE
        LossType
        odt_test_scale
        unity
        DyadicScale
        OptimizerApi
        SgdApi
        Sgd
        Optimizer
        LinearApi
        ArithmeticType
        CommonLayerLibs
        TensorApi
        QuantizationApi
        StorageApi
        RNG
        odt_test_layer_builders
        odt_test_death
)
__register_target_as_unit_test(UnitTestOptimizerScaling)

add_executable(UnitTestQuantizationApiBitsControl UnitTestQuantizationApiBitsControl.c)
target_link_libraries(UnitTestQuantizationApiBitsControl PRIVATE
        unity
        QuantizationApi
        Quantization
        Rounding
        odt_test_death
)
__register_target_as_unit_test(UnitTestQuantizationApiBitsControl)
add_executable(UnitTestQuantLayerIntegration UnitTestQuantLayerIntegration.c)
target_link_libraries(UnitTestQuantLayerIntegration PRIVATE
        unity
        TrainingLoopApi
        RNG
        CalculateGradsSequential
        CommonLayerLibs
        LayerNormApi
        LayerNorm
        QuantizationLayer
        OptimizerApi
        SgdApi
        Sgd
        Optimizer
        LayerQuant
        ArithmeticType
        LayerCommon
        LinearApi
        QuantLayerApi
        ModelValidationApi
        TensorApi
        QuantizationApi
        LossFunction
        InferenceApi
        DataLoader
        StorageApi
        Conv1dTransposed
        Conv1dKernel
        ConvTranspose1dKernel
        Kernel
        odt_test_layer_builders
)
__register_target_as_unit_test(UnitTestQuantLayerIntegration)

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        ModelValidationApi
        MORE_LIBS
        LossType
        ArithmeticType
        CommonLayerLibs
        LinearApi
        LayerCommon
        LayerQuant
        QuantizationApi
        Quantization
        Rounding
        TensorApi
        StorageApi
)

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        LayerConfigAccess
        MORE_LIBS
        RNG
        ArithmeticType
        CommonLayerLibs
        BatchNorm1dApi
        BatchNorm1d
        LinearApi
        ReluApi
        SoftmaxApi
        Conv1dApi
        Conv1dTransposedApi
        Pool1dApi
        AdaptivePool1dApi
        DropoutApi
        LayerNormApi
        GroupNormApi
        GroupNorm
        Reduce
        QuantLayerApi
        FlattenApi
        SelectTokenApi
        LastStepApi
        LayerCommon
        LayerQuant
        QuantizationApi
        Quantization
        Rounding
        Tensor
        TensorApi
        StorageApi
        odt_test_death
)

# #152 PR3b: stacked micro-batch training -- trainingBatchDefault's
# chunk walk + gather, parity across m, the PyTorch B=4 gold, the FLOAT32 gate
# and the four divisibility checks. Own binary: model A needs the ConvT, pool
# and norm factories no other loop test links together.
set(GEN_MICROBATCH_HEADER ${CMAKE_CURRENT_BINARY_DIR}/expected_microbatch.h)
add_custom_command(
        OUTPUT ${GEN_MICROBATCH_HEADER}
        COMMAND uv run ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_microbatch.py
                --out ${GEN_MICROBATCH_HEADER}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_microbatch.py
        COMMENT "Generating expected_microbatch.h via PyTorch"
        VERBATIM
)
add_custom_target(generate_expected_microbatch DEPENDS ${GEN_MICROBATCH_HEADER})

add_executable(UnitTestMicroBatchStacking UnitTestMicroBatchStacking.c)
target_link_libraries(UnitTestMicroBatchStacking PRIVATE
        Scratch
        unity
        TrainingLoopApi
        TrainingEpochDefault
        TrainingBatchDefault
        CalculateGradsSequential
        RematScheduler
        CommonLayerLibs
        LayerConfigAccess
        LinearApi
        ReluApi
        SoftmaxApi
        BfpSoftmaxExp
        Conv1dApi
        Conv1dTransposedApi
        Pool1dApi
        AdaptivePool1dApi
        FlattenApi
        LayerNormApi
        GroupNormApi
        DropoutApi
        QuantLayerApi
        LayerQuant
        LayerCommon
        LayerWeightsApi
        ArithmeticType
        ExecuteOp
        Kernel
        Quantization
        QuantizationApi
        TensorApi
        Tensor
        Rounding
        StorageApi
        LossFunction
        InferenceApi
        DataLoader
        DataLoaderApi
        OptimizerApi
        Optimizer
        Sgd
        SgdApi
        BsScheduler
        RNG
        Bernoulli
        Reduce
        Common
        odt_test_death
)
add_dependencies(UnitTestMicroBatchStacking generate_expected_microbatch)
target_include_directories(UnitTestMicroBatchStacking PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
__register_target_as_unit_test(UnitTestMicroBatchStacking)

# DAG models against PyTorch: every admitted remat plan trains a DAG to the
# same gold grads, bit-equal to the NULL-call reference. Own binary: an
# acceptance test has no library under test, and it needs the gold generator.
set(GEN_DAG_HEADER ${CMAKE_CURRENT_BINARY_DIR}/expected_dag.h)
add_custom_command(
        OUTPUT ${GEN_DAG_HEADER}
        COMMAND uv run ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_dag.py
                --out ${GEN_DAG_HEADER}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_dag.py
        COMMENT "Generating expected_dag.h via PyTorch"
        VERBATIM
)
add_custom_target(generate_expected_dag DEPENDS ${GEN_DAG_HEADER})

add_executable(UnitTestDagTraining UnitTestDagTraining.c)
target_link_libraries(UnitTestDagTraining PRIVATE
        odt_test_assert
        Scratch
        unity
        QuantLayerApi
        ModelGraphApi
        Model
        OpTable
        AddApi
        AddLayer
        TrainingLoopApi
        TrainingEpochDefault
        TrainingBatchDefault
        CalculateGradsSequential
        RematScheduler
        RematPlan
        CommonLayerLibs
        LayerConfigAccess
        LinearApi
        ReluApi
        SoftmaxApi
        BfpSoftmaxExp
        Pool1dApi
        MaxPool1d
        AvgPool1d
        DropoutApi
        Dropout
        Conv1dApi
        BatchNorm1dApi
        BatchNorm1d
        FlattenApi
        LayerQuant
        LayerCommon
        LayerWeightsApi
        ArithmeticType
        Quantization
        QuantizationApi
        TensorApi
        TensorConversion
        Tensor
        Rounding
        StorageApi
        LossFunction
        InferenceApi
        DataLoader
        DataLoaderApi
        OptimizerApi
        Optimizer
        Sgd
        SgdApi
        RNG
        Reduce
        Common
        odt_test_death
        odt_test_layer_builders
        odt_test_dag_fixtures
)
add_dependencies(UnitTestDagTraining generate_expected_dag)
target_include_directories(UnitTestDagTraining PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
__register_target_as_unit_test(UnitTestDagTraining)

add_elastic_ai_unit_test(
        LIB_UNDER_TEST StackGather
        MORE_LIBS
        LossType
        RNG
        TensorApi
        Tensor
        QuantizationApi
        Quantization
        StorageApi
        LayerConfigAccess
        ArithmeticType
        CommonLayerLibs
        LinearApi
        Linear
        LayerQuant
        Common
        odt_test_death
)

add_executable(UnitTestStackedEvaluation UnitTestStackedEvaluation.c)
target_link_libraries(UnitTestStackedEvaluation PRIVATE
        unity
        TrainingLoopApi
        TrainingEpochDefault
        TrainingBatchDefault
        StackGather
        CalculateGradsSequential
        CommonLayerLibs
        LayerConfigAccess
        LinearApi
        ReluApi
        Conv1dApi
        BatchNorm1dApi
        BatchNorm1d
        Reduce
        FlattenApi
        LayerQuant
        LayerCommon
        LayerWeightsApi
        ArithmeticType
        Quantization
        QuantizationApi
        TensorApi
        Tensor
        StorageApi
        InferenceApi
        LossFunction
        DataLoader
        DataLoaderApi
        OptimizerApi
        Optimizer
        Sgd
        SgdApi
        RNG
        Common
        odt_test_death
)
__register_target_as_unit_test(UnitTestStackedEvaluation)

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        ModelGraphApi
        MORE_LIBS
        LossType
        Model
        OpTable
        CommonLayerLibs
        StorageApi
        odt_test_death
)

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        AddApi
        MORE_LIBS
        AddLayer
        Layer
        LayerQuant
        LayerConfigAccess
        Model
        Optimizer
        LossType
        ArithmeticType
        ExecuteOp
        Quantization
        QuantizationApi
        Rounding
        Tensor
        TensorApi
        StorageApi
        Common
        odt_test_death
)

# Scale-storage bit-identity pin: the float-storage outputs of every canonical-scale
# boundary case, captured before the storage type became odtScale_t.
add_executable(UnitTestScaleStorageIdentity UnitTestScaleStorageIdentity.c)
target_link_libraries(UnitTestScaleStorageIdentity PRIVATE
        odt_test_scale
        unity
        LossType
        TensorApi
        QuantizationApi
        Quantization
        Tensor
        TensorConversion
        Matmul
        Mul
        Div
        Serialize
        Deserialize
        Layer
        CommonLayerLibs
        DropoutApi
        Dropout
        LayerNormApi
        LayerNorm
        LayerQuant
        ArithmeticType
        Common
        RNG
        StorageApi
        DyadicScale
)
__register_target_as_unit_test(UnitTestScaleStorageIdentity)

# The tiny 2D CNN T2D against PyTorch in every arithmetic arm: the acceptance test of the 2D
# layers. Own binary: it has no library under test and needs the gold generator.
set(GEN_CNN2D_HEADER ${CMAKE_CURRENT_BINARY_DIR}/expected_cnn2d.h)
add_custom_command(
        OUTPUT ${GEN_CNN2D_HEADER}
        COMMAND uv run ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_cnn2d.py
                --out ${GEN_CNN2D_HEADER}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_cnn2d.py
        COMMENT "Generating expected_cnn2d.h via PyTorch"
        VERBATIM
)
add_custom_target(generate_expected_cnn2d DEPENDS ${GEN_CNN2D_HEADER})

add_executable(UnitTestCnn2dTraining UnitTestCnn2dTraining.c)
target_link_libraries(UnitTestCnn2dTraining PRIVATE
        Scratch
        unity
        ModelGraphApi
        Model
        OpTable
        AddApi
        AddLayer
        Conv2dApi
        Conv2d
        GlobalPool2dApi
        GlobalAvgPool2d
        TrainingLoopApi
        TrainingEpochDefault
        TrainingBatchDefault
        CalculateGradsSequential
        RematScheduler
        RematPlan
        CommonLayerLibs
        LayerConfigAccess
        LinearApi
        ReluApi
        SoftmaxApi
        FlattenApi
        LayerQuant
        LayerCommon
        LayerWeightsApi
        ArithmeticType
        Quantization
        QuantizationApi
        TensorApi
        Tensor
        Rounding
        StorageApi
        MemProfile
        LossFunction
        InferenceApi
        DataLoader
        DataLoaderApi
        OptimizerApi
        Optimizer
        Sgd
        SgdApi
        RNG
        Common
        odt_test_death
        odt_test_layer_builders
)
add_dependencies(UnitTestCnn2dTraining generate_expected_cnn2d)
target_include_directories(UnitTestCnn2dTraining PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
__register_target_as_unit_test(UnitTestCnn2dTraining)

# Tiny KWT against PyTorch: the acceptance test of the transformer layers together. Own binary:
# it has no library under test and needs the gold generator.
set(GEN_KWT_HEADER ${CMAKE_CURRENT_BINARY_DIR}/expected_kwt.h)
add_custom_command(
        OUTPUT ${GEN_KWT_HEADER}
        COMMAND uv run ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_kwt.py
                --out ${GEN_KWT_HEADER}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_kwt.py
        COMMENT "Generating expected_kwt.h via PyTorch"
        VERBATIM
)
add_custom_target(generate_expected_kwt DEPENDS ${GEN_KWT_HEADER})

add_executable(UnitTestKwtTraining UnitTestKwtTraining.c)
target_link_libraries(UnitTestKwtTraining PRIVATE
        Scratch
        unity
        ModelGraphApi
        Model
        OpTable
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
        GeluApi
        Gelu
        SelectTokenApi
        SelectToken
        LinearApi
        SoftmaxApi
        TrainingLoopApi
        TrainingEpochDefault
        TrainingBatchDefault
        CalculateGradsSequential
        RematScheduler
        RematPlan
        CommonLayerLibs
        LayerQuant
        LayerCommon
        ArithmeticType
        Quantization
        QuantizationApi
        TensorApi
        Tensor
        StorageApi
        LossFunction
        InferenceApi
        DataLoader
        DataLoaderApi
        OptimizerApi
        Optimizer
        ParameterWalk
        AdamWApi
        AdamW
        LrScheduler
        RNG
        Common
        odt_test_layer_builders
)
add_dependencies(UnitTestKwtTraining generate_expected_kwt)
target_include_directories(UnitTestKwtTraining PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
__register_target_as_unit_test(UnitTestKwtTraining)

# Tiny dilated TCN (causal Conv1d, GroupNorm, residual ADD, LastStep) trained through
# trainingRun on the HAR TCN's arms, the FLOAT32 ones against the PyTorch twin. Own binary: it
# has no library under test and needs the gold generator, which imports the twin.
set(GEN_TCN_HEADER ${CMAKE_CURRENT_BINARY_DIR}/expected_tcn.h)
add_custom_command(
        OUTPUT ${GEN_TCN_HEADER}
        COMMAND uv run ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_tcn.py
                --out ${GEN_TCN_HEADER}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_tcn.py
                ${PROJECT_SOURCE_DIR}/examples/har_tcn/train_pytorch.py
                ${PROJECT_SOURCE_DIR}/examples/kws_tcresnet8/train_pytorch.py
        COMMENT "Generating expected_tcn.h via PyTorch"
        VERBATIM
)
add_custom_target(generate_expected_tcn DEPENDS ${GEN_TCN_HEADER})

add_executable(UnitTestTcnTraining UnitTestTcnTraining.c)
target_link_libraries(UnitTestTcnTraining PRIVATE
        Scratch
        unity
        ModelGraphApi
        Model
        OpTable
        AddApi
        AddLayer
        Conv1dApi
        Conv1d
        GroupNormApi
        GroupNorm
        LastStepApi
        LastStep
        QuantLayerApi
        QuantizationLayer
        ReluApi
        LinearApi
        SoftmaxApi
        TrainingLoopApi
        TrainingEpochDefault
        TrainingBatchDefault
        CalculateGradsSequential
        RematScheduler
        RematPlan
        CommonLayerLibs
        LayerQuant
        LayerCommon
        ArithmeticType
        Quantization
        QuantizationApi
        Rounding
        TensorApi
        Tensor
        StorageApi
        LossFunction
        InferenceApi
        DataLoader
        DataLoaderApi
        OptimizerApi
        Optimizer
        ParameterWalk
        AdamWApi
        AdamW
        RNG
        Common
        odt_test_layer_builders
)
add_dependencies(UnitTestTcnTraining generate_expected_tcn)
target_include_directories(UnitTestTcnTraining PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
__register_target_as_unit_test(UnitTestTcnTraining)

# The scheduler scratch block, and chain inference's per-layer block, keep a training or eval
# call's stack flat in the spatial size and the sequence length (ScratchModels.h: the inverted
# residual block and a tiny KWT). Own binary: it has no library under test.
add_executable(UnitTestScratchStack UnitTestScratchStack.c)
target_link_libraries(UnitTestScratchStack PRIVATE
        Scratch
        unity
        ModelGraphApi
        Model
        OpTable
        AddApi
        AddLayer
        Conv2dApi
        Conv2d
        GlobalPool2dApi
        GlobalAvgPool2d
        Conv1dApi
        Conv1d
        ClsPosEmbedApi
        ClsPosEmbed
        MultiHeadAttentionApi
        MultiHeadAttention
        LayerNormApi
        LayerNorm
        GeluApi
        Gelu
        SelectTokenApi
        SelectToken
        TrainingLoopApi
        CalculateGradsSequential
        RematScheduler
        RematPlan
        CommonLayerLibs
        LayerConfigAccess
        LinearApi
        ReluApi
        SoftmaxApi
        FlattenApi
        LayerQuant
        LayerCommon
        ArithmeticType
        Quantization
        QuantizationApi
        TensorApi
        Tensor
        Rounding
        StorageApi
        MemProfile
        odt_test_stack_growth
        LossFunction
        InferenceApi
        DataLoader
        RNG
        Common
        odt_test_scratch_models
)
__register_target_as_unit_test(UnitTestScratchStack)

# Momentum folding (optimizerSetMomentumFold): driven through trainingEpochDefault.
add_executable(UnitTestMomentumFold UnitTestMomentumFold.c)
target_link_libraries(UnitTestMomentumFold PRIVATE
        unity
        TrainingEpochDefault
        TrainingBatchDefault
        TrainingLoopApi
        CalculateGradsSequential
        RematScheduler
        Scratch
        CommonLayerLibs
        LinearApi
        SoftmaxApi
        DataLoader
        DataLoaderApi
        LossFunction
        ArithmeticType
        OptimizerApi
        SgdApi
        AdamWApi
        Sgd
        AdamW
        Optimizer
        OptimizerKeys
        ParameterWalk
        TensorApi
        TensorConversion
        Tensor
        QuantizationApi
        Quantization
        DyadicScale
        StorageApi
        RNG
        odt_test_layer_builders
        odt_test_death
)
__register_target_as_unit_test(UnitTestMomentumFold)
