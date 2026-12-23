add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        CalculateGradsSequential
        MORE_LIBS
        Scratch
        CommonLayerLibs
        LinearApi
        ReluApi
        SoftmaxApi
        Pool1dApi
        Kernel
        LayerQuant
        ArithmeticType
        LayerCommon
        LayerWeightsApi
        StateDictApi
        QuantizationApi
        Quantization
        Rounding
        TensorApi
        Tensor
        StorageApi
        Common
        Optimizer
        OptimizerApi
        SgdApi
        TrainingLoopApi
        InferenceApi
        DataLoader
        DataLoaderApi
        LossFunction
        CrossEntropy
        Distributions
        RNG
        LayerExec
        AddApi
        AddLayer
        ModelGraphApi
        Model
        OpTable
        RematScheduler
        odt_test_layer_builders
        odt_test_dag_fixtures
)

# Remat PR1a (#4): the RematPlan library (buffer table + static plan). Fixture
# models are built with the real layer factories.
add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        RematPlan
        MORE_LIBS
        Scratch
        MultiHeadAttentionApi
        odt_test_scale
        DyadicScale
        RematScheduler
        Conv2dApi
        GlobalPool2dApi
        DropoutApi
        LastStepApi
        CalculateGradsSequential
        TrainingLoopApi
        DataLoader
        CommonLayerLibs
        Conv1dApi
        LinearApi
        AddApi
        AddLayer
        ModelGraphApi
        Model
        OpTable
        ReluApi
        SoftmaxApi
        FlattenApi
        Pool1dApi
        LayerNormApi
        QuantLayerApi
        Kernel
        LayerQuant
        LayerCommon
        LayerConfigAccess
        ArithmeticType
        QuantizationApi
        Quantization
        Rounding
        TensorApi
        Tensor
        StorageApi
        Common
        LossFunction
        Distributions
        RNG
        Serialize
        Deserialize
        odt_test_death
        odt_test_dag_fixtures
)
target_include_directories(UnitTestRematPlan PRIVATE
        ${PROJECT_SOURCE_DIR}/src/userApi/training_loop/remat)

# Remat (#4): the RematScheduler library, both rows driven through the const
# vtable and the rematBegin/Next/Done/End dispatch. The placement tests reach
# the ARENA-private RematPlace.h through the source directory; RematPlan is
# listed for its PUBLIC ODT_REMAT_VERIFY.
add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        RematScheduler
        MORE_LIBS
        Scratch
        RematPlan
        CommonLayerLibs
        Conv1dApi
        LinearApi
        AddApi
        AddLayer
        ModelGraphApi
        Model
        OpTable
        CalculateGradsSequential
        InferenceApi
        TrainingLoopApi
        OdtHook
        DataLoader
        ReluApi
        SoftmaxApi
        FlattenApi
        Pool1dApi
        MaxPool1d
        QuantLayerApi
        LayerNormApi
        Kernel
        LayerQuant
        LayerCommon
        LayerConfigAccess
        ArithmeticType
        QuantizationApi
        Quantization
        Rounding
        TensorApi
        Tensor
        StorageApi
        Common
        LossFunction
        Distributions
        RNG
        odt_test_death
        odt_test_scratch_models
        Conv1d
        Conv2dApi
        Conv2d
        GlobalPool2dApi
        GlobalAvgPool2d
        ClsPosEmbedApi
        ClsPosEmbed
        MultiHeadAttentionApi
        MultiHeadAttention
        LayerNorm
        GeluApi
        Gelu
        SelectTokenApi
        SelectToken
        BatchNorm1dApi
        BatchNorm1d
        LayerExec
        odt_test_dag_fixtures
)
target_include_directories(UnitTestRematScheduler PRIVATE
        ${PROJECT_SOURCE_DIR}/src/userApi/training_loop/remat)

# Remat (#4): the RematCheck library, driven over real schedulers on
# both rows. RematScheduler and RematPlan are listed because the tests build
# schedulers and read the table (RematPlan.h). Only with the validator
# compiled in (ODT_REMAT_CHECK).
if(ODT_REMAT_CHECK)
add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        RematCheck
        MORE_LIBS
        Scratch
        RematScheduler
        RematPlan
        CommonLayerLibs
        Conv1dApi
        LinearApi
        AddApi
        AddLayer
        ModelGraphApi
        Model
        OpTable
        ReluApi
        SoftmaxApi
        FlattenApi
        Pool1dApi
        QuantLayerApi
        LayerNormApi
        Kernel
        LayerQuant
        LayerCommon
        LayerConfigAccess
        ArithmeticType
        QuantizationApi
        Quantization
        Rounding
        TensorApi
        Tensor
        StorageApi
        Common
        LossFunction
        Distributions
        RNG
        odt_test_death
        odt_test_dag_fixtures
)
endif()

# Remat PR2 (#4): every scheduler row and plan against an explicit HEAP +
# STORE_ALL reference with the same call key (remat D57), over a fixture zoo.
# Registered by hand, like UnitTestDeathTest: add_elastic_ai_unit_test names
# the binary after its LIB_UNDER_TEST, and this binary tests the driver across
# the scheduler libraries rather than one library on its own. RematCheck is
# listed for its PUBLIC ODT_REMAT_CHECK.
add_executable(UnitTestCalculateGradsConformance UnitTestCalculateGradsConformance.c)
target_link_libraries(UnitTestCalculateGradsConformance PRIVATE
        Scratch
        CalculateGradsSequential
        unity
        RematCheck
        RematScheduler
        RematPlan
        CommonLayerLibs
        Conv1dApi
        LinearApi
        ReluApi
        SoftmaxApi
        FlattenApi
        Pool1dApi
        QuantLayerApi
        LayerNormApi
        GroupNormApi
        DropoutApi
        BatchNorm1dApi
        Conv1dTransposedApi
        AdaptivePool1dApi
        Kernel
        LayerQuant
        LayerCommon
        LayerConfigAccess
        ArithmeticType
        QuantizationApi
        Quantization
        Rounding
        TensorApi
        Tensor
        StorageApi
        Common
        OdtHook
        TrainingLoopApi
        InferenceApi
        DataLoader
        LossFunction
        Distributions
        RNG
        odt_test_death
)
__register_target_as_unit_test(UnitTestCalculateGradsConformance)

# Remat PR2 (#4): the driver-level deaths (tampered plans, decorator rows,
# schedule-key mismatches), each asserted on both rows. Registered by hand
# like the conformance binary; a binary of its own because the deaths need
# small models and decorator rows, not the zoo. RematPlan is listed
# because the tamper tests edit the plan (RematPlan.h); RematCheck for its
# PUBLIC ODT_REMAT_CHECK, which gates the validator's deaths.
add_executable(UnitTestCalculateGradsDeaths UnitTestCalculateGradsDeaths.c)
target_link_libraries(UnitTestCalculateGradsDeaths PRIVATE
        Scratch
        CalculateGradsSequential
        unity
        RematCheck
        RematScheduler
        RematPlan
        CommonLayerLibs
        Conv1dApi
        LinearApi
        AddApi
        AddLayer
        ModelGraphApi
        Model
        OpTable
        ReluApi
        SoftmaxApi
        FlattenApi
        Pool1dApi
        QuantLayerApi
        LayerNormApi
        Kernel
        LayerQuant
        LayerCommon
        LayerConfigAccess
        ArithmeticType
        QuantizationApi
        Quantization
        Rounding
        TensorApi
        Tensor
        StorageApi
        Common
        OdtHook
        TrainingLoopApi
        InferenceApi
        DataLoader
        LossFunction
        Distributions
        RNG
        odt_test_death
        odt_test_dag_fixtures
)
__register_target_as_unit_test(UnitTestCalculateGradsDeaths)
