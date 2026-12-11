# examples/_shared is example tooling, not framework code, but its sink and
# gate are the sweep's observability layer -- same unit-test discipline.
# Explicit add_executable (not add_elastic_ai_unit_test): the library name
# examples_shared does not follow the UnitTest<Lib> naming rule.
add_executable(UnitTestNpyDumpSink UnitTestNpyDumpSink.c)
target_link_libraries(UnitTestNpyDumpSink PRIVATE
        unity
        examples_shared
        Layer
        NPYLoaderApi
        NPYLoader
        DataLoader
        TensorApi
        QuantizationApi
        TensorConversion
        Tensor
        Quantization
        Rounding
        Common
        StorageApi
        odt_test_death
)
target_compile_definitions(UnitTestNpyDumpSink PRIVATE
        NPY_DUMP_SINK_TEST_DIR="${CMAKE_CURRENT_BINARY_DIR}")
__register_target_as_unit_test(UnitTestNpyDumpSink)

add_executable(UnitTestParamGate UnitTestParamGate.c)
target_link_libraries(UnitTestParamGate PRIVATE
        unity
        examples_shared
        TensorApi
        QuantizationApi
        TensorConversion
        Tensor
        Quantization
        Rounding
        Common
        StorageApi
        odt_test_death
        ArithmeticType
)
__register_target_as_unit_test(UnitTestParamGate)

# remat_select.c: the trainers' REMAT_PLAN parser, its masks, its log lines
# and the problem dump (#4). The headers it includes come from the libraries
# listed here; the layer APIs, LayerQuant, LayerCommon, Kernel and RNG build
# the HAR-shaped models the dump tests write.
add_executable(UnitTestRematSelect UnitTestRematSelect.c)
target_link_libraries(UnitTestRematSelect PRIVATE
        Scratch
        unity
        examples_shared
        RematScheduler
        LayerConfigAccess
        AddApi
        AddLayer
        ModelGraphApi
        Model
        OpTable
        Conv1dApi
        LinearApi
        ReluApi
        SoftmaxApi
        FlattenApi
        Pool1dApi
        AdaptivePool1dApi
        BatchNorm1dApi
        BatchNorm1d
        DropoutApi
        Dropout
        LayerQuant
        LayerCommon
        Kernel
        RNG
        LossFunction
        Layer
        Tensor
        Quantization
        Rounding
        Common
        odt_test_death
)
__register_target_as_unit_test(UnitTestRematSelect)

# bfp_dataset.c: the offline FLOAT32 -> BFP dataset conversion of the
# full-integer HAR path (its bit identity with the online input layer), the
# ODTA tensor-array file and the exact one-hot check.
add_executable(UnitTestBfpDataset UnitTestBfpDataset.c)
target_link_libraries(UnitTestBfpDataset PRIVATE
        LossType
        unity
        examples_shared
        QuantizationLayer
        Layer
        LayerExec
        NPYLoaderApi
        DataLoader
        Serialize
        Deserialize
        SerialWire
        TensorApi
        QuantizationApi
        TensorConversion
        Tensor
        Quantization
        Rounding
        RNG
        Common
        StorageApi
        odt_test_death
)
target_compile_definitions(UnitTestBfpDataset PRIVATE
        BFP_DATASET_TEST_DIR="${CMAKE_CURRENT_BINARY_DIR}")
__register_target_as_unit_test(UnitTestBfpDataset)
