# The finetune golden of odt.ir2c, compiled as checked in and run on synthetic data, so the
# sanitizer presets cover a generated program's stage switch. Explicit add_executable (not
# add_elastic_ai_unit_test): the code under test is a generated source, not a library.
set(ODT_IR2C_GOLDENS ${PROJECT_SOURCE_DIR}/python/tests/ir2c/goldens)

add_executable(UnitTestIr2cTinyFt UnitTestIr2cTinyFt.c ${ODT_IR2C_GOLDENS}/tinyFt.c)
target_include_directories(UnitTestIr2cTinyFt PRIVATE ${ODT_IR2C_GOLDENS})
target_compile_options(UnitTestIr2cTinyFt PRIVATE -Wall -Wextra -Werror)
target_link_libraries(UnitTestIr2cTinyFt PRIVATE
        unity
        odt_test_death
        Scratch
        DataLoaderApi
        DataLoader
        NPYLoaderApi
        NPYLoader

        Layer
        Model
        OpTable

        Conv1dApi
        Conv1d

        LinearApi
        Linear

        ReluApi
        Relu

        FlattenApi
        Flatten

        Pool1dApi
        AvgPool1d
        MaxPool1d

        QuantizationApi
        Quantization

        TensorApi
        Tensor
        Rounding

        TrainingLoopApi
        CalculateGradsSequential
        TrainingBatchDefault
        TrainingEpochDefault
        Optimizer
        LrScheduler
        BsScheduler

        LossFunction
        CrossEntropy

        SoftmaxApi
        Softmax

        Sgd
        SgdApi
        OptimizerApi

        InferenceApi

        LayerWeightsApi
        LayerQuant
        LayerCommon
        Distributions

        Common
        StorageApi
        RNG

        RematScheduler
)
__register_target_as_unit_test(UnitTestIr2cTinyFt)
