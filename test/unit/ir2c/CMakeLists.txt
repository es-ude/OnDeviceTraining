# The goldens of odt.ir2c, compiled as checked in and run on synthetic data, so the sanitizer
# presets cover generated programs: tinyFt's stage switch, tinySym's requantized parameters.
# Explicit add_executable (not add_elastic_ai_unit_test): the code under test is a generated
# source, not a library.
set(ODT_IR2C_GOLDENS ${PROJECT_SOURCE_DIR}/python/tests/ir2c/goldens)

# <target>.c runs the golden <golden>.c.
function(odt_ir2c_golden_test target golden)
    add_executable(${target} ${target}.c ${ODT_IR2C_GOLDENS}/${golden}.c)
    target_include_directories(${target} PRIVATE ${ODT_IR2C_GOLDENS} ${CMAKE_CURRENT_SOURCE_DIR})
    target_compile_options(${target} PRIVATE -Wall -Wextra -Werror)
    target_link_libraries(${target} PRIVATE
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
    __register_target_as_unit_test(${target})
endfunction()

odt_ir2c_golden_test(UnitTestIr2cTinyFt tinyFt)
odt_ir2c_golden_test(UnitTestIr2cTinySym tinySym)
