add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        DataLoader
        MORE_LIBS

        TensorApi
        Tensor
        Quantization
        Rounding

        QuantizationApi

        StorageApi

        DataLoaderApi

        NPYLoaderApi
        NPYLoader

        RNG

        odt_test_death
        odt_test_assert
)

target_compile_definitions(UnitTestDataLoader PRIVATE
        PROXY_X_PATH="${CMAKE_CURRENT_SOURCE_DIR}/proxy_x.npy"
        PROXY_Y_PATH="${CMAKE_CURRENT_SOURCE_DIR}/proxy_y.npy"
        PROXY_W_PATH="${CMAKE_CURRENT_SOURCE_DIR}/proxy_w.npy"
        PROXY_X_CHW_PATH="${CMAKE_CURRENT_SOURCE_DIR}/proxy_x_chw.npy"
)

add_elastic_ai_unit_test(
        LIB_UNDER_TEST
        NPYLoaderApi
        MORE_LIBS

        NPYLoader
        DataLoader
        DataLoaderApi
        TensorApi
        Tensor
        Quantization
        QuantizationApi
        Rounding
        StorageApi
        Common

        odt_test_death
)

target_compile_definitions(UnitTestNPYLoaderApi PRIVATE
        NPY_FIXTURE_PATH="${CMAKE_CURRENT_BINARY_DIR}/fixture.npy"
        NPY_NUMPY_WRITTEN_PATH="${CMAKE_CURRENT_SOURCE_DIR}/proxy_x.npy"
        NPY_U8_FIXTURE_DIR="${CMAKE_CURRENT_BINARY_DIR}"
)

set(GEN_NPY_NORMALIZE_HEADER ${CMAKE_CURRENT_BINARY_DIR}/expected_npy_normalize.h)
add_custom_command(
        OUTPUT ${GEN_NPY_NORMALIZE_HEADER}
               ${CMAKE_CURRENT_BINARY_DIR}/u8_counting.npy
               ${CMAKE_CURRENT_BINARY_DIR}/u8_counting_short.npy
               ${CMAKE_CURRENT_BINARY_DIR}/u8_normalize.npy
        COMMAND uv run ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_npy_normalize.py
                --out ${GEN_NPY_NORMALIZE_HEADER}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/generate_expected_npy_normalize.py
        COMMENT "Generating expected_npy_normalize.h and uint8 .npy fixtures via torchvision"
        VERBATIM
)
add_custom_target(generate_expected_npy_normalize
        DEPENDS ${GEN_NPY_NORMALIZE_HEADER})
add_dependencies(UnitTestNPYLoaderApi generate_expected_npy_normalize)
target_include_directories(UnitTestNPYLoaderApi PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
