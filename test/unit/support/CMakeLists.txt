# Header-only test-support utilities shared across unit-test modules.
#
# An INTERFACE library carries no compiled sources: linking it only propagates
# its INTERFACE_INCLUDE_DIRECTORIES to the consumer. A test target that lists
# `odt_test_death` in MORE_LIBS can therefore `#include "DeathTest.h"` without
# any per-target include plumbing.
add_library(odt_test_death INTERFACE)
target_include_directories(odt_test_death INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

# Borrowed-parameter layer builders (BorrowedLayer.h). Consumers must already
# link the layer/arithmetic/StorageApi targets the header's includes and the
# emitted calls need — every current consumer does, since the builders were
# previously inlined in those test files.
add_library(odt_test_layer_builders INTERFACE)
target_include_directories(odt_test_layer_builders INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
# The Conv2d builder takes a layerQuant_t and calls the Conv2d config initialiser, which no
# pre-Conv2d consumer links: the target carries both.
target_link_libraries(odt_test_layer_builders INTERFACE Conv2d LayerQuant)

# Per-element size_t array assert (OdtAssert.h). Header-only, like
# odt_test_death: listing `odt_test_assert` in MORE_LIBS is all a test target
# needs to include it.
add_library(odt_test_assert INTERFACE)
target_include_directories(odt_test_assert INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

# Keyed-draw checks (KeyedDrawCheck.h): a recording conversionMatrix cell and
# the purity assertion. Header-only; a consumer also links the owners of the
# headers it includes (LayerExec, RNG, TensorConversion, and the layer and
# tensor libraries every layer test already lists).
add_library(odt_test_keyed_draw INTERFACE)
target_include_directories(odt_test_keyed_draw INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

# Pinned-draw helper (RngPinnedDraw.h): the xorshift32 inverse that pins an SR
# uniform exactly. Header-only; a consumer also links RNG.
add_library(odt_test_rng_pin INTERFACE)
target_include_directories(odt_test_rng_pin INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

# Unpacked-BFP scratch operands and BFP_RAW outputs on the stack
# (BfpRawFixture.h), for tests that call an integer-forward kernel directly.
# Header-only; a consumer also links Quantization and Tensor.
add_library(odt_test_bfp_raw_fixture INTERFACE)
target_include_directories(odt_test_bfp_raw_fixture INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

# ASan skip of the stack-growth assertions (StackGrowth.h). Header-only; a consumer also links
# unity and MemProfile.
add_library(odt_test_stack_growth INTERFACE)
target_include_directories(odt_test_stack_growth INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

# Self-test of DeathTest.h. Explicit add_executable (not add_elastic_ai_unit_test):
# odt_test_death does not follow the UnitTest<Lib> naming rule. Common supplies
# the real PRINT_ERROR banner the output-matching macro must see. TIMEOUT turns
# a pipe deadlock (parent waiting before it drains) into a RED instead of
# ctest's 1500 s default.
add_executable(UnitTestDeathTest UnitTestDeathTest.c)
target_link_libraries(UnitTestDeathTest PRIVATE unity odt_test_death Common)
__register_target_as_unit_test(UnitTestDeathTest)
set_tests_properties(UnitTestDeathTest PROPERTIES TIMEOUT 60)

# Int64 references of the integer BFP Conv1d dx / weightGrad / biasGrad and their
# BFP_RAW (BfpScatterRef.h), written from the definition, output-centric, and the
# exact 128-bit reference of the integer grad accumulate (BfpAccumulateRef.h).
# Header-only.
add_library(odt_test_bfp_scatter_ref INTERFACE)
target_include_directories(odt_test_bfp_scatter_ref INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

# The shared DAG models (DagFixtures.h). Header-only; a consumer also links
# AddApi, LinearApi, ReluApi, ModelGraphApi, LayerQuant, LayerCommon, RNG and
# the layer/tensor libraries every layer test already lists.
add_library(odt_test_dag_fixtures INTERFACE)
target_include_directories(odt_test_dag_fixtures INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

# Canonical fixture scales (TestScale.h): odtTestScale(x) converts an exact
# canonical float to odtScale_t and fails the test otherwise. Header-only; a
# consumer also links DyadicScale and unity.
add_library(odt_test_scale INTERFACE)
target_include_directories(odt_test_scale INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

# Rank-1 packed SYM / ASYM stack wires over test codes (PackedWire.h), for the out-of-funnel
# layers' packed arms. Header-only; a consumer also links Quantization, Tensor, TensorConversion,
# DyadicScale and unity.
add_library(odt_test_packed_wire INTERFACE)
target_include_directories(odt_test_packed_wire INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

# Log-bound accuracy assert of the FLOAT32 reductions (SumErrorBound.h). Header-only; a
# consumer also links unity and m.
add_library(odt_test_sum_bound INTERFACE)
target_include_directories(odt_test_sum_bound INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

# The models the scheduler scratch tests share (ScratchModels.h): the inverted residual block in
# three arms and a tiny KWT. Header-only; a consumer also links the factories and layers it builds
# (Conv2d, GlobalPool2d, Relu, Add, Flatten, Linear, Softmax, Conv1d, ClsPosEmbed, MHA, LayerNorm,
# Gelu, SelectToken), QuantizationApi, TensorApi, ModelGraphApi, RNG and unity.
add_library(odt_test_scratch_models INTERFACE)
target_include_directories(odt_test_scratch_models INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

# The measured-vs-formula harness of the scratch sizing functions (ScratchCase.h). Compiled, not
# header-only: every layer family test links one copy. Consumers also link the layer and factory
# libraries of the families they build.
add_library(odt_test_scratch_case STATIC ScratchCase.c)
target_include_directories(odt_test_scratch_case PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(odt_test_scratch_case PRIVATE
        unity
        OpTable
        Layer
        LayerExec
        LayerQuant
        Kernel
        ArithmeticType
        Scratch
        RNG
        Quantization
        QuantizationApi
        Tensor
        TensorApi
        StorageApi
        Common
)
