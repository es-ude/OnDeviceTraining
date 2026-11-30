# Every ODT build option, declared once. Included from the root CMakeLists.txt
# and from src/CMakeLists.txt, so consumers that only add_subdirectory(src)
# see the same options and defaults. The user-facing table is in README.md
# ("Build options"); keep both in sync.
include_guard(GLOBAL)

option(HOST "Build for a host PC; OFF defines BUILDING_FOR_REMOTE (MCU target)" ON)
option(BUILD_EXAMPLES "Build the C-side training programs under examples/" OFF)
option(ODT_BUILD_TESTS "Build unit tests (Unity + ctest registration)" ON)
option(ODT_BUILD_DIFFERENTIAL
        "Build the differential numerics driver under test/differential (not a ctest)" OFF)

option(DEBUG_MODE_INFO "Enable PRINT_INFO log output (errors are always printed)" OFF)
option(DEBUG_MODE_DEBUG "Enable PRINT_DEBUG log output" OFF)

option(ODT_MEM_PROFILE "Track heap usage of reserveMemory/freeReservedMemory (peak RAM profiling)" OFF)
option(ODT_TRACK_INSTRUCTIONS "Count arithmetic instructions in the kernels (op-count profiling)" OFF)
option(ODT_MATMUL_REFERENCE
        "Route every FLOAT32 matmul to the frozen naive kernel (end-to-end baseline timing)" OFF)
option(ODT_GEMM_FP_CONTRACT
        "Let the compiler fuse multiply-adds (FMA) in GemmFloat32.c; FLOAT32 matmul bits then differ from the naive kernel" OFF)
set(ODT_GEMM_TILE AUTO CACHE STRING
        "MCU (non-64-bit-host) builds: FLOAT32 GEMM in 4x4 scalar tiles (ON) or the direct loop (OFF); AUTO picks the tile on Cortex-M cores with an FPU; same bits")
set_property(CACHE ODT_GEMM_TILE PROPERTY STRINGS AUTO ON OFF)
string(TOUPPER "${ODT_GEMM_TILE}" ODT_GEMM_TILE_MODE)
if(NOT ODT_GEMM_TILE_MODE MATCHES "^(AUTO|ON|OFF)$")
    message(FATAL_ERROR "ODT_GEMM_TILE must be AUTO, ON or OFF (got '${ODT_GEMM_TILE}')")
endif()

option(ODT_REMAT_VERIFY "Poison remat wire bytes at bind and release (test builds)" OFF)
option(ODT_REMAT_CHECK "Validate every remat step before the driver runs it; OFF saves flash" ON)
option(ODT_SCALE_STRICT "Assert every stored SYM/ASYM scale is canonical dyadic" OFF)
