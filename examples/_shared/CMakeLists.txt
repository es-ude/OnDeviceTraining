add_library(examples_shared STATIC npy_writer.c npy_dump_sink.c param_gate.c remat_select.c
            bfp_dataset.c spec_augment.c)
target_include_directories(examples_shared PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
# Include propagation is PRIVATE repo-wide: list every library whose header a
# source here includes (Layer.h, Tensor.h, TensorConversion.h, TensorApi.h,
# Quantization.h, QuantizationApi.h, Rounding.h, Common.h, BfpKernelSupport.h;
# remat_select.c: RematScheduler.h, LayerConfigAccess.h, BatchNorm1d.h,
# Model.h, CalculateGradsSequential.h and what it pulls in: TrainingLoopApi.h,
# InferenceApi.h, DataLoader.h, LossFunction.h, Optimizer.h, RNG.h;
# bfp_dataset.c: Dataset.h, Serialize.h, SerialWire.h, TensorRecord.h;
# spec_augment.c: NPYLoader.h, StorageApi.h).
target_link_libraries(examples_shared PRIVATE
        Scratch
        NPYLoader
        StorageApi
        Serialize
        Deserialize
        SerialWire
        DataLoader
        RematScheduler
        LayerConfigAccess
        BatchNorm1d
        Model
        CalculateGradsSequential
        TrainingLoopApi
        RNG
        InferenceApi
        DataLoader
        LossFunction
        Optimizer
        Layer
        Tensor
        TensorConversion
        TensorApi
        Quantization
        QuantizationApi
        Rounding
        Common
        ArithmeticType
)

# The SpecAugment self-check binary; python/tests/test_spec_augment.py compiles and runs its own
# copy, so this target only keeps it building with the repo's flags.
add_executable(verify_spec_augment verify_spec_augment.c)
target_link_libraries(verify_spec_augment PRIVATE examples_shared NPYLoader StorageApi Tensor
        Rounding RNG Common)
