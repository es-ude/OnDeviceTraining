add_executable(bench_matmul bench_matmul.c)

target_link_libraries(bench_matmul PRIVATE
        MatmulReference
        Matmul
        Arithmetic
        Mul
        Tensor
        DTypes
        Quantization
        Rounding
        RNG
        Common
        m
)
