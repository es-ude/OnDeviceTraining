#ifndef ODT_MATMUL_REFERENCE_H
#define ODT_MATMUL_REFERENCE_H

#include "Tensor.h"

/* Verbatim copy of the naive FLOAT32 matmul: oracle for tests, baseline for benchmarks. Never call
 * from a layer. Same contract as matmulFloat32TensorsWithBias (Matmul.h); bias may be NULL. Its
 * per-element summation order (bias seed, then k = 0..K-1) is the order a faster kernel must keep
 * to stay bit-identical. */
void matmulFloat32Reference(tensor_t *a, tensor_t *b, tensor_t *out, tensor_t *bias);

#endif // ODT_MATMUL_REFERENCE_H
