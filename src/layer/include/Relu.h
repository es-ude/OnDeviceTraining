#ifndef ENV5_RUNTIME_RELU_H
#define ENV5_RUNTIME_RELU_H

#include <stdbool.h>

#include "ArithmeticType.h"
#include "Tensor.h"

typedef struct layer layer_t;
typedef struct layerExec layerExec_t;

typedef struct reluConfig {
    arithmetic_t forwardMath;
    arithmetic_t propLossMath;
    quantization_t *outputQ;
    quantization_t *propLossQ;
    bool ownsQuantizations;
} reluConfig_t;

/*! Supported arithmetic in both slots. Call once where a config enters -- the factories and the
 *  deserializer. `who` prefixes the message. */
void reluValidateConfig(const reluConfig_t *cfg, const char *who);

/* The forward requires every wire stored in forwardMath's dtype: ARITH_SYM_INT32 reads any
 * per-tensor SYM-class wire (SYM_INT32, packed SYM, ASYM) as codes, an ASYM wire pairing only with
 * an ASYM one (docs/conventions/arithmetic-sym.md, packed wires). ARITH_BFP also requires equal
 * counts, and equal grids and widths between the copied pair; BFP wires never share storage.
 * The backward ignores propLossMath: its mask reads the forward input in that wire's own dtype
 * (FLOAT32, the SYM class, BFP), and dx = dy or dy's zero is written in dy's dtype, so dy and dx
 * must share one (the SYM class pairs as codes; BFP: one geometry, disjoint storage). */
void reluForward(layer_t *reluLayer, tensor_t *input, tensor_t *output, const layerExec_t *exec);
void reluBackward(layer_t *reluLayer, tensor_t *forwardInput, tensor_t *loss, tensor_t *propLoss,
                  const layerExec_t *exec);

/* ReLU6, clamp(x, 0, 6), shares reluConfig_t and RELU's wire rules. The ceiling is the value 6
 * on the forward input's own grid: FLOAT32 clamps at 6.0f; SYM_INT32 at c6 = roundHalfAway(6 / s)
 * (s the input's run-time scale, saturated at INT32_MAX), keeping the scale; BFP per block at
 * roundHalfAway(6 * 2^-E), keeping the exponents; a ceiling above the block's qMax saturates at
 * qMax + 1, so it never fires. The backward passes
 * dy iff 0 < x < ceiling (zero at both edges, as PyTorch's hardtanh_backward), the ceiling taken
 * from the forward input's scale or block exponent, never dy's. Same aliasing rules as Relu. */
void relu6Forward(layer_t *layer, tensor_t *input, tensor_t *output, const layerExec_t *exec);
void relu6Backward(layer_t *layer, tensor_t *forwardInput, tensor_t *loss, tensor_t *propLoss,
                   const layerExec_t *exec);

/* Shape rule of both RELU and RELU6: the output takes the input's shape. */
void reluCalcOutputShape(layer_t *reluLayer, shape_t *inputShape, shape_t *outputShape);

#endif // ENV5_RUNTIME_RELU_H
