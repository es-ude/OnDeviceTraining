#ifndef ODT_UPDATE_OP_H
#define ODT_UPDATE_OP_H

#include "ExecuteOp.h"
#include "Tensor.h"

/* An optimizer update op, written into its target in place: executeOp(spec, target)'s result, bit
 * for bit (payload, every group's scale, zero point or exponent, the RNG draws), on a stack that
 * does not grow with the tensor. Use it for the SGD update ops; it exists because the funnel stages
 * every packed operand and the raw as full FLOAT32 copies on the stack (4 B per element each).
 *
 * The chunked path takes FLOAT32, SYM, ASYM and BFP targets, per tensor or grouped, with FLOAT32,
 * SYM, ASYM and BFP operands, at least one of them packed, of a nonzero element count. A packed
 * target is written in two passes per target group, chunk by chunk: the first recomputes the
 * group's raw values without writing and derives its grid as the funnel's OUT_WRITE pack does (a
 * SYM scale, an ASYM scale and zero point, a BFP exponent; a non-finite raw value on a BFP target
 * exits there, as in the funnel's BFP pack); the second recomputes them, rounds them in element
 * order from the op's OUT stream and packs them. Every operand element is read under its old grid
 * before its bytes or its group's grid are written. Any other op (SYM_INT32 targets, SYM_INT32 and
 * INT32 operands, all-FLOAT32 ops, empty tensors, a grouped SYM or ASYM operand where the op
 * declares none, any op with an auxOut) runs through executeOp unchanged.
 *
 * The caller guarantees an ARITH_FLOAT32 OUT_WRITE op with writesInPlaceSafe, no auxOut, no scratch
 * region and no bfpRawOut, every operand of the target's element count, and an elementwise kernel
 * that does not draw and writes nothing but its raw output: the chunked path runs it on chunk-sized
 * FLOAT32 views, twice per element of a packed target, with a NULL stream. */
void executeUpdateOp(const opSpec_t *spec, tensor_t *target);

#endif /* ODT_UPDATE_OP_H */
