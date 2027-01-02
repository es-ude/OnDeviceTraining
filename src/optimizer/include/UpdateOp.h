#ifndef ODT_UPDATE_OP_H
#define ODT_UPDATE_OP_H

#include "ExecuteOp.h"
#include "Tensor.h"

/* An optimizer update op, written into its target in place: executeOp(spec, target)'s result, bit
 * for bit (payload, every group's scale, zero point or exponent, the auxOut, the RNG draws), on a
 * stack that does not grow with the tensor. Use it for the SGD update ops; it exists because the
 * funnel stages every packed operand and the raw as full FLOAT32 copies on the stack (4 B per
 * element each).
 *
 * The chunked path takes FLOAT32, SYM, ASYM and BFP targets, per tensor or grouped, with FLOAT32,
 * SYM, ASYM and BFP operands, at least one of them packed, of a nonzero element count, and a
 * FLOAT32 auxOut on an op that also has a FLOAT32 operand (the fused SGD-M op writes the new
 * momentum there). A packed target is written in two passes per target group, chunk by chunk: the
 * first recomputes the group's raw values without writing (the kernel's auxOut goes to the idle
 * chunk row of a FLOAT32 operand, which is read in place) and derives its grid as the funnel's
 * OUT_WRITE pack does (a SYM scale, an ASYM scale and zero point, a BFP exponent; a non-finite raw
 * value on a BFP target exits there, as in the funnel's BFP pack); the second recomputes them,
 * writes the real auxOut, rounds them in element order from the op's OUT stream and packs them.
 * Every operand element is read under its old grid before its bytes, its group's grid or its auxOut
 * element are written. Any other op (SYM_INT32 targets, SYM_INT32 and INT32 operands, all-FLOAT32
 * ops, empty tensors, a grouped SYM or ASYM operand where the op declares none, a non-FLOAT32
 * auxOut, an auxOut on an op with no FLOAT32 operand) runs through executeOp unchanged.
 *
 * The caller guarantees an ARITH_FLOAT32 OUT_WRITE op with writesInPlaceSafe, no scratch region and
 * no bfpRawOut, every operand and the auxOut, if any, of the target's element count, every operand
 * other than the target sharing no storage with the target's payload or its scales, zeroPoints or
 * exponents array (the chunked path writes them while it still reads the operands), and an
 * elementwise kernel that does not draw and writes nothing but its raw output and its auxOut,
 * raw[i] and aux[i] from the operands at element i only (the auxOut may be a FLOAT32 operand, read
 * at i before aux[i] is written): the chunked path runs it on chunk-sized FLOAT32 views, twice per
 * element of a packed target, with a NULL stream, and writes the real auxOut once per element. */
void executeUpdateOp(const opSpec_t *spec, tensor_t *target);

#endif /* ODT_UPDATE_OP_H */
