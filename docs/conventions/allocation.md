# Allocation locality

## Allocation Locality

Only `src/userApi/` may call `malloc`, `calloc`, `realloc`, or `free` directly. All other code (sub-layers under `src/`, tests under `test/`) must route allocations through `reserveMemory` and `freeReservedMemory` in `src/userApi/StorageApi.{c,h}`.

Why:
- MCU stack overflows are silent killers; routing through StorageApi keeps stack usage predictable and small.
- Reviewers know exactly where to look for memory issues: `src/userApi/`.
- A future handle-based allocator can subsume the entire allocation surface in one API change instead of touching every call site.

Enforcement:
- A CI job (`alloc-locality` in `.github/workflows/ci.yml`) runs `git grep` against `src/` and `test/` (excluding `src/userApi/`) and fails the build on any match. Comments are excluded from the match. It fails closed when git cannot scan, and a planted-violation self-test in a throwaway repo proves the pattern fires (#488).
- Exceptions: none today. If a use-case arises that genuinely needs a direct alloc primitive outside `src/userApi/`, escalate via a PR comment so the rule itself can be revisited.

Layer state buffers: a layer whose backward needs per-call state beyond its wires keeps it in caller-owned config tensors sized for the largest batch, as Dropout keeps its mask. MULTI_HEAD_ATTENTION follows that precedent: its factory (`mhaLayerInit`, in `src/userApi/`) allocates the saved `qkv`, `context` and (store mode) `probs` for `maxRows` samples, so they count in `ODT_MEM_PROFILE`; the layer code only writes into them, and a batch above `maxRows` fails fast. State that lives only inside one call (the backward's `dQkv`, `dContext`, `dScores`, recompute mode's one-sample `probs`) is not layer state: it is taken from the call's scratch region and counted by the layer's sizing functions, so L layers share one set.

## Scratch regions

An op's transient buffers (staged operands, the raw output, a layer's per-call stats rows) live in a scratch region, `odtScratch_t` (`src/arithmetic/include/Scratch.h`), handed down in `layerExec_t.scratch` and `opBind_t.scratch`. Code below `src/userApi/` only borrows a region: it takes, and releases to its mark before it returns (takes are LIFO, so nested takes stack); it never reserves or frees one.

Who reserves:
- A remat scheduler: one block beside the arena, sized at init for its worst step, freed at deinit (remat D66). No block for 0 B.
- Chain `inference`/`inferenceWithLoss`: one block per layer, for that layer's call only.

The owner ends a region with `odtScratchDeinit` before it frees the block or uses the bytes for anything else, a test's static buffer included. Under ASan `odtScratchInit` and every release poison the block, and only the deinit hands it back unpoisoned; without ASan it does nothing.

A region serves one training stream; never make one static or global (an MCU may run several streams). Its base must be `ODT_SCRATCH_ALIGN`-aligned. A call with no region (`NULL`: PPCA, a layer called directly, and `optimizerStep` with AdamW or with an SGD op that has a SYM_INT32 target or operand) stages on the stack, and that stack grows with the tensor, so use it only where the tensors are known to be small or the stack is sized for them. Every other SGD update op keeps a stack that does not grow with the tensor (fixed-size chunks, or in place when all-FLOAT32): see the `optimizerStep` exception in `docs/FEATURES.md`'s Tensor rematerialization entry.

## Checked size math

Size products and sums over counts that come from files, configs or callers go through `checkedMulSize`/`checkedAddSize` in `src/common/include/CheckedSize.h`; on `false` the caller fails fast by name and never reads the result. Carve-out: the memory-layer internals `reserveMemory` (`src/userApi/StorageApi.c`) and the stack-page rounding in `src/userApi/MemProfile.c` keep their hand-rolled `SIZE_MAX` guards on purpose (each guards one add of a header or page pad inside that layer itself); do not convert them.
