# Project Conventions

Contributor conventions for OnDeviceTraining. Detailed per-subsystem conventions
live under `docs/conventions/`; this file is the index and the cross-cutting
vision.

For *what the framework can do today* (layer/optimizer/serialization feature
matrix), see [`FEATURES.md`](FEATURES.md).

## Vision: memory over float accuracy

ODT is a memory-light on-device-training research framework. SYM_INT32 paths
may be deliberately inaccurate with no float-matching — that is by design, not
a defect. FLOAT32-twin comparisons are a **ballpark sanity check**, not a tight
acceptance gate; SYM acceptance is "trains and converges to a useful model".
This does not license UB — overflow/garbage is still a bug (hence the #189 guard).

## Comment guidelines

A good comment carries one of two things the code cannot say for itself:

1. **Non-obvious rationale** — why this approach, not what it does (the code
   already says what). Deviations from an obvious/expected design, tricky
   invariants, or research-scope decisions belong here.
2. **When-to-use guidance at a decision point** — where two or more
   similar-looking alternatives exist (an `*Init` vs. `*InitOwning` factory
   pair, a mode enum, a documented exception to a general rule) and picking
   wrong is easy, say which one to reach for and why, right at the
   declaration.

What-narration ("this loop iterates over the array") drifts out of sync with
the code it describes and carries no information a reader can't get by
reading the next line. When you find it, delete it — don't rewrite it into
something that will drift again.

No issue or PR numbers and no change history in code comments; git keeps the
history. The one exception is a single line at a workaround for a specific bug.

## Validation: check once, at the entry

- **The public entry is `src/userApi`**, in particular its init/create functions.
  They validate what a user passes in (shapes, sizes, counts, formats).
- **Everything below trusts its caller.** Layers, kernels, tensor and arithmetic
  code do not re-check a contract the entry already checked, and do not guard
  against misuse the contract rules out. Misuse is the caller's problem.
- **Per-call paths are trusted after init:** a training or inference step does not
  re-validate what its init checked.
- **What stays checked anywhere:** things valid use can still hit — overflow and
  saturation, numeric range, external input (files, sensor data), and allocation
  failure, which fails loudly once, in `reserveMemory`.
- **Host first:** code is validated on the host before it runs on an MCU; there is
  no extra MCU-only defensive code.
- **Tests must mean something:** each test pins a behaviour someone relies on and
  that could plausibly break. Misuse tests exist only for documented contracts at
  the entry, showing that misuse raises an error.

## Adding a layer type: scratch sizing

A scheduler sizes its scratch block from these, so a layer type without them
cannot be planned. Details: [`conventions/arithmetic-sym.md`](conventions/arithmetic-sym.md)
"Where the funnel's transient rows live".

- **Two sizing functions**, forward and backward, in the layer's `opFunctions[]`
  row (`OpTable.c`), under the contract on `opForwardScratchFn_t` (`OpTable.h`):
  pure, headers only, exact. A layer that takes nothing uses `opNoScratchForward` /
  `opNoScratchBackward`. Every `executeOpDesc` bind sets `.scratch`
  (`python/tests/test_scratch_bind_pin.py` checks it).
- **A harness family** (`test/unit/support/ScratchCase.h`, one family per layer
  type in `test/unit/layer/UnitTestLayerScratch*.c`) over every arm the layer
  supports and its shape and flag axes, with a case-count floor
  (`n.total >= ...`) so a narrowed cross product fails instead of passing on
  fewer cases.
- **Its `measurable` bits:** set a direction's bit only when its walk is pure
  (header checks, views and keys around `executeOpDesc`, no data read, no state
  written, no take outside the funnel) and valid on a freshly built layer: it
  checks no state a forward builds (a measured init runs no forward first).
  Otherwise leave it clear; the function sizes it.
- **No growth as `dims[0]` shrinks:** the layer's output shape and forward
  scratch must not grow when the input's `dims[0]` shrinks. An evaluation tail binds
  the slots and the scratch block sized for the keyed rows
  ([`conventions/remat-scheduler.md`](conventions/remat-scheduler.md), remat
  D17), and on firmware nothing checks the live bytes against the slot.

## Subsystem conventions

- [`conventions/tensor.md`](conventions/tensor.md) — `SYM_INT32` is a compute
  format, not storage (#261); the `SYM ↔ *` conversion bridge (#227).
- [`conventions/arithmetic-sym.md`](conventions/arithmetic-sym.md) — #189
  seed-rescale guard; Conv1d/Conv1dTransposed SYM_INT32 (#45); the int12-operand /
  int32-accumulator contract (no int64); the quantized grad-accumulation open
  problem (#218).
- [`conventions/arithmetic-bfp.md`](conventions/arithmetic-bfp.md) — block-floating-point
  PR1 deviations register (two's-complement mantissas vs. sign-magnitude, BFP D6
  exponent saturation vs. the #227 abort discipline, the absmax-snap-up
  exponent rule vs. MX/MSFP, BFP clone semantics) plus the native `ARITH_BFP`
  compute contract: PR2 forward (headroom, staging/wire rules, the
  gather-formulated ConvT1d and float-rounding deviations it introduced) and
  PR3 backward (weightGrad/biasGrad/dx kernels, the shared sum-headroom
  bound, the per-tensor-only grad/optimizer-state knob, and the BFP D8 amendment
  — exact fold segmentation instead of op-local re-blocking), PR4 weight-less
  layers (§5.7: native pool arms, the packed-domain Relu/Flatten/Dropout
  paths, the BFP fake-quant loss arms), PR5 norms (§5.8, register entries
  §10) and PR6 Softmax (§5.9: the I-BERT adaptation contract, register
  entries §11).
- [`conventions/loss.md`](conventions/loss.md) — loss forward/backward/reduction
  microbatch contracts; where the macro-batch divisor lives.
- [`conventions/allocation.md`](conventions/allocation.md) — allocation locality
  (alloc primitives only in `src/userApi/`; everything else via StorageApi); size math
  on untrusted counts via `CheckedSize.h`; scratch regions (borrowed below `src/userApi/`,
  reserved by a scheduler or chain inference).
- [`conventions/optimizer-step.md`](conventions/optimizer-step.md) — optimizer step
  entry (`optimizerStep()` fires the `OPTIMIZER` phase events; the raw vtable
  step is for unit tests under `test/` only; CI gate on `examples/`).
- [`conventions/remat-scheduler.md`](conventions/remat-scheduler.md) — remat
  scheduler rows (#4): the seam rule, the row contract R1–R8, the plan contract,
  the two checking tiers, adding a row, the `remat-row-contract` CI gate, the
  test conventions, and the decision register (`remat D<n>`, `R<n>`, `P<n>`).
- [`conventions/testing.md`](conventions/testing.md) — sanitizer gating; heap-tier
  test memory discipline; build-time gold-value generators.
- [`conventions/data-shape.md`](conventions/data-shape.md) — datasets deliver the
  natural geometric shape; reshape/flatten is the first model layer.
- [`conventions/ci.md`](conventions/ci.md) — CI: the PyTorch reference caches and
  bumping `REF_CACHE_EPOCH`; full runs (manual button, `full-ci` label, nightly); when
  the gate skips a run; the cache-warm job.
- [`conventions/toolchain-parity.md`](conventions/toolchain-parity.md) — gold
  tests are toolchain-sensitive (FMA contraction, libm); the `host` pins
  (`-ffp-contract=fast`, `-O0`), the ASan preset's `-ffp-contract=off` and the CI
  gcc-major-13 assert; host/CI parity gap tracked as open.
