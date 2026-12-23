# Remat scheduler

The training driver (`CalculateGradsSequential.c`) runs every grads call as a
stream of steps that a **remat scheduler** hands out
(`src/userApi/training_loop/remat/`, #4). A scheduler is one **row** (ARENA or
HEAP today) over shared code: the buffer table and the static plan
(`RematPlan`), the dispatch (`RematScheduler.c`), the operand resolver and
the validator (`RematCheck`; the validator is a build option, remat D28). A caller initialises one with `rematArenaInit` or
`rematHeapInit`, passes it as `trainingCall_t.remat` (`TrainingCall.h`), and
deinitialises it with `rematSchedulerDeinit`. A NULL scheduler means an
ephemeral HEAP scheduler per grads call on the training call's default
plan, LIVENESS (remat D15).

## The seam rule: rows own bytes, nothing else

A row writes a header's `data` pointer only through `rematWireBind` /
`rematWireRelease`, the row SDK in `RematWireTable.c`. Header content (shape,
quantization, qConfig, BFP exponents), layer and loss execution, hooks, trace
and randomness belong to the shared code and the driver. Rows cannot produce a
stale header, and the validator's bind-generation check stays sound.

Rows never see an in-place chain (remat D41): they bind and release ranges
only, and a chain has one range, its root's. For a training call the buffer
table borrows the plan's in-place marks, and the SDK's bind and release of a
root also bind and release every member of its chain: each member takes the
root's bytes and keeps its own header and `bindGen`. A bind or release that
names a member exits.

Who owns which memory (every block comes from `reserveMemory` and goes back
through `freeReservedMemory`; bound wire bytes never come from raw `malloc`,
a static array or the stack; the scheduler struct and the validator state
are plain objects their owner places, e.g. on a stack frame):
- the `rematScheduler_t` struct and ACT 0 (the input sample, borrowed,
  never bound or poisoned): the caller;
- the buffer table with its header slab, and the static plan: `RematPlan`,
  one block each, from init to deinit;
- ARENA's offsets table and arena block: the ARENA row, resident from init to
  deinit; HEAP's per-range blocks: the HEAP row, from range begin to range end;
- the validator state: the driver's stack frame, one call.

## The row contract (R1–R8)

Every row satisfies these before it joins the conformance matrix.
- **R1 Bytes, never metadata.** Set `->data` only through `rematWireBind` /
  `rematWireRelease`. Never write header content.
- **R2 Values, not pointers.** `next` fills a caller-provided `rematStep_t`,
  an 8-byte `{kind, numReads, numWrites, reserved, layer, operands}` record;
  the plan fills the operand slice and a row copies the record whole. The
  driver executes the operand slice the validator (`RematCheck`) looked up
  for the step; a row never hands operands over.
- **R3 Versioned binding.** Every bind increments `bindGen`. Bind a wire only
  for a step that produces it (FORWARD, REFORWARD, LOSS_BACKWARD, BACKWARD).
  An in-place member is never bound by a row: the SDK binds it with its
  chain's root (remat D41).
- **R4 No side effects; RNG-free.** Never run a layer or a loss, fire a hook,
  or call a trace sink. Call no `rng*` function: rows neither draw nor set
  anything, and never receive or derive a key.
- **R5 Placement is private.** Offsets, pools and tiers live in the row's
  member of `rematScheduler_t.row`. The shared table and plan stay
  placement-free.
- **R6 Offline inputs are verified.** An offline placement enters only as an
  ARENA init input and is always re-verified, never trusted.
- **R7 Readiness.** When `next` returns a step, every byte it reads is
  complete and every buffer it writes is bound.
- **R8 Failure ownership.** The validator exits on grammar, residency or
  bind-generation violations (a scheduler bug). An allocation failure, at
  init or mid-call, exits in `reserveMemory`; an unsupported model or a
  broken size or range limit exits at init too. So an init has no failure
  result: it completes or exits.
- **Lifecycle.** Every `rematSchedulerFunctions_t` slot is mandatory. `end`
  leaves no non-borrowed wire resident. `deinit` frees only row-private blocks.
  One scheduler instance per concurrently running training stream.

## The plan contract: a persistent scheduler

A scheduler binds against the model as it is at each call.
- **An edit that keeps the key is adopted at the next bind**, exactly as
  without a scheduler: a template's qMaxBits or rounding mode, or a
  `deserializeModel` into a skeleton whose wire widths differ.
- **An edit that changes a key fact exits at the next bind**, naming the wire
  and the field (`rematWireTableBind: key mismatch on …`): the batch size of a
  training call (evaluation also takes a tail of fewer rows, below), a
  rank, a dtype, a byte count, a layer type, `numGroups` above `expCapacity`,
  and **freezing or unfreezing a layer mid-run**. The exit fires before any
  header is written. To change a key fact, call `rematSchedulerDeinit` and
  initialise a fresh scheduler.
- A scheduler keyed to a different input shape than the one the grads level
  receives exits on its first call, naming ACT 0's field.
- **A BatchNorm1d that starts tracking running statistics after the build**
  exits at the next training call's `rematBegin`, after the bind and before
  any forward moves the statistics, when the plan recomputes that layer:
  `trackRunningStats` is not a key fact, so `rematBegin` re-checks the plan's
  REFORWARD layers once per call (with `ODT_REMAT_CHECK=OFF` too). A plan never
  recomputes a BatchNorm1d that tracks running statistics and is not frozen;
  untracked and frozen ones are recomputed. The re-check does not make a
  configuration change during a call safe.
- **A model with a MULTI_HEAD_ATTENTION layer plans under `REMAT_PLAN_STORE_ALL` or
  `REMAT_PLAN_LIVENESS`** (the training call's default): its saved state lives in the layer's
  config, outside the wires. Both policies run each forward once before its backward and differ
  only in when a wire's bytes are freed, and the backward reads no wire but its input (declared
  `OP_READS_ALWAYS`), so LIVENESS trains to STORE_ALL's bits. SEQUENCE and RETAIN_LIST may re-run
  the forward and rewrite that state where no plan step accounts for it, so `rematPlanBuild` exits
  on them (`remat: MULTI_HEAD_ATTENTION supports REMAT_PLAN_STORE_ALL and REMAT_PLAN_LIVENESS
  only`). Evaluation plans are unaffected.
- **The report's recompute numbers are those of the init** (`refwdSteps`,
  `forwardCost`, `recomputeCost`): a later edit that changes a layer's forward
  cost but no key fact shows in them only after a fresh init.
- **Evaluation binds the same key, and also takes an evaluation tail.**
  `inferenceWithLoss` on a scheduler exits at bind when its input differs
  from the training input the scheduler was keyed to (more rows, rank,
  order, dtype, any other dim), naming ACT 0's field. It admits any smaller
  dims[0], 1 <= dims[0] < B, and runs that shorter input to the NULL path's
  output and loss bit for bit (remat D17, D19); `trainingRun`'s stacks lead with their rows, so for
  them it is an evaluation tail of fewer rows. The bind checks every wire key
  at the keyed dims[0], then writes the ACT headers at the live one into the
  keyed slots, so a tail moves no offset and changes no slot's byte count, report
  or peak (ACT 0, the borrowed input, has no slot: its bytes are the live
  input's). Only the ACT facts are derived at the live rows, so a gradient
  template's BFP grouping does not constrain a tail. One pairing does: for a
  Flatten on ACT 0 the keyed check takes the live input's config at the
  keyed element count, so a grouped BFP input that groups the tail but not
  the keyed rows exits there. On a tail, ASan's poison bounds the keyed slot, not the shorter
  payload; the `ODT_REMAT_VERIFY` poison, written over the whole slot at each
  bind, still turns a read past the payload into poison values.
  `rematEvalFitsKey` (`RematPlan.h`) asks the same input-key rule without the
  exit; `trainingRun` hands each eval call the scheduler only when that
  call's input fits (remat D19), so every full chunk, the nominal tail and
  the ragged last chunk of a stream shorter than its nominal count run on it,
  and an input of another shape or dtype runs without it.

## Three tiers of checking

- **`ODT_REMAT_CHECK`** (a CMake option, default ON, firmware included): the
  validator's step rules (kind, layer range, order, step budget, residency,
  bind generation, operand overlap), its stream-finish and release checks.
  OFF compiles `RematCheck.c` out, with its flash, the drivers' `producedGen`
  VLA and the per-step work; the drivers still resolve operands through
  `RematResolve.c`. The `unit_test_nocheck` preset (CI) runs the suite OFF:
  `UnitTestRematCheck` and the validator's deaths are not built, and the
  conformance, gold and bit-identical remat tests pass unchanged. What OFF
  never compiles out is listed under remat D28. It is a PUBLIC compile
  definition on `RematCheck`, which `RematCheck.h` switches on: every
  includer links `RematCheck`.
- **Always on**: ARENA's init-time placement verifier, the plan grammar at
  build, the dispatch protocol checks and the key check at every bind.
- **`ODT_REMAT_VERIFY`** (a CMake option, default OFF): dtype-aware poison of
  wire bytes at bind and at release (a FLOAT32 signalling NaN, SYM_INT32
  INT32_MIN, a byte pattern for the packed BFP, SYM and ASYM wires).
  ON in the `unit_test`, `unit_test_debug` and `unit_test_asan` presets, and in
  `unit_test_ubsan` through `unit_test_debug` and `unit_test_nocheck` through `unit_test`; OFF in `unit_test_error`,
  `unit_test_info` and every non-test preset. It is a PUBLIC compile definition
  on `RematPlan`: a test whose `LIB_UNDER_TEST` is `RematScheduler` or
  `RematCheck` lists `RematPlan` in `MORE_LIBS` before it `#ifdef`s on it.

## Adding a row

- **Additive edits, plus one token.** In `RematScheduler.h`: a member
  appended to `rematSchedulerType_t`, a member of the `row` union, the row's
  init declaration. Its entry points go into the private `RematRows.h`, its
  vtable entry into `RematScheduler.c`, whose `_Static_assert` swaps one
  token for the new last `rematSchedulerType_t` member (no count member).
  `CalculateGradsSequential.c`, `RematResolve.c` and `RematCheck.c` stay
  unchanged.
- **The proof.** The row joins the conformance matrix (new cells in `g_cells`,
  `test/unit/training_loop/UnitTestCalculateGradsConformance.c`) and every
  both-rows death in `UnitTestCalculateGradsDeaths.c`.
- **The gate.** A new row file under `remat/` is gated with no edit. A new
  **shared** file there goes on the gate's exclusion list (next section) with
  a one-line "shared, because …" reason.

## The `remat-row-contract` gate

A CI job (`remat-row-contract` in `.github/workflows/ci.yml`) enforces R1's
data-pointer rule and R4's hook, layer, loss and RNG bans as text, because no
CMake boundary can: `OdtHook.h` reaches every library through `Common__hdrs`,
and hook, layer, loss and RNG symbols resolve at the final link. The devenv
`ci` script runs the same run block; outside a git work tree (a jj secondary
workspace) it prints `remat-row-contract: SKIPPED … this is NOT a pass` and
continues, while the CI job fails closed.

**Files.** Every `.c` and `.h` under `src/userApi/training_loop/remat/`,
`include/` too, except an explicit list of shared files: `RematCheck.c`,
`RematResolve.c` (the operand resolver), `RematDerive.c` (the deriver, the one
operand writer), `RematPlan.c`, `RematPlanPolicy.c`, `RematPlanPolicy.h`,
`RematScheduler.c`,
`RematScratch.c` (the scratch sizer: it reads `opFunctions` and `lossFunctions`
for the steps' sizing functions, and measure mode runs the walks through
`op*ScratchBytesMeasured`; it implements no row),
`RematWireTable.c` (the row SDK, the one legitimate `->data` writer)
and `RematRows.h`. A new file is therefore a row until
someone says otherwise. `RematPlace.h`, ARENA's private placement, is gated
as row code, and so is the public API in `include/`: its comments may name a
banned symbol, its code may not. Every exclusion carries a "shared, because
…" reason in the job, and a reviewer of any edit to the list checks that the
file is not a row: its functions are not among `RematRows.h`'s entry points,
and it is not a row-private header.

**Pattern** (`git grep -nE`; an explicit character class stands in for `\b`,
which macOS ERE ignores):
- `odtHook(Fire|Set)`, `layerFunctions`, `lossFunctions`, `opFunctions`: hooks,
  layer and loss execution;
- `rng[A-Z]…(` after a non-identifier character: every call of the RNG API,
  which names its functions `rng` plus an upper-case letter (`rngOpen`,
  `rngFold`, `rngNextU32`); a lower-case `rngseed(` would not match, and the
  type `rngStream_t` is not a call;
- `.data` or `->data` followed by `=`, a compound assignment (`+=`, `<<=`, …),
  `++` or `--`, or preceded by `++`/`--` (an operand without blanks, e.g.
  `++(s->wires[i].hdr->data)`): every write of a data pointer, in
  clang-format's spacing (`h->data`, `*hdr`), which `c-format-check`
  enforces. Element writes such as `h->data[0] = 1` (the row's own bytes) and
  comparisons such as `h->data == NULL` do not match.

A matching line is dropped when it starts with `//`, with a `/*` comment that
runs to the line end, or with a `*` followed by a blank, `/` or the line end
(a block-comment line). Code after a leading `/* … */`, a line starting
`*hdr = …` (a dereference) and a trailing comment on a code line are scanned.

**Self-checks.** The job fails if `RematArena.c` or `RematHeap.c` drops out
of the gated set (renaming a row means updating that list), and if `git grep`
itself fails. Before it passes, it plants at least one line per pattern arm, a
new row file and six control lines into a throwaway repository and checks
that each fires or stays silent as it should. It never plants into the
checkout.

**Stated honestly.** The gate is a text check, not a boundary. It does not
look at the rest of R1 and R4: a write of other header content
(`h->shape = …`, a whole-header store `*hdr = saved;`) and a trace-sink call
rest on review and the tests. Within its scope it misses a
write through a copied pointer (`uint8_t **p = &h->data; *p = x;`),
`memcpy(&h->data, …)`, a macro that expands to a banned call, a function
pointer taken without a call (`f = rngNextU32;`), a call split across
lines, a parenthesized lvalue before the operator (`(h->data)++`), a
block comment between `data` and the operator (`h->data /* x */ = b;`), a
`++`/`--` operand that holds a blank (`++(f(a, b)->data)`), and row code in
a file that is not a `.c` or `.h`. Poison, ASan, the validator's bind
generations and the death tests catch those at test time. It also flags a
read whose index pre-increments (`p = w[++i].hdr->data;`): split that line;
a line of two block comments that names a banned symbol: merge them; and an
inner block-comment line that names one without a leading `*`: add the `*`.
`git grep` sees tracked files only: a local run misses a brand-new file until
git tracks it (after the next jj snapshot in a colocated checkout, after
`git add` elsewhere), while CI sees every committed file.

**Not gated yet.** A raw `malloc`/`calloc`/`realloc`/`free` in a row: the
`alloc-locality` job excludes `src/userApi/`, and adding the allocation family
here would trip over a string literal in `RematPlace.h`. The rule still holds:
rows allocate through `reserveMemory` only ([allocation.md](allocation.md)).

**EVICT.** A future EVICT row selects victims deterministically. If it is
ever given a key branch of its own, the `rng` arm needs an exception, added in
the job and stated here.

## Tests: the decorator seam and the death-string contract

- **Decorator rows** are the approved test seam: a test points its own
  instance's `fns` at a `const` table whose slots wrap the pass-throughs in
  `test/unit/training_loop/RematTestDecorators.h`. Never patch
  `rematSchedulerFunctions[]` (it is `const`).
- **Death strings live in the source**: the validator's rules in
  `RematCheck.c` (`remat[<row>]: step #<k> <KIND>(layer <l>) violates
  '<rule>'`), the dispatch's in `RematScheduler.c`, the key and bind exits in
  `RematWireTable.c`, and each row's resource exits in the row (R8). A death test
  (`ASSERT_EXITS_WITH_OUTPUT`, `UnitTestCalculateGradsDeaths.c`) copies a fixed
  substring from the source, never a paraphrase.
- **Mutations** disable one rule with a `false && ` prefix, which keeps the
  text unique for the inverse edit.
- **Behaviour worth knowing:**
  - on a tampered plan the order and range rules fire before any residency
    rule;
  - a re-bind without producing needs release-then-bind: a bare second bind
    exits in `rematWireBind` (`is already bound`);
  - a scheduler cannot be keyed to a raw 1-D sample for a Linear-first model
    (its init exits in `linearCalcOutputShape`), so wrong-shape tests key a
    wrong row count instead.

## Decision register

Code comments, tests and messages cite the remat design by ID. The design
document is not published, so every ID they cite or rely on is stated here,
each as its rule. Cite them with the family prefix: `remat D<n>` (design
decisions), `remat R<n>` (the row contract above), `remat P<n>`
(conformance properties); the rule name `W_dead` needs none. Superseded
decisions and those with nothing in force yet are left out.

**Design decisions.**
- **remat D3** API shape: the grads, batch, epoch and eval levels take a
  trailing NULLable `const trainingCall_t *call` (NULL = a zero-initialised
  call). It carries the scheduler (`remat`); later fields join the struct
  without a second signature sweep. No per-layer flags.
- **remat D9** Acceptance: a call on any row and plan is bit-identical to
  the store-all driver. Parameter grads, loss, output snapshot, SYM scales
  and BFP exponents compare by `memcmp`.
- **remat D11** ARENA and HEAP are peer rows behind one swappable,
  step-by-step scheduler, which picks the steps. Placement offsets are
  ARENA-private. Every memory block comes from `reserveMemory`.
- **remat D12** Planner objective: for a model, a micro-batch and an arena
  budget, the retain plan of least recompute cost whose ARENA arena, as
  ARENA's placement lays it out, is at most the budget. Ties go to fewer
  recomputed forwards, then the lower peak of live training buffers, then
  the plan without in-place dx, then the smaller mask (bit j - 1 keeps
  ACT j). No tie key depends on placement, so a better placement only makes
  more plans fit. Every plan keeps the last output, ACT n.
- **remat D15** The default plan of a training call without a scheduler is
  LIVENESS: each activation is freed after its last reader, with values
  identical to STORE_ALL (remat D9). The default is the training call's
  rule (`calculateGradsDefaultPlanSpec()`, `CalculateGradsSequential.h`),
  not the scheduler library's, whose NULL plan spec keeps meaning
  STORE_ALL. Evaluation and `inference()` build no scheduler on their NULL
  path and are unaffected.
- **remat D16** Flatten belongs to the in-place set (remat D41). With ReLU
  and Dropout the set is every backward that only moves or masks values
  element by element, at the cost of two pointer-equality guards in the
  Flatten backward (an aliased copy is skipped) and one test.
- **remat D17** The schedule key fixes a training call's batch size exactly: a
  scheduler keyed to batch B exits at a TRAIN bind on any other B. An EVAL
  bind also takes any smaller dims[0], 1 <= dims[0] < B, and runs that
  shorter input to the NULL path's output and loss bit for bit (remat D19);
  every `trainingRun` chunk is
  a `batchViewOf` stack that leads with its rows, so for it this is an
  evaluation tail. Every wire's bytes, BFP group count and scratch take grow
  with dims[0], so the slots, exponent capacity and scratch block sized for B
  hold the shorter input (`docs/CONVENTIONS.md`,
  "Adding a layer type", keeps a new layer to this). More
  rows than B exit in every mode. No plan-per-B cache.
- **remat D18** The planner is a host-only Python package,
  `python/odt/planner/`. It reads a problem file from either of two
  producers: `odt.providers.build_problem` on the PyTorch model (the
  primary source; `problem_bytes` writes the file) or the example harness
  (`DUMP_PROBLEM=1`), which stays as C's own check. The planner goldens are
  dump output, CI regenerates them, and a test pins the problems the IR
  builds to them byte for byte. The dump stays for two reasons. A PyTorch
  model carries no per-layer ODT quantization, so the IR side stamps one
  uniform profile (FLOAT32 by default) on every layer; once non-FLOAT32 wires are admitted, only
  the dump shows what C builds. And C's `DRY_PLAN` check compares totals
  only: a MAXPOOL/AVGPOOL swap or a same-size shape permutation passes it,
  while the byte pin catches both. The planner holds one copy of C's wire,
  step, range, cost and placement rules, checked against committed C
  output, and answers with a retain list that runs through
  `REMAT_PLAN=retain:...[+inplace]` and `REMAT_BUDGET_B`. C stays the
  truth: no C code runs the planner, no offsets, plan fingerprint or plan
  version cross over, and the harness checks the arena against the budget
  itself. It accepts only inputs a C reference run covers and refuses every
  other by name. The solver sits
  behind a strategy interface, but that interface takes the retain-list
  plan space and returns a retain-only plan: a second plan family (a
  multi-level recompute strategy) needs its own plan-space object and a
  payload field on the plan, a medium change rather than one more class.
- **remat D19** Evaluation runs on the caller's scheduler: `inferenceWithLoss`
  with a non-NULL `call->remat` walks the plan's EVAL program (FORWARD and
  LOSS_FORWARD only) in that scheduler's memory, with ACT 0 the caller's
  input, borrowed. Output values, shape, dtype, dynamic quantization state
  (SYM scale, BFP exponents), the loss and the model state after the call
  are bit-identical to the NULL path's; neither path's output carries an
  input's sparsity marker (the NULL path passes it between its layer buffers,
  where nothing reads it). This holds for an evaluation tail too
  (remat D17), which the NULL path runs at the same rows. `trainingRun`
  decides per eval call: a call gets `options->remat` when its own input
  (the `batchViewOf` chunk it evaluates) fits the key by the bind's
  input-key rule (`rematEvalFitsKey`: rank, order, dtype, every dim after
  dims[0], and 1 <= dims[0] <= the keyed rows), and NULL otherwise. Every
  chunk of a training-shaped eval set, a tail included, so stays in the
  scheduler's memory; a chunk of more rows (`evalMicroBatchSize >
  microBatchSize`) or of another shape or dtype (another length for a
  length-agnostic model, say) runs without it, call by call, so such inputs
  never stop a run that completes without a scheduler. A packed input (SYM,
  ASYM, BFP) of the key's dtype but another bit width or grouping fits the
  key, and with a Flatten first it still exits at the bind: ACT 1 takes the
  live input's config, so `requireWireKey` names its bytes or numGroups
  (training at m > 1 stacks FLOAT32 only, so this needs m = 1). At m_eval > 1 the
  gather check still exits on a sample that is not FLOAT32 or differs from
  the first eval sample, with or without a scheduler. The public
  `evaluation*` functions pass none.
- **remat D20** n = 1 under CrossEntropy: the Softmax head has no parameters
  and its input needs no gradient, so no node runs backward (`runsBackward`
  is false everywhere) and nothing trains: the TRAIN stream is FORWARD 0 and
  LOSS_FORWARD, with no LOSS_BACKWARD and no BACKWARD step.
- **remat D23** A step is an 8-byte
  `{kind, numReads, numWrites, reserved, layer, operands}` record
  (`rematStep_t`); the plan fills the operand slice and a row copies the
  record whole. A `REMAT_PLAN_SEQUENCE` caller sets `kind` and `layer` only;
  any other non-zero field exits in `rematPlanBuild`. The validator looks
  each step's operands up in its slice, which must be its node's (R2).
- **remat D24** Rows dispatch through a `const` vtable and a per-instance
  `fns` pointer that the row's init sets. Tests inject faults with
  decorator rows on their own instance, never by patching the vtable.
- **remat D25** Evaluation inside the training arena adds no byte to it:
  ARENA places a chain's EVAL program two-ended (an even ACT at offset 0, an
  odd ACT top-aligned), which the verified training layout proves fits; a
  DAG's EVAL program reuses the training offsets, since each EVAL range lies
  inside its training range (the init verifies it for every model). HEAP
  reserves one block per EVAL range. An eval bind runs the full key check
  (at the keyed rows for a tail) and writes no GRAD header; a tail binds the
  keyed slots, so it adds no byte either. `inference()`, `inferenceBatched()` and the
  public `evaluation*` functions keep their signatures and their per-call
  buffers.
- **remat D26** ARENA's arena is resident: reserved at init, held until
  deinit.
- **remat D28** The validator (`RematCheck.c`) is ON by default, firmware
  included; `ODT_REMAT_CHECK=OFF` compiles it out (a build option, not a
  runtime flag or a per-rule mask; checking on device stays possible by
  building ON). OFF never compiles out: the operand resolver
  (`RematResolve.c`, which the drivers execute on) and its not-initialised
  guard; the dispatch protocol checks in `RematScheduler.c`; the wire-table
  key and bind checks; `rematBegin`'s BatchNorm1d check (user-reachable: a
  `trackRunningStats` edit between calls); the drivers' exit on an unknown
  step kind (a branch never goes silent); every allocation, overflow and
  external-input check; and `ODT_REMAT_VERIFY`. These guard what a caller or
  the platform can still get wrong; the validator guards the rows and the
  plan against the framework's own bugs. One caller error is named only by
  the validator: an input header without bytes (`operand not resident: in
  ACT 0`); with OFF it is undefined.
- **remat D29** A violation mid-call exits (`exit(1)`), naming the row, the
  step and the rule. An allocation failure exits in `reserveMemory`, at init
  too. An unsupported model or a broken size or range limit exits at init
  too (remat D55, D60). No init can fail recoverably, so the inits, the
  table and plan builders and the placers return `void`.
- **remat D30** A NULL scheduler means an ephemeral HEAP scheduler per
  grads call, built from the training call's default plan (remat D15) and
  torn down inside the call; its values are bit-identical to the pre-remat
  driver's.
- **remat D31** Three libraries: `RematPlan` (wire table and static plan),
  `RematScheduler` (dispatch and rows) and `RematCheck` (the operand resolver,
  and the validator when `ODT_REMAT_CHECK` is ON).
  Rows write `->data` only through bind and release (R1).
- **remat D32** Offline planners enter as plan inputs. PAGED and EVICT are
  later rows that need no driver or interface change.
- **remat D33** ARENA conformance runs under `unit_test_asan` (its
  `undefined` sanitizer covers alignment) plus manual poisoning.
- **remat D41** In-place dx, opt-in (`rematPlanSpec_t.inPlaceDx`, any
  policy): the BACKWARD of a ReLU, ReLU6, Dropout or Flatten writes its dx into the
  bytes of the gradient it reads when both wires have one dtype, FLOAT32 or
  SYM_INT32, and equal bytes; a BFP wire never shares. Pairs are decided per
  BACKWARD step from the keyed table, so no schedule-key field is added, and
  marked in the plan, one byte per wire. A chain of such steps has one
  range, its root's, from the root's producing step to the chain's last
  read. Only `->data` is shared: each wire keeps its own header,
  quantization, qConfig and shape. The SDK binds and releases the members
  with their root; the checker lets gradIn and out share bytes only for a
  pair the plan marked, at an identical base and of equal bytes, and reads
  the marks from the plan. The overwritten gradient needs no stale-read
  guard: the one BACKWARD that overwrites it is its only reader.
- **remat D42** Test strategy: an in-process oracle (the pre-remat driver,
  kept verbatim, until remat D57 replaced it by an explicit reference), a
  row-contract harness, deaths matched on message substrings, tampered
  schedulers, conformance P1-P10, poison on both rows.
- **remat D44** Keyed randomness: every random value is a function of an
  explicit key and a counter; there is no module-global stream. Every
  stochastic rounding and Dropout mask draws from a
  keyed stream handed down from the trainer's training state, and so does
  weight init (the init key of each layer) and the data-loader shuffle (the
  shuffle keys of the training state) and replay (the key of the update a
  replayed batch feeds, one per class and slot); rows and the
  validator call no RNG function.
- **remat D50** Rows never receive or derive a key and call no `rng`
  function (the `remat-row-contract` gate). A future EVICT row selects
  victims by a deterministic scan; sampling there is an open question.
- **remat D54** Two-phase bind: derive every key fact into local variables,
  compare the full key, including dtype, rank, byte count and `numGroups`
  against `expCapacity`, and only then write a header. `rematWireBind`'s
  inherited GRAD derivation takes the live source's config without
  re-checking its dtype or bytes, and the shape of the ACT it is the gradient
  of: the table bind checked them, and they stay fixed during the call.
- **remat D55** ARENA init order: the offsets table in its own heap block,
  the placement into it (the smallest layout of five fixed placement orders,
  first-fit-decreasing first, the earlier order on equal bytes; their scratch,
  a second offsets table among it, is freed before init returns, a short heap
  peak at init only), the placement verifier, then the arena data block. An
  allocation failure exits in `reserveMemory`. More than
  `ODT_REMAT_MAX_RANGES` (default 1024) ranges exit at init, naming it.
- **remat D57** The Legacy oracle is retired: keyed randomness reached the
  layer path, and Legacy hands its layers no key. Every fixture compares
  against an explicit HEAP + STORE_ALL reference (the driver on an ephemeral
  scheduler) with the same call key. The reference is the driver itself, so
  a value bug every scheduler shares is the job of the layer and loss golds.
  Since then the conformance tests no longer see a layer that reads its
  output buffer before writing it (in test builds fresh buffers are poisoned
  on every side); the layer unit tests cover it; follow-up #490.
- **remat D60** Every size product and sum in the remat libraries is
  overflow-checked. An overflow exits at init, naming the wire and the
  quantity, before any reservation.
- **remat D61** Each step carries an explicit operand slice: its reads, then
  its writes, each a wire id and a mode (READ, META, WRITE). One deriver
  (`RematDerive.c`) writes every slice from the table's flags
  (`runsBackward`, `needsGrad`, `readsInput`, the dx wires) and its own copy
  of the model wiring (none for a chain); the grammar
  re-derives each step's slice from the model on its own and compares; the
  runtime validator looks each step's slice up and the driver executes it.
  Ranges come from one scan over the slices, for every policy; nothing
  depends on a step's position in the stream.
- **remat D62** Wire dtypes. A slab wire (every wire but the borrowed ACT 0)
  is FLOAT32, SYM_INT32, BFP, packed SYM (`qBits` 2..16) or ASYM (`qBits`
  1..16), as an ACT, GRAD or PART; anything else exits at init naming the wire.
  SYM and ASYM wires are per-tensor (a grouped template exits: "remat wires of
  dtype SYM/ASYM are per-tensor") and hold their packed bytes, ceil(bits · n /
  8), so an 8-bit wire costs a quarter of a FLOAT32 one. Their qConfig, scale
  and zero point live in the table block; a bind writes the template's width
  and rounding with a fresh grid (scale 1, zero point 0), and
  `ODT_REMAT_VERIFY` poisons them, like BFP, with a byte pattern. For the merge
  mix rule SYM and ASYM are of the SYM_INT32 class. In-place dx stays FLOAT32
  and SYM_INT32 only (remat D41): a packed dx next to a SYM_INT32 dy gets its
  own bytes. Every funnel op converts a packed operand into int32 scratch
  for the duration of the op, so the wire bytes are not the whole transient
  footprint; under a scheduler that scratch is its block (remat D66).
- **remat D63** Inherited gradient configs. Two gradient wires take their
  config from another wire's live header instead of a layer's `propLossQ`:
  the loss seed from ACT n (the model output it is the gradient of, unless a
  BFP-declaring CrossEntropy head), and the GRAD or PART a scale-transparent
  layer writes (Relu, ReLU6, Dropout, Flatten: `opFunctions[].dxCopiesDy`)
  from that layer's dy, the gradient of its output. These backwards write dy's
  values (Flatten copied, Relu and ReLU6 masked by the forward input, Dropout
  masked and scaled) in dy's format, so the gradient's producer sets the
  format and the layer's own `propLossQ` is not used for the wire. Taking the
  input activation's config instead made a quantized backbone in front of a
  FLOAT32 head, or packed activations with FLOAT32 gradients, exit at the
  first backward. The mask still reads the forward activation in its own
  dtype. The shape is always that of the ACT the wire is the gradient of (a
  GlobalAvgPool2d output [N, C, 1, 1] behind a Flatten [N, C]). The in-place
  rule (remat D41) is unchanged: a pair needs one dtype, FLOAT32 or SYM_INT32,
  and equal bytes, which an inherited dx now always has.
- **remat D64** Rule F, RETAIN_LIST on a DAG. F is every ACT j (1 <= j < n)
  that a node other than node j reads: a skip source or a branch point. A
  retain mask keeps every ACT of F; `rematPlanBuild` exits naming the ACT
  and its other reader when one is dropped. An ACT that no node reads is not
  a case: the model validation refuses such a DAG first. Under F a dropped
  ACT is read by its next node alone, so the chain's index-run generator
  stays correct unchanged: each dropped run is recomputed from the kept ACT
  below it, and every other input of a recomputed node is kept or is ACT 0.
  No need-driven generator exists. A tracked, unfrozen BatchNorm1d is never
  recomputed, on any model. F binds RETAIN_LIST only: a hand-written
  SEQUENCE is judged by the grammar and the checker, and is the way to run a
  plan outside F. In-place dx stays refused on a DAG.
- **remat D65** The planner on DAGs. The plan space keeps F and ACT n and
  offers no in-place setting. A plan's peak still decomposes over the runs
  of dropped ACTs between kept ones, but an ACT of F stays open from its
  producer up to its last reader. The dynamic program carries, per open ACT
  of F, one bit: whether a backward step of an edge already taken reads it.
  That bit decides whether the buffer lives through the higher edges and
  whether its bytes join the floor when it closes, so it is part of the memo
  key; at most 8 may be open at once (a problem with more is refused by
  name). Evidence: the per-edge peak identity and the solver are checked
  against brute force over every admissible mask on HAR residual, five small
  DAG problems and 70 seeded random residual DAGs; HAR residual's peak floor
  and frontier are C's own, from `DRY_PLAN` over all 1024 F-keeping masks.
  TC-ResNet8 has too many masks for that: the identity runs on 2000 seeded
  masks and, at both ends of every frontier step, the solver answers the
  step's plan and no sampled mask that fits (nor any one-bit change of a
  frontier plan) has less recompute than that plan. Its optimality is sampled, not proven. Two limits: dropping the
  open-skip bits from the memo key leaves the TC-ResNet8 sample green (only
  the brute-force tests on `meta_skip` and on random DAG seeds 22 and 68
  catch it), and no C golden holds an ADD whose dx
  adds into a gradient another reader already opened (an ACC write), so
  that rule of the planner's copy of C is checked by a hand-derived test
  only.
- **remat D66** The scratch block. Every scheduler reserves one block beside
  the arena, sized at init for the worst step of its plan (TRAIN and EVAL),
  and the driver hands it to every step (`layerExecForLayer`, the SUM's
  `addAccumulate`); `rematReport_t.scratchBytes` reports it and an init
  reserves exactly `arenaBytes + metadataBytes + scratchBytes`. The arena,
  its placement and every arena number are unchanged. No block for 0 B. One
  block per scheduler, never a static one: a scheduler is one training
  stream, and an MCU may run several.
  - Sizing. Each FORWARD, REFORWARD and BACKWARD step by its layer's sizing
    function, the SUM by `addAccumulateScratchBytes`, the loss steps by the
    loss's functions with the label unknown (the bound over the labels it
    accepts); an eval-only scheduler sizes the loss it was given and its
    eval driver refuses another. `rematPlanSpec_t.measureScratch` sizes
    the measurable steps by running their walks on a measuring region
    instead (non-measurable steps, SUM and loss steps keep their functions);
    eval-only schedulers always use the functions. `ODT_REMAT_VERIFY` builds
    check a measured init step by step against the functions, and every
    call's step against its function with the live label: a step whose
    region peak differs exits naming the step.
  - Sized on the bound headers, before any range opens: in place means the
    same `tensor_t` or equal non-NULL data, and no funnel step sees two
    distinct headers that share bytes (in-place dx chains are
    scratch-free transparent layers).
  - Inputs the bind does not key: the parameter and grad storage dtypes and
    the BFP group geometry. Requantizing a parameter, or changing a BFP
    template's group size, after init needs a scheduler re-init; otherwise
    a take may not fit and exits. `rematPlanScratchBytes` may be called
    between calls and re-sizes from the model as it is now; applying a new
    size still needs a re-init until a re-plan hook (re-plan table,
    placement and block after a structural change) exists.

**Row contract** (in full above).
- **remat R1** A row writes a header's `data` pointer only through
  `rematWireBind` / `rematWireRelease`, and no other header content.
- **remat R2** `next` fills a caller-provided 8-byte `rematStep_t`; the plan
  fills the operand slice, a row copies the record whole, and the driver
  executes the operands the validator looks up; a row never hands them over.
- **remat R3** Every bind increments `bindGen`; a wire is bound only for a
  step that produces it, except an in-place member, which the SDK binds
  with its chain's root (remat D41).
- **remat R4** A row runs no layer or loss, fires no hook, calls no trace
  sink and calls no `rng` function.
- **remat R5** Placement (offsets, pools, tiers) stays in the row's member
  of `rematScheduler_t.row`; the shared table and plan are placement-free.
- **remat R6** An offline placement enters only as an ARENA init input and
  is always re-verified.
- **remat R7** When `next` returns a step, every byte it reads is complete
  and every buffer it writes is bound.
- **remat R8** The validator exits on scheduler bugs; an allocation failure
  exits in `reserveMemory`, at init or mid-call. Its lifecycle: every vtable slot is mandatory, `end`
  leaves no non-borrowed wire resident, and `deinit` frees only row-private
  blocks.

**Conformance properties** (each row and plan against the explicit HEAP +
STORE_ALL reference, remat D57).
- **remat P1** Parameter grads, loss, output snapshot, SYM scales and BFP
  exponents equal the oracle's byte for byte.
- **remat P2** Retired with the module-global RNG stream, whose state after
  the call it compared with the oracle's. Every draw is keyed, so P1 covers
  the drawn values, and the `remat-row-contract` gate keeps rows from
  calling the RNG.
- **remat P3** Exactly four hook events per call, in order.
- **remat P4** The trace's `(idx, phase)` sequence and tensors match, once
  every `refwd` record is removed: a plan that recomputes adds one per
  REFORWARD step, and the reference has none.
- **remat P5** Once the caller frees the returned `trainingStats_t`,
  `ODT_MEM_PROFILE`'s current bytes are back at their pre-call value.
- **remat P6** Two consecutive calls on one persistent instance, with a
  key-preserving template edit (qMaxBits 8 -> 16) between them, equal two
  oracle calls.
- **remat P7** Key deaths are identical on every row: the key check is
  shared code.
- **remat P8** After a call, `observedPeakLiveBytes` equals the
  `peakLiveBytes` of the program the call walked (TRAIN, or EVAL for an
  eval call).
- **remat P9** The caller's input header and bytes stay unchanged, and a
  scheduler built on sample A runs sample B of the same shape.
- **remat P10** Clean under ASan and UBSan.

**Rule names.**
- **W_dead** A BACKWARD input whose operand mode is META (its layer does not
  read it: `layerBackwardReadsInput` false) may be a header with
  `data == NULL` (the LIVENESS state, the default plan of a training call),
  so a read the read-set table denies crashes on that plan.
