# `odt.planner` — the remat budget planner

For a model, a micro-batch `m` and an arena budget in bytes, the planner returns the
retain plan that recomputes least and whose ARENA arena, as C will lay it out, fits the
budget (remat D12 in `docs/conventions/remat-scheduler.md`). It runs on the host only;
C stays the truth (remat D18): the planner answers with the two variables the example
trainers already read, `REMAT_PLAN=retain:<j>,...,<n>[+inplace]` and `REMAT_BUDGET_B`,
and the trainer checks the arena against the budget itself.

## Use

Build the problem from the PyTorch model. This is the primary source:

```python
from pathlib import Path
from odt.providers import build_problem, problem_bytes

# model: the PyTorch twin of the C trainer, e.g. HAR's HarModel
problem = build_problem(model, (1, 9, 128), "CROSS_ENTROPY")
Path("har.problem.json").write_bytes(problem_bytes(problem))
```

`problem_bytes` writes the bytes C's `DUMP_PROBLEM=1` writes for the same model, so the
file's hash is C's `PROBLEM_HASH`. The IR builder takes a rank-3 input `(N, C, L)` with
N = 1 and stamps one uniform profile (FLOAT32 by default) on every layer; it refuses
non-FLOAT32 torch parameters and buffers by name. The planner's own FLOAT32 gate is
the acceptance check, not the builder.

The C trainer writes the same file itself. That dump is C's own check: the planner's
goldens are dump output, and a test pins the IR-built problems to them byte for byte. A
PyTorch model carries no per-layer ODT quantization, so once the planner admits
non-FLOAT32 wires, only the dump shows what C builds (remat D18):

```bash
B=./build/examples/examples/har_classifier/train_c_har_classifier
DUMP_PROBLEM=1 $B > har.problem.json            # the trainer's model; the hash goes to stderr
```

Then solve, from either file:

```bash
uv run -m odt.planner solve har.problem.json --m 1 --budget 32768
# # problem fnv1a64=26b4a7babc5f10bf
# REMAT_PLAN=retain:4,6,7,10,12+inplace REMAT_BUDGET_B=32768
uv run -m odt.planner frontier har.problem.json --m 1
# # problem fnv1a64=26b4a7babc5f10bf
# budget_lo_b=41216 plan=retain:1,3,4,6,7,10,12+inplace arena_b=41216 wires_peak_b=41216 placed_peak_b=41216 recompute_cost=0 refwd_steps=0
# ... one line per budget at which the best plan changes, largest first
```

- `solve` prints the problem's hash as a comment and the line to run the plan with.
  `--no-inplace` keeps to plans without in-place dx; otherwise the planner chooses.
  `--m` has no default: plans hold for one micro-batch.
- `frontier` prints every breakpoint: the plan of a line answers every budget from its
  `budget_lo_b` (its arena) up to the previous line's minus one; below the last line no
  plan fits.
- If nothing fits, `solve` exits 1 with `odt.planner: nothing fits REMAT_BUDGET_B=<B>: no
  retain plan's arena is at most <B> B (the smallest placed peak of any plan is <F> B;
  the frontier's last point is the smallest arena)`. When the budget is at least that
  smallest placed peak but C's placement of every plan whose peak fits needs more, the
  parenthesis reads instead `(the smallest placed peak of any plan, <F> B, is within the
  budget, but a placement gap lifts the arena of every such plan above it; the
  frontier's last point is the smallest arena)`. A problem it cannot read or does not
  accept exits 1 with `odt.planner: <the reason>`; a budget outside 1 … 2^64 − 1 exits 2.
- In an environment that does not install the project, prefix the commands with
  `PYTHONPATH=python` (from the repository root).

`examples/_shared/remat_frontier.py` writes an example's frontier as a CSV in which C
measured every row (the planner's numbers sit next to C's and must match; `kws_tcresnet8`
reads `KWS_DATA_DIR` and runs at `TCR_MICROBATCH=1`);
`examples/_shared/remat_conformance.py` trains every frontier plan of `har_classifier`,
`har_residual` and `mnist_cnn` against STORE_ALL. Both read each trainer's
binary, files and example name from one table, `WIRING` in `remat_frontier.py`.

## The problem file (schema v0)

One JSON object, as `DUMP_PROBLEM=1` and `problem_bytes` write it (one line, `\n` at the
end). The dump writes the layer types and dtypes the example trainers use; everything
else is refused by name. The schema itself is wider (below), so a later dump can grow
into it.

```text
{"schema_version": 0,
 "input": {"shape": [1, ...], "dtype": {"kind": ...}},
 "loss": "CROSS_ENTROPY" | "MSE",
 "layers": [{"type", "frozen", "trackRunningStats", "outShape", "outputDtype",
             "propLossDtype", "cost"?, "inputs"?}, ...]}
```

- Shapes carry the leading batch dimension, which is 1; `m` is a planner input, so a wire
  holds `m × prod(shape[1:])` elements. A Flatten's `outShape` has rank 2.
- `layers` is positional, one entry per C layer, Softmax included under CROSS_ENTROPY;
  `type` is C's `layerType_t` name.
- A dtype is an object: `{"kind"}` for `FLOAT32`, `INT32`, `SYM_INT32`, `BOOL`; `SYM` and
  `ASYM` add `qBits`; `BFP` adds `mantissaBits`, `exponentBits`, `groupSize`. Any other
  key is refused.
- `cost` holds the operand C's multiply-accumulate count (`layerForwardCost`) needs
  beyond element counts: `{"macPerElement"}` for CONV1D and LINEAR per output element
  (Cin/groups · K, inF) and for CONV1D_TRANSPOSED per input element (Cout/groups · K);
  `{"kernel"}` for MAXPOOL1D and AVGPOOL1D; no `cost` on any other type.
- `inputs` lists the buffer ids a layer reads: 0 is the model input, j + 1 is layer j's
  output. A non-chain model carries it on every layer, a chain on none (a chain has one
  byte form, so one hash); it is the last key of each layer object. The loader checks
  C's wiring rules: each layer reads its type's count of buffers (ADD two, every other
  type one), only buffers produced before it, and every buffer but the last layer's
  output is read. `ADD` appears only with `inputs` and carries no `cost`.
- The hash is FNV-1a 64 over the file's bytes, the final newline included (C prints it
  as `PROBLEM_HASH fnv1a64=<16 hex digits>`). It only makes a plan made for another model
  visible; nothing checks it.

`load_problem` refuses a malformed file with `ProblemError`, naming the field.

## What the planner accepts

The schema is wider than the planner on purpose. The planner accepts only what a C
reference run covers — the example trainers with goldens (HAR, HAR fine-tune, MNIST CNN,
HAR residual, TC-ResNet8): every dtype FLOAT32, `m` = 1, loss CROSS_ENTROPY, layer types
CONV1D, RELU, MAXPOOL1D, AVGPOOL1D, FLATTEN, LINEAR, SOFTMAX, ADD, BATCHNORM1D (affine,
tracked or not), ADAPTIVE_AVGPOOL1D and DROPOUT, frozen or not, chain and DAG models (a
problem with `inputs`), at most 64 layers (the harness's
`REMAT_SELECT_MAX_LAYERS`), an input of rank at most 8 with the batch axis counted (C
can neither dump nor train a higher one; `accept.py`), an ACT wire of at most `SIZE_MAX`
elements and at most `SIZE_MAX` bytes and wires that total at most `SIZE_MAX` bytes, as
C's wire table does, and a layer forward cost of at most `SIZE_MAX`, as C's
`layerForwardCost` does, with the layers' forward costs
totalling at most `SIZE_MAX`, as C's plan build does (these four limits are in
`cmodel/table.py`). Everything else raises `UnsupportedProblem` naming the field, before
any plan is built. Widening it is one rule in `accept.py`, the matching rule in the
copy of C (`cmodel/`), a C reference case and its goldens — never a schema change.

On a DAG, two C rules bound the plans C runs:

- **Rule F.** A retain plan keeps every ACT j < n that a node other than node j reads (a
  skip or a branch point), and C refuses a list that drops one. Under it, C's index-run
  recompute (each dropped run is recomputed from the kept ACT below it) never needs a
  buffer of another branch.
- **No in-place dx.** C refuses `+inplace` on a DAG.

A tracked, unfrozen BatchNorm1d updates its running statistics in its forward, so C never
recomputes it and refuses a plan whose recompute would run it. A plan may drop its output
only where nothing recomputes it: no backward reads it and no recompute run passes through
the BatchNorm1d. The plan space leaves every other plan out.

## How it is exact, in short

Every plan keeps the last output, ACT n; a plan is a mask over ACT 1 … n − 1 and an
in-place setting. Recompute cost and the count of recomputed forwards add up over the
runs of dropped outputs between kept ones, and a plan's placed peak is the largest of
those runs' own peaks plus the kept outputs living through them. A dynamic program over
that structure bounds every completion; a best-first search pops whole plans in order of
cost, places each with the copy of C's placer, and stops at the first cost tier that holds
a plan whose arena fits. An arena is never below its placed peak, so the search skips no
plan that fits. On a DAG a skip buffer of F stays live from its producer to its last
reader, across runs; the program's state at a kept ACT then also holds, per skip buffer
still open there, one bit: whether a backward step below already reads it, which decides
how long the buffer lives. The full argument is in `solve.py`.

The evidence is brute force over every plan C runs on the chain trainers, HAR residual,
five small DAG problems and 70 seeded random residual DAGs (`python/tests/planner_oracle.py`,
`python/tests/test_planner_solve.py`). TC-ResNet8 has too many plans for that: its check is
a seeded sample of 2000 masks plus every one-bit change of each frontier plan, at both ends
of every frontier step.

## Known limits

- **TC-ResNet8 optimality is sampled, not proven.** At both ends of every frontier step the
  solver answers the step's plan and no candidate that fits (the 2000 sampled masks and the
  one-bit changes of the frontier plans) recomputes less; a better plan outside those
  candidates would go unseen. Among DAGs, brute force covers only HAR residual and the
  small and random ones.
- **The open-skip bits of the memo key rest on few cases.** Dropping them from the key
  leaves the TC-ResNet8 checks green; only the `meta_skip` problem and the random DAGs of
  seeds 22 and 68 turn red. A change to the random-DAG generator can lose those two seeds,
  and then `meta_skip` alone guards the bits.
- **ACC writes have no C golden.** Neither DAG golden (HAR residual, TC-ResNet8) holds an
  ADD whose dx adds into a gradient another reader already opened. That rule of `cmodel/`
  is checked by a hand-derived test only, so on such models solver = brute force compares
  Python with Python.

The solver sits behind a `Strategy` interface, but that interface takes the retain-list
plan space (`PlanSpace`) and returns a retain-only `Plan`. A second plan family, such as a
multi-level recompute strategy, needs a plan-space object for its plans and a payload
field on the plan: a medium change, not one more class.

## The copy of C and its goldens

`cmodel/` is the planner's only copy of C rules: the wire table, the retain steps and
buffer ranges (with and without in-place dx), the costs, the peaks and ARENA's five
placement orders. `python/tests/test_planner_cmodel.py` checks it against committed C
output in `python/tests/planner_goldens/`: the trainers' problem files and their
`DRY_PLAN` lines for a fixed sample of plans (each keeps every tracked, unfrozen
BatchNorm1d output and, on a DAG, F; none on a DAG is in-place) and every frontier plan.
Those files are written only by `python/tests/planner_goldens/regenerate.py` (it runs the
built trainers; see its docstring); after a C change to plans or placement, rerun it and
review the diff. The TC-ResNet8 trainer dumps and plans without its dataset: the script
runs it with `TCR_INPUT_LEN=98`, `TCR_NUM_CLASSES=12` and `TCR_MICROBATCH=1` (the
problem is written at batch 1), and passes `KWS_DATA_DIR` through when it is set, as
`examples/_shared/remat_frontier.py` does.
