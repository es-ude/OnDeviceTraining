# HAR Classifier — PyTorch + C Parity Demo

Trains a 6-class human-activity classifier on the UCI HAR dataset using the
1D-CNN layers exposed by both PyTorch (reference) and the ODT C framework. The
C model is built with the factory layer API (`conv1dLayerInit` + `layerQuant_t`)
and loads PyTorch weights through `StateDictApi`.

One binary, two verification modes:

- **Bit-parity** (what CI runs): `BIT_PARITY=1` loads PyTorch's trained weights
  into the C model and runs inference only — the C predictions must be
  **bit-identical** to PyTorch's. Deterministic and exact.
- **Train-from-scratch demo**: with no env var the C model trains from its own
  random init; `compare.py` checks final-state parity within tolerance and emits
  plots. Independent init, so it verifies *convergence*, not bits.

## Run it

```bash
# 1. Prepare data (downloads ~58 MB the first time; cached under data/raw/)
uv run python examples/har_classifier/prepare_data.py

# 2. Train the PyTorch reference + export weights
uv run python examples/har_classifier/train_pytorch.py

# 3. Build the C trainer
cmake --preset examples
cmake --build --preset examples --target train_c_har_classifier

# 4a. Bit-parity check (exact — this is the CI gate)
BIT_PARITY=1 ./build/examples/examples/har_classifier/train_c_har_classifier
uv run python examples/_shared/compare_predictions.py \
  --pytorch examples/har_classifier/outputs/pytorch_predictions.npy \
  --c examples/har_classifier/outputs/c_predictions.npy --dtype int32

# 4b. …or the train-from-scratch demo + plots (several minutes)
./build/examples/examples/har_classifier/train_c_har_classifier
uv run python examples/har_classifier/compare.py
```

## Outputs

After the train-from-scratch demo, `examples/har_classifier/` contains:
- `data/{train,val,test}_{x,y}.npy`
- `logs/{pytorch,c}.json`
- `outputs/{pytorch,c}_predictions.npy`
- `plots/{loss_curves,accuracy_curves,confusion_matrix_pt,confusion_matrix_c}.png`

## Model

- Input: `[9, 128]` (9 IMU channels, 2.56 s window @ 50 Hz)
- 2 × `Conv1d → ReLU → MaxPool1d` blocks, then `Conv1d → ReLU`
- Global `AvgPool1d` → `Flatten → Linear → Softmax → CrossEntropy`
- ~10 K parameters

## Residual variant

`train_c_har_residual` adds one skip connection to the model above: the first
pool's output is added to the third conv's output (an `ADD` merge node) before
its ReLU. `SKIP=0` builds the same model without the skip (the chain twin).

```bash
uv run examples/har_classifier/train_pytorch_residual.py
BIT_PARITY=1 ./build/examples/examples/har_classifier/train_c_har_residual
uv run examples/_shared/compare_predictions.py \
  --pytorch examples/har_classifier/outputs/pytorch_residual_predictions.npy \
  --c examples/har_classifier/outputs/c_residual_predictions.npy \
  --dtype int32
```

CI runs the same three steps (`c-bit-parity`) and requires int32 predictions to
match exactly. Training knobs: `SEED`, `EPOCHS`, `SKIP`, `REMAT_STORAGE`,
`REMAT_PLAN`, `LOG_PATH`. A `SKIP=0` run writes `c_residual_chain_*` outputs so it
never overwrites the parity files.

Only `store_all` and `liveness` are valid `REMAT_PLAN`s for a graph model. Gradient
fan-out at the skip uses one partial buffer of the skip wire's gradient size, not one
buffer per contribution plus a sum.

## Parity tolerance (train-from-scratch demo)

| Metric | Tolerance |
|---|---|
| test_acc  | ±2.5 pp absolute |
| test_loss | ±0.15 nats absolute |

The demo's two implementations use independent random init. Bit-parity mode
requires exact equality instead.
See `examples/_shared/DETERMINISM.md` for the full determinism contract.

## Float32 trainer knobs: LR / batch-size schedules and per-epoch reshuffle

`train_c_har_classifier` is fully env-configured; a plain run reproduces the
develop defaults **except** that the train loader now reshuffles every epoch
(`RESHUFFLE=1`, mirrored bit-exactly by `train_pytorch.py` — see
`examples/_shared/DETERMINISM.md`). `RESHUFFLE=0` on both sides restores the
old shuffle-once baseline.

| env | default | effect |
|---|---|---|
| `EPOCHS`, `LR`, `MOMENTUM`, `SEED`, `LOG_PATH` | 20, 0.01, 0.9, 42, `logs/c.json` | as before; `SEED` also drives the sample order |
| `BATCH_SIZE` | 64 | the train loader's initial batch (`config.batch` in the log) |
| `LR_SCHEDULE` | `none` | `none` \| `step` \| `exp` — torch StepLR / ExponentialLR (`LrScheduler`, #327): LR × `GAMMA` |
| `BS_SCHEDULE` | `none` | `none` \| `step` \| `exp` — the batch analogue (`BsScheduler`): batch ÷ `GAMMA`, `clamp(round(·), 1, MAX_BATCH_SIZE)` |
| `BS_LR_COMPENSATION` | 0 | 1 = the batch scheduler also writes `lr = LR · applied / exact`; combining it with `LR_SCHEDULE != none` is rejected up front, before the log file is opened (two LR writers; `trainingRun`'s guard is the backstop) |
| `GAMMA` | 1.0 | shared by both schedules; 1.0 = no-op |
| `STEP_SIZE` | 1 | step schedules only |
| `MAX_BATCH_SIZE` | train size / 10 = 661 | cap of the batch scheduler; must not exceed the train-set size (6617 samples) — a larger cap would let a growing schedule drive the batch past the dataset (zero batches per epoch), so it is rejected up front |
| `RESHUFFLE` | 1 | per-epoch reshuffle of the train loader (#381) |

`LR_SCHEDULE` and `BS_SCHEDULE` may both be set without compensation (LR decays
and the batch grows). Unknown schedule names, `BATCH_SIZE` outside `[1, 65535]`,
`STEP_SIZE < 1`, `GAMMA <= 0` and a `MAX_BATCH_SIZE` below `BATCH_SIZE` or above
the train-set size fail fast.

The run log (`examples/_shared/log_schema.py`) records every knob under
`config` (`lr_schedule`, `bs_schedule`, `bs_lr_compensation`, `gamma`,
`step_size`, `max_batch_size`, `reshuffle`) plus `toolchain` (the compiler's
`__VERSION__`, because FMA contraction and libm differ across compilers — see
`docs/conventions/toolchain-parity.md`), and per epoch the values the epoch
actually trained with: `lr`, `batch_size`, `parameter_updates`
(`= train size // batch_size`). Examples:

```bash
B=./build/examples/examples/har_classifier/train_c_har_classifier
LR_SCHEDULE=exp GAMMA=0.97 $B                                   # LR x 0.97 per epoch
BS_SCHEDULE=exp GAMMA=0.97 BATCH_SIZE=1 $B                      # batch / 0.97 per epoch, LR constant
BS_SCHEDULE=exp GAMMA=0.97 BATCH_SIZE=1 BS_LR_COMPENSATION=1 $B  # as above, LR corrected for rounding/cap
```

### Best-val-loss snapshot and divergence

`train_c_har_classifier` keeps a snapshot of the optimizer's parameters from
the epoch with the lowest validation loss so far (`stopOnNonFiniteLoss` is
always on for this harness; a NaN/Inf validation loss is never "best"). After
training, the snapshot is loaded and evaluated on the test set, then the
**final** (last-epoch) parameters are restored — `final.test_loss`/`test_acc`,
`outputs/c_predictions.npy` and the plots all keep describing the final model
exactly as before; the snapshot is only evaluated, never kept. The run log's
`final` block gains seven fields:

| field | meaning |
|---|---|
| `diverged` | 1 iff the run stopped at the first non-finite train or validation loss (in the last epoch this leaves `epochs_completed == EPOCHS`); 0 otherwise |
| `epochs_completed` | number of epochs whose callback ran (`== len(epochs)`; `<= config.epochs` when `diverged` — equal iff the divergence happened in the last epoch) |
| `best_val_epoch` | 0-based, the same index as `epochs[].epoch`; the epoch with the LOWEST validation loss, or `null` if none was finite |
| `best_val_loss` | that validation loss, or `null` |
| `best_val_acc` | validation accuracy AT that epoch (not the maximum val acc), or `null` |
| `test_loss_at_best_val` | test-set loss evaluated on the snapshotted (best-val) parameters, or `null` |
| `test_acc_at_best_val` | test-set accuracy evaluated on the snapshotted parameters, or `null` |

A diverging run does not abort: it ends gracefully
after the epoch that produced the non-finite loss, exits 0, and writes
`diverged: 1` with `epochs_completed` (and the `epochs` array) shorter than
the requested `EPOCHS` unless the divergence happened in the last epoch.
Stdout gains a matching line after `FINAL test_loss=… test_acc=…`:

```
FINAL@best-val epoch=<n> val_loss=<f> val_acc=<f> test_loss=<f> test_acc=<f>
```

printed only when at least one epoch produced a finite validation loss (i.e.
a snapshot exists — divergence in epoch 0 leaves no snapshot, and the five
`best_val_*` / `*_at_best_val` fields are `null`).

### Training without a val split, the data directory and the CONFIG line

The SGD trainers (`train_c_har_classifier`, `_sym`, `_bfp` and `train_c_sym_packed`)
share two data knobs (`har_env.h`):

| knob | default | meaning |
|---|---|---|
| `HAR_DATA_DIR` | `examples/har_classifier/data` | directory of `{train,val,test}_{x,y}.npy` (relative paths resolve against the cwd; a split whose x and y sample counts differ, or with a label that is not one int32 in [0, 6), stops the run with exit 1 naming the split); the BFP trainer's pre-converted data lives under `<HAR_DATA_DIR>/bfp_m<m>_e<e>_w<wire>/`. A path that does not fit the trainers' buffers stops the run (exit 1) |
| `NO_VAL` | unset | `1`: no val split. The trainer never opens `val_*` (npy or odta), evaluates nothing per epoch, and logs `"val_loss": null, "val_acc": null` in every epoch; the stdout epoch line drops its val fields. `train_c` takes no best-val snapshot (the five `best_val_*` fields stay `null`). The SYM and BFP trainers' initial-loss gate reads train batch 0 (the first 64 train rows, file order) and prints `initial_train_batch0_loss=…` instead of `initial_val_loss=…`; the test split is never used for monitoring. Unset, empty or `0` keep the val split; any other value stops the run |

`prepare_data.py --no-val [--out-dir DIR]` writes the matching split: the whole
official train partition (all 21 train subjects, in file order) as `train_*`, the
official test partition unchanged as `test_*`, and no `val_*`. `DIR` defaults to
`examples/har_classifier/data_noval/`; the script refuses a `DIR` that already holds
`val_*.npy`. Train on it with:

```bash
uv run examples/har_classifier/prepare_data.py --no-val
NO_VAL=1 HAR_DATA_DIR=examples/har_classifier/data_noval ./build/examples/examples/har_classifier/train_c_har_classifier
```

Each trainer prints exactly one machine-readable `CONFIG` line (keys in this order,
`lr` and `momentum` with six decimals) once the data is loaded, before training:

| trainer | keys |
|---|---|
| `train_c_har_classifier` | `lr momentum batch_size reshuffle epochs seed train_rows steps_per_epoch test_rows` |
| `train_c_har_classifier_sym` | `sym_bits sym_wires sym_bwd lr momentum epochs seed group_mode group_size weight_dtype sym_rounding train_rows steps_per_epoch test_rows` |
| `train_c_har_classifier_bfp` | `mantissa_bits exponent_bits weight_block wire_block bfp_math bfp_grads bfp_state bfp_rounding bfp_head lr momentum epochs seed train_rows steps_per_epoch test_rows` |
| `train_c_sym_packed` | `pack_dtype sym_bits group_mode pack_a pack_g pack_s sym_rounding epochs seed lr momentum train_rows steps_per_epoch test_rows` |

`steps_per_epoch = train_rows / batch` (integer division: the train loader drops the
last partial batch; `train_c` uses the initial `BATCH_SIZE`). `train_c` prints no
`CONFIG` line under `BIT_PARITY`, `DUMP_PROBLEM` or `DRY_PLAN` (their stdout is
machine-read), and `train_c_har_classifier_bfp --write-bfp-data` prints none either.
The JSON `config` mirrors the split as `train_rows`, `steps_per_epoch`, `test_rows`
and `no_val` (0/1).

A script that drives these trainers should detect a failed run by its non-zero exit
code, not by a word in the output such as `underflow`: the messages differ by source.
The trainers' own rejections and gate failures go to stderr with trainer-specific
wording; a stop inside the library (for example a scale that leaves its
range) exits 1 with a colored `[<source tag>: <function>] ...` line on stdout and no
prefix (the tag is the source file's `SOURCE_FILE` name, which is not always its file
name), and can leave `LOG_PATH` a truncated, unparseable file.

A zero exit code alone does not mean the losses stayed finite. Only
`train_c_sym_packed` has an exit code for a non-finite loss (3, after the log is
written). `train_c_har_classifier` stops after the first epoch with a non-finite loss
and exits 0 with `final.diverged: 1` (see above). `train_c_har_classifier_sym` and
`train_c_har_classifier_bfp` have no non-finite check: unless something else stops the
run first (a library stop, for example), they train on and exit 0. The log of a
diverged run, from any of the four trainers, carries a bare `nan`/`inf` token wherever
a logged value is not finite (the diverged epoch's losses, and usually the final test
loss), which is not valid JSON for a strict parser such as Python's `json`. A runner
should therefore parse the log with `load_log` from `examples/_shared/log_schema.py`,
which rewrites those tokens, or with a parser that accepts them, and only then read
`final.diverged` for `train_c_har_classifier` and check that the losses are finite for
`train_c_har_classifier_sym` and `train_c_har_classifier_bfp`.

### Momentum folding (`MFOLD`: `train_c`, `train_c_bfp`, `train_c_sym_packed`)

`MFOLD=b` trains SGD with momentum without a momentum state: the trainer calls
`optimizerSetMomentumFold(sgd, MFOLD_B)` right after creating the optimizer, which frees
the momentum buffers. The gradient buffer carries the momentum instead: after each step
it is multiplied by `MOMENTUM` rather than zeroed, the next batch's raw gradient sum is
added on top, and the step divides the learning rate by the batch's mean divisor. In
exact arithmetic this is the same SGD-M trajectory; with a FLOAT32 gradient buffer it
differs only by rounding (packed and BFP buffers: see below). The contract: weight decay
0 (the trainer's), a nonzero `MOMENTUM`, and a constant batch size, so `MFOLD=b` with a
`BS_SCHEDULE` other than `none` stops the run (exit 1) before it starts. The optimizer
factory still allocates the state before the setter frees it, so the state must fit at
creation; the heap peak drops only where the later training transients (activations,
dx, scratch) outgrow it.

| `MFOLD` | effect |
|---|---|
| unset or empty | no call: the default path, unchanged |
| `off` | `optimizerSetMomentumFold(sgd, MFOLD_OFF)`: trains exactly like unset |
| `b` | folded momentum; the state is freed |
| anything else | stops the run (exit 1) |

When `MFOLD` is set, stdout gets one `MFOLD=<off|b> freed_state_bytes=<n>` line, the
`CONFIG` line ends with ` mfold=<off|b>` and the JSON `config` gains `"mfold"`. To
confirm that the momentum state is gone, read `memory.optstate_analytic_b` in the memory
report (`examples_memprofile`): it is 0 under `MFOLD=b`. `memory.optstate_b` is the heap
delta across the optimizer's creation and the fold call, so it keeps the optimizer's own
allocations (its struct and parameter slots) and stays above 0. The memory build's stack
probe steps once after training along the folded path (no zeroing, the decay after the
step), so `stack_peak_b` covers the step and the decay, and `MFOLD=b EPOCHS=0` works
too.

`train_c_har_classifier_sym` keeps its FLOAT32 momentum state: it accepts `MFOLD=off`
(changes nothing; the `CONFIG` line ends with ` mfold=off` and the JSON `config` gains
`"mfold": "off"`, but it makes no fold call and prints no
`MFOLD=off freed_state_bytes=...` line) and stops on `MFOLD=b` (exit 1) instead of
training unfolded.

The same knob works in `train_c_har_classifier_bfp` and `train_c_sym_packed`, with
their quantized gradient buffers:

- `train_c_bfp` with `BFP_GRADS=1`: the BFP gradient buffer decays by the integer
  momentum scalar (`MOMENTUM` must lie in (0, 1]), rounded by `BFP_ROUNDING` on the
  parameter's scale stream; with `BFP_GRADS=0` the FLOAT32 buffer multiplies.
  `MFOLD=b BFP_STATE=1` stops the run (exit 1): there is no momentum state whose
  storage `BFP_STATE` could set, so the full-integer path (it needs `BFP_STATE=1`)
  never folds.
- `train_c_sym_packed` with `PACK_G=1`: the packed SYM/ASYM gradient buffer decays by
  folding the momentum into its per-tensor scale (codes untouched); with `PACK_G=0` the
  FLOAT32 buffer multiplies. `MFOLD=b` needs `PACK_S=0` for the same reason, and since
  `PACK_S` defaults to `1`, `MFOLD=b` alone stops the run (exit 1).

Both print the same `MFOLD=... freed_state_bytes=...` line, ` mfold=...` CONFIG key and
JSON `"mfold"`; their STATE gate line reports `state=folded (no momentum state)`
(`STATE GATE PASS: ...` in `train_c_bfp`, `GATES PASS: STATE ...` in
`train_c_sym_packed`). Folding a packed gradient relies on its layers accumulating
with `OUT_ACC_DYNAMIC_RESCALE`, which both trainers use.

Two consequences of keeping the momentum in a quantized gradient buffer:

- Precision: a packed or BFP buffer holds the momentum at `SYM_BITS` (or BFP mantissa)
  precision, on a grid sized to the momentum rather than to one batch's gradient, so
  each sample's increment rounds on that coarser grid and deterministic rounding
  (`det`, `half_even`) can absorb small increments.
- Stack: the folded step is always the FLOAT32 parameter update with the gradient
  buffer as its operand (never the integer BFP parameter update). It stays on the
  fixed-stack chunked update (`executeUpdateOp`) only for a FLOAT32 or SYM parameter with
  a FLOAT32, SYM or ASYM gradient, at least one of them packed (`train_c_sym_packed`
  with `PACK_DTYPE=sym`); `train_c`'s all-FLOAT32 step stages nothing. Every other pair
  stages full-tensor FLOAT32 copies on the stack: SYM_INT32 or BFP gradients, and
  SYM_INT32, ASYM or BFP parameters, so `train_c_bfp` (BFP parameters, either
  `BFP_GRADS`) and `train_c_sym_packed` with `PACK_DTYPE=asym`. There `stack_peak_b`
  grows with the largest parameter tensor and can exceed the unfolded run's.

## Packed-SYM weight trainer

A second trainer, `train_c_har_classifier_sym` (source `train_c_sym.c`), trains
the *same* model with weights + biases stored **packed sub-byte SYM@x** while the
whole backward pass, gradients, and optimizer momentum stay FLOAT32.

> **Reshuffle.** Only the float trainer reshuffles per epoch by default
> (`RESHUFFLE=1`, see the knobs section above); `train_c_sym.c` and the AdamW
> trainer shuffle once.

Key design points (see `docs/CONVENTIONS.md` and the source comments):

- **Weights + biases** are packed `SYM@x` (`ceil(x·N/8)` bytes against FLOAT32's
  `4N`). Everything else — gradients, momentum, activation wires — is FLOAT32.
- **Momentum is FLOAT32**, decoupled from the packed-SYM params via the optimizer's
  own-config knob (`sgdMCreateOptim(..., momentumQuant)`). A packed-SYM momentum
  would re-quantize the velocity to the same coarse levels as the weights.
- **Stochastic rounding** (`SR_HALF_AWAY`) on the training write-back lets a
  FLOAT32 gradient step smaller than one SYM level move the weight *in expectation*
  (the #279 dead-zone escape). Since #279 this is the **framework default**: the
  optimizer factories set seeded-SR write-back rounding (optimizer-owned, param
  storage qConfigs stay deterministic `HALF_AWAY`). `SYM_ROUNDING=det` opts out via
  `optimizerSetWriteBackRounding`; `SYM_ROUNDING=half_even` opts out to deterministic
  `HALF_EVEN` instead, and any other value stops the run.

### Packed grads, momentum and wires (`train_c_sym_packed`)

`train_c_sym_packed` (source `train_c_sym_packed.c`) trains the same model with the
weights packed per output channel and the biases per tensor, both SYM or ASYM, and
packs, per knob, the gradients, the SGD momentum and the activation and dx wires
per tensor in the same dtype and width. The Softmax and the CrossEntropy loss grad
stay FLOAT32. The GEMM forward and dx run on SYM_INT32 compute, dW and db on
FLOAT32 compute. `train_c_sym.c` is unchanged.

| knob | values | default | meaning |
|---|---|---|---|
| `PACK_DTYPE` | `sym`, `asym` | `sym` | dtype of every packed tensor |
| `SYM_BITS` | 2..12 | `8` | width of every packed tensor (12 is the SYM_INT32 operand cap; SYM has no 1-bit grid, and ASYM at 1 bit is rejected, see below) |
| `GROUP_MODE` | `channel` | `channel` | weights one group per output channel; everything else per tensor |
| `PACK_A` | `0`, `1` | `1` | `1`: forward and dx wires packed; `0`: SYM_INT32 wires at `SYM_BITS` |
| `PACK_G` | `0`, `1` | `1` | `1`: weight and bias grads packed; `0`: FLOAT32 |
| `PACK_S` | `0`, `1` | `1` | `1`: SGD momentum packed; `0`: FLOAT32 (with either `PACK_G`; `MFOLD=b` requires it) |
| `SYM_ROUNDING` | `sr`, `det`, `half_even` | `sr` | rounding of every training-side write: the dx packs, the grad accumulate, the param and momentum write-backs |
| `LR`, `MOMENTUM` | finite float > 0 | `0.01`, `0.9` | SGD-M; no LR schedule |
| `SEED`, `EPOCHS` | unsigned int, int >= 0 | `1`, `50` | |
| `LOG_PATH`, `LOG_CODE_MOVEMENT` | path, `0`/`1` | unset, `0` | JSON log (`"impl": "c-sym-packed"`), `codes_changed_frac` per epoch (`-1.0` at epoch 0) |
| `NO_VAL`, `HAR_DATA_DIR` | see above | | |
| `MFOLD` | `off`, `b` | unset | momentum folding (see above); `b` needs `PACK_S=0` |

The batch is fixed at 64 with one sample per forward/backward, one shuffle per run
and the last partial batch dropped: `BATCH_SIZE`, `MICRO_BATCH`, `RESHUFFLE` and
`LR_SCHEDULE` may be unset, empty or `64`, `1`, `0`, `none`; any other value stops the
run. `train_c_sym`'s own knobs (`WEIGHT_DTYPE`, `SYM_WIRES`, `SYM_BWD`, `GROUP_SIZE`,
`ODTS_ROUNDTRIP`, `LR_MIN`) print a `WARN` and are ignored. Every number parses
strictly; an unknown value of any knob exits 1 and names the knob. `PACK_DTYPE=asym
SYM_BITS=1` exits 1 too: the grouped SYM_INT32 GEMM kernels check per-channel ASYM
weights with the SYM grid rule, which starts at 2 bits.

Before training the run prints one `GATES PASS: <gate> ...` line per gate, and a
failing gate exits 2: `PARAM` (every weight and bias in the dtype, width and group
shape the knobs ask for), `GRAD` (every grad, and its accumulate rounding), `STATE`
(every momentum buffer, and the write-back rounding), `INITIAL_LOSS` (untrained loss
near ln 6, as in `train_c_sym`), and on the first training step `WIRE` (every forward
and dx wire, the FLOAT32 head included). A non-finite train or test loss exits 3
after the JSON log is written. In the memory build (`examples_memprofile`) that log
keeps its `memory` block with `stack_peak_b` null: the stack probe runs one more
training step, which a diverged model could stop inside the library, so the run skips
it. `rss_peak_kb` then lacks the probe's painted stack region; `heap_peak_b` lacks
the probe step's allocations, which matters only if no training step ran. A scale
that leaves the dyadic range stops in the library with exit 1 and an `odtScale...`
message (or `not a positive normal float`). Such library stops print on stdout,
wrapped in ANSI color codes, with stderr empty, and leave `LOG_PATH` an incomplete,
unparseable JSON: key on the exit code, not on stderr or the log. `EPOCHS=0` trains
no step, so it prints no `WIRE` line.

With packed SYM grads and momentum the SGD update runs chunk by chunk on a bounded
stack; ASYM targets and FLOAT32 grads with FLOAT32 momentum take the full-tensor
path, whose stack grows with the largest parameter tensor. The memory report
(`examples_memprofile`) has the `train_c_sym` fields plus `grad_overhead_b` and
`optstate_overhead_b` (packed grad and momentum scales and zero points) and
`wire_overhead_b`.

```bash
cmake --preset examples && cmake --build --preset examples --target train_c_sym_packed
PACK_DTYPE=asym SYM_BITS=8 PACK_A=1 PACK_G=1 PACK_S=1 EPOCHS=1 \
  ./build/examples/examples/har_classifier/train_c_sym_packed
```

### Cosine LR schedule on the SYM trainer (#327)

`LR_SCHEDULE=cosine` (with optional `LR_MIN`, default 0) runs the SYM binary
under `CosineAnnealingLR(T_max = EPOCHS)`: fast start near the int32-overflow
ceiling (#189), fine finish near the sub-grid stall. The cosine tail
deliberately pushes per-step updates BELOW one SYM quantization level — with
the default stochastic rounding (`SR_HALF_AWAY`) those updates survive in
expectation (#279); with `SYM_ROUNDING=det` they die in the dead zone. That
contrast is the point of the demo, not a defect. The PyTorch twin mirrors the
schedule via its `SCHEDULER`/`LR_MIN` module constants. Per-epoch LR lands in
the run log (`epochs[].lr`).

### AdamW trainer (#328)

`train_c_adamw.c` (target `train_c_har_classifier_adamw`) trains the same
model/data as `train_c.c` with `adamWCreateOptim` — decoupled weight decay
(`torch.optim.AdamW` single-tensor sequence, op-for-op) at the PyTorch
defaults: betas 0.9/0.999, eps 1e-8, weight decay 0.01, constant LR 0.001.
The SGD demo runs lr 0.01 with momentum 0.9 and **no** weight decay; the AdamW
demo runs lr 0.001 with decoupled wd 0.01. The PyTorch twin mirrors it via its
`OPTIMIZER` module constant (set `LR = 0.001` alongside `OPTIMIZER = "adamw"`).
AdamW keeps two FLOAT32 state buffers per parameter (m, v), SGD with momentum
one; both live on the heap, not the training-step stack.

### Pretrain -> freeze -> finetune (#380)

`train_c_finetune.c` (target `train_c_har_classifier_finetune`) demonstrates
layer freezing end to end. **Stage 1** trains the full model exactly like
`train_c.c` and serializes it (`serializeModel`, ODTS v4) to
`outputs/har_pretrained.odts`. **Stage 2** rebuilds the identical topology but
with `.trainable = TRAINABLE_FALSE` on the three Conv1d factories, loads the
stage-1 checkpoint into it (deserialization is grad-presence *tolerant*: a
fully-trainable file loads cleanly into a frozen-backbone skeleton, the
conv layers' grad records are parsed and discarded), builds an optimizer over
it, and fine-tunes. Freezing makes the three conv layers optimizer-invisible
— the optimizer collects only the head `Linear`'s weight + bias
(`optim->sizeStates == 2`, asserted in the binary).

Env-overridable like the rest of the file's config: `STAGE1_EPOCHS`,
`STAGE2_EPOCHS` (default 20 each), plus the usual `LR`/`MOMENTUM`/`SEED`/
`LOG_PATH`.

Three memory metrics show what freezing changes — run the binary and read the
`FREEZE`-prefixed stdout lines:

- **`optstate_analytic_*_b` / `grads_*_b`** (full vs. frozen): the optimizer's
  momentum buffers and gradient buffers shrink from all four param layers to
  the head alone. Analytic: formula-derived from topology + dtype, so the figure
  is fixed regardless of how many epochs either stage runs. `params_*_b` does
  **not** shrink — freezing stops a layer from *training*, it doesn't evict its
  weights from memory; the conv backbone stays resident for inference.
- **`dx_peak_stage{1,2}_b`**: backward truncation means stage 2 never computes
  or allocates a gradient wire below the head — there is no dx ping-pong at all,
  just the single CE+Softmax lossGrad seed. Analytic: formula-derived from
  topology/dtype, not a per-run measurement.
- **`stack_peak_b`** (watermarked in CI): stage 2's training step skips the
  conv layers' backward entirely (no weight-grad conversion scratch);
  `check_stack_watermark.py` has a dedicated `finetune` bucket for it.

### Full-SYM wires (#206)

`SYM_WIRES=1` switches `train_c_sym.c` from FLOAT32 activation/dx wires to the
full-SYM configuration: SYM_INT32 (int12) activation **and** dx wires, native
SYM dx compute on every layer (conv/linear/pools/ReLU), the softmax funnel
requantizing its output to SYM, the fake-quant CrossEntropy arms (#206)
consuming the SYM head, and the SYM-aware metrics argmax. Trainable-param
storage stays packed SYM@`SYM_BITS`, param **gradients stay FLOAT32** (#261);
write-back rounding is the seeded-SR default (#279).

### Group-granular quantization (#300)

`train_c_sym.c` also carries a `GROUP_MODE`/`GROUP_SIZE`/`WEIGHT_DTYPE` env
axis on top of everything above, wiring the group-quant epic's grouped
SYM/ASYM machinery (contract: `docs/conventions/tensor.md`, group-quant
section) into a real model:

- `WEIGHT_DTYPE=sym|asym` (default `sym`) — packed SYM (scale-only) or ASYM
  (scale + uint16 code-domain zero-point) weight/bias storage, both at
  `SYM_BITS`. Biases are always per-tensor regardless of the weight axis below.
- `GROUP_MODE=tensor|channel|size` (default `tensor`, today's original
  behavior, byte-identical) — `channel` gives one scale/zero-point per output
  channel (`groupSize = N/outCh`); `size` takes an explicit `GROUP_SIZE=<n>`
  and, **whenever `n` does not evenly divide a given layer's own element
  count**, falls back to that layer's per-channel groupSize instead (never a
  short last group). The framework never guesses silently: every run's true
  per-layer resolved shape is in the log's `groups_resolved` field
  (`{"conv1": [numGroups, groupSize], ...}`), and `group_overhead_b` totals the
  scale/zero-point metadata bytes across all 8 param tensors.

The startup storage gate behind the `GATES PASS` line is the shared
`examples/_shared/param_gate.h` checker (SYM / ASYM / BFP arms, #417) — the
epic-#410 PR7 BFP trainer will reuse it.

Resolved shapes on HAR's actual topology (`N` = weight element count, `outCh`
= output channels, `pc = N/outCh` = the per-channel groupSize):

| layer  | shape       | N    | outCh | pc | channel  | G64 (GROUP_SIZE=64) | G32 (GROUP_SIZE=32) |
|--------|-------------|------|-------|----|----------|----------------------|----------------------|
| conv1  | [16, 9, 7]  | 1008 | 16    | 63 | [16, 63] | **[16, 63] (fallback: 1008 = 2⁴·3²·7, neither 64 nor 32 divides it)** | **[16, 63] (fallback)** |
| conv2  | [32, 16, 5] | 2560 | 32    | 80 | [32, 80] | [40, 64]             | [80, 32]             |
| conv3  | [64, 32, 3] | 6144 | 64    | 96 | [64, 96] | [96, 64]             | [192, 32]            |
| linear | [6, 64]     | 384  | 6     | 64 | [6, 64]  | [6, 64]              | [12, 32]             |

conv1 is the one layer whose element count (1008) is divisible by neither
64 nor 32, so it silently runs at per-channel
granularity under both `g64` and `g32` while the other three layers get their
requested group size — a property of the topology, not a bug; always read
`groups_resolved` rather than inferring group shapes from a config name.

**`run_matrix.py` configs** for this axis (`sym{4,6}pc`/`g64`/`g32`,
`asym{4,6}`/`pc`/`g64`/`g32`): see the `CONFIGS` dict's own header comment in
`run_matrix.py` for the exact per-config env. A config's weight footprint is
`params_b + group_overhead_b`: the per-group scale/zero-point metadata is real
on-device memory. Each config's constant `config.group_overhead_b` is in any
of its logs. `groups_resolved` in
each log is the ground truth for what a config name actually ran (see the
fallback table above).

**ODTS v5 round-trip demo** (`ODTS_ROUNDTRIP=1`, default off): after the final
test eval, `train_c_sym.c` serializes the trained model to
`outputs/har_sym_group.odts`, builds a **fresh per-tensor skeleton** (same
topology, same `WEIGHT_DTYPE`, but always `GROUP_MODE=tensor` regardless of
the run's own group mode), deserializes the file into it, re-runs the same
test eval, and asserts the result is bit-identical to the original — loud
`stderr` + exit 1 on any mismatch. This is the concrete format-parity
evidence for the group-quant ODTS contract: a file written by a **grouped**
run must load cleanly into a **per-tensor** reader via
`deserializeQConfig`'s realloc-on-numGroups-mismatch relax, not just in the
unit-test fixtures. On success the run's JSON log gains
`"config": {..., "odts_roundtrip": "ok"}`.

### Block floating point (#410)

`train_c_har_classifier_bfp` trains the same 12-layer model with classic block
floating point: packed `mantissaBits`-wide two's-complement mantissas sharing one
`exponentBits`-wide exponent per block (1 B of metadata per block, vs 4 B per float
scale for grouped SYM). The contract is
`docs/conventions/arithmetic-bfp.md`.

**Input layer.** With BFP wires and `BFP_MATH=native` a Quantization layer (FLOAT32 →
the `input.out` BFP wire, HALF_AWAY) runs before conv1: 13 layers, and the forward is
integer-only after it (a FLOAT32 operand in an integer forward into a BFP wire is a
run-time error). `abf` and `xfq` keep the 12 layers. Weight-init keys stay per body
layer (conv1 = 0), so every arm starts from the same weights.

**Knobs** (env): `BFP_HEAD=float|bfp` (**required, no default**: missing, empty or any other
value is an error, exit 1 — see "Model head" below), `BFP_MANTISSA_BITS` (2..16, default 8), `BFP_EXPONENT_BITS` (2..8, 8),
`BFP_WEIGHT_BLOCK=tensor|channel|N` (N falls back to per-channel where it does not divide
a weight's element count — conv1 at 32/64, like the SYM g32/g64 arms), `BFP_WIRE_BLOCK=
float|tensor|N` (`float` keeps FLOAT32 wires; N resolves PER WIRE and falls back to
per-tensor on the 6-element head wires), `BFP_MATH=native|fq`, `BFP_GRADS=0|1`,
`BFP_STATE=0|1` (needs GRADS=1), `BFP_ROUNDING=sr|det|half_even`; plus `LR/MOMENTUM/EPOCHS/SEED/
LR_SCHEDULE/LR_MIN/LOG_PATH`. `MOMENTUM` must be finite and > 0 — rejected at
the env gate (exit 1); behind it the STATE gate expects the optimizer's eight momentum
buffers to exist (`MOMENTUM=0` would allocate none). `LOG_CODE_MOVEMENT=1` (the SYM
trainer's instrumentation, inherited) adds `codes_changed_frac` to each epoch's log.

**Model head** (`BFP_HEAD`). The head is the Softmax forward plus CrossEntropy's
combined gradient `p − y` (the Softmax backward is skipped under CE). It is an explicit
choice — the trainer refuses to start without it:
- `float`: the logits are dequantized, the Softmax forward, the CE value and `p − y` run in
  float, then ONE float → BFP conversion onto the loss-grad wire (the Softmax's `propLossQ`).
- `bfp`: the integer Softmax forward and the integer `p − y` (one-hot `y` subtracts 1.0 at
  the label on `p`'s grid in int32, then one integer re-block onto the loss-grad wire): no
  float on the gradient path. Needs BFP wires (`BFP_WIRE_BLOCK=float` + `bfp` is an error).
The loss VALUE (logged, divergence check) is float on both heads — monitoring only, off the
gradient path.

**Config names encode every knob** (`--resume`-safe):
`bfp_wb{t|pc|N}_ab{f|t|N}_m{M}_e{E}_x{nat|fq}_g{0|1}_s{0|1}_r{sr|det}_l{const|cos}_h{flt|bfp}`.

**What the configs change.** `abf` (FLOAT32 wires) is NOT a float config: the GEMM math still runs
`ARITH_BFP` and stages each float operand per-tensor at the weight widths. `xfq` pins the
four GEMM math slots to FLOAT32 (the head is `BFP_HEAD`'s) while Relu/pools keep their BFP arms
— it is a GEMM fake-quant reference, not a whole-model fake-quant twin (the pools'
FLOAT32 arms reject packed wires). `g1` / `g1s1` store grads / momentum as per-tensor BFP.

**The full-integer path (`bfp8full`).** `bfp8full_hflt` and `bfp8full_hbfp` are bfp8 (m8 e8,
per-channel weights, ab16, native, sr) with `BFP_GRADS=1 BFP_STATE=1`: forward, backward,
grad accumulation, mean scale, momentum store and parameter update all run the integer BFP
kernels. There is no bare `bfp8full`: the head stays `BFP_HEAD`'s (one alias per value).
On this path (native math, BFP wires, `BFP_GRADS=1`, `BFP_STATE=1`, whatever the widths) the
trainer adds the FULL gate at init: every layer's math slot is `ARITH_BFP`, every wire BFP,
both GEMM grads under `OUT_ACC_DYNAMIC_RESCALE`, the head as `BFP_HEAD` declares it, and the
SGD step takes its integer ops, and the data is pre-converted (below): `FULL GATE PASS`
three times, or exit 2. What stays float: the float head's loss island and the loss value
(logging); with the bfp head only the loss value. The M0+ census of the whole step is
`tools/bfp-census/har_train_step_roots.txt` (`arithmetic-bfp.md` §15.8).

**Pre-converted data (full-integer path only).** These runs read no float data: the
samples are converted ONCE, before training, into the input wire's BFP format (m, e, the
`BFP_WIRE_BLOCK` grouping of the 1152-element input, HALF_AWAY), the one-hot labels into
per-tensor BFP (m, e) -- 0 and 1.0 are exact. The input Quantization layer then passes a
sample of its own format straight through (payload + exponents copied, no conversion), and
the integer `p − y` reads the BFP label in integers (the float head dequantizes it inside its
loss island). The conversion is the library's own FLOAT32 → BFP cell, the one the input
layer runs online, so the stored codes and every training log are bit-identical to online
conversion. Write the files with the trainer itself, same env as the run:

```
BFP_HEAD=float BFP_MANTISSA_BITS=8 BFP_EXPONENT_BITS=8 BFP_WEIGHT_BLOCK=channel 
  BFP_WIRE_BLOCK=16 BFP_GRADS=1 BFP_STATE=1 
  build/examples/examples/har_classifier/train_c_har_classifier_bfp --write-bfp-data
```

(`run_matrix.py` and `trace_step.py` do this before their runs.) Files:
`data/bfp_m<m>_e<e>_w<wire block>/{train,val,test}_{x,y}.odta`, one per split and kind.
Format (`examples/_shared/bfp_dataset.h`): `"ODTA"`, u32 LE tensor-record version, u32 LE
count, then that many ODTS tensor records exactly as `serializeTensor` writes them (shape,
dtype, BFP config with the group exponents, packed payload). The reader treats the file as
untrusted: the count is bounded by the bytes left, each payload by what the file still holds
and 64 MiB per tensor, both before anything is allocated, and every stored exponent must fit
its exponent width. A run of this path exits 1 if
the files are missing, and the FULL gate's data check exits 2 if a split's `_x.odta` and
`_y.odta` hold different sample counts, a sample is not in exactly `input.out`'s format, or a
label is not an exact BFP one-hot. Normalization is unchanged (raw
UCI signals, as for every other config).

```
uv run examples/har_classifier/run_matrix.py --build-subdir examples \
    --configs bfp8full_hflt bfp8full_hbfp --seeds 1 2 --epochs 2 --jobs 4
```

**Resolved shapes** (from the logs' `groups_resolved` / `wires_resolved`):

| weights | wb8 | wb32 | pc | t |
|---|---|---|---|---|
| conv1 (1008) | {126,8} | {16,63} (fallback) | {16,63} | {1,0} |
| conv2 (2560) | {320,8} | {80,32} | {32,80} | {1,0} |
| conv3 (6144) | {768,8} | {192,32} | {64,96} | {1,0} |
| linear (384) | {48,8} | {12,32} | {6,64} | {1,0} |

| wires | ab16 | ab32 | t |
|---|---|---|---|
| 1152-element (input.out, native only) | {72,16} | {36,32} | {1,0} |
| 2048-element (conv/relu out, most dx) | {128,16} | {64,32} | {1,0} |
| 1024-element (pool1/pool2 out, conv2/conv3 dx) | {64,16} | {32,32} | {1,0} |
| 64-element (pool3/flatten out, flatten/linear dx) | {4,16} | {2,32} | {1,0} |
| 6-element (linear/softmax out, loss grad) | {1,0} fallback | {1,0} fallback | {1,0} |

**Rounding.** `OUT_WRITE` rounds by the operation's mode, so the knobs are carried by the
math slots: forward packs and float-operand staging are always HALF_AWAY (deterministic
inference, evaluation never draws from the RNG); under `sr` the dx packs
(`propLossMath`), grad/state packs and the optimizer write-back use SR_HALF_AWAY; `det`
is HALF_AWAY everywhere. The CrossEntropy loss-grad pack (`p − y`, 6 elements) writes the
Softmax's dx wire (its `propLossQ`), whose template the trainer builds with the same
training-side mode: SR under `sr` on both heads.

**Headroom.** Native BFP kernels accumulate int32 block partials; a config is rejected
before data load when `min(block, K) > INT32_MAX >> (2m−2)` for any HAR reduction
(63/80/96/64 forward, 128/64/32 weightGrad, 160/192/6 dx). The whole m ≤ 8 grid is safe;
the bound binds from m=14 with blocks ≥ 32, and, for the per-tensor arms (`wbt`, `abf`),
already from m=13 (conv1's weightGrad reduction L=128 exceeds the m=13 limit of 127).

**Memory.** The `memory` block now carries eleven categories: payload (`params_b`,
`grads_b`, `optstate_analytic_b`, `activations_b`, `io_b`, `pool_backward_b`,
`dx_peak_b`) and metadata (`group_overhead_b`, `grad_overhead_b`,
`optstate_overhead_b`, `wire_overhead_b`); `mcu_total_b` is their sum in the C
harness.

### Continual learning with PPCA replay (#326)

`train_c_continual.c` (target `train_c_continual`) runs a sequential domain-incremental
protocol on the same FLOAT32 model as `train_c.c`: UCI HAR's 21 training subjects are split
into five domains, the model pretrains on domain 0, then fine-tunes on domains 1..T-1 in
order, evaluating on every domain seen so far after each one. With replay on, the train
loader is wrapped by `replayDataLoaderWrap`, which appends per-class replay samples
(generated from, or stored out of, the domains absorbed so far) to each real batch. API, memory formula and knob guidance:
[`docs/CONTINUAL_LEARNING.md`](../../docs/CONTINUAL_LEARNING.md).

```bash
# Needs data/raw from prepare_data.py; writes data/domains/domain{0..4}_{train,eval}_{x,y}.npy
# (subjects in contiguous chunks of 5/4/4/4/4, per-domain 80/20 train/eval split).
uv run examples/har_classifier/prepare_domains.py

cmake --build --preset examples --target train_c_continual
./build/examples/examples/har_classifier/train_c_continual           # PPCA replay (default)
REPLAY=0 LOG_PATH=examples/har_classifier/logs/no_replay.json \
  ./build/examples/examples/har_classifier/train_c_continual         # no-replay baseline

uv run examples/har_classifier/compare_continual.py examples/har_classifier/logs/continual.json
```

| env | default | effect |
|---|---|---|
| `DOMAINS` | 5 | domains to run (≤ 5: `prepare_domains.py` writes five) |
| `PRETRAIN_EPOCHS`, `EPOCHS_PER_DOMAIN` | 10, 5 | epochs on domain 0 / on each later domain |
| `LR`, `MOMENTUM`, `SEED` | 0.01, 0.9, 42 | SGD with momentum; one optimizer spans all domains |
| `REPLAY` | 1 | 0 = plain sequential fine-tuning |
| `REPLAY_MODE` | `ppca` | `ppca` (sample per-class PPCA generators), `mean` (class means), `exemplar` (raw-sample buffer) |
| `R_PER_CLASS`, `MIN_COUNT` | 2, 16 | replay samples appended per eligible class per batch; samples a class's generator must have absorbed before it is replayed (ppca/mean) |
| `RANK`, `MAX_SESSION_SAMPLES` | 8, 512 | PPCA rank; per-session sample cap of the PPCA update |
| `EXEMPLARS_PER_CLASS` | 9 | exemplar-buffer capacity (9 ≈ iso-memory with rank-8 PPCA) |
| `LOG_PATH` | `examples/har_classifier/logs/continual.json` | run log |

Run it from the repo root (data and log paths are repo-relative). The log holds the
lower-triangular `accuracy_matrix` (`R[t][j]` = accuracy on domain j after training through
domain t) and a `replay` block with the per-class replay footprint; the binary exits 1 if
the PPCA bytes per class after the final domain differ from those after domain 0.
`compare_continual.py` computes ACC/BWT from one log, or mean ± std per replay setting from a
directory of logs; `plot_continual.py` renders figures from per-setting log
directories (layout in its docstring). CI runs a 2-domain, 1-epoch machinery smoke of this
binary (`c-bit-parity`), not an accuracy or BWT gate.

### Choosing the training call's memory scheme (#4)

The main trainer (`train_c_har_classifier`) and the finetune trainer's stage 2
read five environment variables at start-up (the other HAR binaries ignore them):

| Variable | Values | Meaning |
|---|---|---|
| `REMAT_STORAGE` | `arena` \| `heap` | one resident block placed at start-up, or one allocation per buffer |
| `REMAT_PLAN` | `store_all` \| `liveness` \| `retain:<j>[,<j>...]` \| `retain:sqrt` \| `retain:speed`, each optionally followed by `+inplace` | keep every activation to the end of the call; free each after its last reader; or keep only some and recompute the others where the backward pass reads them; `+inplace` also lets a ReLU, Dropout or Flatten backward write its gradient over the gradient it reads (below) |
| `DRY_PLAN` | `1` | print the plan's numbers in one line and stop (nothing is trained; no log, checkpoint or prediction file is written) |
| `DUMP_PROBLEM` | `1` | write the model as a planner problem (one JSON line on stdout, `PROBLEM_HASH fnv1a64=<hex>` on stderr) and stop; it stands alone, so none of the other four may be set with it |
| `REMAT_BUDGET_B` | bytes, `1` … `SIZE_MAX` | needs `REMAT_STORAGE=arena`: stop before training if the arena is larger than the budget, naming both numbers; an arena equal to it fits; set but empty, it is unset like the others (no budget) |

With none set, the trainer passes no scheduler and each training call runs its own
default (one allocation per buffer, `liveness`). A missing variable takes that
default (an empty value counts as unset); an unknown value stops before the data
is loaded, naming the allowed values, and so does any of them with `BIT_PARITY=1`,
which trains nothing. Losses, accuracies and predictions are identical under every
choice.

```bash
B=./build/examples/examples/har_classifier/train_c_har_classifier
REMAT_STORAGE=arena DRY_PLAN=1 $B
# DRY_PLAN example=har_classifier storage=arena plan=liveness steps=25 wires_peak_b=49152 activations_peak_b=41216 arena_b=49152 arena_pad_b=0 arena_gap_b=0 wire_metadata_b=7400 refwd_steps=0 forward_cost=502150 recompute_cost=0
REMAT_STORAGE=arena REMAT_PLAN=retain:3,7 DRY_PLAN=1 $B
REMAT_STORAGE=arena REMAT_PLAN=liveness+inplace DRY_PLAN=1 $B
REMAT_STORAGE=arena REMAT_PLAN=liveness EPOCHS=1 $B
```

A recompute plan keeps the outputs `ACT j` of the listed layers (`retain:3,7`:
the outputs of layers 3 and 7, counted from 1, ascending, at most the layer count)
and recomputes each other activation from the nearest kept one below it, just
before a backward step reads it. It always keeps the last output too (the loss
reads it at once), so `retain:3,7` runs as `retain:3,7,12`. `retain:sqrt` keeps
every k-th output, k = ceil(sqrt(n)) for n layers (Chen et al. 2016, "Training
deep nets with sublinear memory cost"); `retain:speed` keeps the output of every
Linear and convolution layer (the expensive ones to recompute, the "speed"
choice of the cybertronai gradient-checkpointing package). A recomputed output
is the same bytes as the first one, so training results do not change. A
recompute plan's stack peak is the larger of a layer forward and a layer
backward, as without recompute (`check_stack_watermark.py` measures the default
plan).

`+inplace` (e.g. `liveness+inplace`, `retain:3,7+inplace`) lets the backward of a
ReLU, Dropout or Flatten layer write its gradient into the bytes of the gradient it
reads, when both have one dtype (FLOAT32 or SYM_INT32) and the same size; a BFP
gradient never shares. The gradients are the same bytes as without it. On HAR the
three ReLUs and the Flatten share, so `liveness+inplace` holds fewer training
buffers than `liveness`; its `wire_metadata_b` is smaller too, because the plan holds
fewer buffer lifetimes, although it keeps one more byte per buffer to mark which ones
share.

`wires_peak_b` is the plan's peak of live training buffers (input excluded),
`activations_peak_b` the same for activations alone, `arena_b` the resident block
(`arena_pad_b` alignment, `arena_gap_b` the placement's unused bytes,
recorded, never assumed), `wire_metadata_b` the scheduler's tables;
`refwd_steps` counts the plan's recomputes, `forward_cost` and `recompute_cost`
price the forwards and the recomputes in multiply-accumulates (an analytic
count per layer, the same for every dtype; a proxy, not a measured time). The run
log records the choice in `config` (`remat_storage`, `remat_plan`, with a retain
list as it runs, e.g. `retain:3,7,12`; with `REMAT_BUDGET_B` also `wire_budget_b`
and `wire_cost_model: "mac"`, the unit of the cost numbers; the finetune trainer adds
`remat_stage: 2`, because stage 1 always runs on the default), and a memory-profiling
build adds the nine numbers to the `memory` block. For the finetune
trainer the numbers are stage 2's (frozen backbone): `DRY_PLAN=1` needs no stage-1
checkpoint. An opted-in one-block run's `heap_peak_b` counts its resident block for
the whole run, so compare plans by `wires_peak_b` / `arena_b`, not by `heap_peak_b`.
Every memory-profiling log keeps `activations_b` (and so `mcu_total_b`) as the
store-all sum, an upper bound kept for comparison with older logs: a run without a
scheduler runs `liveness`, frees each activation after its last reader and holds less;
the plan's own figures are `wires_peak_b` and `activations_peak_b`, present only in
the log of a memory-profiling run that set `REMAT_STORAGE` or `REMAT_PLAN`.

#### Choosing the plan for an arena budget

The budget planner (`python/odt/planner/`, see its `README.md`) answers "which plan
recomputes least and still fits this arena?" for the model. Its primary source is the
PyTorch model itself: `odt.providers.build_problem` traces `HarModel` and
`problem_bytes` writes the problem file, the same bytes the C trainer dumps for this FLOAT32 model (run from
the repository root, so `examples` imports):

```bash
uv run python - <<'EOF'
from pathlib import Path
from examples.har_classifier.train_pytorch import HarModel
from odt.providers import build_problem, problem_bytes
problem = build_problem(HarModel(), (1, 9, 128), "CROSS_ENTROPY")
Path("har.problem.json").write_bytes(problem_bytes(problem))
EOF
```

The C trainer writes the same file from its own model; that dump stays as C's check of
the IR (CI pins the two byte for byte):

```bash
B=./build/examples/examples/har_classifier/train_c_har_classifier
DUMP_PROBLEM=1 $B > har.problem.json
# (stderr) PROBLEM_HASH fnv1a64=26b4a7babc5f10bf
uv run -m odt.planner solve har.problem.json --m 1 --budget 32768
# # problem fnv1a64=26b4a7babc5f10bf
# REMAT_PLAN=retain:4,6,7,10,12+inplace REMAT_BUDGET_B=32768
REMAT_STORAGE=arena REMAT_PLAN=retain:4,6,7,10,12+inplace REMAT_BUDGET_B=32768 DRY_PLAN=1 $B
REMAT_STORAGE=arena REMAT_PLAN=retain:3,7 REMAT_BUDGET_B=32767 $B
# (stderr, exit 1, before any training) ERROR: remat arena 32768 B exceeds REMAT_BUDGET_B=32767 B
```

A plan is a list of positions: it fits the model it was made for, and the hash
comment shows which model that was. `uv run -m odt.planner frontier har.problem.json
--m 1` prints every budget at which the best plan changes; a budget below the
smallest fits no plan. `uv run
examples/_shared/remat_frontier.py --example har_classifier --out har_frontier.csv`
writes that frontier as a CSV whose every row C measured, and `uv run
examples/_shared/remat_conformance.py --work <a new directory> --jobs 8` trains every
frontier plan of HAR and mnist_cnn on the first 512 samples of each split and compares
it with STORE_ALL (a local check). In an
environment that does not install the project, prefix the planner command with
`PYTHONPATH=python`.

### Build with memory profiling

Memory instrumentation is compiled in only under the `examples_memprofile` preset
(`-DODT_MEM_PROFILE`); the plain `examples` preset (the CI bit-parity build) is
byte-identical bare calloc/free.

```bash
cmake --preset examples_memprofile
cmake --build --preset examples_memprofile --target \
    train_c_har_classifier train_c_har_classifier_sym train_c_har_classifier_adamw \
    train_c_har_classifier_finetune train_c_har_classifier_bfp
```

These five binaries are memory-instrumented (the CI `c-stack-watermark` job builds and
runs all five); `train_c_continual` links the instrumentation library but records no
memory block. All five are env-configured: `SEED`, `LR`, `MOMENTUM`, `LOG_PATH`, `EPOCHS`
(`STAGE1_EPOCHS`/`STAGE2_EPOCHS` for the finetune binary)
(+ the float binary's `BATCH_SIZE`/`LR_SCHEDULE`/`BS_SCHEDULE`/`BS_LR_COMPENSATION`/`GAMMA`/
`STEP_SIZE`/`MAX_BATCH_SIZE`/`RESHUFFLE`, see above; + `SYM_BITS`, `SYM_ROUNDING`, `SYM_WIRES`, `SYM_BWD`, `LR_SCHEDULE`, `LR_MIN`, `GROUP_MODE`,
`GROUP_SIZE`, `WEIGHT_DTYPE`, `ODTS_ROUNDTRIP` for the SYM binary; the `BFP_*` knobs
for the BFP binary, see above; the AdamW binary ignores `MOMENTUM`). Each writes an extended RunLog JSON whose `memory` block
carries per-category analytic bytes, instrumented heap/stack/RSS peaks, and the **reconciliation
gap** (`heap_peak − mcu_total`, ≈ the host-resident dataset the MCU would
stream — recorded, never massaged).

`examples_memprofile` builds at `-O0`, pinned by the `host` preset (empty `CMAKE_BUILD_TYPE`).
`examples_release_memprofile` is the same with `CMAKE_BUILD_TYPE=Release`, which also
defines `NDEBUG`. To optimize without `NDEBUG`, configure with
`cmake --preset examples_memprofile -DCMAKE_C_FLAGS="-O2 -ffp-contract=fast"`:
`-DCMAKE_C_FLAGS` replaces rather than extends the `host` preset's flags, so
`-ffp-contract=fast` must be repeated or the build drops the CI/unit-test numerics
contract.

### Offline sweep

```bash
# run_matrix.py trains the configs of its CONFIGS dict over seeds (offline, not in CI).
# --configs/--seeds/--epochs pick a subset; --jobs and --resume apply.
uv run examples/har_classifier/run_matrix.py                 # every config
uv run examples/har_classifier/run_matrix.py --configs float sym8 --seeds 1 2 --epochs 2  # smoke
```

The training loop streams the macro-batch one sample at a time (**micro-batch B=1**;
gradients accumulate at the optimizer), so the concurrent activation peak is *one
sample's* worth, not the batch's. `mcu_total_b` sums the **heap** categories only; the
training-step **stack** high-water (`stack_peak_b`) is reported separately
(`check_stack_watermark.py`). `mcu_total_b` includes the backward-only on-device state:
the persistent MaxPool argmax buffers (`pool_backward_b`) and the transient dx ping-pong
peak (`dx_peak_b`).

Sweep logs (`logs/`) are gitignored like every other example's results —
regenerate them locally.
