# kws_tcresnet8 — TC-ResNet8 keyword spotting, C and a PyTorch twin

TC-ResNet8 (Choi et al., "Temporal Convolution for Real-time Keyword Spotting on Mobile
Devices", 2019) trained on Speech Commands with ODT's FLOAT32 graph training, next to a PyTorch
twin. It is a residual 1D CNN: MFCC coefficients are the channels, time is the length.

```
stem:   Conv1d(40→16, k3, SAME, no bias) → BN → ReLU
block ×3 (c_out = 24, 32, 48):
  main:     Conv1d(k9, s2, SAME) → BN → ReLU → Conv1d(k9, s1, SAME) → BN
  shortcut: Conv1d(k1, s2) → BN → ReLU
  out:      Add → ReLU
head:   AdaptiveAvgPool1d(1) → Flatten → Dropout(0.5) → Linear(48→classes, no bias) → Softmax
```

`SAME` is TF-SAME (the odd pad goes on the right); the twin pads explicitly with the same rule,
because PyTorch's `padding='same'` rejects stride 2.

| file | what |
|---|---|
| `train_c.c` | the C program (target `train_c_kws_tcresnet8`); one binary for every run |
| `train_pytorch.py` | the PyTorch twin, written from the paper and the reference code |
| `same_start.py` | the same-start check (below) |
| `run_sweep.py` | the 10-seed sweep runner |
| `compare.py` | the C-vs-PyTorch comparison, loss curves and memory table |

## Data

Two setups, both written by `examples/kws_mfcc/prepare_data.py` (Speech Commands v0.02,
downloaded once into `examples/_shared/data/speech_commands/`):

| | setup | classes | input | command |
|---|---|---|---|---|
| A | the paper's | 12: yes, no, up, down, left, right, on, off, stop, go, silence, unknown | 40 MFCC, 30 ms window, 10 ms hop, no centre padding: [40, 98] | `KWS_CLASSES=12 uv run examples/kws_mfcc/prepare_data.py` → `examples/kws_mfcc/data/12class_paper/` |
| B | kws_mfcc's | 6: yes, no, up, down, silence, unknown | [40, 32] (hop 512) | `uv run examples/kws_mfcc/prepare_data.py` → `examples/kws_mfcc/data/6class/` |

The C program reads T and the class count from the `.npy` files, so one binary serves both
(`DUMP_PROBLEM` and `DRY_PLAN` can take them from `TCR_INPUT_LEN` / `TCR_NUM_CLASSES` instead).

## Knobs (environment variables, the same on both sides)

| variable | default | meaning |
|---|---|---|
| `KWS_DATA_DIR` | required | a directory with `{train,val,test}_{x,y}.npy` |
| `TCR_WIDTH` | `full` | `full`: stem 16, blocks 24/32/48 (65,168 parameters on A; paper: 66K). `half`: every channel count halved (17,080 on A) — an ODT variant for the Pico, not in the paper |
| `TCR_SEED` | 42 | initialisation, Dropout masks and sample order |
| `TCR_MICROBATCH` | 100 | rows per forward/backward call (must divide the batch of 100); BN statistics are taken over the micro-batch |
| `TCR_EPOCHS` | paper count | override the epoch count (the LR schedule keeps the paper's step size) |
| `TCR_OUT` | `examples/kws_tcresnet8/logs` | where `c.json` / `pytorch.json` go (schema: `examples/_shared/log_schema.py`) |
| `TCR_SAME_START` | unset | C only: load the twin's exported initial state; used by `same_start.py` |
| `TCR_SAME_START_STEPS` | 100 | C only, with `TCR_SAME_START`: steps to train (1 to 100); writes the losses, the state after the last step and the first 200 validation probabilities |
| `TCR_SAME_START_TRACE` | 0 | C only, with `TCR_SAME_START` and `TCR_SAME_START_STEPS=1`: 1 runs the step through `tracedGrads` and also writes every ReLU's forward output to `<TCR_OUT>/relu/<node>.<name>.npy` |
| `TCR_SPECAUG` | unset | a directory holding `masks_seed<TCR_SEED>.npy`: SpecAugment on the training samples (below). A missing file, or one of another split size or with fewer epochs than the run, stops the program before training |
| `TCR_INPUT_LEN`, `TCR_NUM_CLASSES` | unset | C only: T and the class count for `DUMP_PROBLEM` / `DRY_PLAN` without data (below). A run that loads data exits if one is set and differs: `ERROR: TCR_INPUT_LEN=99 does not match the data (98)` |
| `TCR_DUMP_STATE` | unset | C only, paper run: after training, write the state (parameters, SGD momentum, BN running statistics) to `<dir>/state/` and the eval probabilities of the first 200 validation samples to `<dir>/val_probs.npy`, the same-start check's layout, so two runs compare byte by byte |
| `REMAT_STORAGE`, `REMAT_PLAN`, `REMAT_BUDGET_B`, `DRY_PLAN`, `DUMP_PROBLEM` | unset | C only: the training call's memory scheme (`examples/_shared/remat_select.h`); not with `TCR_SAME_START` |

## Recompute plans (remat)

The `REMAT_*` variables pick how the training call stores activations, as in the other examples
(`examples/_shared/remat_select.h`). The scheduler is keyed to the micro-batch: it is built for
`[TCR_MICROBATCH, 40, T]`. A recompute plan on this model keeps every activation that a node other
than the next one reads (each block's input, which feeds both branches, and the main branch's
last BatchNorm output, which the Add reads) and every BatchNorm output (its training forward
updates the running statistics, so it never runs twice). `retain:sqrt` and `retain:speed` add both
on their own; an explicit `retain:<list>` that drops one stops at start-up with the reason.

`DUMP_PROBLEM` and `DRY_PLAN` need no data when `TCR_INPUT_LEN` and `TCR_NUM_CLASSES` are both
set (setup A: 98 and 12; setup B: 32 and 6); with neither set they read T and the classes from
`KWS_DATA_DIR`, and with only one set the program exits naming the other. Both print only the
problem (its hash line on stderr) or the plan, and nothing else. The problem is written at batch 1,
so `DUMP_PROBLEM` needs `TCR_MICROBATCH=1`:

```
TCR_INPUT_LEN=98 TCR_NUM_CLASSES=12 TCR_MICROBATCH=1 DUMP_PROBLEM=1 \
    build/examples/examples/kws_tcresnet8/train_c_kws_tcresnet8 > tcr.json
TCR_INPUT_LEN=98 TCR_NUM_CLASSES=12 TCR_MICROBATCH=1 REMAT_STORAGE=arena REMAT_PLAN=retain:sqrt \
    DRY_PLAN=1 build/examples/examples/kws_tcresnet8/train_c_kws_tcresnet8
```

## Recipe

SGD, momentum 0.9, batch 100, LR 0.1, `STEP_LR` γ = 0.1. Weight decay 1e-3 on the conv and linear
weights only: two optimizer groups, the BN group without decay. Xavier-uniform init on both sides,
each from its own RNG. BN momentum 0.003 (TF decay 0.997), eps 1e-3. Dropout 0.5.

The paper drops the LR at 10k and 20k iterations and stops at 30k. Here the step size is the
whole number of epochs closest to 10k iterations (`round(10000 / iterations-per-epoch)`, round
half up), and training runs 3 step sizes:

| data | train samples | iterations/epoch | LR 0.1 | LR 0.01 | LR 0.001 | epochs |
|---|---|---|---|---|---|---|
| A | 36,923 | 369 | epochs 0–26 | 27–53 | 54–80 | 81 (29,889 iterations) |
| B | 18,660 | 186 | epochs 0–53 | 54–107 | 108–161 | 162 (30,132 iterations) |

## Deviations from the paper

Any accuracy from this example is quoted with these:

- No background-noise mixing or time-shift augmentation. The SpecAugment arm (below) is not in
  the paper either; it is the KWT recipe's augmentation, run here as an extra arm.
- No early stopping: final-epoch accuracy. The paper reports the best-validation checkpoint,
  averaged over 15 runs; here it is mean ± std over 10 seeds.
- Silence is synthetic low-amplitude noise; Google's version crops the background-noise files.
  The unknown sampling rate may differ.
- Speech Commands v0.02 (the paper does not name a version).
- The LR schedule is mapped to whole epochs (table above), so the iteration budget is ~30k, not
  exactly 30k.

Library note (not used here): with optimizer groups, ODT scales a cosine schedule's `etaMin`
by the group's LR multiplier too; torch does not. This example uses `STEP_LR` only.

## BatchNorm and the micro-batch

ODT's BatchNorm1d takes batch statistics over the micro-batch it is given; PyTorch takes them over
the whole batch. So the C-vs-PyTorch comparison runs at micro-batch = batch = 100. Micro-batch 4 is
the Pico-sized memory setting; its accuracy runs show what small-batch BN statistics cost. It also
shortens the running-statistics horizon: BN updates its running average once per micro-batch, so at
micro-batch 4 it updates 25 times per optimizer step instead of once.

## Same-start check

`same_start.py` exports the twin's initial weights and BN buffers, the C program loads them, and
both train the first steps of epoch 0 in the same sample order (`examples/_shared/keyed_sampler.py`
mirrors C's shuffle) with Dropout off. The results go to
`logs/same_start_<data>_<width>/same_start.json`.

```
uv run examples/kws_tcresnet8/same_start.py --data A --width full [--c-binary PATH]
```

It exits 0 only when all five checks pass:

1. **Step-1 loss:** C within a relative 1e-4 of PyTorch float32.
2. **State after one update:** parameters, SGD momentum, BN running mean and running variance,
   each compared with a float64 run of the twin (t64). Per kind, d(X) = max over tensors of
   max|X − t64| / max|t64|; C passes if d(C) ≤ 10 × max(d(t32), 1e-6). The 1e-6 floor (about
   8 float32 ulp) keeps the bound above one ulp when PyTorch float32 sits next to float64.
   Both twins (t32 and t64) take **C's ReLU decisions** in their backward: a ReLU passes the
   gradient exactly where C's ReLU output is > 0 (C's backward zeroes it where the input is ≤ 0,
   as PyTorch's does), while the forward values stay the twin's own. A ReLU input within float32
   noise of 0 can then no longer fail the check by rounding to the other side in one
   implementation. BN running buffers get no exemption.
3. **ReLU decisions:** where C decides an element differently from the plain float64 twin, that
   twin's pre-activation is at most 1e-5 in magnitude. Each run prints the disputed elements per
   layer (count and largest |pre|). The limit was fixed before any run with this rule; the tie
   traced under masks below was 1.93e-6.
4. **Traced = untraced:** C writes its decisions from a separate run through `tracedGrads`
   (`TCR_SAME_START_TRACE=1`). Its state, step loss and eval output must be bit-equal to the
   untraced run's, which is the path training takes and the one checks 1, 2 and 5 read.
5. **Eval argmax:** after that update, C and PyTorch float32 agree on ≥ 199 of the first 200
   validation samples (running BN statistics, no Dropout).

Checks 1 and 5 compare with the plain twin. Check 2 against the plain twins is printed for
information only. The rule's form is the same as before: the kinds, the distance, the factor 10
and the 1e-6 floor.

The 100-step loss curve is printed and saved, with the first step where the two sides differ by
more than 1e-4, but it never fails the check. Any two float32 implementations part within a few
steps: a ReLU input near zero rounds to the other side, and LR 0.1 with momentum amplifies it.
PyTorch float32 parts from its own float64 run at step 3 on A full. C parts earlier than PyTorch
float32 mainly because its BatchNorm summed batch × time in one float32 accumulator; with the
pairwise sums C now uses, it parts at step 3–8 on the six runs below. The training-level C-vs-PyTorch test is the 10-seed comparison in `compare.py`.

Measured (seed 42, `examples` preset), with the earlier rule (plain twins, checks 1, 2 and 5):

| check | A full | B half |
|---|---|---|
| 1. step-1 loss, relative | 8.9e-8 | 2.2e-7 |
| 2. param: d(C) / bound | 3.5e-3 / 1.7e-2 | 3.0e-6 / 1.0e-5 |
| 2. momentum: d(C) / bound | 3.5e-3 / 8.4e-2 | 4.9e-6 / 2.9e-5 |
| 2. running mean: d(C) / bound | 5.1e-6 / 1.0e-5 | 1.5e-6 / 1.0e-5 |
| 2. running var: d(C) / bound | 1.2e-6 / 1.0e-5 | 6.4e-7 / 1.0e-5 |
| 3. eval argmax agreement | 200/200 | 200/200 |
| curve: first step above 1e-4 (information) | 3 | 4 |

Both pass. On A full, ReLU ties already flip inside step 1 on both sides, so d(t32) is large
there too (param 1.7e-3, momentum 8.4e-3). The tightest margin is A full's running mean at half
its floored bound.

## SpecAugment arm

With `TCR_SPECAUG=<dir>`, both sides mask every training sample with the shared mask stream of
`examples/_shared/spec_augment.py` (format, draws and the two deviations from the KWT reference:
`examples/_shared/DETERMINISM.md`, "SpecAugment masks"). Per sample and epoch: 2 time masks of
0–24 frames and 2 frequency masks of 0–6 MFCC coefficients, set to +0.0. The row is picked by
sample id, so it follows the sample through the keyed shuffle. The input layout is the
reference's: the stream's time axis is the frames (TC-ResNet8's length), its frequency axis the
40 coefficients (the channels). Validation and test samples are never masked.

- C: `getTrainSample` returns a masked copy from a ring of 100 slots (one macro batch); the epoch
  callback loads the next epoch's rows. The rows (1.2 MB) and the ring (1.6 MB on data A) count
  as training heap, so a memory run with the knob reports them.
- Twin: the loader carries each sample's id, and `apply_masks` masks the batch before the step.
- The files are 320 epochs long (the KWT run's length); a TC-ResNet8 run reads its first 81. They
  exist for data A only, seeds 0–9.

**The fill is not neutral on this data.** The reference masks after its feature normalizer, so
+0.0 is the mean there. `prepare_data.py` does not normalize: on data A, MFCC coefficient 0 has
mean −161.6 and std 106.5 (first 3,000 training samples), coefficient 1 mean 16.2, std 42.9. A
time mask therefore sets coefficient 0 about 1.5 std above its mean instead of to it. The arm keeps
this as it is (both sides alike); a normalized input would be a separate change of the data setup.

`uv run examples/kws_tcresnet8/same_start.py --data A --width full --seed 0 --specaug
examples/kws_mfcc/data/12class_paper` runs the same-start check with masks on both sides (epoch 0's
rows; the eval rows stay unmasked); its results go to `logs/same_start_A_full_specaug/`.

Measured with commit f662d71a (`feat(examples): TC-ResNet8 SpecAugment arm`; A full, `examples`
preset, gcc 15.2 on Linux x86-64). d(C) / bound per kind, FAIL marked:

| seed | arm | step-1 rel | param | momentum | running mean | running var | eval |
|---|---|---|---|---|---|---|---|
| 0 | unmasked | 0 | 1.24e-5 / 1.46e-5 | 1.24e-5 / 1.83e-5 | 2.95e-6 / 1e-5 | 2.40e-6 / 1e-5 | 200/200 |
| 0 | masked | 0 | 5.43e-3 / 1.24e-5 FAIL | 6.38e-3 / 4.16e-5 FAIL | 6.66e-6 / 1e-5 | 1.30e-5 / 1e-5 FAIL | 200/200 |
| 1 | unmasked | 7.9e-8 | 1.03e-2 / 1.31e-5 FAIL | 1.28e-2 / 5.24e-5 FAIL | 2.91e-6 / 1e-5 | 3.40e-6 / 1e-5 | 200/200 |
| 1 | masked | 3.1e-7 | 1.91e-2 / 1.00e-5 FAIL | 2.64e-2 / 3.75e-5 FAIL | 1.05e-5 / 1e-5 FAIL | 6.28e-6 / 1e-5 | 200/200 |
| 2 | unmasked | 8.1e-8 | 1.53e-5 / 1.00e-5 FAIL | 1.52e-5 / 3.38e-5 | 4.42e-6 / 1e-5 | 1.44e-6 / 1e-5 | 200/200 |
| 2 | masked | 8.4e-8 | 7.39e-3 / 1.93e-5 FAIL | 1.18e-2 / 5.53e-5 FAIL | 1.68e-5 / 1e-5 FAIL | 1.20e-5 / 1e-5 FAIL | 200/200 |

The unmasked path is unchanged by the arm (seed 0 is bit-identical to a run before it); seeds 1
and 2 fail the rule there too, so the state rule passes only for some seeds with
or without masks. With masks, both sides see the same inputs (seed 0's step-1 losses are
bit-equal; C ignoring the knob gives 3.7e-2 and 3/200).

Seed 0 masked, traced: the parameter and momentum failure is one ReLU tie. Block 3's `relu_a` has
an input of -1.93e-6 in the float64 twin (sample 18, channel 32) that C rounds to the other side.
The twin's gradient there is -1.379e-5, and C − float64 of that channel's BN shift is
+1.377e-6 = −LR × gradient; every other channel of it agrees to 5e-9. The error then flows into
everything below block 3, which the rule normalises by tensors that are still close to 0 after
one step. It is the same mechanism as the seed-42 note above, only on C's side alone. The running
statistics misses (1.05–1.7 × the 1e-5 floor, masked only) are forward float32 statistics before
any ReLU and are not explained by this. The next section explains them.

## Same-start with C's ReLU decisions

The BN experiment and the first 6-run table below were measured while C's BN, Reduce, LN, GN and
bias-gradient sums still ran through one float32 accumulator. C's float32 sums are now pairwise;
the rerun after that change is the last part of this section.

**BN running statistics (masked seed 2, first batch).** For every BN layer, its step-1 input was
replayed three ways: float64; float32 in C's order and formula (one sequential accumulator over
batch, then time; two-pass biased variance; n/(n−1) and the 0.003 update in float32); and PyTorch
float32 (`F.batch_norm`). Each was compared with the float64 replay, normalised as in check 2:

| tensor | C − t64 | C-order float32 − float64 | PyTorch float32 − float64 |
|---|---|---|---|
| stem BN running var (ch 0), twin's float32 input | −1.20e-5 | −1.21e-5 | +7.8e-9 |
| block 1 `bn_short` running mean (ch 20), twin's float32 input | −1.68e-5 | −1.14e-5 | −4.9e-8 |
| the same two, C's own BN inputs (from the trace) | — | 1.20e-5 and 1.06e-5 | — |

On C's own inputs the C-order replay equals C's written running mean and variance bit for bit,
for all 20 BN running tensors. The misses are the rounding of C's single float32 accumulator
over 9,800 (stem) or 4,900 values. They are not a defect of the masked path. PyTorch's CPU BN
sums the same values much more exactly, so d(t32) stays near 1e-7 and the bound sits on the
floor. Masks grew the error and left the scale alone: max|t64| of the two tensors is 7.29 and
1.81e-3 masked against 6.80 and 1.78e-3 unmasked, while C's miss grows from 1.4e-6 and 4.4e-6
to 1.20e-5 and 1.68e-5.

**Prediction, stated before the runs.** With the decisions forced, param and momentum d(C) fall
from up to 2.6e-2 to about 1e-5 on all six runs. Kill criterion: any run with a param or
momentum d(C) above 1e-4 means ties are not the whole cause.

Before pairwise summation, measured with commit 04326a36 (`feat(examples): same-start state check
uses C's ReLU decisions`; A full, `examples` preset, gcc 15.2 on Linux x86-64, fresh build dir). d(C) / bound
per kind (FAIL marked); disputes = elements where C and the plain float64 twin decide
differently, with the largest |t64 pre|:

| seed | arm | param | momentum | running mean | running var | disputes | traced = untraced | eval |
|---|---|---|---|---|---|---|---|---|
| 0 | unmasked | 1.24e-5 / 1.46e-5 | 1.24e-5 / 1.83e-5 | 2.95e-6 / 1e-5 | 2.40e-6 / 1e-5 | 0 | yes | 200/200 |
| 0 | masked | 2.07e-5 / 1.00e-5 FAIL | 4.09e-5 / 4.36e-5 | 6.66e-6 / 1e-5 | 1.30e-5 / 1e-5 FAIL | 6, 1.15e-5 FAIL | yes | 200/200 |
| 1 | unmasked | 2.09e-5 / 1.44e-5 FAIL | 2.09e-5 / 3.25e-5 | 2.91e-6 / 1e-5 | 3.40e-6 / 1e-5 | 3, 1.29e-6 | yes | 200/200 |
| 1 | masked | 2.64e-5 / 1.00e-5 FAIL | 3.22e-5 / 3.49e-5 | 1.05e-5 / 1e-5 FAIL | 6.28e-6 / 1e-5 | 6, 1.97e-5 FAIL | yes | 200/200 |
| 2 | unmasked | 1.53e-5 / 1.00e-5 FAIL | 1.52e-5 / 3.38e-5 | 4.42e-6 / 1e-5 | 1.44e-6 / 1e-5 | 0 | yes | 200/200 |
| 2 | masked | 2.87e-5 / 1.19e-5 FAIL | 4.75e-5 / 9.72e-5 | 1.68e-5 / 1e-5 FAIL | 1.20e-5 / 1e-5 FAIL | 3, 1.01e-5 FAIL | yes | 200/200 |

Step-1 loss passes everywhere (relative error ≤ 3.1e-7). Only seed 0 unmasked passes as a whole.

- The prediction holds. Param d(C) falls from 5.4e-3, 1.0e-2, 1.9e-2 and 7.4e-3 to
  1.2e-5–2.9e-5, and momentum from up to 2.6e-2 to 1.2e-5–4.8e-5. No run comes near the 1e-4
  kill line, so ties were the whole cause of the large misses.
- **What is left are floor misses of 1.05–2.6×.**
  - Param misses 1.45–2.64× (the masked runs 2.07–2.64×), with a bound of 10 × the 1e-6 floor
    or a little above. Unmasked seed 2 has no disputed element behind its miss. Nothing here
    traces the cause of the param misses; the BN experiment above covers only the running
    statistics.
  - The masked running statistics miss 1.05–1.68×. That is the accumulator rounding above.
- **The decision limit fails on all three masked runs.** The masked runs have 15 disputed
  elements, from |pre| 2.6e-7 up. These layers hold one above 1e-5 (the report keeps each
  layer's largest only):
  - seed 0: block 1 `relu_out` (1.08e-5) and block 2 `relu_short` (1.15e-5);
  - seed 1: block 2 `relu_short` (1.31e-5) and block 3 `relu_a` (1.97e-5);
  - seed 2: block 3 `relu_out` (1.01e-5).

  None is far from 0 against O(1) activations. Their source is not traced per element; the
  BN-statistics rounding above shifts normalised activations by about that much.
- The candidate fixes were pairwise summation in C's reductions, or a floor derived from the sum
  length. Pairwise summation was chosen; the factor, the floor and the 1e-5 limit stayed as
  they are.

**Mutations before pairwise summation (seed 0 unmasked, each a temporary change to C, reverted;
d(C) / bound):**

| break | param | momentum | running mean | running var | verdict |
|---|---|---|---|---|---|
| none | 1.24e-5 / 1.46e-5 | 1.24e-5 / 1.83e-5 | 2.95e-6 / 1e-5 | 2.40e-6 / 1e-5 | PASS |
| (i) weight decay also on the BN group | 9.99e-5 / 1.46e-5 (6.9×) | 5.25e-2 / 1.83e-5 (2872×) | pass | pass | FAIL |
| (ii) no weight decay on conv/fc | 1.00e-4 / 1.46e-5 (6.9×) | 1.10e-2 / 1.83e-5 (603×) | pass | pass | FAIL |
| (iii) running variance without n/(n−1) | pass | pass | pass | 8.51e-5 / 1e-5 (8.5×) | FAIL |
| (iv) BN group at 2× LR | 1.00 / 1.46e-5 (68722×) | pass | pass | pass | FAIL |

All four turn check 2 red. Mutation (iii) is caught by the stem BN alone: its batch variance is
in the thousands. For a BN whose running variance stays near 1, the factor moves the buffer
by 0.003/(n − 1) ≈ 6e-7, which is below the floor. A missing unbias factor would therefore go
unseen in a model without such a layer. Mutation (iv) shows only in param: after one step the
momentum buffer holds the gradient, whatever the LR.

### After pairwise summation

**Prediction, stated before the rerun.** With pairwise sums, BN running mean, running variance and
param d(C) fall below the bound on all six runs, and the largest disputed |t64 pre| stays near
1e-5 or below. Kill criterion: any run that still misses; the floor, factor and limit stay as they
are either way.

Measured with commit f59ea20d (the same check commit, now on top of the pairwise sums; A full,
`examples` preset with no build type, gcc 15.2 on Linux x86-64, fresh build dir). d(C) / bound per
kind:

| seed | arm | param | momentum | running mean | running var | disputes | traced = untraced | eval |
|---|---|---|---|---|---|---|---|---|
| 0 | unmasked | 8.92e-7 / 1.46e-5 | 2.41e-6 / 1.83e-5 | 1.33e-7 / 1e-5 | 8.53e-8 / 1e-5 | 0 | yes | 200/200 |
| 0 | masked | 1.13e-6 / 1.03e-5 | 6.13e-6 / 4.36e-5 | 1.19e-7 / 1e-5 | 6.34e-8 / 1e-5 | 2, 1.93e-6 | yes | 200/200 |
| 1 | unmasked | 1.66e-6 / 1.31e-5 | 3.85e-6 / 5.24e-5 | 1.77e-7 / 1e-5 | 7.45e-8 / 1e-5 | 0 | yes | 200/200 |
| 1 | masked | 1.62e-6 / 1.00e-5 | 7.64e-6 / 2.66e-5 | 1.35e-7 / 1e-5 | 9.81e-8 / 1e-5 | 1, 7.56e-7 | yes | 200/200 |
| 2 | unmasked | 8.30e-7 / 1.00e-5 | 6.00e-6 / 3.38e-5 | 1.38e-7 / 1e-5 | 1.02e-7 / 1e-5 | 0 | yes | 200/200 |
| 2 | masked | 1.12e-6 / 1.93e-5 | 8.38e-6 / 5.53e-5 | 1.20e-7 / 1e-5 | 8.03e-8 / 1e-5 | 0 | yes | 200/200 |

All six pass every check. Step-1 loss is within a relative 3.2e-7. Largest d(C) / bound per kind,
before and after:

| | param | momentum | running mean | running var | largest disputed \|pre\| | runs passing |
|---|---|---|---|---|---|---|
| before (commit 04326a36) | 2.64 | 0.94 | 1.68 | 1.30 | 1.97e-5 | 1 of 6 |
| after (commit f59ea20d) | 0.16 | 0.29 | 0.018 | 0.010 | 1.93e-6 | 6 of 6 |

- The prediction holds. The single float32 accumulator was the cause of the running-statistics
  misses, and pairwise summation fixed it: C's running buffers now sit at about the d(t32) level
  (1e-7) instead of above the floor.
- The param misses, untraced above, closed as well: param d(C) fell from 1.2e-5–2.9e-5 to
  8.3e-7–1.7e-6. Pairwise summation also covers the BN and bias gradients, which is the likely
  path; it was not traced per tensor.
- The disputed ReLU elements fell from 15 on the masked runs to 3, and every one above 1e-5 is
  gone. That supports the reading above that BN rounding moved them. What is left is the traced
  tie of the SpecAugment section (1.93e-6, block 3 `relu_a`) and two below 1e-6.
- The curve still parts within a few steps (first step above 1e-4: 3 to 8), as ties make it do.

**Mutations after pairwise summation (seed 0 unmasked, commit f59ea20d, same breaks; d(C) /
bound):**

| break | param | momentum | running mean | running var | verdict |
|---|---|---|---|---|---|
| none | 8.92e-7 / 1.46e-5 (0.06×) | 2.41e-6 / 1.83e-5 (0.13×) | 1.33e-7 / 1e-5 | 8.53e-8 / 1e-5 | PASS |
| (i) weight decay also on the BN group | 9.99e-5 / 1.46e-5 (6.9×) | 5.25e-2 / 1.83e-5 (2871×) | pass | pass | FAIL |
| (ii) no weight decay on conv/fc | 1.00e-4 / 1.46e-5 (6.9×) | 1.10e-2 / 1.83e-5 (603×) | pass | pass | FAIL |
| (iii) running variance without n/(n−1) | pass | pass | pass | 8.44e-5 / 1e-5 (8.4×) | FAIL |
| (iv) BN group at 2× LR | 1.00 / 1.46e-5 (68721×) | pass | pass | pass | FAIL |

All four still turn check 2 red, by about the same factors. The unbroken run now sits at 0.06× of
the param bound instead of 0.85×, so the weakest param break ((i) and (ii), 6.9×) is now about
110× above it instead of about 8×. The blind spot of (iii) is unchanged: the 6e-7 shift of a running
variance near 1 is still below the 1e-5 floor.

**What the check still does not cover:**
- the momentum factor 0.9 (one step has no momentum history);
- the LR schedule (one step at the base LR);
- Dropout (off on both sides);
- micro-batches smaller than 100 (BN batch statistics over the full batch only).

## Builds

The `examples` preset has no optimisation (-O0) and is far too slow for training runs (A, full
width: about 10 minutes per epoch). The sweep uses two optimized builds of the same toolchain:

```
cmake --preset examples_release            && cmake --build --preset examples_release --target train_c_kws_tcresnet8
cmake --preset examples_release_memprofile && cmake --build --preset examples_release_memprofile --target train_c_kws_tcresnet8
```

`examples_release` is `examples` with `CMAKE_BUILD_TYPE=Release` (training and timing);
`examples_release_memprofile` adds `ODT_MEM_PROFILE` (memory runs). `run_sweep.py` configures
and builds both itself. The optimized build rounds differently from an -O0 build (most likely
multiply-add contraction: every host preset sets `-ffp-contract=fast`), so the same seed gives
losses that agree early and drift apart over training; compare runs of one build only.

## Sweep and comparison

```
uv run examples/kws_tcresnet8/run_sweep.py --time-one      # 2 epochs per configuration and arm, solo; projects the sweep
uv run examples/kws_tcresnet8/run_sweep.py --dry-run       # list what would run
uv run examples/kws_tcresnet8/run_sweep.py --jobs 6 [--only 'A_full_*,*mem*']
uv run examples/kws_tcresnet8/compare.py
```

The sweep is data {A, B} × width {full, half} × seeds 0–9 for three arms — C at micro-batch 100,
PyTorch at 100, C at 4 (120 runs) — plus the SpecAugment arm (C at micro-batch 100 on A / full with
`TCR_SPECAUG` = data A's directory, 10 runs) and 8 one-epoch memory runs (each configuration at
micro-batch 100 and 4, `ODT_MEM_PROFILE` build; the heap peak is reached in the first step).
Runs are named `<data>_<width>_<side>_m<micro-batch>_s<seed>`, `A_full_specaug_s<seed>` and
`<data>_<width>_mem_m<micro-batch>` (the names `--only` matches). A run with a complete log is
skipped, so a stopped sweep resumes.

Results land in `logs/sweep/<data>_<width>/<side>_m<mb>/seed<k>/{c,pytorch}.json` (console
output next to it), the SpecAugment arm in `logs/sweep/A_full/c_m100_specaug/seed<k>/`, memory
runs in `logs/sweep/<data>_<width>/mem_m<mb>/`, timing runs in `logs/timing/`, and the plot in
`plots/sweep/loss_curves.png`. `compare.py` does not read the SpecAugment arm.

`compare.py` prints, per configuration, mean ± std of the test accuracy for the three arms and the
hypothesis test: the C and PyTorch means at micro-batch 100 must differ by less than one pooled
standard deviation (exit 1 otherwise). Missing seeds are listed. Diverged seeds are listed per arm
and kept out of the mean, the std and the hypothesis test; a configuration where only one side
diverged fails.

The memory table reports the training memory: the heap peak minus the loaded splits and minus the
train/val loader index arrays (one `size_t` per sample; shown in their own column), i.e.
parameters, gradients, optimizer state, activations and scratch. The table prints its margin to the
Pico 2 (RP2350) SRAM of 520 KiB. The number is the heap only, measured on a 64-bit host: it leaves
out the stack, static data and the firmware, and host pointers and `size_t` are twice the RP2350
width, so a device fit needs headroom beyond a positive margin. The test loader is created after the
peak is read.

## Results

One full sweep on a Linux x86-64 host (Ryzen 9 9950X, gcc 15.2, `examples_release`; the twin on
the CPU with one thread), 10 seeds per arm, final-epoch test accuracy in %:

| config | C m100 | PyTorch m100 | C − Py | pooled std | verdict | C m4 |
|---|---|---|---|---|---|---|
| A / full | 96.01 ± 0.20 | 96.30 ± 0.19 | −0.29 | 0.19 | FAIL | 96.20 ± 0.19 |
| A / half | 94.86 ± 0.21 | 94.92 ± 0.35 | −0.06 | 0.29 | pass | 94.97 ± 0.20 |
| B / full | 95.02 ± 0.36 | 95.29 ± 0.32 | −0.27 | 0.34 | pass | 94.80 ± 0.39 |
| B / half | 93.75 ± 0.39 | 94.06 ± 0.24 | −0.31 | 0.32 | pass | 93.86 ± 0.32 |

The paper reports 96.1 % for TC-ResNet8 on its 12-class setup (data A, full width); C matches it.

**A known small gap.** C sits about 0.3 percentage points below the twin. In the sweep, each side
initializes its weights independently from its own RNG (`run_sweep.py` unsets `TCR_SAME_START`; the
matched-start check is a separate diagnostic). Per seed, C is below PyTorch on 10 of 10 seeds for
A / full and on 8 of 10 for both B configurations, so the gap is systematic, not noise; it is just
large enough to fail the one-pooled-std rule for A / full (1.5 std). The same A / full cell on an
arm64 macOS host gave −0.02, so the gap depends on the platform's rounding. A candidate cause is
BatchNorm's single float32 accumulator over batch × time: at micro-batch 100 it sums 9,800 values
per channel on data A and 3,200 on data B. On data A, C at micro-batch 4 (392 values per sum) is
closer to the twin than C at micro-batch 100; on data B it is not, so this is a hypothesis, not a
finding. The gap is accepted and documented; the summation question is tracked separately.

Training heap (heap peak minus dataset and loader index arrays; stack, static data and firmware not
counted), against the Pico 2's 520 KiB SRAM:

| config | m100 | m4 |
|---|---|---|
| A / full | 12,556 KiB | 1,278 KiB |
| A / half | 6,887 KiB | 509 KiB (+11 KiB margin) |
| B / full | 4,585 KiB | 956 KiB |
| B / half | 2,384 KiB | 327 KiB (+193 KiB margin) |

Only half width at micro-batch 4 has a positive heap margin; for data A the 11 KiB left will not
cover stack and firmware, so only the 6-class half-width model at micro-batch 4 is a plausible fit
on the device.
