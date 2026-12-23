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
| `TCR_SAME_START` | unset | C only: a directory written by `train_pytorch.py --export-init`; runs the same-start mode below instead of training |
| `TCR_SAME_START_STEPS` | 100 | C only, with `TCR_SAME_START`: steps to train (1 to 100); writes the losses, the state after the last step and the first 200 validation probabilities |
| `TCR_SAME_START_TRACE` | 0 | C only, with `TCR_SAME_START` and `TCR_SAME_START_STEPS=1`: 1 runs the step through `tracedGrads` and also writes every ReLU's forward output to `<TCR_OUT>/relu/<node>.<name>.npy` |
| `TCR_SPECAUG` | unset | a directory holding `masks_seed<TCR_SEED>.npy`: SpecAugment on the training samples (below). A missing file, or one of another split size or with fewer epochs than the run, stops the program before training |
| `TCR_INPUT_LEN`, `TCR_NUM_CLASSES` | unset | C only: T and the class count for `DUMP_PROBLEM` / `DRY_PLAN` without data (below). A run that loads data exits if one is set and differs: `ERROR: TCR_INPUT_LEN=99 does not match the data (98)` |
| `TCR_DUMP_STATE` | unset | C only, paper run: after training, write the state (parameters, SGD momentum, BN running statistics) to `<dir>/state/` and the eval probabilities of the first 200 validation samples to `<dir>/val_probs.npy`, the same-start mode's layout, so two runs compare byte by byte |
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

- No background-noise mixing or time-shift augmentation. The SpecAugment option (below) is not in
  the paper either; it is the KWT recipe's augmentation.
- No early stopping: final-epoch accuracy. The paper reports the best-validation checkpoint,
  averaged over 15 runs.
- Silence is synthetic low-amplitude noise; Google's version crops the background-noise files.
  The unknown sampling rate may differ.
- Speech Commands v0.02 (the paper does not name a version).
- The LR schedule is mapped to whole epochs (table above), so the iteration budget is ~30k, not
  exactly 30k.

Library note (not used here): with optimizer groups, ODT scales a cosine schedule's `etaMin`
by the group's LR multiplier too; torch does not. This example uses `STEP_LR` only.

## BatchNorm and the micro-batch

ODT's BatchNorm1d takes batch statistics over the micro-batch it is given; PyTorch takes them over
the whole batch. So C and PyTorch compute the same statistics only at micro-batch = batch = 100. A
smaller micro-batch (4 is the Pico-sized memory setting) takes BN statistics over fewer samples. It
also shortens the running-statistics horizon: BN updates its running average once per micro-batch,
so at micro-batch 4 it updates 25 times per optimizer step instead of once.

## Same-start mode

`train_pytorch.py --export-init DIR` writes the twin's initial weights and BN buffers in C node
order; with `TCR_SAME_START=DIR` the C program loads them and trains the first
`TCR_SAME_START_STEPS` steps of epoch 0 in the keyed sample order (`examples/_shared/keyed_sampler.py`
mirrors C's shuffle) with Dropout off, at micro-batch = batch = 100 so the BN batch statistics cover
the same rows as the twin's. It writes the step losses (`step_losses.npy`), the training state after
the last step (`state/`: parameters, SGD momentum, BN running statistics) and the eval
probabilities of the first 200 validation samples (`val_probs.npy`) to `TCR_OUT`. The twin's side
of the same start is `same_start_model` / `same_start_train` in `train_pytorch.py`.

With `TCR_SAME_START_TRACE=1` (one step only) the step runs through `tracedGrads` and also writes
every ReLU's forward output; its other outputs are bit-equal to an untraced run's.

## SpecAugment

With `TCR_SPECAUG=<dir>`, both sides mask every training sample with the shared mask stream of
`examples/_shared/spec_augment.py` (format, draws and the two deviations from the KWT reference:
`examples/_shared/DETERMINISM.md`, "SpecAugment masks"). Per sample and epoch: 2 time masks of
0–24 frames and 2 frequency masks of 0–6 MFCC coefficients, set to +0.0. The row is picked by
sample id, so it follows the sample through the keyed shuffle. The input layout is the
reference's: the stream's time axis is the frames (TC-ResNet8's length), its frequency axis the
40 coefficients (the channels). Validation and test samples are never masked.

- C: `getTrainSample` returns a masked copy from a ring of 100 slots (one macro batch); the epoch
  callback loads the next epoch's rows. The rows and the ring count as training heap, so a memory
  run with the knob reports them.
- Twin: the loader carries each sample's id, and `apply_masks` masks the batch before the step.
- A mask file is 320 epochs long (the KWT run's length); a TC-ResNet8 run reads its first 81.

**The fill is not neutral on this data.** The reference masks after its feature normalizer, so
+0.0 is the mean there. `prepare_data.py` does not normalize, so +0.0 is not the mean of the MFCC
coefficients (coefficient 0 least of all), and a time mask moves them away from their mean instead
of to it. Both sides do the same; a normalized input would be a separate change of the data setup.

The same-start mode masks too when `TCR_SPECAUG` is set (epoch 0's rows; the eval rows stay
unmasked).

## Builds

The `examples` preset has no optimisation (-O0) and is far too slow for training runs. Training
runs use two optimized builds of the same toolchain:

```
cmake --preset examples_release            && cmake --build --preset examples_release --target train_c_kws_tcresnet8
cmake --preset examples_release_memprofile && cmake --build --preset examples_release_memprofile --target train_c_kws_tcresnet8
```

`examples_release` is `examples` with `CMAKE_BUILD_TYPE=Release` (training and timing);
`examples_release_memprofile` adds `ODT_MEM_PROFILE` (memory runs). The optimized build rounds differently from an -O0 build (most likely
multiply-add contraction: every host preset sets `-ffp-contract=fast`), so the same seed gives
losses that agree early and drift apart over training; compare runs of one build only.
