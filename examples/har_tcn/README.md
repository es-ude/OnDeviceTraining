# har_tcn — dilated residual TCN on UCI HAR, C trainer and PyTorch twin

A small temporal convolutional network (TCN) after Bai, Kolter, Koltun, "An Empirical Evaluation
of Generic Convolutional and Recurrent Networks for Sequence Modeling", arXiv:1803.01271 (2018),
trained on the UCI HAR windows with ODT's FLOAT32 graph training, next to a PyTorch twin. The
twin is written from the reference code ([locuslab/TCN](https://github.com/locuslab/TCN):
`TCN/tcn.py` `TemporalBlock`, `TCN/mnist_pixel/model.py`), not from the C program. Three
normalization arms are built: none, weight norm (Bai's model) and a global LayerNorm.

```
input [9, 128]   9 IMU channels x 128 samples (2.56 s at 50 Hz), channels x length
level i = 0..4, dilation d = 2^i, k = 3, 32 channels:
  Conv1d(cin -> 32, k3, dilation d, CAUSAL, bias) [-> norm] -> ReLU -> Dropout(p)
  Conv1d(32 -> 32,  k3, dilation d, CAUSAL, bias) [-> norm] -> ReLU -> Dropout(p)
  shortcut: Conv1d(9 -> 32, k1, bias) at level 0, the identity after
  Add -> ReLU
head: LastStep ([32, 128] -> [32], time step 127) -> Linear(32 -> 6) -> Softmax (in the CE loss)
```

ODT's `CAUSAL` padding puts `dilation · (k − 1)` zeros on the left. That equals the reference's
pad-both-sides-then-chomp and the twin's `F.pad(x, (d · (k − 1), 0))` + `conv1d`. The receptive
field of the convolutions is 1 + 2 · (k − 1) · (1 + 2 + 4 + 8 + 16) = **125 samples** of the
128-sample window, so the last time step, the one the head reads, sees almost the whole window.
Bai's sizing rule asks the receptive field to cover the sequence; here it nearly covers it (125
of 128).

| arm | `TCN_NORM` | weight norm on the two k3 convs of each level | layer after each of the 10 k3 convs | trained parameters | ODT layers | causal? receptive field of the last step |
|---|---|---|---|---|---|---|
| N0 plain | `none` | no | none | 29,350 | 44 | yes; 125 samples |
| N1 Bai | `wn` | yes: `w = g · v / ‖v‖` per output channel | none | 29,670 (+ one `g` per output channel, 10 × 32) | 44 | yes; 125 samples |
| N2 gLN | `gln` | no | `GroupNorm(1, 32)` | 29,990 (+ gamma and beta per channel, 10 × 64) | 54 | **no**: the statistics span all 128 samples, in training and in eval |

The gln arm normalizes each `[32, 128]` layer output over all of its values, future samples
included, so it is not a causal TCN; that is fine for classifying finished windows.

Not built yet: an arm with BatchNorm1d (`TCN_NORM=bn` is refused) and 8-bit training
(`TCN_ARM=sym8` and `bfp8` build the 8-bit model for `DRY_PLAN` only).

| file | what |
|---|---|
| `train_c.c` | the C program (target `train_c_har_tcn`); one binary for every run, configured by the knobs below. It checks every node's output shape and the parameter and layer counts and prints a `MODEL` line |
| `train_pytorch.py` | the PyTorch twin; `--check` asserts the parameter count and the LR per epoch, `--export-init DIR` writes the start in the C walk order |

## Data

UCI HAR through `examples/har_classifier/prepare_data.py`, unchanged:

```
uv run examples/har_classifier/prepare_data.py
```

- `[N, 9, 128]` float32 windows (`body_acc`, `body_gyro`, `total_acc`, each x/y/z), 6 classes;
- 6,617 train / 735 val / 2,947 test windows;
- the test subjects are disjoint from the training subjects;
- val is a seeded random 10 % of the training windows (`SPLIT_SEED`), not split by subject.
  HAR windows overlap by 50 % and val comes from the training subjects, so val is optimistic;
  test is the held-out split.

The input is not normalized, as in the other HAR examples.

## Departures from the reference

The example differs from the reference in these points:

1. **Init.** The reference draws its conv weights from N(0, 0.01) *after* wrapping them in weight
   norm (`tcn.py`, `init_weights`). By our reading, the weight-norm hook recomputes the weight
   from `g` and `v` at the next forward, so that draw is lost for the two k3 convs and only the
   1x1 shortcut keeps N(0, 0.01); this was not checked by running it. Here every layer takes
   PyTorch's default init on both sides, each side from its own RNG. In wn, `v` takes that draw
   and `g = ‖v‖` (as PyTorch's `weight_norm` sets it), so the starting `w` equals `v`.
2. **Weight norm only in the wn arm.** Bai's model has it on both k3 convs of every level (never
   on the shortcut). none leaves it out; gln leaves it out and adds a normalization layer.
3. **gLN = `GroupNorm(1, 32)`.** The global LayerNorm of Conv-TasNet (Luo, Mesgarani,
   arXiv:1809.07454): one group over `[C, T]`, gamma and beta per channel, eps 1e-5 (PyTorch's
   and ODT's GroupNorm default). Not ODT's LayerNorm layer, whose gamma and beta would span the
   whole normalized shape (8,192 values per layer here, about 82k parameters on a 29k model).
4. **Normalization position.** After each k3 conv, before its ReLU; not on the shortcut. Where
   TEMPONet (a dilated TCN for EMG) puts it was not checked; this is an assumption.
5. **`LAST_STEP`, a new layer.** The reference's head reads `y[:, :, -1]`. ODT does it with a
   layer type of its own, `LAST_STEP` (`[N, C, T] -> [N, C]`): the forward copies time step
   T − 1, the backward writes dy there and zeros everywhere else. It runs FLOAT32, SYM-class and
   BFP wires (`docs/FEATURES.md`, layer table).
6. **No data normalization** (above).
7. **Validation split:** a seeded random 10 % of the training windows (above).

## Recipe

The program defaults follow the reference's sequence-classification defaults
(`TCN/mnist_pixel/pmnist_test.py`), the same on both sides:

- AdamW with weight decay 0 (= Adam), LR 2e-3, betas (0.9, 0.999), eps 1e-8;
- `STEP_LR`: LR × 0.1 every 10 epochs, stepped per epoch; 20 epochs;
- batch 64, the last partial batch dropped (103 updates per epoch); a keyed per-epoch reshuffle
  that the twin mirrors (`examples/_shared/keyed_sampler.py`), so both sides see the same batches
  for a seed;
- Dropout 0.05, no gradient clipping;
- final-epoch test accuracy and loss (no early stopping); val is evaluated every epoch.

The C program trains at micro-batch 64 (the whole batch) by default; `TCN_MICROBATCH` picks a
smaller one that divides the batch. The twin always runs the whole batch.

## Knobs (environment variables)

| variable | default | read by | meaning |
|---|---|---|---|
| `TCN_DATA_DIR` | `examples/har_classifier/data` | both | a directory with `{train,val,test}_{x,y}.npy` |
| `TCN_NORM` | `none` | both | `none`, `wn` or `gln`; `bn` is refused (not built) |
| `TCN_SEED` | 0 | both | 0 to 4294967295; seeds the init, the Dropout draws and the sample order |
| `TCN_EPOCHS` | 20 | both | 1 to 1000; the LR still drops every 10 epochs |
| `TCN_DROPOUT` | 0.05 | both | in [0, 1) |
| `TCN_OUT` | `examples/har_tcn/logs` | both | where `c.json` / `pytorch.json` go (schema: `examples/_shared/log_schema.py`) |
| `TCN_MICROBATCH` | 64 | C | rows per forward/backward call; must divide the batch of 64. The twin always runs the whole batch |
| `TCN_ARM` | `fp32` | C | `fp32` trains; `sym8` and `bfp8` build the 8-bit model for `DRY_PLAN` only (8-bit training is not built) |
| `TCN_SAME_START` | unset | C | a directory with the twin's exported start: train from it instead of from the C program's own init (Dropout off; see How to run) |
| `TCN_SAME_START_STEPS` | 100 | C | with `TCN_SAME_START`: updates to train, 1 to 100 |
| `TCN_SAME_START_TRACE` | 0 | C | with `TCN_SAME_START` and `TCN_SAME_START_STEPS=1`: 1 runs the update through `tracedGrads` and also writes every ReLU's output |
| `REMAT_STORAGE`, `REMAT_PLAN`, `REMAT_BUDGET_B`, `DRY_PLAN` | unset | C | the training call's memory scheme (`examples/_shared/remat_select.h`); not with `TCN_SAME_START` |

The scheduler is keyed to the micro-batch, `[TCN_MICROBATCH, 9, 128]`. `DRY_PLAN=1` prints the
plan and loads no data, for any arm and number format:

```
TCN_NORM=gln TCN_MICROBATCH=1 REMAT_STORAGE=arena REMAT_PLAN=liveness DRY_PLAN=1 \
    build/examples/examples/har_tcn/train_c_har_tcn
```

`DUMP_PROBLEM=1` is refused: the planner accepts no `LAST_STEP` or `GROUPNORM` layer yet.

## How to run

From the repository root:

```
uv run examples/har_classifier/prepare_data.py

# the twin: writes examples/har_tcn/logs/pytorch.json
TCN_NORM=wn TCN_SEED=0 uv run examples/har_tcn/train_pytorch.py

# the C program: writes examples/har_tcn/logs/c.json
cmake --preset examples && cmake --build --preset examples --target train_c_har_tcn
TCN_NORM=wn TCN_SEED=0 build/examples/examples/har_tcn/train_c_har_tcn
```

Both logs follow `examples/_shared/log_schema.py`: the config, per epoch the train loss, val loss
and accuracy, the LR and the wall time, and the final test loss and accuracy. Built with the
`examples_memprofile` preset, the C program also writes a `memory` block (heap peak, parameter,
gradient and optimizer-state bytes and, with a remat scheduler, its activation, wire, arena and
scratch bytes).

**Same start.** The twin exports its seeded start and the C program trains from it, so both
sides run the same first updates from the same parameters (Dropout off, micro-batch = batch =
64):

```
TCN_NORM=wn TCN_SEED=0 uv run examples/har_tcn/train_pytorch.py --export-init /tmp/tcn_init
TCN_NORM=wn TCN_SEED=0 TCN_SAME_START=/tmp/tcn_init TCN_SAME_START_STEPS=1 \
    TCN_OUT=/tmp/tcn_same_start build/examples/examples/har_tcn/train_c_har_tcn
```

The C program writes to `TCN_OUT` the step losses (`step_losses.npy`), the parameters and
AdamW's two moments after the last update in walk order (`state/param<i>.npy`,
`state/exp_avg<i>.npy`, `state/exp_avg_sq<i>.npy`) and the softmax output of the first 200
validation samples (`val_probs.npy`); with `TCN_SAME_START_TRACE=1` it also writes every ReLU's
output to `relu/`. The twin's `same_start_model`, `same_start_train`, `training_state` and
`eval_probs` compute the same quantities on its side.
