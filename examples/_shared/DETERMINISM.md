# Determinism Contract

Every random value of a C training run is a pure function of a key and a
position: the value `i` of the stream that the key of path `p` under the root
`r` opens, F(r, p, i). The root comes from one seed, the path names who draws
(which update, call, layer, op and purpose), and nothing else enters: not the
call order, not the thread, not a recomputation, not any other draw. Running
the same seed twice gives the same values bit for bit, and so does running the
same work in another order. The keyed core replaced a module-global generator
in #4, so values drawn by builds before that change differ; within the keyed
core a value changes only if its key path or the backend below changes, and
known-answer tests pin both.

## Seeds

`examples/_shared/seeds.py` holds the example seeds:

- `SEED = 42` — the seed the C trainers hand to `trainingRngInit` by default
  (the root of their key tree), and the seed the PyTorch twins pass to
  `torch.manual_seed` and to `KeyedShuffleSampler`.
- `SPLIT_SEED = 42` — seeds the numpy train/validation split of every
  `prepare_data.py`; neither trainer draws with it.

## The key tree

The root is `rngKeyFromSeed(seed)`; every seed, 0 included, is an ordinary
seed. Each edge is `rngFold(parent, tag, index)`: one Threefry-2x32-20 block
with the parent as the Threefry key and `(tag, index)` as the counter. The tag
values are the `RNG_TAG_*` defines of `src/rng/include/RNG.h`, mirrored as
`TAGS` in `examples/_shared/keyed_rng.py` and checked against the header by a
test. Tags are append-only and never renumbered, 0 is never a tag and no two
tags share a value, so every path decodes one way. A tag that only a build flag
defines keeps its value, so a build without the flag has a gap.

The trainer's `trainingRng_t` (`src/userApi/training_loop/include/TrainingLoopApi.h`)
holds the root and two counters: `step` counts optimizer updates and `epoch`
completed epochs. Its helpers are the one place the upper part of the tree is
written out:

    root = rngKeyFromSeed(seed)                      trainingRngInit
    |-- STEP(step)                                   trainingRngStepKey
    |   |-- CALL(c)                                  trainingRngCallKey
    |   |   `-- LAYER(l) -- FORWARD(0) | BACKWARD(0)
    |   |       |-- OP(k) -- STAGE(s) | KERNEL(0) | OUT(0) | ACC(0) | ACC(1)
    |   |       `-- DROPOUT_MASK | DROPOUT_BRIDGE | SOFTMAX_SHIFT | NORM_DX
    |   |           | LOSS | CONVERT (index 0)
    |   `-- CL_REPLAY(0) -- CLASS(c) -- SLOT(i)       replay samples
    |-- UPDATE(step)                                 trainingRngUpdateKey
    |   `-- PARAM(p) -- OP(k) (write-back) | SCALE(0) (mean-scale)
    |-- EVAL(epoch) -- CALL(c) -- ... as under STEP  trainingRngEvalKey
    |-- SHUFFLE(epoch, or 0)                         trainingRngShuffleKey
    |-- SHUFFLE_EVAL(0)                              trainingRngShuffleEvalKey
    |-- INIT(l) -- PARAM(slot)                       trainingRngInitKey
    `-- SPEC_AUGMENT(epoch) -- SAMPLE(id)            spec_augment.py (Python only)

`trainingRngAdvance` moves `step` after each update and
`trainingRngAdvanceEpoch` moves `epoch` after each epoch; a counter that would
pass `UINT32_MAX` stops the program with a named error rather than reuse keys.
A draw that needs a key and gets none stops the program with a named error; a
path that does not draw needs no key.

## Streams (backend v1: keyed xorshift32)

- `rngOpen(key)` starts a stream at `w[0]`, else `w[1]`, else 1 (state 0 would
  stick). Reopening a key replays its stream.
- `rngNextU32` is one xorshift32 step (shifts 13, 17, 5); the draw is the new
  state.
- `rngNextUnitFloat` takes the top 24 bits of the next draw over 2^24, a float
  in [0, 1).
- `rngNextBounded(stream, bound)` takes the next draw below
  `UINT32_MAX - UINT32_MAX % bound` (a draw at or above it is redrawn), modulo
  `bound`.
- A shuffle is Fisher-Yates from the identity order: from the last slot down,
  slot `i` swaps with `rngNextBounded(i + 1)`; fewer than two items draw
  nothing.
- `randomUniformCtx` returns `min + u * (max - min)`; `randomNormalCtx` is the
  Box-Muller transform (cosine branch) on `u1`, then `u2`, with `u1` redrawn
  while it is at or below 1e-7.

## Threads

No function in `RNG.h` keeps mutable module state: every stream is owned by
its caller and every key is a value, so the functions are safe from any
thread. A stream itself is not shared: give each thread its own (opening the
same key twice yields the same values). The Dropout mask sampler is a
separate, process-wide setting (`bernoulliSetFillMaskFn`): install it before
training starts.

## Init weights

Each side uses its own native init, and init weights are NOT exchanged between
the implementations: that keeps the parity story robust to known C-side init
drift. PyTorch uses `torch.nn.init` defaults (Kaiming uniform for
`Conv1d`/`Linear` weights, uniform `[-1/√fan_in, 1/√fan_in]` for biases);
the TC-ResNet8 twin is the exception and uses Xavier uniform, as its C side
does. C
draws each layer's initial values from that layer's `INIT` key
(`trainingRngInitKey`), through the factory's `initWeightTensor`/
`initBiasTensor` and `initDistribution`.

One opt-in mode exchanges them: the TC-ResNet8 same-start check
(`examples/kws_tcresnet8/same_start.py`). The twin writes its initial weights
and BatchNorm running buffers in C node order
(`train_pytorch.py --export-init`), and the C program loads them when
`TCR_SAME_START=<dir>` is set (`modelLoadStateDict`,
`modelLoadStateDictBuffers`). Both sides then train the first 100 steps of
epoch 0 in the keyed order below, with Dropout off (p = 0; the two sides'
masks come from different generators) and micro-batch = batch = 100, so the
BatchNorm batch statistics cover the same rows. C runs those steps through
`trainingEpochDefault`, the per-batch code of `trainingRun`
(`TCR_SAME_START_STEPS`, default 100), and writes each step's loss, the full
training state after the last step and the eval-mode outputs of the first 200
validation samples. Every other run keeps its own init.

The check passes on three things: the step-1 loss (relative 1e-4), the state
after one update (parameters, SGD momentum, BN running mean and variance,
each kind within 10× PyTorch float32's distance to a float64 twin of the same
step, floored at 1e-6), and the eval argmax on those 200 samples (≥ 199
agree). The loss curve over 100 steps is reported but never fails the check:
two float32 implementations part within a few steps, because an element near
zero at a ReLU rounds to the other side (a "tie") and LR 0.1 with momentum
amplifies it, and PyTorch float32 parts from its own float64 run as early as
step 3. C parts earlier than PyTorch float32 mainly because its BatchNorm
sums batch × time in one float32 accumulator (#548).

## Shuffle ordering

The C data loader orders a `shuffle = true` loader with `dataLoaderShuffle`
under one key, so an order is a function of its key alone. `trainingRun`
shuffles the train loader at the start of every epoch, under that epoch's
`SHUFFLE` key when the loader reshuffles per epoch
(`dataLoaderSetReshufflePerEpoch`; the HAR float32 trainer's `RESHUFFLE=1`, its
default) and under epoch 0's key otherwise, and a `shuffle = true` eval loader
once per run under its `SHUFFLE_EVAL` key. `examples/_shared/keyed_rng.py`
reproduces every order in Python:
`keyed_shuffle(n, fold(key_from_seed(SEED), TAGS["SHUFFLE"], e))` is epoch
`e`'s order of an `n`-sample train loader (`e = 0` in every epoch without the
per-epoch reshuffle). The PyTorch twins train in these orders:
`KeyedShuffleSampler(n, SEED, reshuffle)` (`examples/_shared/keyed_sampler.py`)
yields them, so both sides see the same samples in the same order.

## SpecAugment masks

`examples/_shared/spec_augment.py` draws the SpecAugment masks of every training
sample in Python, under `SPEC_AUGMENT(epoch) -- SAMPLE(id)` of the run seed's
root, and writes one file per seed: `<i4 [epochs, n, 8]`, row
`(t0, tw, t1, tw1, f0, fw, f1, fw1)`, the first index and width of two time
stripes (frames) and two frequency stripes (MFCC coefficients) set to +0.0.
The C trainer reads one epoch's rows at a time (`spec_augment.{h,c}`) and the
PyTorch twin applies the same rows (`apply_masks`), so both mask a sample
identically; a mask is indexed by sample id, so it follows the sample through
the keyed shuffle. C never draws these values.

The draws follow the KWT reference (`kws_streaming/layers/spectrogram_augment.py`
of github.com/ARM-software/keyword-transformer, flags of its `train.sh`):
after the MFCC and its normalizer, 2 time masks of width 0..24 frames, then 2
frequency masks of width 0..6 coefficients (`tf.random.uniform` excludes the
flags' maxima 25 and 7), each stripe beginning in `[1, dim - width]` (the
reference counts its start from the axis end). Two deviations: the reference
multiplies by the mask (a negative value becomes -0.0) where both sides here
write +0.0, and the reference draws one mask set per batch where every sample
here draws its own.

A file of 320 epochs over the 36,923 data-A training samples is 378 MB, so
10 seeds take 3.8 GB of disk; TC-ResNet8 arms read its first 81 epochs.
The sweep's streams are `masks_seed<S>.npy` for seeds 0-9 in data A's directory
(`examples/kws_mfcc/data/12class_paper/`), generated from commit `a3fca53a` on
the workstation: n = 36,923, F = 40, T = 98, 378,091,648 B each and
3,780,916,480 B (3.6 GiB) in total, 0.6-0.7 s per seed and 7 s wall for all
ten. Each file was checked for dtype `<i4`, shape (320, 36923, 8), byte size
and epochs 0 and 319 against `mask_rows`, and C's `specAugOpen` with
`specAugLoadEpoch(319)` read the same rows as Python from seed 0's file.
`python/tests/test_spec_augment.py` checks the vectorised writer against the
scalar `keyed_rng.py` draws, C's applier against Python's bit for bit, and runs
the C self-checks of `verify_spec_augment.c` (a mask follows its sample id; a
whole macro batch of masked samples survives in the ring).

## Resuming

`trainingRngSerialize` writes the training state as one 24-byte `ODTK` record
(root and both counters); `trainingRngDeserialize` reads it back. Saved between
epochs beside the model's ODTS file, it lets a stopped run go on with the keys
it would have used, and so with the same shuffle orders and draws. The record
holds no position inside an epoch, and optimizer and scheduler state are not
part of it (#350): an exact resume needs SGD without momentum and no
scheduler.

## Outside the key tree

- `SPLIT_SEED`'s numpy split in `prepare_data.py`.
- The PyTorch twins' own init and dropout (`torch.manual_seed(SEED)`).

## Parity assertion regime

Final-state only. After `N` epochs both sides should reach the same
test accuracy / loss within per-example tolerance tables in `compare.py`.
The framework's `parity.ParityCheck` either uses absolute or relative
tolerance, never both. The same-start check above is the one comparison
inside training: step 1 and the state after one update, not every step.

## The tests that hold this contract

- Keys: `test/unit/rng/UnitTestRNG.c` (`testRngFoldMatchesThreefryKnownAnswers`,
  `testRngKeyFromSeedMatchesReference`, `testRngFoldKeysDoNotDependOnDerivationOrder`);
  the helpers in `test/unit/userAPI/UnitTestTrainingLoopApi.c`
  (`testTrainingRngStepKeyIsTheStepFoldOfTheRoot` and the other
  `testTrainingRng…` tests).
- Streams: `testRngNextU32IsTheXorshift32Recurrence`,
  `testRngNextUnitFloatIsTheTop24BitsOfTheDraw`,
  `testRngNextBoundedShufflesLikeTheReference`,
  `testRngReopenedStreamReplaysItsValues` (`UnitTestRNG.c`).
- Order independence: the `…IsAPureFunctionOfItsKey` and
  `…IsAPureFunctionOfItsForwardOpKey` layer tests,
  `testReplayDrawsDependOnTheStepKeyAlone`,
  `testLinearInitIsAFunctionOfItsKeyAlone`, and the recompute checks
  `testDropoutMatchesTheReferenceOnArena` and
  `testSrForwardMatchesTheReferenceOnArena`
  (`UnitTestCalculateGradsConformance.c`).
- Shuffle: `testDataLoaderShuffleIsFisherYatesFromTheIdentityUnderItsKey`
  (`UnitTestDataLoader.c`), `testTrainingRunShufflesEachEpochUnderItsOwnKey`
  (`UnitTestTrainingLoopApi.c`).
- Resume: `testTrainingRngDeserializeRestoresWhatSerializeSaved`
  (`UnitTestTrainingLoopApi.c`),
  `testResumingAtAnEpochBoundaryContinuesTheRunBitForBit`
  (`UnitTestDropoutIntegration.c`).
- The Python mirror: `python/tests/test_keyed_rng.py` compiles a harness
  against `src/rng/RNG.c` and checks `fold`, `key_from_seed`, every stream
  function and `keyed_shuffle` against it (`test_mirror_matches_c_*`), and
  `TAGS` against the header's tag table (`test_tags_mirror_the_c_tag_table`,
  `test_tags_are_nonzero_and_unique`); `python/tests/test_keyed_sampler.py`
  checks `KeyedShuffleSampler` against the orders the C training-loop tests
  expect.
- No module-global stream: the CI job `no-global-rng` (`.github/workflows/ci.yml`,
  run locally by the devenv `ci` script) fails on any name of the deleted
  generator in a tracked `.c`/`.h` file under `src/`, `test/` or `examples/`.
