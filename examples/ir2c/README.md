# ir2c — generated training programs

`odt.ir2c` turns an IR file written with the `odt.builder` API into one C program:
`<p>.h` and `<p>.c` under `build/ir2c/<p>/` (generated, untracked, outside the
format gate). This directory holds what a generated program needs to run: the
hand-written harnesses `<name>_main.c` (with the helpers they share in
`harness.{h,c}`), the script that writes the programs' IR, and the CMake rule
that builds them.

## HAR

`har_build.py` writes the recipe of `examples/har_classifier/train_c.c`
(batch 64, SGD lr 0.01 momentum 0.9, seed 42, reshuffled train split, val every
epoch, test at the end) as the program `har`:

- `--weights init`: the C draws the weights from the keys `train_c.c` uses, so
  the generated program starts from the hand-written trainer's weights (the
  end-to-end check below says what it compares).
- `--weights keep --weights-dir <dir>`: the weights `train_pytorch.py` saved
  (`<dir>/<layer>.{weight,bias}.npy`, default `examples/har_classifier/weights`)
  are baked into the program.
- `--epochs N` (default 20) is baked in as `HAR_EPOCHS`.
- `--program harRes`: the same recipe over `HarResidualModel`, the DAG of
  `train_c_residual.c` (one ADD around conv2-conv3), as the program `harRes`;
  `keep` reads `examples/har_classifier/weights_residual`
  (`train_pytorch_residual.py`) by default.
- `--program harFt`: the two stages of `train_c_finetune.c` as a `finetune`
  loop, `--epochs` each: the whole model, then the head alone with conv1, conv2
  and conv3 frozen; the train split is shuffled once, as there. Between the
  stages the generated program rebuilds the model with the frozen layers and
  carries the trained weights over in memory (`layerReadWeights`, then
  `layerLoadWeights`), where `train_c_finetune.c` goes through an ODTS file.
- `--quantize conv2 [...] --sym-bits 8`: the named nodes keep their weight and
  bias as packed SYM (`b.sym(bits)`) and run their forward in SYM_INT32; wires,
  grads and backward stay FLOAT32. The generated `Init` builds such a layer over
  FLOAT32 parameters, loads them (`keep`), then requantizes them in place, before
  the optimizer. The object's rounding (`b.sym(bits, rounding)`, default
  HALF_AWAY) is that initial storage encode, not `train_c_sym.c`'s `SYM_ROUNDING`,
  which sets the optimizer's write-back rounding (stochastic here, as there).
  `--quantize conv1 conv2 conv3 fc --no-reshuffle` is the recipe
  of `train_c_sym.c` at `SEED=42 SYM_BITS=8` (the e2e test compares the two). A
  `finetune` loop refuses a quantized node: its stage switch moves FLOAT32
  weights only.

```bash
uv run examples/ir2c/har_build.py --weights init --epochs 2 --out build/ir2c/har.ir.json
uv run -m odt.ir2c build/ir2c/har.ir.json --out build/ir2c
cmake --preset examples
cmake --build --preset examples --target ir2c_har
HAR_DATA_DIR=examples/har_classifier/data ./build/examples/examples/ir2c/ir2c_har
```

`ir2c_har` (`har_main.c`) reads `$HAR_DATA_DIR/{train,val,test}_{x,y}.npy`
(default `examples/har_classifier/data`), trains, evaluates and prints the
`epoch` and `FINAL test_loss=... test_acc=...` lines of `train_c.c` (without the
wall time). Knobs:

| Variable | Effect |
|---|---|
| `HAR_TRAIN=0` | skip training and evaluation (a `keep` program predicts with its baked weights) |
| `PREDICT_OUT=<file>` | write the predicted class of every test item as an int32 `.npy` |

`ir2c_harRes` (`harRes_main.c`) is its twin for `harRes`, with the same knobs.
`ir2c_harFt` (`harFt_main.c`) trains both stages of `harFt` and prints
`train_c_finetune.c`'s `stage<k> epoch ...` and `STAGE<k> test_loss=...
test_acc=...` lines (without the wall time, without its `FREEZE` memory
figures); `PREDICT_OUT` writes the stage-2 predictions. A stage stopped on a
non-finite loss ends the run: the harness names that stage on stderr and exits 1,
with no later `STAGE<k>` line and no predictions.

A program gets the target `ir2c_<p>` only when both `build/ir2c/<p>/<p>.c` and
`examples/ir2c/<p>_main.c` exist; without generated code the `examples` preset
configures and builds as before. The `ir2c_*` targets are not part of the default
build: build one by name (`--target ir2c_<p>`), so stale generated C never breaks
building every example. Two harnesses run more than one instance; a generated
program named `two` or `alt` gets no target of its own (configure warns):

| Target | Needs | Runs |
|---|---|---|
| `ir2c_two` (`two_main.c`) | `har`, `harRes` | both programs in one binary, one after the other; lines start with the program name |
| `ir2c_alt` (`alt_main.c`) | `har` | two `har_t` instances, `a` on the train split, `b` on the val split; `ALT_RUN=a` or `b` trains that one alone with two `harTrain` calls, `ALT_RUN=ab` alternates `a, b, a, b`; `PREDICT_OUT_A` / `PREDICT_OUT_B` write their test predictions |

## End-to-end check

`python/tests/ir2c/test_e2e_har.py` runs the steps above and checks that:

- the `init` programs print the same `epoch` and `FINAL` lines (losses and
  accuracies at `%.4f`) as `train_c_har_classifier` and `train_c_har_residual`
  with `EPOCHS=2`, and `harFt` the same `stage<k> epoch` and `STAGE<k>` lines as
  `train_c_har_classifier_finetune` with `STAGE1_EPOCHS=2 STAGE2_EPOCHS=2`, from
  the same build; their predicted classes of all test items are equal, since
  4-place numbers can hide a difference;
- `ir2c_harFt` on random splits with one NaN train item stops in stage 1: it
  exits 1 naming that stage, without a `STAGE<k>` line or predictions;
- the all-GEMM SYM program (`--quantize conv1 conv2 conv3 fc --no-reshuffle`)
  prints the same lines as `train_c_har_classifier_sym` with `EPOCHS=2 SEED=42
  SYM_BITS=8` (that trainer writes no predictions), and `--quantize conv2` alone
  trains to finite losses;
- the `keep` programs predict every test item as PyTorch
  (`outputs/pytorch_predictions.npy`, `outputs/pytorch_residual_predictions.npy`
  next to the data directory; `harRes` also as `BIT_PARITY=1
  train_c_har_residual`);
- each instance of the alternating `ir2c_alt` run prints and predicts as its
  solo run, and `ir2c_two` trains both programs to the end.

It trains for minutes, so it runs only on request:

```bash
ODT_IR2C_E2E=1 HAR_DATA_DIR=$PWD/examples/har_classifier/data uv run pytest python/tests/ir2c/test_e2e_har.py
```

The numbers depend on the compiler: compare runs from one build. The tests share
`build/ir2c/` and the examples build tree, so they must not run in parallel.
