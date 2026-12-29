# ir2c — generated training programs

`odt.ir2c` turns an IR file written with the `odt.builder` API into one C program:
`<p>.h` and `<p>.c` under `build/ir2c/<p>/` (generated, untracked, outside the
format gate). This directory holds what a generated program needs to run: a
hand-written harness `<p>_main.c` per program, the script that writes the
program's IR, and the CMake rule that builds them.

## HAR

`har_build.py` writes the recipe of `examples/har_classifier/train_c.c`
(batch 64, SGD lr 0.01 momentum 0.9, seed 42, reshuffled train split, val every
epoch, test at the end) as the program `har`:

- `--weights init`: the C draws the weights from the keys `train_c.c` uses, so
  the generated program trains exactly as the hand-written trainer.
- `--weights keep --weights-dir <dir>`: the weights `train_pytorch.py` saved
  (`<dir>/<layer>.{weight,bias}.npy`, default `examples/har_classifier/weights`)
  are baked into the program.
- `--epochs N` (default 20) is baked in as `HAR_EPOCHS`.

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

A program gets the target `ir2c_<p>` only when both `build/ir2c/<p>/<p>.c` and
`examples/ir2c/<p>_main.c` exist; without generated code the `examples` preset
configures and builds as before.

## End-to-end check

`python/tests/ir2c/test_e2e_har.py` runs the steps above and checks that the
`init` program prints the same numbers as `train_c_har_classifier` with
`EPOCHS=2` from the same build, and that the `keep` program predicts every test
item as PyTorch (`outputs/pytorch_predictions.npy` next to the data directory).
It trains for minutes, so it runs only on request:

```bash
ODT_IR2C_E2E=1 HAR_DATA_DIR=$PWD/examples/har_classifier/data uv run pytest python/tests/ir2c/test_e2e_har.py
```

The numbers depend on the compiler: compare runs from one build.
