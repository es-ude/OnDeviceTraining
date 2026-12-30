# odt.ir2c — training programs as C

`odt.ir2c` turns a program IR into one C training program on this framework:
`<p>.h` and `<p>.c`. What it supports, what it refuses and the generated API:
`docs/FEATURES.md`, section "Code generation (ir2c)".

## 1. Describe the program

`odt.builder` takes a PyTorch module and the rest of the recipe and writes the IR
(`odt.ir`, validated on `finish()`):

```python
from odt import builder as b

p = b.Program("har", seed=42)
net = p.model("model", HarModel(), input_shape=(9, 128))
net.weights("init")                 # or "keep": bake the module's current weights in
net.quantize({"conv2": b.sym(8)})   # optional: conv2's weight and bias in packed SYM 8
data = p.data(b.dataset(item_shape=(9, 128), labels=b.class_index(6)), batch=64)
p.loss(b.cross_entropy(net))
p.optimizer(b.sgd(net, lr=0.01, momentum=0.9))
p.loop(b.epoch_loop(epochs=20, train=data.train, eval=data.val, test=data.test))
p.finish().save("har.ir.json")
```

`b.finetune_loop([b.stage(20), b.stage(20, freeze=("conv1", "conv2"))], ...)` trains in
stages instead. `odt.builder.merge` puts several programs into one IR.

The builder refuses what the C could not carry out as written:

- a layer with only some of its parameters frozen;
- parameters other than weight and bias (weight_norm's `weight_g`, `weight_v`);
- a `freeze` or `quantize` name whose module shares its fx name with another module;
- `reshuffle_per_epoch=True` without shuffle;
- the data handle in place of one of its splits, or a string as `freeze`.

## 2. Generate

```bash
uv run -m odt.ir2c har.ir.json --out build/ir2c
```

writes `build/ir2c/<p>/<p>.{h,c}` for each program of the IR (`--program <p>`: that one
only; an empty or unknown name is an error), creating the directories. Before anything
is generated, `odt.ir.validate` checks the IR and refuses, among others:

- a stated shape that the module attributes and inputs do not give;
- a name that C reserves, or that would clash with a C keyword or macro (the framework
  build's compile definitions and the `NDEBUG` of release builds included), or with a
  name or header of the framework or the C library, counting what the C library headers
  declare in the compilers' default modes on glibc, macOS or newlib (`M_PI`, `id_t`,
  `features.h`);
- a shuffled eval or test split, or a loop option of another loop kind.

An IR ir2c cannot turn into C (one `odt.ir.validate`
refuses, or one with something ir2c has no C for, such as a `MaxPool1d(2,
ceil_mode=True)` as `pool1`) stops it with the IR key at fault, exit code 2 and no file
written:

```
ir2c: har/model/pool1: ceil_mode True has no C equivalent
```

## 3. Build and run

The generated pair compiles against the framework's headers and links the libraries
its layers use. Under `build/ir2c/` the `examples` preset picks it up: a harness
`examples/ir2c/<p>_main.c` that loads the data, calls `<p>Init`, `<p>Train`,
`<p>Evaluate` and `<p>Free`, gets the target `ir2c_<p>` (not built by default: name
it). `ir2c_harFt` exits 1 and names the stage when a stage stops on a non-finite
loss. The HAR harnesses, their
knobs and the end-to-end check against the hand-written trainers are in
[`examples/ir2c/README.md`](../../../examples/ir2c/README.md).

```bash
cmake --preset examples
cmake --build --preset examples --target ir2c_har
HAR_DATA_DIR=examples/har_classifier/data ./build/examples/examples/ir2c/ir2c_har
```
