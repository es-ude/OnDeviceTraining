# Examples — End-to-End Demos with PyTorch + C Parity

Each subdirectory is a self-contained example demonstrating the same model
in PyTorch (reference) and the ODT C framework, compared as its README
describes — except `mixed_width_mlp/` (a C-only acceptance demo) and
`matmul_bench/` (a C-only GEMM speed bench), which have no PyTorch twin.

## Currently shipping

| Directory | Task | Status |
|---|---|---|
| `mnist_mlp/` | MNIST dense-MLP digit classification | ✅ |
| `mnist_cnn/` | MNIST 1D-CNN digit classification | ✅ |
| `har_classifier/` | UCI HAR 6-class activity classification | Stage 1 ✅ |
| `ecg_anomaly_ae/` | ECG5000 reconstruction-based anomaly detection | Stage 2 ✅ |
| `kws_mfcc/` | SpeechCommands keyword spotting (MFCC features) | Stage 3 ✅ |
| `kws_raw/` | SpeechCommands keyword spotting (raw waveform + in-model downsample) | Stage 3 ✅ |
| `mixed_width_mlp/` | Mixed-width SYM_INT32 MLP on MNIST (C-only, no PyTorch twin) | ✅ |
| `mbv2_finetune/` | Fine-tuning a pretrained MobileNetV2-0.35 on Flowers102 and Oxford-IIIT Pets, in FLOAT32 and three quantized arms | C trainer + PyTorch twin |
| `matmul_bench/` | FLOAT32 GEMM speed bench on the KWT shapes (C-only, no model; see its README) | ✅ |
| `kws_tcresnet8/` | SpeechCommands keyword spotting with TC-ResNet8 (residual 1D CNN with BatchNorm on MFCC) against a PyTorch twin (same-start check, no `BIT_PARITY` mode); see its README | FLOAT32 C trainer and twin |
| `kws_kwt/` | SpeechCommands keyword spotting with KWT-1 (Keyword Transformer, 12 attention blocks, SpecAugment) against a PyTorch twin (same-start check, no `BIT_PARITY` mode); see its README | FLOAT32 C trainer and twin |
| `har_tcn/` | UCI HAR with a dilated residual TCN (Bai et al.): FLOAT32 variants without normalization, with weight norm and with gLN, against a PyTorch twin (same-start mode, no `BIT_PARITY` mode); see its README | FLOAT32 C trainer and twin; 8-bit not built yet |

Planned, not yet in the tree: `kws_denoising_ae/` (SpeechCommands additive-noise denoising, Stage 4).

## Running an example

```bash
uv run python examples/<name>/prepare_data.py
uv run python examples/<name>/train_pytorch.py
cmake --preset examples
cmake --build --preset examples --target train_c_<name>
./build/examples/examples/<name>/train_c_<name>
uv run python examples/<name>/compare.py
```

`mixed_width_mlp/` has no Python steps: build its target and run the binary
directly. It reads `examples/mnist_mlp/data/`, so run the `mnist_mlp`
prepare step first (see [`mixed_width_mlp/README.md`](mixed_width_mlp/README.md)).

`mbv2_finetune/` needs pretrained weights and about 14.4 GiB of data per seed
before it trains; its steps are in
[`mbv2_finetune/README.md`](mbv2_finetune/README.md).

Eight binaries have a **bit-parity** mode: `train_c_mnist_mlp`,
`train_c_mnist_cnn`, `train_c_har_classifier`, `train_c_har_classifier_adamw`,
`train_c_har_residual`, `train_c_ecg_anomaly_ae`, `train_c_kws_mfcc` and
`train_c_kws_raw`. Run one with `BIT_PARITY=1` and it loads the PyTorch
reference weights (instead of training from scratch) and emits predictions to
compare against PyTorch's — classification predictions (int32) must match
exactly; the ECG autoencoder's float32 reconstructions are checked with
`allclose` (`rtol=1e-4`, `atol=1e-5`). CI runs this deterministic check for
all of them except `train_c_har_classifier_adamw`; see each example's README
for the precise `compare_predictions.py` invocation. The other trainers
(`train_c_mixed_width_mlp`, `train_c_continual`,
`train_c_har_classifier_{sym,bfp,finetune}`, `train_c_kws_tcresnet8`,
`train_c_kws_kwt`, `train_c_har_tcn` and `train_c_mbv2`) have none;
`train_c_kws_tcresnet8`, `train_c_kws_kwt` and `train_c_har_tcn` can instead
start from their twin's exported initial state, and `train_c_mbv2` loads the
same exported weights as its twin (see their READMEs).

Some examples build additional targets beyond `train_c_<name>`:

- `har_classifier/`: `train_c_har_classifier_adamw`, `_finetune`, `_sym`,
  `_bfp` (optimizer, freezing and quantization studies) and
  `train_c_har_residual` (a skip-connection variant with a bit-parity check) and
  `train_c_continual` (continual learning with PPCA replay) — see
  [`har_classifier/README.md`](har_classifier/README.md).
- `kws_raw/`: `trace_c_kws_raw`, a per-layer C-vs-PyTorch trace of one
  training step — see [`kws_raw/README.md`](kws_raw/README.md).
- `matmul_bench/` builds `bench_matmul` instead of a `train_c_` target — see
  [`matmul_bench/README.md`](matmul_bench/README.md).

The C-side executables only build when configured with `BUILD_EXAMPLES=ON`
(the `examples` or `examples_memprofile` presets); the default `unit_test_*`
presets do not build them.

## Shared infrastructure

All examples share `examples/_shared/`: seed constants, the Python mirror
of the C keyed RNG (so train-set shuffle order matches between
implementations), JSON log schema, parity-tolerance helpers, matplotlib
plotting helpers, and a tiny C `.npy` writer for prediction output.

See `examples/_shared/DETERMINISM.md` for the determinism contract.
