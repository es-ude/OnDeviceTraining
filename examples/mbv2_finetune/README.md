# MobileNetV2-0.35 fine-tuning

A C trainer, `train_c_mbv2`, that fine-tunes the ImageNet-pretrained MobileNetV2 (width 0.35) on
Flowers102 or Oxford-IIIT Pets, plus a PyTorch twin of its FLOAT32 network. The C program trains in
one of four arithmetic arms: `float32` and the quantized arms `sym8`, `asym8a` and `bfp` ("Quantization
per arm"). Each arm runs under one of two update schemes: `full` trains every layer, `last2` the last
two blocks, the last 1×1 conv and the head. The twin trains FLOAT32 only. Both read the same
pre-shuffled, pre-augmented data streams (one file per seed and epoch) and start from the same exported
weights, so a C run and a twin run of one seed see the same pixels in the same order.

| File | What it does |
|---|---|
| `prepare_data.py`, `export_weights.py` | write the data streams and the starting weights that C and the twin both read |
| `train_c.c`, `mbv2_*.c` | the C program `train_c_mbv2`: training, memory runs, the smoke mode and the forward dump |
| `train_pytorch.py`, `mbv2_twin.py` | the twin |
| `mem_check.py` | checks that a measured stack peak did not reach the painted stack region |

## Recipe and sources

The upstream recipe is the transfer-learning setup of MIT HAN Lab's tiny-training
(MCUNetV3, "On-Device Training Under 256KB Memory"). The pretrained model is the
`mbv2-w0.35` entry of the MCUNet model zoo.

Pinned commits:

| Repo | Commit | Commit date |
|---|---|---|
| `mit-han-lab/tiny-training` | `20d24e0af603e13570e84ed3c73b4c0116877e28` | 2024-03-29 |
| `mit-han-lab/mcunet` | `9c164f8483003a5c6445871d94d30720aecc5918` | 2024-03-29 |

Paths below are relative to each repo root. `TT` = tiny-training, `MC` = mcunet.
tiny-training does not pin timm (`TT algorithm/README.md:14`, `pip install timm`).
Its augmentation defaults were read from timm 1.0.31 (`timm/data/transforms_factory.py`).

### Training recipe (tiny-training)

Config resolution: `configs/default.yaml` is loaded first, then `configs/transfer.yaml`
overrides it (`TT algorithm/core/utils/config.py:32-41`).

| Fact | Upstream value | Source |
|---|---|---|
| Paper LR | **0.0025** = `bs256_lr / 256 · base_batch_size` = 0.01 / 256 · 64 | `TT algorithm/configs/transfer.yaml:7`, `default.yaml:12`, `core/optimizer/optimizer_entry.py:45-47` |
| LR scaling by GPU count | `lr = base_lr · dist.size()`; single process = 0.0025 | `TT algorithm/core/optimizer/optimizer_entry.py:83` |
| `bs256_lr` origin | a config default; the scripts and README say the LR was grid-searched per model / dataset / update scheme | `TT algorithm/scripts/compare_qas.sh:3-5`, `algorithm/README.md:52` |
| Optimizer | `optimizer_name: sgd` | `TT algorithm/configs/transfer.yaml:9` |
| SGD momentum | `sgd` = `torch.optim.SGD(momentum=0.9, nesterov=False)`; `sgd_nomom` / `sgd_scale_nomom` = momentum 0 | `TT algorithm/core/optimizer/optimizer_entry.py:11-15` |
| Momentum in the paper's main results | "optimizers without momentum ... (same setting as the main results in the paper)"; the examples use `sgd_scale_nomom` (SGD with QAS) | `TT algorithm/README.md:58`, `algorithm/scripts/sparse_update.sh:3-9` |
| Weight decay | 0; `norm` and `bias` params always 0 | `TT algorithm/configs/default.yaml:26-27`, `core/optimizer/optimizer_entry.py:22-39` |
| Batch size | 64 | `TT algorithm/configs/default.yaml:12` |
| Epoch loop | `range(start_epoch, n_epochs + warmup_epochs)` with `start_epoch = 0`: **55 epochs** (50 + 5) | `TT algorithm/core/trainer/base_trainer.py:24,92`, `configs/default.yaml:19,22` |
| LR schedule | `CosineLRwithWarmup`, warm-up W = 5·bpe from `warmup_lr = 0`, decay D = 50·bpe, `final_lr = 0`; cosine argument `π(t − W)/D` | `TT algorithm/core/builder/lr_scheduler.py:10-16,43-54` |
| Cosine end point | the run has 55·bpe updates, so t − W runs to D − 1: the cosine ends one step short of 0 | derived from the two rows above |
| LR stepping | `lr_scheduler.step()` after every optimizer step | `TT algorithm/core/trainer/cls_trainer.py:88-89` |
| Train loader | `DistributedSampler(shuffle=True)`, `drop_last=True` | `TT algorithm/train_cls.py:54-67` |
| Eval loader | no shuffle, no `drop_last` | `TT algorithm/train_cls.py:59,66` |
| Eval epochs | `(epoch + 1) % 10 == 0` or the last epoch: epochs 10, 20, 30, 40, 50 and 55 (1-based) | `TT algorithm/core/trainer/base_trainer.py:96-97`, `configs/default.yaml:34` |
| Best vs final accuracy | both tracked: `val/top1` is the epoch's accuracy, `val/best` the running max; the grid-search log writes `best_val`; `run_training` returns the last eval with `val/best` | `TT algorithm/core/trainer/base_trainer.py:100-104,112-120` |
| Image size | 128 | `TT algorithm/configs/default.yaml:14` |
| Train augmentation | timm `create_transform(is_training=True, color_jitter=0.4)` | `TT algorithm/core/dataset/vision/transform/transform.py:26-33` |
| RandomResizedCrop | scale (0.08, 1.0), ratio (3/4, 4/3), bilinear | timm 1.0.31 `transforms_factory.py:165-166` (defaults), `:401` (`interpolation='bilinear'` in `create_transform`) |
| `resize_scale: 0.08` | never read; timm's default scale lower bound is also 0.08 | `TT algorithm/configs/default.yaml:10` (only occurrence in the repo) |
| Horizontal flip | p = 0.5 | timm 1.0.31 `transforms_factory.py:176-177`, `create_transform` `hflip=0.5` |
| ColorJitter | brightness 0.4, contrast 0.4, saturation 0.4, **hue 0** (a float becomes a 3-tuple) | timm 1.0.31 `transforms_factory.py:206-224`; `TT algorithm/configs/default.yaml:11` |
| Eval preprocessing | `Resize(int(ceil(128 / 0.875)))` = **147** on the short side, then `CenterCrop(128)` | `TT algorithm/core/dataset/vision/transform/transform.py:45-47` |
| Normalisation (tiny-training) | mean 0.5, std 1/255 per channel, after `ToTensor`: input range [−127.5, 127.5] for the int8 model | `TT algorithm/core/dataset/vision/transform/transform.py:52-56` |
| Normalisation (mcunet float zoo model, ImageNet eval) | mean 0.5, std 0.5 per channel: input range [−1, 1] | `MC eval_torch.py:35` |
| Model trained upstream | the int8 post-training-quantized graph `assets/mcu_models/mbv2-w0.35.pkl` (BN folded), with a float `ScaledLinear` head (`mcu_head_type: fp`); not the float zoo checkpoint | `TT algorithm/core/model/model_entry.py:9-22`, `quantize/quantize_helper.py:15-21`, `configs/default.yaml:46`, `algorithm/README.md:29` |
| Head dropout on the transfer path | **0**: `net_config.dropout: 0.` is set but never read; `build_mcu_model` and `create_scaled_head` build no Dropout (`grep -rn dropout quantize core/model train_cls.py` finds nothing) | `TT algorithm/configs/default.yaml:45`, `core/model/model_entry.py:9-22`, `quantize/quantize_helper.py:15-21` |

### Pretrained model (mcunet zoo)

| Fact | Value | Source |
|---|---|---|
| Zoo id → file name | `mbv2-w0.35` → `mbv2-w0.35-r144_imagenet` | `MC mcunet/model_zoo.py:34-37` |
| Config URL | `https://hanlab18.mit.edu/projects/tinyml/mcunet/release/mbv2-w0.35-r144_imagenet.json` | `MC mcunet/model_zoo.py:67,74` |
| Weights URL | `https://hanlab18.mit.edu/projects/tinyml/mcunet/release/mbv2-w0.35-r144_imagenet.pth` | `MC mcunet/model_zoo.py:67,75` |
| JSON sha256 | `aa4c42fafbebab1298f3485aec7245fc6342d23980d39dead96a0ffa0e685a51` | downloaded 2026-11-30 |
| PTH sha256 | `415c5eaaf8f99be6250a54649f279843cd246ce499ff32cd1e12d6252f59c74d` | downloaded 2026-11-30 |
| Resolution | 144 | JSON `resolution` |
| BN | eps **0.001**, momentum 0.1 | JSON `bn`; applied in `MC mcunet/tinynas/nn/networks/proxyless_nets.py:127-128` |
| Classifier dropout in the zoo JSON | 0.2 (`build_model` builds `Dropout(p=0.2)`); it belongs to the ImageNet head that transfer replaces | JSON `classifier.dropout_rate` |
| First conv | 3×3, stride 2, 3 → 16, BN, ReLU6 | JSON `first_conv` |
| Last conv (feature mix) | 1×1, 112 → 448, BN, ReLU6 | JSON `feature_mix_layer` |
| Classifier | Linear 448 → 1000 | JSON `classifier` |
| Expansion width | `round(in · expand)` (no `mid_channels` in the JSON) | `MC mcunet/tinynas/nn/modules/layers.py:466-469` |
| Expand conv | absent when expand = 1 | `MC mcunet/tinynas/nn/modules/layers.py:471-472` |

All 17 blocks are `MBInvertedConvLayer`, kernel 3, ReLU6 (JSON `blocks[i].mobile_inverted_conv`,
`blocks[i].shortcut`):

| Block | in | out | k | stride | expand | mid | shortcut |
|---|---|---|---|---|---|---|---|
| 0 | 16 | 8 | 3 | 1 | 1 | 16 | no |
| 1 | 8 | 8 | 3 | 2 | 6 | 48 | no |
| 2 | 8 | 8 | 3 | 1 | 6 | 48 | yes |
| 3 | 8 | 16 | 3 | 2 | 6 | 48 | no |
| 4 | 16 | 16 | 3 | 1 | 6 | 96 | yes |
| 5 | 16 | 16 | 3 | 1 | 6 | 96 | yes |
| 6 | 16 | 24 | 3 | 2 | 6 | 96 | no |
| 7 | 24 | 24 | 3 | 1 | 6 | 144 | yes |
| 8 | 24 | 24 | 3 | 1 | 6 | 144 | yes |
| 9 | 24 | 24 | 3 | 1 | 6 | 144 | yes |
| 10 | 24 | 32 | 3 | 1 | 6 | 144 | no |
| 11 | 32 | 32 | 3 | 1 | 6 | 192 | yes |
| 12 | 32 | 32 | 3 | 1 | 6 | 192 | yes |
| 13 | 32 | 56 | 3 | 2 | 6 | 192 | no |
| 14 | 56 | 56 | 3 | 1 | 6 | 336 | yes |
| 15 | 56 | 56 | 3 | 1 | 6 | 336 | yes |
| 16 | 56 | 112 | 3 | 1 | 6 | 336 | no |

### Reference logits

The zoo model's eval-mode logits, used to check the exported weights. Built with mcunet's own
`build_model('mbv2-w0.35', pretrained=True)`, `model.eval()`, inputs `torch.manual_seed(0)` then
`torch.randn(8, 3, 144, 144)`. The inputs are saved too, so a reader does not depend on the torch RNG.

| File | Shape, dtype | sha256 |
|---|---|---|
| `ref_inputs.npy` | [8, 3, 144, 144] float32 | `4ef9342824ff856cd517924ee3e50459ea073084b1120ab8eb232054409a0056` |
| `ref_logits.npy` | [8, 1000] float32 | `709aef689a5477505e2fb26f7758ef8758ebfb9f25631eab924150ba0122cf4c` |

| Generated with | |
|---|---|
| torch | 2.15.0 (CPU) |
| numpy | 2.5.5 |
| Python | 3.13.1 |
| Platform | macOS 27.2.1 arm64 |
| argmax per input | 955, 599, 971, 955, 599, 955, 109, 955 |

## Deviations from upstream

Same as upstream: 55 epochs with the warm-up and cosine schedule per update, batch 64, SGD with
momentum 0.9 (the value in `transfer.yaml`), no weight decay, no dropout, 128 px images with the same
augmentation, the partial last batch dropped, and a FLOAT32 head.

| What | Upstream | Here | Why |
|---|---|---|---|
| Starting network | the int8 graph `mbv2-w0.35.pkl` | the float zoo checkpoint, BN folded into the convs at export (float64, rounded once to float32) | both sides load the same bytes, and the FLOAT32 arm needs a float network |
| Normalisation | mean 0.5, std 1/255 (inputs ±127.5) | mean 0.5, std 0.5 (inputs in [−1, 1]) | what the float checkpoint was evaluated with |

The full test split is scored at epochs 10, 20, 30, 40, 50 and 55. The loss printed every epoch covers
only its first 256 images and is a monitor only. `final.test_acc` in a log is the last scored epoch's.

Every logged loss is limited: both programs log −log(max(p, 1e-7)) per sample, where p is the probability
of the right class, so a confident wrong prediction counts 16.1 at most. The limit is in C's loss
function, and the twin computes its logged losses the same way. It does not touch the training: the
gradients on both sides are those of the unlimited cross-entropy. Both programs end a run as diverged after
an epoch whose training loss or per-epoch monitor loss is not finite; the twin checks the unlimited training
loss.

Each seed changes the head's initial weights, the data order and augmentation, and the stochastic
rounding. The backbone always starts from the same checkpoint.

## Quantization per arm

"SYM" is symmetric fixed point, "ASYM" has a zero point, "BFP" (block floating point) gives each group of
values a shared power-of-two exponent. A *wire* is the tensor between two layers; a *gradient wire* is
the same in the backward pass.

| | `float32` | `sym8` | `asym8a` | `bfp` |
|---|---|---|---|---|
| Conv weights | FLOAT32 | SYM, 8 bit, one scale per output channel | as `sym8` | BFP, 8-bit mantissa and 8-bit exponent, one exponent per output channel |
| Conv biases | FLOAT32 | SYM_INT32 limited to 16 bit, one scale | as `sym8` | BFP, 16-bit mantissa, one exponent |
| Forward wires | FLOAT32 | SYM, 8 bit, packed, one scale | ASYM, 8 bit, packed, one scale and zero point | BFP, 8-bit mantissa, one exponent per 16 values |
| Gradient wires | FLOAT32 | SYM, 8 bit, packed | SYM, 8 bit, packed | as the forward wires |
| Arithmetic of convs, ReLU6, ADD, pooling | FLOAT32 | integer (`ARITH_SYM_INT32`) | integer (`ARITH_SYM_INT32`) | `ARITH_BFP` |
| Input | as it is | a first layer converts it to the forward wire format | same | same |
| Head (Linear, Softmax) | FLOAT32 | FLOAT32 weights, arithmetic and output; the gradient it passes back is on the arm's gradient wire | same | same |
| Weight gradients, momentum, optimizer arithmetic | FLOAT32 | FLOAT32 | FLOAT32 | FLOAT32 |

- **Rounding:** the forward pass rounds to nearest. In the quantized arms the backward pass (gradient
  wires, weight and bias gradients) and the write-back of updated weights round stochastically. The one
  exception is the sum of two gradients at a residual block, see "Rounding at the residual merges".
- Weights and biases are loaded in FLOAT32 and then converted. Under `last2` the frozen layers are
  quantized too.
- Every run trains with one arena for activations and gradient wires, planned by their lifetimes
  (`REMAT_PLAN_LIVENESS`).

### Rounding at the residual merges

The quantized arms round stochastically in the backward pass (the gradients passed back, the weight
and bias gradients); the forward pass rounds to nearest. One place stays round-to-nearest: where a
wire feeds two layers (a residual block's input feeds the block and its skip), its gradient is the
sum of both, and that sum always rounds to nearest without an RNG key, so every recompute plan gives
the same bits (`docs/conventions/arithmetic-sym.md`).

## Upstream reference numbers

MCUNetV3's numbers ([arXiv 2206.15472](https://arxiv.org/abs/2206.15472)), as the paper reports them:

| Number | Source | What it stands for |
|---|---|---|
| Flowers 85.53 %, Pets 77.41 % | Table 2 (appendix B) | MobileNetV2-w0.35 in int8 with QAS; mean of 3 runs; the sparse update scheme searched under 100 KB of analytic memory |
| fp32 73.3 %, int8 with QAS 73.5 %, int8 without QAS 64.9 % | Table 1 | another network, MCUNet-5FPS; only the last two blocks are trained; SGD with momentum; mean of 8 datasets |
| full update 2939 KB, sparse update 141 KB | Figure 10(a) | peak memory of MobileNetV2-w0.35, int8, batch 1; the 141 KB are sparse update plus operator reordering. The paper does not say whether this is the update scheme of the accuracy table (Table 2) |

## Memory report

`MBV2_MEM=1` turns a training run into one epoch of 4 updates at micro-batch 1, on the first 4 batches of
epoch 0's file. It needs the `ODT_MEM_PROFILE` build (preset `examples_release_memprofile`), scores no test
split and adds a `memory` block to `c.json` (keys in `MemoryLog`, `examples/_shared/log_schema.py`). All
figures are bytes, measured on the host:

- `ram_total_b` = `train_heap_peak_b` (the heap peak of the training steps, without the dataset and the
  loaders' index arrays) + `io_b` (one input image in the arm's format, and its label) + `stack_peak_b`.
  Static data and firmware are not counted.
- The image of a quantized arm is counted at 8 bit: 49,152 B, for bfp plus its exponents. This program
  itself reads a FLOAT32 image and converts it in the first layer. A port that keeps this unchanged holds
  196,608 B for the image, not 49,152 B.
- `stack_peak_b` holds the call frames. In `sym8` and `asym8a` it also holds the float copies of a conv
  bias (SYM_INT32) that the optimizer step stages on the stack; the step updates every other quantized
  parameter chunk by chunk on a fixed stack. The kernels' scratch memory is in the heap figure.
- Two parts of `ram_total_b` would not be on a microcontroller. `host_pack_b`: the FLOAT32 matrix product,
  which the head uses in every arm, packs its operands into a buffer that exists only on 64-bit hosts.
  `io_arena_overlap_b`: the arena of a quantized arm can hold the converted input image at its peak, and
  `io_b` counts the same bytes again.
- `mcu_total_b` is the sum of the parts by formula; `reconciliation_gap_b` is what the measured heap holds
  beyond it.
- `store_all_*` are the sizes of the `REMAT_PLAN_STORE_ALL` plan, next to the `LIVENESS` plan the run uses.

## How to run

`$MBV2_ROOT` is a folder for data and weights. The training streams of one seed take about 14.4 GiB
for both datasets: 55 epoch files per dataset, uint8 at 3 x 128 x 128.

1. **Weights.** Download the two files of the zoo model (URLs and checksums above) into one folder and
   export them once per class count:

   ```bash
   uv run examples/mbv2_finetune/export_weights.py --zoo <folder> --out $MBV2_ROOT/weights/102 --classes 102
   uv run examples/mbv2_finetune/export_weights.py --zoo <folder> --out $MBV2_ROOT/weights/37 --classes 37
   ```

   `--seeds` (default `0`) selects the heads to write, one per seed; `--check-ref <folder>` checks the
   export against the reference logits above.

2. **Data,** for `flowers` and for `pets`; `--seeds` (default `0`) takes a range such as `0-2`:

   ```bash
   uv run --with scipy examples/mbv2_finetune/prepare_data.py --root $MBV2_ROOT --dataset flowers \
       --parts test,train --seeds 0 --epochs 55 --jobs 16 --download
   ```

3. **C program and its stack.** The smoke mode makes one training step and prints a line with
   `stack_peak_b`. Repeat the last command for the arms `sym8`, `asym8a` and `bfp`. The file is in
   `logs/`, which version control ignores.

   ```bash
   cmake --preset examples_release
   cmake --build --preset examples_release --target train_c_mbv2
   mkdir -p examples/mbv2_finetune/logs
   MBV2_SMOKE=1 MBV2_ROOT=$MBV2_ROOT MBV2_DATA=pets MBV2_ARM=float32 \
       build/examples_release/examples/mbv2_finetune/train_c_mbv2 | grep SMOKE \
       >> examples/mbv2_finetune/logs/smoke.txt
   ```

4. **Training.** One run per dataset, arm, scheme and seed. `MBV2_LR` is required and has no default:
   it is the base LR of the warm-up + cosine schedule (upstream's paper LR is 0.0025, see the recipe
   table). The C program writes `<MBV2_OUT>/c.json`, the twin `<MBV2_OUT>/pytorch.json`, both in the log
   schema of `examples/_shared/log_schema.py`. Before real-size runs, raise the shell's stack limit
   to at least twice the largest `stack_peak_b` of the smoke runs, and to no less than 8 MiB
   (`ulimit -s`, in KiB); the program prints the limit it got (`stack_rlimit`).

   ```bash
   MBV2_ROOT=$MBV2_ROOT MBV2_DATA=flowers MBV2_ARM=sym8 MBV2_SCHEME=full MBV2_SEED=0 \
       MBV2_LR=<lr> MBV2_OUT=<folder> build/examples_release/examples/mbv2_finetune/train_c_mbv2
   MBV2_ROOT=$MBV2_ROOT MBV2_DATA=flowers MBV2_SCHEME=full MBV2_SEED=0 MBV2_LR=<lr> MBV2_OUT=<folder> \
       uv run examples/mbv2_finetune/train_pytorch.py --device cuda
   ```

   Other knobs, the same on both sides: `MBV2_EPOCHS` (55), `MBV2_WARMUP_EPOCHS` (5), `MBV2_BATCH` (64),
   `MBV2_MICROBATCH` (rows per forward/backward, must divide the batch; C default 1, twin default the
   batch; the quantized arms run at 1 only), `MBV2_DROPOUT` (0), `MBV2_WEIGHTS`, `MBV2_ARCH`, and
   `MBV2_STEP_TRACE=1` (`step_losses.npy`, one batch-mean loss per update).

5. **Memory run** (see "Memory report"):

   ```bash
   cmake --preset examples_release_memprofile
   cmake --build --preset examples_release_memprofile --target train_c_mbv2
   MBV2_MEM=1 MBV2_ROOT=$MBV2_ROOT MBV2_DATA=pets MBV2_ARM=sym8 MBV2_SCHEME=full MBV2_LR=0.0025 \
       MBV2_OUT=<folder> build/examples_release_memprofile/examples/mbv2_finetune/train_c_mbv2
   ```

The check modes of `train_c_mbv2`: `MBV2_SMOKE=1` (step 3) and `MBV2_FORWARD_DUMP=<n>`, which writes the
head's logits for the first `n` test images to `<MBV2_OUT>/logits.npy`.

Each run prints one `epoch_file <epoch> <name> fnv1a64=<hash>` line per epoch file it loads, and `c.json`
records the compiler (`config.toolchain`), so a log shows which data and which build it came from.

### Peak memory and run time of a whole run

The commands run from the repository root. Run one process at a time on an otherwise idle machine of the
kind the runs will use. `measure` trains two epochs and reads the peak memory of the process from outside.
Two epochs are enough: the last epoch always scores the full test split, which sets the peak. They need
`MBV2_WARMUP_EPOCHS` of 1 or 0, because the warm-up must be shorter than the run and its default is 5.

```bash
BIN=build/examples_release/examples/mbv2_finetune/train_c_mbv2
M=examples/mbv2_finetune/logs/measure

measure() {  # dataset arm scheme micro-batch
  out=$M/$1-$2-$3-mb$4; mkdir -p $out
  MBV2_ROOT=$MBV2_ROOT MBV2_DATA=$1 MBV2_ARM=$2 MBV2_SCHEME=$3 MBV2_MICROBATCH=$4 MBV2_LR=0.0025 \
  MBV2_EPOCHS=2 MBV2_WARMUP_EPOCHS=1 MBV2_STEP_TRACE=1 MBV2_OUT=$out \
  uv run --frozen python - $out $BIN <<'EOF'
import json, resource, subprocess, sys
out, binary = sys.argv[1:]
with open(f"{out}/console.txt", "w") as console:
    subprocess.run([binary], check=True, stdout=console, stderr=console)
rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss  # KiB on Linux, bytes on macOS
train, scored = (e["wall_s"] for e in json.load(open(f"{out}/c.json"))["epochs"])
print(f"{out}: train_rss_peak_kb {rss // (1024 if sys.platform == 'darwin' else 1)} "
      f"run_s {49 * train + 6 * scored:.0f} (epochs {train:.1f} s, {scored:.1f} s)")
EOF
}
```

```bash
for data in flowers pets; do
  for mb in 1 8 16 64; do measure $data float32 full $mb; done
  for arm in sym8 asym8a bfp; do measure $data $arm full 1; done
done
```

- `run_s` is an estimate for 55 epochs: 49 that only train and the 6 that also score the test split. It
  leaves out the start of the program and the loading of the first epoch's file.
- `measure <dataset> <arm> last2 1` gives the figures of the `last2` scheme.

**The micro-batch of C FLOAT32.** A FLOAT32 run may use any micro-batch that divides the batch: with BN
folded, no layer mixes samples, so only the order of the sums changes. To compare a micro-batch with 1,
compare the per-update losses of two `measure` runs:

```bash
compare_micro_batch() {  # dataset micro-batch
  uv run --frozen python - $M $1 $2 <<'EOF'
import sys
from pathlib import Path
import numpy as np
root, data, m = Path(sys.argv[1]), *sys.argv[2:]
a, b = (np.load(root / f"{data}-float32-full-mb{x}" / "step_losses.npy") for x in ("1", m))
print(f"{data} micro-batch {m}, loss of updates 0 to {len(a) - 1}: "
      f"largest relative gap {np.max(np.abs(a - b) / a):.1e}")
EOF
}

for data in flowers pets; do
  for mb in 8 16 64; do compare_micro_batch $data $mb; done
done
```

The loss of every update covers the earlier updates too: each loss depends on all updates before it.

### On a cluster

- **Memory request:** per run the `train_rss_peak_kb` that `measure` reports for its arm, plus the process
  that starts it.
- **Checkout:** use one that nothing else changes, and start the twin with `uv run --frozen`, so that uv
  does not touch `uv.lock`.
- **Time limit:** a run has no checkpoint and restarts from zero, so the limit must be longer than one whole
  run (`run_s` from `measure`).
