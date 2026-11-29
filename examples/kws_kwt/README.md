# kws_kwt — KWT-1 keyword spotting, PyTorch twin

KWT-1, the Keyword Transformer (Berg, O'Connor, Cruz, "Keyword Transformer: A Self-Attention
Model for Keyword Spotting", Interspeech 2021), on Speech Commands with a PyTorch twin. The twin
is written from the paper and the reference code
([ARM-software/keyword-transformer](https://github.com/ARM-software/keyword-transformer) at
`237e4097`, below "the reference"), not from the C program.

```
input  [N, 40, 98] (data A: MFCC coefficients x frames) -> SpecAugment -> transpose [N, 98, 40]
proj   Linear(40 -> 64, bias) per frame          (C: Conv1d(40 -> 64, k1, bias))
tokens class token first, + position embedding   -> [N, 99, 64]
block x12 (post-norm):
  a = self-attention(x)   1 head, d 64, Q/K/V no bias, out projection with bias, scores / sqrt(64)
  x = LayerNorm(x + a)    eps 1e-6
  f = Linear(64 -> 256) -> GELU (exact) -> Linear(256 -> 64)
  x = LayerNorm(x + f)    eps 1e-6
head   token 0 -> Linear(64 -> 12) -> softmax (in the loss; no final LayerNorm)
```

607,308 parameters for 12 classes (per block 49,792; projection 2,624; position embedding 6,336;
class token 64; head 780). The reference's own KWT-1 summary
(`models_data_v2_12_labels/kwt1/model_summary.txt`) prints the same total.

| file | what |
|---|---|
| `train_pytorch.py` | the PyTorch twin; `--check` asserts the parameter count and the LR schedule, `--export-init DIR` writes the start for same-start |

## Data

Data A, the paper's 12 classes, written by `KWS_CLASSES=12 uv run examples/kws_mfcc/prepare_data.py`
into `examples/kws_mfcc/data/12class_paper/` (see `examples/kws_tcresnet8/README.md`): 40 MFCC,
[40, 98], 36,923 training samples. The twin uses the data as stored (no normalisation); the
reference's normaliser is the identity too (below).

## Knobs (environment variables)

| variable | default | meaning |
|---|---|---|
| `KWS_DATA_DIR` | required | a directory with `{train,val,test}_{x,y}.npy` |
| `KWT_SEED` | 42 | initialisation and sample order (the C trainer's keyed shuffle) |
| `KWT_MICROBATCH` | 512 | rows per forward/backward call; must divide the batch of 512. LayerNorm has no batch statistics, so it changes only the summation order |
| `KWT_STEPS` | the schedule's total | stop after this many updates; the schedule keeps its full length, so a short run is a prefix of a full one |
| `KWT_OUT` | `examples/kws_kwt/logs` | where `pytorch.json` goes (schema: `examples/_shared/log_schema.py`) |
| `KWT_SPECAUG` | unset | a directory holding `masks_seed<KWT_SEED>.npy`, the SpecAugment stream of `examples/_shared/spec_augment.py`; a missing file, or one of another split size or with fewer epochs than the run, stops the twin before training |
| `KWT_DEVICE` | `cuda` if present | twin only: `cuda` or `cpu`. FLOAT32 throughout (TF32 off) |
| `KWT_SAME_START` | unset | C only (the same-start mode, a later step) |

## Recipe

| | value | reference |
|---|---|---|
| optimizer | AdamW, LR 1e-3, weight decay 0.1; two groups, no decay for biases, LayerNorm scale/shift, class token, position embedding | `train/train.py:118-121` (`exclude = ["pos_emb", "class_emb", "layer_normalization", "bias"]`) |
| betas / eps | 0.9 / 0.999 / 1e-7 | HF `AdamWeightDecay` defaults (`transformers/optimization_tf.py:191-204`, v4.2.0; `requirements.txt` does not pin a version) |
| batch | 512 | `train.sh:25` |
| schedule | per update j: 1e-3 · min(1, j / 720) · (cos(π j / 23,040) + 1) / 2; 320 epochs × 72 updates | `train/train.py:162-167, 192-193` |
| loss | cross-entropy, label smoothing 0.1 | `train/train.py:104` |
| init | truncated normal (σ 0.02, cut at 2σ), zero bias, LayerNorm 1/0 | `transformer_utils.py:43-46, 89-91, 142-146`, `kws_transformer.py:185` |
| dropout | 0 | KWT-1's own `flags.txt` (`dropout1=0.0`); `train.sh:45` |
| augmentation | SpecAugment only, from the shared stream | below |
| evaluation | final-step test accuracy | `train/train.py:280-303` (`accuracy_last.txt`) |

## What the reference does (Step 1 of the twin)

- **Output projection bias: yes.** `combine_heads = Dense(embed_dim, ..., bias_initializer=Zeros())`
  keeps Keras's default `use_bias=True` (`transformer_utils.py:46`); Q/K/V have `use_bias=False`
  (`:43-45`). Hence 607,308, not 606,540.
- **AdamW constants.** `AdamWeightDecay(learning_rate=0.05, weight_decay_rate=0.1, exclude_from_weight_decay=...)`
  (`train/train.py:121`) leaves betas and eps at the HF defaults 0.9, 0.999, 1e-7
  (`optimization_tf.py:194-196`); the `--optimizer_epsilon` flag (1e-8) only reaches plain Adam
  (`train/train.py:108`). The decay is `var -= lr · wd · var` before the Adam update
  (`optimization_tf.py:221-227, 247-251`), as torch's AdamW does.
- **Epsilon form.** The update is Keras Adam's: `lr_t = lr · sqrt(1 − β2^t) / (1 − β1^t)`, then
  `var -= lr_t · m / (sqrt(v) + eps)` (TF 2.4 `keras/optimizer_v2/adam.py:137-143`, docstring
  "epsilon hat", `:59`). Torch and the C AdamW add eps to sqrt(v̂) instead, i.e. the reference's
  eps is the torch eps scaled by sqrt(1 − β2^t). Deviation list.
- **Step counter at the first update: 1, not 0.** The loop runs `training_step` 0 .. 23,438;
  step 0 only evaluates, and the first update runs at `training_step = 1`
  (`train/train.py:171-197`), so its LR is lr / warmup. Adam's own counter (`iterations`,
  0 at the first update, `adam.py:137`) drives only the bias correction. The twin and the C side
  run update 0 at LR 0 (the plan's ruling); deviation list.
- **Warm-up length.** `warmup_steps = int(num_train / batch_size · warmup_epochs)`
  (`train/train.py:167`), which is 721 on data A; here 10 × 72 = 720 whole batches.
- **Dropout.** The flag defaults to 0.1 (`kws_transformer.py:66-71`); the reference's KWT-1 run
  used 0 (`models_data_v2_12_labels/kwt1/flags.txt`: `dropout1=0.0`), as does `train.sh:45`.
  The twin has no dropout.
- **Where SpecAugment acts.** Inside the model's `SpeechFeatures` front end, after the MFCC (DCT)
  and the normaliser, in training only (`layers/speech_features.py:153-160, 241-244`). The
  normaliser gets no mean/stddev (`kws_transformer.py:127-129` passes `get_params(flags)` only),
  so it is the identity (`layers/normalizer.py:33-39`). Fill value and axes: see
  `examples/_shared/spec_augment.py`.
- **Other.** GELU is exact (`approximate_gelu` defaults to False, `kws_transformer.py:90-94`);
  attention scores are divided by sqrt(head dim) (`transformer_utils.py:51-52`); post-norm
  (`:112-118`); the head reads token 0 with no final LayerNorm (`:189`, `kws_transformer.py:183-186`).
  KWT-1 itself uses `mlp_dim=256` (`flags.txt`; the README table's 128 is a typo, the 607K count
  needs 256).

## Deviations from the paper and the reference

Any accuracy from this example is quoted with these:

- Data A: our split, synthetic silence, unknown subsampled to one class's size, torchaudio MFCC
  (the reference: its own split and a TF MFCC front end on 80 mel bins).
- SpecAugment only, as a precomputed per-sample stream; no time shift, resampling or background
  noise. The reference draws one mask set per batch.
- 23,040 updates (320 epochs × 72) instead of 23,438; warm-up 720 instead of 721.
- Update 0 runs at LR 0; the reference's first update runs at lr / warmup (one-step shift of the
  whole schedule).
- AdamW eps 1e-7 in the torch form (added to sqrt(v̂)), not Keras's epsilon-hat form.
- Final-step accuracy, mean ± std over 10 seeds (the paper: mean of 3).
- No distillation.

## Same-start export

`--export-init DIR` writes the initial parameters as float32 `.npy`, one file per tensor:
`proj.weight` [64, 40, 1] (the C Conv1d k1 layout) and `proj.bias`; `embed.class_token` [64] and
`embed.pos_emb` [99, 64]; per block `block<i>.att.wQkv` [64, 192] (columns Q | K | V,
y = x · W), `block<i>.att.wOut` [64, 64] (y = x · W), `block<i>.att.bOut`, and
`block<i>.{ln1,ffn1,ffn2,ln2}.{weight,bias}`; `head.{weight,bias}`. The FFN and head weights
keep torch's [out, in], the C Linear layout.

## Anchor rungs (twin, GPU)

Each rung changes one thing, so the gap to the paper's 97.72 % splits into causes. Final-step test
accuracy [%], mean ± std (ddof 1) over seeds 0-9, 23,040 updates each.

| rung | what | test accuracy | min / max |
|---|---|---|---|
| R0 | data A, no augmentation | 93.94 ± 0.35 | 93.27 / 94.44 |
| R1 | data A + the SpecAugment stream (the C recipe) | 97.39 ± 0.24 | 96.91 / 97.85 |
| paper | the reference's data and full augmentation, mean of 3 | 97.72 | |

Built from commit `c45e4464` (`feat(examples): KWT-1 PyTorch twin`); torch 2.11.0+cu130 on an
RTX 4080 SUPER, FLOAT32 (TF32 off), micro-batch 512, one run at a time (≈ 15.2 min per run; three
side by side were slower per run-epoch). R1 is 0.33 pp below the paper, within the deviations
above, so the full-augmentation rungs (R2: data A's waveforms + the paper's online augmentation;
R3: the reference's own split and front end) were not run.

Without augmentation the transformer trails the TC-ResNet8 twin on the same data (96.30 ± 0.19, A / full,
`examples/kws_tcresnet8/README.md`) by 2.4 pp; SpecAugment closes that and more (+3.45 pp).
