# Feature Matrix

Snapshot of what the C framework can do today, per subsystem. This is a
**living reference** — update it when a layer/optimizer capability lands or a
gate is lifted. Every row was re-audited against source on 2026-10-03 (develop
`268f73a0`); issue numbers point at the tracking work. Legend: ✓ = supported ·
~ = supported via a fallback (see note) · ✗ = not supported / gated · – = not
available for this layer type (FLOAT32-only layer, or no parameters to train) ·
n/a = not applicable (e.g. layer has no parameters).

Central axis: **arithmetic (compute) and storage are independent knobs.** A layer
declares compute per op as a by-value `arithmetic_t {ARITH_FLOAT32 | ARITH_SYM_INT32 |
ARITH_BFP, roundingMode}` (`forwardMath`, GEMM family also `weightGradMath`/`biasGradMath`,
dx op `propLossMath`); storage is the produced-wire `quantization_t*`
(`outputQ`/`propLossQ`) and the grad-storage knobs. `SYM_INT32` is a **compute** format,
never durable grad storage (#261 — design policy, not gated in code: `gradInitSymInt32`
is public and `accumulateOut` keeps a discouraged SYM_INT32-target arm); `SYM`/`ASYM`
are packed **storage** formats. `BFP`
(block-floating-point, epic PR1–PR7) is a packed **storage** format that — unlike
`SYM`/`ASYM` — also has a native **compute** arithmetic: since epic PR2,
`arithmeticFromQuantization` derives `ARITH_BFP` for BFP storage (the documented breaking
change over PR1's `ARITH_FLOAT32` float bridge), and `ARITH_BFP` runs the GEMM-family
**forward** (Linear/Conv1d/Conv1dTransposed) natively with both operands blocked. Since
epic PR3, `ARITH_BFP` also runs the GEMM family's **backward** natively
(`weightGrad`/`biasGrad`/`dx`), and BFP grad/optimizer-state storage is a per-tensor-only
knob (`gradInit`/`initMomentStates`/PPCA state, all reject a grouped
BFP template, #300 axis); fake-quant BFP training (pin the math slot(s) to
`ARITH_FLOAT32` explicitly) remains available end to end as an alternative, not a
workaround. Since epic PR4 the weight-less layers join in: pools run `ARITH_BFP`
natively, Relu/Flatten are packed-domain transparent, Dropout bridges through float,
and MSE/CrossEntropy have BFP fake-quant arms — so a whole conv/pool/activation model
can run on ONE uniform BFP wire config. Since epic PR5 the norms run natively too:
LayerNorm/GroupNorm `ARITH_BFP` forward AND backward (float32 stats/normalize/affine
from exact dequants, one pack at the produced wire —
`docs/conventions/arithmetic-bfp.md` §5.8), so a uniform-BFP model CONTAINING norms
trains end to end with no pins. Active training paths are FLOAT32 and SYM_INT32
end to end, plus BFP native forward+backward; packed SYM/ASYM serve as param (GEMM
family, requantize route), grad and optimizer-state storage. BOOL storage (masks
only) and grouped grad/optimizer-state templates (SYM/ASYM/BFP) are unsupported.

## Layers (`layerType_t`, 23 total)

| Layer | Trainable | FLOAT32 arith | SYM_INT32 arith | BFP arith | Quant params | Quant grads | (De)serialize |
|---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| `LINEAR` | ✓ | ✓ (last axis, rank ≥ 2) | ✓ native (all 4 ops, rank 2) | ✓ native (all 4 ops, rank 2) | ~ requantize path (#270) | ✓ SYM/ASYM/BFP | ✓ |
| `CONV1D` | ✓ (weight norm: see notes) | ✓ | ✓ native (all 4 ops) | ✓ native (all 4 ops) | ~ requantize path (#270) | ✓ SYM/ASYM/BFP | ✓ (not weight-normed) |
| `CONV1D_TRANSPOSED` | ✓ | ✓ | ✓ native (all 4 ops) | ✓ native (all 4 ops) | ~ requantize path (#270) | ✓ SYM/ASYM/BFP | ✓ |
| `CONV2D` | ✓ | ✓ | ✓ native (all 4 ops) | ✓ native (all 4 ops) | ~ requantize path (#270) | ~ SYM/ASYM/BFP (BFP pinned; SYM/ASYM: the shared funnel ACC, untested on Conv2d) | ✓ |
| `LAYERNORM` | ✓ | ✓ | ✓ native fwd, ~ float-core bwd | ✓ native (fwd+bwd) | ~ SYM_INT32/BFP | ~ SYM/ASYM/BFP (SYM_INT32/BFP bwd only) | ✓ |
| `GROUPNORM` | ✓ | ✓ | ✓ native fwd, ~ float-core bwd | ✓ native (fwd+bwd) | ~ SYM_INT32/BFP | ~ SYM/ASYM/BFP (SYM_INT32/BFP bwd only) | ✓ |
| `BATCHNORM1D` | ✓ (affine) | ✓ | – FLOAT32 only | – FLOAT32 only | – | – | ✓ |
| `RELU` | – | ✓ | ✓ scale-transparent (SYM_INT32, packed SYM, ASYM: clamps at the zero point; the factories run a packed wire on codes) | ✓ packed-transparent | n/a | n/a | ✓ |
| `RELU6` | – | ✓ | ✓ scale-transparent (ceiling code `round(6/s)`; packed SYM, ASYM: `[z, z + c6]`) | ✓ packed-transparent (per-block ceiling) | n/a | n/a | ✓ |
| `SOFTMAX` | – | ✓ | ~ dequant-to-float | ✓ native (fwd+bwd, i-exp + shift knob) | n/a | n/a | ✓ |
| `GELU` | – | ✓ (exact erf form, not tanh) | – not yet (fails fast) | – not yet (fails fast) | n/a | n/a | ✓ |
| `CLS_POS_EMBED` | ✓ (class token + position table, `PARAM_ROLE_EMBEDDING`) | ✓ ([N, D, T] → [N, T + 1, D]; trunc-normal init) | – not yet (fails fast) | – not yet (fails fast) | ~ requantize path (untested) | ~ the shared funnel ACC (untested) | ✓ |
| `SELECT_TOKEN` | – | ✓ scale-transparent copy ([N, T', D] → [N, D], row `tokenIndex`; dx scattered into zeros) | – not yet (fails fast) | – not yet (fails fast) | n/a | n/a | ✓ |
| `LAST_STEP` | – | ✓ scale-transparent copy outside the funnel ([N, C, T] → [N, C], time step T − 1; dx written into zeros) | ✓ scale-transparent code copy (SYM_INT32, packed SYM, ASYM, per tensor: scale and zero point carried, dx filled with the zero code; table init checks the width both ways) | ✓ integer re-block, outside the funnel (fresh exponents per destination group, the destination's rounding; the wires' groupings and widths may differ) | n/a | n/a | ✓ |
| `MULTI_HEAD_ATTENTION` | ✓ (fused `wQkv` [D, 3D], `wOut` [D, D], both y = x · W; optional Q/K/V and out biases) | ✓ ([N, T, D], softmax(Q Kᵀ / √dh) V per head, no mask; saved state in factory buffers sized for `maxRows`; store or recompute probs; `REMAT_PLAN_STORE_ALL` or `REMAT_PLAN_LIVENESS`, not the recomputing plans) | – not yet (fails fast) | – not yet (fails fast) | ~ requantize path (untested) | ~ the shared funnel ACC (untested) | ✓ |
| `FLATTEN` | – | ✓ | ✓ scale-transparent (packed SYM, ASYM: byte copy, equal dtype and width) | ✓ packed-transparent | n/a | n/a | ✓ |
| `DROPOUT` | – | ✓ | ✓ scale-transparent (packed SYM, ASYM: dropped = zero point) | ~ float bridge (BFP D4) | n/a | n/a | ✓ |
| `MAXPOOL1D` | – | ✓ | ✓ native (fwd+bwd) | ✓ native (fwd+bwd) | n/a | n/a | ✓ |
| `AVGPOOL1D` | – | ✓ | ✓ native (fwd+bwd) | ✓ native (fwd+bwd) | n/a | n/a | ✓ |
| `ADAPTIVE_AVGPOOL1D` | – | ✓ | ✓ native (fwd+bwd) | ✓ native (fwd+bwd) | n/a | n/a | ✓ |
| `GLOBAL_AVGPOOL2D` | – | ✓ | ✓ native (fwd+bwd, AvgPool1d over H·W) | ✓ native (fwd+bwd; H·W a power of two) | n/a | n/a | ✓ |
| `QUANTIZATION` | – | converter node | converter node | converter node | n/a | n/a | ✓ |
| `ADD` | – | ✓ (merge node, two inputs) | ✓ native (fold onto a shared 2^k scale) | ✓ native (integer block alignment) | n/a | n/a | ✓ |

Notes on the qualified cells:

- **Conv1d padding** — `VALID`, `SAME` (TF-minimal), `EXPLICIT` (symmetric, PyTorch
  `padding=N`) and `CAUSAL`: `dilation·(K−1)` zeros on the left only, so output `t`
  reads inputs `≤ t·stride` and `L_out = ceil(L/stride)` (`= L` at stride 1) — the TCN
  padding for streaming data, PyTorch `F.pad(x, (d·(K−1), 0))` + `conv1d`, at any
  stride (stride > 1 follows that same rule). One geometry case, so FLOAT32, SYM_INT32
  and BFP forward/dW/dx all support it. Streaming caveat: with a FLOAT32 input wire and
  SYM_INT32 / BFP compute, the input is staged with one scale (BFP: one block exponent)
  over the whole input tensor, and a quantized output wire re-fits its scale over the
  whole output, so early outputs can change when later samples change; streaming
  bit-identity holds for FLOAT32 compute and for inputs that are already quantized,
  each with a FLOAT32 output wire. Conv2d and the pools reject `CAUSAL`; ConvT1d is
  VALID only.
- **Conv1d weight norm** — `conv1dInit_t.weightNorm = true` (Salimans & Kingma; PyTorch
  `weight_norm`, dim 0): per output channel `w = g · v / ||v||`, no eps. `v` takes the
  usual weight draw and `g = ||v||` (FLOAT32 `[Cout]`), so `w` starts equal to `v`. Every
  forward, eval included, rewrites `w` from `v` and `g`; every backward writes `dW` fresh
  into `w`'s grad buffer, then accumulates the `g` and `v` grads under `weightGradAccMode`.
  Weight-norm math is FLOAT32 only (its three funnel ops have no other arm); parameter
  storage FLOAT32 at build; a frozen layer is refused. The walk order is `v`
  (`PARAM_ROLE_WEIGHT`), `g` (`PARAM_ROLE_WEIGHT_NORM_G`), bias; `layerParameters` still
  returns `(w, bias)`. `serializeModel`, `deserializeModel`, `modelLoadStateDict` and
  `layerLoadWeights` refuse a weight-normed conv before they write or read anything (they hold
  `w` only); load `v` and `g` through `forEachTrainableParameter`.
- **FLOAT32 reductions** — batch/time/spatial float32 sums (Reduce mean/variance/sum of
  squares, incl. the float accumulation of the SYM/BFP variance; BatchNorm1d, LayerNorm and
  GroupNorm FLOAT32 backward sums; Linear/Conv1d/Conv1dTransposed/Conv2d FLOAT32 bias grads)
  use a fixed-order cascade sum (`PairwiseSum.h`: runs of 16, combined pairwise), error
  ~log2(N)·u instead of ~N·u, same addition count. GEMM inner products stay sequential.
- **`BATCHNORM1D`** (#460) — `[m, C]` / `[m, C, T]`, PyTorch `nn.BatchNorm1d`
  surface (affine, track_running_stats, momentum incl. None, eps; eps = 0 not
  representable). Statistics over the micro-batch `m` (Ghost-BN;
  `trainingRunOptions_t.microBatchSize`), running stats update once per
  `calculateGradsFn` call (`b/m` per step). Batch statistics need
  `n = m·T ≥ 2`; frozen = eval-mode BN; running buffers persist via the v6
  format and `modelLoadStateDictBuffers`. An untracked
  (`noRunningStats`) BatchNorm1d normalizes over its evaluation chunk, so its
  eval output depends on the chunk mates (chunks are consecutive samples and
  the eval loader is never reshuffled, so composition is deterministic). Every
  chunk -- the full one (`min(m, N)` rows) and the `N mod m` tail -- needs `>= 2`
  values per channel; `trainingRun` (before epoch 0) and the `evaluationEpoch*`
  entry points reject violations. Workarounds: track running statistics, set
  `evalMicroBatchSize` (or the entry points' `microBatchSize`) so every chunk
  has `>= 2` rows, or use rank-3 `[C, T >= 2]` samples.
- **`SYM_INT32 arith`** — *native* means an integer kernel selected by the op's
  `arithmetic_t.type` and routed through the `executeOp` funnel (raw int32 mantissas,
  width-restored at the producer). *scale-transparent* (Flatten/Dropout/Relu) bypasses
  the funnel and carries the wire scale through: Flatten copies int values verbatim,
  Dropout copies the surviving ones and folds `1/(1−p)` into the scale, Relu
  clamps/masks negative mantissas at an unchanged scale — what is
  transparent for Relu is the scale, not the codes. *dequant-to-float* (Softmax forward
  AND backward) converts operands to FLOAT32, computes, and requantizes — no integer
  arithmetic (the forward via the funnel's prologue/epilogue with a hardcoded
  `ARITH_FLOAT32` op, the backward outside the funnel). LayerNorm/GroupNorm *native* is
  the forward (int32 mantissa-sum stats via Reduce, funnel-routed); their SYM_INT32
  backward computes in float from dequantized operands and requantizes dx into the
  int32 `propLoss` itself, outside the funnel — only the dgamma/dbeta increments go
  through the funnel (ACC). Pools (`MAXPOOL1D`/`AVGPOOL1D`/
  `ADAPTIVE_AVGPOOL1D`) carry integer-exact funnel arms (#205): MaxPool selects
  mantissas (scale copy), AvgPool folds the constant divisor into the scale
  (`s_out = s_in/K`), AdaptiveAvgPool uses rounded integer division (half-away) at an
  unchanged scale — mechanics in `docs/conventions/arithmetic-sym.md`.
- **`BFP arith`** — *native* means an `ARITH_BFP` funnel kernel on the unpacked
  mantissa scratch (borrowed or staged operands, `docs/conventions/arithmetic-bfp.md`
  §5; norms §5.8). *packed-transparent* (Relu/Flatten) carries the per-group exponents
  verbatim outside the funnel by design (§5.7 — Relu's codes are clamped/masked, the
  GRID is what is transparent). *float bridge* = dequant → float compute →
  fresh-exponent repack (Dropout, BFP D4). *integer re-block, outside the funnel*
  (LastStep) shifts each picked code, in integers, onto a fresh exponent per
  destination group (§5.7 "LastStep re-block", the BFP D8 deviation). Softmax is
  native on BOTH sides since epic PR6 (§5.9): an INTEGER forward pipeline (I-BERT
  i-exp on a fixed `2^-14` work grid, fed by a block-alignment shift) plus one
  funnel backward op that recomputes the forward from the logits;
  `softmaxSetBfpExpShiftRounding` picks
  the rounding of the integer shift sites (TRUNC default, orthogonal to
  `roundingMode_t`, not serialized). Both BFP arms take a single row only (`[N]` or
  `[1, N]`; more rows fail fast, #152, §5.9 R-S7). Its FLOAT32/SYM backward arms run
  outside the funnel and therefore still reject BFP wires.
- **`QUANTIZATION`** is a pure storage-to-storage conversion node (`executeConvert`,
  conversionMatrix), not an arithmetic layer — it deliberately changes dtype/scale.
- **Quant params** — trainable weight/bias storage. The Linear/Conv factories allocate
  FLOAT32 params only (`validateRandomInit` factory gate, by design — #270): random init is
  defined on floats, so non-FLOAT32 params on the GEMM family are reached by FLOAT32
  init followed by an in-place requantize (`requantizeTensorInPlace()`) — hence "~".
  That route reaches SYM_INT32 (`examples/mixed_width_mlp`), packed SYM/ASYM per-tensor
  or grouped (`train_c_har_classifier_sym`; the funnel converts them to the op's compute
  image, grouped weights only at the declared GEMM forward/dx and optimizer-update
  carrier positions) and BFP (`train_c_har_classifier_bfp`; required, since an
  `ARITH_BFP` GEMM op fail-fasts on non-BFP weights). **LayerNorm
  and GroupNorm** take the constant-fill route instead: gamma/beta may be allocated
  SYM_INT32 or BFP directly (no random-init gate — #270 covers RANDOM init, and the
  constant fills gamma = 1 / beta = 0 are exact grid points on any BFP grid), but
  SYM/ASYM are rejected by factory validation — hence "partial". BFP gamma/beta
  geometry is PR2-Decision-5-derived (BFP epic PR5): the factory honors the storage
  template's `groupSize` only, derives `numGroups` from the parameter's own element
  count, normalizes `groupSize == N` to the per-tensor `{1,0}` config, and fail-fasts
  on a non-divisor (`docs/conventions/arithmetic-bfp.md` §5.8 R-N6). BatchNorm1d
  params are FLOAT32-only. Tests
  that need fixture-built SYM_INT32-native params use the shared `BorrowedLayer.h`
  builders (`test/unit/support/`).
- **Quant grads** — the `weightGradStorage`/`biasGradStorage` knobs in `layerQuant_t`
  (plus `weightGradAccMode`/`biasGradAccMode`). Default is FLOAT32 everywhere; SYM and
  ASYM packed grad storage work for the six non-BatchNorm trainable layers
  (Linear/Conv1d/Conv1dTransposed/Conv2d/LayerNorm/GroupNorm; Conv2d through the same funnel
  ACC, without a Conv2d test; BatchNorm1d grads are FLOAT32-only) via `gradInit`→`getQLike` (BOOL rejected, #269). `gradInit` rejects a
  grouped SYM, ASYM or BFP template (grads are per-tensor, #300 axis; `deserializeParameter`
  likewise rejects a grouped SYM/ASYM grad record), and a SYM/ASYM/
  SYM_INT32 grad target wider than `ODT_SYM_GRAD_QMAXBITS` (16) fail-fasts at its first
  accumulate (`executeOp`'s ACC epilogue; no such width gate on the BFP arm). Accumulate
  epilogue: SYM target honors both `OUT_ACC_FIXED_SCALE`
  and `OUT_ACC_DYNAMIC_RESCALE`; ASYM honors `DYNAMIC_RESCALE` only. **LayerNorm/GroupNorm
  caveat**: packed/BFP grads are only writable on the SYM_INT32 and (since epic PR5)
  `ARITH_BFP` backward paths, whose dgamma/dbeta land through the funnel ACC — their FLOAT32 backward raw-casts grads (and the dx wire) and rejects
  packed AND BFP grad storage at the first backward (the #261 hole; the factory rules
  deliberately do not close it — `docs/conventions/arithmetic-bfp.md` §5.8 R-N6 gap
  (a)). **BFP grad storage (epic PR3 Task 6; norms epic PR5)** — a
  per-tensor-only (`{1,0}`) knob for the six trainable layers:
  Linear/Conv1d/Conv1dTransposed since epic PR3, Conv2d since the 2D stack
  (`testConv2dWeightGradBfpIntoBfpGradAccumulatesTwoCallsInIntegers`), LayerNorm/GroupNorm on their
  `ARITH_BFP` backward since epic PR5 (round trip pinned by
  `testBfpNormGradStorageAccumulatesAndSteps`). `gradInit`'s carrier
  gate accepts a per-tensor BFP template and rejects a grouped one ("per-tensor only,
  #300 axis" — mirrors the SYM/ASYM grouped-grad gates exactly, a scope decision, not a
  primitive limitation). The `accumulateOut` BFP-target arm backs both accumulate modes:
  `OUT_ACC_FIXED_SCALE` carries the existing grid or derives a fresh one from the
  increment on an all-zero-codes accumulator (and **aborts** on mantissa overflow, #227
  code-domain discipline); `OUT_ACC_DYNAMIC_RESCALE` re-derives a fresh per-group grid
  every call from the absmax of the post-increment sum (`|mant·oldScale + inc|`,
  value-domain, so it **clamps** per BFP D6 instead of aborting). Both modes reject a
  **non-finite increment** (BFP has no NaN/inf code, unlike the FLOAT32 grad path that
  keeps propagating one) and leave an **empty** target in the canonical zero state
  (#421). `optimizerZeroGrad`'s `BFP` arm resets exponents to bias (not just codes
  to zero) — hygiene restoring the canonical zero state (the SYM/ASYM `scales[0]=1.f`
  analog); the next `FixedGrid` accumulate keys on a codes-only all-zero scan, which
  the memset alone already satisfies. E2e pinned by
  `testBfpGradStorageTrainingAccumulatesAndSteps`,
  `test/unit/userAPI/UnitTestMultiLayerTraining.c`. Full contract:
  `docs/conventions/arithmetic-bfp.md` §5.6.
- **Trainable / freezing** — the seven ✓-parameter layer types (Linear/Conv1d/
  Conv1dTransposed/Conv2d/LayerNorm/GroupNorm/BatchNorm1d) support create-time **freezing**
  via the `trainable_t` tri-state (`TRAINABLE_FALSE`) on their init structs (#380 PR1,
  BatchNorm1d added #460): a frozen layer allocates no grad buffers, is invisible to
  the optimizer (skipped by count/collection/state allocation, see Optimizer below),
  and its backward computes only the dx wire — weight/bias grads are never touched. A
  frozen BatchNorm1d additionally behaves as eval-mode BN: it normalizes with its
  running statistics when tracked (batch statistics when untracked) and never updates
  them. Backward pruning
  (#380 PR2) is shipped: a layer's backward (and its trace `agrad`) runs exactly where
  `modelGradFlags` sets `runsBackward` — the layer has **non-frozen parameters**, or an
  input that needs a gradient (a `noAffine` BatchNorm1d has no parameters and never
  counts). A dx wire nobody needs is neither computed nor allocated; trace emits
  backward events only for the layers that run. On a chain this is the range from the
  deepest trainable layer to the top; in a DAG a frozen layer whose inputs need no
  gradient runs no backward even when a trainable layer has a lower node index. Leading
  non-param layers
  (Flatten/Pool/Dropout/Quant — the repo's standard model heads) no longer run
  backward at all, and their previously-fired `agrad` events (e.g. kws_raw's
  `pool0` probe) vanish from traces; fully-trainable param-first models save
  layer-0's previously wasted dx. The canonical pretrain → freeze → fine-tune
  flow (#380 PR3) ships as `examples/har_classifier/train_c_finetune.c`
  (`train_c_har_classifier_finetune`), enabled by the tolerant grad-presence
  deserialize (see Serialization).
- **Micro-batch scope** — the SYM_INT32/BFP columns hold at micro-batch size 1 only:
  training at `microBatchSize > 1` and evaluation at `evalMicroBatchSize > 1` require
  an all-FLOAT32 forward model (`stackGatherRequireFloat32Model`, fail-fast; #152,
  #468). Dropout trains at m > 1 when its caller-allocated mask holds m x per-sample
  elements, one independent draw per row (`testStackedDropoutTrainsWithMicroBatchMask`).
  A mask of any other count fails fast in training
  (`testStackedDropoutFailsFastOnItsMaskCount`); evaluation never reads the mask, so
  eval chunks of any row count work (`testStackedDropoutEvalIgnoresMaskWithShortLastChunk`).

### Graph topology

- **Model shape** — a `model_t` is a chain by default. Skip connections use a DAG: the
  graph builder (`ModelGraphApi.h`: `graphBegin` / `graphNode` / `graphMerge` /
  `graphFinish`) records each node's input wires as a CSR table and returns a `model_t`
  that points into the caller's storage. A graph that only spells a chain is normalised
  back to a chain. Invalid wiring fails at `graphFinish`.
- **`ADD`** — the merge node (`addLayerInit`): sums its two inputs, no parameters, in
  FLOAT32, SYM_INT32 (both inputs folded onto one power-of-two scale, int32 only) or BFP
  (integer block alignment). The config admits FLOAT32, SYM_INT32, SYM, ASYM or BFP wires
  (an `ARITH_BFP` slot writes a BFP or FLOAT32 wire), and training runs all five. The fan-out
  accumulate into a quantized gradient (a packed SYM or ASYM one through the SYM kernel) runs the
  same kernel under HALF_AWAY, so every remat plan gives the same bits. The fold caps its
  operands at 16 bits and reads an ASYM code minus its zero point at qBits + 1, so a remat init
  refuses, by wire, an ASYM 16 (or wider SYM-class) wire into an `ARITH_SYM_INT32` ADD or into
  an accumulate onto a SYM-class gradient.
- **Training** — a wire read by more than one node (fan-out) gets one gradient from
  each reader; the backward writes the first and sums the rest into it, so the
  gradient is complete before it flows past the fork.
- **Remat on DAGs** — every plan policy on `REMAT_HEAP` and `REMAT_ARENA`; a wire's
  lifetime ends at its last reader. A recompute plan trains bit-identical to STORE_ALL.
  `REMAT_PLAN_RETAIN_LIST` follows rule F (remat D64): it keeps every ACT that a node
  other than the next one reads (a skip or a branch point), and the build exits naming the
  ACT and its other reader when a mask drops one; under F a dropped run is recomputed from
  the kept ACT below it, as on a chain. A hand-written `REMAT_PLAN_SEQUENCE` is judged by
  the grammar and the checker only, so it may recompute outside F. Refused by name on a
  DAG: `inPlaceDx`, a merge or accumulate that mixes SYM-class and BFP wires, and an
  `ARITH_BFP` ADD with a non-BFP input.
- **Example** — `examples/har_classifier/train_c_residual.c`
  (`train_c_har_residual`): HAR with one skip connection, bit-parity checked against
  PyTorch in CI. Every frontier plan of it trains like STORE_ALL (`remat_conformance.py --example
  har_residual`); `kws_tcresnet8` (TC-ResNet8, three residual blocks with BatchNorm1d)
  and `har_tcn` (a dilated TCN, five residual levels) plan and train under recompute too;
  `kws_kwt` (KWT-1, two residual ADDs per transformer block) trains under LIVENESS.
- **2D CNN** — a MobileNetV2-style block (Conv2d stride 2 → ReLU6 → depthwise Conv2d →
  ReLU6 → pointwise Conv2d, residual ADD, GlobalAvgPool2d → Flatten → FLOAT32 Linear head,
  Softmax under CrossEntropy) trains end to end in FLOAT32 (matches PyTorch on every remat
  plan), SYM_INT32, packed SYM 8 (bit-identical to SYM_INT32 @8 at a quarter of its wire
  bytes), BFP and SYM8w + ASYM8a, each tracking PyTorch (`UnitTestCnn2dTraining`).
- **MobileNetV2-0.35** — `examples/mbv2_finetune` (`train_c_mbv2`) builds the 17-block network from a
  text file, loads the ImageNet weights with BatchNorm folded into the convs, and fine-tunes all
  layers or the last two blocks in FLOAT32, SYM 8, SYM8w + ASYM8a or BFP. In FLOAT32 it matches its
  PyTorch twin update by update on a three-block network (`test_mbv2_twin_parity.py`).

## Optimizer (`optimizerType_t`)

- **Two optimizer types**: `SGD_M` and `ADAM_W` (#328). The plain-`SGD` enum value
  and its unreachable code arm were deleted earlier (#308). `sgdMCreateOptim` is the
  only public SGD factory; passing `momentumFactor == 0.0f` is how a caller gets plain
  SGD, not a separate type: the factory allocates **no** momentum-state buffers in
  that case (`optim->states == NULL`) and `sgdStepM` runs a single stateless update
  op per parameter instead of the two-op momentum path (mathematically identical at
  momentum 0).
- **Ownership**: a layer owns its parameters, and a `parameter_t` belongs to exactly one layer
  (no sharing or tying between layers); the optimizer borrows the trainable ones from
  creation until `freeOptim` (the trainable set is fixed at creation). `freeOptim` frees only
  its own state tensors and arrays and never touches a parameter, so the model stays usable
  after it (a new optimizer can be built over it) and the two may be freed in either order;
  the rule is that the optimizer is not stepped or used after any of its layers is freed.
  Teardown of a trained model is `freeOptim` and `free<Type>Layer` for every layer, frozen or
  not.
- **AdamW** (`adamWCreateOptim(lr, beta1, beta2, eps, weightDecay, model,
  momentQuant, updateMath)`, torch.optim.AdamW-faithful (documented-order replication;
  torch cross-checked to ≤1 ulp)) — weight decay is
  **decoupled** (`param *= 1 - lr*wd`), unlike SGD's coupled L2 (`grad += wd*param`).
  `beta1`/`beta2`/`eps`/`weightDecay` are stored **double**; every per-step scalar
  (`1-beta1`, `1-beta2`, the bias corrections, `-(lr/bc1)`, `1-lr*wd`) is composed in
  double and cast to float exactly once at the kernel-call boundary, mirroring
  PyTorch's own python-double composition — float-stored betas lose `1-beta` bits
  unrecoverably. The step is an op-for-op replication of torch's single-tensor
  AdamW sequence over the `PointwiseFused` primitives via three `executeOp` kernels
  (m: lerp / v: mul+addcmul / param: mul+addcdivDenom) — 5 elementwise passes per
  parameter per step, no denom tensor materialized. Each trainable parameter gets
  **2 moment buffers** (`m = stateBuffers[0]`, `v = stateBuffers[1]`), each a
  `getQLike` deep clone of the single caller-owned `momentQuant` template (FLOAT32
  default; quantized moment storage is a memory knob routed through the executeOp
  funnel like any other dtype, with no bit-parity claim). BFP moment storage (epic PR3
  Task 7) is per-tensor-only, same carrier gate and rationale as the grad-storage knob
  above — `initMomentStates` rejects a grouped BFP `momentQuant` template.
  `updateMath` is
  FLOAT32-only, fail-fast at create time. `stepCount` (bias-correction exponent `t`) is **not** checkpointed — no
  optimizer state is persisted anywhere (SGD momentum, AdamW `m`/`v`, `stepCount`;
  the ODTS model format covers params/grads/buffers only, `StateDictApi` is
  load-only), so a resumed run restarts bias correction at `t=1` (#350). The `m`-update's `lerp` bit-parity holds only for
  `beta1 > 0.5` (documented, not branched — validation still admits `[0, 1)`).
  Scheduler-compatible via the same `getLr`/`setLr` vtable row as SGD. Exercised by
  the `train_c_har_classifier_adamw`, `train_c_kws_kwt` (warm-up cosine, `paramSelectNoDecay`
  group) and `train_c_har_tcn` (weight decay 0, StepLR) examples.
- **Arithmetic** — `sgdMCreateOptim`'s `updateMath` parameter (by-value `arithmetic_t`,
  #310) selects what the update kernels compute in. Only `ARITH_FLOAT32` is
  implemented; any other type fails fast at optimizer-create time and again at
  `sgdStepM` (no integer/fixed-point update kernel exists yet). Rounding ownership:
  the `executeOp` funnel's OUT_WRITE epilogue rounds by the op's
  `arithmetic.roundingMode` (#282) — training write-backs are **optimizer-owned**
  (#279): both step functions run every param/state OUT_WRITE with
  `optim->writeBackRounding` as the update ops' rounding (superseding
  `updateMath.roundingMode`), which the factories default to **keyed
  `SR_HALF_AWAY`** (the sweep-ratified dead-zone escape: sub-ULP updates on
  quantized storage survive in expectation).
  `optimizerSetWriteBackRounding(optim, HALF_AWAY)` is the explicit deterministic
  opt-out (bit-parity twins, storage round-trip tests); `HALF_EVEN` (round half to
  even, never draws) is the other deterministic choice. The tensor's own qConfig
  roundingMode stays authoritative for storage/inference encodes and serialization —
  the epilogue never leaves it mutated.
- **Quant grads** — ✓. The update kernels route through `executeOp` like every other
  op in the framework: the funnel dispatches per operand's ACTUAL dtype, so FLOAT32 /
  SYM_INT32 / SYM / ASYM / per-tensor BFP grads are all consumed with no
  optimizer-level dtype switch. INT32 and BOOL grad storage are rejected at
  optimizer-create time.
- **Quant params** — dtype dispatch is a funnel property, not a whole-optimizer
  `qtype`: the OUT_WRITE epilogue requants into whatever dtype each parameter tensor
  actually carries, so FLOAT32/SYM_INT32/SYM/ASYM/BFP params all round-trip through the
  same code path (grouped params included). All are
  exercised by examples: FLOAT32 (the default trainers), SYM_INT32 (`mixed_width_mlp`), packed
  SYM and ASYM per-tensor + grouped (`train_c_har_classifier_sym`, `WEIGHT_DTYPE`/
  `GROUP_MODE`), BFP (`train_c_har_classifier_bfp`). Support is bounded only by what
  `conversionMatrix` covers for that dtype (BOOL has no cross-dtype conversion cell).
- **Features**: learning rate, coupled L2 weight decay (SGD) or decoupled weight
  decay (AdamW), PyTorch-convention momentum (SGD: `v = μ·v + g`, `p -= lr·v`; no
  Nesterov, no dampening — NOT classic Polyak heavy ball: the trajectories
  coincide only at constant LR, and under an LR schedule the effective momentum
  term is rescaled by `lr_t/lr_{t-1}`, exactly as in `torch.optim.SGD`),
  optimizer state per trainable parameter (SGD_M: 1 momentum buffer, 0 when
  `momentumFactor == 0`; AdamW: 2, `m`/`v`) over the collected parameter slots
  (Linear/Conv1d/Conv1dTransposed/Conv2d: 2, or 1 when bias-less; a weight-normed Conv1d:
  3, `v`, `g`, bias, or 2 when bias-less; LayerNorm/GroupNorm: 2;
  BatchNorm1d: 2 if `affine`, else 0; every other layer and every frozen layer: 0),
  dtype-aware `scaleOptimizerGradients` (O(1) scale fold for SYM_INT32/SYM/ASYM grads;
  O(n) value-domain repack for BFP via `scaleBfpTensorInPlace` — a non-finite factor
  warns and propagates on every other dtype but hard-fails on BFP), the macro-batch
  mean `scaleOptimizerGradientsMean(optim, divisor, key)` from the loss family's integer
  `computeMeanDivisor` (integer-only on BFP grads: `bfpScalarFromCount` +
  `scaleBfpTensorByScalarInPlace`, a power-of-two divisor is an exponent shift), the
  integer SGD step on BFP storage: the momentum store on a BFP state fed by a BFP
  gradient (`momentumStoreBfpInPlace`: `v = μ·v + g`) and the parameter update of a BFP
  parameter from that STORED state, or from the BFP gradient without momentum
  (`paramUpdateBfpInPlace`: `p -= lr·v`, per parameter group -- per-channel weights keep
  their own exponents), per group under each operand's own exponent, tail-preserving SR
  at each write-back, 15-bit `μ`/`lr` encoded at `sgdInit` (`lr` again at every
  `sgdSetLr`); nonzero weight decay, `μ` outside `(0, 1]` or a non-finite `lr` fail fast
  (factory and step), and
  `optimizerZeroGrad` — shared across both rows. No bias-correction on SGD; AdamW
  has PyTorch-standard bias correction (`bc1`/`bc2`).
- **Parameter groups** — `sgdMAddGroup` / `adamWAddGroup(optim, model, select, ctx,
  lrMultiplier, weightDecay)`, called after the factory and before training: the
  parameters a `paramSelectFn_t` picks (walked in optimizer order, `ParameterWalk.h`)
  leave group 0 and step with LR = base x `lrMultiplier` and their own weight decay
  (coupled L2 for SGD, decoupled for AdamW); momentum, betas, eps and the bias
  correction stay optimizer-wide. `paramSelectNormOrBias` is the ready-made rule
  (biases and norm scale/shift: the parameters that usually get no weight decay,
  torch's two-group recipe; it does not pick weight norm's `g`,
  `PARAM_ROLE_WEIGHT_NORM_G`); `paramSelectNoDecay` adds the class token and position
  table (`PARAM_ROLE_EMBEDDING`), the ViT/KWT no-decay group. Up to 256 groups; a wrong model, an already-grouped
  parameter, an empty selection, a non-finite or non-positive multiplier, or (SGD) a
  nonzero weight decay on a parameter that takes the integer BFP update fail fast.
  `setLr` sets every group to base x its multiplier, so schedulers drive all groups;
  deviation from torch: `COSINE_ANNEALING_LR`'s `etaMin` is scaled by the multiplier
  too. Exercised by `examples/kws_tcresnet8` (no weight decay on BN gamma/beta) and
  `examples/kws_kwt` (`paramSelectNoDecay`: no weight decay on biases, LayerNorm
  scale/shift, class token and position table).
- **Momentum folding** (`optimizerSetMomentumFold(optim, MFOLD_B)`, SGD_M): frees the
  momentum state; the gradient buffer carries the momentum (`trainingEpochDefault` decays it
  by `μ` instead of zeroing it and the step uses `lr / N`, N the constant mean divisor).
  FLOAT32 grads multiply, SYM_INT32/SYM/ASYM grads fold `μ` into their per-tensor scale,
  BFP grads take the integer momentum scalar on the parameter's SCALE stream; every
  quantized grad's layer must accumulate with `OUT_ACC_DYNAMIC_RESCALE`. The folded step is
  always the FLOAT32 param op, never the integer BFP parameter update. It keeps
  `executeUpdateOp`'s fixed-stack chunked path only for a FLOAT32 or SYM param with a
  FLOAT32, SYM or ASYM grad, at least one of them packed (all-FLOAT32 stages nothing); any
  other pair (SYM_INT32 or BFP grads, SYM_INT32/ASYM/BFP params) stages full-tensor FLOAT32
  copies on the stack. The factory still allocates the state before the setter frees it.
  AdamW, momentum 0, weight decay, a BFP grad with `μ` outside (0, 1], a BFP param on a BFP
  grad with a BFP state (the integer update), a group added after folding and a changing N
  fail fast.
- **Global-norm gradient clipping** (`optimizerClipGradNorm(optim, maxNorm)`, #382,
  `torch.nn.utils.clip_grad_norm_` parity): ONE joint L2 norm over every element of
  every tracked grad (as if concatenated into a single vector, not a per-tensor
  norm) — FLOAT32 sums squares over elements, SYM_INT32 folds to
  `scale² · Σ mantissa²` per tensor (int32 mantissas widen to double before
  squaring, no int64); `clipCoef = maxNorm / (totalNorm + 1e-6)`, applied via
  `scaleOptimizerGradients` (so a SYM_INT32 grad gets the same O(1) scale fold) only
  when `clipCoef < 1.0` — `maxNorm ≥ totalNorm` is a no-op, grads stay
  byte-untouched. Returns `totalNorm` (pre-clip, torch convention). Call between
  grad accumulation/mean-scaling and the optimizer step. **v1 limitation**: packed
  SYM/ASYM **and BFP** grad storage fails fast (PRINT_ERROR + exit(1)) — computing a norm needs
  unpacked element values, which the O(1) scale-fold trick (that works for
  *applying* an already-known coefficient) does not provide; unpacking-on-read is a
  follow-up, not implemented here.
- **LR schedulers** (#327): `lrScheduler_t` (caller-owned, zero-alloc) with
  `STEP_LR`, `EXPONENTIAL_LR`, `COSINE_ANNEALING_LR` — PyTorch closed-form
  parity (double math, float cast at `setLr`), stepped by `trainingRun`
  (`trainingRunOptions_t.lrScheduler`, NULL-able, once per epoch after the
  callback) or manually via `lrSchedulerStep` at any boundary.
  Optimizer-agnostic through the `getLr`/`setLr` vtable entries — both `SGD_M`
  and `ADAM_W` rows implement them, so a scheduler works unchanged across
  either optimizer.
- **Linear LR warmup** (#383): `LINEAR_WARMUP_LR` composes a linear ramp with an
  optional `main` scheduler (caller-owned, NULLABLE) — `lr = baseLr *
  (startFactor + (1-startFactor)*lastEpoch/warmupEpochs)` while `lastEpoch <
  warmupEpochs`, then delegates to `main`'s own `computeLr` evaluated at
  `lastEpoch - warmupEpochs` (or holds at `baseLr` when `main == NULL`) —
  torch `SequentialLR(opt, [LinearLR(startFactor, end_factor=1.0,
  total_iters=warmupEpochs), main], milestones=[warmupEpochs])` parity,
  goldgen-verified. `startFactor` is in [0, 1]; torch's `LinearLR` refuses 0, so there
  the reference is the closed form (a twin uses `LambdaLR`). `linearWarmupLrInit`
  writes `baseLr*startFactor` through `setLr` immediately (torch applies `LinearLR`'s
  factor at construction) —
  the one scheduler type whose LR right after init is not `baseLr`. Delegation
  reads a **local copy** of `main` with `lastEpoch` patched to the delegated
  epoch, so `main`'s own struct is never mutated. Ordering requirement: if
  `main` is used, it must be initialized (capturing `baseLr` via `getLr`)
  *before* `linearWarmupLrInit` runs — mirrors torch's `initial_lr` group-dict
  semantics, where the pristine LR is locked in by whichever scheduler
  attaches to the optimizer first, regardless of construction order between
  `LinearLR` and `main`.
- **Warm-up x cosine LR, stepped per optimizer step**: `WARMUP_COSINE_LR`
  (`warmupCosineLrInit(sched, optim, warmupSteps, totalSteps)`, `1 <= warmupSteps
  <= totalSteps`) — `lr(j) = baseLr * min(1, j/warmupSteps) * (cos(pi*j/totalSteps)
  + 1)/2` with `j = lastEpoch`, torch `LambdaLR` parity (goldgen-verified at the
  start, end of warm-up and last step). Init writes `lr(0) = 0`; no clamp past
  `totalSteps`. `trainingRunOptions_t.lrStepPerOptimizerStep` steps the
  `lrScheduler` right after every `optimizerStep` (one per macro batch, whatever
  the micro-batch size) and skips the epoch-boundary step, so update `j` runs at
  `lr(j)` and update 0 runs at LR 0 (the Keyword Transformer recipe). The flag
  without an `lrScheduler` stops `trainingRun` at its entry.
  `trainingEpochDefault` takes the scheduler as a trailing NULLable `perStepLr`.
  Parameter groups follow through `setLr` (group LR = scheduled LR x multiplier).
- **Batch-size schedulers** (batch-size scheduler port):
  `bsScheduler_t` (caller-owned, zero-alloc; `src/optimizer/BsScheduler.[ch]`)
  with `STEP_BS` and `EXPONENTIAL_BS`, the batch analogue of `STEP_LR` /
  `EXPONENTIAL_LR`: where those multiply the LR by `gamma`, these **divide the
  batch by `gamma`** — `x_k = baseBs / gamma^floor(k / stepSize)` (step) and
  `x_k = baseBs / gamma^k` (exponential), `k = lastEpoch` — so `lr / batch`
  follows the LR scheduler's trajectory at the same `gamma` (`gamma < 1` grows
  the batch, `gamma > 1` shrinks it). The applied batch `b_k = clamp(round(x_k),
  1, maxBatchSize)` (C `round`, half away from zero) is written absolutely to
  `dataLoader->batchSize` from `baseBs` captured at init (double math, cast at
  the write, like `LrScheduler`). Optional LR compensation: a non-NULL
  `optimizer` at init captures `baseLr` and every step also writes `lr_k =
  baseLr * b_k / x_k` through `setLr`, keeping `lr_k / b_k` on the un-rounded,
  un-capped trajectory; past the cap this degrades into plain LR decay by
  design. Contract: step only at an epoch boundary (`getBatch` addresses
  `index * batchSize`; the `datasetSize % batchSize` tail is dropped every
  epoch, so a growing batch drops a growing tail). Wired through
  `trainingRunOptions_t` (`lrScheduler`, `bsScheduler`, `callback`,
  `callbackCtx` — all NULLable — `stopOnNonFiniteLoss`, defaulting to `false`,
  `microBatchSize`, 0 meaning 1, and `evalMicroBatchSize`, 0 inheriting
  `microBatchSize`, see **Training loop** below;
  `trainingRun(..., options)` with `NULL` = the old defaults): per
  epoch the callback receives `epochInfo_t` (`epoch`, `trainLoss`, `batchSize`,
  `parameterUpdates`, `learningRate` — the values the epoch trained with),
  the eval stats and the borrowed `callbackCtx` (NULL when unset), then
  `lrSchedulerStep`, then `bsSchedulerStep` last — unless
  `stopOnNonFiniteLoss` fires, which breaks the loop right after the callback, so
  neither scheduler steps for the diverged epoch. Init guards: NULL
  loader, `gamma` non-finite or `<= 0`, `stepSize < 1`, `maxBatchSize` below
  the loader's initial batch, above `UINT16_MAX`, or above the loader's
  dataset size. `trainingRun` guards: a `bsScheduler` wired to a loader other
  than the train loader, its compensation wired to another optimizer, an
  `lrScheduler` next to a compensating `bsScheduler` (two LR writers), a train
  loader `batchSize` not divisible by `microBatchSize`, or — with a
  `bsScheduler` and `microBatchSize > 1` — any batch the schedule will set for
  epochs `1..numberOfEpochs-1` not divisible by it (the message names the
  first failing epoch; #152), plus the eval pre-flight: an eval loader that
  yields no batch (dataset size `<` its `batchSize`) or whose first batch is
  empty, a non-FLOAT32 forward model with `evalMicroBatchSize > 1`, and an
  untracked BatchNorm1d whose eval chunks would hold `< 2` values per channel
  (#468) — all `PRINT_ERROR` + `exit(1)` before epoch 0.
  `bsSchedulerStep` fails fast (`PRINT_ERROR` +
  `exit(1)`) when `gamma^lastEpoch` leaves the double range (exact target 0 or
  inf) or the compensated LR is not finite in float; `trainingEpochDefault`
  fails fast when `batchSize > datasetSize` (zero batches) — the backstop for
  any caller. Exercised by the HAR float32 harness
  (`BS_SCHEDULE`/`BS_LR_COMPENSATION`/… env knobs,
  `examples/har_classifier/README.md`).
- **Best-val-loss snapshot + graceful divergence** (HAR float32 harness,
  2026-09-19): `crossEntropyForward` returns NaN instead of aborting on a
  non-finite softmax (`#446`); `trainingRunOptions_t.stopOnNonFiniteLoss` is
  the separate, opt-in run-level stop built on top of that — it ends
  `trainingRun` after the first epoch whose train or eval loss is non-finite,
  rather than running the full `numberOfEpochs`. `trainingRun` returns
  `trainingRunResult_t {finalTrainLoss, finalEvalStats, epochsCompleted,
  stoppedOnNonFiniteLoss}` describing the last completed epoch (the diverged one
  when stopped). The harness sets `stopOnNonFiniteLoss`,
  snapshots the optimizer's parameters into a static arena whenever the
  validation loss strictly improves, and
  after training evaluates the test set on that snapshot before restoring the
  final parameters (predictions/plots keep describing the final model). The
  run log's `final` block records `diverged`, `epochs_completed`,
  `best_val_epoch`, `best_val_loss`, `best_val_acc`, `test_loss_at_best_val`,
  `test_acc_at_best_val` (`examples/har_classifier/README.md`).
- **Frozen layers** (#380 PR1) — `collectTrainableParameters` and
  `calcTotalNumberOfStates` both skip any layer with `layerIsFrozen() == true`:
  zero contribution to the parameter count, the collected slot array, and
  momentum/moment state allocation. `sgdMCreateOptim`/`adamWCreateOptim` fail
  fast (`PRINT_ERROR` + `exit(1)`) when `sizeStates == 0`, but **only** when
  `modelHasFrozenLayer()` is also true — i.e. only when freezing itself caused
  the degenerate all-frozen model. A model whose layers simply have no
  parameters at all (e.g. a lone Dropout/pooling stage) keeps the pre-existing,
  deliberately-supported zero-state behavior.

## Serialization (`src/serial/`)

- **Layers** — all 23 `layerType_t` have matching `serialize` + `deserialize` arms,
  each round-trip tested under `test/unit/serial/`.
- **Dtypes** — all 7 `qtype_t` qconfigs serialize/deserialize symmetrically (INT32/
  FLOAT32/BOOL = type byte only; SYM_INT32 carries scale + rounding + bits; SYM, ASYM,
  and BFP carry group records — SYM: `numGroups`/`groupSize`/`scales[]` + bits +
  rounding (v4); ASYM: `numGroups`/`groupSize`/`scales[]`/`u16 zeroPoints[]` + bits +
  rounding (v5); BFP: `numGroups`/`groupSize`/`exponents[]` + `mantissaBits` +
  `exponentBits` + rounding (v5) — see Model format below). Packed tensor data
  (SYM/ASYM sub-byte, BFP sub-byte mantissas, BOOL 1-bit) is byte-tight via
  `calcNumberOfBytesForData` and round-trips exactly.
- **Model format** — `"ODTS"` magic + `version` (=11) + `layerCount` + `u8` wiring kind (0 = chain,
  also for a chain the graph builder spelled as a CSR; 1 = graph) + for kind 1 the CSR record
  (`u16 inputStart[layerCount + 1]`, then `u16 inputIds[inputStart[layerCount]]`, LE) +
  per-layer type tag. Deserialize fail-fasts on magic / version / count / wiring kind /
  CSR entry (`wiring mismatch on 'inputIds[e]' (file …, skeleton …)`, compared against the
  skeleton as it streams in, no allocation) / tag mismatch. The ADD record (tag 14) has
  the RELU layout — `arithmetic forwardMath, arithmetic propLossMath, quantization outputQ,
  quantization propLossQ` — and the reader runs `addValidateConfig`, as `addLayerInit` does:
  each math ARITH_FLOAT32, ARITH_SYM_INT32 or ARITH_BFP, each wire FLOAT32, SYM_INT32, SYM,
  ASYM or BFP, an ARITH_BFP forward's outputQ BFP or FLOAT32, and an ARITH_BFP backward's
  propLossQ BFP. Since v2
  (#370) every count/dim/kernel field is `u32` little-endian via the checked
  `SerialWire` primitives, so a 64-bit host writes files a
  32-bit MCU loads bit-identically; all short reads/writes fail fast. Since v3 (#380)
  every parameter record leads with a `u8` grad-presence byte: frozen layers
  (`parameter->grad == NULL`) write 0 and the record carries the param tensor only.
  Deserialize is TOLERANT of a presence/skeleton mismatch (#380 PR3): file hasGrad=1
  into a frozen skeleton parses-and-discards the grad record (`skipSerializedTensor`:
  the payload is skipped by `fseek`, but a SYM/ASYM/BFP qconfig is parsed into a
  small heap-backed scratch config, freed again; stream stays in sync for the next
  record) and file hasGrad=0 into a
  trainable skeleton leaves its already-zeroed grad untouched — this path requires a
  seekable stream (fseek/ftell). Since v4 (group-quant epic) the SYM qconfig record is
  `u32 numGroups`, `u32 groupSize`, `f32 scales[numGroups]`, `u8 qBits`, `u8 rounding`.
  A file numGroups that differs from the skeleton's own REALLOCATES the skeleton's
  `scales[]` to the file's shape (`deserializeQConfig`, `skipSerializedTensor`'s scratch
  included) rather than failing fast; the resulting shape is validated against the
  tensor's element count (`validateSymQConfigShape`) — divisibility violations
  (`numGroups * groupSize != N`) still fail fast. The `numGroups==1 <=> groupSize==0`
  sentinel invariant is unconditional and untouched by the relax. Since v5 (group-quant
  PR4) the ASYM qconfig record follows the same shape — `u32 numGroups`, `u32 groupSize`,
  `f32 scales[numGroups]`, `u16 zeroPoints[numGroups]` (LE), `u8 qBits`, `u8 rounding` —
  with the identical cap/realloc/sentinel/validate machinery (both arrays), and the
  in-memory zp semantics are the nudged CODE-domain values (`dequant = (code − zp)·scale`,
  see `docs/conventions/tensor.md`); pre-v5 files fail cleanly at the version check
  (their `i32` value-domain zeroPoint slot cannot be reinterpreted). The same v5 bump
  (a coordinated single bump with the parallel BFP epic) adds the BFP qconfig record:
  `u32 numGroups`, `u32 groupSize`, `u8 exponents[numGroups]`, `u8 mantissaBits`,
  `u8 exponentBits`, `u8 rounding`, following the same group-general-since-day-one and
  reallocate-on-mismatch rules as the SYM v4 arm. The PPCA replay checkpoint's
  (`"ODTR"`) peek-validate-rewind guard (see Continual learning below) validates each
  record through the shared ODTS header parse (`readTensorRecordHeader`, #400), so it
  covers the ASYM and BFP qconfig records' wider layouts by construction (#316-class
  width-mismatch parity). Since v6 (#460) the BATCHNORM1D record (tag 13): `u32
  numChannels, f32 eps, u8 momentumMode (1 VALUE | 2 CUMULATIVE), f32 momentum,
  u8 affine, u8 track, [gamma, beta parameter records iff affine], [f32
  runningMean[C], f32 runningVar[C], u64 numBatchesTracked iff track],
  arithmetic forwardMath, arithmetic propLossMath, quantization outputQ,
  quantization propLossQ`. The reader requires `numChannels`/`affine`/`track`
  to equal the skeleton's (fail fast otherwise) and re-validates `eps`
  (finite, > 0) and a VALUE `momentum` (finite, in `[0, 1]`) before overwriting
  them; every `runningMean` value (finite) and `runningVar` value (finite, >= 0) is
  validated as it is read, i.e. after it was written into the buffer (the run exits
  either way); pre-v6 files fail at the version check (no back-compat shim,
  established policy). Since v7 (#391) the LINEAR record carries the same `u8
  hasBias` presence byte as CONV1D/CONV1D_TRANSPOSED (bias parameter record
  omitted when 0), so a `BIAS_FALSE` Linear round-trips; for all three the
  reader fails fast when the byte is not 0/1 or disagrees with the skeleton's
  bias presence; pre-v7 files fail at the version check. Since v8 the wiring kind
  and, for graph models, the CSR record follow the layer count, and the ADD
  record exists; pre-v8 files fail at the version check. Since v9 (linq S4)
  every SYM / SYM_INT32 / ASYM scale field (each `f32 scale` / `f32 scales[]`
  entry above) is the integer dyadic scale `u16 m`, `i16 e` (LE, value
  `m·2^e`, `DyadicScale.h`) — same 4 bytes, so record sizes are unchanged; the
  reader accepts only the canonical form (`m` in [16384, 32767], `e` in
  [`ODT_SCALE_E_MIN`, `ODT_SCALE_E_MAX`]) and the writer fails fast on a
  non-canonical in-memory scale. Tensor-record version 9; v8 files fail at the
  version check (no v8 compatibility shim). Since v10: the CONV2D record (tag 15):
  `kernel h, kernel w` (each the kernel record `u32 size, u8 paddingType, u32 stride,
  u32 dilation, u32 padding`), `u32 groups`, the weight parameter record, `u8 hasBias` +
  bias record, `arithmetic forwardMath, weightGradMath, biasGradMath, propLossMath`,
  `quantization outputQ, propLossQ`; the reader re-checks the record with
  `conv2dValidateConfig` (dilation 1 on both axes, groups dividing outChannels, kernel
  sizes equal to the weight's). v9 files fail at the version check (no shim). The
  RELU6 record (tag 16) is the RELU record under its own tag. The GLOBAL_AVGPOOL2D
  record (tag 17) is the layer tail only (the area comes from the input at run time).
  The kernel record's `paddingType` tag 3 is `CAUSAL` (appended, same bytes, no bump);
  CONV2D and the pool records reject it at load.
  Every `u8 rounding` byte (arithmetic records and qconfigs) carries `roundingMode_t`:
  0 `HALF_AWAY`, 1 `SR_HALF_AWAY`, 2 `HALF_EVEN` (appended, same bytes, no bump); the
  reader rejects a tag above 2 in either place.
  Since v11: the GELU record (tag 18), the layer tail only (`arithmetic forwardMath,
  propLossMath`, `quantization outputQ, propLossQ`); the reader re-checks it with
  `geluValidateConfig`. The CLS_POS_EMBED record (tag 19, also new in v11): `parameter
  classToken, posEmbed`, then the layer tail; the reader re-checks it with
  `clsPosEmbedValidateConfig`. The SELECT_TOKEN record (tag 20, also new in v11): `u32
  tokenIndex`, then `quantization outputQ, propLossQ` (no arithmetic slots: the layer is a
  copy outside the funnel); the index is checked against the input at shape time. The
  MULTI_HEAD_ATTENTION record (tag 21, also new in v11): `u32 numHeads, maxRows`, `u8
  recomputeProbs`, `parameter wQkv`, optional `bQkv`, `parameter wOut`, optional `bOut`, the
  four GEMM-family arithmetic slots and `quantization outputQ, propLossQ`; the three geometry
  fields must equal the skeleton's (they size its buffers), and the reader re-checks the rest
  with `mhaValidateConfig`. The LAST_STEP record (tag 22, also new in v11): `quantization
  outputQ, propLossQ` only (no arithmetic slots and no geometry: the layer is a copy outside the
  funnel); the input rank is checked at shape time. v10 files fail at the version check (no
  shim).
- **Contract** — deserialize **fills a pre-constructed model in place** (no
  model/tensor allocation in the serial path — only a qconfig's group arrays,
  `scales[]`/`zeroPoints[]`/`exponents[]`, are freed and re-reserved on a
  `numGroups` mismatch); the caller must build a matching model first. A tensor
  record whose file dtype or rank mismatches the skeleton fail-fasts before any
  overwrite; the payload-size check runs after the record's dims and qconfig were
  already written into the skeleton, so it protects only the data buffer. Every
  failure is `PRINT_ERROR` + `exit(1)`.
- **Gaps** — sparsity is not serialized (shape is fully serialized). The
  full-model save is `serializeModel(&MODEL_CHAIN(model, size), FILE*)` (`Serialize.h`, used by
  `train_c_finetune.c` and `train_c_sym.c`'s ODTS round-trip demo); there is no
  userApi save wrapper, `StateDictApi` is weight-**load** only, and optimizer state
  is never serialized.

## Continual learning (`src/continual_learning/`, `src/userApi/continual_learning/`)

Memory-bounded generative replay against catastrophic forgetting under
sequential domain shift (#326). Full guide: **`docs/CONTINUAL_LEARNING.md`**
(when to use, memory formula, knob guidance, update paths, sequencing,
checkpointing, limitations, literature).

- **Per-class PPCA generator** — `ppcaReplay_t` holds `(mean[d], basis[k,d]`
  orthonormal, `eigvals[k]` descending, `sigma2, totalVar, count)`;
  `ppcaReplaySample` draws synthetic rehearsal samples reproducing the PPCA
  marginal (Tipping & Bishop 1999). Persistent footprint is `O((k+1)·d)` per
  class and **constant** in the number of domains absorbed so far
  (`ppcaReplayBytes`, `ppcaReplayIsoExemplarCount` for the iso-byte
  exemplar-buffer comparison).
- **Two update paths** — `ppcaReplayUpdate` (session merge, recommended
  default; Chan et al. 1983 two-set merge + the Ross et al. 2008
  mean-correction column) and `ppcaReplayUpdateStreaming` (CCIPCA, Weng et
  al. 2003, per-sample `O(k·d)`, deliberately **no** amnesic discount —
  retention by design, not tracked as a gap).
- **Training-loop integration is a `dataLoader_t` wrapper** —
  `replayDataLoaderWrap`/`freeReplayDataLoader` (`src/userApi/
  continual_learning/`), zero framework changes: appends `r` synthetic
  samples per eligible class after the real batch, so the optimizer's
  existing `batch->size` MEAN divisor scales them in automatically. Must be
  freed with `freeReplayDataLoader`, **never** `freeDataLoader` (the
  wrapper borrows the base loader's fields). `replayLoaderConfig_t.mode`
  (`replayMode_t`) picks what is appended: `REPLAY_MODE_PPCA_SAMPLE` (default,
  zero-init), `REPLAY_MODE_CLASS_MEAN` (r copies of the running class centroid —
  one-vector-per-class baseline) or `REPLAY_MODE_EXEMPLAR` (uniform draws from a
  caller-owned raw-sample `exemplarBuffer_t`, `ExemplarBuffer.h`:
  `exemplarBufferCreate`/`exemplarBufferAdd`/`freeExemplarBuffer` — the first-K
  raw-rehearsal baseline). End-to-end example: `train_c_continual`
  (`examples/har_classifier`).
- **Storage vs. arithmetic** — same split as layers: `meanQ`/`basisQ`/
  `eigvalsQ` (FLOAT32/SYM/ASYM/per-tensor BFP) are independent per-tensor storage
  configs; compute (`mergeMath`/`streamMath`/`sampleMath`) is v1 `ARITH_FLOAT32`
  only (`ppcaReplayCreate` fail-fasts on every other arithmetic, incl.
  `ARITH_SYM_INT32` and `ARITH_BFP`); the eigendecomposition is the float Jacobi
  solver `jacobiEigSymFloat32` (`src/arithmetic/JacobiEig.c`).
  FLOAT32-active/packed-at-rest (SYM/ASYM@8 via `executeConvert`) is the
  recommended pattern.
- **Serialization** — `ppcaReplaySetSerialize`/`ppcaReplaySetDeserialize`
  (`PpcaReplaySerialize.h`), the repo's first non-layer checkpoint format
  (`"ODTR"` magic), with a peek-validate-rewind guard against the
  #316-class deserialize-overwrite hazard; requires a seekable stream. ODTR v3
  embeds `ODTS_TENSOR_RECORD_VERSION` (9 since linq S4) and rejects a mismatch by
  name (#401).

## Other subsystems

- **Loss functions** — `MSE` (FLOAT32 + SYM_INT32 + BFP, fwd+bwd) and `CROSS_ENTROPY`
  (fwd FLOAT32 + SYM_INT32 + BFP; bwd FLOAT32 + SYM_INT32 + ASYM + BFP) — every
  non-FLOAT32 arm of both losses is fake-quant (#206; BFP since epic PR4): dequant,
  float core, requant; except the CE backward on a BFP softmax output, which is the
  integer head's `p - y` (arithmetic-bfp.md §14). `lossConfig_t {funcType, backwardReduction, classWeights}`;
  `reduction_t` is `REDUCTION_SUM | REDUCTION_MEAN`, `defaultLossConfig(funcType)`
  sets `backwardReduction = REDUCTION_MEAN`, `classWeights = NULL`; the forward
  reduction is a per-call argument (`trainingRun` hardcodes MEAN). CE backward is the **fused softmax+CE
  gradient** (`softmaxOutput − target`), and the training loop skips the Softmax layer
  in backprop. Softmax normalizes **per row** (#152: row = axis 0 over all later axes, a
  rank-1 input is one row; the row count is the storage `dims[0]`, and an input with more
  than one storage row must be identity-order) — the same `dims[0]` partition as CE's MEAN
  divisor, so the fused gradient is exact per row. Backward emits
  **raw per-element grads**; the mean divisor is deferred to
  the optimizer via `computeMeanDivisor` → `scaleOptimizerGradientsMean`. `crossEntropyForward`
  returns NaN (and prints one PRINT_ERROR per process) when any softmax element is
  non-finite; it no longer aborts (`#446`). Both losses fail fast unless the
  model output has rank >= 2 and at least one element and every operand has
  the output's rank and dimensions — labels carry the batch axis `[B, ...]` (#153).
- **Training loop** — `trainingRun` → epoch → batch → pluggable `calculateGradsFn`.
  A "batch" is gradient accumulation over microbatches of `microBatchSize` rows
  (`trainingRunOptions_t`, default 1; m > 1 stacks m samples into one `[m, ...]`
  forward/backward, FLOAT32 only, `b % m == 0` enforced, Dropout fails fast when
  training at m > 1; #152). Evaluation stacks up to `evalMicroBatchSize` rows per call (0
  inherits `microBatchSize`; ragged last chunk; FLOAT32 forwards; #468); an
  untracked BatchNorm1d is evaluable once its chunks have >= 2 values per
  channel. Metrics: loss, accuracy,
  macro precision/recall/F1, and a caller-owned confusion matrix
  (`epochStats_t` / `classificationReport_t`). Three epoch-level eval entry points
  (`evaluationEpoch` / `evaluationEpochWithMetrics` / `evaluationEpochWithReport`)
  plus the per-sample, never-stacking `evaluationBatch` primitive.
  `calculateGradsSequential` runs a layer's backward exactly where `modelGradFlags`
  sets `runsBackward` (trainable params, or an input that needs a gradient; on a
  chain, the deepest trainable layer to the top; #380 PR2); when no
  layer trains, the whole backward pass (loss-grad seed + layer loop) is
  skipped, though the forward loss value is always computed.
- **Data loading** — `.npy` (`<f4`/`<i4`/`|u1`) datasets, with a strictly validated header
  (format version 1-3, header length at most 10000 bytes, at most 32 dims, C order
  only, each key once, checked size math, payload exactly the shape's size; `npyLoad` also stops on
  zero samples, #486); `|u1` (uint8 image) files load widened to FLOAT32, and
  `npyNormalizeChannels` applies torchvision `ToTensor` + `Normalize` bit-identically
  (plus a generic CSV row
  reader/writer helper, `src/csv/include/CSVHelper.h`, not wired as a `DataLoader` source);
  `DataLoader` over a caller-owned dataset: `dataLoaderInit(getSample, datasetCtx,
  datasetSize, ...)` stores the size (fixed while the loader lives) and hands the
  borrowed `datasetCtx` to every `getSample(id, ctx)` call, so one callback serves
  any number of datasets without file-scope state (`npyDatasetSample` is the callback
  for a `dataset_t *` ctx); batch + keyed shuffle: `dataLoaderShuffle(loader, key)` sets
  a `shuffle = true` loader's order (Fisher-Yates from the identity order, a
  function of the key alone); until then it serves the identity order.
  `trainingRun` shuffles the train loader at the start of
  every epoch, under that epoch's key with the opt-in per-epoch reshuffle
  (`dataLoaderSetReshufflePerEpoch`, default off, #381) and under epoch 0's key
  without it, and a `shuffle = true` eval loader once per run under its own key.
  Plus `dropLast` (only
  `true` supported). `dataLoaderInit` fails fast on `batchSize == 0`. No
  dedicated MNIST loader in `src/` (examples preprocess to `.npy`).
- **RNG** — keyed and order-independent, **byte-mirrored in Python** and CI-verified:
  `rngKeyFromSeed`, `rngFold` = one Threefry-2x32-20 block per key-tree edge, `rngOpen`
  with `rngNextU32`/`rngNextUnitFloat`/`rngNextBounded` on a keyed xorshift32 state
  (mirrored in `examples/_shared/keyed_rng.py`, the tag table included as `TAGS`;
  `examples/_shared/DETERMINISM.md` states the key-derivation contract). Streams are
  caller-owned and no `RNG.h` function keeps module state. The module-global generator
  is gone (`rng32_t`,
  `rngNextFloat`, `rngNextFloatCtx`, `rngSetSeed`, `rngGetSeed`, `rngShuffleIndices`, the
  global `randomNormal`/`randomUniform`; use `randomNormalCtx`/`randomUniformCtx` on a
  stream; the CI job `no-global-rng` keeps these names out of every C source). The
  DataLoader shuffle (the shuffle keys of the training state), weight init
  (the init key of each layer), PPCA/exemplar replay (the key of the update a replayed
  batch feeds), the Dropout Bernoulli mask (swappable fill hook) and every stochastic
  rounding (layer ops, conversions, the optimizer write-back and mean-scale, the BFP softmax
  shift) draw from it: the trainer's `trainingRng_t` hands each training, evaluation and
  update call its key, so a draw is a pure function of (seed, update or epoch, call, layer,
  op) and does not depend on execution order or on other draws; a draw without a key stops
  with a named error. One seed (`trainingRngInit`) fixes a run's sample order, initial
  values, replay samples and every other draw, and `trainingRngSerialize`/
  `trainingRngDeserialize` save that training state as a 24-byte `"ODTK"` record beside
  the model's ODTS file, so a stopped run resumes between epochs with the keys it would
  have used (SGD without momentum and no scheduler: their state is not saved, #350).
- **Observer / trace** — `traceSink_t` callback facility (not a layer) that hands
  fwd/activation-grad/loss-grad/param tensors to a caller-supplied sink; used for
  layer-by-layer C-vs-PyTorch parity debugging (`npyDumpSink`, kws_raw harness).
  `npyDumpSink` writes float32 `.npy` for every storage dtype except BOOL —
  non-FLOAT32 tensors (SYM / ASYM / SYM_INT32 / INT32 / BFP) are dequantized
  through `convertTensor` first (#417, sweep observability for epic #410 PR7).
- **Phase hook for external profilers** (`src/common/include/OdtHook.h`, #419
  precondition) — one process-wide slot (`odtHookSet`, NULL = off, the default)
  receiving six event kinds (four per `calculateGrads*` call and two per
  `optimizerStep`, so 4·(b/m) + 2 per optimizer update for a macro-batch of
  b samples at `microBatchSize` m; 4·b + 2 at the default m = 1):
  `FORWARD`/`BACKWARD` BEGIN/END around the two halves of
  `calculateGradsSequential`/`tracedGrads` (the pair tiles the call; BACKWARD
  fires even when truncated or skipped, so the count per call is constant) and
  `OPTIMIZER` BEGIN/END inside the public `optimizerStep()` (`Optimizer.h`, #429)
  — the raw `optimizerFunctions[].step()` vtable call fires nothing. Every
  shipping example steps through the wrapper (CI gate `optimizer-step-entry`
  on `examples/`, #432), so each one is a valid profiler target. Consumer:
  odt-energy-rig's `rig_marker` library (v0.2.0; GPIO markers + DWT cycles).
  Phases under ~500 µs are latency-only, never energy markers; no per-layer
  events by design (that is the trace facility above).
- **Fused pointwise primitives** (`src/arithmetic/PointwiseFused.c`, #328) — three
  single-pass fused elementwise ops that are the compute core of AdamW's moment/param
  updates (`adamWStep`, see Optimizer section above — the only consumer today), each
  with a torch-parity **rounding contract**: `lerpFloat32TensorsInplace`
  (`Tensor.lerp_`, small-weight branch) uses an explicit `fmaf()`, bit-identical to
  ATen's FMA-fused CPU kernel for `|weight| < 0.5`; `addcmulFloat32TensorsInplace`
  (`Tensor.addcmul_`) and `addcdivDenomFloat32TensorsInplace` (`Tensor.addcdiv_` parity
  without materializing torch's denom tensor) keep their multiple roundings **separate
  and left-associated** — no fusion. The separate-rounding contract is enforced by
  `-ffp-contract=off` on the `PointwiseFused` compile target, not by the in-source
  `#pragma STDC FP_CONTRACT OFF` alone: GCC ignores that pragma, and its default
  `-ffp-contract=fast` silently fuses the non-lerp ops into `vfma` on ARM (invisible on
  x86-64 CI, which needs `-mfma` to contract). A shared **identity-order gate** fail-fasts
  unless every operand is FLOAT32 with matching dimensions and identity
  `orderOfDimensions`, which deliberately sidesteps the permuted-Inplace aliasing hazard
  (#339) and makes operand aliasing (e.g. `addcmul(a, b, b, s)`) safe by construction.
  `addcdivDenomFloat32TensorsInplace`'s rounding contract is bit-identical to torch's
  macOS-ARM kernel; torch's Linux-AVX2 vectorization fuses the final multiply-add and may
  differ by up to 1 ulp in zero-accumulator regimes (#353), so its gold fixtures pin the
  documented rounding order itself rather than a torch capture.
  A latent `ODT_TRACK_INSTRUCTIONS` CMake cache var (ON in the `unit_test_debug`/
  `unit_test_asan` presets, and, by inheritance, `unit_test_ubsan`; OFF by default
  elsewhere) compiles in per-element instruction
  counters (`getLerpInstructionCounter` et al.); no caller/estimator consumes them yet —
  this is the first library wired for the mechanism (#351 tracks enabling it on the
  legacy `Square`/`Matmul` libs, which predate it and have known blockers; latent
  `#ifdef TRACK_INSTRUCTIONS` counters also exist in `Add`/`Sub`/`Mul`/`Div`, likewise
  not wired to the cache var).
- **Quantization machinery** — the 4-phase `executeOp` funnel + `executeConvert`, a
  7×7 `conversionMatrix` (every FLOAT32/INT32/SYM_INT32/SYM/ASYM/BFP pair; no BOOL
  cross-dtype conversion — only the BOOL→BOOL packed same-type copy that
  `convertTensor` handles before the matrix), grad-accumulate modes, and
  `quantizeFloatToAsym` as the single `*→ASYM` helper. `symQConfig_t` is
  **always-array** (group-quant epic; contract and decision register in
  `docs/conventions/tensor.md`): `scales[numGroups]`
  with per-tensor = numGroups 1 / groupSize 0 sentinel. Groups (numGroups > 1) are
  SHIPPED for creation (`quantizationInitSymGrouped`/`requantizeTensorInPlace`),
  FLOAT32↔SYM conversion, the `executeOp` grouped-operand gate, the ODTS/ODTR serial
  read/write path (reallocation-based, see Serialization above), and — end-to-end
  trainable — group-partial **forward AND dx** on the full GEMM family
  (Linear/Conv1d/ConvT1d, gather cores via running group-partial -- the Conv1d gather
  combines each group run with an int32 fixed-point multiply-shift, Linear keeps a
  float rescale -- scatter core via a per-group integer fold of each input code, pure
  int32 MACs (both integer paths: legacy float rescale for inputs wider than 16
  bits, no provable F >= 1, or A outside the canonical exponent range); per-channel = the special case `groupSize ==
  elemsPerOutChannel`) plus **optimizer updates** on grouped params (SGD/AdamW,
  per-group dynamic absmax requant each write-back). Rounding-error bounds for the
  backward/update paths: `docs/conventions/arithmetic-sym.md` §"Grouped backward".
  **ASYM groups are SHIPPED too (PR4)**: `asymQConfig_t` is always-array
  (`scales[]` + uint16 code-domain `zeroPoints[]`, nudged affine, qBits ≤ 16 — see
  `docs/conventions/tensor.md`), grouped FLOAT32↔ASYM conversion, and grouped ASYM
  weights train end-to-end through the SAME symmetric grouped kernels (the funnel
  shifts codes by the per-group zp into the identical signed-mantissa image — zero
  kernel changes, group-quant D5; layers pass a symQConfig-shaped view of the asym scales).
  **The HAR sweep wiring is SHIPPED (PR5, epic wiring complete)**: the
  `har_classifier` sym trainer carries the `GROUP_MODE`/`GROUP_SIZE`/`WEIGHT_DTYPE`
  env axis (per-layer divisibility fallback, resolved shapes + `group_overhead_b`
  in every log), `run_matrix.py` configs cover sym/asym{4,6} × per-channel/G64/G32 plus per-tensor asym{4,6},
  and an `ODTS_ROUNDTRIP=1` demo proves grouped-file→per-tensor-skeleton format
  parity on the real model (see `examples/har_classifier/README.md` §"Group-granular
  quantization").
  Grads, bias, gamma/beta, wires,
  and momentum stay per-tensor (funnel-enforced); `symInt32QConfig_t` (compute/wires)
  stays scalar by design.
- **BFP** (`qtype_t BFP`, block-floating-point epic PR1–PR7; the contract and decision register are
  `docs/conventions/arithmetic-bfp.md`) — packed
  two's-complement mantissas + per-group `u8` biased exponents (`bfpQConfig_t`), the
  same always-array group shape as `symQConfig_t`. The dtype-core (epic PR1) ships:
  the **complete 7×7 matrix** (all 10 `BFP` cross cells + the `[BFP][BFP]`
  per-block width-restore diagonal; the one directional gap is `BFP → SYM`(grouped),
  which fails fast with dequant-first guidance rather than silently picking a
  scalar target — conversions with a grouped-**ASYM** target are denied the same
  way, and for EVERY source dtype including BFP: `convertBfpTensorToAsymTensor`
  dies inside the shared per-tensor choke point (`requirePerTensorAsym`); route
  through FLOAT32 instead), the full owner chain (`getQLike`/copy/`freeQuantization`/
  `deepCopyQuantization`, mirroring SYM — per-tensor clone resets to zero-state,
  grouped clone deep-copies the exponent grid), `requantizeTensorInPlace` (BFP
  shape-gated), and ODTS v5. Epic PR2 adds native **compute**:
  `arithmeticFromQuantization` derives `ARITH_BFP` for BFP storage (the
  documented breaking change — the PR1 `ARITH_FLOAT32` float bridge is retired as
  the default; fake-quant is still available, pin the math slot(s) to
  `ARITH_FLOAT32` explicitly). `ARITH_BFP` runs the GEMM-family **forward**
  natively — Linear/Conv1d matmul, Conv1dTransposed via a gather-formulated
  kernel (`convTranspose1dKernelBfpGather`, BFP D9, since the scatter form has
  no per-(output, group) run to carry a block partial across) — with both
  operands blocked, `int32` same-exponent-segment partials folded via `ldexpf`,
  and a headroom guard (`bfpSegmentLimit(ma,mb) = INT32_MAX >> (ma+mb-2)`,
  fail-fast at kernel entry). The training wire table (`RematWireTable.c`,
  `rematBfpWireGrouping`) and the inference allocators (`InferenceApi.c`) carry BFP arms: wire
  `numGroups` is DERIVED from the template's `groupSize` and the wire's runtime
  element count (never the template's own `numGroups`), with a divisibility
  fail-fast. **Epic PR3 adds native backward**: `weightGrad`/`biasGrad`/`dx` all
  run `ARITH_BFP` kernels for Linear/Conv1d/Conv1dTransposed through the EXACT
  same fold contract as the forward — BFP-stored operands are never re-quantized,
  even though the backward's reduction axis differs from storage order (BFP D8
  amendment, `docs/conventions/arithmetic-bfp.md` §9) — so a uniform-BFP model
  (`layerQuantInitUniform` over one BFP template) now trains its ENTIRE loop
  natively, no pins required; pinning the backward math slots to `ARITH_FLOAT32`
  remains available as an explicit fake-quant-backward alternative. Conv1d `dx` and
  `weightGrad` (experiment, 2026-11-05) run the FLOAT32 scatter loop on `int32`
  accumulators aligned to a precomputed exponent per row group
  (`docs/conventions/arithmetic-bfp.md` §14); Conv1d `dx` is integer end to end
  (it emits the `BFP_RAW` and the dx wire is the integer re-block, SR by the op's
  mode, 2026-11-05), and so are its `weightGrad` / `biasGrad` into BFP grad storage
  under `OUT_ACC_DYNAMIC_RESCALE` (a `BFP_RAW` with a data-derived exponent,
  accumulated by the integer rescale engine, `BFP_RAW_BACKWARD_ACC`, 2026-11-05;
  FLOAT32 grads and the fixed grid keep the float path). Linear's `dx`, `weightGrad`
  and `biasGrad` follow the same contracts on its GEMM walk (`matmulBfpRawTensors`,
  2026-11-05). MaxPool1d / AvgPool1d `dx` and the input Quantization layer's
  BFP -> BFP `dx` are integer too (`BFP_RAW_BACKWARD_DX`; under BFP math AvgPool
  takes a power-of-two kernel only, the mean is an exponent shift). The model
  HEAD (Softmax forward + CrossEntropy's `p - y`) is an explicit choice declared
  by the last Softmax's config and validated at init (two heads, no default):
  **bfp** = integer Softmax and integer `p - y` (no float on the gradient path),
  **float** = float Softmax and `p - y` with ONE conversion onto the loss-grad
  wire (the Softmax's `propLossQ`); the loss value stays float (monitoring).
  CrossEntropy requires the model's last layer to be the Softmax it skips (fail
  fast otherwise, when a backward runs). BFP grad and
  optimizer-state storage (`gradInit`, `SgdApi`/`AdamWApi` momentum/moment
  cloning, PPCA replay state) is a **per-tensor-only** knob — a grouped BFP
  template is rejected at every one of those call sites ("per-tensor only, #300
  axis"), a scope decision (the accumulate/scale primitives themselves are
  grouped-generic), not a kernel limitation. `scaleOptimizerGradients`'s `BFP`
  arm and `scaleBfpTensorInPlace` make `REDUCTION_MEAN` and the default
  `TrainingEpochDefault` epoch path work with a BFP-stored grad end to end. Full
  backward contract: `docs/conventions/arithmetic-bfp.md` §5.6. **Epic PR4 adds
  the weight-less layers**: MaxPool1d/AvgPool1d/AdaptiveAvgPool1d run native
  `ARITH_BFP` forward AND backward — they have no weight operand, so the
  staging width anchor is the layer's OWN produced-wire config (`outputQ` for
  the forward, `propLossQ` for the backward), checked eagerly at op entry;
  Relu and Flatten are packed-domain transparent (per-group exponents carried
  verbatim, outside the funnel by design — Flatten's codes move byte-for-byte
  too, but Relu's forward clamps negative codes and its backward masks them:
  what is transparent for Relu is the GRID, not the code values); Dropout
  bridges through float
  (`1/(1−p)` is not a power of two and cannot fold into exponents) and derives
  fresh exponents from the masked-and-scaled absmax; and MSE/CrossEntropy gained
  BFP **fake-quant** arms, so a BFP output wire IS now evaluable through
  `inference*WithLoss`. A uniform-BFP conv1d → relu → maxpool → flatten →
  linear → softmax + CrossEntropy model trains end to end
  (`testBfpUniformPoolActivationModelTrains`). Contract:
  `docs/conventions/arithmetic-bfp.md` §5.7. **Epic PR5 adds the norms**:
  LayerNorm/GroupNorm run native `ARITH_BFP` forward AND backward — stats via the
  Reduce BFP arms (int32 segment-fold mean under the sum-headroom guard,
  dequant-center-square variance in float32), float32 normalize/affine from exact
  dequants, one OUT_WRITE pack at the produced wire; the backward is three funnel
  ops anchored on `propLossQ` (dgamma/dbeta ACC + dx OUT_WRITE), so BFP gamma/beta
  grad storage works too, and BFP constant-fill gamma/beta allocation is
  factory-supported with PR2-Decision-5-derived geometry. A uniform-BFP model
  containing BOTH norms trains natively end to end
  (`testBfpUniformNormModelTrainsAndGridsMove`). Contract + error analysis:
  `docs/conventions/arithmetic-bfp.md` §5.8. **Epic PR6 adds Softmax**: a native
  INTEGER forward (I-BERT i-exp, Alg. 3, on a fixed `2^-14` work grid, fed by a
  block-alignment shift whose rounding is the `softmaxSetBfpExpShiftRounding`
  knob — TRUNC default) and a native backward as ONE `propLossQ`-anchored funnel
  op that recomputes the forward from the logits; a uniform-BFP
  linear → softmax + MSE model trains through the native backward
  (`unitTestUniformBfpSoftmaxMseTrains`). Contract + error analysis:
  `docs/conventions/arithmetic-bfp.md` §5.9. Remaining **carrier gate**: native
  (integer) BFP CE/MSE — the losses have fake-quant arms only, an optional
  stretch filed as a follow-up. Also still out of scope: grouped BFP grad/optimizer-state
  templates (a future `#300` axis), the optimizer's `updateMath` (FLOAT32-only,
  #310, unchanged by this epic), and `optimizerClipGradNorm` (rejects packed
  SYM/ASYM/BFP grad storage — computing a norm needs unpacked values). Deviations
  from the cited literature (two's-complement mantissas, BFP D6 exponent saturation
  vs. the #227 abort discipline, the absmax-snap-up exponent rule vs. MX/MSFP,
  the PR2 kernel deviations — gather-formulated ConvT1d, the `(float)partial`
  int32→float conversion's >2^24 rounding point, ±inf fold overflow at extreme
  combined exponents — and the PR3 amendment of BFP D8 on op-local re-blocking) are in
  `docs/conventions/arithmetic-bfp.md`.
- **Weight init** — PyTorch-compatible: `INIT_DEFAULT` reproduces
  `kaiming_uniform_(a=√5)`, plus kaiming/xavier schemes (`weightInit_t`). FLOAT32-only.
  `INIT_TRUNC_NORMAL` (the ViT/KWT init) draws N(0, `.std`) cut at ±2·std by redraw
  (TF/Keras `TruncatedNormal`; `.std` 0 → 0.02, no fan rule) and sets the bias to 0;
  Linear, Conv1d, ConvTranspose1d and Conv2d take it.
  The values come from the layer's init key (`weightInit_t.key`, from `trainingRngInitKey`);
  a factory without one stops at its first draw.
- **userApi** — `inference` (single/batched/with-loss), `StateDictApi` (weight **load**
  only), `LayerWeightsApi`, `ModelValidationApi` (near-stub after PR1b.2 retired the
  SYM-producer rule), `LayerQuant` uniform config, and `StorageApi` as the single
  allocation seam (alloc primitives only in `src/userApi/`).
- **`examples_release_v3` preset** — workstation-only build for sweeps (not in CI, no unit
  tests): `CMAKE_C_FLAGS = -ffp-contract=fast -march=x86-64-v3` plus `ODT_GEMM_FP_CONTRACT=ON`.
  It changes FLOAT32 bits across the whole framework, not only in the matmul: every
  file may fuse multiply-adds (FMA) and use AVX2. Its FLOAT32 matmul is held to a relative 1e-5
  against the naive kernel instead of bit identity; the FLOAT32 GEMM tile widens to 8-float lanes.
- **Memory profiling** — with `ODT_MEM_PROFILE` (ON in the `unit_test_debug`,
  `unit_test_asan`, `unit_test_ubsan` (inherited) and `examples_memprofile` presets)
  `StorageApi` counts live `reserveMemory` bytes (`memProfileReset`/`memProfileCurrentBytes`/
  `memProfilePeakBytes`/`memProfileMark`; no-ops returning 0 otherwise).
  `MemProfile.h` adds host-only apparatus: `measurePeakStackBytes` (runs a function
  on a sentinel-painted pthread stack, returns the high-water mark) and
  `memProfileRssPeakKb` (process peak RSS). Consumed by the HAR trainers
  (`examples/har_classifier/mem_instrument.c`) and the report-only CI job
  `c-stack-watermark`.
- **Tensor rematerialization (#4)** —
  `src/userApi/training_loop/remat/`: a static wire plan (`RematPlan`; a training wire is
  FLOAT32, SYM_INT32, BFP, packed SYM (2..16 bits) or ASYM (1..16 bits), the last two
  per-tensor and stored at their packed width, so an 8-bit activation or gradient wire holds
  1 B per element. That is wire storage only: each funnel op (`ExecuteOp`) stages every
  packed operand, and its raw output, into 4 B/element int32 or float rows for the op's
  duration. Under a scheduler those rows live in its scratch block (remat D66): one block
  beside the arena, sized at init for the worst step of the plan by the layers' and losses'
  sizing functions and reported as `rematReport_t.scratchBytes`, so a training call needs
  arena + metadata + scratch bytes. The large staging buffers of its forward and backward
  steps, and of chain inference, live in a region, so their stack does not grow with the
  sequence length, signal length or image size. Smaller arrays stay on the stack and grow with
  other dimensions: per-channel and per-group statistics (BatchNorm1d; GroupNorm, batch ×
  groups), per-feature and per-row BFP exponent tables (Linear, the rank-2 matmul rows, the
  conv and pool kernels), LayerNorm's dgamma/dbeta rows (the size of gamma, so they do grow
  with the length when the layer normalizes over the length axis) and rank-sized index arrays. `rematPlanScratchBytes` re-sizes the
  plan between calls and reserves nothing; applying a new size, or a structural change (a
  layer added, pruned or frozen), needs a new scheduler. Chain
  `inference`/`inferenceWithLoss` reserve a block per layer for that layer's call and report
  none. The exception is `optimizerStep`: it takes no region and stages its operands in its
  own frame, which does grow with the parameter, 4 B × (staged operands + raw output) × the
  elements of its largest parameter update, at most 16 B per element (AdamW), while the
  scheduler's block stays resident and idle; the integer BFP update paths, and Sgd's update ops
  on FLOAT32 or SYM targets with SYM or ASYM operands (`executeUpdateOp`, 256-element chunks),
  use fixed-size chunks instead. Sgd still stages in the frame, per element, its fused
  FLOAT32-state op on a packed param (8 B) and any op that falls back to `executeOp` (an ASYM,
  SYM_INT32 or BFP target or operand): 4 B per staged operand plus the raw row, up to 16 B for
  the momentum state op. Not in `scratchBytes`: the host FLOAT32 GEMM's packing
  buffer (64-bit hosts only, one `reserveMemory` per call) and MULTI_HEAD_ATTENTION's
  factory-owned saved state (its backward buffers and recompute mode's probabilities are in
  the block, one set for all attention layers); a merge never mixes the
  SYM class with BFP; the out-of-funnel layers read the packed codes under `ARITH_SYM_INT32`,
  which the Dropout, Relu and ReLU6 factories derive from a packed template; the dx of a Relu,
  ReLU6, Dropout or Flatten carries its dy's config (the mask reads the forward activation), so
  packed activations train with FLOAT32 gradients; an MSE head writes no packed output;
  `REMAT_PLAN_STORE_ALL`/`REMAT_PLAN_LIVENESS`, or `REMAT_PLAN_SEQUENCE`: a caller's
  own TRAIN step list, length-checked before anything is reserved, copied into the
  plan, its ranges derived by one scan of the steps, and validated by the plan
  grammar; or `REMAT_PLAN_RETAIN_LIST`: a mask of the activations to keep, from which
  the plan writes the step list, recomputing each dropped activation that a backward
  step reads from the nearest present one below it, at most once; a SEQUENCE or
  RETAIN_LIST plan with more than `ODT_REMAT_MAX_RANGES` ranges, default
  1024, exits at build under either storage scheme), a step scheduler with two storage
  schemes behind one interface (`RematScheduler.h`): `REMAT_ARENA` (one resident
  block; its init places the buffers with five fixed placement orders,
  first-fit-decreasing among them, and keeps the smallest layout, so the block is
  never larger than first-fit-decreasing's) and `REMAT_HEAP` (one block per buffer),
  and a validating checker (`RematCheck.h`; a build option, `ODT_REMAT_CHECK`,
  default ON, firmware included: OFF compiles the step validator out and keeps
  operand resolution, the dispatch and key checks, the BatchNorm1d check and
  the unknown-kind exit; the `unit_test_nocheck` preset runs the suite OFF in
  CI). Training calls take a caller's
  scheduler through `trainingCall_t.remat` / `trainingRunOptions_t.remat`;
  `trainingRun` hands each eval call the same scheduler when that call's input
  fits the key (at most the keyed rows, otherwise the training shape and
  dtype; else the call runs without it): a chunk of fewer rows than the key (an
  evaluation tail) binds the keyed slots, so a tail keeps the run's heap peak. Without a scheduler a
  training call builds an ephemeral HEAP one on its own default plan, LIVENESS
  (`calculateGradsDefaultPlanSpec()`); evaluation and `inference()` without one
  keep their own buffers. `rematSchedulerReport` gives the plan's numbers (TRAIN
  wires peak, activation-only peak, arena size, padding, placement gap, metadata,
  the scratch block and the last call's observed scratch peak,
  and the plan's recompute count with the multiply-accumulate cost of its forwards
  and of its recomputes, from `layerForwardCost`, an analytic count per layer);
  every init reserves exactly what its report claims (a memory-counter test
  pins it). `rematPlanSpec_t.measureScratch` (off by default; training inits only) sizes
  each step whose walk is pure by running it on a measuring region instead of calling its
  sizing function, a cross-check of the functions. The HAR main trainer, finetune stage 2,
  the HAR residual trainer, `mnist_cnn`, `kws_tcresnet8` and `har_tcn` choose the scheme
  at start-up (`REMAT_STORAGE=arena|heap`,
  `REMAT_PLAN=store_all|liveness|retain:<j>[,<j>...]|retain:sqrt|retain:speed`,
  each optionally followed by `+inplace`,
  `DRY_PLAN=1`) and log the choice (a retain list as it runs, the last output
  always kept); the HAR memory-profiling build also logs the numbers (`mnist_cnn`
  prints them only in its `DRY_PLAN` line). `DUMP_PROBLEM=1` writes the trainer's
  model as a planner problem (one JSON line on stdout, its FNV-1a 64 hash on stderr;
  the layer types the planner accepts, below, with each BatchNorm1d's `trackRunningStats`
  and, on a DAG, each layer's input ids) and stops (`kws_tcresnet8` dumps and plans
  without its dataset when `TCR_INPUT_LEN` and `TCR_NUM_CLASSES` are set; `har_tcn`
  refuses it, since the planner accepts neither `LAST_STEP` nor `GROUPNORM` yet);
  `REMAT_BUDGET_B=<bytes>` (ARENA only) stops a run whose arena is larger,
  naming both numbers, and logs the budget (`wire_budget_b`, `wire_cost_model`).
  The budget and the planner below bound the arena only; the scratch block comes on top
  (`rematReport_t.scratchBytes`).
  The budget planner (`python/odt/planner/`, host-only Python; remat D12, remat D18)
  reads a problem file from either source: `odt.providers.build_problem` on the
  PyTorch model, written with `problem_bytes` (the primary source; rank-3 input,
  one uniform profile, FLOAT32 by default), or that dump, which stays as C's check (a test pins the IR-built
  problems to the dumped goldens byte for byte). The planner takes chain and DAG
  models (remat D65). It prints the retain plan of least recompute whose arena fits
  (`uv run -m odt.planner solve <problem> --m 1 --budget <bytes>` → `REMAT_PLAN` and
  `REMAT_BUDGET_B`) or every budget breakpoint (`frontier`); it is exact over all
  retain plans C runs: ACT n kept, with or without in-place dx on a chain; on a DAG F
  kept and no in-place dx; on any model no recompute through a tracked, unfrozen
  BatchNorm1d. Brute force over
  every mask checks it on the chain trainers, HAR residual and small DAGs; TC-ResNet8 is
  checked on a seeded sample of masks, not exhaustively. It accepts FLOAT32,
  micro-batch 1, CrossEntropy, the eleven layer types of the five trainers with goldens
  (HAR, HAR fine-tune, MNIST CNN, HAR residual, TC-ResNet8), at most 64 layers, at most
  8 skip buffers open at once, an input of rank at most 8, and wires, a wire total,
  layer forward costs and their total each at most `SIZE_MAX`.
  `examples/_shared/remat_frontier.py` writes an example's frontier as a CSV whose
  rows C measured, and `examples/_shared/remat_conformance.py` trains every frontier
  plan of HAR, HAR residual and MNIST CNN against STORE_ALL (a local check). The
  planner's known limits on DAGs are in `python/odt/planner/README.md`. Wire bytes are
  poisoned at bind/release
  under `ODT_REMAT_VERIFY` (ON in the `unit_test`/`unit_test_debug`/`unit_test_asan`
  presets and, by inheritance, `unit_test_ubsan` and `unit_test_nocheck`). A plan may recompute a
  layer's forward output during the backward phase (`REMAT_STEP_REFORWARD`,
  in a `REMAT_PLAN_SEQUENCE` step list or a `REMAT_PLAN_RETAIN_LIST` plan): the driver runs it with
  the first forward's key, so the output is the same bytes, and traces it as
  `"refwd"`; the checker admits it only while a pending backward step still
  reads that output and within 2n + 2 + n(n+1)/2 steps, and both the plan
  grammar and `rematBegin` (once per training call, with the validator OFF too)
  reject recomputing a BatchNorm1d that tracks running statistics and is not
  frozen (its second forward would move them again).
  With `rematPlanSpec_t.inPlaceDx` a ReLU, ReLU6, Dropout or Flatten backward writes
  its dx into the bytes of the gradient it reads when both have one dtype, FLOAT32 or
  SYM_INT32, and equal bytes (a BFP wire never shares); the plan keeps one
  range per such chain, the buffer table binds the chain with its root, and
  the checker admits exactly these plan-marked pairs (remat D41). The
  gradients stay bit-identical, and the shared buffers need no slots of their
  own, which can lower the plan's peak of training buffers.
  The peak stack of a training call under a recompute plan is the larger of a
  layer forward and a layer backward, as without recompute; the CI stack
  measurement runs the default plan only.
- **Examples** — 11 end-to-end training examples: `har_classifier`
  (`train_c_har_classifier` plus the `train_c_har_classifier_{adamw,sym,bfp,finetune}`
  variants — `_finetune` is the pretrain → freeze → fine-tune flow, #380 PR3 — the
  packed SYM/ASYM grads, momentum and wires trainer `train_c_sym_packed`, the
  skip-connection `train_c_har_residual` and the continual-learning `train_c_continual`),
  `ecg_anomaly_ae`, `mnist_mlp`, `mnist_cnn`, `kws_mfcc`, `kws_raw` (+ trace harness
  `trace_c_kws_raw`), `mixed_width_mlp`, `kws_tcresnet8` (`train_c_kws_tcresnet8`:
  TC-ResNet8 on Speech Commands against a PyTorch twin), `kws_kwt` (`train_c_kws_kwt`: KWT-1,
  the Keyword Transformer, on Speech Commands against a PyTorch twin), `har_tcn`
  (`train_c_har_tcn`: a dilated residual TCN with a `LAST_STEP` head on HAR, FLOAT32 variants
  without normalization, with Conv1d weight norm and with gLN, against a PyTorch twin),
  `mbv2_finetune` (`train_c_mbv2`: MobileNetV2-0.35 fine-tuned from ImageNet weights on
  Flowers102 and Oxford-IIIT Pets, in FLOAT32 and the `sym8`, `asym8a` and `bfp` arms, against a
  PyTorch twin); plus `matmul_bench` (`bench_matmul`), a FLOAT32 GEMM speed bench on the KWT
  shapes that trains nothing.
  `train_c_har_classifier_bfp` (epic #410 PR7) runs the HAR model end to end on
  BFP storage + `ARITH_BFP` compute with sweepable weight/wire blocks, widths,
  rounding and grad/state storage. Its `bfp8full_hflt` / `bfp8full_hbfp` configs run the
  whole training step integer (forward, backward, grad accumulation, mean scale,
  momentum, update; float only in the float head's loss island and the logged loss value:
  samples and one-hot labels are pre-converted to BFP before training, bit-identical to
  online conversion), behind an init-time FULL gate and the M0+ census
  `tools/bfp-census/har_train_step_roots.txt --strict`.

## Code generation (ir2c)

Host-only Python (`python/odt/`) that writes a whole training program as C on this
framework: `odt.builder` (model from a PyTorch `nn.Module`, data, loss, optimizer, loop,
optional per-layer quantization) → program IR JSON (`odt.ir`, on elastic-ai.creator's IR;
`odt.ir.validate` checks it) → `uv run -m odt.ir2c <ir.json> --out <dir>` →
`<dir>/<p>/<p>.{h,c}`. How-to: `python/odt/ir2c/README.md`; the HAR harnesses and the CMake
rule that builds generated programs: `examples/ir2c/README.md`.

- **Supported** — node types `conv1d`, `linear`, `relu`, `maxpool1d`, `avgpool1d`,
  `flatten`, `softmax` and the `ADD` function node; chain models and DAGs (`ADD` merges,
  wired through `ModelGraphApi`'s CSR input table); CrossEntropy over the Softmax the loss
  builder appends; SGD (momentum, weight decay) with FLOAT32 state and update math and
  `SR_HALF_AWAY` write-back; class-index labels, trained as one-hot rows; train and test
  splits and an optional val split; the train split takes the batch size, shuffle and
  per-epoch reshuffle of `data(...)`, the builder gives val and test batch 1, and those two
  are never shuffled but read in order.
  Loop kinds `epoch` and `finetune` (stages, each with its epochs and the nodes it
  freezes on top of the model's frozen ones; between stages the model is rebuilt and the
  trained weights move over in memory). Weights `init` (the framework's init, one key per
  node) or `keep` (the module's weights baked in as `static const float` arrays, loaded at
  Init). Per-layer packed SYM (per tensor, 2-12 bits, `HALF_AWAY` or `HALF_EVEN` initial
  encode) on the weight and bias of `conv1d`/`linear`, with a SYM_INT32 forward and
  FLOAT32 wires, grads and backward. Several programs per IR and per binary, several
  instances of one program.
- **Refused** — everything else, before any C is written. `odt.ir.validate` is the
  contract for any IR, builder-made or hand-edited, and raises `IrError` for one that
  breaks its rules (a missing or dangling reference, a loop without a test split, a value
  of the wrong type or outside the C type it becomes — a bool for a number, a batch over
  65535, an lr that is no finite float32 > 0 —, an item shape other than the model's
  input, a stage that freezes every parameter layer, a quantized node under a `finetune`
  loop, an empty type name, ...); the builder refuses with the same rules as early as it
  can. `odt.ir2c` raises `Ir2cError` for a valid IR it has no C for (another node type or
  function, an attribute such as `padding_mode` other than zeros, string padding or
  `ceil_mode`, another loss, optimizer or state format, another quant kind, an init
  scheme, `drop_last=False`). Both messages start with the IR key at fault
  (`har/model/conv2: ...`); the CLI validates before it generates, prints the message,
  exits 2 and writes no file.

  Further refusals. Shapes and wiring, names, and loop and splits are `validate`'s
  `IrError`s; the builder applies them too, except the clashes between two programs' C
  names, which only `validate` sees. The builder-only group is the builder's and its
  provider's.
  - Shapes and wiring: a node or output shape (so also the class count) other than the
    module attributes and inputs give, conv1d groups that do not divide the in and out
    channels, a quantized linear on an input of rank other than 2, two nodes sharing one
    module with parameters, a node typed as a program part (`loss`: its module would double
    as a loss part the program can name).
  - Names: a program name that clashes with another program's C names, a framework or C
    library name or a header of theirs (ignoring case), counting every framework struct,
    union and enum tag (`sparsityConfig`) and the typedefs, struct tags and headers the C
    library headers declare in the compilers' default modes on glibc, macOS or newlib (`id`
    gives `id_t`; `timeval`, `features`); a name that is a macro or constant the generated
    files see, those platform macros, the framework build's compile definitions and the
    `NDEBUG` of release builds included (`M_PI`, `DEBUG_MODE_ERROR`), or whose struct field
    is one (the quant object `SI_MESG` gives `SI_MESGQ`), or a reserved identifier (`__x`,
    `_X`, `_` alone, and any leading `_` in a program name); a program whose `<P>_*`
    macros would equal a framework constant (`step` gives `STEP_LR`).
  - Loop and splits: a loop split of a dataset other than the program's own, an option of
    another loop kind, a shuffled or reshuffled eval or test split.
  - Builder only: a partly frozen layer (`UnsupportedLayerError`), parameters other than
    weight and bias (weight_norm's `weight_g`, `weight_v`) under either weight source, a
    `freeze` or `quantize` name whose module shares its fx name with another module,
    `reshuffle_per_epoch=True` without shuffle, the data handle in place of one of its
    splits, a string as `freeze` (`TypeError`).
- **Generated C API** — `<p>.h` declares `<p>Data_t` (the caller's train/val/test
  `dataset_t`s, borrowed until Free), `<p>_t` (one instance: layers, DAG wiring, quant
  objects, optimizer, rng, loaders; caller-owned and at one address from Init to Free),
  `<p>Init(h, data)` (exits on an item or label that does not fit), `<p>Train(h, onEpoch,
  ctx)` → `trainingRunResult_t` (an `epoch` program trains on with a second call; a
  `finetune` program trains its stages once), `<p>Evaluate(h)` → `epochStats_t` over the
  test split, `<p>Predict(h, item)` (the first argmax) and `<p>Free(h)`; `<P>_*` macros
  carry the baked numbers (seed, epochs, batch, lr, ...). The source keeps no mutable
  file-scope state, so programs and instances keep no state of their own outside their
  `<p>_t`; the framework's process-wide state (its event hook, Bernoulli fill, memory
  counters) is shared by all of them.
- **Memory** — Init allocates through the framework: layers, parameters, grads,
  optimizer state, loaders and one FLOAT32 one-hot row per item of every split, all held
  until Free. `keep` weights sit in `static const` arrays (flash on an MCU) and are copied
  into the layers. A `finetune` program holds `float carry[<P>_CARRY_FLOATS]` in `<p>_t`: a
  FLOAT32 copy of every parameter layer's weight and bias, resident for the whole run
  (also for a one-stage loop) although only the stage switch uses it: give such a `<p>_t`
  static storage, not an MCU stack.

## Known gaps / partial features

- In-place backward is not available on DAG models, and a RETAIN_LIST on one keeps
  every ACT of F (remat D64); a recompute plan outside F is a hand-written SEQUENCE.
- Linear/Conv factories allocate FLOAT32 params only — settled as by-design (#270);
  SYM_INT32/SYM/ASYM/BFP params on the GEMM family via post-init
  `requantizeTensorInPlace()` (mixed_width_mlp / HAR `_sym`/`_bfp` pattern).
  LayerNorm/GroupNorm constant-fill FLOAT32/SYM_INT32/BFP gamma/beta and reject
  SYM/ASYM; BatchNorm1d is FLOAT32-only.
- No per-parameter optimizer-state dtype (one `momentumQuant`/`momentQuant` template
  is cloned for every parameter).
- Optimizer has no integer update kernel (SYM_INT32 = dequant→float→requant).
- `lossConfig_t.classWeights` is declared but unused (`defaultLossConfig` sets it
  NULL; nothing reads it).
- Serialization: sparsity stub; optimizer state is not serialized (#350) (wire
  format is fixed-width LE with checked I/O since v2, #370).
- `sparsityType_t` is scaffolding only: no kernel exploits it. `inference()` and
  `inferenceWithLoss` without a scheduler pass an input's marker on; the training
  driver and `inferenceWithLoss` on a caller's scheduler drop it (their wire
  headers carry none), and `freeSparsity` is a no-op (#478).
- Continual-learning (PPCA replay, #326) arithmetic is `ARITH_FLOAT32` only;
  no integer eigensolver exists yet (`jacobiEigSymFloat32` is float). State
  storage is unaffected (FLOAT32/SYM/ASYM/per-tensor BFP all accepted).
- `TRACK_INSTRUCTIONS` counters exist on the legacy `Square`/`Matmul` libs but are
  unsafe to enable: a name mismatch fails compilation for `Square`, both libs lack a
  reset helper, and `Matmul`'s SYM_INT32 path double-increments (#351). `Add`/`Sub`/
  `Mul`/`Div` carry latent counters too (the `Mul` per-MAC counter behind the
  header-inline `mulInt32s` is selected in the including translation unit); none
  of these libs gets the define from `ODT_TRACK_INSTRUCTIONS` (only
  `PointwiseFused` does).
- BFP (block-floating-point epic PR1–PR7) native compute now covers
  Linear/Conv1d/Conv1dTransposed **forward AND backward**: `ARITH_BFP` runs
  both, with both operands blocked and headroom-guarded `int32` block
  partials, and a uniform-BFP model trains its entire loop natively with no
  pins required (`docs/conventions/arithmetic-bfp.md` §5.6). BFP grad and
  optimizer-state storage is a per-tensor-only knob (`gradInit`,
  `SgdApi`/`AdamWApi` momentum/moment cloning, PPCA replay state all reject a
  grouped BFP template — a future `#300` axis, not a primitive limitation).
  BFP **wires** (a layer's `outputQ`/`propLossQ`) are SHIPPED: the training wire
  table (`RematWireTable.c`) and the inference allocators (`InferenceApi.c`) carry
  BFP arms — wire `numGroups` derives from the template's `groupSize` and the
  wire's runtime element count, with a divisibility fail-fast rather than a
  silent floor. **Epic PR4 shipped the weight-less layers**
  (`docs/conventions/arithmetic-bfp.md` §5.7):
  pooling (MaxPool1d/AvgPool1d/AdaptiveAvgPool1d) runs native `ARITH_BFP`
  forward AND backward, anchored on the layer's own `outputQ`/`propLossQ`
  (no weight operand to stage at); Relu and Flatten carry the per-group
  exponents verbatim in the packed domain, deliberately outside the funnel
  (Flatten's codes are verbatim too; Relu's forward clamps and its backward
  masks them);
  Dropout bridges through float and re-derives exponents; and MSE/
  CrossEntropy gained BFP fake-quant arms, so a BFP **final/loss-facing**
  output wire IS evaluable through `inference*WithLoss` (BFP PR2-Decision 9 is
  superseded). **Epic PR5 shipped the norms**
  (`docs/conventions/arithmetic-bfp.md` §5.8): LayerNorm/GroupNorm run
  native `ARITH_BFP` forward AND backward (stats via the Reduce BFP arms,
  float32 normalize/affine from exact dequants, three funnel backward ops
  anchored on `propLossQ`), with BFP constant-fill gamma/beta params and
  per-tensor BFP gamma/beta grad storage included. **Epic PR6 shipped Softmax**
  (`docs/conventions/arithmetic-bfp.md` §5.9): a native INTEGER forward
  (I-BERT i-exp on a fixed `2^-14` grid after a per-block alignment shift, with
  the `softmaxSetBfpExpShiftRounding` research knob — TRUNC default) and a
  native backward as ONE `propLossQ`-anchored funnel op recomputing the forward
  from the logits. Pinning `forwardMath = ARITH_FLOAT32` still buys a fake-quant
  forward over BFP wires; the backward has no such opt-out (its FLOAT32/SYM arms
  fail fast on BFP wires). What remains gated:
  - **native (integer) BFP losses** — CE/MSE have fake-quant BFP arms only; an
    optional stretch goal, filed as a follow-up issue.
- Code generation (ir2c) covers the subset under "Code generation (ir2c)" above: no
  ASYM, BFP or grouped quantization, no quantized wires, grads or backward, no quantized
  node under a `finetune` loop, micro-batch 1 only, no other layer types, losses or
  optimizers, no LR/batch-size schedulers, no remat plan (the default training driver),
  and the `finetune` carry buffer stays resident for the whole run.
