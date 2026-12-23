# matmul_bench — FLOAT32 GEMM speed bench

Times the live FLOAT32 matmul entry (`matmulFloat32Tensors` /
`matmulFloat32TensorsWithBias`, `Matmul.h`) against the frozen naive kernel
`matmulFloat32Reference` (`MatmulReference.h`) on the GEMM shapes of a KWT
(Keyword Transformer) training step. It reports absolute GMAC/s per shape,
the ratio against a previous kernel and the ratio against the naive kernel.

`matmulFloat32Reference` is a verbatim copy of the naive kernel as it was
before any speed work. No layer links it; it is the test oracle and the
baseline here. The build option `ODT_MATMUL_REFERENCE=ON` routes every
FLOAT32 matmul to it, so a whole training run can be timed against the naive
kernel at any commit.

## Run it

```bash
CC=gcc cmake --preset examples_release   # timings use gcc; the dev shell exports CC=clang
cmake --build --preset examples_release --target bench_matmul
taskset -c 2 ./build/examples_release/examples/matmul_bench/bench_matmul \
    --shapes kwt --reps 10 --json bench.json
```

- `--shapes kwt` (default) is the shape set below; `--shapes smoke` is three
  tiny shapes for checking the CLI and the JSON (their numbers mean nothing).
- `--reps N` (default 10) timed repetitions after `--warmup N` (default 2)
  untimed ones; the report is the median.
- Inside each repetition the reference and the live kernel run back to back,
  so drift on a busy machine hits both and their ratio stays meaningful.
- `bits` / `bitIdentical` says whether the live kernel's output matches the
  reference's bit for bit on that shape (it must, under the default host
  flags).
- Single-threaded. Pin it to one CPU; numbers from an unpinned or shared
  machine are for ratios only.
- `rel err` / `maxRelError` is max |cur − ref| / max |ref| over the output:
  the measure for a build that may fuse multiply-adds (`examples_release_v3`),
  where bit identity is not the contract.

The JSON holds, per shape, `m`, `k`, `n`, the layout flags, the median
seconds and GMAC/s of `reference` and `current`, `bitIdentical` and
`maxRelError`, plus the compiler version.

### Two revisions: `run_bench.py`

```bash
uv run examples/matmul_bench/run_bench.py --cur <rev> --prev <rev> --out <dir> [--fetch <remote>]
```

Run it inside the dev shell from the repo. For each revision it adds a jj
workspace named after the commit id next to the repo (`--work-root` to move
them), deletes and re-creates `build/examples_release` there, builds
`bench_matmul` with gcc (`--cc` to change it: the dev shell exports
`CC=clang`, so a plain `cmake --preset` there builds with clang) and runs
it pinned with `taskset -c 2` (`--cpu -1` runs unpinned, `--preset` and
`--reps` override the defaults). `--prev-preset` builds `--prev` with another
preset, so one commit can be compared under two presets. It writes both
JSONs and `table.md`: per shape the live kernel's GMAC/s, the ratio vs the
`--prev` kernel and the ratio vs the naive kernel of the same run, the
geometric means over the set, and the worst shape vs prev. Without `--prev`
the table has the naive ratios only.

## Shape set (`--shapes kwt`)

KWT with 99 tokens, width D = 64, MLP width 256, micro-batch 64, so the
token rows are R = 99 · 64 = 6336. Linear stores its weight as `[out, in]`
and passes:

| op | product | A | B |
|---|---|---|---|
| forward (`.fwd`, with bias) | X `[R,in]` · Wᵀ | contiguous | transposed view of W |
| input grad (`.dX`) | dY `[R,out]` · W `[out,in]` | contiguous | contiguous |
| weight grad (`.dW`) | dYᵀ `[out,R]` · X `[R,in]`, reduction over R | transposed view of dY | contiguous |

for the four projections `qkv` (64→192), `out` (64→64), `mlp1` (64→256) and
`mlp2` (256→64). The attention products run per sample on `[T, .]` buffers
(T = 99, head width 64):

| shape | product | transposed view |
|---|---|---|
| `attn.QKt` | S = Q · Kᵀ, 99×64×99 | B (K) |
| `attn.PV` | O = P · V, 99×99×64 | none |
| `attn.dQ` | dQ = dS · K, 99×99×64 | none |
| `attn.dK` | dK = dSᵀ · Q, 99×99×64 | A (dS) |
| `attn.dP` | dP = dO · Vᵀ, 99×64×99 | B (V) |
| `attn.dV` | dV = Pᵀ · dO, 99×99×64 | A (P) |

The attention layouts are the ones a tensor-view implementation would pass;
a kernel that reads per-head slices of a fused buffer with a leading
dimension sees the same products with different strides.

## Kernels behind the live entry

Every kernel below adds each element's k terms in order 0..k−1 from its
seed (the bias, if any), so under the default host flags its output is the
naive kernel's bit for bit.

- **Direct strided loop** (`gemmFloat32Direct`): reads the operands through
  their strides with direct indexing, one element at a time. No heap scratch.
- **Cache-blocked register tile with packed panels** (64-bit hosts): a block
  of C is accumulated in 4-lane GNU vector-extension values. A KC × NC block
  of op(B) (256 × 256) is packed into 8-column panels; the packing absorbs a
  transposed B, so the tile never gathers B lanes from a stride. op(A) is
  packed one 6-row panel at a time,
  each value written once per lane, so the tile loads a broadcast A value
  instead of shuffling one (SSE2 has no broadcast load). On these packed
  operands the register tile is 6 × 8: its 12 accumulators fit the 16 SSE
  registers. A k longer than KC runs in K blocks that carry each element's
  partial sum through C, the bias seed only at the first block. Edge tiles
  run on a zero-padded local tile with the same order. The pack scratch
  comes from `reserveMemory`, sized to the call (at most 280 KiB) and freed
  before return.

The blocked path, with its 4-lane broadcast copy of A, its per-call scratch
and the 6 × 8 vector tile, is compiled only for 64-bit hosts (x86-64,
arm64). Every other target (Cortex-M, RISC-V and the rest) runs the direct
strided loop or the MCU tile below: no heap scratch and no lane broadcast,
with the same per-element order and so the same bits.

### `examples_release_v3` (AVX2, FMA)

`examples_release_v3` builds with `-ffp-contract=fast -march=x86-64-v3` and
`ODT_GEMM_FP_CONTRACT=ON`. Under `__AVX2__` the tile uses 8-float lanes,
NR = 16 and KC = 128 (6 × 16, still 12 accumulators in the 16 ymm
registers). The preset's `CMAKE_C_FLAGS` change FLOAT32 bits across the
whole framework, not only in the matmul, so it builds no unit tests. Its
bits are not the naive kernel's (FMA); `rel err` / `maxRelError` is the
measure there. Built with `-march=x86-64-v3` but without FMA
(`ODT_GEMM_FP_CONTRACT=OFF`), the 8-lane kernel keeps each element's order.

### MCU tile: the default on Cortex-M cores with an FPU

`gemmFloat32Scalar4x4` holds a 4 × 4 block of C in 16 scalar accumulators, read straight from the
strided operands (no scratch, no vectors); the direct loop computes one element at a time. Both give
the naive kernel's bits and both are pinned by host unit tests.

`ODT_GEMM_TILE=AUTO` (the default) picks the tile where the compiler targets an M-profile
core with a single-precision FPU (`__ARM_ARCH_PROFILE == 'M'` and bit 2 of `__ARM_FP`: M4F, M33
and M7 built with `-mfloat-abi=hard` or `softfp`) and the direct loop on every other MCU target
(M0+, M3, a soft-float build). For an A/B on a board, build the firmware with
`-DODT_GEMM_TILE=ON` and `=OFF`; each forces its kernel on any MCU target.
