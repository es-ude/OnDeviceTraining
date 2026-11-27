# matmul_bench — FLOAT32 GEMM speed bench

Times the live FLOAT32 matmul entry (`matmulFloat32Tensors` /
`matmulFloat32TensorsWithBias`, `Matmul.h`) against the frozen naive kernel
`matmulFloat32Reference` (`MatmulReference.h`) on the GEMM shapes of a KWT
(Keyword Transformer) training step. Every speed change to the FLOAT32 GEMM
is measured with it: absolute GMAC/s per shape, the ratio against the
previous kernel and the ratio against the naive kernel.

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

The JSON holds, per shape, `m`, `k`, `n`, the layout flags, and the median
seconds and GMAC/s of `reference` and `current`, plus the compiler version.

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
`--reps` override the defaults). It writes both
JSONs and `table.md`: per shape the live kernel's GMAC/s, the ratio vs the
`--prev` kernel and the ratio vs the naive kernel of the same run, the
geometric means over the set, and the gate line (geometric mean vs prev and
the worst shape, which must stay at or above 0.95). Without `--prev` the
table has the naive ratios only.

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

## Workstation baseline (naive FLOAT32 kernel)

Commit `80882f9b45c5` (`feat(bench): frozen reference matmul and KWT GEMM
bench`), preset `examples_release` (`-ffp-contract=fast -O3 -DNDEBUG`), gcc
15.2.0 (dev shell, `CC=gcc`), Ryzen 9 9950X, `taskset -c 2`, `--reps 10`
after 2 warm-ups, three runs. At that commit the live entry *is* the naive
kernel, so the naive ratio only shows the noise. The machine was loaded
(load average 28–29 of 32 threads from another job) while this ran, so the
absolute numbers may sit a little low. The three runs agree to within 2 %.

| shape | M×K×N | aT | bT | naive GMAC/s (median of 3 runs) | min–max | live / naive |
|---|---|---|---|---|---|---|
| qkv.fwd | 6336×64×192 | N | T | 0.0723 | 0.0723–0.0723 | 0.994 |
| qkv.dX | 6336×192×64 | N | N | 0.0730 | 0.0729–0.0730 | 1.009 |
| qkv.dW | 192×6336×64 | T | N | 0.0610 | 0.0599–0.0611 | 1.006 |
| out.fwd | 6336×64×64 | N | T | 0.0722 | 0.0720–0.0722 | 0.994 |
| out.dX | 6336×64×64 | N | N | 0.0725 | 0.0724–0.0725 | 1.009 |
| out.dW | 64×6336×64 | T | N | 0.0630 | 0.0630–0.0633 | 1.006 |
| mlp1.fwd | 6336×64×256 | N | T | 0.0723 | 0.0722–0.0723 | 0.996 |
| mlp1.dX | 6336×256×64 | N | N | 0.0730 | 0.0730–0.0730 | 1.009 |
| mlp1.dW | 256×6336×64 | T | N | 0.0609 | 0.0609–0.0610 | 1.006 |
| mlp2.fwd | 6336×256×64 | N | T | 0.0728 | 0.0728–0.0729 | 0.995 |
| mlp2.dX | 6336×64×256 | N | N | 0.0725 | 0.0724–0.0725 | 1.009 |
| mlp2.dW | 64×6336×256 | T | N | 0.0588 | 0.0584–0.0598 | 1.004 |
| attn.QKt | 99×64×99 | N | T | 0.0724 | 0.0717–0.0727 | 1.007 |
| attn.PV | 99×99×64 | N | N | 0.0728 | 0.0727–0.0730 | 1.010 |
| attn.dQ | 99×99×64 | N | N | 0.0733 | 0.0727–0.0733 | 1.007 |
| attn.dK | 99×99×64 | T | N | 0.0727 | 0.0725–0.0734 | 1.006 |
| attn.dP | 99×64×99 | N | T | 0.0728 | 0.0725–0.0731 | 1.009 |
| attn.dV | 99×99×64 | T | N | 0.0728 | 0.0721–0.0728 | 1.018 |
| **geomean** | | | | **0.0699** | | 1.005 |

Every shape was bit-identical between the two entries.

**Needed ratio.** The sweep budget is 2.6·10^15 MAC in 48 h, which is
15.05 GMAC/s. With an expected thread gain of 1.5 the single-thread kernel
must reach 15.05 / 1.5 = 10.03 GMAC/s:

needed ratio = 15.05 / (0.0699 × 1.5) ≈ **144×** the naive kernel (geomean
over the set; MAC-weighted, 0.0680 GMAC/s, it is ≈ 147×).

The naive kernel is far below the 1.7 GMAC/s that the 5× target assumed,
about 24× slower. The cost is the per-element index maths
(`calcElementIndexByIndices` and byte-wise loads for every operand read),
not the multiply-adds. A 5× gain over this baseline is therefore not a
meaningful target; the speed work has to be judged against the ≈ 144× above.
