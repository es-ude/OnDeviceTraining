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

## Speed change 1: strided GEMM core with direct indexing

Commit `c2cb5bfe3d17` (`perf(matmul): strided FLOAT32 GEMM core with direct
indexing`) against the previous kernel `b75e89d3e5a4` (the naive one).
`run_bench.py` with preset `examples_release`, gcc 15.2.0, Ryzen 9 9950X,
`taskset -c 2`, `--reps 10` after 2 warm-ups, three runs. The machine was
idle (load average 0.15–1.00, the bench's own thread included). Per shape,
the three runs agree to within 8 % (qkv.fwd); 14 of the 18 shapes agree to within 2.5 %. The
geometric mean vs prev is 17.34 / 17.45 / 17.37 over the three runs.

| shape | M×K×N | aT | bT | GMAC/s (median of 3 runs) | min–max | vs prev | vs naive | bits = naive |
|---|---|---|---|---|---|---|---|---|
| qkv.fwd | 6336×64×192 | N | T | 4.0597 | 4.0547–4.3859 | 23.74 | 23.56 | yes |
| qkv.dX | 6336×192×64 | N | N | 3.2184 | 3.0788–3.2245 | 18.80 | 18.78 | yes |
| qkv.dW | 192×6336×64 | T | N | 1.0922 | 1.0878–1.0933 | 8.52 | 8.59 | yes |
| out.fwd | 6336×64×64 | N | T | 4.3600 | 4.3510–4.3671 | 25.22 | 25.43 | yes |
| out.dX | 6336×64×64 | N | N | 4.3445 | 4.3378–4.3473 | 25.14 | 25.16 | yes |
| out.dW | 64×6336×64 | T | N | 1.1017 | 1.0972–1.1119 | 8.25 | 8.42 | yes |
| mlp1.fwd | 6336×64×256 | N | T | 4.4106 | 4.4093–4.4131 | 25.64 | 25.73 | yes |
| mlp1.dX | 6336×256×64 | N | N | 2.7969 | 2.7432–2.8082 | 16.64 | 16.58 | yes |
| mlp1.dW | 256×6336×64 | T | N | 0.7483 | 0.7425–0.7502 | 5.84 | 5.92 | yes |
| mlp2.fwd | 6336×256×64 | N | T | 3.2617 | 3.1514–3.2619 | 18.65 | 18.71 | yes |
| mlp2.dX | 6336×64×256 | N | N | 3.1720 | 3.0380–3.1809 | 19.28 | 19.18 | yes |
| mlp2.dW | 64×6336×256 | T | N | 0.8374 | 0.8225–0.8426 | 6.63 | 6.64 | yes |
| attn.QKt | 99×64×99 | N | T | 4.3006 | 4.2990–4.3027 | 24.76 | 24.80 | yes |
| attn.PV | 99×99×64 | N | N | 4.0535 | 4.0521–4.0554 | 23.24 | 23.27 | yes |
| attn.dQ | 99×99×64 | N | N | 4.0539 | 4.0516–4.0555 | 23.28 | 23.26 | yes |
| attn.dK | 99×99×64 | T | N | 4.0508 | 4.0485–4.0542 | 23.37 | 23.24 | yes |
| attn.dP | 99×64×99 | N | T | 4.2989 | 4.2974–4.3030 | 24.77 | 24.84 | yes |
| attn.dV | 99×99×64 | T | N | 4.0501 | 4.0480–4.0504 | 23.29 | 23.24 | yes |
| **geomean** | | | | 2.81 | | **17.37** | 17.41 | |

Gate K5 passes: the stated gain is ≥ 2×, the geometric mean vs prev is 17.37×,
and the worst shape is mlp1.dW at 5.84× (≥ 0.95). Every shape stays bit-identical
to the naive kernel. The large dW forms (A transposed, reduction over the 6336
rows) are the slow ones, at 0.75–1.1 GMAC/s: with an i-j-k loop, both of their
operands are read with a stride across rows. Against the ≈ 144× that is needed,
this change brings 17.4×.

## Speed change 2: register-tiled micro-kernel

Commit `747bfb021843` (`perf(matmul): register-tiled FLOAT32 micro-kernel`)
against the previous kernel `ffe030fdb6af` (speed change 1). `run_bench.py`
with preset `examples_release`, gcc 15.2.0, Ryzen 9 9950X, `taskset -c 2`,
`--reps 10` after 2 warm-ups, three runs. The machine was idle (load average
0.05–1.00, the bench's own thread included). Per shape, the three runs agree
to within 2 %. The geometric mean vs prev is 9.04 / 9.67 / 8.98 over the
three runs (the spread is in the previous kernel's timings).

An 8×8 block of C is accumulated in 4-lane GNU vector-extension values over
the whole k loop; each element still starts from its seed and adds its k
terms in order 0..k−1. Rows and columns past the last full tile take the
per-element path. The tile was picked with a scratch sweep of MR×NR on the
same machine (4×4 … 16×4; 8×8 was best at 9.2–9.3× over speed change 1,
4×8 about 6 % behind). The same tile written as plain C (a `float` array
accumulator) also passes the gate but reaches only 2.6–3.4× for most tiles
(5.7× at 3×16): gcc vectorises the k loop instead of the tile's columns.

| shape | M×K×N | aT | bT | GMAC/s (median of 3 runs) | min–max | vs prev | vs naive | bits = naive |
|---|---|---|---|---|---|---|---|---|
| qkv.fwd | 6336×64×192 | N | T | 24.3858 | 24.3632–24.4622 | 5.55 | 142.06 | yes |
| qkv.dX | 6336×192×64 | N | N | 28.9182 | 28.8865–28.9294 | 9.35 | 168.41 | yes |
| qkv.dW | 192×6336×64 | T | N | 29.3934 | 29.3772–29.4404 | 27.17 | 231.85 | yes |
| out.fwd | 6336×64×64 | N | T | 24.1217 | 24.0903–24.1375 | 5.54 | 140.37 | yes |
| out.dX | 6336×64×64 | N | N | 28.3392 | 28.3346–28.3533 | 6.53 | 164.15 | yes |
| out.dW | 64×6336×64 | T | N | 29.2135 | 29.1725–29.2353 | 26.36 | 222.68 | yes |
| mlp1.fwd | 6336×64×256 | N | T | 24.4239 | 24.4228–24.4675 | 5.57 | 142.51 | yes |
| mlp1.dX | 6336×256×64 | N | N | 29.1706 | 29.1225–29.1957 | 10.46 | 172.82 | yes |
| mlp1.dW | 256×6336×64 | T | N | 28.4007 | 28.2946–28.6581 | 37.78 | 224.83 | yes |
| mlp2.fwd | 6336×256×64 | N | T | 25.0812 | 25.0152–25.0932 | 7.69 | 143.99 | yes |
| mlp2.dX | 6336×64×256 | N | N | 28.7436 | 28.7261–28.7787 | 9.07 | 173.49 | yes |
| mlp2.dW | 64×6336×256 | T | N | 27.0336 | 26.7180–27.1131 | 32.20 | 214.22 | yes |
| attn.QKt | 99×64×99 | N | T | 18.7593 | 18.4197–18.7815 | 4.38 | 108.40 | yes |
| attn.PV | 99×99×64 | N | N | 24.0248 | 23.9972–24.0340 | 5.93 | 138.23 | yes |
| attn.dQ | 99×99×64 | N | N | 24.0248 | 23.9835–24.0248 | 5.93 | 138.06 | yes |
| attn.dK | 99×99×64 | T | N | 23.9972 | 23.9652–24.0018 | 5.93 | 138.06 | yes |
| attn.dP | 99×64×99 | N | T | 18.7509 | 18.4062–18.7534 | 4.36 | 108.16 | yes |
| attn.dV | 99×99×64 | T | N | 23.9876 | 23.9697–24.0018 | 5.92 | 138.08 | yes |
| **geomean** | | | | 25.38 | | **9.02** | 157.60 | |

Gate K5 passes: the stated gain is ≥ 2×, the geometric mean vs prev is 9.02×
(geomean of the per-shape medians), and the worst shape is attn.dP at 4.36×
(≥ 0.95). Every shape stays bit-identical to the naive kernel. The slowest
forms are now those with a transposed B (the B columns are gathered lane by
lane) and the 99-wide attention products, whose last 3 rows and columns take
the per-element path. Single-threaded, the kernel is now 157.6× the naive
one, above the ≈ 144× that the sweep budget needs.

## Speed change 3: cache blocking and packed panels

Commit `c9d9b3f11032`, same tree as `21f1555ed949` (`perf(matmul): cache-blocked FLOAT32 GEMM with packed
B panels`) against the previous kernel `7e41be69dd53` (speed change 2).
`run_bench.py` with preset `examples_release`, gcc 15.2.0, Ryzen 9 9950X,
`taskset -c 2`, `--reps 10` after 2 warm-ups, three runs. The machine was
idle apart from the bench (load average 0.2 before, 1.0 during the runs: the
bench's own thread). Per shape, the three runs agree to within 0.6 %. The
geometric mean vs prev is 1.313 / 1.307 / 1.309 over the three runs, and the
worst shape is out.dW at 1.060 / 1.067 / 1.062.

A KC × NC block of op(B) (256 × 256) is packed into 8-column panels; the
packing absorbs a transposed B, so the tile no longer gathers lanes. op(A) is
packed one 6-row panel at a time, each value written once per lane, so the
tile loads a broadcast A value instead of shuffling one (SSE2 has no
broadcast load). On these packed operands the register tile is 6 × 8: its 12
accumulators fit the 16 SSE registers, where 8 × 8 spills. A k longer than KC
runs in K blocks that carry each element's partial sum through C, the bias
seed only at the first block, so each element still adds its k terms in order
0..k−1. Edge tiles run on a zero-padded local tile with the same order. The
pack scratch comes from `reserveMemory`, sized to the call (at most 280 KiB)
and freed before return.

| shape | M×K×N | aT | bT | GMAC/s (median of 3 runs) | min–max | vs prev | vs naive | bits = naive |
|---|---|---|---|---|---|---|---|---|
| qkv.fwd | 6336×64×192 | N | T | 35.6547 | 35.6505–35.7185 | 1.46 | 207.05 | yes |
| qkv.dX | 6336×192×64 | N | N | 34.3999 | 34.3811–34.4676 | 1.19 | 200.09 | yes |
| qkv.dW | 192×6336×64 | T | N | 33.8853 | 33.8746–33.9753 | 1.15 | 266.12 | yes |
| out.fwd | 6336×64×64 | N | T | 34.0195 | 33.9637–34.1061 | 1.41 | 197.64 | yes |
| out.dX | 6336×64×64 | N | N | 34.0543 | 34.0264–34.1043 | 1.20 | 197.04 | yes |
| out.dW | 64×6336×64 | T | N | 31.1013 | 31.0608–31.1014 | 1.06 | 237.06 | yes |
| mlp1.fwd | 6336×64×256 | N | T | 36.0274 | 36.0202–36.0589 | 1.47 | 209.76 | yes |
| mlp1.dX | 6336×256×64 | N | N | 34.6915 | 34.6193–34.6974 | 1.19 | 205.33 | yes |
| mlp1.dW | 256×6336×64 | T | N | 33.8280 | 33.8163–33.8403 | 1.19 | 267.76 | yes |
| mlp2.fwd | 6336×256×64 | N | T | 34.6981 | 34.6446–34.7320 | 1.38 | 199.26 | yes |
| mlp2.dX | 6336×64×256 | N | N | 36.1673 | 36.1212–36.2190 | 1.26 | 218.17 | yes |
| mlp2.dW | 64×6336×256 | T | N | 33.1034 | 33.0892–33.1512 | 1.23 | 262.92 | yes |
| attn.QKt | 99×64×99 | N | T | 30.4660 | 30.4142–30.4807 | 1.62 | 175.52 | yes |
| attn.PV | 99×99×64 | N | N | 31.3522 | 31.2889–31.3914 | 1.30 | 180.41 | yes |
| attn.dQ | 99×99×64 | N | N | 31.3350 | 31.2725–31.4300 | 1.30 | 180.43 | yes |
| attn.dK | 99×99×64 | T | N | 31.3679 | 31.3663–31.3836 | 1.31 | 180.22 | yes |
| attn.dP | 99×64×99 | N | T | 30.3856 | 30.3848–30.4660 | 1.62 | 175.87 | yes |
| attn.dV | 99×99×64 | T | N | 31.3749 | 31.3585–31.4229 | 1.31 | 180.81 | yes |
| **geomean** | | | | 33.16 | | **1.306** | 205.82 | |

Gate K5 passes: the stated gain is ≥ 1.3×, the geometric mean vs prev is
1.306× (geomean of the per-shape median ratios; 1.307–1.313 per run), and the
worst shape is out.dW at 1.06× (≥ 0.95). Every shape stays bit-identical to
the naive kernel. The transposed-B forward products and the 99-wide attention
products gain most (1.38–1.62×). The dW products (reduction over the 6336
rows) gain least (1.06–1.23×), although K blocking was aimed at them: the
register-tiled kernel already ran them at 27–29 GMAC/s, because its operands
streamed contiguously. Single-threaded, the kernel is now 205.8× the naive
one (33.2 GMAC/s).

The blocked path, with its 4-lane broadcast copy of A, its per-call scratch
of up to 280 KiB and the 6 × 8 vector tile, is compiled only for 64-bit hosts
(x86-64, arm64). Every other target (Cortex-M, RISC-V and the rest) runs
`gemmFloat32Direct`, the direct strided loop of speed change 1: no heap
scratch and no lane broadcast, with the same per-element order and so the
same bits. MCUs stay on it until an MCU tile is measured on the target.

## Speed change 4: `examples_release_v3` (AVX2, FMA)

`build(presets): examples_release_v3`, measured as commit `8a1656c24da8` (the 8-lane kernel as
probe `ffc28758bec4`): the same commit under `examples_release_v3` (`-ffp-contract=fast
-march=x86-64-v3`, `ODT_GEMM_FP_CONTRACT=ON`) against `examples_release`, gcc 15.2.0, Ryzen 9
9950X, one thread, `taskset -c 2`, `--reps 10`. That commit sat on a since-removed thread seam,
unused at one thread; its GEMM code is the code of this commit. The preset's `CMAKE_C_FLAGS` change
FLOAT32 bits across the whole framework, not only in the matmul, so it builds no unit tests.

With the kernel's fixed 4-float lanes, the v3 build ran only 1.18× the default build (geomean,
worst 1.15×): AVX2 and FMA on 128-bit vectors. Under `__AVX2__` the tile now uses 8-float lanes,
NR = 16 and KC = 128 (6 × 16, still 12 accumulators in the 16 ymm registers). With that the v3 build
runs at 49–75 GMAC/s (geomean 1.79× vs a default build at 33–36 GMAC/s, in a run of the same
kernel as an uncommitted probe; worst shape out.dW 1.59×). In the run of the committed id the
default arm itself measured 26–34 GMAC/s, below every other default run here, so its 2.07× ratio
overstates the gain; the v3 numbers themselves matched the probe within 1 %. Either way the stated
≥ 1.2× is met.

The v3 bits are not the naive kernel's (FMA): the max relative error, max |cur − ref| / max |ref|,
is at most 4.5e-7 on every shape, well inside the 1e-5 the build is held to. Built with
`-march=x86-64-v3` but without FMA (`ODT_GEMM_FP_CONTRACT=OFF`), the 8-lane kernel passes the
bit-identity unit tests on the workstation (gcc 15.2.0), so the lanes themselves keep each
element's order.

## MCU tile: the default on Cortex-M cores with an FPU

`gemmFloat32Scalar4x4` holds a 4 × 4 block of C in 16 scalar accumulators, read straight from the
strided operands (no scratch, no vectors); the direct loop computes one element at a time. Both give
the naive kernel's bits and both are pinned by host unit tests.

Rig result (2026-11-29, `gemm_tile` firmware, tile / direct): on the RP2350 (Cortex-M33 with FPU)
time 0.36–0.40 and energy 0.38; on the RP2040 (Cortex-M0+, no FPU) time 0.983–0.988, under the
5 % kill line. Static code, arm-gcc 10.3 at `-O2` with an FPU: the tile's inner loop keeps the 16
accumulators in FP registers with no stack spills and does 8 loads per 16 multiply-adds, where the
direct loop does 2 loads per multiply-add; without an FPU each multiply-add is a library call and
the loads no longer dominate.

So `ODT_GEMM_TILE=AUTO` (the default) picks the tile where the compiler targets an M-profile
core with a single-precision FPU (`__ARM_ARCH_PROFILE == 'M'` and bit 2 of `__ARM_FP`: M4F, M33
and M7 built with `-mfloat-abi=hard` or `softfp`) and the direct loop on every other MCU target
(M0+, M3, a soft-float build). For an A/B on the rig, build the firmware with
`-DODT_GEMM_TILE=ON` and `=OFF`; each forces its kernel on any MCU target.
