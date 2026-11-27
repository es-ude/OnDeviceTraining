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
cmake --preset examples_release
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
`bench_matmul` and runs it pinned with `taskset -c 2` (`--cpu -1` runs
unpinned, `--preset` and `--reps` override the defaults). It writes both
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
