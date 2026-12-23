"""JSON log schema shared by train_pytorch.py and train_c.c.

The C side writes this format by hand using printf, so the schema here
is also the contract C must follow. Keep keys ASCII and avoid nested
constructs that complicate hand-written JSON emission.
"""
# Deliberately NO `from __future__ import annotations`: stringized annotations
# make typing.TypedDict put every NotRequired key into __required_keys__, so the
# optional-key declarations below become runtime lies (pinned by
# python/tests/test_log_schema.py).
import json
import re
from pathlib import Path
from typing import NotRequired, TypedDict


class TrainConfig(TypedDict):
    epochs: int
    batch: int
    lr: float
    momentum: NotRequired[float]  # absent for optimizers without momentum (#328)
    seed: int
    shuffle_seed: NotRequired[int]  # the loader's own seed in older logs; absent = `seed` drives the order too
    lr_schedule: NotRequired[str]  # "none" | "cosine" (#327) | "step" | "exp" (batch-size scheduler port) | "warmup_cosine" (kws_kwt); absent = constant LR
    lr_min: NotRequired[float]
    optimizer: NotRequired[str]  # "sgd" | "adamw" (#328); absent = sgd
    weight_decay: NotRequired[float]
    weight_dtype: NotRequired[str]  # "sym" | "asym" | "bfp"
    sym_wires: NotRequired[int]  # c-sym-weights: 0/1 SYM_INT32 activation + dx wires (SYM_WIRES); absent = 0
    sym_bwd: NotRequired[int]  # c-sym-weights: 0/1 SYM_INT32 dW/db/dx math (SYM_BWD); absent = 0
    group_mode: NotRequired[str]  # "tensor" | "channel" | "size" (#300); absent = tensor
    group_size: NotRequired[int]  # GROUP_SIZE when group_mode == "size"; 0 otherwise
    groups_resolved: NotRequired[dict[str, list[int]]]  # per-layer [numGroups, groupSize] (#300)
    group_overhead_b: NotRequired[int]  # Σ per-tensor numGroups·(4 + asym?2:0), all 8 param tensors (#300)
    odts_roundtrip: NotRequired[str]  # "ok" iff ODTS_ROUNDTRIP=1 demo passed; absent otherwise (#300)
    bs_schedule: NotRequired[str]  # "none" | "step" | "exp": batch DIVIDED by gamma per epoch; absent = constant batch
    bs_lr_compensation: NotRequired[int]  # 0/1: 1 iff a batch schedule is active AND compensation was requested (the effective BC arm)
    gamma: NotRequired[float]  # shared factor of lr_schedule step/exp (LR x gamma) and bs_schedule (batch / gamma)
    step_size: NotRequired[int]  # step schedules only
    max_batch_size: NotRequired[int]  # cap of the batch scheduler; `batch` stays the INITIAL batch
    reshuffle: NotRequired[int]  # 0/1: per-epoch reshuffle of the train loader (#381); HAR default 1
    toolchain: NotRequired[str]  # the C compiler's __VERSION__ (provenance; docs/conventions/toolchain-parity.md)
    spec_augment: NotRequired[int]  # 0/1: training samples masked by a SpecAugment stream (examples/_shared/spec_augment.py); absent = 0

    # BFP sweep (epic #410 PR7; see examples/har_classifier/README.md). All NotRequired at the type
    # level; MANDATORY for impl == "c-bfp" (pinned by test_run_matrix_configs.py).
    mantissa_bits: NotRequired[int]
    exponent_bits: NotRequired[int]
    weight_block: NotRequired[str]  # "tensor" | "channel" | "<int>" as given to BFP_WEIGHT_BLOCK
    wire_block: NotRequired[str]  # "float" | "tensor" | "<int>" as given to BFP_WIRE_BLOCK
    # "<layer>.out"/"<layer>.dx" -> [numGroups, groupSize]; "input.out" = the input Quantization
    # layer's wire (BFP wires + native math only; absent = no input layer, 12-layer model)
    wires_resolved: NotRequired[dict[str, list[int]]]
    bfp_math: NotRequired[str]  # "native" | "fq" (fq = GEMM slots + softmax forward pinned FLOAT32)
    bfp_grads: NotRequired[int]  # 0 | 1 per-tensor BFP grad storage
    bfp_state: NotRequired[int]  # 0 | 1 per-tensor BFP momentum storage
    bfp_rounding: NotRequired[str]  # "sr" | "det" (training-side seams only; inference deterministic)
    bfp_head: NotRequired[str]  # "float" | "bfp": the model head (Softmax + CE p - y), BFP_HEAD

    # Remat scheduler (#4): the scheme the run chose (REMAT_STORAGE / REMAT_PLAN); a scheduler
    # that fails to build stops the run, so a complete log with these keys ran on it. Absent =
    # none chosen (the training call's default plan).
    remat_storage: NotRequired[str]  # "arena" (one block) | "heap" (one allocation per buffer)
    # "store_all" | "liveness" | "retain:<j>,..." (as it runs: ACT n included) | "retain:sqrt"
    # | "retain:speed", each optionally followed by "+inplace" (in-place gradients)
    remat_plan: NotRequired[str]
    remat_stage: NotRequired[int]  # finetune: the stage the scheduler and the remat memory keys belong to (2)
    # Present iff REMAT_BUDGET_B was set: the arena budget C checked the plan's arena against,
    # and the unit of the plan's cost numbers ("mac": multiply-accumulates, layerForwardCost)
    wire_budget_b: NotRequired[int]
    wire_cost_model: NotRequired[str]

    # kws_tcresnet8: TCR_WIDTH, the rows per forward/backward call (TCR_MICROBATCH; `batch` stays
    # the optimizer batch) and the trainable parameter count (running statistics excluded)
    width: NotRequired[str]  # "full" | "half"
    micro_batch: NotRequired[int]
    num_params: NotRequired[int]

    # kws_kwt: the per-update warm-up x cosine schedule (lr_schedule "warmup_cosine"; update j
    # runs at lr * min(1, j / warmup_steps) * (cos(pi * j / total_steps) + 1) / 2), the label
    # smoothing of the target and the AdamW constants
    total_steps: NotRequired[int]
    warmup_steps: NotRequired[int]
    label_smoothing: NotRequired[float]
    adam_beta1: NotRequired[float]
    adam_beta2: NotRequired[float]
    adam_eps: NotRequired[float]
    recompute_probs: NotRequired[int]  # kws_kwt C: 0/1 attention recomputes P in the backward (KWT_RECOMPUTE_PROBS)

    # har_tcn: the normalization arm (TCN_NORM), the number format of wires, weights and grads
    # (TCN_ARM; the C program only, the twin is FLOAT32) and the Dropout p (TCN_DROPOUT)
    norm: NotRequired[str]  # "none" | "wn" | "gln"
    arm: NotRequired[str]  # "fp32" | "sym8" | "bfp8"
    dropout: NotRequired[float]


class EpochLog(TypedDict):
    epoch: int
    step_losses: list[float]
    train_loss: float
    val_loss: float
    val_acc: float | None
    wall_s: float
    lr: NotRequired[float]  # LR this epoch trained with (#327)
    batch_size: NotRequired[int]  # train batch this epoch trained with (epochInfo_t)
    parameter_updates: NotRequired[int]  # optimizer steps this epoch = datasetSize // batch_size


class FinalLog(TypedDict):
    test_loss: float
    test_acc: float | None
    test_auc: float | None
    # 2026-09-19 best-val-loss snapshot + graceful divergence (HAR float32 harness only;
    # best_val_epoch is 0-based like epochs[].epoch and selected by lowest val loss; the
    # five best_*/…_at_best_val keys are null when no epoch had a finite val loss)
    diverged: NotRequired[int]
    epochs_completed: NotRequired[int]
    best_val_epoch: NotRequired[int | None]
    best_val_loss: NotRequired[float | None]
    best_val_acc: NotRequired[float | None]
    test_loss_at_best_val: NotRequired[float | None]
    test_acc_at_best_val: NotRequired[float | None]


class MemoryLog(TypedDict):
    """Per-run memory breakdown (bytes unless noted), emitted only by C runs
    built with -DODT_MEM_PROFILE. All keys are written verbatim by the C side
    (see examples/har_classifier/mem_instrument.c). ``reconciliation_gap_b`` is
    ``heap_peak_b - mcu_total_b`` and is RECORDED, never massaged.
    """
    sym_bits: NotRequired[int]  # SYM width for c-sym-weights; -1 for float runs; ABSENT for c-bfp
    storage_dtype: NotRequired[str]  # "float" | "sym" | "asym" | "bfp" (every HAR trainer since PR7; absent = legacy log)
    dataset_b: int  # instrumented phase mark: live bytes after initDataSets
    params_grads_b: int  # instrumented phase-mark delta: buildModel (+requantize)
    optstate_b: int  # instrumented phase-mark delta: optimizer creation
    params_b: int  # analytic: weight+bias tensor bytes (dtype-aware)
    grads_b: int  # analytic: grad tensor bytes
    optstate_analytic_b: int  # analytic: optimizer momentum-buffer bytes
    activations_b: int  # analytic: forward-wire bytes only (NOT the true peak — see dx_peak_b)
    io_b: int  # analytic: batched input + one-hot label bytes
    pool_backward_b: int  # analytic: persistent MaxPool argmax-index buffers (#321)
    dx_peak_b: int  # analytic: worst concurrent dx ping-pong pair during backprop (#321)
    group_overhead_b: NotRequired[int]  # Σ per-tensor numGroups·(4 + asym?2:0), all 8 param tensors, now IN the C total
    grad_overhead_b: NotRequired[int]  # per-tensor packed grad scales/exponents
    optstate_overhead_b: NotRequired[int]  # per-tensor packed optimizer-state scales/exponents
    wire_overhead_b: NotRequired[int]  # live forward-wire exponents + peak dx pair
    mcu_total_b: int  # sum of the eleven categories (legacy logs: seven, metadata added by compare_memory.py)
    heap_peak_b: int  # instrumented: memProfilePeakBytes()
    stack_peak_b: int  # instrumented: measurePeakStackBytes() on one step
    rss_peak_kb: int  # instrumented: memProfileRssPeakKb() (KiB)
    reconciliation_gap_b: int  # heap_peak_b - mcu_total_b (signed)
    # Remat scheduler (#4), from rematReport_t; present iff config.remat_storage is.
    wires_peak_b: NotRequired[int]  # TRAIN wires peak, ACT 0 excluded (peakLiveBytes; POET x-axis)
    activations_peak_b: NotRequired[int]  # the same, activation wires only
    arena_b: NotRequired[int]  # resident arena block; 0 for the heap scheme
    arena_pad_b: NotRequired[int]  # alignment padding at the peak
    arena_gap_b: NotRequired[int]  # placement gap above the placed peak: recorded, never assumed
    wire_metadata_b: NotRequired[int]  # wire table + plan block (+ arena offsets)
    refwd_steps: NotRequired[int]  # the plan's recomputed layer forwards per training call
    forward_cost: NotRequired[int]  # multiply-accumulate proxy of the call's forwards
    recompute_cost: NotRequired[int]  # the same proxy over its recomputed forwards
    # kws_tcresnet8 writes only dataset_b, heap_peak_b and the two keys below (no analytic
    # breakdown). loader_index_b: the train + val loader index arrays (one size_t per sample);
    # train_heap_peak_b = heap_peak_b - dataset_b - loader_index_b, the training memory without
    # anything that grows with the dataset
    loader_index_b: NotRequired[int]
    train_heap_peak_b: NotRequired[int]
    # har_tcn writes only the four kws_tcresnet8 keys, params_b, grads_b, optstate_analytic_b
    # and, with a remat scheduler, its wires_peak_b, activations_peak_b, arena_b and scratch_b
    # (the layers' and the loss's scratch block, the worst step's need: rematReport_t.scratchBytes)
    scratch_b: NotRequired[int]


class RunLog(TypedDict, total=False):
    impl: str  # "pytorch" | "c" | "c-sym-weights" | "c-finetune" | "c-bfp"
    example: str
    config: TrainConfig
    epochs: list[EpochLog]
    final: FinalLog
    memory: MemoryLog  # optional; present only in -DODT_MEM_PROFILE C runs


_REQUIRED_TOP = ("impl", "config", "epochs", "final", "example")


# C printf("%.6f", x) emits bare nan/-nan/inf/-inf for non-finite values; json
# rejects those tokens but accepts NaN/Infinity/-Infinity. Bound the match to JSON
# value positions (preceded/followed by a structural char) so it never touches a
# token inside a string.
_NONFINITE_RE = re.compile(r"(?<=[:\s,\[])(-?)(nan|inf)(?=[,\s}\]])", re.IGNORECASE)


def _sanitize_nonfinite(text: str) -> str:
    """Rewrite a C emitter's bare nan/-nan/inf/-inf into json-parseable
    NaN/Infinity/-Infinity. A divergent training run (loss -> inf/nan) must stay a
    RECORDED finding, not a JSONDecodeError that drops the whole sweep."""
    def repl(m: "re.Match[str]") -> str:
        sign, word = m.group(1), m.group(2).lower()
        return "NaN" if word == "nan" else f"{sign}Infinity"

    return _NONFINITE_RE.sub(repl, text)


def dump_log(path: Path | str, log: RunLog) -> None:
    Path(path).write_text(json.dumps(log, indent=2))


def load_log(path: Path | str) -> RunLog:
    data = json.loads(_sanitize_nonfinite(Path(path).read_text()))
    for key in _REQUIRED_TOP:
        if key not in data:
            raise KeyError(f"log file {path}: missing required key {key!r}")
    return data  # type: ignore[return-value]
