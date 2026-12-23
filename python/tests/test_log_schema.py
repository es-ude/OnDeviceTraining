"""Test examples/_shared/log_schema.py."""
import json
import math
import sys
from pathlib import Path
from typing import get_args, get_type_hints

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from examples._shared.log_schema import (
    EpochLog,
    FinalLog,
    MemoryLog,
    RunLog,
    TrainConfig,
    dump_log,
    load_log,
)


def test_dump_then_load_roundtrips(tmp_path):
    log: RunLog = {
        "impl": "pytorch",
        "example": "har_classifier",
        "config": {
            "epochs": 2, "batch": 64, "lr": 0.01, "momentum": 0.9,
            "seed": 42, "shuffle_seed": 42,
        },
        "epochs": [
            {"epoch": 0, "step_losses": [1.5, 1.2, 1.0], "train_loss": 1.23,
             "val_loss": 0.85, "val_acc": 0.71, "wall_s": 1.4},
            {"epoch": 1, "step_losses": [0.8, 0.6, 0.5], "train_loss": 0.62,
             "val_loss": 0.42, "val_acc": 0.88, "wall_s": 1.3},
        ],
        "final": {"test_loss": 0.4, "test_acc": 0.9, "test_auc": None},
    }
    path = tmp_path / "log.json"
    dump_log(path, log)
    loaded = load_log(path)
    assert loaded == log


def test_a_write_killed_half_way_leaves_no_log_under_the_final_name(tmp_path, monkeypatch):
    """A resuming caller may treat an existing log as a finished run, so a kill during the write
    must not leave a cut file under the log's name."""
    real_write_text = Path.write_text

    def killed_half_way(self, data, *args, **kwargs):
        real_write_text(self, data[: len(data) // 2], *args, **kwargs)
        raise KeyboardInterrupt

    monkeypatch.setattr(Path, "write_text", killed_half_way)
    path = tmp_path / "pytorch.json"
    log = {"impl": "pytorch", "example": "mbv2_finetune",
           "config": {"epochs": 1, "batch": 8, "lr": 0.01, "seed": 0}, "epochs": [],
           "final": {"test_loss": 0.5, "test_acc": 0.5, "test_auc": None}}
    try:
        dump_log(path, log)
    except KeyboardInterrupt:
        pass
    assert not path.exists()


def test_load_validates_required_top_level_keys(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"impl": "pytorch"}))  # missing fields
    try:
        load_log(path)
    except KeyError as e:
        assert "config" in str(e) or "epochs" in str(e)
    else:
        raise AssertionError("expected KeyError on missing required top-level key")


def test_shuffle_seed_is_optional_and_old_logs_still_load(tmp_path):
    """One root seed drives the sample order, so new logs omit the loader's own seed;
    logs written before that carry it and must still load."""
    assert "shuffle_seed" in TrainConfig.__optional_keys__
    for config in ({"epochs": 1, "batch": 8, "lr": 0.01, "seed": 42},
                   {"epochs": 1, "batch": 8, "lr": 0.01, "seed": 42, "shuffle_seed": 42}):
        log = {"impl": "c", "example": "har_classifier", "config": config, "epochs": [],
               "final": {"test_loss": 0.5, "test_acc": 0.5, "test_auc": None}}
        path = tmp_path / "log.json"
        dump_log(path, log)
        assert load_log(path)["config"] == config


def test_scheduler_and_provenance_keys_are_declared_optional():
    """The C HAR harness writes these (batch-size scheduler port, design A4). A key the
    schema does not declare is a silent contract drift, so pin them as NotRequired."""
    expected_config = {
        "lr_schedule", "bs_schedule", "bs_lr_compensation", "gamma", "step_size",
        "max_batch_size", "reshuffle", "toolchain",
    }
    assert expected_config <= TrainConfig.__optional_keys__
    assert {"lr", "batch_size", "parameter_updates"} <= EpochLog.__optional_keys__


def test_extended_c_log_roundtrips(tmp_path):
    log: RunLog = {
        "impl": "c",
        "example": "har_classifier",
        "config": {
            "epochs": 2, "batch": 8, "lr": 0.01, "momentum": 0.9,
            "seed": 42, "shuffle_seed": 42,
            "lr_schedule": "none", "bs_schedule": "exp", "bs_lr_compensation": 1,
            "gamma": 0.5, "step_size": 1, "max_batch_size": 661, "reshuffle": 1,
            "toolchain": "Apple LLVM 21.0.0 (clang-2100.3.34.2)",
        },
        "epochs": [
            {"epoch": 0, "step_losses": [], "train_loss": 1.2, "val_loss": 0.9,
             "val_acc": 0.7, "wall_s": 1.0, "lr": 0.01, "batch_size": 8,
             "parameter_updates": 827},
            {"epoch": 1, "step_losses": [], "train_loss": 0.8, "val_loss": 0.6,
             "val_acc": 0.8, "wall_s": 1.0, "lr": 0.01, "batch_size": 16,
             "parameter_updates": 413},
        ],
        "final": {"test_loss": 0.5, "test_acc": 0.85, "test_auc": None},
    }
    path = tmp_path / "c.json"
    dump_log(path, log)
    assert load_log(path) == log


def test_snapshot_and_divergence_final_keys_are_declared_optional():
    optional = FinalLog.__optional_keys__
    for key in ("diverged", "epochs_completed", "best_val_epoch", "best_val_loss", "best_val_acc",
                "test_loss_at_best_val", "test_acc_at_best_val"):
        assert key in optional, key
    assert "test_loss" in FinalLog.__required_keys__


def test_diverged_c_log_roundtrips(tmp_path):
    log = {
        "impl": "c", "example": "har_classifier",
        "config": {"epochs": 3, "batch": 1, "lr": 0.01, "momentum": 0.9, "seed": 0, "shuffle_seed": 0},
        "epochs": [{"epoch": 0, "step_losses": [], "train_loss": 1.2, "val_loss": 1.1, "val_acc": 0.5,
                    "wall_s": 1.0},
                   {"epoch": 1, "step_losses": [], "train_loss": float("nan"), "val_loss": float("nan"),
                    "val_acc": 0.17, "wall_s": 1.0}],
        "final": {"test_loss": float("nan"), "test_acc": 0.17, "test_auc": None, "diverged": 1,
                  "epochs_completed": 2, "best_val_epoch": 0, "best_val_loss": 1.1, "best_val_acc": 0.5,
                  "test_loss_at_best_val": 1.05, "test_acc_at_best_val": 0.52},
    }
    path = tmp_path / "div.json"
    dump_log(path, log)
    back = load_log(path)
    assert back["final"]["diverged"] == 1 and back["final"]["epochs_completed"] == 2
    assert back["final"]["best_val_epoch"] == 0 and back["final"]["test_acc_at_best_val"] == 0.52
    assert math.isnan(back["final"]["test_loss"])
    assert math.isnan(back["epochs"][1]["train_loss"])


def test_c_bfp_log_without_sym_bits_loads(tmp_path):
    log = {
        "impl": "c-bfp", "example": "har_classifier",
        "config": {
            "epochs": 1, "batch": 64, "lr": 0.01, "momentum": 0.9, "seed": 1, "shuffle_seed": 1,
            "weight_dtype": "bfp", "mantissa_bits": 6, "exponent_bits": 8,
            "weight_block": "32", "wire_block": "16", "bfp_math": "native",
            "bfp_grads": 0, "bfp_state": 0, "bfp_rounding": "sr",
            "groups_resolved": {"conv1": [16, 63]}, "wires_resolved": {"conv1.out": [128, 16]},
            "group_overhead_b": 300,
        },
        "epochs": [{"epoch": 0, "step_losses": [1.0], "train_loss": 1.0,
                    "val_loss": 1.0, "val_acc": 0.2, "wall_s": 1.0}],
        "final": {"test_loss": 1.0, "test_acc": 0.2, "test_auc": None},
        "memory": {"storage_dtype": "bfp", "dataset_b": 1, "params_grads_b": 1, "optstate_b": 1,
                   "params_b": 1, "group_overhead_b": 300, "grads_b": 1, "grad_overhead_b": 0,
                   "optstate_analytic_b": 1, "optstate_overhead_b": 0, "activations_b": 1,
                   "wire_overhead_b": 2, "io_b": 1, "pool_backward_b": 1, "dx_peak_b": 1,
                   "mcu_total_b": 311, "heap_peak_b": 400, "stack_peak_b": 5, "rss_peak_kb": 1,
                   "reconciliation_gap_b": 89},
    }
    path = tmp_path / "bfp.json"
    dump_log(path, log)
    loaded = load_log(path)
    assert loaded == log
    assert "sym_bits" not in loaded["memory"]


def test_c_bfp_log_with_the_input_layer_wire_loads(tmp_path):
    """A native BFP-wire run quantizes its input in a 13th layer and logs that wire as
    "input.out" next to the body wires; the fq / float-wire arms log no such key. The schema
    types wires_resolved as an open dict, so this pins the round trip, not the key name."""
    body = {f"{name}.out": [1, 0] for name in (
        "conv1", "relu1", "pool1", "conv2", "relu2", "pool2", "conv3", "relu3", "pool3",
        "flatten", "linear", "softmax")}
    wires = {"input.out": [72, 16], **body}
    log = {
        "impl": "c-bfp", "example": "har_classifier",
        "config": {
            "epochs": 1, "batch": 64, "lr": 0.01, "momentum": 0.9, "seed": 1,
            "weight_dtype": "bfp", "mantissa_bits": 8, "exponent_bits": 8,
            "weight_block": "channel", "wire_block": "16", "bfp_math": "native",
            "bfp_grads": 0, "bfp_state": 0, "bfp_rounding": "sr",
            "groups_resolved": {"conv1": [16, 63]}, "wires_resolved": wires,
            "group_overhead_b": 122,
        },
        "epochs": [{"epoch": 0, "step_losses": [], "train_loss": 1.7,
                    "val_loss": 1.3, "val_acc": 0.39, "wall_s": 1.0}],
        "final": {"test_loss": 1.39, "test_acc": 0.38, "test_auc": None},
    }
    path = tmp_path / "bfp_input.json"
    dump_log(path, log)
    loaded = load_log(path)
    assert loaded == log
    assert loaded["config"]["wires_resolved"]["input.out"] == [72, 16]
    assert "wires_resolved" in TrainConfig.__optional_keys__


def test_mbv2_keys_are_declared_optional():
    """The MobileNetV2 fine-tuning logs (C and twin) name their run and carry the full-test
    scores of the eval epochs; no other example writes these keys."""
    assert {"arm", "scheme", "dataset", "warmup_epochs"} <= TrainConfig.__optional_keys__
    assert {"test_loss", "test_acc"} <= EpochLog.__optional_keys__


def test_mbv2_memory_keys_are_declared_optional():
    """MBV2_MEM=1 logs its own analytic lines, the STORE_ALL plan next to the LIVENESS one and
    the RAM total; no other example writes these keys. Such a run scores no test split."""
    assert {
        "bias_b", "scratch_b", "stack_region_b", "ram_total_b", "store_all_arena_b",
        "store_all_wires_peak_b", "store_all_activations_peak_b", "store_all_scratch_b",
        "io_arena_overlap_b", "host_pack_b",
    } <= MemoryLog.__optional_keys__
    assert get_type_hints(FinalLog)["test_loss"] == float | None


def test_remat_keys_are_declared_optional():
    """A trainer that builds a remat scheduler (REMAT_STORAGE / REMAT_PLAN /
    DRY_PLAN) logs its choice in config and the plan's bytes in memory; every
    other log omits them, so they must stay NotRequired."""
    assert {"remat_storage", "remat_plan", "remat_stage"} <= TrainConfig.__optional_keys__
    assert {
        "wires_peak_b", "activations_peak_b", "arena_b", "arena_pad_b", "arena_gap_b",
        "wire_metadata_b", "refwd_steps", "forward_cost", "recompute_cost",
    } <= MemoryLog.__optional_keys__


def test_the_budget_keys_are_declared_optional():
    """A run with REMAT_BUDGET_B logs the arena budget it was checked against and the unit
    of its plan's cost numbers in config; every other log omits both."""
    assert {"wire_budget_b", "wire_cost_model"} <= TrainConfig.__optional_keys__
    hints = get_type_hints(TrainConfig)
    assert (hints["wire_budget_b"], hints["wire_cost_model"]) == (int, str)


def test_the_tcresnet8_keys_are_declared_optional():
    """kws_tcresnet8 logs its width, micro-batch and parameter count in config and, in
    ODT_MEM_PROFILE builds, the training heap peak without the dataset; no other trainer
    writes them."""
    assert {"width", "micro_batch", "num_params"} <= TrainConfig.__optional_keys__
    assert "train_heap_peak_b" in MemoryLog.__optional_keys__
    hints = get_type_hints(TrainConfig)
    assert (hints["width"], hints["micro_batch"], hints["num_params"]) == (str, int, int)


def test_the_kwt_keys_are_declared_optional():
    """kws_kwt logs its per-update schedule and AdamW constants in config; the C program and the
    twin write the same keys, so their logs show whether they trained the same recipe."""
    keys = {"total_steps", "warmup_steps", "label_smoothing", "adam_beta1", "adam_beta2",
            "adam_eps"}
    assert keys <= TrainConfig.__optional_keys__
    hints = get_type_hints(TrainConfig)
    assert (hints["total_steps"], hints["warmup_steps"], hints["adam_eps"]) == (int, int, float)


def test_the_kwt_c_recompute_key_is_declared_optional():
    """The KWT C program logs whether attention recomputes its probability matrix in the
    backward (KWT_RECOMPUTE_PROBS), the knob the memory table splits on; the twin omits it."""
    assert "recompute_probs" in TrainConfig.__optional_keys__
    assert get_type_hints(TrainConfig)["recompute_probs"] is int


def test_the_har_tcn_keys_are_declared_optional():
    """har_tcn logs its norm arm, number-format arm (C only) and Dropout p in config and, in
    ODT_MEM_PROFILE builds with a remat scheduler, the scratch block in memory; no other
    trainer writes them."""
    assert {"norm", "arm", "dropout"} <= TrainConfig.__optional_keys__
    assert "scratch_b" in MemoryLog.__optional_keys__
    hints = get_type_hints(TrainConfig)
    assert (hints["norm"], hints["arm"], hints["dropout"]) == (str, str, float)
    assert get_type_hints(MemoryLog)["scratch_b"] is int


def _hint_accepts(hint, value) -> bool:
    """isinstance against a plain or union type hint (no validator exists: the hints ARE the
    contract the C emitters follow)."""
    members = get_args(hint) or (hint,)
    return isinstance(value, members)


def test_epoch_log_accepts_null_val_metrics(tmp_path):
    """A NO_VAL run evaluates nothing per epoch and writes val_loss/val_acc as null; the type must
    stay float | None, not Any, so a string there is still outside the contract."""
    hints = get_type_hints(EpochLog)
    for key in ("val_loss", "val_acc"):
        assert _hint_accepts(hints[key], None), key
        assert _hint_accepts(hints[key], 0.5), key
        assert not _hint_accepts(hints[key], "0.5"), key
    log = {"impl": "c", "example": "har_classifier",
           "config": {"epochs": 1, "batch": 64, "lr": 0.01, "seed": 42, "no_val": 1},
           "epochs": [{"epoch": 0, "step_losses": [], "train_loss": 1.2, "val_loss": None,
                       "val_acc": None, "wall_s": 1.0}],
           "final": {"test_loss": 0.5, "test_acc": 0.5, "test_auc": None}}
    path = tmp_path / "noval.json"
    path.write_text(json.dumps(log))
    assert load_log(path)["epochs"][0]["val_loss"] is None


def test_train_config_split_keys_optional(tmp_path):
    """The HAR SGD trainers echo the split sizes (and the packed/fold knobs) in config; logs
    written before them lack the keys and must still load."""
    keys = {"train_rows", "steps_per_epoch", "test_rows", "no_val", "mfold", "pack_dtype",
            "sym_bits", "pack_a", "pack_g", "pack_s", "sym_rounding"}
    assert keys <= TrainConfig.__optional_keys__
    hints = get_type_hints(TrainConfig)
    assert {k: hints[k] for k in ("train_rows", "steps_per_epoch", "test_rows", "no_val")} == {
        "train_rows": int, "steps_per_epoch": int, "test_rows": int, "no_val": int}
    assert "codes_changed_frac" in EpochLog.__optional_keys__
    base = {"epochs": 1, "batch": 64, "lr": 0.01, "seed": 42}
    for config in (base, {**base, "train_rows": 7352, "steps_per_epoch": 114, "test_rows": 2947,
                          "no_val": 1}):
        log = {"impl": "c", "example": "har_classifier", "config": config, "epochs": [],
               "final": {"test_loss": 0.5, "test_acc": 0.5, "test_auc": None}}
        path = tmp_path / "split.json"
        dump_log(path, log)
        assert load_log(path)["config"] == config
