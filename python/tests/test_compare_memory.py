"""Test examples/har_classifier/compare_memory.py aggregation.

The regression under test (#300 group-quant sweep): group_overhead_b — the
per-group scale/zero-point metadata — is emitted per run by the C harness but
lives under log["config"], while _run_scalars only read log["memory"]. The
16-config group sweep therefore reported IDENTICAL params_b and mcu_total_b for
per-tensor / per-channel / g64 / g32 at the same bit width, i.e. it made finer
granularity look free — the exact question the sweep exists to answer.
"""
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from examples.har_classifier.compare_memory import (  # noqa: E402
    CATEGORIES,
    aggregate,
    baseline_incompatibilities,
    load_runs,
    merge_baseline,
)
from examples._shared.log_schema import RunLog  # noqa: E402

# Analytic categories other than params/group_overhead, held fixed across the
# synthetic configs so any mcu_total_b delta is attributable to metadata alone.
_FIXED = {
    "grads_b": 40856,
    "optstate_analytic_b": 40856,
    "activations_b": 57904,
    "io_b": 4632,
    "pool_backward_b": 8192,
    "dx_peak_b": 16384,
}


def _log(*, params_b: int, overhead: int | None, acc: float, mcu_total_b: int | None = None) -> RunLog:
    """One synthetic -DODT_MEM_PROFILE run log.

    ``overhead=None`` omits group_overhead_b entirely (a pre-#300 log).
    ``mcu_total_b=None`` derives the C-side total the way mem_instrument.c does:
    the seven analytic categories, WITHOUT the metadata block.
    """
    config: dict = {"epochs": 2, "batch": 64, "lr": 0.01, "seed": 1, "shuffle_seed": 1}
    if overhead is not None:
        config["group_overhead_b"] = overhead
    c_total = mcu_total_b if mcu_total_b is not None else params_b + sum(_FIXED.values())
    return {
        "impl": "c-sym-weights",
        "example": "har_classifier",
        "config": config,
        "epochs": [
            {"epoch": 0, "step_losses": [1.0], "train_loss": 1.0,
             "val_loss": 0.9, "val_acc": 0.5, "wall_s": 1.0},
            {"epoch": 1, "step_losses": [0.5], "train_loss": 0.5,
             "val_loss": 0.4, "val_acc": 0.8, "wall_s": 1.0},
        ],
        "final": {"test_loss": 0.4, "test_acc": acc, "test_auc": None},
        "memory": {
            "sym_bits": 4, "dataset_b": 50877204, "params_grads_b": 58835, "optstate_b": 42084,
            "params_b": params_b, **_FIXED,
            "mcu_total_b": c_total,
            "heap_peak_b": 51138367, "stack_peak_b": 52416, "rss_peak_kb": 60608,
            "reconciliation_gap_b": 51138367 - c_total,
        },
    }


def test_group_overhead_is_aggregated_and_separated_from_payload():
    """Metadata must show up as its own category, never folded into params_b."""
    runs = {
        "sym4": {1: _log(params_b=5107, overhead=32, acc=0.8957)},
        "sym4g32": {1: _log(params_b=5107, overhead=1216, acc=0.8976)},
    }
    agg = aggregate(runs)

    # Payload is genuinely identical — that part of the old output was correct.
    assert agg["per_config"]["sym4"]["stats"]["params_b"]["mean"] == 5107
    assert agg["per_config"]["sym4g32"]["stats"]["params_b"]["mean"] == 5107

    # ...but the metadata cost must be visible and distinct.
    assert agg["per_config"]["sym4"]["stats"]["group_overhead_b"]["mean"] == 32
    assert agg["per_config"]["sym4g32"]["stats"]["group_overhead_b"]["mean"] == 1216


def test_mcu_total_includes_group_overhead():
    """Two configs differing ONLY in metadata must differ in total footprint."""
    runs = {
        "sym4": {1: _log(params_b=5107, overhead=32, acc=0.8957)},
        "sym4g32": {1: _log(params_b=5107, overhead=1216, acc=0.8976)},
    }
    agg = aggregate(runs)
    tensor = agg["per_config"]["sym4"]["stats"]["mcu_total_b"]["mean"]
    g32 = agg["per_config"]["sym4g32"]["stats"]["mcu_total_b"]["mean"]
    assert g32 - tensor == 1216 - 32


def test_mcu_total_equals_category_sum():
    """The printed breakdown row must sum to the printed total (no silent gap)."""
    runs = {"sym4g32": {1: _log(params_b=5107, overhead=1216, acc=0.8976)}}
    stats = aggregate(runs)["per_config"]["sym4g32"]["stats"]
    assert stats["mcu_total_b"]["mean"] == sum(stats[k]["mean"] for k in CATEGORIES)


def test_log_without_group_overhead_defaults_to_zero():
    """Pre-#300 logs (float/sym8 baselines) must still aggregate, contributing 0."""
    runs = {"float": {1: _log(params_b=40856, overhead=None, acc=0.91)}}
    stats = aggregate(runs)["per_config"]["float"]["stats"]
    assert stats["group_overhead_b"]["mean"] == 0
    assert stats["mcu_total_b"]["mean"] == 40856 + sum(_FIXED.values())


def _budget_log(*, epochs: int, acc: float, params_b: int = 5107) -> RunLog:
    log = _log(params_b=params_b, overhead=32, acc=acc)
    log["config"]["epochs"] = epochs
    return log


def test_baseline_with_different_epoch_budget_is_rejected():
    """A baseline trained for a different number of epochs is not a baseline: the
    accuracy gap would measure the training budget, not the quantization."""
    sweep = {"sym4": {s: _budget_log(epochs=50, acc=0.895) for s in (1, 2)}}
    baseline = {"float": {s: _budget_log(epochs=20, acc=0.890, params_b=40856) for s in (1, 2)}}
    problems = baseline_incompatibilities(sweep, baseline)
    assert any("epochs" in p for p in problems), problems


def test_baseline_from_a_drifted_run_is_rejected():
    """Training is deterministic per seed, so a config present in BOTH sets must
    reproduce exactly. A mismatch means the code changed between the two runs and
    the accuracies are not on a common scale."""
    sweep = {
        "sym4": {1: _budget_log(epochs=50, acc=0.8957)},
        "float": {1: _budget_log(epochs=50, acc=0.8953, params_b=40856)},
    }
    baseline = {
        "sym4": {1: _budget_log(epochs=50, acc=0.8761)},  # same config, different result
        "float": {1: _budget_log(epochs=50, acc=0.8953, params_b=40856)},
    }
    problems = baseline_incompatibilities(sweep, baseline)
    assert any("sym4" in p for p in problems), problems


def test_absent_optional_config_keys_do_not_trip_the_gate():
    """An older log that omits lr_schedule runs the same constant LR as one that
    writes "none" (log_schema.TrainConfig). A gate that cries wolf gets bypassed."""
    sweep_log = _budget_log(epochs=50, acc=0.8957)
    sweep_log["config"]["lr_schedule"] = "none"
    baseline_log = _budget_log(epochs=50, acc=0.8953, params_b=40856)
    baseline_log["config"].pop("lr_schedule", None)  # older log: key simply absent
    problems = baseline_incompatibilities({"sym4": {1: sweep_log}}, {"float": {1: baseline_log}})
    # Scoped to the budget check: this fixture shares no config, so the drift check
    # separately (and correctly) reports that it had nothing to compare.
    assert [p for p in problems if "budget" in p] == []


def test_compatible_baseline_passes():
    """Clean bill of health requires a shared config: the drift check must have
    had something to compare, otherwise the empty problem list is unearned."""
    sweep = {
        "sym4": {1: _budget_log(epochs=50, acc=0.8957)},
        "float": {1: _budget_log(epochs=50, acc=0.8953, params_b=40856)},
    }
    baseline = {
        "sym4": {1: _budget_log(epochs=50, acc=0.8957)},  # canary: reproduces exactly
        "float": {1: _budget_log(epochs=50, acc=0.8953, params_b=40856)},
    }
    assert baseline_incompatibilities(sweep, baseline) == []


def test_no_overlapping_config_is_reported_not_silently_passed():
    """Without a config in both sets the drift check cannot run at all. Returning
    an empty list would present a check that never executed as one that passed —
    the same failure mode as the metadata bug this module was fixed for."""
    sweep = {"sym4": {1: _budget_log(epochs=50, acc=0.8957)}}
    baseline = {"float": {1: _budget_log(epochs=50, acc=0.8953, params_b=40856)}}
    problems = baseline_incompatibilities(sweep, baseline)
    assert len(problems) == 1
    assert "drift check" in problems[0] and "could not run" in problems[0], problems[0]


def test_overlap_on_a_different_seed_still_counts_as_unverified():
    """A shared config name is not enough — the drift check compares per SEED, so
    a baseline whose seeds miss the sweep's entirely verifies nothing."""
    sweep = {"sym4": {1: _budget_log(epochs=50, acc=0.8957)}}
    baseline = {"sym4": {7: _budget_log(epochs=50, acc=0.8957)}}
    problems = baseline_incompatibilities(sweep, baseline)
    assert any("could not run" in p for p in problems), problems


def test_comparisons_populated_once_baseline_is_merged():
    """The end the whole gate serves: a compatible float baseline fills in the
    vs-FLOAT32 columns, and the weight drop accounts for metadata."""
    runs = {
        "sym4": {1: _log(params_b=5107, overhead=32, acc=0.8957)},
        "float": {1: _log(params_b=40856, overhead=None, acc=0.8953)},
    }
    comps = aggregate(runs)["comparisons"]
    assert "sym4" in comps
    # 40856+0 -> 5107+32 is a 87.4% drop; using bare payload would overstate it.
    assert comps["sym4"]["weight_bytes_drop_pct"] == pytest.approx(
        (1 - 5139 / 40856) * 100, abs=1e-9
    )


def test_reconciliation_gap_tracks_the_widened_total():
    """gap == heap_peak - mcu_total is a documented identity (log_schema.MemoryLog).
    Widening mcu_total_b with the metadata while copying the C-computed gap verbatim
    broke it by exactly group_overhead_b, understating the unaccounted host bytes."""
    runs = {"sym4g32": {1: _log(params_b=5107, overhead=1216, acc=0.8976)}}
    stats = aggregate(runs)["per_config"]["sym4g32"]["stats"]
    assert stats["reconciliation_gap_b"]["mean"] == (
        stats["heap_peak_b"]["mean"] - stats["mcu_total_b"]["mean"]
    )


def test_merge_baseline_refuses_to_shadow_in_sweep_runs():
    """A cross-run baseline must never silently replace the sweep's own runs of the
    same name — the drift check would flag the collision and the merge would then
    discard the fresher data anyway."""
    runs = {"float": {1: _log(params_b=40856, overhead=None, acc=0.9053)}}
    braw = {"float": {1: _log(params_b=40856, overhead=None, acc=0.8953)}}
    with pytest.raises(ValueError, match="already contains"):
        merge_baseline(runs, braw, "float")
    assert runs["float"][1]["final"]["test_acc"] == 0.9053  # untouched


def test_merge_baseline_splices_a_config_absent_from_the_sweep():
    runs = {"sym4": {1: _log(params_b=5107, overhead=32, acc=0.8957)}}
    braw = {"float": {1: _log(params_b=40856, overhead=None, acc=0.8953)}}
    merge_baseline(runs, braw, "float")
    assert runs["float"][1]["final"]["test_acc"] == 0.8953


def test_budget_mismatch_always_states_a_reason():
    """With a mixed-budget sweep a baseline can match no single budget while every
    individual key value appears somewhere, which produced a bare
    'training budget differs — ' with nothing after the dash."""
    a = _budget_log(epochs=50, acc=0.89)
    a["config"]["momentum"] = 0.9
    b = _budget_log(epochs=20, acc=0.88)  # no momentum key -> normalises to 0.0
    base = _budget_log(epochs=20, acc=0.90, params_b=40856)
    base["config"]["momentum"] = 0.9  # matches a's momentum, b's epochs, neither tuple

    problems = baseline_incompatibilities({"symA": {1: a}, "symB": {1: b}}, {"float": {1: base}})
    budget = [p for p in problems if "budget" in p]
    assert len(budget) == 1
    assert not budget[0].rstrip().endswith("—"), budget[0]
    assert "epochs" in budget[0] and "momentum" in budget[0], budget[0]


def test_missing_log_dir_says_so(tmp_path):
    """A typo'd path reported as 'no runs found' sends the reader hunting for
    missing data instead of a missing directory."""
    with pytest.raises(FileNotFoundError, match="does not exist"):
        load_runs(tmp_path / "nope")


def test_path_that_is_not_a_directory_says_so(tmp_path):
    f = tmp_path / "afile.json"
    f.write_text("{}")
    with pytest.raises(NotADirectoryError, match="not a directory"):
        load_runs(f)


def test_existing_but_empty_dir_still_reports_no_runs(tmp_path):
    """The directory exists and is simply empty — that is a genuinely different
    diagnosis and must stay an empty result, not an error."""
    assert load_runs(tmp_path) == {}


def _run_cli(*args: str) -> subprocess.CompletedProcess:
    """Invoke the script as the user does — the try/except wrapping in main() is
    only reachable this way, and unit-testing load_runs alone let a regression to
    a raw traceback pass the whole suite."""
    return subprocess.run(
        [sys.executable, str(REPO_ROOT / "examples/har_classifier/compare_memory.py"), *args],
        capture_output=True, text=True, cwd=REPO_ROOT,
    )


def test_cli_reports_missing_dir_without_a_traceback(tmp_path):
    r = _run_cli("--logs", str(tmp_path / "nope"))
    assert r.returncode != 0
    assert "does not exist" in r.stderr
    assert "Traceback" not in r.stderr


def test_cli_reports_non_directory_without_a_traceback(tmp_path):
    f = tmp_path / "afile.json"
    f.write_text("{}")
    r = _run_cli("--logs", str(f))
    assert r.returncode != 0
    assert "not a directory" in r.stderr
    assert "Traceback" not in r.stderr


def test_cli_reports_bad_baseline_dir_without_a_traceback(tmp_path):
    r = _run_cli("--logs", str(tmp_path), "--baseline-logs", str(tmp_path / "nope"))
    assert r.returncode != 0
    assert "Traceback" not in r.stderr


def test_c_python_total_drift_is_rejected():
    """If the C total stops matching the analytic categories, fail loudly rather
    than silently reporting a Python-side number that drifted from the harness."""
    bad = _log(params_b=5107, overhead=32, acc=0.89, mcu_total_b=999999)
    with pytest.raises(ValueError, match="mcu_total_b"):
        aggregate({"sym4": {1: bad}})


# ---------------------------------------------------------------------------
# PR7 (BFP sweep): the C harness emits every metadata category under "memory" and
# an mcu_total_b that already includes them. compare_memory.py must TRUST that
# total (and verify it) instead of recomputing — the recompute above is the
# LEGACY path, detected by the absence of memory.group_overhead_b.
# ---------------------------------------------------------------------------
_BFP_FIXED = {
    "params_b": 6832, "group_overhead_b": 300, "grads_b": 40856, "grad_overhead_b": 0,
    "optstate_analytic_b": 40856, "optstate_overhead_b": 0, "activations_b": 10858,
    "wire_overhead_b": 906, "io_b": 4632, "pool_backward_b": 8192, "dx_peak_b": 3072,
}


def _bfp_log(*, acc: float, overrides: dict | None = None, c_total: int | None = None) -> RunLog:
    """A post-PR7 log: memory.storage_dtype present, eleven categories, C total honest."""
    cats = {**_BFP_FIXED, **(overrides or {})}
    total = c_total if c_total is not None else sum(cats.values())
    return {
        "impl": "c-bfp",
        "example": "har_classifier",
        "config": {"epochs": 2, "batch": 64, "lr": 0.01, "seed": 1, "shuffle_seed": 1,
                   "weight_dtype": "bfp", "group_overhead_b": cats["group_overhead_b"]},
        "epochs": [
            {"epoch": 0, "step_losses": [1.0], "train_loss": 1.0,
             "val_loss": 0.9, "val_acc": 0.5, "wall_s": 1.0},
            {"epoch": 1, "step_losses": [0.5], "train_loss": 0.5,
             "val_loss": 0.4, "val_acc": 0.8, "wall_s": 1.0},
        ],
        "final": {"test_loss": 0.4, "test_acc": acc, "test_auc": None},
        "memory": {
            "storage_dtype": "bfp", "dataset_b": 50877204, "params_grads_b": 1, "optstate_b": 1,
            **cats, "mcu_total_b": total,
            "heap_peak_b": 51138367, "stack_peak_b": 40000, "rss_peak_kb": 60608,
            "reconciliation_gap_b": 51138367 - total,
        },
    }


def test_eleven_categories_sum_to_the_c_total_for_post_pr7_logs():
    runs = {"bfp_wb32_ab16_m6_e8_xnat_g0_s0_rsr_lconst": {1: _bfp_log(acc=0.9)}}
    stats = aggregate(runs)["per_config"]["bfp_wb32_ab16_m6_e8_xnat_g0_s0_rsr_lconst"]["stats"]
    assert len(CATEGORIES) == 11
    assert stats["mcu_total_b"]["mean"] == sum(_BFP_FIXED.values())
    assert stats["mcu_total_b"]["mean"] == sum(stats[k]["mean"] for k in CATEGORIES)
    assert stats["wire_overhead_b"]["mean"] == 906
    assert stats["reconciliation_gap_b"]["mean"] == 51138367 - sum(_BFP_FIXED.values())


_REMAT = {"wires_peak_b": 49152, "activations_peak_b": 41216, "arena_b": 49152,
          "arena_pad_b": 0, "arena_gap_b": 0, "wire_metadata_b": 5616,
          "refwd_steps": 0, "forward_cost": 502150, "recompute_cost": 0}


def test_remat_keys_are_aggregated_when_every_seed_has_them():
    runs = {"bfp_wb32_ab16_m6_e8_xnat_g0_s0_rsr_lconst": {}}
    for seed in (1, 2):
        log = _bfp_log(acc=0.9)
        log["memory"].update(_REMAT)
        runs["bfp_wb32_ab16_m6_e8_xnat_g0_s0_rsr_lconst"][seed] = log
    stats = aggregate(runs)["per_config"]["bfp_wb32_ab16_m6_e8_xnat_g0_s0_rsr_lconst"]["stats"]
    for key, value in _REMAT.items():
        assert stats[key] == {"mean": value, "std": 0.0}


def test_a_log_without_remat_keys_omits_them_never_zero():
    """A legacy log (no scheduler) aggregates as before; the remat keys are absent,
    not 0, and so is a key only some seeds carry."""
    runs = {"bfp_wb32_ab16_m6_e8_xnat_g0_s0_rsr_lconst": {1: _bfp_log(acc=0.9)}}
    with_one = _bfp_log(acc=0.9)
    with_one["memory"].update(_REMAT)
    runs["bfp_wb32_ab16_m6_e8_xnat_g0_s1_rsr_lconst"] = {1: with_one, 2: _bfp_log(acc=0.9)}
    per_config = aggregate(runs)["per_config"]
    for config in runs:
        assert not set(_REMAT) & set(per_config[config]["stats"])
        assert "recompute_fwd_frac" not in per_config[config]["stats"]


def _remat_runs(**memory: int) -> dict:
    runs = {"bfp_wb32_ab16_m6_e8_xnat_g0_s0_rsr_lconst": {}}
    for seed in (1, 2):
        log = _bfp_log(acc=0.9)
        log["memory"].update(_REMAT)
        log["memory"].update(memory)
        runs["bfp_wb32_ab16_m6_e8_xnat_g0_s0_rsr_lconst"][seed] = log
    return aggregate(runs)["per_config"]["bfp_wb32_ab16_m6_e8_xnat_g0_s0_rsr_lconst"]["stats"]


def test_recompute_fwd_frac_is_the_recompute_cost_over_the_forward_cost():
    """HAR with ACT 3, 7 and 12 kept: 7 REFORWARDs costing 301056 of the
    forwards' 502150."""
    stats = _remat_runs(refwd_steps=7, recompute_cost=301056)
    assert stats["recompute_fwd_frac"] == {"mean": 301056 / 502150, "std": 0.0}


def test_recompute_fwd_frac_is_zero_when_nothing_is_recomputed():
    assert _remat_runs()["recompute_fwd_frac"] == {"mean": 0.0, "std": 0.0}


def test_recompute_fwd_frac_is_absent_without_a_forward_cost():
    """No forward cost, or a zero one (nothing ran forward): no fraction, not
    NaN and not 0."""
    assert "recompute_fwd_frac" not in _remat_runs(forward_cost=0)
    runs = {"bfp_wb32_ab16_m6_e8_xnat_g0_s0_rsr_lconst": {}}
    for seed in (1, 2):
        log = _bfp_log(acc=0.9)
        log["memory"].update({k: v for k, v in _REMAT.items() if k != "forward_cost"})
        runs["bfp_wb32_ab16_m6_e8_xnat_g0_s0_rsr_lconst"][seed] = log
    stats = aggregate(runs)["per_config"]["bfp_wb32_ab16_m6_e8_xnat_g0_s0_rsr_lconst"]["stats"]
    assert "recompute_fwd_frac" not in stats
    assert "forward_cost" not in stats


def test_post_pr7_c_total_drift_is_loud():
    runs = {"bfp_wb32_ab16_m6_e8_xnat_g0_s0_rsr_lconst": {1: _bfp_log(acc=0.9, c_total=12345)}}
    with pytest.raises(ValueError, match="mcu_total_b drift"):
        aggregate(runs)


def test_legacy_log_still_takes_the_recompute_path():
    """A pre-PR7 log (no memory.group_overhead_b) keeps its seven-category recompute."""
    runs = {"sym4g32": {1: _log(params_b=5107, overhead=1216, acc=0.8976)}}
    stats = aggregate(runs)["per_config"]["sym4g32"]["stats"]
    assert stats["mcu_total_b"]["mean"] == 5107 + sum(_FIXED.values()) + 1216
    for k in ("grad_overhead_b", "optstate_overhead_b", "wire_overhead_b"):
        assert stats[k]["mean"] == 0


def test_bfp_configs_are_ordered_and_grouped_with_plotting():
    from examples.har_classifier.compare_memory import CONFIG_ORDER
    from examples._shared import plotting
    bfp = [c for c in CONFIG_ORDER if c.startswith("bfp_")]
    assert bfp[0] == "bfp_wb32_ab16_m6_e8_xnat_g0_s0_rsr_lconst_hbfp"
    assert len(bfp) == 15
    assert plotting._MEM_CONFIG_ORDER == CONFIG_ORDER
    assert plotting._MEM_CATEGORIES == CATEGORIES
    assert set(plotting._MEM_CAT_COLORS) == set(CATEGORIES)


def _budget_runs(*budgets: int | None) -> dict:
    """One seed per budget; None = a seed logged without REMAT_BUDGET_B."""
    runs = {"bfp_wb32_ab16_m6_e8_xnat_g0_s0_rsr_lconst": {}}
    for seed, budget in enumerate(budgets, start=1):
        log = _bfp_log(acc=0.9)
        if budget is not None:
            log["config"].update({"wire_budget_b": budget, "wire_cost_model": "mac"})
        runs["bfp_wb32_ab16_m6_e8_xnat_g0_s0_rsr_lconst"][seed] = log
    return aggregate(runs)["per_config"]["bfp_wb32_ab16_m6_e8_xnat_g0_s0_rsr_lconst"]


def test_the_budget_and_its_cost_model_are_reported_per_config():
    """Every seed ran under REMAT_BUDGET_B=41216: the config reports the budget and the
    unit of its cost numbers as run inputs, not as aggregated numbers."""
    per_config = _budget_runs(41216, 41216)
    assert (per_config["wire_budget_b"], per_config["wire_cost_model"]) == (41216, "mac")
    assert "wire_budget_b" not in per_config["stats"]


def test_a_budget_not_shared_by_every_seed_is_absent_never_guessed():
    for budgets in ((41216, None), (41216, 32768), (None, None)):
        per_config = _budget_runs(*budgets)
        assert "wire_budget_b" not in per_config, budgets
    assert "wire_cost_model" not in _budget_runs(41216, None)


def test_baseline_with_different_reshuffle_is_rejected():
    sweep_log = _budget_log(epochs=50, acc=0.8957)
    baseline_log = _budget_log(epochs=50, acc=0.8953, params_b=40856)
    baseline_log["config"]["reshuffle"] = 1
    problems = baseline_incompatibilities({"sym4": {1: sweep_log}}, {"float": {1: baseline_log}})
    assert any("reshuffle" in p for p in problems), problems


def test_null_test_acc_is_skipped_in_paired_comparison():
    float_ok = _log(params_b=40856, overhead=None, acc=0.90)
    float_div = _log(params_b=40856, overhead=None, acc=0.90)
    float_div["final"]["test_acc"] = None
    sym_ok = _log(params_b=5107, overhead=32, acc=0.895)
    sym_div = _log(params_b=5107, overhead=32, acc=0.895)
    sym_div["final"]["test_acc"] = None
    runs = {
        "float": {1: float_ok, 2: float_div, 3: float_ok},
        "sym4": {1: sym_ok, 2: sym_ok, 3: sym_div},
    }
    comp = aggregate(runs)["comparisons"]["sym4"]
    assert comp["n_pairs"] == 1
    assert comp["acc_keeps_up_k"] == 1
    assert comp["acc_gap_mean"] == pytest.approx(0.005)


def test_drift_check_formats_null_test_acc_without_crashing():
    sweep_log = _budget_log(epochs=50, acc=0.8957)
    baseline_log = _budget_log(epochs=50, acc=0.8957)
    baseline_log["final"]["test_acc"] = None
    problems = baseline_incompatibilities({"sym4": {1: sweep_log}}, {"sym4": {1: baseline_log}})
    assert any("null" in p and "0.895700" in p for p in problems), problems
