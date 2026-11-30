"""The KWT-1 sweep comparison (examples/kws_kwt/compare.py) and its runner's guards
(examples/kws_kwt/run_sweep.py)."""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

# Shared seed-to-seed deviations: the pooled std of two sets built from them is their std alone.
_DEV = np.array([-0.9, -0.6, -0.4, -0.2, -0.1, 0.1, 0.2, 0.4, 0.6, 0.9]) * 0.01
_S = float(np.std(_DEV, ddof=1))


def _write_log(root, run, epochs_logged, diverged, test_acc=0.5):
    from examples._shared.log_schema import dump_log

    epoch = {"epoch": 0, "step_losses": [], "train_loss": 1.0, "val_loss": 1.0, "val_acc": 0.5,
             "wall_s": 1.0}
    run.out_dir(root).mkdir(parents=True, exist_ok=True)
    # config.epochs is the planned count on the C side; only final.epochs_completed says how far
    # the run got.
    dump_log(run.log_path(root), {
        "impl": run.impl, "example": "kws_kwt", "config": {"epochs": run.expected_epochs()},
        "epochs": [dict(epoch, epoch=i) for i in range(epochs_logged)],
        "final": {"test_loss": 1.0, "test_acc": test_acc, "test_auc": None, "diverged": diverged,
                  "epochs_completed": epochs_logged}})


def _write_arm(root, kind, accs):
    from examples.kws_kwt.run_sweep import Run

    for seed, acc in enumerate(accs):
        run = Run(kind, seed, epochs=2)
        _write_log(root, run, epochs_logged=2, diverged=0, test_acc=float(acc))


def test_h1_flags_a_one_sd_gap(tmp_path, monkeypatch):
    # K3 fires on a gap of >= 1 pooled SD, or when C is worse on >= 8 of 10 seeds; either alone
    # is enough. The logs are read through the sweep's own completeness rule.
    from examples.kws_kwt import compare, run_sweep

    monkeypatch.setattr(run_sweep, "RUN_EPOCHS", 2)
    twin = 0.97 + _DEV

    def k3(c_accs):
        root = tmp_path / str(len(list(tmp_path.iterdir())))
        _write_arm(root, "c", c_accs)
        _write_arm(root, "twin_r1", twin)
        return compare.h1_report(root)["k3"]

    assert k3(twin + 1.5 * _S)  # C better by 1.5 SD: the gap alone flags
    assert k3(twin - 1.5 * _S)
    assert not k3(twin + 0.5 * _S)
    # 0.3 SD apart, C worse on 8 seeds: the seed count alone flags
    worse8 = twin - 0.3 * _S + np.array([0, 0, 0, 0, 0, 0, 0, 0, 2, 2]) * 0.3 * _S
    assert k3(worse8)
    # the same gap with C worse on only 7 seeds passes
    worse7 = twin - 0.3 * _S + np.array([0, 0, 0, 0, 0, 0, 0, 2, 2, 2]) * 0.3 * _S
    assert not k3(worse7)


def test_h1_one_sided_divergence_flags(tmp_path, monkeypatch):
    from examples.kws_kwt import compare, run_sweep

    monkeypatch.setattr(run_sweep, "RUN_EPOCHS", 2)
    twin = 0.97 + _DEV
    _write_arm(tmp_path, "c", twin)
    _write_arm(tmp_path, "twin_r1", twin)
    assert not compare.h1_report(tmp_path)["k3"]
    _write_log(tmp_path, run_sweep.Run("c", 3, epochs=2), epochs_logged=1, diverged=1)
    assert compare.h1_report(tmp_path)["k3"]


def test_h1_divergence_that_leaves_no_verdict_flags(tmp_path, monkeypatch):
    # Both sides diverged on the only seed they ran: no finished seed to test, which must not
    # read as "nothing to compare yet".
    from examples.kws_kwt import compare, run_sweep

    monkeypatch.setattr(run_sweep, "RUN_EPOCHS", 2)
    assert not compare.h1_report(tmp_path)["k3"]
    for kind in ("c", "twin_r1"):
        _write_log(tmp_path, run_sweep.Run(kind, 0, epochs=2), epochs_logged=1, diverged=1)
    assert compare.h1_report(tmp_path)["k3"]


def test_h1_a_seed_the_other_side_has_not_run_is_not_one_sided_divergence(tmp_path, capsys,
                                                                          monkeypatch):
    # An unfinished sweep: C diverged on seed 3, the twin has not run seed 3 yet. Divergence is
    # compared on the seeds both sides ran; the missing seed is still printed.
    from examples.kws_kwt import compare, run_sweep

    monkeypatch.setattr(run_sweep, "RUN_EPOCHS", 2)
    twin = 0.97 + _DEV
    _write_arm(tmp_path, "c", twin)
    _write_arm(tmp_path, "twin_r1", twin)
    _write_log(tmp_path, run_sweep.Run("c", 3, epochs=2), epochs_logged=1, diverged=1)
    run_sweep.Run("twin_r1", 3, epochs=2).log_path(tmp_path).unlink()
    assert not compare.h1_report(tmp_path)["k3"]
    assert "twin R1: missing seeds [3]" in capsys.readouterr().out


def test_training_wall_time_leaves_diverged_runs_out():
    from examples.kws_kwt.compare import training_wall_s

    def log(wall, diverged):
        return {"epochs": [{"wall_s": wall}, {"wall_s": wall}], "final": {"diverged": diverged}}

    assert training_wall_s([log(10.0, 0), log(1.0, 1), log(30.0, 0)]) == 40.0
    assert training_wall_s([log(1.0, 1)]) is None


def _write_memory_log(path, train_heap_b):
    from examples._shared.log_schema import dump_log

    path.parent.mkdir(parents=True, exist_ok=True)
    dump_log(path, {
        "impl": "c", "example": "kws", "config": {"epochs": 1}, "epochs": [],
        "final": {"test_loss": 1.0, "test_acc": 0.5, "test_auc": None, "diverged": 0,
                  "epochs_completed": 1},
        "memory": {"dataset_b": 1, "loader_index_b": 1, "heap_peak_b": 3,
                   "train_heap_peak_b": train_heap_b}})


def test_cost_table_compares_heaps_that_both_include_spec_augment(tmp_path, capsys):
    # The KWT heap includes SpecAugment's ring and mask rows, so the TC-ResNet8 heap must too:
    # it comes from this sweep's augmented TC-ResNet8 memory run, not from the TC-ResNet8
    # sweep's memory run, which trains without augmentation.
    from examples.kws_kwt.compare import cost_report
    from examples.kws_kwt.run_sweep import Run
    from examples.kws_tcresnet8.run_sweep import Run as TcrRun

    root, tcr_root = tmp_path / "kwt", tmp_path / "tcr"
    _write_memory_log(Run("mem", 0, micro_batch=64).log_path(root), 400 * 2**20)
    _write_memory_log(Run("tcr_mem", 0, micro_batch=100).log_path(root), 7 * 2**20)
    _write_memory_log(TcrRun("A", "full", "c", 100, 0, memory=True, epochs=1).log_path(tcr_root),
                      3 * 2**20)
    cost_report(root, tcr_root)
    lines = capsys.readouterr().out.splitlines()
    rows = {line[:14].strip(): line[14:].split() for line in lines if line.startswith(("KWT", "TC"))}
    assert "400.00" in rows["KWT-1 C"]
    assert "7.00" in rows["TC-ResNet8 C"]
    assert any("SpecAugment" in line for line in lines if line.startswith("Cost"))


def test_the_tcr_memory_run_is_tc_resnet8_with_spec_augment(tmp_path, monkeypatch):
    # One KWT sweep yields both heaps of the cost table: the TC-ResNet8 run is its memory-profile
    # binary on data A at micro-batch 100, one epoch, with data A's mask stream, logged here.
    from examples.kws_kwt.run_sweep import DATA_A, KNOBS, MEM_PRESET, c_builds, sweep_grid

    for knob in KNOBS + ("TCR_SAME_START", "TCR_EPOCHS", "TCR_SPECAUG"):
        monkeypatch.setenv(knob, "1")
    [run] = [r for r in sweep_grid() if r.kind == "tcr_mem"]
    assert run.command() == [str(
        REPO_ROOT / "build" / MEM_PRESET / "examples/kws_tcresnet8/train_c_kws_tcresnet8")]
    assert c_builds([run]) == {(MEM_PRESET, "train_c_kws_tcresnet8")}
    env = run.env(tmp_path)
    knobs = ("KWS_DATA_DIR", "TCR_WIDTH", "TCR_SEED", "TCR_MICROBATCH", "TCR_EPOCHS",
             "TCR_SPECAUG", "TCR_OUT")
    assert {k: env.get(k) for k in knobs} == {
        "KWS_DATA_DIR": str(DATA_A), "TCR_WIDTH": "full", "TCR_SEED": "0",
        "TCR_MICROBATCH": "100", "TCR_EPOCHS": "1", "TCR_SPECAUG": str(DATA_A),
        "TCR_OUT": str(run.out_dir(tmp_path))}
    assert "TCR_SAME_START" not in env and not any(k in env for k in KNOBS)
    assert run.out_dir(tmp_path).parent == tmp_path
    assert run.expected_epochs() == 1


def test_welch_ci_matches_scipy():
    from scipy import stats

    from examples.kws_kwt.compare import welch_ci

    rng = np.random.default_rng(0)
    a = 0.97 + 0.003 * rng.standard_normal(10)
    b = 0.962 + 0.0012 * rng.standard_normal(10)  # unequal variances: Welch, not Student
    diff, lo, hi = welch_ci(a, b)
    ref = stats.ttest_ind(a, b, equal_var=False).confidence_interval(0.95)
    assert diff == pytest.approx(a.mean() - b.mean(), rel=1e-12)
    assert lo == pytest.approx(ref.low, rel=1e-10)
    assert hi == pytest.approx(ref.high, rel=1e-10)
    student = stats.ttest_ind(a, b, equal_var=True).confidence_interval(0.95)
    assert abs(lo - student.low) > 1e-5


def test_sweep_refuses_more_than_30_jobs(capsys):
    # C runs are single-threaded, so --jobs is the core count the sweep claims.
    from examples.kws_kwt.run_sweep import main

    assert main(["--dry-run", "--jobs", "30"]) == 0
    with pytest.raises(SystemExit) as e:
        main(["--dry-run", "--jobs", "31"])
    assert e.value.code != 0
    with pytest.raises(SystemExit) as e:
        main(["--time-one", "--jobs", "31"])
    assert e.value.code != 0


def test_dry_run_lists_the_grid_and_skips_complete_logs(tmp_path, capsys, monkeypatch):
    from examples.kws_kwt import run_sweep

    monkeypatch.setattr(run_sweep, "RUN_EPOCHS", 2)
    _write_log(tmp_path, run_sweep.Run("c", 0, epochs=2), epochs_logged=2, diverged=0)
    # a C log whose config names 2 epochs but that completed 1 is rerun
    _write_log(tmp_path, run_sweep.Run("c", 1, epochs=2), epochs_logged=1, diverged=0)
    assert run_sweep.main(["--dry-run", "--logs", str(tmp_path)]) == 0
    listed = [line.strip() for line in capsys.readouterr().out.splitlines()
              if line.startswith("  ")]
    expected = ({f"kwt_c_s{s}" for s in range(1, 10)}
                | {f"kwt_twin_r{r}_s{s}" for r in (0, 1) for s in range(10)}
                | {f"mem_{m}_{k}" for m in (1, 64) for k in ("store", "recompute")}
                | {"tcr_mem_100"})
    assert set(listed) == expected
    assert len(listed) == len(expected)


def test_runs_set_their_own_knobs_only(tmp_path, monkeypatch):
    # A knob exported in the shell must not leak into a run that does not set it.
    from examples.kws_kwt.run_sweep import DATA_A, Run, sweep_grid

    for knob in ("KWT_SPECAUG", "KWT_STEPS", "KWT_RECOMPUTE_PROBS", "KWT_SAME_START",
                 "KWT_SAME_START_STEPS", "KWT_SAME_START_TRACE", "KWT_MICROBATCH"):
        monkeypatch.setenv(knob, "1")
    for run in (r for r in sweep_grid() if r.kind != "tcr_mem"):  # TC-ResNet8's knobs: above
        env = run.env(tmp_path)
        assert not any(k.startswith("KWT_SAME_START") for k in env)
        assert ("KWT_SPECAUG" in env) == (run.kind != "twin_r0")
        if "KWT_SPECAUG" in env:
            assert env["KWT_SPECAUG"] == str(DATA_A)
        assert ("KWT_STEPS" in env) == (run.kind == "mem")
        assert env.get("KWT_RECOMPUTE_PROBS", "0") == ("1" if run.recompute else "0")
        # the twin keeps its own default micro-batch (512), as in its R0/R1 rung runs
        assert ("KWT_MICROBATCH" in env) == (run.impl == "c")
    assert Run("mem", 0, micro_batch=1, recompute=True).env(tmp_path)["KWT_MICROBATCH"] == "1"


def test_memory_table_labels_the_store_all_upper_bound(tmp_path, capsys):
    # Under LIVENESS the analytic activation column (every node output) is an upper bound, not a
    # split of the measured heap; each row names the plan its log ran, so a folder that mixes
    # STORE_ALL and LIVENESS runs shows it.
    from examples._shared.log_schema import dump_log
    from examples.kws_kwt.compare import memory_report
    from examples.kws_kwt.run_sweep import Run

    for recompute, plan in ((False, "liveness"), (True, "store_all")):
        run = Run("mem", 0, micro_batch=64, recompute=recompute)
        run.out_dir(tmp_path).mkdir(parents=True)
        dump_log(run.log_path(tmp_path), {
            "impl": "c", "example": "kws_kwt", "config": {"epochs": 1, "remat_plan": plan},
            "epochs": [], "final": {"test_loss": 1.0, "test_acc": 0.5, "test_auc": None,
                                    "diverged": 0, "epochs_completed": 1},
            "memory": {"dataset_b": 1, "loader_index_b": 1, "heap_peak_b": 3,
                       "train_heap_peak_b": 400 * 2**20}})
    memory_report(tmp_path)
    out = capsys.readouterr().out
    assert "saved act (store_all)" in out
    assert any("upper bound" in line and "liveness" in line for line in out.splitlines())
    rows = {line.split()[1]: line for line in out.splitlines() if line.startswith(" 64 ")}
    assert "liveness" in rows["store"].split()
    assert "store_all" in rows["recompute"].split()
