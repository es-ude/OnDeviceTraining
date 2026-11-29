"""The KWT same-start rule (examples/kws_kwt/same_start.py): step-1 loss, the state after one
update against a float64 twin, traced vs untraced C state, and eval argmax agreement. Boundary
values are exactly representable so each case sits on, or just past, the rule's edge."""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from examples.kws_kwt.same_start import (  # noqa: E402
    KINDS, load_c_state, same_start_verdict, traced_check)

ROWS = 200
NAMES = ["a", "b"]
TRACED_OK = {"mismatched": [], "missing": [], "pass": True}


def _state(value: float) -> dict[str, list[np.ndarray]]:
    """Every kind holds two tensors; the first one's largest entry is `value`, the second is 0.5."""
    return {k: [np.array([value, 0.25]), np.array([0.5])] for k in KINDS}


def _probs(labels: np.ndarray) -> np.ndarray:
    p = np.full((len(labels), 3), 0.1)
    p[np.arange(len(labels)), labels] = 0.8
    return p


def _verdict(step1_c=1.0, step1_t32=1.0, state_c=None, state_t32=None, state_t64=None,
             probs_c=None, probs_t32=None, traced=TRACED_OK):
    labels = np.zeros(ROWS, dtype=np.int64)
    return same_start_verdict(
        step1_c=step1_c, step1_t32=step1_t32, state_c=state_c or _state(1.0),
        state_t32=state_t32 or _state(1.0), state_t64=state_t64 or _state(1.0), names=NAMES,
        probs_c=_probs(labels) if probs_c is None else probs_c,
        probs_t32=_probs(labels) if probs_t32 is None else probs_t32, traced=traced)


def test_the_kinds_are_the_param_and_both_adamw_moments():
    assert KINDS == ("param", "adam_m", "adam_v")


def test_identical_runs_pass():
    assert _verdict()["pass"]


@pytest.mark.parametrize(("c", "passes"), [(10001.0, True), (10001.01, False), (9998.99, False)])
def test_step1_relative_tolerance(c, passes):
    v = _verdict(step1_c=c, step1_t32=10000.0)
    assert v["step1"]["pass"] is passes
    assert v["pass"] is passes


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(("c_err", "passes"), [(10 * 2**-10, True), (11 * 2**-10, False)])
def test_state_bound_is_ten_times_t32(kind, c_err, passes):
    t32 = _state(1.0)
    t32[kind] = [np.array([1.0 + 2**-10, 0.25]), np.array([0.5])]
    c = _state(1.0)
    c[kind] = [np.array([1.0 + c_err, 0.25]), np.array([0.5])]
    v = _verdict(state_c=c, state_t32=t32)
    assert v["state"][kind]["pass"] is passes
    assert v["state"][kind]["worst_c"] == "a"
    assert v["pass"] is passes


@pytest.mark.parametrize(("c_err", "passes"), [(9e-6, True), (1.1e-5, False)])
def test_state_floor_when_t32_equals_t64(c_err, passes):
    # The error sits in the second tensor (max |t64| 0.5): normalised per tensor it is c_err;
    # normalising by the kind's overall max (1.0) would halve it and let 1.1e-5 pass.
    c = _state(1.0)
    c["adam_v"] = [np.array([1.0, 0.25]), np.array([0.5 + 0.5 * c_err])]
    v = _verdict(state_c=c)
    assert v["state"]["adam_v"]["bound"] == pytest.approx(1e-5)
    assert v["state"]["adam_v"]["worst_c"] == "b"
    assert v["state"]["adam_v"]["pass"] is passes
    assert v["pass"] is passes


@pytest.mark.parametrize(("agree", "passes"), [(199, True), (198, False)])
def test_eval_argmax_agreement(agree, passes):
    c_labels = np.zeros(ROWS, dtype=np.int64)
    c_labels[agree:] = 1
    v = _verdict(probs_c=_probs(c_labels))
    assert v["eval"]["agree"] == agree
    assert v["eval"]["pass"] is passes
    assert v["pass"] is passes


def test_nan_c_state_fails():
    # In the second tensor: a plain max() over Python floats drops a NaN that is not first.
    c = _state(1.0)
    c["adam_m"] = [np.array([1.0, 0.25]), np.array([np.nan])]
    v = _verdict(state_c=c)
    assert v["state"]["adam_m"]["pass"] is False
    assert v["pass"] is False


def test_all_zero_reference_tensor_fails():
    # 0/0 gives a NaN distance, which must not read as "within the bound".
    zero = {k: [np.array([1.0, 0.25]), np.array([0.0])] for k in KINDS}
    v = _verdict(state_c=zero, state_t32=zero, state_t64=zero)
    assert not any(s["pass"] for s in v["state"].values())
    assert v["pass"] is False


def test_non_finite_c_probabilities_fail():
    probs_c = _probs(np.zeros(ROWS, dtype=np.int64))
    probs_c[5, 1] = np.nan  # one disagreeing row: 199/200 would still pass the argmax count
    v = _verdict(probs_c=probs_c)
    assert v["eval"]["pass"] is False
    assert v["pass"] is False


@pytest.mark.parametrize(("c_rows", "t32_rows"), [(1, ROWS), (150, ROWS), (ROWS - 1, ROWS - 1)])
def test_eval_needs_both_sides_to_hold_exactly_the_eval_rows(c_rows, t32_rows):
    # A one-row C artifact broadcasts against the twin's 200 rows; a short pair of identical
    # artifacts would agree on every row it has.
    v = _verdict(probs_c=_probs(np.zeros(c_rows, dtype=np.int64)),
                 probs_t32=_probs(np.zeros(t32_rows, dtype=np.int64)))
    assert v["eval"]["pass"] is False
    assert v["pass"] is False


def _files(**arrays) -> dict[str, bytes]:
    return {k: np.asarray(v, dtype=np.float32).tobytes() for k, v in arrays.items()}


def test_traced_and_untraced_c_state_must_be_bit_equal():
    assert traced_check(_files(a=[1.0, 2.0]), _files(a=[1.0, 2.0]))["pass"] is True
    one_ulp = np.nextafter(np.float32(2.0), np.float32(3.0))
    off = traced_check(_files(a=[1.0, 2.0], b=[0.5]), _files(a=[1.0, one_ulp], b=[0.5]))
    assert off == {"mismatched": ["a"], "missing": [], "pass": False}
    assert _verdict(traced=off)["pass"] is False
    missing = traced_check(_files(a=[1.0], b=[0.5]), _files(a=[1.0]))
    assert missing == {"mismatched": [], "missing": ["b"], "pass": False}
    assert traced_check(_files(a=[0.0]), _files(a=[-0.0]))["pass"] is False


def _write_state(d: Path, sizes: list[int]) -> None:
    d.mkdir()
    for i, n in enumerate(sizes):
        for prefix in ("param", "exp_avg", "exp_avg_sq"):
            np.save(d / f"{prefix}{i:02d}.npy", np.zeros(n, dtype=np.float32))


def test_c_state_loads_one_file_per_twin_tensor_and_kind(tmp_path):
    _write_state(tmp_path / "s", [3, 5])
    state = load_c_state(tmp_path / "s", [3, 5])
    assert {k: [a.size for a in v] for k, v in state.items()} == {k: [3, 5] for k in KINDS}


@pytest.mark.parametrize("sizes", [[3, 5, 1], [3], [5, 3]])
def test_c_state_that_does_not_match_the_twin_stops_the_check(tmp_path, sizes):
    _write_state(tmp_path / "s", [3, 5])
    with pytest.raises(SystemExit, match="twin"):
        load_c_state(tmp_path / "s", sizes)


def test_relative_paths_resolve_against_the_invocation_directory(tmp_path, monkeypatch):
    # The C child runs from the repo root, so it must receive the paths the driver writes to.
    from examples.kws_kwt.same_start import parse_args

    monkeypatch.chdir(tmp_path)
    args = parse_args(["--data-dir", "d", "--specaug", "m", "--seed", "0", "--out", "o",
                       "--c-binary", "bin/c"])
    root = tmp_path.resolve()
    assert (args.data_dir, args.specaug, args.out, args.c_binary) == (
        root / "d", root / "m", root / "o", root / "bin" / "c")


def test_masks_are_required(monkeypatch):
    from examples.kws_kwt.same_start import parse_args

    with pytest.raises(SystemExit):
        parse_args(["--data-dir", "d", "--seed", "0"])


def test_an_infinite_twin_distance_does_not_widen_the_bound_to_infinity():
    t32 = _state(1.0)
    t32["adam_m"] = [np.array([np.inf, 0.25]), np.array([0.5])]
    v = _verdict(state_t32=t32)
    assert v["state"]["adam_m"]["pass"] is False
    assert v["pass"] is False


@pytest.mark.parametrize(("train", "steps"), [(36_923, 72), (100 * 512, 100), (200 * 512, 100)])
def test_the_curve_stays_inside_epoch_0(train, steps):
    # neither side runs a same-start past epoch 0, which holds 72 updates on data A
    from examples.kws_kwt.same_start import curve_steps

    assert curve_steps(train) == steps
