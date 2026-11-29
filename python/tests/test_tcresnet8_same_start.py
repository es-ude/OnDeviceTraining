"""The TC-ResNet8 same-start rule (examples/kws_tcresnet8/same_start.py): step-1 loss, the state
after one update against a float64 twin that takes C's ReLU decisions, the limit on those
decisions, traced vs untraced C state, and eval argmax agreement. Boundary values are exactly
representable so each case sits on, or just past, the rule's edge."""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from examples.kws_tcresnet8.same_start import KINDS, same_start_verdict  # noqa: E402

ROWS = 200
# the two checks the older cases do not exercise, passing
OK = {"disputes": {"count": 0, "per_layer": [], "max_abs_pre": 0.0, "limit": 1e-5, "pass": True},
      "traced": {"mismatched": [], "missing": [], "pass": True}}


def _state(value: float) -> dict[str, list[np.ndarray]]:
    """Every kind holds two tensors; the first one's largest entry is `value`, the second is 0.5."""
    return {k: [np.array([value, 0.25]), np.array([0.5])] for k in KINDS}


def _probs(labels: np.ndarray) -> np.ndarray:
    p = np.full((len(labels), 3), 0.1)
    p[np.arange(len(labels)), labels] = 0.8
    return p


def _verdict(step1_c=1.0, state_c=None, state_t32=None, agree=ROWS, disputes=None, traced=None):
    labels = np.zeros(ROWS, dtype=np.int64)
    c_labels = labels.copy()
    c_labels[agree:] = 1
    return same_start_verdict(
        step1_c=step1_c, step1_t32=1.0,
        state_c=state_c or _state(1.0), state_t32=state_t32 or _state(1.0), state_t64=_state(1.0),
        probs_c=_probs(c_labels), probs_t32=_probs(labels),
        disputes=disputes or OK["disputes"], traced=traced or OK["traced"])


def test_identical_runs_pass():
    assert _verdict()["pass"]


@pytest.mark.parametrize(("c", "passes"), [(10001.0, True), (10001.01, False), (9998.99, False)])
def test_step1_relative_tolerance(c, passes):
    labels = np.zeros(ROWS, dtype=np.int64)
    v = same_start_verdict(step1_c=c, step1_t32=10000.0, state_c=_state(1.0),
                           state_t32=_state(1.0), state_t64=_state(1.0),
                           probs_c=_probs(labels), probs_t32=_probs(labels), **OK)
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
    assert v["pass"] is passes


@pytest.mark.parametrize(("c_err", "passes"), [(9e-6, True), (1.1e-5, False)])
def test_state_floor_when_t32_equals_t64(c_err, passes):
    # The error sits in the second tensor (max |t64| 0.5): normalised per tensor it is c_err;
    # normalising by the kind's overall max (1.0) would halve it and let 1.1e-5 pass.
    c = _state(1.0)
    c["running_var"] = [np.array([1.0, 0.25]), np.array([0.5 + 0.5 * c_err])]
    v = _verdict(state_c=c)
    assert v["state"]["running_var"]["bound"] == pytest.approx(1e-5)
    assert v["state"]["running_var"]["pass"] is passes
    assert v["pass"] is passes


@pytest.mark.parametrize(("agree", "passes"), [(199, True), (198, False)])
def test_eval_argmax_agreement(agree, passes):
    v = _verdict(agree=agree)
    assert v["eval"]["agree"] == agree
    assert v["eval"]["pass"] is passes
    assert v["pass"] is passes


def test_nan_c_state_fails():
    # In the second tensor: a plain max() over Python floats drops a NaN that is not first.
    c = _state(1.0)
    c["param"] = [np.array([1.0, 0.25]), np.array([np.nan])]
    v = _verdict(state_c=c)
    assert v["state"]["param"]["pass"] is False
    assert v["pass"] is False


def test_all_zero_reference_tensor_fails():
    # 0/0 gives a NaN distance, which must not read as "within the bound".
    zero = {k: [np.array([1.0, 0.25]), np.array([0.0])] for k in KINDS}
    labels = np.zeros(ROWS, dtype=np.int64)
    v = same_start_verdict(step1_c=1.0, step1_t32=1.0, state_c=zero, state_t32=zero,
                           state_t64=zero, probs_c=_probs(labels), probs_t32=_probs(labels), **OK)
    assert not any(s["pass"] for s in v["state"].values())
    assert v["pass"] is False


def test_non_finite_c_probabilities_fail():
    labels = np.zeros(ROWS, dtype=np.int64)
    probs_c = _probs(labels)
    probs_c[5, 1] = np.nan  # one disagreeing row: 199/200 would still pass the argmax count
    v = same_start_verdict(step1_c=1.0, step1_t32=1.0, state_c=_state(1.0),
                           state_t32=_state(1.0), state_t64=_state(1.0),
                           probs_c=probs_c, probs_t32=_probs(labels), **OK)
    assert v["eval"]["pass"] is False
    assert v["pass"] is False


@pytest.mark.parametrize(("c_rows", "t32_rows"), [(1, ROWS), (150, ROWS), (ROWS - 1, ROWS - 1)])
def test_eval_needs_both_sides_to_hold_exactly_the_eval_rows(c_rows, t32_rows):
    # A one-row C artifact broadcasts against the twin's 200 rows; a short pair of identical
    # artifacts would agree on every row it has.
    probs_c = _probs(np.zeros(c_rows, dtype=np.int64))
    probs_t32 = _probs(np.zeros(t32_rows, dtype=np.int64))
    v = same_start_verdict(step1_c=1.0, step1_t32=1.0, state_c=_state(1.0),
                           state_t32=_state(1.0), state_t64=_state(1.0),
                           probs_c=probs_c, probs_t32=probs_t32, **OK)
    assert v["eval"]["pass"] is False
    assert v["pass"] is False


def test_relative_paths_resolve_against_the_invocation_directory(tmp_path, monkeypatch):
    # The C child runs from the repo root, so it must receive the paths the driver writes to.
    from examples.kws_tcresnet8.same_start import parse_args

    monkeypatch.chdir(tmp_path)
    args = parse_args(["--data", "B", "--width", "half", "--out", "check", "--c-binary", "bin/c"])
    assert args.out == tmp_path.resolve() / "check"
    assert args.c_binary == tmp_path.resolve() / "bin" / "c"


def test_specaug_dir_resolves_and_gets_its_own_default_out(tmp_path, monkeypatch):
    # The C child opens the masks from the repo root; a masked run must not overwrite the
    # unmasked run's results.
    from examples.kws_tcresnet8.same_start import parse_args

    monkeypatch.chdir(tmp_path)
    args = parse_args(["--data", "A", "--width", "full", "--specaug", "masks"])
    assert args.specaug == tmp_path.resolve() / "masks"
    assert args.out.name == "same_start_A_full_specaug"
    assert parse_args(["--data", "A", "--width", "full"]).out.name == "same_start_A_full"


# --- C's ReLU decisions in the twin, the disagreement limit, traced vs untraced C state ---

from examples.kws_tcresnet8.same_start import (  # noqa: E402
    DISPUTE_LIMIT, dispute_report, match_decisions, traced_check)
from examples.kws_tcresnet8.train_pytorch import Relu, TcResNet8  # noqa: E402


def _relu_grad(x: torch.Tensor, g: torch.Tensor, forced: torch.Tensor | None) -> torch.Tensor:
    relu = Relu()
    relu.forced = forced
    x = x.clone().requires_grad_(True)
    out = relu(x)
    out.backward(g)
    return out.detach(), x.grad


def test_forced_backward_equals_the_plain_relu_when_no_element_is_disputed():
    torch.manual_seed(0)
    x = torch.randn(4, 3, 7, dtype=torch.float64)
    x[0, 0, 0] = 0.0  # the boundary: off on both sides
    g = torch.randn_like(x)
    plain_out, plain_grad = _relu_grad(x, g, None)
    forced_out, forced_grad = _relu_grad(x, g, x > 0)
    assert torch.equal(forced_out, plain_out)
    assert torch.equal(forced_grad, plain_grad)
    assert torch.equal(plain_grad, torch.where(x > 0, g, torch.zeros_like(g)))


def test_one_flipped_decision_moves_exactly_that_elements_gradient():
    torch.manual_seed(0)
    x = torch.randn(4, 3, 7, dtype=torch.float64)
    x[1, 2, 3] = -1e-7  # off in the twin, on in C
    g = torch.randn_like(x)
    on = x > 0
    on[1, 2, 3] = True
    plain_out, plain_grad = _relu_grad(x, g, None)
    forced_out, forced_grad = _relu_grad(x, g, on)
    assert torch.equal(forced_out, plain_out)  # forward values stay the twin's
    diff = (forced_grad != plain_grad).nonzero().tolist()
    assert diff == [[1, 2, 3]]
    assert forced_grad[1, 2, 3] == g[1, 2, 3]


def test_twin_relu_layers_follow_the_c_node_names_and_order():
    names = [n for n, _ in TcResNet8("half", 3).relu_layers()]
    assert names == ["stem.relu"] + ["block.relu_a", "block.relu_short", "block.relu_out"] * 3


def _decisions(shapes, names):
    return [(n, np.ones(s, dtype=bool)) for n, s in zip(names, shapes, strict=True)]


def test_c_decisions_map_onto_the_twin_relus_by_position_and_name():
    names, shapes = ["stem.relu", "block.relu_a"], [(2, 3), (2, 4)]
    on = match_decisions(_decisions(shapes, names), names, shapes)
    assert [a.shape for a in on] == shapes


@pytest.mark.parametrize("case", ["count", "name", "shape"])
def test_c_decisions_that_do_not_match_the_twin_stop_the_check(case):
    names, shapes = ["stem.relu", "block.relu_a"], [(2, 3), (2, 4)]
    c_names, c_shapes = list(names), list(shapes)
    if case == "count":
        c_names, c_shapes = c_names[:1], c_shapes[:1]
    elif case == "name":
        c_names = ["stem.relu", "block.relu_out"]
    else:
        c_shapes = [(2, 3), (2, 5)]
    with pytest.raises(SystemExit, match="ReLU"):
        match_decisions(_decisions(c_shapes, c_names), names, shapes)


def _pre(values) -> list[np.ndarray]:
    return [np.array(v, dtype=np.float64) for v in values]


def test_disputes_are_counted_per_layer_with_their_largest_pre_activation():
    names = ["stem.relu", "block.relu_a"]
    pre = _pre([[0.5, -0.2, 3e-6], [-4e-6, 1.0, -0.3]])
    c_on = [np.array([True, False, False]), np.array([True, True, False])]
    r = dispute_report(c_on, pre, names)
    assert r["count"] == 2
    assert r["per_layer"] == [{"layer": 0, "name": "stem.relu", "count": 1, "max_abs_pre": 3e-6},
                              {"layer": 1, "name": "block.relu_a", "count": 1, "max_abs_pre": 4e-6}]
    assert r["max_abs_pre"] == 4e-6
    assert r["pass"] is True


@pytest.mark.parametrize(("pre", "passes"), [(DISPUTE_LIMIT, True), (1.01 * DISPUTE_LIMIT, False)])
def test_a_disagreement_above_the_limit_fails(pre, passes):
    r = dispute_report([np.array([False, True])], _pre([[pre, 0.5]]), ["stem.relu"])
    assert r["pass"] is passes
    v = _verdict(disputes=r)
    assert v["pass"] is passes


def test_no_disagreement_passes_with_a_zero_maximum():
    r = dispute_report([np.array([True, False])], _pre([[0.5, -0.5]]), ["stem.relu"])
    assert (r["count"], r["max_abs_pre"], r["pass"]) == (0, 0.0, True)


def _files(**arrays) -> dict[str, bytes]:
    return {k: np.asarray(v, dtype=np.float32).tobytes() for k, v in arrays.items()}


def test_traced_and_untraced_c_state_must_be_bit_equal():
    same = traced_check(_files(a=[1.0, 2.0], b=[0.5]), _files(a=[1.0, 2.0], b=[0.5]))
    assert same["pass"] is True
    one_ulp = np.nextafter(np.float32(2.0), np.float32(3.0))
    off = traced_check(_files(a=[1.0, 2.0], b=[0.5]), _files(a=[1.0, one_ulp], b=[0.5]))
    assert off == {"mismatched": ["a"], "missing": [], "pass": False}
    assert _verdict(traced=off)["pass"] is False


def test_a_file_on_one_side_only_fails_the_traced_check():
    r = traced_check(_files(a=[1.0], b=[0.5]), _files(a=[1.0]))
    assert r == {"mismatched": [], "missing": ["b"], "pass": False}


def test_negative_zero_is_not_bit_equal_to_zero():
    assert traced_check(_files(a=[0.0]), _files(a=[-0.0]))["pass"] is False
