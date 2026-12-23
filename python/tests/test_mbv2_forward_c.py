"""train_c_mbv2's builder, checked through its MBV2_FORWARD_DUMP mode on the mini-arch: the
FLOAT32 forward against the PyTorch twin, the quantized arms against FLOAT32, the arch.txt
refusals, the BFP wire rule, the last2 freeze boundary and the Dropout node."""
import re

import numpy as np
import pytest

from tests.fixtures_mbv2 import (  # noqa: F401  (c_binary is a fixture)
    MINI,
    c_binary,
    rel,
    run_c,
    twin_logits,
    write_data,
    write_weights,
)

N = 16
NODE_RE = re.compile(r"^node\s+(\d+)\s+(\S+)\s+(\S+)\s+(\S+)", re.M)
PARAM_RE = re.compile(r"^param\s+\d+\s+(\S+)\s+weight=(\S+)\s+bias=(\S+)", re.M)


def expected_nodes(arch, quant_input: bool, dropout: bool) -> list[str]:
    names = ["input_quant"] if quant_input else []
    names += ["first_conv", "first_relu6"]
    for i, b in enumerate(arch.blocks):
        if b.expand > 1:
            names += [f"b{i:02d}_expand", f"b{i:02d}_expand_relu6"]
        names += [f"b{i:02d}_dw", f"b{i:02d}_dw_relu6", f"b{i:02d}_project"]
        if b.residual:
            names.append(f"b{i:02d}_add")
    names += ["last_conv", "last_relu6", "gap", "flatten"]
    names += ["dropout"] if dropout else []
    return names + ["head", "softmax"]


def nodes(stdout: str) -> list[tuple[str, str]]:
    return [(m.group(2), m.group(3)) for m in NODE_RE.finditer(stdout)]


def wires(stdout: str) -> dict[str, str]:
    """Output-wire dtype per node name; Flatten prints PASS (it keeps its input's wire)."""
    return {m.group(2): m.group(4) for m in NODE_RE.finditer(stdout)}


def expected_wires(arch, arm_wire: str, quant_input: bool) -> dict[str, str]:
    """The arm's wire on every node up to the pool, FLOAT32 on the head and the Softmax."""
    tail = {"flatten": "PASS", "head": "FLOAT32", "softmax": "FLOAT32"}
    return {n: tail.get(n, arm_wire) for n in expected_nodes(arch, quant_input, dropout=False)}


def trainable_count(stdout: str) -> int:
    return int(re.search(r"^trainable parameters: (\d+)$", stdout, re.M).group(1))


@pytest.fixture
def mini(tmp_path):
    weights = write_weights(tmp_path / "weights")
    x = write_data(tmp_path, n=N)
    return tmp_path, weights, x


def dump(c_binary, mini, out_name: str, **env) -> tuple[np.ndarray, str]:
    root, weights, _ = mini
    out = root / out_name
    r = run_c(c_binary, root, weights, out, MBV2_FORWARD_DUMP=str(N), **env)
    assert r.returncode == 0, r.stderr
    return np.load(out / "logits.npy"), r.stdout


def test_c_float32_forward_matches_twin_on_mini_arch(c_binary, mini):
    root, weights, x = mini
    got, stdout = dump(c_binary, mini, "f32", MBV2_ARM="float32")
    ref = twin_logits(weights, x)
    assert got.shape == (N, 5)
    assert rel(got, ref) <= 1e-4
    np.testing.assert_array_equal(got.argmax(1), ref.argmax(1))
    assert [n for n, _ in nodes(stdout)] == expected_nodes(MINI, quant_input=False, dropout=False)
    assert {d for _, w, b in PARAM_RE.findall(stdout) for d in (w, b)} == {"FLOAT32"}
    assert wires(stdout) == expected_wires(MINI, "FLOAT32", quant_input=False)


# The metric is the centred cosine: the logits minus FLOAT32's per-class mean over the samples,
# on both sides, so the head bias (the same in every arm) cannot carry the score. It is stricter
# than the plain logit cosine, which passes a missing SYM bias rescale.
# What it can see: gross defects, e.g. a missing or wrong bias rescale or alignment, dropped
# biases, a 1.25x gain on one layer. What it cannot: small errors such as a 1.1x gain on one
# layer. The wire and parameter dtypes below pin which arm actually ran (asym8a differs from sym8
# only in its ASYM wires).
@pytest.mark.parametrize(
    "arm, wire_dtype, weight_dtype, bias_dtype",
    [("sym8", "SYM", "SYM", "SYM_INT32"), ("asym8a", "ASYM", "SYM", "SYM_INT32"),
     ("bfp", "BFP", "BFP", "BFP")],
)
def test_c_quantized_arms_forward_close_to_float_on_mini_arch(c_binary, mini, arm, wire_dtype,
                                                              weight_dtype, bias_dtype):
    ref, _ = dump(c_binary, mini, "f32", MBV2_ARM="float32")
    got, stdout = dump(c_binary, mini, arm, MBV2_ARM=arm)
    center = ref.mean(axis=0, keepdims=True)
    a, b = (got - center).ravel(), (ref - center).ravel()
    cos = float(a @ b / np.sqrt((a @ a) * (b @ b)))
    print(f"{arm}: cosine {cos:.4f}")
    assert cos >= 0.98
    assert [n for n, _ in nodes(stdout)] == expected_nodes(MINI, quant_input=True, dropout=False)
    assert wires(stdout) == expected_wires(MINI, wire_dtype, quant_input=True)
    params = PARAM_RE.findall(stdout)
    assert [p[0] for p in params[:-1]] == [n for n in expected_nodes(MINI, False, False)
                                          if n.endswith(("_conv", "_expand", "_dw", "_project"))]
    for name, w, b in params[:-1]:
        assert (w, b) == (weight_dtype, bias_dtype), name
    assert params[-1] == ("head", "FLOAT32", "FLOAT32")


@pytest.mark.parametrize(
    "line_no, bad_line",
    [(3, "3 2 6 8 16"),  # a block line with 5 fields
     (5, "last 16 0")],  # a last conv with no outputs
)
def test_arch_file_errors_name_the_line(c_binary, mini, line_no, bad_line):
    root, weights, _ = mini
    lines = (weights / "arch.txt").read_text().splitlines()
    lines[line_no - 1] = bad_line
    (weights / "arch.txt").write_text("\n".join(lines) + "\n")
    r = run_c(c_binary, root, weights, root / "out", MBV2_FORWARD_DUMP=str(N))
    assert r.returncode == 1
    assert f"arch.txt:{line_no}" in r.stderr


def test_bfp_arm_refuses_non_multiple_of_16_wire(c_binary, tmp_path):
    weights = write_weights(tmp_path / "weights")
    write_data(tmp_path, n=N, hw=10)  # input 3 * 10 * 10 = 300 elements
    r = run_c(c_binary, tmp_path, weights, tmp_path / "out", MBV2_FORWARD_DUMP=str(N),
              MBV2_ARM="bfp")
    assert r.returncode == 1
    assert "mbv2Build: the BFP wire of input_quant holds 300 elements" in r.stderr


# last2 on the 3-block mini-arch trains blocks 1 and 2, the last conv and the head:
#   block 1 (8 -> 16, expand 6, mid 48): expand 48*8+48 = 432, dw 48*9+48 = 480,
#                                         project 16*48+16 = 784            -> 1696
#   block 2 (16 -> 16, expand 6, mid 96): expand 96*16+96 = 1632, dw 96*9+96 = 960,
#                                          project 16*96+16 = 1552          -> 4144
#   last conv 16 -> 32: 32*16+32 = 544; head 32 -> 5: 32*5+5 = 165
#   total 1696 + 4144 + 544 + 165 = 6549
# full adds the first conv (8*27+8 = 224) and block 0 (dw 8*9+8 = 80, project 8*8+8 = 72): 6925.
def test_last2_builds_frozen_layers_without_grads(c_binary, mini):
    full, full_out = dump(c_binary, mini, "full", MBV2_SCHEME="full")
    last2, last2_out = dump(c_binary, mini, "last2", MBV2_SCHEME="last2")
    assert trainable_count(full_out) == 6925
    assert trainable_count(last2_out) == 6549
    np.testing.assert_array_equal(last2, full)  # the frozen layers loaded their weights too


def test_no_dropout_node_at_p0(c_binary, mini):
    _, p0 = dump(c_binary, mini, "p0", MBV2_DROPOUT="0")
    _, p01 = dump(c_binary, mini, "p01", MBV2_DROPOUT="0.1")
    assert "DROPOUT" not in [t for _, t in nodes(p0)]
    assert [n for n, _ in nodes(p01)] == expected_nodes(MINI, quant_input=False, dropout=True)
    assert [t for _, t in nodes(p01)].count("DROPOUT") == 1


ROUND_RE = re.compile(r"^round\s+(\S+)\s+out=(\S+)\s+fwd=(\S+)\s+dx=(\S+)\s+prop=(\S+)\s+"
                      r"wgrad=(\S+)\s+bgrad=(\S+)$", re.M)


def roundings(stdout: str) -> dict[str, dict[str, str]]:
    """Per node the rounding its build declares: out (activation wire), fwd (forwardMath), dx (dx
    wire), prop/wgrad/bgrad (backward maths); '-' where the slot is absent or a FLOAT32 wire."""
    keys = ("out", "fwd", "dx", "prop", "wgrad", "bgrad")
    return {m.group(1): dict(zip(keys, m.groups()[1:])) for m in ROUND_RE.finditer(stdout)}


# The quantized arms round their backward stochastically and their forward half away.
# OUT_WRITE rounds by the op's arithmetic, not the wire's own mode, so both must say SR; the head
# computes FLOAT32 but its prop slot still rounds its dx onto the arm's wire. Softmax is skipped
# under CrossEntropy and input_quant's dx is FLOAT32, so neither has a backward rounding to pin.
@pytest.mark.parametrize("arm", ["sym8", "asym8a", "bfp"])
def test_quantized_arms_round_backward_stochastically_and_forward_half_away(c_binary, mini, arm):
    _, stdout = dump(c_binary, mini, arm, MBV2_ARM=arm)
    r = roundings(stdout)
    assert list(r) == expected_nodes(MINI, quant_input=True, dropout=False)
    for name, slots in r.items():
        assert {slots["out"], slots["fwd"]} <= {"HA", "-"}, name
        if name in ("input_quant", "flatten", "softmax"):
            continue
        assert (slots["dx"], slots["prop"]) == ("SR", "SR"), name
        assert {slots["wgrad"], slots["bgrad"]} <= {"SR", "-"}, name
    assert r["first_conv"]["wgrad"] == "SR" and r["head"]["wgrad"] == "SR"
    _, with_dropout = dump(c_binary, mini, arm + "_p01", MBV2_ARM=arm, MBV2_DROPOUT="0.1")
    assert roundings(with_dropout)["dropout"]["dx"] == "SR"


def test_float32_arm_rounds_nothing_stochastically(c_binary, mini):
    _, stdout = dump(c_binary, mini, "f32", MBV2_ARM="float32")
    r = roundings(stdout)
    assert list(r) == expected_nodes(MINI, quant_input=False, dropout=False)
    assert "SR" not in {v for slots in r.values() for v in slots.values()}
