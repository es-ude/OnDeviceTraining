"""train_c_mbv2's MBV2_SMOKE mode on the mini-arch, and the stack-saturation rule every memory run
applies to the peak it measured."""
import math
import re

import pytest

from tests.fixtures_mbv2 import (  # noqa: F401  (c_binary is a fixture)
    MINI,
    c_binary,
    run_c,
    write_data,
    write_train,
    write_weights,
)

from examples.mbv2_finetune.mem_check import stack_saturated  # noqa: E402  (path set above)
from examples.mbv2_finetune.mbv2_twin import Arch, Block  # noqa: E402

SMOKE_RE = re.compile(r"^SMOKE (.*)$", re.M)


def smoke_fields(stdout: str) -> dict[str, float]:
    line = SMOKE_RE.search(stdout)
    assert line is not None, stdout
    return {k: float(v) for k, v in (f.split("=") for f in line.group(1).split())}


def test_stack_saturated_at_90_percent():
    assert not stack_saturated(899, 1000)
    assert stack_saturated(900, 1000)
    assert stack_saturated(1000, 1000)
    # 256 MiB: 90 % is 241591910.4 bytes, so the first saturated whole byte count is ...911.
    region = 256 << 20
    assert not stack_saturated(241591910, region)
    assert stack_saturated(241591911, region)


# One training call on train sample 0 inside a 1-epoch trainingRun, with the training arena
# alive; the epoch callback then runs evaluationEpochWithMetrics (NULL call: inference builds its
# own heap eval scheduler) over the same 16 test samples trainingRun's own eval just scored
# through the shared arena. Both see the same weights and draw nothing (HALF_AWAY wires), so
# the two evals must agree exactly.
@pytest.mark.parametrize("scheme", ["full", "last2"])
@pytest.mark.parametrize("arm", ["float32", "sym8", "asym8a", "bfp"])
def test_smoke_runs_every_arm_on_mini_arch(c_binary, tmp_path, arm, scheme):
    weights = write_weights(tmp_path / "weights")
    write_data(tmp_path, n=16)
    write_train(tmp_path, n=4)
    r = run_c(c_binary, tmp_path, weights, tmp_path / "out", MBV2_SMOKE="1", MBV2_ARM=arm,
              MBV2_SCHEME=scheme, MBV2_LR="0.01")
    assert r.returncode == 0, r.stderr
    s = smoke_fields(r.stdout)
    print(arm, scheme, s)
    assert math.isfinite(s["train_loss"])
    assert math.isfinite(s["eval_loss"])
    assert s["eval_rows"] == 16  # the callback's evaluator really scored them
    assert (s["eval_loss"], s["eval_acc"]) == (s["monitor_loss"], s["monitor_acc"])
    # The step really trained: one optimizer update, some trainable tensor changed, and no frozen
    # one did. The trainable tensors are 2 per layer: full trains all 11 conv/linear layers of
    # the mini-arch; last2 trains blocks 1-2 (3 convs each), the last conv and the head (8).
    assert s["updates"] == 1
    assert s["trainable_tensors"] == {"full": 22, "last2": 16}[scheme]
    assert s["params_changed"] > 0
    assert s["frozen_changed"] == 0
    assert s["arena_b"] > 0
    assert s["scratch_b"] > 0  # kernel temporaries live beside the arena, not in it
    assert s["stack_region_b"] == 256 << 20
    assert 0 < s["stack_peak_b"]
    assert not stack_saturated(int(s["stack_peak_b"]), int(s["stack_region_b"]))


# A single quantization group must take the library's per-tensor form {1, 0}: a conv with one
# output channel has one weight group, and a 16-value wire one BFP group.
SINGLE_GROUP_ARCHS = {
    "conv_with_one_output_channel": Arch(
        first_out=1,
        blocks=(
            Block(k=3, stride=1, expand=1, in_c=1, out_c=8, residual=False),
            Block(k=3, stride=2, expand=6, in_c=8, out_c=16, residual=False),
        ),
        last_out=32,
    ),
    "wire_of_one_bfp_group": Arch(first_out=8, blocks=MINI.blocks, last_out=16),
}


@pytest.mark.parametrize("arch", SINGLE_GROUP_ARCHS, ids=str)
@pytest.mark.parametrize("arm", ["sym8", "asym8a", "bfp"])
def test_smoke_trains_a_single_quantization_group(c_binary, tmp_path, arm, arch):
    weights = write_weights(tmp_path / "weights", arch=SINGLE_GROUP_ARCHS[arch])
    write_data(tmp_path, n=16)
    write_train(tmp_path, n=4)
    r = run_c(c_binary, tmp_path, weights, tmp_path / "out", MBV2_SMOKE="1", MBV2_ARM=arm,
              MBV2_SCHEME="full", MBV2_LR="0.01")
    assert r.returncode == 0, r.stderr
    s = smoke_fields(r.stdout)
    assert math.isfinite(s["train_loss"])
    assert s["params_changed"] > 0
