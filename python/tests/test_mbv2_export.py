"""The MobileNetV2 zoo exporter (BN fold, C parameter order) and the PyTorch twin's shape."""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402

from examples.mbv2_finetune.export_weights import fold_bn, write_layer, zoo_param_order  # noqa: E402
from examples.mbv2_finetune.mbv2_twin import Arch, Block, MbV2, read_arch, write_arch  # noqa: E402

MINI = Arch(
    first_out=8,
    blocks=(
        Block(k=3, stride=1, expand=1, in_c=8, out_c=8, residual=True),
        Block(k=3, stride=2, expand=6, in_c=8, out_c=16, residual=False),
        Block(k=3, stride=1, expand=6, in_c=16, out_c=16, residual=True),
    ),
    last_out=32,
)


def _rel(a: np.ndarray, ref: np.ndarray) -> float:
    return float(np.max(np.abs(a - ref)) / np.max(np.abs(ref)))


def test_fold_bn_matches_conv_then_bn_in_eval(tmp_path):
    rng = np.random.default_rng(0)
    w = rng.standard_normal((6, 3, 3, 3))
    gamma = rng.uniform(0.5, 2.0, 6)
    beta = rng.standard_normal(6)
    mean = rng.standard_normal(6)
    var = rng.uniform(0.01, 0.1, 6)
    eps = 1e-3
    x = torch.from_numpy(rng.standard_normal((2, 3, 9, 9)))
    t = torch.from_numpy
    ref = F.batch_norm(F.conv2d(x, t(w), padding=1), t(mean), t(var), t(gamma), t(beta),
                       training=False, eps=eps).numpy()

    wf, bf = fold_bn(w, gamma, beta, mean, var, eps)
    assert wf.dtype == np.float64 and bf.dtype == np.float64
    folded = F.conv2d(x, t(wf), t(bf), padding=1).numpy()
    np.testing.assert_allclose(folded, ref, rtol=1e-12, atol=1e-12)

    write_layer(tmp_path, 0, wf, bf)
    w32 = np.load(tmp_path / "p00.weight.npy")
    b32 = np.load(tmp_path / "p00.bias.npy")
    assert w32.dtype == np.float32 and w32.shape == (6, 3, 3, 3) and b32.shape == (6,)
    from_file = F.conv2d(x, t(w32.astype(np.float64)), t(b32.astype(np.float64)), padding=1).numpy()
    assert _rel(from_file, ref) <= 1e-6


def _zoo_keys(arch: Arch) -> list[str]:
    """A state_dict key list as the mcunet zoo checkpoint names it."""
    bn = ("weight", "bias", "running_mean", "running_var", "num_batches_tracked")

    def conv(prefix: str) -> list[str]:
        return [f"{prefix}.conv.weight"] + [f"{prefix}.bn.{s}" for s in bn]

    keys = conv("first_conv")
    for i, b in enumerate(arch.blocks):
        mb = f"blocks.{i}.mobile_inverted_conv"
        if b.expand != 1:
            keys += conv(f"{mb}.inverted_bottleneck")
        keys += conv(f"{mb}.depth_conv") + conv(f"{mb}.point_linear")
    return keys + conv("feature_mix_layer") + ["classifier.linear.weight", "classifier.linear.bias"]


def test_export_order_matches_zoo_keys():
    order = zoo_param_order(_zoo_keys(MINI), MINI)
    mb = "blocks.{}.mobile_inverted_conv.{}"
    expected_prefixes = [
        "first_conv",
        mb.format(0, "depth_conv"), mb.format(0, "point_linear"),
        mb.format(1, "inverted_bottleneck"), mb.format(1, "depth_conv"), mb.format(1, "point_linear"),
        mb.format(2, "inverted_bottleneck"), mb.format(2, "depth_conv"), mb.format(2, "point_linear"),
        "feature_mix_layer",
    ]
    expected = [(f"{p}.conv.weight", f"{p}.bn") for p in expected_prefixes]
    expected.append(("classifier.linear.weight", None))
    assert order == expected
    convs_of_mini = 1 + 2 + 3 + 3 + 1
    assert len(order) == convs_of_mini + 1

    # a checkpoint whose block 0 has an expand conv the arch does not know is refused, not skipped
    keys = _zoo_keys(MINI) + ["blocks.0.mobile_inverted_conv.inverted_bottleneck.conv.weight"]
    with pytest.raises(ValueError, match="inverted_bottleneck"):
        zoo_param_order(keys, MINI)


def test_arch_roundtrip(tmp_path):
    path = tmp_path / "arch.txt"
    write_arch(MINI, path)
    assert read_arch(path) == MINI

    with pytest.raises(ValueError, match="block 1"):
        Arch(first_out=8, blocks=(MINI.blocks[0], Block(3, 2, 6, 8, 8, residual=True)), last_out=32)
    with pytest.raises(ValueError, match="last conv"):
        Arch(first_out=8, blocks=MINI.blocks, last_out=0)
    lines = path.read_text().splitlines()
    lines[2] = "3 1 6 8 16 1"  # block 1: residual across 8 -> 16 channels
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="block 1"):
        read_arch(path)


def _conv_requires_grad(conv: nn.Module) -> set[bool]:
    return {p.requires_grad for p in conv.parameters()}


def test_mbv2_twin_last2_trains_only_the_last_two_blocks():
    blocks = MINI.blocks + (Block(3, 1, 6, 16, 16, residual=True),)
    model = MbV2(Arch(first_out=8, blocks=blocks, last_out=32), classes=5, scheme="last2")
    frozen = [model.first] + [c for b in model.blocks[:2] for c in (b.expand, b.dw, b.project) if c is not None]
    trained = [c for b in model.blocks[2:] for c in (b.expand, b.dw, b.project)] + [model.last, model.head]
    assert all(_conv_requires_grad(c) == {False} for c in frozen)
    assert all(_conv_requires_grad(c) == {True} for c in trained)


def test_twin_has_no_dropout_module_at_p0():
    def dropouts(p: float) -> int:
        return sum(isinstance(m, nn.Dropout) for m in MbV2(MINI, classes=5, dropout=p).modules())

    assert dropouts(0.0) == 0
    assert dropouts(0.1) == 1
