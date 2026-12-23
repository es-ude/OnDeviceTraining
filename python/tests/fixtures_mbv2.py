"""Shared fixtures for the MobileNetV2 fine-tuning tests: the mini-arch, random folded weights in
the exporter's layout, random uint8 data in the data pipeline's layout, and the C binary.

Every test that runs train_c_mbv2 takes the `c_binary` fixture, or `mem_binary` (the ODT_MEM_PROFILE
build) for the memory report. A missing binary skips the test, unless ODT_MBV2_REQUIRE_BINARY=1 is
set, as it should be wherever the examples are built: then it fails. The GitHub python-test job builds
no examples, so there these tests skip.
"""
from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from examples.mbv2_finetune.export_weights import write_layer  # noqa: E402
from examples.mbv2_finetune.mbv2_twin import Arch, Block, MbV2, load_params, write_arch  # noqa: E402

MINI = Arch(
    first_out=8,
    blocks=(
        Block(k=3, stride=1, expand=1, in_c=8, out_c=8, residual=True),
        Block(k=3, stride=2, expand=6, in_c=8, out_c=16, residual=False),
        Block(k=3, stride=1, expand=6, in_c=16, out_c=16, residual=True),
    ),
    last_out=32,
)
MINI_CLASSES = 5
MINI_HW = 16

# The input normalisation both loaders apply (mcunet's float eval: inputs in [-1, 1]).
MEAN = (0.5, 0.5, 0.5)
STD = (0.5, 0.5, 0.5)

BINARY_DEFAULT = REPO_ROOT / "build" / "examples" / "examples" / "mbv2_finetune" / "train_c_mbv2"
MEM_PRESET = "examples_release_memprofile"
MEM_BINARY_DEFAULT = (REPO_ROOT / "build" / MEM_PRESET / "examples" / "mbv2_finetune"
                      / "train_c_mbv2")


def normalize(x: np.ndarray) -> np.ndarray:
    """((x / 255) - mean) / std in float32, in that order: C's npyNormalizeChannels."""
    x = x.astype(np.float32) / np.float32(255.0)
    mean = np.asarray(MEAN, dtype=np.float32).reshape(1, 3, 1, 1)
    std = np.asarray(STD, dtype=np.float32).reshape(1, 3, 1, 1)
    return (x - mean) / std


def write_weights(out: Path, arch: Arch = MINI, classes: int = MINI_CLASSES, seed: int = 0) -> Path:
    """arch.txt, backbone/pNN and head_seed<seed>/pMM as the exporter writes them. Weights are
    He-normal (std sqrt(2 / fan_in)), biases N(0, 0.1), under manual_seed(seed): like the folded
    zoo weights they keep the activation scale through the blocks (torch's default init shrinks
    it, and the logits then barely depend on the input), and some pre-activations pass 6."""
    torch.manual_seed(seed)
    model = MbV2(arch, classes)
    layers = model.param_layers()
    with torch.no_grad():
        for layer in layers:
            layer.weight.normal_(0.0, math.sqrt(2.0 / layer.weight[0].numel()))
            layer.bias.normal_(0.0, 0.1)
        # The pooled features are all >= 0 with a common mean; zero-sum head rows drop that
        # common part, so the predicted class depends on the image.
        layers[-1].weight -= layers[-1].weight.mean(dim=1, keepdim=True)
    out.mkdir(parents=True, exist_ok=True)
    write_arch(arch, out / "arch.txt")
    for i, layer in enumerate(layers):
        d = out / (f"head_seed{seed}" if i == len(layers) - 1 else "backbone")
        write_layer(d, i, layer.weight.detach().numpy(), layer.bias.detach().numpy())
    return out


def write_constant_head(weights: Path, logits: list[float], seed: int = 0) -> None:
    """Replaces the exported head by one that gives every image these logits."""
    for path in (weights / f"head_seed{seed}").glob("*.npy"):
        old = np.load(path)
        np.save(path, np.zeros_like(old) if path.name.endswith(".weight.npy")
                else np.array(logits, dtype=np.float32))


def write_data(root: Path, dataset: str = "flowers", n: int = 16, hw: int = MINI_HW,
               classes: int = MINI_CLASSES, seed: int = 0) -> np.ndarray:
    """root/data/<dataset>/test.npy (uint8 [n, 3, hw, hw]) and test_y.npy (float32 one-hot);
    returns the images. Each image is a random level per channel plus pixel noise, so images
    differ in more than their noise (white noise alone averages out in the global pool)."""
    rng = np.random.default_rng(seed)
    level = rng.uniform(0.0, 255.0, size=(n, 3, 1, 1))
    x = np.clip(level + rng.normal(0.0, 24.0, size=(n, 3, hw, hw)), 0, 255).astype(np.uint8)
    y = np.eye(classes, dtype=np.float32)[rng.integers(0, classes, size=n)]
    d = root / "data" / dataset
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "test.npy", x)
    np.save(d / "test_y.npy", y)
    return x


def write_train(root: Path, dataset: str = "flowers", n: int = 4, hw: int = MINI_HW,
                classes: int = MINI_CLASSES, seed: int = 0, epoch: int = 0) -> None:
    """root/data/<dataset>/train_s<seed>_e<epoch:02d>.npy (uint8 [n, 3, hw, hw]) and its _y.npy
    (float32 one-hot), the layout prepare_data.py writes; images as write_data's."""
    rng = np.random.default_rng(1000 + seed * 100 + epoch)
    level = rng.uniform(0.0, 255.0, size=(n, 3, 1, 1))
    x = np.clip(level + rng.normal(0.0, 24.0, size=(n, 3, hw, hw)), 0, 255).astype(np.uint8)
    y = np.eye(classes, dtype=np.float32)[rng.integers(0, classes, size=n)]
    d = root / "data" / dataset
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / f"train_s{seed}_e{epoch:02d}.npy", x)
    np.save(d / f"train_s{seed}_e{epoch:02d}_y.npy", y)


def twin_logits(weights: Path, x: np.ndarray, classes: int = MINI_CLASSES, seed: int = 0,
                arch: Arch = MINI) -> np.ndarray:
    model = MbV2(arch, classes).eval()
    load_params(model, weights / "backbone", weights / f"head_seed{seed}")
    with torch.no_grad():
        return model(torch.from_numpy(normalize(x))).numpy()


def rel(a: np.ndarray, ref: np.ndarray) -> float:
    """max|a - ref| / max|ref| over the whole tensor."""
    return float(np.max(np.abs(a - ref)) / np.max(np.abs(ref)))


def _binary(variable: str, default: Path, preset: str) -> Path:
    path = Path(os.environ.get(variable, default))
    if not path.is_file():
        msg = f"{path} not built (cmake --build --preset {preset} --target train_c_mbv2)"
        if os.environ.get("ODT_MBV2_REQUIRE_BINARY") == "1":
            pytest.fail(msg)
        pytest.skip(msg)
    return path


@pytest.fixture
def c_binary() -> Path:
    return _binary("ODT_MBV2_BINARY", BINARY_DEFAULT, "examples")


@pytest.fixture
def mem_binary() -> Path:
    """The ODT_MEM_PROFILE build, the only one whose heap counters count."""
    return _binary("ODT_MBV2_MEM_BINARY", MEM_BINARY_DEFAULT, MEM_PRESET)


def run_c(binary: Path, root: Path, weights: Path, out: Path, **env: str) -> subprocess.CompletedProcess:
    """train_c_mbv2 on <root>/data/flowers with the weights in `weights`; env adds or overrides
    MBV2_* variables (values as strings)."""
    full = {k: v for k, v in os.environ.items() if not k.startswith("MBV2_")}
    full.update(MBV2_ROOT=str(root), MBV2_DATA="flowers", MBV2_WEIGHTS=str(weights),
                MBV2_OUT=str(out))
    full.update(env)
    return subprocess.run([str(binary)], env=full, capture_output=True, text=True, timeout=600)
