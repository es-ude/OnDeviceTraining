"""The BN-folded MobileNetV2 that the C program builds, as a PyTorch module, and its arch.txt file.

arch.txt (read by the C builder too), integers separated by single spaces, one line each:

    first 3 <first_out> 3 2          # in channels, out channels, kernel, stride of the first conv
    <k> <stride> <expand> <in> <out> <residual 0|1>     # one line per block, in model order
    last <in> <last_out>             # the 1x1 conv after the last block

There is no count line and no dropout line: the dropout probability is a run setting, and a
Dropout node exists only when it is > 0.

Node names (the C graph's, in node order): first_conv, first_relu6, then per block bNN_expand,
bNN_expand_relu6 (only when expand > 1), bNN_dw, bNN_dw_relu6, bNN_project, bNN_add (only when
residual), then last_conv, last_relu6, gap, flatten, dropout (only when p > 0), head, softmax.

Parameter files: pNN.weight.npy / pNN.bias.npy, float32, torch layout (conv [Cout, Cin/g, k, k],
Linear [out, in]), NN counted over the convs in node order and then the head.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

SCHEMES = ("full", "last2")


@dataclass(frozen=True)
class Block:
    k: int
    stride: int
    expand: int
    in_c: int
    out_c: int
    residual: bool


@dataclass(frozen=True)
class Arch:
    """Validated on construction, so every Arch (built, read or exported) is one C can build."""
    first_out: int
    blocks: tuple[Block, ...]
    last_out: int

    def __post_init__(self) -> None:
        if not self.blocks:
            raise ValueError("arch has no blocks")
        prev = self.first_out
        for i, b in enumerate(self.blocks):
            if min(b.k, b.stride, b.expand, b.in_c, b.out_c) < 1 or b.k % 2 == 0:
                raise ValueError(f"block {i}: needs positive sizes and an odd kernel, got {b}")
            if b.in_c != prev:
                raise ValueError(f"block {i}: in channels {b.in_c} != previous out channels {prev}")
            if b.residual and (b.stride != 1 or b.in_c != b.out_c):
                raise ValueError(f"block {i}: a residual needs stride 1 and in == out, got {b}")
            prev = b.out_c
        if self.last_out < 1:
            raise ValueError(f"last conv out must be > 0, got {self.last_out}")

    @property
    def num_convs(self) -> int:
        return 2 + sum(3 if b.expand > 1 else 2 for b in self.blocks)


def write_arch(arch: Arch, path: Path) -> None:
    lines = [f"first 3 {arch.first_out} 3 2"]
    lines += [f"{b.k} {b.stride} {b.expand} {b.in_c} {b.out_c} {int(b.residual)}" for b in arch.blocks]
    lines.append(f"last {arch.blocks[-1].out_c} {arch.last_out}")
    Path(path).write_text("\n".join(lines) + "\n")


def read_arch(path: Path) -> Arch:
    lines = Path(path).read_text().splitlines()

    def ints(n: int, fields: list[str], where: str) -> list[int]:
        if len(fields) != n or not all(f.isdigit() for f in fields):
            raise ValueError(f"{where}: expected {n} non-negative integers, got {' '.join(fields)!r}")
        return [int(f) for f in fields]

    if len(lines) < 3:
        raise ValueError(f"{path}: needs a first line, at least one block line and a last line")
    head = lines[0].split()
    if head[:1] != ["first"]:
        raise ValueError(f"{path}:1: expected 'first 3 <out> 3 2'")
    cin, first_out, k, stride = ints(4, head[1:], f"{path}:1")
    if (cin, k, stride) != (3, 3, 2):
        raise ValueError(f"{path}:1: the first conv must be 3 -> out, kernel 3, stride 2")
    blocks = []
    for n, line in enumerate(lines[1:-1], start=2):
        k, stride, expand, in_c, out_c, res = ints(6, line.split(), f"{path}:{n}")
        if res > 1:
            raise ValueError(f"{path}:{n}: residual must be 0 or 1")
        blocks.append(Block(k, stride, expand, in_c, out_c, bool(res)))
    tail = lines[-1].split()
    if tail[:1] != ["last"]:
        raise ValueError(f"{path}:{len(lines)}: expected 'last <in> <out>'")
    last_in, last_out = ints(2, tail[1:], f"{path}:{len(lines)}")
    if last_in != blocks[-1].out_c:
        raise ValueError(f"{path}:{len(lines)}: last conv in {last_in} != last block out")
    return Arch(first_out=first_out, blocks=tuple(blocks), last_out=last_out)


def _conv(cin: int, cout: int, k: int, stride: int = 1, groups: int = 1) -> nn.Conv2d:
    return nn.Conv2d(cin, cout, k, stride, padding=k // 2, groups=groups, bias=True)


class InvertedResidual(nn.Module):
    def __init__(self, b: Block):
        super().__init__()
        mid = b.in_c * b.expand
        self.residual = b.residual
        self.expand = _conv(b.in_c, mid, 1) if b.expand > 1 else None
        self.expand_relu6 = nn.ReLU6() if b.expand > 1 else None
        self.dw = _conv(mid, mid, b.k, b.stride, groups=mid)
        self.dw_relu6 = nn.ReLU6()
        self.project = _conv(mid, b.out_c, 1)

    def convs(self) -> list[nn.Module]:
        return [c for c in (self.expand, self.dw, self.project) if c is not None]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x if self.expand is None else self.expand_relu6(self.expand(x))
        h = self.project(self.dw_relu6(self.dw(h)))
        return h + x if self.residual else h


class MbV2(nn.Module):
    """Returns logits (the C graph's Softmax sits in the loss)."""

    def __init__(self, arch: Arch, classes: int, scheme: str = "full", dropout: float = 0.0):
        super().__init__()
        if scheme not in SCHEMES:
            raise ValueError(f"scheme must be one of {SCHEMES}, got {scheme!r}")
        if scheme == "last2" and len(arch.blocks) < 2:
            raise ValueError("scheme last2 needs at least 2 blocks")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")
        self.arch = arch
        self.first = _conv(3, arch.first_out, 3, 2)
        self.first_relu6 = nn.ReLU6()
        self.blocks = nn.ModuleList(InvertedResidual(b) for b in arch.blocks)
        self.last = _conv(arch.blocks[-1].out_c, arch.last_out, 1)
        self.last_relu6 = nn.ReLU6()
        self.dropout = nn.Dropout(dropout) if dropout > 0 else None
        self.head = nn.Linear(arch.last_out, classes)
        if scheme == "last2":
            for conv in [self.first] + [c for b in self.blocks[:-2] for c in b.convs()]:
                conv.requires_grad_(False)

    def param_layers(self) -> list[nn.Module]:
        """The convs in node order, then the head: index i is file pNN."""
        return [self.first] + [c for b in self.blocks for c in b.convs()] + [self.last, self.head]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.first_relu6(self.first(x))
        for b in self.blocks:
            h = b(h)
        h = self.last_relu6(self.last(h)).mean(dim=(2, 3))
        if self.dropout is not None:
            h = self.dropout(h)
        return self.head(h)


def _load_npy(path: Path, shape: torch.Size) -> torch.Tensor:
    a = np.load(path, allow_pickle=False)
    if a.dtype != np.float32 or a.shape != tuple(shape):
        raise ValueError(f"{path}: expected float32 {tuple(shape)}, got {a.dtype} {a.shape}")
    return torch.from_numpy(a)


def load_params(model: MbV2, weight_dir: Path, head_dir: Path) -> None:
    """Fill every layer from the exported files: the convs from weight_dir, the head from head_dir."""
    layers = model.param_layers()
    with torch.no_grad():
        for i, layer in enumerate(layers):
            d = Path(head_dir if i == len(layers) - 1 else weight_dir)
            layer.weight.copy_(_load_npy(d / f"p{i:02d}.weight.npy", layer.weight.shape))
            layer.bias.copy_(_load_npy(d / f"p{i:02d}.bias.npy", layer.bias.shape))
