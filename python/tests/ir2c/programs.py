"""The programs the ir2c tests generate: a tiny chain and a tiny residual net with
fixed weights and a tiny two-stage finetune, whose C are the goldens, and the HAR
recipes of examples/har_classifier/train_c.c, train_c_residual.c and
train_c_finetune.c, and their SYM variations."""

import sys
from pathlib import Path

import torch
from torch import nn

from odt import builder as b
from odt.ir import Ir

REPO_ROOT = Path(__file__).resolve().parents[3]


def _grid(n: int, offset: int, denominator: int) -> torch.Tensor:
    """(k - offset) / denominator for k < n: fixture weights exact in float32, so the goldens'
    bytes do not depend on how a platform computes them (torch.linspace's may fuse)."""
    return (torch.arange(n, dtype=torch.float32) - offset) / denominator


class Tiny(nn.Module):
    """Every HAR layer kind but MaxPool, with fixed weights so the golden does not
    depend on torch's init."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv1d(2, 3, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.AvgPool1d(4)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(3, 2)
        with torch.no_grad():
            self.conv.weight.copy_(_grid(18, 9, 8).reshape(3, 2, 3))
            self.conv.bias.copy_(torch.tensor([-0.5, 0.0, 0.5]))
            self.fc.weight.copy_(_grid(6, 3, 4).reshape(2, 3))
            self.fc.bias.copy_(torch.tensor([0.25, -0.25]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.flatten(self.pool(self.relu(self.conv(x)))))


class TinyResidual(nn.Module):
    """One skip around conv2, as in HarResidualModel, with fixed weights."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(2, 3, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv1d(3, 3, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool = nn.AvgPool1d(4)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(3, 2)
        with torch.no_grad():
            self.conv1.weight.copy_(_grid(18, 9, 8).reshape(3, 2, 3))
            self.conv1.bias.copy_(torch.tensor([-0.5, 0.0, 0.5]))
            self.conv2.weight.copy_(_grid(27, 13, 16).flip(0).reshape(3, 3, 3))
            self.conv2.bias.copy_(torch.tensor([0.25, 0.0, -0.25]))
            self.fc.weight.copy_(_grid(6, 3, 4).reshape(2, 3))
            self.fc.bias.copy_(torch.tensor([0.25, -0.25]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu1(self.conv1(x))
        x = self.relu2(x + self.conv2(x))
        return self.fc(self.flatten(self.pool(x)))


def tiny_ir(
    module: nn.Module,
    weights: str = "keep",
    name: str = "tiny",
    item_shape: tuple[int, int] = (2, 4),
    eval_split: bool = True,
    test_split: bool = True,
    shuffle: bool = True,
    reduction: str = "mean",
    stages: tuple | None = None,
    quantize: dict | None = None,
) -> Ir:
    """A tiny program with an epoch loop, or a finetune loop over ``stages``."""
    p = b.Program(name, seed=7)
    net = p.model("model", module, input_shape=item_shape)
    net.weights(weights)
    if quantize is not None:
        net.quantize(quantize)
    data = p.data(
        b.dataset(item_shape=item_shape, labels=b.class_index(2)), batch=2, shuffle=shuffle
    )
    p.loss(b.cross_entropy(net, backward_reduction=reduction))
    p.optimizer(b.sgd(net, lr=0.05, momentum=0.5))
    splits = {
        "train": data.train,
        "eval": data.val if eval_split else None,
        "test": data.test if test_split else None,
    }
    if stages is None:
        p.loop(b.epoch_loop(epochs=3, **splits))
    else:
        p.loop(b.finetune_loop(stages=stages, **splits))
    return p.finish()


def tiny_ft_ir(module: nn.Module | None = None, name: str = "tinyFt") -> Ir:
    """train_c_finetune.c's two stages on a tiny model: all of it, then the head alone."""
    return tiny_ir(
        module or Tiny(),
        name=name,
        stages=(b.stage(epochs=2), b.stage(epochs=1, freeze=("conv",))),
    )


def tiny_sym_ir() -> Ir:
    """The tiny chain with its conv stored as packed SYM 8 and run SYM_INT32 forward, from
    kept weights: the C loads them as FLOAT32, then requantizes."""
    return tiny_ir(Tiny(), name="tinySym", quantize={"conv": b.sym(8)})


def _har_recipe(name: str, module: nn.Module, quantize: dict | None = None) -> Ir:
    p = b.Program(name, seed=42)
    net = p.model("model", module, input_shape=(9, 128))
    net.weights("init")
    if quantize is not None:
        net.quantize(quantize)
    data = p.data(b.dataset(item_shape=(9, 128), labels=b.class_index(6)), batch=64)
    p.loss(b.cross_entropy(net))
    p.optimizer(b.sgd(net, lr=0.01, momentum=0.9))
    p.loop(b.epoch_loop(epochs=20, train=data.train, eval=data.val, test=data.test))
    return p.finish()


def har_ir() -> Ir:
    """train_c.c's recipe: batch 64, SGD lr 0.01 momentum 0.9, 20 epochs, seed 42;
    ``init`` weights, so the C draws them from the same keys train_c.c does."""
    sys.path.insert(0, str(REPO_ROOT))
    from examples.har_classifier.train_pytorch import HarModel

    return _har_recipe("har", HarModel())


def har_sym_ir() -> Ir:
    """train_c.c's recipe with conv2 at SYM 8 (spec 9, acceptance 5)."""
    sys.path.insert(0, str(REPO_ROOT))
    from examples.har_classifier.train_pytorch import HarModel

    return _har_recipe("harSym", HarModel(), quantize={"conv2": b.sym(8)})


def har_ft_ir() -> Ir:
    """train_c_finetune.c's recipe: train_c.c's model, data and SGD without the per-epoch
    reshuffle, 20 epochs of the whole model, then 20 with conv1..conv3 frozen."""
    sys.path.insert(0, str(REPO_ROOT))
    from examples.har_classifier.train_pytorch import HarModel

    p = b.Program("harFt", seed=42)
    net = p.model("model", HarModel(), input_shape=(9, 128))
    net.weights("init")
    data = p.data(b.dataset(item_shape=(9, 128), labels=b.class_index(6)), batch=64,
                  reshuffle_per_epoch=False)
    p.loss(b.cross_entropy(net))
    p.optimizer(b.sgd(net, lr=0.01, momentum=0.9))
    stages = (b.stage(epochs=20), b.stage(epochs=20, freeze=("conv1", "conv2", "conv3")))
    p.loop(b.finetune_loop(stages, train=data.train, eval=data.val, test=data.test))
    return p.finish()


def har_res_ir() -> Ir:
    """The same recipe over HarResidualModel, the model of train_c_residual.c."""
    sys.path.insert(0, str(REPO_ROOT))
    from examples.har_classifier.train_pytorch_residual import HarResidualModel

    return _har_recipe("harRes", HarResidualModel())
