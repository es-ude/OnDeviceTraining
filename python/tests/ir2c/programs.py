"""The programs the ir2c tests generate: a tiny chain with fixed weights, whose C
is the golden, and the HAR recipe of examples/har_classifier/train_c.c."""

import sys
from pathlib import Path

import torch
from torch import nn

from odt import builder as b
from odt.ir import Ir

REPO_ROOT = Path(__file__).resolve().parents[3]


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
            self.conv.weight.copy_(torch.linspace(-1.0, 1.0, 18).reshape(3, 2, 3))
            self.conv.bias.copy_(torch.tensor([-0.5, 0.0, 0.5]))
            self.fc.weight.copy_(torch.linspace(-1.0, 1.0, 6).reshape(2, 3))
            self.fc.bias.copy_(torch.tensor([0.25, -0.25]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.flatten(self.pool(self.relu(self.conv(x)))))


def tiny_ir(
    module: nn.Module,
    weights: str = "keep",
    name: str = "tiny",
    item_shape: tuple[int, int] = (2, 4),
    eval_split: bool = True,
    test_split: bool = True,
    shuffle: bool = True,
    reduction: str = "mean",
) -> Ir:
    p = b.Program(name, seed=7)
    net = p.model("model", module, input_shape=item_shape)
    net.weights(weights)
    data = p.data(
        b.dataset(item_shape=item_shape, labels=b.class_index(2)), batch=2, shuffle=shuffle
    )
    p.loss(b.cross_entropy(net, backward_reduction=reduction))
    p.optimizer(b.sgd(net, lr=0.05, momentum=0.5))
    p.loop(
        b.epoch_loop(
            epochs=3,
            train=data.train,
            eval=data.val if eval_split else None,
            test=data.test if test_split else None,
        )
    )
    return p.finish()


def har_ir() -> Ir:
    """train_c.c's recipe: batch 64, SGD lr 0.01 momentum 0.9, 20 epochs, seed 42;
    ``init`` weights, so the C draws them from the same keys train_c.c does."""
    sys.path.insert(0, str(REPO_ROOT))
    from examples.har_classifier.train_pytorch import HarModel

    p = b.Program("har", seed=42)
    net = p.model("model", HarModel(), input_shape=(9, 128))
    net.weights("init")
    data = p.data(b.dataset(item_shape=(9, 128), labels=b.class_index(6)), batch=64)
    p.loss(b.cross_entropy(net))
    p.optimizer(b.sgd(net, lr=0.01, momentum=0.9))
    p.loop(b.epoch_loop(epochs=20, train=data.train, eval=data.val, test=data.test))
    return p.finish()
