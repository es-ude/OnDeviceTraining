"""The part specs a program is assembled from. The factories only record what the
user asked for; ``Program`` checks a spec when it is handed over, where the
program's keys are known for the error message."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from odt.ir import kinds

if TYPE_CHECKING:
    from .program import ModelHandle


@dataclass(frozen=True)
class LabelSpec:
    given: str  # what the caller's label arrays hold
    as_: str  # what the C trainer turns them into
    classes: int


@dataclass(frozen=True)
class DatasetSpec:
    item_shape: tuple[int, ...]
    labels: LabelSpec
    splits: tuple[str, ...]


@dataclass(frozen=True)
class CrossEntropySpec:
    model: "ModelHandle"
    backward_reduction: str


@dataclass(frozen=True)
class SgdSpec:
    model: "ModelHandle"
    lr: float
    momentum: float
    weight_decay: float


@dataclass(frozen=True)
class EpochLoopSpec:
    epochs: int
    train: str
    eval: str | None
    test: str | None


def class_index(classes: int) -> LabelSpec:
    """Labels given as one class index per item; the C trainer builds the one-hot
    rows cross-entropy needs."""
    return LabelSpec(given=kinds.CLASS_INDEX, as_=kinds.ONE_HOT, classes=classes)


def dataset(
    item_shape: tuple[int, ...],
    labels: LabelSpec,
    splits: tuple[str, ...] = ("train", "val", "test"),
) -> DatasetSpec:
    """The data the caller hands to the generated program: items of ``item_shape``
    (no batch dimension) in each named split."""
    return DatasetSpec(tuple(item_shape), labels, tuple(splits))


def cross_entropy(
    model: "ModelHandle", backward_reduction: str = "mean"
) -> CrossEntropySpec:
    """Cross-entropy on the model's logits. ``Program.loss`` appends the Softmax the
    C loss expects as the model's last node."""
    return CrossEntropySpec(model, backward_reduction)


def sgd(
    model: "ModelHandle",
    lr: float,
    momentum: float = 0.0,
    weight_decay: float = 0.0,
) -> SgdSpec:
    """SGD with momentum (0 = plain SGD) and FLOAT32 state and update math."""
    return SgdSpec(model, lr, momentum, weight_decay)


def epoch_loop(
    epochs: int, train: str, eval: str | None = None, test: str | None = None
) -> EpochLoopSpec:
    """One ``trainingRun`` over ``epochs``, evaluated on ``eval`` after each epoch;
    ``test`` is the split ``<p>Evaluate`` reports. Splits are ``DataHandle``
    references such as ``data.train``."""
    return EpochLoopSpec(epochs, train, eval, test)
