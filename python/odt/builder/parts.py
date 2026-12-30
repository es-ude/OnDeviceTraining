"""The part specs a program is assembled from. The factories record what the user
asked for, with every sequence argument turned into a tuple (a non-sequence fails
there with Python's TypeError); a stage refuses a string ``freeze``, which would
turn into one node name per letter. Every other check is ``Program``'s, when a
spec is handed over, where the program's keys are known for the error message."""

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
    test: str


@dataclass(frozen=True)
class StageSpec:
    epochs: int
    freeze: tuple[str, ...]

    def __post_init__(self) -> None:
        if isinstance(self.freeze, str):
            # tuple("conv1") would freeze the nodes 'c', 'o', ...
            raise TypeError(
                f"freeze takes a tuple of node names, not the string {self.freeze!r}"
            )
        object.__setattr__(self, "freeze", tuple(self.freeze))


@dataclass(frozen=True)
class FinetuneLoopSpec:
    stages: tuple[StageSpec, ...]
    train: str
    eval: str | None
    test: str


@dataclass(frozen=True)
class SymSpec:
    bits: int
    rounding: str

    @property
    def name(self) -> str:
        """The quant object's name: ``sym8``, ``sym8HalfEven`` for another rounding."""
        if self.rounding == kinds.SYM_DEFAULT_ROUNDING:
            return f"sym{self.bits}"
        words = str(self.rounding).lower().split("_")
        return f"sym{self.bits}" + "".join(w.capitalize() for w in words)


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


def sym(bits: int, rounding: str = kinds.SYM_DEFAULT_ROUNDING) -> SymSpec:
    """A layer's weight and bias stored as packed symmetric ``bits``-bit integers (one
    scale per tensor) and its forward run in SYM_INT32 arithmetic; its wires, its grads
    and its backward stay FLOAT32. ``rounding`` (HALF_AWAY or HALF_EVEN) encodes the
    weights once, when the program starts; the optimizer's write-back keeps its own
    (stochastic) rounding.
    That initial storage encode is not train_c_sym.c's SYM_ROUNDING, which sets the
    optimizer's write-back rounding."""
    return SymSpec(bits, rounding)


def epoch_loop(
    epochs: int, train: str, *, test: str, eval: str | None = None
) -> EpochLoopSpec:
    """One ``trainingRun`` over ``epochs``, evaluated on ``eval`` (if given) after each
    epoch; ``test`` is the split ``<p>Evaluate`` reports. Splits are ``DataHandle``
    references such as ``data.train``."""
    return EpochLoopSpec(epochs, train, eval, test)


def stage(epochs: int, freeze: tuple[str, ...] = ()) -> StageSpec:
    """One stage of a finetune loop: ``epochs`` over the model with the nodes named in
    ``freeze`` (node names such as ``"conv1"``) built frozen; a node frozen in the
    PyTorch model (no parameter requires grad) stays frozen in every stage."""
    return StageSpec(epochs, freeze)


def finetune_loop(
    stages: "list[StageSpec] | tuple[StageSpec, ...]",
    train: str,
    *,
    test: str,
    eval: str | None = None,
) -> FinetuneLoopSpec:
    """One ``trainingRun`` per stage, evaluated on ``eval`` (if given) after each epoch. Between
    two stages the C program rebuilds the model with the next stage's frozen nodes
    (freezing is a create-time flag) and carries every weight over in memory; each
    stage gets a new optimizer, the rng and the loaders run on. ``test`` is the split
    ``<p>Evaluate`` reports."""
    return FinetuneLoopSpec(tuple(stages), train, eval, test)
