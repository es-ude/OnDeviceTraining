"""The graph kinds of a program IR (a graph's kind is its ``type`` attribute).

Builders write these attributes and ``validate`` checks them, so the tables here
are the one place both sides read. Module graphs (``<p>/<model>/<module>``) carry
torch2ir's module types and are not listed: they are found through the model.
"""

import re

PROGRAM = "program"
MODULE = "module"
QUANT = "quant"
LOSS = "loss"
OPTIMIZER = "optimizer"
DATASET = "dataset"
LOOP = "loop"

REQUIRED: dict[str, frozenset[str]] = {
    PROGRAM: frozenset(
        {"name", "model", "loss", "optimizer", "data", "loop", "quant", "seed"}
    ),
    MODULE: frozenset({"order"}),
    QUANT: frozenset({"objects", "default"}),
    LOSS: frozenset({"fn", "backward_reduction", "model"}),
    OPTIMIZER: frozenset(
        {
            "algorithm",
            "model",
            "lr",
            "momentum",
            "weight_decay",
            "state_q",
            "update_math",
            "write_back_rounding",
        }
    ),
    DATASET: frozenset({"item_shape", "labels", "splits"}),
    # eval and test are optional: a builder stores no value instead of None
    LOOP: frozenset({"kind", "train"}),
}

# attribute -> kind of the graph its key string must name
REFERENCES: dict[str, dict[str, str]] = {
    PROGRAM: {
        "model": MODULE,
        "loss": LOSS,
        "optimizer": OPTIMIZER,
        "data": DATASET,
        "loop": LOOP,
        "quant": QUANT,
    },
    LOSS: {"model": MODULE},
    OPTIMIZER: {"model": MODULE},
}

# attributes holding a split reference "<p>/data:<split>"
SPLIT_REFERENCES: dict[str, tuple[str, ...]] = {
    LOOP: ("train", "eval", "test"),
}

CROSS_ENTROPY = "cross_entropy"
# the `origin` of the Softmax node the loss builder appends to the model
LOSS_ORIGIN = "loss"
# that node's name and its module graph's last key segment
LOSS_SOFTMAX = "loss_softmax"

# values of the part attributes the builders write and ir2c reads
EPOCH_LOOP = "epoch"  # loop.kind
SGD = "sgd"  # optimizer.algorithm
CLASS_INDEX = "class_index"  # dataset labels.given: one int class per item
ONE_HOT = "one_hot"  # dataset labels.as: the C side trains on one-hot rows
FLOAT32 = "FLOAT32"  # quant default, optimizer state_q and update_math
SR_HALF_AWAY = "SR_HALF_AWAY"  # the C optimizers' write-back rounding default

# C17 and C23 keywords; no C standard is pinned, and gcc 15 defaults to C23
C_KEYWORDS = frozenset(
    """
    auto break case char const continue default do double else enum extern float
    for goto if inline int long register restrict return short signed sizeof
    static struct switch typedef union unsigned void volatile while _Alignas
    _Alignof _Atomic _Bool _Complex _Generic _Imaginary _Noreturn _Static_assert
    _Thread_local alignas alignof bool constexpr false nullptr static_assert
    thread_local true typeof typeof_unqual _BitInt _Decimal32 _Decimal64
    _Decimal128
    """.split()
)

_C_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def c_name_problem(name: str) -> str | None:
    """Why ``name`` cannot prefix generated C symbols, or None when it can."""
    if not _C_IDENTIFIER.fullmatch(name):
        return f"{name!r} is not a C identifier"
    if name in C_KEYWORDS:
        return f"{name!r} is a C keyword"
    return None
