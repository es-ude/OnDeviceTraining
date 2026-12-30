"""The graph kinds of a program IR (a graph's kind is its ``type`` attribute).

Builders write these attributes and ``validate`` checks them, so the tables here
are the one place both sides read. Module graphs (``<p>/<model>/<module>``) carry
torch2ir's module types and are found through the model; ``MODULE_ATTRIBUTES`` lists
the attributes of the types that have C.
"""

import math
import struct
from collections.abc import Callable

# the C-name rules live with their tables in cnames; callers ask here, with the value rules
from .cnames import c_name_problem, program_name_problem  # noqa: F401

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
    # eval is optional: a builder stores no value instead of None
    LOOP: frozenset({"kind", "train", "test", "stop_on_non_finite_loss"}),
}

# what a part's nested values and kind-specific options need; validate checks them
# so a reader of a validated IR never meets a missing value
LABELS_REQUIRED = frozenset({"given", "as", "classes"})
SPLIT_REQUIRED = frozenset({"batch", "shuffle", "reshuffle_per_epoch", "drop_last"})
INIT_REQUIRED = frozenset({"source", "key_index"})
INIT_SOURCES = ("keep", "init")
REDUCTIONS = ("mean", "sum")  # loss backward_reduction: reduction_t MEAN, SUM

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
FINETUNE_LOOP = "finetune"  # loop.kind
SGD = "sgd"  # optimizer.algorithm
CLASS_INDEX = "class_index"  # dataset labels.given: one int class per item
ONE_HOT = "one_hot"  # dataset labels.as: the C side trains on one-hot rows
FLOAT32 = "FLOAT32"  # quant default, optimizer state_q and update_math
SR_HALF_AWAY = "SR_HALF_AWAY"  # the C optimizers' write-back rounding default

# the quant part's objects and a module's quant annotation: an object is a storage format
# the annotations name; v1 has packed symmetric (SYM) objects only
GEMM_TYPES = ("conv1d", "linear")  # the module types a quant annotation may sit on
SYM = "SYM"  # quant object kind
QUANT_OBJECT_REQUIRED = frozenset({"kind"})
QUANT_KIND_REQUIRED: dict[str, frozenset[str]] = {SYM: frozenset({"bits", "rounding"})}
# SYM needs 2 bits for a grid (qMax = 2^(bits-1) - 1); its one forward, SYM_INT32, caps the
# operand at 12 bits (an int32 accumulator)
SYM_BITS = (2, 12)
# the object's rounding requantizes the parameters at Init, where no rng stream exists, so a
# stochastic mode would stop the program; the optimizer's write-back rounding is its own
SYM_ROUNDINGS = ("HALF_AWAY", "HALF_EVEN")
SYM_DEFAULT_ROUNDING = "HALF_AWAY"  # b.sym's default; its object name carries no suffix
# a module's quant: its forward arithmetic, the objects its weight (and bias, when it has
# one) are stored in, and the storage of its wires and parameter grads
NODE_QUANT_REQUIRED = frozenset({"forward_math", "weight", "wires", "grads"})
SYM_INT32 = "SYM_INT32"  # quant forward_math: the SYM_INT32 arithmetic
F32 = "f32"  # quant wires and grads: FLOAT32 storage

# a loop kind's options
LOOP_KIND_REQUIRED: dict[str, frozenset[str]] = {
    EPOCH_LOOP: frozenset({"epochs"}),
    FINETUNE_LOOP: frozenset({"stages"}),
}
# one stage of a finetune loop: its epochs and the model nodes it trains frozen
STAGE_REQUIRED = frozenset({"epochs", "freeze"})

# a model node's training block: the shape it writes (batch dimension first), and for a
# layer node the buffers it reads (0 the input, j + 1 the output of order[j]) and whether
# its parameters train; a function node also names its function (odt_type, e.g. ADD)
INPUT_TRAINING_REQUIRED = frozenset({"out_shape"})
LAYER_TRAINING_REQUIRED = frozenset({"out_shape", "inputs", "frozen"})
FUNCTION_TRAINING_REQUIRED = LAYER_TRAINING_REQUIRED | {"odt_type"}


# --- values ------------------------------------------------------------------------
# What a value must be for the C type it becomes. validate checks every value with these,
# and the builders refuse with the same predicates as early as they can. A bool is no
# number here: JSON keeps them apart, and C would read True as 1.

UINT16_MAX = 2**16 - 1
SIZE_MAX = 2**32 - 1  # size_t on a 32-bit MCU, the narrowest target
UINT64_MAX = 2**64 - 1


def is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def float32(value: object) -> float | None:
    """``value`` as the C float it becomes, or None for a non-number and for a value
    float32 cannot hold finitely (1e39 overflows; 1e-50 is a finite 0)."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    try:
        rounded = struct.unpack("f", struct.pack("f", float(value)))[0]
    except OverflowError:  # an int beyond float64, or a float beyond float32
        return None
    return rounded if math.isfinite(rounded) else None


def int_problem(what: str, value: object, low: int, high: int) -> str | None:
    if is_int(value) and low <= value <= high:
        return None
    return f"{what} {value!r} is not an int in [{low}, {high}]"


def bool_problem(what: str, value: object) -> str | None:
    return None if isinstance(value, bool) else f"{what} {value!r} is not a bool"


def name_problem(what: str, value: object) -> str | None:
    return None if isinstance(value, str) and value else f"{what} {value!r} is not a name"


def shape_problem(what: str, value: object) -> str | None:
    """A non-empty list (a tuple once loaded) of extents, each a size_t > 0."""
    if isinstance(value, tuple) and value and all(
        is_int(d) and 1 <= d <= SIZE_MAX for d in value
    ):
        return None
    return f"{what} {value!r} is not a non-empty list of ints in [1, {SIZE_MAX}]"


def _float32_above(low: float, sign: str) -> Callable[[str, object], str | None]:
    def problem(what: str, value: object) -> str | None:
        x = float32(value)
        if x is not None and (x > low if sign == ">" else x >= low):
            return None
        return f"{what} {value!r} is not a finite float32 {sign} {low:g}"

    return problem


def _sizes(low: int) -> Callable[[str, object], str | None]:
    return lambda what, value: int_problem(what, value, low, SIZE_MAX)


def _size1(low: int) -> Callable[[str, object], str | None]:
    """torch2ir stores some 1d sizes as plain ints and others as 1-tuples."""

    def problem(what: str, value: object) -> str | None:
        inner = value[0] if isinstance(value, tuple) and len(value) == 1 else value
        if is_int(inner) and low <= inner <= SIZE_MAX:
            return None
        return f"{what} {value!r} is not an int, or a list of one int, in [{low}, {SIZE_MAX}]"

    return problem


def _any_int(what: str, value: object) -> str | None:
    return None if is_int(value) else f"{what} {value!r} is not an int"


def _one_of(options: tuple[str, ...]) -> Callable[[str, object], str | None]:
    return lambda what, value: (
        None if value in options else f"{what} {value!r} is not one of {', '.join(options)}"
    )


def _conv_padding(what: str, value: object) -> str | None:
    # a padding string ('same', 'valid') is a value ir2c names as having no C
    return None if isinstance(value, str) else _size1(0)(what, value)


# value name -> its rule; the name is the attribute's, and the message's subject
VALUES: dict[str, Callable[[str, object], str | None]] = {
    "seed": lambda what, value: int_problem(what, value, 0, UINT64_MAX),  # trainingRngInit
    "item_shape": shape_problem,
    "classes": _sizes(1),
    "batch": lambda what, value: int_problem(what, value, 1, UINT16_MAX),  # dataLoaderInit
    "shuffle": bool_problem,
    "reshuffle_per_epoch": bool_problem,
    "drop_last": bool_problem,
    "lr": _float32_above(0.0, ">"),
    "momentum": _float32_above(0.0, ">="),
    "weight_decay": _float32_above(0.0, ">="),
    "epochs": _sizes(1),  # trainingRun's numberOfEpochs
    "stop_on_non_finite_loss": bool_problem,
    "key_index": _sizes(0),  # trainingRngInitKey's layerIndex
    "bits": lambda what, value: int_problem(what, value, *SYM_BITS),
    "rounding": _one_of(SYM_ROUNDINGS),
}


def value_problem(name: str, value: object) -> str | None:
    """Why ``value`` cannot be the IR value ``name``, or None when it can."""
    return VALUES[name](name, value)


# module type -> its attributes as torch2ir writes them, for the types with C; the C
# factories take every size as a size_t
MODULE_ATTRIBUTES: dict[str, dict[str, Callable[[str, object], str | None]]] = {
    "conv1d": {
        "in_channels": _sizes(1),
        "out_channels": _sizes(1),
        "kernel_size": _size1(1),
        "stride": _size1(1),
        "padding": _conv_padding,
        "dilation": _size1(1),
        "groups": _sizes(1),
        "bias": bool_problem,
        "padding_mode": name_problem,
    },
    "linear": {"in_features": _sizes(1), "out_features": _sizes(1), "bias": bool_problem},
    "maxpool1d": {
        "kernel_size": _size1(1),
        "stride": _size1(1),
        "padding": _size1(0),
        "dilation": _size1(1),
        "ceil_mode": bool_problem,
        "return_indices": bool_problem,
    },
    "avgpool1d": {
        "kernel_size": _size1(1),
        "stride": _size1(1),
        "padding": _size1(0),
        "ceil_mode": bool_problem,
    },
    "flatten": {"start_dim": _any_int, "end_dim": _any_int},
    "softmax": {"dim": _any_int},
    "relu": {},
}


# The names ir2c's <p>.h declares besides the framework's, P being the name in upper
# case: the struct tags <p> and <p>Data with their typedefs <p>_t and <p>Data_t, the
# functions <p><HEADER_FUNCTIONS>, the macros P_<suffix> and the guard ODT_IR2C_P_H, and
# struct fields named after the data's splits (<s>, <s>Set, <s>Loader) and the quant
# objects (<o>Q). Programs share a binary, and their headers a translation unit with
# each other and the framework's, so validate refuses two programs that declare one
# name, a macro of one program that is a field name in a header, and a macro that is a
# framework or C library name (cnames). <p>.c's static functions (<p>OneHotLabels,
# <p>Stage<k>) are file-local. python/tests/ir2c checks these against generated headers.
HEADER_FUNCTIONS = ("Init", "Train", "Evaluate", "Predict", "Free")
# the macro suffixes of every program (NUM_EDGES: a DAG's), then those of its loop kind;
# a finetune loop adds STAGE<k>_EPOCHS per stage
HEADER_MACROS = (
    "NUM_CLASSES", "NUM_LAYERS", "NUM_EDGES", "SEED", "BATCH", "LR", "MOMENTUM",
    "WEIGHT_DECAY",
)
LOOP_MACROS: dict[str, tuple[str, ...]] = {
    EPOCH_LOOP: ("EPOCHS",),
    FINETUNE_LOOP: ("NUM_STAGES", "CARRY_FLOATS"),
}
