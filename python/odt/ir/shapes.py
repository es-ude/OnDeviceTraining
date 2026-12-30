"""The shape every model node writes, derived from its module's attributes and the
buffers it reads, for validate to hold against the shapes the IR states.

ir2c builds each C layer from its module's attributes and wires it by ``training.inputs``,
while the stated shapes size the rest of the generated C (the class count ``<p>Predict``
reads, a MaxPool's argmax buffer): a hand edit of one side alone makes C that reads past a
buffer or exits at run time. The formulas are creator's, which wrote the builder's shapes,
but for a linear over more than two dimensions: creator gives [N, out] for any rank, this
pass [..., out], as the C computes it.
"""

from collections.abc import Callable, Mapping

from elasticai.creator.experimental.ir.shape_inference import (
    shapes_calculation_functions as formulas,
)
from elasticai.creator.ir import AttributeMapping, DataGraph

from .errors import IrError

Shape = tuple[int, ...]

# the odt_type of the one function ir2c emits, a residual connection's x + y
_ADD = "ADD"


def check_shapes(ir: Mapping[str, DataGraph], model_key: str) -> None:
    """Refuse a node whose ``out_shape`` differs from the shape its module's attributes
    give for the buffers it reads, a node that cannot read those buffers, and an output
    edge whose shape is not the last node's.

    Walks ``order`` from the input node's shape, node j reading the buffers its
    ``training.inputs`` names (0 the input, i + 1 the output of ``order[i]``), the wiring
    ir2c emits. Defined for a model whose structure, module attributes and input shape
    validate has checked. A node ir2c refuses itself keeps its stated shape: a module type
    without C, a conv1d padding string, a flatten of other dims than (1, -1), a function
    other than ADD, a node reading no buffer or one outside 0 to j, and a layer reading
    more than one.
    """
    model = ir[model_key]
    (source,) = [n for n, node in model.nodes.items() if node.attributes["type"] == "input"]
    order = model.attributes["order"]
    shapes = [model.nodes[source].attributes["training"]["out_shape"]]
    for j, name in enumerate(order):
        node = model.nodes[name].attributes
        training, where = node["training"], f"{model_key}/{name}"
        inputs, derived = training["inputs"], None
        if inputs and all(0 <= b <= j for b in inputs):
            read = [shapes[b] for b in inputs]
            if node["type"] == "function":
                derived = _add(where, read) if training["odt_type"] == _ADD else None
            elif len(read) == 1:
                module = ir[f"{model_key}/{node['implementation']}"].attributes
                rule = MODULE_SHAPES.get(module["type"])  # None: a type ir2c has no C for
                derived = None if rule is None else rule(where, module, read[0])
        stated = training["out_shape"]
        if derived is not None and derived != stated:
            given_by = "inputs" if node["type"] == "function" else "module's attributes and inputs"
            raise IrError(
                where,
                f"out_shape {_text(stated)} differs from {_text(derived)}, which its "
                f"{given_by} give",
            )
        shapes.append(stated)
    last = (source, *order)[-1]
    for out, node in model.nodes.items():
        if node.attributes["type"] != "output":
            continue
        for edge in model.predecessors[out].values():
            # _check_cross_entropy refuses an edge without an int shape
            shape = edge.get("shape")
            if isinstance(shape, tuple) and shape != shapes[-1]:
                raise IrError(
                    f"{model_key}/{out}",
                    f"the edge into it carries {_text(shape)}, the model's last node "
                    f"{last!r} writes {_text(shapes[-1])}",
                )


def _text(shape: Shape) -> str:
    return f"[{', '.join(str(d) for d in shape)}]"


def _one(value: int | tuple[int]) -> int:
    """torch2ir stores some 1d sizes as 1-tuples and others as plain ints."""
    return value[0] if isinstance(value, tuple) else value


def _add(where: str, read: list[Shape]) -> Shape:
    if any(shape != read[0] for shape in read[1:]):
        raise IrError(
            where,
            f"reads {' and '.join(_text(s) for s in read)}; an ADD adds inputs of one shape",
        )
    return read[0]


def _same(where: str, a: AttributeMapping, shape: Shape) -> Shape:
    return shape


def _flatten(where: str, a: AttributeMapping, shape: Shape) -> Shape | None:
    if (a["start_dim"], a["end_dim"]) != (1, -1):
        return None
    return formulas.flatten_output_shape(shape, 1, -1)


def _reads_ncl(where: str, kind: str, shape: Shape) -> None:
    if len(shape) != 3:
        raise IrError(where, f"reads {_text(shape)}; a {kind} reads [N, C, L]")


def _windowed(where: str, kind: str, shape: Shape, derived: Shape) -> Shape:
    if derived[2] < 1:
        raise IrError(where, f"reads {_text(shape)}, shorter than its {kind} window")
    return derived


def _conv1d(where: str, a: AttributeMapping, shape: Shape) -> Shape | None:
    _reads_ncl(where, "conv1d", shape)
    if isinstance(a["padding"], str):
        return None
    channels = a["in_channels"]
    if shape[1] != channels:
        raise IrError(
            where, f"reads {_text(shape)}; a conv1d with in_channels {channels} reads "
                   f"[N, {channels}, L]"
        )
    derived = formulas.conv1d_output_shape(
        shape,
        a["out_channels"],
        _one(a["kernel_size"]),
        _one(a["stride"]),
        _one(a["padding"]),
        _one(a["dilation"]),
    )
    return _windowed(where, "conv1d", shape, derived)


def _maxpool1d(where: str, a: AttributeMapping, shape: Shape) -> Shape:
    _reads_ncl(where, "maxpool1d", shape)
    derived = formulas.maxpool1d_output_shape(
        shape,
        _one(a["kernel_size"]),
        _one(a["stride"]),
        _one(a["padding"]),
        _one(a["dilation"]),
        a["ceil_mode"],
    )
    return _windowed(where, "maxpool1d", shape, derived)


def _avgpool1d(where: str, a: AttributeMapping, shape: Shape) -> Shape:
    _reads_ncl(where, "avgpool1d", shape)
    try:
        derived = formulas.avgpool1d_output_shape(
            shape,
            _one(a["kernel_size"]),
            _one(a["stride"]),
            _one(a["padding"]),
            a["ceil_mode"],
        )
    except ValueError:  # creator refuses where the others give a length below 1
        derived = (*shape[:2], 0)
    return _windowed(where, "avgpool1d", shape, derived)


def _linear(where: str, a: AttributeMapping, shape: Shape) -> Shape:
    features = a["in_features"]
    if shape[-1] != features:
        raise IrError(
            where, f"reads {_text(shape)}; a linear with in_features {features} reads "
                   f"[..., {features}]"
        )
    if len(shape) == 2:
        return formulas.linear_output_shape(shape[0], a["out_features"])
    if "quant" in a:
        raise IrError(
            where,
            f"reads {_text(shape)}; a quantized linear reads [N, {features}] (the C runs a "
            "linear over more dimensions in FLOAT32 only)",
        )
    # not creator's [N, out] for every rank: the C's FLOAT32 Linear maps the last dimension
    # of an input of any rank, and ir2c sizes the C from these shapes; keep it when
    # aligning with creator
    return (*shape[:-1], a["out_features"])


# module type -> the shape its module writes reading a given shape, or None where ir2c
# refuses the module itself. Every type with C (kinds.MODULE_ATTRIBUTES, ir2c's emitters)
# needs a rule: without one its stated shape would size the C unchecked.
# python/tests/ir2c ties the three tables together.
MODULE_SHAPES: dict[str, Callable[[str, AttributeMapping, Shape], Shape | None]] = {
    "conv1d": _conv1d,
    "linear": _linear,
    "maxpool1d": _maxpool1d,
    "avgpool1d": _avgpool1d,
    "flatten": _flatten,
    "softmax": _same,
    "relu": _same,
}
