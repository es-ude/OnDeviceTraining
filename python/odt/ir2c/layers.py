"""One emitter per IR node type: each turns a model node into the C call that builds
its ODT layer, the call that frees it, and the weights a ``keep`` node starts from.

Emitters read only the IR: the node's ``training`` block, its module graph's
attributes and the shape of its first input.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass

from odt.ir import kinds

from . import ctree as c
from .errors import Ir2cError

# Every layer but a quantized one borrows the instance's one FLOAT32 profile.
LQ = c.Unary("&", c.Member(c.Id("h"), "lq", arrow=True))
FLOAT32Q = c.Member(c.Id("h"), "float32Q", arrow=True)


@dataclass(frozen=True)
class NodeView:
    """What an emitter reads about one model node."""

    where: str  # the node's key, ``<model>/<node>``, for error messages
    name: str  # the node name
    stem: str  # the prefix of its C symbols: the name, made safe at file scope
    module: str  # its implementation: the PyTorch module path, the weights' prefix
    type: str  # IR node type
    attrs: Mapping[str, object]  # its module graph's attributes; empty for a function
    training: Mapping[str, object]  # the node's training block (frozen, inputs, ...)
    inputs: tuple[int, ...]  # the buffers it reads: 0 the input, j + 1 node j's output
    in_shape: tuple[int, ...]  # shape of its first input, batch dimension included


@dataclass(frozen=True)
class Weight:
    """A ``keep`` parameter, emitted as a static const array in PyTorch's layout,
    which ``layerLoadWeights`` reads."""

    label: str  # the PyTorch name, e.g. ``conv1.weight``
    symbol: str  # the C array, e.g. ``conv1Weight``
    shape: tuple[int, ...]
    values: tuple[float, ...]


@dataclass(frozen=True)
class QuantC:
    """A quantized node's own profile, declared before its build, and the parameters
    requantized after it."""

    profile: c.Var  # its layerQuant_t
    header: str  # the header defining the layer's config struct
    config: str  # the layerConfig_t member holding its parameters
    requantize: tuple[tuple[str, str], ...]  # (parameter field, quant object) pairs


@dataclass(frozen=True)
class LayerC:
    """The C side of one node."""

    header: str  # API header declaring the factory and the free function
    build: c.Expr  # the factory call returning the layer_t *
    free: str  # the function that frees the layer and its parameters
    key: tuple[str, int] | None = None  # (rngKey_t variable, init.key_index)
    weight: Weight | None = None
    bias: Weight | None = None
    quant: QuantC | None = None


def object_field(name: str) -> str:
    """The ``<p>_t`` field holding the quant object ``name``."""
    return f"{name}Q"


# --- helpers -------------------------------------------------------------------


def _one(value: object) -> object:
    """torch2ir stores some 1d sizes as 1-tuples and others as plain values."""
    if isinstance(value, tuple):
        (value,) = value
    return value


def _require(n: NodeView, attr: str, ok: bool) -> None:
    if not ok:
        raise Ir2cError(n.where, f"{attr} {n.attrs[attr]!r} has no C equivalent")


def _config(type_name: str, fields: list[tuple[str, int | c.Expr]]) -> c.Expr:
    """``&(type_name){.field = value, ...}``, the factories' config argument."""
    items = tuple(c.Designated(f, c.Int(v) if isinstance(v, int) else v) for f, v in fields)
    return c.Unary("&", c.CompoundLiteral(c.Type(type_name), c.Init(items)))


def _init_fields(n: NodeView, key: str) -> list[tuple[str, int | c.Expr]]:
    """Bias, init key and trainability: the fields every parameter layer shares."""
    fields: list[tuple[str, int | c.Expr]] = []
    if not n.attrs["bias"]:
        fields.append(("bias", c.Id("BIAS_FALSE")))
    fields.append(("weightInit.key", c.Unary("&", c.Id(key))))
    if n.training["frozen"]:
        fields.append(("trainable", c.Id("TRAINABLE_FALSE")))
    return fields


def _parameters(n: NodeView) -> tuple[tuple[str, int], Weight | None, Weight | None]:
    """The init key and, for ``keep``, the weights. ``validate`` has checked the
    params' shapes against the attributes and their values for finiteness."""
    init = n.attrs["init"]
    if "scheme" in init:
        raise Ir2cError(n.where, f"init scheme {init['scheme']!r} has no C emitter yet")
    key = (f"{n.stem}Key", init["key_index"])
    if init["source"] != "keep":
        return key, None, None
    params = n.attrs["params"]

    def weight(local: str) -> Weight | None:
        if local not in params:
            return None
        param = params[local]
        label = f"{n.module}.{local}"
        symbol = f"{n.stem}{local.capitalize()}"
        return Weight(label, symbol, tuple(param["shape"]), tuple(param["values"]))

    return key, weight("weight"), weight("bias")


def _arithmetic(kind: str) -> c.Init:
    return c.Init((c.Designated("type", c.Id(kind)),
                   c.Designated("roundingMode", c.Id("HALF_AWAY"))))


def _profile(n: NodeView, config: str, header: str) -> tuple[c.Expr, QuantC | None]:
    """The profile a GEMM-family node builds with: the shared FLOAT32 one, or for a
    quantized node its own, filled as train_c_sym.c's symLayerQuant (SYM_WIRES=0,
    SYM_BWD=0): SYM_INT32 forward, FLOAT32 backward math, wires and grads. Its parameter
    storage is FLOAT32 too, because the factories build FLOAT32 parameters only; they are
    requantized after the build (and the load)."""
    quant = n.attrs.get("quant")
    if quant is None:
        return LQ, None
    for field, expected in (("forward_math", kinds.SYM_INT32), ("wires", kinds.F32),
                            ("grads", kinds.F32)):
        if quant[field] != expected:
            raise Ir2cError(n.where, f"quant {field} {quant[field]!r} has no C emitter yet "
                                     f"(ir2c emits {expected!r})")
    name = f"{n.stem}Lq"
    float_math = _arithmetic("ARITH_FLOAT32")
    fields = (
        ("forwardMath", _arithmetic("ARITH_SYM_INT32")),
        ("weightGradMath", float_math),
        ("biasGradMath", float_math),
        ("propLossMath", float_math),
        ("outputQ", FLOAT32Q),
        ("propLossQ", FLOAT32Q),
        ("weightStorage", FLOAT32Q),
        ("biasStorage", FLOAT32Q),
        # the factory refuses the zero value (OUT_WRITE) for a trainable layer's grads
        ("weightGradAccMode", c.Id("OUT_ACC_DYNAMIC_RESCALE")),
        ("biasGradAccMode", c.Id("OUT_ACC_DYNAMIC_RESCALE")),
    )
    profile = c.Var(c.Type("layerQuant_t"), name,
                    c.Init(tuple(c.Designated(f, v) for f, v in fields)))
    requantize = tuple((field, quant[role]) for field, role in (("weights", "weight"),
                                                                 ("bias", "bias"))
                       if role in quant)
    return c.Unary("&", c.Id(name)), QuantC(profile, header, config, requantize)


# --- emitters --------------------------------------------------------------------


def _conv1d(n: NodeView) -> LayerC:
    a = n.attrs
    _require(n, "padding_mode", a["padding_mode"] == "zeros")
    _require(n, "padding", not isinstance(a["padding"], str))
    k, stride = _one(a["kernel_size"]), _one(a["stride"])
    padding, dilation = _one(a["padding"]), _one(a["dilation"])
    key, weight, bias = _parameters(n)
    fields: list[tuple[str, int | c.Expr]] = [
        ("inChannels", a["in_channels"]),
        ("outChannels", a["out_channels"]),
        ("kernelSize", k),
    ]
    if stride != 1:
        fields.append(("stride", stride))
    # C SAME pads d * (k - 1) split left-first; at stride 1 and odd k that is PyTorch's
    # symmetric padding, the spelling train_c.c uses
    if padding and stride == 1 and k % 2 == 1 and padding == (k - 1) * dilation // 2:
        fields.append(("padding", c.Id("SAME")))
    elif padding:
        fields += [("padding", c.Id("EXPLICIT")), ("paddingAmount", padding)]
    if dilation != 1:
        fields.append(("dilation", dilation))
    if a["groups"] != 1:
        fields.append(("groups", a["groups"]))
    fields += _init_fields(n, key[0])
    lq, quant = _profile(n, "conv1d", "Conv1d.h")
    return LayerC(
        header="Conv1dApi.h",
        build=c.Call("conv1dLayerInit", (_config("conv1dInit_t", fields), lq)),
        free="freeConv1dLayer",
        key=key,
        weight=weight,
        bias=bias,
        quant=quant,
    )


def _linear(n: NodeView) -> LayerC:
    a = n.attrs
    key, weight, bias = _parameters(n)
    fields: list[tuple[str, int | c.Expr]] = [
        ("inFeatures", a["in_features"]),
        ("outFeatures", a["out_features"]),
        *_init_fields(n, key[0]),
    ]
    lq, quant = _profile(n, "linear", "Linear.h")
    return LayerC(
        header="LinearApi.h",
        build=c.Call("linearLayerInit", (_config("linearInit_t", fields), lq)),
        free="freeLinearLayer",
        key=key,
        weight=weight,
        bias=bias,
        quant=quant,
    )


def _relu(n: NodeView) -> LayerC:
    return LayerC("ReluApi.h", c.Call("reluLayerInit", (LQ,)), "freeReluLayer")


def _maxpool1d(n: NodeView) -> LayerC:
    a = n.attrs
    _require(n, "ceil_mode", not a["ceil_mode"])
    _require(n, "return_indices", not a["return_indices"])
    _require(n, "padding", _one(a["padding"]) == 0)
    if len(n.in_shape) != 3:
        shape = ", ".join(str(d) for d in n.in_shape)
        raise Ir2cError(n.where, f"reads [{shape}]; a maxpool1d reads [N, C, L]")
    _, channels, length = n.in_shape  # the factory sizes its argmax buffer from these
    fields: list[tuple[str, int | c.Expr]] = [
        ("kernelSize", _one(a["kernel_size"])),
        ("stride", _one(a["stride"])),
        ("inputChannels", channels),
        ("inputLength", length),
    ]
    if _one(a["dilation"]) != 1:
        fields.append(("dilation", _one(a["dilation"])))
    build = c.Call("maxPool1dLayerInit", (_config("maxPool1dInit_t", fields), LQ))
    return LayerC("Pool1dApi.h", build, "freeMaxPool1dLayer")


def _avgpool1d(n: NodeView) -> LayerC:
    a = n.attrs
    _require(n, "ceil_mode", not a["ceil_mode"])
    _require(n, "padding", _one(a["padding"]) == 0)
    fields: list[tuple[str, int | c.Expr]] = [
        ("kernelSize", _one(a["kernel_size"])),
        ("stride", _one(a["stride"])),
    ]
    build = c.Call("avgPool1dLayerInit", (_config("avgPool1dInit_t", fields), LQ))
    return LayerC("Pool1dApi.h", build, "freeAvgPool1dLayer")


def _flatten(n: NodeView) -> LayerC:
    # the C Flatten keeps the batch dimension and joins all others
    _require(n, "start_dim", n.attrs["start_dim"] == 1)
    _require(n, "end_dim", n.attrs["end_dim"] == -1)
    return LayerC("FlattenApi.h", c.Call("flattenLayerInit"), "freeFlattenLayer")


def _softmax(n: NodeView) -> LayerC:
    # the C Softmax normalises each row of a [N, C] input
    _require(n, "dim", n.attrs["dim"] in (1, -1) and len(n.in_shape) == 2)
    return LayerC("SoftmaxApi.h", c.Call("softmaxLayerInit", (LQ,)), "freeSoftmaxLayer")


def _function(n: NodeView) -> LayerC:
    # arity has refused every function but the ADD of a residual connection (x + y), whose
    # operands the tracer has checked share one shape: the C ADD does not broadcast
    return LayerC("AddApi.h", c.Call("addLayerInit", (LQ,)), "freeAddLayer")


# the functions ir2c emits, with the buffers each reads
_FUNCTIONS = {"ADD": 2}


def arity(where: str, type_name: str, training: Mapping[str, object]) -> int:
    """How many buffers a node reads: a layer one, a function as many as its name says.
    Refuses a function ir2c has no C for, before its buffers are counted."""
    if type_name != "function":
        return 1
    odt_type = training["odt_type"]
    if odt_type not in _FUNCTIONS:
        raise Ir2cError(where, f"function {odt_type!r} has no C emitter "
                               f"(supported: {', '.join(_FUNCTIONS)})")
    return _FUNCTIONS[odt_type]


EMITTERS: dict[str, Callable[[NodeView], LayerC]] = {
    "conv1d": _conv1d,
    "relu": _relu,
    "maxpool1d": _maxpool1d,
    "avgpool1d": _avgpool1d,
    "flatten": _flatten,
    "linear": _linear,
    "softmax": _softmax,
    "function": _function,
}


def emit(n: NodeView) -> LayerC:
    emitter = EMITTERS.get(n.type)
    if emitter is None:
        raise Ir2cError(
            n.where,
            f"IR type {n.type!r} has no C emitter (supported: {', '.join(sorted(EMITTERS))})",
        )
    return emitter(n)
