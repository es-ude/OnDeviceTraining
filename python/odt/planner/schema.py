"""Problem schema v0: the model data a planner solves for.

Two producers write it: the IR builder (`odt.providers.build_problem` + `problem_bytes`)
and the C harness (DUMP_PROBLEM=1). One JSON object, one line:

    {"schema_version": 0,
     "input": {"shape": [1, ...], "dtype": {"kind": ...}},
     "loss": "CROSS_ENTROPY" | "MSE",
     "layers": [{"type", "frozen", "trackRunningStats", "outShape", "outputDtype",
                 "propLossDtype", "cost"?, "inputs"?}, ...]}

Shapes carry the leading batch dimension, which is 1: the micro-batch is a planner input.
Dtype widths are checked against C's ranges (WIDTH_RANGE), not just for being integers.
`layers` is positional, one entry per C layer (Softmax included under CROSS_ENTROPY).
`cost` holds the operand C's forward-cost count needs beyond element counts: CONV1D and
LINEAR `{"macPerElement"}` per output element, CONV1D_TRANSPOSED per input element,
MAXPOOL1D and AVGPOOL1D `{"kernel"}`; every other type has none. `inputs` lists the buffer
ids a layer reads (0 = the model input, j + 1 = layer j's output); a non-chain model carries
it on every layer and a chain on none, last in each layer object. ADD reads two buffers and
carries no `cost`. The schema is wider than what the planner accepts (see accept.py), so
widening the planner needs no schema change.
"""
import functools
import json
from dataclasses import dataclass
from pathlib import Path

SCHEMA_VERSION = 0
KINDS = ("INT32", "FLOAT32", "SYM_INT32", "SYM", "ASYM", "BOOL", "BFP")
KIND_FIELDS = {"SYM": ("qBits",), "ASYM": ("qBits",),
               "BFP": ("exponentBits", "groupSize", "mantissaBits")}
# C validates these (validateSymQBits, validateAsymQBits; the BFP init). SYM starts at 2:
# at 1 bit qMax = 0 and the scale would be infinite (#479).
WIDTH_RANGE = {("SYM", "qBits"): (2, 31), ("ASYM", "qBits"): (1, 16),
               ("BFP", "mantissaBits"): (2, 16),
               ("BFP", "exponentBits"): (2, 8)}
LOSSES = ("CROSS_ENTROPY", "MSE")
LAYER_TYPES = ("LINEAR", "RELU", "RELU6", "CONV1D", "CONV1D_TRANSPOSED", "MAXPOOL1D", "AVGPOOL1D",
               "SOFTMAX", "FLATTEN", "QUANTIZATION", "ADAPTIVE_AVGPOOL1D", "DROPOUT",
               "LAYERNORM", "GROUPNORM", "BATCHNORM1D", "ADD", "GELU", "CLS_POS_EMBED",
               "SELECT_TOKEN", "MULTI_HEAD_ATTENTION")
# Buffers a layer reads; every type not listed reads one.
ARITY = {"ADD": 2}
COST_KEY = {"LINEAR": "macPerElement", "CONV1D": "macPerElement",
            "CONV1D_TRANSPOSED": "macPerElement", "MAXPOOL1D": "kernel", "AVGPOOL1D": "kernel"}
TOP_KEYS = ("schema_version", "input", "loss", "layers")
INPUT_KEYS = ("shape", "dtype")
LAYER_KEYS = ("type", "frozen", "trackRunningStats", "outShape", "outputDtype",
              "propLossDtype")
FNV_BASIS = 0xCBF29CE484222325
FNV_PRIME = 0x100000001B3


class ProblemError(ValueError):
    """The problem file is not schema v0; the message names the field."""


@dataclass(frozen=True)
class Dtype:
    kind: str
    params: tuple[tuple[str, int], ...] = ()


@dataclass(frozen=True)
class InputSpec:
    shape: tuple[int, ...]
    dtype: Dtype


@dataclass(frozen=True)
class LayerSpec:
    type: str
    frozen: bool
    track_running_stats: bool
    out_shape: tuple[int, ...]
    output_dtype: Dtype
    prop_loss_dtype: Dtype
    mac_per_element: int | None = None
    kernel: int | None = None
    inputs: tuple[int, ...] | None = None


@dataclass(frozen=True)
class Problem:
    schema_version: int
    input: InputSpec
    loss: str
    layers: tuple[LayerSpec, ...]
    hash: str


def problem_bytes(problem: dict) -> bytes:
    """The bytes C's DUMP_PROBLEM=1 writes for the same problem: one compact line, keys in
    the dict's order, then a newline. Write a problem file with these, so its hash is C's."""
    return (json.dumps(problem, separators=(",", ":")) + "\n").encode()


def problem_hash(data: bytes) -> str:
    """FNV-1a 64 over the exact bytes, as 16 lowercase hex digits (C prints the same)."""
    return format(functools.reduce(lambda h, b: ((h ^ b) * FNV_PRIME) % 2**64, data, FNV_BASIS),
                  "016x")


def load_problem(path: str | Path) -> Problem:
    return parse_problem(Path(path).read_bytes())


def parse_problem(data: bytes) -> Problem:
    try:
        doc = json.loads(data)
    except (ValueError, UnicodeDecodeError) as e:
        raise ProblemError("problem: not a JSON document") from e
    _keys(doc, "problem", TOP_KEYS, ())
    version = doc["schema_version"]
    if not is_int(version):
        raise ProblemError("schema_version: expected an integer")
    if version != SCHEMA_VERSION:
        raise ProblemError(f"schema_version: {version} is not a schema version this planner "
                           f"reads (expected {SCHEMA_VERSION})")
    _keys(doc["input"], "input", INPUT_KEYS, ())
    spec = InputSpec(_shape(doc["input"]["shape"], "input.shape"),
                     _dtype(doc["input"]["dtype"], "input.dtype"))
    loss = doc["loss"]
    if loss not in LOSSES:
        raise ProblemError(f"loss: {loss!r} is not one of {', '.join(LOSSES)}")
    layers = doc["layers"]
    if not isinstance(layers, list) or not layers:
        raise ProblemError("layers: expected a non-empty list")
    specs = tuple(_layer(x, f"layers[{j}]") for j, x in enumerate(layers))
    _wiring(specs)
    return Problem(version, spec, loss, specs, problem_hash(data))


def is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _keys(node, where: str, required: tuple[str, ...], optional: tuple[str, ...]) -> None:
    if not isinstance(node, dict):
        raise ProblemError(f"{where}: expected an object")
    for key in node:
        if key not in required and key not in optional:
            raise ProblemError(f"{where}: unknown key {key!r}")
    for key in required:
        if key not in node:
            raise ProblemError(f"{where}: missing key {key!r}")


def _shape(v, where: str) -> tuple[int, ...]:
    if not isinstance(v, list) or not v or not all(is_int(d) and d >= 1 for d in v):
        raise ProblemError(f"{where}: expected a non-empty list of positive integers")
    if v[0] != 1:
        raise ProblemError(f"{where}: the first dimension is the batch and must be 1, got {v[0]}")
    return tuple(v)


def _dtype(v, where: str) -> Dtype:
    if not isinstance(v, dict):
        raise ProblemError(f"{where}: expected an object")
    kind = v.get("kind")
    if kind not in KINDS:
        raise ProblemError(f"{where}.kind: {kind!r} is not one of {', '.join(KINDS)}")
    fields = KIND_FIELDS.get(kind, ())
    for key in v:
        if key != "kind" and key not in fields:
            raise ProblemError(f"{where}: {kind} takes no field {key!r}")
    for key in fields:
        if not is_int(v.get(key)) or v[key] < 0:
            raise ProblemError(f"{where}: {kind} needs the integer field {key!r}")
        lo, hi = WIDTH_RANGE.get((kind, key), (None, None))
        if lo is not None and not lo <= v[key] <= hi:
            raise ProblemError(f"{where}: {kind} {key} {v[key]} is outside C's range {lo} to {hi}")
    return Dtype(kind, tuple((key, v[key]) for key in fields))


def _flag(v, where: str) -> bool:
    if not isinstance(v, bool):
        raise ProblemError(f"{where}: expected true or false")
    return v


def _layer(v, where: str) -> LayerSpec:
    _keys(v, where, LAYER_KEYS, ("cost", "inputs"))
    kind = v["type"]
    if kind not in LAYER_TYPES:
        raise ProblemError(f"{where}.type: {kind!r} is not a layer type this schema knows")
    operand = COST_KEY.get(kind)
    cost = v.get("cost")
    if operand is None and "cost" in v:
        raise ProblemError(f"{where}.cost: {kind} takes no cost operand")
    if operand is not None and (not isinstance(cost, dict) or list(cost) != [operand]
                                or not is_int(cost[operand]) or cost[operand] < 1):
        raise ProblemError(f'{where}.cost: {kind} needs {{"{operand}": <positive integer>}}')
    value = None if operand is None else cost[operand]
    ids = v.get("inputs")
    if "inputs" in v and (not isinstance(ids, list) or not ids
                          or not all(is_int(b) and b >= 0 for b in ids)):
        raise ProblemError(f"{where}.inputs: expected a non-empty list of buffer ids")
    return LayerSpec(kind, _flag(v["frozen"], f"{where}.frozen"),
                     _flag(v["trackRunningStats"], f"{where}.trackRunningStats"),
                     _shape(v["outShape"], f"{where}.outShape"),
                     _dtype(v["outputDtype"], f"{where}.outputDtype"),
                     _dtype(v["propLossDtype"], f"{where}.propLossDtype"),
                     mac_per_element=value if operand == "macPerElement" else None,
                     kernel=value if operand == "kernel" else None,
                     inputs=None if ids is None else tuple(ids))


def _wiring(layers: tuple[LayerSpec, ...]) -> None:
    """The model-level rules C's modelRequireValid applies to a wired model. A chain has one
    form only, no `inputs` anywhere: C also accepts a wiring of every layer j to buffer j, but
    two spellings of one model would give it two byte forms and two hashes, so that one is
    refused here."""
    if all(layer.inputs is None for layer in layers):
        for j, layer in enumerate(layers):
            if layer.type in ARITY:
                raise ProblemError(f"layers[{j}]: {layer.type} needs the key 'inputs' (a merge "
                                   f"is never a chain layer)")
        return
    for j, layer in enumerate(layers):
        if layer.inputs is None:
            raise ProblemError(f"layers[{j}]: missing key 'inputs' (a model with 'inputs' "
                               f"carries it on every layer)")
    for j, layer in enumerate(layers):
        arity = ARITY.get(layer.type, 1)
        if len(layer.inputs) != arity:
            raise ProblemError(f"layers[{j}].inputs: {layer.type} reads {arity} buffer(s), "
                               f"got {len(layer.inputs)}")
    for j, layer in enumerate(layers):
        for b in layer.inputs:
            if b > j:
                raise ProblemError(f"layers[{j}].inputs: buffer {b} is not produced before "
                                   f"layer {j} (buffers 0 to {j})")
    read = {b for layer in layers for b in layer.inputs}
    for b in range(len(layers)):
        if b not in read:
            raise ProblemError(f"layers: buffer {b} is never read (only the last layer's "
                               f"output may be)")
    if all(layer.inputs == (j,) for j, layer in enumerate(layers)):
        raise ProblemError("layers: the inputs describe a chain; a chain carries no 'inputs' key")
