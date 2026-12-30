"""The program IR: one JSON file holding a set of creator DataGraphs keyed ``<p>/...``.

Knows nothing about torch, so ir2c can read an IR where PyTorch is absent.
"""

import json
import math
import os
from collections.abc import Iterator, Mapping

from elasticai.creator.ir import (
    AttributeMapping,
    DataGraph,
    DefaultIrFactory,
    IrDeserializer,
    IrSerializer,
    Registry,
)

from . import cnames, kinds
from .errors import IrError
from .shapes import check_shapes

__all__ = [
    "FORMAT",
    "VERSION",
    "Ir",
    "IrError",
    "header_names",
    "load",
    "merge",
    "param_shapes",
    "validate",
]

FORMAT = "odt-ir"
VERSION = 1

# node types of a model graph that own no module graph
_NO_MODULE = frozenset({"input", "output", "function"})


class Ir(Mapping[str, DataGraph]):
    """An immutable set of graphs keyed ``<program>/...``. Construction checks
    nothing; run ``validate`` before trusting the references."""

    __slots__ = ("_graphs",)

    def __init__(self, graphs: Mapping[str, DataGraph]) -> None:
        self._graphs: Registry = Registry(dict(graphs))

    def __getitem__(self, key: str) -> DataGraph:
        return self._graphs[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._graphs)

    def __len__(self) -> int:
        return len(self._graphs)

    def __repr__(self) -> str:
        return f"Ir({sorted(self._graphs)})"

    def programs(self) -> tuple[str, ...]:
        """The program names: ``<p>`` of every ``<p>/program`` graph of type program."""
        return tuple(
            sorted(
                key.removesuffix("/program")
                for key, g in self._graphs.items()
                if key.count("/") == 1
                and key.endswith("/program")
                and g.attributes.get("type") == kinds.PROGRAM
            )
        )

    def save(self, path: str | os.PathLike) -> None:
        """Write the IR as JSON. Fails on a non-finite float or a None, which no
        valid IR holds."""
        serializer = IrSerializer()
        document = {
            "format": FORMAT,
            "version": VERSION,
            "graphs": {key: serializer.serialize(g) for key, g in self._graphs.items()},
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(document, f, indent=1, sort_keys=True, allow_nan=False)
            f.write("\n")


def load(path: str | os.PathLike) -> Ir:
    """Read an IR file this version wrote. Checks only the file envelope; run
    ``validate`` on the result."""
    with open(path, encoding="utf-8") as f:
        document = json.load(f)
    where = os.fspath(path)
    if not isinstance(document, dict) or document.get("format") != FORMAT:
        raise IrError(where, f"not an {FORMAT} file")
    version = document.get("version")
    if version != VERSION:
        raise IrError(
            where,
            f"version {version} is not readable; this reader reads version {VERSION}",
        )
    graphs = document.get("graphs")
    if not isinstance(graphs, dict):
        raise IrError(where, "the file has no graphs mapping")
    reader = IrDeserializer(DefaultIrFactory())
    return Ir({key: reader.deserialize_graph(g) for key, g in graphs.items()})


def merge(*irs: Ir) -> Ir:
    """Join several IRs (typically one program each) into one file's worth."""
    graphs: dict[str, DataGraph] = {}
    for one in irs:
        for key, g in one.items():
            if key in graphs:
                raise IrError(key, "is in two of the IRs being merged")
            graphs[key] = g
    merged = Ir(graphs)
    _check_case_collisions(merged.programs())
    return merged


def validate(ir: Ir) -> None:
    """Check every rule an IR must meet, from any writer; raise ``IrError`` naming the key.

    The contract for every IR, builder-made, hand-edited or from another tool: a reader
    of a validated IR (ir2c) takes its values without looking, and each value fits the
    C type it becomes (``kinds.VALUES``, ``kinds.MODULE_ATTRIBUTES``). A value of the
    wrong type is an ``IrError`` too: the file is external input.

    First the structure of every graph in key order (program names, ownership, required
    attributes and their values, references, model order, nodes and modules), then, with
    every reference known good, the keep params and quant annotations, the program's one
    model, its input shape and every node's shape from its module and inputs
    (``shapes``), and the cross-entropy head, last the loop's splits (the program's data,
    eval and test unshuffled), its frozen nodes (every stage must train some parameter
    layer) and its carried weights (a finetune loop has no quantized node).
    """
    programs = _check_programs(ir)
    modules = _module_keys(ir)
    for key in sorted(ir):
        _check_structure(ir, key, programs, modules)
    _check_c_names(ir, programs)
    for key in sorted(ir):
        attributes = ir[key].attributes
        if key in modules:
            _check_init(key, attributes)
            _check_keep(key, attributes)
            _check_quant(ir, key, attributes)
        elif attributes["type"] == kinds.PROGRAM:
            _check_one_model(ir, attributes)
            _check_item_shape(ir, attributes)
            # here, not in _check_model: it needs every module's attributes checked, and
            # the structure loop meets <p>/model before <p>/model/<module>
            check_shapes(ir, attributes["model"])
        elif (
            attributes["type"] == kinds.LOSS and attributes["fn"] == kinds.CROSS_ENTROPY
        ):
            _check_cross_entropy(ir, key)
    # last: what trains needs every module's init checked
    for key in sorted(ir):
        if ir[key].attributes.get("type") == kinds.LOOP:
            _check_loop_splits(ir, key)
            _check_freeze(ir, key)
            _check_carry(ir, key)


# --- structure ---------------------------------------------------------------


def _check_programs(ir: Ir) -> frozenset[str]:
    for key, g in ir.items():
        prefix, _, rest = key.partition("/")
        found = g.attributes.get("type")
        if problem := kinds.name_problem("type", found):
            raise IrError(key, problem)
        if rest == kinds.PROGRAM and found != kinds.PROGRAM:
            raise IrError(key, f"type is {found!r}, expected {kinds.PROGRAM!r}")
    names = ir.programs()
    for name in names:
        problem = kinds.program_name_problem(name)
        if problem is not None:
            raise IrError(f"{name}/program", f"program name {problem}")
    _check_case_collisions(names)
    return frozenset(names)


def _check_case_collisions(names: tuple[str, ...]) -> None:
    seen: dict[str, str] = {}
    for name in sorted(names):
        first = seen.setdefault(name.lower(), name)
        if first != name:
            raise IrError(
                f"{name}/program",
                f"program {name!r} differs from {first!r} only in case; their C files "
                "would collide on a case-insensitive file system",
            )


def header_names(ir: Ir, p: str) -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
    """What ir2c's ``<p>.h`` declares (``kinds.HEADER_FUNCTIONS``): its identifiers and
    struct tags, its macros, and the struct field names the IR picks. Defined for a
    program whose graphs passed the structure checks; validate refuses the clashes."""
    program = ir[f"{p}/program"].attributes
    loop = ir[program["loop"]].attributes
    suffixes = list(kinds.LOOP_MACROS.get(loop["kind"], ()))
    if loop["kind"] == kinds.FINETUNE_LOOP:
        suffixes += [f"STAGE{k}_EPOCHS" for k in range(1, len(loop["stages"]) + 1)]
    upper = p.upper()
    return (
        frozenset({p, f"{p}Data", f"{p}_t", f"{p}Data_t"})
        | {f"{p}{f}" for f in kinds.HEADER_FUNCTIONS},
        cnames.program_macros(p) | {f"{upper}_{s}" for s in suffixes},
        frozenset(_header_fields(ir, p)),
    )


def _header_fields(ir: Ir, p: str) -> dict[str, tuple[str, str]]:
    """The struct field names of ``<p>.h`` the IR picks (``<s>``, ``<s>Set`` and
    ``<s>Loader`` per split, ``<o>Q`` per quant object), each with the key of the part that
    names it and what names it, for a message."""
    program = ir[f"{p}/program"].attributes
    data, quant = program["data"], program["quant"]
    fields = {}
    for s in sorted(ir[data].attributes["splits"]):
        for suffix in ("", "Set", "Loader"):
            fields[f"{s}{suffix}"] = (data, f"split name {s!r}")
    for o in sorted(ir[quant].attributes["objects"]):
        fields[f"{o}Q"] = (quant, f"object name {o!r}")
    return fields


def _check_c_names(ir: Ir, programs: frozenset[str]) -> None:
    """No program's macro or struct field is a name the framework or C library headers use
    (the program name rule has checked the macros every program defines and the name rule
    each split and object name; a loop kind's macros and the fields built from those names
    are checked here), no two programs declare one C name, and no program's macro is a
    field name of a header (its own or another's): the headers share a translation unit
    with each other and with the framework's."""
    names = {p: header_names(ir, p) for p in programs}
    for p in sorted(programs):
        if used := names[p][1] & cnames.SEEN_MACROS:
            raise IrError(
                f"{p}/program",
                f"its C header defines {', '.join(sorted(used))}, which the framework or "
                "C library headers use already",
            )
        for field, (key, what) in _header_fields(ir, p).items():
            if field in cnames.SEEN_MACROS:
                raise IrError(
                    key,
                    f"{what} would make ir2c's struct field {field}, a macro or enum "
                    "constant of the framework or C library headers",
                )
    for b in sorted(programs):
        idents_b, macros_b, fields_b = names[b]
        for a in sorted(programs):
            idents_a, macros_a, _ = names[a]
            if a < b and (shared := (idents_a | macros_a) & (idents_b | macros_b)):
                raise IrError(
                    f"{b}/program",
                    f"program {b!r} and program {a!r} both declare "
                    f"{', '.join(sorted(shared))} in their C headers",
                )
            if used := macros_a & fields_b:
                what = "a macro" if len(used) == 1 else "macros"
                raise IrError(
                    f"{b}/program",
                    f"its C header uses {', '.join(sorted(used))}, which program {a!r} "
                    f"defines as {what}",
                )


def _module_keys(ir: Ir) -> frozenset[str]:
    """The module graph keys the model graphs name (``<model>/<implementation>``)."""
    keys = set()
    for key, g in ir.items():
        if g.attributes.get("type") != kinds.MODULE:
            continue
        for node in g.nodes.values():
            impl, kind = node.attributes.get("implementation"), node.attributes.get("type")
            if isinstance(kind, str) and kind not in _NO_MODULE and isinstance(impl, str):
                keys.add(f"{key}/{impl}")
    return frozenset(keys)


def _check_structure(
    ir: Ir, key: str, programs: frozenset[str], modules: frozenset[str]
) -> None:
    prefix, slash, _ = key.partition("/")
    if not slash or prefix not in programs:
        raise IrError(key, f"belongs to no program (there is no {prefix}/program)")
    attributes = ir[key].attributes
    kind = attributes.get("type")
    if kind not in kinds.REQUIRED:
        if key not in modules:
            raise IrError(
                key, f"type {kind!r} is no part kind and no module of a model"
            )
        _check_module(key, attributes)
        return
    missing = kinds.REQUIRED[kind] - attributes.keys()
    if missing:
        raise IrError(key, f"a {kind} graph needs {', '.join(sorted(missing))}")
    for attr, expected in kinds.REFERENCES.get(kind, {}).items():
        _check_reference(ir, key, prefix, attr, attributes[attr], expected)
    _check_values(key, kind, attributes)
    for attr in kinds.SPLIT_REFERENCES.get(kind, ()):
        if attr in attributes:
            _check_split_reference(ir, key, prefix, attr, attributes[attr])
    if kind == kinds.LOOP:
        for role in ("eval", "test"):
            # trainingRun needs distinct loaders, and a split the loop evaluates is read
            # one item at a time, in order: it cannot be the train split
            if attributes.get(role) == attributes["train"]:
                raise IrError(
                    key,
                    f"{role} names the train split {attributes['train']!r}; evaluate on "
                    "another split",
                )
    if kind == kinds.PROGRAM and key != f"{prefix}/program":
        raise IrError(key, f"a program graph must sit at {prefix}/program")
    if kind == kinds.PROGRAM and attributes["name"] != prefix:
        raise IrError(key, f"name {attributes['name']!r} differs from the key prefix")
    if kind == kinds.MODULE:
        _check_model(ir, key)


def _check_mapping(key: str, what: str, value: object, required: frozenset[str]) -> None:
    if not isinstance(value, Mapping):
        raise IrError(key, f"{what} must be a mapping, not {value!r}")
    if missing := required - value.keys():
        raise IrError(key, f"{what} needs {', '.join(sorted(missing))}")


def _check_value(key: str, name: str, value: object, prefix: str = "") -> None:
    if problem := kinds.value_problem(name, value):
        raise IrError(key, prefix + problem)


def _check_values(key: str, kind: str, attributes: AttributeMapping) -> None:
    """The values and kind options readers take without looking, each as its C type
    needs it."""
    if kind == kinds.PROGRAM:
        _check_value(key, "seed", attributes["seed"])
    elif kind == kinds.DATASET:
        _check_value(key, "item_shape", attributes["item_shape"])
        labels = attributes["labels"]
        _check_mapping(key, "labels", labels, kinds.LABELS_REQUIRED)
        _check_value(key, "classes", labels["classes"], "labels ")
        splits = attributes["splits"]
        _check_mapping(key, "splits", splits, frozenset())
        if not splits:
            raise IrError(key, "splits must name at least one split")
        for name, split in splits.items():
            # a split becomes a field of the generated <p>Data_t
            if problem := kinds.c_name_problem(name):
                raise IrError(key, f"split name {problem}")
            _check_mapping(key, f"split {name!r}", split, kinds.SPLIT_REQUIRED)
            for value in sorted(kinds.SPLIT_REQUIRED):
                _check_value(key, value, split[value], f"split {name!r}: ")
    elif kind == kinds.OPTIMIZER:
        for value in ("lr", "momentum", "weight_decay"):
            _check_value(key, value, attributes[value])
    elif kind == kinds.LOOP:
        loop_kind = attributes["kind"]
        if problem := kinds.name_problem("kind", loop_kind):
            raise IrError(key, problem)
        options = kinds.LOOP_KIND_REQUIRED.get(loop_kind, frozenset())
        _check_mapping(key, f"a {loop_kind!r} loop", attributes, options)
        if loop_kind in kinds.LOOP_KIND_REQUIRED:  # ir2c names a kind it has no C for
            # ir2c reads a loop's options by its kind: another kind's would be dropped
            others = {
                option: other
                for other, other_options in kinds.LOOP_KIND_REQUIRED.items()
                for option in other_options - options
            }
            if stray := sorted(others.keys() & attributes.keys()):
                raise IrError(
                    key,
                    f"loop kind {loop_kind!r} takes no {stray[0]} "
                    f"(an option of loop kind {others[stray[0]]!r})",
                )
        _check_value(
            key, "stop_on_non_finite_loss", attributes["stop_on_non_finite_loss"]
        )
        if loop_kind == kinds.EPOCH_LOOP:
            _check_value(key, "epochs", attributes["epochs"])
        elif loop_kind == kinds.FINETUNE_LOOP:
            _check_stages(key, attributes["stages"])
    elif kind == kinds.QUANT:
        _check_quant_objects(key, attributes["objects"])
    elif kind == kinds.LOSS and attributes["backward_reduction"] not in kinds.REDUCTIONS:
        raise IrError(
            key,
            f"backward_reduction {attributes['backward_reduction']!r} is not one of "
            f"{', '.join(kinds.REDUCTIONS)}",
        )


def _check_quant_objects(key: str, objects: object) -> None:
    """Every object is named like a C identifier (ir2c keeps one per object in the program's
    instance) and has its kind's settings; a SYM object's are ones the C can run."""
    _check_mapping(key, "objects", objects, frozenset())
    for name, obj in objects.items():
        if problem := kinds.c_name_problem(name):
            raise IrError(key, f"object name {problem}")
        what = f"object {name!r}"
        _check_mapping(key, what, obj, kinds.QUANT_OBJECT_REQUIRED)
        if not isinstance(obj["kind"], str):
            raise IrError(key, f"{what}: kind must be a name, not {obj['kind']!r}")
        if obj["kind"] != kinds.SYM:
            continue  # ir2c names the kinds it has no C for
        _check_mapping(key, what, obj, kinds.QUANT_KIND_REQUIRED[kinds.SYM])
        _check_value(key, "bits", obj["bits"], f"{what}: ")
        _check_value(key, "rounding", obj["rounding"], f"{what}: ")


def _check_stages(key: str, stages: object) -> None:
    if not isinstance(stages, tuple) or not stages:
        raise IrError(key, "stages must be a non-empty list of stages")
    for i, stage in enumerate(stages, 1):
        _check_mapping(key, f"stage {i}", stage, kinds.STAGE_REQUIRED)
        _check_value(key, "epochs", stage["epochs"], f"stage {i}: ")
        if not _all_of(stage["freeze"], str):
            raise IrError(key, f"stage {i}: freeze must be a list of node names")


def _check_reference(
    ir: Ir, key: str, prefix: str, attr: str, value: object, expected: str
) -> None:
    if not isinstance(value, str):
        raise IrError(key, f"{attr} must be a key string, not {value!r}")
    if not value.startswith(f"{prefix}/"):
        raise IrError(key, f"{attr} names {value!r}, outside program {prefix!r}")
    if value not in ir:
        raise IrError(key, f"{attr} names {value!r}, which does not exist")
    found = ir[value].attributes.get("type")
    if found != expected:
        raise IrError(
            key, f"{attr} names {value!r} of type {found!r}, not {expected!r}"
        )


def _check_split_reference(
    ir: Ir, key: str, prefix: str, attr: str, value: object
) -> None:
    if not isinstance(value, str) or ":" not in value:
        raise IrError(key, f"{attr} must be a split reference '<p>/data:<split>'")
    data, _, split = value.rpartition(":")
    _check_reference(ir, key, prefix, attr, data, kinds.DATASET)
    splits = ir[data].attributes.get("splits")
    if not isinstance(splits, Mapping):
        raise IrError(data, "splits must be a mapping of split names")
    if split not in splits:
        raise IrError(key, f"{attr} names split {split!r}, which {data} does not have")


def _check_model(ir: Ir, key: str) -> None:
    """No node typed as a program part; one input node; ``order`` lists every layer node
    once, each named like a C identifier (it prefixes C symbols); every node's training
    block holds what ir2c reads; each layer's module graph exists, and no two nodes name
    one module with parameters (the C would build two layers with weights of their own)."""
    g = ir[key]
    order = g.attributes["order"]
    for name, node in g.nodes.items():
        kind = node.attributes.get("type")
        if problem := kinds.name_problem("type", kind):
            raise IrError(key, f"node {name!r} {problem}")
        # A node's module has the node's type, so one typed loss would make its module a
        # loss part the program can name, and validate checks a module key as a module
        # only: the program's loss checks would never meet it. A node typed module (its
        # module a nested model) is the exception and keeps the model checks.
        if kind in kinds.REQUIRED and kind != kinds.MODULE:
            raise IrError(
                key,
                f"node {name!r} has type {kind!r}, which is a part kind; a model's module "
                "cannot be a program part",
            )
    inputs = [n for n, node in g.nodes.items() if node.attributes["type"] == "input"]
    if len(inputs) != 1:
        raise IrError(key, f"has {len(inputs)} input nodes; a model reads one")
    layers = {
        name
        for name, node in g.nodes.items()
        if node.attributes["type"] not in ("input", "output")
    }
    if not isinstance(order, tuple) or not all(isinstance(n, str) for n in order):
        raise IrError(key, "order must be a list of node names")
    if len(set(order)) != len(order):
        raise IrError(key, "order lists a node twice")
    if missing := sorted(layers - set(order)):
        raise IrError(key, f"order misses the layer nodes {missing}")
    if extra := sorted(set(order) - layers):
        raise IrError(key, f"order lists {extra}, which are no layer nodes")
    for name in order:
        if problem := kinds.c_name_problem(name):
            raise IrError(f"{key}/{name}", f"node name {problem}")
    source = inputs[0]
    _check_training(key, source, g.nodes[source].attributes, kinds.INPUT_TRAINING_REQUIRED)
    callers: dict[str, str] = {}
    for name in order:
        node = g.nodes[name].attributes
        function = node["type"] == "function"
        _check_training(
            key,
            name,
            node,
            kinds.FUNCTION_TRAINING_REQUIRED if function else kinds.LAYER_TRAINING_REQUIRED,
        )
        impl = node.get("implementation")
        if not isinstance(impl, str):
            raise IrError(key, f"node {name!r} has no implementation")
        if function:
            continue
        module = f"{key}/{impl}"
        if module not in ir:
            raise IrError(
                key, f"node {name!r} names module {module!r}, which does not exist"
            )
        found = ir[module].attributes.get("type")
        if found != node.get("type"):
            raise IrError(
                key,
                f"node {name!r} has type {node.get('type')!r}, its module {found!r}",
            )
        if found in _WEIGHT_SHAPES and (first := callers.setdefault(impl, name)) != name:
            raise IrError(
                key,
                f"node {name!r} names module {impl!r}, as node {first!r} does; a module "
                "with parameters must be called once (weight sharing is not supported)",
            )


def _check_training(
    key: str, name: str, node: AttributeMapping, required: frozenset[str]
) -> None:
    what = f"node {name!r} training"
    training = node.get("training")
    _check_mapping(key, what, training, required)
    if "inputs" in required and not _all_of(training["inputs"], int):
        raise IrError(key, f"{what} inputs must be a list of buffer ids")
    problem = kinds.shape_problem("out_shape", training["out_shape"])
    if problem is None and "frozen" in required:
        problem = kinds.bool_problem("frozen", training["frozen"])
    if problem is None and "odt_type" in required:
        problem = kinds.name_problem("odt_type", training["odt_type"])
    if problem is not None:
        raise IrError(key, f"{what} {problem}")


def _check_module(key: str, a: AttributeMapping) -> None:
    """A module of a type with C has its attributes, each as the C factory takes it."""
    rules = kinds.MODULE_ATTRIBUTES.get(a["type"])
    if rules is None:
        return  # ir2c names a type it has no C for
    if missing := sorted(rules.keys() - a.keys()):
        raise IrError(key, f"a {a['type']} module needs {', '.join(missing)}")
    for attr, rule in rules.items():
        if problem := rule(attr, a[attr]):
            raise IrError(key, problem)
    if a["type"] == "conv1d":
        # torch refuses both; the C exits on in_channels, and the weight shape would floor
        for attr in ("in_channels", "out_channels"):
            if a[attr] % a["groups"]:
                raise IrError(key, f"{attr} {a[attr]} is not divisible by groups {a['groups']}")


# --- keep params -------------------------------------------------------------


def _unwrap1(value: int | tuple[int]) -> int:
    """torch2ir stores some 1d sizes as 1-tuples and others as plain ints."""
    if isinstance(value, tuple):
        (value,) = value
    return int(value)


# module type -> weight shape from the module's attributes; bias = (weight[0],)
_WEIGHT_SHAPES = {
    "conv1d": lambda a: (
        a["out_channels"],
        a["in_channels"] // a["groups"],
        _unwrap1(a["kernel_size"]),
    ),
    "linear": lambda a: (a["out_features"], a["in_features"]),
}


def param_shapes(key: str, a: AttributeMapping) -> dict[str, tuple[int, ...]] | None:
    """The weight (and bias) shapes a module's attributes imply, or None for a type
    without a rule. ``key`` names the module in the error for a missing attribute."""
    rule = _WEIGHT_SHAPES.get(a["type"])
    if rule is None:
        return None
    try:
        weight = tuple(rule(a))
        has_bias = a["bias"]
    except KeyError as err:
        raise IrError(key, f"a {a['type']} module needs the attribute {err}") from None
    return {"weight": weight} | ({"bias": (weight[0],)} if has_bias else {})


def _all_of(value: object, types: type | tuple[type, ...]) -> bool:
    """A JSON list (a tuple once loaded) of ``types``; a bool is no number here."""
    return isinstance(value, tuple) and all(
        isinstance(v, types) and not isinstance(v, bool) for v in value
    )


def _check_init(key: str, a: AttributeMapping) -> None:
    """A module with weights says where they come from and which init key it draws."""
    if a["type"] not in _WEIGHT_SHAPES:
        return
    _check_mapping(key, "init", a.get("init"), kinds.INIT_REQUIRED)
    if a["init"]["source"] not in kinds.INIT_SOURCES:
        raise IrError(
            key,
            f"init source {a['init']['source']!r} is not one of "
            f"{', '.join(kinds.INIT_SOURCES)}",
        )
    _check_value(key, "key_index", a["init"]["key_index"])


def _check_keep(key: str, a: AttributeMapping) -> None:
    init = a.get("init")
    if not isinstance(init, Mapping) or init.get("source") != "keep":
        return
    params = a.get("params")
    if not isinstance(params, Mapping):
        raise IrError(key, "init source 'keep' needs params")
    expected = param_shapes(key, a)
    if expected is not None and set(params) != set(expected):
        raise IrError(
            key,
            f"keep params {sorted(params)}, the module's attributes give "
            f"{sorted(expected)}",
        )
    for name, param in params.items():
        if not isinstance(param, Mapping) or not {"shape", "values"} <= param.keys():
            raise IrError(key, f"keep param {name!r} needs a shape and values")
        shape, values = param["shape"], param["values"]
        if not _all_of(shape, int):
            raise IrError(key, f"keep param {name!r} shape must be a list of ints")
        if not _all_of(values, (int, float)):
            raise IrError(key, f"keep param {name!r} values must be a list of numbers")
        if len(values) != math.prod(shape):
            raise IrError(
                key,
                f"keep param {name!r} has {len(values)} values, its shape {shape} "
                f"needs {math.prod(shape)}",
            )
        if expected is not None and shape != expected[name]:
            raise IrError(
                key,
                f"keep param {name!r} has shape {shape}, the module's attributes "
                f"give {expected[name]}",
            )
        if any(kinds.float32(v) is None for v in values):
            raise IrError(
                key, f"keep param {name!r} holds a value that is not a finite float32"
            )


def _check_quant(ir: Ir, key: str, a: AttributeMapping) -> None:
    """A quantized module is a GEMM-family one, its quant fields are names, and it names
    objects of the program's quant part for its weight and, exactly when it has one, its
    bias."""
    if "quant" not in a:
        return
    if a["type"] not in kinds.GEMM_TYPES:
        raise IrError(
            key,
            f"a {a['type']} module takes no quant; only "
            f"{' and '.join(kinds.GEMM_TYPES)} modules do",
        )
    has_bias = "bias" in param_shapes(key, a)
    quant = a["quant"]
    required = kinds.NODE_QUANT_REQUIRED | ({"bias"} if has_bias else set())
    _check_mapping(key, "quant", quant, required)
    if not has_bias and "bias" in quant:
        raise IrError(key, "quant names a bias object, the module has no bias")
    for field in sorted(required):
        if not isinstance(quant[field], str):
            raise IrError(key, f"quant {field} must be a name, not {quant[field]!r}")
    quant_key = ir[f"{key.split('/', 1)[0]}/program"].attributes["quant"]
    objects = ir[quant_key].attributes["objects"]
    for role in ("weight", "bias"):
        if role in quant and quant[role] not in objects:
            raise IrError(
                key, f"quant {role} names {quant[role]!r}, which {quant_key} does not hold"
            )


# --- program -------------------------------------------------------------------


def _check_one_model(ir: Ir, program: AttributeMapping) -> None:
    """The loss and the optimizer act on the model the program builds."""
    for part in (program["loss"], program["optimizer"]):
        named = ir[part].attributes["model"]
        if named != program["model"]:
            raise IrError(
                part,
                f"model names {named!r}, the program's model is {program['model']!r}",
            )


def _check_item_shape(ir: Ir, program: AttributeMapping) -> None:
    """The data's items have the shape the model reads: ``<p>Init`` checks the caller's
    items against item_shape, the layers were built for the model's input."""
    model_key, data_key = program["model"], program["data"]
    model = ir[model_key]
    (source,) = [
        n for n, node in model.nodes.items() if node.attributes["type"] == "input"
    ]
    expected = model.nodes[source].attributes["training"]["out_shape"][1:]
    item_shape = ir[data_key].attributes["item_shape"]
    if item_shape != expected:
        raise IrError(
            data_key,
            f"item_shape {item_shape} differs from {model_key}'s input shape {expected}",
        )


def _parameter_nodes(ir: Ir, model_key: str) -> dict[str, bool]:
    """The model's nodes with parameters (their module draws an init key), each with
    its frozen flag from the model (no PyTorch parameter requires grad). A module whose
    only state is float buffers (BatchNorm1d without affine) draws an init key too and
    counts here as a trainable parameter node, so a model frozen everywhere else passes
    the all-frozen check although the C optimizer would refuse it."""
    model = ir[model_key]
    nodes = {}
    for name in model.attributes["order"]:
        node = model.nodes[name].attributes
        if node.get("type") in _NO_MODULE:
            continue
        module = ir.get(f"{model_key}/{node.get('implementation')}")
        if module is not None and "init" in module.attributes:
            training = node.get("training")
            nodes[name] = isinstance(training, Mapping) and training.get("frozen") is True
    return nodes


def _check_loop_splits(ir: Ir, key: str) -> None:
    """The loop reads splits of the program's data, and evaluates on unshuffled ones.

    Here, after the structure checks: ``<p>/loop`` sorts before ``<p>/program``, whose data
    reference must be known good. ir2c keeps a reference's split name alone, so a split of
    another dataset would read the program's split of that name. Nor does the C shuffle an
    eval or test split as the IR could ask: trainingRun shuffles an eval loader once per
    run and never per epoch, ``<p>Evaluate`` reads the test loader in its initial order."""
    loop = ir[key].attributes
    data_key = ir[f"{key.split('/', 1)[0]}/program"].attributes["data"]
    splits = ir[data_key].attributes["splits"]
    for role in kinds.SPLIT_REFERENCES[kinds.LOOP]:
        if role not in loop:
            continue
        data, _, name = loop[role].rpartition(":")
        if data != data_key:
            raise IrError(
                key,
                f"{role} names {loop[role]!r}, a split of {data}, not of the program's "
                f"data {data_key}",
            )
        if role == "train":
            continue
        for flag in ("shuffle", "reshuffle_per_epoch"):
            if splits[name][flag]:
                raise IrError(
                    key,
                    f"{role} names split {name!r}, whose {flag} is True; ir2c evaluates on "
                    "unshuffled splits only (shuffle and reshuffle_per_epoch false)",
                )


def _check_freeze(ir: Ir, key: str) -> None:
    """Every node a finetune stage freezes is a node of the program's model with
    parameters (freezing is a flag of the parameter layers' factories), and the loop leaves
    one of them trainable: an epoch loop with the model's own frozen flags, every finetune
    stage with those plus the nodes it freezes. The C optimizer exits on a model whose
    parameter layers are all frozen, after the stages before it have run. A model without
    parameter layers is valid (the C optimizer accepts it)."""
    model_key = ir[f"{key.split('/', 1)[0]}/program"].attributes["model"]
    order = ir[model_key].attributes["order"]
    params = _parameter_nodes(ir, model_key)
    model_frozen = {name for name, frozen in params.items() if frozen}
    loop = ir[key].attributes
    if loop["kind"] != kinds.FINETUNE_LOOP:
        if params and model_frozen == params.keys():
            raise IrError(
                key, f"every parameter layer of {model_key} is frozen; nothing would train"
            )
        return
    for i, stage in enumerate(loop["stages"], 1):
        seen = set()
        for name in stage["freeze"]:
            if name in seen:
                raise IrError(key, f"stage {i} freezes {name!r} twice")
            seen.add(name)
            if name not in order:
                raise IrError(
                    key, f"stage {i} freezes {name!r}, which is no node of {model_key}"
                )
            if name not in params:
                raise IrError(key, f"stage {i} freezes {name!r}, which has no parameters")
        if params and model_frozen | seen == params.keys():
            raise IrError(key, f"stage {i} freezes every parameter layer; nothing would train")


def _check_carry(ir: Ir, key: str) -> None:
    """A finetune loop's model has no quantized node: the stage switch moves the weights
    through layerReadWeights, which reads FLOAT32 parameters only."""
    if ir[key].attributes["kind"] != kinds.FINETUNE_LOOP:
        return
    model_key = ir[f"{key.split('/', 1)[0]}/program"].attributes["model"]
    model = ir[model_key]
    for name in model.attributes["order"]:
        module = ir.get(f"{model_key}/{model.nodes[name].attributes.get('implementation')}")
        if module is not None and "quant" in module.attributes:
            raise IrError(
                key,
                "a finetune loop carries the weights between stages as FLOAT32; "
                f"{model_key}/{name} is quantized",
            )


# --- cross-entropy head --------------------------------------------------------


def _check_cross_entropy(ir: Ir, key: str) -> None:
    """CROSS_ENTROPY backward skips the Softmax, so the model must end in the
    Softmax the loss builder appended, and the labels must match its width."""
    model_key = ir[key].attributes["model"]
    model = ir[model_key]
    order = model.attributes["order"]
    last = model.nodes[order[-1]].attributes if order else None
    if (
        last is None
        or last.get("type") != "softmax"
        or ir[f"{model_key}/{last.get('implementation')}"].attributes.get("origin")
        != kinds.LOSS_ORIGIN
    ):
        raise IrError(
            key,
            f"{kinds.CROSS_ENTROPY} needs the loss-added softmax last in "
            f"{model_key}'s order",
        )
    outputs = [
        n for n, node in model.nodes.items() if node.attributes.get("type") == "output"
    ]
    edges = [e for out in outputs for e in model.predecessors[out].values()]
    if len(edges) != 1 or not _all_of(edges[0].get("shape"), int):
        raise IrError(
            model_key, "needs one output fed by one edge that carries its shape"
        )
    shape = edges[0]["shape"]
    if len(shape) != 2:
        # the labels give one class per item; the C cross-entropy reads [N, classes] rows
        raise IrError(
            key, f"{kinds.CROSS_ENTROPY} needs {model_key} to output [N, classes], not {shape}"
        )
    width = shape[1]
    program = ir[f"{key.split('/', 1)[0]}/program"]
    data_key = program.attributes["data"]
    labels = ir[data_key].attributes["labels"]
    if not isinstance(labels, Mapping):
        raise IrError(data_key, "labels must be a mapping with classes")
    classes = labels.get("classes")
    if classes != width:
        raise IrError(
            key,
            f"{data_key} labels have {classes} classes, {model_key} outputs {width}",
        )
