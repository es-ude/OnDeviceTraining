"""IR program -> C syntax tree -> ``<p>.h`` and ``<p>.c``.

The generated pair is a whole training program on the C framework, FLOAT32 but for the
nodes the IR quantizes: one caller-owned ``<p>_t`` holds an instance's layers, its wiring
(a DAG's CSR arrays), quant objects, optimizer, rng, one-hot labels and loaders, so the
source keeps no mutable file-scope state. ``<p>Init`` makes the calls
examples/har_classifier/train_c.c and train_c_residual.c make, in the order that fixes the
numbers: the rng, the layers in model order with their init keys (a quantized one
requantized right after its build, as train_c_sym.c does after its), the wiring, then the
optimizer, which takes the parameters' formats as it finds them.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

from odt.ir import Ir, kinds, param_shapes, validate

from . import ctree as c
from .errors import Ir2cError
from .layers import LayerC, NodeView, Weight, arity, emit, object_field
from .loops import LOOPS, Carry, LoopC, TrainContext, carry_args

_REDUCTIONS = {"mean": "REDUCTION_MEAN", "sum": "REDUCTION_SUM"}
_ROLES = ("train", "eval", "test")  # the loop's split references


@dataclass(frozen=True)
class GeneratedC:
    name: str
    h: str
    c: str

    def write(self, directory: Path) -> None:
        """Write ``<name>.h`` and ``<name>.c`` into ``directory``, creating it."""
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f"{self.name}.h").write_text(self.h)
        (directory / f"{self.name}.c").write_text(self.c)


def generate(ir: Ir, program: str) -> GeneratedC:
    """The C of one program of ``ir``. Raises ``odt.ir.IrError`` for an IR that
    breaks the reference rules, ``Ir2cError`` for one ir2c has no C for."""
    header, source = program_files(ir, program)
    return GeneratedC(program, c.render(header), c.render(source))


def program_files(ir: Ir, program: str) -> tuple[c.File, c.File]:
    """The header's and the source's syntax trees, as ``generate`` renders them."""
    validate(ir)
    if program not in ir.programs():
        raise Ir2cError(
            f"{program}/program",
            f"the IR has no program {program!r} (programs: {', '.join(ir.programs())})",
        )
    p = _read(ir, program)
    return _header(p), _source(p)


# --- reading the IR ----------------------------------------------------------------


@dataclass(frozen=True)
class _Split:
    name: str
    batch: int
    shuffle: bool
    reshuffle: bool


@dataclass(frozen=True)
class _SymObject:
    """A SYM quant object: ``quantizationInitSym(bits, rounding)`` in ``h-><name>Q``."""

    name: str
    bits: int
    rounding: str


@dataclass(frozen=True)
class _Program:
    name: str
    seed: int
    objects: tuple[_SymObject, ...]  # the quant part's objects, by name
    nodes: tuple[NodeView, ...]
    layers: tuple[LayerC, ...]  # as Init builds them: stage 1's frozen flags
    freezes: tuple[frozenset[str], ...]  # per stage, the nodes it freezes; one for an epoch loop
    carry: tuple[Carry, ...]  # every parameter layer's place between two stages
    carry_floats: int  # the floats of all those parameters
    chain: bool  # node j reads buffer j alone, for every j: MODEL_CHAIN, no CSR arrays
    classes: int
    item_shape: tuple[int, ...]
    splits: tuple[_Split, ...]  # the splits the loop reads, train first, each once
    roles: Mapping[str, str]  # loop role -> split name
    loss: Mapping[str, object]
    optimizer: Mapping[str, object]
    loop: Mapping[str, object]

    @property
    def prefix(self) -> str:
        return self.name.upper()

    @property
    def edges(self) -> int:
        return sum(len(n.inputs) for n in self.nodes)


def _expect(key: str, attributes: Mapping[str, object], name: str, expected: object) -> None:
    value = attributes[name]
    if value != expected:
        raise Ir2cError(key, f"{name} {value!r} has no C emitter yet (ir2c emits {expected!r})")


def _stem(name: str) -> str:
    """The C stem of a node name: names never start with a digit (validate), but
    torch2ir names nn.Sequential children ``_0``, and a file-scope ``_0Weight`` is a
    reserved identifier."""
    return f"n{name}" if name.startswith("_") else name


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def _nodes(ir: Ir, model_key: str) -> tuple[NodeView, ...]:
    """The model's nodes in C order, refusing every wiring graphFinish would exit on:
    node j reads buffers 0 to j (0 the input, i + 1 node i's output), as many as its
    type takes, and every buffer but the model output is read."""
    model = ir[model_key]
    (source,) = [n for n, node in model.nodes.items() if node.attributes["type"] == "input"]
    order = model.attributes["order"]
    producers = (source, *order)  # buffer id -> the node writing it
    views = []
    stems: dict[str, str] = {}
    for j, name in enumerate(order):
        node = model.nodes[name].attributes
        where = f"{model_key}/{name}"
        stem = _stem(name)
        if (other := stems.setdefault(stem, name)) != name:
            raise Ir2cError(where, f"its C stem {stem!r} is node {other!r}'s too")
        inputs = tuple(node["training"]["inputs"])
        reads = arity(where, node["type"], node["training"])
        if len(inputs) != reads:
            # a function by its name (ADD), a layer by its IR type
            kind = node["training"]["odt_type"] if node["type"] == "function" else node["type"]
            article = "an" if kind[0].lower() in "aeiou" else "a"
            raise Ir2cError(where, f"reads {_plural(len(inputs), 'buffer')}; {article} {kind} "
                                   f"node reads {reads}")
        for buffer in inputs:
            if not 0 <= buffer <= j:
                raise Ir2cError(where, f"reads buffer {buffer}, which is not produced before "
                                       f"it (node j reads buffers 0 to j)")
        module = node["implementation"]
        views.append(NodeView(
            where=where,
            name=name,
            stem=stem,
            module=module,
            type=node["type"],
            # a function (the ADD) has no module graph
            attrs={} if node["type"] == "function" else ir[f"{model_key}/{module}"].attributes,
            training=node["training"],
            inputs=inputs,
            in_shape=tuple(model.nodes[producers[inputs[0]]].attributes["training"]["out_shape"]),
        ))
    read = {buffer for view in views for buffer in view.inputs}
    for buffer, producer in enumerate(producers[:-1]):  # the last one is the model output
        if buffer not in read:
            raise Ir2cError(f"{model_key}/{producer}",
                            f"its output (buffer {buffer}) is read by no node")
    return tuple(views)


def _stage_layers(nodes: tuple[NodeView, ...], freeze: frozenset[str]) -> tuple[LayerC, ...]:
    """The layers with a stage's frozen nodes: those frozen in the model and those the stage
    freezes."""
    def view(n: NodeView) -> NodeView:
        if n.name not in freeze:
            return n
        return replace(n, training={**n.training, "frozen": True})
    return tuple(emit(view(n)) for n in nodes)


def _carry(nodes: tuple[NodeView, ...]) -> tuple[tuple[Carry, ...], int]:
    """Each parameter layer's weight and bias, packed in model order, and the floats they
    take: the shapes come from the module attributes, which an init node has without params."""
    slots, offset = [], 0
    for index, n in enumerate(nodes):
        if "init" not in n.attrs:
            continue
        shapes = param_shapes(n.where, n.attrs)
        if shapes is None:
            raise Ir2cError(n.where, f"ir2c knows no parameter shapes of a {n.type}")
        weight = offset
        offset += math.prod(shapes["weight"])
        bias = None
        if "bias" in shapes:
            bias = offset
            offset += math.prod(shapes["bias"])
        slots.append(Carry(index, weight, bias))
    return tuple(slots), offset


def _read(ir: Ir, program: str) -> _Program:
    """The program's parts, refusing every value v1 has no C for."""
    prog = ir[f"{program}/program"].attributes
    quant_key, loss_key = prog["quant"], prog["loss"]
    opt_key, data_key, loop_key = prog["optimizer"], prog["data"], prog["loop"]
    quant = ir[quant_key].attributes
    _expect(quant_key, quant, "default", kinds.FLOAT32)
    objects = []
    for name, obj in sorted(quant["objects"].items()):
        if obj["kind"] != kinds.SYM:
            raise Ir2cError(quant_key, f"object {name!r} of kind {obj['kind']!r} has no C "
                                       f"emitter yet (ir2c emits {kinds.SYM})")
        if object_field(name) == "float32Q":
            raise Ir2cError(quant_key, f"object {name!r} would take the field float32Q, the "
                                       "FLOAT32 profile's")
        objects.append(_SymObject(name, obj["bits"], obj["rounding"]))
    loss = ir[loss_key].attributes
    _expect(loss_key, loss, "fn", kinds.CROSS_ENTROPY)
    optimizer = ir[opt_key].attributes
    _expect(opt_key, optimizer, "algorithm", kinds.SGD)
    _expect(opt_key, optimizer, "state_q", kinds.FLOAT32)
    _expect(opt_key, optimizer, "update_math", kinds.FLOAT32)
    # SR_HALF_AWAY is the C optimizers' default write-back: nothing to emit
    _expect(opt_key, optimizer, "write_back_rounding", kinds.SR_HALF_AWAY)
    data = ir[data_key].attributes
    _expect(data_key, data["labels"], "given", kinds.CLASS_INDEX)
    _expect(data_key, data["labels"], "as", kinds.ONE_HOT)
    loop = ir[loop_key].attributes
    if loop["kind"] not in LOOPS:
        raise Ir2cError(loop_key, f"kind {loop['kind']!r} has no C emitter yet "
                                  f"(supported: {', '.join(sorted(LOOPS))})")
    # the split name alone: validate holds every reference to the program's data
    roles = {r: loop[r].rpartition(":")[2] for r in _ROLES if r in loop}
    splits = []
    for name in dict.fromkeys(roles.values()):  # distinct, in role order
        split = data["splits"][name]
        if not split["drop_last"]:
            raise Ir2cError(data_key, f"split {name!r}: drop_last False has no C loader "
                                      "(dataLoaderInit requires dropLast)")
        splits.append(_Split(name, split["batch"], split["shuffle"],
                             split["reshuffle_per_epoch"]))
    nodes = _nodes(ir, prog["model"])
    stages = loop["stages"] if loop["kind"] == kinds.FINETUNE_LOOP else ({"freeze": ()},)
    freezes = tuple(frozenset(stage["freeze"]) for stage in stages)
    carry, carry_floats = _carry(nodes)
    return _Program(
        name=program,
        seed=prog["seed"],
        objects=tuple(objects),
        nodes=nodes,
        layers=_stage_layers(nodes, freezes[0]),
        freezes=freezes,
        carry=carry,
        carry_floats=carry_floats,
        chain=all(n.inputs == (j,) for j, n in enumerate(nodes)),
        classes=data["labels"]["classes"],
        item_shape=tuple(data["item_shape"]),
        splits=tuple(splits),
        roles=roles,
        loss=loss,
        optimizer=optimizer,
        loop=loop,
    )


# --- C pieces ------------------------------------------------------------------------

H = c.Id("h")
NULL = c.Id("NULL")


def _h(field: str) -> c.Expr:
    return c.Member(H, field, arrow=True)


def _ref(e: c.Expr) -> c.Expr:
    return c.Unary("&", e)


def _call(func: str, *args: c.Expr) -> c.ExprStmt:
    return c.ExprStmt(c.Call(func, args))


def _ptr(name: str, const: bool = False) -> c.Type:
    return c.Type(name, const=const, pointers=1)


def _bool(value: bool) -> c.Id:
    return c.Id("true" if value else "false")


def _define(p: _Program, suffix: str) -> c.Id:
    return c.Id(f"{p.prefix}_{suffix}")


def _set(split: str) -> c.Expr:
    return _h(f"{split}Set")


def _loader(split: str) -> c.Expr:
    return _h(f"{split}Loader")


def _api(p: _Program) -> dict[str, tuple[str, c.Function]]:
    """The public functions with their header comments."""
    instance = c.Param(_ptr(f"{p.name}_t"), "h")
    train_doc = _loop(p).doc
    entries = [
        ("Builds the instance over the caller's data. Exits on an item or label that does not fit.",
         c.Function(c.Type("void"), f"{p.name}Init",
                    (instance, c.Param(_ptr(f"{p.name}Data_t", const=True), "data")))),
        (train_doc,
         c.Function(c.Type("trainingRunResult_t"), f"{p.name}Train",
                    (instance, c.Param(c.Type("epochCallbackFn_t"), "onEpoch"),
                     c.Param(_ptr("void"), "ctx")))),
        ("Loss and metrics over the test split.",
         c.Function(c.Type("epochStats_t"), f"{p.name}Evaluate", (instance,))),
        (f"The predicted class of one {_item_text(p)} item: the first maximum, as torch.argmax.",
         c.Function(c.Type("int32_t"), f"{p.name}Predict",
                    (instance, c.Param(_ptr("tensor_t", const=True), "item")))),
        ("Frees everything Init built; the caller's data stays untouched.",
         c.Function(c.Type("void"), f"{p.name}Free", (instance,))),
    ]
    return {f.name.removeprefix(p.name): (doc, f) for doc, f in entries}


def _item_text(p: _Program) -> str:
    return f"FLOAT32 [{', '.join(str(d) for d in p.item_shape)}]"


def _header(p: _Program) -> c.File:
    weight_decay = p.optimizer["weight_decay"]
    defines = [
        ("NUM_CLASSES", c.Int(p.classes, "u")),
        ("NUM_LAYERS", c.Int(len(p.layers), "u")),
        *(() if p.chain else (("NUM_EDGES", c.Int(p.edges, "u")),)),
        ("SEED", c.Int(p.seed, "u" if p.seed < 2**32 else "ull")),
        *_loop(p).defines,
        ("BATCH", c.Int(p.splits[0].batch, "u")),
        ("LR", c.Float(p.optimizer["lr"])),
        ("MOMENTUM", c.Float(p.optimizer["momentum"])),
        ("WEIGHT_DECAY", c.Float(weight_decay)),
    ]
    data = c.Struct(f"{p.name}Data", tuple(
        c.Param(_ptr("dataset_t", const=True), s.name) for s in p.splits
    ))
    instance_fields = [
        c.Param(c.Type("trainingRng_t"), "rng"),
        c.Param(_ptr("quantization_t"), "float32Q"),
        *(c.Param(_ptr("quantization_t"), object_field(o.name)) for o in p.objects),
        c.Param(c.Type("layerQuant_t"), "lq"),
        c.Param(_ptr("layer_t"), "layers", dims=(_define(p, "NUM_LAYERS"),)),
        *_wiring_fields(p),
        c.Param(c.Type("model_t"), "model"),
        *(c.Param(c.Type("dataset_t"), f"{s.name}Set") for s in p.splits),
        *(c.Param(_ptr("dataLoader_t"), f"{s.name}Loader") for s in p.splits),
        c.Param(_ptr("optimizer_t"), "optimizer"),
        *_loop(p).fields,
    ]
    items: list[c.Item] = [
        c.Include("stdint.h", system=True),
        *(c.Include(h) for h in ("DataLoader.h", "Dataset.h", "Layer.h", "LayerQuant.h",
                                 "Model.h", "Optimizer.h", "Quantization.h", "Tensor.h",
                                 "TrainingLoopApi.h")),
        c.Comment(f"Generated by odt.ir2c from the IR program {p.name}. Do not edit."),
        *(c.Define(f"{p.prefix}_{suffix}", value) for suffix, value in defines),
        c.Comment(
            f"The caller's data: items {_item_text(p)}, labels one INT32 class index each,\n"
            f"as the .npy files hold them. Borrowed until {p.name}Free."
        ),
        data,
        c.Comment(
            f"One instance of the program, caller-owned. An initialised {p.name}_t stays at "
            f"one\naddress until {p.name}Free: its model points into it."
            + (f"\n{_loop(p).instance_doc}" if _loop(p).instance_doc else "")
        ),
        c.Struct(p.name, tuple(instance_fields)),
    ]
    for doc, function in _api(p).values():
        items += [c.Comment(doc), function]
    # a guard of its own namespace: <P>_H could be a framework header's (TENSOR_H)
    return c.File((c.Guard(f"ODT_IR2C_{p.prefix}_H", tuple(items)),))


def _wiring_fields(p: _Program) -> tuple[c.Param, ...]:
    """A DAG's CSR input table: graphBegin's caller storage, which the model points into."""
    if p.chain:
        return ()
    starts = c.Binary("+", _define(p, "NUM_LAYERS"), c.Int(1))
    return (
        c.Param(c.Type("uint16_t"), "inputStart", dims=(starts,)),
        c.Param(c.Type("uint16_t"), "inputIds", dims=(_define(p, "NUM_EDGES"),)),
    )


def _weights(p: _Program) -> list[c.Item]:
    items: list[c.Item] = []
    for layer in p.layers:
        for w in (layer.weight, layer.bias):
            if w is None:
                continue
            dims: c.Expr = c.Int(w.shape[0])
            for d in w.shape[1:]:
                dims = c.Binary("*", dims, c.Int(d))
            values = c.Init(tuple(c.Float(v) for v in w.values))
            items += [
                c.Comment(f"{w.label}: [{', '.join(str(d) for d in w.shape)}]"),
                c.Var(c.Type("float", const=True), w.symbol, values, (dims,), static=True),
            ]
    return items


def _fail(p: _Program, message: str, *args: c.Expr) -> tuple[c.Stmt, ...]:
    """Print and exit whatever the debug level: bad caller data is no debug detail."""
    return (
        _call("fprintf", c.Id("stderr"), c.Str(f"{p.name}Init: {message}\n"), *args),
        _call("exit", c.Int(1)),
    )


def _one_hot(p: _Program) -> c.Function:
    """The one-hot rows the C cross-entropy trains on, built from a split's class
    indices; the split is external input, so every item and label is checked."""
    split, name, i = c.Id("split"), c.Id("name"), c.Id("i")
    items, labels, rows = c.Id("items"), c.Id("labels"), c.Id("rows")
    item, label, cls = c.Id("item"), c.Id("label"), c.Id("cls")

    def arrow(base: c.Expr, field: str) -> c.Expr:
        return c.Member(base, field, arrow=True)

    size = arrow(labels, "size")
    dims = arrow(arrow(item, "shape"), "dimensions")
    bad_item = c.Binary("!=", arrow(arrow(item, "quantization"), "type"), c.Id("FLOAT32"))
    bad_item = c.Binary("||", bad_item, c.Binary(
        "!=", arrow(arrow(item, "shape"), "numberOfDimensions"), c.Int(len(p.item_shape), "u")
    ))
    for d, extent in enumerate(p.item_shape):
        bad_item = c.Binary("||", bad_item, c.Binary(
            "!=", c.Index(dims, c.Int(d)), c.Int(extent, "u")
        ))
    bad_label = c.Binary(
        "||",
        c.Binary("!=", arrow(arrow(label, "quantization"), "type"), c.Id("INT32")),
        c.Binary("!=", c.Call("calcNumberOfElementsByTensor", (label,)), c.Int(1, "u")),
    )
    out_of_range = c.Binary(
        "||",
        c.Binary("<", cls, c.Int(0)),
        c.Binary(">=", c.Cast(c.Type("size_t"), cls), c.Id("classes")),
    )
    row = c.Call("initTensor", (
        c.Call("buildOwnedShape", (_ref(c.Id("classes")), c.Int(1))),
        c.Call("quantizationInitFloat"),
        NULL,
    ))
    loop_body = (
        c.Var(_ptr("tensor_t"), "item", c.Index(arrow(items, "array"), i)),
        c.If(bad_item, _fail(p, f"item %zu of split %s is not a {_item_text(p)} tensor",
                             i, name)),
        c.Var(_ptr("tensor_t"), "label", c.Index(arrow(labels, "array"), i)),
        c.If(bad_label, _fail(p, "label %zu of split %s is not one INT32 class index",
                              i, name)),
        c.Var(c.Type("int32_t", const=True), "cls", c.Index(
            c.Cast(_ptr("int32_t", const=True), arrow(label, "data")), c.Int(0)
        )),
        c.If(out_of_range, _fail(p, "label %zu of split %s is %ld, outside [0, %zu)",
                                 i, name, c.Cast(c.Type("long"), cls), c.Id("classes"))),
        c.Comment("initTensor zero-fills the row"),
        c.Var(_ptr("tensor_t"), "row", row),
        c.ExprStmt(c.Assign(
            c.Index(c.Cast(_ptr("float"), arrow(c.Id("row"), "data")), cls), c.Float(1.0)
        )),
        c.ExprStmt(c.Assign(c.Index(arrow(rows, "array"), i), c.Id("row"))),
    )
    body = (
        c.Var(_ptr("tensorArray_t", const=True), "items", arrow(split, "items")),
        c.Var(_ptr("tensorArray_t", const=True), "labels", arrow(split, "labels")),
        c.If(c.Binary("!=", arrow(items, "size"), size),
             _fail(p, "split %s has %zu items but %zu labels", name, arrow(items, "size"),
                   size)),
        c.Var(c.Type("size_t", const=True), "classes", _define(p, "NUM_CLASSES")),
        c.Var(_ptr("tensorArray_t"), "rows",
              c.Call("reserveMemory", (c.SizeOf(c.Type("tensorArray_t")),))),
        c.ExprStmt(c.Assign(arrow(rows, "array"), c.Call("reserveMemory", (
            c.Binary("*", size, c.SizeOf(_ptr("tensor_t"))),
        )))),
        c.ExprStmt(c.Assign(arrow(rows, "size"), size)),
        c.For(c.Var(c.Type("size_t"), "i", c.Int(0)), c.Binary("<", i, size),
              c.Unary("++", i), loop_body),
        c.Return(rows),
    )
    params = (c.Param(_ptr("dataset_t", const=True), "split"),
              c.Param(_ptr("char", const=True), "name"))
    return c.Function(_ptr("tensorArray_t"), f"{p.name}OneHotLabels", params, body,
                      static=True)


def _layer_stmts(index: int, node: NodeView, layer: LayerC,
                 load: tuple[c.Expr, c.Expr] | None = None) -> list[c.Stmt]:
    """Build one layer with its init key; ``load`` overrides the keep weights it then
    takes (a later stage takes the carried ones)."""
    slot = c.Index(_h("layers"), c.Int(index))
    stmts: list[c.Stmt] = [c.Comment(f"{node.name}: {node.type}")]
    if layer.key is not None:
        key, key_index = layer.key
        init_key = c.Call("trainingRngInitKey", (_ref(_h("rng")), c.Int(key_index)))
        stmts.append(c.Var(c.Type("rngKey_t", const=True), key, init_key))
    if layer.quant is not None:
        stmts += [c.Comment("its own profile: SYM_INT32 forward over FLOAT32 parameters, "
                            "requantized below"),
                  layer.quant.profile]
    stmts.append(c.ExprStmt(c.Assign(slot, layer.build)))
    if load is not None:
        stmts.append(_call("layerLoadWeights", slot, *load))
    elif layer.weight is not None:
        def data(w: Weight | None) -> c.Expr:
            # layerLoadWeights only reads, through a non-const pointer
            return NULL if w is None else c.Cast(_ptr("float"), c.Id(w.symbol))
        stmts.append(_call("layerLoadWeights", slot, data(layer.weight), data(layer.bias)))
    if layer.quant is not None:
        config = c.Member(c.Member(slot, "config", arrow=True), layer.quant.config, arrow=True)
        for field, obj in layer.quant.requantize:
            param = c.Member(c.Member(config, field, arrow=True), "param", arrow=True)
            stmts.append(_call("requantizeTensorInPlace", param, _h(object_field(obj))))
    return stmts


def _init(p: _Program) -> c.Function:
    data = c.Id("data")
    body: list[c.Stmt] = [
        _call("trainingRngInit", _ref(_h("rng")), _define(p, "SEED")),
        c.ExprStmt(c.Assign(_h("float32Q"), c.Call("quantizationInitFloat"))),
        _call("layerQuantInitUniform", _ref(_h("lq")), _h("float32Q")),
    ]
    for o in p.objects:
        body.append(c.ExprStmt(c.Assign(_h(object_field(o.name)), c.Call(
            "quantizationInitSym", (c.Int(o.bits, "u"), c.Id(o.rounding))
        ))))
    for index, (node, layer) in enumerate(zip(p.nodes, p.layers, strict=True)):
        body += _layer_stmts(index, node, layer)
    body += _model(p)
    for s in p.splits:
        given = c.Member(data, s.name, arrow=True)
        one_hot = c.Init((
            c.Designated("items", c.Member(given, "items", arrow=True)),
            c.Designated("labels", c.Call(f"{p.name}OneHotLabels", (given, c.Str(s.name)))),
        ))
        body.append(c.ExprStmt(c.Assign(_set(s.name), c.CompoundLiteral(
            c.Type("dataset_t"), one_hot
        ))))
    for index, s in enumerate(p.splits):
        batch = _define(p, "BATCH") if index == 0 else c.Int(s.batch)
        size = c.Member(c.Member(_set(s.name), "items"), "size", arrow=True)
        body.append(c.ExprStmt(c.Assign(_loader(s.name), c.Call("dataLoaderInit", (
            c.Id("npyDatasetSample"), _ref(_set(s.name)), size, batch, NULL, NULL,
            _bool(s.shuffle), _bool(True),
        )))))
    body += _optimizer(p)
    body += _loop(p).init
    return _with_body(_api(p)["Init"][1], body)


def _optimizer(p: _Program) -> list[c.Stmt]:
    update = c.CompoundLiteral(c.Type("arithmetic_t"), c.Init((
        c.Designated("type", c.Id("ARITH_FLOAT32")),
        c.Designated("roundingMode", c.Id("HALF_AWAY")),
    )))
    create = c.Call("sgdMCreateOptim", (
        _define(p, "LR"), _define(p, "MOMENTUM"), _define(p, "WEIGHT_DECAY"),
        _ref(_h("model")), c.Id("momentumQ"), update,
    ))
    return [
        c.Comment("the optimizer clones this config per state and does not keep it"),
        c.Var(_ptr("quantization_t"), "momentumQ", c.Call("quantizationInitFloat")),
        c.ExprStmt(c.Assign(_h("optimizer"), create)),
        _call("freeQuantization", c.Id("momentumQ")),
    ]


def _build_stage(p: _Program, k: int) -> tuple[c.Stmt, ...]:
    """Stage k's layers, each parameter layer loading its carried weights, then the wiring."""
    layers = _stage_layers(p.nodes, p.freezes[k - 1])
    loads = {slot.index: carry_args(slot) for slot in p.carry}
    stmts: list[c.Stmt] = []
    for index, (node, layer) in enumerate(zip(p.nodes, layers, strict=True)):
        stmts += _layer_stmts(index, node, layer, loads.get(index))
    return (*stmts, *_model(p))


def _teardown(p: _Program) -> list[c.Stmt]:
    """The optimizer, then the layers last to first: what Init and a stage switch built."""
    body: list[c.Stmt] = [
        c.Comment("the layers own their parameters; the optimizer only borrowed them"),
        _call("freeOptim", _h("optimizer")),
    ]
    for index in reversed(range(len(p.layers))):
        body.append(_call(p.layers[index].free, c.Index(_h("layers"), c.Int(index))))
    return body


def _model(p: _Program) -> list[c.Stmt]:
    """``h->model`` over the built layers: MODEL_CHAIN for a chain, else the wiring,
    one graphNode or graphMerge line per node by index."""
    if p.chain:
        return [c.ExprStmt(c.Assign(
            _h("model"), c.Call("MODEL_CHAIN", (_h("layers"), _define(p, "NUM_LAYERS")))
        ))]
    graph = _ref(c.Id("graph"))

    def buffer(index: int) -> c.Expr:
        return c.Id("GRAPH_INPUT") if index == 0 else c.Int(index)

    stmts: list[c.Stmt] = [
        c.Comment("the wiring: buffer 0 is the input, buffer j + 1 the output of node j"),
        c.Var(c.Type("graphBuilder_t"), "graph"),
        _call("graphBegin", graph, _h("layers"), _h("inputStart"), _h("inputIds"),
              _define(p, "NUM_LAYERS"), _define(p, "NUM_EDGES")),
    ]
    for index, node in enumerate(p.nodes):
        add = "graphMerge" if len(node.inputs) == 2 else "graphNode"
        stmts.append(_call(add, graph, c.Index(_h("layers"), c.Int(index)),
                           *(buffer(i) for i in node.inputs)))
    stmts.append(c.ExprStmt(c.Assign(_h("model"), c.Call("graphFinish", (graph,)))))
    return stmts


def _loop(p: _Program) -> LoopC:
    eval_split = p.roles.get("eval")
    loss = c.Init((
        c.Designated("funcType", c.Id("CROSS_ENTROPY")),
        c.Designated("backwardReduction", c.Id(_REDUCTIONS[p.loss["backward_reduction"]])),
        c.Designated("classWeights", NULL),
    ))
    context = TrainContext(
        name=p.name,
        prefix=p.prefix,
        loss=loss,
        train_loader=_loader(p.roles["train"]),
        eval_loader=NULL if eval_split is None else _loader(eval_split),
        reshuffle=p.splits[0].reshuffle,
        carry=p.carry,
        carry_floats=p.carry_floats,
        teardown=tuple(_teardown(p)),
        build=lambda k: _build_stage(p, k),
        optimizer=tuple(_optimizer(p)),
    )
    return LOOPS[p.loop["kind"]](p.loop, context)


def _evaluate(p: _Program) -> c.Function:
    stats = c.Call("evaluationEpochWithMetrics", (
        _ref(_h("model")), c.Id("CROSS_ENTROPY"), _loader(p.roles["test"]),
        c.Id("inferenceWithLoss"), c.Id("REDUCTION_MEAN"), c.Int(0),
    ))
    return _with_body(_api(p)["Evaluate"][1], [c.Return(stats)])


def _predict(p: _Program) -> c.Function:
    scores, best, k = c.Id("scores"), c.Id("best"), c.Id("k")
    # batchViewOf takes a non-const sample but only reads it
    view = c.Call("batchViewOf", (_ref(c.Id("view")), c.Cast(_ptr("tensor_t"), c.Id("item"))))
    body = [
        c.Var(c.Type("batchView_t"), "view"),
        c.Var(_ptr("tensor_t"), "output", c.Call("inference", (_ref(_h("model")), view))),
        c.Var(_ptr("float", const=True), "scores",
              c.Cast(_ptr("float", const=True), c.Member(c.Id("output"), "data", arrow=True))),
        c.Var(c.Type("size_t"), "best", c.Int(0)),
        c.For(
            c.Var(c.Type("size_t"), "k", c.Int(1)),
            c.Binary("<", k, _define(p, "NUM_CLASSES")),
            c.Unary("++", k),
            (c.If(c.Binary(">", c.Index(scores, k), c.Index(scores, best)),
                  (c.ExprStmt(c.Assign(best, k)),)),),
        ),
        _call("freeTensor", c.Id("output")),
        c.Return(c.Cast(c.Type("int32_t"), best)),
    ]
    return _with_body(_api(p)["Predict"][1], body)


def _free(p: _Program) -> c.Function:
    body = _teardown(p)
    for s in reversed(p.splits):
        body.append(_call("freeDataLoader", _loader(s.name)))
    for s in reversed(p.splits):
        body.append(_call("freeTensorArray", c.Member(_set(s.name), "labels")))
    for o in reversed(p.objects):
        body.append(_call("freeQuantization", _h(object_field(o.name))))
    body.append(_call("freeQuantization", _h("float32Q")))
    return _with_body(_api(p)["Free"][1], body)


def _with_body(prototype: c.Function, body: list[c.Stmt]) -> c.Function:
    return c.Function(prototype.ret, prototype.name, prototype.params, tuple(body))


_SOURCE_HEADERS = (
    "BatchView.h", "CalculateGradsSequential.h", "DataLoaderApi.h",
    "InferenceApi.h", "NPYLoaderApi.h", "OptimizerApi.h", "QuantizationApi.h", "SgdApi.h",
    "StorageApi.h", "TensorApi.h",
)


def _source(p: _Program) -> c.File:
    keeps = any(layer.weight is not None for layer in p.layers)
    loop = _loop(p)
    headers = sorted({
        *_SOURCE_HEADERS,
        *(layer.header for layer in p.layers),
        *(layer.quant.header for layer in p.layers if layer.quant is not None),
        *(("LayerWeightsApi.h",) if keeps else ()),
        *(() if p.chain else ("ModelGraphApi.h",)),
        *loop.headers,
    })
    train = _with_body(_api(p)["Train"][1], list(loop.body))
    return c.File((
        c.Define("SOURCE_FILE", c.Str(p.name)),
        c.Comment(f"Generated by odt.ir2c from the IR program {p.name}. Do not edit."),
        c.Include(f"{p.name}.h"),  # first: the header must stand on its own
        c.Include("stdio.h", system=True),
        c.Include("stdlib.h", system=True),
        *(c.Include(h) for h in headers),
        *_weights(p),
        c.Comment(
            "The one-hot rows the C cross-entropy trains on, from a split's class indices.\n"
            "The split is the caller's data, so every item and label is checked here."
        ),
        _one_hot(p),
        _init(p),
        *loop.functions,
        train,
        _evaluate(p),
        _predict(p),
        _free(p),
    ))
