"""ir2c's generated training program: the tiny and residual goldens, the HAR build lines
that must match examples/har_classifier/train_c.c and train_c_residual.c, and the IRs the
generator refuses."""

import json
import os
import re
from collections import OrderedDict
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

from elasticai.creator import ir as cir

from odt import builder as b
from odt.ir import Ir, IrError, header_names, kinds, load, validate
from odt.ir.shapes import MODULE_SHAPES
from odt.ir2c import GeneratedC, Ir2cError, generate
from odt.ir2c import ctree as c
from odt.ir2c.__main__ import main
from odt.ir2c.generate import program_files
from odt.ir2c.layers import EMITTERS

from .programs import (
    Tiny,
    TinyResidual,
    har_ft_ir,
    har_ir,
    har_res_ir,
    har_sym_ir,
    tiny_ft_ir,
    tiny_ir,
    tiny_sym_ir,
)

GOLDENS = Path(__file__).parent / "goldens"
REGEN = os.environ.get("ODT_IR2C_REGEN") == "1"


def _check_golden(generated: GeneratedC) -> None:
    for suffix, text in (("h", generated.h), ("c", generated.c)):
        path = GOLDENS / f"{generated.name}.{suffix}"
        if REGEN:
            path.parent.mkdir(exist_ok=True)
            path.write_text(text)
        assert text == path.read_text(), f"{path.name} differs; ODT_IR2C_REGEN=1 rewrites it"


def test_tiny_golden() -> None:
    generated = generate(tiny_ir(Tiny()), "tiny")
    assert generated.name == "tiny"
    _check_golden(generated)


def test_residual_golden() -> None:
    generated = generate(_residual_ir(), "residual")
    _check_golden(generated)


def test_finetune_golden() -> None:
    _check_golden(generate(tiny_ft_ir(), "tinyFt"))


def test_sym_golden() -> None:
    _check_golden(generate(tiny_sym_ir(), "tinySym"))


def _residual_ir() -> Ir:
    return tiny_ir(TinyResidual(), name="residual")


_GOLDEN_IRS = {
    "tiny": lambda: tiny_ir(Tiny()),
    "residual": _residual_ir,
    "tinyFt": tiny_ft_ir,
    "tinySym": tiny_sym_ir,
}


@pytest.mark.parametrize("name", sorted(_GOLDEN_IRS))
def test_cli_reads_a_saved_ir_into_the_golden(name: str, tmp_path: Path) -> None:
    # a saved IR comes back with its mappings in key order (bias before weight, test
    # before train): the C must not depend on that order
    _GOLDEN_IRS[name]().save(tmp_path / f"{name}.ir.json")
    assert main([str(tmp_path / f"{name}.ir.json"), "--out", str(tmp_path / "out")]) == 0
    for suffix in ("h", "c"):
        written = (tmp_path / "out" / name / f"{name}.{suffix}").read_text()
        assert written == (GOLDENS / f"{name}.{suffix}").read_text()


_BUILDER_IRS = _GOLDEN_IRS | {
    "har": har_ir,
    "harSym": har_sym_ir,
    "harFt": har_ft_ir,
    "harRes": har_res_ir,
}


@pytest.mark.parametrize("name", sorted(_BUILDER_IRS))
def test_every_builder_program_validates_as_saved(name: str, tmp_path: Path) -> None:
    # validate derives every node's shape from its module's attributes, creator's shape
    # inference wrote the builder's: the two agree on every program, as ir2c's CLI reads it
    _BUILDER_IRS[name]().save(tmp_path / f"{name}.ir.json")
    validate(load(tmp_path / f"{name}.ir.json"))


@pytest.mark.parametrize(
    ("graph", "attribute", "value", "message"),
    [
        ("tiny/loop", "epochs", "3", f"tiny/loop: epochs '3' is not an int in [1, {2**32 - 1}]"),
        ("tiny/program", "seed", 1.5, f"tiny/program: seed 1.5 is not an int in [0, {2**64 - 1}]"),
        ("tiny/optimizer", "lr", 1e39, "tiny/optimizer: lr 1e+39 is not a finite float32 > 0"),
    ],
)
def test_cli_reports_a_hand_edited_value_without_a_traceback(
    graph: str, attribute: str, value, message: str, tmp_path: Path, capsys
) -> None:
    # the file is external input: a value the C cannot take is refused before any C is
    # written, not met by the generator
    path = tmp_path / "tiny.ir.json"
    tiny_ir(Tiny()).save(path)
    document = json.loads(path.read_text())
    document["graphs"][graph]["attributes"][attribute] = value
    path.write_text(json.dumps(document))
    assert main([str(path), "--out", str(tmp_path)]) == 2
    assert capsys.readouterr().err == f"ir2c: {message}\n"
    assert not (tmp_path / "tiny").exists()


def _delete_program(graphs: dict) -> None:
    del graphs["tiny/program"]


def _retype_program(graphs: dict) -> None:
    graphs["tiny/program"]["attributes"]["type"] = "module"


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (_delete_program, "tiny/data: belongs to no program (there is no tiny/program)"),
        (_retype_program, "tiny/program: type is 'module', expected 'program'"),
    ],
    ids=["deleted", "retyped"],
)
def test_cli_validates_an_ir_whose_program_graph_is_gone(
    edit, message: str, tmp_path: Path, capsys
) -> None:
    # with no program graph there is no program to generate: the IR is refused all the same
    path = tmp_path / "tiny.ir.json"
    tiny_ir(Tiny()).save(path)
    document = json.loads(path.read_text())
    edit(document["graphs"])
    path.write_text(json.dumps(document))
    assert main([str(path), "--out", str(tmp_path / "out")]) == 2
    assert capsys.readouterr().err == f"ir2c: {message}\n"
    assert not (tmp_path / "out").exists()


def test_cli_refuses_an_ir_without_programs(tmp_path: Path, capsys) -> None:
    path = tmp_path / "empty.ir.json"
    path.write_text(json.dumps({"format": "odt-ir", "version": 1, "graphs": {}}))
    assert main([str(path), "--out", str(tmp_path / "out")]) == 2
    assert capsys.readouterr().err == f"ir2c: {path}: holds no program\n"
    assert not (tmp_path / "out").exists()


def test_cli_takes_an_empty_program_name_as_a_name(tmp_path: Path, capsys) -> None:
    # an unset shell variable in --program "$P" must not generate every program
    path = tmp_path / "tiny.ir.json"
    tiny_ir(Tiny()).save(path)
    assert main([str(path), "--out", str(tmp_path / "out"), "--program", ""]) == 2
    assert capsys.readouterr().err == (
        "ir2c: /program: the IR has no program '' (programs: tiny)\n"
    )
    assert not (tmp_path / "out").exists()


def _file_scope(items):
    for item in items:
        if isinstance(item, c.Guard):
            yield from _file_scope(item.items)
        else:
            yield item


# the struct fields and parameters every generated header has, whatever its IR
_FIXED_HEADER_NAMES = frozenset(
    {"rng", "float32Q", "lq", "layers", "inputStart", "inputIds", "model", "optimizer",
     "stage", "carry", "h", "data", "onEpoch", "ctx", "item"}
)


@pytest.mark.parametrize("name", sorted(_GOLDEN_IRS))
def test_validate_counts_every_name_the_header_declares(name: str) -> None:
    # validate refuses programs whose headers would clash by these names: a name the
    # header declares and validate does not count lets a clash through
    ir = _GOLDEN_IRS[name]()
    idents, macros, fields = header_names(ir, name)
    header, _ = program_files(ir, name)
    (guard,) = header.items
    assert guard.name in macros
    for item in _file_scope(header.items):
        if isinstance(item, c.Define):
            assert item.name in macros
        elif isinstance(item, c.Struct):
            assert {item.name, f"{item.name}_t"} <= idents
            assert {f.name for f in item.fields} <= fields | _FIXED_HEADER_NAMES
        elif isinstance(item, c.Function):
            assert item.name in idents
            assert {param.name for param in item.params} <= _FIXED_HEADER_NAMES


@pytest.mark.parametrize("name", sorted(_GOLDEN_IRS))
def test_no_mutable_file_scope_state(name: str) -> None:
    # every instance's state lives in the caller's <p>_t, so two instances never share any;
    # a finetune's between-stage weights too
    header, source = program_files(_GOLDEN_IRS[name](), name)
    items = [*_file_scope(header.items), *_file_scope(source.items)]
    variables = [i for i in items if isinstance(i, c.Var)]
    assert variables, "the keep weights are file-scope arrays"
    for v in variables:
        assert v.static and v.type.const and v.type.pointers == 0, v.name
    public = {f"{name}{f}" for f in ("Init", "Train", "Evaluate", "Predict", "Free")}
    for f in (i for i in items if isinstance(i, c.Function) and i.body is not None):
        assert f.name in public or f.static, f.name


def test_graph_storage_lives_in_instance() -> None:
    # the model of a DAG points into its CSR arrays: one pair per instance, in residual_t
    header, source = program_files(_residual_ir(), "residual")
    (instance,) = [i for i in _file_scope(header.items)
                   if isinstance(i, c.Struct) and i.name == "residual"]
    fields = {f.name: f for f in instance.fields}
    assert fields["inputStart"].type == c.Type("uint16_t")
    assert fields["inputIds"].type == c.Type("uint16_t")
    file_scope = {i.name for i in _file_scope(source.items) if isinstance(i, c.Var)}
    assert not file_scope & {"layers", "inputStart", "inputIds"}
    text = _one_line(c.render(source))
    assert ("graphBegin(&graph, h->layers, h->inputStart, h->inputIds, RESIDUAL_NUM_LAYERS, "
            "RESIDUAL_NUM_EDGES);") in text


def test_chain_keeps_model_chain() -> None:
    # a chain needs no CSR arrays: MODEL_CHAIN's model is train_c.c's
    generated = generate(tiny_ir(Tiny()), "tiny")
    assert "inputStart" not in generated.h
    assert "graphBegin" not in generated.c
    assert "h->model = MODEL_CHAIN(h->layers, TINY_NUM_LAYERS);" in generated.c


def _one_line(text: str) -> str:
    """``text`` as the printer writes it when it fits one line."""
    text = re.sub(r"([({])\s+", r"\1", re.sub(r"\s+", " ", text))
    return text.replace(", }", "}").replace(",}", "}")


def _layer_call(text: str, factory: str) -> str:
    """The one ``factory(...)`` statement in ``text``, on one line."""
    (call,) = re.findall(rf"{factory}\((?:.|\n)*?\);", text)
    return _one_line(call)


def test_frozen_node_emits_trainable_false() -> None:
    module = Tiny()
    module.conv.requires_grad_(False)
    text = generate(tiny_ir(module), "tiny").c
    assert ".trainable = TRAINABLE_FALSE" in _layer_call(text, "conv1dLayerInit")
    assert "trainable" not in _layer_call(text, "linearLayerInit")


def test_init_source_emits_no_weight_arrays() -> None:
    text = generate(tiny_ir(Tiny(), weights="init"), "tiny").c
    assert "static const float" not in text
    assert "layerLoadWeights" not in text
    # the factories draw from the same keys either way
    assert "trainingRngInitKey(&h->rng, 0)" in text
    assert "trainingRngInitKey(&h->rng, 4)" in text


def _with_node_type(ir: Ir, node: str, kind: str) -> Ir:
    """``ir`` with one node's IR type (and its module graph's) changed to ``kind``."""
    graphs = dict(ir)
    model = graphs["tiny/model"]
    graphs["tiny/model"] = model.add_node(
        node, model.nodes[node].attributes | cir.attribute(type=kind)
    )
    module = graphs[f"tiny/model/{node}"]
    graphs[f"tiny/model/{node}"] = module.with_attributes(
        module.attributes | cir.attribute(type=kind)
    )
    return Ir(graphs)


def test_unknown_node_type_error_lists_supported() -> None:
    ir = _with_node_type(tiny_ir(Tiny()), "relu", "x")
    with pytest.raises(Ir2cError) as err:
        generate(ir, "tiny")
    assert str(err.value) == (
        "tiny/model/relu: IR type 'x' has no C emitter (supported: avgpool1d, conv1d, "
        "flatten, function, linear, maxpool1d, relu, softmax)"
    )


def test_every_module_type_with_c_has_a_shape_rule() -> None:
    # a type with an emitter but no shape rule would keep its stated shape, which sizes the
    # C (<p>Predict's class count, a MaxPool's argmax buffer) unchecked
    modules = EMITTERS.keys() - {"function"}
    assert MODULE_SHAPES.keys() == kinds.MODULE_ATTRIBUTES.keys() == modules


def _with_attribute(ir: Ir, key: str, **changes) -> Ir:
    graphs = dict(ir)
    graphs[key] = graphs[key].with_attributes(
        graphs[key].attributes | cir.attribute(changes)
    )
    return Ir(graphs)


@pytest.mark.parametrize(
    ("key", "changes", "reason"),
    [
        ("tiny/quant", {"default": "SYM"}, "default 'SYM'"),
        ("tiny/optimizer", {"algorithm": "adamw"}, "algorithm 'adamw'"),
        ("tiny/optimizer", {"state_q": "BFP"}, "state_q 'BFP'"),
        ("tiny/loss", {"fn": "mse"}, "fn 'mse'"),
        ("tiny/loop", {"kind": "steps"}, "kind 'steps'"),
        ("tiny/model/conv", {"padding_mode": "circular"}, "padding_mode 'circular'"),
        ("tiny/model/pool", {"ceil_mode": True}, "ceil_mode True"),
    ],
)
def test_refuses_what_it_has_no_c_for(key: str, changes: dict, reason: str) -> None:
    ir = _with_attribute(tiny_ir(Tiny()), key, **changes)
    with pytest.raises(Ir2cError, match=f"^{key}: .*{reason}"):
        generate(ir, "tiny")


def _sequential(*names: str) -> nn.Sequential:
    layers = (nn.Conv1d(2, 3, 3, padding=1), nn.ReLU(), nn.AvgPool1d(4), nn.Flatten(),
              nn.Linear(3, 2))
    if not names:
        return nn.Sequential(*layers)
    return nn.Sequential(OrderedDict(zip(names, layers, strict=True)))


def test_sequential_children_get_c_safe_stems() -> None:
    # torch2ir names nn.Sequential children _0, _1, ...; _0Weight at file scope is reserved
    ir = tiny_ir(_sequential())
    assert ir["tiny/model"].attributes["order"][0] == "_0"
    header, source = program_files(ir, "tiny")
    names = [i.name for i in (*_file_scope(header.items), *_file_scope(source.items))
             if isinstance(i, (c.Var, c.Function))]
    assert {"n_0Weight", "n_0Bias", "n_4Weight", "n_4Bias"} <= set(names)
    assert not [n for n in names if n.startswith("_")]
    assert "const rngKey_t n_0Key = trainingRngInitKey(&h->rng, 0);" in c.render(source)


def test_refuses_two_nodes_with_one_c_stem() -> None:
    ir = tiny_ir(_sequential("_0", "n_0", "pool", "flatten", "fc"))
    with pytest.raises(Ir2cError, match="^tiny/model/n_0: its C stem 'n_0' is node '_0''s too"):
        generate(ir, "tiny")


def _with_inputs(ir: Ir, program: str, node: str, inputs: tuple[int, ...]) -> Ir:
    model = ir[f"{program}/model"]
    attributes = model.nodes[node].attributes
    training = attributes["training"] | cir.attribute(inputs=inputs)
    graphs = dict(ir)
    graphs[f"{program}/model"] = model.add_node(
        node, attributes | cir.attribute(training=training)
    )
    return Ir(graphs)


@pytest.mark.parametrize(
    ("program", "node", "inputs", "message"),
    [
        # graphFinish exits on each of these at run time; ir2c names the node instead. The
        # pool reads the conv's [1, 3, 4] where it read the relu's, of the same shape
        ("tiny", "pool", (1,), r"tiny/model/relu: its output \(buffer 2\) is read by no node"),
        ("tiny", "relu", (2,), r"tiny/model/relu: reads buffer 2, which is not produced "
                               r"before it \(node j reads buffers 0 to j\)"),
        ("tiny", "relu", (0, 1), r"tiny/model/relu: reads 2 buffers; a relu node reads 1"),
        ("residual", "add", (2,), r"residual/model/add: reads 1 buffer; an ADD node reads 2"),
    ],
)
def test_refuses_a_wiring_graph_finish_refuses(
    program: str, node: str, inputs: tuple[int, ...], message: str
) -> None:
    module = Tiny() if program == "tiny" else TinyResidual()
    ir = _with_inputs(tiny_ir(module, name=program), program, node, inputs)
    with pytest.raises(Ir2cError, match=f"^{message}$"):
        generate(ir, program)


def _wiring(text: str) -> list[tuple[int, ...]]:
    """The buffers each graphNode/graphMerge line wires, in node order."""
    lines = re.findall(r"graph(?:Node|Merge)\(&graph, h->layers\[\d+\], ([^;]*)\);", text)
    return [tuple(0 if a == "GRAPH_INPUT" else int(a) for a in args.split(", "))
            for args in lines]


@pytest.mark.parametrize("inputs", [(2, 3), (3, 2)])
def test_wiring_reads_the_ir_inputs_in_order(inputs: tuple[int, int]) -> None:
    # the merge's operand order is the IR's (fx argument order: self.conv2(x) + x reads 3, 2),
    # never sorted: a float ADD may not care, a quantized one and its backward do
    ir = _with_inputs(_residual_ir(), "residual", "add", inputs)
    model = ir["residual/model"]
    expected = [tuple(model.nodes[n].attributes["training"]["inputs"])
                for n in model.attributes["order"]]
    assert expected[3] == inputs
    assert _wiring(c.render(program_files(ir, "residual")[1])) == expected


def test_refuses_a_function_other_than_add() -> None:
    model = _residual_ir()["residual/model"]
    add = model.nodes["add"].attributes
    training = add["training"] | cir.attribute(odt_type="MUL")
    graphs = dict(_residual_ir())
    graphs["residual/model"] = model.add_node("add", add | cir.attribute(training=training))
    with pytest.raises(Ir2cError) as err:
        generate(Ir(graphs), "residual")
    assert str(err.value) == "residual/model/add: function 'MUL' has no C emitter (supported: ADD)"


def test_refuses_a_function_other_than_add_before_counting_its_buffers() -> None:
    # the arity of a function is its name's: a MUL reading one buffer is no ADD short of one
    ir = _with_inputs(tiny_ir(TinyResidual(), name="residual"), "residual", "add", (3,))
    model = ir["residual/model"]
    add = model.nodes["add"].attributes
    training = add["training"] | cir.attribute(odt_type="MUL")
    graphs = dict(ir)
    graphs["residual/model"] = model.add_node("add", add | cir.attribute(training=training))
    with pytest.raises(Ir2cError) as err:
        generate(Ir(graphs), "residual")
    assert str(err.value) == "residual/model/add: function 'MUL' has no C emitter (supported: ADD)"


def test_loop_without_eval_trains_without_evaluation() -> None:
    generated = generate(tiny_ir(Tiny(), eval_split=False), "tiny")
    assert "const dataset_t *val;" not in generated.h
    assert "valLoader" not in generated.h + generated.c
    assert "h->trainLoader, NULL, h->optimizer" in _layer_call(generated.c, "trainingRun")


def test_train_reads_shuffle_and_reduction_from_the_ir() -> None:
    text = generate(tiny_ir(Tiny(), shuffle=False, reduction="sum"), "tiny").c
    assert "dataLoaderSetReshufflePerEpoch(h->trainLoader, false);" in text
    loader = _layer_call(text, "h->trainLoader = dataLoaderInit")
    assert loader.endswith("TINY_BATCH, NULL, NULL, false, true);")
    assert ".backwardReduction = REDUCTION_SUM," in text


class _Conv(nn.Module):
    def __init__(self, length: int, **conv) -> None:
        super().__init__()
        self.conv = nn.Conv1d(2, 3, kernel_size=3, **conv)
        out = self.conv(torch.zeros(1, 2, length)).shape[-1]
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(3 * out, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.flatten(self.conv(x)))


@pytest.mark.parametrize(
    ("conv", "fields"),
    [
        # train_c.c's SAME: symmetric k // 2 at stride 1 is what C SAME pads
        ({"padding": 1}, ".padding = SAME,"),
        ({"padding": 2, "dilation": 2}, ".padding = SAME, .dilation = 2,"),
        ({"padding": 2}, ".padding = EXPLICIT, .paddingAmount = 2,"),
        # C SAME pads asymmetrically at stride 2, PyTorch symmetrically
        ({"padding": 1, "stride": 2}, ".stride = 2, .padding = EXPLICIT, .paddingAmount = 1,"),
        ({"padding": 0, "bias": False}, ".kernelSize = 3, .bias = BIAS_FALSE,"),
    ],
)
def test_conv1d_padding(conv: dict, fields: str) -> None:
    text = generate(tiny_ir(_Conv(8, **conv), item_shape=(2, 8)), "tiny").c
    call = _layer_call(text, "conv1dLayerInit")
    assert fields in call
    if conv["padding"] == 0:
        assert ".padding" not in call


def test_har_build_matches_train_c(tmp_path: Path) -> None:
    generated = generate(har_ir(), "har")
    h, text = generated.h, _one_line(generated.c)
    for define in (
        "HAR_NUM_CLASSES 6u",
        "HAR_NUM_LAYERS 12u",
        "HAR_EPOCHS 20u",
        "HAR_BATCH 64u",
        "HAR_LR 0.01f",
        "HAR_MOMENTUM 0.9f",
        "HAR_WEIGHT_DECAY 0.0f",
        "HAR_SEED 42u",
    ):
        assert f"#define {define}\n" in h
    # examples/har_classifier/train_c.c buildModel, layer by layer
    expected = [
        "conv1dLayerInit(&(conv1dInit_t){.inChannels = 9, .outChannels = 16, "
        ".kernelSize = 7, .padding = SAME, .weightInit.key = &conv1Key}, &h->lq)",
        "reluLayerInit(&h->lq)",
        "maxPool1dLayerInit(&(maxPool1dInit_t){.kernelSize = 2, .stride = 2, "
        ".inputChannels = 16, .inputLength = 128}, &h->lq)",
        "conv1dLayerInit(&(conv1dInit_t){.inChannels = 16, .outChannels = 32, "
        ".kernelSize = 5, .padding = SAME, .weightInit.key = &conv2Key}, &h->lq)",
        "reluLayerInit(&h->lq)",
        "maxPool1dLayerInit(&(maxPool1dInit_t){.kernelSize = 2, .stride = 2, "
        ".inputChannels = 32, .inputLength = 64}, &h->lq)",
        "conv1dLayerInit(&(conv1dInit_t){.inChannels = 32, .outChannels = 64, "
        ".kernelSize = 3, .padding = SAME, .weightInit.key = &conv3Key}, &h->lq)",
        "reluLayerInit(&h->lq)",
        "avgPool1dLayerInit(&(avgPool1dInit_t){.kernelSize = 32, .stride = 32}, &h->lq)",
        "flattenLayerInit()",
        "linearLayerInit(&(linearInit_t){.inFeatures = 64, .outFeatures = 6, "
        ".weightInit.key = &fcKey}, &h->lq)",
        "softmaxLayerInit(&h->lq)",
    ]
    built = re.findall(r"h->layers\[(\d+)\] = (.*?);", text)
    assert [int(i) for i, _ in built] == list(range(12))
    assert [call for _, call in built] == expected
    keys = re.findall(r"const rngKey_t (\w+) = trainingRngInitKey\(&h->rng, (\d+)\)", text)
    assert keys == [("conv1Key", "0"), ("conv2Key", "3"), ("conv3Key", "6"), ("fcKey", "10")]
    # rng first, the optimizer last, over the whole model
    assert text.index("trainingRngInit(&h->rng, HAR_SEED)") < text.index("h->layers[0] =")
    assert text.index("h->model = MODEL_CHAIN(h->layers, HAR_NUM_LAYERS)") < text.index(
        "sgdMCreateOptim(HAR_LR, HAR_MOMENTUM, HAR_WEIGHT_DECAY, &h->model, momentumQ, "
        "(arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY})"
    )
    generated.write(tmp_path)
    assert {p.name for p in tmp_path.iterdir()} == {"har.h", "har.c"}


def test_har_res_build_matches_train_c_residual() -> None:
    generated = generate(har_res_ir(), "harRes")
    h, text = generated.h, _one_line(generated.c)
    assert "#define HARRES_NUM_LAYERS 12u\n" in h
    assert "#define HARRES_NUM_EDGES 13u\n" in h
    # examples/har_classifier/train_c_residual.c buildModel: each weight init draws the key
    # of its node index; the ADD is node 6, so fc draws 10
    keys = re.findall(r"const rngKey_t (\w+) = trainingRngInitKey\(&h->rng, (\d+)\)", text)
    assert keys == [("conv1Key", "0"), ("conv2Key", "3"), ("conv3Key", "5"), ("fcKey", "10")]
    built = re.findall(r"h->layers\[(\d+)\] = (\w+)\(", text)
    assert [int(i) for i, _ in built] == list(range(12))
    assert [f for _, f in built] == [
        "conv1dLayerInit", "reluLayerInit", "maxPool1dLayerInit", "conv1dLayerInit",
        "reluLayerInit", "conv1dLayerInit", "addLayerInit", "reluLayerInit",
        "avgPool1dLayerInit", "flattenLayerInit", "linearLayerInit", "softmaxLayerInit",
    ]
    # one wiring line per node, after every layer is built; pool1 (buffer 3) is the ADD's
    # first operand and conv3 (buffer 6) its second: train_c_residual's x + y
    wiring = re.findall(r"graph(Node|Merge)\(&graph, h->layers\[(\d+)\], ([^;]*)\);", text)
    assert wiring == [
        ("Node", "0", "GRAPH_INPUT"), ("Node", "1", "1"), ("Node", "2", "2"),
        ("Node", "3", "3"), ("Node", "4", "4"), ("Node", "5", "5"), ("Merge", "6", "3, 6"),
        ("Node", "7", "7"), ("Node", "8", "8"), ("Node", "9", "9"), ("Node", "10", "10"),
        ("Node", "11", "11"),
    ]
    assert text.index("h->layers[11] =") < text.index("graphBegin(") < text.index(
        "h->model = graphFinish(&graph);") < text.index("sgdMCreateOptim(")
    assert "freeAddLayer(h->layers[6]);" in text


def test_ir2c_does_not_import_torch() -> None:
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "import odt.ir2c, odt.ir2c.__main__, sys; assert 'torch' not in sys.modules",
        ],
        check=True,
    )


def _body(text: str, signature: str) -> str:
    """The body of the function defined with ``signature`` in ``text``."""
    start = text.index(signature + " {\n")
    return text[start:text.index("\n}\n", start)]


def _calls(body: str) -> list[tuple[str, str]]:
    """The calls of the body's top-level statements in order, as (function, arguments on
    one line); a layer's build ``h->layers[i] = factory(...)`` as (factory, its arguments).
    Nested blocks (an ``if``) are skipped."""
    statements, current = [], None
    for line in body.split("\n")[1:]:
        if current is not None:
            current += " " + line.strip()
        elif line.startswith("    ") and not line.startswith("     "):
            current = line.strip()
        if current is not None and current.endswith(";"):
            statements.append(current)
            current = None
        elif current is not None and current.startswith(("/*", "}", "if (")):
            current = None
    calls = []
    for stmt in statements:
        stmt = _one_line(stmt.removesuffix(";"))
        if m := re.match(r"h->layers\[\d+\] = (\w+)\((.*)\)$", stmt):
            calls.append((m[1], m[2]))
        elif m := re.match(r"(?:return |[^=(]+ = )?(\w+)\((.*)\)$", stmt):
            calls.append((m[1], m[2]))
    return calls


def test_finetune_golden_stage_switch() -> None:
    # train_c_finetune.c's switch, with the weights moved in memory: every parameter layer
    # is read out before anything is freed, the model is rebuilt with stage 2's frozen
    # flags, takes back exactly what was read, and only then gets its new optimizer
    text = generate(tiny_ft_ir(), "tinyFt").c
    calls = _calls(_body(text, "static void tinyFtStage2(tinyFt_t *h)"))
    names = [f for f, _ in calls]
    carried = ["h->layers[0], h->carry, h->carry + 18", "h->layers[4], h->carry + 21, "
               "h->carry + 27"]
    assert [a for f, a in calls if f == "layerReadWeights"] == carried
    assert [a for f, a in calls if f == "layerLoadWeights"] == carried
    frees = ["freeSoftmaxLayer", "freeLinearLayer", "freeFlattenLayer", "freeAvgPool1dLayer",
             "freeReluLayer", "freeConv1dLayer"]
    builds = ["conv1dLayerInit", "reluLayerInit", "avgPool1dLayerInit", "flattenLayerInit",
              "linearLayerInit", "softmaxLayerInit"]
    assert names == [
        "layerReadWeights", "layerReadWeights", "freeOptim", *frees,
        "trainingRngInitKey", "conv1dLayerInit", "layerLoadWeights", *builds[1:4],
        "trainingRngInitKey", "linearLayerInit", "layerLoadWeights", "softmaxLayerInit",
        "MODEL_CHAIN", "quantizationInitFloat", "sgdMCreateOptim", "freeQuantization",
    ]
    (conv,) = [a for f, a in calls if f == "conv1dLayerInit"]
    (linear,) = [a for f, a in calls if f == "linearLayerInit"]
    assert ".trainable = TRAINABLE_FALSE" in conv
    assert "trainable" not in linear
    # Init builds stage 1: nothing frozen
    assert "TRAINABLE_FALSE" not in _body(text, "void tinyFtInit(tinyFt_t *h, const "
                                                "tinyFtData_t *data)")
    # stage 1 runs on Init's model, then the switch, then stage 2, under one rng
    train = [f if f != "trainingRun" else f"trainingRun {a.split(', ')[5]}"
             for f, a in _calls(_body(text, "trainingRunResult_t tinyFtTrain(tinyFt_t *h, "
                                            "epochCallbackFn_t onEpoch, void *ctx)"))]
    assert train[train.index("trainingRun TINYFT_STAGE1_EPOCHS"):] == [
        "trainingRun TINYFT_STAGE1_EPOCHS", "tinyFtStage2", "trainingRun TINYFT_STAGE2_EPOCHS",
    ]


def test_finetune_carry_lives_in_the_instance() -> None:
    generated = generate(tiny_ft_ir(), "tinyFt")
    # conv [3, 2, 3] + [3], fc [2, 3] + [2]
    assert "#define TINYFT_CARRY_FLOATS 29u\n" in generated.h
    assert "    float carry[TINYFT_CARRY_FLOATS];\n" in generated.h
    assert "#define TINYFT_STAGE1_EPOCHS 2u\n#define TINYFT_STAGE2_EPOCHS 1u\n" in generated.h
    # the carry makes the instance as large as the model's parameters: no MCU stack holds it
    instance = generated.h[generated.h.index("/* One instance"):generated.h.index("typedef struct tinyFt {")]
    assert "TINYFT_CARRY_FLOATS floats" in instance
    assert "static storage, not an MCU stack" in instance
    assert "static storage" not in generate(tiny_ir(Tiny()), "tiny").h


def test_har_ft_build_matches_train_c_finetune() -> None:
    # train_c_finetune.c: no per-epoch reshuffle, stage 2 builds conv1..conv3 with
    # TRAINABLE_FALSE (the head stays trainable) from the same init keys, then loads the
    # weights stage 1 trained
    generated = generate(har_ft_ir(), "harFt")
    h, text = generated.h, generated.c
    for define in ("HARFT_NUM_STAGES 2u", "HARFT_STAGE1_EPOCHS 20u", "HARFT_STAGE2_EPOCHS 20u",
                   "HARFT_CARRY_FLOATS 10214u"):
        assert f"#define {define}\n" in h
    assert "dataLoaderSetReshufflePerEpoch(h->trainLoader, false);" in text
    switch = _calls(_body(text, "static void harFtStage2(harFt_t *h)"))
    assert [("TRAINABLE_FALSE" in a) for f, a in switch if f == "conv1dLayerInit"] == [True] * 3
    assert [("TRAINABLE_FALSE" in a) for f, a in switch if f == "linearLayerInit"] == [False]
    keys = [a for f, a in switch if f == "trainingRngInitKey"]
    assert keys == ["&h->rng, 0", "&h->rng, 3", "&h->rng, 6", "&h->rng, 10"]


@pytest.mark.parametrize(
    ("stages", "reason"),
    [
        ("all", "stages must be a non-empty list of stages"),
        ((), "stages must be a non-empty list of stages"),
        (({"epochs": 1},), "stage 1 needs freeze"),
        (({"epochs": 0, "freeze": ()},), f"stage 1: epochs 0 is not an int in [1, {2**32 - 1}]"),
        (({"epochs": 1, "freeze": ("conv", 3)},), "stage 1: freeze must be a list of node names"),
    ],
)
def test_validate_refuses_a_hand_edited_stage(stages, reason: str) -> None:
    # the IR file is external input: generate validates what the builder would have refused
    ir = _with_attribute(tiny_ft_ir(), "tinyFt/loop", stages=stages)
    with pytest.raises(IrError, match=f"^tinyFt/loop: {re.escape(reason)}$"):
        generate(ir, "tinyFt")


# examples/har_classifier/train_c_sym.c symLayerQuant (SYM_WIRES=0, SYM_BWD=0): SYM_INT32
# forward, FLOAT32 backward math, FLOAT32 wires and grads, FLOAT32 parameter storage until
# the requantize
_SYM_LAYER_QUANT = (
    "{.forwardMath = {.type = ARITH_SYM_INT32, .roundingMode = HALF_AWAY}, "
    ".weightGradMath = {.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY}, "
    ".biasGradMath = {.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY}, "
    ".propLossMath = {.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY}, "
    ".outputQ = h->float32Q, .propLossQ = h->float32Q, .weightStorage = h->float32Q, "
    ".biasStorage = h->float32Q, .weightGradAccMode = OUT_ACC_DYNAMIC_RESCALE, "
    ".biasGradAccMode = OUT_ACC_DYNAMIC_RESCALE}"
)


def test_sym_golden_requantizes_after_load() -> None:
    # the factories build FLOAT32 parameters only: conv is built over FLOAT32 storage with
    # its own layerQuant_t, takes its kept weights, then both go to packed SYM, all before
    # the optimizer snapshots the parameter formats
    text = generate(tiny_sym_ir(), "tinySym").c
    init = _body(text, "void tinySymInit(tinySym_t *h, const tinySymData_t *data)")
    calls = _calls(init)
    names = [f for f, _ in calls]
    assert names[:4] == ["trainingRngInit", "quantizationInitFloat", "layerQuantInitUniform",
                         "quantizationInitSym"]
    assert calls[3][1] == "8u, HALF_AWAY"
    assert "h->sym8Q = quantizationInitSym(8u, HALF_AWAY);" in init
    start = names.index("conv1dLayerInit")
    assert names[start:start + 4] == ["conv1dLayerInit", "layerLoadWeights",
                                      "requantizeTensorInPlace", "requantizeTensorInPlace"]
    assert calls[start][1].endswith(", &convLq")
    assert [a for f, a in calls if f == "requantizeTensorInPlace"] == [
        "h->layers[0]->config->conv1d->weights->param, h->sym8Q",
        "h->layers[0]->config->conv1d->bias->param, h->sym8Q",
    ]
    assert names.index("requantizeTensorInPlace") < names.index("sgdMCreateOptim")
    assert f"layerQuant_t convLq = {_SYM_LAYER_QUANT};" in _one_line(init)
    # the other layers keep the shared FLOAT32 profile
    assert _layer_call(text, "linearLayerInit").endswith(", &h->lq);")
    header = generate(tiny_sym_ir(), "tinySym").h
    assert "    quantization_t *sym8Q;\n" in header
    free = _calls(_body(text, "void tinySymFree(tinySym_t *h)"))
    assert free[-2:] == [("freeQuantization", "h->sym8Q"), ("freeQuantization", "h->float32Q")]


def test_har_sym_quantizes_conv2_alone() -> None:
    text = _one_line(generate(har_sym_ir(), "harSym").c)
    built = re.findall(r"h->layers\[(\d+)\] = \w+\((.*?)\);", text)
    profiles = [args.rpartition(", ")[2] for _, args in built]
    # conv2 is node 3; flatten (node 9) takes no profile
    assert profiles == ["&h->lq"] * 3 + ["&conv2Lq"] + ["&h->lq"] * 5 + [""] + ["&h->lq"] * 2
    assert re.findall(r"requantizeTensorInPlace\(([^;]*)\);", text) == [
        "h->layers[3]->config->conv1d->weights->param, h->sym8Q",
        "h->layers[3]->config->conv1d->bias->param, h->sym8Q",
    ]
    # init: built from conv2's key, no load, requantized before the next layer is built
    assert (text.index("trainingRngInitKey(&h->rng, 3)") < text.index("h->layers[3] =")
            < text.index("requantizeTensorInPlace(") < text.index("h->layers[4] ="))


def test_sym_bias_free_node_requantizes_its_weight_alone() -> None:
    module = Tiny()
    module.conv = nn.Conv1d(2, 3, kernel_size=3, padding=1, bias=False)
    text = generate(tiny_ir(module, quantize={"conv": b.sym(4, "HALF_EVEN")}), "tiny").c
    assert re.findall(r"requantizeTensorInPlace\(([^;]*)\);", text) == [
        "h->layers[0]->config->conv1d->weights->param, h->sym4HalfEvenQ",
    ]
    assert "h->sym4HalfEvenQ = quantizationInitSym(4u, HALF_EVEN);" in text


def _with_quant(ir: Ir, **changes) -> Ir:
    quant = ir["tinySym/model/conv"].attributes["quant"] | cir.attribute(changes)
    return _with_attribute(ir, "tinySym/model/conv", quant=quant)


@pytest.mark.parametrize(
    ("ir", "message"),
    [
        (lambda: _with_attribute(tiny_sym_ir(), "tinySym/quant", objects={
            "sym8": {"kind": "SYM", "bits": 8, "rounding": "HALF_AWAY"},
            "bfp8": {"kind": "BFP"}}),
         "tinySym/quant: object 'bfp8' of kind 'BFP' has no C emitter yet (ir2c emits SYM)"),
        (lambda: _with_quant(tiny_sym_ir(), forward_math="FLOAT32"),
         "tinySym/model/conv: quant forward_math 'FLOAT32' has no C emitter yet "
         "(ir2c emits 'SYM_INT32')"),
        (lambda: _with_quant(tiny_sym_ir(), wires="sym8"),
         "tinySym/model/conv: quant wires 'sym8' has no C emitter yet (ir2c emits 'f32')"),
        (lambda: _with_quant(tiny_sym_ir(), grads="sym8"),
         "tinySym/model/conv: quant grads 'sym8' has no C emitter yet (ir2c emits 'f32')"),
        (lambda: _with_quant(_with_attribute(tiny_sym_ir(), "tinySym/quant", objects={
            "float32": {"kind": "SYM", "bits": 8, "rounding": "HALF_AWAY"}}),
            weight="float32", bias="float32"),
         "tinySym/quant: object 'float32' would take the field float32Q, the FLOAT32 "
         "profile's"),
    ],
    ids=["object-kind", "forward-math", "wires", "grads", "field-clash"],
)
def test_refuses_a_quant_it_has_no_c_for(ir, message: str) -> None:
    with pytest.raises(Ir2cError) as err:
        generate(ir(), "tinySym")
    assert str(err.value) == message
