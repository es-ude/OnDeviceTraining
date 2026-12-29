"""ir2c's generated training program: the tiny golden, the HAR build lines that must
match examples/har_classifier/train_c.c, and the IRs the generator refuses."""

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

from odt.ir import Ir
from odt.ir2c import GeneratedC, Ir2cError, generate
from odt.ir2c import ctree as c
from odt.ir2c.__main__ import main
from odt.ir2c.generate import program_files

from .programs import Tiny, har_ir, tiny_ir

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


def test_cli_reads_a_saved_ir_into_the_golden(tmp_path: Path) -> None:
    # a saved IR comes back with its mappings in key order (bias before weight, test
    # before train): the C must not depend on that order
    tiny_ir(Tiny()).save(tmp_path / "tiny.ir.json")
    assert main([str(tmp_path / "tiny.ir.json"), "--out", str(tmp_path / "out")]) == 0
    for suffix in ("h", "c"):
        written = (tmp_path / "out" / "tiny" / f"tiny.{suffix}").read_text()
        assert written == (GOLDENS / f"tiny.{suffix}").read_text()


def test_cli_reports_a_refusal_without_a_traceback(tmp_path: Path, capsys) -> None:
    tiny_ir(Tiny(), test_split=False).save(tmp_path / "tiny.ir.json")
    assert main([str(tmp_path / "tiny.ir.json"), "--out", str(tmp_path)]) == 2
    assert capsys.readouterr().err.startswith("ir2c: tiny/loop: ")
    assert not (tmp_path / "tiny").exists()


def _file_scope(items):
    for item in items:
        if isinstance(item, c.Guard):
            yield from _file_scope(item.items)
        else:
            yield item


def test_no_mutable_file_scope_state() -> None:
    # every instance's state lives in the caller's <p>_t, so two instances never share any
    header, source = program_files(tiny_ir(Tiny()), "tiny")
    items = [*_file_scope(header.items), *_file_scope(source.items)]
    variables = [i for i in items if isinstance(i, c.Var)]
    assert variables, "the keep weights are file-scope arrays"
    for v in variables:
        assert v.static and v.type.const and v.type.pointers == 0, v.name
    public = {f"tiny{f}" for f in ("Init", "Train", "Evaluate", "Predict", "Free")}
    for f in (i for i in items if isinstance(i, c.Function) and i.body is not None):
        assert f.name in public or f.static, f.name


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
        "flatten, linear, maxpool1d, relu, softmax)"
    )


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


def test_refuses_a_node_off_the_chain() -> None:
    # MODEL_CHAIN wires node j to node j - 1's output; a node reading an older buffer
    # (a dead branch, a skip without an ADD) would be wired wrongly
    ir = tiny_ir(Tiny())
    model = ir["tiny/model"]
    fc = model.nodes["fc"].attributes
    training = fc["training"] | cir.attribute(inputs=(3,))
    graphs = dict(ir)
    graphs["tiny/model"] = model.add_node("fc", fc | cir.attribute(training=training))
    with pytest.raises(Ir2cError, match=r"^tiny/model/fc: reads buffers \[3\]; .*chains only"):
        generate(Ir(graphs), "tiny")


def test_refuses_a_loop_without_a_test_split() -> None:
    with pytest.raises(Ir2cError, match="^tiny/loop: .*test split"):
        generate(tiny_ir(Tiny(), test_split=False), "tiny")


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
