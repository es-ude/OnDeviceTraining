"""The HAR training program written through the builders: keys, order, init keys,
kept weights and the refusals that keep an unusable model out of the IR."""

import math
import re
import struct
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

import pytest
import torch
from torch import nn

from elasticai.creator import ir as cir

from examples.har_classifier.train_pytorch import HarModel
from odt import builder as b
from odt.ir import IrError, load, validate
from odt.providers.errors import UnsupportedLayerError

TRACED = (
    "conv1",
    "relu1",
    "pool1",
    "conv2",
    "relu2",
    "pool2",
    "conv3",
    "relu3",
    "gap",
    "flatten",
    "fc",
)


def _har(
    module: nn.Module | None = None, weights: str = "keep", name: str = "har"
) -> b.Program:
    """The train_c.c recipe: batch 64, SGD lr 0.01 momentum 0.9, seed 42."""
    p = b.Program(name, seed=42)
    net = p.model("model", module or HarModel(), input_shape=(9, 128))
    net.weights(weights)
    data = p.data(
        b.dataset(item_shape=(9, 128), labels=b.class_index(6)),
        batch=64,
    )
    p.loss(b.cross_entropy(net))
    p.optimizer(b.sgd(net, lr=0.01, momentum=0.9))
    p.loop(b.epoch_loop(epochs=20, train=data.train, eval=data.val, test=data.test))
    return p


def test_har_program_graphs() -> None:
    ir = _har().finish()
    modules = {f"har/model/{n}" for n in (*TRACED, "loss_softmax")}
    parts = {
        f"har/{k}"
        for k in ("program", "model", "quant", "loss", "optimizer", "data", "loop")
    }
    assert set(ir) == modules | parts
    data = ir["har/data"].attributes
    assert data["item_shape"] == (9, 128)
    labels = {"given": "class_index", "as": "one_hot", "classes": 6}
    assert data["labels"] == cir.attribute(labels)
    train = {"batch": 64, "shuffle": True, "reshuffle_per_epoch": True}
    evaluate = {"batch": 1, "shuffle": False, "reshuffle_per_epoch": False}
    assert data["splits"] == cir.attribute(
        train=train | {"drop_last": True},
        val=evaluate | {"drop_last": True},
        test=evaluate | {"drop_last": True},
    )
    loop = ir["har/loop"].attributes
    assert (loop["kind"], loop["epochs"]) == ("epoch", 20)
    assert (loop["train"], loop["eval"], loop["test"]) == (
        "har/data:train",
        "har/data:val",
        "har/data:test",
    )
    opt = ir["har/optimizer"].attributes
    assert (opt["algorithm"], opt["lr"], opt["momentum"], opt["weight_decay"]) == (
        "sgd",
        0.01,
        0.9,
        0.0,
    )
    assert ir["har/program"].attributes["seed"] == 42


def test_har_order_and_key_indices() -> None:
    ir = _har().finish()
    model = ir["har/model"]
    assert model.attributes["order"] == (*TRACED, "loss_softmax")
    key_index = {
        key.removeprefix("har/model/"): g.attributes["init"]["key_index"]
        for key, g in ir.items()
        if key.startswith("har/model/") and "init" in g.attributes
    }
    # examples/har_classifier/train_c.c buildModel: initKey0/3/6/10
    assert key_index == {"conv1": 0, "conv2": 3, "conv3": 6, "fc": 10}
    # the loss-added Softmax is last and feeds the output with the logits' shape
    (into_output,) = model.predecessors["output"].values()
    assert model.predecessors["output"].keys() == {"loss_softmax"}
    assert into_output["shape"] == (1, 6)
    assert ir["har/model/loss_softmax"].attributes["origin"] == "loss"


def _f32_bits(values) -> list[int]:
    return [struct.unpack("<I", struct.pack("<f", v))[0] for v in values]


def test_keep_params_round_trip_bit_exact(tmp_path) -> None:
    module = HarModel()
    ir = _har(module).finish()
    ir.save(tmp_path / "har.ir.json")
    loaded = load(tmp_path / "har.ir.json")
    validate(loaded)
    assert loaded == ir
    state = module.state_dict()
    for name in ("conv1", "conv2", "conv3", "fc"):
        params = loaded[f"har/model/{name}"].attributes["params"]
        assert set(params) == {"weight", "bias"}
        for param in ("weight", "bias"):
            tensor = state[f"{name}.{param}"]
            assert params[param]["shape"] == tuple(tensor.shape)
            assert _f32_bits(params[param]["values"]) == _f32_bits(
                tensor.flatten().tolist()
            )


def test_init_source_stores_no_params() -> None:
    ir = _har(weights="init").finish()
    for name in ("conv1", "conv2", "conv3", "fc"):
        attributes = ir[f"har/model/{name}"].attributes
        assert attributes["init"]["source"] == "init"
        assert "params" not in attributes


class _GeluHar(HarModel):
    def __init__(self) -> None:
        super().__init__()
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(self.act(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.gap(self.relu3(self.conv3(x)))
        return self.fc(self.flatten(x))


def test_refuses_gelu_naming_module() -> None:
    with pytest.raises(UnsupportedLayerError) as err:
        _har(_GeluHar())
    message = str(err.value)
    assert message.startswith("har/model/act:")
    assert "gelu" in message.lower()


def test_refuses_weight_norm_without_keyerror() -> None:
    module = HarModel()
    module.conv2 = nn.utils.parametrizations.weight_norm(
        nn.Conv1d(16, 32, kernel_size=5, padding=2)
    )
    with pytest.raises(UnsupportedLayerError) as err:
        _har(module)
    message = str(err.value)
    assert message.startswith("har/model/conv2:")
    assert "no ODT C layer path yet" in message
    assert not isinstance(err.value.__cause__, KeyError)
    assert err.value.__suppress_context__


# The provider refuses the parametrizations weight_norm, so only the deprecated one
# reaches the builder's own refusals; its deprecation warning is expected.
_OLD_WEIGHT_NORM = pytest.mark.filterwarnings(
    r"ignore:`torch\.nn\.utils\.weight_norm` is deprecated:FutureWarning"
)


def _weight_normed_har() -> HarModel:
    module = HarModel()
    module.conv2 = nn.utils.weight_norm(nn.Conv1d(16, 32, kernel_size=5, padding=2))
    return module


def _buffered_relu_har() -> HarModel:
    module = HarModel()
    module.relu2.register_buffer("scale", torch.tensor(1.0))
    return module


@_OLD_WEIGHT_NORM
@pytest.mark.parametrize(
    "make, node, held",
    [
        (_weight_normed_har, "conv2", "conv1d also holds weight_g, weight_v"),
        (_buffered_relu_har, "relu2", "relu also holds scale"),
    ],
    ids=["reparametrized-weight", "float-buffer"],
)
def test_keep_refuses_state_other_than_weight_and_bias(make, node: str, held: str) -> None:
    # keep writes only weight and bias into the IR: the C would lose the rest
    p = _har(make())
    with pytest.raises(
        IrError,
        match=f"^har/model/{node}: weights 'keep' carries only weight and bias; this {held}$",
    ):
        p.finish()


@_OLD_WEIGHT_NORM
def test_init_refuses_a_weight_normed_conv() -> None:
    # the C conv draws and trains a plain weight: weight_g and weight_v would be dropped
    p = _har(_weight_normed_har(), weights="init")
    with pytest.raises(IrError, match="^har/model/conv2: .*weight_g, weight_v"):
        p.finish()


class _BatchNormHar(HarModel):
    def __init__(self) -> None:
        super().__init__()
        self.bn = nn.BatchNorm1d(16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(self.relu1(self.bn(self.conv1(x))))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.gap(self.relu3(self.conv3(x)))
        return self.fc(self.flatten(x))


def test_init_keeps_accepting_batchnorm_buffers() -> None:
    # running_mean and running_var are buffers, which init leaves to the C layer
    ir = _har(_BatchNormHar(), weights="init").finish()
    attributes = ir["har/model/bn"].attributes
    assert attributes["init"]["source"] == "init"
    assert "params" not in attributes


@pytest.mark.parametrize("name", ["for", "1har", "model"])
def test_refuses_bad_program_name(name: str) -> None:
    with pytest.raises(IrError, match=f"^{name}/program: program name '{name}'"):
        b.Program(name, seed=42)


def test_refuses_a_program_name_whose_macro_is_a_framework_constant() -> None:
    # every program's header defines <P>_LR: STEP_LR would rewrite the framework's
    # lrSchedulerType_t constant; refused here, not after the parts are set
    with pytest.raises(IrError) as err:
        b.Program("step", seed=42)
    assert str(err.value) == (
        "step/program: program name 'step' would make ir2c's step.h define STEP_LR, which "
        "the framework or C library headers use already"
    )


def test_finish_refuses_nonfinite_keep_weight() -> None:
    module = HarModel()
    with torch.no_grad():
        module.fc.weight[2, 5] = math.nan
    p = _har(module)
    with pytest.raises(IrError, match="^har/model/fc: .*not a finite float32$"):
        p.finish()


def test_refuses_c_keyword_module_name() -> None:
    # a node name becomes part of generated C symbols
    module = nn.Sequential()
    module.add_module("static", nn.Conv1d(9, 6, kernel_size=128))
    module.add_module("flatten", nn.Flatten())
    with pytest.raises(IrError, match="^har/model/static: node name 'static' is a C"):
        b.Program("har", seed=42).model("model", module, input_shape=(9, 128))


class _SharedRelu(nn.Module):
    """One stateless ReLU module called twice: two nodes, one module graph."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv1d(9, 4, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(128)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(4, 6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(self.relu(self.conv(x)))
        return self.fc(self.relu(self.flatten(x)))


def test_key_index_counts_every_node_of_a_shared_module() -> None:
    ir = _har(_SharedRelu()).finish()
    assert ir["har/model"].attributes["order"] == (
        "conv",
        "relu",
        "pool",
        "flatten",
        "relu_1",
        "fc",
        "loss_softmax",
    )
    assert "har/model/relu_1" not in ir
    assert ir["har/model/fc"].attributes["init"]["key_index"] == 5


class _Dilated(nn.Module):
    """A TCN-style front: a stride-2 dilated conv, then a dilated pool whose stride is
    neither 1 nor its window. [9, 128] -> conv [4, 62] -> pool [4, 29]."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv1d(9, 4, kernel_size=3, stride=2, dilation=2)
        self.pool = nn.MaxPool1d(kernel_size=3, stride=2, dilation=2)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(4 * 29, 6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.flatten(self.pool(self.conv(x))))


def test_finish_accepts_strided_dilated_windows() -> None:
    # validate derives each window's length with its stride and dilation: a shape rule
    # dropping either would refuse the lengths creator states here, as for any dilated TCN
    _har(_Dilated()).finish()


def _program_with(loop=None, quantize=None, **data) -> b.Program:
    p = b.Program("har", seed=42)
    net = p.model("model", HarModel(), input_shape=(9, 128))
    if quantize is not None:
        net.quantize(quantize)
    split = p.data(
        b.dataset(item_shape=(9, 128), labels=b.class_index(6)), batch=64, **data
    )
    p.loss(b.cross_entropy(net))
    p.optimizer(b.sgd(net, lr=0.01, momentum=0.9))
    p.loop(loop(split) if loop else b.epoch_loop(epochs=1, train=split.train, test=split.test))
    return p


@pytest.mark.parametrize("role", ["eval", "test"])
def test_finish_refuses_evaluating_on_the_train_split(role: str) -> None:
    # trainingRun needs distinct loaders; the eval split would also inherit the
    # train batch and shuffle
    p = _program_with(
        lambda d: b.epoch_loop(epochs=1, train=d.train, **({"test": d.test} | {role: d.train}))
    )
    with pytest.raises(IrError, match=f"^har/loop: {role} names the train split"):
        p.finish()


def test_no_reshuffle_without_shuffle() -> None:
    ir = _program_with(shuffle=False).finish()
    train = ir["har/data"].attributes["splits"]["train"]
    assert (train["shuffle"], train["reshuffle_per_epoch"]) == (False, False)


def test_data_refuses_an_explicit_reshuffle_without_shuffle() -> None:
    # the default follows shuffle; an explicit True asks for what the loader cannot do
    p = b.Program("har", seed=42)
    with pytest.raises(
        IrError,
        match="^har/data: reshuffle_per_epoch True needs shuffle True: an unshuffled split "
        "keeps its order every epoch$",
    ):
        p.data(
            b.dataset(item_shape=(9, 128), labels=b.class_index(6)),
            batch=64,
            shuffle=False,
            reshuffle_per_epoch=True,
        )


@pytest.mark.parametrize("role", ["train", "eval", "test"])
def test_loop_refuses_the_data_handle_for_a_split(role: str) -> None:
    p = b.Program("har", seed=42)
    data = p.data(b.dataset(item_shape=(9, 128), labels=b.class_index(6)), batch=64)
    refs = {"train": data.train, "test": data.test} | {role: data}
    with pytest.raises(
        IrError,
        match=f"^har/loop: {role} takes a split of har/data \\(its \\.train, \\.val, \\.test or "
        "\\.split\\(name\\)\\), not the DataHandle itself$",
    ):
        p.loop(b.epoch_loop(epochs=1, **refs))


def _finetune(freeze: tuple[str, ...] = ("conv1", "conv2", "conv3")):
    """train_c_finetune.c's two stages: the whole model, then the head with the convs frozen."""
    return lambda d: b.finetune_loop(
        stages=[b.stage(epochs=2), b.stage(epochs=2, freeze=freeze)],
        train=d.train,
        eval=d.val,
        test=d.test,
    )


def test_finetune_loop_stores_its_stages(tmp_path) -> None:
    ir = _program_with(_finetune()).finish()
    loop = ir["har/loop"].attributes
    assert loop["kind"] == "finetune"
    assert "epochs" not in loop
    assert loop["stages"] == (
        cir.attribute(epochs=2, freeze=()),
        cir.attribute(epochs=2, freeze=("conv1", "conv2", "conv3")),
    )
    ir.save(tmp_path / "har.ir.json")
    assert load(tmp_path / "har.ir.json") == ir


@pytest.mark.parametrize(
    ("freeze", "reason"),
    [
        (("conv1", "conv9"), "stage 2 freezes 'conv9', which is no node of har/model"),
        (("relu1",), "stage 2 freezes 'relu1', which has no parameters"),
    ],
)
def test_finetune_refuses_unknown_freeze_node(freeze: tuple[str, ...], reason: str) -> None:
    p = _program_with(_finetune(freeze))
    with pytest.raises(IrError, match=f"^har/loop: {reason}$"):
        p.finish()


@pytest.mark.parametrize(
    ("stages", "reason"),
    [
        ((), "a finetune loop needs at least one stage"),
        ((b.stage(epochs=0),), f"stage 1: epochs 0 is not an int in \\[1, {2**32 - 1}\\]"),
        ((b.stage(epochs=1, freeze=("fc", "fc")),), "stage 1 freezes 'fc' twice"),
    ],
)
def test_finetune_refuses_bad_stages(stages, reason: str) -> None:
    p = b.Program("har", seed=42)
    with pytest.raises(IrError, match=f"^har/loop: {reason}$"):
        p.loop(b.finetune_loop(stages=stages, train="har/data:train", test="har/data:test"))


def test_finetune_refuses_a_stage_that_freezes_every_parameter_layer() -> None:
    # the C optimizer exits on a model with nothing to train, after the stages before it
    p = _program_with(_finetune(("conv1", "conv2", "conv3", "fc")))
    with pytest.raises(
        IrError, match="^har/loop: stage 2 freezes every parameter layer; nothing would train$"
    ):
        p.finish()


def test_epoch_loop_refuses_a_model_frozen_everywhere() -> None:
    module = HarModel()
    module.requires_grad_(False)
    p = _har(module)
    with pytest.raises(
        IrError,
        match="^har/loop: every parameter layer of har/model is frozen; nothing would train$",
    ):
        p.finish()


def test_loops_take_a_test_split() -> None:
    # <p>Evaluate reports the test split: ir2c has no C for a loop without one
    with pytest.raises(TypeError, match="'test'"):
        b.epoch_loop(epochs=1, train="har/data:train")
    with pytest.raises(TypeError, match="'test'"):
        b.finetune_loop([b.stage(epochs=1)], train="har/data:train")


@pytest.mark.parametrize("make", [b.stage, b.StageSpec])
def test_stage_refuses_a_string_freeze(make) -> None:
    with pytest.raises(TypeError, match="not the string 'conv1'"):
        make(epochs=2, freeze="conv1")



def test_a_model_without_parameter_layers_is_valid() -> None:
    # the C optimizer accepts a parameter-free model; only an all-frozen one exits
    p = b.Program("har", seed=42)
    net = p.model("model", nn.Sequential(nn.Flatten()), input_shape=(1, 6))
    data = p.data(b.dataset(item_shape=(1, 6), labels=b.class_index(6)), batch=2)
    p.loss(b.cross_entropy(net))
    p.optimizer(b.sgd(net, lr=0.01))
    p.loop(b.epoch_loop(epochs=1, train=data.train, test=data.test))
    validate(p.finish())


def test_quantize_writes_quant_objects() -> None:
    ir = _program_with(quantize={"conv2": b.sym(8)}).finish()
    sym8 = {"kind": "SYM", "bits": 8, "rounding": "HALF_AWAY"}
    assert ir["har/quant"].attributes["objects"] == cir.attribute(sym8=sym8)
    assert ir["har/quant"].attributes["default"] == "FLOAT32"
    assert ir["har/model/conv2"].attributes["quant"] == cir.attribute(
        forward_math="SYM_INT32", weight="sym8", bias="sym8", wires="f32", grads="f32"
    )
    # every other node keeps the FLOAT32 default
    for name in ("conv1", "conv3", "fc", "relu1"):
        assert "quant" not in ir[f"har/model/{name}"].attributes


def test_quantize_names_one_object_per_setting() -> None:
    spec = {"conv1": b.sym(8), "conv2": b.sym(8, "HALF_EVEN"), "fc": b.sym(4)}
    ir = _program_with(quantize=spec).finish()
    objects = ir["har/quant"].attributes["objects"]
    assert set(objects) == {"sym8", "sym8HalfEven", "sym4"}
    assert objects["sym8HalfEven"]["rounding"] == "HALF_EVEN"
    assert ir["har/model/conv2"].attributes["quant"]["weight"] == "sym8HalfEven"
    assert ir["har/model/fc"].attributes["quant"]["bias"] == "sym4"


def test_quantize_refuses_non_gemm_node() -> None:
    with pytest.raises(
        IrError,
        match=r"^har/model/relu1: quantize takes the GEMM-family nodes \(conv1d, linear\), "
        r"not a relu$",
    ):
        _program_with(quantize={"relu1": b.sym(8)})


def test_quantize_refuses_an_unknown_node() -> None:
    with pytest.raises(IrError, match="^har/model/conv9: quantize names no node of har/model$"):
        _program_with(quantize={"conv9": b.sym(8)})


@pytest.mark.parametrize(
    ("spec", "reason"),
    [
        (b.sym(1), "bits 1 is not an int in [2, 12]"),
        (b.sym(13), "bits 13 is not an int in [2, 12]"),
        (b.sym(8, "SR_HALF_AWAY"), "rounding 'SR_HALF_AWAY' is not one of HALF_AWAY, HALF_EVEN"),
    ],
)
def test_quantize_refuses_a_sym_c_cannot_run(spec, reason: str) -> None:
    with pytest.raises(IrError, match=f"^har/model/conv2: sym {re.escape(reason)}"):
        _program_with(quantize={"conv2": spec})


def test_finish_refuses_quantize_with_a_finetune_loop() -> None:
    # the stage switch carries the weights through layerReadWeights, which reads FLOAT32 only
    p = _program_with(_finetune(("conv1",)), quantize={"conv2": b.sym(8)})
    with pytest.raises(
        IrError,
        match=r"^har/loop: a finetune loop carries the weights between stages as FLOAT32; "
        r"har/model/conv2 is quantized$",
    ):
        p.finish()


class _Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv1d(2, 2, kernel_size=3, padding=1)


class _PathClash(nn.Module):
    """self.block.conv next to a module fx names block_conv too (self.block_conv or
    self.blockConv): fx names the first one traced block_conv, the other block_conv_1."""

    def __init__(self, nested_first: bool, other: str) -> None:
        super().__init__()
        self.nested_first, self.other = nested_first, other
        self.block = _Block()
        setattr(self, other, nn.Conv1d(2, 2, kernel_size=3, padding=1))
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(8, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        other = getattr(self, self.other)
        x = other(self.block.conv(x)) if self.nested_first else self.block.conv(other(x))
        return self.fc(self.flatten(x))


def _clash_program(
    nested_first: bool, other: str, freeze: tuple[str, ...] = ()
) -> tuple[b.Program, b.ModelHandle]:
    p = b.Program("har", seed=42)
    net = p.model("model", _PathClash(nested_first, other), input_shape=(2, 4))
    data = p.data(b.dataset(item_shape=(2, 4), labels=b.class_index(2)), batch=2)
    p.loss(b.cross_entropy(net))
    p.optimizer(b.sgd(net, lr=0.01))
    stages = [b.stage(epochs=1), b.stage(epochs=1, freeze=freeze)]
    p.loop(b.finetune_loop(stages, train=data.train, test=data.test))
    return p, net


def _clash(nested_first: bool, other: str) -> tuple[str, str]:
    """(the module the node block_conv is, the module block_conv_1 is), by trace order."""
    return ("block.conv", other) if nested_first else (other, "block.conv")


_CLASH_CASES = pytest.mark.parametrize(
    ("nested_first", "other", "name"),
    [
        (n, o, name)
        for o in ("block_conv", "blockConv")
        for n in (True, False)
        for name in ("block_conv", "block_conv_1")
    ],
)


def _clash_reason(nested_first: bool, other: str, name: str) -> str:
    """Why ``name`` is refused: in the other trace order it would be the other module's node."""
    nodes = ("block_conv", "block_conv_1")
    modules = _clash(nested_first, other)
    mine = nodes.index(name)
    return (
        f"{name!r}, the node of module {modules[mine]}, which shares its fx base name with "
        f"module {modules[1 - mine]} (node {nodes[1 - mine]}), so another call order in "
        "forward would swap their nodes; rename one of the two modules"
    )


@_CLASH_CASES
def test_quantize_refuses_a_node_name_fx_gives_two_modules(
    nested_first: bool, other: str, name: str
) -> None:
    # either node name reads as either module: which one it is depends on the trace order,
    # so reordering forward would move the setting to the other module without a word
    _, net = _clash_program(nested_first, other)
    with pytest.raises(IrError) as err:
        net.quantize({name: b.sym(8)})
    assert str(err.value) == (
        f"har/model/{name}: quantize names {_clash_reason(nested_first, other, name)}"
    )


@_CLASH_CASES
def test_freeze_refuses_a_node_name_fx_gives_two_modules(
    nested_first: bool, other: str, name: str
) -> None:
    with pytest.raises(IrError) as err:
        _clash_program(nested_first, other, freeze=(name,))[0].finish()
    assert str(err.value) == (
        f"har/loop: stage 2 freezes {_clash_reason(nested_first, other, name)}"
    )
