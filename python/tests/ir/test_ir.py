"""The program IR file, its reference checks and merge, on tiny hand-built IRs."""

import json
import math
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from elasticai.creator import ir as cir

from odt.ir import FORMAT, VERSION, Ir, IrError, cnames, load, merge, validate

_F = cir.DefaultIrFactory()


def _graph(nodes=(), edges=(), **attributes) -> cir.DataGraph:
    g = _F.graph(cir.attribute(attributes))
    if nodes:
        g = g.add_nodes(*((name, cir.attribute(a)) for name, a in nodes))
    if edges:
        g = g.add_edges(*((s, d, cir.attribute(a)) for s, d, a in edges))
    return g


def _training(out_shape: tuple[int, ...], *inputs: int) -> dict:
    """A node's training block; an input node's has its shape alone."""
    if not inputs:
        return {"out_shape": out_shape}
    return {"out_shape": out_shape, "inputs": inputs, "frozen": False}


_FC = {"type": "linear", "implementation": "fc", "training": _training((1, 2), 0)}


def _graphs(p: str = "har") -> dict[str, cir.DataGraph]:
    """One complete, valid program: input -> fc -> loss_softmax -> output."""
    model = _graph(
        nodes=(
            ("x", {"type": "input", "training": _training((1, 4))}),
            ("fc", _FC),
            (
                "loss_softmax",
                {
                    "type": "softmax",
                    "implementation": "loss_softmax",
                    "training": _training((1, 2), 1),
                },
            ),
            ("output", {"type": "output"}),
        ),
        edges=(
            ("x", "fc", {"shape": (1, 4)}),
            ("fc", "loss_softmax", {"shape": (1, 2)}),
            ("loss_softmax", "output", {"shape": (1, 2)}),
        ),
        type="module",
        order=("fc", "loss_softmax"),
    )
    split = {
        "batch": 8,
        "shuffle": True,
        "reshuffle_per_epoch": True,
        "drop_last": False,
    }
    evaluated = split | {"shuffle": False, "reshuffle_per_epoch": False}
    return {
        f"{p}/program": _graph(
            type="program",
            name=p,
            model=f"{p}/model",
            loss=f"{p}/loss",
            optimizer=f"{p}/optimizer",
            data=f"{p}/data",
            loop=f"{p}/loop",
            quant=f"{p}/quant",
            seed=42,
        ),
        f"{p}/model": model,
        f"{p}/model/fc": _graph(
            type="linear",
            in_features=4,
            out_features=2,
            bias=True,
            init={"source": "keep", "key_index": 0},
            params={
                "weight": {
                    "shape": (2, 4),
                    "values": tuple(0.125 * i for i in range(8)),
                },
                "bias": {"shape": (2,), "values": (0.5, -0.25)},
            },
        ),
        f"{p}/model/loss_softmax": _graph(type="softmax", dim=1, origin="loss"),
        f"{p}/quant": _graph(type="quant", objects={}, default="FLOAT32"),
        f"{p}/loss": _graph(
            type="loss",
            fn="cross_entropy",
            backward_reduction="mean",
            model=f"{p}/model",
        ),
        f"{p}/optimizer": _graph(
            type="optimizer",
            algorithm="sgd",
            model=f"{p}/model",
            lr=0.01,
            momentum=0.9,
            weight_decay=0.0,
            state_q="FLOAT32",
            update_math="FLOAT32",
            write_back_rounding="SR_HALF_AWAY",
        ),
        f"{p}/data": _graph(
            type="dataset",
            item_shape=(4,),
            labels={"given": "class_index", "as": "class_index", "classes": 2},
            splits={"train": split, "val": evaluated, "test": evaluated},
        ),
        f"{p}/loop": _graph(
            type="loop",
            kind="epoch",
            epochs=2,
            stop_on_non_finite_loss=True,
            train=f"{p}/data:train",
            eval=f"{p}/data:val",
            test=f"{p}/data:test",
        ),
    }


def _with(graphs: dict, key: str, **attributes) -> dict:
    g = graphs[key]
    return graphs | {key: g.with_attributes(g.attributes | cir.attribute(attributes))}


def _refused(graphs: dict) -> str:
    with pytest.raises(IrError) as err:
        validate(Ir(graphs))
    return str(err.value)


def test_validate_accepts_tiny_program() -> None:
    validate(Ir(_graphs()))


def test_save_load_round_trip_is_equal(tmp_path) -> None:
    ir = Ir(_graphs())
    ir.save(tmp_path / "har.ir.json")
    loaded = load(tmp_path / "har.ir.json")
    assert loaded == ir
    validate(loaded)
    assert loaded.programs() == ("har",)
    doc = json.loads((tmp_path / "har.ir.json").read_text())
    assert (doc["format"], doc["version"]) == (FORMAT, VERSION) == ("odt-ir", 1)


def test_load_refuses_other_version(tmp_path) -> None:
    path = tmp_path / "new.ir.json"
    path.write_text(json.dumps({"format": "odt-ir", "version": 2, "graphs": {}}))
    with pytest.raises(IrError, match="version 2"):
        load(path)


def test_validate_names_dangling_reference() -> None:
    # Only the loop's reference dangles: har/data exists, so the program's
    # data reference stays good and the loop's error is the one validate meets.
    graphs = _with(_graphs(), "har/loop", train="har/dataset:train")
    message = _refused(graphs)
    assert message.startswith("har/loop:")
    assert "har/dataset" in message


def test_validate_names_loop_when_its_dataset_is_missing() -> None:
    # har/program names har/data too, but har/loop sorts first
    graphs = _graphs()
    del graphs["har/data"]
    message = _refused(graphs)
    assert message.startswith("har/loop:")
    assert "har/data" in message


def _drop(graphs: dict, key: str, attr: str) -> dict:
    g = graphs[key]
    return graphs | {key: g.with_attributes(g.attributes.drop(attr))}


def _fc_node(**attributes) -> dict:
    """har/model with the node fc's attributes replaced; its training block stays unless
    ``attributes`` names one."""
    graphs = _graphs()
    node = {"training": _FC["training"]} | attributes
    model = graphs["har/model"].add_node("fc", cir.attribute(node))
    return graphs | {"har/model": model}


def _second_model(part: str) -> dict:
    """A copy of har/model at har/model2, and ``part`` training that copy."""
    graphs = _graphs()
    copies = {
        key.replace("har/model", "har/model2", 1): g
        for key, g in graphs.items()
        if key == "har/model" or key.startswith("har/model/")
    }
    return _with(graphs | copies, part, model="har/model2")


@pytest.mark.parametrize(
    ("graphs", "where", "fragment"),
    [
        (
            _with(_graphs(), "har/program", loss="har/optimizer"),
            "har/program",
            "'loss'",
        ),
        (_graphs() | {"other/loss": _graphs()["har/loss"]}, "other/loss", "no program"),
        (_drop(_graphs(), "har/program", "seed"), "har/program", "seed"),
        (
            _with(_graphs(), "har/model", order=("fc", "loss_softmax", "ghost")),
            "har/model",
            "ghost",
        ),
        (
            _with(_graphs(), "har/model", order=("loss_softmax", "fc")),
            "har/loss",
            "softmax last",
        ),
        (_graphs("1har"), "1har/program", "not a C identifier"),
        (_fc_node(type="linear"), "har/model", "node 'fc' has no implementation"),
        (
            _with(_graphs(), "har/program", type="loss"),
            "har/program",
            "type is 'loss', expected 'program'",
        ),
        (_second_model("har/loss"), "har/loss", "program's model"),
        (_second_model("har/optimizer"), "har/optimizer", "program's model"),
    ],
    ids=[
        "wrong-kind",
        "no-program",
        "missing-required",
        "order-non-node",
        "softmax-not-last",
        "non-identifier",
        "no-implementation",
        "program-wrong-type",
        "loss-other-model",
        "optimizer-other-model",
    ],
)
def test_validate_refuses_broken_rule(graphs, where, fragment) -> None:
    message = _refused(graphs)
    assert message.startswith(f"{where}:")
    assert fragment in message


def test_validate_refuses_c_keyword_program_name() -> None:
    message = _refused(_graphs("for"))
    assert message.startswith("for/program:")
    assert "C keyword" in message


def _drop_nested(key: str, attr: str, inner: str) -> dict:
    graphs = _graphs()
    value = graphs[key].attributes[attr]
    return _with(graphs, key, **{attr: value.drop(inner)})


def _drop_split_value() -> dict:
    graphs = _graphs()
    splits = graphs["har/data"].attributes["splits"]
    return _with(graphs, "har/data", splits=splits | {"val": splits["val"].drop("drop_last")})


@pytest.mark.parametrize(
    ("graphs", "where", "fragment"),
    [
        (_drop(_graphs(), "har/loop", "epochs"), "har/loop", "'epoch' loop needs epochs"),
        (
            _drop(_graphs(), "har/loop", "stop_on_non_finite_loss"),
            "har/loop",
            "needs stop_on_non_finite_loss",
        ),
        (_drop_nested("har/data", "labels", "given"), "har/data", "labels needs given"),
        (_drop_split_value(), "har/data", "split 'val' needs drop_last"),
        (
            _with(_graphs(), "har/loss", backward_reduction="max"),
            "har/loss",
            "backward_reduction 'max' is not one of mean, sum",
        ),
        (_drop(_graphs(), "har/model/fc", "init"), "har/model/fc", "init must be a mapping"),
        (
            _drop_nested("har/model/fc", "init", "key_index"),
            "har/model/fc",
            "init needs key_index",
        ),
    ],
    ids=[
        "loop-epochs",
        "loop-stop",
        "labels-given",
        "split-drop-last",
        "reduction",
        "module-init",
        "init-key-index",
    ],
)
def test_validate_refuses_incomplete_part(graphs, where, fragment) -> None:
    # a reader of a validated IR takes these values without looking
    message = _refused(graphs)
    assert message.startswith(f"{where}:")
    assert fragment in message


def _with_split(**values) -> dict:
    graphs = _graphs()
    splits = graphs["har/data"].attributes["splits"]
    return _with(graphs, "har/data", splits=splits | {"train": splits["train"] | values})


def _with_node(name: str, **attributes) -> dict:
    """har/model with ``attributes`` merged into the node ``name``'s; ``training`` merges
    into its training block."""
    graphs = _graphs()
    node = dict(graphs["har/model"].nodes[name].attributes)
    if isinstance(attributes.get("training"), dict):
        attributes["training"] = node["training"] | attributes["training"]
    model = graphs["har/model"].add_node(name, cir.attribute(node | attributes))
    return graphs | {"har/model": model}


def _renamed_fc(name: str) -> dict:
    """har/model with the node fc renamed ``name`` (its module keeps the key fc)."""
    graphs = _graphs()
    model = _graph(
        nodes=tuple(
            (name if n == "fc" else n, dict(node.attributes))
            for n, node in graphs["har/model"].nodes.items()
        ),
        edges=tuple(
            (name if s == "fc" else s, name if d == "fc" else d, dict(e.attributes))
            for (s, d), e in graphs["har/model"].edges.items()
        ),
        type="module",
        order=(name, "loss_softmax"),
    )
    return graphs | {"har/model": model}


def _second_input() -> dict:
    graphs = _graphs()
    model = graphs["har/model"].add_node("y", cir.attribute(type="input", training=_training((1, 4))))
    return graphs | {"har/model": model}


def _rank3_head() -> dict:
    """The model's head writes [N, C, L]: a class index per item cannot label that."""
    graphs = _with_node("loss_softmax", training={"out_shape": (1, 2, 1)})
    model = graphs["har/model"]
    model = model.add_edges(("loss_softmax", "output", cir.attribute(shape=(1, 2, 1))))
    return graphs | {"har/model": model}


_SIZE = f"[1, {2**32 - 1}]"


@pytest.mark.parametrize(
    ("graphs", "where", "reason"),
    [
        # program: trainingRngInit takes a uint64_t
        (_with(_graphs(), "har/program", seed=True), "har/program",
         f"seed True is not an int in [0, {2**64 - 1}]"),
        (_with(_graphs(), "har/program", seed=1.5), "har/program",
         f"seed 1.5 is not an int in [0, {2**64 - 1}]"),
        (_with(_graphs(), "har/program", seed=-1), "har/program",
         f"seed -1 is not an int in [0, {2**64 - 1}]"),
        (_with(_graphs(), "har/program", seed=2**64), "har/program",
         f"seed {2**64} is not an int in [0, {2**64 - 1}]"),
        # data: Init checks every item against item_shape, NUM_CLASSES is a size_t
        (_with(_graphs(), "har/data", item_shape=()), "har/data",
         f"item_shape () is not a non-empty list of ints in {_SIZE}"),
        (_with(_graphs(), "har/data", item_shape=(True,)), "har/data",
         f"item_shape (True,) is not a non-empty list of ints in {_SIZE}"),
        (_with(_graphs(), "har/data", item_shape=(4.0,)), "har/data",
         f"item_shape (4.0,) is not a non-empty list of ints in {_SIZE}"),
        (_with(_graphs(), "har/data", item_shape=(2, 2)), "har/data",
         "item_shape (2, 2) differs from har/model's input shape (4,)"),
        (_with(_graphs(), "har/data",
               labels={"given": "class_index", "as": "one_hot", "classes": True}),
         "har/data", f"labels classes True is not an int in {_SIZE}"),
        (_with(_graphs(), "har/data", splits={}), "har/data",
         "splits must name at least one split"),
        (_with(_graphs(), "har/data", splits={"tr-ain": _graphs()["har/data"].attributes["splits"]["train"]}),
         "har/data", "split name 'tr-ain' is not a C identifier"),
        # dataLoaderInit takes a uint16_t batch
        (_with_split(batch=True), "har/data", "split 'train': batch True is not an int in [1, 65535]"),
        (_with_split(batch=0), "har/data", "split 'train': batch 0 is not an int in [1, 65535]"),
        (_with_split(batch=70000), "har/data",
         "split 'train': batch 70000 is not an int in [1, 65535]"),
        (_with_split(batch=1.5), "har/data", "split 'train': batch 1.5 is not an int in [1, 65535]"),
        (_with_split(shuffle="false"), "har/data", "split 'train': shuffle 'false' is not a bool"),
        (_with_split(reshuffle_per_epoch=1), "har/data",
         "split 'train': reshuffle_per_epoch 1 is not a bool"),
        (_with_split(drop_last=0), "har/data", "split 'train': drop_last 0 is not a bool"),
        # optimizer: sgdMCreateOptim takes floats
        (_with(_graphs(), "har/optimizer", lr=-0.05), "har/optimizer",
         "lr -0.05 is not a finite float32 > 0"),
        (_with(_graphs(), "har/optimizer", lr="0.05"), "har/optimizer",
         "lr '0.05' is not a finite float32 > 0"),
        (_with(_graphs(), "har/optimizer", lr=1e39), "har/optimizer",
         "lr 1e+39 is not a finite float32 > 0"),
        (_with(_graphs(), "har/optimizer", lr=1e-50), "har/optimizer",
         "lr 1e-50 is not a finite float32 > 0"),
        (_with(_graphs(), "har/optimizer", lr=True), "har/optimizer",
         "lr True is not a finite float32 > 0"),
        (_with(_graphs(), "har/optimizer", momentum=-0.5), "har/optimizer",
         "momentum -0.5 is not a finite float32 >= 0"),
        (_with(_graphs(), "har/optimizer", weight_decay=float("inf")), "har/optimizer",
         "weight_decay inf is not a finite float32 >= 0"),
        # loop: trainingRun takes a size_t epoch count
        (_with(_graphs(), "har/loop", epochs=0), "har/loop", f"epochs 0 is not an int in {_SIZE}"),
        (_with(_graphs(), "har/loop", epochs="3"), "har/loop",
         f"epochs '3' is not an int in {_SIZE}"),
        (_with(_graphs(), "har/loop", epochs=2**32), "har/loop",
         f"epochs {2**32} is not an int in {_SIZE}"),
        (_with(_graphs(), "har/loop", stop_on_non_finite_loss="yes"), "har/loop",
         "stop_on_non_finite_loss 'yes' is not a bool"),
        (_with(_graphs(), "har/loop", eval="har/data:train"), "har/loop",
         "eval names the train split 'har/data:train'; evaluate on another split"),
        (_with(_graphs(), "har/loop", test="har/data:train"), "har/loop",
         "test names the train split 'har/data:train'; evaluate on another split"),
        (_drop(_graphs(), "har/loop", "test"), "har/loop", "a loop graph needs test"),
        # model
        (_renamed_fc("fc-1"), "har/model/fc-1", "node name 'fc-1' is not a C identifier"),
        (_second_input(), "har/model", "has 2 input nodes; a model reads one"),
        (_with_node("fc", type={"t": "linear"}), "har/model",
         f"node 'fc' type {cir.attribute(t='linear')!r} is not a name"),
        (_with(_graphs(), "har/loss", type=("loss",)), "har/loss", "type ('loss',) is not a name"),
        (_with_node("x", training=5), "har/model", "node 'x' training must be a mapping, not 5"),
        (_with_node("fc", training={"frozen": "no"}), "har/model",
         "node 'fc' training frozen 'no' is not a bool"),
        (_with_node("fc", training={"inputs": (True,)}), "har/model",
         "node 'fc' training inputs must be a list of buffer ids"),
        (_with_node("fc", training={"out_shape": (1, 0)}), "har/model",
         f"node 'fc' training out_shape (1, 0) is not a non-empty list of ints in {_SIZE}"),
        (_with_node("x", training={"out_shape": "4"}), "har/model",
         f"node 'x' training out_shape '4' is not a non-empty list of ints in {_SIZE}"),
        (_fc_node(type="linear", implementation="fc", training={"out_shape": (1, 2)}),
         "har/model", "node 'fc' training needs frozen, inputs"),
        # module attributes: the C factories take sizes as size_t
        (_with(_graphs(), "har/model/fc", in_features="4"), "har/model/fc",
         f"in_features '4' is not an int in {_SIZE}"),
        (_with(_graphs(), "har/model/fc", bias=1), "har/model/fc", "bias 1 is not a bool"),
        (_drop(_graphs(), "har/model/fc", "out_features"), "har/model/fc",
         "a linear module needs out_features"),
        (_with(_graphs(), "har/model/loss_softmax", dim=1.0), "har/model/loss_softmax",
         "dim 1.0 is not an int"),
        (_with(_graphs(), "har/model/fc", init={"source": "keep", "key_index": True}),
         "har/model/fc", f"key_index True is not an int in [0, {2**32 - 1}]"),
        # the C cross-entropy rows are [N, classes]
        (_rank3_head(), "har/loss",
         "cross_entropy needs har/model to output [N, classes], not (1, 2, 1)"),
    ],
    ids=lambda v: v if isinstance(v, str) and "/" not in v and " " not in v else None,
)
def test_validate_refuses_a_value_the_c_cannot_take(graphs, where: str, reason: str) -> None:
    # the file is external input: every value ir2c writes into C is checked here, so
    # the generator never meets one the C cannot take
    assert _refused(graphs) == f"{where}: {reason}"


@pytest.mark.parametrize(
    ("attributes", "reason"),
    [
        ({"groups": 0}, f"groups 0 is not an int in {_SIZE}"),
        ({"kernel_size": (3, 3)},
         f"kernel_size (3, 3) is not an int, or a list of one int, in {_SIZE}"),
        ({"padding": (-1,)},
         f"padding (-1,) is not an int, or a list of one int, in [0, {2**32 - 1}]"),
        ({"stride": 1.5}, f"stride 1.5 is not an int, or a list of one int, in {_SIZE}"),
        ({"padding_mode": 0}, "padding_mode 0 is not a name"),
        # torch refuses both; the C exits on the first, and the weight shape floors
        ({"groups": 3}, "in_channels 4 is not divisible by groups 3"),
        ({"groups": 4}, "out_channels 2 is not divisible by groups 4"),
    ],
)
def test_validate_refuses_a_conv1d_attribute_the_c_cannot_take(attributes, reason) -> None:
    graphs = _conv1d(_weight(2, 2, 3))
    assert _refused(_with(graphs, "har/model/fc", **attributes)) == f"har/model/fc: {reason}"


def test_validate_accepts_a_conv1d_padding_string() -> None:
    # 'same' is a valid torch2ir value; ir2c names it as having no C emitter
    validate(Ir(_with(_conv1d(_weight(2, 2, 3)), "har/model/fc", padding="same")))


def test_validate_refuses_program_name_of_a_framework_type() -> None:
    # ir2c would generate model_t, the framework's model typedef
    message = _refused(_graphs("model"))
    assert message.startswith("model/program:")
    assert "clash" in message


def test_validate_refuses_order_that_misses_a_node() -> None:
    message = _refused(_with(_graphs(), "har/model", order=("fc",)))
    assert message.startswith("har/model:")
    assert "loss_softmax" in message


def test_validate_refuses_cross_entropy_without_loss_softmax_last() -> None:
    graphs = _with(_graphs(), "har/model/loss_softmax", origin="user")
    assert _refused(graphs).startswith("har/loss:")


def test_validate_refuses_label_width_other_than_model_output() -> None:
    labels = {"given": "class_index", "as": "class_index", "classes": 3}
    message = _refused(_with(_graphs(), "har/data", labels=labels))
    assert message.startswith("har/loss:")
    assert "3" in message


_INIT = {"source": "init", "key_index": 0}
_FLATTEN = {"type": "flatten", "start_dim": 1, "end_dim": -1}


def _conv(in_channels: int, out_channels: int, **attributes) -> dict:
    """A Conv1d module's attributes as torch2ir writes them: kernel 1 unless ``attributes``
    say otherwise, its weights drawn in C."""
    return {
        "type": "conv1d",
        "in_channels": in_channels,
        "out_channels": out_channels,
        "kernel_size": (1,),
        "stride": (1,),
        "padding": (0,),
        "dilation": (1,),
        "groups": 1,
        "bias": True,
        "padding_mode": "zeros",
        "init": _INIT,
    } | attributes


def _lin(in_features: int, out_features: int, **attributes) -> dict:
    return {
        "type": "linear",
        "in_features": in_features,
        "out_features": out_features,
        "bias": True,
        "init": _INIT,
    } | attributes


def _pool(kind: str, size: int) -> dict:
    """A MaxPool1d or AvgPool1d module's attributes, window and stride ``size``."""
    pool = {
        "type": kind,
        "kernel_size": (size,),
        "stride": (size,),
        "padding": (0,),
        "ceil_mode": False,
    }
    return pool | ({"dilation": (1,), "return_indices": False} if kind == "maxpool1d" else {})


def _model(item_shape: tuple[int, ...], *layers: tuple) -> dict:
    """har's program around another model: the input x of [1, *item_shape], then ``layers``
    in order, each (name, module attributes, out_shape, inputs) with its module graph at
    har/model/<name> (None for the attributes: an ADD), then loss_softmax over the last.
    The edges follow the inputs and carry the shapes."""
    graphs = _with(_graphs(), "har/data", item_shape=item_shape)
    del graphs["har/model/fc"]
    names = ("x", *(name for name, *_ in layers))
    shapes = ((1, *item_shape), *(out_shape for _, _, out_shape, _ in layers))
    nodes = [("x", {"type": "input", "training": _training(shapes[0])})]
    edges = []
    for name, module, out_shape, inputs in layers:
        training = _training(out_shape, *inputs)
        if module is None:
            node = {"type": "function", "implementation": name,
                    "training": training | {"odt_type": "ADD"}}
        else:
            node = {"type": module["type"], "implementation": name, "training": training}
            graphs[f"har/model/{name}"] = _graph(**module)
        nodes.append((name, node))
        edges += [(names[b], name, {"shape": shapes[b]}) for b in inputs]
    softmax = {
        "type": "softmax",
        "implementation": "loss_softmax",
        "training": _training(shapes[-1], len(layers)),
    }
    nodes += [("loss_softmax", softmax), ("output", {"type": "output"})]
    edges += [
        (names[-1], "loss_softmax", {"shape": shapes[-1]}),
        ("loss_softmax", "output", {"shape": shapes[-1]}),
    ]
    model = _graph(nodes=nodes, edges=edges, type="module", order=(*names[1:], "loss_softmax"))
    return graphs | {"har/model": model}


def _weight(*shape: int) -> dict:
    return {"shape": shape, "values": (0.0,) * math.prod(shape)}


def _keep(weight: dict) -> dict:
    return {"weight": weight, "bias": {"shape": (2,), "values": (0.5, -0.25)}}


def _linear(weight: dict) -> dict:
    return _with(_graphs(), "har/model/fc", params=_keep(weight))


def _conv1d(weight: dict) -> dict:
    """A grouped Conv1d(4, 2, kernel_size=3, groups=2) at the node fc, with kept weights,
    reading [1, 4, 3], then a flatten."""
    conv = _conv(
        4,
        2,
        kernel_size=(3,),
        groups=2,
        init={"source": "keep", "key_index": 0},
        params=_keep(weight),
    )
    return _model((4, 3), ("fc", conv, (1, 2, 1), (0,)), ("flatten", _FLATTEN, (1, 2), (1,)))


def test_validate_accepts_conv1d_keep_shape() -> None:
    validate(Ir(_conv1d(_weight(2, 2, 3))))


@pytest.mark.parametrize(
    "graphs",
    [
        _linear({"shape": (2, 4), "values": (0.0,) * 7}),  # count is not prod(shape)
        _linear(_weight(4, 2)),  # disagrees with in/out_features
        _conv1d(_weight(2, 4, 3)),  # ignores groups
        _conv1d(_weight(2, 2, 1)),  # wrong kernel length
    ],
    ids=["linear-count", "linear-attributes", "conv1d-groups", "conv1d-kernel"],
)
def test_validate_refuses_keep_shape_mismatch(graphs) -> None:
    message = _refused(graphs)
    assert message.startswith("har/model/fc:")
    assert "weight" in message


@pytest.mark.parametrize(
    ("graphs", "where", "fragment"),
    [
        (
            _linear(1.5),  # bias is good, so the per-param check meets it
            "har/model/fc",
            "'weight'",
        ),
        (
            _linear({"shape": (2, 4), "values": ("a",) * 8}),
            "har/model/fc",
            "values must be a list of numbers",
        ),
        (
            _linear({"shape": ("2", "4"), "values": (0.0,) * 8}),
            "har/model/fc",
            "shape must be a list of ints",
        ),
        (_with(_graphs(), "har/data", labels="class_index"), "har/data", "labels"),
        (_with(_graphs(), "har/data", splits=5), "har/data", "splits"),
    ],
    ids=[
        "param-not-mapping",
        "values-not-numbers",
        "shape-not-ints",
        "labels",
        "splits",
    ],
)
def test_validate_refuses_value_of_wrong_type(graphs, where, fragment) -> None:
    message = _refused(graphs)
    assert message.startswith(f"{where}:")
    assert fragment in message


@pytest.mark.parametrize("value", [float("nan"), 1e39, 2**1100])
def test_validate_refuses_a_keep_value_float32_cannot_hold(value) -> None:
    params = {
        "weight": {"shape": (2, 4), "values": (0.0,) * 7 + (value,)},
        "bias": {"shape": (2,), "values": (0.5, -0.25)},
    }
    assert _refused(_with(_graphs(), "har/model/fc", params=params)) == (
        "har/model/fc: keep param 'weight' holds a value that is not a finite float32"
    )


_SYM8 = {"kind": "SYM", "bits": 8, "rounding": "HALF_AWAY"}
_FC_QUANT = {
    "forward_math": "SYM_INT32",
    "weight": "sym8",
    "bias": "sym8",
    "wires": "f32",
    "grads": "f32",
}


def _quantized(objects=None, **quant) -> dict:
    """har/model/fc quantized to the quant part's sym8 (``quant`` overrides its fields)."""
    graphs = _with(_graphs(), "har/quant", objects={"sym8": _SYM8} if objects is None else objects)
    return _with(graphs, "har/model/fc", quant=_FC_QUANT | quant)


def test_validate_accepts_a_quantized_node() -> None:
    validate(Ir(_quantized()))


@pytest.mark.parametrize(
    ("graphs", "where", "reason"),
    [
        (_quantized(weight="sym9"), "har/model/fc",
         "quant weight names 'sym9', which har/quant does not hold"),
        (_quantized(objects={"sym8": {"bits": 8}}), "har/quant", "object 'sym8' needs kind"),
        (_quantized(objects={"sym8": {"kind": "SYM", "bits": 8}}), "har/quant",
         "object 'sym8' needs rounding"),
        (_quantized(objects={"for": _SYM8}), "har/quant", "object name 'for' is a C keyword"),
        (_quantized(objects={"sym8": _SYM8 | {"bits": 16}}), "har/quant",
         "object 'sym8': bits 16 is not an int in [2, 12]"),
        (_quantized(objects={"sym8": _SYM8 | {"rounding": "SR_HALF_AWAY"}}), "har/quant",
         "object 'sym8': rounding 'SR_HALF_AWAY' is not one of HALF_AWAY, HALF_EVEN"),
        (_with(_quantized(), "har/model/fc", quant={"weight": "sym8"}), "har/model/fc",
         "quant needs bias, forward_math, grads, wires"),
        (_with(_quantized(), "har/model/loss_softmax", quant=_FC_QUANT), "har/model/loss_softmax",
         "a softmax module takes no quant; only conv1d and linear modules do"),
        # the file is external input: a value of the wrong type is an IrError, no TypeError
        (_quantized(weight={"name": "sym8"}), "har/model/fc",
         f"quant weight must be a name, not {cir.attribute(name='sym8')!r}"),
        (_quantized(bias=("sym8",)), "har/model/fc", "quant bias must be a name, not ('sym8',)"),
        (_quantized(forward_math={"type": "SYM_INT32"}), "har/model/fc",
         f"quant forward_math must be a name, not {cir.attribute(type='SYM_INT32')!r}"),
        (_quantized(wires=0), "har/model/fc", "quant wires must be a name, not 0"),
        (_quantized(grads=()), "har/model/fc", "quant grads must be a name, not ()"),
        (_quantized(objects={"sym8": _SYM8 | {"kind": {"k": "SYM"}}}), "har/quant",
         f"object 'sym8': kind must be a name, not {cir.attribute(k='SYM')!r}"),
        (_quantized(objects={"sym8": _SYM8 | {"bits": "8"}}), "har/quant",
         "object 'sym8': bits '8' is not an int in [2, 12]"),
        (_quantized(objects={"sym8": _SYM8 | {"rounding": {"mode": "HALF_AWAY"}}}), "har/quant",
         f"object 'sym8': rounding {cir.attribute(mode='HALF_AWAY')!r} is not one of "
         "HALF_AWAY, HALF_EVEN"),
    ],
    ids=["dangling-object", "object-kind", "object-rounding", "object-name", "bits", "rounding",
         "node-fields", "non-gemm", "weight-type", "bias-type", "forward-math-type",
         "wires-type", "grads-type", "kind-type", "bits-type", "rounding-type"],
)
def test_validate_refuses_a_broken_quant(graphs, where: str, reason: str) -> None:
    assert _refused(graphs) == f"{where}: {reason}"


def test_validate_refuses_a_bias_quant_on_a_node_without_bias() -> None:
    graphs = _with(_quantized(), "har/model/fc", bias=False,
                   params={"weight": {"shape": (2, 4), "values": (0.0,) * 8}})
    assert _refused(graphs) == "har/model/fc: quant names a bias object, the module has no bias"
    quant = {k: v for k, v in _FC_QUANT.items() if k != "bias"}
    validate(Ir(_with(graphs, "har/model/fc", quant=quant)))


# --- shapes derived from the modules ---------------------------------------------------


def _init_fc(**attributes) -> dict:
    """har with fc's weights drawn in C, so no kept params pin its attributes."""
    graphs = _drop(_graphs(), "har/model/fc", "params")
    return _with(graphs, "har/model/fc", init=_INIT, **attributes)


def _output_edge(shape: tuple[int, ...], classes: int) -> dict:
    """har whose output edge carries ``shape`` and whose labels have ``classes`` classes."""
    labels = {"given": "class_index", "as": "class_index", "classes": classes}
    graphs = _with(_graphs(), "har/data", labels=labels)
    model = graphs["har/model"].add_edges(("loss_softmax", "output", cir.attribute(shape=shape)))
    return graphs | {"har/model": model}


def _residual(out_channels: int) -> dict:
    """x + conv(x) over [1, 3, 4], the conv writing ``out_channels`` channels."""
    return _model(
        (3, 4),
        ("conv", _conv(3, out_channels), (1, out_channels, 4), (0,)),
        ("add", None, (1, 3, 4), (0, 1)),
        ("flatten", _FLATTEN, (1, 12), (2,)),
        ("fc", _lin(12, 2), (1, 2), (3,)),
    )


def _rows(quantized: bool) -> dict:
    """fc over [1, 1, 4] (one row of 4 features per item), then a flatten."""
    fc = _lin(4, 2) | ({"quant": _FC_QUANT} if quantized else {})
    graphs = _model((1, 4), ("fc", fc, (1, 1, 2), (0,)), ("flatten", _FLATTEN, (1, 2), (1,)))
    return _with(graphs, "har/quant", objects={"sym8": _SYM8}) if quantized else graphs


def _shared_conv() -> dict:
    """conv1 and conv2 calling one module, conv1's, which the builder refuses to write."""
    graphs = _model(
        (2, 4),
        ("conv1", _conv(2, 2), (1, 2, 4), (0,)),
        ("conv2", _conv(2, 2), (1, 2, 4), (1,)),
        ("flatten", _FLATTEN, (1, 8), (2,)),
        ("fc", _lin(8, 2), (1, 2), (3,)),
    )
    del graphs["har/model/conv2"]
    model = graphs["har/model"]
    node = model.nodes["conv2"].attributes | cir.attribute(implementation="conv1")
    return graphs | {"har/model": model.add_node("conv2", node)}


def _decoy_loss(classes: int) -> dict:
    """har's loss part moved to har/decoy/loss, the module of the node n, typed 'loss', of
    an unreferenced model har/decoy; the labels have ``classes`` classes."""
    graphs = _graphs()
    graphs["har/decoy"] = _graph(
        nodes=(
            ("x", {"type": "input", "training": _training((1, 4))}),
            ("n", {"type": "loss", "implementation": "loss", "training": _training((1, 4), 0)}),
        ),
        edges=(("x", "n", {"shape": (1, 4)}),),
        type="module",
        order=("n",),
    )
    graphs["har/decoy/loss"] = graphs.pop("har/loss")
    graphs = _with(graphs, "har/program", loss="har/decoy/loss")
    labels = {"given": "class_index", "as": "class_index", "classes": classes}
    return _with(graphs, "har/data", labels=labels)


_GIVE = "which its module's attributes and inputs give"


@pytest.mark.parametrize(
    ("graphs", "reason"),
    [
        # the C classifier writes one score per item, <p>Predict reads NUM_CLASSES = 2
        (_init_fc(out_features=1),
         f"har/model/fc: out_shape [1, 2] differs from [1, 1], {_GIVE}"),
        (_with_node("fc", training={"out_shape": (1, 3)}),
         f"har/model/fc: out_shape [1, 3] differs from [1, 2], {_GIVE}"),
        # the labels' 3 classes match the edge, not the 2 scores the C writes
        (_output_edge((1, 3), classes=3),
         "har/model/output: the edge into it carries [1, 3], the model's last node "
         "'loss_softmax' writes [1, 2]"),
        (_init_fc(in_features=3),
         "har/model/fc: reads [1, 4]; a linear with in_features 3 reads [..., 3]"),
        (_model((3, 4), ("conv", _conv(2, 2), (1, 2, 4), (0,)),
                ("flatten", _FLATTEN, (1, 8), (1,)), ("fc", _lin(8, 2), (1, 2), (2,))),
         "har/model/conv: reads [1, 3, 4]; a conv1d with in_channels 2 reads [N, 2, L]"),
        # the C MaxPool1d sizes its argmax buffer from the [N, C, L] it reads
        (_model((12,), ("pool", _pool("maxpool1d", 2), (1, 6), (0,)),
                ("fc", _lin(6, 2), (1, 2), (1,))),
         "har/model/pool: reads [1, 12]; a maxpool1d reads [N, C, L]"),
        (_model((2, 2), ("conv", _conv(2, 2, kernel_size=(3,)), (1, 2, 1), (0,)),
                ("flatten", _FLATTEN, (1, 2), (1,))),
         "har/model/conv: reads [1, 2, 2], shorter than its conv1d window"),
        (_model((2, 2), ("pool", _pool("avgpool1d", 4), (1, 2, 1), (0,)),
                ("flatten", _FLATTEN, (1, 2), (1,))),
         "har/model/pool: reads [1, 2, 2], shorter than its avgpool1d window"),
        # the C ADD does not broadcast
        (_residual(2),
         "har/model/add: reads [1, 3, 4] and [1, 2, 4]; an ADD adds inputs of one shape"),
        (_model((3, 4), ("conv", _conv(3, 3), (1, 3, 4), (0,)), ("add", None, (1, 12), (0, 1)),
                ("fc", _lin(12, 2), (1, 2), (2,))),
         "har/model/add: out_shape [1, 12] differs from [1, 3, 4], which its inputs give"),
        # the C's SYM_INT32 Linear exits on rank > 2 at the first forward
        (_rows(quantized=True),
         "har/model/fc: reads [1, 1, 4]; a quantized linear reads [N, 4] (the C runs a "
         "linear over more dimensions in FLOAT32 only)"),
        # the C would build two layers with weights of their own, from one init key
        (_shared_conv(),
         "har/model: node 'conv2' names module 'conv1', as node 'conv1' does; a module "
         "with parameters must be called once (weight sharing is not supported)"),
        # a loss part that is also a module escapes the loss checks: <p>Predict would read
        # 100 scores from the model's 2
        (_decoy_loss(100),
         "har/decoy: node 'n' has type 'loss', which is a part kind; a model's module "
         "cannot be a program part"),
    ],
    ids=["out-features", "stale-out-shape", "output-edge", "in-features", "in-channels",
         "maxpool-rank", "conv-too-short", "avgpool-too-short", "add-operands",
         "add-out-shape", "quantized-linear-rank", "shared-module", "part-as-module"],
)
def test_validate_refuses_a_shape_the_modules_do_not_give(graphs, reason: str) -> None:
    # ir2c builds each layer from its module's attributes and sizes the rest of the C from
    # the stated shapes: a hand edit of one side alone makes C that reads past a buffer
    # or exits at run time
    assert _refused(graphs) == reason


@pytest.mark.parametrize(
    "graphs", [_residual(3), _rows(quantized=False)], ids=["add", "float32-linear-over-rows"]
)
def test_validate_accepts_shapes_the_modules_give(graphs) -> None:
    # the C's FLOAT32 Linear maps the last dimension of an input of any rank
    validate(Ir(graphs))


def test_merge_refuses_shared_key() -> None:
    with pytest.raises(IrError, match="^har/program:"):
        merge(Ir(_graphs()), Ir({"har/program": _graphs()["har/program"]}))


def test_merge_refuses_case_collision() -> None:
    with pytest.raises(IrError, match="Har.*har|har.*Har"):
        merge(Ir(_graphs("har")), Ir(_graphs("Har")))


def test_merge_keeps_every_program() -> None:
    merged = merge(Ir(_graphs("har")), Ir(_graphs("harRes")))
    assert merged.programs() == ("har", "harRes")
    validate(merged)


def _finetune(p: str) -> dict:
    """Program ``p`` with a two-stage finetune loop: its header defines <P>_STAGE<k>_EPOCHS."""
    stages = ({"epochs": 1, "freeze": ()}, {"epochs": 1, "freeze": ()})
    graphs = _drop(_graphs(p), f"{p}/loop", "epochs")
    return _with(graphs, f"{p}/loop", kind="finetune", stages=stages)


def _split_named(p: str, split: str) -> dict:
    graphs = _graphs(p)
    splits = graphs[f"{p}/data"].attributes["splits"]
    return _with(graphs, f"{p}/data", splits=splits | {split: splits["val"]})


@pytest.mark.parametrize(
    ("graphs", "reason"),
    [
        # har.h's typedef struct harData {...} harData_t is harData.h's instance type
        (_graphs("har") | _graphs("harData"),
         "harData/program: program 'harData' and program 'har' both declare harData, "
         "harData_t in their C headers"),
        # ft's stage-1 epochs macro is ft_stage1's epochs macro
        (_finetune("ft") | _graphs("ft_stage1"),
         "ft_stage1/program: program 'ft_stage1' and program 'ft' both declare "
         "FT_STAGE1_EPOCHS in their C headers"),
        # har.h's macro HAR_LR would rewrite the struct tag of HAR_LR.h
        (_graphs("har") | _graphs("HAR_LR"),
         "har/program: program 'har' and program 'HAR_LR' both declare HAR_LR in their "
         "C headers"),
        # a split is a field of <p>Data_t: the macro HAR_LR would rewrite it
        (_split_named("har", "HAR_LR"),
         "har/program: its C header uses HAR_LR, which program 'har' defines as a macro"),
        (_graphs("har") | _split_named("tiny", "HAR_SEED"),
         "tiny/program: its C header uses HAR_SEED, which program 'har' defines as a macro"),
    ],
    ids=["typedef", "stage-macro", "macro-tag", "own-split", "other-split"],
)
def test_validate_refuses_programs_whose_c_names_clash(graphs, reason: str) -> None:
    # a binary may link several programs, and one file include their headers
    assert _refused(graphs) == reason


def test_validate_accepts_programs_whose_names_only_share_a_prefix() -> None:
    # HAR_X_* macros and har_x* names are other tokens than har's
    validate(Ir(_graphs("har") | _graphs("har_x") | _finetune("ft") | _graphs("ft_stage")))


# --- the loop as ir2c reads it ----------------------------------------------------------


def _second_dataset(role: str, split: str) -> dict:
    """har with a copy of har/data at har/other, and the loop's ``role`` naming its ``split``."""
    graphs = _graphs()
    graphs["har/other"] = graphs["har/data"]
    return _with(graphs, "har/loop", **{role: f"har/other:{split}"})


def _evaluated_split(split: str, **values) -> dict:
    graphs = _graphs()
    splits = graphs["har/data"].attributes["splits"]
    return _with(graphs, "har/data", splits=splits | {split: splits[split] | values})


_UNSHUFFLED = "ir2c evaluates on unshuffled splits only (shuffle and reshuffle_per_epoch false)"


@pytest.mark.parametrize(
    ("graphs", "reason"),
    [
        # ir2c keeps a reference's split name alone: test would read har/data's train split
        (_second_dataset("test", "train"),
         "test names 'har/other:train', a split of har/other, not of the program's data "
         "har/data"),
        (_second_dataset("eval", "val"),
         "eval names 'har/other:val', a split of har/other, not of the program's data har/data"),
        (_second_dataset("train", "train"),
         "train names 'har/other:train', a split of har/other, not of the program's data "
         "har/data"),
        # ir2c reads a loop's options by its kind: these stages would freeze nodes of an
        # epoch loop, and an empty tuple of them would stop the generator
        (_with(_graphs(), "har/loop", stages=({"epochs": 1, "freeze": ("fc",)},)),
         "loop kind 'epoch' takes no stages (an option of loop kind 'finetune')"),
        (_with(_graphs(), "har/loop", stages=()),
         "loop kind 'epoch' takes no stages (an option of loop kind 'finetune')"),
        (_with(_finetune("har"), "har/loop", epochs=2),
         "loop kind 'finetune' takes no epochs (an option of loop kind 'epoch')"),
        (_evaluated_split("test", shuffle=True),
         f"test names split 'test', whose shuffle is True; {_UNSHUFFLED}"),
        (_evaluated_split("val", reshuffle_per_epoch=True),
         f"eval names split 'val', whose reshuffle_per_epoch is True; {_UNSHUFFLED}"),
    ],
    ids=["test-other-data", "eval-other-data", "train-other-data", "epoch-stages",
         "epoch-empty-stages", "finetune-epochs", "test-shuffled", "eval-reshuffled"],
)
def test_validate_refuses_a_loop_ir2c_would_read_otherwise(graphs, reason: str) -> None:
    assert _refused(graphs) == f"har/loop: {reason}"


def _add_function(odt_type: str) -> dict:
    graphs = _residual(3)
    model = graphs["har/model"]
    node = model.nodes["add"].attributes
    training = node["training"] | cir.attribute(odt_type=odt_type)
    return graphs | {"har/model": model.add_node("add", node | cir.attribute(training=training))}


def _typeless_relu() -> dict:
    """A relu node and module of type '' reading two buffers: ir2c names a node's type in
    the error for its buffer count, from the type's first letter."""
    return _model(
        (2, 4),
        ("conv", _conv(2, 2), (1, 2, 4), (0,)),
        ("relu", {"type": ""}, (1, 2, 4), (0, 1)),
        ("flatten", _FLATTEN, (1, 8), (2,)),
        ("fc", _lin(8, 2), (1, 2), (3,)),
    )


@pytest.mark.parametrize(
    ("graphs", "reason"),
    [
        (_add_function(""), "har/model: node 'add' training odt_type '' is not a name"),
        # its module graph's type is '' too, which validate meets first
        (_typeless_relu(), "har/model/relu: type '' is not a name"),
    ],
    ids=["function", "node-type"],
)
def test_validate_refuses_an_empty_name(graphs, reason: str) -> None:
    assert _refused(graphs) == reason


# --- C names against what the translation unit sees ------------------------------------


@pytest.mark.parametrize("name", ["Tensor", "LinearApi", "linearApi", "model"])
def test_program_named_like_a_framework_header_is_refused(name: str) -> None:
    # ir2c writes <p>.h; with the framework's include directories on the path, an
    # #include of either file can find the other
    message = _refused(_graphs(name))
    assert message.startswith(f"{name}/program: program name {name!r}")
    if name != "model":  # model_t clashes first
        assert f"{name}.h" in message


@pytest.mark.parametrize("name", ["sparsityConfig", "Entry"])
def test_program_named_like_a_framework_struct_tag_is_refused(name: str) -> None:
    # Tensor.h's typedef struct sparsityConfig {...} sparsityConfig and DataStorage.h's
    # struct Entry have no <X>_t typedef, so no framework stem catches them
    assert _refused(_graphs(name)) == (
        f"{name}/program: program name {name!r} would make ir2c's struct {name} clash with "
        "a struct, union or enum tag the framework headers declare"
    )


def test_program_whose_data_struct_is_a_framework_tag_keeps_the_stem_message() -> None:
    # ir2c's struct csvData would clash with CSVHelper.h's tag, but csv_t clashes first:
    # the tag rule comes after every other program name rule
    assert _refused(_graphs("csv")) == (
        "csv/program: program name 'csv' would make ir2c's csv_t or csvInit clash with a "
        "C framework or library name"
    )


@pytest.mark.parametrize("name", ["stdio", "Math", "limits"])
def test_program_named_like_a_c_library_header_is_refused(name: str) -> None:
    # -I directories come before the system ones for <...> includes too: the generated
    # stdio.h would stand in for <stdio.h> in every framework header
    assert _refused(_graphs(name)) == (
        f"{name}/program: program name {name!r} would make ir2c write {name}.h, the file "
        "name of a C standard library header (macOS and Windows file systems ignore case)"
    )


@pytest.mark.parametrize(
    "name",
    # the last five sit next to refused platform names: key_t, mode_t, timer_t, id_t and
    # glibc's features.h
    ["har", "HAR", "kws", "net1", "tcn", "mnist", "ecgAe", "keys", "modes", "timer1", "ids",
     "feature"],
)
def test_program_named_unlike_any_header_or_type_is_accepted(name: str) -> None:
    validate(Ir(_graphs(name)))


_MACRO = "is a C library or compiler macro; the generated C would expand it"
_BUILD_MACRO = (
    "is a macro the framework's build defines for every program that links it; the "
    "generated C would expand it"
)


@pytest.mark.parametrize(
    ("graphs", "reason"),
    [
        # a split is a field of <p>Data_t: UINT32_MAX would become 4294967295U there
        (_split_named("har", "UINT32_MAX"), f"har/data: split name 'UINT32_MAX' {_MACRO}"),
        (_split_named("har", "EOF"), f"har/data: split name 'EOF' {_MACRO}"),
        # C23 macros: gcc 15 compiles C23 by default
        (_split_named("har", "UINT32_WIDTH"), f"har/data: split name 'UINT32_WIDTH' {_MACRO}"),
        (_split_named("har", "BOOL_MAX"), f"har/data: split name 'BOOL_MAX' {_MACRO}"),
        (_quantized(objects={"sym8": _SYM8, "NULL": _SYM8}),
         f"har/quant: object name 'NULL' {_MACRO}"),
        (_renamed_fc("stdin"), f"har/model/stdin: node name 'stdin' {_MACRO}"),
        # gcc predefines linux in its GNU modes, the default ones
        (_graphs("linux"), f"linux/program: program name 'linux' {_MACRO}"),
        # Model.h, which <p>.h includes, defines MODEL_MAX_ARITY as 2u
        (_split_named("har", "MODEL_MAX_ARITY"),
         "har/data: split name 'MODEL_MAX_ARITY' is a framework macro or enum constant, "
         "which the generated C sees"),
        # Common__hdrs passes DEBUG_MODE_ERROR=true to every consumer: the field would
        # become `const dataset_t *true`
        (_split_named("har", "DEBUG_MODE_ERROR"),
         f"har/data: split name 'DEBUG_MODE_ERROR' {_BUILD_MACRO}"),
        # defined only when the build option is on; a preset can turn it on
        (_renamed_fc("ODT_SCALE_STRICT"),
         f"har/model/ODT_SCALE_STRICT: node name 'ODT_SCALE_STRICT' {_BUILD_MACRO}"),
        # CMake's Release build type adds -DNDEBUG: the field would become
        # `const dataset_t *1`
        (_split_named("har", "NDEBUG"),
         "har/data: split name 'NDEBUG' is the C standard's assert switch, which CMake's "
         "release build types define for every source; the generated C would expand it"),
    ],
    ids=["split-limit", "split-eof", "split-c23-width", "split-c23-limit", "object-null",
         "node-stream", "program-predefined", "split-framework-macro",
         "split-build-definition", "node-optional-build-definition", "split-ndebug"],
)
def test_names_that_are_macros_are_refused(graphs, reason: str) -> None:
    assert _refused(graphs) == reason


_RESERVED = (
    "is a reserved identifier (C reserves names starting with __ or with _ and a "
    "capital letter)"
)


@pytest.mark.parametrize(
    ("graphs", "reason"),
    [
        # every name ir2c derives from a program name has file scope: _ft_t, _ftInit
        (_graphs("_ft"),
         "_ft/program: program name '_ft' starts with _, which C reserves for file-scope "
         "names such as ir2c's _ft_t"),
        (_graphs("__LINE__"), f"__LINE__/program: program name '__LINE__' {_RESERVED}"),
        (_split_named("har", "_Train"), f"har/data: split name '_Train' {_RESERVED}"),
        (_renamed_fc("__x"), f"har/model/__x: node name '__x' {_RESERVED}"),
    ],
    ids=["program-underscore", "program-predefined-macro", "split", "node"],
)
def test_reserved_names_are_refused(graphs, reason: str) -> None:
    assert _refused(graphs) == reason


def test_node_named_like_a_sequential_child_is_accepted() -> None:
    # torch2ir names nn.Sequential children _0, _1, ...; ir2c's C stem for _0 is n_0
    validate(Ir(_renamed_fc("_0")))


@pytest.mark.parametrize(
    ("name", "macro"), [("step", "STEP_LR"), ("exponential", "EXPONENTIAL_LR")]
)
def test_program_macro_clashing_with_a_framework_constant_is_refused(
    name: str, macro: str
) -> None:
    # <P>_LR would rewrite the framework's lrSchedulerType_t constant of that spelling
    assert _refused(_graphs(name)) == (
        f"{name}/program: program name {name!r} would make ir2c's {name}.h define {macro}, "
        "which the framework or C library headers use already"
    )


# --- names the C library headers declare beyond ISO C ------------------------------------
# In the compilers' default (GNU) modes the C library headers declare more than ISO C
# says; each case breaks the generated C on at least one of glibc, macOS and newlib.

_PLATFORMS = "the C library headers {} on glibc, macOS or newlib"


@pytest.mark.parametrize(
    ("graphs", "reason"),
    [
        (_graphs("asm"), "asm/program: program name 'asm' is a C keyword"),
        (_renamed_fc("asm"), "har/model/asm: node name 'asm' is a C keyword"),
    ],
    ids=["program", "node"],
)
def test_gnu_keyword_asm_is_refused(graphs, reason: str) -> None:
    # asm is a keyword in gcc's and clang's default modes
    assert _refused(graphs) == reason


_LONE_UNDERSCORE = (
    "is a lone underscore; the names ir2c builds from it (_Set, _Loader, _Q) start with _ "
    "and a capital letter, which C reserves"
)


@pytest.mark.parametrize(
    ("graphs", "reason"),
    [
        (_split_named("har", "_"), f"har/data: split name '_' {_LONE_UNDERSCORE}"),
        (_quantized(objects={"sym8": _SYM8, "_": _SYM8}),
         f"har/quant: object name '_' {_LONE_UNDERSCORE}"),
    ],
    ids=["split", "object"],
)
def test_a_lone_underscore_is_refused(graphs, reason: str) -> None:
    assert _refused(graphs) == reason


@pytest.mark.parametrize("name", ["id", "key", "mode", "timer", "dev"])
def test_program_named_like_a_platform_typedef_is_refused(name: str) -> None:
    # sys/types.h, which stdlib.h includes in the default modes, declares id_t, key_t, ...
    assert _refused(_graphs(name)) == (
        f"{name}/program: program name {name!r} would make ir2c's {name}_t clash with a "
        f"typedef {_PLATFORMS.format('declare')}"
    )


@pytest.mark.parametrize("name", ["timeval", "timespec"])
def test_program_named_like_a_platform_struct_tag_is_refused(name: str) -> None:
    assert _refused(_graphs(name)) == (
        f"{name}/program: program name {name!r} would make ir2c's struct {name} clash with "
        f"a struct, union or enum tag {_PLATFORMS.format('declare')}"
    )


@pytest.mark.parametrize("name", ["features", "Availability", "availability", "endian"])
def test_program_named_like_a_platform_header_is_refused(name: str) -> None:
    # the generated features.h would stand in for glibc's in every system header; the
    # macOS SDK's is Availability.h, which availability.h is on its file system
    assert _refused(_graphs(name)) == (
        f"{name}/program: program name {name!r} would make ir2c write {name}.h, the file "
        f"name of a header {_PLATFORMS.format('include')} (macOS and Windows file systems "
        "ignore case)"
    )


_PLATFORM_MACRO = (
    f"is a macro {_PLATFORMS.format('define')}; the generated C would expand it"
)


@pytest.mark.parametrize(
    ("graphs", "reason"),
    [
        (_split_named("har", "M_PI"), f"har/data: split name 'M_PI' {_PLATFORM_MACRO}"),
        (_renamed_fc("LITTLE_ENDIAN"),
         f"har/model/LITTLE_ENDIAN: node name 'LITTLE_ENDIAN' {_PLATFORM_MACRO}"),
        # newlib defines quad as quad_t: the macro rule speaks before the typedef rule
        (_graphs("quad"), f"quad/program: program name 'quad' {_PLATFORM_MACRO}"),
        # the field <o>Q ir2c names after a quant object: macOS defines SI_MESGQ
        (_quantized(objects={"sym8": _SYM8, "SI_MESG": _SYM8}),
         "har/quant: object name 'SI_MESG' would make ir2c's struct field SI_MESGQ, a macro "
         "or enum constant of the framework or C library headers"),
    ],
    ids=["split", "node", "program", "object-field"],
)
def test_names_that_are_platform_macros_are_refused(graphs, reason: str) -> None:
    assert _refused(graphs) == reason


# The framework tables in odt.ir.cnames, re-derived from the headers and the CMakeLists: a
# stale table lets a name through whose C clashes with the framework. Each rule is the one
# in the comment above its table.
SRC = Path(__file__).resolve().parents[3] / "src"
_C_COMMENT = re.compile(r"/\*.*?\*/|//[^\n]*", re.S)
_FN_POINTER = re.compile(r"\(\s*\*\s*([A-Za-z_]\w*)\s*\)")
_LAST_NAME = re.compile(r"([A-Za-z_]\w*)\s*(?:\[[^\]]*\]\s*)*$")
_STEM_FUNCTION = re.compile(
    r"\b([A-Za-z_]\w*)(?:Init|Train|Evaluate|Predict|Free|OneHotLabels)\s*\("
)
_DEFINE = re.compile(r"^[ \t]*#[ \t]*define[ \t]+([A-Za-z_]\w*)", re.M)
_ENUM_BODY = re.compile(r"\benum\b[^{;]*\{([^}]*)\}")
_C_STRING = re.compile(r'"(?:\\.|[^"\\\n])*"')
_TAG = re.compile(r"\b(?:struct|union|enum)\s+([A-Za-z_]\w*)")
_CMAKE_COMMENT = re.compile(r"#[^\n]*")
_DEFINITION_CALL = re.compile(
    r"\b(target_compile_definitions|add_compile_definitions|add_definitions)\s*\(([^)]*)\)",
    re.I,
)
_IDENTIFIER = re.compile(r"[A-Za-z_]\w*")
_NO_SOURCES = pytest.mark.skipif(
    not SRC.is_dir(), reason="no framework sources next to the package"
)


def _framework_headers():
    """Every framework header's path and its text without comments."""
    for path in sorted(SRC.glob("**/include/*.h")):
        yield path, _C_COMMENT.sub(" ", path.read_text())


def _typedef_names(header: str):
    """The name each ``typedef`` declares: after a struct/enum body, a plain type, or a
    function pointer ``(*name)``."""
    for match in re.finditer(r"\btypedef\b", header):
        depth, end = 0, match.end()
        while header[end] != ";" or depth:
            depth += {"{": 1, "}": -1}.get(header[end], 0)
            end += 1
        declarator = header[match.end() : end]
        declarator = declarator[declarator.rfind("}") + 1 :]
        pointer = _FN_POINTER.search(declarator)
        yield pointer.group(1) if pointer else _LAST_NAME.search(declarator).group(1)


def _constant_names(header: str):
    """Every ``#define`` name and enum constant. An enum value holding a comma (a macro
    call) would split wrongly; the drift then names the broken piece."""
    yield from _DEFINE.findall(header)
    for body in _ENUM_BODY.findall(header):
        for entry in body.split(","):
            if name := entry.partition("=")[0].strip():
                yield name


def _definition_names(path: Path):
    """The macro name of every definition the CMakeLists passes on: the INTERFACE and
    PUBLIC items of ``target_compile_definitions``, every item of
    ``add_compile_definitions`` and every ``-D`` item of ``add_definitions``."""
    cmake = _CMAKE_COMMENT.sub(" ", path.read_text())
    for command, arguments in _DEFINITION_CALL.findall(cmake):
        command, items = command.lower(), arguments.split()
        scoped = command == "target_compile_definitions"
        if scoped:
            items = items[1:]  # the target
        exported = not scoped
        for item in items:
            if scoped and item in ("INTERFACE", "PUBLIC", "PRIVATE"):
                exported = item != "PRIVATE"
            elif command == "add_definitions" and not item.startswith("-D"):
                continue  # a compiler flag, which add_definitions takes too
            elif exported:
                yield _definition_name(path, item)


def _definition_name(path: Path, item: str) -> str:
    """The macro name of ``NAME``, ``-DNAME``, ``NAME=value`` or a generator expression
    around one (``$<$<BOOL:${OPTION}>:NAME>``; its condition is dropped whole). Any other
    item fails the test, a ``${...}`` in the name among them, so a new form gets read
    rather than pasted into the table."""
    definition = item
    if item.startswith("$<") and item.endswith(">"):
        definition = _generator_content(item[2:-1])
    name = definition.removeprefix("-D").partition("=")[0]
    if not _IDENTIFIER.fullmatch(name):
        pytest.fail(f"{path}: no macro name in the definition {item!r}")
    return name


def _generator_content(inner: str) -> str:
    """What follows the condition of a conditional generator expression's inside: the part
    after its first ``:`` outside a nested ``$<...>``, or all of it when there is none."""
    depth = 0
    for i, c in enumerate(inner):
        if inner.startswith("$<", i):
            depth += 1
        elif c == ">":
            depth -= 1
        elif c == ":" and not depth:
            return inner[i + 1 :]
    return inner


def _assert_no_drift(found: set[str], table: frozenset[str], name: str) -> None:
    """On drift, fail with the table as the framework sources give it, laid out as in
    cnames.py, so whoever added the #define, constant, typedef, tag, header or compile
    definition pastes it over the old one."""
    if found == table:
        return
    block = textwrap.fill(
        " ".join(sorted(found)),
        width=88,
        initial_indent="    ",
        subsequent_indent="    ",
        break_long_words=False,
        break_on_hyphens=False,
    )
    pytest.fail(
        f"{name} differs from the framework sources (missing: {sorted(found - table)}, "
        f"stale: {sorted(table - found)}); replace it in python/odt/ir/cnames.py with:\n\n"
        f'{name} = frozenset(\n    """\n{block}\n    """.split()\n)\n',
        pytrace=False,
    )


@_NO_SOURCES
def test_framework_stems_are_those_of_the_framework_headers() -> None:
    stems = set()
    for _, header in _framework_headers():
        for name in _typedef_names(header):
            if name.endswith("Data_t"):
                stems.add(name.removesuffix("Data_t"))
            if name.endswith("_t"):
                stems.add(name.removesuffix("_t"))
        stems.update(_STEM_FUNCTION.findall(header))
    _assert_no_drift(stems, cnames.FRAMEWORK_STEMS, "FRAMEWORK_STEMS")


@_NO_SOURCES
def test_framework_headers_are_those_of_the_source_tree() -> None:
    headers = {path.stem.lower() for path, _ in _framework_headers()}
    _assert_no_drift(headers, cnames.FRAMEWORK_HEADERS, "FRAMEWORK_HEADERS")


@_NO_SOURCES
def test_framework_constants_are_those_of_the_headers() -> None:
    constants = {n for _, header in _framework_headers() for n in _constant_names(header)}
    _assert_no_drift(constants, cnames.FRAMEWORK_CONSTANTS, "FRAMEWORK_CONSTANTS")


@_NO_SOURCES
def test_framework_tags_are_those_of_the_headers() -> None:
    # string literals out too: a _Static_assert message's "enum value 0" names no tag
    tags = {
        tag
        for _, header in _framework_headers()
        for tag in _TAG.findall(_C_STRING.sub(" ", header))
    }
    _assert_no_drift(tags, cnames.FRAMEWORK_TAGS, "FRAMEWORK_TAGS")


@_NO_SOURCES
def test_framework_definitions_are_those_of_the_build() -> None:
    definitions = {
        n for path in SRC.glob("**/CMakeLists.txt") for n in _definition_names(path)
    }
    _assert_no_drift(definitions, cnames.FRAMEWORK_DEFINITIONS, "FRAMEWORK_DEFINITIONS")


def test_definition_reader_takes_every_form_the_build_can_export(tmp_path) -> None:
    # the drift test above is only as good as this reader: each form a CMakeLists can use
    # to pass a definition on gives its name, and a PRIVATE one or a plain flag gives none
    cmake = tmp_path / "CMakeLists.txt"
    cmake.write_text(
        "target_compile_definitions(A INTERFACE PLAIN=true PRIVATE HIDDEN)\n"
        "target_compile_definitions(B PUBLIC\n"
        "        $<$<BOOL:${OPTION}>:GATED>)  # PUBLIC COMMENTED_OUT\n"
        "add_compile_definitions(DIRECTORY_WIDE $<$<CONFIG:Debug>:DEBUG_ONLY=1>)\n"
        "add_definitions(-DOLD_STYLE -Wall)\n"
    )
    assert sorted(_definition_names(cmake)) == [
        "DEBUG_ONLY", "DIRECTORY_WIDE", "GATED", "OLD_STYLE", "PLAIN"
    ]


@pytest.mark.parametrize(
    "item", ["${PREFIX}REMAT_CHECK", "$<$<BOOL:${OPTION}>:${PREFIX}REMAT_CHECK>"]
)
def test_definition_reader_refuses_a_variable_in_a_macro_name(tmp_path, item) -> None:
    # read with the variable dropped, ${PREFIX}REMAT_CHECK would pass as REMAT_CHECK
    cmake = tmp_path / "CMakeLists.txt"
    cmake.write_text(f"target_compile_definitions(X INTERFACE {item})\n")
    with pytest.raises(pytest.fail.Exception, match="no macro name in the definition"):
        list(_definition_names(cmake))


def test_odt_ir_does_not_import_torch() -> None:
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "import odt.ir, sys; assert 'torch' not in sys.modules",
        ],
        check=True,
    )
