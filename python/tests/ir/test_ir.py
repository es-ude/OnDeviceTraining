"""The program IR file, its reference checks and merge, on tiny hand-built IRs."""

import json
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

from elasticai.creator import ir as cir

from odt.ir import FORMAT, VERSION, Ir, IrError, kinds, load, merge, validate

_F = cir.DefaultIrFactory()


def _graph(nodes=(), edges=(), **attributes) -> cir.DataGraph:
    g = _F.graph(cir.attribute(attributes))
    if nodes:
        g = g.add_nodes(*((name, cir.attribute(a)) for name, a in nodes))
    if edges:
        g = g.add_edges(*((s, d, cir.attribute(a)) for s, d, a in edges))
    return g


def _graphs(p: str = "har") -> dict[str, cir.DataGraph]:
    """One complete, valid program: input -> fc -> loss_softmax -> output."""
    model = _graph(
        nodes=(
            ("x", {"type": "input"}),
            ("fc", {"type": "linear", "implementation": "fc"}),
            ("loss_softmax", {"type": "softmax", "implementation": "loss_softmax"}),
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
            splits={"train": split, "val": split, "test": split},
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
    graphs = _graphs()
    model = graphs["har/model"].add_node("fc", cir.attribute(attributes))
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


def test_validate_refuses_program_name_of_a_framework_type() -> None:
    # ir2c would generate model_t, the framework's model typedef
    message = _refused(_graphs("model"))
    assert message.startswith("model/program:")
    assert "clash" in message


SRC = Path(__file__).resolve().parents[3] / "src"
_C_COMMENT = re.compile(r"/\*.*?\*/|//[^\n]*", re.S)
_FN_POINTER = re.compile(r"\(\s*\*\s*([A-Za-z_]\w*)\s*\)")
_LAST_NAME = re.compile(r"([A-Za-z_]\w*)\s*(?:\[[^\]]*\]\s*)*$")
_STEM_FUNCTION = re.compile(
    r"\b([A-Za-z_]\w*)(?:Init|Train|Evaluate|Predict|Free|OneHotLabels)\s*\("
)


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


@pytest.mark.skipif(not SRC.is_dir(), reason="no framework sources next to the package")
def test_framework_stems_are_those_of_the_framework_headers() -> None:
    # the rule in the comment above kinds.FRAMEWORK_STEMS; a stale list lets a program name
    # through whose <p>_t, <p>Data_t or <p>Init clashes with the framework
    stems = set()
    for path in SRC.glob("**/include/*.h"):
        header = _C_COMMENT.sub(" ", path.read_text())
        for name in _typedef_names(header):
            if name.endswith("Data_t"):
                stems.add(name.removesuffix("Data_t"))
            if name.endswith("_t"):
                stems.add(name.removesuffix("_t"))
        stems.update(_STEM_FUNCTION.findall(header))

    missing, stale = sorted(stems - kinds.FRAMEWORK_STEMS), sorted(kinds.FRAMEWORK_STEMS - stems)
    assert not missing, f"missing from FRAMEWORK_STEMS: {missing}"
    assert not stale, f"stale in FRAMEWORK_STEMS: {stale}"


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


def _weight(*shape: int) -> dict:
    return {"shape": shape, "values": (0.0,) * math.prod(shape)}


def _keep(weight: dict) -> dict:
    return {"weight": weight, "bias": {"shape": (2,), "values": (0.5, -0.25)}}


def _linear(weight: dict) -> dict:
    return _with(_graphs(), "har/model/fc", params=_keep(weight))


def _conv1d(weight: dict) -> dict:
    """har/model's fc as a grouped Conv1d(4, 2, kernel_size=3, groups=2)."""
    graphs = _fc_node(type="conv1d", implementation="fc")
    conv = _graph(
        type="conv1d",
        in_channels=4,
        out_channels=2,
        kernel_size=(3,),
        stride=(1,),
        padding=(0,),
        dilation=(1,),
        groups=2,
        bias=True,
        padding_mode="zeros",
        init={"source": "keep", "key_index": 0},
        params=_keep(weight),
    )
    return graphs | {"har/model/fc": conv}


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


def test_validate_refuses_nonfinite_keep_value() -> None:
    params = {
        "weight": {"shape": (2, 4), "values": (0.0,) * 7 + (float("nan"),)},
        "bias": {"shape": (2,), "values": (0.5, -0.25)},
    }
    message = _refused(_with(_graphs(), "har/model/fc", params=params))
    assert message.startswith("har/model/fc:")
    assert "finite" in message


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
         "object 'sym8': bits 16 is not in [2, 12]"),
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
         "object 'sym8': bits '8' is not in [2, 12]"),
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
