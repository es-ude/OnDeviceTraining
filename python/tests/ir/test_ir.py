"""The program IR file, its reference checks and merge, on tiny hand-built IRs."""

import json
import subprocess
import sys

import pytest

from elasticai.creator import ir as cir

from odt.ir import FORMAT, VERSION, Ir, IrError, load, merge, validate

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
    assert loaded.programs() == ("har",)
    doc = json.loads((tmp_path / "har.ir.json").read_text())
    assert (doc["format"], doc["version"]) == (FORMAT, VERSION) == ("odt-ir", 1)


def test_load_refuses_other_version(tmp_path) -> None:
    path = tmp_path / "new.ir.json"
    path.write_text(json.dumps({"format": "odt-ir", "version": 2, "graphs": {}}))
    with pytest.raises(IrError, match="version 2"):
        load(path)


def test_validate_names_dangling_reference() -> None:
    # The loop is the only graph that names a split of har/data; the program
    # names a dataset that exists, so only the loop's reference dangles.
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
    ],
    ids=[
        "wrong-kind",
        "no-program",
        "missing-required",
        "order-non-node",
        "softmax-not-last",
        "non-identifier",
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


@pytest.mark.parametrize(
    "weight",
    [
        {"shape": (2, 4), "values": (0.0,) * 7},  # value count is not prod(shape)
        {"shape": (4, 2), "values": (0.0,) * 8},  # shape disagrees with in/out_features
    ],
    ids=["count", "attributes"],
)
def test_validate_refuses_keep_shape_mismatch(weight) -> None:
    params = {"weight": weight, "bias": {"shape": (2,), "values": (0.5, -0.25)}}
    message = _refused(_with(_graphs(), "har/model/fc", params=params))
    assert message.startswith("har/model/fc:")
    assert "weight" in message


def test_validate_refuses_nonfinite_keep_value() -> None:
    params = {
        "weight": {"shape": (2, 4), "values": (0.0,) * 7 + (float("nan"),)},
        "bias": {"shape": (2,), "values": (0.5, -0.25)},
    }
    message = _refused(_with(_graphs(), "har/model/fc", params=params))
    assert message.startswith("har/model/fc:")
    assert "finite" in message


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
