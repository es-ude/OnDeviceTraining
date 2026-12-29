"""``Program``: turns a PyTorch model and the part specs into one program's graphs
(spec sections 4.2 and 5). Every refusal names the program key it concerns."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from torch import nn

from elasticai.creator import ir as cir

from odt.ir import Ir, IrError, kinds, validate
from odt.providers.annotate import annotate
from odt.providers.errors import UnsupportedGraphError, UnsupportedLayerError
from odt.providers.trace import to_shaped_ir

from .parts import (
    CrossEntropySpec,
    DatasetSpec,
    EpochLoopSpec,
    FinetuneLoopSpec,
    SgdSpec,
    SymSpec,
)

_F = cir.DefaultIrFactory()

# the program's part keys; a model key must not shadow one
_PART_KEYS = ("program", "quant", "loss", "optimizer", "data", "loop")
_BATCH_MAX = 0xFFFF  # dataLoaderInit takes a uint16_t batch size
_SEED_MAX = 2**64 - 1  # trainingRngInit takes a uint64_t seed
_KEEP_PARAMS = ("weight", "bias")  # what layerLoadWeights writes


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


@dataclass(frozen=True)
class _Module:
    """A traced module's torch2ir settings and its parameters as handed over."""

    attributes: cir.AttributeMapping
    key_index: int | None  # its node's index in ``order``; None: no parameters
    params: Mapping[str, Mapping[str, tuple]]  # weight/bias -> {shape, values}
    other_state: tuple[str, ...]  # float state ``keep`` cannot carry


def _snapshot(module: nn.Module, attributes, key_index: int) -> _Module:
    """Copy the module's weight and bias as plain floats (exact for float32)."""
    params = {}
    other = []
    for name, p in module.named_parameters():
        if name in _KEEP_PARAMS:
            values = tuple(p.detach().cpu().flatten().tolist())
            params[name] = {"shape": tuple(p.shape), "values": values}
        else:
            other.append(name)
    other += [n for n, buf in module.named_buffers() if buf.is_floating_point()]
    return _Module(
        attributes, key_index if params or other else None, params, tuple(other)
    )


def _plain(root) -> cir.DataGraph:
    """The shaped graph as a plain creator DataGraph, the class ``load`` returns."""
    g = _F.graph(root.attributes)
    g = g.add_nodes(*((n.name, n.attributes) for n in root.nodes.values()))
    return g.add_edges(*((e.src, e.dst, e.attributes) for e in root.edges.values()))


class ModelHandle:
    """A model traced into a program; hand it to ``cross_entropy`` and ``sgd``.

    ``Program.model`` takes the module's structure and weights at that call: later
    changes to the module do not reach the IR.
    """

    def __init__(
        self,
        key: str,
        input_shape: tuple[int, ...],
        graph: cir.DataGraph,
        order: tuple[str, ...],
        modules: Mapping[str, _Module],
    ) -> None:
        self.key = key
        self.input_shape = input_shape
        self._graph = graph
        self._order = order
        self._modules = modules
        self._source = "keep"
        self._quant: dict[str, SymSpec] = {}  # module -> its storage

    def weights(self, source: Literal["keep", "init"]) -> None:
        """``keep``: the module's weights go into the IR and the C program starts
        from them. ``init``: the C program draws them from its seeded init keys,
        the keys a hand-written trainer for the same layers uses."""
        if source not in ("keep", "init"):
            raise IrError(
                self.key, f"weights source {source!r} is not 'keep' or 'init'"
            )
        self._source = source

    def quantize(self, spec: Mapping[str, SymSpec]) -> None:
        """Store the named nodes' weights (``{"conv2": b.sym(8)}``) in a quantized format;
        every other node stays FLOAT32. v1 quantizes GEMM-family nodes (Conv1d, Linear)
        with ``sym``. A later call replaces a node's earlier setting."""
        for name, setting in spec.items():
            where = f"{self.key}/{name}"
            node = self._graph.nodes.get(name)
            if node is None or name not in self._order:
                raise IrError(where, f"quantize names no node of {self.key}")
            if node.type not in kinds.GEMM_TYPES:
                raise IrError(
                    where,
                    f"quantize takes the GEMM-family nodes ({', '.join(kinds.GEMM_TYPES)}), "
                    f"not a {node.type}",
                )
            if not isinstance(setting, SymSpec):
                raise IrError(where, f"quantize takes a b.sym(...) setting, not {setting!r}")
            low, high = kinds.SYM_BITS
            if not _is_int(setting.bits) or not low <= setting.bits <= high:
                raise IrError(where, f"sym bits {setting.bits!r} is not in [{low}, {high}]")
            if setting.rounding not in kinds.SYM_ROUNDINGS:
                raise IrError(
                    where,
                    f"sym rounding {setting.rounding!r} is not one of "
                    f"{', '.join(kinds.SYM_ROUNDINGS)}",
                )
        for name, setting in spec.items():
            self._quant[self._graph.nodes[name].attributes["implementation"]] = setting

    def _quant_objects(self) -> dict[str, dict[str, object]]:
        """The quant part's objects: one per setting the quantized nodes use."""
        return {
            s.name: {"kind": kinds.SYM, "bits": s.bits, "rounding": s.rounding}
            for s in self._quant.values()
        }

    def _loss_node_taken(self) -> bool:
        return (
            kinds.LOSS_SOFTMAX in self._graph.nodes
            or kinds.LOSS_SOFTMAX in self._modules
        )

    def _graphs(self) -> dict[str, cir.DataGraph]:
        """The model graph with the loss-added Softmax, and one graph per module."""
        g = self._graph
        (out,) = [n.name for n in g.nodes.values() if n.type == "output"]
        (pred,) = g.predecessors[out]
        shape = g.edges[(pred, out)].attributes["shape"]
        pred_training = g.nodes[pred].attributes["training"]
        training = {
            "odt_type": "SOFTMAX",
            "frozen": False,
            "out_shape": shape,
            "output_q": pred_training["output_q"],
            "prop_loss_q": pred_training["prop_loss_q"],
            "track_running_stats": False,
            # buffer ids: 0 = the input, j + 1 = the output of order[j]
            "inputs": (self._order.index(pred) + 1,),
        }
        softmax = cir.attribute(
            type="softmax", implementation=kinds.LOSS_SOFTMAX, training=training
        )
        g = (
            g.remove_edge(pred, out)
            .add_node(kinds.LOSS_SOFTMAX, softmax)
            .add_edges(
                (pred, kinds.LOSS_SOFTMAX, cir.attribute(shape=shape)),
                (kinds.LOSS_SOFTMAX, out, cir.attribute(shape=shape)),
            )
        )
        order = (*self._order, kinds.LOSS_SOFTMAX)
        graphs = {
            self.key: g.with_attributes(g.attributes | cir.attribute(order=order))
        }
        for impl, m in self._modules.items():
            graphs[f"{self.key}/{impl}"] = _F.graph(self._module_attributes(impl, m))
        graphs[f"{self.key}/{kinds.LOSS_SOFTMAX}"] = _F.graph(
            cir.attribute(type="softmax", dim=1, origin=kinds.LOSS_ORIGIN)
        )
        return graphs

    def _module_attributes(self, impl: str, m: _Module) -> cir.AttributeMapping:
        if m.key_index is None:
            return m.attributes
        init = {"source": self._source, "key_index": m.key_index}
        attributes = m.attributes
        if impl in self._quant:
            name = self._quant[impl].name
            quant = {
                "forward_math": kinds.SYM_INT32,
                "weight": name,
                **({"bias": name} if "bias" in m.params else {}),
                "wires": kinds.F32,
                "grads": kinds.F32,
            }
            attributes = attributes | cir.attribute(quant=quant)
        if self._source == "init":
            return attributes | cir.attribute(init=init)
        if m.other_state:
            raise IrError(
                f"{self.key}/{impl}",
                f"weights 'keep' carries only {' and '.join(_KEEP_PARAMS)}; this "
                f"{m.attributes['type']} also holds {', '.join(m.other_state)}",
            )
        return attributes | cir.attribute(init=init, params=m.params)


@dataclass(frozen=True)
class DataHandle:
    """The program's data; ``train``, ``val``, ``test`` (or ``split(name)``) are the
    split references a loop takes."""

    key: str
    splits: tuple[str, ...]

    def split(self, name: str) -> str:
        if name not in self.splits:
            raise IrError(
                self.key, f"has no split {name!r} (splits: {', '.join(self.splits)})"
            )
        return f"{self.key}:{name}"

    @property
    def train(self) -> str:
        return self.split("train")

    @property
    def val(self) -> str:
        return self.split("val")

    @property
    def test(self) -> str:
        return self.split("test")


@dataclass(frozen=True)
class _Data:
    spec: DatasetSpec
    batch: int
    shuffle: bool
    reshuffle_per_epoch: bool


class Program:
    """One training program: a model, its data, loss, optimizer and loop.

    ``name`` prefixes every IR key and every generated C symbol, so it must be a
    C identifier that is no C keyword. Each part is set once; ``finish`` writes
    the graphs with every default spelled out and validates them.
    """

    def __init__(self, name: str, seed: int) -> None:
        if problem := kinds.program_name_problem(name):
            raise IrError(f"{name}/program", f"program name {problem}")
        if not _is_int(seed) or not 0 <= seed <= _SEED_MAX:
            raise IrError(f"{name}/program", f"seed {seed!r} is not a uint64 value")
        self.name = name
        self.seed = seed
        self._model: ModelHandle | None = None
        self._data: _Data | None = None
        self._loss: CrossEntropySpec | None = None
        self._optimizer: SgdSpec | None = None
        self._loop: EpochLoopSpec | FinetuneLoopSpec | None = None

    def _key(self, part: str) -> str:
        return f"{self.name}/{part}"

    def _once(self, part: str, current: object) -> None:
        if current is not None:
            raise IrError(self._key(part), f"is set already; a program has one {part}")

    def model(
        self, key: str, module: nn.Module, input_shape: tuple[int, int]
    ) -> ModelHandle:
        """Trace ``module`` at one item of ``input_shape`` (``(C, L)``, no batch)
        and take its weights; v1 programs train one model.

        This snapshots the module's current weights for ``keep``: load trained
        weights into the module before calling it."""
        where = self._key(key)
        if self._model is not None:
            raise IrError(where, f"the program trains {self._model.key} already")
        if problem := kinds.c_name_problem(key):
            raise IrError(where, f"model key {problem}")
        if key in _PART_KEYS:
            raise IrError(where, f"model key {key!r} is the key of a program part")
        input_shape = tuple(input_shape)
        try:
            shaped, registry = to_shaped_ir(module, (1, *input_shape))
            annotated = annotate(shaped, registry, module)
        except (UnsupportedLayerError, UnsupportedGraphError) as err:
            node = err.where if isinstance(err, UnsupportedLayerError) else err.node
            err.args = (f"{where}/{node}: {err}",)
            raise
        except ValueError as err:  # a bad input shape or dtype
            err.args = (f"{where}: {err}",)
            raise
        order = annotated.order
        for name in order:
            if problem := kinds.c_name_problem(name):
                raise IrError(f"{where}/{name}", f"node name {problem}")
        graph = _plain(annotated.root)
        index = {
            graph.nodes[n].attributes["implementation"]: i
            for i, n in enumerate(order)
            if graph.nodes[n].type != "function"
        }
        modules = {
            impl: _snapshot(
                module.get_submodule(impl), registry[impl].attributes, index[impl]
            )
            for impl in registry
        }
        self._model = ModelHandle(where, input_shape, graph, order, modules)
        return self._model

    def data(
        self,
        spec: DatasetSpec,
        batch: int,
        shuffle: bool = True,
        reshuffle_per_epoch: bool = True,
    ) -> DataHandle:
        """``batch``, ``shuffle`` and the per-epoch reshuffle apply to the split the
        loop trains on; every other split is read one item at a time, in order.
        Every split drops a short last batch (``dropLast``), as train_c.c does."""
        where = self._key("data")
        self._once("data", self._data)
        shape = spec.item_shape
        if not shape or not all(_is_int(d) and d > 0 for d in shape):
            raise IrError(where, f"item_shape {shape} is not a tuple of positive ints")
        classes = spec.labels.classes
        if not _is_int(classes) or classes < 1:
            raise IrError(where, f"labels need a positive class count, not {classes!r}")
        if not spec.splits or len(set(spec.splits)) != len(spec.splits):
            raise IrError(where, f"splits {spec.splits} must be distinct and non-empty")
        for split in spec.splits:
            # a split becomes a field of the generated <p>Data_t
            if problem := kinds.c_name_problem(split):
                raise IrError(where, f"split name {problem}")
        if not _is_int(batch) or not 1 <= batch <= _BATCH_MAX:
            raise IrError(where, f"batch {batch!r} is not in [1, {_BATCH_MAX}]")
        for flag, value in (
            ("shuffle", shuffle),
            ("reshuffle_per_epoch", reshuffle_per_epoch),
        ):
            if not isinstance(value, bool):
                raise IrError(where, f"{flag} must be a bool, not {value!r}")
        # reshuffling an unshuffled loader is meaningless; the default must not
        # turn a plain shuffle=False into a contradiction
        reshuffle = shuffle and reshuffle_per_epoch
        self._data = _Data(spec, batch, shuffle, reshuffle)
        return DataHandle(where, spec.splits)

    def _check_model(self, where: str, model: "ModelHandle") -> None:
        if self._model is None or model is not self._model:
            raise IrError(
                where, f"names a model that is not this program's ({model.key})"
            )

    def loss(self, spec: CrossEntropySpec) -> None:
        """Cross-entropy; appends the ``loss_softmax`` node to the model's order."""
        where = self._key("loss")
        self._once("loss", self._loss)
        self._check_model(where, spec.model)
        if spec.backward_reduction not in kinds.REDUCTIONS:
            raise IrError(
                where,
                f"backward_reduction {spec.backward_reduction!r} is not one of "
                f"{', '.join(kinds.REDUCTIONS)}",
            )
        if spec.model._loss_node_taken():
            raise IrError(
                f"{spec.model.key}/{kinds.LOSS_SOFTMAX}",
                "the model already has a node or module of this name, which the "
                "cross-entropy loss needs for its Softmax",
            )
        self._loss = spec

    def optimizer(self, spec: SgdSpec) -> None:
        where = self._key("optimizer")
        self._once("optimizer", self._optimizer)
        self._check_model(where, spec.model)
        if not _is_real(spec.lr) or spec.lr <= 0:
            raise IrError(where, f"lr {spec.lr!r} is not a finite positive number")
        for name in ("momentum", "weight_decay"):
            value = getattr(spec, name)
            if not _is_real(value) or value < 0:
                raise IrError(where, f"{name} {value!r} is not a finite number >= 0")
        self._optimizer = spec

    def loop(self, spec: EpochLoopSpec | FinetuneLoopSpec) -> None:
        """The training loop. A finetune loop's freeze names are checked against the
        model at ``finish``."""
        where = self._key("loop")
        self._once("loop", self._loop)
        if isinstance(spec, EpochLoopSpec):
            if not _is_int(spec.epochs) or spec.epochs < 1:
                raise IrError(where, f"epochs {spec.epochs!r} is not a positive int")
        else:
            if not spec.stages:
                raise IrError(where, "a finetune loop needs at least one stage")
            for i, stage in enumerate(spec.stages, 1):
                if not _is_int(stage.epochs) or stage.epochs < 1:
                    raise IrError(
                        where, f"stage {i}: epochs {stage.epochs!r} is not a positive int"
                    )
                for name in set(stage.freeze):
                    if stage.freeze.count(name) > 1:
                        raise IrError(where, f"stage {i} freezes {name!r} twice")
        self._loop = spec

    def _train_split(self, data: _Data, loop: EpochLoopSpec | FinetuneLoopSpec) -> str:
        """The split the loop trains on; it takes the data call's batch settings."""
        prefix = f"{self._key('data')}:"
        split = loop.train.removeprefix(prefix)
        if not loop.train.startswith(prefix) or split not in data.spec.splits:
            raise IrError(
                self._key("loop"),
                f"train names {loop.train!r}, not a split of {self._key('data')} "
                f"(splits: {', '.join(data.spec.splits)})",
            )
        return split

    def finish(self) -> Ir:
        """The program's graphs with every default written out, validated."""
        parts = {
            "model": self._model,
            "data": self._data,
            "loss": self._loss,
            "optimizer": self._optimizer,
            "loop": self._loop,
        }
        if missing := [part for part, value in parts.items() if value is None]:
            raise IrError(
                self._key("program"),
                f"has no {', '.join(missing)}; set every part first",
            )
        model, data, loss, opt, loop = (
            self._model,
            self._data,
            self._loss,
            self._optimizer,
            self._loop,
        )
        if data.spec.item_shape != model.input_shape:
            raise IrError(
                self._key("data"),
                f"item_shape {data.spec.item_shape} differs from {model.key}'s input "
                f"shape {model.input_shape}",
            )
        train = self._train_split(data, loop)
        for role, ref in (("eval", loop.eval), ("test", loop.test)):
            # trainingRun needs distinct loaders, and an evaluated split read with
            # the train batch and shuffle would not be read in order
            if ref == loop.train:
                raise IrError(
                    self._key("loop"),
                    f"{role} names the train split {ref!r}; evaluate on another split",
                )
        graphs = model._graphs()

        def part(key: str, **attributes) -> None:
            graphs[self._key(key)] = _F.graph(cir.attribute(attributes))

        part(
            "program",
            type=kinds.PROGRAM,
            name=self.name,
            model=model.key,
            loss=self._key("loss"),
            optimizer=self._key("optimizer"),
            data=self._key("data"),
            loop=self._key("loop"),
            quant=self._key("quant"),
            seed=self.seed,
        )
        part("quant", type=kinds.QUANT, objects=model._quant_objects(), default=kinds.FLOAT32)
        part(
            "loss",
            type=kinds.LOSS,
            fn=kinds.CROSS_ENTROPY,
            backward_reduction=loss.backward_reduction,
            model=model.key,
        )
        part(
            "optimizer",
            type=kinds.OPTIMIZER,
            algorithm=kinds.SGD,
            model=model.key,
            lr=float(opt.lr),
            momentum=float(opt.momentum),
            weight_decay=float(opt.weight_decay),
            state_q=kinds.FLOAT32,
            update_math=kinds.FLOAT32,
            write_back_rounding=kinds.SR_HALF_AWAY,
        )
        evaluate = {"batch": 1, "shuffle": False, "reshuffle_per_epoch": False}
        trained = {
            "batch": data.batch,
            "shuffle": data.shuffle,
            "reshuffle_per_epoch": data.reshuffle_per_epoch,
        }
        labels = data.spec.labels
        part(
            "data",
            type=kinds.DATASET,
            item_shape=data.spec.item_shape,
            labels={"given": labels.given, "as": labels.as_, "classes": labels.classes},
            splits={
                s: (trained if s == train else evaluate) | {"drop_last": True}
                for s in data.spec.splits
            },
        )
        refs = {
            k: v for k, v in (("eval", loop.eval), ("test", loop.test)) if v is not None
        }
        if isinstance(loop, EpochLoopSpec):
            kind = {"kind": kinds.EPOCH_LOOP, "epochs": loop.epochs}
        else:
            stages = tuple(
                {"epochs": s.epochs, "freeze": s.freeze} for s in loop.stages
            )
            kind = {"kind": kinds.FINETUNE_LOOP, "stages": stages}
        part(
            "loop",
            type=kinds.LOOP,
            **kind,
            stop_on_non_finite_loss=True,
            train=loop.train,
            **refs,
        )
        ir = Ir(graphs)
        validate(ir)
        return ir
