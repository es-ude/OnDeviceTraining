"""One emitter per loop kind: the recipe constants a loop adds to the header, the
fields it adds to ``<p>_t``, the static functions it needs and the body of ``<p>Train``."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass

from odt.ir import kinds

from . import ctree as c


@dataclass(frozen=True)
class Carry:
    """Where one parameter layer's weight and bias sit in ``h->carry`` between stages."""

    index: int  # the layer's slot in h->layers
    weight: int  # offset of its weight, in floats
    bias: int | None  # offset of its bias; None without one


@dataclass(frozen=True)
class TrainContext:
    """What a loop emitter reads besides its own loop graph."""

    name: str  # the program name, prefixing its functions
    prefix: str  # the program's constant prefix, e.g. ``HAR``
    loss: c.Init  # the lossConfig_t initializer
    train_loader: c.Expr
    eval_loader: c.Expr  # NULL when the loop evaluates nothing
    reshuffle: bool  # the train split's reshuffle_per_epoch
    carry: tuple[Carry, ...]  # every parameter layer, in model order
    carry_floats: int  # the floats of all parameters
    teardown: tuple[c.Stmt, ...]  # freeOptim and every layer's free, as <p>Free runs them
    build: Callable[[int], tuple[c.Stmt, ...]]  # stage k's layers (loading h->carry) and wiring
    optimizer: tuple[c.Stmt, ...]  # the optimizer over h->model, as <p>Init makes it


@dataclass(frozen=True)
class LoopC:
    defines: tuple[tuple[str, c.Expr], ...]  # (suffix, value): ``<P>_<suffix>``
    body: tuple[c.Stmt, ...]
    doc: str  # <p>Train's header comment
    fields: tuple[c.Param, ...] = ()  # appended to <p>_t
    init: tuple[c.Stmt, ...] = ()  # appended to <p>Init
    functions: tuple[c.Function, ...] = ()  # static, defined before <p>Train
    headers: tuple[str, ...] = ()  # the API headers those need
    instance_doc: str = ""  # appended to <p>_t's header comment, from a new line


_CALLBACK_DOC = "onEpoch(info, evalStats, ctx) runs after every epoch and may be NULL."


def _h(field: str) -> c.Expr:
    return c.Member(c.Id("h"), field, arrow=True)


def _bool(value: bool) -> c.Id:
    return c.Id("true" if value else "false")


def _run_setup(loop: Mapping[str, object], ctx: TrainContext) -> tuple[c.Stmt, ...]:
    """The reshuffle flag, the loss and the run options every trainingRun of the loop takes."""
    options = c.Init((
        c.Designated("callback", c.Id("onEpoch")),
        c.Designated("callbackCtx", c.Id("ctx")),
        c.Designated("stopOnNonFiniteLoss", _bool(loop["stop_on_non_finite_loss"])),
        c.Designated("rng", c.Unary("&", _h("rng"))),
    ))
    return (
        c.ExprStmt(c.Call("dataLoaderSetReshufflePerEpoch", (
            ctx.train_loader, _bool(ctx.reshuffle),
        ))),
        c.Var(c.Type("lossConfig_t", const=True), "loss", ctx.loss),
        c.Var(c.Type("trainingRunOptions_t", const=True), "options", options),
    )


def _run(ctx: TrainContext, epochs: str) -> c.Call:
    return c.Call("trainingRun", (
        c.Unary("&", _h("model")), c.Id("loss"), ctx.train_loader, ctx.eval_loader,
        _h("optimizer"), c.Id(epochs), c.Id("calculateGradsSequential"),
        c.Id("inferenceWithLoss"), c.Unary("&", c.Id("options")),
    ))


def _epoch(loop: Mapping[str, object], ctx: TrainContext) -> LoopC:
    """One trainingRun over ``epochs``, evaluating after each epoch; the run's
    keys come from the instance's rng."""
    body = (*_run_setup(loop, ctx), c.Return(_run(ctx, f"{ctx.prefix}_EPOCHS")))
    doc = ("Runs the training loop on the instance; a second call trains on from the first.\n"
           + _CALLBACK_DOC)
    return LoopC((("EPOCHS", c.Int(loop["epochs"], "u")),), body, doc)


def _carry_ptr(offset: int | None) -> c.Expr:
    if offset is None:
        return c.Id("NULL")
    return _h("carry") if offset == 0 else c.Binary("+", _h("carry"), c.Int(offset))


def carry_args(slot: Carry) -> tuple[c.Expr, c.Expr]:
    """The weight and bias pointers of one layer's place in ``h->carry``."""
    return _carry_ptr(slot.weight), _carry_ptr(slot.bias)


def _stage_text(k: int, freeze: tuple[str, ...]) -> str:
    """What stage k freezes on top of the model's own frozen nodes."""
    return f"stage {k} freezes " + (", ".join(freeze) if freeze else "no node")


def _switch(ctx: TrainContext, k: int) -> c.Function:
    """Stage k's model: freezing is create-time only, so the layers are built anew and
    take the weights the previous stage trained, in memory."""
    reads = tuple(
        c.ExprStmt(c.Call("layerReadWeights", (
            c.Index(_h("layers"), c.Int(slot.index)), *carry_args(slot),
        )))
        for slot in ctx.carry
    )
    body = (
        c.Comment("the trained weights, out before their layers go"),
        *reads,
        *ctx.teardown,
        *ctx.build(k),
        *ctx.optimizer,
    )
    instance = c.Param(c.Type(f"{ctx.name}_t", pointers=1), "h")
    return c.Function(c.Type("void"), f"{ctx.name}Stage{k}", (instance,), body, static=True)


def _finetune(loop: Mapping[str, object], ctx: TrainContext) -> LoopC:
    """One trainingRun per stage over one rng and one set of loaders; between two
    stages the model is rebuilt with the next stage's frozen nodes and a new optimizer.
    Reference: examples/har_classifier/train_c_finetune.c, which carries the weights
    through an ODTS file instead."""
    stages = loop["stages"]
    last = len(stages)
    started = _h("stage")
    again = (
        c.ExprStmt(c.Call("fprintf", (
            c.Id("stderr"),
            c.Str(f"{ctx.name}Train: the stages are trained already; a finetune program "
                  "trains once\n"),
        ))),
        c.ExprStmt(c.Call("exit", (c.Int(1),))),
    )
    body: list[c.Stmt] = [
        c.If(c.Binary("!=", started, c.Int(0, "u")), again),
        *_run_setup(loop, ctx),
    ]
    functions = []
    for k, stage in enumerate(stages, 1):
        text = _stage_text(k, tuple(stage["freeze"]))
        body.append(c.Comment(text + ("; the model Init built" if k == 1 else "")))
        if k > 1:
            functions.append(_switch(ctx, k))
            body.append(c.ExprStmt(c.Call(f"{ctx.name}Stage{k}", (c.Id("h"),))))
        body.append(c.ExprStmt(c.Assign(started, c.Int(k, "u"))))
        run = _run(ctx, f"{ctx.prefix}_STAGE{k}_EPOCHS")
        if k == last:
            body.append(c.Return(run))
            break
        if k == 1:
            body.append(c.Var(c.Type("trainingRunResult_t"), "result", run))
        else:
            body.append(c.ExprStmt(c.Assign(c.Id("result"), run)))
        # a diverged stage ends the loop: the next one would train on its NaNs
        body.append(c.If(c.Member(c.Id("result"), "stoppedOnNonFiniteLoss"),
                         (c.Return(c.Id("result")),)))
    defines = (
        ("NUM_STAGES", c.Int(last, "u")),
        *((f"STAGE{k}_EPOCHS", c.Int(s["epochs"], "u")) for k, s in enumerate(stages, 1)),
        ("CARRY_FLOATS", c.Int(ctx.carry_floats, "u")),
    )
    fields = (
        c.Param(c.Type("size_t"), "stage"),
        c.Param(c.Type("float"), "carry", dims=(c.Id(f"{ctx.prefix}_CARRY_FLOATS"),)),
    )
    doc = (
        f"Trains the stages in order, {ctx.prefix}_STAGE<k>_EPOCHS each; h->stage is the one\n"
        "running or last run. Before stage k > 1 the model is rebuilt with that stage's frozen\n"
        "layers: the weights move over through h->carry, the optimizer starts anew, the rng and\n"
        "the loaders run on. Returns the last stage's result, or that of a stage stopped on a\n"
        "non-finite loss, which ends the loop. Exits when called a second time.\n"
        + _CALLBACK_DOC
    )
    return LoopC(
        defines=defines,
        body=tuple(body),
        doc=doc,
        fields=fields,
        init=(c.ExprStmt(c.Assign(started, c.Int(0, "u"))),),
        functions=tuple(functions),
        headers=("LayerWeightsApi.h",),
        instance_doc=(
            f"It holds the weights carried between stages, {ctx.prefix}_CARRY_FLOATS floats: "
            "give it\nstatic storage, not an MCU stack."
        ),
    )


LOOPS: dict[str, Callable[[Mapping[str, object], TrainContext], LoopC]] = {
    kinds.EPOCH_LOOP: _epoch,
    kinds.FINETUNE_LOOP: _finetune,
}
