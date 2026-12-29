"""One emitter per loop kind: the recipe constants a loop adds to the header and
the body of ``<p>Train``."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass

from odt.ir import kinds

from . import ctree as c


@dataclass(frozen=True)
class TrainContext:
    """What a loop emitter reads besides its own loop graph."""

    prefix: str  # the program's constant prefix, e.g. ``HAR``
    loss: c.Init  # the lossConfig_t initializer
    train_loader: c.Expr
    eval_loader: c.Expr  # NULL when the loop evaluates nothing
    reshuffle: bool  # the train split's reshuffle_per_epoch


@dataclass(frozen=True)
class LoopC:
    defines: tuple[tuple[str, c.Expr], ...]  # (suffix, value): ``<P>_<suffix>``
    body: tuple[c.Stmt, ...]


def _h(field: str) -> c.Expr:
    return c.Member(c.Id("h"), field, arrow=True)


def _bool(value: bool) -> c.Id:
    return c.Id("true" if value else "false")


def _epoch(loop: Mapping[str, object], ctx: TrainContext) -> LoopC:
    """One trainingRun over ``epochs``, evaluating after each epoch; the run's
    keys come from the instance's rng."""
    epochs = f"{ctx.prefix}_EPOCHS"
    options = c.Init((
        c.Designated("callback", c.Id("onEpoch")),
        c.Designated("callbackCtx", c.Id("ctx")),
        c.Designated("stopOnNonFiniteLoss", _bool(loop["stop_on_non_finite_loss"])),
        c.Designated("rng", c.Unary("&", _h("rng"))),
    ))
    run = c.Call("trainingRun", (
        c.Unary("&", _h("model")), c.Id("loss"), ctx.train_loader, ctx.eval_loader,
        _h("optimizer"), c.Id(epochs), c.Id("calculateGradsSequential"),
        c.Id("inferenceWithLoss"), c.Unary("&", c.Id("options")),
    ))
    body = (
        c.ExprStmt(c.Call("dataLoaderSetReshufflePerEpoch", (
            ctx.train_loader, _bool(ctx.reshuffle),
        ))),
        c.Var(c.Type("lossConfig_t", const=True), "loss", ctx.loss),
        c.Var(c.Type("trainingRunOptions_t", const=True), "options", options),
        c.Return(run),
    )
    return LoopC((("EPOCHS", c.Int(loop["epochs"], "u")),), body)


LOOPS: dict[str, Callable[[Mapping[str, object], TrainContext], LoopC]] = {
    kinds.EPOCH_LOOP: _epoch,
}
