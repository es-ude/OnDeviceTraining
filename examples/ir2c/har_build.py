"""Writes a HAR training program as an IR file, through the odt.builder API, for
``uv run -m odt.ir2c`` to turn into C: ``har`` is examples/har_classifier/train_c.c,
``harRes`` its residual twin train_c_residual.c (same recipe, HarResidualModel), ``harFt``
the two-stage train_c_finetune.c (the whole model, then the head with conv1..conv3 frozen).

    uv run examples/ir2c/har_build.py --weights init --epochs 2 --out build/ir2c/har.ir.json
    uv run examples/ir2c/har_build.py --program harRes --weights keep --out ...
    uv run examples/ir2c/har_build.py --weights init --quantize conv2 --out ...

``init`` draws the weights in C from the keys the hand-written trainer uses; ``keep`` bakes
the weights train_pytorch.py (train_pytorch_residual.py) saved,
``<dir>/<layer>.{weight,bias}.npy``, into the program. ``--quantize`` stores the named
nodes' weights as packed SYM (``--sym-bits``) with a SYM_INT32 forward; quantizing conv1,
conv2, conv3 and fc without the per-epoch reshuffle is train_c_sym.c's recipe.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from examples.har_classifier.train_pytorch import HarModel  # noqa: E402
from examples.har_classifier.train_pytorch_residual import HarResidualModel  # noqa: E402
from odt import builder as b  # noqa: E402
from odt.ir import Ir  # noqa: E402

# program -> its PyTorch model and the directory its PyTorch script saves the weights to
PROGRAMS = {
    "har": (HarModel, REPO_ROOT / "examples/har_classifier/weights"),
    "harRes": (HarResidualModel, REPO_ROOT / "examples/har_classifier/weights_residual"),
    "harFt": (HarModel, REPO_ROOT / "examples/har_classifier/weights"),
}
# the nodes stage 2 of harFt freezes, as train_c_finetune.c's freezeConv
FT_FROZEN = ("conv1", "conv2", "conv3")


def load_trained(model: type[nn.Module], weights_dir: Path) -> nn.Module:
    """``model`` with every parameter read from ``<weights_dir>/<name>.npy``, as the
    PyTorch scripts write them; a missing or misshapen file raises."""
    module = model()
    state = {
        name: torch.from_numpy(np.load(weights_dir / f"{name}.npy").astype(np.float32))
        for name in module.state_dict()
    }
    module.load_state_dict(state, strict=True)
    return module


def har_ir(weights: str, epochs: int, weights_dir: Path | None = None,
           program: str = "har", quantize: tuple[str, ...] = (), sym_bits: int = 8,
           reshuffle: bool = True) -> Ir:
    """train_c.c's recipe: batch 64, SGD lr 0.01 momentum 0.9, seed 42, reshuffled
    train split, val evaluated every epoch, test at the end. ``harFt`` trains ``epochs`` in
    each of its two stages and, as train_c_finetune.c, shuffles the train split once.
    ``quantize`` names the nodes stored at ``sym(sym_bits)``."""
    model, default_dir = PROGRAMS[program]
    module = load_trained(model, weights_dir or default_dir) if weights == "keep" else model()
    p = b.Program(program, seed=42)
    net = p.model("model", module, input_shape=(9, 128))
    net.weights(weights)
    if quantize:
        net.quantize({node: b.sym(sym_bits) for node in quantize})
    finetune = program == "harFt"
    data = p.data(b.dataset(item_shape=(9, 128), labels=b.class_index(6)), batch=64,
                  reshuffle_per_epoch=reshuffle and not finetune)
    p.loss(b.cross_entropy(net))
    p.optimizer(b.sgd(net, lr=0.01, momentum=0.9))
    splits = {"train": data.train, "eval": data.val, "test": data.test}
    if finetune:
        stages = (b.stage(epochs=epochs), b.stage(epochs=epochs, freeze=FT_FROZEN))
        p.loop(b.finetune_loop(stages, **splits))
    else:
        p.loop(b.epoch_loop(epochs=epochs, **splits))
    return p.finish()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--program", choices=tuple(PROGRAMS), default="har")
    parser.add_argument("--weights", choices=("keep", "init"), required=True)
    parser.add_argument("--epochs", type=int, default=20,
                        help="the epochs (of each stage for harFt)")
    parser.add_argument("--weights-dir", type=Path,
                        help="the PyTorch script's weights, read for --weights keep "
                             "(default: examples/har_classifier/weights, weights_residual "
                             "for harRes)")
    parser.add_argument("--quantize", nargs="+", default=(), metavar="NODE",
                        help="nodes whose weights go to packed SYM (e.g. conv2)")
    parser.add_argument("--sym-bits", type=int,
                        help="the SYM width of --quantize (default 8)")
    parser.add_argument("--no-reshuffle", action="store_true",
                        help="shuffle the train split once, as train_c_sym.c does")
    parser.add_argument("--out", type=Path, required=True, help="the IR file to write")
    args = parser.parse_args(argv)
    if args.epochs < 1:
        parser.error("--epochs must be >= 1")
    if args.sym_bits is not None and not args.quantize:
        parser.error("--sym-bits sets the width of --quantize; name the nodes to quantize")
    ir = har_ir(args.weights, args.epochs, args.weights_dir, args.program,
                tuple(args.quantize), 8 if args.sym_bits is None else args.sym_bits,
                not args.no_reshuffle)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    ir.save(args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
