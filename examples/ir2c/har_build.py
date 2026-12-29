"""Writes the HAR training program of examples/har_classifier/train_c.c as an IR file,
through the odt.builder API, for ``uv run -m odt.ir2c`` to turn into C.

    uv run examples/ir2c/har_build.py --weights init --epochs 2 --out build/ir2c/har.ir.json
    uv run examples/ir2c/har_build.py --weights keep --weights-dir <dir> --out ...

``init`` draws the weights in C from the keys train_c.c uses; ``keep`` bakes the
weights train_pytorch.py saved (``<dir>/<layer>.{weight,bias}.npy``) into the program.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from examples.har_classifier.train_pytorch import HarModel  # noqa: E402
from odt import builder as b  # noqa: E402
from odt.ir import Ir  # noqa: E402

DEFAULT_WEIGHTS_DIR = REPO_ROOT / "examples/har_classifier/weights"


def load_trained(weights_dir: Path) -> HarModel:
    """HarModel with every parameter read from ``<weights_dir>/<name>.npy``, as
    train_pytorch.py writes them; a missing or misshapen file raises."""
    module = HarModel()
    state = {
        name: torch.from_numpy(np.load(weights_dir / f"{name}.npy").astype(np.float32))
        for name in module.state_dict()
    }
    module.load_state_dict(state, strict=True)
    return module


def har_ir(weights: str, epochs: int, weights_dir: Path = DEFAULT_WEIGHTS_DIR) -> Ir:
    """train_c.c's recipe: batch 64, SGD lr 0.01 momentum 0.9, seed 42, reshuffled
    train split, val evaluated every epoch, test at the end."""
    module = load_trained(weights_dir) if weights == "keep" else HarModel()
    p = b.Program("har", seed=42)
    net = p.model("model", module, input_shape=(9, 128))
    net.weights(weights)
    data = p.data(b.dataset(item_shape=(9, 128), labels=b.class_index(6)), batch=64)
    p.loss(b.cross_entropy(net))
    p.optimizer(b.sgd(net, lr=0.01, momentum=0.9))
    p.loop(b.epoch_loop(epochs=epochs, train=data.train, eval=data.val, test=data.test))
    return p.finish()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--weights", choices=("keep", "init"), required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--weights-dir", type=Path, default=DEFAULT_WEIGHTS_DIR,
                        help="train_pytorch.py's weights, read for --weights keep")
    parser.add_argument("--out", type=Path, required=True, help="the IR file to write")
    args = parser.parse_args(argv)
    if args.epochs < 1:
        parser.error("--epochs must be >= 1")
    ir = har_ir(args.weights, args.epochs, args.weights_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    ir.save(args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
