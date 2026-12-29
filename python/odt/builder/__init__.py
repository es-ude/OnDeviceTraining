"""The builders: describe a whole training program (model, data, loss, optimizer,
loop) in Python and get its program IR (spec section 5).

    p = b.Program("har", seed=42)
    net = p.model("model", HarModel(), input_shape=(9, 128))
    net.quantize({"conv2": b.sym(8)})  # optional: conv2's weights in packed SYM 8
    data = p.data(b.dataset(item_shape=(9, 128), labels=b.class_index(6)), batch=64)
    p.loss(b.cross_entropy(net))
    p.optimizer(b.sgd(net, lr=0.01, momentum=0.9))
    p.loop(b.epoch_loop(epochs=20, train=data.train, eval=data.val, test=data.test))
    # or two stages, the second with the convolutions frozen:
    # p.loop(b.finetune_loop([b.stage(20), b.stage(20, freeze=("conv1", "conv2"))], ...))
    p.finish().save("har.ir.json")
"""

from odt.ir import merge

from .parts import (
    CrossEntropySpec,
    DatasetSpec,
    EpochLoopSpec,
    FinetuneLoopSpec,
    LabelSpec,
    SgdSpec,
    StageSpec,
    SymSpec,
    class_index,
    cross_entropy,
    dataset,
    epoch_loop,
    finetune_loop,
    sgd,
    stage,
    sym,
)
from .program import DataHandle, ModelHandle, Program

__all__ = [
    "CrossEntropySpec",
    "DataHandle",
    "DatasetSpec",
    "EpochLoopSpec",
    "FinetuneLoopSpec",
    "LabelSpec",
    "ModelHandle",
    "Program",
    "SgdSpec",
    "StageSpec",
    "SymSpec",
    "class_index",
    "cross_entropy",
    "dataset",
    "epoch_loop",
    "finetune_loop",
    "merge",
    "sgd",
    "stage",
    "sym",
]
