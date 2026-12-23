"""Export the mcunet zoo MobileNetV2 checkpoint as arch.txt + BN-folded float32 parameter files.

Reads <zoo>/<name>.json and <zoo>/<name>.pth directly (no mcunet import) and writes into --out
(one directory per class count, e.g. $MBV2_ROOT/weights/102):

    arch.txt                         the architecture (format in mbv2_twin.py)
    backbone/pNN.{weight,bias}.npy   every conv, BN folded in float64, cast once to float32
    head_seed<S>/pMM.{weight,bias}.npy   nn.Linear(last_out, classes) default init under
                                     torch.manual_seed(S); MM = number of convs

C and the twin load the same bytes, so both start from identical weights.

--check-ref DIR compares against mcunet's own eval logits (DIR/ref_inputs.npy, ref_logits.npy):
an unfolded twin (conv + BatchNorm, filled through the same key mapping as the export) must
reproduce them, and the twin loaded from the written files (ImageNet head) must match the
unfolded one. Exits 1 if either misses its bound.

    uv run examples/mbv2_finetune/export_weights.py --zoo DIR --out DIR --classes 102 --seeds 0
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from examples.mbv2_finetune.mbv2_twin import Arch, Block, MbV2, load_params, write_arch  # noqa: E402

ZOO_NAME = "mbv2-w0.35-r144_imagenet"
REF_UNFOLDED_REL = 1e-5  # unfolded twin vs mcunet's logits
REF_FOLDED_REL = 1e-4  # folded float32 files vs the unfolded twin


def fold_bn(w: np.ndarray, gamma, beta, mean, var, eps: float) -> tuple[np.ndarray, np.ndarray]:
    """Fold an eval-mode BatchNorm into the preceding bias-free conv, in float64. Cast the result
    to float32 only when writing it (write_layer), so the fold adds no float32 rounding."""
    f64 = lambda a: np.asarray(a, dtype=np.float64)  # noqa: E731
    scale = f64(gamma) / np.sqrt(f64(var) + eps)
    w_folded = f64(w) * scale.reshape(-1, *([1] * (np.ndim(w) - 1)))
    b_folded = f64(beta) - scale * f64(mean)
    return w_folded, b_folded


def write_layer(out_dir: Path, index: int, w: np.ndarray, b: np.ndarray) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / f"p{index:02d}.weight.npy", np.ascontiguousarray(w, dtype=np.float32))
    np.save(out_dir / f"p{index:02d}.bias.npy", np.ascontiguousarray(b, dtype=np.float32))


def zoo_param_order(state_dict_keys: list[str], arch: Arch) -> list[tuple[str, str | None]]:
    """(conv weight key, BN prefix) per C parameter layer in node order; the head has no BN.
    Refuses a checkpoint with a conv or linear weight the arch does not account for, so a
    block-0-has-no-expand slip cannot shift the mapping silently."""
    prefixes = ["first_conv"]
    for i, b in enumerate(arch.blocks):
        mb = f"blocks.{i}.mobile_inverted_conv"
        if b.expand > 1:
            prefixes.append(f"{mb}.inverted_bottleneck")
        prefixes += [f"{mb}.depth_conv", f"{mb}.point_linear"]
    prefixes.append("feature_mix_layer")
    order: list[tuple[str, str | None]] = [(f"{p}.conv.weight", f"{p}.bn") for p in prefixes]
    order.append(("classifier.linear.weight", None))

    keys = set(state_dict_keys)
    needed = [k for k, _ in order] + [f"{bn}.{s}" for _, bn in order if bn is not None
                                      for s in ("weight", "bias", "running_mean", "running_var")]
    needed.append("classifier.linear.bias")
    missing = [k for k in needed if k not in keys]
    if missing:
        raise ValueError(f"checkpoint lacks {missing[:3]} (and {max(0, len(missing) - 3)} more)")
    used = {k for k, _ in order}
    unmapped = sorted(k for k in keys if k.endswith((".conv.weight", ".linear.weight")) and k not in used)
    if unmapped:
        raise ValueError(f"checkpoint weights the arch does not map: {unmapped}")
    return order


def arch_from_zoo_json(cfg: dict) -> tuple[Arch, float]:
    """The Arch and BN eps of a ProxylessNAS-style zoo config; refuses what the twin cannot build."""
    fc = cfg["first_conv"]
    if (fc["in_channels"], fc["kernel_size"], fc["stride"], fc["groups"], fc["act_func"]) != (3, 3, 2, 1, "relu6"):
        raise ValueError(f"unsupported first_conv: {fc}")
    blocks = []
    for i, blk in enumerate(cfg["blocks"]):
        mb = blk["mobile_inverted_conv"]
        if mb["name"] != "MBInvertedConvLayer" or mb["act_func"] != "relu6" or mb["use_se"] \
                or mb["mid_channels"] is not None or int(mb["expand_ratio"]) != mb["expand_ratio"]:
            raise ValueError(f"block {i}: unsupported config {mb}")
        shortcut = blk["shortcut"]
        if shortcut is not None and shortcut["name"] != "IdentityLayer":
            raise ValueError(f"block {i}: unsupported shortcut {shortcut}")
        blocks.append(Block(k=mb["kernel_size"], stride=mb["stride"], expand=int(mb["expand_ratio"]),
                            in_c=mb["in_channels"], out_c=mb["out_channels"], residual=shortcut is not None))
    fm = cfg["feature_mix_layer"]
    if (fm["kernel_size"], fm["stride"], fm["act_func"], fm["in_channels"]) != (1, 1, "relu6", blocks[-1].out_c):
        raise ValueError(f"unsupported feature_mix_layer: {fm}")
    arch = Arch(first_out=fc["out_channels"], blocks=tuple(blocks), last_out=fm["out_channels"])
    if cfg["classifier"]["in_features"] != arch.last_out:
        raise ValueError("classifier in_features != feature_mix_layer out_channels")
    return arch, float(cfg["bn"]["eps"])


def _np(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().numpy()


def export(sd: dict[str, torch.Tensor], arch: Arch, eps: float, classes: int, seeds: list[int],
           out_dir: Path) -> None:
    order = zoo_param_order(list(sd), arch)
    template = MbV2(arch, classes)
    for layer, (key, _) in zip(template.param_layers()[:-1], order[:-1]):
        if tuple(sd[key].shape) != tuple(layer.weight.shape):
            raise ValueError(f"{key}: shape {tuple(sd[key].shape)}, the arch needs {tuple(layer.weight.shape)}")
    out_dir.mkdir(parents=True, exist_ok=True)
    write_arch(arch, out_dir / "arch.txt")
    for i, (key, bn) in enumerate(order[:-1]):
        w, b = fold_bn(_np(sd[key]), _np(sd[f"{bn}.weight"]), _np(sd[f"{bn}.bias"]),
                       _np(sd[f"{bn}.running_mean"]), _np(sd[f"{bn}.running_var"]), eps)
        write_layer(out_dir / "backbone", i, w, b)
    for s in seeds:
        torch.manual_seed(s)
        head = nn.Linear(arch.last_out, classes)
        write_layer(out_dir / f"head_seed{s}", arch.num_convs, _np(head.weight), _np(head.bias))


def _unfolded_twin(sd: dict[str, torch.Tensor], arch: Arch, eps: float) -> MbV2:
    """Test-only: the twin with every conv replaced by conv (no bias) + eval BatchNorm, filled
    from the checkpoint through zoo_param_order, with the checkpoint's own classifier."""
    order = zoo_param_order(list(sd), arch)
    model = MbV2(arch, sd["classifier.linear.weight"].shape[0])
    slots = [(model, "first")]
    for b in model.blocks:
        slots += [(b, n) for n in ("expand", "dw", "project") if getattr(b, n) is not None]
    slots.append((model, "last"))
    with torch.no_grad():
        for (parent, name), (key, bn_prefix) in zip(slots, order[:-1]):
            old = getattr(parent, name)
            conv = nn.Conv2d(old.in_channels, old.out_channels, old.kernel_size, old.stride, old.padding,
                             groups=old.groups, bias=False)
            conv.weight.copy_(sd[key])
            bn = nn.BatchNorm2d(old.out_channels, eps=eps)
            for s in ("weight", "bias", "running_mean", "running_var"):
                getattr(bn, s).copy_(sd[f"{bn_prefix}.{s}"])
            setattr(parent, name, nn.Sequential(conv, bn))
        model.head.weight.copy_(sd["classifier.linear.weight"])
        model.head.bias.copy_(sd["classifier.linear.bias"])
    return model.eval()


def _rel(a: np.ndarray, ref: np.ndarray) -> float:
    """max|a - ref| / max|ref|."""
    return float(np.max(np.abs(a - ref)) / np.max(np.abs(ref)))


def check_ref(sd: dict[str, torch.Tensor], arch: Arch, eps: float, out_dir: Path, ref_dir: Path) -> bool:
    x = torch.from_numpy(np.load(ref_dir / "ref_inputs.npy", allow_pickle=False))
    ref = np.load(ref_dir / "ref_logits.npy", allow_pickle=False)
    with torch.no_grad():
        unfolded = _np(_unfolded_twin(sd, arch, eps)(x))
        folded_model = MbV2(arch, ref.shape[1]).eval()
        with tempfile.TemporaryDirectory() as head_dir:
            write_layer(Path(head_dir), arch.num_convs, _np(sd["classifier.linear.weight"]),
                        _np(sd["classifier.linear.bias"]))
            load_params(folded_model, out_dir / "backbone", Path(head_dir))
        folded = _np(folded_model(x))
    rel_a, rel_b = _rel(unfolded, ref), _rel(folded, unfolded)
    print(f"check-ref (a) unfolded twin vs mcunet logits: rel {rel_a:.3e} (bound {REF_UNFOLDED_REL:g})")
    print(f"check-ref (b) folded files vs unfolded twin:   rel {rel_b:.3e} (bound {REF_FOLDED_REL:g})")
    print(f"check-ref argmax mcunet   {ref.argmax(1).tolist()}")
    print(f"check-ref argmax unfolded {unfolded.argmax(1).tolist()}")
    print(f"check-ref argmax folded   {folded.argmax(1).tolist()}")
    return rel_a <= REF_UNFOLDED_REL and rel_b <= REF_FOLDED_REL


def _seeds(text: str) -> list[int]:
    lo, _, hi = text.partition("-")
    seeds = list(range(int(lo), int(hi or lo) + 1))
    if not seeds:
        raise argparse.ArgumentTypeError(f"empty seed range {text!r}")
    return seeds


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--zoo", type=Path, required=True, help=f"directory holding {ZOO_NAME}.json and .pth")
    ap.add_argument("--name", default=ZOO_NAME)
    ap.add_argument("--out", type=Path, required=True, help="output directory for this class count")
    ap.add_argument("--classes", type=int, required=True)
    ap.add_argument("--seeds", type=_seeds, default=_seeds("0"), help="head seeds, 'A-B' or 'S'")
    ap.add_argument("--check-ref", type=Path, help="directory holding ref_inputs.npy and ref_logits.npy")
    args = ap.parse_args()
    if args.classes < 1:
        ap.error("--classes must be >= 1")

    arch, eps = arch_from_zoo_json(json.loads((args.zoo / f"{args.name}.json").read_text()))
    ckpt = torch.load(args.zoo / f"{args.name}.pth", map_location="cpu", weights_only=True)
    sd = ckpt.get("state_dict", ckpt)
    export(sd, arch, eps, args.classes, args.seeds, args.out)
    print(f"exported {arch.num_convs} convs + {len(args.seeds)} heads ({args.classes} classes), "
          f"{len(arch.blocks)} blocks, bn eps {eps:g} -> {args.out}")
    if args.check_ref is not None and not check_ref(sd, arch, eps, args.out, args.check_ref):
        print("check-ref FAILED", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
