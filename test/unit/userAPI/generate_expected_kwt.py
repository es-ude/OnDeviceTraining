#!/usr/bin/env python3
"""Generate expected_kwt.h for UnitTestKwtTraining.

Tiny KWT (TK), float64, the KWT-1 twin's structure (examples/kws_kwt/train_pytorch.py) at toy
size: x [N, 4, 6] -> Conv1d 4->8 k1 -> class token + position embedding [N, 7, 8] -> 2 post-norm
blocks (h = LayerNorm(h + MHA(h)), h = LayerNorm(h + Linear 16->8 (GELU(Linear 8->16 (h))))),
MHA with 2 heads, no Q/K/V bias, LayerNorm eps 1e-6) -> token 0 -> Linear 8->3 -> softmax, under
cross-entropy with label smoothing 0.1. The C side gets the smoothed targets as soft labels;
the self-check below pins that the two forms are one loss.

Training, torch.optim.AdamW (betas 0.9/0.999, eps 1e-7: the KWT recipe) at lr 1e-2 with two
groups: weight decay 0.5 on the weight matrices, none on biases, LayerNorm scale/shift, class
token and position table. LambdaLR warm-up x cosine (warm-up 2, total 6), stepped after every
optimizer step, so update j runs at lr(j) and update 0 at LR 0. 4 samples, one macro batch of 4
per step in two chunks of 2: per chunk the chunk-mean loss times 2/4 backward. 6 steps.

All parameters start from values drawn here (trunc-normal std 0.02 cut at 2 std for the
weights and both embeddings, zero biases, LayerNorm 1/0) and rounded to float32, so both sides
start from the same values. Emitted in the C walk order (forEachTrainableParameter): the
initial and final parameters, the step-1 grads (the mean-loss grads of the first step), the
per-step loss (the batch mean before the step) and the LR of each update.

Self-checks before writing:
- the soft-label loss equals F.cross_entropy(label_smoothing=0.1);
- detaching any one of the four residual skips moves the step-1 grads by more than 1e-2;
- with no no-decay group (every parameter decays) the final params move by more than 1e-4;
- decaying the class token and the position table (EMBEDDING in the decayed group) moves one of
  their final values by more than 1e-4 and out of the C test's allclose, so that mutation fails;
- the same run in float32 lands well inside the C test's tolerances (the fixture is not so
  ill-conditioned that float32 rounding alone decides a pass);
- the LR literals equal the closed form.

Literals: repr(v)+"f". Run via `uv run` (CMake wires this automatically).
"""
import argparse
import math

import torch
import torch.nn.functional as F

F64 = torch.float64
SEED = 333
N, CIN, T, D, HEADS, MLP, CLASSES, BLOCKS = 4, 4, 6, 8, 2, 16, 3, 2
LN_EPS = 1e-6
TRUNC_STD = 0.02
LR, WD, BETAS, ADAM_EPS = 1e-2, 0.5, (0.9, 0.999), 1e-7
SMOOTHING = 0.1
WARMUP, TOTAL, STEPS, MICRO = 2, 6, 6, 2
# The C test's allclose on the final params and step-1 grads.
ATOL, RTOL = 1e-6, 1e-4

# Walk order: (name, shape, kind). kind: "w" decays, "b" bias, "n" norm scale/shift,
# "e" embedding. Layouts are the C ones: Conv1d [out, in, k], Linear [out, in], the attention
# weights y = x . W ([in, out], wQkv columns Q | K | V).
SPEC = [("conv.w", (D, CIN, 1), "w"), ("conv.b", (D,), "b"),
        ("cls", (D,), "e"), ("pos", (T + 1, D), "e")]
for _i in range(BLOCKS):
    SPEC += [(f"b{_i}.wQkv", (D, 3 * D), "w"), (f"b{_i}.wOut", (D, D), "w"),
             (f"b{_i}.bOut", (D,), "b"),
             (f"b{_i}.ln1.g", (D,), "n"), (f"b{_i}.ln1.b", (D,), "n"),
             (f"b{_i}.ffn1.w", (MLP, D), "w"), (f"b{_i}.ffn1.b", (MLP,), "b"),
             (f"b{_i}.ffn2.w", (D, MLP), "w"), (f"b{_i}.ffn2.b", (D,), "b"),
             (f"b{_i}.ln2.g", (D,), "n"), (f"b{_i}.ln2.b", (D,), "n")]
SPEC += [("head.w", (CLASSES, D), "w"), ("head.b", (CLASSES,), "b")]
NAMES = [s[0] for s in SPEC]


def lit(v):
    s = repr(float(v))
    if s in ("inf", "-inf", "nan"):
        raise ValueError(v)
    return s + "f"


def emit(name, t):
    flat = t.detach().to(torch.float32).flatten().tolist()
    return f"static const float {name}[{len(flat)}] = {{{', '.join(lit(v) for v in flat)}}};\n"


def flat(ts):
    return torch.cat([t.detach().flatten() for t in ts])


def init_params():
    torch.manual_seed(SEED)
    out = []
    for name, shape, kind in SPEC:
        t = torch.empty(shape, dtype=F64)
        if kind in ("w", "e"):
            torch.nn.init.trunc_normal_(t, mean=0.0, std=TRUNC_STD, a=-2 * TRUNC_STD,
                                        b=2 * TRUNC_STD)
        elif name.endswith(".g"):
            t.fill_(1.0)
        else:
            t.zero_()
        out.append(t.to(torch.float32).to(F64))
    return out


def mha(h, w_qkv, w_out, b_out):
    n, t, d = h.shape
    dh = d // HEADS
    qkv = h @ w_qkv

    def split(block):
        return qkv[..., block * d:(block + 1) * d].reshape(n, t, HEADS, dh).transpose(1, 2)

    q, k, v = split(0), split(1), split(2)
    probs = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(dh), dim=-1)
    return (probs @ v).transpose(1, 2).reshape(n, t, d) @ w_out + b_out


def forward(p, x, cut=None):
    """cut = (block, skip): detach that residual skip (0: attention, 1: FFN)."""
    q = dict(zip(NAMES, p))
    tokens = F.conv1d(x, q["conv.w"], q["conv.b"]).transpose(1, 2)
    cls = q["cls"].expand(x.shape[0], 1, D)
    h = torch.cat([cls, tokens], dim=1) + q["pos"]
    for i in range(BLOCKS):
        b = f"b{i}."
        a = mha(h, q[b + "wQkv"], q[b + "wOut"], q[b + "bOut"])
        h = F.layer_norm((h.detach() if cut == (i, 0) else h) + a, (D,), q[b + "ln1.g"],
                         q[b + "ln1.b"], LN_EPS)
        f = F.linear(F.gelu(F.linear(h, q[b + "ffn1.w"], q[b + "ffn1.b"])), q[b + "ffn2.w"],
                     q[b + "ffn2.b"])
        h = F.layer_norm((h.detach() if cut == (i, 1) else h) + f, (D,), q[b + "ln2.g"],
                         q[b + "ln2.b"], LN_EPS)
    return F.linear(h[:, 0], q["head.w"], q["head.b"])


def lr_factor(j):
    return min(1.0, j / WARMUP) * (math.cos(math.pi * j / TOTAL) + 1) / 2


def train(init, x, labels, decayed_kinds=("w",), cut=None, dtype=F64):
    p = [t.clone().to(dtype).requires_grad_(True) for t in init]
    x = x.to(dtype)
    decayed = [t for t, s in zip(p, SPEC) if s[2] in decayed_kinds]
    rest = [t for t, s in zip(p, SPEC) if s[2] not in decayed_kinds]
    groups = [{"params": decayed, "weight_decay": WD}]
    if rest:
        groups.append({"params": rest, "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups, lr=LR, betas=BETAS, eps=ADAM_EPS)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    losses, lrs, grads1 = [], [], None
    for step in range(STEPS):
        opt.zero_grad(set_to_none=False)
        total = 0.0
        for k in range(0, N, MICRO):
            loss = F.cross_entropy(forward(p, x[k:k + MICRO], cut), labels[k:k + MICRO],
                                   label_smoothing=SMOOTHING)
            (loss * (MICRO / N)).backward()
            total += loss.item() * (MICRO / N)
        if step == 0:
            grads1 = flat([t.grad for t in p])
        losses.append(total)
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    return flat(p), grads1, losses, lrs


def embedding_slice():
    start, out = 0, []
    for name, shape, kind in SPEC:
        size = math.prod(shape)
        if kind == "e":
            out.append(slice(start, start + size))
        start += size
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    init = init_params()
    g = torch.Generator().manual_seed(SEED)
    x = torch.randn(N, CIN, T, generator=g, dtype=F64).to(torch.float32).to(F64)
    labels = torch.randint(0, CLASSES, (N,), generator=g)
    soft = (1 - SMOOTHING) * F.one_hot(labels, CLASSES).to(F64) + SMOOTHING / CLASSES

    logits = forward(init, x)
    assert torch.allclose(-(soft * F.log_softmax(logits, dim=-1)).sum(-1).mean(),
                          F.cross_entropy(logits, labels, label_smoothing=SMOOTHING),
                          atol=1e-12), "soft labels != label_smoothing"

    final, grads1, losses, lrs = train(init, x, labels)
    for b in range(BLOCKS):
        for skip in range(2):
            cut_grads = train(init, x, labels, cut=(b, skip))[1]
            assert (grads1 - cut_grads).abs().max() > 1e-2, f"skip {(b, skip)} adds nothing"

    all_decay = train(init, x, labels, decayed_kinds=("w", "b", "n", "e"))[0]
    assert (final - all_decay).abs().max() > 1e-4, "no-decay group changes nothing"
    emb_decay = train(init, x, labels, decayed_kinds=("w", "e"))[0]
    emb =torch.cat([final[s] for s in embedding_slice()])
    emb_mut = torch.cat([emb_decay[s] for s in embedding_slice()])
    emb_delta = (emb - emb_mut).abs()
    assert emb_delta.max() > 1e-4, f"EMBEDDING decay moves the embeddings by {emb_delta.max()}"
    assert (emb_delta > ATOL + RTOL * emb.abs()).any(), "EMBEDDING decay stays inside allclose"

    f32_final, f32_grads1, f32_losses, _ = train(init, x, labels, dtype=torch.float32)
    tol = ATOL + RTOL * final.abs()
    assert ((f32_final.to(F64) - final).abs() / tol).max() < 0.25, "float32 run near the tolerance"
    tol1 = ATOL + RTOL * grads1.abs()
    assert ((f32_grads1.to(F64) - grads1).abs() / tol1).max() < 0.25, "float32 grads near tol"
    assert max(abs(a - b) for a, b in zip(f32_losses, losses)) < 2.5e-6, "float32 losses"

    for j, lr in enumerate(lrs):
        assert math.isclose(lr, LR * lr_factor(j), rel_tol=1e-15, abs_tol=0.0), (j, lr)

    sizes = [math.prod(s[1]) for s in SPEC]
    parts = ["// AUTOGENERATED by generate_expected_kwt.py -- DO NOT EDIT\n",
             "#ifndef ODT_EXPECTED_KWT_H\n#define ODT_EXPECTED_KWT_H\n",
             "#include <stddef.h>\n",
             f"#define KWT_NUM_TENSORS {len(SPEC)}\n",
             f"#define KWT_NUM_SCALARS {sum(sizes)}\n",
             f"static const size_t kwtTensorSizes[{len(SPEC)}] = "
             f"{{{', '.join(f'{s}u' for s in sizes)}}};\n",
             emit("kwtX", x), emit("kwtY", soft),
             emit("kwtInit", flat(init)), emit("kwtFinal", final),
             emit("kwtStep1Grads", grads1),
             emit("kwtLoss", torch.tensor(losses, dtype=F64)),
             emit("kwtLr", torch.tensor(lrs, dtype=F64)),
             "#endif\n"]
    with open(args.out, "w") as f:
        f.write("".join(parts))


if __name__ == "__main__":
    main()
