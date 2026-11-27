#!/usr/bin/env python3
"""Generate expected_linear_rank3.h for UnitTestLinear: Linear on the last axis of a rank-3
[N, T, in] input, the Keyword Transformer's token activations.

Sections:
  1. Linear(4 -> 3) on x [2, 5, 4] with bias: forward y, dx, dW and db for a non-uniform
     dy [2, 5, 3]. dW and db are the raw sums over all N*T = 10 token rows (the backward
     emits raw per-row grads; the optimizer applies the batch scale). Asserts that the
     N-rows-only bias sum differs, so the token-sum test discriminates.
  2. LayerNorm([3]) on x [2, 5, 3] with non-trivial gamma/beta: normalises each token row
     on its own. Asserts that a LayerNorm over the last two axes differs.
  3. One SGD step (lr 0.5, no momentum) of [N, 5, 4] -> Linear(4 -> 3) -> LayerNorm([3])
     -> Flatten -> Linear(15 -> 3) -> Softmax under mean cross-entropy over 4 samples:
     the initial parameters, the items and one-hot labels, and every parameter after the
     step.

Reference arithmetic is float64 from float32-representable inputs; each section
self-checks the autograd result against a hand formula. Literals: repr(v)+"f".
Run via `uv run` (CMake wires this automatically).
"""
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F


def _format_float_literal(v: float) -> str:
    s = repr(v)
    if s in ("inf", "-inf", "nan"):
        raise ValueError(f"non-finite gold value: {v!r}")
    return s + "f"


def emit_float_array(name: str, tensor: torch.Tensor) -> str:
    flat = tensor.detach().to(torch.float32).flatten().tolist()
    body = ", ".join(_format_float_literal(v) for v in flat)
    return f"static const float {name}[{len(flat)}] = {{ {body} }};\n"


def f32_randn(gen: torch.Generator, *shape: int) -> torch.Tensor:
    """float32-representable values, held in float64 for the reference."""
    return torch.randn(*shape, generator=gen, dtype=torch.float32).to(torch.float64)


def section_linear(gen: torch.Generator) -> dict:
    n, t, d_in, d_out = 2, 5, 4, 3
    x = f32_randn(gen, n, t, d_in)
    w = f32_randn(gen, d_out, d_in)
    b = f32_randn(gen, d_out)
    dy = f32_randn(gen, n, t, d_out)

    x_ag = x.clone().requires_grad_(True)
    w_ag = w.clone().requires_grad_(True)
    b_ag = b.clone().requires_grad_(True)
    y = F.linear(x_ag, w_ag, b_ag)
    y.backward(dy)

    rows_x = x.reshape(n * t, d_in)
    rows_dy = dy.reshape(n * t, d_out)
    assert torch.allclose(y.detach(), (rows_x @ w.T + b).reshape(n, t, d_out), atol=1e-12)
    assert torch.allclose(w_ag.grad, rows_dy.T @ rows_x, atol=1e-12)
    assert torch.allclose(b_ag.grad, rows_dy.sum(dim=0), atol=1e-12)
    assert torch.allclose(x_ag.grad, (rows_dy @ w).reshape(n, t, d_in), atol=1e-12)
    db_n_rows_only = rows_dy[:n].sum(dim=0)
    assert (b_ag.grad - db_n_rows_only).abs().min() > 1e-2, "db over N rows must differ"
    dw_n_rows_only = rows_dy[:n].T @ rows_x[:n]
    assert (w_ag.grad - dw_n_rows_only).abs().max() > 1e-2, "dW over N rows must differ"

    return {
        "linR3X": x,
        "linR3W": w,
        "linR3B": b,
        "linR3Dy": dy,
        "linR3Y": y,
        "linR3Dx": x_ag.grad,
        "linR3Dw": w_ag.grad,
        "linR3Db": b_ag.grad,
    }


def section_layernorm(gen: torch.Generator) -> dict:
    x = f32_randn(gen, 2, 5, 3)
    gamma = f32_randn(gen, 3)
    beta = f32_randn(gen, 3)
    eps = 1e-5
    y = F.layer_norm(x, [3], gamma, beta, eps)

    mean = x.mean(dim=-1, keepdim=True)
    var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
    assert torch.allclose(y, (x - mean) / torch.sqrt(var + eps) * gamma + beta, atol=1e-12)
    two_axes = F.layer_norm(x, [5, 3], None, None, eps) * gamma + beta
    assert (y - two_axes).abs().max() > 1e-1, "last-two-axes LayerNorm must differ"

    return {"lnR3X": x, "lnR3Gamma": gamma, "lnR3Beta": beta, "lnR3Y": y}


def section_training_step(gen: torch.Generator) -> dict:
    samples, t, d_in, d_hid, classes, lr = 4, 5, 4, 3, 3, 0.5
    items = f32_randn(gen, samples, t, d_in)
    labels = torch.tensor([0, 2, 1, 2])
    w1 = f32_randn(gen, d_hid, d_in) * 0.5
    b1 = f32_randn(gen, d_hid) * 0.5
    w2 = f32_randn(gen, classes, t * d_hid) * 0.5
    b2 = f32_randn(gen, classes) * 0.5
    # Scaling by 0.5 keeps the values float32-representable.
    for p in (w1, b1, w2, b2):
        assert torch.equal(p, p.to(torch.float32).to(torch.float64))

    params = {
        "w1": w1.clone().requires_grad_(True),
        "b1": b1.clone().requires_grad_(True),
        "gamma": torch.ones(d_hid, dtype=torch.float64, requires_grad=True),
        "beta": torch.zeros(d_hid, dtype=torch.float64, requires_grad=True),
        "w2": w2.clone().requires_grad_(True),
        "b2": b2.clone().requires_grad_(True),
    }
    h = F.linear(items, params["w1"], params["b1"])
    h = F.layer_norm(h, [d_hid], params["gamma"], params["beta"], 1e-5)
    logits = F.linear(h.reshape(samples, t * d_hid), params["w2"], params["b2"])
    loss = F.cross_entropy(logits, labels, reduction="mean")
    loss.backward()

    probs = torch.softmax(logits.detach(), dim=-1)
    one_hot = F.one_hot(labels, classes).to(torch.float64)
    assert torch.allclose(params["b2"].grad, (probs - one_hot).sum(dim=0) / samples, atol=1e-12)
    for p in params.values():
        assert p.grad.abs().max() > 1e-3, "every parameter must move"

    out = {
        "trItems": items,
        "trLabels": one_hot,
        "trW1": w1,
        "trB1": b1,
        "trW2": w2,
        "trB2": b2,
        "trLoss": loss.detach(),
    }
    for name, key in (("W1", "w1"), ("B1", "b1"), ("Gamma", "gamma"), ("Beta", "beta"),
                      ("W2", "w2"), ("B2", "b2")):
        out[f"tr{name}After"] = params[key].detach() - lr * params[key].grad
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    gen = torch.Generator().manual_seed(20261127)
    arrays = {}
    arrays.update(section_linear(gen))
    arrays.update(section_layernorm(gen))
    arrays.update(section_training_step(gen))

    parts = [
        "/* Generated by generate_expected_linear_rank3.py. Do not edit. */\n",
        "#ifndef EXPECTED_LINEAR_RANK3_H\n#define EXPECTED_LINEAR_RANK3_H\n\n",
        "#include <stddef.h>\n\n",
    ]
    for name, tensor in arrays.items():
        parts.append(emit_float_array(name, tensor.reshape(-1)))
    parts.append("\n#endif /* EXPECTED_LINEAR_RANK3_H */\n")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(parts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
