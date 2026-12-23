"""The har_tcn PyTorch twin (examples/har_tcn/train_pytorch.py): parameter counts, the C walk
layout, the weight-norm start, causality, and one training epoch on a tiny data dir."""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402
from torch.nn.utils import parametrize  # noqa: E402

from examples._shared.log_schema import load_log  # noqa: E402
from examples.har_tcn import train_pytorch as twin  # noqa: E402
from examples.har_tcn.train_pytorch import NUM_PARAMS, Tcn, c_layout, export_init  # noqa: E402

NORMS = ("none", "wn", "gln")
KNOBS = ("TCN_DATA_DIR", "TCN_NORM", "TCN_SEED", "TCN_EPOCHS", "TCN_DROPOUT", "TCN_OUT")


@pytest.mark.parametrize("norm", NORMS)
def test_param_count(norm):
    model = Tcn(norm)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == NUM_PARAMS[norm]


def test_c_layout_of_wn():
    layout = c_layout(Tcn("wn"))
    names = [name for name, _ in layout]
    shapes = {name: tuple(t.shape) for name, t in layout}
    assert names[:3] == ["level0.conv1.v", "level0.conv1.g", "level0.conv1.bias"]
    assert [shapes[n] for n in names[:3]] == [(32, 9, 3), (32,), (32,)]
    after_conv2 = names.index("level0.conv2.bias") + 1
    assert names[after_conv2] == "level0.down.weight"
    assert shapes["level0.down.weight"] == (32, 9, 1)
    assert names[-2:] == ["head.weight", "head.bias"]
    assert (shapes["head.weight"], shapes["head.bias"]) == ((6, 32), (6,))
    assert sum(t.numel() for _, t in layout) == 29_670


def test_c_layout_of_gln_puts_gamma_beta_after_each_conv():
    names = [name for name, _ in c_layout(Tcn("gln"))]
    assert names[2:4] == ["level0.gn1.weight", "level0.gn1.bias"]
    for i in range(5):
        for j in (1, 2):
            k = names.index(f"level{i}.conv{j}.bias")
            assert names[k + 1:k + 3] == [f"level{i}.gn{j}.weight", f"level{i}.gn{j}.bias"]


def test_wn_starts_at_w_equals_v():
    convs = [m for m in Tcn("wn").modules() if parametrize.is_parametrized(m, "weight")]
    assert len(convs) == 10  # conv1 and conv2 of the 5 levels; the 1x1 shortcut stays plain
    with torch.no_grad():
        for conv in convs:
            v = conv.parametrizations.weight.original1
            g = conv.parametrizations.weight.original0
            assert torch.allclose(conv.weight, v, rtol=0, atol=1e-7)
            assert torch.allclose(g.reshape(-1), v.flatten(1).norm(dim=1))


@pytest.mark.parametrize("norm", NORMS)
def test_receptive_field_and_causality(norm):
    """The last step sees samples 3..127 (receptive field 125). float64, so the change that
    reaches the last step only through the oldest tap of all ten convs stays far above
    rounding."""
    torch.manual_seed(0)
    model = Tcn(norm).double().eval()
    x = torch.randn(2, 9, 128, dtype=torch.float64)
    with torch.no_grad():
        base = model(x)
        early = x.clone()
        early[..., :3] += 1.0
        edge = x.clone()
        edge[..., 3] += 1.0
        early_changed = not torch.equal(model(early), base)
        edge_changed = not torch.equal(model(edge), base)
    if norm == "gln":
        assert early_changed  # gLN statistics span the whole window: not causal
    else:
        assert not early_changed
        assert edge_changed


def _tiny_data(tmp_path: Path, train_rows: int) -> Path:
    data = tmp_path / "data"
    data.mkdir()
    for split, rows in (("train", train_rows), ("val", 64), ("test", 64)):
        np.save(data / f"{split}_x.npy", np.zeros((rows, 9, 128), dtype=np.float32))
        np.save(data / f"{split}_y.npy", np.arange(rows, dtype=np.int64) % 6)
    return data


def _set_knobs(monkeypatch, tmp_path: Path, data: Path, **knobs: str) -> None:
    for name in KNOBS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TCN_DATA_DIR", str(data))
    monkeypatch.setenv("TCN_OUT", str(tmp_path / "out"))
    for name, value in knobs.items():
        monkeypatch.setenv(name, value)


@pytest.mark.parametrize("norm", NORMS)
def test_one_epoch_runs(tmp_path, monkeypatch, norm):
    """130 rows: two whole batches, and the partial one is dropped as the C trainer drops it."""
    _set_knobs(monkeypatch, tmp_path, _tiny_data(tmp_path, 130), TCN_EPOCHS="1", TCN_NORM=norm)
    twin.train(twin.read_config())
    log = load_log(tmp_path / "out" / "pytorch.json")
    assert (log["impl"], log["example"]) == ("pytorch", "har_tcn")
    assert set(log["config"]) == {
        "epochs", "batch", "lr", "seed", "optimizer", "weight_decay", "lr_schedule", "step_size",
        "gamma", "adam_beta1", "adam_beta2", "adam_eps", "norm", "dropout", "num_params"}
    assert (log["config"]["norm"], log["config"]["num_params"]) == (norm, NUM_PARAMS[norm])
    assert len(log["epochs"]) == 1
    assert log["epochs"][0]["parameter_updates"] == 2


def test_a_train_set_smaller_than_a_batch_is_refused(tmp_path, monkeypatch):
    _set_knobs(monkeypatch, tmp_path, _tiny_data(tmp_path, 63), TCN_EPOCHS="1")
    with pytest.raises(SystemExit, match="train holds 63 samples, fewer than one batch of 64"):
        twin.train(twin.read_config())


def test_export_init_writes_the_c_layout(tmp_path):
    model = Tcn("wn")
    export_init(model, tmp_path)
    layout = c_layout(model)
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(f"{n}.npy" for n, _ in layout)
    for name, t in layout:
        a = np.load(tmp_path / f"{name}.npy")
        assert a.dtype == np.float32 and a.flags.c_contiguous
        assert a.shape == tuple(t.shape)
        assert np.array_equal(a, t.detach().numpy())
