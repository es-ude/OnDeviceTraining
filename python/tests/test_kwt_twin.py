"""The KWT-1 PyTorch twin (examples/kws_kwt/train_pytorch.py): model size, optimizer groups, LR
schedule, the SpecAugment path and the same-start export layout."""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402


def _kwt():
    from examples.kws_kwt import train_pytorch

    return train_pytorch


def test_param_count_is_the_papers_607k():
    # out projection with bias (the reference's combine_heads Dense); without it: 606,540
    kwt = _kwt()
    assert kwt.param_count(kwt.Kwt(12)) == 607_308


def test_no_decay_group_holds_bias_norm_and_embeddings_only():
    kwt = _kwt()
    optimizer = kwt.make_optimizer(kwt.Kwt(12))
    decayed, no_decay = optimizer.param_groups
    assert decayed["weight_decay"] == pytest.approx(0.1)
    assert no_decay["weight_decay"] == 0.0
    # every matrix weight decays; bias, LayerNorm scale/shift, class token and position
    # embedding do not
    assert sum(p.numel() for p in decayed["params"]) == 593_152
    assert sum(p.numel() for p in no_decay["params"]) == 14_156


def test_lr_at_updates_0_720_23039():
    # update j runs at lr(j): update 0 at LR 0, the warm-up peak at 720 times the cosine factor
    lrs = _kwt().lr_at_updates((0, 720, 23039))
    assert lrs[0] == 0.0
    assert lrs[1] == pytest.approx(9.975923633360985e-04, rel=1e-12)
    assert lrs[2] == pytest.approx(4.648092966075268e-12, rel=1e-6)


def test_check_flag_passes(monkeypatch):
    kwt = _kwt()
    monkeypatch.setattr(sys, "argv", ["train_pytorch.py", "--check"])
    kwt.main()


def test_batch_masking_equals_apply_masks_per_sample():
    from examples._shared.spec_augment import apply_masks, mask_rows

    kwt = _kwt()
    x = torch.randn(64, 40, 98)
    rows = mask_rows(5, 0, np.arange(64), 98, 40)
    want = torch.stack([apply_masks(x[i], rows[i]) for i in range(64)])
    got = kwt.mask_batch(x, torch.from_numpy(rows))
    assert torch.equal(got, want)
    assert torch.equal(torch.signbit(got), torch.signbit(want))


def test_export_init_writes_c_layouts_whose_products_equal_the_twin(tmp_path):
    kwt = _kwt()
    torch.manual_seed(0)
    model = kwt.Kwt(12)
    kwt.export_init(model, tmp_path)
    conv = np.load(tmp_path / "proj.weight.npy")
    assert conv.shape == (64, 40, 1)
    x = torch.randn(3, 98, 40)
    with torch.no_grad():
        want_proj = model.proj(x)
    got_proj = x.numpy() @ conv[:, :, 0].T + np.load(tmp_path / "proj.bias.npy")
    np.testing.assert_allclose(got_proj, want_proj.numpy(), rtol=1e-5, atol=1e-6)

    att = model.blocks[3].att
    w_qkv = np.load(tmp_path / "block03.att.wQkv.npy")
    w_out = np.load(tmp_path / "block03.att.wOut.npy")
    assert w_qkv.shape == (64, 192) and w_out.shape == (64, 64)
    h = torch.randn(5, 64)
    with torch.no_grad():
        for col, dense in enumerate((att.query, att.key, att.value)):
            np.testing.assert_allclose(h.numpy() @ w_qkv[:, 64 * col:64 * (col + 1)],
                                       dense(h).numpy(), rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(h.numpy() @ w_out + np.load(tmp_path / "block03.att.bOut.npy"),
                                   att.out(h).numpy(), rtol=1e-5, atol=1e-6)


def test_export_init_files_are_c_order(tmp_path):
    """The C loader (npyLoadFlat) refuses fortran_order files, and np.save writes a transposed
    view as Fortran order: every exported tensor must be C-contiguous on disk."""
    kwt = _kwt()
    kwt.export_init(kwt.Kwt(12), tmp_path)
    fortran = []
    for f in sorted(tmp_path.glob("*.npy")):
        with open(f, "rb") as fp:
            np.lib.format.read_magic(fp)
            if np.lib.format.read_array_header_1_0(fp)[1]:
                fortran.append(f.name)
    assert fortran == []


TRAIN_N = 512
SEED = 3


def _fixture(tmp_path):
    """Training sample i is the constant i + 1 (so a forward input names its id); val/test hold
    7.5 everywhere, so a zero there is a mask. The mask stream sits in the data directory."""
    from examples._shared.spec_augment import write_mask_stream

    train_x = (np.arange(TRAIN_N, dtype=np.float32) + 1)[:, None, None] * np.ones(
        (1, 40, 98), dtype=np.float32)
    np.save(tmp_path / "train_x.npy", train_x)
    np.save(tmp_path / "train_y.npy", np.arange(TRAIN_N, dtype=np.int32) % 12)
    for split in ("val", "test"):
        np.save(tmp_path / f"{split}_x.npy", np.full((8, 40, 98), 7.5, dtype=np.float32))
        np.save(tmp_path / f"{split}_y.npy", np.arange(8, dtype=np.int32) % 12)
    write_mask_stream(SEED, 2, TRAIN_N, 98, 40, tmp_path / f"masks_seed{SEED}.npy")
    return train_x


def _run(tmp_path, monkeypatch, steps, micro=128):
    kwt = _kwt()
    monkeypatch.setenv("KWS_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("KWT_SEED", str(SEED))
    monkeypatch.setenv("KWT_STEPS", str(steps))
    monkeypatch.setenv("KWT_MICROBATCH", str(micro))
    monkeypatch.setenv("KWT_OUT", str(tmp_path / "out"))
    monkeypatch.setenv("KWT_SPECAUG", str(tmp_path))
    monkeypatch.setenv("KWT_DEVICE", "cpu")
    monkeypatch.setattr(sys, "argv", ["train_pytorch.py"])
    seen = []
    forward = kwt.Kwt.forward

    def recording_forward(self, x):
        seen.append((self.training, x.detach().clone()))
        return forward(self, x)

    monkeypatch.setattr(kwt.Kwt, "forward", recording_forward)
    kwt.main()
    return seen


def test_specaug_masks_each_training_sample_by_id_and_epoch_and_never_eval(tmp_path, monkeypatch):
    from examples._shared.log_schema import load_log
    from examples._shared.spec_augment import apply_masks

    train_x = _fixture(tmp_path)
    rows = np.load(tmp_path / f"masks_seed{SEED}.npy")
    # two updates of one epoch each (one batch of 512 per epoch), four micro-batches per update
    seen = _run(tmp_path, monkeypatch, steps=2)

    train_inputs = torch.cat([x for training, x in seen if training])
    assert train_inputs.shape == (2 * TRAIN_N, 98, 40)
    for epoch in range(2):
        ids = []
        for x in train_inputs[epoch * TRAIN_N:(epoch + 1) * TRAIN_N]:
            sid = int(x.max().item()) - 1
            ids.append(sid)
            want = apply_masks(torch.from_numpy(train_x[sid]), rows[epoch, sid]).T
            assert torch.equal(x, want), (epoch, sid)
        assert sorted(ids) == list(range(TRAIN_N))
    eval_inputs = [x for training, x in seen if not training]
    assert eval_inputs and all(bool((x == 7.5).all()) for x in eval_inputs)

    log = load_log(tmp_path / "out" / "pytorch.json")
    assert log["config"]["num_params"] == 607_308
    assert [e["parameter_updates"] for e in log["epochs"]] == [1, 1]
    # a 512-sample split has 1 update per epoch: warm-up 10 updates, 320 in the schedule
    assert log["config"]["warmup_steps"] == 10 and log["config"]["total_steps"] == 320
    assert [e["lr"] for e in log["epochs"]] == [0.0, pytest.approx(9.999759044796641e-05)]


def test_a_stream_shorter_than_the_run_stops_the_twin(tmp_path, monkeypatch):
    _fixture(tmp_path)
    with pytest.raises(SystemExit, match="holds 2 epochs of 512 samples; the run needs >= 3 epochs of 512"):
        _run(tmp_path, monkeypatch, steps=3)


# --- same-start: the twin's side of examples/kws_kwt/same_start.py ---

def test_same_start_step_trains_the_runs_first_batch(tmp_path, monkeypatch):
    """The same-start step's loss is the training run's step-1 loss (taken before the update,
    so the run's LR 0 does not matter): same start, sample order, masks, smoothing and chunks."""
    from examples._shared.log_schema import load_log

    from examples._shared.spec_augment import write_mask_stream

    kwt = _kwt()
    _fixture(tmp_path)
    # two batches, so the first one is a choice of the sample order
    rng = np.random.default_rng(1)
    np.save(tmp_path / "train_x.npy", rng.standard_normal((2 * TRAIN_N, 40, 98)).astype(np.float32))
    np.save(tmp_path / "train_y.npy", rng.integers(0, 12, 2 * TRAIN_N).astype(np.int32))
    write_mask_stream(SEED, 1, 2 * TRAIN_N, 98, 40, tmp_path / f"masks_seed{SEED}.npy")
    _run(tmp_path, monkeypatch, steps=1)
    run_loss = load_log(tmp_path / "out" / "pytorch.json")["epochs"][0]["train_loss"]
    x, y = kwt.load_split(tmp_path, "train")
    rows = np.load(tmp_path / f"masks_seed{SEED}.npy")[0]
    model, opt = kwt.same_start_model(12, SEED)
    loss = kwt.same_start_train(model, opt, x, y, SEED, 1, rows, micro_batch=128)
    assert loss.shape == (1,)
    assert loss[0] == pytest.approx(run_loss, rel=1e-6)


def test_float64_twin_starts_from_the_exported_values(tmp_path):
    kwt = _kwt()
    model32, _ = kwt.same_start_model(12, SEED)
    kwt.export_init(model32, tmp_path)
    model64, _ = kwt.same_start_model(12, SEED, torch.float64)
    for name, t in kwt.c_layout(model64):
        assert t.dtype == torch.float64
        assert np.array_equal(t.detach().numpy(), np.load(tmp_path / f"{name}.npy")), name


def test_training_state_lists_every_kind_in_the_export_files_order_and_layout(tmp_path):
    kwt = _kwt()
    _fixture(tmp_path)
    x, y = kwt.load_split(tmp_path, "train")
    model, opt = kwt.same_start_model(12, SEED)
    kwt.same_start_train(model, opt, x, y, SEED, 1, micro_batch=512)
    kwt.export_init(model, tmp_path / "after")
    names = [n for n, _ in kwt.c_layout(model)]
    assert len(names) == 138  # the C program's trainable parameter tensors
    state = kwt.training_state(model, opt)
    assert set(state) == {"param", "adam_m", "adam_v"}
    for kind in state:
        assert [a.size for a in state[kind]] == [np.load(tmp_path / "after" / f"{n}.npy").size
                                                 for n in names]
    for n, a in zip(names, state["param"], strict=True):
        assert np.array_equal(a, np.load(tmp_path / "after" / f"{n}.npy").ravel()), n
    # the moments are fused like the weights: wQkv's Q columns hold the query weight's moments
    att = model.blocks[0].att
    w_qkv = names.index("block00.att.wQkv")
    for kind, key in (("adam_m", "exp_avg"), ("adam_v", "exp_avg_sq")):
        want = opt.state[att.query.weight][key].T.double().numpy()
        assert np.array_equal(state[kind][w_qkv].reshape(64, 192)[:, :64], want)
