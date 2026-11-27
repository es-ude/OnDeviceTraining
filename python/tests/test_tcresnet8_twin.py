"""The TC-ResNet8 PyTorch twin (examples/kws_tcresnet8/train_pytorch.py) has the C model's shape."""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import pytest  # noqa: E402
import torch  # noqa: E402

from examples.kws_tcresnet8.train_pytorch import TcResNet8, tf_same_pad  # noqa: E402


def _num_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


@pytest.mark.parametrize(
    ("width", "classes", "expected"),
    # the counts train_c_kws_tcresnet8 prints for data A (12 classes) and B (6 classes)
    [("full", 12, 65_168), ("full", 6, 64_880), ("half", 12, 17_080), ("half", 6, 16_936)],
)
def test_param_count_matches_paper_scale(width, classes, expected):
    assert _num_params(TcResNet8(width, classes)) == expected


@pytest.mark.parametrize(("frames", "lengths"), [(98, [49, 25, 13]), (32, [16, 8, 4])])
def test_tf_same_pad_lengths(frames, lengths):
    model = TcResNet8("half", 6).eval()
    h = model.stem(torch.zeros(2, 40, frames))
    assert h.shape[-1] == frames
    seen = []
    for block in model.blocks:
        h = block(h)
        seen.append(h.shape[-1])
    assert seen == lengths


def test_tf_same_pad_puts_extra_on_right():
    assert tf_same_pad(98, 9, 2) == (3, 4)



def _run_twin(tmp_path, monkeypatch, train_rows):
    """One epoch of the half-width twin on zero inputs with `train_rows` training rows."""
    import numpy as np

    from examples.kws_tcresnet8 import train_pytorch

    for split, rows in (("train", train_rows), ("val", 10), ("test", 10)):
        np.save(tmp_path / f"{split}_x.npy", np.zeros((rows, 40, 32), dtype=np.float32))
        np.save(tmp_path / f"{split}_y.npy", np.arange(rows, dtype=np.int32) % 6)
    for name in ("TCR_SEED", "TCR_MICROBATCH"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("KWS_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("TCR_WIDTH", "half")
    monkeypatch.setenv("TCR_EPOCHS", "1")
    monkeypatch.setenv("TCR_OUT", str(tmp_path / "out"))
    monkeypatch.setattr(sys, "argv", ["train_pytorch.py"])
    train_pytorch.main()


def test_a_train_split_below_one_batch_stops_with_the_c_message(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="train holds 99 samples, fewer than one batch of 100"):
        _run_twin(tmp_path, monkeypatch, 99)


def test_one_batch_of_train_rows_trains(tmp_path, monkeypatch):
    _run_twin(tmp_path, monkeypatch, 100)
    assert (tmp_path / "out" / "pytorch.json").exists()


SPECAUG_SEED = 3
SPECAUG_T = 32
SPECAUG_TRAIN = 200


def _specaug_fixture(tmp_path, epochs=2, n=SPECAUG_TRAIN):
    """Data whose training sample i is the constant i + 1, so a recorded input names its sample
    id; val and test hold 7.5 everywhere, so any zero there is a mask. The mask stream sits in
    the data directory, as the sweep keeps it."""
    import numpy as np

    from examples._shared.spec_augment import write_mask_stream

    train_x = (np.arange(SPECAUG_TRAIN, dtype=np.float32) + 1)[:, None, None] * np.ones(
        (1, 40, SPECAUG_T), dtype=np.float32)
    np.save(tmp_path / "train_x.npy", train_x)
    np.save(tmp_path / "train_y.npy", np.arange(SPECAUG_TRAIN, dtype=np.int32) % 6)
    for split in ("val", "test"):
        np.save(tmp_path / f"{split}_x.npy", np.full((10, 40, SPECAUG_T), 7.5, dtype=np.float32))
        np.save(tmp_path / f"{split}_y.npy", np.arange(10, dtype=np.int32) % 6)
    write_mask_stream(SPECAUG_SEED, epochs, n, SPECAUG_T, 40,
                      tmp_path / f"masks_seed{SPECAUG_SEED}.npy")
    return train_x


def _run_specaug_twin(tmp_path, monkeypatch, epochs=2):
    """The twin's main() with TCR_SPECAUG on the fixture; returns every forward input with the
    model's training flag."""
    from examples.kws_tcresnet8 import train_pytorch

    monkeypatch.delenv("TCR_MICROBATCH", raising=False)
    monkeypatch.setenv("KWS_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("TCR_WIDTH", "half")
    monkeypatch.setenv("TCR_SEED", str(SPECAUG_SEED))
    monkeypatch.setenv("TCR_EPOCHS", str(epochs))
    monkeypatch.setenv("TCR_OUT", str(tmp_path / "out"))
    monkeypatch.setenv("TCR_SPECAUG", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["train_pytorch.py"])
    seen = []
    forward = train_pytorch.TcResNet8.forward

    def recording_forward(self, x):
        seen.append((self.training, x.detach().clone()))
        return forward(self, x)

    monkeypatch.setattr(train_pytorch.TcResNet8, "forward", recording_forward)
    train_pytorch.main()
    return seen


def test_specaug_masks_each_training_sample_by_id_and_epoch_and_never_eval(tmp_path, monkeypatch):
    import numpy as np

    from examples._shared.spec_augment import apply_masks

    train_x = _specaug_fixture(tmp_path)
    rows = np.load(tmp_path / f"masks_seed{SPECAUG_SEED}.npy")
    assert not np.array_equal(rows[0], rows[1]), "epoch 1 must hold other rows than epoch 0"
    seen = _run_specaug_twin(tmp_path, monkeypatch)

    train_rows = torch.cat([x for training, x in seen if training])
    assert len(train_rows) == 2 * SPECAUG_TRAIN
    for epoch in range(2):
        ids = []
        for x in train_rows[epoch * SPECAUG_TRAIN:(epoch + 1) * SPECAUG_TRAIN]:
            sid = int(x.max().item()) - 1
            ids.append(sid)
            want = apply_masks(torch.from_numpy(train_x[sid]), rows[epoch, sid])
            assert torch.equal(x, want), (epoch, sid)
        assert sorted(ids) == list(range(SPECAUG_TRAIN))
    eval_inputs = [x for training, x in seen if not training]
    assert eval_inputs, "the twin evaluates after every epoch"
    assert all(bool((x == 7.5).all()) for x in eval_inputs)


@pytest.mark.parametrize(("epochs", "n", "match"), [
    (1, SPECAUG_TRAIN, "holds 1 epochs of 200 samples; the run needs >= 2 epochs of 200"),
    (2, SPECAUG_TRAIN - 1, "holds 2 epochs of 199 samples; the run needs >= 2 epochs of 200"),
])
def test_specaug_stream_of_another_run_stops_the_twin(tmp_path, monkeypatch, epochs, n, match):
    _specaug_fixture(tmp_path, epochs=epochs, n=n)
    with pytest.raises(SystemExit, match=match):
        _run_specaug_twin(tmp_path, monkeypatch)


def test_specaug_without_the_seed_file_stops_the_twin(tmp_path, monkeypatch):
    _specaug_fixture(tmp_path)
    (tmp_path / f"masks_seed{SPECAUG_SEED}.npy").rename(tmp_path / "masks_seed9.npy")
    with pytest.raises(SystemExit, match=f"masks_seed{SPECAUG_SEED}.npy"):
        _run_specaug_twin(tmp_path, monkeypatch)
