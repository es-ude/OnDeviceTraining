"""The MobileNetV2 data streams (examples/mbv2_finetune/prepare_data.py) that C and the twin both read."""
import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PIL import Image  # noqa: E402
from torchvision import transforms  # noqa: E402

from examples.mbv2_finetune import prepare_data as pd  # noqa: E402

NUM_FAKE = 13
NUM_CLASSES = 13


def _fake_source(size=(128, 128)):
    """13 noise images; pixel (0, 0) holds the label in R and the source index in G."""
    rng = np.random.default_rng(7)
    images, labels = [], []
    for i in range(NUM_FAKE):
        label = (5 * i + 3) % NUM_CLASSES
        hwc = rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
        hwc[0, 0, 0] = label
        hwc[0, 0, 1] = i
        images.append(Image.fromarray(hwc))
        labels.append(label)
    return images, labels


def _identity(img):
    return img


def test_epoch_file_is_deterministic_per_seed_and_epoch():
    images, labels = _fake_source(size=(160, 140))
    x0, y0 = pd.make_stream(images, labels, NUM_CLASSES, seed=3, epoch=4, transform=pd.train_transform())
    x1, y1 = pd.make_stream(images, labels, NUM_CLASSES, seed=3, epoch=4, transform=pd.train_transform())
    assert x0.tobytes() == x1.tobytes()
    assert y0.tobytes() == y1.tobytes()

    x2, _ = pd.make_stream(images, labels, NUM_CLASSES, seed=3, epoch=5, transform=pd.train_transform())
    assert x2.tobytes() != x0.tobytes()

    x3, _ = pd.make_stream(images, labels, NUM_CLASSES, seed=4, epoch=4, transform=pd.train_transform())
    assert x3.tobytes() != x2.tobytes()


def test_labels_follow_the_shuffle():
    images, labels = _fake_source()
    x, y = pd.make_stream(images, labels, NUM_CLASSES, seed=0, epoch=0, transform=_identity)
    order = x[:, 1, 0, 0].tolist()
    assert order != list(range(NUM_FAKE)), "the stream must be shuffled"
    assert x[:, 0, 0, 0].tolist() == np.argmax(y, axis=1).tolist()


def test_epoch_file_keeps_every_row():
    images, labels = _fake_source()
    x, y = pd.make_stream(images, labels, NUM_CLASSES, seed=1, epoch=2, transform=_identity)
    assert x.dtype.str == "|u1"
    assert x.shape == (NUM_FAKE, 3, 128, 128)
    assert y.dtype == np.float32 and y.shape == (NUM_FAKE, NUM_CLASSES)
    assert np.all(y.sum(axis=1) == 1.0)
    assert sorted(x[:, 1, 0, 0].tolist()) == list(range(NUM_FAKE))


def test_eval_preprocess_is_resize147_centercrop128():
    rng = np.random.default_rng(11)
    img = Image.fromarray(rng.integers(0, 256, size=(200, 300, 3), dtype=np.uint8))
    x, y = pd.make_eval([img], [2], 4)
    reference = transforms.Compose([transforms.Resize(147), transforms.CenterCrop(128)])(img)
    assert x.dtype.str == "|u1" and x.shape == (1, 3, 128, 128)
    assert np.array_equal(x[0], np.asarray(reference).transpose(2, 0, 1))
    assert y.tolist() == [[0.0, 0.0, 1.0, 0.0]]


def _load_normalize_generator():
    path = REPO_ROOT / "test/unit/data_loader/generate_expected_npy_normalize.py"
    spec = importlib.util.spec_from_file_location("generate_expected_npy_normalize", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("which", ["c_golds", "mbv2"])
def test_normalisation_matches_c_rule(which):
    gen = _load_normalize_generator()
    x = gen.normalize_input()
    if which == "c_golds":
        mean, std = gen.MEAN, gen.STD
        gold = gen.torchvision_reference(x)
    else:
        mean, std = pd.MEAN, pd.STD
        gold = gen.torchvision_reference(x, mean, std)
    got = pd.normalize(x, mean, std)
    assert got.dtype == np.float32
    assert np.array_equal(got.view(np.uint32), gold.view(np.uint32))


def test_test_file_rows_are_a_fixed_permutation_that_inverts(tmp_path):
    classes, per_class = 37, 20  # class-sorted like the Pets test list
    labels = [c for c in range(classes) for _ in range(per_class)]
    # solid colours survive resize + crop exactly; R, G carry the source index
    images = [Image.new("RGB", (8, 6), (i % 256, i // 256, 0)) for i in range(len(labels))]

    pd.write_test(tmp_path, images, labels, classes)

    x = np.load(tmp_path / "test.npy")
    y = np.load(tmp_path / "test_y.npy")
    order = np.load(tmp_path / "test_order.npy")
    source_index = x[:, 0, 0, 0].astype(int) + 256 * x[:, 1, 0, 0].astype(int)
    assert source_index.tolist() == order.tolist()
    assert order.tolist() != list(range(len(labels)))
    assert len(set(np.argmax(y[:256], axis=1).tolist())) >= 35
    inverse = np.argsort(order)
    assert source_index[inverse].tolist() == list(range(len(labels)))
    assert np.argmax(y[inverse], axis=1).tolist() == labels

    pd.write_test(tmp_path / "again", images, labels, classes)
    assert np.load(tmp_path / "again" / "test.npy").tobytes() == x.tobytes()
