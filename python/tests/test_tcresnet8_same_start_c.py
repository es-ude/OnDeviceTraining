"""TCR_SAME_START_TRACE in the C program (examples/kws_tcresnet8/train_c.c), run on a tiny fixture.

Runs the binary of the `examples` preset (or $ODT_TCR_C_BINARY); build it first, since a stale
binary tests old code. Skipped when it is absent: the Python CI job does not build the examples.
The full same-start check is same_start.py, on real data."""
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from examples.kws_tcresnet8.same_start import (  # noqa: E402
    c_output_files, dispute_report, load_c_decisions, match_decisions, traced_check)
from examples.kws_tcresnet8.train_pytorch import (  # noqa: E402
    export_init, load_split, same_start_model, same_start_train)

BINARY = Path(os.environ.get(
    "ODT_TCR_C_BINARY",
    REPO_ROOT / "build/examples/examples/kws_tcresnet8/train_c_kws_tcresnet8"))
pytestmark = pytest.mark.skipif(not BINARY.exists(), reason=f"{BINARY} not built")

SEED = 3
F, T = 40, 32
CLASSES = 6
TRAIN = 100  # one batch
VAL = 200  # the eval rows the same-start mode writes


@pytest.fixture(scope="module")
def data(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("tcr_same_start")
    rng = np.random.default_rng(0)
    for split, rows in (("train", TRAIN), ("val", VAL), ("test", VAL)):
        np.save(d / f"{split}_x.npy", rng.standard_normal((rows, F, T)).astype(np.float32))
        np.save(d / f"{split}_y.npy", (np.arange(rows) % CLASSES).astype(np.int32))
    model, _ = same_start_model("half", CLASSES, SEED)
    export_init(model, d / "init")
    return d


def _run(data: Path, out: Path, trace: bool, steps: int = 1) -> subprocess.CompletedProcess:
    env = dict(os.environ, KWS_DATA_DIR=str(data), TCR_WIDTH="half", TCR_SEED=str(SEED),
               TCR_OUT=str(out), TCR_SAME_START=str(data / "init"),
               TCR_SAME_START_STEPS=str(steps), TCR_MICROBATCH="100")
    for name in ("TCR_SPECAUG", "TCR_SAME_START_TRACE"):
        env.pop(name, None)
    if trace:
        env["TCR_SAME_START_TRACE"] = "1"
    return subprocess.run([str(BINARY)], env=env, cwd=REPO_ROOT, capture_output=True, text=True)


def test_traced_run_exports_relu_decisions_the_twin_can_take_and_matches_untraced(data, tmp_path):
    plain = _run(data, tmp_path / "plain", trace=False)
    assert plain.returncode == 0, plain.stderr
    traced = _run(data, tmp_path / "traced", trace=True)
    assert traced.returncode == 0, traced.stderr
    assert not (tmp_path / "plain" / "relu").exists()

    # the decisions sit on the twin's ReLUs in name, order and layout: away from ties they are
    # the float64 twin's own
    model, opt = same_start_model("half", CLASSES, SEED, torch.float64)
    relus = model.relu_layers()
    for _, r in relus:
        r.keep_input = True
    x, y = load_split(data, "train")
    same_start_train(model, opt, x, y, SEED, 1)
    names = [n for n, _ in relus]
    pre = [r.last_input.numpy() for _, r in relus]
    on = match_decisions(load_c_decisions(tmp_path / "traced" / "relu"), names,
                         [p.shape for p in pre])
    assert len(on) == 10
    assert all(o.any() and not o.all() for o in on)
    assert dispute_report(on, pre, names)["pass"]

    check = traced_check(c_output_files(tmp_path / "plain"), c_output_files(tmp_path / "traced"))
    assert check["pass"], check


def test_the_trace_covers_exactly_one_update(data, tmp_path):
    r = _run(data, tmp_path / "out", trace=True, steps=2)
    assert r.returncode != 0
    assert "TCR_SAME_START_TRACE" in r.stderr
