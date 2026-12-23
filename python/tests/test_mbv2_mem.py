"""train_c_mbv2's MBV2_MEM mode on the mini-arch: the memory report of one 4-update epoch at
micro-batch 1. It needs the ODT_MEM_PROFILE build (fixture mem_binary)."""
import pytest

from tests.fixtures_mbv2 import (  # noqa: F401  (c_binary and mem_binary are fixtures)
    c_binary,
    mem_binary,
    run_c,
    write_data,
    write_train,
    write_weights,
)

from examples._shared.log_schema import load_log  # noqa: E402  (path set by the fixtures)
from examples.mbv2_finetune.mem_check import stack_saturated  # noqa: E402

ARMS = ["float32", "sym8", "asym8a", "bfp"]
BATCH = 2
UPDATES = 4


def run_mem(binary, root, arm="float32", scheme="full", test_rows=16, train_rows=UPDATES * BATCH,
            **env):
    write_data(root, n=test_rows)
    write_train(root, n=train_rows)
    weights = write_weights(root / "weights")
    knobs = {"MBV2_MEM": "1", "MBV2_ARM": arm, "MBV2_SCHEME": scheme, "MBV2_LR": "0.01",
             "MBV2_BATCH": str(BATCH)}
    return run_c(binary, root, weights, root / "out", **(knobs | env))


def mem_log(binary, root, **kwargs) -> dict:
    r = run_mem(binary, root, **kwargs)
    assert r.returncode == 0, r.stdout + r.stderr
    return load_log(root / "out" / "c.json")


# The mini-arch (fixtures_mbv2.MINI), weight elements and bias elements (= output channels):
#   first_conv 3->8 k3     216    8
#   b00 dw 8 k3             72    8      project 8->8      64    8
#   b01 expand 8->48       384   48      dw 48 k3         432   48      project 48->16   768   16
#   b02 expand 16->96     1536   96      dw 96 k3         864   96      project 96->16  1536   16
#   last_conv 16->32       512   32
#   convs                 6384  376
#   head 32->5             160    5
# The head is FLOAT32 in every arm: 160*4 = 640 B weights, 5*4 = 20 B biases.
# Conv weights: FLOAT32 4 B per element, 25536. sym8 and asym8a 1 B per element and one 4 B scale
# per output channel, 6384 + 376*4 = 7888. bfp 1 B mantissa per element and one 1 B exponent per
# output channel, 6384 + 376 = 6760.
# Conv biases: FLOAT32 376*4 = 1504. sym8 and asym8a SYM_INT32, 4 B per element and one 4 B scale
# for each of the 10 tensors, 1504 + 40 = 1544. bfp 2 B per element and one 1 B exponent per
# tensor, 752 + 10 = 762.
PARAMS_B = {"float32": 25536 + 640, "sym8": 7888 + 640, "asym8a": 7888 + 640, "bfp": 6760 + 640}
BIAS_B = {"float32": 1504 + 20, "sym8": 1544 + 20, "asym8a": 1544 + 20, "bfp": 762 + 20}
# One [3, 16, 16] sample, 768 elements, as the first conv reads it, and the FLOAT32 one-hot label,
# 5*4 = 20 B. FLOAT32 3072. sym8 768 + one 4 B scale. asym8a 768 + 4 B scale + 2 B zero point.
# bfp 768 + 768/16 = 48 exponents.
IO_B = {"float32": 3072 + 20, "sym8": 772 + 20, "asym8a": 774 + 20, "bfp": 816 + 20}


@pytest.mark.parametrize("arm", ARMS)
def test_mem_params_bytes_match_literal(mem_binary, tmp_path, arm):
    mem = mem_log(mem_binary, tmp_path, arm=arm)["memory"]
    assert (mem["params_b"], mem["bias_b"], mem["io_b"]) == (PARAMS_B[arm], BIAS_B[arm], IO_B[arm])


# Gradients and momentum are FLOAT32 in every arm and exist for trainable layers only.
# full: all 6384 + 160 weights and 376 + 5 biases = 6925 elements, 27700 B. last2 leaves out
# first_conv and block 0: 216 + 72 + 64 weights and 3*8 biases = 376 elements, so 6549, 26196 B.
# The frozen layers keep their weights, so params_b does not change.
@pytest.mark.parametrize("arm", ["float32", "sym8"])
def test_mem_last2_has_fewer_grad_bytes(mem_binary, tmp_path, arm):
    full = mem_log(mem_binary, tmp_path / "full", arm=arm)["memory"]
    last2 = mem_log(mem_binary, tmp_path / "last2", arm=arm, scheme="last2")["memory"]
    assert (full["grads_b"], full["optstate_b"]) == (27700, 27700)
    assert (last2["grads_b"], last2["optstate_b"]) == (26196, 26196)
    assert (last2["params_b"], last2["bias_b"]) == (PARAMS_B[arm], BIAS_B[arm])


# The large set holds 301 test rows: only the first 256 stay loaded during training, but all of
# them (301 * 3 KiB = 903 KiB) are in memory before it, far more than the mini model needs. Neither
# that load nor the size of the set may reach the training peak.
def test_mem_train_heap_peak_is_independent_of_dataset_size(mem_binary, tmp_path):
    small = mem_log(mem_binary, tmp_path / "small", test_rows=16, train_rows=8)["memory"]
    large = mem_log(mem_binary, tmp_path / "large", test_rows=301, train_rows=24)["memory"]
    # Images alone: (256 + 24) * 3072 B against (16 + 8) * 3072 B.
    assert large["dataset_b"] - small["dataset_b"] > (280 - 24) * 3072
    # The monitor loader indexes 16 or 256 rows, the train loader the 4 updates' 8; 8 B each.
    assert (small["loader_index_b"], large["loader_index_b"]) == (24 * 8, 264 * 8)
    assert large["train_heap_peak_b"] == small["train_heap_peak_b"] > 0


@pytest.mark.parametrize("scheme", ["full", "last2"])
@pytest.mark.parametrize("arm", ARMS)
def test_mem_ram_total_includes_stack_and_io(mem_binary, tmp_path, arm, scheme):
    log = mem_log(mem_binary, tmp_path, arm=arm, scheme=scheme)
    m = log["memory"]
    assert m["ram_total_b"] == m["train_heap_peak_b"] + m["io_b"] + m["stack_peak_b"]
    assert m["train_heap_peak_b"] == m["heap_peak_b"] - m["dataset_b"] - m["loader_index_b"]
    parts = ["params_b", "bias_b", "grads_b", "optstate_b", "arena_b", "scratch_b",
             "wire_metadata_b", "io_b"]
    assert all(m[k] > 0 for k in parts)
    assert m["mcu_total_b"] == sum(m[k] for k in parts)
    assert m["reconciliation_gap_b"] == m["train_heap_peak_b"] - m["mcu_total_b"]
    # Every analytic line but the sample (host: part of dataset_b) is a live heap block during
    # training, the scratch region included, so the measured peak is at least their sum.
    assert m["train_heap_peak_b"] >= m["mcu_total_b"] - m["io_b"]
    assert m["stack_region_b"] == 256 << 20
    assert m["stack_peak_b"] > 0
    assert not stack_saturated(m["stack_peak_b"], m["stack_region_b"])
    # STORE_ALL keeps every activation to the end of the call; LIVENESS drops the ones no backward
    # step reads.
    assert m["store_all_arena_b"] > m["arena_b"]
    assert m["store_all_wires_peak_b"] > m["wires_peak_b"] > 0
    assert m["store_all_activations_peak_b"] > m["activations_peak_b"] > 0
    assert m["store_all_scratch_b"] > 0


# The arena's three parts, against the line the trainer prints when it builds the plan.
def test_mem_scheduler_bytes_match_the_printed_plan(mem_binary, tmp_path):
    r = run_mem(mem_binary, tmp_path, arm="sym8")
    assert r.returncode == 0, r.stdout + r.stderr
    m = load_log(tmp_path / "out" / "c.json")["memory"]
    assert (f"remat liveness: arena_b={m['arena_b']} peak_live_b={m['wires_peak_b']} "
            f"scratch_b={m['scratch_b']} metadata_b={m['wire_metadata_b']}\n") in r.stdout


# The peak is a training step's: a step holds its whole batch, per sample one 16 B wrapper (two
# pointers) and its 8 B slot in the batch. An evaluation fetches one row at a time whatever the
# batch; its 3 * 5 counters of 8 B would hide the growth if one ran inside the measurement.
def test_mem_peak_is_a_training_steps_and_not_an_evaluations(mem_binary, tmp_path):
    peak = [mem_log(mem_binary, tmp_path / str(batch), train_rows=12,
                    MBV2_BATCH=str(batch))["memory"]["train_heap_peak_b"] for batch in (1, 2, 3)]
    assert [peak[1] - peak[0], peak[2] - peak[1]] == [24, 24]


# The quantized arms copy the sample into the arena as the first conv's packed input, 768 values
# of 1 B, which io_b counts too. full: the first conv's backward reads it, so it is live through
# the arena's peak. last2: the first conv is frozen and the wire is gone by then. float32 has no
# such wire, the first conv reads the sample itself.
@pytest.mark.parametrize("arm, scheme, overlap", [
    ("float32", "full", 0), ("float32", "last2", 0), ("sym8", "full", 768), ("sym8", "last2", 0),
    ("asym8a", "full", 768), ("bfp", "full", 768), ("bfp", "last2", 0),
])
def test_mem_logs_the_sample_counted_in_io_and_arena(mem_binary, tmp_path, arm, scheme, overlap):
    m = mem_log(mem_binary, tmp_path, arm=arm, scheme=scheme)["memory"]
    assert m["io_arena_overlap_b"] == overlap


# The head's forward product, [1, 32] x [32, 5], packs more than its gradients. On a 64-bit
# host without AVX2: 32 deep panels of 5 columns rounded up to 8 (256 floats) and of 6 rows x 4
# lanes (768 floats), 1024 * 4 B.
@pytest.mark.parametrize("arm", ["float32", "sym8"])
def test_mem_logs_the_host_only_packing_buffer(mem_binary, tmp_path, arm):
    assert mem_log(mem_binary, tmp_path, arm=arm)["memory"]["host_pack_b"] == 4096


# What the analytic lines leave out (tensor and layer structs, the matmul's packing buffer) is less
# than one STORE_ALL arena. So the arena built for the STORE_ALL figures is not in the peak.
def test_mem_store_all_plan_is_not_in_the_measured_peak(mem_binary, tmp_path):
    m = mem_log(mem_binary, tmp_path)["memory"]
    unlisted = m["train_heap_peak_b"] - (m["mcu_total_b"] - m["io_b"])
    assert 0 < unlisted < m["store_all_arena_b"]


# One epoch of exactly 4 updates on the first rows, whatever the file holds and the schedule
# variables say. The test split is not scored: its evaluation is no part of training memory.
def test_mem_run_is_one_epoch_of_4_updates(mem_binary, tmp_path):
    log = mem_log(mem_binary, tmp_path, train_rows=24, MBV2_EPOCHS="7", MBV2_WARMUP_EPOCHS="3")
    assert (log["config"]["epochs"], log["config"]["warmup_epochs"]) == (1, 0)
    assert log["config"]["micro_batch"] == 1
    assert [(e["parameter_updates"], e["batch_size"]) for e in log["epochs"]] == [(UPDATES, BATCH)]
    assert "test_loss" not in log["epochs"][0]
    assert log["final"] == {"test_loss": None, "test_acc": None, "test_auc": None, "diverged": 0,
                            "epochs_completed": 1}


@pytest.mark.parametrize("env, message", [
    ({"MBV2_MICROBATCH": "2"}, "MBV2_MEM=1 measures micro-batch 1"),
    ({"MBV2_SMOKE": "1"}, "separate modes"),
    ({"MBV2_BATCH": "3"}, "MBV2_MEM=1 needs 12 train rows"),
])
def test_mem_refusals(mem_binary, tmp_path, env, message):
    r = run_mem(mem_binary, tmp_path, **env)
    assert r.returncode == 1
    assert message in r.stderr


def test_mem_needs_the_profiling_build(c_binary, tmp_path):
    """Without ODT_MEM_PROFILE every heap counter reads 0, so the report would be wrong."""
    r = run_mem(c_binary, tmp_path)
    assert r.returncode == 1
    assert "ODT_MEM_PROFILE" in r.stderr
