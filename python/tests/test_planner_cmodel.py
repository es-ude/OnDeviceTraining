"""The planner's copy of C (wire table, retain steps, ranges, costs, peaks) equals C.

The goldens are C output: `planner_goldens/<model>.dry_plan.txt` holds raw DRY_PLAN lines
(REMAT_STORAGE=arena) for a fixed sample of retain plans, written by regenerate.py.
"""
import dataclasses
import json
import random
import re
from functools import cache
from pathlib import Path

import pytest

from odt.planner import UnsupportedProblem, load_problem, parse_problem
from odt.planner.schema import COST_KEY, LAYER_TYPES, Dtype, LayerSpec
from odt.planner.cmodel import (
    ACC,
    BACKWARD,
    FORWARD,
    LOSS_BACKWARD,
    LOSS_FORWARD,
    MEMBERS,
    META,
    NONE,
    READ,
    REFORWARD,
    SUM,
    WRITE,
    Operand,
    Range,
    Step,
    Wire,
    WireTable,
    derive_steps,
    extent,
    place_portfolio,
    place_two_ended,
    plan_numbers,
    scan_ranges,
    step_live,
    wire_table,
)
from odt.planner.cmodel.table import forward_cost
from tests.planner_oracle import chain_doc, residual_doc

GOLDENS = Path(__file__).resolve().parent / "planner_goldens"
CHAIN_MODELS = ("har", "har_finetune", "mnist_cnn")
DAG_MODELS = ("har_residual", "kws_tcresnet8")
MODELS = CHAIN_MODELS + DAG_MODELS
NUMBER_FIELDS = ("steps", "wires_peak_b", "activations_peak_b", "arena_pad_b", "refwd_steps",
                 "forward_cost", "recompute_cost")


@cache
def table(model: str):
    return wire_table(load_problem(GOLDENS / f"{model}.problem.json"), 1)


def retain_of(n: int, kept) -> tuple[bool, ...]:
    return tuple(j in kept for j in range(n + 1))


def parse_plan(name: str, n: int) -> tuple[tuple[bool, ...], bool]:
    body, plus, rest = name.partition("+")
    assert body.startswith("retain:") and rest == ("inplace" if plus else "")
    return retain_of(n, {int(j) for j in body[len("retain:"):].split(",")}), plus == "+"


@cache
def golden_rows(model: str) -> list[dict]:
    rows = []
    for line in (GOLDENS / f"{model}.dry_plan.txt").read_text().splitlines():
        assert line.startswith("DRY_PLAN ")
        row = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)\b", line)}
        row["plan"] = re.search(r" plan=(\S+)", line).group(1)
        rows.append(row)
    return rows


def test_the_wire_tables_number_acts_then_the_seed_then_the_dx_wires_top_down():
    t = table("har")
    assert (t.n, t.has_backward, t.runs_backward) == (12, True, (True,) * 11 + (False,))
    assert [(w.kind, w.index) for w in t.wires] == (
        [("ACT", j) for j in range(13)] + [("GRAD", 12)] + [("GRAD", l) for l in range(10, 0, -1)])
    assert [w.bytes for w in t.wires[:13]] == [4608, 8192, 8192, 4096, 8192, 8192, 4096, 8192,
                                               8192, 256, 256, 24, 24]
    assert all(t.wires[t.grad_of[l]].bytes == t.wires[l].bytes for l in range(1, 11))
    assert t.wires[t.grad_of[12]].bytes == 24
    assert table("har_finetune").runs_backward == (False,) * 10 + (True, False)
    assert (table("mnist_cnn").n, table("mnist_cnn").runs_backward) == (10, (True,) * 9 + (False,))


def test_reads_and_costs_follow_c_per_layer():
    t = table("har")
    assert t.reads_input == (True, True, False, True, True, False, True, True, False, False,
                             True, True)
    assert table("har_finetune").reads_input[:7] == (False, True, False, False, True, False, False)
    # conv: macPerElement x out elements; relu, softmax: out elements; pools: kernel x out
    # elements; flatten: 0. Their sum is DRY_PLAN's forward_cost, 502150.
    assert t.layer_cost == (129024, 2048, 2048, 163840, 2048, 2048, 196608, 2048, 2048, 0, 384,
                            6)


def test_a_retain_list_recomputes_each_dropped_segment_once_from_the_act_below_it():
    t = table("har")
    steps = [(s.kind, s.layer) for s in derive_steps(t, retain_of(12, {3, 7, 12}))]
    assert steps == ([(FORWARD, l) for l in range(12)] + [(LOSS_FORWARD, 12), (LOSS_BACKWARD, 12)]
                     + [(REFORWARD, 7), (REFORWARD, 8), (REFORWARD, 9), (BACKWARD, 10),
                        (BACKWARD, 9), (BACKWARD, 8), (BACKWARD, 7), (REFORWARD, 3), (REFORWARD, 4),
                        (REFORWARD, 5), (BACKWARD, 6), (BACKWARD, 5), (BACKWARD, 4), (BACKWARD, 3),
                        (BACKWARD, 2), (REFORWARD, 0), (BACKWARD, 1), (BACKWARD, 0)])
    numbers = plan_numbers(t, retain_of(12, {3, 7, 12}), False)
    assert (numbers.steps, numbers.refwd_steps, numbers.recompute_cost) == (32, 7, 301056)


def test_derived_steps_carry_cs_operands():
    t = table("har")
    all_kept = derive_steps(t, retain_of(12, set(range(1, 13))))
    assert all_kept[0] == Step(FORWARD, 0, (Operand(0, READ),), (Operand(1, WRITE),))
    assert all_kept[12] == Step(LOSS_FORWARD, 12, (Operand(12, READ),), ())
    assert all_kept[13] == Step(LOSS_BACKWARD, 12, (Operand(12, READ),), (Operand(13, WRITE),))
    assert all_kept[14] == Step(BACKWARD, 10, (Operand(13, READ), Operand(10, READ)),
                                (Operand(14, WRITE),))
    assert all_kept[15] == Step(BACKWARD, 9, (Operand(14, READ), Operand(9, META)),
                                (Operand(15, WRITE),))
    assert all_kept[24] == Step(BACKWARD, 0, (Operand(23, READ), Operand(0, READ)),
                                (Operand(NONE, WRITE),))
    recompute = derive_steps(t, retain_of(12, {3, 7, 12}))
    assert recompute[14] == Step(REFORWARD, 7, (Operand(7, READ),), (Operand(8, WRITE),))


def test_a_meta_read_does_not_extend_the_range_its_wire_opened():
    t = table("har")
    write = Step(FORWARD, 0, (), (Operand(1, WRITE),))
    meta = Step(BACKWARD, 1, (Operand(1, META),), ())
    read = Step(BACKWARD, 1, (Operand(1, READ),), ())
    assert scan_ranges(t, [write, meta], False) == [Range(1, 0, 0)]
    assert scan_ranges(t, [write, read], False) == [Range(1, 0, 1)]


def test_in_place_dx_folds_the_relu_and_flatten_gradients_into_their_upstream_range():
    t = table("har")
    steps = derive_steps(t, retain_of(12, set(range(1, 13))))
    assert len(scan_ranges(t, steps, False)) == 23
    folded = scan_ranges(t, steps, True)
    assert len(folded) == 19
    assert not {t.grad_of[l] for l in (9, 7, 4, 1)} & {r.wire for r in folded}


def test_in_place_dx_folds_a_relu6_gradient_as_it_folds_a_relu_one():
    # RELU6 is not accepted yet (no C reference run), so wire_table refuses it; this pins the
    # copy of C's in-place rule (RematPlan.c) for when it is admitted.
    t = table("har")
    t6 = dataclasses.replace(t, layer_types=tuple("RELU6" if k == "RELU" else k
                                                  for k in t.layer_types))
    steps = derive_steps(t, retain_of(12, set(range(1, 13))))
    assert scan_ranges(t6, steps, True) == scan_ranges(t, steps, True)


@pytest.mark.parametrize("model", MODELS)
def test_every_golden_dry_plan_line_matches_the_copy_of_c(model):
    t = table(model)
    for row in golden_rows(model):
        retain, in_place = parse_plan(row["plan"], t.n)
        numbers = plan_numbers(t, retain, in_place)
        got = {f: getattr(numbers, f) for f in NUMBER_FIELDS}
        assert (numbers.plan, got) == (row["plan"], {f: row[f] for f in NUMBER_FIELDS})


def test_the_goldens_cover_both_settings_and_the_fixed_sample():
    for model in CHAIN_MODELS:
        plans = [row["plan"] for row in golden_rows(model)]
        n = table(model).n
        for suffix in ("", "+inplace"):
            assert f"retain:{','.join(map(str, range(1, n + 1)))}{suffix}" in plans
            assert f"retain:{n}{suffix}" in plans
            assert all(f"retain:{j},{n}{suffix}" in plans for j in range(1, n))


@pytest.mark.parametrize("model", DAG_MODELS)
def test_the_dag_goldens_have_no_in_place_row_and_every_row_keeps_f_and_the_stateful_outputs(
        model):
    t = table(model)
    forced = {j for j in range(1, t.n) if t.readers[j] != (j,)}
    forced |= {j + 1 for j in range(t.n) if t.updates_state[j]}
    plans = [row["plan"] for row in golden_rows(model)]
    assert forced and not any(plan.endswith("+inplace") for plan in plans)
    for plan in plans:
        retain, _ = parse_plan(plan, t.n)
        assert all(retain[j] for j in forced | {t.n}), plan
    assert f"retain:{','.join(map(str, sorted(forced | {t.n})))}" in plans


def test_a_dag_wire_table_numbers_grads_and_parts_as_c_does():
    # residual_doc: n0 CONV n1 RELU n2 ADD(b2, b0) n3 FLATTEN n4 LINEAR n5 SOFTMAX, CE
    t = wire_table(parse_problem(json.dumps(residual_doc()).encode()), 1)
    assert [(w.kind, w.index) for w in t.wires] == [("ACT", j) for j in range(7)] + [
        ("GRAD", 6), ("GRAD", 4), ("GRAD", 3), ("GRAD", 2), ("GRAD", 1)]
    assert t.dx[2] == ((10, WRITE), (NONE, WRITE))
    assert t.dx[5] == ((NONE, READ),) and t.dx[0] == ((NONE, WRITE),)
    assert t.inputs == ((0,), (1,), (2, 0), (3,), (4,), (5,), (6,))
    assert t.readers == ((0, 2), (1,), (2,), (3,), (4,), (5,), (6,))
    assert t.needs_grad == (False,) + (True,) * 6
    assert t.runs_backward == (True,) * 5 + (False,)
    assert t.grad_of == (NONE, 11, 10, 9, 8, 7, 7)
    assert not t.is_chain and table("har").is_chain


def test_a_skip_read_by_a_conv_gets_a_part_that_a_sum_adds_into_the_adds_grad():
    # har_residual: n3 CONV and n6 ADD(b3, b6) both read ACT 3; the ADD's walk comes first
    t = table("har_residual")
    grad3, part3 = t.grad_of[3], t.dx[3][0][0]
    assert (t.wires[grad3].kind, t.wires[part3].kind, t.wires[part3].index) == ("GRAD", "PART", 3)
    assert t.dx[6] == ((grad3, WRITE), (t.grad_of[6], WRITE)) and t.dx[3] == ((part3, WRITE),)
    steps = derive_steps(t, retain_of(12, set(range(1, 13))))
    s = next(i for i, step in enumerate(steps) if step.kind == BACKWARD and step.layer == 3)
    assert steps[s + 1] == Step(SUM, 3, (Operand(part3, READ),), (Operand(grad3, ACC),))
    add = next(step for step in steps if step.kind == BACKWARD and step.layer == 6)
    assert add == Step(BACKWARD, 6, (Operand(t.grad_of[7], READ), Operand(3, META),
                                     Operand(6, META)),
                       (Operand(grad3, WRITE), Operand(t.grad_of[6], WRITE)))
    assert steps[6] == Step(FORWARD, 6, (Operand(3, READ), Operand(6, READ)),
                            (Operand(7, WRITE),))


def test_a_merge_reading_an_opened_buffer_accs_into_its_grad_and_a_conv_writes_a_part():
    # ACT 1 has three readers: n1 RELU, n2 ADD(b2, b1), n3 CONV. Walked top-down, n3 opens
    # GRAD 1, the ADD accumulates into it (no wire, no SUM), the RELU writes PART 1 and a SUM
    doc = chain_doc([1, 2, 8], [("CONV1D", [1, 3, 8], False, {"macPerElement": 2}),
                                ("RELU", [1, 3, 8], False, None),
                                ("ADD", [1, 3, 8], False, None),
                                ("CONV1D", [1, 3, 8], False, {"macPerElement": 3}),
                                ("ADD", [1, 3, 8], False, None),
                                ("FLATTEN", [1, 24], False, None),
                                ("LINEAR", [1, 4], False, {"macPerElement": 24}),
                                ("SOFTMAX", [1, 4], False, None)])
    for layer, ids in zip(doc["layers"], ([0], [1], [2, 1], [1], [3, 4], [5], [6], [7])):
        layer["inputs"] = ids
    t = wire_table(parse_problem(json.dumps(doc).encode()), 1)
    assert [(w.kind, w.index) for w in t.wires[9:]] == [
        ("GRAD", 8), ("GRAD", 6), ("GRAD", 5), ("GRAD", 3), ("GRAD", 4), ("GRAD", 1),
        ("GRAD", 2), ("PART", 1)]
    assert (t.dx[2], t.dx[1], t.grad_of[1]) == (((15, WRITE), (14, ACC)), ((16, WRITE),), 14)
    steps = derive_steps(t, retain_of(8, set(range(1, 9))))
    kinds = [(s.kind, s.layer) for s in steps]
    assert kinds[-5:] == [(BACKWARD, 3), (BACKWARD, 2), (BACKWARD, 1), (SUM, 1), (BACKWARD, 0)]
    # the ACC and the SUM extend GRAD 1's one range; BACKWARD 0 reads it last, as its dy
    assert [r for r in scan_ranges(t, steps, False) if r.wire == 14] == [
        Range(14, kinds.index((BACKWARD, 3)), kinds.index((BACKWARD, 0)))]


def test_a_dag_retain_list_recomputes_the_branch_from_the_kept_skip():
    t = table("har_residual")
    steps = derive_steps(t, retain_of(12, {3, 12}))
    assert [s.layer for s in steps if s.kind == REFORWARD] == [3, 4, 5, 6, 7, 8, 9, 0]


def bn_doc(frozen_bn: bool) -> dict:
    """A frozen CONV, a tracked BATCHNORM1D, then a frozen LINEAR head: the BN is the only
    layer that can train."""
    doc = chain_doc([1, 2, 8], [("CONV1D", [1, 3, 8], True, {"macPerElement": 2}),
                                ("BATCHNORM1D", [1, 3, 8], frozen_bn, None),
                                ("FLATTEN", [1, 24], False, None),
                                ("LINEAR", [1, 4], True, {"macPerElement": 24}),
                                ("SOFTMAX", [1, 4], False, None)])
    doc["layers"][1]["trackRunningStats"] = True
    return doc


def test_a_tracked_batchnorm_marks_updates_state():
    t = table("kws_tcresnet8")
    bn = [j for j, kind in enumerate(t.layer_types) if kind == "BATCHNORM1D"]
    assert len(bn) == 10 and [j for j in range(t.n) if t.updates_state[j]] == bn
    assert all(t.reads_input[j] for j in bn)
    trains = wire_table(parse_problem(json.dumps(bn_doc(False)).encode()), 1)
    assert trains.updates_state == (False, True, False, False, False)
    assert trains.runs_backward == (False, True, True, True, False) and trains.has_backward
    frozen = wire_table(parse_problem(json.dumps(bn_doc(True)).encode()), 1)
    assert frozen.updates_state == (False,) * 5 and not frozen.has_backward


def test_the_copy_of_c_refuses_a_problem_the_planner_does_not_accept():
    p = load_problem(GOLDENS / "har.problem.json")
    with pytest.raises(UnsupportedProblem, match=r"^loss: MSE has no C reference run"):
        wire_table(dataclasses.replace(p, loss="MSE"), 1)


# ---- the placer: C's portfolio, compared on arena bytes ----

def hand_plan(spec):
    """spec: (bytes, begin, end, kind) per range in begin order; range r is wire r + 1."""
    wires = (Wire("ACT", 0, 0, "FLOAT32"),) + tuple(
        Wire(kind, r + 1, nbytes, "FLOAT32") for r, (nbytes, _, _, kind) in enumerate(spec))
    t = WireTable(0, True, wires, (), (), (), (), (), (), (), (), (), (), True)
    return t, [Range(r + 1, begin, end) for r, (_, begin, end, _) in enumerate(spec)]


def check_layout(t, ranges, offsets) -> int:
    """Independent of the placer: aligned, non-negative, co-live ranges disjoint."""
    sizes = [(t.wires[r.wire].bytes + 7) // 8 * 8 for r in ranges]
    assert all(o >= 0 and o % 8 == 0 for o in offsets)
    for a in range(len(ranges)):
        for b in range(a):
            if ranges[a].begin <= ranges[b].end and ranges[b].begin <= ranges[a].end:
                assert offsets[a] + sizes[a] <= offsets[b] or offsets[b] + sizes[b] <= offsets[a]
    return max(o + s for o, s in zip(offsets, sizes))


def random_plan(rng):
    steps = rng.randint(1, 24)
    begins = sorted(rng.randrange(steps) for _ in range(rng.randint(1, 20)))
    return hand_plan([(rng.randint(1, 4096), b, rng.randint(b, steps - 1),
                       rng.choice(("ACT", "GRAD"))) for b in begins])


ACT, GRAD = "ACT", "GRAD"
HAND_PLANS = {  # the C unit test's hand plans: each reaches its peak through one member only
    "size-then-end": ([(16, 0, 3, ACT), (16, 1, 4, ACT), (8, 3, 5, ACT), (8, 4, 5, ACT),
                       (24, 5, 5, GRAD)], [16, 0, 32, 24, 0], 40),
    "ping-pong": ([(24, 0, 2, ACT), (16, 1, 3, ACT), (16, 2, 2, GRAD), (32, 3, 3, ACT)],
                  [0, 40, 24, 0], 56),
    "breadth/area": ([(16, 0, 3, ACT), (24, 1, 2, GRAD), (24, 2, 4, GRAD), (8, 3, 4, GRAD),
                      (32, 4, 4, GRAD)], [24, 40, 0, 56, 24], 64),
    "two-ended": ([(32, 0, 1, ACT), (16, 1, 3, GRAD), (16, 2, 3, GRAD), (24, 3, 5, GRAD),
                   (32, 4, 4, GRAD)], [0, 40, 24, 0, 24], 56),
}

TIE_PLANS = {  # the C unit test's tie plans: two ranges tie on the member's first key
    "size-then-end": ([(16, 0, 1, ACT), (16, 1, 3, GRAD)], [16, 0], 32),
    "ping-pong": ([(16, 0, 1, ACT), (16, 0, 2, GRAD)], [16, 0], 32),
    "breadth/area": ([(16, 0, 1, ACT), (16, 0, 0, ACT), (16, 1, 1, GRAD)], [0, 16, 16], 32),
    "two-ended": ([(16, 0, 2, ACT), (16, 0, 3, ACT), (8, 2, 3, GRAD)], [16, 0, 32], 40),
}

@pytest.mark.parametrize("model", MODELS)
def test_every_golden_dry_plan_line_has_the_arena_of_the_copy_of_c(model):
    t = table(model)
    for row in golden_rows(model):
        numbers = plan_numbers(t, *parse_plan(row["plan"], t.n))
        placement = place_portfolio(t, numbers.ranges)
        assert (row["plan"], placement.bytes, placement.bytes - numbers.placed_peak_b) == (
            row["plan"], row["arena_b"], row["arena_gap_b"])


@pytest.mark.parametrize("name", list(HAND_PLANS))
def test_each_member_alone_places_its_hand_plan_at_the_peak(name):
    spec, offsets, nbytes = HAND_PLANS[name]
    t, ranges = hand_plan(spec)
    member = {m: f for m, f, _ in MEMBERS}[name]
    assert member(t, ranges, nbytes) == offsets
    placement = place_portfolio(t, ranges)
    assert (placement.member, placement.bytes, list(placement.offsets)) == (name, nbytes, offsets)
    for other, f, needs_grad in MEMBERS:
        if other != name:
            assert check_layout(t, ranges, f(t, ranges, nbytes)) > nbytes


@pytest.mark.parametrize("name", list(TIE_PLANS))
def test_each_member_breaks_its_tie_as_c_does(name):
    spec, offsets, nbytes = TIE_PLANS[name]
    t, ranges = hand_plan(spec)
    member = {m: f for m, f, _ in MEMBERS}[name]
    got = member(t, ranges, nbytes)
    assert (got, check_layout(t, ranges, got)) == (offsets, nbytes)


def test_every_member_layout_passes_the_overlap_check_and_the_portfolio_keeps_the_best():
    rng = random.Random(4)
    for _ in range(500):
        t, ranges = random_plan(rng)
        peak = max(step_live(t, ranges, max(r.end for r in ranges) + 1, True))
        got = {}
        for name, member, needs_grad in MEMBERS:
            if needs_grad and not any(t.wires[r.wire].kind == "GRAD" for r in ranges):
                continue
            offsets = member(t, ranges, peak)
            got[name] = check_layout(t, ranges, offsets)
            assert got[name] == extent(t, ranges, offsets) >= peak
        placement = place_portfolio(t, ranges)
        assert placement.bytes == min(got.values()) <= got["first-fit-decreasing"]
        assert placement.member == next(n for n in got if got[n] == placement.bytes)
        assert check_layout(t, ranges, placement.offsets) == placement.bytes


def test_the_portfolio_skips_two_ended_on_a_plan_without_a_grad_range():
    t, ranges = hand_plan([(16, 0, 1, ACT), (8, 1, 2, ACT)])
    assert place_portfolio(t, ranges).bytes == 24


def test_two_ended_called_directly_without_a_grad_range_mirrors_every_range_like_c():
    # C starts the boundary at UINT16_MAX, so no range is stored: all first fit and mirror.
    t, ranges = hand_plan([(16, 0, 1, ACT), (8, 1, 2, ACT)])
    offsets = place_two_ended(t, ranges, 24)
    assert offsets == [8, 0]
    assert check_layout(t, ranges, offsets) == 24


FORWARD_COST_OF_C = {"LINEAR": 21, "CONV1D": 21, "CONV1D_TRANSPOSED": 30, "MAXPOOL1D": 21,
                     "AVGPOOL1D": 21, "ADAPTIVE_AVGPOOL1D": 10, "FLATTEN": 0}


def test_forward_cost_follows_cs_switch_for_every_schema_type():
    # Types outside the accepted set are unreachable through wire_table today; this pins the
    # copy of layerForwardCost for when they are admitted.
    float32 = Dtype("FLOAT32")
    for kind in LAYER_TYPES:
        operand = 3 if kind in COST_KEY else None
        layer = LayerSpec(kind, False, False, (1, 7), float32, float32,
                          mac_per_element=operand if COST_KEY.get(kind) == "macPerElement" else None,
                          kernel=operand if COST_KEY.get(kind) == "kernel" else None)
        assert forward_cost(layer, 10, 7) == FORWARD_COST_OF_C.get(kind, 7), kind


@pytest.mark.parametrize("length", (12, 14))
def test_a_retain_list_of_the_wrong_length_is_refused(length):
    with pytest.raises(ValueError, match=rf"^retain: {length} entries for a 12-layer model; "
                                         r"expected 13 \(ACT 0 to ACT 12\)$"):
        derive_steps(table("har"), (True,) * length)


def test_the_portfolio_refuses_to_place_with_no_member():
    message = (r"^remat\[arena\]: no placement member ran \(none given, or only members that need "
               r"a GRAD range on a plan without one\)$")
    t, ranges = hand_plan([(16, 0, 1, ACT), (8, 1, 2, ACT)])
    with pytest.raises(ValueError, match=message):
        place_portfolio(t, ranges, members=())
    with pytest.raises(ValueError, match=message):
        place_portfolio(t, ranges, members=(("two-ended", place_two_ended, True),))
