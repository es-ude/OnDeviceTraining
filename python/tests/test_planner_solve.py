"""The exact retain-list solver equals brute force, and its plan object runs in C."""
import dataclasses
import math
import re
from functools import cache
from pathlib import Path

import pytest

from odt.planner import (ExactRetainStrategy, NothingFits, Plan, PlanSpace, UnsupportedProblem,
                         load_problem, peak_floor)
from odt.planner.cmodel import (LOSS_BACKWARD, LOSS_FORWARD, derive_steps, plan_numbers,
                                step_live)
from odt.planner.frontier import frontier as solver_frontier
from tests.planner_oracle import (DAG_DOCS, admissible_masks, all_plans, best, dag_doc,
                                  doc_problem, frontier, random_chain, random_dag_spec,
                                  recomputes_state, retain_from, sampled_masks, skip_ladder_doc)

GOLDENS = Path(__file__).resolve().parent / "planner_goldens"
MODELS = ("har", "har_finetune", "mnist_cnn")
DAG_MODELS = ("har_residual",) + tuple(DAG_DOCS)
X1_MODELS = MODELS + DAG_MODELS
# (model, allow_inplace) of the brute-force tests: a DAG has no in-place arm (C refuses it).
SETTINGS = [(m, ip) for m in MODELS for ip in (True, False)] + [(m, False) for m in DAG_MODELS]
SOLVER = ExactRetainStrategy()
# The peak floors: the DP's binary search here, the brute-force minimum placed peak in
# test_the_peak_floor_is_the_smallest_placed_peak_of_any_plan, and the minimum
# wires_peak_b + arena_pad_b over C DRY_PLAN runs of every mask (for har_residual: the 1024
# masks that keep F = {3} and ACT 12, each also equal to the copy of C in every DRY_PLAN number).
PEAK_FLOOR = {("har", True): 24576, ("har", False): 32768, ("har_finetune", True): 16384,
              ("har_finetune", False): 16384, ("mnist_cnn", True): 62720,
              ("mnist_cnn", False): 87808, ("har_residual", False): 24576}


def fresh_space(model: str, allow_inplace: bool) -> PlanSpace:
    if model in DAG_DOCS:
        return PlanSpace.build(doc_problem(DAG_DOCS[model]()), 1, allow_inplace)
    return PlanSpace.build(load_problem(GOLDENS / f"{model}.problem.json"), 1, allow_inplace)


@cache
def space(model: str, allow_inplace: bool) -> PlanSpace:
    return fresh_space(model, allow_inplace)


def brute_floor(model: str, allow_inplace: bool) -> int:
    """The smallest placed peak of any plan; equal to the C-derived floor where there is one."""
    floor = min(p.placed_peak_b for p in oracle(model, allow_inplace))
    assert floor == PEAK_FLOOR.get((model, allow_inplace), floor)
    return floor


@cache
def oracle(model: str, allow_inplace: bool) -> list[Plan]:
    return all_plans(space(model, allow_inplace))


def cost_of(answer) -> float:
    return math.inf if isinstance(answer, NothingFits) else answer.recompute_cost


def same_answer(got, want: Plan | None, budget: int, floor: int) -> bool:
    """`floor` comes from the brute-force side, so a wrong peak_floor cannot agree with itself."""
    return got == (NothingFits(budget, floor) if want is None else want)


def test_a_plan_prints_as_the_retain_list_c_runs():
    plan = Plan(n=12, mask=(1 << 2) | (1 << 6) | (1 << 11), in_place=True, arena_b=32768,
                wires_peak_b=32768, placed_peak_b=32768, recompute_cost=301056, refwd_steps=7,
                forward_cost=502150, steps=32)
    assert (plan.policy, plan.kept(), plan.metadata_b) == ("retain", (3, 7, 12), None)
    assert plan.to_remat_plan() == "retain:3,7,12+inplace"
    assert dataclasses.replace(plan, in_place=False).to_remat_plan() == "retain:3,7,12"
    assert dataclasses.replace(plan, in_place=False).tie_key() < plan.tie_key()


def test_the_plan_space_refuses_an_unsupported_problem_before_any_work():
    p = load_problem(GOLDENS / "har.problem.json")
    with pytest.raises(UnsupportedProblem, match=r"^m: 2 has no C reference run"):
        PlanSpace.build(p, 2)


def test_a_retain_mask_keeps_act_n_and_no_higher_bit():
    sp = space("har", True)
    for mask, shown in ((1 << 10, "0x400"), (1 << 12 | 1 << 11, "0x1800")):
        with pytest.raises(ValueError, match=rf"^mask {shown}: a retain mask of 12 layers keeps "
                                             rf"ACT 12 \(bit 11\) and no higher bit$"):
            sp.retain_of(mask)


def test_the_plan_space_tables_are_read_only():
    sp = space("har", True)
    with pytest.raises(TypeError):
        sp.seg[(0, 1)] = (0, 0, False)
    with pytest.raises(TypeError):
        sp.out_edges[(0, True)] = ()
    with pytest.raises(TypeError):
        space("har_residual", True).edge_reads[(3, 4)] = frozenset()


@pytest.mark.parametrize("model, allow_inplace", SETTINGS)
def test_the_solver_equals_brute_force_at_every_arena_and_one_byte_below(model, allow_inplace):
    plans = oracle(model, allow_inplace)
    floor = brute_floor(model, allow_inplace)
    for budget in sorted({p.arena_b for p in plans} | {p.arena_b - 1 for p in plans}):
        assert same_answer(SOLVER.solve(space(model, allow_inplace), budget), best(plans, budget),
                           budget, floor), (model, allow_inplace, budget)


@pytest.mark.parametrize("seed", range(12))
def test_the_solver_equals_brute_force_on_random_chains(seed):
    problem = random_chain(seed, 3 + seed % 10)
    for allow_inplace in (True, False):
        sp = PlanSpace.build(problem, 1, allow_inplace)
        plans = all_plans(sp)
        floor = min(p.placed_peak_b for p in plans)
        for budget in sorted({p.arena_b for p in plans} | {p.arena_b - 1 for p in plans}):
            assert same_answer(SOLVER.solve(sp, budget), best(plans, budget),
                               budget, floor), (seed, allow_inplace, budget)


# 70 seeds: about one doc in twenty has two paths to one (ACT, S) that differ only in an open
# skip's bit, which is the case the solver's memo key must tell apart (seeds 22 and 68 here).
@pytest.mark.parametrize("seed", range(70))
def test_the_solver_equals_brute_force_on_random_residual_dags(seed):
    sp = PlanSpace.build(doc_problem(dag_doc(*random_dag_spec(seed, 8 + seed % 5))), 1)
    assert any(sp.forced) and sp.settings == (False,)
    plans = all_plans(sp)
    floor = min(p.placed_peak_b for p in plans)
    assert peak_floor(sp) == floor
    for budget in sorted({p.arena_b for p in plans} | {p.arena_b - 1 for p in plans}):
        assert same_answer(SOLVER.solve(sp, budget), best(plans, budget), budget, floor), (
            seed, budget)


def x1_space(model: str) -> PlanSpace:
    return space(model, True)


def edge_step_peaks(t, steps, live, path) -> list[int]:
    """Per edge (k, k2] of the path, the most live placed bytes over its steps: FORWARD,
    REFORWARD, BACKWARD and SUM of nodes k .. k2 - 1, and the loss steps on the top edge."""
    peaks = []
    for k, k2 in zip(path, path[1:]):
        peaks.append(max(live[s] for s, step in enumerate(steps)
                         if (step.kind in (LOSS_FORWARD, LOSS_BACKWARD) and k2 == t.n)
                         or (step.kind not in (LOSS_FORWARD, LOSS_BACKWARD)
                             and k <= step.layer < k2)))
    return peaks


def check_edges(model: str, sp: PlanSpace, mask: int) -> tuple:
    """X1 on one mask: each edge's S + local is the most live placed bytes of the real plan over
    that edge's steps, so the max over edges is the plan's placed peak. Returns the steps."""
    t = sp.table
    path = sp.effective_path(mask)
    assert all(sp.allowed(k, k2) for k, k2 in zip(path, path[1:])), (model, mask)
    retain = retain_from(t.n, mask)
    steps = derive_steps(t, retain)
    for ip in sp.settings:
        raw = plan_numbers(t, retain, ip)
        reduced = plan_numbers(t, sp.retain_of(sp.plan(mask, ip).mask), ip)
        assert raw.ranges == reduced.ranges
        live = step_live(t, raw.ranges, len(steps), True)
        assert sp.edge_peaks(path, ip) == edge_step_peaks(t, steps, live, path), (
            model, hex(mask), ip, path)
        assert sp.decomposed_peak(path, ip) == raw.placed_peak_b
    return tuple(steps)


@pytest.mark.parametrize("model", X1_MODELS)
def test_the_segment_numbers_reproduce_every_mask(model):
    """X1 on every mask C runs."""
    sp = x1_space(model)
    by_program = {}
    for mask in admissible_masks(sp):
        by_program.setdefault(check_edges(model, sp, mask), mask)
    for program, smallest in by_program.items():
        assert sp.plan(smallest, False).mask == smallest


# X3 part 2. TC-ResNet8 keeps F and ACT 38 in 2^31 masks, too many to enumerate, so its
# optimality is checked on a seeded sample, not proven.
KWS_SAMPLE = 2000


@cache
def kws_sample() -> tuple[int, ...]:
    return tuple(sampled_masks(space("kws_tcresnet8", False), KWS_SAMPLE, seed=8))


def test_the_segment_numbers_reproduce_sampled_tcresnet8_masks():
    sp = space("kws_tcresnet8", False)
    for mask in kws_sample():
        check_edges("kws_tcresnet8", sp, mask)


def test_no_sampled_tcresnet8_plan_that_fits_beats_the_solver_at_a_frontier_budget():
    """The sample, plus every one-bit change of each frontier plan that C runs, at both ends
    of every frontier step (a point's arena up to the next larger point's minus one; the top
    step up to the largest candidate arena): the solver answers the point's plan there, some
    candidates fit, and none that fits has less (recompute cost, REFORWARD count)."""
    sp = space("kws_tcresnet8", False)
    t = sp.table
    points = solver_frontier(sp)
    near = {p.plan.mask ^ 1 << (j - 1) for p in points for j in range(1, t.n) if not sp.forced[j]}
    near = {m for m in near if not recomputes_state(t, retain_from(t.n, m))}
    plans = [sp.plan(mask, False) for mask in set(kws_sample()) | near]
    tops = [max(p.arena_b for p in plans)] + [p.budget_lo_b - 1 for p in points[:-1]]
    for point, top in zip(points, tops):
        for budget in (point.budget_lo_b, top):
            assert SOLVER.solve(sp, budget) == point.plan, budget
            fits = [(p.recompute_cost, p.refwd_steps) for p in plans if p.arena_b <= budget]
            assert fits, budget
            assert min(fits) >= (point.plan.recompute_cost, point.plan.refwd_steps), (
                budget, point.plan.to_remat_plan())


def test_a_dag_plan_space_keeps_f_and_offers_no_in_place():
    sp = space("har_residual", True)
    assert [j for j in range(sp.n + 1) if sp.forced[j]] == [3]
    assert sp.settings == (False,)
    full = (1 << sp.n) - 1
    with pytest.raises(ValueError, match=r"^RETAIN_LIST drops ACT 3, which node 6 reads \(not only "
                                         r"node 3\); keep it \(retain\[3\] = true\): on a DAG "
                                         r"every ACT read by a node other than its next node "
                                         r"stays$"):
        sp.retain_of(full & ~(1 << 2))
    with pytest.raises(ValueError, match=r"^inPlaceDx on a DAG model is not supported \(the alias "
                                         r"rules read chain positions\)$"):
        sp.plan(full, True)
    kws = space("kws_tcresnet8", True)
    assert [j for j in range(kws.n + 1) if kws.forced[j]] == [3, 8, 13, 18, 23, 28]
    assert kws.settings == (False,)


def test_no_allowed_edge_recomputes_a_tracked_batchnorm():
    """Read on the steps C derives for the edge's own plan, not on the edge filter's run."""
    sp = x1_space("bn_block")
    t = sp.table
    refused = 0
    for k in range(sp.n):
        for k2 in range(k + 1, sp.n + 1):
            retain = tuple(not k < j < k2 for j in range(sp.n + 1))
            if sp.allowed(k, k2):
                assert not recomputes_state(t, retain), (k, k2)
            elif recomputes_state(t, retain) and not any(sp.forced[k + 1:k2]):
                refused += 1
    assert refused > 0


def test_a_plan_that_recomputes_a_tracked_batchnorm_is_refused_as_c_refuses_it():
    """Node 1 of TC-ResNet8 is a tracked BatchNorm1d: dropping only ACT 2 would REFORWARD it."""
    sp = space("kws_tcresnet8", False)
    full = (1 << sp.n) - 1
    with pytest.raises(ValueError, match=r"^grammar rule 6: layer 1 updates its state in every "
                                         r"training forward \(a tracked, unfrozen BatchNorm1d\), "
                                         r"so it is never recomputed; keep ACT 2$"):
        sp.plan(full & ~(1 << 1), False)
    assert sp.plan(full, False).refwd_steps == 0
    recomputing = [p.plan for p in solver_frontier(sp) if p.plan.refwd_steps > 0]
    assert sp.plan(recomputing[0].mask, False) == recomputing[0]


def test_a_problem_with_more_than_8_open_skips_is_refused():
    message = ("layers: 9 skip buffers (ACT 1, 2, 3, 4, 5, 6, 7, 8, 9) are open at ACT 10; the "
               "planner's plan space holds at most 8")
    with pytest.raises(UnsupportedProblem, match=f"^{re.escape(message)}$"):
        PlanSpace.build(doc_problem(skip_ladder_doc(9)), 1)
    assert max(map(len, PlanSpace.build(doc_problem(skip_ladder_doc(8)), 1).open_at)) == 8


@pytest.mark.parametrize("model, allow_inplace", SETTINGS)
def test_the_peak_floor_is_the_smallest_placed_peak_of_any_plan(model, allow_inplace):
    floor = min(p.placed_peak_b for p in oracle(model, allow_inplace))
    assert peak_floor(space(model, allow_inplace)) == floor
    assert floor == PEAK_FLOOR.get((model, allow_inplace), floor)
    if model in MODELS + ("har_residual",):
        assert (model, allow_inplace) in PEAK_FLOOR


def widest(model: str) -> bool:
    """The in-place setting the model's plan space allows: none on a DAG."""
    return model in MODELS


@pytest.mark.parametrize("model", MODELS + DAG_MODELS)
def test_below_the_peak_floor_nothing_fits_and_the_floor_is_reported(model):
    ip = widest(model)
    floor = brute_floor(model, ip)
    assert SOLVER.solve(space(model, ip), floor - 1) == NothingFits(floor - 1, floor)
    assert SOLVER.solve(space(model, ip), 0) == NothingFits(0, floor)


@pytest.mark.parametrize("model", MODELS + DAG_MODELS)
def test_a_budget_equal_to_a_plans_arena_returns_that_plan(model):
    ip = widest(model)
    for p in frontier(oracle(model, ip)):
        assert SOLVER.solve(space(model, ip), p.arena_b) == p
        below = SOLVER.solve(space(model, ip), p.arena_b - 1)
        if model in MODELS:
            assert cost_of(below) > p.recompute_cost
        else:
            # One byte less loses p: what fits is later in the tie order (on two_branch, the
            # same recompute cost with one more REFORWARD), or nothing does.
            assert isinstance(below, NothingFits) or below.tie_key() > p.tie_key()


def test_one_plan_space_answers_each_budget_on_its_own():
    """The solver's peak table depends on the budget: one space serves budgets in any order."""
    plans = oracle("har", True)
    floor = min(p.placed_peak_b for p in plans)
    budgets = sorted({p.arena_b for p in plans})
    for order in (budgets, budgets[::-1]):
        shared = PlanSpace.build(load_problem(GOLDENS / "har.problem.json"), 1)
        for budget in order:
            assert same_answer(SOLVER.solve(shared, budget), best(plans, budget), budget,
                               floor), budget


@pytest.mark.parametrize("model", MODELS + DAG_MODELS)
def test_the_best_cost_never_rises_as_the_budget_grows(model):
    shared = fresh_space(model, True)
    costs = [cost_of(SOLVER.solve(shared, b))
             for b in sorted({p.arena_b for p in oracle(model, widest(model))})]
    assert costs == sorted(costs, reverse=True)
    assert costs[-1] == 0


def test_without_in_place_the_solver_returns_no_in_place_plan():
    for budget in sorted({p.arena_b for p in oracle("har", False)}):
        assert not SOLVER.solve(space("har", False), budget).in_place
