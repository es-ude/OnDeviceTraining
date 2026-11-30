"""Test-only brute force over every retain mask C runs x in-place setting: the reference the
exact solver and the frontier walk are checked against (n <= 12); a mirror of the C refusals a
planner plan can hit; and the synthetic problems the planner tests use."""
import json
import random

from odt.planner import Plan, PlanSpace, Problem, parse_problem
from odt.planner.cmodel import REFORWARD, WireTable, derive_steps


def chain_set(t: WireTable) -> set[int]:
    """F, read off the readers alone: every ACT j < n that a node other than node j reads."""
    return {j for j in range(1, t.n) if set(t.readers[j]) != {j}}


def retain_from(n: int, mask: int) -> tuple[bool, ...]:
    return (True,) + tuple(bool(mask >> (j - 1) & 1) for j in range(1, n + 1))


def recomputes_state(t: WireTable, retain) -> bool:
    """The derived steps REFORWARD a node that updates its state (C's grammar rule 6)."""
    return any(s.kind == REFORWARD and t.updates_state[s.layer] for s in derive_steps(t, retain))


def c_accepts(t: WireTable, retain, in_place: bool) -> bool:
    """rematPlanBuild's refusals that a retain plan keeping ACT n can hit: in-place dx on a DAG,
    a dropped ACT of F (requireTheChainSetKept), a REFORWARD of a stateful node (rule 6)."""
    if not t.is_chain and in_place:
        return False
    if any(not retain[j] for j in chain_set(t)):
        return False
    return not recomputes_state(t, retain)


def admissible_masks(space: PlanSpace) -> list[int]:
    """Every mask keeping F and ACT n whose derived steps C runs, ascending."""
    t = space.table
    kept = sum(1 << (j - 1) for j in chain_set(t)) | 1 << (t.n - 1)
    free = [j for j in range(1, t.n) if not kept >> (j - 1) & 1]
    masks = (kept | sum(1 << (j - 1) for i, j in enumerate(free) if pick >> i & 1)
             for pick in range(1 << len(free)))
    return sorted(m for m in masks if not recomputes_state(t, retain_from(t.n, m)))


def all_plans(space: PlanSpace) -> list[Plan]:
    masks = admissible_masks(space)
    return [space.plan(mask, ip) for ip in space.settings for mask in masks]


def best(plans: list[Plan], budget_b: int) -> Plan | None:
    return min((p for p in plans if p.arena_b <= budget_b), key=Plan.tie_key, default=None)


def frontier(plans: list[Plan]) -> list[Plan]:
    """The best plan at every distinct arena, largest budget first, repeats dropped."""
    points = []
    for budget in sorted({p.arena_b for p in plans}, reverse=True):
        p = best(plans, budget)
        if not points or p != points[-1]:
            points.append(p)
    return points


def chain_doc(input_shape: list[int], layers: list[tuple]) -> dict:
    """A problem file's content. layers: (type, outShape, frozen, cost or None)."""
    f32 = {"kind": "FLOAT32"}
    doc = {"schema_version": 0, "input": {"shape": input_shape, "dtype": f32},
           "loss": "CROSS_ENTROPY", "layers": []}
    for kind, out_shape, frozen, cost in layers:
        layer = {"type": kind, "frozen": frozen, "trackRunningStats": False,
                 "outShape": out_shape, "outputDtype": f32, "propLossDtype": f32}
        if cost is not None:
            layer["cost"] = cost
        doc["layers"].append(layer)
    return doc


RESIDUAL_INPUTS = ([0], [1], [2, 0], [3], [4], [5])


def residual_doc() -> dict:
    """x -> CONV1D -> RELU -> ADD(relu, x) -> FLATTEN -> LINEAR -> SOFTMAX, as build_problem
    writes it for providers/test_problem.py's residual model: 'inputs' is every layer's last
    key."""
    doc = chain_doc([1, 2, 8], [("CONV1D", [1, 2, 8], False, {"macPerElement": 6}),
                                ("RELU", [1, 2, 8], False, None),
                                ("ADD", [1, 2, 8], False, None),
                                ("FLATTEN", [1, 16], False, None),
                                ("LINEAR", [1, 3], False, {"macPerElement": 16}),
                                ("SOFTMAX", [1, 3], False, None)])
    for layer, inputs in zip(doc["layers"], RESIDUAL_INPUTS):
        layer["inputs"] = list(inputs)
    return doc


def dag_doc(input_shape: list[int], layers: list[tuple]) -> dict:
    """A wired problem file's content. layers: (type, outShape, inputs, cost or None) plus an
    optional set of flags, {"frozen", "tracked"}."""
    doc = chain_doc(input_shape, [(kind, shape, "frozen" in (rest or [set()])[0], cost)
                                  for kind, shape, _, cost, *rest in layers])
    for layer, (_, _, inputs, _, *rest) in zip(doc["layers"], layers):
        layer["trackRunningStats"] = "tracked" in (rest or [set()])[0]
        layer["inputs"] = list(inputs)
    return doc


C = {"macPerElement": 6}  # any multiply-accumulate count: the decomposition never reads it


def two_branch_doc() -> dict:
    """A TC-ResNet block without BatchNorm: ACT 2 feeds the main branch (conv, relu, conv) and a
    1x1 skip conv; the ADD merges the main output, ACT 5, with the skip conv's. F = {2, 5}."""
    return dag_doc([1, 2, 32], [
        ("CONV1D", [1, 3, 32], [0], C), ("RELU", [1, 3, 32], [1], None),
        ("CONV1D", [1, 5, 16], [2], C), ("RELU", [1, 5, 16], [3], None),
        ("CONV1D", [1, 7, 16], [4], C), ("CONV1D", [1, 7, 16], [2], C),
        ("ADD", [1, 7, 16], [5, 6], None), ("RELU", [1, 7, 16], [7], None),
        ("FLATTEN", [1, 112], [8], None), ("LINEAR", [1, 4], [9], {"macPerElement": 112}),
        ("SOFTMAX", [1, 4], [10], None)])


def overlap_doc() -> dict:
    """ACT 1 has three readers: a RELU, an ADD (which ACCs into the GRAD the conv opened) and a
    strided conv (the RELU's dx is a PART). F = {1, 4}."""
    return dag_doc([1, 3, 16], [
        ("CONV1D", [1, 4, 16], [0], C), ("RELU", [1, 4, 16], [1], None),
        ("ADD", [1, 4, 16], [2, 1], None), ("MAXPOOL1D", [1, 4, 8], [3], {"kernel": 2}),
        ("CONV1D", [1, 4, 8], [1], C), ("ADD", [1, 4, 8], [4, 5], None),
        ("FLATTEN", [1, 32], [6], None), ("LINEAR", [1, 3], [7], {"macPerElement": 32}),
        ("SOFTMAX", [1, 3], [8], None)])


def frozen_prefix_dag_doc() -> dict:
    """A frozen conv and a pool before the block, and a frozen skip conv: nodes 0, 1 and 4 run
    no backward. F = {2, 4}."""
    return dag_doc([1, 2, 16], [
        ("CONV1D", [1, 3, 16], [0], C, {"frozen"}), ("MAXPOOL1D", [1, 3, 8], [1], {"kernel": 2}),
        ("CONV1D", [1, 5, 8], [2], C), ("RELU", [1, 5, 8], [3], None),
        ("CONV1D", [1, 5, 8], [2], C, {"frozen"}), ("ADD", [1, 5, 8], [4, 5], None),
        ("RELU", [1, 5, 8], [6], None), ("FLATTEN", [1, 40], [7], None),
        ("LINEAR", [1, 6], [8], {"macPerElement": 40}), ("SOFTMAX", [1, 6], [9], None)])


def meta_skip_doc() -> dict:
    """The skip ACT 2 is read by an AVGPOOL1D of kernel 1 and by the ADD, neither of whose
    backward reads it: it lives until the merge's forward or REFORWARD. F = {2}."""
    return dag_doc([1, 2, 16], [
        ("CONV1D", [1, 4, 16], [0], C), ("RELU", [1, 4, 16], [1], None),
        ("AVGPOOL1D", [1, 4, 16], [2], {"kernel": 1}), ("CONV1D", [1, 7, 16], [3], C),
        ("RELU", [1, 7, 16], [4], None), ("CONV1D", [1, 4, 16], [5], C),
        ("ADD", [1, 4, 16], [6, 2], None), ("RELU", [1, 4, 16], [7], None),
        ("FLATTEN", [1, 64], [8], None), ("LINEAR", [1, 5], [9], {"macPerElement": 64}),
        ("SOFTMAX", [1, 5], [10], None)])


def bn_block_doc() -> dict:
    """A two-branch block with a tracked BatchNorm1d after every conv. F = {3, 6}; the BN
    outputs 2, 5 and 8 may drop only where no REFORWARD runs their BN."""
    return dag_doc([1, 2, 16], [
        ("CONV1D", [1, 4, 16], [0], C), ("BATCHNORM1D", [1, 4, 16], [1], None, {"tracked"}),
        ("RELU", [1, 4, 16], [2], None), ("CONV1D", [1, 6, 16], [3], C),
        ("BATCHNORM1D", [1, 6, 16], [4], None, {"tracked"}), ("RELU", [1, 6, 16], [5], None),
        ("CONV1D", [1, 6, 16], [3], C), ("BATCHNORM1D", [1, 6, 16], [7], None, {"tracked"}),
        ("ADD", [1, 6, 16], [6, 8], None), ("RELU", [1, 6, 16], [9], None),
        ("FLATTEN", [1, 96], [10], None), ("LINEAR", [1, 3], [11], {"macPerElement": 96}),
        ("SOFTMAX", [1, 3], [12], None)])


def skip_ladder_doc(count: int) -> dict:
    """ACT 1 .. count each feed the next layer and one of `count` nested ADDs, so all of them
    are open across ACT count + 1."""
    width = [1, 4]
    layers = [("LINEAR", width, [0], {"macPerElement": 4})]
    layers += [("RELU", width, [j], None) for j in range(1, count + 1)]
    layers += [("ADD", width, [count + 1 + i, count - i], None) for i in range(count)]
    return dag_doc(width, layers + [("LINEAR", [1, 2], [2 * count + 1], {"macPerElement": 4}),
                                    ("SOFTMAX", [1, 2], [2 * count + 2], None)])


DAG_DOCS = {"two_branch": two_branch_doc, "overlap": overlap_doc,
            "frozen_prefix_dag": frozen_prefix_dag_doc, "meta_skip": meta_skip_doc,
            "bn_block": bn_block_doc}


def doc_problem(doc: dict) -> Problem:
    return parse_problem(json.dumps(doc).encode())


def chain_problem(input_shape: list[int], layers: list[tuple]) -> Problem:
    """A problem through the loader."""
    return parse_problem(json.dumps(chain_doc(input_shape, layers)).encode())


def random_chain_spec(seed: int, n: int) -> tuple[list[int], list[tuple]]:
    """The (input_shape, layers) of n layers ending in SOFTMAX: conv/relu/pool blocks, maybe a
    flatten into linear/relu.
    Up to two layers with parameters at the front are frozen (no backward reads their ACT),
    pools and flattens leave ACTs no backward reads, and one layer with parameters trains."""
    rng = random.Random(seed)
    input_shape = [1, rng.randint(1, 6), rng.choice((16, 32, 64))]
    shape, frozen_left, layers = input_shape, rng.randint(0, 2), []
    while len(layers) < n - 1:
        kind = rng.choice(("CONV1D", "CONV1D", "RELU", "RELU", "MAXPOOL1D", "AVGPOOL1D",
                           "FLATTEN") if len(shape) == 3 else ("LINEAR", "RELU"))
        if not layers:
            kind = "CONV1D"
        cost = None
        if kind == "CONV1D":
            cost, shape = {"macPerElement": shape[1] * rng.choice((1, 3, 5))}, [
                1, rng.randint(1, 12), shape[2]]
        elif kind in ("MAXPOOL1D", "AVGPOOL1D"):
            if shape[2] < 2:
                continue
            cost, shape = {"kernel": 2}, [1, shape[1], shape[2] // 2]
        elif kind == "FLATTEN":
            shape = [1, shape[1] * shape[2]]
        elif kind == "LINEAR":
            cost, shape = {"macPerElement": shape[1]}, [1, rng.randint(2, 48)]
        frozen = kind in ("CONV1D", "LINEAR") and frozen_left > 0
        frozen_left -= frozen
        layers.append((kind, list(shape), frozen, cost))
    trains = [j for j, layer in enumerate(layers) if layer[0] in ("CONV1D", "LINEAR")]
    if all(layers[j][2] for j in trains):
        kind, out_shape, _, cost = layers[trains[-1]]
        layers[trains[-1]] = (kind, out_shape, False, cost)
    layers.append(("SOFTMAX", list(shape), False, None))
    return input_shape, layers


def random_chain(seed: int, n: int) -> Problem:
    """The problem random_chain_spec describes."""
    return chain_problem(*random_chain_spec(seed, n))
