"""The retain-list plan space of one (problem, m): every mask C runs, with and without in-place
dx (in-place only on a chain), and the per-edge numbers the exact solver searches with.

Rule F. On a DAG every plan keeps F, the ACTs j < n that a node other than node j reads: C
refuses a retain list that drops one, and under it C's recompute stays an index run, a dropped
ACT rebuilt from the nearest kept ACT below it, as on a chain. C also never recomputes a node
that updates its state (a tracked BatchNorm1d), so no plan's recompute runs through one.

An edge (k, k2] is the run of dropped ACTs between two consecutive kept ACTs k < k2 of a plan
(ACT 0, the input, counts as kept; ACT n is always kept). C recomputes an edge once, from ACT
k up to its highest ACT a backward reads, so recompute cost and REFORWARD count add up over
edges (`seg`). A kept ACT outside F that no backward reads and that roots no recompute changes
no step: masks that differ only in such ACTs are one plan, named by the mask with those bits 0
(`effective_path`). Every ACT of F is on the path, so no edge holds one inside.

The peak. Every step of edge (k, k2] has live placed bytes S + local(k, k2, ip, bits):
- S: the ACTs below k that live through every step of every higher edge. That is each kept
  ACT on the path outside F (a backward of its edge reads it, or it roots the recompute), and
  each ACT f of F that no node at or above k reads but a backward-phase step below k does.
- The open set O(k): the ACTs f of F below k that a node at or above k reads. Each carries
  bit_f, "a backward-phase step below k reads f". With that bit, whether f lives at a step of
  the edge depends on the edge alone, so local holds f's bytes per step. The backward runs
  top-down, so no step of a higher edge sees the edge's own wires.
"""
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from odt.planner.accept import UnsupportedProblem
from odt.planner.cmodel import (FORWARD, LOSS_BACKWARD, LOSS_FORWARD, READ, WireTable,
                                derive_steps, place_portfolio, placed, plan_numbers, scan_ranges,
                                wire_table)
from odt.planner.plan import Plan
from odt.planner.schema import Problem

MAX_OPEN = 8  # the solver's states per kept ACT grow as 2^(open ACTs of F)


def _recomputed_stateful(seg: Mapping, updates_state, k: int, k2: int) -> int | None:
    """The lowest layer that updates its state among those edge (k, k2] recomputes, else None:
    C never recomputes such a layer."""
    _, refwd, _ = seg[(k, k2)]
    return next((r for r in range(k, k + refwd) if updates_state[r]), None)


def _edge_allowed(forced, needed, seg: Mapping, updates_state, k: int, k2: int) -> bool:
    """k -> k2 can be an edge of an effective path C runs."""
    recomputes = seg[(k, k2)][2]
    return (not any(forced[k + 1:k2]) and (k == 0 or needed[k] or forced[k] or recomputes)
            and _recomputed_stateful(seg, updates_state, k, k2) is None)


@dataclass(frozen=True)
class PlanSpace:
    problem: Problem
    m: int
    table: WireTable
    settings: tuple[bool, ...]  # the in-place dx settings the solver may choose
    forced: tuple[bool, ...]  # ACT j is in F: every plan keeps it
    needed: tuple[bool, ...]  # ACT j is read by a backward step
    act_placed: tuple[int, ...]  # placed bytes of ACT j; 0 for ACT 0, which has no range
    open_at: tuple[tuple[int, ...], ...]  # O(k), ascending; a state's bits align with it
    seg: Mapping  # (k, k2) -> (recompute cost, REFORWARD count, has a recompute)
    # (k, k2) with no ACT of F inside -> the ACTs of F that a BACKWARD reading its input or a
    # REFORWARD of the edge reads
    edge_reads: Mapping
    out_edges: Mapping  # (k, in_place) -> ((k2, cost, REFORWARDs), ...) of allowed k2
    _memo: dict = field(default_factory=dict, compare=False, repr=False)

    @classmethod
    def build(cls, problem: Problem, m: int, allow_inplace: bool = True) -> "PlanSpace":
        """Raises UnsupportedProblem before any work for input without a C reference run, and
        for a DAG with more than MAX_OPEN ACTs of F open at one ACT."""
        t = wire_table(problem, m)
        n = t.n
        forced = tuple(1 <= j < n and t.readers[j] != (j,) for j in range(n + 1))
        open_at = tuple(tuple(f for f in range(1, k) if forced[f] and k <= max(t.readers[f]))
                        for k in range(n + 1))
        for k, live in enumerate(open_at):
            if len(live) > MAX_OPEN:
                raise UnsupportedProblem(
                    f"layers: {len(live)} skip buffers (ACT {', '.join(map(str, live))}) are open "
                    f"at ACT {k}; the planner's plan space holds at most {MAX_OPEN}")
        # readers[n] is the loss, which has no BACKWARD step
        needed = tuple(any(r < n and t.runs_backward[r] and t.reads_input[r]
                           for r in t.readers[j]) for j in range(n + 1))
        settings = (False, True) if allow_inplace and t.is_chain else (False,)
        seg, edge_reads, out_edges = {}, {}, {}
        for k in range(n):
            top_need = None
            for k2 in range(k + 1, n + 1):
                if k2 - 1 > k and needed[k2 - 1]:
                    top_need = k2 - 1
                seg[(k, k2)] = ((0, 0, False) if top_need is None else
                                (sum(t.layer_cost[k:top_need]), top_need - k, True))
                if any(forced[k + 1:k2]):
                    continue
                readers = {r for r in range(k, k2) if t.runs_backward[r] and t.reads_input[r]}
                readers.update(range(k, k + seg[(k, k2)][1]))
                edge_reads[(k, k2)] = frozenset(b for r in readers for b in t.inputs[r]
                                                if forced[b])
            for ip in settings:
                out_edges[(k, ip)] = tuple(
                    (k2,) + seg[(k, k2)][:2] for k2 in range(k + 1, n + 1)
                    if _edge_allowed(forced, needed, seg, t.updates_state, k, k2))
        acts = (0,) + tuple(placed(t.wires[j].bytes) for j in range(1, n + 1))
        return cls(problem, m, t, settings, forced, needed, acts, open_at,
                   MappingProxyType(seg), MappingProxyType(edge_reads),
                   MappingProxyType(out_edges))

    @property
    def n(self) -> int:
        return self.table.n

    def allowed(self, k: int, k2: int) -> bool:
        """k -> k2 can be an edge of an effective path C runs."""
        return _edge_allowed(self.forced, self.needed, self.seg, self.table.updates_state, k, k2)

    def retain_of(self, mask: int) -> tuple[bool, ...]:
        """The one check of rule F on the Python side, in C's words."""
        if mask >> (self.n - 1) != 1:
            raise ValueError(f"mask {mask:#x}: a retain mask of {self.n} layers keeps ACT "
                             f"{self.n} (bit {self.n - 1}) and no higher bit")
        retain = (True,) + tuple(bool(mask >> (j - 1) & 1) for j in range(1, self.n + 1))
        for j in range(1, self.n):
            if self.forced[j] and not retain[j]:
                other = min(r for r in self.table.readers[j] if r != j)
                raise ValueError(f"RETAIN_LIST drops ACT {j}, which node {other} reads (not "
                                 f"only node {j}); keep it (retain[{j}] = true): on a DAG every "
                                 f"ACT read by a node other than its next node stays")
        return retain

    def effective_path(self, mask: int) -> tuple[int, ...]:
        """0, then the kept ACTs that change a step (every ACT of F among them), then n."""
        retain = self.retain_of(mask)
        path = [self.n]
        for j in range(self.n - 1, 0, -1):
            if retain[j] and (self.forced[j] or self.allowed(j, path[0])):
                path.insert(0, j)
        return (0, *path)

    def local(self, k: int, k2: int, in_place: bool, bits: tuple[bool, ...]) -> int:
        """Max over the edge's steps of its own live placed bytes plus those of the open ACTs
        that live there. Its own: the step's bytes on the plan that drops only the ACTs inside
        the edge, without the ACT wires below k."""
        key = ("local", k, k2, in_place, bits)
        if key not in self._memo:
            sizes = [self.act_placed[f] for f in self.open_at[k]]
            self._memo[key] = max(own + sum(size for size, bit, base in zip(sizes, bits, lives)
                                            if bit or base)
                                  for own, lives in self._edge_profile(k, k2, in_place))
        return self._memo[key]

    def _edge_profile(self, k: int, k2: int, in_place: bool) -> list[tuple[int, tuple]]:
        """Per step of the edge: its own live bytes, and per open ACT f whether f lives there
        when no backward-phase step below k reads it."""
        key = ("profile", k, k2, in_place)
        if key in self._memo:
            return self._memo[key]
        t, n = self.table, self.n
        steps = derive_steps(t, tuple(not k < j < k2 for j in range(n + 1)))
        own = [0] * len(steps)
        for r in scan_ranges(t, steps, in_place):
            if r.wire >= k:  # ACT j is wire j; GRAD and PART wires come after ACT n
                size = placed(t.wires[r.wire].bytes)
                for s in range(r.begin, r.end + 1):
                    own[s] += size
        edge = [s for s, step in enumerate(steps)
                if (step.kind in (LOSS_FORWARD, LOSS_BACKWARD) and k2 == n)
                or (step.kind not in (LOSS_FORWARD, LOSS_BACKWARD) and k <= step.layer < k2)]
        reads = self.edge_reads[(k, k2)]
        profile = []
        for i, s in enumerate(edge):
            step, lives = steps[s], []
            for f in self.open_at[k]:
                if step.kind == FORWARD:
                    lives.append(step.layer <= max(t.readers[f]) or f in reads)
                elif step.kind == LOSS_FORWARD:
                    lives.append(f in reads)
                else:
                    lives.append(any(op.wire == f and op.mode == READ
                                     for later in edge[i:] for op in steps[later].reads))
            profile.append((own[s], tuple(lives)))
        self._memo[key] = profile
        return profile

    def _transition(self, k: int, k2: int, in_place: bool, bits: tuple[bool, ...]):
        """(local, bytes added to S, the bits at k2) of edge (k, k2] entered with `bits`."""
        key = ("transition", k, k2, in_place, bits)
        if key not in self._memo:
            reads = self.edge_reads[(k, k2)]
            carried = dict(zip(self.open_at[k], bits))
            added = 0
            if self.forced[k]:
                carried[k] = False
            else:
                added += self.act_placed[k]
            for f, bit in list(carried.items()):
                carried[f] = bit or f in reads
                if max(self.table.readers[f]) < k2 and carried.pop(f):
                    added += self.act_placed[f]
            self._memo[key] = (self.local(k, k2, in_place, bits), added,
                               tuple(carried[f] for f in self.open_at[k2]))
        return self._memo[key]

    def transitions(self, k: int, in_place: bool, bits: tuple[bool, ...]) -> tuple:
        """((k2, cost, REFORWARDs, local, bytes added to S, bits at k2), ...) of every allowed
        edge out of k entered with `bits`: the solver's inner loop, one lookup per state."""
        key = ("out", k, in_place, bits)
        if key not in self._memo:
            self._memo[key] = tuple((k2, cost, refwd) + self._transition(k, k2, in_place, bits)
                                    for k2, cost, refwd in self.out_edges[(k, in_place)])
        return self._memo[key]

    def advance(self, k: int, k2: int, in_place: bool, live_below: int,
                bits: tuple[bool, ...]) -> tuple[int, int, tuple[bool, ...]]:
        """Edge (k, k2] entered with S = live_below and `bits` (aligned with open_at[k]): its
        placed peak, S at k2 and the bits at k2."""
        local, added, bits2 = self._transition(k, k2, in_place, bits)
        return live_below + local, live_below + added, bits2

    def edge_peaks(self, path: tuple[int, ...], in_place: bool) -> list[int]:
        """The placed peak of each edge of an effective path, from the edge numbers alone."""
        peaks, live_below, bits = [], 0, ()
        for k, k2 in zip(path, path[1:]):
            peak, live_below, bits = self.advance(k, k2, in_place, live_below, bits)
            peaks.append(peak)
        return peaks

    def decomposed_peak(self, path: tuple[int, ...], in_place: bool) -> int:
        """The placed peak of an effective path from the edge numbers alone."""
        return max(self.edge_peaks(path, in_place))

    def plan(self, mask: int, in_place: bool) -> Plan:
        """The plan of a mask C runs, as C would run and place it. Raises ValueError in C's
        words where C's plan build exits: a mask that drops ACT n or an ACT of F, one whose
        recompute would run a layer that updates its state, and in-place dx on a DAG."""
        if in_place and not self.table.is_chain:
            raise ValueError("inPlaceDx on a DAG model is not supported (the alias rules read "
                             "chain positions)")
        retain = self.retain_of(mask)
        kept = [j for j in range(self.n + 1) if retain[j]]
        # the backward runs top-down: C names the first such REFORWARD it meets
        for k, k2 in reversed(list(zip(kept, kept[1:]))):
            layer = _recomputed_stateful(self.seg, self.table.updates_state, k, k2)
            if layer is not None:
                raise ValueError(f"grammar rule 6: layer {layer} updates its state in every "
                                 f"training forward (a tracked, unfrozen BatchNorm1d), so it is "
                                 f"never recomputed; keep ACT {layer + 1}")
        numbers = plan_numbers(self.table, retain, in_place)
        canonical = sum(1 << (j - 1) for j in self.effective_path(mask)[1:])
        return Plan(n=self.n, mask=canonical, in_place=in_place,
                    arena_b=place_portfolio(self.table, numbers.ranges).bytes,
                    wires_peak_b=numbers.wires_peak_b, placed_peak_b=numbers.placed_peak_b,
                    recompute_cost=numbers.recompute_cost, refwd_steps=numbers.refwd_steps,
                    forward_cost=numbers.forward_cost, steps=numbers.steps)
