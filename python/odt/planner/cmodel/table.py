"""The wire table and the per-layer rules, as C builds them (RematWireTable.c, RematDerive.c,
RematPlan.c, Model.c, Layer.c, LayerConfigAccess.c, OpTable.c). Changing one of those C rules
means changing it here too: the parity tests compare every number against C output."""
import math
from dataclasses import dataclass

from odt.planner.accept import SIZE_MAX, UnsupportedProblem, require_supported
from odt.planner.schema import LayerSpec, Problem

ALIGN = 8  # ODT_WIRE_ALIGN: every placed buffer is rounded up to it
# The accepted types that have parameters (layerParameters). A BatchNorm1d has them only when
# affine; the problem dump refuses one that is not, so every accepted BATCHNORM1D has them.
PARAM_TYPES = ("LINEAR", "CONV1D", "BATCHNORM1D")
READS_INPUT = {"LINEAR": None, "CONV1D": None, "RELU": True, "SOFTMAX": True,
               "BATCHNORM1D": True, "MAXPOOL1D": False, "AVGPOOL1D": False,
               "ADAPTIVE_AVGPOOL1D": False, "FLATTEN": False, "DROPOUT": False,
               "ADD": False}  # opFunctions[].readsInputs; None: unless frozen
ACCUMULATES_DX = ("ADD",)  # opFunctions[].accumulatesDx: a later contribution ACCs into the GRAD
DX_COPIES_DY = ("RELU", "RELU6", "DROPOUT", "FLATTEN")  # opFunctions[].dxCopiesDy
FLOAT32_BYTES = 4
NONE = 0xFFFF  # REMAT_NONE: the wire of a dx nothing receives
WRITE = "WRITE"
ACC = "ACC"  # the write adds into a GRAD an earlier contribution opened
READ = "READ"


@dataclass(frozen=True)
class Wire:
    # "ACT", "GRAD" or "PART": a later contribution to d loss / d ACT index, which a SUM step
    # adds into the GRAD the first contribution opened
    kind: str
    index: int  # ACT j: buffer j (ACT n: the model output); GRAD/PART b: d loss / d ACT b
    bytes: int
    dtype: str


@dataclass(frozen=True)
class WireTable:
    n: int
    deepest: int  # the first layer with parameters that trains; n when none does
    top: int  # the last layer the backward runs: n - 2 under cross entropy
    has_backward: bool
    wires: tuple[Wire, ...]
    layer_types: tuple[str, ...]
    reads_input: tuple[bool, ...]  # BACKWARD(l) reads its input buffers
    layer_cost: tuple[int, ...]  # the forward's multiply-accumulate count
    # Node j's input buffers; entry n is the loss, which reads ACT n (C's loss slices sit at
    # node n too). A chain has inputs[j] == (j,) throughout.
    inputs: tuple[tuple[int, ...], ...] = ()
    readers: tuple[tuple[int, ...], ...] = ()  # buffer b: the distinct nodes reading it, ascending
    needs_grad: tuple[bool, ...] = ()  # [n + 1] modelGradFlags: d loss / d ACT b is computed
    runs_backward: tuple[bool, ...] = ()  # [n] modelGradFlags: BACKWARD(j) runs
    grad_of: tuple[int, ...] = ()  # [n + 1] gradIdOf: buffer b's GRAD wire, or NONE
    dx: tuple[tuple[tuple[int, str], ...], ...] = ()  # [n][slot] (wire, WRITE/ACC/READ)
    updates_state: tuple[bool, ...] = ()  # [n] layerForwardUpdatesState: never recompute it
    is_chain: bool = True

    def grad_id(self, l: int) -> int:
        return self.grad_of[l]


def placed(nbytes: int) -> int:
    return (nbytes + ALIGN - 1) // ALIGN * ALIGN


def backward_reads_input(layer: LayerSpec) -> bool:
    reads = READS_INPUT[layer.type]
    return not layer.frozen if reads is None else reads


def forward_cost(layer: LayerSpec, in_elements: int, out_elements: int) -> int:
    """C's layerForwardCost: the switch is on the layer type, not on which operand is set."""
    t = layer.type
    if t in ("LINEAR", "CONV1D"):
        return out_elements * layer.mac_per_element
    if t == "CONV1D_TRANSPOSED":
        return in_elements * layer.mac_per_element
    if t in ("MAXPOOL1D", "AVGPOOL1D"):
        return out_elements * layer.kernel
    if t == "ADAPTIVE_AVGPOOL1D":
        return in_elements
    return 0 if t == "FLATTEN" else out_elements


def grad_flags(layers, inputs, cross_entropy: bool) -> tuple[tuple[bool, ...], tuple[bool, ...]]:
    """C's modelGradFlags: (needs_grad [n + 1], runs_backward [n])."""
    needs_grad = [False]
    for j, layer in enumerate(layers):
        trains = layer.type in PARAM_TYPES and not layer.frozen
        needs_grad.append(trains or any(needs_grad[b] for b in inputs[j]))
    runs_backward = needs_grad[1:]
    if cross_entropy:
        runs_backward[-1] = False
    return tuple(needs_grad), tuple(runs_backward)


def grad_wires(layers, inputs, needs_grad, runs_backward, has_backward: bool):
    """C's rematDeriveGradWires: the GRAD and PART wires in id order from n + 1, as
    (kind, buffer, writer node or None for the seed, inherits from wire id or None), and the
    dx slots. Node by node, descending, slot by slot: a slot whose buffer already has a GRAD
    opened by an earlier contribution ACCs into it when the node accumulates its dx, and
    writes a new PART otherwise."""
    n = len(layers)
    facts = [("GRAD", n, None, None)] if has_backward else []
    opened: dict[int, int] = {}  # buffer -> the wire its first contribution wrote
    dx = [()] * n
    for j in range(n - 1, -1, -1):
        if not runs_backward[j]:
            dx[j] = tuple((NONE, READ) for _ in inputs[j])
            continue
        dy = opened.get(j + 1, n + 1)
        slots = []
        for b in inputs[j]:
            if not needs_grad[b]:
                slots.append((NONE, WRITE))
            elif b in opened and layers[j].type in ACCUMULATES_DX:
                slots.append((opened[b], ACC))
            else:
                wire = n + 1 + len(facts)
                facts.append(("PART" if b in opened else "GRAD", b, j,
                              dy if layers[j].type in DX_COPIES_DY else None))
                opened.setdefault(b, wire)
                slots.append((wire, WRITE))
        dx[j] = tuple(slots)
    return facts, tuple(dx)


def wire_table(problem: Problem, m: int) -> WireTable:
    """Raises UnsupportedProblem for anything without a C reference run."""
    require_supported(problem, m)
    layers = problem.layers
    n = len(layers)
    inputs = tuple(layer.inputs or (j,) for j, layer in enumerate(layers)) + ((n,),)
    readers = tuple(tuple(sorted({j for j, ids in enumerate(inputs) if b in ids}))
                    for b in range(n + 1))
    shapes = [problem.input.shape] + [layer.out_shape for layer in layers]
    elements = [m * math.prod(shape[1:]) for shape in shapes]
    act_dtype = [problem.input.dtype.kind] + [layer.output_dtype.kind for layer in layers]
    deepest = next((j for j, layer in enumerate(layers)
                    if layer.type in PARAM_TYPES and not layer.frozen), n)
    cross_entropy = problem.loss == "CROSS_ENTROPY"
    top = n - 1 - (1 if cross_entropy else 0)
    needs_grad, runs_backward = grad_flags(layers, inputs, cross_entropy)
    has_backward = needs_grad[n - 1 if cross_entropy else n]
    wires = [Wire("ACT", j, elements[j] * FLOAT32_BYTES, act_dtype[j]) for j in range(n + 1)]
    for w in wires:  # C's elementsOf, then wireBytes, per ACT wire, ACT 0 included
        for size, unit in ((elements[w.index], "elements"), (w.bytes, "B")):
            if size > SIZE_MAX:
                raise UnsupportedProblem(
                    f"wire ACT {w.index}: {size} {unit} has no C reference run; the planner "
                    f"accepts a wire of at most {SIZE_MAX} {unit}, as C's wire table does")
    facts, dx = grad_wires(layers, inputs, needs_grad, runs_backward, has_backward)
    for kind, b, writer, inherit in facts:  # a dy wire comes before every dx that inherits it
        if writer is None:  # the seed inherits ACT n
            dtype = wires[n].dtype
        elif inherit is not None:
            dtype = wires[inherit].dtype
        else:
            dtype = layers[writer].prop_loss_dtype.kind
        wires.append(Wire(kind, b, elements[b] * FLOAT32_BYTES, dtype))
    grad_of = [NONE] * (n + 1)
    for w in range(n + 1, len(wires)):
        if wires[w].kind == "GRAD":
            grad_of[wires[w].index] = w
    if cross_entropy and has_backward:
        grad_of[n - 1] = grad_of[n]  # the seed is the Softmax input's gradient
    total = 0
    for w in wires[1:]:  # C's id order: ACT 1 .. ACT n, then the GRAD and PART wires
        total += w.bytes
        if total > SIZE_MAX:
            raise UnsupportedProblem(
                f"wires: more than {SIZE_MAX} B in total (passed at wire {w.kind} {w.index}) has "
                f"no C reference run; the planner accepts wires that total at most {SIZE_MAX} B, "
                "as C's wire table does")
    costs = tuple(forward_cost(layer, elements[inputs[j][0]], elements[j + 1])
                  for j, layer in enumerate(layers))
    cost_total = 0
    for j, cost in enumerate(costs):  # every C plan build: layerForwardCost, then the sum
        if cost > SIZE_MAX:
            raise UnsupportedProblem(
                f"layers[{j}].cost: a forward cost of {cost} has no C reference run; the "
                f"planner accepts a layer forward cost of at most {SIZE_MAX}, as C's "
                "layerForwardCost does")
        cost_total += cost
        if cost_total > SIZE_MAX:
            raise UnsupportedProblem(
                f"layers: more than {SIZE_MAX} forward cost in total (passed at layers[{j}]) "
                f"has no C reference run; the planner accepts layers whose forward costs total "
                f"at most {SIZE_MAX}, as C's plan build does")
    return WireTable(n, deepest, top, has_backward, tuple(wires),
                     tuple(layer.type for layer in layers),
                     tuple(backward_reads_input(layer) for layer in layers), costs,
                     inputs, readers, needs_grad, runs_backward, tuple(grad_of), dx,
                     tuple(layer.type == "BATCHNORM1D" and layer.track_running_stats
                           and not layer.frozen for layer in layers),
                     all(layer.inputs is None for layer in layers))
