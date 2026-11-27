"""Python mirror of the framework's keyed random-number core (src/rng/RNG.c).

Keys form a tree: key_from_seed(seed) is the root and fold(parent, tag, index)
one edge (one Threefry-2x32-20 block). Every random value comes from the stream
that open_stream(key) starts, so it depends on its key's path only, never on
draw order. Backend v1 is xorshift32 on a keyed state. A stream is its
state (an int); each draw returns (new_state, value).
python/tests/test_keyed_rng.py checks every function against the C code
through a compiled harness.
"""
from __future__ import annotations

UINT32_MAX = 0xFFFFFFFF
UINT64_MAX = 0xFFFFFFFFFFFFFFFF

# The tags of the key tree's edges (fold's `tag`): RNG_TAG_<NAME> in
# src/rng/include/RNG.h, which python/tests/test_keyed_rng.py checks this table
# against. Append-only and never renumbered: a tag's value is part of the value
# contract.
TAGS = {
    "STEP": 1,
    "CALL": 2,
    "LAYER": 3,
    "FORWARD": 4,
    "BACKWARD": 5,
    "EVAL": 6,
    "OP": 7,
    "STAGE": 8,
    "KERNEL": 9,
    "OUT": 10,
    "ACC": 11,
    "CONVERT": 12,
    "DROPOUT_MASK": 13,
    "DROPOUT_BRIDGE": 14,
    "SOFTMAX_SHIFT": 15,
    "NORM_DX": 16,
    "LOSS": 17,
    "UPDATE": 18,
    "PARAM": 19,
    "SCALE": 20,
    "SHUFFLE": 21,
    "INIT": 22,
    "CL_REPLAY": 23,
    "CLASS": 24,
    "SLOT": 25,
    "SHUFFLE_EVAL": 26,
    "SPEC_AUGMENT": 27,
    "SAMPLE": 28,
}

# Threefry-2x32 rotation constants; round i uses entry i % 8.
_ROTATIONS = (13, 15, 26, 6, 17, 29, 16, 24)
# Threefry's key-schedule parity constant.
_PARITY = 0x1BD11BDA


def _word(name: str, value: int) -> int:
    """C would truncate a value outside 32 bits silently; the mirror refuses it."""
    if not 0 <= value <= UINT32_MAX:
        raise ValueError(f"{name} must be in [0, UINT32_MAX], got {value}")
    return value


def _state(state: int) -> int:
    if not 1 <= state <= UINT32_MAX:
        raise ValueError(f"a stream state is in [1, UINT32_MAX], got {state}")
    return state


def _rotl32(x: int, r: int) -> int:
    return ((x << r) | (x >> (32 - r))) & UINT32_MAX


def xorshift32_next(state: int) -> int:
    """One step of Marsaglia 32-bit XorShift with shifts (13, 17, 5).

    All XOR-shifts are masked to 32 bits because Python ints are
    arbitrary-precision; without the mask, drift appears within ~30
    iterations.
    """
    x = state
    x ^= (x << 13) & UINT32_MAX
    x ^= x >> 17
    x ^= (x << 5) & UINT32_MAX
    return x


def fold(parent: tuple[int, int], tag: int, index: int) -> tuple[int, int]:
    """One edge of the key tree, mirroring rngFold: one Threefry-2x32-20 block
    with the parent as the key and (tag, index) as the counter."""
    k0, k1 = _word("parent[0]", parent[0]), _word("parent[1]", parent[1])
    ks = (k0, k1, k0 ^ k1 ^ _PARITY)
    x0 = (_word("tag", tag) + ks[0]) & UINT32_MAX
    x1 = (_word("index", index) + ks[1]) & UINT32_MAX
    for step in range(20):
        x0 = (x0 + x1) & UINT32_MAX
        x1 = _rotl32(x1, _ROTATIONS[step % 8]) ^ x0
        if step % 4 == 3:
            injection = (step + 1) // 4
            x0 = (x0 + ks[injection % 3]) & UINT32_MAX
            x1 = (x1 + ks[(injection + 1) % 3] + injection) & UINT32_MAX
    return x0, x1


def key_from_seed(seed: int) -> tuple[int, int]:
    """The root key, mirroring rngKeyFromSeed: the fold of (low word, high word)
    under the all-zero key. Seed 0 is an ordinary seed."""
    if not 0 <= seed <= UINT64_MAX:
        raise ValueError(f"seed must be in [0, 2**64 - 1], got {seed}")
    return fold((0, 0), seed & UINT32_MAX, seed >> 32)


def open_stream(key: tuple[int, int]) -> int:
    """The v1 state, mirroring rngOpen: w[0], else w[1], else 1."""
    w0, w1 = _word("key[0]", key[0]), _word("key[1]", key[1])
    return w0 if w0 else (w1 if w1 else 1)


def next_u32(state: int) -> tuple[int, int]:
    """Mirrors rngNextU32: one xorshift32 step; the draw is the new state."""
    state = xorshift32_next(_state(state))
    return state, state


def next_unit_float(state: int) -> tuple[int, float]:
    """Mirrors rngNextUnitFloat: (x >> 8) / 2**24 is exact in a double and
    equals the C float."""
    state = xorshift32_next(_state(state))
    return state, (state >> 8) / 2**24


def next_bounded(state: int, bound: int) -> tuple[int, int]:
    """Mirrors rngNextBounded: a draw at or above UINT32_MAX - UINT32_MAX % bound
    is redrawn, the accepted draw is taken modulo bound."""
    if bound == 0:
        raise ValueError("rngNextBounded: bound is 0")
    if bound > UINT32_MAX:
        raise ValueError("rngNextBounded: bound exceeds UINT32_MAX")
    if bound < 0:
        raise ValueError(f"bound must be in [1, UINT32_MAX], got {bound}")
    reject = UINT32_MAX - (UINT32_MAX % bound)
    state = _state(state)
    while True:
        state = xorshift32_next(state)
        if state < reject:
            return state, state % bound


def keyed_shuffle(n: int, key: tuple[int, int]) -> list[int]:
    """Fisher-Yates from the identity order over the stream of `key`: from the
    last slot down, slot i swaps with next_bounded(i + 1). n < 2 draws
    nothing."""
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    order = list(range(n))
    state = open_stream(key)
    for i in range(n - 1, 0, -1):
        state, j = next_bounded(state, i + 1)
        order[i], order[j] = order[j], order[i]
    return order
