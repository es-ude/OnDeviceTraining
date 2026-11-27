"""SpecAugment as a precomputed mask stream, shared by a C trainer and its PyTorch twin.

Python draws every training sample's masks once per (seed, epoch, sample id) and writes them to
one .npy per seed; the C trainer (examples/_shared/spec_augment.{h,c}) and the twin
(apply_masks) read the same file, so both mask the same sample identically. A mask follows its
sample id through the keyed shuffle, never its position in the epoch.

File: dtype '<i4', shape [epochs, n, 8]; row (t0, tw, t1, tw1, f0, fw, f1, fw1) holds the first
index and the width of the two time stripes (frames, the T axis of a [F, T] MFCC sample) and of
the two frequency stripes (MFCC coefficients, the F axis). A stripe sets [start, start + width)
of its axis to 0. int32 because npyReadHeader reads only 4-byte dtypes; 320 epochs of the 36,923
data-A training samples take 378 MB per seed.

What the reference does (kws_streaming/layers/spectrogram_augment.py of
github.com/ARM-software/keyword-transformer at 237e4097, flags of its train.sh:
time_masks_number 2, time_mask_max_size 25, frequency_masks_number 2,
frequency_mask_max_size 7), and what this stream keeps:
- It masks after the MFCC (DCT) and the normalizer, on [batch, time, dct]: time masks on the
  frames, frequency masks on the 40 MFCC coefficients. Kept.
- Time masks first, then frequency masks; per mask the width is drawn first,
  tf.random.uniform([], 0, max_size), which excludes the upper bound: widths 0..24 frames and
  0..6 coefficients. Kept (TIME_MASK_MAX, FREQ_MASK_MAX are the exclusive bounds).
- Then mask_start = tf.random.uniform([], 0, dim - width), and the mask is
  concat(ones[dim - mask_start - width], zeros[width], ones[mask_start]): mask_start counts from
  the axis end, so a stripe begins at dim - mask_start - width, in [1, dim - width]. Kept; the
  row stores that first index, so the appliers need no arithmetic.
- The fill is a multiplication by the 0/1 mask, so a negative value becomes -0.0. Here a stripe
  is written as +0.0 on both sides (equal in value, simpler to match bit for bit).
- Its draws have shape [], so one mask set serves a whole batch. Here every sample draws its
  own (per (epoch, sample id), the stream's design), the usual SpecAugment.

Randomness: the keyed core of keyed_rng.py, key path
key_from_seed(seed) -- SPEC_AUGMENT(epoch) -- SAMPLE(sample id), one stream per sample drawing
width, start for time mask 0, time mask 1, frequency mask 0, frequency mask 1. mask_row_scalar is
that definition on the scalar mirror; mask_rows computes the same rows over numpy arrays (one
seed's file is about 94M draws, out of reach for the scalar mirror).

    write_mask_stream(seed, epochs, n, T, F, out)   the file of one seed
    apply_masks(x, row)                             a masked copy of a torch [..., F, T] sample
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from examples._shared.keyed_rng import (
    TAGS,
    UINT32_MAX,
    fold,
    key_from_seed,
    next_bounded,
    open_stream,
)

TIME_MASKS = 2
FREQ_MASKS = 2
TIME_MASK_MAX = 25  # exclusive: widths 0..24 frames
FREQ_MASK_MAX = 7  # exclusive: widths 0..6 coefficients
ROW = 2 * (TIME_MASKS + FREQ_MASKS)

_ROTATIONS = (13, 15, 26, 6, 17, 29, 16, 24)
_PARITY = 0x1BD11BDA


def _check_dims(T: int, F: int) -> None:
    """The reference's own rule: a mask may not be wider than its axis."""
    if T < TIME_MASK_MAX or F < FREQ_MASK_MAX:
        raise ValueError(f"a [F={F}, T={T}] sample is smaller than the mask maxima "
                         f"(T >= {TIME_MASK_MAX}, F >= {FREQ_MASK_MAX})")


def _axes(T: int, F: int) -> tuple[tuple[int, int], ...]:
    return (T, TIME_MASK_MAX), (T, TIME_MASK_MAX), (F, FREQ_MASK_MAX), (F, FREQ_MASK_MAX)


def mask_row_scalar(seed: int, epoch: int, sample_id: int, T: int, F: int) -> tuple[int, ...]:
    """The row of one sample on the scalar keyed_rng mirror: the definition mask_rows must
    equal. Use it to check, not to write a file."""
    _check_dims(T, F)
    key = fold(fold(key_from_seed(seed), TAGS["SPEC_AUGMENT"], epoch), TAGS["SAMPLE"], sample_id)
    state = open_stream(key)
    row: list[int] = []
    for dim, max_width in _axes(T, F):
        state, width = next_bounded(state, max_width)
        state, from_end = next_bounded(state, dim - width)
        row += [dim - from_end - width, width]
    return tuple(row)


def _rotl32(x: np.ndarray, r: int) -> np.ndarray:
    return (x << np.uint32(r)) | (x >> np.uint32(32 - r))


def _fold_vec(parent: tuple[int, int], tag: int,
              index: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """keyed_rng.fold of one parent and tag over an array of indices (uint32 arithmetic wraps
    like C's)."""
    k0, k1 = np.uint32(parent[0]), np.uint32(parent[1])
    ks = (k0, k1, np.uint32(parent[0] ^ parent[1] ^ _PARITY))
    x0 = np.full(index.shape, (tag + parent[0]) & UINT32_MAX, dtype=np.uint32)
    x1 = index.astype(np.uint32) + ks[1]
    for step in range(20):
        x0 = x0 + x1
        x1 = _rotl32(x1, _ROTATIONS[step % 8]) ^ x0
        if step % 4 == 3:
            injection = (step + 1) // 4
            x0 = x0 + ks[injection % 3]
            x1 = x1 + np.uint32((int(ks[(injection + 1) % 3]) + injection) & UINT32_MAX)
    return x0, x1


def _xorshift32_vec(x: np.ndarray) -> np.ndarray:
    x = x ^ (x << np.uint32(13))
    x = x ^ (x >> np.uint32(17))
    return x ^ (x << np.uint32(5))


def next_bounded_vec(state: np.ndarray, bound) -> tuple[np.ndarray, np.ndarray]:
    """keyed_rng.next_bounded elementwise: uint32 states, a scalar or per-element bound in
    [1, UINT32_MAX]. Returns (new states, values); only the rejected lanes redraw."""
    bound = np.broadcast_to(np.asarray(bound, dtype=np.uint32), state.shape)
    reject = np.uint32(UINT32_MAX) - np.uint32(UINT32_MAX) % bound
    state = _xorshift32_vec(state)
    redraw = state >= reject
    while redraw.any():
        state[redraw] = _xorshift32_vec(state[redraw])
        redraw = state >= reject
    return state, state % bound


def mask_rows(seed: int, epoch: int, ids: np.ndarray, T: int, F: int) -> np.ndarray:
    """int32 [len(ids), 8]: the rows of the given sample ids in one epoch."""
    _check_dims(T, F)
    ids = np.asarray(ids, dtype=np.int64)
    if ids.size and (ids.min() < 0 or ids.max() > UINT32_MAX):
        raise ValueError("sample ids must be in [0, UINT32_MAX]")
    epoch_key = fold(key_from_seed(seed), TAGS["SPEC_AUGMENT"], epoch)
    w0, w1 = _fold_vec(epoch_key, TAGS["SAMPLE"], ids.astype(np.uint32))
    state = np.where(w0 != 0, w0, np.where(w1 != 0, w1, np.uint32(1))).astype(np.uint32)
    rows = np.empty((ids.size, ROW), dtype=np.int32)
    for m, (dim, max_width) in enumerate(_axes(T, F)):
        state, width = next_bounded_vec(state, max_width)
        state, from_end = next_bounded_vec(state, np.uint32(dim) - width)
        rows[:, 2 * m] = dim - from_end.astype(np.int64) - width.astype(np.int64)
        rows[:, 2 * m + 1] = width
    return rows


def write_mask_stream(seed: int, epochs: int, n: int, T: int, F: int, out) -> None:
    """Writes the [epochs, n, 8] stream of one seed, one epoch at a time (a 320-epoch file of
    data A is 378 MB, never held whole in memory). n is the training split's size: the C reader
    rejects a file whose n differs from its dataset."""
    _check_dims(T, F)
    if epochs < 1 or n < 1:
        raise ValueError(f"epochs and n must be >= 1, got {epochs}, {n}")
    if epochs - 1 > UINT32_MAX:
        raise ValueError("epochs must be at most 2**32")
    stream = np.lib.format.open_memmap(Path(out), mode="w+", dtype="<i4",
                                       shape=(epochs, n, ROW))
    ids = np.arange(n)
    for e in range(epochs):
        stream[e] = mask_rows(seed, e, ids, T, F)
    stream.flush()
    del stream


def apply_masks(x, row):
    """A copy of the torch sample x ([..., F, T]) with the row's four stripes set to +0.0, as the
    C specAugApply does."""
    t0, tw, t1, tw1, f0, fw, f1, fw1 = (int(v) for v in row)
    out = x.clone()
    out[..., :, t0:t0 + tw] = 0.0
    out[..., :, t1:t1 + tw1] = 0.0
    out[..., f0:f0 + fw, :] = 0.0
    out[..., f1:f1 + fw1, :] = 0.0
    return out
