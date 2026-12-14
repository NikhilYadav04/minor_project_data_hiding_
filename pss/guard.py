from __future__ import annotations

import struct

import numpy as np

from .exceptions import InvalidKeyError

EPS = 2.0 ** -10


def round_guess(values: np.ndarray, low: np.ndarray) -> np.ndarray:
    high = np.clip(np.rint(values), 0, 255).astype(np.uint8)
    high[0::2, 0::2] = low
    return high


def make_guard(values: np.ndarray, eps: float = EPS) -> bytes:
    near = np.abs(values - np.floor(values) - 0.5) < eps
    near[0::2, 0::2] = False
    positions = np.flatnonzero(near)
    flat = values.reshape(-1)[positions]
    bits = (np.rint(flat) - np.floor(flat)).astype(np.uint8)
    gaps = np.diff(positions, prepend=-1) - 1
    k = min(range(32), key=lambda k: int((gaps >> k).sum()) + len(gaps) * (k + 1)) if len(gaps) else 0
    stream: list[int] = []
    for gap in gaps.tolist():
        stream += [1] * (gap >> k) + [0] + [(gap >> i) & 1 for i in range(k - 1, -1, -1)]
    stream += bits.tolist()
    return struct.pack(">IB", len(positions), k) + np.packbits(np.asarray(stream, dtype=np.uint8)).tobytes()


def apply_guard(values: np.ndarray, low: np.ndarray, guard: bytes) -> np.ndarray:
    high = round_guess(values, low)
    data = bytes(guard)
    try:
        count, k = struct.unpack(">IB", data[:5])
        stream = np.unpackbits(np.frombuffer(data[5:], dtype=np.uint8)).tolist()
        positions, cursor, previous = [], 0, -1
        for _ in range(count):
            quotient = 0
            while stream[cursor]:
                quotient += 1
                cursor += 1
            cursor += 1
            remainder = 0
            for _ in range(k):
                remainder = (remainder << 1) | stream[cursor]
                cursor += 1
            previous += (quotient << k) + remainder + 1
            positions.append(previous)
        bits = np.asarray(stream[cursor : cursor + count], dtype=np.uint8)
        if k > 31 or len(bits) != count or (positions and previous >= values.size):
            raise ValueError
    except (struct.error, IndexError, ValueError) as exc:
        raise InvalidKeyError("the rounding guard in the shares is damaged") from exc
    index = np.asarray(positions, dtype=np.int64)
    corrected = np.floor(values.reshape(-1)[index]) + bits
    high.reshape(-1)[index] = np.clip(corrected, 0, 255).astype(np.uint8)
    high[0::2, 0::2] = low
    return high
