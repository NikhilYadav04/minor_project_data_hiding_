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
    out = bytearray(struct.pack(">I", len(positions)))
    previous = -1
    for position in positions.tolist():
        gap = position - previous - 1
        previous = position
        while gap >= 0x80:
            out.append((gap & 0x7F) | 0x80)
            gap >>= 7
        out.append(gap)
    out += np.packbits(bits).tobytes()
    return bytes(out)


def apply_guard(values: np.ndarray, low: np.ndarray, guard: bytes) -> np.ndarray:
    high = round_guess(values, low)
    data = bytes(guard)
    try:
        count = struct.unpack(">I", data[:4])[0]
        positions, offset, previous = [], 4, -1
        for _ in range(count):
            gap, shift = 0, 0
            while True:
                byte = data[offset]
                offset += 1
                gap |= (byte & 0x7F) << shift
                shift += 7
                if byte < 0x80:
                    break
            previous += gap + 1
            positions.append(previous)
        packed = data[offset : offset + (count + 7) // 8]
        if len(packed) != (count + 7) // 8 or (positions and previous >= values.size):
            raise ValueError
    except (struct.error, IndexError, ValueError) as exc:
        raise InvalidKeyError("the rounding guard in the shares is damaged") from exc
    index = np.asarray(positions, dtype=np.int64)
    bits = np.unpackbits(np.frombuffer(packed, dtype=np.uint8))[:count]
    corrected = np.floor(values.reshape(-1)[index]) + bits
    high.reshape(-1)[index] = np.clip(corrected, 0, 255).astype(np.uint8)
    high[0::2, 0::2] = low
    return high
