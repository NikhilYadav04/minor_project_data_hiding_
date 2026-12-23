from __future__ import annotations

import numpy as np

from .huffman import HuffmanEncoded, _code_lengths, compress_residuals, read_residuals

AREAS = 4
MARKER = np.zeros(8, dtype=np.uint8)


def _split(activity: np.ndarray) -> np.ndarray:
    flat = activity.reshape(-1)
    ordered = np.sort(flat)
    cuts = np.unique([ordered[len(ordered) * i // AREAS] for i in range(1, AREAS)])
    return np.searchsorted(cuts, flat, side="right")


def _corners(low: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    grid = np.pad(np.asarray(low, dtype=np.int32), ((0, 1), (0, 1)), mode="edge")
    return grid[:-1, :-1], grid[:-1, 1:], grid[1:, :-1], grid[1:, 1:]


def _range(low: np.ndarray) -> np.ndarray:
    corners = np.stack(_corners(low))
    return corners.max(axis=0) - corners.min(axis=0)


def diagonal_areas(low: np.ndarray) -> np.ndarray:
    return _split(_range(low))


def side_areas(low: np.ndarray, diagonal_errors: np.ndarray) -> np.ndarray:
    here, right, below, _ = _corners(low)
    size = np.abs(diagonal_errors)
    above = np.pad(size[:-1, :], ((1, 0), (0, 0)), mode="edge")
    left = np.pad(size[:, :-1], ((0, 0), (1, 0)), mode="edge")
    spread = _range(low)
    top = 2 * np.abs(here - right) + 4 * (size + above) + spread
    side = 2 * np.abs(here - below) + 4 * (size + left) + spread
    return _split(np.stack([top, side]))


def _groups(errors: np.ndarray, low: np.ndarray):
    values = np.asarray(errors, dtype=np.int32)
    diagonal = values[1::2, 1::2]
    sides = np.stack([values[0::2, 1::2], values[1::2, 0::2]]).reshape(-1)
    for symbols, areas in ((diagonal.reshape(-1), diagonal_areas(low)), (sides, side_areas(low, diagonal))):
        for area in range(AREAS):
            chosen = symbols[areas == area]
            if len(chosen):
                yield chosen


def compress_areas(errors: np.ndarray, low: np.ndarray) -> HuffmanEncoded:
    streams = [compress_residuals(chosen, canonical=True) for chosen in _groups(errors, low)]
    bits = np.concatenate([MARKER, *(stream.bits for stream in streams)])
    return HuffmanEncoded(bits, len(bits), sum(stream.count for stream in streams), True)


def areas_bit_length(errors: np.ndarray, low: np.ndarray) -> int:
    total = len(MARKER)
    for chosen in _groups(errors, low):
        lengths = _code_lengths(chosen)
        width = max(1, int(np.ceil(np.log2(max(lengths.values()) + 1))))
        symbols, counts = np.unique(chosen, return_counts=True)
        total += 8 + 511 * width + sum(lengths[s] * c for s, c in zip(symbols.tolist(), counts.tolist()))
    return total


def is_area_code(bits: np.ndarray) -> bool:
    return len(bits) >= len(MARKER) and not np.any(bits[: len(MARKER)])


def _read_groups(bits: np.ndarray, position: int, areas: np.ndarray) -> tuple[np.ndarray, int]:
    symbols = np.zeros(len(areas), dtype=np.int32)
    for area in range(AREAS):
        chosen = areas == area
        count = int(np.count_nonzero(chosen))
        if count:
            symbols[chosen], position = read_residuals(bits, position, count)
    return symbols, position


def decompress_areas(bits: np.ndarray, low: np.ndarray) -> np.ndarray:
    stream = np.asarray(bits, dtype=np.uint8).reshape(-1)
    height, width = low.shape
    errors = np.zeros((2 * height, 2 * width), dtype=np.int32)
    diagonal, position = _read_groups(stream, len(MARKER), diagonal_areas(low))
    errors[1::2, 1::2] = diagonal.reshape(height, width)
    sides, _ = _read_groups(stream, position, side_areas(low, errors[1::2, 1::2]))
    errors[0::2, 1::2], errors[1::2, 0::2] = sides.reshape(2, height, width)
    return errors
