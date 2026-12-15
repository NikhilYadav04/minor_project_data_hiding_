from __future__ import annotations

import numpy as np

from .guard import apply_guard, make_guard, round_guess
from .predictor import pass_two_values, predict, rcan_values

TWO_PASS_METHODS = ("two_pass", "rcan2")


def fill_rule(image: np.ndarray) -> np.ndarray:
    base = np.asarray(image, dtype=np.uint8).copy()
    known = base[0::2, 0::2].astype(np.int32)
    diagonal = base[1::2, 1::2].astype(np.int32)
    right_known = np.pad(known[:, 1:], ((0, 0), (0, 1)), mode="edge")
    below_known = np.pad(known[1:, :], ((0, 1), (0, 0)), mode="edge")
    above_diagonal = np.pad(diagonal[:-1, :], ((1, 0), (0, 0)), mode="edge")
    left_diagonal = np.pad(diagonal[:, :-1], ((0, 0), (1, 0)), mode="edge")
    for rows, cols, sides in (
        (slice(0, None, 2), slice(1, None, 2), (known, right_known, above_diagonal, diagonal)),
        (slice(1, None, 2), slice(0, None, 2), (left_diagonal, diagonal, known, below_known)),
    ):
        left, right, up, down = sides
        weight_h = np.abs(up - down) + 1
        weight_v = np.abs(left - right) + 1
        total = weight_h + weight_v
        guess = (weight_h * (left + right) + weight_v * (up + down) + total) // (2 * total)
        base[rows, cols] = np.clip(guess, 0, 255).astype(np.uint8)
    return base


def _first(low: np.ndarray, method: str) -> np.ndarray:
    return rcan_values(low) if method == "rcan2" else predict(low, "edge_directed")


def _second(image: np.ndarray, method: str) -> np.ndarray:
    base = fill_rule(image)
    return pass_two_values(base) if method == "rcan2" else base


def _merge(first: np.ndarray, second: np.ndarray, low: np.ndarray) -> np.ndarray:
    values = np.asarray(second, dtype=first.dtype).copy()
    values[1::2, 1::2] = first[1::2, 1::2]
    values[0::2, 0::2] = low
    return values


def owner_guess(image: np.ndarray, low: np.ndarray, method: str) -> tuple[np.ndarray, bytes]:
    values = _merge(_first(low, method), _second(image, method), low)
    if method == "rcan2":
        return round_guess(values, low), make_guard(values)
    return values.astype(np.uint8), b""


def receiver_guess(low: np.ndarray, errors: np.ndarray, method: str, guard: bytes) -> np.ndarray:
    first = _first(low, method)
    step = apply_guard(first, low, guard) if method == "rcan2" else first
    partial = np.clip(step.astype(np.int32) + errors, 0, 255).astype(np.uint8)
    values = _merge(first, _second(partial, method), low)
    if method == "rcan2":
        return apply_guard(values, low, guard)
    return values.astype(np.uint8)
