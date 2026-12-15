from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

import cv2
import numpy as np

from .deep_models import predict_rcan_style
from .exceptions import ReconstructionError

RCAN_WEIGHTS = Path(__file__).resolve().parent.parent / "models" / "rcan_x2_gray.pt"
RCAN_ONNX = RCAN_WEIGHTS.with_suffix(".onnx")
PASS_TWO_WEIGHTS = RCAN_WEIGHTS.with_name("rcan_pass2_gray.pt")
PASS_TWO_ONNX = PASS_TWO_WEIGHTS.with_suffix(".onnx")
_FIXED_METHODS = ("bilinear", "edge_directed", "med", "cv2_bicubic", "rcan_style", "rcan_lite", "two_pass")


def _has(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def _runs(weights: Path, onnx: Path) -> bool:
    return weights.exists() and (_has("torch") or (_has("onnxruntime") and onnx.exists()))


def rcan_available() -> bool:
    return _runs(RCAN_WEIGHTS, RCAN_ONNX)


def rcan2_available() -> bool:
    return rcan_available() and _runs(PASS_TWO_WEIGHTS, PASS_TWO_ONNX)


def neural_methods() -> tuple[str, ...]:
    return (("rcan",) if rcan_available() else ()) + (("rcan2",) if rcan2_available() else ())


def rcan_values(low: np.ndarray) -> np.ndarray:
    if _has("torch"):
        from .rcan import rcan_float
        return rcan_float(low, RCAN_WEIGHTS)
    from .rcan_onnx import onnx_float
    return onnx_float(low, RCAN_ONNX)


def pass_two_values(base: np.ndarray) -> np.ndarray:
    if _has("torch"):
        from .rcan import pass_two_float
        return pass_two_float(base, PASS_TWO_WEIGHTS)
    from .rcan_onnx import onnx_float
    return onnx_float(base, PASS_TWO_ONNX)


def method_id(method: str) -> int:
    if method == "rcan":
        source = RCAN_WEIGHTS.read_bytes()
    elif method == "rcan2":
        source = RCAN_WEIGHTS.read_bytes() + PASS_TWO_WEIGHTS.read_bytes()
    else:
        source = method.encode("utf-8")
    return int.from_bytes(hashlib.sha256(source).digest()[:4], "big")


def method_from_id(value: int) -> str:
    names = _FIXED_METHODS + neural_methods()
    for name in names:
        if method_id(name) == value:
            return name
    raise ReconstructionError("the shares were made with a predictor or model version that is not available here")


def get_lr(masked: np.ndarray) -> np.ndarray:
    image = np.asarray(masked, dtype=np.uint8)
    if image.ndim != 2 or image.shape[0] % 2 or image.shape[1] % 2:
        raise ValueError("masked image must have even dimensions")
    return image[0::2, 0::2].copy()


def _padded(L: np.ndarray) -> np.ndarray:
    return np.pad(L, ((0, 1), (0, 1)), mode="edge").astype(np.int32)


def predict_bilinear(L: np.ndarray) -> np.ndarray:
    low = np.asarray(L, dtype=np.uint8)
    h, w = low.shape
    p = _padded(low)
    a, b = p[:-1, :-1], p[:-1, 1:]
    c, e = p[1:, :-1], p[1:, 1:]
    high = np.empty((2 * h, 2 * w), dtype=np.uint8)
    high[0::2, 0::2] = low
    high[0::2, 1::2] = ((a + b + 1) >> 1).astype(np.uint8)
    high[1::2, 0::2] = ((a + c + 1) >> 1).astype(np.uint8)
    high[1::2, 1::2] = ((a + b + c + e + 2) >> 2).astype(np.uint8)
    return high


def predict_edge_directed(L: np.ndarray) -> np.ndarray:
    low = np.asarray(L, dtype=np.uint8)
    h, w = low.shape
    p = _padded(low)
    a, b = p[:-1, :-1], p[:-1, 1:]
    c, e = p[1:, :-1], p[1:, 1:]
    high = np.empty((2 * h, 2 * w), dtype=np.uint8)
    high[0::2, 0::2] = low
    centers = np.where(np.abs(a - e) <= np.abs(b - c), (a + e + 1) >> 1, (b + c + 1) >> 1).astype(np.uint8)
    high[1::2, 1::2] = centers

    upper = centers.copy()
    if h > 1:
        upper[1:] = centers[:-1]
    horizontal = np.where(
        np.abs(a - b) <= np.abs(upper.astype(np.int32) - centers.astype(np.int32)),
        (a + b + 1) >> 1,
        (upper.astype(np.int32) + centers.astype(np.int32) + 1) >> 1,
    )
    high[0::2, 1::2] = horizontal.astype(np.uint8)

    left = centers.copy()
    if w > 1:
        left[:, 1:] = centers[:, :-1]
    vertical = np.where(
        np.abs(a - c) <= np.abs(left.astype(np.int32) - centers.astype(np.int32)),
        (a + c + 1) >> 1,
        (left.astype(np.int32) + centers.astype(np.int32) + 1) >> 1,
    )
    high[1::2, 0::2] = vertical.astype(np.uint8)
    return high


def predict_med(L: np.ndarray) -> np.ndarray:
    """Median edge detector predictor used as a lightweight paper baseline."""
    low = np.asarray(L, dtype=np.uint8)
    h, w = low.shape
    p = np.pad(low, ((1, 1), (1, 1)), mode="edge").astype(np.int32)
    # For each LR location: a=upper-left, b=upper, c=left.
    a = p[:-2, :-2]
    b = p[:-2, 1:-1]
    c = p[1:-1, :-2]
    prediction = np.where(c <= np.minimum(a, b), np.maximum(a, b), np.where(c >= np.maximum(a, b), np.minimum(a, b), a + b - c))
    high = np.empty((2 * h, 2 * w), dtype=np.uint8)
    high[0::2, 0::2] = low
    high[0::2, 1::2] = ((low.astype(np.int32) + np.pad(low[:, 1:], ((0, 0), (0, 1)), mode="edge") + 1) >> 1).astype(np.uint8)
    high[1::2, 0::2] = ((low.astype(np.int32) + np.pad(low[1:, :], ((0, 1), (0, 0)), mode="edge") + 1) >> 1).astype(np.uint8)
    high[1::2, 1::2] = np.clip(prediction, 0, 255).astype(np.uint8)
    return high


def predict_cv2_bicubic(L: np.ndarray) -> np.ndarray:
    low = np.asarray(L, dtype=np.uint8)
    high = cv2.resize(low, (2 * low.shape[1], 2 * low.shape[0]), interpolation=cv2.INTER_CUBIC)
    high[0::2, 0::2] = low
    return high.astype(np.uint8)


def predict(L: np.ndarray, method: str = "edge_directed") -> np.ndarray:
    if method == "bilinear":
        return predict_bilinear(L)
    if method == "edge_directed":
        return predict_edge_directed(L)
    if method == "med":
        return predict_med(L)
    if method == "cv2_bicubic":
        return predict_cv2_bicubic(L)
    if method in {"rcan_style", "rcan_lite"}:
        return predict_rcan_style(L)
    if method == "rcan":
        from .guard import round_guess
        return round_guess(rcan_values(L), np.asarray(L, dtype=np.uint8))
    raise ValueError(f"unknown predictor: {method}")


def residual(masked: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    value = np.asarray(masked, dtype=np.int32) - np.asarray(prediction, dtype=np.int32)
    if np.any(value < -255) or np.any(value > 255):
        raise ValueError("residual is outside the supported range")
    if np.any(value[0::2, 0::2] != 0):
        raise AssertionError("block-first residuals must be zero")
    return value


def residual_sequence(E: np.ndarray) -> np.ndarray:
    m, n = E.shape
    blocks = np.asarray(E).reshape(m // 2, 2, n // 2, 2).transpose(0, 2, 1, 3).reshape(-1, 4)
    return blocks[:, 1:].reshape(-1).astype(np.int32)


def rebuild_residual(sequence: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    m, n = shape
    seq = np.asarray(sequence, dtype=np.int32).reshape(-1)
    expected = 3 * m * n // 4
    if len(seq) != expected:
        raise ValueError(f"expected {expected} residual symbols, received {len(seq)}")
    blocks = np.zeros((m // 2, n // 2, 4), dtype=np.int32)
    blocks[:, :, 1:] = seq.reshape(m // 2, n // 2, 3)
    return blocks.reshape(m // 2, n // 2, 2, 2).transpose(0, 2, 1, 3).reshape(m, n)
