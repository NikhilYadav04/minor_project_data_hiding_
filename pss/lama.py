from __future__ import annotations

from pathlib import Path

import numpy as np

LAMA_ONNX = Path(__file__).resolve().parent.parent / "models" / "lama_fp32.onnx"
LAMA_URL = "https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx"
WINDOW = 512

_sessions: dict[str, object] = {}


def lama_session(model: Path | None = None):
    import onnxruntime

    path = Path(model or LAMA_ONNX)
    if not path.exists():
        raise FileNotFoundError(f"lama needs {path}; download it from {LAMA_URL}")
    key = str(path)
    if key not in _sessions:
        _sessions[key] = onnxruntime.InferenceSession(key, providers=["CPUExecutionProvider"])
    return _sessions[key]


def _window(hole: np.ndarray, size: int) -> tuple[int, int]:
    rows, cols = np.nonzero(hole)
    m, n = hole.shape
    top = int(np.clip((rows.min() + rows.max() + 1) // 2 - size // 2, 0, max(0, m - size)))
    left = int(np.clip((cols.min() + cols.max() + 1) // 2 - size // 2, 0, max(0, n - size)))
    if rows.max() >= top + size or cols.max() >= left + size:
        raise ValueError(f"lama needs the hole to fit inside a {size} x {size} window")
    return top, left


def lama_inpaint(image: np.ndarray, mask: np.ndarray, model: Path | None = None) -> np.ndarray:
    values = np.asarray(image, dtype=np.uint8)
    hole = np.asarray(mask) > 0
    if not hole.any():
        return values.copy()
    top, left = _window(hole, WINDOW)
    crop = values[top : top + WINDOW, left : left + WINDOW]
    window = hole[top : top + WINDOW, left : left + WINDOW]
    height, width = crop.shape
    pad = ((0, WINDOW - height), (0, WINDOW - width))
    gray = np.pad(crop, pad, mode="edge").astype(np.float32) / 255.0
    holes = np.pad(window, pad).astype(np.float32)
    session = lama_session(model)
    feeds = {}
    for spec in session.get_inputs():
        feeds[spec.name] = np.broadcast_to(gray, (1, 3, WINDOW, WINDOW)).copy() if spec.shape[1] == 3 else holes[None, None]
    out = session.run(None, feeds)[0][0].astype(np.float32).mean(axis=0)
    if out.max() <= 1.5:
        out = out * 255.0
    filled = np.clip(np.rint(out[:height, :width]), 0, 255).astype(np.uint8)
    result = values.copy()
    target = result[top : top + height, left : left + width]
    target[window] = filled[window]
    return result
