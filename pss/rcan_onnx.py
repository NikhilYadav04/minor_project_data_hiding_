from __future__ import annotations

from pathlib import Path

import numpy as np

_sessions: dict[str, object] = {}


def onnx_float(low: np.ndarray, model: Path) -> np.ndarray:
    import onnxruntime

    key = str(model)
    if key not in _sessions:
        _sessions[key] = onnxruntime.InferenceSession(key, providers=["CPUExecutionProvider"])
    x = (np.asarray(low, dtype=np.uint8).astype(np.float32) / 255.0)[None, None]
    return _sessions[key].run(None, {"low": x})[0][0, 0] * np.float32(255.0)
