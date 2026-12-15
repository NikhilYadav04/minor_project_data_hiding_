from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pss.batch import load_bundled_images
from pss.predictor import RCAN_ONNX, RCAN_WEIGHTS
from pss.rcan import load_rcan, rcan_float
from pss.rcan_onnx import onnx_float


def main() -> None:
    model = load_rcan(RCAN_WEIGHTS, "cpu")
    torch.onnx.export(
        model,
        torch.rand(1, 1, 256, 256),
        str(RCAN_ONNX),
        input_names=["low"],
        output_names=["high"],
        dynamic_axes={"low": {2: "height", 3: "width"}, "high": {2: "out_height", 3: "out_width"}},
        opset_version=17,
        dynamo=False,
    )
    low = next(iter(load_bundled_images(ROOT).values()))[0::2, 0::2]
    difference = np.abs(onnx_float(low, RCAN_ONNX).astype(np.float64) - rcan_float(low, RCAN_WEIGHTS)).max()
    print(f"wrote {RCAN_ONNX} ({RCAN_ONNX.stat().st_size:,} bytes), largest difference from PyTorch {difference:.2e}")


if __name__ == "__main__":
    main()
