from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pss.batch import load_bundled_images
from pss.predictor import PASS_TWO_ONNX, PASS_TWO_WEIGHTS, RCAN_ONNX, RCAN_WEIGHTS
from pss.rcan import load_pass_two, load_rcan, pass_two_float, rcan_float
from pss.rcan_onnx import onnx_float
from pss.two_pass import fill_rule


def export(model, size: int, name: str, path: Path) -> None:
    torch.onnx.export(
        model,
        torch.rand(1, 1, size, size),
        str(path),
        input_names=[name],
        output_names=["high"],
        dynamic_axes={name: {2: "height", 3: "width"}, "high": {2: "out_height", 3: "out_width"}},
        opset_version=17,
        dynamo=False,
    )


def report(path: Path, onnx_values: np.ndarray, torch_values: np.ndarray) -> None:
    difference = np.abs(onnx_values.astype(np.float64) - torch_values).max()
    print(f"wrote {path} ({path.stat().st_size:,} bytes), largest difference from PyTorch {difference:.2e}")


def main() -> None:
    image = next(iter(load_bundled_images(ROOT).values()))
    low = image[0::2, 0::2]
    export(load_rcan(RCAN_WEIGHTS, "cpu"), 256, "low", RCAN_ONNX)
    report(RCAN_ONNX, onnx_float(low, RCAN_ONNX), rcan_float(low, RCAN_WEIGHTS))
    if PASS_TWO_WEIGHTS.exists():
        base = fill_rule(image)
        export(load_pass_two(PASS_TWO_WEIGHTS, "cpu"), 512, "base", PASS_TWO_ONNX)
        report(PASS_TWO_ONNX, onnx_float(base, PASS_TWO_ONNX), pass_two_float(base, PASS_TWO_WEIGHTS))


if __name__ == "__main__":
    main()
