from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pss.pipeline
from pss.batch import load_bundled_images, load_reference_msas
from pss.exceptions import InvalidKeyError, ReconstructionError
from pss.guard import round_guess
from pss.keys import KeyBundle
from pss.pipeline import owner_encode, recover_stage3
from pss.predictor import RCAN_ONNX, RCAN_WEIGHTS, get_lr
from pss.rcan_onnx import onnx_float

SHARES = ROOT / "results" / "E28_shares"


def onnx_values(low: np.ndarray) -> np.ndarray:
    return onnx_float(low, RCAN_ONNX)


def torch_values(device: str):
    from pss.rcan import rcan_float
    return lambda low: rcan_float(low, RCAN_WEIGHTS, device)


def receive(shares, keys: KeyBundle, image: np.ndarray, values) -> str:
    original = pss.pipeline.rcan_values
    pss.pipeline.rcan_values = values
    try:
        return "exact" if np.array_equal(recover_stage3(shares, keys), image) else "wrong image"
    except (ReconstructionError, InvalidKeyError):
        return "stopped by self-check"
    finally:
        pss.pipeline.rcan_values = original


def encode(image: np.ndarray, rect, keys: KeyBundle, values):
    original = pss.pipeline.rcan_values
    pss.pipeline.rcan_values = values
    try:
        return owner_encode(image, rect, keys, "rcan")
    finally:
        pss.pipeline.rcan_values = original


def write(rows: list[dict], name: str) -> None:
    with open(ROOT / "results" / name, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)


def same_machine(images: dict, msas: dict) -> None:
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cpu = torch_values("cpu")
    rows = []
    for name, image in images.items():
        keys = KeyBundle(123)
        output = encode(image, msas[name]["rect"], keys, cpu)
        low = get_lr(output.masked)
        owner, other = cpu(low), onnx_values(low)
        reverse = encode(image, msas[name]["rect"], keys, onnx_values)
        rows.append({
            "image": name,
            "float_max_difference": float(np.abs(other.astype(np.float64) - owner).max()),
            "pixels_differ_without_guard": int(np.count_nonzero(round_guess(other, low) != round_guess(owner, low))),
            "torch_owner_onnx_receiver": receive(output.final_shares, keys, image, onnx_values),
            f"onnx_owner_torch_{device}_receiver": receive(reverse.final_shares, keys, image, torch_values(device)),
        })
    write(rows, "E28_onnx_same_machine.csv")


def make(images: dict, msas: dict) -> None:
    SHARES.mkdir(parents=True, exist_ok=True)
    for name, image in images.items():
        output = encode(image, msas[name]["rect"], KeyBundle(123), onnx_values)
        for index, share in enumerate(output.final_shares):
            cv2.imwrite(str(SHARES / f"{name}_{index}.png"), share)
        print(name, "guard bytes", output.stats["guard_bytes"], "receiver on this machine:", receive(output.final_shares, KeyBundle(123), image, onnx_values))


def check(images: dict) -> None:
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = []
    for name, image in images.items():
        shares = [cv2.imread(str(SHARES / f"{name}_{index}.png"), cv2.IMREAD_GRAYSCALE) for index in range(4)]
        rows.append({"image": name, "receiver": f"torch_{device}", "result": receive(shares, KeyBundle(123), image, torch_values(device))})
    write(rows, "E28_cross_machine.csv")


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode not in {"same", "make", "check"}:
        raise SystemExit("usage: onnx_eval.py same | make | check")
    if importlib.util.find_spec("onnxruntime") is None or not RCAN_ONNX.exists():
        raise SystemExit(f"needs onnxruntime and {RCAN_ONNX}")
    images = load_bundled_images(ROOT)
    if mode == "same":
        same_machine(images, load_reference_msas(ROOT))
    elif mode == "make":
        make(images, load_reference_msas(ROOT))
    else:
        check(images)


if __name__ == "__main__":
    main()
