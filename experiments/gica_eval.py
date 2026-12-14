from __future__ import annotations

import csv
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pss.batch import load_bundled_images, load_reference_msas
from pss.gica import GICA_WEIGHTS
from pss.inpainting import inpaint
from pss.keys import KeyBundle
from pss.pipeline import owner_encode, recover_stage3

METHODS = ("telea", "contextual", "gica")
MARGIN = 30
ZOOM = 3


def box_mask(shape: tuple[int, int], rect: tuple[int, int, int, int]) -> np.ndarray:
    top, left, height, width = rect
    mask = np.zeros(shape, dtype=np.uint8)
    mask[top : top + height, left : left + width] = 255
    return mask


def view(image: np.ndarray, rect: tuple[int, int, int, int]) -> np.ndarray:
    top, left, height, width = rect
    m, n = image.shape
    crop = image[max(0, top - MARGIN) : min(m, top + height + MARGIN), max(0, left - MARGIN) : min(n, left + width + MARGIN)]
    return cv2.resize(crop, None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_NEAREST)


def label(tile: np.ndarray, text: str) -> np.ndarray:
    strip = np.full((28, tile.shape[1]), 255, dtype=np.uint8)
    cv2.putText(strip, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 0, 1, cv2.LINE_AA)
    return np.vstack([strip, tile])


def main() -> None:
    if not GICA_WEIGHTS.exists():
        raise SystemExit(f"needs torch and {GICA_WEIGHTS}")
    images = load_bundled_images(ROOT)
    msas = load_reference_msas(ROOT)
    rows, figure = [], []
    for name, image in images.items():
        rect = msas[name]["rect"]
        mask = box_mask(image.shape, rect)
        hole = mask > 0
        tiles = [label(view(image, rect), f"{name}: original")]
        for method in METHODS:
            filled = inpaint(image, mask, method)
            error = np.abs(filled[hole].astype(np.float64) - image[hole])
            mse = float(np.mean(error ** 2))
            keys = KeyBundle(123)
            output = owner_encode(image, rect, keys, "auto", inpainting_method=method)
            rows.append({
                "image": name,
                "fill": method,
                "box_mean_abs_error": round(float(error.mean()), 3),
                "box_psnr_db": round(10 * np.log10(255.0 ** 2 / mse), 3) if mse else float("inf"),
                "predictor": output.stats["method"],
                "code_bits": min(int(row["bit_length"]) for row in output.stats["predictor_candidates"]),
                "bpp_free": round(float(output.stats["bpp_free"]), 4),
                "exact": bool(np.array_equal(recover_stage3(output.final_shares, keys), image)),
            })
            print(rows[-1])
            tiles.append(label(view(filled, rect), method))
        figure.append(np.hstack(tiles))

    width = max(row.shape[1] for row in figure)
    figure = [np.pad(row, ((0, 8), (0, width - row.shape[1])), constant_values=255) for row in figure]
    cv2.imwrite(str(ROOT / "results" / "E25_gica_fill.png"), np.vstack(figure))
    with open(ROOT / "results" / "E25_gica_compare.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
