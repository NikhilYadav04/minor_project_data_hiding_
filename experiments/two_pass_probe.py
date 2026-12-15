from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pss.batch import load_bundled_images
from pss.huffman import compress_residuals
from pss.predictor import predict, rcan_available, residual, residual_sequence


def neighbours(image: np.ndarray):
    known = image[0::2, 0::2].astype(np.int32)
    diagonal = image[1::2, 1::2].astype(np.int32)
    right_known = np.pad(known[:, 1:], ((0, 0), (0, 1)), mode="edge")
    below_known = np.pad(known[1:, :], ((0, 1), (0, 0)), mode="edge")
    above_diagonal = np.pad(diagonal[:-1, :], ((1, 0), (0, 0)), mode="edge")
    left_diagonal = np.pad(diagonal[:, :-1], ((0, 0), (1, 0)), mode="edge")
    across = (known, right_known, above_diagonal, diagonal)
    down = (left_diagonal, diagonal, known, below_known)
    return across, down


def fill(sides, rule: str) -> np.ndarray:
    left, right, up, below = sides
    if rule == "avg4":
        return (left + right + up + below + 2) >> 2
    horizontal = np.abs(left - right)
    vertical = np.abs(up - below)
    if rule == "edge":
        return np.where(horizontal <= vertical, (left + right + 1) >> 1, (up + below + 1) >> 1)
    weight_h = vertical + 1
    weight_v = horizontal + 1
    return ((weight_h * (left + right) + weight_v * (up + below) + weight_h + weight_v) // (2 * (weight_h + weight_v)))


def second_pass(image: np.ndarray, first: np.ndarray, rule: str) -> np.ndarray:
    known_diagonal = first.copy()
    known_diagonal[1::2, 1::2] = image[1::2, 1::2]
    across, down = neighbours(known_diagonal)
    guess = first.copy()
    guess[0::2, 1::2] = np.clip(fill(across, rule), 0, 255)
    guess[1::2, 0::2] = np.clip(fill(down, rule), 0, 255)
    return guess


def bits(image: np.ndarray, guess: np.ndarray) -> int:
    return int(compress_residuals(residual_sequence(residual(image, guess))).bit_length)


def main() -> None:
    first_methods = ["bilinear", "edge_directed", "med"] + (["rcan"] if rcan_available() else [])
    rules = ["avg4", "edge", "weighted"]
    rows = []
    for name, image in load_bundled_images(ROOT).items():
        low = image[0::2, 0::2]
        row = {"image": name}
        for method in first_methods:
            first = predict(low, method)
            row[method] = bits(image, first)
            for rule in rules:
                row[f"{method}+{rule}"] = bits(image, second_pass(image, first, rule))
        one_pass = min(row[m] for m in first_methods)
        two_pass = min(v for k, v in row.items() if "+" in k)
        row["best_one_pass"] = one_pass
        row["best_two_pass"] = two_pass
        row["saving_percent"] = round(100 * (one_pass - two_pass) / one_pass, 2)
        rows.append(row)
        print(name, {k: v for k, v in row.items() if k != "image"})
    out = ROOT / "results" / "E29_two_pass_probe.csv"
    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    total = {k: sum(r[k] for r in rows) for k in rows[0] if k not in ("image", "saving_percent")}
    for key, value in sorted(total.items(), key=lambda item: item[1]):
        print(f"{key:28s} {value:>10,}")


if __name__ == "__main__":
    main()
