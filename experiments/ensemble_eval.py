from __future__ import annotations

import argparse
import csv
import itertools
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from pss.guard import make_guard, round_guess
from pss.predictor import PASS_TWO_WEIGHTS, RCAN_WEIGHTS
from pss.two_pass import fill_rule

TRANSFORMS = list(itertools.product((False, True), repeat=3))


def flip_shift(x: np.ndarray, axis: int) -> np.ndarray:
    return np.roll(np.flip(x, axis), -1, axis)


def to_view(image: np.ndarray, vertical: bool, horizontal: bool, transpose: bool, lattice: bool) -> np.ndarray:
    x = image
    if vertical:
        x = flip_shift(x, 0) if lattice else np.flip(x, 0)
    if horizontal:
        x = flip_shift(x, 1) if lattice else np.flip(x, 1)
    return np.ascontiguousarray(x.T if transpose else x)


def from_view(out: np.ndarray, vertical: bool, horizontal: bool, transpose: bool) -> tuple[np.ndarray, np.ndarray]:
    x = out.T if transpose else out
    valid = np.ones(x.shape, dtype=bool)
    if horizontal:
        x, valid = flip_shift(x, 1), flip_shift(valid, 1)
        valid[:, -1] = False
    if vertical:
        x, valid = flip_shift(x, 0), flip_shift(valid, 0)
        valid[-1, :] = False
    return x, valid


def ensemble(run, image: np.ndarray, lattice: bool) -> np.ndarray:
    total = np.zeros((image.shape[0] * (1 if lattice else 2), image.shape[1] * (1 if lattice else 2)), dtype=np.float64)
    count = np.zeros_like(total)
    for vertical, horizontal, transpose in TRANSFORMS:
        out, valid = from_view(run(to_view(image, vertical, horizontal, transpose, lattice)), vertical, horizontal, transpose)
        total[valid] += out[valid]
        count[valid] += 1
    return (total / count).astype(np.float32)


def write(rows: list[dict], name: str) -> None:
    with open(ROOT / "results" / name, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    import torch

    from pss.rcan import pass_two_float, rcan_float
    from train_rcan import compressed_bits, load_images

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=200)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    first = lambda low: rcan_float(low, RCAN_WEIGHTS, device)
    second = lambda base: pass_two_float(base, PASS_TWO_WEIGHTS, device)
    _, test = load_images(args.data)
    test = test[: args.limit]
    print(f"device {device}, test images {len(test)}")

    rows, timing = [], {"single": 0.0, "x8": 0.0}
    for number, image in enumerate(test):
        low = image[0::2, 0::2]
        base = fill_rule(image)
        start = time.perf_counter()
        one = {"first": first(low), "second": second(base)}
        timing["single"] += time.perf_counter() - start
        start = time.perf_counter()
        eight = {"first": ensemble(first, low, False), "second": ensemble(second, base, True)}
        timing["x8"] += time.perf_counter() - start
        row = {"image": number}
        for name, a, b in (("rcan2", "one", "one"), ("x8_first", "eight", "one"), ("x8_second", "one", "eight"), ("x8_both", "eight", "eight")):
            pick = {"one": one, "eight": eight}
            values = pick[b]["second"].copy()
            values[1::2, 1::2] = pick[a]["first"][1::2, 1::2]
            values[0::2, 0::2] = low
            guard = make_guard(values)
            row[f"{name}_bits"] = compressed_bits(image, round_guess(values, low)) + 8 * len(guard)
            row[f"{name}_guard_bytes"] = len(guard)
        rows.append(row)
        if (number + 1) % 50 == 0:
            print(f"{number + 1} images")
    write(rows, "E31_self_ensemble.csv")

    base_total = sum(r["rcan2_bits"] for r in rows)
    print(f"images {len(rows)}, all bit counts include the guard")
    for name in ("rcan2", "x8_first", "x8_second", "x8_both"):
        total = sum(r[f"{name}_bits"] for r in rows)
        wins = sum(r[f"{name}_bits"] < r["rcan2_bits"] for r in rows)
        guard = np.mean([r[f"{name}_guard_bytes"] for r in rows])
        print(f"  {name:10s} {total:>14,} bits  {100 * (base_total - total) / base_total:5.2f}% smaller than rcan2  smaller on {wins} of {len(rows)}  guard {guard:.0f} bytes")
    print(f"network time per image on {device}: single {1000 * timing['single'] / len(rows):.0f} ms, x8 {1000 * timing['x8'] / len(rows):.0f} ms")


if __name__ == "__main__":
    main()
