from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from pss.guard import apply_guard, make_guard, round_guess
from pss.predictor import RCAN_WEIGHTS, predict
from pss.rcan import rcan_float
from train_rcan import compressed_bits, load_images

SIMPLE = ("bilinear", "edge_directed", "med")
POWERS = (10, 12, 14, 16)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--cpu-check", type=int, default=100)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    _, test = load_images(args.data)
    if args.limit:
        test = test[: args.limit]
    print(f"device {device}, test images {len(test)}")

    rows = []
    start = time.time()
    for number, image in enumerate(test):
        low = image[0::2, 0::2]
        row = {"image": number, **{f"{method}_bits": compressed_bits(image, predict(low, method)) for method in SIMPLE}}
        values = rcan_float(low, RCAN_WEIGHTS, device)
        row["rcan_bits"] = compressed_bits(image, round_guess(values, low))
        row["rcan_guard_bits"] = 8 * len(make_guard(values))
        for power in POWERS:
            row[f"guard_bits_eps_2^-{power}"] = 8 * len(make_guard(values, 2.0 ** -power))
        if device == "cuda" and number < args.cpu_check:
            cpu = rcan_float(low, RCAN_WEIGHTS, "cpu")
            expected = round_guess(cpu, low)
            row["float_max_difference"] = float(np.abs(values.astype(np.float64) - cpu).max())
            row["pixels_differ_without_guard"] = int(np.count_nonzero(round_guess(values, low) != expected))
            for power in POWERS:
                row[f"gpu_exact_eps_2^-{power}"] = bool(np.array_equal(apply_guard(values, low, make_guard(cpu, 2.0 ** -power)), expected))
        rows.append(row)
        if (number + 1) % 100 == 0:
            print(f"{number + 1} images {time.time() - start:.0f}s")

    with open(ROOT / "results" / "E27_rcan_bossbase_test.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)

    best_simple = np.array([min(row[f"{method}_bits"] for method in SIMPLE) for row in rows], dtype=np.float64)
    edge = np.array([row["edge_directed_bits"] for row in rows], dtype=np.float64)
    rcan = np.array([row["rcan_bits"] for row in rows], dtype=np.float64)
    guarded = rcan + np.array([row["rcan_guard_bits"] for row in rows])
    saving = 100 * (best_simple - guarded) / best_simple
    print(f"images {len(rows)}")
    for method in SIMPLE:
        print(f"total {method} bits {sum(row[f'{method}_bits'] for row in rows):,}")
    print(f"total rcan bits {int(rcan.sum()):,}, with guard {int(guarded.sum()):,}")
    print(f"rcan vs edge_directed: {100 * (edge.sum() - rcan.sum()) / edge.sum():.2f}% smaller")
    print(f"rcan with guard vs best simple method per image: {100 * (best_simple.sum() - guarded.sum()) / best_simple.sum():.2f}% smaller in total")
    print(f"per image saving: mean {saving.mean():.2f}%, median {np.median(saving):.2f}%, min {saving.min():.2f}%, max {saving.max():.2f}%")
    print(f"rcan with guard smaller on {int((guarded < best_simple).sum())} of {len(rows)} images")
    for power in POWERS:
        cost = np.array([row[f"guard_bits_eps_2^-{power}"] for row in rows], dtype=np.float64)
        line = f"eps 2^-{power}: guard mean {cost.mean() / 8:.0f} bytes, saving vs best simple {100 * (best_simple.sum() - rcan.sum() - cost.sum()) / best_simple.sum():.2f}%"
        checked = [row for row in rows if f"gpu_exact_eps_2^-{power}" in row]
        if checked:
            line += f", GPU exact on {sum(row[f'gpu_exact_eps_2^-{power}'] for row in checked)} of {len(checked)}"
        print(line)
    checked = [row for row in rows if "float_max_difference" in row]
    if checked:
        print(f"CPU vs GPU on {len(checked)} images: largest float difference {max(row['float_max_difference'] for row in checked):.2e}, "
              f"images with a pixel that differs without guard {sum(row['pixels_differ_without_guard'] > 0 for row in checked)}")


if __name__ == "__main__":
    main()
