from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import pss.two_pass as two_pass
from pss.batch import load_bundled_images, load_reference_msas
from pss.exceptions import InvalidKeyError, ReconstructionError
from pss.guard import make_guard, round_guess
from pss.keys import KeyBundle
from pss.pipeline import owner_encode, recover_stage3
from pss.predictor import PASS_TWO_WEIGHTS, RCAN_WEIGHTS, predict, rcan2_available
from pss.two_pass import fill_rule

SIMPLE = ("bilinear", "edge_directed", "med")


def write(rows: list[dict], name: str) -> None:
    with open(ROOT / "results" / name, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)


def cuda() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available()


def use_device(device: str) -> None:
    from pss.rcan import pass_two_float, rcan_float

    two_pass.rcan_values = lambda low: rcan_float(low, RCAN_WEIGHTS, device)
    two_pass.pass_two_values = lambda base: pass_two_float(base, PASS_TWO_WEIGHTS, device)


def network_values(image: np.ndarray, device: str) -> np.ndarray:
    from pss.rcan import pass_two_float, rcan_float

    low = image[0::2, 0::2]
    return two_pass._merge(rcan_float(low, RCAN_WEIGHTS, device), pass_two_float(fill_rule(image), PASS_TWO_WEIGHTS, device), low)


def bits(image: np.ndarray, guess: np.ndarray) -> int:
    from train_rcan import compressed_bits

    return compressed_bits(image, guess)


def bundled() -> None:
    images, msas = load_bundled_images(ROOT), load_reference_msas(ROOT)
    original = (two_pass.rcan_values, two_pass.pass_two_values)
    rows = []
    for name, image in images.items():
        keys = KeyBundle(123)
        output = owner_encode(image, msas[name]["rect"], keys, "auto")
        candidates = output.stats["predictor_candidates"]
        row = {"image": name}
        for trial in candidates:
            row[f"{trial['method']}_bits"] = int(trial["bit_length"]) + int(trial["guard_bits"])
        row["rcan2_guard_bytes"] = next(int(t["guard_bits"]) // 8 for t in candidates if t["method"] == "rcan2")
        row["selected"] = output.stats["method"]
        row["exact"] = bool(np.array_equal(recover_stage3(output.final_shares, keys), image))
        if cuda():
            forced = owner_encode(image, msas[name]["rect"], keys, "rcan2")
            use_device("cuda")
            try:
                row["gpu_receiver_rcan2"] = "exact" if np.array_equal(recover_stage3(forced.final_shares, keys), image) else "wrong image"
            except (ReconstructionError, InvalidKeyError):
                row["gpu_receiver_rcan2"] = "stopped by self-check"
            finally:
                two_pass.rcan_values, two_pass.pass_two_values = original
        rows.append(row)
        print(row)
    write(rows, "E29_two_pass_bundled.csv")
    rcan = sum(r["rcan_bits"] for r in rows)
    rcan2 = sum(r["rcan2_bits"] for r in rows)
    print(f"guard included: rcan2 {100 * (rcan - rcan2) / rcan:.2f}% smaller than rcan; selected {[r['selected'] for r in rows]}")


def bossbase(data: Path, limit: int, gpu_check: int) -> None:
    from train_rcan import load_images

    device = "cuda" if cuda() else "cpu"
    _, test = load_images(data)
    if limit:
        test = test[:limit]
    print(f"device {device}, test images {len(test)}")
    original = (two_pass.rcan_values, two_pass.pass_two_values)
    rows = []
    start = time.time()
    for number, image in enumerate(test):
        low = image[0::2, 0::2]
        row = {"image": number, **{f"{m}_bits": bits(image, predict(low, m)) for m in SIMPLE}}
        row["two_pass_bits"] = bits(image, two_pass.owner_guess(image, low, "two_pass")[0])
        from pss.rcan import rcan_float

        first = rcan_float(low, RCAN_WEIGHTS, device)
        row["rcan_bits"] = bits(image, round_guess(first, low)) + 8 * len(make_guard(first))
        values = network_values(image, device)
        row["rcan2_guard_bytes"] = len(make_guard(values))
        row["rcan2_bits"] = bits(image, round_guess(values, low)) + 8 * row["rcan2_guard_bytes"]
        if device == "cuda" and number < gpu_check:
            owner = network_values(image, "cpu")
            expected, guard = round_guess(owner, low), make_guard(owner)
            row["float_max_difference"] = float(np.abs(values.astype(np.float64) - owner).max())
            row["pixels_differ_without_guard"] = int(np.count_nonzero(round_guess(values, low) != expected))
            use_device("cuda")
            try:
                errors = image.astype(np.int32) - expected
                row["gpu_exact_with_guard"] = bool(np.array_equal(two_pass.receiver_guess(low, errors, "rcan2", guard), expected))
            finally:
                two_pass.rcan_values, two_pass.pass_two_values = original
        rows.append(row)
        if (number + 1) % 100 == 0:
            print(f"{number + 1} images {time.time() - start:.0f}s")
    write(rows, "E29_two_pass_bossbase.csv")

    total = {k: sum(r[k] for r in rows) for k in ("edge_directed_bits", "two_pass_bits", "rcan_bits", "rcan2_bits")}
    best_simple = np.array([min(r[f"{m}_bits"] for m in SIMPLE) for r in rows], dtype=np.float64)
    rcan = np.array([r["rcan_bits"] for r in rows], dtype=np.float64)
    rcan2 = np.array([r["rcan2_bits"] for r in rows], dtype=np.float64)
    saving = 100 * (rcan - rcan2) / rcan
    print(f"images {len(rows)}, all bit counts include the guard")
    for key, value in total.items():
        print(f"total {key} {value:,}")
    print(f"rcan2 vs rcan: {100 * (rcan.sum() - rcan2.sum()) / rcan.sum():.2f}% smaller, smaller on {int((rcan2 < rcan).sum())} of {len(rows)}")
    print(f"rcan2 vs best simple method per image: {100 * (best_simple.sum() - rcan2.sum()) / best_simple.sum():.2f}% smaller, smaller on {int((rcan2 < best_simple).sum())} of {len(rows)}")
    print(f"per image saving vs rcan: mean {saving.mean():.2f}%, median {np.median(saving):.2f}%, min {saving.min():.2f}%, max {saving.max():.2f}%")
    print(f"rcan2 guard: mean {np.mean([r['rcan2_guard_bytes'] for r in rows]):.0f} bytes")
    checked = [r for r in rows if "float_max_difference" in r]
    if checked:
        print(f"CPU owner vs GPU receiver on {len(checked)} images: largest float difference {max(r['float_max_difference'] for r in checked):.2e}, "
              f"images with a differing pixel without guard {sum(r['pixels_differ_without_guard'] > 0 for r in checked)}, "
              f"exact with guard {sum(r['gpu_exact_with_guard'] for r in checked)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["bundled", "boss"])
    parser.add_argument("--data", type=Path)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--gpu-check", type=int, default=100)
    args = parser.parse_args()
    if not rcan2_available():
        raise SystemExit(f"needs {RCAN_WEIGHTS} and {PASS_TWO_WEIGHTS} with torch or onnxruntime")
    if args.mode == "bundled":
        bundled()
    else:
        bossbase(args.data, args.limit, args.gpu_check)


if __name__ == "__main__":
    main()
