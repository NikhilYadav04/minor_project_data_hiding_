from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pss.pipeline
from pss.batch import load_bundled_images, load_reference_msas
from pss.exceptions import InvalidKeyError, ReconstructionError
from pss.guard import apply_guard, make_guard, round_guess
from pss.keys import KeyBundle
from pss.pipeline import owner_encode, recover_stage3
from pss.predictor import RCAN_WEIGHTS, get_lr, rcan_available
from pss.rcan import rcan_float

EPS_SWEEP = (2.0 ** -6, 2.0 ** -8, 2.0 ** -10, 2.0 ** -12, 2.0 ** -14, 2.0 ** -16)


def write(rows: list[dict], name: str) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with open(ROOT / "results" / name, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)


def compare(images: dict, msas: dict) -> list[dict]:
    rows = []
    for name, image in images.items():
        keys = KeyBundle(123)
        output = owner_encode(image, msas[name]["rect"], keys, "auto")
        candidates = output.stats["predictor_candidates"]
        rows.append({
            "image": name,
            **{f"{row['method']}_bits": int(row["bit_length"]) for row in candidates},
            "rcan_guard_bits": next(int(row["guard_bits"]) for row in candidates if row["method"] == "rcan"),
            "selected": output.stats["method"],
            "bpp_free": round(float(output.stats["bpp_free"]), 4),
            "exact": bool(np.array_equal(recover_stage3(output.final_shares, keys), image)),
        })
    return rows


def guard_test(images: dict, msas: dict) -> tuple[list[dict], list[dict]]:
    rows, sweep = [], []
    threads = torch.get_num_threads()
    for name, image in images.items():
        keys = KeyBundle(123)
        output = owner_encode(image, msas[name]["rect"], keys, "rcan")
        low = get_lr(output.masked)
        owner = rcan_float(low, RCAN_WEIGHTS, "cpu")
        expected = round_guess(owner, low)
        torch.set_num_threads(1)
        one_thread = rcan_float(low, RCAN_WEIGHTS, "cpu")
        torch.set_num_threads(threads)
        row = {
            "image": name,
            "cpu_1_thread_pixels_differ": int(np.count_nonzero(round_guess(one_thread, low) != expected)),
            "guard_positions": int.from_bytes(make_guard(owner)[:4], "big"),
            "guard_bytes": int(output.stats["guard_bytes"]),
        }
        if torch.cuda.is_available():
            gpu = rcan_float(low, RCAN_WEIGHTS, "cuda")
            row["float_max_difference"] = float(np.abs(gpu.astype(np.float64) - owner).max())
            row["gpu_pixels_differ_without_guard"] = int(np.count_nonzero(round_guess(gpu, low) != expected))
            row["gpu_pixels_differ_with_guard"] = int(np.count_nonzero(apply_guard(gpu, low, make_guard(owner)) != expected))
            original = pss.pipeline.rcan_values
            pss.pipeline.rcan_values = lambda values: rcan_float(values, RCAN_WEIGHTS, "cuda")
            try:
                recovered = recover_stage3(output.final_shares, keys)
                row["gpu_receiver"] = "exact" if np.array_equal(recovered, image) else "wrong image"
            except (ReconstructionError, InvalidKeyError):
                row["gpu_receiver"] = "stopped by self-check"
            finally:
                pss.pipeline.rcan_values = original
            for eps in EPS_SWEEP:
                guard = make_guard(owner, eps)
                sweep.append({
                    "image": name,
                    "eps": eps,
                    "guard_bytes": len(guard),
                    "gpu_exact": bool(np.array_equal(apply_guard(gpu, low, guard), expected)),
                })
        rows.append(row)
    return rows, sweep


def main() -> None:
    if not rcan_available():
        raise SystemExit(f"needs torch and {RCAN_WEIGHTS}")
    images = load_bundled_images(ROOT)
    msas = load_reference_msas(ROOT)
    write(compare(images, msas), "E23_rcan_compare.csv")
    rows, sweep = guard_test(images, msas)
    write(rows, "E26_rcan_guard.csv")
    if sweep:
        write(sweep, "E26_guard_sweep.csv")


if __name__ == "__main__":
    main()
