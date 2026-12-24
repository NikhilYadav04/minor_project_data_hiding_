from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from heldout_summary import VAL_IMAGES, free_space

LEN_SA = 1204
PAPER = (4.5241, 5.3112, 5.6007, 5.9033, 6.4888)


def summary(rows) -> None:
    total = {key: np.array([row[key] for row in rows], dtype=np.float64) for key in rows[0] if key.endswith("_bits")}
    for method in ("edge_directed", "rcan", "rcan2"):
        total[f"{method}_smaller_bits"] = np.minimum(total[f"{method}_single_bits"], total[f"{method}_areas_bits"])
    base = total["rcan_single_bits"]
    print(f"images {len(rows)}, guard included, compared with RCAN and one Huffman table")
    for key, values in total.items():
        room = np.percentile(free_space(values, LEN_SA), (0, 25, 50, 75, 100))
        print(f"{key:26s} {values.sum():15,.0f}  {100 * (base.sum() - values.sum()) / base.sum():6.2f}% smaller, on {(values < base).sum()} images, bpp " + " ".join(f"{v:.4f}" for v in room))
    print("paper Fig. 12                                                             bpp " + " ".join(f"{v:.4f}" for v in PAPER))
    gain = total["rcan2_single_bits"] - total["rcan2_smaller_bits"]
    print(f"keeping the smaller format on rcan2: {100 * gain.sum() / total['rcan2_single_bits'].sum():.2f}% smaller, on {(gain > 0).sum()} of {len(rows)}")
    checked = [row["decoded_exact"] for row in rows if row.get("decoded_exact") in (True, False)]
    print(f"decoded exactly: {sum(checked)} of {len(checked)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--decode-check", type=int, default=200)
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if args.summary:
        summary(pd.read_csv(ROOT / "results" / "E33_area_code_bossbase.csv").to_dict("records"))
        return
    from pss.area_code import areas_bit_length, compress_areas, decompress_areas
    from pss.guard import make_guard, round_guess
    from pss.huffman import compress_residuals
    from pss.predictor import RCAN_WEIGHTS, predict, residual, residual_sequence
    from pss.rcan import rcan_float
    from two_pass_eval import cuda, network_values, write
    from train_rcan import load_images

    device = "cuda" if cuda() else "cpu"
    _, test = load_images(args.data)
    test = test[VAL_IMAGES:]
    if args.limit:
        test = test[: args.limit]
    print(f"device {device}, test images {len(test)}", flush=True)
    rows, start = [], time.time()
    for number, image in enumerate(test):
        low = image[0::2, 0::2]
        row = {"image": number + VAL_IMAGES}
        rcan, rcan2 = rcan_float(low, RCAN_WEIGHTS, device), network_values(image, device)
        guesses = {
            "edge_directed": (predict(low, "edge_directed"), 0),
            "rcan": (round_guess(rcan, low), 8 * len(make_guard(rcan))),
            "rcan2": (round_guess(rcan2, low), 8 * len(make_guard(rcan2))),
        }
        for method, (guess, guard_bits) in guesses.items():
            errors = residual(image, guess)
            row[f"{method}_single_bits"] = int(compress_residuals(residual_sequence(errors)).bit_length) + guard_bits
            row[f"{method}_areas_bits"] = areas_bit_length(errors, low) + guard_bits
            if method == "rcan2" and number < args.decode_check:
                encoded = compress_areas(errors, low)
                row["decoded_exact"] = bool(encoded.bit_length == areas_bit_length(errors, low) and np.array_equal(decompress_areas(encoded.bits, low), errors))
        rows.append(row)
        if (number + 1) % 100 == 0:
            print(f"{number + 1} images {time.time() - start:.0f}s", flush=True)
    write(rows, "E33_area_code_bossbase.csv")

    summary(rows)


if __name__ == "__main__":
    main()
