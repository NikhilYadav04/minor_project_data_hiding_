from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pss.batch import load_bundled_images, load_reference_msas
from pss.keys import KeyBundle
from pss.pipeline import owner_encode

VAL_IMAGES = 20
PIXELS = 512 * 512
METHODS = ("bilinear", "edge_directed", "med", "two_pass", "rcan", "rcan2")


def free_space(bits: np.ndarray, len_sa: int) -> np.ndarray:
    code_pairs = np.ceil(np.ceil(bits / 8) / 2)
    return 7 - 8 * (code_pairs + len_sa) / PIXELS


def main() -> None:
    name, image = next(iter(load_bundled_images(ROOT).items()))
    stats = owner_encode(image, load_reference_msas(ROOT)[name]["rect"], KeyBundle(123), "bilinear").stats
    len_sa = int(stats["LEN_SA"])
    check = free_space(np.array([float(stats["BITLEN_C"])]), len_sa)[0]
    print(f"formula check on {name}: {check:.6f} against pipeline {stats['bpp_paper']:.6f}")

    with open(ROOT / "results" / "E29_two_pass_bossbase.csv", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if int(row["image"]) >= VAL_IMAGES]
    bits = {m: np.array([float(row[f"{m}_bits"]) for row in rows]) for m in METHODS}
    simple = np.minimum(np.minimum(bits["bilinear"], bits["edge_directed"]), bits["med"])
    print(f"photos {len(rows)} (the {VAL_IMAGES} validation photos are left out)")
    for label, low, high in (("rcan2 vs rcan", bits["rcan2"], bits["rcan"]), ("rcan2 vs best simple", bits["rcan2"], simple),
                             ("rcan2 vs edge_directed", bits["rcan2"], bits["edge_directed"]), ("rcan vs best simple", bits["rcan"], simple),
                             ("rcan vs edge_directed", bits["rcan"], bits["edge_directed"])):
        print(f"{label}: {100 * (high.sum() - low.sum()) / high.sum():.2f}% smaller, smaller on {(low < high).sum()} of {len(rows)}")
    saving = 100 * (bits["rcan"] - bits["rcan2"]) / bits["rcan"]
    print(f"rcan2 vs rcan per photo: mean {saving.mean():.2f}%, median {np.median(saving):.2f}%, min {saving.min():.2f}%, max {saving.max():.2f}%")

    table = []
    for method in METHODS:
        room = free_space(bits[method], len_sa)
        table.append({"method": method, "photos": len(rows), "mean_bits": round(float(bits[method].mean())), "bpp_mean": round(float(room.mean()), 4),
                      **{f"bpp_{key}": round(float(np.percentile(room, q)), 4) for key, q in (("min", 0), ("q1", 25), ("median", 50), ("q3", 75), ("max", 100))}})
        print(table[-1])
    with open(ROOT / "results" / "E32_heldout_summary.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)


if __name__ == "__main__":
    main()
