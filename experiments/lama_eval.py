from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from gica_eval import box_mask, label, view
from pss.batch import load_bundled_images, load_reference_msas
from pss.inpainting import inpaint
from pss.keys import KeyBundle
from pss.lama import LAMA_ONNX, lama_session
from pss.pipeline import owner_encode, recover_stage3

EXTRA_BOXES = 3


def methods() -> list[str]:
    names = ["telea", "contextual"]
    if importlib.util.find_spec("torch") and (ROOT / "models" / "gica_gen.pt").exists():
        names.append("gica")
    return names + ["lama"]


def perceptual():
    if importlib.util.find_spec("lpips") is None:
        return None
    import lpips
    import torch

    model = lpips.LPIPS(net="alex", verbose=False)

    def score(a: np.ndarray, b: np.ndarray) -> float:
        to = lambda x: torch.from_numpy(x.astype(np.float32) / 127.5 - 1.0).expand(1, 3, *x.shape)
        with torch.no_grad():
            return float(model(to(a), to(b)).item())

    return score


def random_box(rng: np.random.Generator, shape: tuple[int, int], height: int, width: int) -> tuple[int, int, int, int]:
    top = int(rng.integers(0, (shape[0] - height) // 2 + 1)) * 2
    left = int(rng.integers(0, (shape[1] - width) // 2 + 1)) * 2
    return top, left, height, width


def measure(image: np.ndarray, rect, method: str, score) -> tuple[dict, np.ndarray]:
    top, left, height, width = rect
    filled = inpaint(image, box_mask(image.shape, rect), method)
    truth = image[top : top + height, left : left + width]
    guess = filled[top : top + height, left : left + width]
    error = np.abs(guess.astype(np.float64) - truth)
    mse = float(np.mean(error ** 2))
    row = {
        "fill": method,
        "box_mean_abs_error": round(float(error.mean()), 3),
        "box_psnr_db": round(10 * np.log10(255.0 ** 2 / mse), 3) if mse else float("inf"),
    }
    if score:
        row["box_lpips"] = round(score(guess, truth), 4)
    return row, filled


def write(rows: list[dict], name: str) -> None:
    with open(ROOT / "results" / name, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def summary(rows: list[dict], title: str) -> None:
    print(title)
    for method in dict.fromkeys(r["fill"] for r in rows):
        chosen = [r for r in rows if r["fill"] == method]
        line = f"  {method:11s} error {np.mean([r['box_mean_abs_error'] for r in chosen]):6.2f}  psnr {np.mean([r['box_psnr_db'] for r in chosen]):6.2f} dB"
        if "box_lpips" in chosen[0]:
            line += f"  lpips {np.mean([r['box_lpips'] for r in chosen]):.4f}"
        print(line + f"  ({len(chosen)} boxes)")


def bundled(score) -> None:
    images, msas = load_bundled_images(ROOT), load_reference_msas(ROOT)
    rng = np.random.default_rng(0)
    rows, figure = [], []
    for name, image in images.items():
        reference = tuple(msas[name]["rect"])
        boxes = [reference] + [random_box(rng, image.shape, reference[2], reference[3]) for _ in range(EXTRA_BOXES)]
        tiles = [label(view(image, reference), f"{name}: original")]
        for number, rect in enumerate(boxes):
            for method in methods():
                row, filled = measure(image, rect, method, score)
                row = {"image": name, "box": "reference" if number == 0 else f"random {number}", **row}
                if number == 0:
                    keys = KeyBundle(123)
                    output = owner_encode(image, rect, keys, "auto", inpainting_method=method)
                    best = min(output.stats["predictor_candidates"], key=lambda t: int(t["bit_length"]) + int(t["guard_bits"]))
                    row["code_bits"] = int(best["bit_length"]) + int(best["guard_bits"])
                    row["predictor"] = output.stats["method"]
                    row["exact"] = bool(np.array_equal(recover_stage3(output.final_shares, keys), image))
                    tiles.append(label(view(filled, rect), method))
                rows.append(row)
                print(row)
        figure.append(np.hstack(tiles))
    width = max(r.shape[1] for r in figure)
    figure = [np.pad(r, ((0, 8), (0, width - r.shape[1])), constant_values=255) for r in figure]
    cv2.imwrite(str(ROOT / "results" / "E30_lama_fill.png"), np.vstack(figure))
    write(rows, "E30_lama_bundled.csv")
    summary([r for r in rows if r["box"] == "reference"], "reference boxes (8)")
    summary(rows, "all boxes on the bundled images")
    reference = [r for r in rows if r["box"] == "reference"]
    for method in methods():
        chosen = [r for r in reference if r["fill"] == method]
        print(f"  {method:11s} code bits {sum(r['code_bits'] for r in chosen):,}, exact {sum(r['exact'] for r in chosen)} of {len(chosen)}")


def bossbase(data: Path, limit: int, score) -> None:
    from train_rcan import load_images

    _, test = load_images(data)
    rng = np.random.default_rng(1)
    rows = []
    for number, image in enumerate(test[:limit]):
        rect = random_box(rng, image.shape, int(rng.integers(20, 49)) * 2, int(rng.integers(20, 49)) * 2)
        for method in methods():
            row, _ = measure(image, rect, method, score)
            rows.append({"image": number, "box": rect, **row})
        if (number + 1) % 50 == 0:
            print(f"{number + 1} images")
    write(rows, "E30_lama_bossbase.csv")
    summary(rows, f"BOSSbase test photos ({limit}), one random 40-96 pixel box each")
    for method in methods():
        if method == "lama":
            continue
        pairs = [(a, b) for a, b in zip([r for r in rows if r["fill"] == "lama"], [r for r in rows if r["fill"] == method])]
        line = f"  lama vs {method}: lower error on {sum(a['box_mean_abs_error'] < b['box_mean_abs_error'] for a, b in pairs)} of {len(pairs)}"
        if score:
            line += f", lower lpips on {sum(a['box_lpips'] < b['box_lpips'] for a, b in pairs)} of {len(pairs)}"
        print(line)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["bundled", "boss"])
    parser.add_argument("--data", type=Path)
    parser.add_argument("--limit", type=int, default=200)
    args = parser.parse_args()
    session = lama_session(LAMA_ONNX)
    print("lama inputs", [(i.name, i.shape, i.type) for i in session.get_inputs()], "outputs", [(o.name, o.shape, o.type) for o in session.get_outputs()])
    print("fills", methods())
    score = perceptual()
    print("lpips", "on" if score else "off (pip install lpips)")
    if args.mode == "bundled":
        bundled(score)
    else:
        bossbase(args.data, args.limit, score)


if __name__ == "__main__":
    main()
