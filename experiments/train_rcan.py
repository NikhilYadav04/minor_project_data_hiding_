from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pss.huffman import compress_residuals
from pss.predictor import predict, residual, residual_sequence
from pss.rcan import RCAN, predict_rcan

PATCH = 96
BATCH = 16
VAL_IMAGES = 20


def load_images(folder: Path) -> tuple[np.ndarray, np.ndarray]:
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in {".pgm", ".png", ".bmp", ".tif", ".tiff"})
    random.Random(0).shuffle(files)
    images = np.stack([cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in files])
    split = int(len(images) * 0.8)
    return images[:split], images[split:]


def sample_batch(images: np.ndarray, rng: np.random.Generator, size: int) -> torch.Tensor:
    picks = rng.integers(0, len(images), size)
    h, w = images.shape[1:]
    tops = rng.integers(0, (h - PATCH) // 2 + 1, size) * 2
    lefts = rng.integers(0, (w - PATCH) // 2 + 1, size) * 2
    crops = np.stack([images[i, t:t + PATCH, l:l + PATCH] for i, t, l in zip(picks, tops, lefts)])
    return torch.from_numpy(crops.astype(np.float32) / 255.0)[:, None]


def mean_abs_error(model: RCAN, images: np.ndarray, device: str) -> float:
    model.eval()
    errors = []
    with torch.no_grad():
        for image in images:
            hr = torch.from_numpy(image.astype(np.float32) / 255.0)[None, None].to(device)
            errors.append((model(hr[..., 0::2, 0::2]) - hr).abs().mean().item())
    model.train()
    return float(np.mean(errors)) * 255.0 * 4 / 3


def baseline_error(images: np.ndarray, method: str) -> float:
    errors = [np.abs(image.astype(np.int32) - predict(image[0::2, 0::2], method).astype(np.int32)).mean() for image in images]
    return float(np.mean(errors)) * 4 / 3


def compressed_bits(image: np.ndarray, prediction: np.ndarray) -> int:
    return int(compress_residuals(residual_sequence(residual(image, prediction))).bit_length)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--out", type=Path, default=Path("models/rcan_x2_gray.pt"))
    parser.add_argument("--overfit", action="store_true")
    parser.add_argument("--groups", type=int, default=5)
    parser.add_argument("--blocks", type=int, default=5)
    parser.add_argument("--cosine", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()

    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train, val = load_images(args.data)
    val = val[:VAL_IMAGES]
    print(f"device {device}, train {len(train)}, val {len(val)}, image size {train.shape[1:]}")

    model = RCAN(args.groups, args.blocks).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps, eta_min=1e-6) if args.cosine else None
    print(f"parameters {sum(p.numel() for p in model.parameters()):,}")

    if args.overfit:
        batch = sample_batch(train, rng, 4).to(device)
        for step in range(1001):
            loss = F.l1_loss(model(batch[..., 0::2, 0::2]), batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if step % 100 == 0:
                print(f"overfit step {step} loss {loss.item() * 255 * 4 / 3:.3f}")
        return

    print(f"edge_directed mean abs error {baseline_error(val, 'edge_directed'):.3f}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = args.out.with_suffix(".state")
    if args.resume and checkpoint.exists():
        state = torch.load(checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if schedule:
            schedule.load_state_dict(state["schedule"])
        first, best = state["step"], state["best"]
        rng = np.random.default_rng(first)
        print(f"resumed at step {first}, best {best:.3f}")
    else:
        first, best = 0, mean_abs_error(model, val, device)
        print(f"step 0 val mean abs error {best:.3f}")
        torch.save(model.state_dict(), args.out)
    start = time.time()
    for step in range(first + 1, args.steps + 1):
        batch = sample_batch(train, rng, BATCH).to(device)
        loss = F.l1_loss(model(batch[..., 0::2, 0::2]), batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if schedule:
            schedule.step()
        if step % 1000 == 0:
            error = mean_abs_error(model, val, device)
            if error < best:
                best = error
                torch.save(model.state_dict(), args.out)
            state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step, "best": best}
            state["schedule"] = schedule.state_dict() if schedule else None
            torch.save(state, checkpoint.with_suffix(".tmp"))
            checkpoint.with_suffix(".tmp").replace(checkpoint)
            print(f"step {step} train {loss.item() * 255 * 4 / 3:.3f} val {error:.3f} best {best:.3f} {time.time() - start:.0f}s", flush=True)

    rcan_bits = [compressed_bits(image, predict_rcan(image[0::2, 0::2], args.out, device)) for image in val]
    edge_bits = [compressed_bits(image, predict(image[0::2, 0::2], "edge_directed")) for image in val]
    print(f"compressed bits on {len(val)} val images: rcan {np.mean(rcan_bits):,.0f}, edge_directed {np.mean(edge_bits):,.0f}")
    print(f"rcan smaller on {sum(a < b for a, b in zip(rcan_bits, edge_bits))} of {len(val)} images")
    if args.compare:
        old_bits = [compressed_bits(image, predict_rcan(image[0::2, 0::2], args.compare, device)) for image in val]
        saving = 100 * (sum(old_bits) - sum(rcan_bits)) / sum(old_bits)
        wins = sum(a < b for a, b in zip(rcan_bits, old_bits))
        print(f"{args.compare}: {np.mean(old_bits):,.0f} bits, new model {saving:.2f}% smaller, smaller on {wins} of {len(val)}")


if __name__ == "__main__":
    main()
