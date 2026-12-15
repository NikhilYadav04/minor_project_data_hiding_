from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pss.guard import round_guess
from pss.predictor import PASS_TWO_WEIGHTS, RCAN_WEIGHTS, predict
from pss.rcan import PassTwo, pass_two_float, rcan_float
from pss.two_pass import fill_rule
from train_rcan import BATCH, PATCH, VAL_IMAGES, compressed_bits, load_images


def sample(images: np.ndarray, rng: np.random.Generator, size: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    picks = rng.integers(0, len(images), size)
    h, w = images.shape[1:]
    tops = rng.integers(0, (h - PATCH) // 2 + 1, size) * 2
    lefts = rng.integers(0, (w - PATCH) // 2 + 1, size) * 2
    crops = np.stack([images[i, t:t + PATCH, l:l + PATCH] for i, t, l in zip(picks, tops, lefts)])
    bases = np.stack([fill_rule(crop) for crop in crops])
    to_tensor = lambda a: torch.from_numpy(a.astype(np.float32) / 255.0)[:, None].to(device)
    return to_tensor(bases), to_tensor(crops)


def side_error(guess: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    difference = (guess - truth).abs()
    return (difference[..., 0::2, 1::2].mean() + difference[..., 1::2, 0::2].mean()) / 2


def validate(model: PassTwo, images: np.ndarray, device: str) -> tuple[float, float]:
    model.eval()
    net, rule = [], []
    with torch.no_grad():
        for image in images:
            base = torch.from_numpy(fill_rule(image).astype(np.float32) / 255.0)[None, None].to(device)
            truth = torch.from_numpy(image.astype(np.float32) / 255.0)[None, None].to(device)
            net.append(side_error(model(base), truth).item())
            rule.append(side_error(base, truth).item())
    model.train()
    return float(np.mean(net)) * 255.0, float(np.mean(rule)) * 255.0


def two_pass_guess(image: np.ndarray, weights: Path, device: str) -> np.ndarray:
    low = image[0::2, 0::2]
    values = pass_two_float(fill_rule(image), weights, device)
    values[1::2, 1::2] = rcan_float(low, RCAN_WEIGHTS, device)[1::2, 1::2]
    return round_guess(values, low)


def integer_two_pass(image: np.ndarray) -> np.ndarray:
    guess = fill_rule(image)
    guess[1::2, 1::2] = predict(image[0::2, 0::2], "edge_directed")[1::2, 1::2]
    return guess


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--out", type=Path, default=PASS_TWO_WEIGHTS)
    parser.add_argument("--overfit", action="store_true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--cosine", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train, val = load_images(args.data)
    val = val[:VAL_IMAGES]
    print(f"device {device}, train {len(train)}, val {len(val)}, image size {train.shape[1:]}")

    model = PassTwo().to(device)
    if args.resume:
        model.load_state_dict(torch.load(args.resume, map_location=device, weights_only=True))
        print(f"resumed from {args.resume}")
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps, eta_min=1e-6) if args.cosine else None
    print(f"parameters {sum(p.numel() for p in model.parameters()):,}")

    if args.overfit:
        base, truth = sample(train, rng, 4, device)
        for step in range(1001):
            loss = side_error(model(base), truth)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if step % 100 == 0:
                print(f"overfit step {step} side-pixel error {loss.item() * 255:.3f}")
        return

    best, rule = validate(model, val, device)
    print(f"step 0 val side-pixel error {best:.3f} (simple rule {rule:.3f})")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.out)
    start = time.time()
    for step in range(1, args.steps + 1):
        base, truth = sample(train, rng, BATCH, device)
        loss = side_error(model(base), truth)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if schedule:
            schedule.step()
        if step % 1000 == 0:
            error, _ = validate(model, val, device)
            if error < best:
                best = error
                torch.save(model.state_dict(), args.out)
            print(f"step {step} train {loss.item() * 255:.3f} val {error:.3f} best {best:.3f} lr {optimizer.param_groups[0]['lr']:.1e} {time.time() - start:.0f}s")

    totals = {"edge_directed": 0, "rcan": 0, "two_pass": 0, "rcan2": 0}
    wins = 0
    for image in val:
        low = image[0::2, 0::2]
        row = {
            "edge_directed": compressed_bits(image, predict(low, "edge_directed")),
            "rcan": compressed_bits(image, round_guess(rcan_float(low, RCAN_WEIGHTS, device), low)),
            "two_pass": compressed_bits(image, integer_two_pass(image)),
            "rcan2": compressed_bits(image, two_pass_guess(image, args.out, device)),
        }
        wins += row["rcan2"] < row["rcan"]
        for key in totals:
            totals[key] += row[key]
    print("compressed bits on val images: " + ", ".join(f"{k} {v / len(val):,.0f}" for k, v in totals.items()))
    print(f"rcan2 smaller than rcan on {wins} of {len(val)} images, total saving {100 * (totals['rcan'] - totals['rcan2']) / totals['rcan']:.2f}%")


if __name__ == "__main__":
    main()
