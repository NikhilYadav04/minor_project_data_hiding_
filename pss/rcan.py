from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .guard import round_guess


class ChannelAttention(nn.Module):
    def __init__(self, feats: int, reduction: int = 16):
        super().__init__()
        self.body = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(feats, feats // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(feats // reduction, feats, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.body(x)


class RCAB(nn.Module):
    def __init__(self, feats: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(feats, feats, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(feats, feats, 3, padding=1),
            ChannelAttention(feats),
        )

    def forward(self, x):
        return x + self.body(x)


class ResidualGroup(nn.Module):
    def __init__(self, feats: int, blocks: int):
        super().__init__()
        self.body = nn.Sequential(*[RCAB(feats) for _ in range(blocks)], nn.Conv2d(feats, feats, 3, padding=1))

    def forward(self, x):
        return x + self.body(x)


class RCAN(nn.Module):
    def __init__(self, groups: int = 5, blocks: int = 5, feats: int = 64):
        super().__init__()
        self.head = nn.Conv2d(1, feats, 3, padding=1)
        self.body = nn.Sequential(*[ResidualGroup(feats, blocks) for _ in range(groups)], nn.Conv2d(feats, feats, 3, padding=1))
        self.tail = nn.Sequential(nn.Conv2d(feats, 4 * feats, 3, padding=1), nn.PixelShuffle(2), nn.Conv2d(feats, 1, 3, padding=1))

    def forward(self, low):
        x = self.head(low - 0.5)
        high = F.interpolate(low, scale_factor=2, mode="nearest") + self.tail(x + self.body(x))
        high = high.clone()
        high[..., 0::2, 0::2] = low
        return high


class PassTwo(nn.Module):
    def __init__(self, groups: int = 3, blocks: int = 5, feats: int = 64):
        super().__init__()
        self.head = nn.Conv2d(4, feats, 3, padding=1)
        self.body = nn.Sequential(*[ResidualGroup(feats, blocks) for _ in range(groups)], nn.Conv2d(feats, feats, 3, padding=1))
        self.tail = nn.Conv2d(feats, 2, 3, padding=1)
        nn.init.zeros_(self.tail.weight)
        nn.init.zeros_(self.tail.bias)

    def forward(self, base):
        x = self.head(F.pixel_unshuffle(base, 2) - 0.5)
        fix = self.tail(x + self.body(x))
        high = base.clone()
        high[..., 0::2, 1::2] = base[..., 0::2, 1::2] + fix[:, 0:1]
        high[..., 1::2, 0::2] = base[..., 1::2, 0::2] + fix[:, 1:2]
        return high


def rcan_size(names) -> dict[str, int]:
    parts = [name.split(".") for name in names]
    groups = {int(p[1]) for p in parts if p[0] == "body" and p[2] == "body"}
    blocks = {int(p[3]) for p in parts if p[0] == "body" and p[2] == "body" and p[4] == "body"}
    return {"groups": len(groups), "blocks": len(blocks)}


_models: dict[tuple[str, str], nn.Module] = {}


def _load(kind, weights: Path, device: str) -> nn.Module:
    key = (str(weights), device)
    if key not in _models:
        state = torch.load(weights, map_location=device, weights_only=True)
        model = kind(**rcan_size(state)) if kind is RCAN else kind()
        model.load_state_dict(state)
        _models[key] = model.to(device).eval()
    return _models[key]


def load_rcan(weights: Path, device: str = "cpu") -> RCAN:
    return _load(RCAN, weights, device)


def load_pass_two(weights: Path, device: str = "cpu") -> PassTwo:
    return _load(PassTwo, weights, device)


def _run(model: nn.Module, image: np.ndarray, device: str) -> np.ndarray:
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    x = torch.from_numpy(np.asarray(image, dtype=np.uint8).astype(np.float32) / 255.0)[None, None].to(device)
    with torch.no_grad():
        return model(x)[0, 0].cpu().numpy() * np.float32(255.0)


def rcan_float(low: np.ndarray, weights: Path, device: str = "cpu") -> np.ndarray:
    return _run(load_rcan(weights, device), low, device)


def pass_two_float(base: np.ndarray, weights: Path, device: str = "cpu") -> np.ndarray:
    return _run(load_pass_two(weights, device), base, device)


def predict_rcan(low: np.ndarray, weights: Path, device: str = "cpu") -> np.ndarray:
    return round_guess(rcan_float(low, weights, device), np.asarray(low, dtype=np.uint8))
