from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

GICA_WEIGHTS = Path(__file__).resolve().parent.parent / "models" / "gica_gen.pt"
WINDOW = 256

_models: dict[str, nn.Module] = {}


def _same_padding(x: torch.Tensor, ksize: int) -> torch.Tensor:
    total = ksize - 1
    first = total // 2
    return F.pad(x, (first, total - first, first, total - first))


def _patches(x: torch.Tensor, ksize: int, stride: int) -> torch.Tensor:
    rows, cols = x.shape[2], x.shape[3]
    pad_rows = max(0, ((rows + stride - 1) // stride - 1) * stride + ksize - rows)
    pad_cols = max(0, ((cols + stride - 1) // stride - 1) * stride + ksize - cols)
    top, left = pad_rows // 2, pad_cols // 2
    x = F.pad(x, (left, pad_cols - left, top, pad_rows - top))
    return F.unfold(x, kernel_size=ksize, stride=stride)


class Block(nn.Module):
    def __init__(self, cin: int, cout: int, ksize: int = 3, stride: int = 1, padding: int = 1, rate: int = 1, activation: str = "elu"):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, ksize, stride, padding=padding, dilation=rate)
        self.activation = {"elu": nn.ELU(), "relu": nn.ReLU(), "none": None}[activation]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        return self.activation(x) if self.activation else x


class ContextualAttention(nn.Module):
    def __init__(self, ksize: int = 3, rate: int = 2, fuse_k: int = 3, scale: float = 10.0):
        super().__init__()
        self.ksize, self.rate, self.fuse_k, self.scale = ksize, rate, fuse_k, scale

    def forward(self, f: torch.Tensor, b: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        channels = b.shape[1]
        kernel = 2 * self.rate
        raw_w = _patches(b, kernel, self.rate).view(1, channels, kernel, kernel, -1).permute(0, 4, 1, 2, 3)[0]
        f = F.interpolate(f, scale_factor=1.0 / self.rate, mode="nearest")
        b = F.interpolate(b, scale_factor=1.0 / self.rate, mode="nearest")
        fh, fw, bh, bw = f.shape[2], f.shape[3], b.shape[2], b.shape[3]
        w = _patches(b, self.ksize, 1).view(1, channels, self.ksize, self.ksize, -1).permute(0, 4, 1, 2, 3)[0]
        mask = F.interpolate(mask, scale_factor=1.0 / (4 * self.rate), mode="nearest")
        m = _patches(mask, self.ksize, 1).view(1, 1, self.ksize, self.ksize, -1).permute(0, 4, 1, 2, 3)[0]
        mm = (m.mean(dim=(1, 2, 3), keepdim=True) == 0.0).float().permute(1, 0, 2, 3)

        k = self.fuse_k
        fuse = torch.eye(k).view(1, 1, k, k)
        w_normed = w / torch.sqrt((w.pow(2) + 1e-4).sum(dim=(1, 2, 3), keepdim=True))
        y = F.conv2d(_same_padding(f, self.ksize), w_normed)
        y = y.view(1, 1, bh * bw, fh * fw)
        y = F.conv2d(_same_padding(y, k), fuse)
        y = y.contiguous().view(1, bh, bw, fh, fw).permute(0, 2, 1, 4, 3)
        y = y.contiguous().view(1, 1, bh * bw, fh * fw)
        y = F.conv2d(_same_padding(y, k), fuse)
        y = y.contiguous().view(1, bw, bh, fw, fh).permute(0, 2, 1, 4, 3).contiguous()
        y = y.view(1, bh * bw, fh, fw)
        y = F.softmax(y * mm * self.scale, dim=1) * mm
        return F.conv_transpose2d(y, raw_w, stride=self.rate, padding=1) / 4.0


class CoarseGenerator(nn.Module):
    def __init__(self, cin: int = 3, c: int = 32):
        super().__init__()
        self.conv1 = Block(cin + 2, c, 5, 1, 2)
        self.conv2_downsample = Block(c, c * 2, 3, 2, 1)
        self.conv3 = Block(c * 2, c * 2)
        self.conv4_downsample = Block(c * 2, c * 4, 3, 2, 1)
        self.conv5 = Block(c * 4, c * 4)
        self.conv6 = Block(c * 4, c * 4)
        self.conv7_atrous = Block(c * 4, c * 4, 3, 1, 2, 2)
        self.conv8_atrous = Block(c * 4, c * 4, 3, 1, 4, 4)
        self.conv9_atrous = Block(c * 4, c * 4, 3, 1, 8, 8)
        self.conv10_atrous = Block(c * 4, c * 4, 3, 1, 16, 16)
        self.conv11 = Block(c * 4, c * 4)
        self.conv12 = Block(c * 4, c * 4)
        self.conv13 = Block(c * 4, c * 2)
        self.conv14 = Block(c * 2, c * 2)
        self.conv15 = Block(c * 2, c)
        self.conv16 = Block(c, c // 2)
        self.conv17 = Block(c // 2, cin, activation="none")

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = torch.cat([x, torch.ones_like(mask), mask], dim=1)
        for name in ("conv1", "conv2_downsample", "conv3", "conv4_downsample", "conv5", "conv6",
                     "conv7_atrous", "conv8_atrous", "conv9_atrous", "conv10_atrous", "conv11", "conv12"):
            x = getattr(self, name)(x)
        x = self.conv14(self.conv13(F.interpolate(x, scale_factor=2, mode="nearest")))
        x = self.conv17(self.conv16(self.conv15(F.interpolate(x, scale_factor=2, mode="nearest"))))
        return x.clamp(-1.0, 1.0)


class FineGenerator(nn.Module):
    def __init__(self, cin: int = 3, c: int = 32):
        super().__init__()
        self.conv1 = Block(cin + 2, c, 5, 1, 2)
        self.conv2_downsample = Block(c, c, 3, 2, 1)
        self.conv3 = Block(c, c * 2)
        self.conv4_downsample = Block(c * 2, c * 2, 3, 2, 1)
        self.conv5 = Block(c * 2, c * 4)
        self.conv6 = Block(c * 4, c * 4)
        self.conv7_atrous = Block(c * 4, c * 4, 3, 1, 2, 2)
        self.conv8_atrous = Block(c * 4, c * 4, 3, 1, 4, 4)
        self.conv9_atrous = Block(c * 4, c * 4, 3, 1, 8, 8)
        self.conv10_atrous = Block(c * 4, c * 4, 3, 1, 16, 16)
        self.pmconv1 = Block(cin + 2, c, 5, 1, 2)
        self.pmconv2_downsample = Block(c, c, 3, 2, 1)
        self.pmconv3 = Block(c, c * 2)
        self.pmconv4_downsample = Block(c * 2, c * 4, 3, 2, 1)
        self.pmconv5 = Block(c * 4, c * 4)
        self.pmconv6 = Block(c * 4, c * 4, activation="relu")
        self.contextul_attention = ContextualAttention()
        self.pmconv9 = Block(c * 4, c * 4)
        self.pmconv10 = Block(c * 4, c * 4)
        self.allconv11 = Block(c * 8, c * 4)
        self.allconv12 = Block(c * 4, c * 4)
        self.allconv13 = Block(c * 4, c * 2)
        self.allconv14 = Block(c * 2, c * 2)
        self.allconv15 = Block(c * 2, c)
        self.allconv16 = Block(c, c // 2)
        self.allconv17 = Block(c // 2, cin, activation="none")

    def forward(self, xin: torch.Tensor, coarse: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        xnow = torch.cat([coarse * mask + xin * (1.0 - mask), torch.ones_like(mask), mask], dim=1)
        x = xnow
        for name in ("conv1", "conv2_downsample", "conv3", "conv4_downsample", "conv5", "conv6",
                     "conv7_atrous", "conv8_atrous", "conv9_atrous", "conv10_atrous"):
            x = getattr(self, name)(x)
        hallucinated = x
        x = xnow
        for name in ("pmconv1", "pmconv2_downsample", "pmconv3", "pmconv4_downsample", "pmconv5", "pmconv6"):
            x = getattr(self, name)(x)
        x = self.pmconv10(self.pmconv9(self.contextul_attention(x, x, mask)))
        x = self.allconv12(self.allconv11(torch.cat([hallucinated, x], dim=1)))
        x = self.allconv14(self.allconv13(F.interpolate(x, scale_factor=2, mode="nearest")))
        x = self.allconv17(self.allconv16(self.allconv15(F.interpolate(x, scale_factor=2, mode="nearest"))))
        return x.clamp(-1.0, 1.0)


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.coarse_generator = CoarseGenerator()
        self.fine_generator = FineGenerator()

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.fine_generator(x, self.coarse_generator(x, mask), mask)


def load_gica(weights: Path) -> nn.Module:
    key = str(weights)
    if key not in _models:
        state = torch.load(weights, map_location="cpu", weights_only=True)
        model = Generator()
        model.load_state_dict({name.removeprefix("module."): value for name, value in state.items()})
        _models[key] = model.eval()
    return _models[key]


def gica_inpaint(image: np.ndarray, mask: np.ndarray, weights: Path | None = None) -> np.ndarray:
    values = np.asarray(image, dtype=np.uint8)
    hole = np.asarray(mask) > 0
    if not hole.any():
        return values.copy()
    m, n = values.shape
    if m < WINDOW or n < WINDOW:
        raise ValueError(f"gica needs an image of at least {WINDOW} x {WINDOW}")
    rows, cols = np.nonzero(hole)
    top = int(np.clip((rows.min() + rows.max() + 1) // 2 - WINDOW // 2, 0, m - WINDOW))
    left = int(np.clip((cols.min() + cols.max() + 1) // 2 - WINDOW // 2, 0, n - WINDOW))
    if rows.min() < top or cols.min() < left or rows.max() >= top + WINDOW or cols.max() >= left + WINDOW:
        raise ValueError(f"gica needs the hole to fit inside a {WINDOW} x {WINDOW} window")

    crop = values[top : top + WINDOW, left : left + WINDOW]
    window = hole[top : top + WINDOW, left : left + WINDOW]
    x = torch.from_numpy(crop.astype(np.float32) / 127.5 - 1.0).expand(1, 3, WINDOW, WINDOW)
    h = torch.from_numpy(window.astype(np.float32))[None, None]
    with torch.no_grad():
        out = load_gica(weights or GICA_WEIGHTS)(x * (1.0 - h), h)
    filled = np.clip(np.rint((out.mean(dim=1)[0].numpy() + 1.0) * 127.5), 0, 255).astype(np.uint8)

    result = values.copy()
    target = result[top : top + WINDOW, left : left + WINDOW]
    target[window] = filled[window]
    return result
