"""Wall-clock cost of the pipeline, measured instead of asserted.

Section IV-D of the paper claims encryption is O(n) and decryption is O(n log2 n).
Standing behind that needs two numbers: how long each phase of one run takes, and
whether growth across image sizes really follows the claimed curves. This module
produces both from the shipped code path, so the experiments and the dashboard quote
the same measurements.
"""

from __future__ import annotations

import math
import time

import numpy as np

from .config import R
from .keys import KeyBundle
from .pipeline import owner_encode, recover_stage1, recover_stage2, recover_stage3

OWNER_PHASES = ("t_inpaint", "t_predict", "t_compress", "t_share", "t_embed")


def _timed(call, runs: int) -> tuple[float, float, object]:
    result = None
    values = []
    for _ in range(runs):
        start = time.perf_counter()
        result = call()
        values.append(time.perf_counter() - start)
    mean = float(np.mean(values))
    std = float(np.std(values, ddof=1)) if runs > 1 else 0.0
    return mean, std, result


def _spread(values: list[float]) -> float:
    """Coefficient of variation: how far a model's constant-cost assumption drifts."""
    mean = math.fsum(values) / len(values)
    if mean == 0.0:
        return float("nan")
    return float(np.std(values)) / mean


def _slope(pixels: list[float], milliseconds: list[float]) -> float:
    if len(pixels) < 2:
        return float("nan")
    return float(np.polyfit(np.log2(pixels), np.log2([max(value, 1e-9) for value in milliseconds]), 1)[0])


def ramp(size: int) -> np.ndarray:
    y, x = np.indices((size, size))
    return ((x * 7 + y * 13 + (x * y) % 31) % 256).astype(np.uint8)


def measure_run(image: np.ndarray, keys: KeyBundle, method: str | None = None, rect=None, runs: int = 3,
                msa_mode: str = "manual", inpainting_method: str = "telea", coding: str = "single") -> dict:
    """Time one owner encode and each receiver stage against the shares it produces."""
    encode = method or "edge_directed"
    seconds, std, output = _timed(
        lambda: owner_encode(image, rect, keys, encode, msa_mode=msa_mode, inpainting_method=inpainting_method, coding=coding), runs
    )
    shares = output.final_shares
    used_method = str(output.stats.get("method", encode))
    r = int(output.stats.get("r", R))
    indexes = list(range(r))

    stages = {
        "stage1": _timed(lambda: recover_stage1([shares[i] for i in indexes], indexes, keys, used_method, r, len(shares)), runs)[:2],
        "stage2": _timed(lambda: recover_stage2(shares, keys, used_method, r, len(shares)), runs)[:2],
        "stage3": _timed(lambda: recover_stage3(shares, keys, used_method, r, len(shares)), runs)[:2],
    }
    receiver_total = sum(mean for mean, _ in stages.values())
    return {
        "pixels": int(image.size),
        "method": used_method,
        "runs": runs,
        "owner_phases_ms": {phase: float(output.stats[phase]) * 1000.0 for phase in OWNER_PHASES if phase in output.stats},
        "encode_ms": seconds * 1000.0,
        "encode_ms_std": std * 1000.0,
        "stages_ms": {stage: {"mean": mean * 1000.0, "std": deviation * 1000.0} for stage, (mean, deviation) in stages.items()},
        "receiver_total_ms": receiver_total * 1000.0,
        "owner_ms_per_kpx": seconds * 1e6 / image.size,
        "receiver_ms_per_kpx": receiver_total * 1e6 / image.size,
    }


def scaling_curve(sizes=(128, 256, 512), keys: KeyBundle | None = None, method: str = "edge_directed", runs: int = 1) -> dict:
    """Measure how owner encoding and full recovery grow with the pixel count."""
    bundle = keys or KeyBundle(2026)
    rows = []
    for size in sizes:
        image = ramp(int(size))
        encode_seconds, _, output = _timed(lambda: owner_encode(image, None, bundle, method), runs)
        stage_seconds, _, _ = _timed(lambda: recover_stage3(output.final_shares, bundle, method), runs)
        rows.append({
            "size": int(size),
            "pixels": int(image.size),
            "encode_ms": encode_seconds * 1000.0,
            "stage3_ms": stage_seconds * 1000.0,
        })
    return {"rows": rows, **compare_models(rows)}


def compare_models(rows: list[dict]) -> dict:
    """Fit both paper models to the same points and report which one holds up."""
    pixels = [float(row["pixels"]) for row in rows]
    encode = [float(row["encode_ms"]) for row in rows]
    recover = [float(row["stage3_ms"]) for row in rows]
    model_exponents = {
        "O(n)": _slope(pixels, pixels),
        "O(n log2 n)": _slope(pixels, [n * math.log2(n) for n in pixels]),
    }
    return {
        "encode_exponent": _slope(pixels, encode),
        "recover_exponent": _slope(pixels, recover),
        "model_exponents": model_exponents,
        "encryption_models": {
            "O(n)": _spread([ms / n for ms, n in zip(encode, pixels)]),
            "O(n log2 n)": _spread([ms / (n * math.log2(n)) for ms, n in zip(encode, pixels)]),
        },
        "decryption_models": {
            "O(n)": _spread([ms / n for ms, n in zip(recover, pixels)]),
            "O(n log2 n)": _spread([ms / (n * math.log2(n)) for ms, n in zip(recover, pixels)]),
        },
    }
