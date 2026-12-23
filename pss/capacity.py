"""How much a share can really carry, measured against the area it protects.

Equation 15 puts the ceiling at 7 bits per pixel: every share pixel contributes the
seven expandable bits of its 2x4 block, and the payload plus the authentication tag
come off that number. Anything the owner protects is paid for out of the same purse,
so embedding capacity is not a constant of the scheme - it is a curve over how much of
the image was peeled off. This module walks that curve with real encodes, so the
ceiling, the paper's 5 bpp claim, and the point where protection exhausts capacity are
all measured rather than asserted.
"""

from __future__ import annotations

import math

import numpy as np

from .config import N, R
from .exceptions import CapacityError
from .keys import KeyBundle
from .pipeline import owner_encode, recover_stage3

CEILING_BPP = 7.0  # Eq. 15: seven usable bits per share pixel
CLAIM_BPP = 5.0  # Section IV reports the scheme as the only compared method above 5 bpp
DEFAULT_FRACTIONS = (0.0, 0.005, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 0.85, 0.965)


def rect_for_fraction(shape: tuple[int, int], fraction: float, margin: int = 8) -> tuple[int, int, int, int] | None:
    """A 3:2 rectangle covering ``fraction`` of the image, kept inside its borders.

    ``fraction`` of zero means no MSA at all, which is the pure ceiling reference.
    """
    if fraction <= 0:
        return None
    height, width = shape
    area = max(1, round(float(fraction) * height * width))
    box_height = min(height - margin, max(2, round(math.sqrt(area * 1.5))))
    box_width = min(width - margin, max(1, math.ceil(area / box_height)))
    return (margin, margin, box_height, box_width)


def capacity_envelope(
    image: np.ndarray,
    keys: KeyBundle | None = None,
    method: str = "edge_directed",
    r: int = R,
    n: int = N,
    inpainting_method: str = "telea",
    fractions: tuple[float, ...] = DEFAULT_FRACTIONS,
    verify: bool = True,
    coding: str = "single",
) -> dict:
    """Encode the same image once per protected fraction and report the room left."""
    bundle = keys or KeyBundle(2026)
    rows = []
    for fraction in fractions:
        rect = rect_for_fraction(image.shape, float(fraction))
        row = {
            "fraction": float(fraction),
            "protected_percent": round(100.0 * float(fraction), 3),
            "protected_pixels": 0 if rect is None else int(rect[2] * rect[3]),
            "rect": rect,
        }
        try:
            output = owner_encode(image, rect, bundle, method, r=r, n=n, inpainting_method=inpainting_method, coding=coding)
        except CapacityError as exc:
            rows.append({**row, "fits": False, "code_bytes": None, "msa_bytes": None, "free_bytes": 0,
                         "bpp_paper": None, "bpp_free": None, "exact": None, "error": str(exc)})
            continue
        stats = output.stats
        selected = str(stats.get("method", method))
        pixels = int(image.size)
        rows.append({
            **row,
            "fits": True,
            "code_bytes": int(stats["LEN_SC"]),
            "msa_bytes": int(stats["LEN_SA"]),
            "free_bytes": int(stats["free_bytes"]),
            "bpp_paper": float(stats["bpp_paper"]),
            "bpp_free": float(stats["bpp_free"]),
            # Eq. 15's rate decomposes into the two streams the shares must carry.
            "msa_cost_bpp": 8.0 * int(stats["LEN_SA"]) / pixels,
            "code_cost_bpp": 8.0 * int(stats["LEN_SC"]) / pixels,
            "exact": None if not verify else bool(np.array_equal(
                recover_stage3(output.final_shares, bundle, selected, r, n), image
            )),
            "error": None,
        })
    return {"pixels": int(np.asarray(image).size), "method": method, "rows": rows, **summarise(rows)}


def summarise(rows: list[dict]) -> dict:
    fitting = [row for row in rows if row["fits"]]
    if not fitting:
        return {"measured_points": 0, "ceiling_violations": 0, "exact_recoveries": 0}
    highest = max(row["bpp_paper"] for row in fitting)
    above_claim = [row["fraction"] for row in fitting if row["bpp_free"] >= CLAIM_BPP]
    overflow = [row["fraction"] for row in rows if not row["fits"]]
    charged = [row for row in fitting if row["protected_pixels"] > 0]
    return {
        "measured_points": len(fitting),
        "refused_points": len(rows) - len(fitting),
        "ceiling_bpp": CEILING_BPP,
        "claim_bpp": CLAIM_BPP,
        "max_bpp_paper": highest,
        "headroom_bits": CEILING_BPP - highest,
        "ceiling_violations": sum(1 for row in fitting if row["bpp_paper"] > CEILING_BPP + 1e-9),
        "largest_fraction_above_claim": max(above_claim) if above_claim else None,
        "smallest_refused_fraction": min(overflow) if overflow else None,
        "exact_recoveries": sum(1 for row in fitting if row["exact"]),
        "free_room_drop": fitting[0]["bpp_free"] - fitting[-1]["bpp_free"],
        "free_room_declines": fitting[-1]["bpp_free"] <= fitting[0]["bpp_free"],
        "floor_bpp_free": min(row["bpp_free"] for row in fitting),
        # Each protected pixel contributes a byte to the MSA stream, and the stream is
        # pair-shared, so Eq. 15 predicts four bits of room spent per protected pixel.
        "msa_bits_per_protected_pixel": float(np.mean([
            8.0 * row["msa_bytes"] / row["protected_pixels"] for row in charged
        ])) if charged else None,
    }
