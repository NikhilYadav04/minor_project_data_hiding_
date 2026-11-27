"""The paper's per-image tables, rebuilt by running every bundled image once.

Tables I to III of the paper each carry one column per test image: share statistics,
embedding rate beside the compared schemes, and reconstruction quality. This module runs
the whole pipeline over the bundled substitutes and returns those same columns, with the
paper's quoted rates carried alongside so the two can be read side by side instead of
trusting one hand-picked run.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from .capacity import CLAIM_BPP
from .cli import load_gray512
from .config import N, R
from .keys import KeyBundle
from .metrics import adjacent_correlation, entropy, npcr, psnr, ssim, uaci
from .pipeline import owner_encode, recover_available
from .robustness import in_scope_damage

IMAGE_NAMES = ("airplane", "baboon", "boat", "couple", "elaine", "man", "peppers", "sailboat")

# Paper Table III, "Proposed" row, in bpp. Quoted from the publication, not re-run here.
QUOTED_BPP = {
    "airplane": 5.4867,
    "baboon": 5.1466,
    "boat": 5.0487,
    "couple": 5.1721,
    "elaine": 5.1708,
    "man": 5.4330,
    "peppers": 5.0868,
    "sailboat": 5.2857,
}

IDEAL_NPCR = 99.6094  # Eq. 20 for a pair of unrelated images
IDEAL_UACI = 33.4635  # Eq. 21 for the same pair
DEFAULT_WINDOW = (60, 40)


def load_bundled_images(root: str | Path) -> dict[str, np.ndarray]:
    """Every bundled sample image present on disk, resized to the 512x512 test grid."""
    images = {}
    for name in IMAGE_NAMES:
        path = Path(root) / "data" / "images" / f"{name}.png"
        if path.exists():
            images[name] = load_gray512(path)
    return images


def load_reference_msas(root: str | Path) -> dict[str, dict]:
    """The hand annotation used by E12, as ``{image: {"rect": (t, l, h, w), "note": str}}``.

    Returns nothing when the file is absent so callers fall back to a centred window.
    """
    path = Path(root) / "data" / "reference_msa.json"
    if not path.exists():
        return {}
    document = json.loads(path.read_text(encoding="utf-8"))
    height, width = (int(document["window"][key]) for key in ("height", "width"))
    return {
        name: {"rect": (int(box["top"]), int(box["left"]), height, width), "note": str(box.get("note", ""))}
        for name, box in document["images"].items()
    }


def default_rect(shape: tuple[int, int], window: tuple[int, int] = DEFAULT_WINDOW) -> tuple[int, int, int, int]:
    """A quarter-image window, used when an image carries no annotated MSA."""
    height, width = shape
    return (height // 4, width // 4, min(window[0], height // 4), min(window[1], width // 4))


def _mean(values: list[float]) -> float:
    return float(np.mean(values))


def evaluate_image(
    name: str,
    image: np.ndarray,
    rect: tuple[int, int, int, int] | None = None,
    method: str = "med",
    r: int = R,
    n: int = N,
    seed: int = 2026,
    note: str = "",
) -> dict:
    """Encode, recover and measure one image, returning one table row."""
    keys = KeyBundle(seed)
    box = rect if rect is not None else default_rect(image.shape)
    started = time.perf_counter()
    output = owner_encode(image, box, keys, method, r=r, n=n)
    encode_ms = (time.perf_counter() - started) * 1000.0
    selected = str(output.stats.get("method", method))
    top, left, height, width = box

    stage1, _ = recover_available(output.final_shares, keys, selected, 1, r=r, n=n)
    stage2, _ = recover_available(output.final_shares, keys, selected, 2, r=r, n=n)
    stage3, _ = recover_available(output.final_shares, keys, selected, 3, r=r, n=n)

    damaged = list(output.final_shares)
    damaged_index = min(1, n - 1)
    damaged[damaged_index] = in_scope_damage(damaged[damaged_index], damaged_index, seed=seed)
    resilient, valid = recover_available(damaged, keys, selected, 3, r=r, n=n)

    statistics = [
        {
            "entropy": entropy(share),
            "horizontal_correlation": adjacent_correlation(share, 1),
            "vertical_correlation": adjacent_correlation(share, 0),
            "npcr": npcr(image, share),
            "uaci": uaci(image, share),
        }
        for share in output.final_shares
    ]
    masked_psnr_value = psnr(image, output.masked)
    bpp_paper = float(output.stats["bpp_paper"])
    quoted = QUOTED_BPP.get(name)
    return {
        "image": name,
        "msa_note": note,
        "msa_top": int(top),
        "msa_left": int(left),
        "msa_height": int(height),
        "msa_width": int(width),
        "msa_percent": round(100.0 * height * width / image.size, 3),
        "predictor_selected": selected,
        "bpp_paper": round(bpp_paper, 4),
        "bpp_free": round(float(output.stats["bpp_free"]), 4),
        "above_paper_claim": bool(bpp_paper >= CLAIM_BPP),
        "quoted_bpp": quoted,
        "bpp_delta": None if quoted is None else round(bpp_paper - quoted, 4),
        "share_entropy": round(_mean([row["entropy"] for row in statistics]), 4),
        "share_min": int(min(int(share.min()) for share in output.final_shares)),
        "share_max": int(max(int(share.max()) for share in output.final_shares)),
        "horizontal_correlation": round(_mean([row["horizontal_correlation"] for row in statistics]), 4),
        "vertical_correlation": round(_mean([row["vertical_correlation"] for row in statistics]), 4),
        "npcr": round(_mean([row["npcr"] for row in statistics]), 4),
        "uaci": round(_mean([row["uaci"] for row in statistics]), 4),
        "masked_psnr": None if math.isinf(masked_psnr_value) else round(float(masked_psnr_value), 4),
        "masked_ssim": round(ssim(image, output.masked), 6),
        "stage1_exact": bool(np.array_equal(stage1, output.masked[0::2, 0::2])),
        "stage2_exact": bool(np.array_equal(stage2, output.masked)),
        "stage3_exact": bool(np.array_equal(stage3, image)),
        "tampered_share_detected": len(valid) == n - 1,
        "tampered_recovery_exact": bool(np.array_equal(resilient, image)),
        "encode_ms": round(encode_ms, 2),
    }


def batch_evaluation(
    images: dict[str, np.ndarray],
    msas: dict[str, dict] | None = None,
    method: str = "med",
    r: int = R,
    n: int = N,
    seed: int = 2026,
) -> dict:
    """Run every image in ``images`` once and return the rows plus their aggregate."""
    annotations = msas or {}
    rows = [
        evaluate_image(str(name), image, rect=entry.get("rect"), method=method, r=r, n=n, seed=seed, note=entry.get("note", ""))
        for name, image in images.items()
        for entry in [annotations.get(str(name), {})]
    ]
    return {"rows": rows, "summary": summarise(rows), "predictor": method}


def summarise(rows: list[dict]) -> dict:
    """Average a batch into the handful of numbers a table footer would carry."""
    quoted = [row["quoted_bpp"] for row in rows if row["quoted_bpp"] is not None]
    masked_psnr = [row["masked_psnr"] for row in rows if row["masked_psnr"] is not None]
    return {
        "images": len(rows),
        "stage3_exact": int(sum(bool(row["stage3_exact"]) for row in rows)),
        "all_exact": bool(all(row["stage1_exact"] and row["stage2_exact"] and row["stage3_exact"] for row in rows)),
        "resilient_recoveries": int(sum(bool(row["tampered_recovery_exact"]) for row in rows)),
        "tampered_shares_detected": int(sum(bool(row["tampered_share_detected"]) for row in rows)),
        "mean_bpp_paper": round(_mean([row["bpp_paper"] for row in rows]), 4),
        "mean_quoted_bpp": round(_mean(quoted), 4) if quoted else None,
        "mean_bpp_delta": round(_mean([row["bpp_delta"] for row in rows if row["bpp_delta"] is not None]), 4)
        if quoted
        else None,
        "mean_abs_bpp_delta": round(_mean([abs(row["bpp_delta"]) for row in rows if row["bpp_delta"] is not None]), 4)
        if quoted
        else None,
        "images_above_claim": int(sum(bool(row["above_paper_claim"]) for row in rows)),
        "mean_npcr": round(_mean([row["npcr"] for row in rows]), 4),
        "ideal_npcr": IDEAL_NPCR,
        "mean_uaci": round(_mean([row["uaci"] for row in rows]), 4),
        "ideal_uaci": IDEAL_UACI,
        "mean_share_entropy": round(_mean([row["share_entropy"] for row in rows]), 4),
        "share_min_value": int(min(row["share_min"] for row in rows)),
        "share_max_value": int(max(row["share_max"] for row in rows)),
        "mean_abs_correlation": round(
            _mean([abs(row["horizontal_correlation"]) + abs(row["vertical_correlation"]) for row in rows]), 4
        ),
        "mean_masked_psnr": round(_mean(masked_psnr), 4) if masked_psnr else None,
        "mean_masked_ssim": round(_mean([row["masked_ssim"] for row in rows]), 6),
        "mean_encode_ms": round(_mean([row["encode_ms"] for row in rows]), 2),
    }
