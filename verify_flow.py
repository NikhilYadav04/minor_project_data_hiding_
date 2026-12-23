"""Run the whole PSS flow on one image and print a PASS/FAIL checklist.

Usage:
    python verify_flow.py data/images/sailboat.png
    python verify_flow.py path/to/your_photo.jpg --rect 200 200 80 60 --seed 7
"""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

from pss.cli import load_gray512
from pss.embed import hider_embed, hider_extract
from pss.exceptions import InsufficientSharesError
from pss.keys import KeyBundle
from pss.metrics import entropy
from pss.pipeline import owner_encode, recover_available


def check(label: str, ok: bool) -> bool:
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}")
    return ok


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify the full PSS flow on one image")
    parser.add_argument("image")
    parser.add_argument("--rect", nargs=4, type=int, default=[300, 300, 60, 40], metavar=("TOP", "LEFT", "HEIGHT", "WIDTH"))
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--method", default="auto", choices=["bilinear", "edge_directed", "med", "rcan_style", "two_pass", "rcan", "rcan2", "auto"])
    parser.add_argument("--coding", default="areas", choices=["single", "areas"])
    parser.add_argument("--out", default="verify_out")
    args = parser.parse_args()

    image = load_gray512(args.image)
    keys = KeyBundle(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = []

    print("\n1. Owner creates shares")
    owner = owner_encode(image, tuple(args.rect), keys, args.method, coding=args.coding)
    method = str(owner.stats["method"])
    shares = owner.final_shares
    print(f"  predictor = {method}, free room = {owner.stats['free_bytes']:,} bytes/share, bpp = {owner.stats['bpp_free']:.3f}")
    results.append(check("4 shares created, each 512 x 512", len(shares) == 4 and all(s.shape == (512, 512) for s in shares)))
    results.append(check("shares look random (entropy > 7.99)", all(entropy(s) > 7.99 for s in shares)))

    print("\n2. Every 3-share combination recovers all stages exactly")
    lr_expected = owner.masked[0::2, 0::2]
    for combo in combinations(range(4), 3):
        subset = [shares[i] for i in combo]
        s1, _ = recover_available(subset, keys, method, stage=1, indexes=combo)
        s2, _ = recover_available(subset, keys, method, stage=2, indexes=combo)
        s3, _ = recover_available(subset, keys, method, stage=3, indexes=combo)
        ok = np.array_equal(s1, lr_expected) and np.array_equal(s2, owner.masked) and np.array_equal(s3, image)
        results.append(check(f"shares {[i + 1 for i in combo]}: Stage 1, 2, 3 exact", ok))

    print("\n3. Tampering and missing shares")
    tampered = [s.copy() for s in shares]
    tampered[1][0, 0] ^= 0xFF  # change one protected pixel in share 2
    image3, used = recover_available(tampered, keys, method, stage=3)
    results.append(check(f"share 2 tampered -> excluded, used shares {[i + 1 for i in used]}, still exact", 1 not in used and np.array_equal(image3, image)))

    image3, used = recover_available([shares[0], shares[2], shares[3]], keys, method, stage=3, indexes=[0, 2, 3])
    results.append(check("share 2 missing -> recovered exactly from 1, 3, 4", np.array_equal(image3, image)))

    try:
        recover_available([shares[0], shares[1]], keys, method, stage=1, indexes=[0, 1])
        results.append(check("only 2 shares -> refused", False))
    except InsufficientSharesError:
        results.append(check("only 2 shares -> refused", True))

    try:
        recover_available(shares, KeyBundle(args.seed + 1), method, stage=3)
        results.append(check("wrong master key -> refused", False))
    except InsufficientSharesError:
        results.append(check("wrong master key -> refused", True))

    print("\n4. Data hider")
    message = b"Timestamp 2026-10-25, operator NY"
    embedded = hider_embed(shares[0], message, keys.dh_seed(0))
    results.append(check("hidden text extracted correctly", hider_extract(embedded, keys.dh_seed(0)) == message))
    image3, _ = recover_available([embedded, shares[1], shares[2]], keys, method, stage=3, indexes=[0, 1, 2])
    results.append(check("image still exact after hiding text", np.array_equal(image3, image)))
    try:
        hider_extract(embedded, keys.dh_seed(0) + 1)
        results.append(check("wrong data-hider key -> refused", False))
    except Exception:
        results.append(check("wrong data-hider key -> refused", True))

    cv2.imwrite(str(out / "original.png"), image)
    cv2.imwrite(str(out / "masked.png"), owner.masked)
    cv2.imwrite(str(out / "stage1_lr.png"), lr_expected)
    for index, share in enumerate(shares, 1):
        cv2.imwrite(str(out / f"share_{index}.png"), share)
    final, _ = recover_available(shares, keys, method, stage=3)
    cv2.imwrite(str(out / "stage3_recovered.png"), final)

    passed = sum(results)
    print(f"\nResult: {passed}/{len(results)} checks passed. Images saved in {out.resolve()}")
    raise SystemExit(0 if passed == len(results) else 1)


if __name__ == "__main__":
    main()
