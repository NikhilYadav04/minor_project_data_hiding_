"""How far the integrity tags and the threshold actually stretch.

The baseline experiments damage one share. That is the friendliest possible case: three clean
shares remain and the owner never has to decide what to do with a rejected one. This module sweeps
every subset of up to ``n - 1`` damaged shares, so the point where recovery stops is measured rather
than asserted, and it measures the keyed tag as a defence rather than assuming it is strong.
"""

from __future__ import annotations

import itertools

import numpy as np

from .auth import auth_message, auth_tag, verify_share
from .config import N, R
from .embed import set_auth_tag
from .keys import KeyBundle
from .pipeline import recover_available

TAG_BITS = 32


def damage_share(share: np.ndarray, pixels: int = 5, seed: int = 0) -> np.ndarray:
    """Flip ``pixels`` pseudo-random pixels, the cheapest way to break a share."""
    result = np.asarray(share, dtype=np.uint8).copy()
    rng = np.random.default_rng(int(seed))
    rows = rng.integers(0, result.shape[0], size=int(pixels))
    columns = rng.integers(0, result.shape[1], size=int(pixels))
    result[rows, columns] ^= 0xFF
    return result


def message_changed(before: np.ndarray, after: np.ndarray, share_index: int) -> bool:
    """Whether a modification reaches the bytes the integrity tag covers.

    Extraction can itself fail on a damaged header, which counts as a change: the receiver can no
    longer read what it is supposed to read.
    """
    try:
        return auth_message(after, share_index) != auth_message(before, share_index)
    except Exception:
        return True


def in_scope_damage(share: np.ndarray, share_index: int, seed: int = 0) -> np.ndarray:
    """A modification that provably changes the tagged bytes, for testing the tag itself."""
    rng = np.random.default_rng(int(seed))
    for attempt in range(256):
        candidate = damage_share(share, pixels=1, seed=int(rng.integers(1 << 30)))
        if message_changed(share, candidate, share_index):
            return candidate
    raise RuntimeError("no single-pixel edit reached the tagged bytes")


def robustness_sweep(
    shares,
    keys: KeyBundle,
    method: str = "edge_directed",
    original: np.ndarray | None = None,
    r: int = R,
    n: int = N,
    max_damaged: int | None = None,
    pixels: int = 5,
) -> list[dict]:
    """Damage every subset of up to ``max_damaged`` shares and record what the receiver can still do.

    Recovery is only attempted when enough clean shares survive, so the rows separate two different
    failures: the tags missing a tamper, and the threshold simply running out of shares.
    """
    arrays = [np.asarray(share, dtype=np.uint8) for share in shares]
    count = len(arrays)
    if max_damaged is None:
        max_damaged = count - 1
    rows: list[dict] = []
    for damaged_count in range(0, min(int(max_damaged), count - 1) + 1):
        for damaged in itertools.combinations(range(count), damaged_count):
            marked = set(damaged)
            trial = [
                damage_share(share, pixels, seed=9000 + index) if index in marked else share.copy()
                for index, share in enumerate(arrays)
            ]
            valid = [index for index, share in enumerate(trial) if verify_share(share, index, keys.auth_seed(index))]
            undamaged = [index for index in range(count) if index not in marked]
            changed = {index: message_changed(arrays[index], trial[index], index) for index in marked}
            accepted = set(valid)
            row = {
                "damaged_count": int(damaged_count),
                "damaged_indexes": list(damaged),
                "valid_indexes": valid,
                "valid_count": len(valid),
                "tampered_accepted": len([index for index in marked if index in accepted]),
                "in_scope_tampers": sum(changed.values()),
                "in_scope_missed": len([index for index, was_changed in changed.items() if was_changed and index in accepted]),
                "out_of_scope_tampers": len([was_changed for was_changed in changed.values() if not was_changed]),
                "clean_rejected": len([index for index in undamaged if index not in accepted]),
                "enough_shares": len(valid) >= int(r),
                "stage3_exact": None,
                "error": None,
            }
            if row["enough_shares"] and original is not None:
                try:
                    recovered, _ = recover_available(trial, keys, method, 3, r=r, n=n)
                    row["stage3_exact"] = bool(np.array_equal(recovered, original))
                except Exception as exc:  # a failed recovery is a result, not a crash
                    row["error"] = type(exc).__name__
            rows.append(row)
    return rows


def tag_strength(
    share: np.ndarray,
    share_index: int,
    keys: KeyBundle,
    trials: int = 2048,
    seed: int = 0,
) -> dict:
    """Measure what the keyed tag is worth, and state the bound it comes with.

    The tamper used here is one that provably changes the tagged bytes, so a guess that lands is a
    genuine forgery rather than an out-of-scope edit. The tag is a keyed BLAKE2s digest truncated to
    32 bits: a blind guess succeeds with probability 2^-32 and a chosen-message collision search
    needs roughly 2^16 attempts. That is enough to stop honest receivers and accidental edits, not
    enough to stop a determined attacker who can query the tag oracle.
    """
    key = keys.auth_seed(share_index)
    tampered = in_scope_damage(share, share_index, seed=seed)
    rng = np.random.default_rng(seed)
    accepted = 0
    for _ in range(int(trials)):
        guess = int(rng.integers(0, 1 << TAG_BITS, dtype=np.uint64))
        if verify_share(set_auth_tag(tampered, guess), share_index, key):
            accepted += 1
    original_tag = auth_tag(np.asarray(share, dtype=np.uint8), share_index, key)
    return {
        "tag_bits": TAG_BITS,
        "guess_trials": int(trials),
        "guess_accepts": int(accepted),
        "expected_accepts": int(trials) / (1 << TAG_BITS),
        "blind_guess_success": 1.0 / (1 << TAG_BITS),
        "birthday_search_attempts": 2 ** (TAG_BITS // 2),
        "replayed_tag_rejected": not verify_share(set_auth_tag(tampered, original_tag), share_index, key),
    }
