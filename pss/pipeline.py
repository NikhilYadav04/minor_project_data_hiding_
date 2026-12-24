from __future__ import annotations

import hashlib
import struct
import time
from dataclasses import dataclass

import numpy as np

from .config import HEADER_BYTES, N, R, validate_image_shape
from .embed import embed_core, extract_core, expand_share, extract_shared
from .area_code import areas_bit_length, compress_areas, decompress_areas, is_area_code
from .auth import find_valid_shares, require_valid_share, stamp_share
from .deep_models import model_metadata
from .exceptions import InsufficientSharesError, InvalidKeyError, ReconstructionError
from .guard import apply_guard, make_guard, round_guess
from .huffman import compress_residuals, decompress_residuals, pack_bits, pad_bits, residuals_bit_length
from .keys import KeyBundle
from .msa import prepare_msa, restore_msa, select_adaptive_rect
from .predictor import get_lr, method_from_id, method_id, neural_methods, predict, rcan_values, rebuild_residual, residual, residual_sequence
from .sharing import recover_pairs, share_pairs
from .two_pass import TWO_PASS_METHODS, owner_guess, receiver_guess


@dataclass
class OwnerOutput:
    final_shares: list[np.ndarray]
    expanded_shares: list[np.ndarray]
    masked: np.ndarray
    stats: dict


CODINGS = ("single", "areas")
PREDICTOR_CANDIDATES = ("bilinear", "edge_directed", "med", "two_pass")


def masked_check(masked: np.ndarray, keys: KeyBundle) -> int:
    key = struct.pack(">Q", keys.stream_seed("check"))
    digest = hashlib.blake2s(np.asarray(masked, dtype=np.uint8).tobytes(), key=key, digest_size=4).digest()
    return int.from_bytes(digest, "big")


def _guess(low: np.ndarray, method: str, image: np.ndarray) -> tuple[np.ndarray, bytes]:
    if method in TWO_PASS_METHODS:
        return owner_guess(image, low, method)
    if method == "rcan":
        values = rcan_values(low)
        return round_guess(values, low), make_guard(values)
    return predict(low, method), b""


def _shortest(errors: np.ndarray, low: np.ndarray, coding: str) -> tuple[str, int]:
    single = residuals_bit_length(residual_sequence(errors))
    if coding == "areas":
        areas = areas_bit_length(errors, low)
        if areas < single:
            return "areas", areas
    return "single", single


def _select_predictor(masked: np.ndarray, low: np.ndarray, coding: str = "single") -> tuple[str, list[dict[str, float | str]]]:
    """Choose the predictor with the smallest compressed residual stream."""
    trials: list[dict[str, float | str]] = []
    candidates = PREDICTOR_CANDIDATES + neural_methods()
    for order, candidate in enumerate(candidates):
        prediction, guard = _guess(low, candidate, masked)
        errors = residual(masked, prediction)
        sequence = residual_sequence(errors)
        _, bit_length = _shortest(errors, low, coding)
        trials.append({
            "method": candidate,
            "bit_length": int(bit_length),
            "guard_bits": 8 * len(guard),
            "mean_abs_residual": float(np.mean(np.abs(sequence))),
            "order": order,
        })
    best = min(trials, key=lambda row: (int(row["bit_length"]) + int(row["guard_bits"]), float(row["mean_abs_residual"]), int(row["order"])))
    return str(best["method"]), trials


def _check_share_shapes(shares) -> tuple[int, int]:
    if not shares:
        raise InsufficientSharesError("no shares were supplied")
    arrays = [np.asarray(share, dtype=np.uint8) for share in shares]
    shape = arrays[0].shape
    validate_image_shape(shape)
    if any(array.shape != shape for array in arrays):
        raise ValueError("all shares must have the same shape")
    return shape


def owner_encode(
    img: np.ndarray,
    rect: tuple[int, int, int, int] | None,
    keys: KeyBundle,
    method: str = "edge_directed",
    r: int = R,
    n: int = N,
    msa_mode: str = "manual",
    inpainting_method: str = "telea",
    coding: str = "single",
) -> OwnerOutput:
    image = np.asarray(img, dtype=np.uint8)
    validate_image_shape(image.shape)
    if not 2 <= r <= n:
        raise ValueError("require 2 <= r <= n")
    if n > 255:
        raise ValueError("at most 255 shares are supported")
    if coding not in CODINGS:
        raise ValueError("coding must be 'single' or 'areas'")
    timings = {}
    if msa_mode == "manual":
        selected_rect = rect
    elif msa_mode in {"auto_texture", "auto_edge", "auto_saliency"}:
        if rect is None:
            dimensions = (60, 40)
        else:
            dimensions = (int(rect[2]), int(rect[3]))
        selected_rect = select_adaptive_rect(image, msa_mode.removeprefix("auto_"), *dimensions)
    else:
        raise ValueError("msa_mode must be 'manual', 'auto_texture', 'auto_edge', or 'auto_saliency'")
    start = time.perf_counter()
    msa = prepare_msa(image, selected_rect, keys.stream_seed("K_sc"), inpainting_method)
    timings["t_inpaint"] = time.perf_counter() - start

    requested_method = method
    start = time.perf_counter()
    low = get_lr(msa.masked)
    predictor_candidates: list[dict[str, float | str]] = []
    if method == "auto":
        method, predictor_candidates = _select_predictor(msa.masked, low, coding)
    high, guard = _guess(low, method, msa.masked)
    errors = residual(msa.masked, high)
    sequence = residual_sequence(errors)
    timings["t_predict"] = time.perf_counter() - start

    start = time.perf_counter()
    coding_used, _ = _shortest(errors, low, coding)
    compressed = compress_areas(errors, low) if coding_used == "areas" else compress_residuals(sequence)
    C_bits = pad_bits(compressed.bits, 16)
    C_bytes = pack_bits(C_bits)
    if guard:
        C_bytes = np.concatenate((C_bytes, np.frombuffer(guard + b"\0" * (len(guard) % 2), dtype=np.uint8)))
    timings["t_compress"] = time.perf_counter() - start

    start = time.perf_counter()
    lr_pairs = low.reshape(-1, 2)
    sc_pairs = C_bytes.reshape(-1, 2)
    sa_pairs = msa.pairs
    shared_lr = share_pairs(lr_pairs, keys.lr_keys(len(lr_pairs), n), r, n, keys.rng_coeff("L"))
    # The extension makes the code and MSA streams recoverable from any
    # threshold subset, so one damaged or missing share does not block
    # masked/original recovery.
    shared_sc = share_pairs(sc_pairs, keys.code_keys(len(sc_pairs), n), r, n, keys.rng_coeff("C"))
    shared_sa = share_pairs(sa_pairs, keys.msa_keys(len(sa_pairs), n), r, n, keys.rng_coeff("A")) if len(sa_pairs) else np.empty((n, 0), dtype=np.uint8)
    timings["t_share"] = time.perf_counter() - start

    start = time.perf_counter()
    expanded_shares = []
    final_shares = []
    low_shape = (image.shape[0] // 2, image.shape[1] // 4)
    predictor_id = method_id(method)
    check = masked_check(msa.masked, keys)
    for share_index in range(n):
        low_share = shared_lr[share_index].reshape(low_shape)
        expanded = expand_share(low_share, keys.rng_fill(share_index))
        final = embed_core(expanded, shared_sc[share_index], shared_sa[share_index], compressed.bit_length, predictor_id, check)
        final = stamp_share(final, share_index, keys.auth_seed(share_index))
        expanded_shares.append(expanded)
        final_shares.append(final)
    timings["t_embed"] = time.perf_counter() - start

    total_pixels = image.size
    capacity = 7 * total_pixels // 8
    len_sc = len(shared_sc[0])
    len_sa = len(shared_sa[0])
    free_bytes = capacity - HEADER_BYTES - len_sc - len_sa
    timings.update(
        {
            "LEN_SC": len_sc,
            "LEN_SA": len_sa,
            "BITLEN_C": compressed.bit_length,
            "guard_bytes": len(guard),
            "bpp_paper": (7 * total_pixels - 8 * len_sc - 8 * len_sa) / total_pixels,
            "bpp_free": max(0, 8 * (free_bytes - 8) / total_pixels),
            "free_bytes": free_bytes,
            "method": method,
            "requested_method": requested_method,
            "predictor_selection": "automatic" if requested_method == "auto" else "manual",
            "predictor_candidates": predictor_candidates,
            "seed": keys.master_seed,
            "r": int(r),
            "n": int(n),
            "msa_mode": msa_mode,
            "inpainting_method": inpainting_method,
            "coding": coding,
            "coding_used": coding_used,
            "predictor_backend": "integer" if method in {"bilinear", "edge_directed", "med"} else "rcan_style_fixed_point" if method in {"rcan_style", "rcan_lite"} else "rcan_neural" if method in {"rcan", "rcan2"} else "two_pass_integer" if method == "two_pass" else "adaptive_integer",
            "model_metadata": model_metadata() if method in {"rcan_style", "rcan_lite"} else {"predictor_id": f"{predictor_id:08x}"} if method in {"rcan", "rcan2"} else None,
            "msa_top": -1 if selected_rect is None else selected_rect[0],
            "msa_left": -1 if selected_rect is None else selected_rect[1],
            "msa_height": 0 if selected_rect is None else selected_rect[2],
            "msa_width": 0 if selected_rect is None else selected_rect[3],
        }
    )
    return OwnerOutput(final_shares, expanded_shares, msa.masked, timings)


def recover_stage1(shares, idx, keys: KeyBundle, method: str = "edge_directed", r: int = R, n: int = N) -> np.ndarray:
    selected = list(shares) if len(shares) == len(idx) else [shares[i] for i in idx]
    if len(selected) < r:
        raise InsufficientSharesError(f"Stage 1 requires {r} shares")
    shape = _check_share_shapes(selected)
    for share, share_index in zip(selected, idx):
        require_valid_share(share, share_index, keys.auth_seed(share_index))
    arrays = [extract_shared(np.asarray(share, dtype=np.uint8)) for share in selected]
    pairs = recover_pairs(np.stack([array.reshape(-1) for array in arrays]), idx, keys.lr_keys(arrays[0].size, n), r)
    return pairs.reshape(-1).reshape(shape[0] // 2, shape[1] // 2)


def _recover_code(shares, indexes, keys: KeyBundle, r: int = R, n: int = N) -> tuple[np.ndarray, dict]:
    shape = _check_share_shapes(shares)
    if len(shares) != r or len(indexes) != r:
        raise InsufficientSharesError(f"code recovery requires {r} valid shares")
    for share, index in zip(shares, indexes):
        require_valid_share(share, index, keys.auth_seed(index))
    core = [extract_core(share) for share in shares]
    infos = [entry[2] for entry in core]
    if any(info["LEN_SC"] != infos[0]["LEN_SC"] or info["BITLEN_C"] != infos[0]["BITLEN_C"] for info in infos):
        raise InvalidKeyError("shares do not agree on compressed-code metadata")
    sc = np.stack([entry[0] for entry in core])
    pairs = recover_pairs(sc, list(indexes), keys.code_keys(len(sc[0]), n), r)
    return pairs.reshape(-1), infos[0]


def _recover_stage2_selected(shares, indexes, keys: KeyBundle, method: str = "edge_directed", r: int = R, n: int = N) -> np.ndarray:
    shape = _check_share_shapes(shares)
    low = recover_stage1(shares, list(indexes), keys, method, r, n)
    code_bytes, info = _recover_code(shares, list(indexes), keys, r, n)
    bits = np.unpackbits(code_bytes, bitorder="big")[: info["BITLEN_C"]]
    if is_area_code(bits):
        errors = decompress_areas(bits, low)
    else:
        errors = rebuild_residual(decompress_residuals(bits, 3 * shape[0] * shape[1] // 4), shape)
    method = method_from_id(info["METHOD_ID"])
    guard = code_bytes[2 * ((info["BITLEN_C"] + 15) // 16):].tobytes()
    if method in TWO_PASS_METHODS:
        prediction = receiver_guess(low, errors, method, guard)
    elif method == "rcan":
        prediction = apply_guard(rcan_values(low), low, guard)
    else:
        prediction = predict(low, method)
    masked = prediction.astype(np.int32) + errors
    if np.any(masked < 0) or np.any(masked > 255):
        raise InvalidKeyError("recovered residuals produce invalid pixels")
    masked = masked.astype(np.uint8)
    if masked_check(masked, keys) != info["CHECK"]:
        raise ReconstructionError("the rebuilt image failed the self-check: the receiver's guess differs from the owner's")
    return masked


def recover_stage2(shares, keys: KeyBundle, method: str = "edge_directed", r: int = R, n: int = N) -> np.ndarray:
    if len(shares) != n:
        raise InsufficientSharesError(f"Stage 2 requires all {n} shares")
    for index, share in enumerate(shares):
        require_valid_share(share, index, keys.auth_seed(index))
    return _recover_stage2_selected(shares[:r], list(range(r)), keys, method, r, n)


def recover_stage3(shares, keys: KeyBundle, method: str = "edge_directed", r: int = R, n: int = N) -> np.ndarray:
    if len(shares) != n:
        raise InsufficientSharesError(f"Stage 3 requires all {n} shares")
    for index, share in enumerate(shares):
        require_valid_share(share, index, keys.auth_seed(index))
    return _recover_stage3_selected(shares[:r], list(range(r)), keys, method, r, n)


def _recover_stage3_selected(shares, indexes, keys: KeyBundle, method: str = "edge_directed", r: int = R, n: int = N) -> np.ndarray:
    masked = _recover_stage2_selected(shares, indexes, keys, method, r, n)
    core = [extract_core(share) for share in shares]
    len_sa = core[0][2]["LEN_SA"]
    if len_sa == 0:
        return masked
    if any(entry[2]["LEN_SA"] != len_sa for entry in core):
        raise InvalidKeyError("shares do not agree on MSA metadata")
    sa = np.stack([entry[1] for entry in core])
    pairs = recover_pairs(sa, list(indexes), keys.msa_keys(len(sa[0]), n), r)
    return restore_msa(masked, pairs, keys.stream_seed("K_sc"))


def recover_selected(shares, indexes, keys: KeyBundle, stage: int, method: str = "edge_directed",
                     r: int = R, n: int = N) -> np.ndarray:
    """Recover from an explicitly chosen threshold subset of shares.

    ``indexes`` carries the original share identities, so a withheld or tampered
    share never shifts the evaluation points of the shares that are supplied.
    """
    if stage not in {1, 2, 3}:
        raise ValueError("stage must be 1, 2, or 3")
    selected = [int(index) for index in indexes]
    if len(shares) != r or len(selected) != r or len(set(selected)) != r:
        raise InsufficientSharesError(f"stage {stage} requires exactly {r} distinct shares")
    if any(index < 0 or index >= n for index in selected):
        raise InsufficientSharesError(f"share index must lie in 0..{n - 1}")
    for share, share_index in zip(shares, selected):
        require_valid_share(share, share_index, keys.auth_seed(share_index))
    if stage == 1:
        return recover_stage1(list(shares), selected, keys, method, r, n)
    if stage == 2:
        return _recover_stage2_selected(shares, selected, keys, method, r, n)
    return _recover_stage3_selected(shares, selected, keys, method, r, n)


def recover_available(shares, keys: KeyBundle, method: str = "edge_directed", stage: int = 3, indexes=None,
                      r: int = R, n: int = N) -> tuple[np.ndarray, list[int]]:
    """Recover using the first valid threshold subset and report usable shares."""
    arrays = list(shares)
    actual_indexes = list(range(len(arrays))) if indexes is None else [int(index) for index in indexes]
    valid_indexes = find_valid_shares(arrays, keys, actual_indexes)
    if len(valid_indexes) < r:
        raise InsufficientSharesError(f"need {r} valid shares; found {len(valid_indexes)}")
    selected_indexes = valid_indexes[:r]
    selected = [arrays[actual_indexes.index(index)] for index in selected_indexes]
    if stage == 1:
        image = recover_stage1(selected, selected_indexes, keys, method, r, n)
    elif stage == 2:
        image = _recover_stage2_selected(selected, selected_indexes, keys, method, r, n)
    elif stage == 3:
        image = _recover_stage3_selected(selected, selected_indexes, keys, method, r, n)
    else:
        raise ValueError("stage must be 1, 2, or 3")
    return image, valid_indexes
