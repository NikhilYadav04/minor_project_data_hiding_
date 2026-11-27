"""What fewer than r shares actually say about the secret.

The paper argues in Section IV-C2 that r-1 shares reveal nothing. This module turns
that argument into a measurement: it enumerates every coefficient tuple consistent
with the held shares, reports the distribution of secret bytes an attacker is left
with, and counts how many of those candidates a further share eliminates.
"""

from __future__ import annotations

import math

import numpy as np

from . import gf256
from .embed import extract_shared


def _lagrange_basis(x_values: np.ndarray) -> np.ndarray:
    """Coefficient vectors of the Lagrange basis over the held evaluation points.

    ``basis[i, k]`` is the degree-``k`` coefficient of ``L_i``, so the degree-``k``
    coefficient of the interpolant is the XOR over ``i`` of ``basis[i, k] * value[i]``.
    """
    points = np.asarray(x_values, dtype=np.uint8)
    held, pairs = points.shape
    basis = np.zeros((held, held, pairs), dtype=np.uint8)
    for index in range(held):
        polynomial = np.zeros((held, pairs), dtype=np.uint8)
        polynomial[0] = 1
        denominator = np.ones(pairs, dtype=np.uint8)
        for other in range(held):
            if other == index:
                continue
            shifted = np.zeros_like(polynomial)
            shifted[1:] = polynomial[:-1]
            polynomial = shifted ^ np.asarray(gf256.mul(polynomial, points[other]), dtype=np.uint8)
            denominator = np.asarray(gf256.mul(denominator, points[index] ^ points[other]), dtype=np.uint8)
        basis[index] = np.asarray(gf256.div(polynomial, denominator), dtype=np.uint8)
    return basis


def _power(x: np.ndarray, exponent: int) -> np.ndarray:
    if exponent == 0:
        return np.ones(x.shape, dtype=np.uint8)
    return np.asarray(gf256.pow(x, exponent), dtype=np.uint8)


def consistent_coefficients(values, x_values) -> np.ndarray:
    """Enumerate the 256 coefficient tuples consistent with ``r - 1`` shares.

    ``values`` and ``x_values`` are both ``(r - 1, P)``. Holding one share short of the
    threshold leaves exactly one coefficient free, so each of the 256 field values for
    the leading coefficient extends to exactly one polynomial through the observed
    points. The result is ``(256, r, P)`` and column ``r - 1`` holds that candidate.
    """
    observed = np.asarray(values, dtype=np.uint8)
    points = np.asarray(x_values, dtype=np.uint8)
    held, pairs = observed.shape
    if points.shape != observed.shape:
        raise ValueError("values and x_values must share their shape")
    basis = _lagrange_basis(points)
    leading_power = np.asarray(gf256.pow(points, held), dtype=np.uint8)
    at_zero = np.zeros((held, pairs), dtype=np.uint8)
    per_candidate = np.zeros((held, pairs), dtype=np.uint8)
    for index in range(held):
        for degree in range(held):
            weight = basis[index, degree]
            at_zero[degree] ^= np.asarray(gf256.mul(weight, observed[index]), dtype=np.uint8)
            per_candidate[degree] ^= np.asarray(gf256.mul(weight, leading_power[index]), dtype=np.uint8)
    candidate = np.arange(256, dtype=np.uint8).reshape(256, 1, 1)
    low = at_zero.reshape(1, held, pairs) ^ np.asarray(
        gf256.mul(candidate, per_candidate.reshape(1, held, pairs)), dtype=np.uint8
    )
    top = np.broadcast_to(candidate, (256, 1, pairs)).astype(np.uint8)
    return np.concatenate((low, top), axis=1)


def _polynomial_values(coefficients, x_values) -> np.ndarray:
    """Evaluate a ``(256, r, P)`` coefficient stack at each row of ``x_values``."""
    points = np.asarray(x_values, dtype=np.uint8)
    result = np.zeros((coefficients.shape[0], points.shape[0], coefficients.shape[2]), dtype=np.uint8)
    for share in range(points.shape[0]):
        for degree in range(coefficients.shape[1]):
            result[:, share, :] ^= np.asarray(
                gf256.mul(coefficients[:, degree, :], _power(points[share], degree)), dtype=np.uint8
            )
    return result


def _histogram(secrets: np.ndarray) -> np.ndarray:
    """Count how often each byte appears across the enumerated candidate secrets."""
    return np.bincount(np.asarray(secrets, dtype=np.uint8).reshape(-1), minlength=256)


def summarise(coefficients, held_values, held_x, witness_values, witness_x, truth) -> dict:
    """Report the attacker's residual uncertainty over one secret byte per pair."""
    secrets = coefficients[:, 0, :]
    observed_truth = np.asarray(truth, dtype=np.uint8)
    witness_row = np.atleast_2d(np.asarray(witness_values, dtype=np.uint8))
    witness_point = np.atleast_2d(np.asarray(witness_x, dtype=np.uint8))
    if witness_row.shape != witness_point.shape:
        raise ValueError("witness values and points must have one row of the shared length")
    rebuilt = _polynomial_values(coefficients, held_x)
    predicted_witness = _polynomial_values(coefficients, witness_point)[:, 0, :]
    surviving = predicted_witness == witness_row[0]
    counts = surviving.sum(axis=0)
    unique = counts == 1
    picked = np.argmax(surviving, axis=0)
    resolved = secrets[picked, np.arange(secrets.shape[1])]
    ordered = np.sort(secrets, axis=0)
    distinct = np.count_nonzero(ordered[1:] != ordered[:-1], axis=0) + 1
    error = secrets.mean(axis=0) - observed_truth.astype(np.float64)
    flat = 127.5 - observed_truth.astype(np.float64)
    histogram = _histogram(secrets)
    return {
        "shares_held": int(np.asarray(held_x).shape[0]),
        "threshold": int(np.asarray(held_x).shape[0] + 1),
        "pairs_examined": int(secrets.shape[1]),
        "candidates_per_pair": int(coefficients.shape[0]),
        "secret_pair_space": 256 * 256,
        "secret_pair_coverage": float(coefficients.shape[0] / (256 * 256)),
        "held_share_entropy_bits": _entropy_of(np.asarray(held_values, dtype=np.uint8).reshape(-1)),
        "distinct_secrets_mean": float(distinct.mean()),
        "distinct_secrets_min": int(distinct.min()),
        "secret_entropy_bits_mean": float(np.log2(distinct).mean()),
        "max_candidate_probability": float(1.0 / int(distinct.min())),
        "pairs_fully_determined": int(np.count_nonzero(distinct == 1)),
        "all_candidates_reproduce_shares": bool(np.array_equal(rebuilt, np.broadcast_to(held_values, rebuilt.shape))),
        "candidates_after_extra_share_mean": float(counts.mean()),
        "candidates_after_extra_share_max": int(counts.max()),
        "pairs_resolved_by_extra_share": int(np.count_nonzero(unique)),
        "extra_share_secret_correct": bool(np.array_equal(resolved[unique], observed_truth[unique])),
        "guess_mae": float(np.abs(error).mean()),
        "guess_psnr": _psnr(error),
        "flat_gray_mae": float(np.abs(flat).mean()),
        "flat_gray_psnr": _psnr(flat),
        "pooled_secret_entropy_bits": _entropy_of_counts(histogram),
        "histogram": histogram,
    }


def _psnr(error: np.ndarray) -> float:
    mse = float(np.mean(error.astype(np.float64) ** 2))
    return math.inf if mse == 0 else 10 * math.log10(255**2 / mse)


def _entropy_of_counts(counts: np.ndarray) -> float:
    probabilities = np.asarray(counts, dtype=np.float64)
    probabilities = probabilities[probabilities > 0] / probabilities.sum()
    return float(-np.sum(probabilities * np.log2(probabilities)))


def _entropy_of(values: np.ndarray) -> float:
    return _entropy_of_counts(np.bincount(np.asarray(values, dtype=np.uint8), minlength=256))


def lr_shortfall(final_shares, keys, truth_low: np.ndarray, held=(0, 1), sample: int = 2048) -> dict:
    """Measure what ``r - 1`` low-resolution shares reveal about the shared LR stream.

    ``truth_low`` is the owner's low-resolution byte stream. Every second byte is the
    constant term of one shared pair, which is exactly what the threshold hides.
    """
    held_indexes = [int(index) for index in held]
    witness_index = next(index for index in range(len(final_shares)) if index not in held_indexes)
    rows = {
        index: np.asarray(extract_shared(final_shares[index]), dtype=np.uint8).reshape(-1)
        for index in held_indexes + [witness_index]
    }
    pairs = len(rows[held_indexes[0]])
    evaluation = keys.lr_keys(pairs, len(final_shares))
    selection = np.arange(pairs)
    if sample and pairs > sample:
        selection = np.sort(np.random.default_rng(0).choice(pairs, size=sample, replace=False))

    def evaluation_point(index: int) -> np.ndarray:
        return np.asarray((evaluation.astype(np.uint16) + index).astype(np.uint8))[selection]

    held_x = np.stack([evaluation_point(index) for index in held_indexes])
    held_values = np.stack([rows[index][selection] for index in held_indexes])
    truth = np.asarray(truth_low, dtype=np.uint8).reshape(-1, 2)[selection, 0]
    report = summarise(
        consistent_coefficients(held_values, held_x),
        held_values,
        held_x,
        rows[witness_index][selection],
        evaluation_point(witness_index),
        truth,
    )
    report["witness_share"] = int(witness_index)
    return report
