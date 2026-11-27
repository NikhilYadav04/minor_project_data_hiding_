import numpy as np

from pss.keys import KeyBundle
from pss.leakage import consistent_coefficients, lr_shortfall
from pss.pipeline import owner_encode
from pss.sharing import recover_pairs, share_pairs


def test_two_shares_leave_two_hundred_and_fifty_six_uniform_candidates(image64):
    keys = KeyBundle(7)
    output = owner_encode(image64, None, keys, "med")
    truth = output.masked[0::2, 0::2].reshape(-1)
    report = lr_shortfall(output.final_shares, keys, truth, sample=512)
    assert report["shares_held"] == 2 and report["threshold"] == 3
    assert report["all_candidates_reproduce_shares"]
    assert report["candidates_per_pair"] == 256
    assert report["distinct_secrets_min"] == 256
    assert report["secret_entropy_bits_mean"] == 8.0
    assert report["candidates_after_extra_share_max"] == 1
    assert report["pairs_resolved_by_extra_share"] == report["pairs_examined"]
    assert report["extra_share_secret_correct"]
    assert np.all(report["histogram"] == report["histogram"][0])


def test_candidate_mean_equals_a_flat_gray_guess(image64):
    """With r-1 shares the best possible estimate carries no image information."""
    keys = KeyBundle(7)
    output = owner_encode(image64, None, keys, "med")
    truth = output.masked[0::2, 0::2].reshape(-1)
    report = lr_shortfall(output.final_shares, keys, truth, sample=256)
    assert report["guess_mae"] == report["flat_gray_mae"]
    assert report["guess_psnr"] == report["flat_gray_psnr"]


def test_consistent_coefficients_contains_the_shared_polynomial():
    rng = np.random.default_rng(3)
    pairs = rng.integers(0, 256, size=(24, 2), dtype=np.uint8)
    keys = np.arange(1, 25, dtype=np.uint8)
    rows = share_pairs(pairs, keys, 3, 4, np.random.default_rng(4))
    coefficients = consistent_coefficients(rows[:2], np.stack([keys, (keys + 1).astype(np.uint8)]))
    assert coefficients.shape == (256, 3, len(pairs))
    assert np.all((coefficients[:, 0, :] == pairs[:, 0]).any(axis=0))
    assert np.all((coefficients[:, 1, :] == pairs[:, 1]).any(axis=0))
    assert np.array_equal(recover_pairs(rows[:3], [0, 1, 2], keys, 3), pairs)
