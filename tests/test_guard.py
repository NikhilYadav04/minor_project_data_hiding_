import numpy as np
import pytest

from pss.exceptions import InvalidKeyError
from pss.guard import EPS, apply_guard, make_guard, round_guess


def test_guard_makes_a_slightly_different_receiver_round_like_the_owner():
    rng = np.random.default_rng(0)
    owner = rng.uniform(-3, 258, (64, 64)).astype(np.float32)
    owner[1::2, 1::2][:8, :8] = np.floor(owner[1::2, 1::2][:8, :8]) + np.float32(0.5 - EPS / 4)
    receiver = owner + rng.uniform(-EPS / 2, EPS / 2, owner.shape).astype(np.float32)
    low = np.clip(np.rint(owner[0::2, 0::2]), 0, 255).astype(np.uint8)
    expected = round_guess(owner, low)
    assert not np.array_equal(round_guess(receiver, low), expected)
    assert np.array_equal(apply_guard(receiver, low, make_guard(owner)), expected)


def test_a_cut_short_guard_is_rejected():
    values = np.random.default_rng(1).uniform(0, 255, (64, 64)).astype(np.float32)
    low = np.clip(np.rint(values[0::2, 0::2]), 0, 255).astype(np.uint8)
    guard = make_guard(values, 2.0 ** -4)
    with pytest.raises(InvalidKeyError):
        apply_guard(values, low, guard[: len(guard) // 2])
