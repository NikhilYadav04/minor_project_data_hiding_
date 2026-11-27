import numpy as np
import pytest

from pss.config import N
from pss.keys import KeyBundle
from pss.sharing import recover_pairs, share_pairs


def test_three_of_four_all_combinations():
    rng = np.random.default_rng(2)
    pairs = rng.integers(0, 256, size=(10000, 2), dtype=np.uint8)
    keys = rng.integers(1, 253, size=len(pairs), dtype=np.uint8)
    shares = share_pairs(pairs, keys, 3, 4, np.random.default_rng(3))
    for idx in ([0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]):
        assert np.array_equal(recover_pairs(shares[idx], idx, keys, 3), pairs)


def test_key_bundle_is_order_independent():
    a = KeyBundle(123)
    b = KeyBundle(123)
    assert np.array_equal(a.lr_keys(100), b.lr_keys(100))
    assert np.array_equal(a.code_keys(100), b.code_keys(100))
    assert a.stream_seed() == b.stream_seed()


def test_evaluation_keys_default_to_the_shipped_share_count():
    keys = KeyBundle(7)
    for name in ("lr_keys", "code_keys", "msa_keys"):
        assert np.array_equal(getattr(keys, name)(32), getattr(keys, name)(32, N))


@pytest.mark.parametrize("n", [2, 3, 4, 5, 8, 64, 200, 255])
def test_evaluation_points_are_nonzero_and_distinct_for_every_share(n):
    keys = KeyBundle(11)
    base = keys.lr_keys(16, n)
    points = np.stack([(base.astype(np.uint16) + index).astype(np.uint8) for index in range(n)])
    assert np.all(points != 0)
    ordered = np.sort(points, axis=0)
    assert np.all(ordered[1:] != ordered[:-1])


def test_evaluation_keys_refuse_a_share_count_the_field_cannot_hold():
    with pytest.raises(ValueError):
        KeyBundle(3).lr_keys(8, 256)
