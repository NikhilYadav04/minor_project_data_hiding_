import itertools

import numpy as np
import pytest

from pss.auth import auth_message
from pss.keys import KeyBundle
from pss.pipeline import owner_encode, recover_available
from pss.robustness import (damage_share, in_scope_damage, message_changed, robustness_sweep,
                            tag_strength)


@pytest.fixture
def swept(image64):
    keys = KeyBundle(4001)
    output = owner_encode(image64, (8, 8, 12, 10), keys, "med")
    rows = robustness_sweep(output.final_shares, keys, "med", image64)
    return output, rows


def test_damage_share_is_deterministic_and_actually_changes_pixels(image64):
    keys = KeyBundle(4002)
    output = owner_encode(image64, (8, 8, 12, 10), keys, "med")
    share = output.final_shares[0]
    first = damage_share(share, pixels=4, seed=11)
    assert np.array_equal(first, damage_share(share, pixels=4, seed=11))
    assert int((first != share).sum()) > 0
    assert np.array_equal(share, np.asarray(output.final_shares[0]))  # the original is untouched


def test_sweep_enumerates_every_subset_up_to_n_minus_one(swept):
    _, rows = swept
    expected = list(itertools.chain.from_iterable(
        itertools.combinations(range(4), count) for count in range(0, 4)))
    assert sorted(tuple(row["damaged_indexes"]) for row in rows) == sorted(expected)


def test_no_tamper_that_reaches_the_tagged_bytes_slips_past(swept):
    _, rows = swept
    assert sum(row["in_scope_tampers"] for row in rows) > 0
    assert sum(row["in_scope_missed"] for row in rows) == 0


def test_no_clean_share_is_wrongly_rejected(swept):
    _, rows = swept
    assert all(row["clean_rejected"] == 0 for row in rows)


def test_recovery_is_attempted_exactly_when_enough_shares_survive(swept):
    output, rows = swept
    r = int(output.stats["r"])
    for row in rows:
        assert row["enough_shares"] == (row["valid_count"] >= r)
        assert row["stage3_exact"] is not None or not row["enough_shares"]
        if row["stage3_exact"] is not None:
            assert row["stage3_exact"] is True


def test_all_clean_damaged_shares_below_the_threshold_are_refused(swept):
    output, rows = swept
    r = int(output.stats["r"])
    n = int(output.stats["n"])
    for row in rows:
        if row["damaged_count"] > n - r and row["out_of_scope_tampers"] == 0:
            assert not row["enough_shares"]


def test_an_edit_outside_the_tagged_bytes_leaves_the_recovery_untouched(image64):
    keys = KeyBundle(4003)
    output = owner_encode(image64, (8, 8, 12, 10), keys, "med")
    missed = []
    for index, share in enumerate(output.final_shares):
        for seed in range(200):
            tampered = damage_share(share, pixels=1, seed=seed)
            if not message_changed(share, tampered, index):
                missed.append((index, tampered))
    assert missed, "expected at least one pixel the tag does not cover"
    index, tampered = missed[0]
    assert auth_message(tampered, index) == auth_message(output.final_shares[index], index)
    shares = list(output.final_shares)
    shares[index] = tampered
    recovered, valid = recover_available(shares, keys, str(output.stats["method"]), 3)
    assert index in valid
    assert np.array_equal(recovered, image64)


def test_in_scope_damage_really_reaches_the_tagged_bytes(image64):
    keys = KeyBundle(4004)
    output = owner_encode(image64, (8, 8, 12, 10), keys, "med")
    for index, share in enumerate(output.final_shares):
        assert message_changed(share, in_scope_damage(share, index, seed=index), index)


def test_tag_strength_states_its_own_bound(image64):
    keys = KeyBundle(4005)
    output = owner_encode(image64, (8, 8, 12, 10), keys, "med")
    result = tag_strength(output.final_shares[0], 0, keys, trials=128)
    assert result["tag_bits"] == 64
    assert result["guess_accepts"] == 0
    assert result["guess_trials"] == 128
    assert result["birthday_search_attempts"] == 2 ** 32
    assert result["blind_guess_success"] == pytest.approx(2 ** -64)
    assert result["replayed_tag_rejected"] is True
