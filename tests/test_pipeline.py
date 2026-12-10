import itertools

import numpy as np
import pytest

import pss.pipeline
from pss.exceptions import InsufficientSharesError, InvalidShareError, ReconstructionError
from pss.keys import KeyBundle
from pss.pipeline import owner_encode, recover_selected, recover_stage1, recover_stage2, recover_stage3


def test_receiver_uses_the_predictor_recorded_in_the_shares(image64):
    keys = KeyBundle(42)
    output = owner_encode(image64, (8, 8, 12, 12), keys, "bilinear")
    assert np.array_equal(recover_stage3(output.final_shares, keys, "edge_directed"), image64)


def test_self_check_rejects_a_guess_that_differs_from_the_owner(image64, monkeypatch):
    keys = KeyBundle(42)
    output = owner_encode(image64, None, keys, "edge_directed")
    real_predict = pss.pipeline.predict

    def off_by_one(low, method):
        high = real_predict(low, method).copy()
        high[1, 1] = high[1, 1] + 1 if high[1, 1] < 128 else high[1, 1] - 1
        return high

    monkeypatch.setattr(pss.pipeline, "predict", off_by_one)
    with pytest.raises(ReconstructionError):
        recover_stage2(output.final_shares, keys)


def test_pipeline_all_stages_and_share_combinations(image64):
    keys = KeyBundle(42)
    output = owner_encode(image64, (10, 12, 15, 17), keys, "edge_directed")
    for idx in itertools.combinations(range(4), 3):
        low = recover_stage1([output.final_shares[i] for i in idx], list(idx), keys, "edge_directed")
        assert np.array_equal(low, output.masked[0::2, 0::2])
    assert np.array_equal(recover_stage2(output.final_shares, keys, "edge_directed"), output.masked)
    assert np.array_equal(recover_stage3(output.final_shares, keys, "edge_directed"), image64)


def test_pipeline_without_msa_and_bilinear(image64):
    keys = KeyBundle(99)
    output = owner_encode(image64, None, keys, "bilinear")
    assert np.array_equal(recover_stage2(output.final_shares, keys, "bilinear"), image64)
    assert np.array_equal(recover_stage3(output.final_shares, keys, "bilinear"), image64)


def test_recover_selected_accepts_any_threshold_subset(image64):
    keys = KeyBundle(42)
    output = owner_encode(image64, (10, 12, 15, 17), keys, "edge_directed")
    for idx in itertools.combinations(range(4), 3):
        shares = [output.final_shares[i] for i in idx]
        assert np.array_equal(recover_selected(shares, list(idx), keys, 1, "edge_directed"), output.masked[0::2, 0::2])
        assert np.array_equal(recover_selected(shares, list(idx), keys, 2, "edge_directed"), output.masked)
        assert np.array_equal(recover_selected(shares, list(idx), keys, 3, "edge_directed"), image64)


def test_recover_selected_rejects_wrong_threshold_sizes(image64):
    keys = KeyBundle(42)
    output = owner_encode(image64, None, keys, "med")
    with pytest.raises(InsufficientSharesError):
        recover_selected(output.final_shares, [0, 1, 2, 3], keys, 3, "med")
    with pytest.raises(InsufficientSharesError):
        recover_selected(output.final_shares[:2], [0, 1], keys, 3, "med")
    with pytest.raises(InsufficientSharesError):
        recover_selected([output.final_shares[i] for i in (0, 1, 1)], [0, 1, 1], keys, 3, "med")
    with pytest.raises(ValueError):
        recover_selected([output.final_shares[i] for i in (0, 1, 2)], [0, 1, 2], keys, 4, "med")


def test_recover_selected_refuses_a_tampered_share(image64):
    keys = KeyBundle(42)
    output = owner_encode(image64, None, keys, "med")
    tampered = list(output.final_shares)
    tampered[2] = tampered[2].copy()
    tampered[2][4, 4] ^= 0xFF
    with pytest.raises(InvalidShareError):
        recover_selected([tampered[0], tampered[1], tampered[2]], [0, 1, 2], keys, 3, "med")
    assert np.array_equal(
        recover_selected([tampered[0], tampered[1], tampered[3]], [0, 1, 3], keys, 3, "med"), image64
    )


@pytest.mark.parametrize(("r", "n"), [(2, 2), (2, 3), (3, 5), (4, 5), (5, 8)])
def test_every_threshold_subset_of_a_generalized_scheme_recovers(image64, r, n):
    keys = KeyBundle(42)
    output = owner_encode(image64, (10, 12, 15, 17), keys, "edge_directed", r=r, n=n)
    assert (output.stats["r"], output.stats["n"]) == (r, n)
    assert len(output.final_shares) == n
    assert np.array_equal(recover_stage3(output.final_shares, keys, "edge_directed", r, n), image64)
    subsets = list(itertools.combinations(range(n), r))
    for idx in (subsets[0], subsets[-1]):
        shares = [output.final_shares[i] for i in idx]
        assert np.array_equal(recover_selected(shares, list(idx), keys, 1, "edge_directed", r, n), output.masked[0::2, 0::2])
        assert np.array_equal(recover_selected(shares, list(idx), keys, 2, "edge_directed", r, n), output.masked)
    for idx in subsets:
        shares = [output.final_shares[i] for i in idx]
        assert np.array_equal(recover_selected(shares, list(idx), keys, 3, "edge_directed", r, n), image64)


def test_share_geometry_and_payload_ignore_the_share_count(image64):
    keys = KeyBundle(42)
    rect = (10, 12, 15, 17)
    schemes = [(3, 4), (2, 6), (5, 6), (3, 9)]
    outputs = [owner_encode(image64, rect, keys, "edge_directed", r=r, n=n) for r, n in schemes]
    for output in outputs[1:]:
        assert output.final_shares[0].shape == outputs[0].final_shares[0].shape
        assert output.stats["LEN_SC"] == outputs[0].stats["LEN_SC"]
        assert output.stats["bpp_free"] == outputs[0].stats["bpp_free"]
    assert [len(output.final_shares) for output in outputs] == [n for _, n in schemes]


@pytest.mark.parametrize(("r", "n"), [(1, 4), (4, 3), (3, 256)])
def test_invalid_threshold_parameters_are_rejected(image64, r, n):
    with pytest.raises(ValueError):
        owner_encode(image64, None, KeyBundle(7), "med", r=r, n=n)


def test_generalized_recovery_refuses_indexes_outside_the_scheme(image64):
    keys = KeyBundle(42)
    output = owner_encode(image64, None, keys, "med", r=3, n=3)
    with pytest.raises(InsufficientSharesError):
        recover_selected(list(output.final_shares), [0, 1, 3], keys, 3, "med", 3, 3)
