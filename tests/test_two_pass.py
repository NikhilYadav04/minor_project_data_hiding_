import numpy as np

import pss.two_pass as two_pass
from pss.guard import EPS
from pss.keys import KeyBundle
from pss.pipeline import owner_encode, recover_stage3


def test_two_pass_recovers_the_exact_image(image64):
    keys = KeyBundle(29)
    output = owner_encode(image64, (8, 8, 12, 12), keys, "two_pass")
    assert output.stats["method"] == "two_pass"
    assert np.array_equal(recover_stage3(output.final_shares, keys), image64)


def test_rcan2_receiver_with_slightly_different_floats_matches_the_owner(image64, monkeypatch):
    rng = np.random.default_rng(3)
    low = image64[0::2, 0::2]
    first = np.repeat(np.repeat(low, 2, 0), 2, 1).astype(np.float32) + rng.choice([-0.5, 0.25, 0.5], image64.shape).astype(np.float32)
    shift = np.float32(EPS / 4)

    def fakes(offset):
        monkeypatch.setattr(two_pass, "rcan_values", lambda _: first + offset)
        monkeypatch.setattr(two_pass, "pass_two_values", lambda base: base.astype(np.float32) + np.float32(0.5) + offset)

    fakes(np.float32(0))
    prediction, guard = two_pass.owner_guess(image64, low, "rcan2")
    errors = image64.astype(np.int32) - prediction
    fakes(shift)
    assert np.array_equal(two_pass.receiver_guess(low, errors, "rcan2", guard), prediction)
    fakes(-shift)
    assert np.array_equal(two_pass.receiver_guess(low, errors, "rcan2", guard), prediction)
