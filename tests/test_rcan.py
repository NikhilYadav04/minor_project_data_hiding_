import numpy as np
import pytest

torch = pytest.importorskip("torch")

import pss.predictor
from pss.keys import KeyBundle
from pss.pipeline import owner_encode, recover_stage3
from pss.rcan import RCAN


@pytest.fixture
def rcan_weights(tmp_path, monkeypatch):
    torch.manual_seed(0)
    path = tmp_path / "rcan.pt"
    torch.save(RCAN().state_dict(), path)
    monkeypatch.setattr(pss.predictor, "RCAN_WEIGHTS", path)
    return path


def test_rcan_keeps_the_known_pixels(rcan_weights, image64):
    low = image64[0::2, 0::2]
    high = pss.predictor.predict(low, "rcan")
    assert high.shape == image64.shape
    assert np.array_equal(high[0::2, 0::2], low)


def test_rcan_round_trip_and_auto_mode(rcan_weights, image64):
    keys = KeyBundle(7)
    output = owner_encode(image64, (8, 8, 12, 12), keys, "auto")
    assert "rcan" in {row["method"] for row in output.stats["predictor_candidates"]}
    assert np.array_equal(recover_stage3(output.final_shares, keys), image64)
    output = owner_encode(image64, (8, 8, 12, 12), keys, "rcan")
    assert np.array_equal(recover_stage3(output.final_shares, keys), image64)
