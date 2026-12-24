import numpy as np
import pytest

from pss.area_code import areas_bit_length, compress_areas, decompress_areas, is_area_code
from pss.huffman import compress_residuals, residuals_bit_length
from pss.keys import KeyBundle
from pss.pipeline import owner_encode, recover_available
from pss.predictor import get_lr, predict, residual, residual_sequence


def _errors(image):
    low = get_lr(image)
    return residual(image, predict(low, "bilinear")), low


@pytest.mark.parametrize("kind", ["noise", "flat", "ramp", "half"])
def test_area_code_round_trip(kind):
    rng = np.random.default_rng(5)
    image = {
        "noise": rng.integers(0, 256, (64, 64)),
        "flat": np.full((64, 64), 90),
        "ramp": np.add.outer(np.arange(64), np.arange(64)),
        "half": np.where(np.arange(64) < 32, 40, rng.integers(0, 256, (64, 64))),
    }[kind].astype(np.uint8)
    errors, low = _errors(image)
    encoded = compress_areas(errors, low)
    assert is_area_code(encoded.bits)
    assert encoded.bit_length == areas_bit_length(errors, low)
    assert np.array_equal(decompress_areas(encoded.bits, low), errors)
    single = compress_residuals(residual_sequence(errors))
    assert not is_area_code(single.bits)
    assert single.bit_length == residuals_bit_length(residual_sequence(errors))


@pytest.mark.parametrize("method", ["edge_directed", "two_pass"])
@pytest.mark.parametrize("size, used", [(64, "single"), (256, "areas")])
def test_smaller_format_is_kept_and_recovers_from_three_shares(size, used, method):
    rng = np.random.default_rng(3)
    image = np.where(np.arange(size) < size // 2, 40, rng.integers(0, 256, (size, size))).astype(np.uint8)
    keys = KeyBundle(11)
    output = owner_encode(image, (8, 8, 16, 16), keys, method, coding="areas")
    shares = list(output.final_shares)
    shares[1] = None
    kept = [share for share in shares if share is not None]
    recovered, _ = recover_available(kept, keys, stage=3, indexes=[0, 2, 3])
    assert np.array_equal(recovered, image)
    assert output.stats["coding_used"] == used
    assert output.stats["BITLEN_C"] <= owner_encode(image, (8, 8, 16, 16), keys, method).stats["BITLEN_C"]
