import numpy as np
import pytest

from pss.capacity import (
    CEILING_BPP,
    capacity_envelope,
    rect_for_fraction,
)
from pss.keys import KeyBundle


def _image(size: int = 128) -> np.ndarray:
    y, x = np.indices((size, size))
    return ((x * 7 + y * 13 + (x * y) % 31) % 256).astype(np.uint8)


def test_zero_fraction_protects_nothing_and_large_areas_stay_inside_the_image():
    assert rect_for_fraction((512, 512), 0.0) is None
    for fraction in (0.005, 0.2, 0.965):
        top, left, height, width = rect_for_fraction((512, 512), fraction)
        assert (top, left) == (8, 8)
        assert height >= 2 and width >= 1
        assert top + height <= 512 and left + width <= 512
        assert height * width <= 512 * 512


def test_protected_area_increases_with_the_fraction():
    areas = [rect_for_fraction((512, 512), fraction) for fraction in (0.005, 0.05, 0.5, 0.965)]
    sizes = [height * width for _, _, height, width in areas]
    assert sizes == sorted(sizes)


def test_envelope_stays_under_the_ceiling_and_loses_room_as_protection_grows():
    image = _image()
    envelope = capacity_envelope(image, KeyBundle(2026), "med", fractions=(0.0, 0.05, 0.5, 0.965))
    rows = [row for row in envelope["rows"] if row["fits"]]
    assert len(rows) == 4
    assert envelope["ceiling_violations"] == 0
    assert all(row["bpp_paper"] <= CEILING_BPP for row in rows)
    assert envelope["free_room_declines"]
    assert all(row["exact"] for row in rows)
    assert envelope["exact_recoveries"] == len(rows)


def test_the_three_streams_account_for_the_whole_ceiling():
    envelope = capacity_envelope(_image(), KeyBundle(2026), "med", fractions=(0.0, 0.2, 0.965))
    for row in envelope["rows"]:
        spent = row["msa_cost_bpp"] + row["code_cost_bpp"] + row["bpp_paper"]
        assert spent == pytest.approx(CEILING_BPP, abs=1e-9)


def test_each_protected_pixel_costs_the_pair_shared_four_bits():
    envelope = capacity_envelope(_image(), KeyBundle(2026), "med", fractions=(0.05, 0.5, 0.965))
    assert envelope["msa_bits_per_protected_pixel"] == pytest.approx(4.0, abs=0.05)
