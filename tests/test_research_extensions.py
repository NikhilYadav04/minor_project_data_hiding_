import json
from pathlib import Path

import numpy as np
import pytest

from pss.exceptions import InsufficientSharesError
from pss.keys import KeyBundle
from pss.msa import rect_iou, saliency_map, saliency_mass, select_adaptive_rect
from pss.pipeline import owner_encode, recover_available


def test_adaptive_msa_selectors_are_valid_and_reproducible(image64):
    for mode in ("texture", "edge", "saliency"):
        rect = select_adaptive_rect(image64, mode, height=12, width=10, stride=4)
        top, left, height, width = rect
        assert 0 <= top <= image64.shape[0] - height
        assert 0 <= left <= image64.shape[1] - width
        assert rect == select_adaptive_rect(image64, mode, height=12, width=10, stride=4)


def _patched_field() -> np.ndarray:
    """Flat grey image with one busy checkerboard patch in the lower right."""
    image = np.full((64, 64), 128, dtype=np.uint8)
    tile = np.indices((12, 10))
    image[40:52, 40:50] = np.where((tile[0] + tile[1]) % 2, 255, 0).astype(np.uint8)
    return image


def test_saliency_map_is_normalised_and_deterministic(image64):
    first = saliency_map(image64)
    assert np.array_equal(first, saliency_map(image64))
    assert first.shape == image64.shape
    assert first.dtype == np.float64 or np.issubdtype(first.dtype, np.floating)
    assert float(first.min()) >= 0.0
    assert float(first.max()) == pytest.approx(1.0)


def test_saliency_selector_moves_onto_the_busiest_patch():
    image = _patched_field()
    top, left, height, width = select_adaptive_rect(image, "saliency", height=12, width=10, stride=2)
    assert top <= 51 and left <= 49 and top + height >= 41 and left + width >= 41
    assert saliency_mass(image, (top, left, height, width)) > saliency_mass(image, (0, 0, height, width))


def test_rect_iou_scores_overlap_against_a_reference_window():
    assert rect_iou((10, 20, 60, 40), (10, 20, 60, 40)) == pytest.approx(1.0)
    assert rect_iou((0, 0, 60, 40), (200, 200, 60, 40)) == 0.0
    assert rect_iou((0, 0, 60, 40), (30, 0, 60, 40)) == pytest.approx(30 * 40 / (90 * 40))


def test_reference_msa_annotation_fits_every_bundled_image():
    root = Path(__file__).resolve().parents[1]
    reference = json.loads((root / "data" / "reference_msa.json").read_text(encoding="utf-8"))
    height = reference["window"]["height"]
    width = reference["window"]["width"]
    assert height * width < 512 * 512
    for name, entry in reference["images"].items():
        path = root / "data" / "images" / f"{name}.png"
        assert path.exists(), f"reference box for {name} has no image"
        assert 0 <= entry["top"] and entry["top"] + height <= reference["image_size"]
        assert 0 <= entry["left"] and entry["left"] + width <= reference["image_size"]
        assert entry["note"]


def test_adaptive_owner_mode_records_selected_region(image64):
    output = owner_encode(image64, (0, 0, 12, 10), KeyBundle(707), "med", msa_mode="auto_texture")
    assert output.stats["msa_mode"] == "auto_texture"
    assert output.stats["msa_height"] == 12
    assert output.stats["msa_width"] == 10


def test_saliency_placed_msa_still_recovers_exactly():
    image = _patched_field()
    keys = KeyBundle(709)
    output = owner_encode(image, (0, 0, 12, 10), keys, "med", msa_mode="auto_saliency")
    assert output.stats["msa_mode"] == "auto_saliency"
    chosen = (output.stats["msa_top"], output.stats["msa_left"], 12, 10)
    assert saliency_mass(image, chosen) > saliency_mass(image, (0, 0, 12, 10))
    assert np.array_equal(recover_available(output.final_shares, keys, "med", 3)[0], image)


def test_resilient_recovery_works_with_one_tampered_or_missing_share(image64):
    keys = KeyBundle(708)
    output = owner_encode(image64, (8, 8, 12, 12), keys, "edge_directed")

    tampered = list(output.final_shares)
    tampered[1] = tampered[1].copy()
    tampered[1][10, 10] ^= 0xFF
    for stage, target in ((2, output.masked), (3, image64)):
        recovered, valid = recover_available(tampered, keys, "edge_directed", stage)
        assert valid == [0, 2, 3]
        assert np.array_equal(recovered, target)

    missing_shares = [output.final_shares[index] for index in (0, 2, 3)]
    recovered, valid = recover_available(missing_shares, keys, "edge_directed", 3, indexes=[0, 2, 3])
    assert valid == [0, 2, 3]
    assert np.array_equal(recovered, image64)

    twice_tampered = list(output.final_shares)
    for index in (0, 1):
        twice_tampered[index] = twice_tampered[index].copy()
        twice_tampered[index][10, 10] ^= 0xFF
    with pytest.raises(InsufficientSharesError):
        recover_available(twice_tampered, keys, "edge_directed", 3)


def test_automatic_predictor_selection_records_candidates_and_recovers(image64):
    keys = KeyBundle(709)
    output = owner_encode(image64, (8, 8, 12, 12), keys, "auto")
    assert output.stats["requested_method"] == "auto"
    assert output.stats["predictor_selection"] == "automatic"
    methods = {row["method"] for row in output.stats["predictor_candidates"]}
    assert {"bilinear", "edge_directed", "med", "two_pass"} <= methods
    assert output.stats["method"] in methods
    recovered, valid = recover_available(output.final_shares, keys, str(output.stats["method"]), 3)
    assert valid == [0, 1, 2, 3]
    assert np.array_equal(recovered, image64)


def test_quality_metrics_are_exact_for_original(image64):
    from pss.metrics import quality_metrics
    result = quality_metrics(image64, image64)
    assert result["psnr"] == "∞"
    assert result["ssim"] == 1.0
    assert result["mse"] == 0.0
    assert result["mae"] == 0.0
