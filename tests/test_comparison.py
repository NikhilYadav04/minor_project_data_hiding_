import pytest

from pss.comparison import FEATURE_MATRIX, SCHEME_RATES, comparison


def _row(**overrides) -> dict:
    """One batch row, as pss.batch.evaluate_image returns it."""
    row = {
        "image": "sample",
        "bpp_paper": 5.4,
        "bpp_free": 1.0,
        "quoted_bpp": 5.4867,
        "bpp_delta": -0.0867,
        "above_paper_claim": True,
        "share_entropy": 7.9993,
        "share_min": 0,
        "share_max": 255,
        "horizontal_correlation": 0.0021,
        "vertical_correlation": -0.0018,
        "npcr": 99.6105,
        "uaci": 31.3835,
        "masked_psnr": 38.24,
        "masked_ssim": 0.9947,
        "stage1_exact": True,
        "stage2_exact": True,
        "stage3_exact": True,
        "tampered_share_detected": True,
        "tampered_recovery_exact": True,
        "encode_ms": 300.0,
    }
    row.update(overrides)
    return row


def test_quoted_rates_are_the_paper_ten_and_the_proposed_one_leads():
    assert len(SCHEME_RATES) == 10
    published = dict(SCHEME_RATES)
    assert published["PSS-DRDHEI (paper)"] == pytest.approx(5.2288)
    assert published["PSS-DRDHEI (paper)"] == max(published.values())
    assert published["Hua et al. [32], full size"] == pytest.approx(4.3072)


def test_every_table_iv_property_carries_its_own_evidence():
    assert len(FEATURE_MATRIX) == 7
    for entry in FEATURE_MATRIX:
        assert entry["property"] and entry["published"] and entry["ours"]
        assert "E" in entry["evidence"], entry["evidence"]


def test_comparison_appends_our_measured_rate_as_the_only_measured_row():
    report = comparison([_row(bpp_paper=5.3), _row(bpp_paper=5.5)])
    ours = [row for row in report["rates"] if row["ours"]]
    assert len(ours) == 1
    assert ours[0]["scheme"] == "This implementation"
    assert ours[0]["bpp"] == pytest.approx(5.4)
    assert "measured" in ours[0]["source"]
    assert all(not row["ours"] for row in report["rates"][:-1])


def test_measured_cells_are_derived_from_the_rows_not_written_out():
    report = comparison([_row(bpp_paper=6.0)])
    cells = {feature["property"]: feature["measured"] for feature in report["features"]}
    assert "6.0000 bpp over 1 images" in cells["Average embedding rate"]
    assert "99.6105" in cells["Randomness of the shares"]
    assert "0.0039" in cells["Relation inside a pair or block"]
    assert cells["Original recovered exactly"] == "1 of 1 images exact at Stage 3"
    assert cells["Progressive recovery"] == "all three stages exact"
    assert cells["Sharing domain"] == "share bytes span 0 to 255, so no value has to be reserved for overflow"


def test_a_batch_that_fails_to_recover_shows_up_in_the_measured_cells():
    report = comparison([_row(stage1_exact=False, stage2_exact=False, stage3_exact=False,
                              tampered_share_detected=False, tampered_recovery_exact=False)])
    cells = {feature["property"]: feature["measured"] for feature in report["features"]}
    assert cells["Progressive recovery"] == "not every stage exact"
    assert cells["Original recovered exactly"] == "0 of 1 images exact at Stage 3"
    assert "0 of 1 damaged shares detected" in cells["Recovery after a damaged share (beyond Table IV)"]


def test_verdict_separates_our_average_from_the_quoted_ones():
    report = comparison([_row(bpp_paper=5.3250)])
    assert report["paper_average_bpp"] == pytest.approx(5.2288)
    assert report["measured_average_bpp"] == pytest.approx(5.3250)
    assert report["average_gap_bpp"] == pytest.approx(0.0962, abs=1e-4)
    assert report["best_competitor_bpp"] == pytest.approx(4.3072)
    assert "quoted, not re-run" in report["verdict"]
    assert "5.3250 bpp" in report["verdict"]
