from pathlib import Path

import numpy as np
import pytest

from pss.batch import (
    IDEAL_NPCR,
    IDEAL_UACI,
    IMAGE_NAMES,
    QUOTED_BPP,
    batch_evaluation,
    default_rect,
    load_bundled_images,
    load_reference_msas,
)

ROOT = Path(__file__).parents[1]


@pytest.fixture
def corpus():
    y, x = np.indices((64, 64))
    base = ((x * 7 + y * 13 + (x * y) % 31) % 256).astype(np.uint8)
    return {"airplane": base, "baboon": base[::-1, ::-1].copy()}


def test_batch_reports_the_columns_of_the_paper_tables(corpus):
    report = batch_evaluation(corpus)
    assert [row["image"] for row in report["rows"]] == ["airplane", "baboon"]
    for row in report["rows"]:
        assert row["stage1_exact"] and row["stage2_exact"] and row["stage3_exact"]
        assert row["tampered_share_detected"] and row["tampered_recovery_exact"]
        assert 0.0 < row["bpp_paper"] <= 7.0
        assert row["quoted_bpp"] == pytest.approx(QUOTED_BPP[row["image"]])
        assert row["bpp_delta"] == pytest.approx(row["bpp_paper"] - row["quoted_bpp"], abs=1e-3)
        assert 95.0 < row["npcr"] <= 100.0
        assert 0.0 < row["uaci"] < 100.0
        assert 7.0 < row["share_entropy"] <= 8.0
        assert row["masked_psnr"] is not None and 0.0 < row["masked_ssim"] <= 1.0


def test_batch_summary_averages_the_rows_it_returned(corpus):
    report = batch_evaluation(corpus)
    rows = report["rows"]
    summary = report["summary"]
    assert summary["images"] == len(rows)
    assert summary["all_exact"]
    assert summary["stage3_exact"] == len(rows)
    assert summary["resilient_recoveries"] == len(rows)
    assert summary["mean_bpp_paper"] == pytest.approx(np.mean([row["bpp_paper"] for row in rows]), abs=1e-4)
    assert summary["mean_quoted_bpp"] == pytest.approx(np.mean([row["quoted_bpp"] for row in rows]), abs=1e-4)
    assert summary["mean_abs_bpp_delta"] == pytest.approx(np.mean([abs(row["bpp_delta"]) for row in rows]), abs=1e-3)
    assert summary["mean_bpp_delta"] == pytest.approx(np.mean([row["bpp_delta"] for row in rows]), abs=1e-3)
    assert summary["ideal_npcr"] == IDEAL_NPCR
    assert summary["ideal_uaci"] == IDEAL_UACI


def test_quoted_rates_are_the_paper_eight_images_and_their_published_average():
    assert set(QUOTED_BPP) == set(IMAGE_NAMES)
    assert float(np.mean(list(QUOTED_BPP.values()))) == pytest.approx(5.2288, abs=1e-4)


def test_reference_annotation_covers_every_bundled_image():
    msas = load_reference_msas(ROOT)
    assert set(msas) == set(IMAGE_NAMES)
    for entry in msas.values():
        top, left, height, width = entry["rect"]
        assert top + height <= 512 and left + width <= 512
        assert entry["note"]


def test_bundled_loader_returns_the_corpus_on_the_test_grid():
    images = load_bundled_images(ROOT)
    assert list(images) == list(IMAGE_NAMES)
    for image in images.values():
        assert image.shape == (512, 512)


def test_an_unannotated_image_still_gets_a_window_inside_its_borders(corpus):
    assert default_rect((64, 64)) == (16, 16, 16, 16)
    row = batch_evaluation({"unannotated": corpus["airplane"]})["rows"][0]
    assert (row["msa_top"], row["msa_left"], row["msa_height"], row["msa_width"]) == default_rect((64, 64))
    assert row["quoted_bpp"] is None and row["bpp_delta"] is None and row["msa_note"] == ""
    assert row["stage3_exact"]
