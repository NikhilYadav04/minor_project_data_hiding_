import numpy as np
import pytest

from pss.keys import KeyBundle
from pss.runtime import compare_models, measure_run, ramp, scaling_curve


def test_ramp_is_valid_pipeline_input():
    image = ramp(64)
    assert image.shape == (64, 64)
    assert image.dtype == np.uint8


def test_measure_run_times_every_owner_phase_and_receiver_stage():
    timings = measure_run(ramp(64), KeyBundle(7), runs=1)
    assert set(timings["owner_phases_ms"]) == {"t_inpaint", "t_predict", "t_compress", "t_share", "t_embed"}
    assert set(timings["stages_ms"]) == {"stage1", "stage2", "stage3"}
    assert timings["encode_ms"] > 0
    assert timings["receiver_total_ms"] == pytest.approx(
        sum(stage["mean"] for stage in timings["stages_ms"].values())
    )
    assert all(stage["std"] == 0.0 for stage in timings["stages_ms"].values())


def test_repeats_report_a_non_negative_spread():
    timings = measure_run(ramp(64), KeyBundle(7), runs=3)
    assert timings["encode_ms_std"] >= 0.0
    assert all(stage["std"] >= 0.0 for stage in timings["stages_ms"].values())


def test_model_exponents_match_their_closed_forms():
    pixels = [16384, 65536, 262144]
    rows = [{"pixels": count, "encode_ms": 1.0, "stage3_ms": 1.0} for count in pixels]
    fits = compare_models(rows)
    assert fits["model_exponents"]["O(n)"] == pytest.approx(1.0, abs=1e-9)
    assert 1.0 < fits["model_exponents"]["O(n log2 n)"] < 1.2


def test_recovery_stays_near_linear_across_image_sizes():
    curve = scaling_curve(sizes=(128, 256, 512), runs=2)
    assert len(curve["rows"]) == 3
    assert [row["pixels"] for row in curve["rows"]] == [16384, 65536, 262144]
    assert curve["recover_exponent"] < 1.3
