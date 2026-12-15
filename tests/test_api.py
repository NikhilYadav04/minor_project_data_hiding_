import io

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import api.main
from api.main import app


def _png_bytes() -> bytes:
    image = np.arange(512 * 512, dtype=np.uint8).reshape(512, 512)
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    return encoded.tobytes()


def test_api_owner_and_recovery_flow():
    client = TestClient(app)
    response = client.post(
        "/api/owner/encode",
        files={"file": ("image.png", _png_bytes(), "image/png")},
        data={"seed": "21", "predictor": "med", "top": "300", "left": "300", "height": "60", "width": "40"},
    )
    assert response.status_code == 200
    body = response.json()
    assert len(body["shares"]) == 4
    for stage, indexes in ((1, [0, 1, 2]), (2, [0, 1, 2]), (3, [1, 2, 3])):
        recovered = client.post("/api/receiver/recover", json={"jobId": body["jobId"], "stage": stage, "shareIndexes": indexes})
        assert recovered.status_code == 200
        assert recovered.json()["exact"] is True
        assert recovered.json()["usedIndexes"] == indexes
        assert recovered.json()["withheldIndexes"] == [index for index in range(4) if index not in indexes]


def test_api_every_three_share_subset_restores_the_original():
    client = TestClient(app)
    response = client.post(
        "/api/owner/encode",
        files={"file": ("image.png", _png_bytes(), "image/png")},
        data={"seed": "27", "predictor": "med", "top": "300", "left": "300", "height": "60", "width": "40"},
    )
    body = response.json()
    for indexes in ([0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]):
        recovered = client.post("/api/receiver/recover", json={"jobId": body["jobId"], "stage": 3, "shareIndexes": indexes})
        assert recovered.status_code == 200
        assert recovered.json()["exact"] is True
    for bad in ([0, 1, 2, 3], [0, 1], [0, 1, 1], [0, 1, 9]):
        rejected = client.post("/api/receiver/recover", json={"jobId": body["jobId"], "stage": 3, "shareIndexes": bad})
        assert rejected.status_code == 400


def test_api_automatic_recovery_selects_valid_threshold_subset():
    client = TestClient(app)
    response = client.post(
        "/api/owner/encode",
        files={"file": ("image.png", _png_bytes(), "image/png")},
        data={"seed": "22", "predictor": "med", "top": "300", "left": "300", "height": "60", "width": "40", "msa_mode": "auto_texture"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["msaMode"] == "auto_texture"
    assert body["msaRect"]["height"] == 60
    recovered = client.post("/api/receiver/recover-auto", json={"jobId": body["jobId"], "stage": 3, "shareIndexes": []})
    assert recovered.status_code == 200
    assert recovered.json()["exact"] is True
    assert recovered.json()["usedIndexes"] == [0, 1, 2]


def test_api_preview_msa_matches_encoded_placement():
    client = TestClient(app)
    for mode in ("auto_texture", "auto_edge"):
        preview = client.post(
            "/api/owner/preview-msa",
            files={"file": ("image.png", _png_bytes(), "image/png")},
            data={"msa_mode": mode, "height": "60", "width": "40"},
        )
        assert preview.status_code == 200
        assert preview.json()["saliency"] is None
        encoded = client.post(
            "/api/owner/encode",
            files={"file": ("image.png", _png_bytes(), "image/png")},
            data={"seed": "23", "predictor": "med", "top": "300", "left": "300", "height": "60", "width": "40", "msa_mode": mode},
        )
        placed = preview.json()
        assert {key: placed[key] for key in ("top", "left", "height", "width")} == encoded.json()["msaRect"]
    rejected = client.post(
        "/api/owner/preview-msa",
        files={"file": ("image.png", _png_bytes(), "image/png")},
        data={"msa_mode": "manual"},
    )
    assert rejected.status_code == 400


def test_api_saliency_preview_explains_its_placement():
    client = TestClient(app)
    preview = client.post(
        "/api/owner/preview-msa",
        files={"file": ("image.png", _png_bytes(), "image/png")},
        data={"msa_mode": "auto_saliency", "height": "60", "width": "40"},
    )
    assert preview.status_code == 200
    body = preview.json()
    assert body["saliency"].startswith("data:image/png;base64,")
    assert body["height"] == 60 and body["width"] == 40
    encoded = client.post(
        "/api/owner/encode",
        files={"file": ("image.png", _png_bytes(), "image/png")},
        data={"seed": "23", "predictor": "med", "top": "300", "left": "300", "height": "60", "width": "40", "msa_mode": "auto_saliency"},
    )
    assert {key: body[key] for key in ("top", "left", "height", "width")} == encoded.json()["msaRect"]
    plain = client.post(
        "/api/owner/preview-msa",
        files={"file": ("image.png", _png_bytes(), "image/png")},
        data={"msa_mode": "auto_edge", "height": "60", "width": "40"},
    )
    assert plain.json()["saliency"] is None


def test_api_automatic_predictor_selection_reports_evidence():
    client = TestClient(app)
    response = client.post(
        "/api/owner/encode",
        files={"file": ("image.png", _png_bytes(), "image/png")},
        data={"seed": "24", "predictor": "auto", "top": "300", "left": "300", "height": "60", "width": "40"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["requestedPredictor"] == "auto"
    assert body["predictorSelection"] == "automatic"
    methods = [row["method"] for row in body["predictorCandidates"]]
    assert methods[:4] == ["bilinear", "edge_directed", "med", "two_pass"]
    assert body["predictor"] in methods


def test_api_quality_and_attack_simulation():
    client = TestClient(app)
    response = client.post(
        "/api/owner/encode",
        files={"file": ("image.png", _png_bytes(), "image/png")},
        data={"seed": "25", "predictor": "auto", "top": "300", "left": "300", "height": "60", "width": "40"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["quality"]["stage3"]["psnr"] == "∞"
    assert body["quality"]["stage3"]["ssim"] == 1.0
    assert body["quality"]["stage3"]["mae"] == 0.0
    attack = client.post("/api/receiver/attack", json={"jobId": body["jobId"], "attack": "one_pixel"})
    assert attack.status_code == 200
    assert attack.json()["detected"] is True
    assert attack.json()["exact"] is True
    assert attack.json()["validIndexes"] == [0, 2, 3]
    rejected = client.post("/api/receiver/attack", json={"jobId": body["jobId"], "attack": "two_missing"})
    assert rejected.status_code == 200
    assert rejected.json()["recovery"] == "rejected"


def test_api_optional_fidelity_backends_preserve_exact_recovery():
    client = TestClient(app)
    response = client.post(
        "/api/owner/encode",
        files={"file": ("image.png", _png_bytes(), "image/png")},
        data={
            "seed": "26",
            "predictor": "rcan_style",
            "inpainting": "contextual",
            "top": "300",
            "left": "300",
            "height": "60",
            "width": "40",
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["inpaintingMethod"] == "contextual"
    assert body["stats"]["predictor_backend"] == "rcan_style_fixed_point"
    recovered = client.post("/api/receiver/recover-auto", json={"jobId": body["jobId"], "stage": 3, "shareIndexes": []})
    assert recovered.status_code == 200
    assert recovered.json()["exact"] is True


def test_api_leakage_enumeration_is_uniform_and_resolved_by_the_third_share():
    client = TestClient(app)
    response = client.post(
        "/api/owner/encode",
        files={"file": ("image.png", _png_bytes(), "image/png")},
        data={"seed": "31", "predictor": "med", "top": "300", "left": "300", "height": "60", "width": "40"},
    )
    body = response.json()
    report = client.post("/api/analysis/leakage", json={"jobId": body["jobId"], "shareIndexes": [0, 2]})
    assert report.status_code == 200
    result = report.json()
    assert result["heldIndexes"] == [0, 2]
    assert result["witnessShare"] not in (0, 2)
    assert result["candidatesPerPair"] == 256
    assert result["entropyBits"] == pytest.approx(8.0)
    assert result["maxCandidateProbability"] == pytest.approx(1 / 256)
    assert result["candidatesAfterExtraShare"] == 1
    assert result["guessMae"] == pytest.approx(result["flatGrayMae"])
    assert [bin["byte"] for bin in result["histogram"]] == list(range(256))
    assert max(bin["share"] for bin in result["histogram"]) == pytest.approx(1 / 256)

    for indexes in ([0], [0, 1, 2]):
        rejected = client.post("/api/analysis/leakage", json={"jobId": body["jobId"], "shareIndexes": indexes})
        assert rejected.status_code == 400


def test_api_runtime_measurement_fits_both_paper_models():
    client = TestClient(app)
    response = client.post(
        "/api/owner/encode",
        files={"file": ("image.png", _png_bytes(), "image/png")},
        data={"seed": "33", "predictor": "med", "top": "300", "left": "300", "height": "60", "width": "40"},
    )
    body = response.json()
    report = client.post("/api/analysis/runtime", json={"jobId": body["jobId"], "runs": 1})
    assert report.status_code == 200
    result = report.json()
    assert result["current"]["pixels"] == 512 * 512
    assert set(result["current"]["ownerPhasesMs"]) == {"inpaint", "predict", "compress", "share", "embed"}
    assert set(result["current"]["stagesMs"]) == {"stage1", "stage2", "stage3"}
    # Each stage mean is rounded for the response, so the sum only has to match the
    # unrounded total to within the rounding of three terms.
    assert result["current"]["receiverTotalMs"] == pytest.approx(
        sum(stage["mean"] for stage in result["current"]["stagesMs"].values()), abs=0.005
    )
    assert [row["pixels"] for row in result["scaling"]["rows"]] == [16384, 65536, 262144]
    assert result["scaling"]["modelExponents"]["O(n)"] == pytest.approx(1.0)
    assert 1.0 < result["scaling"]["modelExponents"]["O(n log2 n)"] < 1.2
    assert result["paperClaim"] == {"encryption": "O(n)", "decryption": "O(n log2 n)"}


def test_api_threshold_and_share_count_are_configurable():
    client = TestClient(app)
    form = {"seed": "35", "predictor": "med", "top": "300", "left": "300", "height": "60", "width": "40"}
    response = client.post(
        "/api/owner/encode",
        files={"file": ("image.png", _png_bytes(), "image/png")},
        data={**form, "r": "2", "n": "5"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["threshold"] == {"r": 2, "n": 5}
    assert len(body["shares"]) == 5

    shipped = client.post(
        "/api/owner/encode", files={"file": ("image.png", _png_bytes(), "image/png")}, data=form
    )
    assert shipped.json()["threshold"] == {"r": 3, "n": 4}
    # Each share carries its own Shamir row, so neither the threshold nor the share
    # count consumes embedding capacity.
    assert body["stats"]["bpp_free"] == shipped.json()["stats"]["bpp_free"]

    for indexes in ([0, 4], [1, 3], [2, 4]):
        recovered = client.post("/api/receiver/recover", json={"jobId": body["jobId"], "stage": 3, "shareIndexes": indexes})
        assert recovered.status_code == 200
        assert recovered.json()["exact"] is True
        assert recovered.json()["usedIndexes"] == indexes
        assert recovered.json()["withheldIndexes"] == [index for index in range(5) if index not in indexes]
    for bad in ([0], [0, 1, 2], [0, 1, 1], [0, 5]):
        rejected = client.post("/api/receiver/recover", json={"jobId": body["jobId"], "stage": 3, "shareIndexes": bad})
        assert rejected.status_code == 400

    leakage = client.post("/api/analysis/leakage", json={"jobId": body["jobId"], "shareIndexes": [3]})
    assert leakage.status_code == 200
    assert leakage.json()["candidatesAfterExtraShare"] == 1
    assert leakage.json()["heldIndexes"] == [3]

    attack = client.post("/api/receiver/attack", json={"jobId": body["jobId"], "attack": "one_pixel"})
    assert attack.status_code == 200
    assert attack.json()["detected"] is True
    assert attack.json()["exact"] is True
    assert attack.json()["usedIndexes"] == [0, 2]

    rejected_attack = client.post("/api/receiver/attack", json={"jobId": body["jobId"], "attack": "two_missing"})
    assert rejected_attack.json()["recovery"] == "rejected"
    assert rejected_attack.json()["validIndexes"] == [0]


def test_api_invalid_threshold_forms_are_rejected():
    client = TestClient(app)
    for data in ({"r": "4", "n": "3"}, {"r": "1", "n": "4"}, {"r": "3", "n": "200"}, {"r": "3", "n": "0"}):
        response = client.post(
            "/api/owner/encode",
            files={"file": ("image.png", _png_bytes(), "image/png")},
            data={"seed": "37", "predictor": "med", "top": "300", "left": "300", "height": "60", "width": "40", **data},
        )
        assert response.status_code == 400
        assert "share" in response.json()["detail"].lower() or "threshold" in response.json()["detail"].lower()


def test_api_capacity_envelope_sweeps_the_protected_area():
    client = TestClient(app)
    response = client.post(
        "/api/owner/encode",
        files={"file": ("image.png", _png_bytes(), "image/png")},
        data={"seed": "33", "predictor": "med", "top": "300", "left": "300", "height": "60", "width": "40"},
    )
    body = response.json()
    curve = client.post("/api/analysis/capacity", json={"jobId": body["jobId"]}).json()

    assert curve["ceilingBpp"] == 7.0
    assert len(curve["rows"]) == 11
    assert all(row["fits"] and row["exact"] for row in curve["rows"])
    assert max(row["bppPaper"] for row in curve["rows"]) <= curve["ceilingBpp"]
    free = [row["bppFree"] for row in curve["rows"]]
    assert free[0] > free[-1] > 0
    # The uploaded MSA is 60x40 of a 512x512 image, so the marker sits at 0.92%.
    assert curve["operatingPoint"] == pytest.approx(100.0 * 60 * 40 / (512 * 512), abs=0.001)
    assert "7.0 bpp" in curve["verdict"]


def test_api_capacity_envelope_rejects_an_unknown_job():
    client = TestClient(app)
    assert client.post("/api/analysis/capacity", json={"jobId": "not-a-job"}).status_code == 404


def test_api_robustness_sweep_finds_the_cliff_and_discloses_the_tag():
    client = TestClient(app)
    response = client.post(
        "/api/owner/encode",
        files={"file": ("image.png", _png_bytes(), "image/png")},
        data={"seed": "34", "predictor": "med", "top": "300", "left": "300", "height": "60", "width": "40"},
    )
    body = response.json()
    sweep = client.post("/api/analysis/robustness", json={"jobId": body["jobId"], "trials": 256}).json()

    assert sweep["threshold"] == 3 and sweep["shares"] == 4
    assert [row["damaged"] for row in sweep["rows"]] == [0, 1, 2, 3]
    assert sweep["rows"][0] == {
        "damaged": 0, "subsets": 1, "exact": 1, "refused": 0, "inScope": 0, "missed": 0,
        "outOfScope": 0, "cleanRejected": 0, "minValid": 4, "maxValid": 4,
    }
    assert sum(row["missed"] for row in sweep["rows"]) == 0
    assert sum(row["cleanRejected"] for row in sweep["rows"]) == 0
    assert all(row["exact"] + row["refused"] == row["subsets"] for row in sweep["rows"])
    assert sweep["rows"][-1]["subsets"] == 4
    assert sweep["rows"][-1]["refused"] >= 1
    assert sweep["tag"]["bits"] == 64
    assert sweep["tag"]["guessTrials"] == 256
    assert sweep["tag"]["guessAccepts"] == 0
    assert sweep["tag"]["birthdayAttempts"] == 2 ** 32
    assert sweep["tag"]["replayRejected"] is True
    assert "64 bits" in sweep["verdict"]


def test_api_robustness_rejects_an_unknown_job():
    client = TestClient(app)
    assert client.post("/api/analysis/robustness", json={"jobId": "not-a-job"}).status_code == 404


def test_api_batch_table_lays_the_corpus_out_beside_the_paper(monkeypatch):
    y, x = np.indices((64, 64))
    small = ((x * 7 + y * 13 + (x * y) % 31) % 256).astype(np.uint8)
    monkeypatch.setattr(api.main, "load_bundled_images", lambda root: {"airplane": small, "baboon": small[::-1, ::-1].copy()})
    monkeypatch.setattr(api.main, "load_reference_msas", lambda root: {"airplane": {"rect": (8, 8, 12, 10), "note": "A test region."}})
    client = TestClient(app)
    body = client.post("/api/analysis/batch", json={"predictor": "med"}).json()

    assert [row["image"] for row in body["rows"]] == ["airplane", "baboon"]
    assert body["ceilingBpp"] == 7.0 and body["claimBpp"] == 5.0
    annotated = body["rows"][0]
    assert annotated["msaNote"] == "A test region."
    assert (annotated["msaTop"], annotated["msaLeft"]) == (8, 8)
    assert annotated["quotedBpp"] == pytest.approx(5.4867)
    assert annotated["bppDelta"] == pytest.approx(annotated["bppPaper"] - annotated["quotedBpp"], abs=1e-3)
    # The second image carries no annotation, so it falls back to the default window.
    assert body["rows"][1]["msaNote"] == ""
    assert all(row["stage1Exact"] and row["stage2Exact"] and row["stage3Exact"] for row in body["rows"])
    assert all(row["tamperedShareDetected"] and row["tamperedRecoveryExact"] for row in body["rows"])
    assert body["summary"]["images"] == 2 and body["summary"]["allExact"]
    assert body["summary"]["resilientRecoveries"] == 2
    assert body["summary"]["idealNpcr"] == pytest.approx(99.6094)
    assert body["summary"]["meanAbsCorrelation"] >= 0.0
    assert "paper's quoted" in body["verdict"] and "NPCR" in body["verdict"]
    # The same run also carries the paper's comparison tables, with only our row measured.
    rates = body["comparison"]["rates"]
    assert len(rates) == 11 and sum(1 for row in rates if row["ours"]) == 1
    assert rates[-1]["scheme"] == "This implementation"
    assert rates[-1]["bpp"] == pytest.approx(body["summary"]["meanBppPaper"])
    assert rates[0]["bpp"] == pytest.approx(1.8403) and rates[0]["source"] == "paper Table III"
    features = body["comparison"]["features"]
    assert len(features) == 7 and all(feature["evidence"] for feature in features)
    assert "quoted, not re-run" in body["comparison"]["verdict"]


def test_api_batch_rejects_a_predictor_the_pipeline_does_not_offer():
    client = TestClient(app)
    response = client.post("/api/analysis/batch", json={"predictor": "telea"})
    assert response.status_code == 400
    assert "predictor" in response.json()["detail"]


def test_api_batch_reports_when_the_corpus_is_missing(monkeypatch):
    monkeypatch.setattr(api.main, "load_bundled_images", lambda root: {})
    client = TestClient(app)
    assert client.post("/api/analysis/batch", json={"predictor": "med"}).status_code == 404
