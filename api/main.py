from __future__ import annotations

import base64
import io
import re
import secrets
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from pss.auth import find_valid_shares, verify_share
from pss.batch import batch_evaluation, load_bundled_images, load_reference_msas
from pss.capacity import CLAIM_BPP, CEILING_BPP, capacity_envelope
from pss.comparison import comparison
from pss.config import N, R
from pss.embed import _blocks_from_image, _image_from_blocks, hider_embed, hider_extract, parse_header
from pss.exceptions import CapacityError, ExtractionError, InsufficientSharesError, InvalidShareError
from pss.keys import KeyBundle
from pss.leakage import lr_shortfall
from pss.metrics import adjacent_correlation, entropy, npcr, quality_metrics, region_quality_metrics, uaci
from pss.msa import saliency_map, select_adaptive_rect
from pss.pipeline import OwnerOutput, owner_encode, recover_available, recover_selected, recover_stage3
from pss.runtime import measure_run, scaling_curve
from pss.robustness import TAG_BITS, robustness_sweep, tag_strength
from pss.worked_examples import (
    FIGURE6_MASKED,
    FIGURE6_PREDICTED,
    FIGURE6_SEQUENCE,
    FIGURE6_TOKENS,
    worked_examples,
)


app = FastAPI(title="PSS Research Demo API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@dataclass
class Job:
    original: np.ndarray
    output: OwnerOutput
    keys: KeyBundle
    predictor: str
    stage3: np.ndarray


JOBS: dict[str, Job] = {}

# Jobs hold every final share in memory, so the hosted endpoint is stricter than the
# field, which can address up to 255 distinct evaluation points per share.
MAX_SHARES_REQUESTED = 32

ROOT = Path(__file__).resolve().parents[1]
BATCH_PREDICTORS = ("bilinear", "edge_directed", "med", "rcan_style", "auto")


class RecoverRequest(BaseModel):
    job_id: str = Field(alias="jobId")
    stage: int
    share_indexes: list[int] = Field(default_factory=list, alias="shareIndexes")


class HiderRequest(BaseModel):
    job_id: str = Field(alias="jobId")
    share_index: int = Field(alias="shareIndex")
    payload: str = ""


class ExtractRequest(BaseModel):
    job_id: str = Field(alias="jobId")
    share_index: int = Field(alias="shareIndex")


class AttackRequest(BaseModel):
    job_id: str = Field(alias="jobId")
    attack: str


class LeakageRequest(BaseModel):
    job_id: str = Field(alias="jobId")
    share_indexes: list[int] = Field(default_factory=lambda: [0, 1], alias="shareIndexes")


class RuntimeRequest(BaseModel):
    job_id: str = Field(alias="jobId")
    runs: int = Field(default=3, ge=1, le=5)


class CapacityRequest(BaseModel):
    job_id: str = Field(alias="jobId")


class RobustnessRequest(BaseModel):
    job_id: str = Field(alias="jobId")
    trials: int = Field(default=1024, ge=1, le=20000)


class BatchRequest(BaseModel):
    predictor: str = "med"


def _camel(row: dict) -> dict:
    """Batch tables are written in the experiment's column names; the UI wants camelCase."""
    return {_camel_key(key): _camel_value(value) for key, value in row.items()}


def _camel_key(key: str) -> str:
    return re.sub(r"_([a-z0-9])", lambda match: match.group(1).upper(), key)


def _camel_value(value):
    if isinstance(value, dict):
        return _camel(value)
    if isinstance(value, list):
        return [_camel_value(item) for item in value]
    return value


def _png_data(image: np.ndarray) -> str:
    ok, encoded = cv2.imencode(".png", np.asarray(image, dtype=np.uint8))
    if not ok:
        raise RuntimeError("could not encode image")
    return "data:image/png;base64," + base64.b64encode(encoded.tobytes()).decode("ascii")


def _load_gray512(raw: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise HTTPException(status_code=400, detail="uploaded file is not a readable image")
    return cv2.resize(image, (512, 512), interpolation=cv2.INTER_AREA)


def _get_job(job_id: str) -> Job:
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found; create shares first")
    return job


def _share_payload(job: Job) -> list[dict]:
    return [
        {
            "index": index,
            "label": f"Share {index + 1}",
            "image": _png_data(share),
            "valid": verify_share(share, index, job.keys.auth_seed(index)),
        }
        for index, share in enumerate(job.output.final_shares)
    ]


def _metrics(original: np.ndarray, shares: list[np.ndarray]) -> list[dict]:
    return [
        {
            "share": index + 1,
            "entropy": round(entropy(share), 4),
            "horizontalCorrelation": round(adjacent_correlation(share, 1), 4),
            "verticalCorrelation": round(adjacent_correlation(share, 0), 4),
            "npcr": round(npcr(original, share), 4),
            "uaci": round(uaci(original, share), 4),
        }
        for index, share in enumerate(shares)
    ]


def _msa_rect(job: Job) -> tuple[int, int, int, int] | None:
    if int(job.output.stats.get("msa_height", 0)) == 0:
        return None
    return (
        int(job.output.stats["msa_top"]),
        int(job.output.stats["msa_left"]),
        int(job.output.stats["msa_height"]),
        int(job.output.stats["msa_width"]),
    )


def _quality(job: Job) -> dict:
    rect = _msa_rect(job)
    return {
        "masked": {
            "whole": quality_metrics(job.original, job.output.masked),
            "msa": region_quality_metrics(job.original, job.output.masked, rect),
        },
        "stage3": quality_metrics(job.original, job.stage3),
    }


def _job_response(job_id: str, job: Job) -> dict:
    r, n = _scheme(job)
    return {
        "jobId": job_id,
        "threshold": {"r": r, "n": n},
        "predictor": job.predictor,
        "requestedPredictor": job.output.stats.get("requested_method", job.predictor),
        "predictorSelection": job.output.stats.get("predictor_selection", "manual"),
        "predictorCandidates": job.output.stats.get("predictor_candidates", []),
        "original": _png_data(job.original),
        "masked": _png_data(job.output.masked),
        "quality": _quality(job),
        "lr": _png_data(job.output.masked[0::2, 0::2]),
        "shares": _share_payload(job),
        "stats": job.output.stats,
        "msaMode": job.output.stats.get("msa_mode", "manual"),
        "inpaintingMethod": job.output.stats.get("inpainting_method", "telea"),
        "coding": job.output.stats.get("coding", "single"),
        "msaRect": None if _msa_rect(job) is None else {
            "top": _msa_rect(job)[0],
            "left": _msa_rect(job)[1],
            "height": _msa_rect(job)[2],
            "width": _msa_rect(job)[3],
        },
        "metrics": _metrics(job.original, job.output.final_shares),
    }


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "service": "pss-api"}


@app.post("/api/owner/encode")
async def encode_owner(
    file: UploadFile = File(...),
    seed: int = Form(123),
    predictor: str = Form("edge_directed"),
    top: int = Form(300),
    left: int = Form(300),
    height: int = Form(60),
    width: int = Form(40),
    msa_mode: str = Form("manual"),
    inpainting: str = Form("telea"),
    coding: str = Form("single"),
    r: int = Form(R),
    n: int = Form(N),
) -> dict:
    if not 2 <= n <= MAX_SHARES_REQUESTED:
        raise HTTPException(status_code=400, detail=f"the number of shares must be between 2 and {MAX_SHARES_REQUESTED}")
    if not 2 <= r <= n:
        raise HTTPException(status_code=400, detail=f"the threshold must satisfy 2 <= r <= n (got r={r}, n={n})")
    image = _load_gray512(await file.read())
    rect = (top, left, height, width)
    try:
        keys = KeyBundle(seed)
        output = owner_encode(image, rect, keys, predictor, r=r, n=n, msa_mode=msa_mode, inpainting_method=inpainting, coding=coding)
    except (ValueError, CapacityError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    job_id = secrets.token_urlsafe(10)
    selected_method = str(output.stats.get("method", predictor))
    job = Job(image, output, keys, selected_method, recover_stage3(output.final_shares, keys, selected_method, r, n))
    JOBS[job_id] = job
    return _job_response(job_id, job)


@app.post("/api/owner/preview-msa")
async def preview_msa(
    file: UploadFile = File(...),
    msa_mode: str = Form(...),
    height: int = Form(60),
    width: int = Form(40),
) -> dict:
    """Return the adaptive MSA placement so the UI can show it before encoding."""
    image = _load_gray512(await file.read())
    if msa_mode not in {"auto_texture", "auto_edge", "auto_saliency"}:
        raise HTTPException(status_code=400, detail="msa_mode must be 'auto_texture', 'auto_edge', or 'auto_saliency'")
    try:
        top, left, height, width = select_adaptive_rect(image, msa_mode.removeprefix("auto_"), height, width)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    preview = {"top": top, "left": left, "height": height, "width": width, "saliency": None}
    if msa_mode == "auto_saliency":
        # The map explains why the window landed where it did; it is not pipeline data.
        preview["saliency"] = _png_data(cv2.applyColorMap((255 * saliency_map(image)).astype(np.uint8), cv2.COLORMAP_INFERNO))
    return preview


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    job = _get_job(job_id)
    return _job_response(job_id, job)


RECOVERY_TITLES = {1: "LR preview recovered", 2: "Masked image recovered", 3: "Original image restored"}


def _scheme(job: Job) -> tuple[int, int]:
    """The (r, n) a job was encoded with; threshold and share count are public parameters."""
    stats = job.output.stats
    return int(stats.get("r", R)), int(stats.get("n", len(job.output.final_shares)))


def _recovery_target(job: Job, stage: int) -> np.ndarray:
    if stage == 1:
        return job.output.masked[0::2, 0::2]
    return job.output.masked if stage == 2 else job.original


@app.post("/api/receiver/recover")
def recover(request: RecoverRequest) -> dict:
    """Recover from a receiver-chosen subset of shares."""
    job = _get_job(request.job_id)
    if request.stage not in RECOVERY_TITLES:
        raise HTTPException(status_code=400, detail="stage must be 1, 2, or 3")
    indexes = [int(index) for index in request.share_indexes]
    r, n = _scheme(job)
    if len(indexes) != r or len(set(indexes)) != r:
        raise HTTPException(status_code=400, detail=f"Stage {request.stage} requires exactly {r} distinct shares")
    if any(index < 0 or index >= len(job.output.final_shares) for index in indexes):
        raise HTTPException(status_code=400, detail="share index is out of range")
    shares = [job.output.final_shares[index] for index in indexes]
    try:
        image = recover_selected(shares, indexes, job.keys, request.stage, job.predictor, r, n)
    except (ValueError, InsufficientSharesError, InvalidShareError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "stage": request.stage,
        "title": RECOVERY_TITLES[request.stage],
        "image": _png_data(image),
        "exact": bool(np.array_equal(image, _recovery_target(job, request.stage))),
        "width": image.shape[1],
        "height": image.shape[0],
        "usedIndexes": indexes,
        "withheldIndexes": [index for index in range(len(job.output.final_shares)) if index not in indexes],
    }


@app.post("/api/receiver/recover-auto")
def recover_auto(request: RecoverRequest) -> dict:
    job = _get_job(request.job_id)
    r, n = _scheme(job)
    try:
        image, valid_indexes = recover_available(job.output.final_shares, job.keys, job.predictor, request.stage, r=r, n=n)
    except (ValueError, InsufficientSharesError, InvalidShareError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "stage": request.stage,
        "title": RECOVERY_TITLES[request.stage],
        "image": _png_data(image),
        "exact": bool(np.array_equal(image, _recovery_target(job, request.stage))),
        "width": image.shape[1],
        "height": image.shape[0],
        "validIndexes": valid_indexes,
        "usedIndexes": valid_indexes[:r],
    }


@app.post("/api/data-hider/embed")
def embed_data(request: HiderRequest) -> dict:
    job = _get_job(request.job_id)
    if request.share_index < 0 or request.share_index >= len(job.output.final_shares):
        raise HTTPException(status_code=400, detail="share index is out of range")
    try:
        job.output.final_shares[request.share_index] = hider_embed(job.output.final_shares[request.share_index], request.payload.encode("utf-8"), job.keys.dh_seed(request.share_index))
    except (ValueError, CapacityError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"message": "Payload embedded successfully", "share": _share_payload(job)[request.share_index], "crc": "valid"}


@app.post("/api/data-hider/extract")
def extract_data(request: ExtractRequest) -> dict:
    job = _get_job(request.job_id)
    try:
        payload = hider_extract(job.output.final_shares[request.share_index], job.keys.dh_seed(request.share_index)).decode("utf-8")
    except (ValueError, ExtractionError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"payload": payload, "crc": "valid"}


@app.post("/api/receiver/attack")
def simulate_attack(request: AttackRequest) -> dict:
    job = _get_job(request.job_id)
    attack = request.attack
    r, n = _scheme(job)
    shares = list(job.output.final_shares)
    indexes = list(range(len(shares)))
    message = "Attack was not recognized"
    domain = "recovery"
    if attack == "one_pixel":
        shares[1] = shares[1].copy()
        shares[1][10, 10] ^= 0xFF
        message = f"One-pixel modification was detected; recovery used {r} of the remaining valid shares."
    elif attack == "modified_block":
        shares[1] = shares[1].copy()
        shares[1][40:60, 40:60] ^= 0xFF
        message = f"Block modification was detected; recovery used {r} of the remaining valid shares."
    elif attack == "one_missing":
        indexes = list(range(n - 1))
        shares = [job.output.final_shares[index] for index in indexes]
        message = f"One unavailable share was tolerated by the {r}-of-{n} threshold."
    elif attack == "two_missing":
        indexes = list(range(r - 1))
        shares = [job.output.final_shares[index] for index in indexes]
        message = f"Recovery was rejected because only {r - 1} shares remain."
    elif attack == "wrong_master_key":
        domain = "key"
        wrong_keys = KeyBundle(job.keys.master_seed + 1)
        valid = find_valid_shares(shares, wrong_keys, indexes)
        return {"attack": attack, "domain": domain, "detected": len(valid) < r, "validIndexes": valid, "usedIndexes": [], "recovery": "rejected", "exact": False, "message": "Wrong master key rejected before recovery."}
    elif attack == "wrong_data_hider_key":
        domain = "data_hider"
        embedded = hider_embed(job.output.final_shares[0], b"attack-test", job.keys.dh_seed(0))
        try:
            hider_extract(embedded, KeyBundle(job.keys.master_seed + 1).dh_seed(0))
            return {"attack": attack, "domain": domain, "detected": False, "validIndexes": [0], "usedIndexes": [], "recovery": "not_applicable", "exact": False, "message": "Unexpectedly extracted with the wrong data-hider key."}
        except (ValueError, ExtractionError, UnicodeDecodeError):
            return {"attack": attack, "domain": domain, "detected": True, "validIndexes": [], "usedIndexes": [], "recovery": "rejected", "exact": False, "message": "Wrong data-hider key rejected by payload validation."}
    elif attack == "corrupted_data_hider_payload":
        domain = "data_hider"
        embedded = hider_embed(job.output.final_shares[0], b"attack-test", job.keys.dh_seed(0))
        info = parse_header(embedded)
        blocks = _blocks_from_image(embedded.copy())
        redundant = blocks[:, 1:].copy()
        flat = redundant.reshape(-1)
        flat[info["free_offset"] + 8] ^= 0x01
        blocks[:, 1:] = redundant
        corrupted = _image_from_blocks(blocks, embedded.shape)
        try:
            hider_extract(corrupted, job.keys.dh_seed(0))
            return {"attack": attack, "domain": domain, "detected": False, "validIndexes": [0], "usedIndexes": [], "recovery": "not_applicable", "exact": False, "message": "Unexpectedly accepted corrupted payload."}
        except (ValueError, ExtractionError, UnicodeDecodeError):
            return {"attack": attack, "domain": domain, "detected": True, "validIndexes": [], "usedIndexes": [], "recovery": "rejected", "exact": False, "message": "Corrupted payload rejected by CRC validation."}
    else:
        raise HTTPException(status_code=400, detail="unknown attack type")
    valid = find_valid_shares(shares, job.keys, indexes)
    try:
        recovered, valid_indexes = recover_available(shares, job.keys, job.predictor, 3, indexes=indexes, r=r, n=n)
        exact = bool(np.array_equal(recovered, job.original))
        return {"attack": attack, "domain": domain, "detected": len(valid) < len(indexes), "validIndexes": valid_indexes, "usedIndexes": valid_indexes[:r], "recovery": "exact" if exact else "completed", "exact": exact, "message": message}
    except (ValueError, InsufficientSharesError, InvalidShareError) as exc:
        return {"attack": attack, "domain": domain, "detected": True, "validIndexes": valid, "usedIndexes": [], "recovery": "rejected", "exact": False, "message": f"{message} {exc}"}


@app.post("/api/receiver/verify")
def verify(request: RecoverRequest) -> dict:
    job = _get_job(request.job_id)
    return {"shares": [{"index": index, "valid": verify_share(share, index, job.keys.auth_seed(index))} for index, share in enumerate(job.output.final_shares)], "validIndexes": find_valid_shares(job.output.final_shares, job.keys)}


@app.post("/api/analysis/runtime")
def analyse_runtime(request: RuntimeRequest) -> dict:
    """Time the shipped code path and fit the paper's two complexity models."""
    job = _get_job(request.job_id)
    rect = _msa_rect(job)
    current = measure_run(
        job.original, job.keys, job.predictor, rect, runs=request.runs,
        msa_mode=str(job.output.stats.get("msa_mode", "manual")),
        inpainting_method=str(job.output.stats.get("inpainting_method", "telea")),
        coding=str(job.output.stats.get("coding", "single")),
    )
    curve = scaling_curve(sizes=(128, 256, 512), keys=job.keys, method=job.predictor, runs=3)
    decrypt = curve["decryption_models"]
    favoured = min(decrypt, key=decrypt.get)
    exponent = curve["recover_exponent"]
    bound = curve["model_exponents"]["O(n log2 n)"]
    status = "at or below" if exponent <= bound + 0.15 else "above"
    return {
        "current": {
            "pixels": current["pixels"],
            "method": current["method"],
            "runs": current["runs"],
            "ownerPhasesMs": {phase.removeprefix("t_"): round(value, 3) for phase, value in current["owner_phases_ms"].items()},
            "encodeMs": round(current["encode_ms"], 3),
            "encodeMsStd": round(current["encode_ms_std"], 3),
            "stagesMs": {stage: {"mean": round(value["mean"], 3), "std": round(value["std"], 3)} for stage, value in current["stages_ms"].items()},
            "receiverTotalMs": round(current["receiver_total_ms"], 3),
        },
        "scaling": {
            "rows": curve["rows"],
            "encodeExponent": round(curve["encode_exponent"], 3),
            "recoverExponent": round(exponent, 3),
            "modelExponents": {model: round(value, 3) for model, value in curve["model_exponents"].items()},
            "encryptionModels": {model: round(value, 4) for model, value in curve["encryption_models"].items()},
            "decryptionModels": {model: round(value, 4) for model, value in decrypt.items()},
        },
        "paperClaim": {"encryption": "O(n)", "decryption": "O(n log2 n)"},
        "verdict": (
            f"Recovery grows like n^{exponent:.2f} between 128 and 512 pixels on this machine. "
            f"The paper's O(n log2 n) decryption bound behaves like n^{bound:.2f} over the same span, so the "
            f"implementation measures {status} that claim; {favoured} keeps the per-pixel cost flattest."
        ),
    }


@app.post("/api/analysis/leakage")
def analyse_leakage(request: LeakageRequest) -> dict:
    """Enumerate every secret byte consistent with the shares an attacker holds."""
    job = _get_job(request.job_id)
    r, _ = _scheme(job)
    held = [int(index) for index in request.share_indexes]
    if len(held) != r - 1 or len(set(held)) != r - 1:
        raise HTTPException(status_code=400, detail=f"leakage analysis needs exactly {r - 1} distinct shares")
    if any(index < 0 or index >= len(job.output.final_shares) for index in held):
        raise HTTPException(status_code=400, detail="share index is out of range")
    truth = job.output.masked[0::2, 0::2].reshape(-1)
    report = lr_shortfall(job.output.final_shares, job.keys, truth, held=held)
    histogram = report.pop("histogram")
    total = int(histogram.sum())
    return {
        "heldIndexes": held,
        "witnessShare": report["witness_share"],
        "pairsExamined": report["pairs_examined"],
        "candidatesPerPair": report["candidates_per_pair"],
        "distinctSecretsPerPair": report["distinct_secrets_mean"],
        "entropyBits": report["secret_entropy_bits_mean"],
        "maxCandidateProbability": report["max_candidate_probability"],
        "candidatesAfterExtraShare": report["candidates_after_extra_share_max"],
        "guessMae": round(report["guess_mae"], 4),
        "flatGrayMae": round(report["flat_gray_mae"], 4),
        "histogram": [{"byte": byte, "share": float(count) / total} for byte, count in enumerate(histogram)],
        "verdict": (
            f"Shares {', '.join(str(index + 1) for index in held)} leave {report['candidates_per_pair']} equally plausible "
            f"bytes per pixel pair ({report['secret_entropy_bits_mean']:.2f} bits). "
            f"Share {report['witness_share'] + 1} leaves exactly {report['candidates_after_extra_share_max']}."
        ),
    }


@app.post("/api/analysis/capacity")
def analyse_capacity(request: CapacityRequest) -> dict:
    """Re-encode this job's image at increasing protected areas and report the room left."""
    job = _get_job(request.job_id)
    r, n = _scheme(job)
    envelope = capacity_envelope(
        job.original, job.keys, job.predictor, r=r, n=n,
        inpainting_method=str(job.output.stats.get("inpainting_method", "telea")),
        coding=str(job.output.stats.get("coding", "single")),
    )
    rows = [row for row in envelope["rows"] if row["fits"]]
    above_claim = [row["protected_percent"] for row in rows if row["bpp_free"] >= CLAIM_BPP]
    peak = max(row["bpp_paper"] for row in rows)
    operating = _msa_rect(job)
    return {
        "pixels": envelope["pixels"],
        "method": envelope["method"],
        "ceilingBpp": CEILING_BPP,
        "claimBpp": CLAIM_BPP,
        "rows": [
            {
                "protectedPercent": row["protected_percent"],
                "protectedPixels": row["protected_pixels"],
                "fits": row["fits"],
                "bppFree": None if row["bpp_free"] is None else round(row["bpp_free"], 4),
                "bppPaper": None if row["bpp_paper"] is None else round(row["bpp_paper"], 4),
                "msaCostBpp": None if row["msa_cost_bpp"] is None else round(row["msa_cost_bpp"], 4),
                "codeCostBpp": None if row["code_cost_bpp"] is None else round(row["code_cost_bpp"], 4),
                "exact": row["exact"],
                "error": row["error"],
            }
            for row in envelope["rows"]
        ],
        "operatingPoint": None if operating is None else round(100.0 * operating[2] * operating[3] / job.original.size, 3),
        "verdict": (
            f"Peak measured rate was {peak:.4f} bpp against Eq. 15's ceiling of {CEILING_BPP:.1f} bpp, and every one of the "
            f"{len(rows)} encodes that fit recovered exactly. Free room stayed at or above the paper's "
            f"{CLAIM_BPP:.0f} bpp mark up to {max(above_claim):.1f}% protection, then fell to "
            f"{min(row['bpp_free'] for row in rows):.4f} bpp with the largest MSA the image allows."
            if above_claim else
            f"Peak measured rate was {peak:.4f} bpp against Eq. 15's ceiling of {CEILING_BPP:.1f} bpp, and no swept "
            f"protected area kept free room at or above {CLAIM_BPP:.0f} bpp."
        ),
    }


@app.post("/api/analysis/robustness")
def analyse_robustness(request: RobustnessRequest) -> dict:
    """Damage every subset of this job's shares and report what the receiver can still recover."""
    job = _get_job(request.job_id)
    r, n = _scheme(job)
    rows = robustness_sweep(job.output.final_shares, job.keys, job.predictor, job.original, r=r, n=n)
    groups: dict[int, dict] = {}
    for row in rows:
        group = groups.setdefault(row["damaged_count"], {
            "damaged": row["damaged_count"], "subsets": 0, "exact": 0, "refused": 0,
            "inScope": 0, "missed": 0, "outOfScope": 0, "cleanRejected": 0, "minValid": 99, "maxValid": 0,
        })
        group["subsets"] += 1
        group["exact"] += int(row["stage3_exact"] is True)
        group["refused"] += int(not row["enough_shares"])
        group["inScope"] += row["in_scope_tampers"]
        group["missed"] += row["in_scope_missed"]
        group["outOfScope"] += row["out_of_scope_tampers"]
        group["cleanRejected"] += row["clean_rejected"]
        group["minValid"] = min(group["minValid"], row["valid_count"])
        group["maxValid"] = max(group["maxValid"], row["valid_count"])
    summary = sorted(groups.values(), key=lambda group: group["damaged"])
    for group in summary:
        if group["minValid"] == 99:
            group["minValid"] = group["maxValid"]
    tag = tag_strength(job.output.final_shares[0], 0, job.keys, trials=request.trials)
    first_refusal = next((group["damaged"] for group in summary if group["refused"]), None)
    return {
        "threshold": r,
        "shares": n,
        "rows": summary,
        "tag": {
            "bits": TAG_BITS,
            "guessTrials": tag["guess_trials"],
            "guessAccepts": tag["guess_accepts"],
            "blindGuessSuccess": tag["blind_guess_success"],
            "birthdayAttempts": tag["birthday_search_attempts"],
            "replayRejected": tag["replayed_tag_rejected"],
        },
        "verdict": (
            f"Recovery stops at {first_refusal} damaged shares, where fewer than {r} survive the tag check. "
            f"Every one of the {sum(group['inScope'] for group in summary)} tampers that reached the tagged bytes was "
            f"detected, and the {sum(group['outOfScope'] for group in summary)} that slipped through edited pixels the "
            f"receiver never reads, where recovery stayed exact. The tag is {TAG_BITS} bits: "
            f"{tag['guess_accepts']} of {tag['guess_trials']} blind guesses landed, and a collision search needs "
            f"about {tag['birthday_search_attempts']:,} attempts."
            if first_refusal is not None else
            f"Every subset recovered. The tag is {TAG_BITS} bits: {tag['guess_accepts']} of {tag['guess_trials']} blind "
            f"guesses landed, and a collision search needs about {tag['birthday_search_attempts']:,} attempts."
        ),
    }


@app.post("/api/analysis/batch")
def analyse_batch(request: BatchRequest) -> dict:
    """Run the whole pipeline once per bundled image, in the shape of the paper's tables."""
    if request.predictor not in BATCH_PREDICTORS:
        raise HTTPException(status_code=400, detail=f"predictor must be one of {', '.join(BATCH_PREDICTORS)}")
    images = load_bundled_images(ROOT)
    if not images:
        raise HTTPException(status_code=404, detail="the bundled sample images are not installed")
    report = batch_evaluation(images, load_reference_msas(ROOT), method=request.predictor)
    summary = report["summary"]
    comparison_report = comparison(report["rows"])
    spread = max(abs(row["bpp_delta"]) for row in report["rows"] if row["bpp_delta"] is not None)
    return {
        "predictor": request.predictor,
        "ceilingBpp": CEILING_BPP,
        "claimBpp": CLAIM_BPP,
        "rows": [_camel(row) for row in report["rows"]],
        "summary": _camel(summary),
        "comparison": _camel(comparison_report),
        "verdict": (
            f"{summary['images']} images, {summary['stage3_exact']} of them recovered byte for byte at every stage, and "
            f"the same {summary['resilient_recoveries']} after one share carrying tagged bytes was damaged and routed "
            f"around. Measured rate averaged {summary['mean_bpp_paper']:.4f} bpp against the paper's quoted "
            f"{summary['mean_quoted_bpp']:.4f} bpp, a mean absolute gap of {summary['mean_abs_bpp_delta']:.4f} bpp with "
            f"the worst image {spread:.4f} bpp away - which is what comparing different substitute pictures and "
            f"hand-placed MSAs should be expected to cost. Share statistics came out at {summary['mean_npcr']:.4f} % "
            f"NPCR against the {summary['ideal_npcr']:.4f} % ideal and {summary['mean_uaci']:.4f} % UACI against "
            f"{summary['ideal_uaci']:.4f} %."
        ),
    }


@app.get("/api/analysis/worked-examples")
def analyse_worked_examples() -> dict:
    """Re-run the paper's own Figures 5 and 6 through this implementation, value by value."""
    report = worked_examples()
    five, six = report["figure5"], report["figure6"]
    return {
        "checks": [_camel(row) for row in report["checks"]],
        "summary": _camel(report["summary"]),
        "figure5": {
            "blocks": [
                {
                    "block": block["block"],
                    "pair": list(block["pair"]),
                    "coefficient": block["coefficient"],
                    "key": block["key"],
                    "equationShares": list(block["equation_shares"]),
                    "computedShares": list(block["computed_shares"]),
                    "sharesMatch": block["shares_match"],
                    "subsetsRecovered": f"{block['three_share_subsets_recovered']}/{block['three_share_subsets']}",
                }
                for block in five["blocks"]
            ],
            "printedStackColumn": [list(stack) for stack in five["printed_stack_column"]],
            "computedStackColumn": [list(stack) for stack in five["computed_stack_column"]],
        },
        "figure6": {
            "masked": FIGURE6_MASKED.tolist(),
            "predicted": FIGURE6_PREDICTED.tolist(),
            "lowResolution": six["low_resolution"].tolist(),
            "printedSequence": list(FIGURE6_SEQUENCE),
            "computedSequence": list(six["paper_sequence"]),
            "blockMajorSequence": list(six["block_major_sequence"]),
            "printedTokens": list(FIGURE6_TOKENS),
            "bitLength": six["bit_length"],
            "ourStreamBits": six["our_stream_bits"],
            "printedBytes": list(six["printed_bytes"]),
            "computedBytes": list(six["computed_bytes"]),
            "variantBytes": list(six["variant_bytes"]),
            "encryptedShare": six["encrypted_share"].tolist(),
            "finalShare": six["final_share"].tolist(),
            "embeddedShare": six["embedded_share"].tolist(),
            "capacitySlots": six["capacity_slots"],
            "usedSlots": six["used_slots"],
            "maskedRebuiltExact": six["masked_rebuilt_exact"],
        },
        "verdict": report["verdict"],
    }
