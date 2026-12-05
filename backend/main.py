"""FastAPI backend matching Katan frontend/BACKEND_CONTRACT.md with privacy auto-cleanup."""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from backend.qc import decode_image_bytes_to_bgr, extract_exif_focal_px
from backend.reconstructor import KatanReconstructor

ROOT = Path(__file__).resolve().parent.parent
JOBS_DIR = ROOT / "outputs" / "jobs"
UPLOADS_DIR = ROOT / "uploads"

app = FastAPI(title="Katan 3D Nose Simulation API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_reconstructor: Optional[KatanReconstructor] = None


def get_reconstructor() -> KatanReconstructor:
    global _reconstructor
    if _reconstructor is None:
        _reconstructor = KatanReconstructor(ROOT)
    return _reconstructor


async def _decode_upload_bgr_and_focal(upload: Optional[UploadFile]) -> Tuple[Optional[np.ndarray], Optional[float]]:
    if upload is None:
        return None, None
    raw = await upload.read()
    bgr = decode_image_bytes_to_bgr(raw, max_side=1600)
    if bgr is None:
        return None, None
    oh, ow = bgr.shape[:2]
    return bgr, extract_exif_focal_px(raw, ow, oh)


async def _decode_upload_bgr(upload: Optional[UploadFile]) -> Optional[np.ndarray]:
    bgr, _ = await _decode_upload_bgr_and_focal(upload)
    return bgr


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/api/validate-media")
async def validate_media(
    front: Optional[UploadFile] = File(None),
    oblique_right: Optional[UploadFile] = File(None),
    oblique_left: Optional[UploadFile] = File(None),
    profile_right: Optional[UploadFile] = File(None),
    profile_left: Optional[UploadFile] = File(None),
    bottom: Optional[UploadFile] = File(None),
    extra_photos: Optional[List[UploadFile]] = File(None),
    video: Optional[UploadFile] = File(None),
) -> dict:
    rec = get_reconstructor()
    images: Dict[str, Optional[np.ndarray]] = {
        "front": await _decode_upload_bgr(front),
        "oblique_right": await _decode_upload_bgr(oblique_right),
        "oblique_left": await _decode_upload_bgr(oblique_left),
        "profile_right": await _decode_upload_bgr(profile_right),
        "profile_left": await _decode_upload_bgr(profile_left),
        "bottom": await _decode_upload_bgr(bottom),
    }
    if extra_photos:
        for idx, up in enumerate(extra_photos):
            images[f"extra_{idx}"] = await _decode_upload_bgr(up)
    valid, issues, _ = rec.qc.validate_slot_images({k: v for k, v in images.items() if v is not None or k in ("front", "oblique_right", "oblique_left")})
    if video is not None:
        raw_v = await video.read()
        if len(raw_v) == 0:
            issues.append({"slot": "video", "level": "warning", "message_tr": "Yüklenen video dosyası boş görünüyor."})
    return {"valid": valid, "issues": issues}


@app.post("/api/reconstruct")
async def reconstruct(
    front: UploadFile = File(...),
    oblique_right: UploadFile = File(...),
    oblique_left: UploadFile = File(...),
    profile_right: Optional[UploadFile] = File(None),
    profile_left: Optional[UploadFile] = File(None),
    bottom: Optional[UploadFile] = File(None),
    extra_photos: Optional[List[UploadFile]] = File(None),
    video: Optional[UploadFile] = File(None),
) -> dict:
    rec = get_reconstructor()
    job_id = f"person-{uuid.uuid4().hex[:8]}"
    tmp_dir = UPLOADS_DIR / job_id
    tmp_dir.mkdir(parents=True, exist_ok=True)
    video_path: Optional[Path] = None

    try:
        images: Dict[str, np.ndarray] = {}
        exif_focals: Dict[str, float] = {}
        for slot, up in (
            ("front", front),
            ("oblique_right", oblique_right),
            ("oblique_left", oblique_left),
            ("profile_right", profile_right),
            ("profile_left", profile_left),
            ("bottom", bottom),
        ):
            img, f_px = await _decode_upload_bgr_and_focal(up)
            if img is not None:
                images[slot] = img
                if f_px is not None:
                    exif_focals[slot] = f_px
        if extra_photos:
            for idx, up in enumerate(extra_photos):
                img, f_px = await _decode_upload_bgr_and_focal(up)
                if img is not None:
                    images[f"extra_{idx}"] = img
                    if f_px is not None:
                        exif_focals[f"extra_{idx}"] = f_px

        if video is not None:
            raw_v = await video.read()
            if raw_v:
                ext = Path(video.filename or "clip.mp4").suffix or ".mp4"
                video_path = tmp_dir / f"input{ext}"
                video_path.write_bytes(raw_v)

        result = rec.reconstruct(images, video_path, JOBS_DIR / job_id, job_id, exif_focals=exif_focals)
        return result
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"3D üretim hatası: {exc}") from exc
    finally:
        # Privacy (Rule 10.4): immediately wipe raw uploaded photos/videos after reconstruction
        shutil.rmtree(tmp_dir, ignore_errors=True)


@app.get("/api/jobs/{job_id}/{filename}")
def get_job_asset(job_id: str, filename: str):
    if "/" in job_id or "\\" in job_id or ".." in job_id or "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Geçersiz dosya yolu.")
    path = JOBS_DIR / job_id / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="Dosya bulunamadı.")
    return FileResponse(path, media_type="model/gltf-binary" if filename.endswith(".glb") else "application/octet-stream")
