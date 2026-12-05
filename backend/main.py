"""FastAPI backend matching Katan frontend/BACKEND_CONTRACT.md with privacy auto-cleanup."""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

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


async def _decode_upload_bgr(upload: Optional[UploadFile]) -> Optional[np.ndarray]:
    if upload is None:
        return None
    raw = await upload.read()
    if not raw:
        return None
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return None
    # Cap huge phone photos at 1600px max side for fast texture blending
    h, w = img.shape[:2]
    if max(h, w) > 1600:
        scale = 1600.0 / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return img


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
    video: Optional[UploadFile] = File(None),
) -> dict:
    rec = get_reconstructor()
    images: Dict[str, Optional[np.ndarray]] = {
        "front": await _decode_upload_bgr(front),
        "oblique_right": await _decode_upload_bgr(oblique_right),
        "oblique_left": await _decode_upload_bgr(oblique_left),
        "profile_right": await _decode_upload_bgr(profile_right),
        "profile_left": await _decode_upload_bgr(profile_left),
    }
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
    video: Optional[UploadFile] = File(None),
) -> dict:
    rec = get_reconstructor()
    job_id = f"person-{uuid.uuid4().hex[:8]}"
    tmp_dir = UPLOADS_DIR / job_id
    tmp_dir.mkdir(parents=True, exist_ok=True)
    video_path: Optional[Path] = None

    try:
        images: Dict[str, np.ndarray] = {}
        for slot, up in (
            ("front", front),
            ("oblique_right", oblique_right),
            ("oblique_left", oblique_left),
            ("profile_right", profile_right),
            ("profile_left", profile_left),
        ):
            img = await _decode_upload_bgr(up)
            if img is not None:
                images[slot] = img

        if video is not None:
            raw_v = await video.read()
            if raw_v:
                ext = Path(video.filename or "clip.mp4").suffix or ".mp4"
                video_path = tmp_dir / f"input{ext}"
                video_path.write_bytes(raw_v)

        result = rec.reconstruct(images, video_path, JOBS_DIR / job_id, job_id)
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
