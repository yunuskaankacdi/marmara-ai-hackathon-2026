from pathlib import Path
from typing import Dict, Optional
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from cv_core.quality_gate import (
    ensure_landmarker_model,
    _rotation_matrix_to_euler_angles,
)

# Hedef açı kutuları: (min_yaw, max_yaw, hedef_yaw)
ANGLE_BUCKETS: Dict[str, tuple[float, float, float]] = {
    "left_90": (-105.0, -65.0, -85.0),
    "left_45": (-65.0, -25.0, -45.0),
    "front": (-15.0, 15.0, 0.0),
    "right_45": (25.0, 65.0, 45.0),
    "right_90": (65.0, 105.0, 85.0),
}


def extract_best_frames(
    video_path: str,
    output_dir: str = "data/extracted_frames",
    sample_fps: float = 5.0,
    min_blur_score: float = 35.0,
) -> dict:
    """
    5-10 sn'lik videodan farklı baş açılarındaki en net kareleri seçer ve kaydeder.
    """
    v_path = Path(video_path)
    if not v_path.exists():
        return {
            "valid": False,
            "extracted_count": 0,
            "frames": {},
            "warnings": ["Video dosyası bulunamadı."],
        }

    cap = cv2.VideoCapture(str(v_path))
    if not cap.isOpened():
        return {
            "valid": False,
            "extracted_count": 0,
            "frames": {},
            "warnings": ["Video dosyası açılamadı. Geçerli bir MP4/MOV yükleyin."],
        }

    native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_step = max(1, int(round(native_fps / sample_fps)))

    model_path = ensure_landmarker_model()
    base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        output_facial_transformation_matrixes=True,
        num_faces=1,
    )

    # Her açı kutusu için en iyi aday: {bucket: {"score": float, "frame": ndarray, "yaw": float, "blur": float}}
    best_candidates: Dict[str, dict] = {}
    frame_idx = 0

    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        while True:
            ret, bgr = cap.read()
            if not ret:
                break

            if frame_idx % frame_step != 0:
                frame_idx += 1
                continue
            frame_idx += 1

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h, w, _ = rgb.shape
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect(mp_image)

            if not result.face_landmarks or not result.facial_transformation_matrixes:
                continue

            landmarks = result.face_landmarks[0]
            xs = [lm.x * w for lm in landmarks]
            ys = [lm.y * h for lm in landmarks]
            x1, x2 = max(0, int(min(xs))), min(w, int(max(xs)))
            y1, y2 = max(0, int(min(ys))), min(h, int(max(ys)))

            face_crop = bgr[y1:y2, x1:x2]
            if face_crop.size == 0:
                continue

            gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
            blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            if blur_score < min_blur_score:
                continue

            mat = np.array(result.facial_transformation_matrixes[0])
            _, yaw, roll = _rotation_matrix_to_euler_angles(mat)
            if abs(roll) > 20.0:
                continue

            for bucket_name, (low, high, target_yaw) in ANGLE_BUCKETS.items():
                if low <= yaw <= high:
                    # Hem keskinliği yüksek hem hedef açıya yakın olan kareyi ödüllendir
                    quality_score = blur_score - (abs(yaw - target_yaw) * 1.5)
                    prev = best_candidates.get(bucket_name)
                    if prev is None or quality_score > prev["score"]:
                        best_candidates[bucket_name] = {
                            "score": quality_score,
                            "frame": bgr.copy(),
                            "yaw": round(yaw, 1),
                            "blur_score": round(blur_score, 1),
                        }
                    break

    cap.release()

    if not best_candidates:
        return {
            "valid": False,
            "extracted_count": 0,
            "frames": {},
            "warnings": ["Videodan net bir yüz karesi çıkarılamadı. Başınızı yavaşça sağdan sola çevirerek tekrar çekin."],
        }

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    saved_frames: Dict[str, dict] = {}
    for bucket_name, item in best_candidates.items():
        img_file = out_path / f"video_{bucket_name}.jpg"
        cv2.imwrite(str(img_file), item["frame"])
        saved_frames[bucket_name] = {
            "path": str(img_file).replace("\\", "/"),
            "yaw": item["yaw"],
            "blur_score": item["blur_score"],
        }

    return {
        "valid": True,
        "extracted_count": len(saved_frames),
        "frames": saved_frames,
        "warnings": [],
    }
