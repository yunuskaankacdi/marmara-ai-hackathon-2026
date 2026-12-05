"""Photo quality/pose validation & video keyframe extraction using MediaPipe FaceLandmarker + OpenCV."""

from __future__ import annotations

import io
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener

register_heif_opener()


def extract_exif_focal_px(raw_bytes: bytes, img_w: int, img_h: int) -> Optional[float]:
    """Estimate focal length in pixels from EXIF (FocalLengthIn35mmFilm or FocalLength)."""
    if not raw_bytes:
        return None
    try:
        pil_img = Image.open(io.BytesIO(raw_bytes))
        exif = pil_img.getexif()
        if not exif:
            return None
        # 41989 = FocalLengthIn35mmFilm (35mm full frame width = 36mm)
        f35 = exif.get(41989)
        if f35 is None:
            exif_ifd = exif.get_ifd(0x8769)
            if exif_ifd:
                f35 = exif_ifd.get(41989)
        if f35 is not None:
            f35_val = float(f35)
            if 12.0 <= f35_val <= 120.0:
                return (f35_val / 36.0) * float(max(img_w, img_h))
    except Exception:
        pass
    return None


def decode_image_bytes_to_bgr(raw_bytes: bytes, max_side: int = 1600) -> Optional[np.ndarray]:
    """Decode JPG/PNG/WEBP/HEIC bytes with EXIF orientation fix into BGR numpy array."""
    if not raw_bytes:
        return None
    try:
        pil_img = Image.open(io.BytesIO(raw_bytes))
        pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
        rgb = np.asarray(pil_img, dtype=np.uint8)
        img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception:
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return None

    h, w = img.shape[:2]
    if max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return img

SLOT_LABELS_TR = {
    "front": "Ön fotoğraf",
    "oblique_right": "Sağ çapraz (+45°)",
    "oblique_left": "Sol çapraz (−45°)",
    "profile_right": "Sağ profil (+90°)",
    "profile_left": "Sol profil (−90°)",
}

# Expected yaw angle ranges in degrees (positive = turned right, negative = turned left)
EXPECTED_YAW_RANGES: Dict[str, Tuple[float, float]] = {
    "front": (-18.0, 18.0),
    "oblique_right": (15.0, 68.0),
    "oblique_left": (-68.0, -15.0),
    "profile_right": (45.0, 105.0),
    "profile_left": (-105.0, -45.0),
}


@dataclass
class ValidationIssue:
    slot: str
    level: str  # "error" | "warning"
    message_tr: str


@dataclass
class FrameAnalysis:
    ok: bool
    yaw_deg: float
    pitch_deg: float
    blur_score: float
    brightness: float
    face_area_ratio: float
    landmarks_2d: Optional[np.ndarray] = None  # (478, 3) normalized
    transform_matrix: Optional[np.ndarray] = None  # (4, 4)


class MediaQualityInspector:
    """Thread-safe wrapper around MediaPipe FaceLandmarker for image QC and video frame mining."""

    def __init__(self, model_path: str | Path):
        opts = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE,
            output_facial_transformation_matrixes=True,
            num_faces=1,
            min_face_detection_confidence=0.4,
            min_face_presence_confidence=0.4,
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(opts)

    @staticmethod
    def _rotation_matrix_to_yaw_pitch(mat: np.ndarray) -> Tuple[float, float]:
        r = mat[:3, :3]
        yaw = np.degrees(np.arctan2(r[0, 2], r[2, 2]))
        pitch = np.degrees(np.arcsin(np.clip(-r[1, 2], -1.0, 1.0)))
        return float(yaw), float(pitch)

    def analyze_bgr(self, image_bgr: np.ndarray) -> FrameAnalysis:
        h, w = image_bgr.shape[:2]
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        brightness = float(gray.mean())

        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = self.landmarker.detect(mp_img)

        if not res.face_landmarks:
            return FrameAnalysis(
                ok=False,
                yaw_deg=0.0,
                pitch_deg=0.0,
                blur_score=blur_score,
                brightness=brightness,
                face_area_ratio=0.0,
            )

        lms = np.array([[p.x, p.y, p.z] for p in res.face_landmarks[0]], dtype=np.float32)
        xs = lms[:, 0]
        ys = lms[:, 1]
        face_area_ratio = float((xs.max() - xs.min()) * (ys.max() - ys.min()))

        mat = None
        if res.facial_transformation_matrixes:
            mat = np.asarray(res.facial_transformation_matrixes[0], dtype=np.float32)
            yaw_deg, pitch_deg = self._rotation_matrix_to_yaw_pitch(mat)
        else:
            # Fallback yaw estimation from nose tip vs eye midpoint
            nose_x = float(lms[1, 0])
            eye_mid_x = 0.5 * (float(lms[33, 0]) + float(lms[263, 0]))
            eye_w = max(abs(float(lms[263, 0]) - float(lms[33, 0])), 1e-4)
            yaw_deg = float(np.clip((nose_x - eye_mid_x) / eye_w * 55.0, -90.0, 90.0))
            pitch_deg = 0.0

        return FrameAnalysis(
            ok=True,
            yaw_deg=yaw_deg,
            pitch_deg=pitch_deg,
            blur_score=blur_score,
            brightness=brightness,
            face_area_ratio=face_area_ratio,
            landmarks_2d=lms,
            transform_matrix=mat,
        )

    def validate_slot_images(self, images: Dict[str, np.ndarray]) -> Tuple[bool, List[dict], Dict[str, FrameAnalysis]]:
        issues: List[ValidationIssue] = []
        analyses: Dict[str, FrameAnalysis] = {}

        for required in ("front", "oblique_right", "oblique_left"):
            if required not in images or images[required] is None:
                issues.append(ValidationIssue(required, "error", f"{SLOT_LABELS_TR[required]} zorunludur."))

        for slot, img in images.items():
            if img is None:
                continue
            label = SLOT_LABELS_TR.get(slot, slot)
            analysis = self.analyze_bgr(img)
            analyses[slot] = analysis

            if not analysis.ok:
                # Extreme profile (±90°), bottom (basal), or extra hair/top views do not require MediaPipe landmarks
                is_optional_angle = (
                    slot.startswith("profile_")
                    or slot == "bottom"
                    or slot.startswith("extra_")
                )
                if not is_optional_angle:
                    issues.append(ValidationIssue(slot, "error", f"{label} içinde yüz net tespit edilemedi. Aydınlık ve tam kadraj çekim deneyin."))
                continue

            if analysis.blur_score < 28.0 and slot != "bottom" and not slot.startswith("extra_"):
                issues.append(ValidationIssue(slot, "warning", f"{label} biraz bulanık görünüyor; daha net bir kare önerilir."))

            if analysis.brightness < 45.0:
                issues.append(ValidationIssue(slot, "warning", f"{label} fazla karanlık; yüzün daha aydınlık olması doku kalitesini artırır."))
            elif analysis.brightness > 235.0:
                issues.append(ValidationIssue(slot, "warning", f"{label} aşırı parlak; ışık patlaması ten dokusunu bozabilir."))

            if analysis.face_area_ratio < 0.05:
                issues.append(ValidationIssue(slot, "warning", f"{label} içinde yüz kadrajda çok küçük kalmış; kameraya biraz daha yaklaşın."))

            # Check yaw direction consistency (allow flipped convention warning rather than hard block if user mirrored selfie)
            if slot in EXPECTED_YAW_RANGES:
                lo, hi = EXPECTED_YAW_RANGES[slot]
                if slot == "front" and not (lo <= analysis.yaw_deg <= hi):
                    issues.append(ValidationIssue(slot, "warning", "Ön fotoğrafta baş hafif dönük görünüyor; kameraya düz bakmanız önerilir."))
                elif slot in ("oblique_right", "oblique_left"):
                    if abs(analysis.yaw_deg) < 12.0:
                        issues.append(ValidationIssue(slot, "warning", f"{label} açısı neredeyse düz görünüyor (~45° çevrilmesi önerilir)."))
                    elif abs(analysis.yaw_deg) > 78.0:
                        issues.append(ValidationIssue(slot, "warning", f"{label} açısı çok fazla dönük görünüyor (~45° çapraz açı önerilir)."))
                elif slot in ("profile_right", "profile_left"):
                    if abs(analysis.yaw_deg) < 35.0:
                        issues.append(ValidationIssue(slot, "warning", f"{label} açısı profil için yetersiz görünüyor (~90° yan profil önerilir)."))

        # Cross-slot check: right and left oblique/profile slots must face opposite directions (invariant to selfie mirroring)
        for right_slot, left_slot, pair_name in (
            ("oblique_right", "oblique_left", "Sağ ve sol çapraz fotoğraflar"),
            ("profile_right", "profile_left", "Sağ ve sol profil fotoğraflar"),
        ):
            ra = analyses.get(right_slot)
            la = analyses.get(left_slot)
            if ra and la and ra.ok and la.ok:
                if abs(ra.yaw_deg) >= 12.0 and abs(la.yaw_deg) >= 12.0 and (ra.yaw_deg * la.yaw_deg > 0):
                    issues.append(
                        ValidationIssue(
                            left_slot,
                            "warning",
                            f"{pair_name} aynı yöne bakıyor görünüyor; birinin sağa, diğerinin sola dönük olması gerekir.",
                        )
                    )

        has_error = any(i.level == "error" for i in issues)
        return (not has_error), [asdict(i) for i in issues], analyses

    def extract_best_video_frames(
        self,
        video_path: str | Path,
        max_frames: int = 4,
        sample_stride: int = 4,
    ) -> List[Tuple[np.ndarray, FrameAnalysis]]:
        """Sample sharp, angle-diverse face frames from an optional 5-10s video (+5 bonus)."""
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return []

        candidates: List[Tuple[np.ndarray, FrameAnalysis]] = []
        idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if idx % sample_stride == 0:
                    # Downscale very large phone videos for fast QC
                    h, w = frame.shape[:2]
                    if max(h, w) > 1024:
                        scale = 1024.0 / max(h, w)
                        frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
                    info = self.analyze_bgr(frame)
                    if info.ok and info.blur_score >= 30.0:
                        candidates.append((frame, info))
                idx += 1
        finally:
            cap.release()

        if not candidates:
            return []

        # Pick sharpest frames across distinct yaw angle buckets [-90..-40, -40..-10, 10..40, 40..90]
        buckets = [(-95, -40), (-40, -10), (10, 40), (40, 95)]
        selected: List[Tuple[np.ndarray, FrameAnalysis]] = []
        for lo, hi in buckets:
            in_bucket = [c for c in candidates if lo <= c[1].yaw_deg <= hi]
            if in_bucket:
                best = max(in_bucket, key=lambda item: item[1].blur_score)
                selected.append(best)

        if len(selected) < max_frames:
            remaining = sorted(candidates, key=lambda item: item[1].blur_score, reverse=True)
            for item in remaining:
                if len(selected) >= max_frames:
                    break
                if all(abs(item[1].yaw_deg - s[1].yaw_deg) > 10.0 for s in selected):
                    selected.append(item)

        return selected[:max_frames]
