import math
import urllib.request
from pathlib import Path
from typing import Dict, List, Literal, Optional
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

PoseType = Literal["front", "right_45", "left_45", "right_90", "left_90"]

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
DEFAULT_MODEL_PATH = Path("data/templates/face_landmarker.task")

POSE_LABELS_TR: Dict[str, str] = {
    "front": "Ön fotoğraf",
    "right_45": "Sağ çapraz (~45°) fotoğraf",
    "left_45": "Sol çapraz (~45°) fotoğraf",
    "right_90": "Sağ profil (~90°) fotoğraf",
    "left_90": "Sol profil (~90°) fotoğraf",
}

POSE_YAW_RANGES: Dict[str, tuple[float, float]] = {
    "front": (-15.0, 15.0),
    "right_45": (25.0, 65.0),
    "left_45": (-65.0, -25.0),
    "right_90": (65.0, 105.0),
    "left_90": (-105.0, -65.0),
}


def ensure_landmarker_model(model_path: Path = DEFAULT_MODEL_PATH) -> Path:
    """MediaPipe Face Landmarker model dosyası yoksa otomatik indirir."""
    if not model_path.exists():
        model_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Face Landmarker modeli indiriliyor -> {model_path}...")
        urllib.request.urlretrieve(MODEL_URL, str(model_path))
    return model_path


def _rotation_matrix_to_euler_angles(mat: np.ndarray) -> tuple[float, float, float]:
    """4x4 dönüşüm matrisinden (pitch, yaw, roll) açılarını derece cinsinden çıkarır."""
    r = mat[:3, :3]
    sy = math.sqrt(r[0, 0] ** 2 + r[1, 0] ** 2)
    singular = sy < 1e-6

    if not singular:
        pitch = math.atan2(r[2, 1], r[2, 2])
        yaw = math.atan2(-r[2, 0], sy)
        roll = math.atan2(r[1, 0], r[0, 0])
    else:
        pitch = math.atan2(-r[1, 2], r[1, 1])
        yaw = math.atan2(-r[2, 0], sy)
        roll = 0.0

    return math.degrees(pitch), math.degrees(yaw), math.degrees(roll)


def analyze_single_image(
    image_path: str,
    expected_pose: PoseType,
    min_blur_score: float = 45.0,
) -> dict:
    """Tek bir fotoğrafın yüz, poz, netlik ve ışık kalitesini kontrol eder."""
    label = POSE_LABELS_TR.get(expected_pose, expected_pose)
    path = Path(image_path)

    if not path.exists():
        return {
            "valid": False,
            "pose": expected_pose,
            "warnings": [f"{label} dosyası bulunamadı."],
            "metrics": {},
        }

    bgr = cv2.imread(str(path))
    if bgr is None:
        return {
            "valid": False,
            "pose": expected_pose,
            "warnings": [f"{label} okunamadı. Lütfen geçerli bir JPG veya PNG yükleyin."],
            "metrics": {},
        }

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w, _ = rgb.shape

    model_path = ensure_landmarker_model()
    base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        output_facial_transformation_matrixes=True,
        num_faces=2,
    )

    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect(mp_image)

    warnings: List[str] = []

    if not result.face_landmarks:
        return {
            "valid": False,
            "pose": expected_pose,
            "warnings": [f"{label} içinde yüz tespit edilemedi. Yüzünüzün net ve aydınlık göründüğünden emin olun."],
            "metrics": {},
        }

    if len(result.face_landmarks) > 1:
        warnings.append(f"{label} içinde birden fazla kişi görünüyor. Kadrajda yalnızca tek kişi olmalıdır.")

    landmarks = result.face_landmarks[0]
    xs = [lm.x * w for lm in landmarks]
    ys = [lm.y * h for lm in landmarks]
    x1, x2 = max(0, int(min(xs))), min(w, int(max(xs)))
    y1, y2 = max(0, int(min(ys))), min(h, int(max(ys)))

    face_area_ratio = ((x2 - x1) * (y2 - y1)) / float(w * h)
    if face_area_ratio < 0.06:
        warnings.append(f"{label} içinde yüz çok uzakta. Kameraya biraz daha yaklaşın.")

    face_crop = bgr[y1:y2, x1:x2]
    blur_score = 0.0
    brightness = 0.0
    if face_crop.size > 0:
        gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
        blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        brightness = float(np.mean(gray))

        if blur_score < min_blur_score:
            warnings.append(f"{label} bulanık görünüyor. Kamerayı sabit tutup tekrar çekin.")
        if brightness < 55:
            warnings.append(f"{label} çok karanlık. Daha aydınlık bir ortamda çekim yapın.")
        elif brightness > 225:
            warnings.append(f"{label} aşırı parlak. Yüzünüze doğrudan vuran sert ışığı azaltın.")

    pitch, yaw, roll = 0.0, 0.0, 0.0
    if result.facial_transformation_matrixes:
        mat = np.array(result.facial_transformation_matrixes[0])
        pitch, yaw, roll = _rotation_matrix_to_euler_angles(mat)

        min_yaw, max_yaw = POSE_YAW_RANGES[expected_pose]
        if expected_pose == "front":
            if abs(yaw) > 15.0:
                warnings.append(f"{label} için başınız tam karşıya bakmalıdır (şu an {abs(yaw):.0f}° dönük).")
        else:
            abs_yaw = abs(yaw)
            expected_min, expected_max = abs(min_yaw), abs(max_yaw)
            low, high = min(expected_min, expected_max), max(expected_min, expected_max)
            if abs_yaw < low:
                warnings.append(f"{label} için başınızı biraz daha çevirin (yaklaşık {int((low+high)/2)}° olmalı).")
            elif abs_yaw > high:
                warnings.append(f"{label} için başınızı fazla çevirdiniz (yaklaşık {int((low+high)/2)}° olmalı).")

        if abs(roll) > 18.0:
            warnings.append(f"{label} içinde başınız yana eğik duruyor. Başınızı dik tutun.")

    return {
        "valid": len(warnings) == 0,
        "pose": expected_pose,
        "warnings": warnings,
        "metrics": {
            "yaw": round(yaw, 1),
            "pitch": round(pitch, 1),
            "roll": round(roll, 1),
            "blur_score": round(blur_score, 1),
            "brightness": round(brightness, 1),
            "face_area_ratio": round(face_area_ratio, 3),
        },
    }


def validate_photo_set(
    front_path: str,
    right_45_path: str,
    left_45_path: str,
    right_90_path: Optional[str] = None,
    left_90_path: Optional[str] = None,
) -> dict:
    """Yüklenen tüm zorunlu ve isteğe bağlı fotoğrafları topluca doğrular."""
    checks = [
        analyze_single_image(front_path, "front"),
        analyze_single_image(right_45_path, "right_45"),
        analyze_single_image(left_45_path, "left_45"),
    ]
    if right_90_path:
        checks.append(analyze_single_image(right_90_path, "right_90"))
    if left_90_path:
        checks.append(analyze_single_image(left_90_path, "left_90"))

    all_warnings = [w for item in checks for w in item["warnings"]]
    return {
        "valid": len(all_warnings) == 0,
        "warnings": all_warnings,
        "details": {item["pose"]: item for item in checks},
    }
