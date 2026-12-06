import json
import math
from pathlib import Path
from typing import Dict, Optional, Tuple
import numpy as np
import trimesh

# 6 Temel + 6 Ek Burun Aracı Tanımları (Yarışma Şartnamesi Bölüm 6)
NOSE_TOOLS_SPEC: Dict[str, dict] = {
    # --- 6 TEMEL ARAÇ (24 Puan) ---
    "dorsal_hump": {
        "label": "Burun sırtı kemeri",
        "level": "basic",
        "unit": "mm",
        "min": -4.0,
        "max": 2.0,
        "step": 0.1,
        "default": 0.0,
        "reference_view": "right_90",
    },
    "tip_projection": {
        "label": "Burun ucu çıkıklığı",
        "level": "basic",
        "unit": "mm",
        "min": -4.0,
        "max": 4.0,
        "step": 0.1,
        "default": 0.0,
        "reference_view": "right_90",
    },
    "tip_rotation": {
        "label": "Burun ucu kalkıklığı",
        "level": "basic",
        "unit": "deg",
        "min": -15.0,
        "max": 15.0,
        "step": 0.5,
        "default": 0.0,
        "reference_view": "right_90",
    },
    "tip_width": {
        "label": "Burun ucu genişliği",
        "level": "basic",
        "unit": "mm",
        "min": -3.0,
        "max": 1.0,
        "step": 0.1,
        "default": 0.0,
        "reference_view": "front",
    },
    "alar_base_width": {
        "label": "Kanat tabanı genişliği",
        "level": "basic",
        "unit": "mm",
        "min": -4.0,
        "max": 2.0,
        "step": 0.1,
        "default": 0.0,
        "reference_view": "bottom",
    },
    "dorsum_width": {
        "label": "Burun sırtı genişliği",
        "level": "basic",
        "unit": "mm",
        "min": -2.0,
        "max": 2.0,
        "step": 0.1,
        "default": 0.0,
        "reference_view": "front",
    },
    # --- 6 EK ARAÇ (6 Puan) ---
    "radix_height": {
        "label": "Burun kökü",
        "level": "extra",
        "unit": "mm",
        "min": -3.0,
        "max": 3.0,
        "step": 0.1,
        "default": 0.0,
        "reference_view": "right_90",
    },
    "nose_length": {
        "label": "Burun uzunluğu",
        "level": "extra",
        "unit": "mm",
        "min": -5.0,
        "max": 5.0,
        "step": 0.1,
        "default": 0.0,
        "reference_view": "right_90",
    },
    "columella_show": {
        "label": "Delikler arası köprü",
        "level": "extra",
        "unit": "mm",
        "min": -3.0,
        "max": 3.0,
        "step": 0.1,
        "default": 0.0,
        "reference_view": "right_90",
    },
    "nostril_flare": {
        "label": "Kanat açıklığı",
        "level": "extra",
        "unit": "mm",
        "min": -2.0,
        "max": 2.0,
        "step": 0.1,
        "default": 0.0,
        "reference_view": "bottom",
    },
    "deviation_correction": {
        "label": "Eğrilik düzeltme",
        "level": "extra",
        "unit": "%",
        "min": 0.0,
        "max": 100.0,
        "step": 1.0,
        "default": 0.0,
        "reference_view": "front",
    },
    "supratip_break": {
        "label": "Uç üstü çukurluğu",
        "level": "extra",
        "unit": "mm",
        "min": -2.0,
        "max": 2.0,
        "step": 0.1,
        "default": 0.0,
        "reference_view": "right_45",
    },
}


def _to_millimeters(vertices: np.ndarray) -> Tuple[np.ndarray, float]:
    """Mesh metre cinsindense (boy < 1.0) otomatik milimetreye çevirir."""
    y_span = float(vertices[:, 1].max() - vertices[:, 1].min())
    scale = 1000.0 if y_span < 1.0 else 1.0
    return vertices * scale, scale


def detect_anatomical_landmarks(verts_mm: np.ndarray) -> Dict[str, np.ndarray]:
    """
    +Y yukarı, +Z ileri bakan kafa mesh'inde burun anatomik referans noktalarını bulur.
    """
    center_x = float(np.median(verts_mm[:, 0]))
    y_min, y_max = float(verts_mm[:, 1].min()), float(verts_mm[:, 1].max())
    y_mid = 0.5 * (y_min + y_max)
    y_span = y_max - y_min

    mask_center = (
        (np.abs(verts_mm[:, 0] - center_x) < 18.0)
        & (verts_mm[:, 1] > y_mid - 0.22 * y_span)
        & (verts_mm[:, 1] < y_mid + 0.15 * y_span)
    )
    if not np.any(mask_center):
        mask_center = np.ones(len(verts_mm), dtype=bool)

    candidate_indices = np.where(mask_center)[0]
    tip_idx = candidate_indices[int(np.argmax(verts_mm[candidate_indices, 2]))]
    pronasale = verts_mm[tip_idx].copy()

    def nearest_surface_point(target: np.ndarray) -> np.ndarray:
        dists = np.linalg.norm(verts_mm - target, axis=1)
        return verts_mm[int(np.argmin(dists))].copy()

    x0, y0, z0 = pronasale
    return {
        "pronasale": pronasale,
        "supratip": nearest_surface_point(np.array([x0, y0 + 8.0, z0 - 3.0])),
        "rhinion": nearest_surface_point(np.array([x0, y0 + 21.0, z0 - 9.0])),
        "nasion": nearest_surface_point(np.array([x0, y0 + 42.0, z0 - 16.0])),
        "glabella": nearest_surface_point(np.array([x0, y0 + 56.0, z0 - 14.0])),
        "subnasale": nearest_surface_point(np.array([x0, y0 - 15.0, z0 - 14.0])),
        "columella": nearest_surface_point(np.array([x0, y0 - 8.0, z0 - 6.0])),
        "labrale_superius": nearest_surface_point(np.array([x0, y0 - 27.0, z0 - 13.0])),
        "alar_left": nearest_surface_point(np.array([x0 + 15.0, y0 - 9.0, z0 - 12.0])),
        "alar_right": nearest_surface_point(np.array([x0 - 15.0, y0 - 9.0, z0 - 12.0])),
        "nostril_left": nearest_surface_point(np.array([x0 + 11.0, y0 - 11.0, z0 - 9.0])),
        "nostril_right": nearest_surface_point(np.array([x0 - 11.0, y0 - 11.0, z0 - 9.0])),
    }


def _gaussian_weights(
    verts_mm: np.ndarray,
    center: np.ndarray,
    sigma: float,
    anisotropic_scale: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> np.ndarray:
    """Merkezden kenara yumuşak azalan Gaussian ağırlık haritası üretir."""
    diff = (verts_mm - center) * np.array(anisotropic_scale, dtype=np.float64)
    d2 = np.sum(diff ** 2, axis=1)
    w = np.exp(-d2 / (2.0 * (sigma ** 2)))
    w[w < 0.015] = 0.0
    max_w = float(np.max(w))
    return (w / max_w) if max_w > 0 else w


def build_nose_delta_bank(verts_mm: np.ndarray) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """
    12 burun aracının her biri için 1 birimlik (1 mm, 1 derece veya %1)
    vertex deformasyon vektörlerini (N, 3) üretir.
    """
    lm = detect_anatomical_landmarks(verts_mm)
    n = len(verts_mm)
    x0 = float(lm["pronasale"][0])
    deltas: Dict[str, np.ndarray] = {}

    # 1. Burun sırtı kemeri
    w_hump = _gaussian_weights(verts_mm, lm["rhinion"], sigma=8.5, anisotropic_scale=(1.3, 0.85, 1.0))
    d_hump = np.zeros((n, 3), dtype=np.float64)
    d_hump[:, 2] = 0.92 * w_hump
    d_hump[:, 1] = 0.39 * w_hump
    deltas["dorsal_hump"] = d_hump

    # 2. Burun ucu çıkıklığı
    w_proj = _gaussian_weights(verts_mm, lm["pronasale"], sigma=9.5)
    d_proj = np.zeros((n, 3), dtype=np.float64)
    d_proj[:, 2] = 1.0 * w_proj
    deltas["tip_projection"] = d_proj

    # 3. Burun ucu kalkıklığı (1 derece yukarı/aşağı rotasyon)
    w_rot = _gaussian_weights(verts_mm, lm["pronasale"], sigma=11.0)
    pivot = lm["subnasale"] + np.array([0.0, 4.0, -4.0])
    rel = verts_mm - pivot
    theta = math.radians(1.0)
    rot_y = rel[:, 1] * math.cos(theta) - rel[:, 2] * math.sin(theta)
    rot_z = rel[:, 1] * math.sin(theta) + rel[:, 2] * math.cos(theta)
    d_rot = np.zeros((n, 3), dtype=np.float64)
    d_rot[:, 1] = w_rot * (rot_y - rel[:, 1])
    d_rot[:, 2] = w_rot * (rot_z - rel[:, 2])
    deltas["tip_rotation"] = d_rot

    # 4. Burun ucu genişliği (simetrik X genişleme/daralma)
    w_tip_w = _gaussian_weights(verts_mm, lm["pronasale"], sigma=8.0, anisotropic_scale=(0.8, 1.1, 1.0))
    sign_x = np.tanh((verts_mm[:, 0] - x0) / 2.5)
    d_tip_w = np.zeros((n, 3), dtype=np.float64)
    d_tip_w[:, 0] = 0.5 * sign_x * w_tip_w
    deltas["tip_width"] = d_tip_w

    # 5. Kanat tabanı genişliği
    w_alar = np.maximum(
        _gaussian_weights(verts_mm, lm["alar_left"], sigma=7.5),
        _gaussian_weights(verts_mm, lm["alar_right"], sigma=7.5),
    )
    d_alar = np.zeros((n, 3), dtype=np.float64)
    d_alar[:, 0] = 0.5 * sign_x * w_alar
    deltas["alar_base_width"] = d_alar

    # 6. Burun sırtı genişliği
    w_dorsum_w = _gaussian_weights(verts_mm, lm["rhinion"], sigma=9.0, anisotropic_scale=(0.9, 0.65, 1.0))
    d_dorsum_w = np.zeros((n, 3), dtype=np.float64)
    d_dorsum_w[:, 0] = 0.5 * sign_x * w_dorsum_w
    deltas["dorsum_width"] = d_dorsum_w

    # 7. Burun kökü
    w_radix = _gaussian_weights(verts_mm, lm["nasion"], sigma=9.0)
    d_radix = np.zeros((n, 3), dtype=np.float64)
    d_radix[:, 2] = 1.0 * w_radix
    deltas["radix_height"] = d_radix

    # 8. Burun uzunluğu
    w_len = _gaussian_weights(verts_mm, lm["pronasale"] + np.array([0.0, -3.0, -2.0]), sigma=11.5)
    d_len = np.zeros((n, 3), dtype=np.float64)
    d_len[:, 1] = -0.94 * w_len
    d_len[:, 2] = 0.34 * w_len
    deltas["nose_length"] = d_len

    # 9. Delikler arası köprü
    w_col = _gaussian_weights(verts_mm, lm["columella"], sigma=6.5)
    d_col = np.zeros((n, 3), dtype=np.float64)
    d_col[:, 1] = -0.75 * w_col
    d_col[:, 2] = 0.66 * w_col
    deltas["columella_show"] = d_col

    # 10. Kanat açıklığı
    w_flare = np.maximum(
        _gaussian_weights(verts_mm, lm["nostril_left"], sigma=6.5),
        _gaussian_weights(verts_mm, lm["nostril_right"], sigma=6.5),
    )
    d_flare = np.zeros((n, 3), dtype=np.float64)
    d_flare[:, 0] = 0.5 * sign_x * w_flare
    d_flare[:, 1] = 0.25 * w_flare
    deltas["nostril_flare"] = d_flare

    # 11. Eğrilik düzeltme (%0-100)
    nose_center = 0.5 * (lm["rhinion"] + lm["pronasale"])
    w_dev = _gaussian_weights(verts_mm, nose_center, sigma=15.0, anisotropic_scale=(1.0, 0.6, 1.0))
    face_mid_x = float(np.median(verts_mm[:, 0]))
    offset_x = float(nose_center[0] - face_mid_x)
    shift_per_pct = (-offset_x if abs(offset_x) > 0.5 else -2.5) / 100.0
    d_dev = np.zeros((n, 3), dtype=np.float64)
    d_dev[:, 0] = shift_per_pct * w_dev
    deltas["deviation_correction"] = d_dev

    # 12. Uç üstü çukurluğu
    w_supra = _gaussian_weights(verts_mm, lm["supratip"], sigma=6.0)
    d_supra = np.zeros((n, 3), dtype=np.float64)
    d_supra[:, 2] = -1.0 * w_supra
    deltas["supratip_break"] = d_supra

    return deltas, lm


def compute_measurements(verts_mm: np.ndarray, lm: Optional[Dict[str, np.ndarray]] = None) -> dict:
    """F15: Anatomik ölçüm çizgilerini ve açılarını (derece ve mm) hesaplar."""
    if lm is None:
        lm = detect_anatomical_landmarks(verts_mm)

    def angle_deg(p1: np.ndarray, vertex: np.ndarray, p2: np.ndarray) -> float:
        v1 = p1[1:3] - vertex[1:3]
        v2 = p2[1:3] - vertex[1:3]
        denom = (np.linalg.norm(v1) * np.linalg.norm(v2)) + 1e-8
        cos_a = float(np.clip(np.dot(v1, v2) / denom, -1.0, 1.0))
        return round(math.degrees(math.acos(cos_a)), 1)

    nasofrontal_angle = angle_deg(lm["glabella"], lm["nasion"], lm["pronasale"])
    nasolabial_angle = angle_deg(lm["pronasale"], lm["subnasale"], lm["labrale_superius"])
    tip_projection_mm = round(float(np.linalg.norm(lm["pronasale"][1:3] - lm["subnasale"][1:3])), 1)
    nose_length_mm = round(float(np.linalg.norm(lm["pronasale"][1:3] - lm["nasion"][1:3])), 1)
    alar_width_mm = round(float(np.linalg.norm(lm["alar_left"] - lm["alar_right"])), 1)

    return {
        "nasofrontal_angle_deg": nasofrontal_angle,
        "nasolabial_angle_deg": nasolabial_angle,
        "tip_projection_mm": tip_projection_mm,
        "nose_length_mm": nose_length_mm,
        "alar_width_mm": alar_width_mm,
    }


def apply_edits_and_diff(
    verts_mm: np.ndarray,
    deltas: Dict[str, np.ndarray],
    slider_values: Dict[str, float],
) -> Tuple[np.ndarray, np.ndarray]:
    """Seçilen slider değerlerini uygular ve F16 mm fark haritasını döndürür."""
    edited = verts_mm.copy()
    for tool_id, val in slider_values.items():
        if tool_id in deltas and val != 0.0:
            spec = NOSE_TOOLS_SPEC[tool_id]
            clamped = float(np.clip(val, spec["min"], spec["max"]))
            edited += clamped * deltas[tool_id]

    diff_mm = np.linalg.norm(edited - verts_mm, axis=1)
    return edited, diff_mm


def export_frontend_delta_package(
    mesh_path: str,
    output_json_path: str = "data/nose_deltas.json",
) -> dict:
    """
    Three.js frontend için 12 aracın sadece sıfır olmayan vertex indeks ve
    vektörlerini (sparse format) kompakt JSON olarak dışa aktarır.
    """
    mesh = trimesh.load(mesh_path, process=False)
    verts_mm, scale = _to_millimeters(np.asarray(mesh.vertices, dtype=np.float64))
    deltas, lm = build_nose_delta_bank(verts_mm)
    measurements = compute_measurements(verts_mm, lm)

    sparse_tools: Dict[str, dict] = {}
    for tool_id, spec in NOSE_TOOLS_SPEC.items():
        d = deltas[tool_id] / scale
        mag = np.linalg.norm(d, axis=1)
        nz_idx = np.where(mag > 1e-6)[0]
        sparse_tools[tool_id] = {
            **spec,
            "vertex_indices": nz_idx.tolist(),
            "deltas": np.round(d[nz_idx], 6).tolist(),
        }

    payload = {
        "scale_to_mm": scale,
        "vertex_count": len(verts_mm),
        "measurements_before": measurements,
        "landmarks_mm": {k: np.round(v, 2).tolist() for k, v in lm.items()},
        "tools": sparse_tools,
    }

    out = Path(output_json_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return payload