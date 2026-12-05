"""Anatomical nose morph target definitions matching frontend BACKEND_CONTRACT.md IDs."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List

import numpy as np


@dataclass(frozen=True)
class NoseToolSpec:
    id: str
    name: str
    description: str
    tier: str  # "basic" | "extra"
    ref_view: str
    unit: str  # "mm" | "derece" | "%"
    min_val: float
    max_val: float
    step: float


NOSE_TOOLS: List[NoseToolSpec] = [
    NoseToolSpec("dorsal_hump", "Burun Sırtı Kemeri", "Yandan bakınca görünen kemer azaltılır ya da artırılır", "basic", "profile_right", "mm", -4.0, 2.0, 0.1),
    NoseToolSpec("tip_projection", "Burun Ucu Çıkıklığı", "Burun ucu yüzden öne çıkar ya da geri gider", "basic", "profile_right", "mm", -4.0, 4.0, 0.1),
    NoseToolSpec("tip_rotation", "Burun Ucu Kalkıklığı", "Burun ucu yukarı kalkar ya da aşağı iner", "basic", "profile_right", "derece", -15.0, 15.0, 0.5),
    NoseToolSpec("tip_width", "Burun Ucu Genişliği", "Burun ucu incelir ya da genişler", "basic", "front", "mm", -3.0, 1.0, 0.1),
    NoseToolSpec("alar_base_width", "Kanat Tabanı Genişliği", "Burun kanatlarının yüze birleştiği genişlik", "basic", "bottom", "mm", -4.0, 2.0, 0.1),
    NoseToolSpec("dorsum_width", "Burun Sırtı Genişliği", "Önden bakışta burun sırt çizgisinin genişliği", "basic", "front", "mm", -2.0, 2.0, 0.1),
    NoseToolSpec("radix_height", "Burun Kökü", "Gözler arasındaki başlangıç noktasının yüksekliği", "extra", "profile_right", "mm", -3.0, 3.0, 0.1),
    NoseToolSpec("nose_length", "Burun Uzunluğu", "Burun kökünden ucuna olan toplam uzunluk", "extra", "profile_right", "mm", -5.0, 5.0, 0.1),
    NoseToolSpec("columella_show", "Delikler Arası Köprü", "Burun delikleri arasındaki köprünün yandan görünürlüğü", "extra", "profile_right", "mm", -3.0, 3.0, 0.1),
    NoseToolSpec("nostril_flare", "Kanat Açıklığı", "Burun deliklerinin dışa açılma ve kavisi", "extra", "bottom", "mm", -2.0, 2.0, 0.1),
    NoseToolSpec("deviation_correction", "Eğrilik Düzeltme", "Eğri burnu yüzün orta çizgisine yaklaştırır", "extra", "front", "%", 0.0, 100.0, 1.0),
    NoseToolSpec("supratip_break", "Uç Üstü Çukurluğu", "Burun ucunun hemen üstündeki hafif estetik çukurluk", "extra", "oblique_right", "mm", -2.0, 2.0, 0.1),
]


def _gaussian_anisotropic(v: np.ndarray, center: np.ndarray, sigmas: np.ndarray, z_min: float) -> np.ndarray:
    diff = (v - center[None, :]) / sigmas[None, :]
    w = np.exp(-0.5 * np.sum(diff ** 2, axis=1))
    w[v[:, 2] < z_min] = 0.0
    return w


def _normalize_unit_mm(delta_m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(delta_m, axis=1)
    peak = float(norms.max())
    if peak < 1e-9:
        return delta_m
    return delta_m * (0.001 / peak)


def compute_nose_morph_targets(aligned_verts_m: np.ndarray) -> Dict[str, np.ndarray]:
    """Compute all 12 unit-calibrated morph targets in meters (1 mm = 0.001 m)."""
    v = aligned_verts_m.astype(np.float64)
    z_min = 0.032  # aligned center shifts Z by -0.010
    targets_m: Dict[str, np.ndarray] = {}

    # 1. dorsal_hump
    w = _gaussian_anisotropic(v, np.array([0.0, 0.021, 0.051]), np.array([0.011, 0.011, 0.016]), z_min)
    d = np.zeros_like(v)
    d[:, 2] = w
    d[:, 1] = 0.15 * w
    targets_m["dorsal_hump"] = _normalize_unit_mm(d)

    # 2. tip_projection
    w = _gaussian_anisotropic(v, np.array([0.0, 0.000, 0.062]), np.array([0.013, 0.010, 0.014]), z_min)
    d = np.zeros_like(v)
    d[:, 2] = w
    targets_m["tip_projection"] = _normalize_unit_mm(d)

    # 3. tip_rotation (1 deg)
    pivot = np.array([0.0, 0.022, 0.046])
    w = _gaussian_anisotropic(v, np.array([0.0, -0.001, 0.060]), np.array([0.014, 0.012, 0.016]), z_min)
    theta = np.deg2rad(1.0)
    rel = v - pivot[None, :]
    d = np.zeros_like(v)
    d[:, 1] = w * (rel[:, 1] * (np.cos(theta) - 1.0) + rel[:, 2] * np.sin(theta))
    d[:, 2] = w * (-rel[:, 1] * np.sin(theta) + rel[:, 2] * (np.cos(theta) - 1.0))
    targets_m["tip_rotation"] = d

    # 4. tip_width
    w = _gaussian_anisotropic(v, np.array([0.0, 0.000, 0.060]), np.array([0.014, 0.009, 0.012]), z_min)
    d = np.zeros_like(v)
    d[:, 0] = w * np.tanh(v[:, 0] / 0.004)
    targets_m["tip_width"] = _normalize_unit_mm(d)

    # 5. alar_base_width
    wl = _gaussian_anisotropic(v, np.array([-0.015, -0.004, 0.050]), np.array([0.009, 0.008, 0.011]), z_min)
    wr = _gaussian_anisotropic(v, np.array([0.015, -0.004, 0.050]), np.array([0.009, 0.008, 0.011]), z_min)
    d = np.zeros_like(v)
    d[:, 0] = (-wl + wr)
    targets_m["alar_base_width"] = _normalize_unit_mm(d)

    # 6. dorsum_width
    wl = _gaussian_anisotropic(v, np.array([-0.008, 0.018, 0.049]), np.array([0.007, 0.015, 0.012]), z_min)
    wr = _gaussian_anisotropic(v, np.array([0.008, 0.018, 0.049]), np.array([0.007, 0.015, 0.012]), z_min)
    d = np.zeros_like(v)
    d[:, 0] = (-wl + wr)
    targets_m["dorsum_width"] = _normalize_unit_mm(d)

    # 7. radix_height
    w = _gaussian_anisotropic(v, np.array([0.0, 0.038, 0.040]), np.array([0.010, 0.009, 0.012]), z_min)
    d = np.zeros_like(v)
    d[:, 2] = w
    targets_m["radix_height"] = _normalize_unit_mm(d)

    # 8. nose_length
    w = _gaussian_anisotropic(v, np.array([0.0, -0.002, 0.060]), np.array([0.014, 0.012, 0.014]), z_min)
    d = np.zeros_like(v)
    d[:, 1] = -0.9 * w
    d[:, 2] = 0.43 * w
    targets_m["nose_length"] = _normalize_unit_mm(d)

    # 9. columella_show
    w = _gaussian_anisotropic(v, np.array([0.0, -0.008, 0.056]), np.array([0.007, 0.006, 0.009]), z_min)
    d = np.zeros_like(v)
    d[:, 1] = -w
    d[:, 2] = 0.25 * w
    targets_m["columella_show"] = _normalize_unit_mm(d)

    # 10. nostril_flare
    wl = _gaussian_anisotropic(v, np.array([-0.013, -0.003, 0.053]), np.array([0.007, 0.006, 0.009]), z_min)
    wr = _gaussian_anisotropic(v, np.array([0.013, -0.003, 0.053]), np.array([0.007, 0.006, 0.009]), z_min)
    d = np.zeros_like(v)
    d[:, 0] = (-wl + wr)
    d[:, 2] = 0.3 * (wl + wr)
    targets_m["nostril_flare"] = _normalize_unit_mm(d)

    # 11. deviation_correction
    w = _gaussian_anisotropic(v, np.array([0.0, 0.010, 0.055]), np.array([0.015, 0.020, 0.018]), z_min)
    d = np.zeros_like(v)
    d[:, 0] = w
    targets_m["deviation_correction"] = _normalize_unit_mm(d) * 0.05

    # 12. supratip_break
    w = _gaussian_anisotropic(v, np.array([0.0, 0.009, 0.060]), np.array([0.010, 0.006, 0.010]), z_min)
    d = np.zeros_like(v)
    d[:, 2] = w
    targets_m["supratip_break"] = _normalize_unit_mm(d)

    return {k: delta.astype(np.float32) for k, delta in targets_m.items()}


def export_frontend_morph_json(morph_targets: Dict[str, np.ndarray], threshold: float = 1e-6) -> dict:
    """Convert dense (N,3) deltas into sparse BackendMorphTarget JSON expected by frontend."""
    out = {}
    for tool_id, delta in morph_targets.items():
        norms = np.linalg.norm(delta, axis=1)
        mask = norms > threshold
        indices = np.where(mask)[0]
        deltas = delta[indices].reshape(-1)
        out[tool_id] = {
            "indices": [int(i) for i in indices],
            "deltas_per_unit": [round(float(x), 7) for x in deltas],
        }
    return out


def tools_metadata_json() -> List[dict]:
    return [asdict(t) for t in NOSE_TOOLS]
