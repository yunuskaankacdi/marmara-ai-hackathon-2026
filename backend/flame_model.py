"""Pure-NumPy loader, anatomical landmarks, and UV/alignment helpers for FLAME 2023 Open."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

# FLAME is naturally in meters -> 1.0 model unit = 1000.0 mm (matches frontend BACKEND_CONTRACT.md)
MODEL_UNIT_SCALE = 1.0
UNIT_SCALE_MM = 1000.0

# Pre-verified FLAME 2023 Open (5023-vertex topology) nose & face anchor indices
FLAME_ANCHOR_INDICES: Dict[str, int] = {
    "pronasale": 3564,   # Nose tip (+Z max)
}


def load_flame_template(pkl_path: str | Path) -> dict:
    """Load FLAME 2023 Open pickle without requiring chumpy."""
    with open(pkl_path, "rb") as f:
        data = pickle.load(f, encoding="latin1")

    v_template = np.asarray(data["v_template"], dtype=np.float64)
    faces = np.asarray(data["f"], dtype=np.int32)
    shapedirs = np.asarray(data["shapedirs"], dtype=np.float64)

    return {
        "v_template": v_template,
        "faces": faces,
        "shapedirs": shapedirs,
        "shape_dirs": shapedirs[:, :, :300],
        "expr_dirs": shapedirs[:, :, 300:400],
    }


def compute_face_uvs(vertices_m: np.ndarray) -> np.ndarray:
    """Compute seamless front-focused cylindrical UV coordinates in [0, 1]."""
    cx, cy, cz = 0.0, -0.015, -0.015
    dx = vertices_m[:, 0] - cx
    dz = vertices_m[:, 2] - cz

    theta = np.arctan2(dx, dz)  # [-pi, pi], 0 is +Z front
    norm_theta = theta / np.pi  # [-1, 1]
    u = 0.5 + 0.5 * np.sign(norm_theta) * (np.abs(norm_theta) ** 0.72)

    y_min, y_max = vertices_m[:, 1].min(), vertices_m[:, 1].max()
    v = 1.0 - np.clip((vertices_m[:, 1] - y_min) / (y_max - y_min + 1e-8), 0.0, 1.0)

    return np.stack([np.clip(u, 0.001, 0.999), np.clip(v, 0.001, 0.999)], axis=1).astype(np.float32)


def align_and_scale_vertices(vertices_m: np.ndarray) -> Tuple[np.ndarray, dict]:
    """Center head around facial origin in meters (+Z front, +Y up, +X subject's left)."""
    center = np.array([0.0, -0.010, 0.010], dtype=np.float64)
    aligned = (vertices_m - center) * MODEL_UNIT_SCALE
    meta = {
        "unit_scale_mm": UNIT_SCALE_MM,
        "center_m": center.tolist(),
    }
    return aligned.astype(np.float32), meta


def _nearest_vertex(verts: np.ndarray, target_xyz: np.ndarray) -> list[float]:
    idx = int(np.argmin(np.linalg.norm(verts - target_xyz[None, :], axis=1)))
    return [float(x) for x in verts[idx]]


def extract_anatomical_landmarks(aligned_verts_m: np.ndarray) -> Dict[str, list[float]]:
    """Extract 9 anatomical 3D nose landmarks aligned with frontend BACKEND_CONTRACT.md."""
    tip = aligned_verts_m[FLAME_ANCHOR_INDICES["pronasale"]]
    # Offset targets relative to pronasale on aligned FLAME coordinates (meters)
    tx, ty, tz = float(tip[0]), float(tip[1]), float(tip[2])
    return {
        "glabella": _nearest_vertex(aligned_verts_m, np.array([tx, ty + 0.042, tz - 0.024])),
        "sellion": _nearest_vertex(aligned_verts_m, np.array([tx, ty + 0.031, tz - 0.025])),
        "rhinion": _nearest_vertex(aligned_verts_m, np.array([tx, ty + 0.018, tz - 0.014])),
        "pronasale": [tx, ty, tz],
        "subnasale": _nearest_vertex(aligned_verts_m, np.array([tx, ty - 0.010, tz - 0.015])),
        "upper_lip": _nearest_vertex(aligned_verts_m, np.array([tx, ty - 0.022, tz - 0.016])),
        "alar_left": _nearest_vertex(aligned_verts_m, np.array([tx + 0.016, ty - 0.004, tz - 0.016])),
        "alar_right": _nearest_vertex(aligned_verts_m, np.array([tx - 0.016, ty - 0.004, tz - 0.016])),
        "columella": _nearest_vertex(aligned_verts_m, np.array([tx, ty - 0.006, tz - 0.008])),
    }
