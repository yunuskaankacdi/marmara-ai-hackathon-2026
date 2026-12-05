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
    """Compute seam-free nose-centered Azimuthal Equidistant (Polar) UV coordinates in [0, 1].

    Eliminates the cylindrical atan2 back-of-head/neck wrap-around seam completely
    while preserving exact 5023 FLAME vertex indexing and maximizing frontal resolution.
    """
    cx, cy, cz = 0.0, -0.010, -0.010
    vx = vertices_m[:, 0] - cx
    vy = vertices_m[:, 1] - cy
    vz = vertices_m[:, 2] - cz

    norm = np.maximum(np.sqrt(vx * vx + vy * vy + vz * vz), 1e-8)
    nx = vx / norm
    ny = vy / norm
    nz = vz / norm

    # Tilt polar pole down by 65 deg so alpha=pi sits inside the open neck bottom
    # (zero wrap-around triangles on the back of the head/neck)
    ang = np.deg2rad(65.0)
    ny2 = ny * np.cos(ang) - nz * np.sin(ang)
    nz2 = ny * np.sin(ang) + nz * np.cos(ang)

    # Angle from +Z (nose front = 0, ears/scalp/chin = pi/2, pole inside open neck = pi)
    alpha = np.arccos(np.clip(nz2, -1.0, 1.0))
    radius = 0.48 * ((alpha / np.pi) ** 0.82)

    rho_xy = np.maximum(np.sqrt(nx * nx + ny2 * ny2), 1e-8)
    u = 0.5 + radius * (nx / rho_xy)
    v = 0.5 - radius * (ny2 / rho_xy)

    return np.stack([np.clip(u, 0.002, 0.998), np.clip(v, 0.002, 0.998)], axis=1).astype(np.float32)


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
        "subnasale": [float(x) for x in aligned_verts_m[3552]],
        "upper_lip": [float(x) for x in aligned_verts_m[3801]],
        "alar_left": [float(x) for x in aligned_verts_m[3831]],
        "alar_right": [float(x) for x in aligned_verts_m[3627]],
        "columella": [float(x) for x in aligned_verts_m[3571]],
    }
