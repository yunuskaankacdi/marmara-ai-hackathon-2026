"""Separate Hair Shell Mesh & Texture Builder (Stage 3).

Builds a standalone scalp/hair shell node from the fitted FLAME head without
modifying the 5023-vertex face topology, nose morph targets, or face texture.
Falls back cleanly to None on any failure so the face model always ships.
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np
from PIL import Image


def _sample_dominant_hair_rgb(face_tex_img: Image.Image) -> np.ndarray:
    """Sample representative hair RGB from the upper crown of the fitted face texture."""
    arr = np.asarray(face_tex_img.convert("RGB"), dtype=np.float32)
    h, w = arr.shape[:2]
    # In 65-deg tilted Polar UV, upper forehead/crown hair sits in top-center band
    crop = arr[int(h * 0.14) : int(h * 0.36), int(w * 0.25) : int(w * 0.75)].reshape(-1, 3)
    lum = crop.mean(axis=1)
    # Pick darker natural hair tones (exclude bright skin or flat background)
    dark = crop[(lum > 14.0) & (lum < 115.0)]
    if len(dark) > 80:
        return np.clip(np.median(dark, axis=0), 20.0, 115.0)
    return np.array([56.0, 42.0, 34.0], dtype=np.float32)


def _generate_hair_strand_texture(base_rgb: np.ndarray, size: int = 512) -> Image.Image:
    """Create directional anisotropic hair-strand texture matching sampled hair color."""
    rng = np.random.default_rng(42)
    # High-frequency vertical/radial strand streaks stretched along hair flow
    noise_small = rng.normal(0.0, 1.0, (size // 4, size)).astype(np.float32)
    streaks = cv2.resize(noise_small, (size, size), interpolation=cv2.INTER_CUBIC)
    streaks = cv2.GaussianBlur(streaks, (3, 21), 0)

    fine_noise = rng.normal(0.0, 0.45, (size, size)).astype(np.float32)
    fine_streaks = cv2.GaussianBlur(fine_noise, (3, 9), 0)

    pattern = np.clip(1.0 + 0.18 * streaks + 0.10 * fine_streaks, 0.62, 1.38)
    tex = np.clip(base_rgb[None, None, :] * pattern[..., None], 10.0, 235.0).astype(np.uint8)
    return Image.fromarray(tex, mode="RGB")


def build_hair_shell_mesh(
    aligned_verts_mm: np.ndarray,
    faces: np.ndarray,
    face_tex_img: Image.Image,
) -> Optional[dict]:
    """Extract scalp/hair shell sub-mesh offset outward from head with separate UVs & texture."""
    try:
        v = np.asarray(aligned_verts_mm, dtype=np.float64)
        f = np.asarray(faces, dtype=np.int32)
        if len(v) < 3931:
            return None

        # Scalp/hair region in aligned mm coords (+Z front, +Y up, +X left)
        is_skin = np.arange(len(v)) < 3931
        ear_exclude = (np.abs(v[:, 0]) > 62.0) & (v[:, 1] < 20.0) & (v[:, 2] > -42.0)
        crown = (v[:, 1] > 38.0) & (v[:, 2] < 52.0)
        temples = (v[:, 1] > 4.0) & (v[:, 2] < 12.0) & (v[:, 2] > -65.0)
        back_scalp = (v[:, 2] <= -15.0) & (v[:, 1] > -32.0)

        hair_v_mask = is_skin & (~ear_exclude) & (crown | temples | back_scalp)
        tri_mask = np.all(hair_v_mask[f], axis=1)
        hair_faces_orig = f[tri_mask]
        if len(hair_faces_orig) < 40:
            return None

        # Compact vertex indexing for standalone hair mesh
        used_idx, inv = np.unique(hair_faces_orig.reshape(-1), return_inverse=True)
        hair_faces = inv.reshape(-1, 3).astype(np.uint32)
        hair_verts = v[used_idx].copy()

        # Compute vertex normals on hair sub-mesh
        v0 = hair_verts[hair_faces[:, 0]]
        v1 = hair_verts[hair_faces[:, 1]]
        v2 = hair_verts[hair_faces[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        vn = np.zeros_like(hair_verts)
        np.add.at(vn, hair_faces[:, 0], fn)
        np.add.at(vn, hair_faces[:, 1], fn)
        np.add.at(vn, hair_faces[:, 2], fn)
        vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-8)

        # Taper shell thickness to 0 mm at boundary edges so hairline meets skin seamlessly
        edge_counts: dict[tuple[int, int], int] = {}
        for tri in hair_faces:
            for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
                key = (int(min(a, b)), int(max(a, b)))
                edge_counts[key] = edge_counts.get(key, 0) + 1
        is_boundary = np.zeros(len(hair_verts), dtype=bool)
        for (a, b), cnt in edge_counts.items():
            if cnt == 1:
                is_boundary[a] = True
                is_boundary[b] = True

        # Smooth 1-ring thickness weight (0 on hairline boundary -> 1 on interior scalp)
        thickness_w = (~is_boundary).astype(np.float64)
        for _ in range(3):
            nxt = thickness_w.copy()
            cnts = np.ones(len(hair_verts), dtype=np.float64)
            sums = thickness_w.copy()
            for a, b in edge_counts.keys():
                sums[a] += thickness_w[b]
                sums[b] += thickness_w[a]
                cnts[a] += 1.0
                cnts[b] += 1.0
            nxt = sums / cnts
            nxt[is_boundary] = 0.0
            thickness_w = nxt

        # Outward shell offset: ~5.5 mm on crown/back, 0 mm on hairline boundary
        hair_verts = hair_verts + vn * (5.5 * thickness_w[:, None])

        # Spherical-azimuth UVs aligned with strand flow
        cx, cy, cz = 0.0, 25.0, -15.0
        dx = hair_verts[:, 0] - cx
        dy = hair_verts[:, 1] - cy
        dz = hair_verts[:, 2] - cz
        theta = np.arctan2(dx, dz)  # [-pi, pi]
        u = np.clip((theta / (2.0 * np.pi)) + 0.5, 0.01, 0.99)
        v_uv = np.clip(1.0 - (dy + 60.0) / 150.0, 0.01, 0.99)
        hair_uvs = np.stack([u, v_uv], axis=1).astype(np.float32)

        base_rgb = _sample_dominant_hair_rgb(face_tex_img)
        hair_tex = _generate_hair_strand_texture(base_rgb, size=512)

        return {
            "vertices": hair_verts.astype(np.float32),
            "faces": hair_faces,
            "uvs": hair_uvs,
            "texture_img": hair_tex,
        }
    except Exception:
        return None
