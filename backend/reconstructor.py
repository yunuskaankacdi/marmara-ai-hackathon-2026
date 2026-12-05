"""VGGT-1B-Commercial + FLAME 2023 Open 3D Head & Nose Reconstruction Pipeline.

Designed for 8 GB VRAM (RTX 4060) with bfloat16/float16 autocast, two-stage
FLAME fitting (global shape + non-rigid nose refinement), and multi-view HD
UV texture blending.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from dotenv import load_dotenv
from PIL import Image
from scipy.ndimage import distance_transform_edt

from backend.flame_model import (
    UNIT_SCALE_MM,
    align_and_scale_vertices,
    compute_face_uvs,
    extract_anatomical_landmarks,
    load_flame_template,
)
from backend.glb_exporter import export_head_glb
from backend.nose_tools import NOSE_TOOLS, compute_nose_morph_targets
from backend.qc import FrameAnalysis, MediaQualityInspector

# Mapping between MediaPipe 478 landmark indices and FLAME 5023 template vertex indices
MP_TO_FLAME_LANDMARKS: List[Tuple[int, int, float]] = [
    (1, 3564, 2.5),    # pronasale (nose tip) - high weight
    (168, 3553, 2.0),  # sellion / bridge root
    (9, 3704, 1.5),    # glabella
    (2, 3552, 2.0),    # subnasale
    (263, 1033, 1.8),  # left eye outer corner
    (33, 2382, 1.8),   # right eye outer corner
    (362, 2119, 1.5),  # left eye inner corner
    (133, 3146, 1.5),  # right eye inner corner
    (291, 1717, 1.2),  # mouth left corner
    (61, 2834, 1.2),   # mouth right corner
    (152, 3414, 1.2),  # chin bottom
]


def umeyama_similarity(src: np.ndarray, dst: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    """Compute similarity transform (s, R, t) such that dst ~= s * (R @ src.T).T + t."""
    assert src.shape == dst.shape and src.shape[0] >= 3
    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    src_c = src - mu_src
    dst_c = dst - mu_dst

    cov = (dst_c.T @ src_c) / src.shape[0]
    u, s_vals, vt = np.linalg.svd(cov)
    d = np.ones(3, dtype=np.float64)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        d[-1] = -1.0
    r = u @ np.diag(d) @ vt
    var_src = np.sum(src_c ** 2) / src.shape[0]
    scale = float(np.sum(s_vals * d) / max(var_src, 1e-8))
    t = mu_dst - scale * (r @ mu_src)
    return scale, r, t


def build_edge_list(faces: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return unique undirected mesh edge index arrays (src_idx, dst_idx)."""
    e01 = faces[:, [0, 1]]
    e12 = faces[:, [1, 2]]
    e20 = faces[:, [2, 0]]
    edges = np.vstack([e01, e12, e20])
    edges = np.sort(edges, axis=1)
    edges = np.unique(edges, axis=0)
    return edges[:, 0], edges[:, 1]


def pad_to_square_rgb(bgr_img: np.ndarray, target_size: int = 518) -> Tuple[np.ndarray, dict]:
    """Pad BGR image to square and resize for VGGT while keeping exact pixel mapping."""
    h, w = bgr_img.shape[:2]
    max_dim = max(h, w)
    left = (max_dim - w) // 2
    top = (max_dim - h) // 2
    scale = target_size / float(max_dim)

    rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    canvas = np.zeros((max_dim, max_dim, 3), dtype=np.uint8)
    canvas[top:top + h, left:left + w] = rgb
    resized = cv2.resize(canvas, (target_size, target_size), interpolation=cv2.INTER_CUBIC)
    meta = {
        "orig_w": w,
        "orig_h": h,
        "left": left,
        "top": top,
        "scale": scale,
        "size": target_size,
    }
    return resized, meta


class KatanReconstructor:
    """End-to-end local GPU 3D head + personalized nose reconstructor."""

    def __init__(self, project_root: str | Path):
        self.root = Path(project_root)
        load_dotenv(self.root / ".env")

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = (
            torch.bfloat16
            if (self.device == "cuda" and torch.cuda.is_bf16_supported())
            else torch.float16
        )

        self.qc = MediaQualityInspector(self.root / "assets" / "mediapipe" / "face_landmarker.task")
        self.flame = load_flame_template(self.root / "assets" / "flame" / "flame2023_Open.pkl")
        self.uvs = compute_face_uvs(self.flame["v_template"])
        self.edge_u, self.edge_v = build_edge_list(self.flame["faces"])

        # Precompute face/nose masks and smooth boundary freedom taper (prevents jagged chin/jaw steps)
        vt = self.flame["v_template"]
        self.face_mask = (vt[:, 2] > 0.005) & (np.abs(vt[:, 0]) < 0.088) & (vt[:, 1] > -0.105) & (vt[:, 1] < 0.095)
        self.nose_mask = (vt[:, 2] > 0.032) & (np.abs(vt[:, 0]) < 0.030) & (vt[:, 1] > -0.022) & (vt[:, 1] < 0.042)

        wx = np.clip((0.088 - np.abs(vt[:, 0])) / 0.018, 0.0, 1.0)
        wy_lo = np.clip((vt[:, 1] + 0.105) / 0.020, 0.0, 1.0)
        wy_hi = np.clip((0.095 - vt[:, 1]) / 0.018, 0.0, 1.0)
        wz = np.clip((vt[:, 2] - 0.005) / 0.016, 0.0, 1.0)
        smooth_face_w = wx * wy_lo * wy_hi * wz
        smooth_nose_w = (
            np.clip((0.030 - np.abs(vt[:, 0])) / 0.008, 0.0, 1.0)
            * np.clip((vt[:, 1] + 0.022) / 0.010, 0.0, 1.0)
            * np.clip((0.042 - vt[:, 1]) / 0.010, 0.0, 1.0)
            * np.clip((vt[:, 2] - 0.032) / 0.010, 0.0, 1.0)
        )
        self.freedom_weights = np.clip(smooth_face_w + 0.45 * smooth_nose_w, 0.0, 1.45).astype(np.float32)

        self._vggt = None

    def ensure_vggt_loaded(self) -> None:
        if self._vggt is not None:
            return
        vggt_repo = str(self.root / "assets" / "vggt_repo")
        if vggt_repo not in sys.path:
            sys.path.insert(0, vggt_repo)

        token = os.getenv("HF_TOKEN")
        if token:
            from huggingface_hub import login
            login(token=token, add_to_git_credential=False)

        from vggt.models.vggt import VGGT
        local_vggt = self.root / "assets" / "vggt_model"
        local_weights = local_vggt / "model.safetensors"
        if local_weights.exists():
            if local_weights.stat().st_size < 4_500_000_000:
                mb = local_weights.stat().st_size / (1024 * 1024)
                raise RuntimeError(
                    f"VGGT model ağırlıkları henüz indiriliyor ({mb:.0f} MB / ~4790 MB). "
                    "Lütfen birkaç dakika sonra tekrar deneyin."
                )
            # Load without depth_head/track_head overhead (~1.5 GB VRAM saved on 8 GB GPUs)
            self._vggt = VGGT(enable_camera=True, enable_point=True, enable_depth=False, enable_track=False)
            from safetensors.torch import load_file
            sd = load_file(str(local_weights), device="cpu")
            self._vggt.load_state_dict(sd, strict=False)
            self._vggt = self._vggt.to(self.device).eval()
        else:
            self._vggt = VGGT.from_pretrained("facebook/VGGT-1B-Commercial").to(self.device).eval()

    def _run_vggt(self, sq_rgb_list: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Run VGGT forward pass under 8 GB VRAM safety budget and return CPU numpy arrays."""
        self.ensure_vggt_loaded()
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri

        # Convert list of (518, 518, 3) uint8 -> tensor (1, S, 3, 518, 518) in [0, 1]
        arr = np.stack(sq_rgb_list, axis=0).astype(np.float32) / 255.0
        imgs_t = torch.from_numpy(arr).permute(0, 3, 1, 2).unsqueeze(0).to(self.device)
        H, W = sq_rgb_list[0].shape[:2]

        with torch.inference_mode():
            with torch.amp.autocast(self.device, dtype=self.dtype, enabled=(self.device == "cuda")):
                preds = self._vggt(imgs_t)

            pose_enc = preds["pose_enc"].float()
            extri, intri = pose_encoding_to_extri_intri(pose_enc, (H, W))
            world_pts = preds["world_points"].float()  # (1, S, H, W, 3)
            world_conf = preds["world_points_conf"].float()  # (1, S, H, W)

        extri_np = extri[0].cpu().numpy()      # (S, 3, 4)
        intri_np = intri[0].cpu().numpy()      # (S, 3, 3)
        pts_np = world_pts[0].cpu().numpy()    # (S, H, W, 3)
        conf_np = world_conf[0].cpu().numpy()  # (S, H, W)

        del imgs_t, preds, pose_enc, extri, intri, world_pts, world_conf
        if self.device == "cuda":
            torch.cuda.empty_cache()

        return extri_np, intri_np, pts_np, conf_np

    def _extract_face_3d_correspondences(
        self,
        sq_analyses: List[FrameAnalysis],
        pts_np: np.ndarray,
        conf_np: np.ndarray,
        num_still_views: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Extract rigid landmark correspondences and dense 3D face point cloud from VGGT."""
        S, H, W, _ = pts_np.shape
        still_cutoff = S if num_still_views is None else min(S, num_still_views)
        still_ok = sum(
            1 for idx in range(still_cutoff)
            if sq_analyses[idx].ok and sq_analyses[idx].landmarks_2d is not None
        )

        src_lm_pts = []
        dst_flame_idx = []
        lm_weights = []
        dense_face_pts = []

        nose_flame_ids = {3564, 3553, 3552}

        for s_idx, info in enumerate(sq_analyses):
            if not info.ok or info.landmarks_2d is None:
                continue
            lms = info.landmarks_2d  # normalized [0..1] on 518x518 square image
            is_video_frame = s_idx >= still_cutoff
            abs_yaw = abs(info.yaw_deg)

            # Prefer crisp still photos for 3D landmarks (avoid motion-blurred/blinking video frames)
            if abs_yaw < 55.0 and not (is_video_frame and still_ok >= 2):
                nose_view_boost = 1.35 if abs_yaw >= 22.0 else 0.9
                for mp_idx, fl_idx, wt in MP_TO_FLAME_LANDMARKS:
                    px = int(np.clip(round(lms[mp_idx, 0] * (W - 1)), 1, W - 2))
                    py = int(np.clip(round(lms[mp_idx, 1] * (H - 1)), 1, H - 2))
                    patch_c = conf_np[s_idx, py - 1:py + 2, px - 1:px + 2]
                    patch_p = pts_np[s_idx, py - 1:py + 2, px - 1:px + 2]
                    ok_l = (patch_c > 0.85) & np.isfinite(patch_p).all(axis=-1)
                    if np.any(ok_l):
                        # Median of valid 3x3 VGGT points prevents single-pixel depth spikes from folding eyelids/lips
                        p3 = np.median(patch_p[ok_l], axis=0)
                        eff_wt = wt * (nose_view_boost if fl_idx in nose_flame_ids else 1.0)
                        src_lm_pts.append(p3)
                        dst_flame_idx.append(fl_idx)
                        lm_weights.append(eff_wt)

            # Tight face bounding box (trims chin+neck background outliers to avoid jawline spikes)
            xs = lms[:, 0] * (W - 1)
            ys = lms[:, 1] * (H - 1)
            x0 = max(0, int(xs.min() - 6))
            x1 = min(W, int(xs.max() + 6))
            y0 = max(0, int(ys.min() - 12))
            y1 = min(H, int(ys.max() + 4))

            sub_pts = pts_np[s_idx, y0:y1, x0:x1]
            sub_conf = conf_np[s_idx, y0:y1, x0:x1]
            conf_thresh = max(1.0, float(np.percentile(sub_conf, 40)))
            mask = (sub_conf >= conf_thresh) & np.isfinite(sub_pts).all(axis=-1)
            valid = sub_pts[mask]
            if len(valid) > 0:
                # Subsample deterministically to ~1800 pts per view for blazingly fast GPU fitting
                step = max(1, len(valid) // 1800)
                dense_face_pts.append(valid[::step])

        if len(src_lm_pts) < 4:
            raise RuntimeError("3D yüz hizalaması için yeterli güvenilir nokta çıkarılamadı.")

        src_lm = np.asarray(src_lm_pts, dtype=np.float64)
        dst_idx = np.asarray(dst_flame_idx, dtype=np.int64)
        w_lm = np.asarray(lm_weights, dtype=np.float64)
        dense = np.vstack(dense_face_pts).astype(np.float64) if dense_face_pts else src_lm.copy()
        return src_lm, dst_idx, w_lm, dense

    def _fit_flame_to_vggt(
        self,
        src_lm: np.ndarray,
        dst_idx: np.ndarray,
        w_lm: np.ndarray,
        dense_vggt: np.ndarray,
    ) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray]:
        """Align VGGT space to FLAME, then fit global FLAME shape + personalized nose geometry."""
        v_tpl = self.flame["v_template"]

        # Stage 0: Initial Umeyama alignment (VGGT world -> FLAME meters)
        # Use median per FLAME vertex if multiple views contributed to same landmark
        unique_idx = np.unique(dst_idx)
        u_src = np.array([np.median(src_lm[dst_idx == idx], axis=0) for idx in unique_idx])
        u_dst = v_tpl[unique_idx]
        s0, r0, t0 = umeyama_similarity(u_src, u_dst)

        def apply_sim(pts: np.ndarray, s: float, r: np.ndarray, t: np.ndarray) -> np.ndarray:
            return s * (pts @ r.T) + t[None, :]

        lm_aligned = apply_sim(src_lm, s0, r0, t0)
        dense_aligned = apply_sim(dense_vggt, s0, r0, t0)

        # Keep only dense points within plausible head bounding radius of FLAME template
        dist_center = np.linalg.norm(dense_aligned - np.array([[0.0, -0.01, 0.02]]), axis=1)
        dense_aligned = dense_aligned[dist_center < 0.16]
        if len(dense_aligned) < 100:
            dense_aligned = lm_aligned.copy()

        # Move tensors to CUDA for sub-2-second optimization
        dev = self.device
        v_tpl_t = torch.tensor(v_tpl, dtype=torch.float32, device=dev)
        n_shape = min(64, int(self.flame["shape_dirs"].shape[2]))
        shapedirs_t = torch.tensor(self.flame["shape_dirs"][:, :, :n_shape], dtype=torch.float32, device=dev)
        n_expr = min(20, int(self.flame["expr_dirs"].shape[2]))
        exprdirs_t = torch.tensor(self.flame["expr_dirs"][:, :, :n_expr], dtype=torch.float32, device=dev)
        lm_obs_t = torch.tensor(lm_aligned, dtype=torch.float32, device=dev)
        lm_idx_t = torch.tensor(dst_idx, dtype=torch.long, device=dev)
        # Moderate boost on nasal bridge/tip landmarks without overwhelming eye/mouth balance
        is_nose_lm = v_tpl[dst_idx, 2] > 0.042
        w_lm_boosted = np.where(is_nose_lm, w_lm * 1.8, w_lm)
        lm_w_t = torch.tensor(w_lm_boosted, dtype=torch.float32, device=dev).unsqueeze(-1)
        dense_t = torch.tensor(dense_aligned, dtype=torch.float32, device=dev)

        face_mask_t = torch.tensor(self.face_mask, dtype=torch.bool, device=dev)
        freedom = torch.tensor(self.freedom_weights, dtype=torch.float32, device=dev).unsqueeze(-1)
        edge_u_t = torch.tensor(self.edge_u, dtype=torch.long, device=dev)
        edge_v_t = torch.tensor(self.edge_v, dtype=torch.long, device=dev)

        # Stage 1: Global FLAME shape betas + expression modes (fits eyelids/lips to photo cleanly)
        beta = torch.zeros(n_shape, dtype=torch.float32, device=dev, requires_grad=True)
        expr = torch.zeros(n_expr, dtype=torch.float32, device=dev, requires_grad=True)
        d_scale = torch.tensor(1.0, dtype=torch.float32, device=dev, requires_grad=True)
        d_trans = torch.zeros(3, dtype=torch.float32, device=dev, requires_grad=True)

        opt1 = torch.optim.Adam([beta, expr, d_scale, d_trans], lr=0.04)
        for _ in range(75):
            opt1.zero_grad()
            verts = (
                v_tpl_t
                + torch.einsum("ijk,k->ij", shapedirs_t, beta)
                + torch.einsum("ijk,k->ij", exprdirs_t, expr)
            )
            pred_lm = verts[lm_idx_t]
            target_lm = lm_obs_t * d_scale + d_trans[None, :]
            loss_lm = torch.mean(lm_w_t * (pred_lm - target_lm) ** 2)

            # One-way Chamfer from dense VGGT face points to FLAME face vertices
            face_v = verts[face_mask_t]
            target_dense = dense_t * d_scale + d_trans[None, :]
            dists = torch.cdist(target_dense.unsqueeze(0), face_v.unsqueeze(0)).squeeze(0)  # (M, F)
            min_d, _ = dists.min(dim=1)
            # Robust Huber-like clamp (ignore background outliers > 18 mm)
            loss_chamfer = torch.mean(torch.clamp(min_d, max=0.018) ** 2)

            loss_reg = 8e-4 * torch.mean(beta ** 2) + 2.5e-3 * torch.mean(expr ** 2)
            loss = 10.0 * loss_lm + 25.0 * loss_chamfer + loss_reg
            loss.backward()
            opt1.step()
            with torch.no_grad():
                beta.clamp_(-3.0, 3.0)
                expr.clamp_(-2.0, 2.0)
                d_scale.clamp_(0.7, 1.4)

        with torch.no_grad():
            s_final = float(s0 * d_scale.item())
            r_final = r0
            t_final = t0 * d_scale.item() + d_trans.detach().cpu().numpy()
            verts_stage1 = (
                v_tpl_t
                + torch.einsum("ijk,k->ij", shapedirs_t, beta)
                + torch.einsum("ijk,k->ij", exprdirs_t, expr)
            ).detach()
            dense_final_t = (dense_t * d_scale + d_trans[None, :]).detach()
            lm_final_t = (lm_obs_t * d_scale + d_trans[None, :]).detach()

        # Stage 2: Smooth non-rigid refinement (strong Laplacian edge rigidity prevents triangle crumpling)
        offset = torch.zeros_like(verts_stage1, requires_grad=True)
        base_edge_diff = verts_stage1[edge_u_t] - verts_stage1[edge_v_t]

        opt2 = torch.optim.Adam([offset], lr=0.0014)
        for _ in range(65):
            opt2.zero_grad()
            cur_verts = verts_stage1 + offset * freedom

            # Landmark fidelity
            loss_lm = torch.mean(lm_w_t * (cur_verts[lm_idx_t] - lm_final_t) ** 2)

            # Bilateral surface fit on face & nose
            face_v = cur_verts[face_mask_t]
            dists = torch.cdist(dense_final_t.unsqueeze(0), face_v.unsqueeze(0)).squeeze(0)
            d_obs_to_mesh, _ = dists.min(dim=1)
            d_mesh_to_obs, _ = dists.min(dim=0)
            valid_m = d_mesh_to_obs < 0.015
            loss_fit = torch.mean(torch.clamp(d_obs_to_mesh, max=0.015) ** 2)
            if valid_m.any():
                loss_fit = loss_fit + 0.6 * torch.mean(d_mesh_to_obs[valid_m] ** 2)

            # Strong edge-length rigidity keeps eyelids, nostrils & lips smooth without self-intersection
            cur_edge_diff = cur_verts[edge_u_t] - cur_verts[edge_v_t]
            loss_smooth = torch.mean((cur_edge_diff - base_edge_diff) ** 2)
            loss_mag = torch.mean((offset * freedom) ** 2)

            loss = 6.5 * loss_lm + 19.0 * loss_fit + 82.0 * loss_smooth + 1.1 * loss_mag
            loss.backward()
            opt2.step()
            with torch.no_grad():
                offset.clamp_(-0.012, 0.012)

        with torch.no_grad():
            fitted_verts = (verts_stage1 + offset * freedom).cpu().numpy().astype(np.float64)

        del v_tpl_t, shapedirs_t, lm_obs_t, lm_idx_t, lm_w_t, dense_t, verts_stage1, offset
        if dev == "cuda":
            torch.cuda.empty_cache()

        return fitted_verts, s_final, r_final, t_final

    def _project_multiview_uv_texture(
        self,
        verts_m: np.ndarray,
        faces: np.ndarray,
        uvs: np.ndarray,
        orig_bgr_list: List[np.ndarray],
        sq_metas: List[dict],
        sq_analyses: List[FrameAnalysis],
        extri_vggt: np.ndarray,
        intri_vggt: np.ndarray,
        s_align: float,
        r_align: np.ndarray,
        t_align: np.ndarray,
        tex_size: int = 1536,
        num_still_views: Optional[int] = None,
    ) -> Image.Image:
        """Rasterize UV triangles and blend HD input photos by surface visibility angle."""
        # Compute per-vertex normals in aligned FLAME space
        v0 = verts_m[faces[:, 0]]
        v1 = verts_m[faces[:, 1]]
        v2 = verts_m[faces[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        vn = np.zeros_like(verts_m, dtype=np.float64)
        np.add.at(vn, faces[:, 0], fn)
        np.add.at(vn, faces[:, 1], fn)
        np.add.at(vn, faces[:, 2], fn)
        vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-8)

        # Rasterize 3D position and normal into UV map using OpenCV triangle filling + barycentric interp
        pos_map = np.zeros((tex_size, tex_size, 3), dtype=np.float32)
        nrm_map = np.zeros((tex_size, tex_size, 3), dtype=np.float32)
        tri_id_map = np.full((tex_size, tex_size), -1, dtype=np.int32)

        uv_px = uvs * (tex_size - 1)
        # Painter's sort (innermost -> outermost radius from head center) so outer skin triangles
        # always overwrite inner-ear/eyeball/mouth-cavity folds in Polar UV (zero dark speckles)
        tri_centers = verts_m[faces].mean(axis=1)
        tri_rad = np.linalg.norm(tri_centers - np.array([[0.0, -0.010, -0.010]]), axis=1)
        for fi in np.argsort(tri_rad):
            tri = faces[int(fi)]
            p_uv = uv_px[tri].astype(np.int32)
            if (uvs[tri, 0].max() - uvs[tri, 0].min()) > 0.45:
                continue
            cv2.fillConvexPoly(tri_id_map, p_uv, int(fi))

        ys, xs = np.where(tri_id_map >= 0)
        f_ids = tri_id_map[ys, xs]
        tris_hit = faces[f_ids]

        # Barycentric coordinates in UV space
        a = uv_px[tris_hit[:, 0]]
        b = uv_px[tris_hit[:, 1]]
        c = uv_px[tris_hit[:, 2]]
        p = np.stack([xs, ys], axis=1).astype(np.float64)

        v0_uv = b - a
        v1_uv = c - a
        v2_uv = p - a
        d00 = np.sum(v0_uv * v0_uv, axis=1)
        d01 = np.sum(v0_uv * v1_uv, axis=1)
        d11 = np.sum(v1_uv * v1_uv, axis=1)
        d20 = np.sum(v2_uv * v0_uv, axis=1)
        d21 = np.sum(v2_uv * v1_uv, axis=1)
        denom = d00 * d11 - d01 * d01
        denom = np.where(np.abs(denom) < 1e-8, 1e-8, denom)
        bw1 = (d11 * d20 - d01 * d21) / denom
        bw2 = (d00 * d21 - d01 * d20) / denom
        bw0 = 1.0 - bw1 - bw2
        bw0 = np.clip(bw0, 0.0, 1.0)
        bw1 = np.clip(bw1, 0.0, 1.0)
        bw2 = np.clip(bw2, 0.0, 1.0)
        bsum = np.maximum(bw0 + bw1 + bw2, 1e-8)
        bw0 /= bsum
        bw1 /= bsum
        bw2 /= bsum

        pts_uv = (
            bw0[:, None] * verts_m[tris_hit[:, 0]]
            + bw1[:, None] * verts_m[tris_hit[:, 1]]
            + bw2[:, None] * verts_m[tris_hit[:, 2]]
        )
        nrms_uv = (
            bw0[:, None] * vn[tris_hit[:, 0]]
            + bw1[:, None] * vn[tris_hit[:, 1]]
            + bw2[:, None] * vn[tris_hit[:, 2]]
        )
        nrms_uv /= np.maximum(np.linalg.norm(nrms_uv, axis=1, keepdims=True), 1e-8)

        # Transform FLAME aligned points back into VGGT world space for exact camera projection:
        # P_flame = s * (R @ P_vggt) + t  =>  P_vggt = (1/s) * R.T @ (P_flame - t)
        pts_vggt_world = ((pts_uv - t_align[None, :]) @ r_align) / s_align
        verts_vggt_world = ((verts_m - t_align[None, :]) @ r_align) / s_align

        # Dense triangle-filled occlusion cloud in both VGGT world space and FLAME space
        tri_v_vggt = verts_vggt_world[faces]
        occ_pts_vggt = np.vstack([
            verts_vggt_world,
            tri_v_vggt.mean(axis=1),
            0.5 * (tri_v_vggt[:, 0] + tri_v_vggt[:, 1]),
            0.5 * (tri_v_vggt[:, 1] + tri_v_vggt[:, 2]),
        ])
        tri_v_flame = verts_m[faces]
        occ_pts_flame = np.vstack([
            verts_m,
            tri_v_flame.mean(axis=1),
            0.5 * (tri_v_flame[:, 0] + tri_v_flame[:, 1]),
            0.5 * (tri_v_flame[:, 1] + tri_v_flame[:, 2]),
        ])

        accum_rgb = np.zeros((len(pts_uv), 3), dtype=np.float64)
        accum_w = np.zeros((len(pts_uv),), dtype=np.float64)

        # Dynamic subject-specific eye/brow, nostril-base & mouth centers from fitted FLAME indices
        eye_l_ctr = 0.5 * (verts_m[1033] + verts_m[2119]) + np.array([0.0, 0.005, 0.0])
        eye_r_ctr = 0.5 * (verts_m[2382] + verts_m[3146]) + np.array([0.0, 0.005, 0.0])
        nostril_ctr = verts_m[3552]
        mouth_ctr = 0.5 * (verts_m[1717] + verts_m[2834])

        d_eye_l = np.linalg.norm(
            (pts_uv - eye_l_ctr[None, :]) / np.array([[0.024, 0.022, 0.028]]),
            axis=1,
        )
        d_eye_r = np.linalg.norm(
            (pts_uv - eye_r_ctr[None, :]) / np.array([[0.024, 0.022, 0.028]]),
            axis=1,
        )
        d_nostril = np.linalg.norm(
            (pts_uv - nostril_ctr[None, :]) / np.array([[0.022, 0.014, 0.022]]),
            axis=1,
        )
        d_mouth = np.linalg.norm(
            (pts_uv - mouth_ctr[None, :]) / np.array([[0.033, 0.018, 0.028]]),
            axis=1,
        )
        el_smooth = np.maximum.reduce([
            np.exp(-1.5 * (d_eye_l ** 2)),
            np.exp(-1.5 * (d_eye_r ** 2)),
            np.exp(-1.5 * (d_nostril ** 2)),
            np.exp(-1.5 * (d_mouth ** 2)),
        ])

        # Smooth continuous collar/jawline taper so texture fades softly instead of cutting a step
        collar_w = (
            np.clip((pts_uv[:, 1] + 0.095) / 0.028, 0.0, 1.0)
            * np.clip((pts_uv[:, 2] + 0.030) / 0.028, 0.0, 1.0)
        )

        # Process most-frontal verified STILL view first so video/oblique frames never blur eyes or mouth
        still_cutoff = len(orig_bgr_list) if num_still_views is None else num_still_views
        cam_order = sorted(
            range(len(orig_bgr_list)),
            key=lambda i: (
                0 if (sq_analyses[i].ok and sq_analyses[i].landmarks_2d is not None) else 1,
                0 if i < still_cutoff else 1,
                abs(sq_analyses[i].yaw_deg) if sq_analyses[i].ok else 999.0,
            ),
        )
        ref_rgb_full: Optional[np.ndarray] = None
        ref_valid_mask: Optional[np.ndarray] = None
        ref_is_frontal = False

        for idx_cam in cam_order:
            bgr = orig_bgr_list[idx_cam]
            meta = sq_metas[idx_cam]
            info = sq_analyses[idx_cam]
            # Require verified MediaPipe landmarks so unaligned ±90° frames never tear jawline/eyes
            if not info.ok or info.landmarks_2d is None:
                continue

            oh, ow = bgr.shape[:2]
            lms_sq = info.landmarks_2d * meta["size"]
            lms_hd_float = np.stack([
                lms_sq[:, 0] / meta["scale"] - meta["left"],
                lms_sq[:, 1] / meta["scale"] - meta["top"],
            ], axis=1)

            # Direct FLAME -> HD image solvePnP (SOLVEPNP_SQPNP + LM) eliminates turning-head VGGT drift
            use_flame_pnp = False
            R_fl = np.eye(3, dtype=np.float64)
            t_fl = np.zeros(3, dtype=np.float64)
            K_hd = np.eye(3, dtype=np.float64)

            if abs(info.yaw_deg) < 62.0:
                try:
                    pnp_obj_fl = []
                    pnp_img_hd = []
                    for mp_i, fl_i, _ in MP_TO_FLAME_LANDMARKS:
                        u_n, v_n = float(info.landmarks_2d[mp_i, 0]), float(info.landmarks_2d[mp_i, 1])
                        if 0.02 < u_n < 0.98 and 0.02 < v_n < 0.98:
                            pnp_obj_fl.append(verts_m[fl_i])
                            pnp_img_hd.append(lms_hd_float[mp_i])
                    if len(pnp_obj_fl) >= 8:
                        obj_arr = np.asarray(pnp_obj_fl, dtype=np.float64)
                        img_arr = np.asarray(pnp_img_hd, dtype=np.float64)
                        f_hd = 1.2 * float(max(oh, ow))
                        K_hd = np.array(
                            [[f_hd, 0.0, ow * 0.5], [0.0, f_hd, oh * 0.5], [0.0, 0.0, 1.0]],
                            dtype=np.float64,
                        )
                        ok_pnp, rvec_fl, tvec_fl = cv2.solvePnP(
                            obj_arr, img_arr, K_hd, None, flags=cv2.SOLVEPNP_SQPNP
                        )
                        if ok_pnp:
                            rvec_fl, tvec_fl = cv2.solvePnPRefineLM(obj_arr, img_arr, K_hd, None, rvec_fl, tvec_fl)
                            proj_fl, _ = cv2.projectPoints(obj_arr, rvec_fl, tvec_fl, K_hd, None)
                            err_hd = float(np.sqrt(np.mean(np.sum((proj_fl.reshape(-1, 2) - img_arr) ** 2, axis=1))))
                            if err_hd <= max(18.0, min(ow, oh) * 0.025) and float(tvec_fl[2, 0]) > 0.12:
                                R_fl, _ = cv2.Rodrigues(rvec_fl)
                                t_fl = tvec_fl.reshape(3)
                                if np.all(np.isfinite(R_fl)) and np.all(np.isfinite(t_fl)):
                                    use_flame_pnp = True
                except Exception:
                    use_flame_pnp = False

            if use_flame_pnp:
                cam_center_flame = -R_fl.T @ t_fl
                view_dirs = cam_center_flame[None, :] - pts_uv
                view_dirs /= np.maximum(np.linalg.norm(view_dirs, axis=1, keepdims=True), 1e-8)
                cos_theta = np.sum(nrms_uv * view_dirs, axis=1)

                p_cam = (pts_uv @ R_fl.T) + t_fl[None, :]
                z_cam = p_cam[:, 2]
                proj = p_cam @ K_hd.T
                u_hd = proj[:, 0] / np.maximum(z_cam, 1e-6)
                v_hd = proj[:, 1] / np.maximum(z_cam, 1e-6)

                u_sq = (u_hd + meta["left"]) * meta["scale"]
                v_sq = (v_hd + meta["top"]) * meta["scale"]

                vc = (occ_pts_flame @ R_fl.T) + t_fl[None, :]
                vp = vc @ K_hd.T
                vu_hd = vp[:, 0] / np.maximum(vc[:, 2], 1e-6)
                vv_hd = vp[:, 1] / np.maximum(vc[:, 2], 1e-6)
                vu = np.clip(np.round((vu_hd + meta["left"]) * meta["scale"]).astype(np.int32), 0, 517)
                vv = np.clip(np.round((vv_hd + meta["top"]) * meta["scale"]).astype(np.int32), 0, 517)
            else:
                ext = extri_vggt[idx_cam]  # (3, 4) [R_cam | t_cam]
                K = intri_vggt[idx_cam]    # (3, 3) on 518x518 padded image
                R_cam = ext[:3, :3].astype(np.float64)
                t_cam = ext[:3, 3].astype(np.float64)

                # Camera center in FLAME space: C_vggt = -R_cam.T @ t_cam
                cam_center_vggt = -R_cam.T @ t_cam
                cam_center_flame = s_align * (r_align @ cam_center_vggt) + t_align

                view_dirs = cam_center_flame[None, :] - pts_uv
                view_dirs /= np.maximum(np.linalg.norm(view_dirs, axis=1, keepdims=True), 1e-8)
                cos_theta = np.sum(nrms_uv * view_dirs, axis=1)

                # Project UV surface points into camera
                p_cam = (pts_vggt_world @ R_cam.T) + t_cam[None, :]
                z_cam = p_cam[:, 2]
                proj = p_cam @ K.T
                u_sq = proj[:, 0] / np.maximum(z_cam, 1e-6)
                v_sq = proj[:, 1] / np.maximum(z_cam, 1e-6)

                # Map 518x518 square coords back to original HD image coords
                u_hd = u_sq / meta["scale"] - meta["left"]
                v_hd = v_sq / meta["scale"] - meta["top"]

                vc = (occ_pts_vggt @ R_cam.T) + t_cam[None, :]
                vp = vc @ K.T
                vu = np.clip(np.round(vp[:, 0] / np.maximum(vc[:, 2], 1e-6)).astype(np.int32), 0, 517)
                vv = np.clip(np.round(vp[:, 1] / np.maximum(vc[:, 2], 1e-6)).astype(np.int32), 0, 517)

            # Build proportional MediaPipe convex-hull mask + soft interior feather in HD coords
            lms_hd = lms_hd_float.astype(np.int32)
            fw = max(20, int(lms_hd[:, 0].max() - lms_hd[:, 0].min()))
            fh = max(20, int(lms_hd[:, 1].max() - lms_hd[:, 1].min()))
            hull = cv2.convexHull(lms_hd)
            ds = 4
            dw, dh = max(16, (ow + ds - 1) // ds), max(16, (oh + ds - 1) // ds)
            face_poly_ds = np.zeros((dh, dw), dtype=np.uint8)
            hull_ds = np.round(hull / ds).astype(np.int32)
            cv2.fillConvexPoly(face_poly_ds, hull_ds, 255)
            up_shift = max(2, int((fh * 0.05) / ds))
            hull_up = hull_ds.copy()
            hull_up[:, :, 1] = np.maximum(0, hull_up[:, :, 1] - up_shift)
            cv2.fillConvexPoly(face_poly_ds, hull_up, 255)
            dist_in_ds = cv2.distanceTransform(face_poly_ds, cv2.DIST_L2, 5)
            feather_px = max(12.0, min(fw, fh) * 0.12 / ds)
            hull_weight_ds = np.clip(dist_in_ds / feather_px, 0.0, 1.0)

            iu_ds = np.clip(np.round(u_hd / ds).astype(np.int32), 0, dw - 1)
            iv_ds = np.clip(np.round(v_hd / ds).astype(np.int32), 0, dh - 1)
            hull_w = hull_weight_ds[iv_ds, iu_ds]
            inside_face_hull = hull_w > 0.04

            # Restrict texture projection to front/side head & upper-neck (never project shirt/collar or behind-head background)
            above_collar = (pts_uv[:, 1] > -0.095) & (pts_uv[:, 2] > -0.030)

            # Tight Z-buffer occlusion test via dense surface cloud (8 mm tolerance blocks eyelid/nostril/lip bleed)
            depth_grid = np.full((518, 518), np.inf, dtype=np.float32)
            np.minimum.at(depth_grid, (vv, vu), vc[:, 2].astype(np.float32))
            depth_min = cv2.erode(depth_grid, np.ones((3, 3), np.uint8))

            iu_sq = np.clip(np.round(u_sq).astype(np.int32), 0, 517)
            iv_sq = np.clip(np.round(v_sq).astype(np.int32), 0, 517)
            occ_w = np.clip((depth_min[iv_sq, iu_sq] + 0.008 - z_cam) / 0.006, 0.0, 1.0)
            not_occluded = occ_w > 0.02

            is_frontal = abs(info.yaw_deg) < 16.0
            cos_min = 0.25 if is_frontal else 0.35
            in_bounds = (
                (z_cam > 0.05)
                & (u_hd >= 1.0) & (u_hd < ow - 2.0)
                & (v_hd >= 1.0) & (v_hd < oh - 2.0)
            )
            # Strict normal angle (>= 0.25 frontal, >= 0.35 oblique) + Z-buffer visibility everywhere
            valid = (
                (cos_theta > cos_min)
                & in_bounds
                & inside_face_hull
                & above_collar
                & not_occluded
            )
            if not np.any(valid):
                continue

            # Bilinear sample HD BGR -> RGB using 2D UV grid (avoids OpenCV SHRT_MAX 1D row limit)
            map_x_2d = np.full((tex_size, tex_size), -1.0, dtype=np.float32)
            map_y_2d = np.full((tex_size, tex_size), -1.0, dtype=np.float32)
            map_x_2d[ys[valid], xs[valid]] = u_hd[valid].astype(np.float32)
            map_y_2d[ys[valid], xs[valid]] = v_hd[valid].astype(np.float32)
            sampled_grid = cv2.remap(
                bgr,
                map_x_2d,
                map_y_2d,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            sampled_bgr = sampled_grid[ys[valid], xs[valid]]
            sampled_rgb = sampled_bgr[:, ::-1].astype(np.float64)

            # Per-view exposure & white-balance gain matching against primary frontal reference
            is_primary_ref = False
            if ref_rgb_full is None:
                ref_rgb_full = np.zeros((len(pts_uv), 3), dtype=np.float64)
                ref_rgb_full[valid] = sampled_rgb
                ref_valid_mask = valid.copy()
                ref_is_frontal = abs(info.yaw_deg) < 18.0
                is_primary_ref = True
            elif ref_valid_mask is not None:
                overlap = valid & ref_valid_mask & (pts_uv[:, 2] > 0.015)
                if int(np.sum(overlap)) >= 200:
                    cam_full = np.zeros((len(pts_uv), 3), dtype=np.float64)
                    cam_full[valid] = sampled_rgb
                    ref_med = np.median(ref_rgb_full[overlap], axis=0)
                    cam_med = np.median(cam_full[overlap], axis=0)
                    gain = np.clip(ref_med / np.maximum(cam_med, 15.0), 0.78, 1.28)
                    sampled_rgb = np.clip(sampled_rgb * gain[None, :], 0.0, 255.0)

            # Smooth high-exponent view weighting + strict single-shot frontal lock on eyes/lips
            frontal_boost = 3.0 if is_primary_ref else (1.5 if is_frontal else 1.0)
            video_factor = 0.65 if idx_cam >= still_cutoff else 1.0
            eff_cos = np.maximum(cos_theta[valid], 0.0)
            w = (eff_cos ** 2.6) * frontal_boost * video_factor * hull_w[valid] * collar_w[valid] * occ_w[valid]
            if (not is_primary_ref) and ref_is_frontal and (ref_valid_mask is not None):
                w *= 1.0 - 0.99 * el_smooth[valid] * ref_valid_mask[valid].astype(np.float64)
            accum_rgb[valid] += sampled_rgb * w[:, None]
            accum_w[valid] += w

        # Build UV image and seamlessly extrapolate skin/hair across unprojected regions (no black/dark halo)
        tex = np.zeros((tex_size, tex_size, 3), dtype=np.uint8)
        hit = accum_w > 1e-6
        tex[ys[hit], xs[hit]] = np.clip(accum_rgb[hit] / accum_w[hit, None], 0, 255).astype(np.uint8)

        # Compute representative median skin color from central face for seamless neck/side-head fill
        center_mask = hit & (xs > int(tex_size * 0.35)) & (xs < int(tex_size * 0.65)) & (ys > int(tex_size * 0.30)) & (ys < int(tex_size * 0.70))
        if np.any(center_mask):
            skin_median = np.median(tex[ys[center_mask], xs[center_mask]], axis=0).astype(np.uint8)
        else:
            skin_median = np.array([210, 168, 142], dtype=np.uint8)

        tex_mask = np.zeros((tex_size, tex_size), dtype=np.uint8)
        tex_mask[ys[hit], xs[hit]] = 255

        # Isolate eye & lip UV islands before inpainting so dark eyelashes/lip borders never bleed onto skin
        eye_uv_mask = np.zeros((tex_size, tex_size), dtype=np.uint8)
        lips_uv_mask = np.zeros((tex_size, tex_size), dtype=np.uint8)
        masks_pkl = self.flame_pkl_path.parent / "FLAME_masks.pkl" if hasattr(self, "flame_pkl_path") else None
        is_eye_px = np.any(tris_hit >= 3931, axis=1) | (d_eye_l < 0.72) | (d_eye_r < 0.72)
        is_lip_px = d_mouth < 0.85
        if masks_pkl is not None and masks_pkl.exists():
            try:
                import pickle
                with open(masks_pkl, "rb") as mf:
                    fmasks = pickle.load(mf, encoding="latin1")
                eye_idx_set = np.asarray(fmasks.get("eye_region", []), dtype=np.int64)
                lip_idx_set = np.asarray(fmasks.get("lips", []), dtype=np.int64)
                if len(eye_idx_set) > 0:
                    is_eye_px = np.any(np.isin(tris_hit, eye_idx_set), axis=1) | np.any(tris_hit >= 3931, axis=1)
                if len(lip_idx_set) > 0:
                    is_lip_px = np.any(np.isin(tris_hit, lip_idx_set), axis=1)
            except Exception:
                pass
        eye_uv_mask[ys[is_eye_px], xs[is_eye_px]] = 255
        lips_uv_mask[ys[is_lip_px], xs[is_lip_px]] = 255
        feature_uv_mask = cv2.bitwise_or(eye_uv_mask, lips_uv_mask)
        feature_border_mask = cv2.dilate(feature_uv_mask, np.ones((7, 7), np.uint8))

        # Close tiny internal triangle/raster seams: fill skin-only holes using only valid neighbor skin pixels
        closed_mask = cv2.morphologyEx(tex_mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        pinholes = cv2.subtract(closed_mask, tex_mask)
        skin_pinholes = cv2.bitwise_and(pinholes, cv2.bitwise_not(feature_uv_mask))
        if np.any(skin_pinholes > 0):
            # Temporarily mask out dark eyelash/lip pixels from inpaint neighborhood so they cannot bleed into skin
            tex_skin_src = tex.copy()
            skin_only_valid = cv2.bitwise_and(tex_mask, cv2.bitwise_not(feature_border_mask))
            if np.any(skin_only_valid > 0):
                tex_skin_src[feature_border_mask > 0] = skin_median
                inpainted_skin = cv2.inpaint(tex_skin_src, skin_pinholes, 5, cv2.INPAINT_TELEA)
                tex[skin_pinholes > 0] = inpainted_skin[skin_pinholes > 0]
            else:
                tex = cv2.inpaint(tex, skin_pinholes, 5, cv2.INPAINT_TELEA)
            tex_mask = cv2.bitwise_or(tex_mask, skin_pinholes)

        # Fill isolated eye and lip interior holes separately without cross-bleeding with surrounding skin
        for feat_mask in (eye_uv_mask, lips_uv_mask):
            feat_holes = cv2.bitwise_and(pinholes, feat_mask)
            if np.any(feat_holes > 0):
                inpainted_feat = cv2.inpaint(tex, feat_holes, 3, cv2.INPAINT_TELEA)
                tex[feat_holes > 0] = inpainted_feat[feat_holes > 0]
                tex_mask = cv2.bitwise_or(tex_mask, feat_holes)

        # Trim noisy fringe edge for smooth outer skin/hair blending (keep eyes & lips intact in alpha)
        clean_mask = cv2.erode(tex_mask, np.ones((9, 9), np.uint8))
        if not np.any(clean_mask > 0):
            clean_mask = tex_mask

        # Exclude eye/lip borders only when choosing Voronoi extrapolation sources for outer regions
        voronoi_src_mask = cv2.bitwise_and(clean_mask, cv2.bitwise_not(feature_border_mask))
        if not np.any(voronoi_src_mask > 0):
            voronoi_src_mask = clean_mask

        # Nearest-pixel Voronoi extrapolation -> heavy 2D isotropic blur (eliminates horizontal scanline streaks)
        dist_out, (nearest_y, nearest_x) = distance_transform_edt(
            voronoi_src_mask == 0, return_distances=True, return_indices=True
        )
        extrap_rgb = tex[nearest_y, nearest_x]
        extrap_smooth = cv2.GaussianBlur(extrap_rgb, (121, 121), 0).astype(np.float32)

        # Sample real upper-forehead hair color safely from primary frontal photo (with warm-brown fallback)
        hair_tone = np.clip(skin_median.astype(np.float32) * 0.34, 28, 72)
        try:
            ref_idx = cam_order[0]
            ref_info = sq_analyses[ref_idx]
            if ref_info.ok and ref_info.landmarks_2d is not None and abs(ref_info.yaw_deg) < 20.0:
                ref_bgr = orig_bgr_list[ref_idx]
                ref_meta = sq_metas[ref_idx]
                rh, rw = ref_bgr.shape[:2]
                lms_r = ref_info.landmarks_2d * ref_meta["size"]
                lms_r_hd = np.stack([
                    lms_r[:, 0] / ref_meta["scale"] - ref_meta["left"],
                    lms_r[:, 1] / ref_meta["scale"] - ref_meta["top"],
                ], axis=1)
                fx0, fx1 = float(lms_r_hd[:, 0].min()), float(lms_r_hd[:, 0].max())
                fy0, fy1 = float(lms_r_hd[:, 1].min()), float(lms_r_hd[:, 1].max())
                fw_r, fh_r = max(20.0, fx1 - fx0), max(20.0, fy1 - fy0)
                hy0 = max(0, int(fy0 - fh_r * 0.16))
                hy1 = max(hy0 + 4, int(fy0 - fh_r * 0.02))
                hx0 = max(0, int(fx0 + fw_r * 0.25))
                hx1 = min(rw, int(fx1 - fw_r * 0.25))
                if hy1 > hy0 and hx1 > hx0:
                    crop_rgb = ref_bgr[hy0:hy1, hx0:hx1, ::-1].reshape(-1, 3).astype(np.float32)
                    skin_lum = float(skin_median.mean())
                    lum = crop_rgb.mean(axis=1)
                    # Accept only darker-than-skin natural hair tones (reject green/blue wall background)
                    nat = (lum < skin_lum * 0.72) & (lum > 14.0) & (crop_rgb[:, 0] >= crop_rgb[:, 1] - 8.0)
                    if int(np.sum(nat)) > 60:
                        hair_tone = np.clip(np.median(crop_rgb[nat], axis=0), 22, 105)
        except Exception:
            pass

        # Sample real lower-cheek / chin neck tone
        neck_pts_mask = hit & (pts_uv[:, 1] < -0.045) & (pts_uv[:, 1] > -0.088)
        if int(np.sum(neck_pts_mask)) > 100:
            neck_med = np.median(tex[ys[neck_pts_mask], xs[neck_pts_mask]], axis=0).astype(np.float32)
            skin_bg = np.clip(0.55 * neck_med + 0.45 * skin_median.astype(np.float32) * 0.92, 80, 232)
        else:
            skin_bg = np.clip(skin_median.astype(np.float32) * 0.90, 85, 232)

        # Build 3D-height & depth maps in Polar UV space so scalp/back-of-head hair & neck map accurately
        y3d_map = np.full((tex_size, tex_size), -0.02, dtype=np.float32)
        z3d_map = np.full((tex_size, tex_size), -0.05, dtype=np.float32)
        y3d_map[ys, xs] = pts_uv[:, 1].astype(np.float32)
        z3d_map[ys, xs] = pts_uv[:, 2].astype(np.float32)
        y3d_map = cv2.GaussianBlur(y3d_map, (25, 25), 0)
        z3d_map = cv2.GaussianBlur(z3d_map, (25, 25), 0)

        top_hair = np.clip((y3d_map - 0.042) / 0.038, 0.0, 1.0)
        back_hair = np.clip((-z3d_map - 0.015) / 0.040, 0.0, 1.0) * np.clip((y3d_map + 0.042) / 0.045, 0.0, 1.0)
        hair_factor = np.clip(np.maximum(top_hair, back_hair), 0.0, 1.0)[..., None]
        bg = (hair_tone[None, None, :] * hair_factor + skin_bg[None, None, :] * (1.0 - hair_factor)).astype(np.float32)

        # Smooth bridge (~34px) directly into clean head/neck/scalp gradient
        extrap_weight = np.exp(-((dist_out.astype(np.float32) / 34.0) ** 1.3))[..., None]
        outer_fill = extrap_smooth * extrap_weight + bg * (1.0 - extrap_weight)

        # Wide UV border feather (~28px) so cheek/temple/jawline transition is completely seamless
        dist_in = cv2.distanceTransform(clean_mask, cv2.DIST_L2, 5).astype(np.float32)
        alpha = np.clip(dist_in / 28.0, 0.0, 1.0)[..., None]
        final_rgb = np.clip(tex.astype(np.float32) * alpha + outer_fill * (1.0 - alpha), 0, 255).astype(np.uint8)
        return Image.fromarray(final_rgb, mode="RGB")

    def reconstruct(
        self,
        slot_images_bgr: Dict[str, np.ndarray],
        video_path: Optional[Path],
        out_dir: Path,
        job_id: str,
    ) -> dict:
        t_start = time.perf_counter()

        # 1. QC & Optional Video Keyframe Extraction
        t0 = time.perf_counter()
        valid, issues, analyses = self.qc.validate_slot_images(slot_images_bgr)
        if not valid:
            raise ValueError("; ".join(i["message_tr"] for i in issues if i["level"] == "error"))

        ordered_slots = ["front", "oblique_right", "oblique_left", "profile_right", "profile_left"]
        orig_bgr_list: List[np.ndarray] = []
        for s in ordered_slots:
            if s in slot_images_bgr and slot_images_bgr[s] is not None:
                orig_bgr_list.append(slot_images_bgr[s])

        video_frames_used = 0
        if video_path is not None and video_path.exists():
            # Keep total VGGT batch <= 7 frames so 8 GB VRAM stays comfortably safe (~5.5 GB peak)
            max_v = max(1, min(2, 7 - len(orig_bgr_list)))
            vframes = self.qc.extract_best_video_frames(video_path, max_frames=max_v)
            for vf, _ in vframes:
                orig_bgr_list.append(vf)
                video_frames_used += 1
        t_val_ms = int((time.perf_counter() - t0) * 1000)

        # 2. Preprocess square images for VGGT + run MediaPipe on exact square coords
        t1 = time.perf_counter()
        sq_rgbs: List[np.ndarray] = []
        sq_metas: List[dict] = []
        sq_analyses: List[FrameAnalysis] = []

        for bgr in orig_bgr_list:
            sq_rgb, meta = pad_to_square_rgb(bgr, target_size=518)
            sq_bgr = cv2.cvtColor(sq_rgb, cv2.COLOR_RGB2BGR)
            sq_info = self.qc.analyze_bgr(sq_bgr)
            sq_rgbs.append(sq_rgb)
            sq_metas.append(meta)
            sq_analyses.append(sq_info)

        num_still_views = len(orig_bgr_list) - video_frames_used
        extri, intri, pts_np, conf_np = self._run_vggt(sq_rgbs)
        src_lm, dst_idx, w_lm, dense_vggt = self._extract_face_3d_correspondences(
            sq_analyses,
            pts_np,
            conf_np,
            num_still_views=num_still_views,
        )
        fitted_verts_m, s_align, r_align, t_align = self._fit_flame_to_vggt(src_lm, dst_idx, w_lm, dense_vggt)

        aligned_verts_m, scale_meta = align_and_scale_vertices(fitted_verts_m)
        landmarks_3d = extract_anatomical_landmarks(aligned_verts_m)
        t_geom_ms = int((time.perf_counter() - t1) * 1000)

        # 3. Multi-view HD UV texture blending + GLB export
        t2 = time.perf_counter()
        tex_img = self._project_multiview_uv_texture(
            fitted_verts_m,
            self.flame["faces"],
            self.uvs,
            orig_bgr_list,
            sq_metas,
            sq_analyses,
            extri,
            intri,
            s_align,
            r_align,
            t_align,
            tex_size=1024,
            num_still_views=num_still_views,
        )
        morphs = compute_nose_morph_targets(aligned_verts_m)
        out_dir.mkdir(parents=True, exist_ok=True)
        glb_path = out_dir / "head_original.glb"
        export_head_glb(
            glb_path,
            aligned_verts_m,
            self.flame["faces"],
            self.uvs,
            tex_img,
            morphs,
            tool_order=[t.id for t in NOSE_TOOLS],
        )
        t_tex_ms = int((time.perf_counter() - t2) * 1000)
        t_total_ms = int((time.perf_counter() - t_start) * 1000)

        warnings = [i["message_tr"] for i in issues if i["level"] == "warning"]

        return {
            "job_id": job_id,
            "model_url": f"/api/jobs/{job_id}/head_original.glb",
            "unit_scale_mm": scale_meta["unit_scale_mm"],
            "head_center": [0.0, 0.0, 0.0],
            "landmarks_3d": landmarks_3d,
            "timings_ms": {
                "validation": t_val_ms,
                "geometry": t_geom_ms,
                "texture": t_tex_ms,
                "total": t_total_ms,
            },
            "video_frames_used": video_frames_used,
            "warnings": warnings,
        }
