"""Stage-1 Geometry & Camera Optimization Engine (v2) on fixed FLAME 5023 topology.

Uses EXIF focal-length initialization (or shared learnable focal multiplier),
per-view 6-DoF camera refinement, shared FLAME identity (beta) + expression,
profile silhouette contour alignment for ±90° views, and strictly masked
local nose refinement with mesh-explosion safety checks.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

logger = logging.getLogger("katan.pipeline_v2")


def _rodrigues_torch(rvec: torch.Tensor) -> torch.Tensor:
    """Differentiable Rodrigues rotation vector (3,) -> rotation matrix (3, 3)."""
    theta = torch.linalg.norm(rvec)
    eps = 1e-8
    eye = torch.eye(3, dtype=rvec.dtype, device=rvec.device)
    k = torch.stack([
        torch.stack([torch.zeros_like(theta), -rvec[2], rvec[1]]),
        torch.stack([rvec[2], torch.zeros_like(theta), -rvec[0]]),
        torch.stack([-rvec[1], rvec[0], torch.zeros_like(theta)]),
    ])
    if float(theta.detach().item()) < 1e-5:
        return eye + k + 0.5 * (k @ k)
    axis = rvec / torch.clamp(theta, min=eps)
    kx = k / torch.clamp(theta, min=eps)
    return eye + torch.sin(theta) * kx + (1.0 - torch.cos(theta)) * (kx @ kx)


def _rotation_matrix_to_rvec_np(R: np.ndarray) -> np.ndarray:
    rvec, _ = cv2.Rodrigues(np.asarray(R, dtype=np.float64))
    return rvec.reshape(3)


def _compute_face_normals_np(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    lens = np.linalg.norm(fn, axis=1, keepdims=True)
    return fn / np.maximum(lens, 1e-8)


def validate_mesh_integrity(
    verts: np.ndarray,
    base_verts: np.ndarray,
    faces: np.ndarray,
    edge_u: np.ndarray,
    edge_v: np.ndarray,
) -> Tuple[bool, str, dict]:
    """Check NaN/Inf, flipped triangles, collapsed edges, and excessive edge stretch."""
    if not np.all(np.isfinite(verts)):
        return False, "Mesh köşelerinde NaN/Inf tespit edildi.", {}

    # Check skin shell triangles (0..3930) for inversion relative to base shape
    skin_mask = np.all(faces < 3931, axis=1)
    skin_faces = faces[skin_mask]
    fn_cur = _compute_face_normals_np(verts, skin_faces)
    fn_base = _compute_face_normals_np(base_verts, skin_faces)
    dots = np.sum(fn_cur * fn_base, axis=1)
    flipped_count = int(np.sum(dots < -0.20))

    # Check edge stretch / collapse
    e_cur = np.linalg.norm(verts[edge_u] - verts[edge_v], axis=1)
    e_base = np.maximum(np.linalg.norm(base_verts[edge_u] - base_verts[edge_v], axis=1), 1e-6)
    ratios = e_cur / e_base
    max_stretch = float(ratios.max())
    min_ratio = float(ratios.min())
    min_edge_m = float(e_cur.min())

    stats = {
        "flipped_tris": flipped_count,
        "max_edge_stretch": round(max_stretch, 3),
        "min_edge_ratio": round(min_ratio, 3),
        "min_edge_mm": round(min_edge_m * 1000.0, 3),
    }

    if flipped_count > 12:
        return False, f"Ters dönen üçgen tespit edildi ({flipped_count} adet).", stats
    if max_stretch > 2.4 or min_ratio < 0.22:
        return False, f"Aşırı kenar bozulması (stretch={max_stretch:.2f}, min_ratio={min_ratio:.2f}).", stats
    if min_edge_m < 0.00012:
        return False, f"Çöken kenar/öz-kesişim riski (min_edge={min_edge_m*1000:.2f} mm).", stats
    return True, "ok", stats


def _extract_profile_nose_silhouette_2d(
    bgr: np.ndarray,
    nose_proj_hint: np.ndarray,
    facing_right: bool,
) -> Optional[np.ndarray]:
    """Extract 2D profile edge points along the nose bridge/tip/columella band in HD coords."""
    oh, ow = bgr.shape[:2]
    if len(nose_proj_hint) < 3:
        return None
    x_min = float(nose_proj_hint[:, 0].min())
    x_max = float(nose_proj_hint[:, 0].max())
    y_min = float(nose_proj_hint[:, 1].min())
    y_max = float(nose_proj_hint[:, 1].max())
    bh = max(40.0, y_max - y_min)
    bw = max(40.0, x_max - x_min)

    pad_x = min(28, int(bw * 0.25))
    y0 = max(4, int(y_min - bh * 0.15))
    y1 = min(oh - 4, int(y_max + bh * 0.20))
    if facing_right:
        x0 = max(4, int(x_min - pad_x))
        x1 = min(ow - 4, int(x_max + pad_x))
    else:
        x0 = max(4, int(x_min - pad_x))
        x1 = min(ow - 4, int(x_max + pad_x))

    if (y1 - y0) < 20 or (x1 - x0) < 20:
        return None

    roi = bgr[y0:y1, x0:x1]
    gray = cv2.GaussianBlur(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    # Sample background reference strip on the outer side of the profile
    if facing_right:
        bg_strip = roi[:, -max(4, roi.shape[1] // 8):, :].reshape(-1, 3).astype(np.float32)
    else:
        bg_strip = roi[:, :max(4, roi.shape[1] // 8), :].reshape(-1, 3).astype(np.float32)
    bg_med = np.median(bg_strip, axis=0)
    roi_f = roi.astype(np.float32)
    bg_dist = np.linalg.norm(roi_f - bg_med[None, None, :], axis=2)

    pts = []
    rh, rw = gray.shape
    for ry in range(0, rh, 2):
        # Foreground (skin) has bg_dist > 18 and strong horizontal gradient at the air-skin boundary
        fg = np.where(bg_dist[ry] > 18.0)[0]
        if len(fg) < 4:
            continue
        bx = int(fg.max()) if facing_right else int(fg.min())
        # Refine within +-6 px using horizontal gradient magnitude peak
        lo = max(1, bx - 6)
        hi = min(rw - 1, bx + 7)
        grad_win = np.abs(gx[ry, lo:hi])
        if grad_win.max() > 14.0:
            bx = lo + int(np.argmax(grad_win))
        pts.append([float(x0 + bx), float(y0 + ry)])

    if len(pts) < 12:
        return None
    return np.asarray(pts, dtype=np.float64)


def _umeyama_align(src: np.ndarray, dst: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    """Compute similarity transform (s, R, t) mapping src -> dst: dst ~ s * (R @ src) + t."""
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    cs = src - mu_s
    cd = dst - mu_d
    cov = (cd.T @ cs) / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3, dtype=np.float64)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    var_s = float(np.mean(np.sum(cs ** 2, axis=1)))
    s = float(np.trace(np.diag(D) @ S) / max(var_s, 1e-8))
    t = mu_d - s * (R @ mu_s)
    return s, R, t


def fit_geometry_v2(
    flame: dict,
    edge_u: np.ndarray,
    edge_v: np.ndarray,
    orig_bgr_list: List[np.ndarray],
    sq_metas: List[dict],
    sq_analyses: List,
    extri_vggt: np.ndarray,
    intri_vggt: np.ndarray,
    src_lm: np.ndarray,
    dst_idx: np.ndarray,
    w_lm: np.ndarray,
    dense_vggt: np.ndarray,
    mp_to_flame_landmarks: List[Tuple[int, int, float]],
    slot_names: Optional[List[str]] = None,
    exif_focals_px: Optional[List[Optional[float]]] = None,
) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray, List[dict], dict]:
    """Optimize camera poses, shared focal length, FLAME beta/expr, and masked nose refinement."""
    s0, r0, t0 = _umeyama_align(src_lm, flame["v_template"][dst_idx])
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    v_tpl_np = flame["v_template"].astype(np.float32)
    v_tpl_t = torch.tensor(v_tpl_np, dtype=torch.float32, device=dev)
    n_shape = min(100, flame["shape_dirs"].shape[2])
    n_expr = min(20, flame["expr_dirs"].shape[2])
    shapedirs_t = torch.tensor(flame["shape_dirs"][:, :, :n_shape], dtype=torch.float32, device=dev)
    exprdirs_t = torch.tensor(flame["expr_dirs"][:, :, :n_expr], dtype=torch.float32, device=dev)

    lm_obs_t = torch.tensor(s0 * (src_lm @ r0.T) + t0[None, :], dtype=torch.float32, device=dev)
    lm_idx_t = torch.tensor(dst_idx, dtype=torch.long, device=dev)
    lm_w_t = torch.tensor(w_lm, dtype=torch.float32, device=dev)
    dense_t = torch.tensor(s0 * (dense_vggt @ r0.T) + t0[None, :], dtype=torch.float32, device=dev)

    is_skin = np.arange(len(v_tpl_np)) < 3931
    face_mask_np = (
        is_skin
        & (v_tpl_np[:, 2] > 0.005)
        & (np.abs(v_tpl_np[:, 0]) < 0.088)
        & (v_tpl_np[:, 1] > -0.105)
        & (v_tpl_np[:, 1] < 0.095)
    )
    face_mask_t = torch.tensor(face_mask_np, dtype=torch.bool, device=dev)

    # Strictly masked nose weights (boundary tapers smoothly to zero)
    smooth_nose_w = (
        np.clip((0.033 - np.abs(v_tpl_np[:, 0])) / 0.009, 0.0, 1.0)
        * np.clip((v_tpl_np[:, 1] + 0.021) / 0.009, 0.0, 1.0)
        * np.clip((0.046 - v_tpl_np[:, 1]) / 0.009, 0.0, 1.0)
        * np.clip((v_tpl_np[:, 2] - 0.032) / 0.009, 0.0, 1.0)
        * is_skin.astype(np.float32)
    ).astype(np.float32)
    nose_freedom_t = torch.tensor(smooth_nose_w, dtype=torch.float32, device=dev).unsqueeze(-1)
    nose_mask_t = torch.tensor(smooth_nose_w > 0.05, dtype=torch.bool, device=dev)

    # Midline profile vertices (nasion/radix -> dorsum -> tip -> columella)
    profile_line_idx_np = np.where(
        is_skin
        & (np.abs(v_tpl_np[:, 0]) < 0.0085)
        & (v_tpl_np[:, 1] > -0.021)
        & (v_tpl_np[:, 1] < 0.048)
        & (v_tpl_np[:, 2] > 0.030)
    )[0]
    profile_line_idx_t = torch.tensor(profile_line_idx_np, dtype=torch.long, device=dev)

    edge_u_t = torch.tensor(edge_u, dtype=torch.long, device=dev)
    edge_v_t = torch.tensor(edge_v, dtype=torch.long, device=dev)

    # Initialize per-camera perspective intrinsics (EXIF focal if available) & 6-DoF poses
    n_cams = len(orig_bgr_list)
    cam_data: List[dict] = []
    nose_mp_ids = {4, 1, 19, 168, 6, 98, 327, 2}
    for i in range(n_cams):
        bgr = orig_bgr_list[i]
        oh, ow = bgr.shape[:2]
        meta = sq_metas[i]
        info = sq_analyses[i]
        slot = slot_names[i] if (slot_names and i < len(slot_names)) else f"cam_{i}"
        f_init = float(exif_focals_px[i]) if (exif_focals_px and i < len(exif_focals_px) and exif_focals_px[i]) else 1.15 * float(max(oh, ow))
        K_base = np.array([[f_init, 0.0, ow * 0.5], [0.0, f_init, oh * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)

        has_lms = bool(info.ok and info.landmarks_2d is not None and slot != "bottom")
        lms_hd = None
        if has_lms:
            lms_sq = info.landmarks_2d * meta["size"]
            lms_hd = np.stack([lms_sq[:, 0] / meta["scale"] - meta["left"], lms_sq[:, 1] / meta["scale"] - meta["top"]], axis=1)

        # VGGT initial camera in FLAME space: P_cam = R_v * ((P_fl - t0)/s0 @ r0) + t_v
        ext_v = extri_vggt[i]
        R_v = ext_v[:3, :3].astype(np.float64)
        t_v = ext_v[:3, 3].astype(np.float64)
        R_init = (R_v @ r0.T)
        t_init = (t_v - (R_v @ (r0.T @ t0))) / max(s0, 1e-6)
        # Convert VGGT camera scale into metric FLAME scale (~t_init is scaled by 1/s0)
        t_init = (t_v * s0) - (R_init @ t0)
        init_src = "VGGT"

        obs_fl_ids: List[int] = []
        obs_2d_hd: List[np.ndarray] = []
        obs_w: List[float] = []
        if has_lms and lms_hd is not None and abs(info.yaw_deg) < 68.0:
            pnp_obj, pnp_img = [], []
            for mp_i, fl_i, wt in mp_to_flame_landmarks:
                u_n, v_n = float(info.landmarks_2d[mp_i, 0]), float(info.landmarks_2d[mp_i, 1])
                if 0.02 < u_n < 0.98 and 0.02 < v_n < 0.98:
                    pnp_obj.append(v_tpl_np[fl_i])
                    pnp_img.append(lms_hd[mp_i])
                    obs_fl_ids.append(fl_i)
                    obs_2d_hd.append(lms_hd[mp_i])
                    obs_w.append(wt * (2.5 if mp_i in nose_mp_ids else 1.0))
            if len(pnp_obj) >= 8:
                ok_p, rv_p, tv_p = cv2.solvePnP(
                    np.asarray(pnp_obj, dtype=np.float64),
                    np.asarray(pnp_img, dtype=np.float64),
                    K_base,
                    None,
                    flags=cv2.SOLVEPNP_SQPNP,
                )
                if ok_p:
                    rv_p, tv_p = cv2.solvePnPRefineLM(
                        np.asarray(pnp_obj, dtype=np.float64),
                        np.asarray(pnp_img, dtype=np.float64),
                        K_base,
                        None,
                        rv_p,
                        tv_p,
                    )
                    if float(tv_p[2, 0]) > 0.12 and np.all(np.isfinite(rv_p)) and np.all(np.isfinite(tv_p)):
                        R_init, _ = cv2.Rodrigues(rv_p)
                        t_init = tv_p.reshape(3)
                        init_src = "SQPnP"

        # Detect whether this view is a ±90° profile and extract nose silhouette contour
        is_profile = (slot in ("profile_right", "profile_left")) or (has_lms and abs(info.yaw_deg) >= 52.0)
        sil_pts = None
        if is_profile and slot != "bottom" and len(profile_line_idx_np) > 0:
            pc_h = (v_tpl_np[profile_line_idx_np] @ R_init.T) + t_init[None, :]
            pr_h = pc_h @ K_base.T
            uv_h = pr_h[:, :2] / np.maximum(pc_h[:, 2:3], 1e-6)
            facing_right = (slot == "profile_right") or (has_lms and info.yaw_deg > 0)
            sil_pts = _extract_profile_nose_silhouette_2d(bgr, uv_h, facing_right=facing_right)

        cam_data.append({
            "idx": i,
            "slot": slot,
            "ow": ow,
            "oh": oh,
            "f_base": f_init,
            "K_base": K_base,
            "rvec_init": _rotation_matrix_to_rvec_np(R_init),
            "t_init": t_init.astype(np.float64),
            "init_src": init_src,
            "obs_fl_ids": torch.tensor(obs_fl_ids, dtype=torch.long, device=dev) if obs_fl_ids else None,
            "obs_2d_t": torch.tensor(np.asarray(obs_2d_hd, dtype=np.float32), dtype=torch.float32, device=dev) if obs_2d_hd else None,
            "obs_w_t": torch.tensor(np.asarray(obs_w, dtype=np.float32), dtype=torch.float32, device=dev) if obs_w else None,
            "sil_t": torch.tensor(sil_pts, dtype=torch.float32, device=dev) if sil_pts is not None else None,
            "lms_hd": lms_hd if has_lms else None,
            "yaw_deg": float(info.yaw_deg) if has_lms else 99.0,
            "scale_norm": float(max(oh, ow)),
        })

    # Stage 1: Shared identity (beta), expression, shared focal multiplier, and per-camera 6-DoF refinement
    beta = torch.zeros(n_shape, dtype=torch.float32, device=dev, requires_grad=True)
    expr = torch.zeros(n_expr, dtype=torch.float32, device=dev, requires_grad=True)
    d_scale = torch.tensor(1.0, dtype=torch.float32, device=dev, requires_grad=True)
    d_trans = torch.zeros(3, dtype=torch.float32, device=dev, requires_grad=True)
    f_mult = torch.tensor(1.0, dtype=torch.float32, device=dev, requires_grad=True)
    cam_rvecs = [torch.tensor(c["rvec_init"], dtype=torch.float32, device=dev, requires_grad=True) for c in cam_data]
    cam_tvecs = [torch.tensor(c["t_init"], dtype=torch.float32, device=dev, requires_grad=True) for c in cam_data]

    opt1 = torch.optim.Adam(
        [
            {"params": [beta, expr, d_scale, d_trans], "lr": 0.035},
            {"params": [f_mult], "lr": 0.008},
            {"params": cam_rvecs + cam_tvecs, "lr": 0.004},
        ]
    )

    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=160, eta_min=1e-4)

    for _ in range(160):
        opt1.zero_grad()
        verts = (
            v_tpl_t
            + torch.einsum("ijk,k->ij", shapedirs_t, beta)
            + torch.einsum("ijk,k->ij", exprdirs_t, expr)
        )
        # 3D landmark + Chamfer fit to VGGT cloud
        loss_lm3 = torch.mean(lm_w_t[:, None] * (verts[lm_idx_t] - (lm_obs_t * d_scale + d_trans[None, :])) ** 2)
        face_v = verts[face_mask_t]
        target_dense = dense_t * d_scale + d_trans[None, :]
        dists = torch.cdist(target_dense.unsqueeze(0), face_v.unsqueeze(0)).squeeze(0)
        min_d, _ = dists.min(dim=1)
        loss_chamfer = torch.mean(torch.clamp(min_d, max=0.018) ** 2)

        # Multi-view 2D perspective reprojection + ±90° profile silhouette loss
        loss_2d = torch.tensor(0.0, device=dev)
        loss_sil = torch.tensor(0.0, device=dev)
        n_2d = 0
        n_sil = 0
        for ci, c in enumerate(cam_data):
            R_c = _rodrigues_torch(cam_rvecs[ci])
            t_c = cam_tvecs[ci]
            f_c = c["f_base"] * f_mult
            cx_c, cy_c = c["ow"] * 0.5, c["oh"] * 0.5
            if c["obs_fl_ids"] is not None:
                p_cam = (verts[c["obs_fl_ids"]] @ R_c.T) + t_c[None, :]
                z_p = torch.clamp(p_cam[:, 2], min=0.05)
                u_p = f_c * (p_cam[:, 0] / z_p) + cx_c
                v_p = f_c * (p_cam[:, 1] / z_p) + cy_c
                pred_2d = torch.stack([u_p, v_p], dim=1)
                diff_n = (pred_2d - c["obs_2d_t"]) / c["scale_norm"]
                loss_2d = loss_2d + torch.mean(c["obs_w_t"] * torch.sum(diff_n ** 2, dim=1))
                n_2d += 1
            if c["sil_t"] is not None and len(profile_line_idx_t) > 0:
                p_cam_s = (verts[profile_line_idx_t] @ R_c.T) + t_c[None, :]
                z_s = torch.clamp(p_cam_s[:, 2], min=0.05)
                u_s = f_c * (p_cam_s[:, 0] / z_s) + cx_c
                v_s = f_c * (p_cam_s[:, 1] / z_s) + cy_c
                pred_sil = torch.stack([u_s, v_s], dim=1)
                sd = torch.cdist(pred_sil.unsqueeze(0), c["sil_t"].unsqueeze(0)).squeeze(0)
                d_s, _ = sd.min(dim=1)
                d_s_rev, _ = sd.min(dim=0)
                loss_sil = loss_sil + 0.5 * (
                    torch.mean(torch.clamp(d_s / c["scale_norm"], max=0.04) ** 2)
                    + torch.mean(torch.clamp(d_s_rev / c["scale_norm"], max=0.04) ** 2)
                )
                n_sil += 1

        if n_2d > 0:
            loss_2d = loss_2d / n_2d
        if n_sil > 0:
            loss_sil = loss_sil / n_sil

        loss_reg = 7e-4 * torch.mean(beta ** 2) + 2.5e-3 * torch.mean(expr ** 2) + 0.02 * (f_mult - 1.0) ** 2
        loss = 9.0 * loss_lm3 + 22.0 * loss_chamfer + 35.0 * loss_2d + 28.0 * loss_sil + loss_reg
        loss.backward()
        opt1.step()
        sched1.step()
        with torch.no_grad():
            beta.clamp_(-3.0, 3.0)
            expr.clamp_(-2.0, 2.0)
            d_scale.clamp_(0.7, 1.4)
            f_mult.clamp_(0.72, 1.38)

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
        f_mult_val = float(f_mult.item())

    # Stage 2: Strictly masked local nose refinement (only nose_freedom_t vertices can move)
    offset_nose = torch.zeros_like(verts_stage1, requires_grad=True)
    base_edge_diff = verts_stage1[edge_u_t] - verts_stage1[edge_v_t]
    nose_outer_mask_t = torch.tensor(
        (smooth_nose_w > 0.12) & (v_tpl_np[:, 2] > 0.035),
        dtype=torch.bool,
        device=dev,
    )
    dense_nose_mask = dense_final_t[:, 2] > 0.025
    dense_nose_t = dense_final_t[dense_nose_mask] if dense_nose_mask.sum() > 50 else dense_final_t
    nose_lm_mask = smooth_nose_w[dst_idx] > 0.15

    opt2 = torch.optim.Adam([offset_nose], lr=0.0014)
    for _ in range(120):
        opt2.zero_grad()
        cur_verts = verts_stage1 + offset_nose * nose_freedom_t

        # 3D outer-nose cloud fidelity (exclude inner nostril cavity so nostrils never invert)
        nose_v = cur_verts[nose_outer_mask_t]
        dists = torch.cdist(dense_nose_t.unsqueeze(0), nose_v.unsqueeze(0)).squeeze(0)
        d_mesh_to_obs, _ = dists.min(dim=0)
        valid_m = d_mesh_to_obs < 0.012
        loss_fit3 = torch.mean(d_mesh_to_obs[valid_m] ** 2) if valid_m.any() else torch.tensor(0.0, device=dev)
        loss_nlm3 = (
            torch.mean(lm_w_t[nose_lm_mask, None] * (cur_verts[lm_idx_t[nose_lm_mask]] - lm_final_t[nose_lm_mask]) ** 2)
            if nose_lm_mask.any()
            else torch.tensor(0.0, device=dev)
        )

        # Multi-view 2D nose landmarks + ±90° nose profile silhouette
        loss_n2d = torch.tensor(0.0, device=dev)
        loss_nsil = torch.tensor(0.0, device=dev)
        n2_cnt, ns_cnt = 0, 0
        with torch.no_grad():
            r_list = [_rodrigues_torch(rv).detach() for rv in cam_rvecs]
            t_list = [tv.detach() for tv in cam_tvecs]

        for ci, c in enumerate(cam_data):
            R_c = r_list[ci]
            t_c = t_list[ci]
            f_c = c["f_base"] * f_mult_val
            cx_c, cy_c = c["ow"] * 0.5, c["oh"] * 0.5
            if c["obs_fl_ids"] is not None:
                p_cam = (cur_verts[c["obs_fl_ids"]] @ R_c.T) + t_c[None, :]
                z_p = torch.clamp(p_cam[:, 2], min=0.05)
                pred_2d = torch.stack([f_c * (p_cam[:, 0] / z_p) + cx_c, f_c * (p_cam[:, 1] / z_p) + cy_c], dim=1)
                diff_n = (pred_2d - c["obs_2d_t"]) / c["scale_norm"]
                loss_n2d = loss_n2d + torch.mean(c["obs_w_t"] * torch.sum(diff_n ** 2, dim=1))
                n2_cnt += 1
            if c["sil_t"] is not None and len(profile_line_idx_t) > 0:
                p_cam_s = (cur_verts[profile_line_idx_t] @ R_c.T) + t_c[None, :]
                z_s = torch.clamp(p_cam_s[:, 2], min=0.05)
                pred_sil = torch.stack([f_c * (p_cam_s[:, 0] / z_s) + cx_c, f_c * (p_cam_s[:, 1] / z_s) + cy_c], dim=1)
                sd = torch.cdist(pred_sil.unsqueeze(0), c["sil_t"].unsqueeze(0)).squeeze(0)
                d_s, _ = sd.min(dim=1)
                d_s_rev, _ = sd.min(dim=0)
                loss_nsil = loss_nsil + 0.5 * (
                    torch.mean(torch.clamp(d_s / c["scale_norm"], max=0.035) ** 2)
                    + torch.mean(torch.clamp(d_s_rev / c["scale_norm"], max=0.035) ** 2)
                )
                ns_cnt += 1

        if n2_cnt > 0:
            loss_n2d = loss_n2d / n2_cnt
        if ns_cnt > 0:
            loss_nsil = loss_nsil / ns_cnt

        cur_edge_diff = cur_verts[edge_u_t] - cur_verts[edge_v_t]
        loss_smooth = torch.mean((cur_edge_diff - base_edge_diff) ** 2)
        loss_mag = torch.mean((offset_nose * nose_freedom_t) ** 2)

<<<<<<< Updated upstream
        loss = 12.0 * loss_fit3 + 14.0 * loss_n2d + 16.0 * loss_nsil + 900.0 * loss_smooth + 1.5 * loss_mag
        loss.backward()
        opt2.step()
        with torch.no_grad():
            offset_nose.clamp_(-0.008, 0.008)
=======
        loss = 28.0 * loss_fit3 + 12.0 * loss_nlm3 + 18.0 * loss_n2d + 26.0 * loss_nsil + 420.0 * loss_smooth + 0.5 * loss_mag
        loss.backward()
        opt2.step()
        with torch.no_grad():
            offset_nose.clamp_(-0.011, 0.011)
>>>>>>> Stashed changes

    with torch.no_grad():
        stage1_np = verts_stage1.cpu().numpy().astype(np.float64)
        stage2_np = (verts_stage1 + offset_nose * nose_freedom_t).cpu().numpy().astype(np.float64)

    # 3) Mandatory mesh safety check on Stage-2 BEFORE alar narrowing
    ok_mesh, reason, mesh_stats = validate_mesh_integrity(stage2_np, stage1_np, flame["faces"], edge_u, edge_v)
    safety_fallback = False
    if not ok_mesh:
        logger.warning("Mesh safety check failed on Stage-2 nose refinement (%s); reverting to Stage-1 fitted shape.", reason)
        fitted_verts = stage1_np
        safety_fallback = True
    else:
        fitted_verts = stage2_np

    # 4) Frontal alar/eye-outer ratio measurement & lower-nose X narrowing (skip narrowing if integrity fails)
    alar_obs = None
    alar_model = None
    rel_diff = None
    alar_x_scale = 1.0
    nose_freedom_np = nose_freedom_t.detach().cpu().numpy().reshape(-1)
    frontal_cands = [c for c in cam_data if c.get("lms_hd") is not None and abs(float(c.get("yaw_deg", 99.0))) < 18.0]
    if frontal_cands:
        best_f = min(frontal_cands, key=lambda c: abs(float(c["yaw_deg"])))
        L = best_f["lms_hd"]
        if len(L) > 331:
            w_alar_obs = float(np.linalg.norm(L[331, :2] - L[102, :2]))
            w_eye_obs = float(np.linalg.norm(L[263, :2] - L[33, :2]))
            w_alar_mod = float(abs(fitted_verts[3831, 0] - fitted_verts[3627, 0]))
            w_eye_mod = float(abs(fitted_verts[1033, 0] - fitted_verts[2382, 0]))
            if w_eye_obs > 1e-3 and w_eye_mod > 1e-4:
                alar_obs = w_alar_obs / w_eye_obs
                alar_model = w_alar_mod / w_eye_mod
                rel_diff = (alar_model - alar_obs) / max(alar_obs, 1e-6)
                if rel_diff >= 0.04:
                    cand_scale = float(np.clip(1.0 - min(rel_diff, 0.10), 0.90, 1.0))
                    nose_mask_bool = nose_freedom_np > 0.35
                    y_lo = float(np.min(fitted_verts[nose_mask_bool, 1]))
                    y_hi = float(np.percentile(fitted_verts[nose_mask_bool, 1], 55))
                    t_y = np.clip((y_hi - fitted_verts[:, 1]) / max(y_hi - y_lo, 1e-4), 0.0, 1.0)
                    lower_w = t_y * t_y * (3.0 - 2.0 * t_y)
                    x_mid = 0.5 * (fitted_verts[3831, 0] + fitted_verts[3627, 0])
                    narrowed = fitted_verts.copy()
                    narrowed[:, 0] = x_mid + (fitted_verts[:, 0] - x_mid) * (1.0 - nose_freedom_np * lower_w * (1.0 - cand_scale))
                    ok_n, reason_n, stats_n = validate_mesh_integrity(narrowed, stage1_np, flame["faces"], edge_u, edge_v)
                    if ok_n:
                        fitted_verts = narrowed
                        alar_x_scale = cand_scale
                        mesh_stats = stats_n
                    else:
                        print(f"[pipeline_v2] Alar narrowing skipped (mesh integrity failed: {reason_n})")
                print(
                    f"[pipeline_v2] Alar check: obs={alar_obs:.4f} mod={alar_model:.4f} "
                    f"rel_diff={rel_diff:.4f} scale={alar_x_scale:.4f}"
                )

    # Recess exact FLAME nostril-cap vertices (+2.5mm into nose) so caps become true dark cavities
    nostril_cap_ids = np.array([
        485, 486, 487, 488, 758, 759, 766, 767, 1808, 3807, 3808,
        1627, 1628, 1629, 1630, 2232, 2233, 2240, 2241, 2911, 3585, 3586,
    ], dtype=np.int64)
    recessed = fitted_verts.copy()
    recessed[nostril_cap_ids, 1] += 0.0025
    ok_rec, _, stats_rec = validate_mesh_integrity(recessed, stage1_np, flame["faces"], edge_u, edge_v)
    if ok_rec:
        fitted_verts = recessed
        mesh_stats = stats_rec

    # Rigid eyeball alignment & gaze rotation (ONLY vertices >= 3931; skin/eyelids untouched)
    if len(fitted_verts) > 3931 and frontal_cands:
        best_f = min(frontal_cands, key=lambda c: abs(float(c["yaw_deg"])))
        Lf = best_f["lms_hd"]
        if len(Lf) > 473:
            ci_f = next(k for k, cc in enumerate(cam_data) if cc is best_f)
            Rf = _rodrigues_torch(cam_rvecs[ci_f].detach()).cpu().numpy().astype(np.float64)
            tf = cam_tvecs[ci_f].detach().cpu().numpy().astype(np.float64)
            fc = best_f["f_base"] * f_mult_val
            Kf = np.array([[fc, 0.0, best_f["ow"] * 0.5], [0.0, fc, best_f["oh"] * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
            eye_all = np.arange(3931, len(fitted_verts))
            skin_pts = fitted_verts[:3931]
            eye_shifts = {}
            for side_name, side_mask in (("L", fitted_verts[eye_all, 0] > 0), ("R", fitted_verts[eye_all, 0] < 0)):
                e_idx = eye_all[side_mask]
                if len(e_idx) < 10:
                    continue
                ev = fitted_verts[e_idx].copy()
                ctr = ev.mean(axis=0)
                pole = ev[int(np.argmax(ev[:, 2]))]
                pc_p = (pole @ Rf.T) + tf
                uv_p = (pc_p @ Kf.T)[:2] / max(pc_p[2], 1e-6)
                iris_a, iris_b = Lf[468, :2], Lf[473, :2]
                pc_a = np.linalg.norm(uv_p - iris_a)
                pc_b = np.linalg.norm(uv_p - iris_b)
                target_iris = iris_a if pc_a <= pc_b else iris_b
                err_before = float(min(pc_a, pc_b))
                eye_w_px = float(np.linalg.norm(Lf[33, :2] - Lf[133, :2]) if side_name == "R" else np.linalg.norm(Lf[362, :2] - Lf[263, :2]))
                du, dv = float(target_iris[0] - uv_p[0]), float(target_iris[1] - uv_p[1])
                d_cam = np.array([du * pc_p[2] / fc, dv * pc_p[2] / fc, 0.0], dtype=np.float64)
                d_world = Rf.T @ d_cam
                # Seat eyeball Z flush with eyelid rim to close lower-lid gap
                near_lid = skin_pts[(np.linalg.norm(skin_pts[:, :2] - ctr[:2], axis=1) < 0.016) & (skin_pts[:, 2] > ctr[2] - 0.004)]
                if len(near_lid) > 5:
                    lid_z = float(np.percentile(near_lid[:, 2], 70))
                    dz = float(np.clip(lid_z - pole[2], -0.0020, 0.0020))
                    d_world[2] = dz
                else:
                    d_world[2] = 0.0
                shift_m = float(np.linalg.norm(d_world))

                # Gaze rotation toward camera optical axis (-Z in cam -> Rf.T @ [0,0,-1], forward is Rf.T @ [0,0,-1] or toward cam)
                gaze_cur = (pole - ctr) / max(np.linalg.norm(pole - ctr), 1e-8)
                gaze_tgt = (-Rf[2, :]) / max(np.linalg.norm(Rf[2, :]), 1e-8)
                if np.dot(gaze_cur, gaze_tgt) < 0:
                    gaze_tgt = -gaze_tgt
                rot_axis = np.cross(gaze_cur, gaze_tgt)
                sin_a = float(np.linalg.norm(rot_axis))
                cos_a = float(np.clip(np.dot(gaze_cur, gaze_tgt), -1.0, 1.0))
                ang_deg = float(np.degrees(np.arctan2(sin_a, cos_a)))

                if ang_deg > 10.0:
                    print(f"[pipeline_v2] Eye {side_name} alignment skipped (rot={ang_deg:.2f}deg > 10deg)")
                    continue
                if shift_m > 0.0014:
                    d_world = d_world * (0.0014 / shift_m)
                    shift_m = 0.0014

                if sin_a > 1e-6:
                    k = rot_axis / sin_a
                    K_mat = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]], dtype=np.float64)
                    R_gaze = np.eye(3) + sin_a * K_mat + (1.0 - cos_a) * (K_mat @ K_mat)
                    ev_new = ((ev - ctr) @ R_gaze.T) + ctr + d_world
                else:
                    ev_new = ev + d_world

                # Scale eyeball 1.14x around its center so it fills upper/lower/lateral lid opening with zero gap
                ctr_sc = ev_new.mean(axis=0)
                ev_new = ctr_sc + (ev_new - ctr_sc) * 1.14

                # Eyelid penetration check: ensure front eyelid skin doesn't get closer by > 2.2mm or < 4.5mm
                ctr_new = ev_new.mean(axis=0)
                near_b = skin_pts[(np.linalg.norm(skin_pts - ctr, axis=1) < 0.025) & (skin_pts[:, 2] > ctr[2] + 0.002)]
                near_a = skin_pts[(np.linalg.norm(skin_pts - ctr_new, axis=1) < 0.025) & (skin_pts[:, 2] > ctr_new[2] + 0.002)]
                if len(near_b) > 0 and len(near_a) > 0:
                    min_d_b = float(np.min(np.linalg.norm(near_b - ctr, axis=1)))
                    min_d_a = float(np.min(np.linalg.norm(near_a - ctr_new, axis=1)))
                    if min_d_a < min(min_d_b - 0.0022, 0.0045):
                        print(f"[pipeline_v2] Eye {side_name} translation reverted (penetration: {min_d_b*1000:.2f}->{min_d_a*1000:.2f}mm)")
                        continue

                fitted_verts[e_idx] = ev_new
                pole_new = ev_new[int(np.argmax(ev_new[:, 2]))]
                pc_pn = (pole_new @ Rf.T) + tf
                uv_pn = (pc_pn @ Kf.T)[:2] / max(pc_pn[2], 1e-6)
                err_after = float(np.linalg.norm(uv_pn - target_iris))
                eye_shifts[side_name] = d_world
                print(
                    f"[pipeline_v2] Eye {side_name}: iris_err={err_before:.2f}->{err_after:.2f}px "
                    f"(ratio={err_before/max(eye_w_px,1.0):.3f}->{err_after/max(eye_w_px,1.0):.3f}), "
                    f"shift={shift_m*1000:.2f}mm, rot={ang_deg:.2f}deg"
                )
            if "L" in eye_shifts and "R" in eye_shifts:
                sym_diff = float(np.linalg.norm(eye_shifts["L"] - eye_shifts["R"] * np.array([-1.0, 1.0, 1.0])))
                print(f"[pipeline_v2] Eye L/R shift symmetry diff={sym_diff*1000:.2f}mm")

    # Package optimized camera poses and per-view reprojection metrics
    cam_poses_out: List[dict] = []
    reproj_errs: List[float] = []
    sil_errs: List[float] = []
    for ci, c in enumerate(cam_data):
        R_np = _rodrigues_torch(cam_rvecs[ci].detach()).cpu().numpy().astype(np.float64)
        t_np = cam_tvecs[ci].detach().cpu().numpy().astype(np.float64)
        f_c = c["f_base"] * f_mult_val
        K_c = np.array([[f_c, 0.0, c["ow"] * 0.5], [0.0, f_c, c["oh"] * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)

        reproj_px = None
        if c["obs_fl_ids"] is not None:
            ids_np = c["obs_fl_ids"].cpu().numpy()
            obs_np = c["obs_2d_t"].cpu().numpy()
            pc = (fitted_verts[ids_np] @ R_np.T) + t_np[None, :]
            pr = pc @ K_c.T
            uv = pr[:, :2] / np.maximum(pc[:, 2:3], 1e-6)
            reproj_px = float(np.sqrt(np.mean(np.sum((uv - obs_np) ** 2, axis=1))))
            reproj_errs.append(reproj_px)

        sil_px = None
        if c["sil_t"] is not None and len(profile_line_idx_np) > 0:
            sil_np = c["sil_t"].cpu().numpy()
            pc_s = (fitted_verts[profile_line_idx_np] @ R_np.T) + t_np[None, :]
            pr_s = pc_s @ K_c.T
            uv_s = pr_s[:, :2] / np.maximum(pc_s[:, 2:3], 1e-6)
            dmat = np.linalg.norm(uv_s[:, None, :] - sil_np[None, :, :], axis=2)
            sil_px = float(np.mean(dmat.min(axis=1)))
            sil_errs.append(sil_px)

        cam_poses_out.append({
            "slot": c["slot"],
            "R": R_np,
            "t": t_np,
            "K": K_c,
            "init_src": c["init_src"],
            "reproj_px": reproj_px,
            "sil_px": sil_px,
        })

    metrics = {
        "pipeline_version": "v2",
        "f_mult": round(f_mult_val, 4),
        "mean_reproj_px": round(float(np.mean(reproj_errs)), 2) if reproj_errs else None,
        "mean_profile_sil_px": round(float(np.mean(sil_errs)), 2) if sil_errs else None,
        "safety_fallback": safety_fallback,
        "safety_reason": reason,
        "alar_obs": round(alar_obs, 4) if alar_obs is not None else None,
        "alar_model": round(alar_model, 4) if alar_model is not None else None,
        "rel_diff": round(rel_diff, 4) if rel_diff is not None else None,
        "alar_x_scale": round(alar_x_scale, 4),
        "mesh_stats": mesh_stats,
    }

    del v_tpl_t, shapedirs_t, exprdirs_t, lm_obs_t, lm_idx_t, lm_w_t, dense_t, verts_stage1, offset_nose
    if dev == "cuda":
        torch.cuda.empty_cache()

    return fitted_verts, s_final, r_final, t_final, cam_poses_out, metrics