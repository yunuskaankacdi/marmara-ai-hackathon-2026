"""VGGT-1B-Commercial + FLAME 2023 Open 3D Head & Nose Reconstruction Pipeline.

Designed for 8 GB VRAM (RTX 4060) with bfloat16/float16 autocast, two-stage
FLAME fitting (global shape + non-rigid nose refinement), and multi-view HD
UV texture blending.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple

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
import cv2
from dotenv import load_dotenv
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
import torch
import torch.nn.functional as F

# Mapping between MediaPipe 478 landmark indices and FLAME 5023 template vertex indices
MP_TO_FLAME_LANDMARKS: List[Tuple[int, int, float]] = [
    (1, 3564, 2.5),  # pronasale (nose tip) - high weight
    (168, 3553, 2.0),  # sellion / bridge root
    (9, 3704, 1.5),  # glabella
    (2, 3552, 2.0),  # subnasale
    (263, 1033, 1.8),  # left eye outer corner
    (33, 2382, 1.8),  # right eye outer corner
    (362, 2119, 1.5),  # left eye inner corner
    (133, 3146, 1.5),  # right eye inner corner
    (291, 1717, 1.2),  # mouth left corner
    (61, 2834, 1.2),  # mouth right corner
    (152, 3414, 1.2),  # chin bottom
]

# Verified rigid anatomical landmarks (excludes moving eyelids and lips) for SQPnP
RIGID_BASE_LANDMARKS: List[Tuple[int, int]] = [
    (1, 3564),  # pronasale (nose tip)
    (197, 3548),  # rhinion / mid nasal dorsum
    (168, 3553),  # sellion / bridge root
    (9, 3704),  # glabella
    (2, 3552),  # subnasale
    (94, 3571),  # columella base
    (358, 1611),  # left alar crease
    (129, 2744),  # right alar crease
    (331, 3831),  # left alar wing
    (102, 3627),  # right alar wing
    (263, 1033),  # left lateral canthus (orbital bone)
    (33, 2382),  # right lateral canthus (orbital bone)
    (362, 2119),  # left medial canthus (nasal bone)
    (133, 3146),  # right medial canthus (nasal bone)
    (152, 3414),  # chin bottom (menton)
]

# Additional rigid skeletal MediaPipe indices (nose dorsum, brow, malar, temple, jawline)
# dynamically anchored onto fitted FLAME skin vertices from the primary frontal view
RIGID_EXTRA_MP_INDICES: List[int] = [
    6,
    195,
    5,
    4,
    275,
    45,
    281,
    51,
    363,
    134,  # nasal dorsum & lateral walls
    107,
    66,
    105,
    63,
    70,
    336,
    296,
    334,
    293,
    300,  # supraorbital brow ridge
    116,
    123,
    147,
    213,
    345,
    352,
    376,
    433,  # zygomatic / malar cheekbones
    127,
    234,
    356,
    454,  # temporal / preauricular anchors
    172,
    136,
    150,
    149,
    176,
    148,
    397,
    365,
    379,
    378,
    400,
    377,  # mandibular jawline
]


def umeyama_similarity(
    src: np.ndarray, dst: np.ndarray
) -> Tuple[float, np.ndarray, np.ndarray]:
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
  var_src = np.sum(src_c**2) / src.shape[0]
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


def pad_to_square_rgb(
    bgr_img: np.ndarray, target_size: int = 518
) -> Tuple[np.ndarray, dict]:
  """Pad BGR image to square and resize for VGGT while keeping exact pixel mapping."""
  h, w = bgr_img.shape[:2]
  max_dim = max(h, w)
  left = (max_dim - w) // 2
  top = (max_dim - h) // 2
  scale = target_size / float(max_dim)

  rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
  canvas = np.zeros((max_dim, max_dim, 3), dtype=np.uint8)
  canvas[top : top + h, left : left + w] = rgb
  resized = cv2.resize(
      canvas, (target_size, target_size), interpolation=cv2.INTER_CUBIC
  )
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

    self.qc = MediaQualityInspector(
        self.root / "assets" / "mediapipe" / "face_landmarker.task"
    )
    self.flame_pkl_path = self.root / "assets" / "flame" / "flame2023_Open.pkl"
    self.flame = load_flame_template(self.flame_pkl_path)
    self.uvs = compute_face_uvs(self.flame["v_template"])
    self.edge_u, self.edge_v = build_edge_list(self.flame["faces"])

    # Precompute face/nose masks and smooth boundary freedom taper (prevents jagged chin/jaw steps)
    # Exclude eyeball vertices (indices >= 3931) so Stage 2 non-rigid refinement never collapses eyelids
    vt = self.flame["v_template"]
    is_skin = np.arange(len(vt)) < 3931
    self.face_mask = (
        is_skin
        & (vt[:, 2] > 0.005)
        & (np.abs(vt[:, 0]) < 0.088)
        & (vt[:, 1] > -0.105)
        & (vt[:, 1] < 0.095)
    )
    self.nose_mask = (
        is_skin
        & (vt[:, 2] > 0.032)
        & (np.abs(vt[:, 0]) < 0.030)
        & (vt[:, 1] > -0.022)
        & (vt[:, 1] < 0.042)
    )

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
    # Dampen Stage-2 non-rigid offset around eyelids & lips to prevent triangle folding while keeping nose 100% free
    eye_l_v = 0.5 * (vt[1033] + vt[2119])
    eye_r_v = 0.5 * (vt[2382] + vt[3146])
    mouth_v = 0.5 * (vt[1717] + vt[2834])
    d_el_v = np.maximum.reduce([
        np.exp(-1.8 * np.sum(((vt - eye_l_v[None, :]) / np.array([[0.020, 0.013, 0.024]])) ** 2, axis=1)),
        np.exp(-1.8 * np.sum(((vt - eye_r_v[None, :]) / np.array([[0.020, 0.013, 0.024]])) ** 2, axis=1)),
        np.exp(-1.8 * np.sum(((vt - mouth_v[None, :]) / np.array([[0.030, 0.016, 0.024]])) ** 2, axis=1)),
    ])
    el_damp = 1.0 - 0.68 * np.clip(d_el_v, 0.0, 1.0) * (1.0 - smooth_nose_w)
    self.freedom_weights = (
        np.clip(smooth_face_w + 0.75 * smooth_nose_w, 0.0, 1.75)
        * el_damp
        * is_skin.astype(np.float32)
    ).astype(np.float32)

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
            f"VGGT model ağırlıkları henüz indiriliyor ({mb:.0f} MB / ~4790 MB)."
            " Lütfen birkaç dakika sonra tekrar deneyin."
        )
      # Load without depth_head/track_head overhead (~1.5 GB VRAM saved on 8 GB GPUs)
      self._vggt = VGGT(
          enable_camera=True,
          enable_point=True,
          enable_depth=False,
          enable_track=False,
      )
      from safetensors.torch import load_file

      sd = load_file(str(local_weights), device="cpu")
      self._vggt.load_state_dict(sd, strict=False)
      self._vggt = self._vggt.to(self.device).eval()
    else:
      self._vggt = (
          VGGT.from_pretrained("facebook/VGGT-1B-Commercial")
          .to(self.device)
          .eval()
      )

  def _run_vggt(
      self, sq_rgb_list: List[np.ndarray]
  ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run VGGT forward pass under 8 GB VRAM safety budget and return CPU numpy arrays."""
    self.ensure_vggt_loaded()
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    # Convert list of (518, 518, 3) uint8 -> tensor (1, S, 3, 518, 518) in [0, 1]
    arr = np.stack(sq_rgb_list, axis=0).astype(np.float32) / 255.0
    imgs_t = torch.from_numpy(arr).permute(0, 3, 1, 2).unsqueeze(0).to(self.device)
    H, W = sq_rgb_list[0].shape[:2]

    with torch.inference_mode():
      with torch.amp.autocast(
          self.device, dtype=self.dtype, enabled=(self.device == "cuda")
      ):
        preds = self._vggt(imgs_t)

      pose_enc = preds["pose_enc"].float()
      extri, intri = pose_encoding_to_extri_intri(pose_enc, (H, W))
      world_pts = preds["world_points"].float()  # (1, S, H, W, 3)
      world_conf = preds["world_points_conf"].float()  # (1, S, H, W)

    extri_np = extri[0].cpu().numpy()  # (S, 3, 4)
    intri_np = intri[0].cpu().numpy()  # (S, 3, 3)
    pts_np = world_pts[0].cpu().numpy()  # (S, H, W, 3)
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
        1
        for idx in range(still_cutoff)
        if sq_analyses[idx].ok and sq_analyses[idx].landmarks_2d is not None
    )

    src_lm_pts = []
    dst_flame_idx = []
    lm_weights = []
    dense_face_pts = []

    nose_flame_ids = {3564, 3553, 3552, 3548, 1611, 2744, 3571}

    for s_idx, info in enumerate(sq_analyses):
      if not info.ok or info.landmarks_2d is None:
        continue
      lms = info.landmarks_2d  # normalized [0..1] on 518x518 square image
      is_video_frame = s_idx >= still_cutoff
      abs_yaw = abs(info.yaw_deg)

      # Prefer crisp still photos for 3D landmarks (avoid motion-blurred/blinking video frames)
      if abs_yaw < 55.0 and not (is_video_frame and still_ok >= 2):
        nose_view_boost = 1.85 if abs_yaw >= 22.0 else 1.35
        for mp_idx, fl_idx, wt in MP_TO_FLAME_LANDMARKS:
          px = int(np.clip(round(lms[mp_idx, 0] * (W - 1)), 1, W - 2))
          py = int(np.clip(round(lms[mp_idx, 1] * (H - 1)), 1, H - 2))
          patch_c = conf_np[s_idx, py - 1 : py + 2, px - 1 : px + 2]
          patch_p = pts_np[s_idx, py - 1 : py + 2, px - 1 : px + 2]
          ok_l = (patch_c > 0.85) & np.isfinite(patch_p).all(axis=-1)
          if np.any(ok_l):
            # Median of valid 3x3 VGGT points prevents single-pixel depth spikes from folding eyelids/lips
            p3 = np.median(patch_p[ok_l], axis=0)
            eff_wt = wt * (
                nose_view_boost if fl_idx in nose_flame_ids else 1.0
            )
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
        # Subsample deterministically to ~2600 pts per view for high-fidelity nose geometry
        step = max(1, len(valid) // 2600)
        dense_face_pts.append(valid[::step])

    if len(src_lm_pts) < 4:
      raise RuntimeError(
          "3D yüz hizalaması için yeterli güvenilir nokta çıkarılamadı."
      )

    src_lm = np.asarray(src_lm_pts, dtype=np.float64)
    dst_idx = np.asarray(dst_flame_idx, dtype=np.int64)
    w_lm = np.asarray(lm_weights, dtype=np.float64)
    dense = (
        np.vstack(dense_face_pts).astype(np.float64)
        if dense_face_pts
        else src_lm.copy()
    )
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
    u_src = np.array(
        [np.median(src_lm[dst_idx == idx], axis=0) for idx in unique_idx]
    )
    u_dst = v_tpl[unique_idx]
    s0, r0, t0 = umeyama_similarity(u_src, u_dst)

    def apply_sim(
        pts: np.ndarray, s: float, r: np.ndarray, t: np.ndarray
    ) -> np.ndarray:
      return s * (pts @ r.T) + t[None, :]

    lm_aligned = apply_sim(src_lm, s0, r0, t0)
    dense_aligned = apply_sim(dense_vggt, s0, r0, t0)

    # Keep only dense points within plausible head bounding radius of FLAME template
    dist_center = np.linalg.norm(
        dense_aligned - np.array([[0.0, -0.01, 0.02]]), axis=1
    )
    dense_aligned = dense_aligned[dist_center < 0.16]
    if len(dense_aligned) < 100:
      dense_aligned = lm_aligned.copy()

    # Move tensors to CUDA for sub-2-second optimization
    dev = self.device
    v_tpl_t = torch.tensor(v_tpl, dtype=torch.float32, device=dev)
    n_shape = min(64, int(self.flame["shape_dirs"].shape[2]))
    shapedirs_t = torch.tensor(
        self.flame["shape_dirs"][:, :, :n_shape], dtype=torch.float32, device=dev
    )
    n_expr = min(20, int(self.flame["expr_dirs"].shape[2]))
    exprdirs_t = torch.tensor(
        self.flame["expr_dirs"][:, :, :n_expr], dtype=torch.float32, device=dev
    )
    lm_obs_t = torch.tensor(lm_aligned, dtype=torch.float32, device=dev)
    lm_idx_t = torch.tensor(dst_idx, dtype=torch.long, device=dev)
    # Moderate boost on nasal bridge/tip landmarks without overwhelming eye/mouth balance
    is_nose_lm = v_tpl[dst_idx, 2] > 0.042
    w_lm_boosted = np.where(is_nose_lm, w_lm * 1.8, w_lm)
    lm_w_t = torch.tensor(
        w_lm_boosted, dtype=torch.float32, device=dev
    ).unsqueeze(-1)
    dense_t = torch.tensor(dense_aligned, dtype=torch.float32, device=dev)

    face_mask_t = torch.tensor(self.face_mask, dtype=torch.bool, device=dev)
    freedom = torch.tensor(
        self.freedom_weights, dtype=torch.float32, device=dev
    ).unsqueeze(-1)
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
      dists = torch.cdist(
          target_dense.unsqueeze(0), face_v.unsqueeze(0)
      ).squeeze(
          0
      )  # (M, F)
      min_d, _ = dists.min(dim=1)
      # Robust Huber-like clamp (ignore background outliers > 18 mm)
      loss_chamfer = torch.mean(torch.clamp(min_d, max=0.018) ** 2)

      loss_reg = 8e-4 * torch.mean(beta**2) + 2.5e-3 * torch.mean(expr**2)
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

    opt2 = torch.optim.Adam([offset], lr=0.0015)
    for _ in range(115):
      opt2.zero_grad()
      cur_verts = verts_stage1 + offset * freedom

      # Landmark fidelity
      loss_lm = torch.mean(lm_w_t * (cur_verts[lm_idx_t] - lm_final_t) ** 2)

      # Bilateral surface fit on face & nose
      face_v = cur_verts[face_mask_t]
      dists = torch.cdist(
          dense_final_t.unsqueeze(0), face_v.unsqueeze(0)
      ).squeeze(0)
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

      loss = (
          8.5 * loss_lm
          + 26.0 * loss_fit
          + 72.0 * loss_smooth
          + 0.9 * loss_mag
      )
      loss.backward()
      opt2.step()
      with torch.no_grad():
        offset.clamp_(-0.012, 0.012)

    with torch.no_grad():
      fitted_verts = (
          (verts_stage1 + offset * freedom).cpu().numpy().astype(np.float64)
      )

    del v_tpl_t, shapedirs_t, lm_obs_t, lm_idx_t, lm_w_t, dense_t, verts_stage1, offset
    if dev == "cuda":
      torch.cuda.empty_cache()

    return fitted_verts, s_final, r_final, t_final

  @staticmethod
  def _build_hair_and_head_mask_hd(
      bgr: np.ndarray,
      lms_hd: np.ndarray,
      skin_median_rgb: np.ndarray,
      ds: int = 4,
  ) -> Tuple[np.ndarray, np.ndarray]:
    """Build soft head+hair envelope in HD space while filtering out flat wall backgrounds."""
    oh, ow = bgr.shape[:2]
    dw, dh = max(16, (ow + ds - 1) // ds), max(16, (oh + ds - 1) // ds)
    fw = max(20, int(lms_hd[:, 0].max() - lms_hd[:, 0].min()))
    fh = max(20, int(lms_hd[:, 1].max() - lms_hd[:, 1].min()))

    hull = cv2.convexHull(lms_hd)
    hull_ds = np.round(hull / ds).astype(np.int32)

    # Core face polygon (always trusted skin/features)
    face_core_ds = np.zeros((dh, dw), dtype=np.uint8)
    cv2.fillConvexPoly(face_core_ds, hull_ds, 255)
    core_up = hull_ds.copy()
    core_up[:, :, 1] = np.maximum(0, core_up[:, :, 1] - max(2, int((fh * 0.06) / ds)))
    cv2.fillConvexPoly(face_core_ds, core_up, 255)

    # Expanded crown + temple envelope to capture real hair above forehead and on sides
    cx_ds = float(lms_hd[:, 0].mean()) / ds
    cy_ds = float(lms_hd[:, 1].mean()) / ds
    crown_shift_ds = max(4, int((fh * 0.42) / ds))

    hull_crown = hull_ds.copy().astype(np.float32)
    upper_mask = hull_crown[:, 0, 1] < cy_ds
    hull_crown[:, 0, 0] = cx_ds + (hull_crown[:, 0, 0] - cx_ds) * np.where(
        upper_mask, 1.18, 1.04
    )
    hull_crown[upper_mask, 0, 1] = np.maximum(
        0.0, hull_crown[upper_mask, 0, 1] - crown_shift_ds
    )
    hull_crown_i = np.round(hull_crown).astype(np.int32)

    hull_temples = hull_ds.copy().astype(np.float32)
    hull_temples[:, 0, 0] = cx_ds + (hull_temples[:, 0, 0] - cx_ds) * 1.32
    hull_temples[:, 0, 1] = np.maximum(
        0.0, hull_temples[:, 0, 1] - max(3, int((fh * 0.22) / ds))
    )
    hull_temples_i = np.round(hull_temples).astype(np.int32)

    head_env_ds = face_core_ds.copy()
    cv2.fillConvexPoly(head_env_ds, hull_crown_i, 255)
    cv2.fillConvexPoly(head_env_ds, hull_temples_i, 255)

    # Downsample image to classify hair vs background wall in the outer crown/temple ring
    small_bgr = cv2.resize(bgr, (dw, dh), interpolation=cv2.INTER_AREA)
    small_rgb = small_bgr[:, :, ::-1].astype(np.float32)
    gray = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx * gx + gy * gy)

    # Sample background wall colors from outer image border strips outside head envelope
    border_mask = np.zeros((dh, dw), dtype=bool)
    bx = max(2, dw // 12)
    by = max(2, dh // 12)
    border_mask[:by, :] = True
    border_mask[:, :bx] = True
    border_mask[:, -bx:] = True
    border_mask &= head_env_ds == 0

    hair_ring = (head_env_ds > 0) & (face_core_ds == 0)
    keep_hair = np.zeros((dh, dw), dtype=np.float32)
    if np.any(hair_ring):
      if int(np.sum(border_mask)) >= 20:
        bg_samples = small_rgb[border_mask]
        step_bg = max(1, len(bg_samples) // 120)
        bg_ref = bg_samples[::step_bg]
        ring_rgb = small_rgb[hair_ring]
        diff_bg = np.linalg.norm(
            ring_rgb[:, None, :] - bg_ref[None, :, :], axis=2
        )
        min_bg_dist = diff_bg.min(axis=1)
        ring_grad = grad_mag[hair_ring]

        is_hair_px = (min_bg_dist > 28.0) | (
            (min_bg_dist > 16.0) & (ring_grad > 14.0)
        )
        lum_ring = ring_rgb.mean(axis=1)
        is_hair_px &= lum_ring < 238.0
        keep_hair[hair_ring] = is_hair_px.astype(np.float32)
      else:
        ring_rgb = small_rgb[hair_ring]
        lum_ring = ring_rgb.mean(axis=1)
        skin_lum = float(skin_median_rgb.mean())
        ring_grad = grad_mag[hair_ring]
        is_hair_px = (lum_ring < skin_lum * 0.92) | (ring_grad > 12.0)
        keep_hair[hair_ring] = is_hair_px.astype(np.float32)

      keep_u8 = (keep_hair * 255).astype(np.uint8)
      keep_u8 = cv2.morphologyEx(
          keep_u8, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)
      )
      keep_u8 = cv2.morphologyEx(
          keep_u8, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
      )
      keep_hair = cv2.GaussianBlur(keep_u8.astype(np.float32) / 255.0, (7, 7), 0)

    # Erode core face polygon by a few pixels to eliminate white wall / collar background leaks
    face_core_eroded = cv2.erode(face_core_ds, np.ones((5, 5), np.uint8))
    if not np.any(face_core_eroded > 0):
      face_core_eroded = face_core_ds

    # Reject neutral bright white/gray wall pixels inside neck/jaw silhouette edges
    core_rgb = small_rgb
    lum_all = core_rgb.mean(axis=2)
    sat_all = core_rgb.max(axis=2) - core_rgb.min(axis=2)
    skin_lum = float(skin_median_rgb.mean())
    white_wall_leak = (lum_all > min(242.0, skin_lum + 42.0)) & (sat_all < 22.0)

    # Combine eroded core face mask with validated hair envelope
    dist_core = cv2.distanceTransform(face_core_eroded, cv2.DIST_L2, 5)
    feather_px = max(22.0, min(fw, fh) * 0.22 / ds)
    core_w = np.clip(dist_core / feather_px, 0.0, 1.0)
    core_w = core_w * core_w * (3.0 - 2.0 * core_w)

    combined_w = np.clip(np.maximum(core_w, keep_hair * 0.92), 0.0, 1.0)
    combined_w[white_wall_leak] = 0.0
    valid_head_mask = ((face_core_eroded > 0) | (keep_hair > 0.15)) & (~white_wall_leak)
    return combined_w, valid_head_mask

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
      slot_names: Optional[List[str]] = None,
  ) -> Image.Image:
    """Rasterize UV triangles and blend HD input photos by surface visibility angle."""
    v0 = verts_m[faces[:, 0]]
    v1 = verts_m[faces[:, 1]]
    v2 = verts_m[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(verts_m, dtype=np.float64)
    np.add.at(vn, faces[:, 0], fn)
    np.add.at(vn, faces[:, 1], fn)
    np.add.at(vn, faces[:, 2], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-8)

    tri_id_map = np.full((tex_size, tex_size), -1, dtype=np.int32)

    uv_px = uvs * (tex_size - 1)
    # Sort back-to-front (+Z) so rear-head triangles (z=-0.13) never overwrite right-cheek UV
    tri_centers = verts_m[faces].mean(axis=1)
    for fi in np.argsort(tri_centers[:, 2]):
      tri = faces[int(fi)]
      p_uv = uv_px[tri].astype(np.int32)
      if (uvs[tri, 0].max() - uvs[tri, 0].min()) > 0.45:
        continue
      cv2.fillConvexPoly(tri_id_map, p_uv, int(fi))

    ys, xs = np.where(tri_id_map >= 0)
    f_ids = tri_id_map[ys, xs]
    tris_hit = faces[f_ids]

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

    pts_vggt_world = ((pts_uv - t_align[None, :]) @ r_align) / s_align
    verts_vggt_world = ((verts_m - t_align[None, :]) @ r_align) / s_align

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

    accum_low_rgb = np.zeros((len(pts_uv), 3), dtype=np.float64)
    accum_low_w = np.zeros((len(pts_uv),), dtype=np.float64)
    best_high_w = np.zeros((len(pts_uv),), dtype=np.float64)
    best_high_rgb = np.zeros((len(pts_uv), 3), dtype=np.float64)
    best_feat_w = np.zeros((len(pts_uv),), dtype=np.float64)
    best_feat_rgb = np.zeros((len(pts_uv), 3), dtype=np.float64)

    eye_l_ctr = 0.5 * (verts_m[1033] + verts_m[2119]) + np.array(
        [0.0, 0.005, 0.0]
    )
    eye_r_ctr = 0.5 * (verts_m[2382] + verts_m[3146]) + np.array(
        [0.0, 0.005, 0.0]
    )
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
        (pts_uv - nostril_ctr[None, :]) / np.array([[0.023, 0.015, 0.024]]),
        axis=1,
    )
    d_mouth = np.linalg.norm(
        (pts_uv - mouth_ctr[None, :]) / np.array([[0.033, 0.018, 0.028]]),
        axis=1,
    )
    el_smooth = np.maximum.reduce([
        np.exp(-1.5 * (d_eye_l**2)),
        np.exp(-1.5 * (d_eye_r**2)),
        np.exp(-1.5 * (d_nostril**2)),
        np.exp(-1.5 * (d_mouth**2)),
    ])

    upper_crown = np.clip((pts_uv[:, 1] - 0.010) / 0.030, 0.0, 1.0)
    z_front_w = np.maximum(
        np.clip((pts_uv[:, 2] + 0.068) / 0.036, 0.0, 1.0), upper_crown
    )
    collar_w = np.clip((pts_uv[:, 1] + 0.095) / 0.028, 0.0, 1.0) * z_front_w

    is_bottom_view_flags: List[bool] = []
    for i in range(len(orig_bgr_list)):
      by_slot = (
          slot_names is not None
          and i < len(slot_names)
          and slot_names[i] == "bottom"
      )
      is_bottom_view_flags.append(bool(by_slot))
    has_bottom_view = any(is_bottom_view_flags)

    still_cutoff = (
        len(orig_bgr_list) if num_still_views is None else num_still_views
    )
    cam_order = sorted(
        range(len(orig_bgr_list)),
        key=lambda i: (
            0
            if (
                sq_analyses[i].ok
                and sq_analyses[i].landmarks_2d is not None
                and not is_bottom_view_flags[i]
            )
            else (1 if is_bottom_view_flags[i] else 2),
            0 if i < still_cutoff else 1,
            abs(sq_analyses[i].yaw_deg) if sq_analyses[i].ok else 999.0,
        ),
    )

    ref_rgb_full: Optional[np.ndarray] = None
    ref_valid_mask: Optional[np.ndarray] = None
    ref_is_frontal = False
    ref_skin_median = np.array([210.0, 168.0, 142.0], dtype=np.float32)
    is_eyeball_tri = np.any(tris_hit >= 3931, axis=1)

    rigid_mp_to_flame: List[Tuple[int, int]] = list(RIGID_BASE_LANDMARKS)
    front_skin_v_idx = np.where(
        (np.arange(len(verts_m)) < 3931) & (vn[:, 2] > 0.12)
    )[0]

    for idx_cam in cam_order:
      bgr = orig_bgr_list[idx_cam]
      meta = sq_metas[idx_cam]
      info = sq_analyses[idx_cam]
      is_bottom = is_bottom_view_flags[idx_cam]
      has_lms = bool(info.ok and info.landmarks_2d is not None)

      is_profile_no_lms = (not has_lms) and (not is_bottom)
      # Allow VGGT-aligned ±90° profile photos even when MediaPipe fails on single-eye views

      oh, ow = bgr.shape[:2]
      lms_hd_float: Optional[np.ndarray] = None
      if has_lms and info.landmarks_2d is not None:
        lms_sq = info.landmarks_2d * meta["size"]
        lms_hd_float = np.stack(
            [
                lms_sq[:, 0] / meta["scale"] - meta["left"],
                lms_sq[:, 1] / meta["scale"] - meta["top"],
            ],
            axis=1,
        )

      use_flame_pnp = False
      R_fl = np.eye(3, dtype=np.float64)
      t_fl = np.zeros(3, dtype=np.float64)
      K_hd = np.eye(3, dtype=np.float64)

      if (
          has_lms
          and lms_hd_float is not None
          and info.landmarks_2d is not None
          and not is_bottom
          and abs(info.yaw_deg) < 64.0
      ):
        try:
          pnp_obj_fl = []
          pnp_img_hd = []
          for mp_i, fl_i in rigid_mp_to_flame:
            u_n, v_n = float(info.landmarks_2d[mp_i, 0]), float(
                info.landmarks_2d[mp_i, 1]
            )
            if 0.02 < u_n < 0.98 and 0.02 < v_n < 0.98:
              pnp_obj_fl.append(verts_m[fl_i])
              pnp_img_hd.append(lms_hd_float[mp_i])
          if len(pnp_obj_fl) >= 8:
            obj_arr = np.asarray(pnp_obj_fl, dtype=np.float64)
            img_arr = np.asarray(pnp_img_hd, dtype=np.float64)
            f_hd = 1.2 * float(max(oh, ow))
            K_hd = np.array(
                [
                    [f_hd, 0.0, ow * 0.5],
                    [0.0, f_hd, oh * 0.5],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
            ok_pnp, rvec_fl, tvec_fl = cv2.solvePnP(
                obj_arr, img_arr, K_hd, None, flags=cv2.SOLVEPNP_SQPNP
            )
            if ok_pnp:
              rvec_fl, tvec_fl = cv2.solvePnPRefineLM(
                  obj_arr, img_arr, K_hd, None, rvec_fl, tvec_fl
              )
              proj_fl, _ = cv2.projectPoints(
                  obj_arr, rvec_fl, tvec_fl, K_hd, None
              )
              err_hd = float(
                  np.sqrt(
                      np.mean(
                          np.sum(
                              (proj_fl.reshape(-1, 2) - img_arr) ** 2, axis=1
                          )
                      )
                  )
              )
              if err_hd <= max(18.0, min(ow, oh) * 0.025) and float(
                  tvec_fl[2, 0]
              ) > 0.12:
                R_fl, _ = cv2.Rodrigues(rvec_fl)
                t_fl = tvec_fl.reshape(3)
                if np.all(np.isfinite(R_fl)) and np.all(np.isfinite(t_fl)):
                  use_flame_pnp = True
        except Exception:
          use_flame_pnp = False

      if use_flame_pnp:
        cam_center_flame = -R_fl.T @ t_fl
        view_dirs = cam_center_flame[None, :] - pts_uv
        view_dirs /= np.maximum(
            np.linalg.norm(view_dirs, axis=1, keepdims=True), 1e-8
        )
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
        vu = np.clip(
            np.round((vu_hd + meta["left"]) * meta["scale"]).astype(np.int32),
            0,
            517,
        )
        vv = np.clip(
            np.round((vv_hd + meta["top"]) * meta["scale"]).astype(np.int32),
            0,
            517,
        )
      else:
        ext = extri_vggt[idx_cam]
        K = intri_vggt[idx_cam]
        R_cam = ext[:3, :3].astype(np.float64)
        t_cam = ext[:3, 3].astype(np.float64)

        cam_center_vggt = -R_cam.T @ t_cam
        cam_center_flame = s_align * (r_align @ cam_center_vggt) + t_align

        view_dirs = cam_center_flame[None, :] - pts_uv
        view_dirs /= np.maximum(
            np.linalg.norm(view_dirs, axis=1, keepdims=True), 1e-8
        )
        cos_theta = np.sum(nrms_uv * view_dirs, axis=1)

        p_cam = (pts_vggt_world @ R_cam.T) + t_cam[None, :]
        z_cam = p_cam[:, 2]
        proj = p_cam @ K.T
        u_sq = proj[:, 0] / np.maximum(z_cam, 1e-6)
        v_sq = proj[:, 1] / np.maximum(z_cam, 1e-6)

        u_hd = u_sq / meta["scale"] - meta["left"]
        v_hd = v_sq / meta["scale"] - meta["top"]

        vc = (occ_pts_vggt @ R_cam.T) + t_cam[None, :]
        vp = vc @ K.T
        vu = np.clip(
            np.round(vp[:, 0] / np.maximum(vc[:, 2], 1e-6)).astype(np.int32),
            0,
            517,
        )
        vv = np.clip(
            np.round(vp[:, 1] / np.maximum(vc[:, 2], 1e-6)).astype(np.int32),
            0,
            517,
        )

      if has_lms and lms_hd_float is not None and not is_bottom:
        lms_hd = lms_hd_float.astype(np.int32)
        ds = 4
        dw, dh = max(16, (ow + ds - 1) // ds), max(16, (oh + ds - 1) // ds)
        hull_weight_ds, valid_head_ds = self._build_hair_and_head_mask_hd(
            bgr, lms_hd, ref_skin_median, ds=ds
        )
        iu_ds = np.clip(np.round(u_hd / ds).astype(np.int32), 0, dw - 1)
        iv_ds = np.clip(np.round(v_hd / ds).astype(np.int32), 0, dh - 1)
        hull_w = hull_weight_ds[iv_ds, iu_ds]
        inside_face_hull = valid_head_ds[iv_ds, iu_ds] & (hull_w > 0.02)
      elif is_profile_no_lms:
        # Lateral/temple/ear skin only (never touch eyes/nose/mouth center) via VGGT camera pose
        lateral_zone = (np.abs(pts_uv[:, 0]) > 0.028) & (el_smooth < 0.08)
        hull_w = np.clip((np.abs(pts_uv[:, 0]) - 0.028) / 0.025, 0.0, 1.0)
        inside_face_hull = lateral_zone & (cos_theta > 0.32)
      else:
        nostril_zone = (
            (d_nostril < 1.25)
            & (pts_uv[:, 2] > 0.022)
            & (nrms_uv[:, 1] < 0.05)
            & (cos_theta >= 0.40)
        )
        hull_w = np.clip((1.25 - d_nostril) / 0.60, 0.0, 1.0)
        hull_w = hull_w * hull_w * (3.0 - 2.0 * hull_w)
        inside_face_hull = nostril_zone & (hull_w > 0.02)

      above_collar = (pts_uv[:, 1] > -0.095) & (pts_uv[:, 2] > -0.068)

      depth_grid = np.full((518, 518), np.inf, dtype=np.float32)
      np.minimum.at(depth_grid, (vv, vu), vc[:, 2].astype(np.float32))
      raw_fin_pct = float(np.mean(np.isfinite(depth_grid))) * 100.0
      depth_min = cv2.erode(depth_grid, np.ones((7, 7), np.uint8))
      min_fin_pct = float(np.mean(np.isfinite(depth_min))) * 100.0
      print(f"[reconstructor] cam={idx_cam} is_bottom={is_bottom} depth_grid_finite={raw_fin_pct:.2f}% -> eroded7x7={min_fin_pct:.2f}%")

      iu_sq = np.clip(np.round(u_sq).astype(np.int32), 0, 517)
      iv_sq = np.clip(np.round(v_sq).astype(np.int32), 0, 517)
      d_val = depth_min[iv_sq, iu_sq]
      occ_w = np.where(
          np.isfinite(d_val),
          np.clip((d_val + 0.0075 - z_cam) / 0.005, 0.0, 1.0),
          0.0,
      )
      not_occluded = occ_w > 0.02

      is_frontal = (not is_bottom) and has_lms and (abs(info.yaw_deg) < 16.0)
      # Strict grazing-angle rejection (n·v >= 0.25) across skin to prevent nostril/eyelid smear
      cos_min = 0.25
      in_bounds = (
          (z_cam > 0.05)
          & (u_hd >= 1.0)
          & (u_hd < ow - 2.0)
          & (v_hd >= 1.0)
          & (v_hd < oh - 2.0)
      )
      face_valid = (
          (cos_theta >= cos_min)
          & in_bounds
          & inside_face_hull
          & above_collar
          & not_occluded
          & (~is_eyeball_tri)
      )
      eyeball_valid = (
          is_eyeball_tri
          & is_frontal
          & (idx_cam < still_cutoff)
          & (cos_theta >= 0.12)
          & in_bounds
      )
      valid = face_valid | eyeball_valid
      if not np.any(valid):
        continue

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

      # Reject bright neutral white/gray background/collar leaks on lower neck & jawline
      neck_zone_v = pts_uv[valid, 1] < -0.032
      if np.any(neck_zone_v):
        lum_v = sampled_rgb.mean(axis=1)
        sat_v = sampled_rgb.max(axis=1) - sampled_rgb.min(axis=1)
        ref_lum = float(ref_skin_median.mean())
        leak_v = neck_zone_v & (lum_v > min(238.0, ref_lum + 38.0)) & (sat_v < 24.0)
        if np.any(leak_v):
          valid_idx = np.where(valid)[0]
          valid[valid_idx[leak_v]] = False
          if not np.any(valid):
            continue
          sampled_rgb = sampled_rgb[~leak_v]

      is_primary_ref = False
      if ref_rgb_full is None and not is_bottom:
        ref_rgb_full = np.zeros((len(pts_uv), 3), dtype=np.float64)
        ref_rgb_full[valid] = sampled_rgb
        ref_valid_mask = valid.copy()
        ref_is_frontal = abs(info.yaw_deg) < 18.0
        is_primary_ref = True
        skin_ref_pts = valid & (pts_uv[:, 2] > 0.025) & (el_smooth < 0.25)
        if int(np.sum(skin_ref_pts)) > 100:
          ref_skin_median = np.median(
              ref_rgb_full[skin_ref_pts], axis=0
          ).astype(np.float32)
      elif ref_valid_mask is not None and ref_rgb_full is not None:
        overlap = valid & ref_valid_mask & (pts_uv[:, 2] > 0.015)
        if int(np.sum(overlap)) >= 120:
          cam_full = np.zeros((len(pts_uv), 3), dtype=np.float64)
          cam_full[valid] = sampled_rgb
          ref_med = np.median(ref_rgb_full[overlap], axis=0)
          cam_med = np.median(cam_full[overlap], axis=0)
          gain = np.clip(ref_med / np.maximum(cam_med, 15.0), 0.72, 1.42)
          sampled_rgb = np.clip(sampled_rgb * gain[None, :], 0.0, 255.0)

      # Sharpness weight from input frame
      sharp_w = float(np.clip(info.blur_score / 90.0, 0.55, 1.35))
      frontal_boost = 3.0 if is_primary_ref else (1.5 if is_frontal else 1.0)
      video_factor = 0.65 if idx_cam >= still_cutoff else 1.0
      eff_cos = np.maximum(cos_theta[valid], 0.0)
      w = (
          (eff_cos**3.0)
          * frontal_boost
          * video_factor
          * sharp_w
          * hull_w[valid]
          * collar_w[valid]
          * occ_w[valid]
      )

      if is_bottom:
        nostril_boost = 1.0 + 1.2 * np.exp(-1.8 * (d_nostril[valid] ** 2))
        eye_mouth_block = 1.0 - np.maximum.reduce([
            np.exp(-1.5 * (d_eye_l[valid] ** 2)),
            np.exp(-1.5 * (d_eye_r[valid] ** 2)),
            np.exp(-1.5 * (d_mouth[valid] ** 2)),
        ])
        w *= nostril_boost * np.clip(eye_mouth_block, 0.0, 1.0)
        # Zero bottom-camera weight on lower chin/neck (y < -0.040) so occluded face never projects there
        w[pts_uv[valid, 1] < -0.040] = 0.0

      neck_sub = pts_uv[valid, 1] < -0.045
      if np.any(neck_sub):
        w_tot = float(np.sum(w)) + 1e-8
        w_neck = float(np.sum(w[neck_sub]))
        print(f"[reconstructor] cam={idx_cam} is_bottom={is_bottom} neck_w={w_neck:.2f} ({w_neck/w_tot*100:.1f}% of cam w)")
      else:
        if has_bottom_view:
          nostril_damp = 1.0 - 0.50 * np.exp(-2.0 * (d_nostril[valid] ** 2))
          w *= np.clip(nostril_damp, 0.50, 1.0)
        if (not is_primary_ref) and ref_is_frontal and (ref_valid_mask is not None):
          w *= (
              1.0
              - 0.99
              * el_smooth[valid]
              * ref_valid_mask[valid].astype(np.float64)
          )
      # Eye/eyelid region (exclude eyebrows above eye_ctr[1]+0.008) uses frontal view (|yaw|<16, n·v>=0.48)
      eye_zone_v = (
          ((d_eye_l[valid] < 0.58) & (pts_uv[valid, 1] < eye_l_ctr[1] + 0.008))
          | ((d_eye_r[valid] < 0.58) & (pts_uv[valid, 1] < eye_r_ctr[1] + 0.008))
          | is_eyeball_tri[valid]
      )
      if np.any(eye_zone_v):
        if not is_frontal:
          w[eye_zone_v] = 0.0
        else:
          w[eye_zone_v & (cos_theta[valid] < 0.48)] = 0.0

      # Accumulate low-frequency color/exposure blend + track single-best-view for detail & eyes/brows/lips
      accum_low_rgb[valid] += sampled_rgb * w[:, None]
      accum_low_w[valid] += w
      better_high = valid.copy()
      better_high[valid] = w > best_high_w[valid]
      if np.any(better_high):
        best_high_w[better_high] = w[better_high[valid]]
        best_high_rgb[better_high] = sampled_rgb[better_high[valid]]
      better_feat = valid.copy()
      better_feat[valid] = w > best_feat_w[valid]
      if np.any(better_feat):
        best_feat_w[better_feat] = w[better_feat[valid]]
        best_feat_rgb[better_feat] = sampled_rgb[better_feat[valid]]

    # Multi-band (4-level Laplacian pyramid) blend: smooth multi-scale tone + crisp best-view detail
    k_s = max(1, int(round(tex_size / 1024.0)))
    k_odd = lambda n: (n * k_s) | 1
    tex_avg = np.zeros((tex_size, tex_size, 3), dtype=np.float32)
    tex_best = np.zeros((tex_size, tex_size, 3), dtype=np.float32)
    hit = accum_low_w > 1e-6
    tex_avg[ys[hit], xs[hit]] = np.clip(
        accum_low_rgb[hit] / accum_low_w[hit, None], 0, 255
    ).astype(np.float32)
    tex_best[ys[hit], xs[hit]] = np.clip(best_high_rgb[hit], 0, 255).astype(np.float32)

    detail_w = np.full((tex_size, tex_size, 1), 0.85, dtype=np.float32)
    neck_fade = np.clip((pts_uv[:, 1] + 0.040) / 0.025, 0.0, 1.0).astype(np.float32)
    nostril_fade = (1.0 - 0.70 * np.exp(-2.0 * (d_nostril ** 2))).astype(np.float32)
    detail_w[ys, xs, 0] = 0.85 * neck_fade * nostril_fade
    neck_smooth_w = np.zeros((tex_size, tex_size, 1), dtype=np.float32)
    neck_smooth_w[ys, xs, 0] = (1.0 - neck_fade)

    gp_avg, gp_best, gp_dw = [tex_avg], [tex_best], [detail_w]
    for _ in range(4):
      gp_avg.append(cv2.pyrDown(gp_avg[-1]))
      gp_best.append(cv2.pyrDown(gp_best[-1]))
      dw_dn = cv2.pyrDown(gp_dw[-1][:, :, 0])[:, :, None]
      gp_dw.append(dw_dn)

    tex_pyr = gp_avg[-1]
    band_weights = (0.35, 0.55, 0.75, 1.0)
    for lvl in range(3, -1, -1):
      up_avg = cv2.pyrUp(gp_avg[lvl + 1], dstsize=(gp_avg[lvl].shape[1], gp_avg[lvl].shape[0]))
      up_best = cv2.pyrUp(gp_best[lvl + 1], dstsize=(gp_best[lvl].shape[1], gp_best[lvl].shape[0]))
      up_pyr = cv2.pyrUp(tex_pyr, dstsize=(gp_avg[lvl].shape[1], gp_avg[lvl].shape[0]))
      lap_avg = gp_avg[lvl] - up_avg
      lap_best = gp_best[lvl] - up_best
      alpha_b = gp_dw[lvl] * band_weights[lvl]
      tex_pyr = up_pyr + lap_avg * (1.0 - alpha_b) + lap_best * alpha_b

    low_neck = cv2.GaussianBlur(tex_avg, (k_odd(65), k_odd(65)), 0)
    tex_lap = np.clip(tex_pyr * (1.0 - neck_smooth_w) + low_neck * neck_smooth_w, 0, 255)

    # Single-best-view lock on eyes, eyebrows & lips with scaled feather; lock eyeball 100% to tex_best
    feat_lock = np.zeros((tex_size, tex_size, 1), dtype=np.float32)
    feat_lock[ys[hit], xs[hit], 0] = np.clip((el_smooth[hit] - 0.20) / 0.25, 0.0, 1.0).astype(np.float32)
    feat_lock[:, :, 0] = cv2.GaussianBlur(feat_lock[:, :, 0], (k_odd(15), k_odd(15)), 0)
    feat_lock[ys[is_eyeball_tri & hit], xs[is_eyeball_tri & hit], 0] = 1.0
    tex = np.clip(
        tex_best * feat_lock + tex_lap * (1.0 - feat_lock), 0, 255
    ).astype(np.uint8)

    # Soft highlight roll-off on skin (compress >185 so nose bridge doesn't blow out under 3D lights)
    tex_f = tex.astype(np.float32)
    over = np.maximum(tex_f - 185.0, 0.0)
    tex = np.clip(tex_f - over * 0.42, 0, 255).astype(np.uint8)

    center_mask = (
        hit
        & (xs > int(tex_size * 0.35))
        & (xs < int(tex_size * 0.65))
        & (ys > int(tex_size * 0.30))
        & (ys < int(tex_size * 0.70))
    )
    if np.any(center_mask):
      skin_median = np.median(
          tex[ys[center_mask], xs[center_mask]], axis=0
      ).astype(np.uint8)
    else:
      skin_median = np.array([210, 168, 142], dtype=np.uint8)

    # Exact FLAME nostril-cap vertex IDs (extracted from template, 100% symmetric L/R)
    nostril_cap_ids = np.array([
        485, 486, 487, 488, 758, 759, 766, 767, 1808, 3807, 3808,
        1627, 1628, 1629, 1630, 2232, 2233, 2240, 2241, 2911, 3585, 3586,
    ], dtype=np.int64)
    cand_v = np.zeros(len(verts_m), dtype=np.float32)
    cand_v[nostril_cap_ids] = 1.0
    cav_score = (
        bw0 * cand_v[tris_hit[:, 0]]
        + bw1 * cand_v[tris_hit[:, 1]]
        + bw2 * cand_v[tris_hit[:, 2]]
    )
    xc = float(nostril_ctr[0])
    nostril_cav_raw = (cav_score > 0.25) & (np.abs(pts_uv[:, 0] - xc) > 0.003)
    if np.any(nostril_cav_raw):
      cav_mask = np.zeros((tex_size, tex_size), dtype=np.uint8)
      cav_mask[ys[nostril_cav_raw], xs[nostril_cav_raw]] = 255
      cav_mask = cv2.bitwise_or(cav_mask, cv2.flip(cav_mask, 1))
      cav_mask = cv2.morphologyEx(cav_mask, cv2.MORPH_CLOSE, np.ones((k_odd(5), k_odd(5)), np.uint8))
      cav_feather = (cv2.GaussianBlur(cav_mask.astype(np.float32) / 255.0, (k_odd(5), k_odd(5)), 0))[:, :, None]
      cav_tone = (skin_median.astype(np.float32) * 0.26)[None, None, :]
      tex = np.clip(tex.astype(np.float32) * (1.0 - cav_feather) + cav_tone * cav_feather, 0, 255).astype(np.uint8)

    # Eyeball sclera cleanup: auto-lock true iris center, smooth radial sclera blend,
    # and adaptive skin-bleed removal with 3D eyelid/corner ambient occlusion.
    eb_verts_l = verts_m[3931:][verts_m[3931:, 0] > 0]
    eb_verts_r = verts_m[3931:][verts_m[3931:, 0] < 0]

    # Neutral, photo-matched sclera base (not flat bright white)
    skin_lum = float(np.mean(skin_median))
    scl_base = float(np.clip(skin_lum * 1.04, 132.0, 172.0))
    sclera_nat = np.array([scl_base * 1.00, scl_base * 0.995, scl_base * 0.99], dtype=np.float32)

    # Unhit eyeball pixels (behind eyelids): shaded socket tone
    eye_unhit = is_eyeball_tri & (~hit)
    if np.any(eye_unhit):
      tex[ys[eye_unhit], xs[eye_unhit]] = (sclera_nat * 0.62).astype(np.uint8)

    eye_hit = is_eyeball_tri & hit
    if np.any(eye_hit):
      epx = tex[ys[eye_hit], xs[eye_hit]].astype(np.float32)
      e_pts = pts_uv[eye_hit]
      for eb_v, side_cond in ((eb_verts_l, e_pts[:, 0] > 0), (eb_verts_r, e_pts[:, 0] < 0)):
        if len(eb_v) < 10 or not np.any(side_cond):
          continue
        pts_s = e_pts[side_cond]
        epx_s = epx[side_cond]

        ctr_eb = eb_v.mean(axis=0)
        r_eb = max(float(np.median(np.linalg.norm(eb_v - ctr_eb[None, :], axis=1))), 1e-4)
        pole_eb = eb_v[int(np.argmax(eb_v[:, 2]))]
        fwd_eb = (pole_eb - ctr_eb) / max(float(np.linalg.norm(pole_eb - ctr_eb)), 1e-8)

        dirs = pts_s - ctr_eb[None, :]
        dirs = dirs / np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-8)
        ang_pole = np.degrees(np.arccos(np.clip(np.sum(dirs * fwd_eb[None, :], axis=1), -1.0, 1.0)))
        dy = (pts_s[:, 1] - ctr_eb[1]) / r_eb
        lum = 0.299 * epx_s[:, 0] + 0.587 * epx_s[:, 1] + 0.114 * epx_s[:, 2]

        # 1) Auto-locate true iris center from darkest central pixels (clamped <=10 deg from pole)
        iris_dir = fwd_eb
        cand = (ang_pole < 24.0) & (dy > -0.32) & (dy < 0.30)
        if np.sum(cand) > 20:
          c_lum = lum[cand]
          p25 = float(np.percentile(c_lum, 25))
          dw = np.clip((p25 + 8.0) - c_lum, 0.0, None)
          if float(dw.sum()) > 1e-6:
            est = (dirs[cand] * dw[:, None]).sum(axis=0)
            est = est / max(float(np.linalg.norm(est)), 1e-8)
            shift_deg = float(np.degrees(np.arccos(np.clip(np.dot(est, fwd_eb), -1.0, 1.0))))
            if shift_deg > 10.0:
              t = 10.0 / shift_deg
              est = fwd_eb * (1.0 - t) + est * t
              est = est / max(float(np.linalg.norm(est)), 1e-8)
            iris_dir = est

        ang_iris = np.degrees(np.arccos(np.clip(np.sum(dirs * iris_dir[None, :], axis=1), -1.0, 1.0)))

        # 2) Smooth sclera transition outside true iris (23..31 deg)
        scl_w = np.clip((ang_iris - 23.0) / 8.0, 0.0, 1.0)
        scl_w = scl_w * scl_w * (3.0 - 2.0 * scl_w)

        # 3) Adaptive warm/pink lower-lid bleed cleanup outside central iris core (>17 deg)
        core_mask = ang_iris < 18.0
        iris_lum = float(np.median(lum[core_mask])) if np.any(core_mask) else 55.0
        out_core = np.clip((ang_iris - 17.0) / 5.0, 0.0, 1.0)
        lum_w = np.clip((lum - (iris_lum + 22.0)) / 24.0, 0.0, 1.0)
        rb_w = np.clip(((epx_s[:, 0] - epx_s[:, 2]) - 8.0) / 12.0, 0.0, 1.0)
        pink_w = out_core * lum_w * rb_w
        pink_w = pink_w * pink_w * (3.0 - 2.0 * pink_w)

        blend_w = np.maximum(scl_w, pink_w)[:, None]

        # 4) Natural 3D shading on upper lid, lower lid, and eye corners
        top_sh = np.clip((dy - 0.16) / 0.38, 0.0, 1.0)
        bot_sh = np.clip((-0.14 - dy) / 0.38, 0.0, 1.0)
        side_sh = np.clip((ang_pole - 28.0) / 26.0, 0.0, 1.0)
        lid_ao = np.clip(1.0 - 0.42 * top_sh - 0.25 * bot_sh - 0.22 * side_sh, 0.42, 1.0)[:, None]
        scl_target = sclera_nat[None, :] * lid_ao

        epx[side_cond] = epx_s * (1.0 - blend_w) + scl_target * blend_w
      tex[ys[eye_hit], xs[eye_hit]] = np.clip(epx, 0, 255).astype(np.uint8)

    tex_mask = np.zeros((tex_size, tex_size), dtype=np.uint8)
    tex_mask[ys[hit], xs[hit]] = 255

    eye_uv_mask = np.zeros((tex_size, tex_size), dtype=np.uint8)
    lips_uv_mask = np.zeros((tex_size, tex_size), dtype=np.uint8)
    masks_pkl = (
        self.flame_pkl_path.parent / "FLAME_masks.pkl"
        if hasattr(self, "flame_pkl_path")
        else None
    )
    is_eye_px = (
        np.any(tris_hit >= 3931, axis=1) | (d_eye_l < 0.72) | (d_eye_r < 0.72)
    )
    is_lip_px = d_mouth < 0.85
    if masks_pkl is not None and masks_pkl.exists():
      try:
        import pickle

        with open(masks_pkl, "rb") as mf:
          fmasks = pickle.load(mf, encoding="latin1")
        eye_idx_set = np.asarray(fmasks.get("eye_region", []), dtype=np.int64)
        lip_idx_set = np.asarray(fmasks.get("lips", []), dtype=np.int64)
        if len(eye_idx_set) > 0:
          is_eye_px = np.any(
              np.isin(tris_hit, eye_idx_set), axis=1
          ) | np.any(tris_hit >= 3931, axis=1)
        if len(lip_idx_set) > 0:
          is_lip_px = np.any(np.isin(tris_hit, lip_idx_set), axis=1)
      except Exception:
        pass
    eye_uv_mask[ys[is_eye_px], xs[is_eye_px]] = 255
    lips_uv_mask[ys[is_lip_px], xs[is_lip_px]] = 255
    feature_uv_mask = cv2.bitwise_or(eye_uv_mask, lips_uv_mask)
    feature_border_mask = cv2.dilate(
        feature_uv_mask, np.ones((3, 3), np.uint8)
    )

    closed_mask = cv2.morphologyEx(
        tex_mask, cv2.MORPH_CLOSE, np.ones((k_odd(9), k_odd(9)), np.uint8)
    )
    pinholes = cv2.subtract(closed_mask, tex_mask)
    skin_pinholes = cv2.bitwise_and(
        pinholes, cv2.bitwise_not(feature_uv_mask)
    )
    if np.any(skin_pinholes > 0):
      tex_skin_src = tex.copy()
      skin_only_valid = cv2.bitwise_and(
          tex_mask, cv2.bitwise_not(feature_border_mask)
      )
      if np.any(skin_only_valid > 0):
        tex_skin_src[feature_border_mask > 0] = skin_median
        inpainted_skin = cv2.inpaint(
            tex_skin_src, skin_pinholes, 5, cv2.INPAINT_TELEA
        )
        tex[skin_pinholes > 0] = inpainted_skin[skin_pinholes > 0]
      else:
        tex = cv2.inpaint(tex, skin_pinholes, 5, cv2.INPAINT_TELEA)
      tex_mask = cv2.bitwise_or(tex_mask, skin_pinholes)

    for feat_mask in (eye_uv_mask, lips_uv_mask):
      feat_holes = cv2.bitwise_and(pinholes, feat_mask)
      if np.any(feat_holes > 0):
        inpainted_feat = cv2.inpaint(tex, feat_holes, 3, cv2.INPAINT_TELEA)
        tex[feat_holes > 0] = inpainted_feat[feat_holes > 0]
        tex_mask = cv2.bitwise_or(tex_mask, feat_holes)

    clean_mask = cv2.erode(tex_mask, np.ones((k_odd(9), k_odd(9)), np.uint8))
    if not np.any(clean_mask > 0):
      clean_mask = tex_mask

    voronoi_src_mask = cv2.bitwise_and(
        clean_mask, cv2.bitwise_not(feature_border_mask)
    )
    if not np.any(voronoi_src_mask > 0):
      voronoi_src_mask = clean_mask

    dist_out, (nearest_y, nearest_x) = distance_transform_edt(
        voronoi_src_mask == 0, return_distances=True, return_indices=True
    )
    extrap_rgb = tex[nearest_y, nearest_x]
    extrap_smooth = cv2.GaussianBlur(extrap_rgb, (k_odd(121), k_odd(121)), 0).astype(
        np.float32
    )

    hair_tone = np.clip(skin_median.astype(np.float32) * 0.34, 28, 72)
    projected_hair_mask = (
        hit
        & ((pts_uv[:, 1] > 0.048) | ((pts_uv[:, 2] < -0.015) & (pts_uv[:, 1] > 0.0)))
    )
    if int(np.sum(projected_hair_mask)) > 120:
      hair_tone = np.clip(
          np.median(
              tex[ys[projected_hair_mask], xs[projected_hair_mask]], axis=0
          ).astype(np.float32),
          18,
          125,
      )
    else:
      try:
        ref_idx = cam_order[0]
        ref_info = sq_analyses[ref_idx]
        if (
            ref_info.ok
            and ref_info.landmarks_2d is not None
            and abs(ref_info.yaw_deg) < 20.0
        ):
          ref_bgr = orig_bgr_list[ref_idx]
          ref_meta = sq_metas[ref_idx]
          rh, rw = ref_bgr.shape[:2]
          lms_r = ref_info.landmarks_2d * ref_meta["size"]
          lms_r_hd = np.stack(
              [
                  lms_r[:, 0] / ref_meta["scale"] - ref_meta["left"],
                  lms_r[:, 1] / ref_meta["scale"] - ref_meta["top"],
              ],
              axis=1,
          )
          fx0, fx1 = float(lms_r_hd[:, 0].min()), float(lms_r_hd[:, 0].max())
          fy0, fy1 = float(lms_r_hd[:, 1].min()), float(lms_r_hd[:, 1].max())
          fw_r, fh_r = max(20.0, fx1 - fx0), max(20.0, fy1 - fy0)
          hy0 = max(0, int(fy0 - fh_r * 0.22))
          hy1 = max(hy0 + 4, int(fy0 - fh_r * 0.02))
          hx0 = max(0, int(fx0 + fw_r * 0.20))
          hx1 = min(rw, int(fx1 - fw_r * 0.20))
          if hy1 > hy0 and hx1 > hx0:
            crop_rgb = (
                ref_bgr[hy0:hy1, hx0:hx1, ::-1].reshape(-1, 3).astype(np.float32)
            )
            skin_lum = float(skin_median.mean())
            lum = crop_rgb.mean(axis=1)
            nat = (
                (lum < skin_lum * 0.78)
                & (lum > 14.0)
                & (crop_rgb[:, 0] >= crop_rgb[:, 1] - 8.0)
            )
            if int(np.sum(nat)) > 60:
              hair_tone = np.clip(np.median(crop_rgb[nat], axis=0), 20, 115)
      except Exception:
        pass

    # Frontal forehead/cheek skin median to unify face, ear & neck tone (no visible steps)
    jaw_mask = hit & (pts_uv[:, 1] >= -0.042) & (pts_uv[:, 1] <= -0.012) & (pts_uv[:, 2] > 0.0)
    cheek_forehead_mask = hit & (pts_uv[:, 1] >= -0.010) & (pts_uv[:, 1] <= 0.045) & (pts_uv[:, 2] > 0.020)
    if int(np.sum(cheek_forehead_mask)) > 150:
      frontal_skin_med = np.median(tex[ys[cheek_forehead_mask], xs[cheek_forehead_mask]], axis=0).astype(np.float32)
    else:
      frontal_skin_med = skin_median.astype(np.float32)
    if int(np.sum(jaw_mask)) > 100:
      jaw_skin_med = np.median(tex[ys[jaw_mask], xs[jaw_mask]], axis=0).astype(np.float32)
      neck_base_tone = np.clip(0.55 * jaw_skin_med + 0.45 * frontal_skin_med, 65, 232)
    else:
      neck_base_tone = np.clip(frontal_skin_med, 65, 232)
    skin_bg = np.clip(neck_base_tone * 0.94, 60, 228)

    y3d_map = np.full((tex_size, tex_size), -0.02, dtype=np.float32)
    z3d_map = np.full((tex_size, tex_size), -0.05, dtype=np.float32)
    y3d_map[ys, xs] = pts_uv[:, 1].astype(np.float32)
    z3d_map[ys, xs] = pts_uv[:, 2].astype(np.float32)
    y3d_map = cv2.GaussianBlur(y3d_map, (k_odd(25), k_odd(25)), 0)
    z3d_map = cv2.GaussianBlur(z3d_map, (k_odd(25), k_odd(25)), 0)

    # Low-frequency neck gradient (-5% to -8% brightness downward) starting BELOW chin/jawline (-0.062)
    neck_depth = np.clip((-0.064 - y3d_map) / 0.055, 0.0, 1.0)[..., None]
    neck_grad = neck_base_tone[None, None, :] * (0.95 - 0.03 * neck_depth)
    neck_feather = np.clip((-0.062 - y3d_map) / 0.024, 0.0, 1.0)[..., None]

    top_hair = np.clip((y3d_map - 0.042) / 0.038, 0.0, 1.0)
    back_hair = np.clip((-z3d_map - 0.015) / 0.040, 0.0, 1.0) * np.clip(
        (y3d_map + 0.042) / 0.045, 0.0, 1.0
    )
    hair_factor = np.clip(np.maximum(top_hair, back_hair), 0.0, 1.0)[..., None]
    bg = (
        hair_tone[None, None, :] * hair_factor
        + skin_bg[None, None, :] * (1.0 - hair_factor)
    ).astype(np.float32)

    extrap_weight = np.exp(-((dist_out.astype(np.float32) / (34.0 * k_s)) ** 1.3))[
        ..., None
    ]
    extrap_weight[z3d_map < -0.025] = 0.0
    outer_fill = extrap_smooth * extrap_weight + bg * (1.0 - extrap_weight)

    dist_in = cv2.distanceTransform(clean_mask, cv2.DIST_L2, 5).astype(
        np.float32
    )
    alpha = np.clip(dist_in / (32.0 * k_s), 0.0, 1.0)[..., None]
    # Never let outer_fill (skin/brown) bleed onto ANY eyeball UV island pixel (hit or unhit)
    alpha[ys[is_eyeball_tri], xs[is_eyeball_tri], 0] = 1.0
    face_comp = tex.astype(np.float32) * alpha + outer_fill * (1.0 - alpha)
    neck_only_w = neck_feather * (1.0 - hair_factor)
    final_rgb = np.clip(
        face_comp * (1.0 - neck_only_w) + neck_grad * neck_only_w, 0, 255
    ).astype(np.uint8)
    return Image.fromarray(final_rgb, mode="RGB")

  def reconstruct(
      self,
      slot_images_bgr: Dict[str, np.ndarray],
      video_path: Optional[Path],
      out_dir: Path,
      job_id: str,
      use_v2: Optional[bool] = None,
      exif_focals: Optional[Dict[str, float]] = None,
  ) -> dict:
    t_start = time.perf_counter()

    # 1. QC & Optional Video Keyframe Extraction
    t0 = time.perf_counter()
    valid, issues, analyses = self.qc.validate_slot_images(slot_images_bgr)
    if not valid:
      raise ValueError(
          "; ".join(i["message_tr"] for i in issues if i["level"] == "error")
      )

    ordered_slots = [
        "front",
        "oblique_right",
        "oblique_left",
        "profile_right",
        "profile_left",
        "bottom",
    ]
    extra_slots = sorted(k for k in slot_images_bgr if k.startswith("extra_"))
    orig_bgr_list: List[np.ndarray] = []
    used_slot_names: List[str] = []
    for s in ordered_slots + extra_slots:
      if s in slot_images_bgr and slot_images_bgr[s] is not None:
        orig_bgr_list.append(slot_images_bgr[s])
        used_slot_names.append(s)

    # Keep total VGGT batch <= 8 frames so 8 GB VRAM stays safe
    if len(orig_bgr_list) > 8:
      orig_bgr_list = orig_bgr_list[:8]
      used_slot_names = used_slot_names[:8]

    video_frames_used = 0
    if video_path is not None and video_path.exists() and len(orig_bgr_list) < 8:
      max_v = max(1, min(2, 8 - len(orig_bgr_list)))
      vframes = self.qc.extract_best_video_frames(video_path, max_frames=max_v)
      for vf, _ in vframes:
        orig_bgr_list.append(vf)
        used_slot_names.append("video_frame")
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
    v2_enabled = (os.getenv("KATAN_PIPELINE_V2", "1") == "1") if use_v2 is None else bool(use_v2)
    geometry_metrics: dict = {"pipeline_version": "v1"}
    if v2_enabled:
      from backend.pipeline_v2 import fit_geometry_v2

      exif_list = [exif_focals.get(s) if exif_focals else None for s in used_slot_names]
      fitted_verts_m, s_align, r_align, t_align, cam_poses_v2, geometry_metrics = fit_geometry_v2(
          self.flame,
          self.edge_u,
          self.edge_v,
          orig_bgr_list,
          sq_metas,
          sq_analyses,
          extri,
          intri,
          src_lm,
          dst_idx,
          w_lm,
          dense_vggt,
          MP_TO_FLAME_LANDMARKS,
          slot_names=used_slot_names,
          exif_focals_px=exif_list,
      )
      self._last_cam_poses_v2 = cam_poses_v2
    else:
      fitted_verts_m, s_align, r_align, t_align = self._fit_flame_to_vggt(
          src_lm, dst_idx, w_lm, dense_vggt
      )
      self._last_cam_poses_v2 = None

    self._last_fitted_verts_m = fitted_verts_m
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
        tex_size=2048,
        num_still_views=num_still_views,
        slot_names=used_slot_names,
    )
    morphs = compute_nose_morph_targets(aligned_verts_m)
    from backend.hair_builder import build_hair_shell_mesh

    hair_mesh = build_hair_shell_mesh(aligned_verts_m, self.flame["faces"], tex_img)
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
        hair_mesh=hair_mesh,
    )
    t_tex_ms = int((time.perf_counter() - t2) * 1000)
    t_total_ms = int((time.perf_counter() - t_start) * 1000)

    warnings = [i["message_tr"] for i in issues if i["level"] == "warning"]
    if geometry_metrics.get("safety_fallback"):
      warnings.append(
          f"Güvenlik kontrolü nedeniyle yerel burun ofseti atlandı (Stage-1 şekli korundu): {geometry_metrics.get('safety_reason', '')}"
      )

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
        "geometry_metrics": geometry_metrics,
    }