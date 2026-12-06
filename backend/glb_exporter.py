"""Minimal, spec-compliant glTF 2.0 binary (.glb) exporter with embedded texture and morph targets."""

from __future__ import annotations

import io
import json
from pathlib import Path
import struct
from typing import Dict, List

import numpy as np
from PIL import Image, ImageDraw


def _compute_vertex_normals(
    vertices: np.ndarray, faces: np.ndarray
) -> np.ndarray:
  v0 = vertices[faces[:, 0]]
  v1 = vertices[faces[:, 1]]
  v2 = vertices[faces[:, 2]]
  fn = np.cross(v1 - v0, v2 - v0)
  vn = np.zeros_like(vertices, dtype=np.float64)
  np.add.at(vn, faces[:, 0], fn)
  np.add.at(vn, faces[:, 1], fn)
  np.add.at(vn, faces[:, 2], fn)
  lens = np.linalg.norm(vn, axis=1, keepdims=True)
  return (vn / np.maximum(lens, 1e-8)).astype(np.float32)


def _filter_eyelid_occlusion_faces(
    verts: np.ndarray, faces: np.ndarray
) -> np.ndarray:
  """Remove inter-eyelid skin triangles that sit inside the front eyeball hemisphere."""
  if len(verts) < 5023 or len(faces) == 0:
    return faces

  eye_verts = verts[3931:]
  left_eye = eye_verts[eye_verts[:, 0] > 0.0]
  right_eye = eye_verts[eye_verts[:, 0] < 0.0]
  if len(left_eye) < 20 or len(right_eye) < 20:
    return faces

  skin_tri = np.all(faces < 3931, axis=1)
  tri_centers = verts[faces].mean(axis=1)
  occluding = np.zeros(len(faces), dtype=bool)

  for eye_pts in (left_eye, right_eye):
    center = eye_pts.mean(axis=0)
    radius = float(np.median(np.linalg.norm(eye_pts - center[None, :], axis=1)))
    if radius <= 1e-6:
      continue
    rel = tri_centers - center[None, :]
    dist = np.linalg.norm(rel, axis=1)
    in_front_aperture = (
        skin_tri
        & (dist < radius * 0.992)
        & (rel[:, 2] > radius * 0.35)
        & (np.abs(rel[:, 0]) < radius * 0.85)
        & (np.abs(rel[:, 1]) < radius * 0.65)
    )
    occluding |= in_front_aperture

  if not np.any(occluding):
    return faces
  return faces[~occluding]


def make_placeholder_skin_texture(size: int = 1024) -> Image.Image:
  """Create a clean representative skin texture for frontend sample/testing."""
  img = Image.new("RGB", (size, size), (218, 174, 148))
  draw = ImageDraw.Draw(img)
  # Darker subtle hair/back-of-head gradient near left/right UV edges
  draw.rectangle([0, 0, int(size * 0.12), size], fill=(68, 52, 44))
  draw.rectangle([int(size * 0.88), 0, size, size], fill=(68, 52, 44))
  draw.rectangle([0, 0, size, int(size * 0.14)], fill=(68, 52, 44))
  # Subtle eyebrows, eyes, lips markers aligned with cylindrical front UV
  cx = size // 2
  eye_y = int(size * 0.36)
  eye_dx = int(size * 0.085)
  # Eyebrows
  draw.arc(
      [cx - eye_dx - 38, eye_y - 48, cx - eye_dx + 38, eye_y - 14],
      190,
      350,
      fill=(65, 48, 38),
      width=7,
  )
  draw.arc(
      [cx + eye_dx - 38, eye_y - 48, cx + eye_dx + 38, eye_y - 14],
      190,
      350,
      fill=(65, 48, 38),
      width=7,
  )
  # Eyes
  for sx in (-1, 1):
    ex = cx + sx * eye_dx
    draw.ellipse(
        [ex - 20, eye_y - 10, ex + 20, eye_y + 10],
        fill=(242, 240, 238),
        outline=(95, 72, 60),
        width=2,
    )
    draw.ellipse(
        [ex - 9, eye_y - 9, ex + 9, eye_y + 9], fill=(72, 54, 42)
    )
    draw.ellipse(
        [ex - 4, eye_y - 4, ex + 4, eye_y + 4], fill=(20, 18, 18)
    )
  # Lips
  lip_y = int(size * 0.62)
  draw.ellipse([cx - 42, lip_y - 12, cx + 42, lip_y + 14], fill=(182, 114, 108))
  draw.line([cx - 40, lip_y + 1, cx + 40, lip_y + 1], fill=(125, 68, 64), width=2)
  return img


def export_head_glb(
    out_path: str | Path,
    vertices: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray,
    texture_img: Image.Image,
    morph_targets: Dict[str, np.ndarray],
    tool_order: List[str] | None = None,
) -> Path:
  """Write a glTF 2.0 binary (.glb) with embedded PNG texture and named morph targets."""
  verts = np.asarray(vertices, dtype=np.float32)
  faces_np = np.asarray(faces, dtype=np.int32)
  normals = _compute_vertex_normals(verts, faces_np)
  render_faces = _filter_eyelid_occlusion_faces(verts, faces_np)
  tris = np.asarray(render_faces, dtype=np.uint32).reshape(-1)
  uv = np.asarray(uvs, dtype=np.float32)

  order = tool_order or list(morph_targets.keys())

  png_buf = io.BytesIO()
  texture_img.save(png_buf, format="PNG")
  png_bytes = png_buf.getvalue()

  bin_chunks: List[bytes] = []
  buffer_views: List[dict] = []
  accessors: List[dict] = []

  def add_chunk(raw: bytes, target: int | None = None) -> int:
    offset = sum(len(c) for c in bin_chunks)
    pad = (-len(raw)) % 4
    bin_chunks.append(raw + b"\x00" * pad)
    bv = {"buffer": 0, "byteOffset": offset, "byteLength": len(raw)}
    if target is not None:
      bv["target"] = target
    buffer_views.append(bv)
    return len(buffer_views) - 1

  # 0: Indices
  idx_bv = add_chunk(tris.tobytes(), target=34963)
  accessors.append({
      "bufferView": idx_bv,
      "componentType": 5125,  # UNSIGNED_INT
      "count": int(tris.size),
      "type": "SCALAR",
      "min": [int(tris.min())],
      "max": [int(tris.max())],
  })
  idx_acc = 0

  # 1: Positions
  pos_bv = add_chunk(verts.tobytes(), target=34962)
  accessors.append({
      "bufferView": pos_bv,
      "componentType": 5126,
      "count": int(len(verts)),
      "type": "VEC3",
      "min": verts.min(axis=0).tolist(),
      "max": verts.max(axis=0).tolist(),
  })
  pos_acc = 1

  # 2: Normals
  nrm_bv = add_chunk(normals.tobytes(), target=34962)
  accessors.append({
      "bufferView": nrm_bv,
      "componentType": 5126,
      "count": int(len(normals)),
      "type": "VEC3",
  })
  nrm_acc = 2

  # 3: UVs
  uv_bv = add_chunk(uv.tobytes(), target=34962)
  accessors.append({
      "bufferView": uv_bv,
      "componentType": 5126,
      "count": int(len(uv)),
      "type": "VEC2",
  })
  uv_acc = 3

  # Morph targets
  targets_json = []
  for name in order:
    delta = np.asarray(morph_targets[name], dtype=np.float32)
    t_bv = add_chunk(delta.tobytes(), target=34962)
    t_acc = len(accessors)
    accessors.append({
        "bufferView": t_bv,
        "componentType": 5126,
        "count": int(len(delta)),
        "type": "VEC3",
        "min": delta.min(axis=0).tolist(),
        "max": delta.max(axis=0).tolist(),
    })
    targets_json.append({"POSITION": t_acc})

  # Embedded PNG image
  img_bv = add_chunk(png_bytes)

  bin_blob = b"".join(bin_chunks)
  gltf = {
      "asset": {"version": "2.0", "generator": "Katan 3D Nose Simulator"},
      "scene": 0,
      "scenes": [{"nodes": [0]}],
      "nodes": [{"mesh": 0, "name": "KatanHead"}],
      "meshes": [{
          "name": "KatanHeadMesh",
          "weights": [0.0] * len(order),
          "extras": {"targetNames": order},
          "primitives": [{
              "attributes": {
                  "POSITION": pos_acc,
                  "NORMAL": nrm_acc,
                  "TEXCOORD_0": uv_acc,
              },
              "indices": idx_acc,
              "material": 0,
              "targets": targets_json,
          }],
      }],
      "materials": [{
          "name": "SkinMaterial",
          "doubleSided": False,
          "pbrMetallicRoughness": {
              "baseColorTexture": {"index": 0},
              "metallicFactor": 0.0,
              "roughnessFactor": 0.72,
          },
      }],
      "textures": [{"sampler": 0, "source": 0}],
      "samplers": [
          {"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}
      ],
      "images": [{"bufferView": img_bv, "mimeType": "image/png"}],
      "accessors": accessors,
      "bufferViews": buffer_views,
      "buffers": [{"byteLength": len(bin_blob)}],
  }

  json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
  json_pad = (-len(json_bytes)) % 4
  json_bytes += b" " * json_pad

  bin_pad = (-len(bin_blob)) % 4
  bin_blob += b"\x00" * bin_pad

  total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)
  header = struct.pack("<III", 0x46546C67, 2, total_len)
  json_hdr = struct.pack("<II", len(json_bytes), 0x4E4F534A)
  bin_hdr = struct.pack("<II", len(bin_blob), 0x004E4942)

  out = Path(out_path)
  out.parent.mkdir(parents=True, exist_ok=True)
  out.write_bytes(header + json_hdr + json_bytes + bin_hdr + bin_blob)
  return out


def export_head_obj(
    out_path: str | Path,
    vertices: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray,
) -> Path:
  """Write a triangulated Wavefront .obj preserving exact 1-to-1 vertex order and UV (vt) coordinates."""
  verts = np.asarray(vertices, dtype=np.float64)
  tris = np.asarray(faces, dtype=np.int32)
  uv = np.asarray(uvs, dtype=np.float64)

  lines = [
      "# Katan FLAME 2023 Open neutral head mesh (CC-BY-4.0)",
      f"# vertices={len(verts)} faces={len(tris)}",
  ]
  for vx, vy, vz in verts:
    lines.append(f"v {vx:.6f} {vy:.6f} {vz:.6f}")
  for u, v in uv:
    # OBJ vt origin is bottom-left (v_obj = 1 - v_gltf)
    lines.append(f"vt {u:.6f} {1.0 - v:.6f}")
  for i0, i1, i2 in tris:
    a, b, c = int(i0) + 1, int(i1) + 1, int(i2) + 1
    lines.append(f"f {a}/{a} {b}/{b} {c}/{c}")

  out = Path(out_path)
  out.parent.mkdir(parents=True, exist_ok=True)
  out.write_text("\n".join(lines) + "\n", encoding="utf-8")
  return out