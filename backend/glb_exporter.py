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
    verts: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray,
    texture_img: Image.Image,
) -> np.ndarray:
  """Remove inter-eyelid skin membrane triangles occluding the front eyeball surface."""
  if len(verts) < 5023 or len(faces) == 0:
    return faces

  eye_verts = verts[3931:]
  left_eye = eye_verts[eye_verts[:, 0] > 0.0]
  right_eye = eye_verts[eye_verts[:, 0] < 0.0]
  if len(left_eye) < 20 or len(right_eye) < 20:
    return faces

  skin_tri = np.all(faces < 3931, axis=1)
  tri_centers = verts[faces].mean(axis=1)

  # Sample UV texture at triangle centers to catch bright white eye-membrane triangles
  tex_arr = np.asarray(texture_img.convert("RGB"), dtype=np.float32)
  th, tw = tex_arr.shape[:2]
  uv_centers = uvs[faces].mean(axis=1)
  px = np.clip(np.round(uv_centers[:, 0] * (tw - 1)).astype(np.int32), 0, tw - 1)
  py = np.clip(np.round(uv_centers[:, 1] * (th - 1)).astype(np.int32), 0, th - 1)
  tri_rgb = tex_arr[py, px]
  is_white_membrane = (tri_rgb.min(axis=1) > 185.0) & (
      (tri_rgb.max(axis=1) - tri_rgb.min(axis=1)) < 32.0
  )

  occluding = np.zeros(len(faces), dtype=bool)
  for eye_pts in (left_eye, right_eye):
    center = eye_pts.mean(axis=0)
    radius = float(np.median(np.linalg.norm(eye_pts - center[None, :], axis=1)))
    if radius <= 1e-6:
      continue
    rel = tri_centers - center[None, :]
    dist = np.linalg.norm(rel, axis=1)
    in_eye_opening = (
        skin_tri
        & (rel[:, 2] > radius * 0.25)
        & (np.abs(rel[:, 0]) < radius * 0.95)
        & (np.abs(rel[:, 1]) < radius * 0.64)
    )
    occluding |= in_eye_opening & (
        (dist < radius * 1.04) | ((dist < radius * 1.25) & is_white_membrane)
    )

  removed = int(np.sum(occluding))
  print(f"[glb_exporter] Removed {removed} occluding eye-membrane triangles.")
  if removed == 0:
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
    hair_mesh: dict | None = None,
) -> Path:
  """Write a glTF 2.0 binary (.glb) with embedded PNG texture and named morph targets."""
  verts = np.asarray(vertices, dtype=np.float32)
  faces_np = np.asarray(faces, dtype=np.int32)
  uv = np.asarray(uvs, dtype=np.float32)
  normals = _compute_vertex_normals(verts, faces_np)
  render_faces = _filter_eyelid_occlusion_faces(verts, faces_np, uv, texture_img)
  tris = np.asarray(render_faces, dtype=np.uint32).reshape(-1)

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

  # Optional standalone Hair node (Stage 3)
  nodes = [{"mesh": 0, "name": "KatanHead"}]
  meshes = [{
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
  }]
  materials = [{
      "name": "SkinMaterial",
      "doubleSided": False,
      "pbrMetallicRoughness": {
          "baseColorTexture": {"index": 0},
          "metallicFactor": 0.0,
          "roughnessFactor": 0.94,
      },
  }]
  textures = [{"sampler": 0, "source": 0}]
  images = [{"bufferView": img_bv, "mimeType": "image/png"}]

  if hair_mesh is not None:
    h_verts = np.asarray(hair_mesh["vertices"], dtype=np.float32)
    h_tris = np.asarray(hair_mesh["faces"], dtype=np.uint32).reshape(-1)
    h_uv = np.asarray(hair_mesh["uvs"], dtype=np.float32)
    h_nrm = _compute_vertex_normals(h_verts, np.asarray(hair_mesh["faces"], dtype=np.int32))
    h_png = io.BytesIO()
    hair_mesh["texture_img"].save(h_png, format="PNG")
    h_img_bv = add_chunk(h_png.getvalue())

    h_idx_bv = add_chunk(h_tris.tobytes(), target=34963)
    h_idx_acc = len(accessors)
    accessors.append({
        "bufferView": h_idx_bv,
        "componentType": 5125,
        "count": int(h_tris.size),
        "type": "SCALAR",
        "min": [int(h_tris.min())],
        "max": [int(h_tris.max())],
    })
    h_pos_bv = add_chunk(h_verts.tobytes(), target=34962)
    h_pos_acc = len(accessors)
    accessors.append({
        "bufferView": h_pos_bv,
        "componentType": 5126,
        "count": int(len(h_verts)),
        "type": "VEC3",
        "min": h_verts.min(axis=0).tolist(),
        "max": h_verts.max(axis=0).tolist(),
    })
    h_nrm_bv = add_chunk(h_nrm.tobytes(), target=34962)
    h_nrm_acc = len(accessors)
    accessors.append({
        "bufferView": h_nrm_bv,
        "componentType": 5126,
        "count": int(len(h_nrm)),
        "type": "VEC3",
    })
    h_uv_bv = add_chunk(h_uv.tobytes(), target=34962)
    h_uv_acc = len(accessors)
    accessors.append({
        "bufferView": h_uv_bv,
        "componentType": 5126,
        "count": int(len(h_uv)),
        "type": "VEC2",
    })
    nodes.append({"mesh": 1, "name": "KatanHair"})
    meshes.append({
        "name": "KatanHairMesh",
        "primitives": [{
            "attributes": {
                "POSITION": h_pos_acc,
                "NORMAL": h_nrm_acc,
                "TEXCOORD_0": h_uv_acc,
            },
            "indices": h_idx_acc,
            "material": 1,
        }],
    })
    materials.append({
        "name": "HairMaterial",
        "doubleSided": True,
        "pbrMetallicRoughness": {
            "baseColorTexture": {"index": 1},
            "metallicFactor": 0.0,
            "roughnessFactor": 0.88,
        },
    })
    textures.append({"sampler": 0, "source": 1})
    images.append({"bufferView": h_img_bv, "mimeType": "image/png"})

  # Close open bottom neck hole with a standalone NeckCap node (preserves 5023 face topology)
  from collections import Counter
  edge_cnt = Counter()
  f_int = np.asarray(faces, dtype=np.int32)
  for tri in f_int:
    for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
      edge_cnt[(min(int(a), int(b)), max(int(a), int(b)))] += 1
  neck_edges = [
      (a, b) for (a, b), c in edge_cnt.items()
      if c == 1 and verts[a, 1] < -0.10 and verts[b, 1] < -0.10
  ]
  if len(neck_edges) >= 3:
    neck_v_ids = sorted({v_i for e in neck_edges for v_i in e})
    id_map = {v_i: idx for idx, v_i in enumerate(neck_v_ids)}
    cap_pts = [verts[v_i] for v_i in neck_v_ids]
    cap_ctr = np.mean(np.asarray(cap_pts, dtype=np.float32), axis=0)
    ctr_idx = len(cap_pts)
    cap_pts.append(cap_ctr)
    cap_verts = np.asarray(cap_pts, dtype=np.float32)
    cap_tris = []
    for a, b in neck_edges:
      pa, pb = verts[a], verts[b]
      # Orient triangle normal downward (-Y)
      if np.cross(pa - cap_ctr, pb - cap_ctr)[1] < 0:
        cap_tris.append([ctr_idx, id_map[a], id_map[b]])
      else:
        cap_tris.append([ctr_idx, id_map[b], id_map[a]])
    cap_idx = np.asarray(cap_tris, dtype=np.uint32).reshape(-1)
    cap_nrm = np.tile(np.array([[0.0, -1.0, 0.0]], dtype=np.float32), (len(cap_verts), 1))

    c_pos_bv = add_chunk(cap_verts.tobytes(), target=34962)
    c_pos_acc = len(accessors)
    accessors.append({
        "bufferView": c_pos_bv,
        "componentType": 5126,
        "count": int(len(cap_verts)),
        "type": "VEC3",
    })
    c_nrm_bv = add_chunk(cap_nrm.tobytes(), target=34962)
    c_nrm_acc = len(accessors)
    accessors.append({
        "bufferView": c_nrm_bv,
        "componentType": 5126,
        "count": int(len(cap_nrm)),
        "type": "VEC3",
    })
    c_idx_bv = add_chunk(cap_idx.tobytes(), target=34963)
    c_idx_acc = len(accessors)
    accessors.append({
        "bufferView": c_idx_bv,
        "componentType": 5125,
        "count": int(len(cap_idx)),
        "type": "SCALAR",
    })
    # Derive flat skin tone from neck-rim UV median (-6% brightness, sRGB->linear)
    tex_rgb_arr = np.asarray(texture_img.convert("RGB"), dtype=np.float32)
    th_c, tw_c = tex_rgb_arr.shape[:2]
    nu = np.clip(np.round(uv[neck_v_ids, 0] * (tw_c - 1)).astype(np.int32), 0, tw_c - 1)
    nv = np.clip(np.round(uv[neck_v_ids, 1] * (th_c - 1)).astype(np.int32), 0, th_c - 1)
    neck_srgb = np.median(tex_rgb_arr[nv, nu], axis=0) / 255.0
    neck_lin = np.clip((neck_srgb * 0.94) ** 2.2, 0.05, 0.85).tolist()

    cap_mat_idx = len(materials)
    materials.append({
        "name": "NeckCapMaterial",
        "doubleSided": False,
        "pbrMetallicRoughness": {
            "baseColorFactor": [float(neck_lin[0]), float(neck_lin[1]), float(neck_lin[2]), 1.0],
            "metallicFactor": 0.0,
            "roughnessFactor": 0.96,
        },
    })
    cap_mesh_idx = len(meshes)
    meshes.append({
        "name": "NeckCapMesh",
        "primitives": [{
            "attributes": {"POSITION": c_pos_acc, "NORMAL": c_nrm_acc},
            "indices": c_idx_acc,
            "material": cap_mat_idx,
        }],
    })
    nodes.append({"mesh": cap_mesh_idx, "name": "NeckCap"})

  bin_blob = b"".join(bin_chunks)
  gltf = {
      "asset": {"version": "2.0", "generator": "Katan 3D Nose Simulator"},
      "scene": 0,
      "scenes": [{"nodes": list(range(len(nodes)))}],
      "nodes": nodes,
      "meshes": meshes,
      "materials": materials,
      "textures": textures,
      "samplers": [
          {"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}
      ],
      "images": images,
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