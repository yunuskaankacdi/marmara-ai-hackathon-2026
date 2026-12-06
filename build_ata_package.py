import json
import shutil
from pathlib import Path
import numpy as np
import trimesh

MESH_PATH = Path("data/flame_neutral.obj")
OUT_DELTA_PATH = Path("data/nose_deltas.json")
HANDOFF_DIR = Path("handoff/ata_package")


def load_verified_flame(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Mesh bulunamadi: {path}")

    # process=False: 5023 vertex sirasini birebir korur
    mesh = trimesh.load(str(path), process=False)
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int32)

    assert verts.shape == (5023, 3), f"Beklenen (5023, 3), gelen: {verts.shape}"
    assert faces.shape == (9976, 3), f"Beklenen (9976, 3), gelen: {faces.shape}"
    return verts, faces


def find_anatomical_landmarks(verts: np.ndarray) -> dict:
    mid_mask = np.abs(verts[:, 0]) < 0.008
    mid_indices = np.where(mid_mask)[0]
    tip_idx = int(mid_indices[np.argmax(verts[mid_indices, 2])])
    tip = verts[tip_idx]

    def nearest_midline(target_y: float, target_z: float) -> int:
        d = (
            (verts[mid_indices, 0] * 2.0) ** 2
            + (verts[mid_indices, 1] - target_y) ** 2
            + (verts[mid_indices, 2] - target_z) ** 2
        )
        return int(mid_indices[np.argmin(d)])

    nasion_cand = mid_indices[
        (verts[mid_indices, 1] > tip[1] + 0.030)
        & (verts[mid_indices, 1] < tip[1] + 0.044)
    ]
    if len(nasion_cand) > 0:
        nasion_idx = int(nasion_cand[np.argmin(verts[nasion_cand, 2])])
    else:
        nasion_idx = nearest_midline(tip[1] + 0.036, tip[2] - 0.015)
    nasion = verts[nasion_idx]

    glabella_idx = nearest_midline(nasion[1] + 0.016, nasion[2] + 0.004)
    rhinion_idx = nearest_midline(
        0.5 * (nasion[1] + tip[1]),
        0.5 * (nasion[2] + tip[2]) + 0.002,
    )
    subnasale_idx = nearest_midline(tip[1] - 0.012, tip[2] - 0.014)
    subnasale = verts[subnasale_idx]
    upper_lip_idx = nearest_midline(subnasale[1] - 0.010, subnasale[2] + 0.002)

    def nearest_point(target_xyz: np.ndarray) -> int:
        return int(np.argmin(np.linalg.norm(verts - target_xyz, axis=1)))

    alare_left_idx = nearest_point(
        np.array([tip[0] + 0.017, tip[1] - 0.004, tip[2] - 0.013])
    )
    alare_right_idx = nearest_point(
        np.array([tip[0] - 0.017, tip[1] - 0.004, tip[2] - 0.013])
    )

    return {
        "pronasale": tip_idx,
        "nasion": nasion_idx,
        "rhinion": rhinion_idx,
        "subnasale": subnasale_idx,
        "glabella": glabella_idx,
        "labiale_superius": upper_lip_idx,
        "alare_left": alare_left_idx,
        "alare_right": alare_right_idx,
    }


def compute_baseline_metrics(verts: np.ndarray, lm: dict) -> dict:
    nasion = verts[lm["nasion"]]
    tip = verts[lm["pronasale"]]
    subnasale = verts[lm["subnasale"]]
    glabella = verts[lm["glabella"]]
    upper_lip = verts[lm["labiale_superius"]]
    alare_l = verts[lm["alare_left"]]
    alare_r = verts[lm["alare_right"]]

    def angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
        v1 = a - b
        v2 = c - b
        cos_t = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-12)
        return float(np.degrees(np.arccos(np.clip(cos_t, -1.0, 1.0))))

    return {
        "nasal_length_mm": round(float(np.linalg.norm(tip - nasion) * 1000.0), 2),
        "tip_projection_mm": round(float((tip[2] - subnasale[2]) * 1000.0), 2),
        "alar_width_mm": round(float(np.linalg.norm(alare_l - alare_r) * 1000.0), 2),
        "nasofrontal_angle_deg": round(angle_deg(glabella, nasion, tip), 1),
        "nasolabial_angle_deg": round(angle_deg(tip, subnasale, upper_lip), 1),
    }


def build_anatomical_nose_mask(verts: np.ndarray, lm: dict) -> np.ndarray:
    tip = verts[lm["pronasale"]]
    nasion = verts[lm["nasion"]]
    subnasale = verts[lm["subnasale"]]

    x = verts[:, 0] - tip[0]
    y = verts[:, 1]
    z = verts[:, 2]

    y_top = nasion[1] + 0.006
    y_bot = subnasale[1] - 0.004
    w_top = 1.0 / (1.0 + np.exp((y - y_top) / 0.003))
    w_bot = 1.0 / (1.0 + np.exp((y_bot - y) / 0.0025))

    t_vertical = np.clip((y_top - y) / (y_top - y_bot + 1e-9), 0.0, 1.0)
    half_width = 0.011 + 0.012 * t_vertical
    w_lat = np.exp(-0.5 * (np.abs(x) / half_width) ** 4)
    w_depth = 1.0 / (1.0 + np.exp(((tip[2] - 0.028) - z) / 0.004))

    return w_top * w_bot * w_lat * w_depth


def gaussian_weight(verts: np.ndarray, center: np.ndarray, sigma_xyz: tuple) -> np.ndarray:
    diff = (verts - center) / np.array(sigma_xyz, dtype=np.float64)
    return np.exp(-0.5 * np.sum(diff ** 2, axis=1))


def pack_sparse_tool(
    tool_id: str,
    label_tr: str,
    category: str,
    unit: str,
    min_val: float,
    max_val: float,
    delta_field: np.ndarray,
    eps: float = 1e-6,
) -> dict:
    norms = np.linalg.norm(delta_field, axis=1)
    active_idx = np.where(norms > eps)[0]
    active_deltas = np.round(delta_field[active_idx], 6)

    return {
        "id": tool_id,
        "label": label_tr,
        "category": category,
        "unit": unit,
        "min": min_val,
        "max": max_val,
        "default": 0.0,
        "active_vertex_count": int(len(active_idx)),
        "indices": active_idx.astype(int).tolist(),
        "deltas": active_deltas.tolist(),
    }


def generate_nose_tools(verts: np.ndarray, lm: dict) -> list:
    mask = build_anatomical_nose_mask(verts, lm)
    tip = verts[lm["pronasale"]]
    nasion = verts[lm["nasion"]]
    rhinion = verts[lm["rhinion"]]
    subnasale = verts[lm["subnasale"]]
    alare_l = verts[lm["alare_left"]]
    alare_r = verts[lm["alare_right"]]
    supratip = 0.72 * tip + 0.28 * rhinion

    x_rel = verts[:, 0] - tip[0]
    sign_x = np.tanh(x_rel / 0.004)

    tools = []

    # 6 Temel Arac (Core)
    w = gaussian_weight(verts, rhinion, (0.007, 0.011, 0.012)) * mask
    d = np.column_stack([np.zeros_like(w), 0.0008 * w, 0.0045 * w])
    tools.append(pack_sparse_tool("bridge_hump", "Kemer / Sırt Yüksekliği", "core", "mm", -4.5, 4.5, d))

    w = gaussian_weight(verts, tip, (0.009, 0.009, 0.012)) * mask
    d = np.column_stack([np.zeros_like(w), np.zeros_like(w), 0.0050 * w])
    tools.append(pack_sparse_tool("tip_projection", "Burun Ucu Çıkıklığı", "core", "mm", -5.0, 5.0, d))

    w = gaussian_weight(verts, tip, (0.010, 0.010, 0.012)) * mask
    d = np.column_stack([np.zeros_like(w), 0.0045 * w, 0.0012 * w])
    tools.append(pack_sparse_tool("tip_rotation", "Burun Ucu Kalkıklığı", "core", "deg", -12.0, 12.0, d))

    w = gaussian_weight(verts, 0.75 * tip + 0.25 * subnasale, (0.012, 0.013, 0.014)) * mask
    d = np.column_stack([np.zeros_like(w), -0.0045 * w, 0.0008 * w])
    tools.append(pack_sparse_tool("nose_length", "Burun Uzunluğu", "core", "mm", -4.5, 4.5, d))

    w_alar = (
        gaussian_weight(verts, alare_l, (0.008, 0.008, 0.010))
        + gaussian_weight(verts, alare_r, (0.008, 0.008, 0.010))
    ) * mask
    d = np.column_stack([0.0040 * sign_x * w_alar, np.zeros_like(w_alar), np.zeros_like(w_alar)])
    tools.append(pack_sparse_tool("alar_width", "Burun Kanadı Genişliği", "core", "mm", -4.0, 4.0, d))

    w_dorsum = gaussian_weight(verts, rhinion, (0.010, 0.013, 0.011)) * mask
    d = np.column_stack([0.0032 * sign_x * w_dorsum, np.zeros_like(w_dorsum), -0.0005 * w_dorsum])
    tools.append(pack_sparse_tool("dorsum_width", "Burun Sırtı Genişliği", "core", "mm", -3.2, 3.2, d))

    # 6 Ek Arac (Advanced)
    w = gaussian_weight(verts, nasion, (0.008, 0.008, 0.010)) * mask
    d = np.column_stack([np.zeros_like(w), np.zeros_like(w), 0.0035 * w])
    tools.append(pack_sparse_tool("radix_depth", "Burun Kökü Yüksekliği", "advanced", "mm", -3.5, 3.5, d))

    w = gaussian_weight(verts, tip, (0.009, 0.008, 0.010)) * mask
    d = np.column_stack([0.0030 * sign_x * w, np.zeros_like(w), -0.0004 * w])
    tools.append(pack_sparse_tool("tip_width", "Burun Ucu Genişliği", "advanced", "mm", -3.0, 3.0, d))

    columella_pt = 0.5 * tip + 0.5 * subnasale
    w = gaussian_weight(verts, columella_pt, (0.006, 0.007, 0.009)) * mask
    d = np.column_stack([np.zeros_like(w), -0.0032 * w, 0.0008 * w])
    tools.append(pack_sparse_tool("columella_show", "Kolumella Belirginliği", "advanced", "mm", -3.2, 3.2, d))

    d = np.column_stack([0.0022 * sign_x * w_alar, 0.0025 * w_alar, 0.0012 * w_alar])
    tools.append(pack_sparse_tool("alar_flare", "Burun Kanadı Kavisi", "advanced", "mm", -2.5, 2.5, d))

    w = gaussian_weight(verts, supratip, (0.007, 0.007, 0.010)) * mask
    d = np.column_stack([np.zeros_like(w), np.zeros_like(w), 0.0028 * w])
    tools.append(pack_sparse_tool("supratip_break", "Supratip Kavis", "advanced", "mm", -2.8, 2.8, d))

    w = gaussian_weight(verts, 0.5 * rhinion + 0.5 * tip, (0.012, 0.016, 0.014)) * mask
    d = np.column_stack([0.0035 * w, np.zeros_like(w), np.zeros_like(w)])
    tools.append(pack_sparse_tool("axis_deviation", "Burun Aksı Kaydırma (Sağ/Sol)", "advanced", "mm", -3.5, 3.5, d))

    return tools


def main():
    verts, faces = load_verified_flame(MESH_PATH)
    landmarks = find_anatomical_landmarks(verts)
    baseline = compute_baseline_metrics(verts, landmarks)
    tools = generate_nose_tools(verts, landmarks)

    payload = {
        "schema_version": "1.0",
        "topology": "FLAME_2023_OPEN",
        "vertex_count": int(verts.shape[0]),
        "face_count": int(faces.shape[0]),
        "unit": "meters",
        "landmarks": landmarks,
        "baseline_metrics": baseline,
        "tools": tools,
    }

    OUT_DELTA_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_DELTA_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    HANDOFF_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(MESH_PATH, HANDOFF_DIR / "flame_neutral.obj")
    shutil.copy2(OUT_DELTA_PATH, HANDOFF_DIR / "nose_deltas.json")

    indexed_mesh = {
        "vertex_count": int(verts.shape[0]),
        "face_count": int(faces.shape[0]),
        "unit": "meters",
        "vertices": np.round(verts, 6).tolist(),
        "faces": faces.tolist(),
    }
    (HANDOFF_DIR / "flame_neutral_indexed.json").write_text(
        json.dumps(indexed_mesh, separators=(",", ":")), encoding="utf-8"
    )

    readme_text = """# Ata - Three.js Burun Sekillendirme Entegrasyon Paketi

## Paket Icerigi
1. flame_neutral_indexed.json: 5023 vertex ve 9976 ucgen yuz (indeks sirasi %100 korunmus).
2. nose_deltas.json: 12 burun araci (6 core + 6 advanced), her arac icin indices ve deltas (metre cinsinden).
3. flame_neutral.obj: Referans ham FLAME 2023 mesh dosyasi.

## Onemli Not (OBJLoader Uyarisi)
Three.js OBJLoader varsayilan olarak yuzleri ayirip 29.928 non-indexed vertex uretir ve 0..5022 indekslerini bozar.
Bunun yerine flame_neutral_indexed.json dosyasini BufferGeometry icine dogrudan yukle:

    const geometry = new THREE.BufferGeometry();
    const basePositions = new Float32Array(meshData.vertices.flat());
    geometry.setAttribute('position', new THREE.BufferAttribute(basePositions.slice(), 3));
    geometry.setIndex(meshData.faces.flat());
    geometry.computeVertexNormals();

    function updateNoseMesh(geometry, basePositions, tools, sliderValues) {
      const pos = geometry.attributes.position.array;
      pos.set(basePositions);
      for (const tool of tools) {
        const weight = sliderValues[tool.id] || 0;
        if (weight === 0) continue;
        for (let i = 0; i < tool.indices.length; i++) {
          const vIdx = tool.indices[i] * 3;
          const d = tool.deltas[i];
          pos[vIdx]     += weight * d[0];
          pos[vIdx + 1] += weight * d[1];
          pos[vIdx + 2] += weight * d[2];
        }
      }
      geometry.attributes.position.needsUpdate = true;
      geometry.computeVertexNormals();
    }
"""
    (HANDOFF_DIR / "README_ATA.md").write_text(readme_text, encoding="utf-8")
    zip_path = shutil.make_archive(str(HANDOFF_DIR), "zip", str(HANDOFF_DIR))

    print("Guncelleme tamamlandi!")
    print("Landmark indeksleri:", landmarks)
    print("Notr FLAME baz olcumler (F15):", baseline)
    print(f"Guncel JSON: {OUT_DELTA_PATH} ({OUT_DELTA_PATH.stat().st_size / 1024:.1f} KB)")
    print(f"Ata'ya gonderilecek ZIP hazir: {Path(zip_path).resolve()}")


if __name__ == "__main__":
    main()