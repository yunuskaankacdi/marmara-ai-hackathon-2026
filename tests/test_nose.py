import json
from pathlib import Path
import numpy as np
import trimesh
from cv_core.nose_deformer import (
    NOSE_TOOLS_SPEC,
    _to_millimeters,
    apply_edits_and_diff,
    build_nose_delta_bank,
    compute_measurements,
    export_frontend_delta_package,
)


def create_dummy_head_if_missing(path: Path) -> Path:
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    sphere = trimesh.creation.icosphere(subdivisions=4, radius=95.0)
    verts = sphere.vertices.copy()
    verts[:, 0] *= 0.78
    verts[:, 1] *= 1.15
    nose_mask = (np.abs(verts[:, 0]) < 18.0) & (verts[:, 1] > -15.0) & (verts[:, 1] < 38.0) & (verts[:, 2] > 50.0)
    ridge = np.exp(-((verts[nose_mask, 0] / 9.0) ** 2 + ((verts[nose_mask, 1] - 4.0) / 18.0) ** 2))
    verts[nose_mask, 2] += 22.0 * ridge
    sphere.vertices = verts
    sphere.export(str(path))
    return path


def main():
    flame_path = Path("data/templates/flame_neutral.obj")
    mesh_path = create_dummy_head_if_missing(flame_path)
    print(f"Kullanılan mesh: {mesh_path}")

    mesh = trimesh.load(str(mesh_path), process=False)
    verts_mm, _ = _to_millimeters(np.asarray(mesh.vertices, dtype=np.float64))
    deltas, lm = build_nose_delta_bank(verts_mm)

    before = compute_measurements(verts_mm, lm)
    edited_mm, diff_mm = apply_edits_and_diff(
        verts_mm,
        deltas,
        {"dorsal_hump": -3.0, "tip_rotation": 8.0, "alar_base_width": -2.0},
    )
    after = compute_measurements(edited_mm)

    export_frontend_delta_package(str(mesh_path), "data/nose_deltas.json")

    print(f"Toplam araç sayısı: {len(NOSE_TOOLS_SPEC)} (6 temel + 6 ek)")
    print("Öncesi ölçümler:", json.dumps(before, ensure_ascii=False))
    print("Sonrası ölçümler:", json.dumps(after, ensure_ascii=False))
    print(f"Maksimum deformasyon farkı: {diff_mm.max():.2f} mm")
    print(f"Frontend paketi kaydedildi -> data/nose_deltas.json ({Path('data/nose_deltas.json').stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()