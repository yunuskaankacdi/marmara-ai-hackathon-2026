"""Generate sample_head.glb + nose_tools.json aligned with frontend BACKEND_CONTRACT.md."""

from pathlib import Path
import json

from backend.flame_model import (
    align_and_scale_vertices,
    compute_face_uvs,
    extract_anatomical_landmarks,
    load_flame_template,
)
from backend.glb_exporter import export_head_glb, export_head_obj, make_placeholder_skin_texture
from backend.nose_tools import (
    NOSE_TOOLS,
    compute_nose_morph_targets,
    export_frontend_morph_json,
    tools_metadata_json,
)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    flame = load_flame_template(root / "assets" / "flame" / "flame2023_Open.pkl")
    v_m = flame["v_template"]
    aligned_verts, scale_meta = align_and_scale_vertices(v_m)
    landmarks = extract_anatomical_landmarks(aligned_verts)
    uvs = compute_face_uvs(v_m)
    morphs = compute_nose_morph_targets(aligned_verts)
    order = [t.id for t in NOSE_TOOLS]

    tex = make_placeholder_skin_texture(1024)
    out_glb = root / "frontend" / "sample_head.glb"
    export_head_glb(out_glb, aligned_verts, flame["faces"], uvs, tex, morphs, tool_order=order)

    out_obj = root / "shared" / "flame_neutral.obj"
    export_head_obj(out_obj, aligned_verts, flame["faces"], uvs)

    out_meta = root / "frontend" / "nose_tools.json"
    out_meta.write_text(
        json.dumps(
            {
                "unit_scale_mm": scale_meta["unit_scale_mm"],
                "landmarks_3d": landmarks,
                "tools": tools_metadata_json(),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    out_morphs = root / "frontend" / "sample_nose_morphs.json"
    out_morphs.write_text(json.dumps(export_frontend_morph_json(morphs)), encoding="utf-8")
    print(f"Generated {out_glb.name}, {out_meta.name}, {out_morphs.name}")


if __name__ == "__main__":
    main()
