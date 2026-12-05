import * as THREE from 'three';
import type {
  BackendMorphTarget,
  Landmarks3D,
  NoseToolId,
  ReconstructionResult,
  Vec3Tuple,
} from '../types/rhinoplasty';

export interface IndexedFlameMeshJson {
  vertex_count: number;
  face_count: number;
  unit: string;
  vertices: Vec3Tuple[];
  faces: [number, number, number][];
}

export interface MehmetNoseDeltaTool {
  id: string;
  label: string;
  category: 'core' | 'advanced';
  unit: string;
  min: number;
  max: number;
  indices: number[];
  deltas: Vec3Tuple[];
}

export interface MehmetNoseDeltasJson {
  schema_version: string;
  topology: string;
  vertex_count: number;
  face_count: number;
  unit: string;
  landmarks: Record<string, number>;
  tools: MehmetNoseDeltaTool[];
}

const MEHMET_TO_CANONICAL_ID: Record<string, { id: NoseToolId; sign: number }> = {
  bridge_hump: { id: 'dorsal_hump', sign: 1 },
  tip_projection: { id: 'tip_projection', sign: 1 },
  tip_rotation: { id: 'tip_rotation', sign: 1 },
  tip_width: { id: 'tip_width', sign: 1 },
  alar_width: { id: 'alar_base_width', sign: 1 },
  dorsum_width: { id: 'dorsum_width', sign: 1 },
  nose_length: { id: 'nose_length', sign: 1 },
  columella_show: { id: 'columella_show', sign: 1 },
  alar_flare: { id: 'nostril_flare', sign: 1 },
  supratip_break: { id: 'supratip_break', sign: -1 },
  // Note: radix_depth in Mehmet's v1 JSON has 0 indices -> handled by NoseDeformer anatomical RBF.
  // axis_deviation shifts straight noses laterally -> client deviation_correction handles straightening toward midline.
};

let cachedMorphTargetsPromise: Promise<Partial<Record<NoseToolId, BackendMorphTarget>> | null> | null = null;

export function convertMehmetDeltasToMorphTargets(
  nd: MehmetNoseDeltasJson,
): Partial<Record<NoseToolId, BackendMorphTarget>> {
  const out: Partial<Record<NoseToolId, BackendMorphTarget>> = {};
  for (const tool of nd.tools) {
    if (!tool.indices || tool.indices.length === 0) continue;
    const mapping = MEHMET_TO_CANONICAL_ID[tool.id];
    if (!mapping) continue;

    const maxAbs = Math.max(Math.abs(tool.min), Math.abs(tool.max), 1);
    const scalePerUnit = mapping.sign / maxAbs;
    const flatDeltas: number[] = new Array(tool.deltas.length * 3);

    for (let i = 0; i < tool.deltas.length; i++) {
      const d = tool.deltas[i];
      flatDeltas[i * 3] = d[0] * scalePerUnit;
      flatDeltas[i * 3 + 1] = d[1] * scalePerUnit;
      flatDeltas[i * 3 + 2] = d[2] * scalePerUnit;
    }

    out[mapping.id] = {
      indices: tool.indices,
      deltas_per_unit: flatDeltas,
    };
  }
  return out;
}

export async function fetchMehmetFlameMorphTargets(): Promise<
  Partial<Record<NoseToolId, BackendMorphTarget>> | null
> {
  if (!cachedMorphTargetsPromise) {
    cachedMorphTargetsPromise = fetch('/flame/nose_deltas.json')
      .then((res) => (res.ok ? (res.json() as Promise<MehmetNoseDeltasJson>) : null))
      .then((json) => (json ? convertMehmetDeltasToMorphTargets(json) : null))
      .catch(() => null);
  }
  return cachedMorphTargetsPromise;
}

function findNearestVertex(verts: Vec3Tuple[], target: Vec3Tuple): Vec3Tuple {
  let best = verts[0];
  let bestD = Infinity;
  for (let i = 0; i < verts.length; i++) {
    const v = verts[i];
    const dx = v[0] - target[0];
    const dy = v[1] - target[1];
    const dz = v[2] - target[2];
    const d = dx * dx + dy * dy + dz * dz;
    if (d < bestD) {
      bestD = d;
      best = v;
    }
  }
  return best;
}

/**
 * Computes front-facing FLAME anatomical landmarks from 5023 indexed vertices.
 * Uses verified FLAME tip index 3564 (pronasale) and front Z>0 bridge anchors.
 */
export function extractFlameLandmarksFromVertices(verts: Vec3Tuple[]): Landmarks3D {
  const tip = verts[3564] ?? verts[0];
  const [tx, ty, tz] = tip;
  return {
    glabella: findNearestVertex(verts, [tx, ty + 0.042, tz - 0.024]),
    sellion: findNearestVertex(verts, [tx, ty + 0.031, tz - 0.025]),
    rhinion: findNearestVertex(verts, [tx, ty + 0.018, tz - 0.014]),
    pronasale: [tx, ty, tz],
    subnasale: verts[3552] ?? findNearestVertex(verts, [tx, ty - 0.010, tz - 0.015]),
    upper_lip: verts[3801] ?? findNearestVertex(verts, [tx, ty - 0.022, tz - 0.016]),
    alar_left: verts[3831] ?? findNearestVertex(verts, [tx + 0.016, ty - 0.004, tz - 0.016]),
    alar_right: verts[3627] ?? findNearestVertex(verts, [tx - 0.016, ty - 0.004, tz - 0.016]),
    columella: verts[3571] ?? findNearestVertex(verts, [tx, ty - 0.006, tz - 0.008]),
  };
}

/**
 * Builds indexed BufferGeometry strictly preserving FLAME 0..5022 vertex order (no OBJLoader).
 */
export function buildIndexedFlameGroup(meshJson: IndexedFlameMeshJson): THREE.Group {
  const basePositions = new Float32Array(meshJson.vertices.length * 3);
  for (let i = 0; i < meshJson.vertices.length; i++) {
    const v = meshJson.vertices[i];
    basePositions[i * 3] = v[0];
    basePositions[i * 3 + 1] = v[1];
    basePositions[i * 3 + 2] = v[2];
  }

  const indexArray = new Uint32Array(meshJson.faces.length * 3);
  for (let i = 0; i < meshJson.faces.length; i++) {
    const f = meshJson.faces[i];
    indexArray[i * 3] = f[0];
    indexArray[i * 3 + 1] = f[1];
    indexArray[i * 3 + 2] = f[2];
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(basePositions, 3));
  geometry.setIndex(new THREE.BufferAttribute(indexArray, 1));
  geometry.computeVertexNormals();

  const material = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#e3b89c'),
    roughness: 0.74,
    metalness: 0.0,
    envMapIntensity: 0.34,
    sheen: 0.22,
    sheenRoughness: 0.85,
    sheenColor: new THREE.Color('#ffe5d6'),
    clearcoat: 0.0,
  });

  const mesh = new THREE.Mesh(geometry, material);
  mesh.name = 'FlameNeutral5023';
  mesh.castShadow = true;
  mesh.receiveShadow = true;

  const group = new THREE.Group();
  group.add(mesh);
  return group;
}

export async function loadBuiltinIndexedFlameResult(): Promise<ReconstructionResult> {
  const [meshRes, morphTargets] = await Promise.all([
    fetch('/flame/flame_neutral_indexed.json'),
    fetchMehmetFlameMorphTargets(),
  ]);
  if (!meshRes.ok) {
    throw new Error('FLAME 5023 indeksli mesh dosyası (/flame/flame_neutral_indexed.json) bulunamadı.');
  }
  const meshJson = (await meshRes.json()) as IndexedFlameMeshJson;
  const landmarks = extractFlameLandmarksFromVertices(meshJson.vertices);

  return {
    job_id: 'flame-5023-mehmet',
    source: 'flame_json',
    model_url: '/flame/flame_neutral_indexed.json',
    unit_scale_mm: 1000,
    head_center: [0, 0, 0],
    landmarks_3d: landmarks,
    morph_targets: morphTargets ?? undefined,
    timings_ms: { total: 180 },
  };
}

export async function createLocalIndexedFlameResult(file: File): Promise<ReconstructionResult> {
  const text = await file.text();
  const parsed = JSON.parse(text) as IndexedFlameMeshJson;
  if (!Array.isArray(parsed.vertices) || !Array.isArray(parsed.faces)) {
    throw new Error('Geçersiz JSON: vertices ve faces dizileri bulunamadı.');
  }
  const objectUrl = URL.createObjectURL(new Blob([text], { type: 'application/json' }));
  const morphTargets = parsed.vertices.length === 5023 ? await fetchMehmetFlameMorphTargets() : null;

  return {
    job_id: `flame-json-${Date.now()}`,
    source: 'flame_json',
    model_url: objectUrl,
    unit_scale_mm: 1000,
    head_center: [0, 0, 0],
    landmarks_3d: extractFlameLandmarksFromVertices(parsed.vertices),
    morph_targets: morphTargets ?? undefined,
    timings_ms: { total: 150 },
  };
}
