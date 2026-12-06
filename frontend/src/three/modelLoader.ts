import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import type {
  BackendMorphTarget,
  Landmarks3D,
  NoseToolId,
  ReconstructionResult,
} from '../types/rhinoplasty';
import { createDemoHeadBundle } from './createDemoHead';
import {
  buildIndexedFlameGroup,
  extractFlameLandmarksFromVertices,
  fetchMehmetFlameMorphTargets,
  type IndexedFlameMeshJson,
} from './mehmetFlameLoader';
import { estimateLandmarksFromMesh } from './noseDeformer';

export interface LoadedHeadPair {
  beforeGroup: THREE.Group;
  afterGroup: THREE.Group;
  afterMesh: THREE.Mesh;
  beforeMesh: THREE.Mesh;
  boundingCenter: THREE.Vector3;
  boundingSize: THREE.Vector3;
  unitScaleMm: number;
  landmarks: Landmarks3D;
  morphTargets?: Partial<Record<NoseToolId, BackendMorphTarget>>;
}

function findPrimaryMesh(root: THREE.Object3D): THREE.Mesh | null {
  let bestMesh: THREE.Mesh | null = null;
  let bestCount = -1;
  root.traverse((child) => {
    if (child instanceof THREE.Mesh && child.geometry) {
      const pos = child.geometry.getAttribute('position');
      if (pos && pos.count > bestCount) {
        bestCount = pos.count;
        bestMesh = child;
      }
    }
  });
  return bestMesh;
}

function cloneMeshDeep(sourceRoot: THREE.Object3D): THREE.Group {
  const clone = sourceRoot.clone(true);
  clone.traverse((child) => {
    if (child instanceof THREE.Mesh) {
      child.geometry = child.geometry.clone();
      if (Array.isArray(child.material)) {
        child.material = child.material.map((m) => m.clone());
      } else if (child.material) {
        child.material = child.material.clone();
      }
    }
  });
  return clone as THREE.Group;
}

function bakeWorldTransforms(root: THREE.Object3D): void {
  root.updateMatrixWorld(true);
  root.traverse((child) => {
    if (child instanceof THREE.Mesh && child.geometry) {
      child.geometry = child.geometry.clone();
      child.geometry.applyMatrix4(child.matrixWorld);
    }
  });
  root.traverse((child) => {
    child.position.set(0, 0, 0);
    child.quaternion.identity();
    child.scale.set(1, 1, 1);
    child.updateMatrix();
  });
  root.updateMatrixWorld(true);
}

function upgradeToClinicalSkinMaterial(mat: THREE.Material, keepDoubleSide = false): THREE.Material {
  if (!(mat instanceof THREE.MeshStandardMaterial)) {
    return mat;
  }
  const phys = new THREE.MeshPhysicalMaterial({
    name: mat.name,
    color: mat.color.clone(),
    map: mat.map,
    normalMap: mat.normalMap,
    roughnessMap: mat.roughnessMap,
    aoMap: mat.aoMap,
    roughness: Math.max(mat.roughness ?? 0.84, 0.84),
    metalness: 0.0,
    envMapIntensity: 0.14,
    sheen: 0.10,
    sheenRoughness: 0.92,
    sheenColor: new THREE.Color('#ffe5d6'),
    clearcoat: 0.0,
    side: keepDoubleSide ? THREE.DoubleSide : THREE.FrontSide,
    depthWrite: true,
    depthTest: true,
    vertexColors: mat.vertexColors,
  });
  if (phys.map) {
    phys.map.colorSpace = THREE.SRGBColorSpace;
    phys.map.anisotropy = 8;
  }
  phys.needsUpdate = true;
  mat.dispose();
  return phys;
}

function enforceFrontSideDepth(mat: THREE.Material, keepDoubleSide = false): THREE.Material {
  const upgraded = upgradeToClinicalSkinMaterial(mat, keepDoubleSide);
  upgraded.side = keepDoubleSide ? THREE.DoubleSide : THREE.FrontSide;
  upgraded.depthWrite = true;
  upgraded.depthTest = true;
  upgraded.needsUpdate = true;
  return upgraded;
}

function normalizeMaterialForSkin(root: THREE.Object3D): void {
  root.traverse((child) => {
    if (child instanceof THREE.Mesh) {
      child.castShadow = true;
      child.receiveShadow = true;
      const isHair = child.name === 'KatanHair';
      if (Array.isArray(child.material)) {
        child.material = child.material.map((m) =>
          enforceFrontSideDepth(m, isHair || m.name === 'HairMaterial')
        );
      } else if (child.material) {
        child.material = enforceFrontSideDepth(
          child.material,
          isHair || child.material.name === 'HairMaterial'
        );
      }
    }
  });
}

/**
 * Adds a separate visual bust-base cap over open-shell neck rims (e.g. FLAME 5023)
 * so Alt (Basal) view doesn't expose a dark hollow throat interior, while keeping
 * the primary mesh's exact 0..5022 vertex topology untouched.
 */
function attachNeckBaseCap(root: THREE.Object3D, primary: THREE.Mesh): void {
  const geom = primary.geometry;
  const posAttr = geom.getAttribute('position') as THREE.BufferAttribute | undefined;
  const indexAttr = geom.getIndex();
  if (!posAttr || !indexAttr) return;

  geom.computeBoundingBox();
  const box = geom.boundingBox;
  if (!box) return;
  const size = new THREE.Vector3();
  box.getSize(size);
  const rimCutoffY = box.min.y + size.y * 0.22;

  const edgeCounts = new Map<string, { a: number; b: number; count: number }>();
  for (let i = 0; i + 2 < indexAttr.count; i += 3) {
    const tri = [indexAttr.getX(i), indexAttr.getX(i + 1), indexAttr.getX(i + 2)];
    for (let e = 0; e < 3; e++) {
      const a = tri[e];
      const b = tri[(e + 1) % 3];
      const lo = Math.min(a, b);
      const hi = Math.max(a, b);
      const key = `${lo}_${hi}`;
      const prev = edgeCounts.get(key);
      if (prev) {
        prev.count += 1;
      } else {
        edgeCounts.set(key, { a, b, count: 1 });
      }
    }
  }

  const neckEdges: Array<[number, number]> = [];
  const neckVertSet = new Set<number>();
  for (const entry of edgeCounts.values()) {
    if (entry.count !== 1) continue;
    const ya = posAttr.getY(entry.a);
    const yb = posAttr.getY(entry.b);
    if (ya < rimCutoffY && yb < rimCutoffY) {
      neckEdges.push([entry.a, entry.b]);
      neckVertSet.add(entry.a);
      neckVertSet.add(entry.b);
    }
  }
  if (neckEdges.length < 8 || neckVertSet.size < 8) return;

  let cx = 0;
  let cy = 0;
  let cz = 0;
  const uvAttr = geom.getAttribute('uv') as THREE.BufferAttribute | undefined;
  let cu = 0;
  let cv = 0;
  for (const vi of neckVertSet) {
    cx += posAttr.getX(vi);
    cy += posAttr.getY(vi);
    cz += posAttr.getZ(vi);
    if (uvAttr) {
      cu += uvAttr.getX(vi);
      cv += uvAttr.getY(vi);
    }
  }
  const nRim = neckVertSet.size;
  cx /= nRim;
  cy = cy / nRim - size.y * 0.012;
  cz /= nRim;
  cu /= nRim;
  cv /= nRim;

  const positions = new Float32Array(neckEdges.length * 9);
  const uvs = uvAttr ? new Float32Array(neckEdges.length * 6) : null;
  for (let i = 0; i < neckEdges.length; i++) {
    const [a, b] = neckEdges[i];
    const pOff = i * 9;
    // Reverse edge orientation (b -> a -> center) so cap normal faces outward/downward
    positions[pOff] = posAttr.getX(b);
    positions[pOff + 1] = posAttr.getY(b);
    positions[pOff + 2] = posAttr.getZ(b);
    positions[pOff + 3] = posAttr.getX(a);
    positions[pOff + 4] = posAttr.getY(a);
    positions[pOff + 5] = posAttr.getZ(a);
    positions[pOff + 6] = cx;
    positions[pOff + 7] = cy;
    positions[pOff + 8] = cz;

    if (uvAttr && uvs) {
      const uOff = i * 6;
      uvs[uOff] = uvAttr.getX(b);
      uvs[uOff + 1] = uvAttr.getY(b);
      uvs[uOff + 2] = uvAttr.getX(a);
      uvs[uOff + 3] = uvAttr.getY(a);
      uvs[uOff + 4] = cu;
      uvs[uOff + 5] = cv;
    }
  }

  const capGeom = new THREE.BufferGeometry();
  capGeom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  if (uvs) {
    capGeom.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  }
  capGeom.computeVertexNormals();

  const srcMat = Array.isArray(primary.material) ? primary.material[0] : primary.material;
  const srcStd = srcMat instanceof THREE.MeshStandardMaterial ? srcMat : null;
  const capMat = new THREE.MeshStandardMaterial({
    color: srcStd?.map ? new THREE.Color('#cfc2ba') : new THREE.Color('#cca389'),
    map: srcStd?.map ?? null,
    roughness: 0.9,
    metalness: 0.0,
    envMapIntensity: 0.22,
    side: THREE.DoubleSide,
  });

  const capMesh = new THREE.Mesh(capGeom, capMat);
  capMesh.name = 'KatanNeckCap';
  capMesh.userData.isNeckCap = true;
  capMesh.receiveShadow = true;
  root.add(capMesh);
}

function resolveMeshLandmarks(mesh: THREE.Mesh, unitScaleMm: number): Landmarks3D {
  const posAttr = mesh.geometry.getAttribute('position') as THREE.BufferAttribute | undefined;
  if (posAttr && posAttr.count === 5023 && Math.abs(unitScaleMm - 1000) < 1) {
    const verts: [number, number, number][] = new Array(posAttr.count);
    for (let i = 0; i < posAttr.count; i++) {
      verts[i] = [posAttr.getX(i), posAttr.getY(i), posAttr.getZ(i)];
    }
    return extractFlameLandmarksFromVertices(verts);
  }
  return estimateLandmarksFromMesh(mesh, unitScaleMm);
}

export async function loadHeadPairFromResult(
  result: ReconstructionResult,
): Promise<LoadedHeadPair> {
  if (result.source === 'demo') {
    const { sceneGroup } = createDemoHeadBundle();
    const beforeGroup = cloneMeshDeep(sceneGroup);
    const afterGroup = cloneMeshDeep(sceneGroup);
    const beforeMesh = findPrimaryMesh(beforeGroup)!;
    const afterMesh = findPrimaryMesh(afterGroup)!;

    const box = new THREE.Box3().setFromObject(beforeGroup);
    const boundingCenter = new THREE.Vector3();
    const boundingSize = new THREE.Vector3();
    box.getCenter(boundingCenter);
    box.getSize(boundingSize);

    return {
      beforeGroup,
      afterGroup,
      beforeMesh,
      afterMesh,
      boundingCenter,
      boundingSize,
      unitScaleMm: result.unit_scale_mm,
      landmarks: result.landmarks_3d,
    };
  }

  if (result.source === 'flame_json') {
    const res = await fetch(result.model_url);
    if (!res.ok) {
      throw new Error('FLAME 5023 JSON modeli yüklenemedi.');
    }
    const meshJson = (await res.json()) as IndexedFlameMeshJson;
    const root = buildIndexedFlameGroup(meshJson);
    const primaryFlame = findPrimaryMesh(root);
    if (primaryFlame) {
      attachNeckBaseCap(root, primaryFlame);
    }

    const beforeGroup = cloneMeshDeep(root);
    const afterGroup = cloneMeshDeep(root);
    const beforeMesh = findPrimaryMesh(beforeGroup)!;
    const afterMesh = findPrimaryMesh(afterGroup)!;

    const box = new THREE.Box3().setFromObject(beforeGroup);
    const boundingCenter = new THREE.Vector3();
    const boundingSize = new THREE.Vector3();
    box.getCenter(boundingCenter);
    box.getSize(boundingSize);

    const morphTargets =
      result.morph_targets ??
      (meshJson.vertices.length === 5023 ? (await fetchMehmetFlameMorphTargets()) ?? undefined : undefined);

    return {
      beforeGroup,
      afterGroup,
      beforeMesh,
      afterMesh,
      boundingCenter,
      boundingSize,
      unitScaleMm: result.unit_scale_mm || 1000,
      landmarks: result.landmarks_3d ?? extractFlameLandmarksFromVertices(meshJson.vertices),
      morphTargets,
    };
  }

  const loader = new GLTFLoader();
  const gltf = await loader.loadAsync(result.model_url);
  const root = gltf.scene;
  bakeWorldTransforms(root);
  normalizeMaterialForSkin(root);

  const primary = findPrimaryMesh(root);
  if (!primary) {
    throw new Error('GLB dosyası içinde geçerli bir 3D yüz ağı bulunamadı.');
  }

  // Ensure smooth vertex normals
  if (!primary.geometry.getAttribute('normal')) {
    primary.geometry.computeVertexNormals();
  }

  attachNeckBaseCap(root, primary);

  // Auto-detect unit scale if model bounding box looks like mm (~150-300) vs meters (~0.15-0.30)
  const rawBox = new THREE.Box3().setFromObject(root);
  const rawSize = new THREE.Vector3();
  rawBox.getSize(rawSize);
  const maxDim = Math.max(rawSize.x, rawSize.y, rawSize.z);
  const detectedScaleMm = result.unit_scale_mm || (maxDim > 10 ? 1 : 1000);

  const beforeGroup = cloneMeshDeep(root);
  const afterGroup = cloneMeshDeep(root);
  const beforeMesh = findPrimaryMesh(beforeGroup)!;
  const afterMesh = findPrimaryMesh(afterGroup)!;

  const boundingCenter = new THREE.Vector3();
  rawBox.getCenter(boundingCenter);

  const landmarks =
    result.landmarks_3d ?? resolveMeshLandmarks(afterMesh, detectedScaleMm);

  const vertexCount = afterMesh.geometry.getAttribute('position')?.count ?? 0;
  const morphTargets =
    result.morph_targets ??
    (vertexCount === 5023 && Math.abs(detectedScaleMm - 1000) < 1
      ? (await fetchMehmetFlameMorphTargets()) ?? undefined
      : undefined);

  return {
    beforeGroup,
    afterGroup,
    beforeMesh,
    afterMesh,
    boundingCenter,
    boundingSize: rawSize,
    unitScaleMm: detectedScaleMm,
    landmarks,
    morphTargets,
  };
}

export async function createLocalGlbReconstructionResult(
  file: File,
): Promise<ReconstructionResult> {
  const objectUrl = URL.createObjectURL(file);
  const loader = new GLTFLoader();
  const gltf = await loader.loadAsync(objectUrl);
  bakeWorldTransforms(gltf.scene);
  const primary = findPrimaryMesh(gltf.scene);
  if (!primary) {
    URL.revokeObjectURL(objectUrl);
    throw new Error('Yüklenen GLB dosyasında mesh bulunamadı.');
  }

  const box = new THREE.Box3().setFromObject(gltf.scene);
  const size = new THREE.Vector3();
  const center = new THREE.Vector3();
  box.getSize(size);
  box.getCenter(center);

  const maxDim = Math.max(size.x, size.y, size.z);
  const unitScaleMm = maxDim > 10 ? 1 : 1000;
  const landmarks = resolveMeshLandmarks(primary, unitScaleMm);

  return {
    job_id: `local-${Date.now()}`,
    source: 'local_glb',
    model_url: objectUrl,
    unit_scale_mm: unitScaleMm,
    head_center: [center.x, center.y, center.z],
    landmarks_3d: landmarks,
    timings_ms: { total: 450 },
  };
}