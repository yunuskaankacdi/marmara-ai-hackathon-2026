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

function normalizeMaterialForSkin(root: THREE.Object3D): void {
  root.traverse((child) => {
    if (child instanceof THREE.Mesh) {
      child.castShadow = true;
      child.receiveShadow = true;
      const mats = Array.isArray(child.material) ? child.material : [child.material];
      for (const m of mats) {
        if (m instanceof THREE.MeshStandardMaterial) {
          m.roughness = Math.max(m.roughness ?? 0.78, 0.72);
          m.metalness = Math.min(m.metalness ?? 0.01, 0.03);
          if (m.map) {
            m.map.colorSpace = THREE.SRGBColorSpace;
            m.map.anisotropy = 8;
          }
          m.needsUpdate = true;
        }
      }
    }
  });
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
