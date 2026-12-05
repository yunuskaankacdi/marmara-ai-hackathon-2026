import * as THREE from 'three';
import { GLTFExporter } from 'three/examples/jsm/exporters/GLTFExporter.js';
import { getActiveToolChanges, NOSE_TOOLS } from '../config/noseTools';
import type {
  AnatomicalMetricSnapshot,
  NoseToolValues,
  ReconstructionResult,
} from '../types/rhinoplasty';

function triggerDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 1500);
}

export async function exportGroupAsGlb(
  group: THREE.Group,
  filename: string,
  stripVertexColors = false,
): Promise<void> {
  const exporter = new GLTFExporter();
  const exportRoot = group.clone(true);

  const neckCaps: THREE.Object3D[] = [];
  exportRoot.traverse((child) => {
    if (child.userData?.isNeckCap) {
      neckCaps.push(child);
    }
  });
  for (const cap of neckCaps) {
    cap.parent?.remove(cap);
  }

  if (stripVertexColors) {
    exportRoot.traverse((child) => {
      if (child instanceof THREE.Mesh) {
        child.geometry = child.geometry.clone();
        if (child.geometry.getAttribute('color')) {
          child.geometry.deleteAttribute('color');
        }
        const mat = (child.material as THREE.MeshStandardMaterial).clone();
        mat.vertexColors = false;
        child.material = mat;
      }
    });
  }

  const buffer = await new Promise<ArrayBuffer>((resolve, reject) => {
    exporter.parse(
      exportRoot,
      (result) => {
        if (result instanceof ArrayBuffer) {
          resolve(result);
        } else {
          reject(new Error('GLB ikili çıktı üretilemedi.'));
        }
      },
      (err) => reject(err),
      { binary: true },
    );
  });

  triggerDownload(
    new Blob([buffer], { type: 'model/gltf-binary' }),
    filename,
  );
}

type TextureImageSource =
  | HTMLImageElement
  | HTMLCanvasElement
  | ImageBitmap
  | ImageData;

async function textureMapToPngBlob(map: THREE.Texture | null | undefined): Promise<Blob | null> {
  const img = map?.image as TextureImageSource | undefined;
  if (!img) return null;

  const width =
    img instanceof HTMLImageElement
      ? img.naturalWidth || img.width || 1024
      : (img as { width?: number }).width || 1024;
  const height =
    img instanceof HTMLImageElement
      ? img.naturalHeight || img.height || 1024
      : (img as { height?: number }).height || 1024;

  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;

  if (typeof ImageData !== 'undefined' && img instanceof ImageData) {
    ctx.putImageData(img, 0, 0);
  } else {
    ctx.drawImage(img as CanvasImageSource, 0, 0, width, height);
  }

  return await new Promise<Blob | null>((resolve) => {
    canvas.toBlob((blob) => resolve(blob), 'image/png');
  });
}

function sanitizeBaseName(name: string): string {
  return name.replace(/\.(obj|glb)$/i, '').replace(/[^a-zA-Z0-9._-]/g, '_');
}

/**
 * Exports a Three.js head group as Wavefront .OBJ + .MTL + _texture.png
 * so clinical/external 3D pipelines can inspect the deformed mesh and skin texture directly.
 */
export async function exportGroupAsObjWithTexture(
  group: THREE.Group,
  baseFilename: string,
): Promise<void> {
  group.updateMatrixWorld(true);

  const meshes: THREE.Mesh[] = [];
  group.traverse((child) => {
    if (child instanceof THREE.Mesh && child.geometry && !child.userData?.isNeckCap) {
      meshes.push(child);
    }
  });
  if (meshes.length === 0) {
    throw new Error('OBJ dışa aktarımı için geçerli bir 3D ağ bulunamadı.');
  }

  let primaryMap: THREE.Texture | null = null;
  for (const m of meshes) {
    const mat = Array.isArray(m.material) ? m.material[0] : m.material;
    if (mat && 'map' in mat && (mat as THREE.MeshStandardMaterial).map) {
      primaryMap = (mat as THREE.MeshStandardMaterial).map;
      break;
    }
  }

  const pngBlob = await textureMapToPngBlob(primaryMap);
  const flipY = primaryMap ? primaryMap.flipY : true;
  const stem = sanitizeBaseName(baseFilename);
  const mtlFilename = `${stem}.mtl`;
  const texFilename = `${stem}_texture.png`;
  const matName = 'katan_skin';

  const objLines: string[] = [
    '# Katan 3D Rhinoplasty Studio - Wavefront OBJ Export',
    `mtllib ${mtlFilename}`,
    `o ${stem}`,
    `usemtl ${matName}`,
  ];

  let vOffset = 1;
  let vtOffset = 1;
  let vnOffset = 1;
  const tmpV = new THREE.Vector3();
  const tmpN = new THREE.Vector3();
  const normalMat = new THREE.Matrix3();

  for (let mIdx = 0; mIdx < meshes.length; mIdx += 1) {
    const mesh = meshes[mIdx];
    const geom = mesh.geometry;
    const pos = geom.getAttribute('position') as THREE.BufferAttribute | undefined;
    if (!pos) continue;

    if (!geom.getAttribute('normal')) {
      geom.computeVertexNormals();
    }
    const norm = geom.getAttribute('normal') as THREE.BufferAttribute | undefined;
    const uv = geom.getAttribute('uv') as THREE.BufferAttribute | undefined;
    const index = geom.getIndex();

    if (meshes.length > 1) {
      objLines.push(`g ${mesh.name || `part_${mIdx}`}`);
    }

    normalMat.getNormalMatrix(mesh.matrixWorld);

    for (let i = 0; i < pos.count; i += 1) {
      tmpV.fromBufferAttribute(pos, i).applyMatrix4(mesh.matrixWorld);
      objLines.push(`v ${tmpV.x.toFixed(6)} ${tmpV.y.toFixed(6)} ${tmpV.z.toFixed(6)}`);
    }

    const hasUv = Boolean(uv && uv.count === pos.count);
    if (hasUv && uv) {
      for (let i = 0; i < uv.count; i += 1) {
        const u = uv.getX(i);
        const vRaw = uv.getY(i);
        // GLTF textures have flipY=false (v=0 top), whereas Wavefront OBJ expects v=0 bottom
        const objV = flipY ? vRaw : 1.0 - vRaw;
        objLines.push(`vt ${u.toFixed(6)} ${objV.toFixed(6)}`);
      }
    }

    const hasNorm = Boolean(norm && norm.count === pos.count);
    if (hasNorm && norm) {
      for (let i = 0; i < norm.count; i += 1) {
        tmpN.fromBufferAttribute(norm, i).applyMatrix3(normalMat).normalize();
        objLines.push(`vn ${tmpN.x.toFixed(6)} ${tmpN.y.toFixed(6)} ${tmpN.z.toFixed(6)}`);
      }
    }

    const fmtVert = (vi: number) => {
      const vIdx = vOffset + vi;
      const vtIdx = vtOffset + vi;
      const vnIdx = vnOffset + vi;
      if (hasUv && hasNorm) return `${vIdx}/${vtIdx}/${vnIdx}`;
      if (hasUv) return `${vIdx}/${vtIdx}`;
      if (hasNorm) return `${vIdx}//${vnIdx}`;
      return `${vIdx}`;
    };

    if (index) {
      for (let i = 0; i + 2 < index.count; i += 3) {
        const a = index.getX(i);
        const b = index.getX(i + 1);
        const c = index.getX(i + 2);
        objLines.push(`f ${fmtVert(a)} ${fmtVert(b)} ${fmtVert(c)}`);
      }
    } else {
      for (let i = 0; i + 2 < pos.count; i += 3) {
        objLines.push(`f ${fmtVert(i)} ${fmtVert(i + 1)} ${fmtVert(i + 2)}`);
      }
    }

    vOffset += pos.count;
    if (hasUv && uv) vtOffset += uv.count;
    if (hasNorm && norm) vnOffset += norm.count;
  }

  const mtlLines = [
    '# Katan 3D Rhinoplasty Studio - Material',
    `newmtl ${matName}`,
    'Ka 1.000 1.000 1.000',
    pngBlob ? 'Kd 1.000 1.000 1.000' : 'Kd 0.855 0.675 0.560',
    'Ks 0.080 0.080 0.080',
    'Ns 24.0',
    'd 1.0',
    'illum 2',
  ];
  if (pngBlob) {
    mtlLines.push(`map_Kd ${texFilename}`);
  }

  triggerDownload(
    new Blob([`${objLines.join('\n')}\n`], { type: 'text/plain;charset=utf-8' }),
    `${stem}.obj`,
  );
  setTimeout(() => {
    triggerDownload(
      new Blob([`${mtlLines.join('\n')}\n`], { type: 'text/plain;charset=utf-8' }),
      mtlFilename,
    );
  }, 180);
  if (pngBlob) {
    setTimeout(() => {
      triggerDownload(pngBlob, texFilename);
    }, 360);
  }
}

export function exportChangesJson(
  reconstruction: ReconstructionResult,
  values: NoseToolValues,
  metricsBefore: AnatomicalMetricSnapshot,
  metricsAfter: AnatomicalMetricSnapshot,
): void {
  const activeChanges = getActiveToolChanges(values).map(({ tool, value, formatted }) => ({
    id: tool.id,
    label: tool.label,
    tier: tool.tier,
    value,
    unit: tool.unit,
    formatted,
  }));

  const payload = {
    schema_version: '1.0',
    team: 'Katan',
    job_id: reconstruction.job_id,
    source: reconstruction.source,
    exported_at: new Date().toISOString(),
    unit_scale_mm: reconstruction.unit_scale_mm,
    timings_ms: reconstruction.timings_ms,
    video_frames_used: reconstruction.video_frames_used ?? 0,
    applied_changes: activeChanges,
    all_parameters: NOSE_TOOLS.map((t) => ({
      id: t.id,
      label: t.label,
      tier: t.tier,
      value: values[t.id],
      unit: t.unit,
    })),
    metrics_before: metricsBefore,
    metrics_after: metricsAfter,
    metrics_delta: {
      nasofrontalAngleDeg: Number(
        (metricsAfter.nasofrontalAngleDeg - metricsBefore.nasofrontalAngleDeg).toFixed(1),
      ),
      nasolabialAngleDeg: Number(
        (metricsAfter.nasolabialAngleDeg - metricsBefore.nasolabialAngleDeg).toFixed(1),
      ),
      tipProjectionMm: Number(
        (metricsAfter.tipProjectionMm - metricsBefore.tipProjectionMm).toFixed(1),
      ),
      noseLengthMm: Number((metricsAfter.noseLengthMm - metricsBefore.noseLengthMm).toFixed(1)),
      dorsumWidthMm: Number((metricsAfter.dorsumWidthMm - metricsBefore.dorsumWidthMm).toFixed(1)),
      alarBaseWidthMm: Number(
        (metricsAfter.alarBaseWidthMm - metricsBefore.alarBaseWidthMm).toFixed(1),
      ),
      columellaBridgeMm: Number(
        (metricsAfter.columellaBridgeMm - metricsBefore.columellaBridgeMm).toFixed(1),
      ),
      midlineDeviationMm: Number(
        (metricsAfter.midlineDeviationMm - metricsBefore.midlineDeviationMm).toFixed(1),
      ),
    },
  };

  const jsonStr = JSON.stringify(payload, null, 2);
  triggerDownload(
    new Blob([jsonStr], { type: 'application/json;charset=utf-8' }),
    `katan_burun_degisiklikleri_${reconstruction.job_id}.json`,
  );
}
