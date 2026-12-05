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
