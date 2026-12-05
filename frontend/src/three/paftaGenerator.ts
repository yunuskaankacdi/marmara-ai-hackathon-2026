import * as THREE from 'three';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { jsPDF } from 'jspdf';
import {
  CAMERA_PRESETS,
  getActiveToolChanges,
  ORDERED_VIEW_IDS,
} from '../config/noseTools';
import type {
  AnatomicalMetricSnapshot,
  NoseToolValues,
  ReconstructionResult,
  ViewId,
} from '../types/rhinoplasty';

function positionCameraForView(
  camera: THREE.PerspectiveCamera,
  viewId: ViewId,
  center: THREE.Vector3,
  baseDist: number,
): void {
  const preset = CAMERA_PRESETS[viewId];
  const az = THREE.MathUtils.degToRad(preset.azimuthDeg);
  const el = THREE.MathUtils.degToRad(preset.elevationDeg);
  const dist = baseDist * preset.distanceMultiplier;

  const cosEl = Math.cos(el);
  const x = center.x + dist * cosEl * Math.sin(az);
  const y = center.y + dist * Math.sin(el);
  const z = center.z + dist * cosEl * Math.cos(az);

  camera.position.set(x, y, z);
  camera.up.set(0, 1, 0);
  camera.lookAt(center);
  camera.updateMatrixWorld();
}

function setupClinicalLighting(scene: THREE.Scene): void {
  const hemi = new THREE.HemisphereLight(0xfffaf5, 0xd8dde6, 0.66);
  scene.add(hemi);

  const keyLight = new THREE.DirectionalLight(0xfff8f0, 1.04);
  keyLight.position.set(1.3, 1.5, 2.2);
  scene.add(keyLight);

  const fillLight = new THREE.DirectionalLight(0xf3f7fc, 0.64);
  fillLight.position.set(-1.6, 0.35, 1.55);
  scene.add(fillLight);

  const basalFill = new THREE.DirectionalLight(0xfff5eb, 0.3);
  basalFill.position.set(0.0, -1.6, 1.7);
  scene.add(basalFill);

  const rimLight = new THREE.DirectionalLight(0xffffff, 0.42);
  rimLight.position.set(0, 1.4, -2.0);
  scene.add(rimLight);
}

export async function generateSixViewPaftaCanvas(params: {
  beforeGroup: THREE.Group;
  afterGroup: THREE.Group;
  boundingCenter: THREE.Vector3;
  boundingSize: THREE.Vector3;
  reconstruction: ReconstructionResult;
  values: NoseToolValues;
  metricsBefore: AnatomicalMetricSnapshot;
  metricsAfter: AnatomicalMetricSnapshot;
}): Promise<HTMLCanvasElement> {
  const {
    beforeGroup,
    afterGroup,
    boundingCenter,
    boundingSize,
    reconstruction,
    values,
    metricsBefore,
    metricsAfter,
  } = params;

  const snapW = 360;
  const snapH = 380;

  const renderer = new THREE.WebGLRenderer({
    antialias: true,
    preserveDrawingBuffer: true,
  });
  renderer.setSize(snapW, snapH);
  renderer.setPixelRatio(1);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.0;

  const pmrem = new THREE.PMREMGenerator(renderer);
  const roomEnv = new RoomEnvironment();
  const studioEnvTex = pmrem.fromScene(roomEnv, 0.04).texture;
  roomEnv.dispose();

  const sceneBefore = new THREE.Scene();
  sceneBefore.background = new THREE.Color('#f1f5f9');
  sceneBefore.environment = studioEnvTex;
  setupClinicalLighting(sceneBefore);
  const beforeClone = beforeGroup.clone(true);
  sceneBefore.add(beforeClone);

  const sceneAfter = new THREE.Scene();
  sceneAfter.background = new THREE.Color('#f1f5f9');
  sceneAfter.environment = studioEnvTex;
  setupClinicalLighting(sceneAfter);
  const afterClone = afterGroup.clone(true);
  sceneAfter.add(afterClone);

  const camera = new THREE.PerspectiveCamera(32, snapW / snapH, 0.01, 50);
  const maxDim = Math.max(boundingSize.x, boundingSize.y, boundingSize.z);
  const baseDist = (maxDim * 1.02) / Math.tan(THREE.MathUtils.degToRad(16));

  // Master report canvas (2400 x 1760)
  const canvas = document.createElement('canvas');
  canvas.width = 2400;
  canvas.height = 1760;
  const ctx = canvas.getContext('2d')!;

  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  // Header bar
  ctx.fillStyle = '#0f3d3e';
  ctx.fillRect(0, 0, canvas.width, 130);

  ctx.fillStyle = '#ffffff';
  ctx.font = 'bold 42px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif';
  ctx.fillText('KATAN 3D BURUN SİMÜLASYONU — 6 GÖRÜNÜM KARŞILAŞTIRMA PAFTASI', 64, 62);

  ctx.fillStyle = '#99f6e4';
  ctx.font = '24px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif';
  const totalSec = (reconstruction.timings_ms.total / 1000).toFixed(1);
  ctx.fillText(
    `İş Kimliği: ${reconstruction.job_id}  ·  Üretim Süresi: ${totalSec} sn  ·  Tarih: ${new Date().toLocaleString('tr-TR')}`,
    64,
    104,
  );

  // 3 columns x 2 rows of Before/After view pairs
  const cols = 3;
  const startX = 64;
  const startY = 165;
  const cardW = 736;
  const cardH = 560;
  const gapX = 32;
  const gapY = 30;

  for (let i = 0; i < ORDERED_VIEW_IDS.length; i++) {
    const viewId = ORDERED_VIEW_IDS[i];
    const preset = CAMERA_PRESETS[viewId];
    const col = i % cols;
    const row = Math.floor(i / cols);
    const cx = startX + col * (cardW + gapX);
    const cy = startY + row * (cardH + gapY);

    // Card frame
    ctx.fillStyle = '#f8fafc';
    ctx.strokeStyle = '#cbd5e1';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.roundRect(cx, cy, cardW, cardH, 16);
    ctx.fill();
    ctx.stroke();

    // Card header
    ctx.fillStyle = '#0f172a';
    ctx.font = 'bold 26px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif';
    ctx.fillText(preset.label, cx + 22, cy + 40);

    // Render Before & After
    positionCameraForView(camera, viewId, boundingCenter, baseDist);

    renderer.render(sceneBefore, camera);
    ctx.drawImage(renderer.domElement, cx + 14, cy + 60, 348, 430);

    renderer.render(sceneAfter, camera);
    ctx.drawImage(renderer.domElement, cx + 374, cy + 60, 348, 430);

    // Divider line between Before and After
    ctx.strokeStyle = '#cbd5e1';
    ctx.beginPath();
    ctx.moveTo(cx + 368, cy + 60);
    ctx.lineTo(cx + 368, cy + 490);
    ctx.stroke();

    // Badges
    ctx.fillStyle = '#334155';
    ctx.fillRect(cx + 24, cy + 502, 130, 36);
    ctx.fillStyle = '#ffffff';
    ctx.font = 'bold 20px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif';
    ctx.fillText('ÖNCESİ', cx + 48, cy + 527);

    ctx.fillStyle = '#0f766e';
    ctx.fillRect(cx + 384, cy + 502, 140, 36);
    ctx.fillStyle = '#ffffff';
    ctx.fillText('SONRASI', cx + 408, cy + 527);
  }

  studioEnvTex.dispose();
  pmrem.dispose();
  renderer.dispose();

  // Footer summary box
  const footY = 1360;
  ctx.fillStyle = '#f8fafc';
  ctx.strokeStyle = '#cbd5e1';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.roundRect(64, footY, 2272, 340, 16);
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = '#0f172a';
  ctx.font = 'bold 26px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif';
  ctx.fillText('UYGULANAN BURUN DÜZENLEMELERİ', 96, footY + 48);
  ctx.fillText('ANATOMİK ÖLÇÜMLER (ÖNCESİ → SONRASI)', 1240, footY + 48);

  const changes = getActiveToolChanges(values);
  ctx.font = '22px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif';
  if (changes.length === 0) {
    ctx.fillStyle = '#64748b';
    ctx.fillText('Henüz burun değişikliği uygulanmadı (tüm parametreler 0).', 96, footY + 95);
  } else {
    changes.slice(0, 12).forEach((item, idx) => {
      const cCol = Math.floor(idx / 6);
      const cRow = idx % 6;
      const x = 96 + cCol * 540;
      const y = footY + 94 + cRow * 38;
      ctx.fillStyle = '#1e293b';
      ctx.fillText(`• ${item.tool.label}:`, x, y);
      ctx.fillStyle = '#0f766e';
      ctx.font = 'bold 22px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif';
      ctx.fillText(item.formatted, x + 310, y);
      ctx.font = '22px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif';
    });
  }

  const metricRows = [
    ['Alın–Burun Açısı', `${metricsBefore.nasofrontalAngleDeg}°`, `${metricsAfter.nasofrontalAngleDeg}°`],
    ['Burun–Dudak Açısı', `${metricsBefore.nasolabialAngleDeg}°`, `${metricsAfter.nasolabialAngleDeg}°`],
    ['Burun Ucu Çıkıklığı', `${metricsBefore.tipProjectionMm} mm`, `${metricsAfter.tipProjectionMm} mm`],
    ['Burun Uzunluğu', `${metricsBefore.noseLengthMm} mm`, `${metricsAfter.noseLengthMm} mm`],
    ['Kanat Tabanı Genişliği', `${metricsBefore.alarBaseWidthMm} mm`, `${metricsAfter.alarBaseWidthMm} mm`],
    ['Burun Sırtı Genişliği', `${metricsBefore.dorsumWidthMm} mm`, `${metricsAfter.dorsumWidthMm} mm`],
  ];

  metricRows.forEach(([label, beforeVal, afterVal], idx) => {
    const y = footY + 94 + idx * 38;
    ctx.fillStyle = '#334155';
    ctx.fillText(label, 1240, y);
    ctx.fillStyle = '#64748b';
    ctx.fillText(beforeVal, 1620, y);
    ctx.fillStyle = '#0f766e';
    ctx.font = 'bold 22px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif';
    ctx.fillText(`→  ${afterVal}`, 1760, y);
    ctx.font = '22px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif';
  });

  return canvas;
}

export function downloadCanvasAsPng(canvas: HTMLCanvasElement, filename: string): void {
  const url = canvas.toDataURL('image/png');
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
}

export function downloadCanvasAsPdf(canvas: HTMLCanvasElement, filename: string): void {
  const imgData = canvas.toDataURL('image/jpeg', 0.94);
  const pdf = new jsPDF({
    orientation: 'landscape',
    unit: 'px',
    format: [canvas.width, canvas.height],
  });
  pdf.addImage(imgData, 'JPEG', 0, 0, canvas.width, canvas.height);
  pdf.save(filename);
}
