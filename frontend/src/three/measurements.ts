import * as THREE from 'three';
import type {
  AnatomicalMetricSnapshot,
  Landmarks3D,
  NoseToolValues,
  ProjectedLabelBadge,
  ProjectedLineSegment,
  Vec3Tuple,
} from '../types/rhinoplasty';

function dist3Mm(a: Vec3Tuple, b: Vec3Tuple, unitScaleMm: number): number {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) * unitScaleMm;
}

/** Computes angle ABC in degrees in the sagittal (Y-Z) plane */
function sagittalAngleDeg(a: Vec3Tuple, vertex: Vec3Tuple, c: Vec3Tuple): number {
  const vy1 = a[1] - vertex[1];
  const vz1 = a[2] - vertex[2];
  const vy2 = c[1] - vertex[1];
  const vz2 = c[2] - vertex[2];
  const len1 = Math.hypot(vy1, vz1);
  const len2 = Math.hypot(vy2, vz2);
  if (len1 < 1e-6 || len2 < 1e-6) return 0;
  const cos = THREE.MathUtils.clamp((vy1 * vy2 + vz1 * vz2) / (len1 * len2), -1, 1);
  return (Math.acos(cos) * 180) / Math.PI;
}

export function computeAnatomicalMetrics(
  landmarks: Landmarks3D,
  unitScaleMm: number,
  toolValues?: NoseToolValues,
): AnatomicalMetricSnapshot {
  const nasofrontalAngleDeg = sagittalAngleDeg(
    landmarks.glabella,
    landmarks.sellion,
    landmarks.pronasale,
  );

  const rawCol = landmarks.columella ?? landmarks.pronasale;
  const columellaRef =
    dist3Mm(rawCol, landmarks.subnasale, unitScaleMm) > 2.0
      ? rawCol
      : landmarks.pronasale;
  const nasolabialAngleDeg = sagittalAngleDeg(
    columellaRef,
    landmarks.subnasale,
    landmarks.upper_lip,
  );

  const tipProjectionMm =
    (landmarks.pronasale[2] - landmarks.subnasale[2]) * unitScaleMm;
  const noseLengthMm = dist3Mm(landmarks.sellion, landmarks.pronasale, unitScaleMm);
  const alarBaseWidthMm = dist3Mm(landmarks.alar_left, landmarks.alar_right, unitScaleMm);
  const columellaBridgeMm = dist3Mm(landmarks.subnasale, landmarks.pronasale, unitScaleMm);

  const baseDorsumMm = 14.5 + (toolValues?.dorsum_width ?? 0);
  const midlineX = (landmarks.glabella[0] + landmarks.upper_lip[0]) * 0.5;
  const midlineDeviationMm =
    Math.abs(landmarks.rhinion[0] - midlineX) * unitScaleMm;

  return {
    nasofrontalAngleDeg: Number(nasofrontalAngleDeg.toFixed(1)),
    nasolabialAngleDeg: Number(nasolabialAngleDeg.toFixed(1)),
    tipProjectionMm: Number(tipProjectionMm.toFixed(1)),
    noseLengthMm: Number(noseLengthMm.toFixed(1)),
    dorsumWidthMm: Number(baseDorsumMm.toFixed(1)),
    alarBaseWidthMm: Number(alarBaseWidthMm.toFixed(1)),
    columellaBridgeMm: Number(columellaBridgeMm.toFixed(1)),
    midlineDeviationMm: Number(midlineDeviationMm.toFixed(1)),
  };
}

function projectToViewport(
  pt: Vec3Tuple,
  camera: THREE.Camera,
  vpLeft: number,
  vpTop: number,
  vpWidth: number,
  vpHeight: number,
): { x: number; y: number } {
  const v = new THREE.Vector3(pt[0], pt[1], pt[2]).project(camera);
  return {
    x: vpLeft + (v.x * 0.5 + 0.5) * vpWidth,
    y: vpTop + (-v.y * 0.5 + 0.5) * vpHeight,
  };
}

export function buildMeasurementOverlay(
  landmarks: Landmarks3D,
  metrics: AnatomicalMetricSnapshot,
  camera: THREE.PerspectiveCamera,
  vpLeft: number,
  vpTop: number,
  vpWidth: number,
  vpHeight: number,
): { lines: ProjectedLineSegment[]; badges: ProjectedLabelBadge[] } {
  camera.updateMatrixWorld();

  // Determine dominant camera viewing angle relative to +Z front
  const dir = new THREE.Vector3();
  camera.getWorldPosition(dir);
  const absX = Math.abs(dir.x);
  const absZ = Math.abs(dir.z);
  const isBottom = dir.y < -Math.hypot(dir.x, dir.z) * 0.7;
  const isProfile = !isBottom && absX > absZ * 1.15;

  const pGlabella = projectToViewport(landmarks.glabella, camera, vpLeft, vpTop, vpWidth, vpHeight);
  const pSellion = projectToViewport(landmarks.sellion, camera, vpLeft, vpTop, vpWidth, vpHeight);
  const pPronasale = projectToViewport(landmarks.pronasale, camera, vpLeft, vpTop, vpWidth, vpHeight);
  const pSubnasale = projectToViewport(landmarks.subnasale, camera, vpLeft, vpTop, vpWidth, vpHeight);
  const pUpperLip = projectToViewport(landmarks.upper_lip, camera, vpLeft, vpTop, vpWidth, vpHeight);
  const pAlarL = projectToViewport(landmarks.alar_left, camera, vpLeft, vpTop, vpWidth, vpHeight);
  const pAlarR = projectToViewport(landmarks.alar_right, camera, vpLeft, vpTop, vpWidth, vpHeight);

  const lines: ProjectedLineSegment[] = [];
  const badges: ProjectedLabelBadge[] = [];

  if (isProfile) {
    // Nasofrontal angle (glabella - sellion - pronasale)
    lines.push({
      id: 'glabella-sellion',
      label: 'Alın–Burun Açısı',
      valueText: `${metrics.nasofrontalAngleDeg}°`,
      x1: pGlabella.x,
      y1: pGlabella.y,
      x2: pSellion.x,
      y2: pSellion.y,
      color: '#0ea5e9',
    });
    lines.push({
      id: 'nose-length',
      label: 'Burun Uzunluğu',
      valueText: `${metrics.noseLengthMm} mm`,
      x1: pSellion.x,
      y1: pSellion.y,
      x2: pPronasale.x,
      y2: pPronasale.y,
      color: '#0ea5e9',
    });

    // Nasolabial angle (pronasale - subnasale - upper_lip)
    lines.push({
      id: 'tip-proj',
      label: 'Uç Çıkıklığı',
      valueText: `${metrics.tipProjectionMm} mm`,
      x1: pSubnasale.x,
      y1: pSubnasale.y,
      x2: pPronasale.x,
      y2: pPronasale.y,
      color: '#10b981',
      dashed: true,
    });
    lines.push({
      id: 'nasolabial-lip',
      label: 'Burun–Dudak Açısı',
      valueText: `${metrics.nasolabialAngleDeg}°`,
      x1: pSubnasale.x,
      y1: pSubnasale.y,
      x2: pUpperLip.x,
      y2: pUpperLip.y,
      color: '#f59e0b',
    });

    const profileBadges: ProjectedLabelBadge[] = [
      {
        id: 'b-nf',
        text: `Alın–Burun: ${metrics.nasofrontalAngleDeg}°`,
        x: pSellion.x + (dir.x < 0 ? 14 : -140),
        y: pSellion.y - 22,
        color: '#0ea5e9',
      },
      {
        id: 'b-len',
        text: `Uzunluk: ${metrics.noseLengthMm} mm`,
        x: (pSellion.x + pPronasale.x) * 0.5 + (dir.x < 0 ? 16 : -130),
        y: (pSellion.y + pPronasale.y) * 0.5 - 8,
        color: '#0ea5e9',
      },
      {
        id: 'b-proj',
        text: `Çıkıklık: ${metrics.tipProjectionMm} mm`,
        x: pPronasale.x + (dir.x < 0 ? 18 : -135),
        y: pPronasale.y + 8,
        color: '#10b981',
      },
      {
        id: 'b-nl',
        text: `Burun–Dudak: ${metrics.nasolabialAngleDeg}°`,
        x: pSubnasale.x + (dir.x < 0 ? 18 : -150),
        y: pUpperLip.y + 26,
        color: '#f59e0b',
      },
    ];
    for (let i = 1; i < profileBadges.length; i++) {
      if (profileBadges[i].y < profileBadges[i - 1].y + 26) {
        profileBadges[i].y = profileBadges[i - 1].y + 26;
      }
    }
    badges.push(...profileBadges);
  } else if (isBottom) {
    // Basal view: alar base width & columella bridge
    lines.push({
      id: 'alar-width',
      label: 'Kanat Tabanı',
      valueText: `${metrics.alarBaseWidthMm} mm`,
      x1: pAlarL.x,
      y1: pAlarL.y,
      x2: pAlarR.x,
      y2: pAlarR.y,
      color: '#0ea5e9',
    });
    lines.push({
      id: 'columella-bridge',
      label: 'Delikler Arası Köprü',
      valueText: `${metrics.columellaBridgeMm} mm`,
      x1: pSubnasale.x,
      y1: pSubnasale.y,
      x2: pPronasale.x,
      y2: pPronasale.y,
      color: '#10b981',
    });

    badges.push(
      {
        id: 'b-alar',
        text: `Kanat Tabanı: ${metrics.alarBaseWidthMm} mm`,
        x: (pAlarL.x + pAlarR.x) * 0.5 - 70,
        y: Math.max(pAlarL.y, pAlarR.y) + 22,
        color: '#0ea5e9',
      },
      {
        id: 'b-col',
        text: `Köprü: ${metrics.columellaBridgeMm} mm`,
        x: pPronasale.x + 14,
        y: (pSubnasale.y + pPronasale.y) * 0.5,
        color: '#10b981',
      },
    );
  } else {
    // Front / oblique view: facial midline + alar base + dorsum width
    lines.push({
      id: 'midline',
      label: 'Yüz Orta Çizgisi',
      valueText: `Sapma: ${metrics.midlineDeviationMm} mm`,
      x1: pGlabella.x,
      y1: pGlabella.y - 16,
      x2: pUpperLip.x,
      y2: pUpperLip.y + 20,
      color: '#0ea5e9',
      dashed: true,
    });
    lines.push({
      id: 'alar-front',
      label: 'Kanat Tabanı Genişliği',
      valueText: `${metrics.alarBaseWidthMm} mm`,
      x1: pAlarL.x,
      y1: pAlarL.y,
      x2: pAlarR.x,
      y2: pAlarR.y,
      color: '#10b981',
    });

    const dorsumMidX = (pSellion.x + pPronasale.x) * 0.5;
    const dorsumMidY = (pSellion.y + pPronasale.y) * 0.5;
    const halfDorsumPx = Math.max(10, Math.abs(pAlarL.x - pAlarR.x) * 0.24);
    lines.push({
      id: 'dorsum-front',
      label: 'Sırt Genişliği',
      valueText: `${metrics.dorsumWidthMm} mm`,
      x1: dorsumMidX - halfDorsumPx,
      y1: dorsumMidY,
      x2: dorsumMidX + halfDorsumPx,
      y2: dorsumMidY,
      color: '#f59e0b',
    });

    badges.push(
      {
        id: 'b-mid',
        text: `Orta Çizgi Sapması: ${metrics.midlineDeviationMm} mm`,
        x: pGlabella.x + 12,
        y: pGlabella.y - 10,
        color: '#0ea5e9',
      },
      {
        id: 'b-dorsum-w',
        text: `Sırt Genişliği: ${metrics.dorsumWidthMm} mm`,
        x: dorsumMidX + halfDorsumPx + 10,
        y: dorsumMidY + 4,
        color: '#f59e0b',
      },
      {
        id: 'b-alar-w',
        text: `Kanat Tabanı: ${metrics.alarBaseWidthMm} mm`,
        x: (pAlarL.x + pAlarR.x) * 0.5 - 70,
        y: Math.max(pAlarL.y, pAlarR.y) + 24,
        color: '#10b981',
      },
    );
  }

  // Clamp badge X within viewport so badges never clip off mobile or split-screen edges
  const clampedBadges = badges.map((b) => {
    const approxW = b.text.length * 6.8 + 16;
    const minX = vpLeft + 10;
    const maxX = Math.max(minX, vpLeft + vpWidth - approxW - 8);
    return {
      ...b,
      x: THREE.MathUtils.clamp(b.x, minX, maxX),
      y: THREE.MathUtils.clamp(b.y, vpTop + 20, vpTop + vpHeight - 16),
    };
  });

  return { lines, badges: clampedBadges };
}
