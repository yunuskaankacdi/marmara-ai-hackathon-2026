import * as THREE from 'three';
import type {
  BackendMorphTarget,
  DeformerMode,
  Landmarks3D,
  NoseToolId,
  NoseToolValues,
  Vec3Tuple,
} from '../types/rhinoplasty';

function wendlandOrGaussian(dist: number, sigma: number, cutoff: number): number {
  if (dist >= cutoff) return 0;
  const g = Math.exp(-(dist * dist) / (2 * sigma * sigma));
  const t = 1 - (dist * dist) / (cutoff * cutoff);
  return g * t * t;
}

function smoothstepRange(edge0: number, edge1: number, x: number): number {
  const t = THREE.MathUtils.clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

function clampVecLength(x: number, y: number, z: number, maxLen: number): [number, number, number] {
  const len = Math.hypot(x, y, z);
  if (len <= maxLen || len === 0) return [x, y, z];
  const s = maxLen / len;
  return [x * s, y * s, z * s];
}

export class NoseDeformer {
  public readonly mesh: THREE.Mesh;
  public readonly basePositions: Float32Array;
  public readonly baseColors: Float32Array | null;
  public readonly unitScaleMm: number;
  public readonly baseLandmarks: Landmarks3D;
  public readonly morphTargets?: Partial<Record<NoseToolId, BackendMorphTarget>>;
  public readonly vertexDisplacementMm: Float32Array;
  public maxDisplacementMm = 0;

  private readonly vertexCount: number;
  private readonly hadVertexColors: boolean;
  private readonly midlineX: number;
  private readonly dorsalDir: THREE.Vector3;
  private readonly dorsalNormal: THREE.Vector3;
  private readonly tipPivot: THREE.Vector3;
  private readonly supratipPoint: THREE.Vector3;
  private readonly columellaPoint: THREE.Vector3;
  private readonly rhinionDeviationMm: number;
  private readonly landmarkNearestIdx: Partial<Record<keyof Landmarks3D, number>> = {};

  constructor(
    mesh: THREE.Mesh,
    unitScaleMm: number,
    baseLandmarks: Landmarks3D,
    morphTargets?: Partial<Record<NoseToolId, BackendMorphTarget>>,
  ) {
    this.mesh = mesh;
    this.unitScaleMm = unitScaleMm || 1000;
    this.baseLandmarks = baseLandmarks;
    this.morphTargets = morphTargets;

    const geom = mesh.geometry;
    const posAttr = geom.getAttribute('position') as THREE.BufferAttribute;
    this.basePositions = new Float32Array(posAttr.array as ArrayLike<number>);
    this.vertexCount = posAttr.count;
    this.vertexDisplacementMm = new Float32Array(this.vertexCount);

    const existingColors = geom.getAttribute('color') as THREE.BufferAttribute | undefined;
    if (existingColors) {
      this.hadVertexColors = true;
      this.baseColors = new Float32Array(existingColors.array as ArrayLike<number>);
    } else {
      this.hadVertexColors = false;
      this.baseColors = null;
    }

    // Anatomical basis derived from landmarks
    this.midlineX = (baseLandmarks.glabella[0] + baseLandmarks.upper_lip[0]) * 0.5;

    const sellion = new THREE.Vector3(...baseLandmarks.sellion);
    const pronasale = new THREE.Vector3(...baseLandmarks.pronasale);
    const subnasale = new THREE.Vector3(...baseLandmarks.subnasale);
    const rhinion = new THREE.Vector3(...baseLandmarks.rhinion);

    this.dorsalDir = new THREE.Vector3().subVectors(pronasale, sellion).normalize();
    // Dorsal normal points anteriorly (+Z) and slightly superiorly (+Y), perpendicular to dorsal bridge in YZ plane
    this.dorsalNormal = new THREE.Vector3(0, -this.dorsalDir.z, this.dorsalDir.y).normalize();
    if (this.dorsalNormal.z < 0) {
      this.dorsalNormal.negate();
    }

    // Anatomical rotation pivot slightly posterior to subnasale
    const mm = 1 / this.unitScaleMm;
    this.tipPivot = new THREE.Vector3(
      this.midlineX,
      subnasale.y + 2 * mm,
      subnasale.z - 5 * mm,
    );

    this.supratipPoint = new THREE.Vector3().lerpVectors(rhinion, pronasale, 0.58);
    this.columellaPoint = baseLandmarks.columella
      ? new THREE.Vector3(...baseLandmarks.columella)
      : new THREE.Vector3().lerpVectors(subnasale, pronasale, 0.45);

    this.rhinionDeviationMm = (rhinion.x - this.midlineX) * this.unitScaleMm;

    if (this.morphTargets && Object.keys(this.morphTargets).length > 0) {
      const entries = Object.entries(baseLandmarks) as Array<[keyof Landmarks3D, Vec3Tuple | undefined]>;
      for (const [key, pt] of entries) {
        if (!pt) continue;
        let bestIdx = 0;
        let bestDistSq = Infinity;
        for (let i = 0; i < this.vertexCount; i++) {
          const idx = i * 3;
          const dx = this.basePositions[idx] - pt[0];
          const dy = this.basePositions[idx + 1] - pt[1];
          const dz = this.basePositions[idx + 2] - pt[2];
          const dSq = dx * dx + dy * dy + dz * dz;
          if (dSq < bestDistSq) {
            bestDistSq = dSq;
            bestIdx = i;
          }
        }
        this.landmarkNearestIdx[key] = bestIdx;
      }
    }
  }

  /**
   * Computes exact displacement (in model units) for a single 3D point given tool values.
   * Used both for mesh vertices and live landmark metrics!
   */
  private computeAnatomicalPointDelta(
    px: number,
    py: number,
    pz: number,
    values: NoseToolValues,
    deformerMode: DeformerMode = 'hybrid',
  ): [number, number, number] {
    const mmToUnit = 1 / this.unitScaleMm;
    const mt = deformerMode === 'hybrid' ? this.morphTargets : undefined;
    const xMm = px * this.unitScaleMm;
    const yMm = py * this.unitScaleMm;
    const zMm = pz * this.unitScaleMm;

    const sellion = this.baseLandmarks.sellion;
    const glabella = this.baseLandmarks.glabella;
    const rhinion = this.baseLandmarks.rhinion;
    const pronasale = this.baseLandmarks.pronasale;
    const subnasale = this.baseLandmarks.subnasale;
    const upperLip = this.baseLandmarks.upper_lip;
    const alarL = this.baseLandmarks.alar_left;
    const alarR = this.baseLandmarks.alar_right;

    const glaY = glabella[1] * this.unitScaleMm;
    const selX = sellion[0] * this.unitScaleMm;
    const selY = sellion[1] * this.unitScaleMm;
    const selZ = sellion[2] * this.unitScaleMm;

    const rhiX = rhinion[0] * this.unitScaleMm;
    const rhiY = rhinion[1] * this.unitScaleMm;
    const rhiZ = rhinion[2] * this.unitScaleMm;

    const tipX = pronasale[0] * this.unitScaleMm;
    const tipY = pronasale[1] * this.unitScaleMm;
    const tipZ = pronasale[2] * this.unitScaleMm;

    const subY = subnasale[1] * this.unitScaleMm;
    const subZ = subnasale[2] * this.unitScaleMm;
    const lipAnchorY = upperLip[1] * this.unitScaleMm;

    const alarLX = alarL[0] * this.unitScaleMm;
    const alarLY = alarL[1] * this.unitScaleMm;
    const alarLZ = alarL[2] * this.unitScaleMm;

    const alarRX = alarR[0] * this.unitScaleMm;
    const alarRY = alarR[1] * this.unitScaleMm;
    const alarRZ = alarR[2] * this.unitScaleMm;

    const midXMm = this.midlineX * this.unitScaleMm;

    // Quick bounding cull in mm (covers philtrum/upper-lip, perialar cheek & glabella coupling zone)
    if (zMm < subZ - 42 || Math.abs(xMm - midXMm) > 56 || yMm > glaY + 26 || yMm < lipAnchorY - 12) {
      return [0, 0, 0];
    }

    let dxMm = 0;
    let dyMm = 0;
    let dzMm = 0;

    // 1. Dorsal Hump (Burun sırtı kemeri)
    if (Math.abs(values.dorsal_hump) > 1e-4 && !mt?.dorsal_hump) {
      const distX = Math.abs(xMm - rhiX);
      const distY = Math.abs(yMm - rhiY);
      const distZ = Math.abs(zMm - rhiZ);
      const w =
        wendlandOrGaussian(distX, 8.5, 19) *
        wendlandOrGaussian(distY, 7.5, 16) *
        wendlandOrGaussian(distZ, 12, 24);
      dxMm += this.dorsalNormal.x * values.dorsal_hump * w;
      dyMm += this.dorsalNormal.y * values.dorsal_hump * w;
      dzMm += this.dorsalNormal.z * values.dorsal_hump * w;
    }

    // 2. Tip Projection (Burun ucu çıkıklığı)
    if (Math.abs(values.tip_projection) > 1e-4 && !mt?.tip_projection) {
      const d = Math.hypot(xMm - tipX, yMm - tipY, zMm - tipZ);
      const w = wendlandOrGaussian(d, 10.5, 23);
      dzMm += values.tip_projection * 0.98 * w;
      dyMm += values.tip_projection * 0.14 * w;
    }

    // 3. Tip Rotation (Burun ucu kalkıklığı - exact angle around nasal spine pivot)
    if (Math.abs(values.tip_rotation) > 1e-4 && !mt?.tip_rotation) {
      const d = Math.hypot(xMm - tipX, yMm - (tipY - 2), zMm - (tipZ - 5));
      const w = wendlandOrGaussian(d, 12.5, 25);
      if (w > 1e-4) {
        const theta = (values.tip_rotation * Math.PI) / 180;
        const pivY = this.tipPivot.y * this.unitScaleMm;
        const pivZ = this.tipPivot.z * this.unitScaleMm;
        const relY = yMm - pivY;
        const relZ = zMm - pivZ;
        const rotY = relY * Math.cos(theta) + relZ * Math.sin(theta);
        const rotZ = -relY * Math.sin(theta) + relZ * Math.cos(theta);
        dyMm += (rotY - relY) * w;
        dzMm += (rotZ - relZ) * w;
      }
    }

    // 4. Tip Width (Burun ucu genişliği - symmetric around tip midline)
    if (Math.abs(values.tip_width) > 1e-4 && !mt?.tip_width) {
      const relX = xMm - tipX;
      const dYZ = Math.hypot(yMm - tipY, zMm - (tipZ - 4));
      const wYZ = wendlandOrGaussian(dYZ, 8.2, 18);
      const wX = wendlandOrGaussian(Math.abs(relX), 8.5, 19);
      const smoothSign = Math.tanh(relX / 3.8);
      dxMm += smoothSign * (values.tip_width * 0.5) * wYZ * wX;
    }

    // 5. Alar Base Width (Kanat tabanı genişliği - symmetric lateral shift)
    if (Math.abs(values.alar_base_width) > 1e-4 && !mt?.alar_base_width) {
      const dL = Math.hypot(xMm - alarLX, yMm - alarLY, zMm - alarLZ);
      const dR = Math.hypot(xMm - alarRX, yMm - alarRY, zMm - alarRZ);
      const wL = wendlandOrGaussian(dL, 8.0, 17);
      const wR = wendlandOrGaussian(dR, 8.0, 17);
      dxMm += (wL - wR) * (values.alar_base_width * 0.5);
    }

    // 6. Dorsum Width (Burun sırtı genişliği - symmetric lateral sidewall narrowing/widening)
    if (Math.abs(values.dorsum_width) > 1e-4 && !mt?.dorsum_width) {
      const midBridgeY = (selY + tipY) * 0.52;
      const relX = xMm - rhiX;
      const dY = Math.abs(yMm - midBridgeY);
      const dZ = Math.abs(zMm - (rhiZ - 4));
      const wY = wendlandOrGaussian(dY, 11.5, 22);
      const wZ = wendlandOrGaussian(dZ, 10, 20);
      // Peak along nasal sidewall ~6-12mm from midline, fading smoothly to 0 at center and cheek
      const sideFactor = Math.tanh(relX / 3.2) * wendlandOrGaussian(Math.abs(relX) - 6.5, 6.0, 14);
      dxMm += sideFactor * (values.dorsum_width * 0.5) * wY * wZ;
    }

    // 7. Radix Height (Burun kökü)
    if (Math.abs(values.radix_height) > 1e-4 && !mt?.radix_height) {
      const d = Math.hypot(xMm - selX, yMm - selY, zMm - selZ);
      const w = wendlandOrGaussian(d, 8.5, 19);
      dzMm += values.radix_height * w;
    }

    // 8. Nose Length (Burun uzunluğu)
    if (Math.abs(values.nose_length) > 1e-4 && !mt?.nose_length) {
      const d = Math.hypot(xMm - tipX, yMm - (tipY - 1), zMm - (tipZ - 6));
      const w = wendlandOrGaussian(d, 13.5, 26);
      dxMm += this.dorsalDir.x * values.nose_length * w;
      dyMm += this.dorsalDir.y * values.nose_length * w;
      dzMm += this.dorsalDir.z * values.nose_length * w;
    }

    // 9. Columella Show (Delikler arası köprü)
    if (Math.abs(values.columella_show) > 1e-4 && !mt?.columella_show) {
      const colX = this.columellaPoint.x * this.unitScaleMm;
      const colY = this.columellaPoint.y * this.unitScaleMm;
      const colZ = this.columellaPoint.z * this.unitScaleMm;
      const d = Math.hypot((xMm - colX) * 1.4, yMm - colY, zMm - colZ);
      const w = wendlandOrGaussian(d, 6.8, 14.5);
      // Positive increases show (moves slightly downward & forward)
      dyMm -= values.columella_show * 0.85 * w;
      dzMm += values.columella_show * 0.35 * w;
    }

    // 10. Nostril Flare (Kanat açıklığı)
    if (Math.abs(values.nostril_flare) > 1e-4 && !mt?.nostril_flare) {
      const dL = Math.hypot(xMm - (alarLX - 2), yMm - (alarLY + 2), zMm - (alarLZ + 2));
      const dR = Math.hypot(xMm - (alarRX + 2), yMm - (alarRY + 2), zMm - (alarRZ + 2));
      const wL = wendlandOrGaussian(dL, 6.5, 14);
      const wR = wendlandOrGaussian(dR, 6.5, 14);
      dxMm += (wL - wR) * (values.nostril_flare * 0.72);
      dzMm += (wL + wR) * (values.nostril_flare * 0.38);
      dyMm += (wL + wR) * (values.nostril_flare * 0.22);
    }

    // 11. Deviation Correction (Eğrilik düzeltme, 0-100%)
    if (values.deviation_correction > 1e-4 && !mt?.deviation_correction) {
      const pct = values.deviation_correction / 100;
      const noseCenterY = (selY + tipY) * 0.5;
      const dY = Math.abs(yMm - noseCenterY);
      const dZ = Math.abs(zMm - (rhiZ - 3));
      const dX = Math.abs(xMm - midXMm);
      const w =
        wendlandOrGaussian(dX, 13, 25) *
        wendlandOrGaussian(dY, 15, 28) *
        wendlandOrGaussian(dZ, 15, 28);
      if (Math.abs(this.rhinionDeviationMm) > 0.15) {
        // Interpolate lateral deviation smoothly along vertical span of nose
        const verticalRatio = THREE.MathUtils.clamp((selY - yMm) / Math.max(8, selY - subY), 0, 1.1);
        const targetShift = -this.rhinionDeviationMm * Math.sin(verticalRatio * Math.PI * 0.85);
        dxMm += targetShift * pct * w;
      }
    }

    // 12. Supratip Break (Uç üstü çukurluğu)
    if (Math.abs(values.supratip_break) > 1e-4 && !mt?.supratip_break) {
      const supX = this.supratipPoint.x * this.unitScaleMm;
      const supY = this.supratipPoint.y * this.unitScaleMm;
      const supZ = this.supratipPoint.z * this.unitScaleMm;
      const d = Math.hypot(xMm - supX, yMm - supY, zMm - supZ);
      const w = wendlandOrGaussian(d, 6.2, 13.5);
      // Positive adds subtle supratip break (slight dip above tip), negative fills supratip
      dxMm -= this.dorsalNormal.x * values.supratip_break * w;
      dyMm -= this.dorsalNormal.y * values.supratip_break * w;
      dzMm -= this.dorsalNormal.z * values.supratip_break * w;
    }

    // 13. Soft-tissue Perialar Cheek, Philtrum & Glabella Biomechanical Coupling
    // Real rhinoplasty shifts adjacent philtrum/lip and nasolabial cheek tissue smoothly while protecting mouth slit & eyes
    const lipY = (subY + lipAnchorY) * 0.54;
    const lipZ = subZ - 1.0;
    const dLip = Math.hypot((xMm - midXMm) * 0.85, (yMm - lipY) * 1.15, zMm - lipZ);
    const lipProtect = smoothstepRange(lipAnchorY - 2.0, lipAnchorY + 5.5, yMm);
    const wLip = wendlandOrGaussian(dLip, 11.5, 24) * lipProtect;
    if (wLip > 1e-4) {
      const tipLiftMm = (values.tip_rotation / 15.0) * 2.4;
      const lipPullY = tipLiftMm * 0.34 + values.columella_show * 0.16 - values.nose_length * 0.15;
      const lipPullZ = values.tip_projection * 0.20 + tipLiftMm * 0.10;
      dyMm += lipPullY * wLip;
      dzMm += lipPullZ * wLip;
    }

    const dCheekL = Math.hypot(xMm - (alarLX + 9.5), yMm - (alarLY - 1.5), zMm - (alarLZ - 3.5));
    const dCheekR = Math.hypot(xMm - (alarRX - 9.5), yMm - (alarRY - 1.5), zMm - (alarRZ - 3.5));
    const eyeProtect = 1.0 - smoothstepRange(alarLY + 4.0, selY + 2.0, yMm);
    const wCheekL = wendlandOrGaussian(dCheekL, 12.5, 26) * eyeProtect;
    const wCheekR = wendlandOrGaussian(dCheekR, 12.5, 26) * eyeProtect;
    if (wCheekL > 1e-4 || wCheekR > 1e-4) {
      const lateralPull = values.alar_base_width * 0.24 + values.nostril_flare * 0.20 + values.dorsum_width * 0.10;
      dxMm += (wCheekL - wCheekR) * lateralPull;
      dzMm += (wCheekL + wCheekR) * (values.tip_projection * 0.10 - values.alar_base_width * 0.07);
    }

    const glaPull = values.radix_height * 0.22 + values.dorsal_hump * 0.07;
    if (Math.abs(glaPull) > 0.02) {
      const dGla = Math.hypot(xMm - midXMm, yMm - (selY + glaY) * 0.55, zMm - selZ);
      dzMm += glaPull * wendlandOrGaussian(dGla, 11.0, 22.0);
    }

    // Safety clamp against extreme compound stretching (> 11mm)
    const [cx, cy, cz] = clampVecLength(dxMm, dyMm, dzMm, 11.5);
    return [cx * mmToUnit, cy * mmToUnit, cz * mmToUnit];
  }

  public applyValues(
    values: NoseToolValues,
    showHeatmap: boolean,
    deformerMode: DeformerMode = 'hybrid',
  ): Landmarks3D {
    const geom = this.mesh.geometry;
    const posAttr = geom.getAttribute('position') as THREE.BufferAttribute;
    const posArr = posAttr.array as Float32Array;

    // Reset to base positions
    posArr.set(this.basePositions);

    // Apply any backend/FLAME morph deltas first when A/B mode is 'hybrid'
    const morphLandmarkDeltas: Partial<Record<keyof Landmarks3D, Vec3Tuple>> = {};
    if (deformerMode === 'hybrid' && this.morphTargets) {
      for (const [toolKey, target] of Object.entries(this.morphTargets)) {
        const val = values[toolKey as NoseToolId];
        if (!target || Math.abs(val) < 1e-4) continue;
        const { indices, deltas_per_unit } = target;
        for (let i = 0; i < indices.length; i++) {
          const vertIdx = indices[i];
          if (vertIdx < 0 || vertIdx >= this.vertexCount) continue;
          const vi = vertIdx * 3;
          posArr[vi] += deltas_per_unit[i * 3] * val;
          posArr[vi + 1] += deltas_per_unit[i * 3 + 1] * val;
          posArr[vi + 2] += deltas_per_unit[i * 3 + 2] * val;
        }
      }

      for (const [key, vertIdx] of Object.entries(this.landmarkNearestIdx) as Array<
        [keyof Landmarks3D, number | undefined]
      >) {
        if (vertIdx === undefined) continue;
        const vi = vertIdx * 3;
        morphLandmarkDeltas[key] = [
          posArr[vi] - this.basePositions[vi],
          posArr[vi + 1] - this.basePositions[vi + 1],
          posArr[vi + 2] - this.basePositions[vi + 2],
        ];
      }
    }

    // Apply client-side calibrated RBF anatomical deformation (plus lip/cheek/glabella coupling)
    let maxMm = 0;
    for (let i = 0; i < this.vertexCount; i++) {
      const idx = i * 3;
      const bx = this.basePositions[idx];
      const by = this.basePositions[idx + 1];
      const bz = this.basePositions[idx + 2];

      const [dx, dy, dz] = this.computeAnatomicalPointDelta(
        bx,
        by,
        bz,
        values,
        deformerMode,
      );
      posArr[idx] += dx;
      posArr[idx + 1] += dy;
      posArr[idx + 2] += dz;

      const dispMm =
        Math.hypot(
          posArr[idx] - bx,
          posArr[idx + 1] - by,
          posArr[idx + 2] - bz,
        ) * this.unitScaleMm;
      this.vertexDisplacementMm[i] = dispMm;
      if (dispMm > maxMm) maxMm = dispMm;
    }

    this.maxDisplacementMm = maxMm;
    posAttr.needsUpdate = true;
    geom.computeVertexNormals();

    this.updateHeatmapColors(showHeatmap);

    // Compute deformed 3D landmarks for live measurement lines (supports both RBF and FLAME morphTargets)
    const deformLandmark = (key: keyof Landmarks3D, pt: Vec3Tuple): Vec3Tuple => {
      const [dx, dy, dz] = this.computeAnatomicalPointDelta(
        pt[0],
        pt[1],
        pt[2],
        values,
        deformerMode,
      );
      const md = morphLandmarkDeltas[key];
      return [
        pt[0] + dx + (md ? md[0] : 0),
        pt[1] + dy + (md ? md[1] : 0),
        pt[2] + dz + (md ? md[2] : 0),
      ];
    };

    return {
      glabella: deformLandmark('glabella', this.baseLandmarks.glabella),
      sellion: deformLandmark('sellion', this.baseLandmarks.sellion),
      rhinion: deformLandmark('rhinion', this.baseLandmarks.rhinion),
      pronasale: deformLandmark('pronasale', this.baseLandmarks.pronasale),
      subnasale: deformLandmark('subnasale', this.baseLandmarks.subnasale),
      upper_lip: deformLandmark('upper_lip', this.baseLandmarks.upper_lip),
      alar_left: deformLandmark('alar_left', this.baseLandmarks.alar_left),
      alar_right: deformLandmark('alar_right', this.baseLandmarks.alar_right),
      columella: this.baseLandmarks.columella
        ? deformLandmark('columella', this.baseLandmarks.columella)
        : undefined,
    };
  }

  private updateHeatmapColors(showHeatmap: boolean): void {
    const geom = this.mesh.geometry;
    const mat = this.mesh.material as THREE.MeshStandardMaterial;

    if (!showHeatmap) {
      if (this.hadVertexColors && this.baseColors) {
        const colAttr = geom.getAttribute('color') as THREE.BufferAttribute;
        (colAttr.array as Float32Array).set(this.baseColors);
        colAttr.needsUpdate = true;
        mat.vertexColors = true;
      } else {
        if (geom.getAttribute('color')) {
          geom.deleteAttribute('color');
        }
        mat.vertexColors = false;
      }
      mat.needsUpdate = true;
      return;
    }

    // Ensure color attribute exists
    let colAttr = geom.getAttribute('color') as THREE.BufferAttribute | undefined;
    if (!colAttr) {
      const arr = new Float32Array(this.vertexCount * 3);
      colAttr = new THREE.BufferAttribute(arr, 3);
      geom.setAttribute('color', colAttr);
    }
    const colArr = colAttr.array as Float32Array;
    const scaleMax = 4.0; // >= 4 mm saturates clinical heatmap

    for (let i = 0; i < this.vertexCount; i++) {
      const disp = this.vertexDisplacementMm[i];
      const t = Math.min(1, disp / scaleMax);
      const idx = i * 3;

      if (t < 0.03) {
        // Unchanged region stays clean neutral white so skin texture shines through
        colArr[idx] = 1.0;
        colArr[idx + 1] = 1.0;
        colArr[idx + 2] = 1.0;
      } else {
        // Clinical color ramp: sky cyan -> emerald -> amber -> crimson
        let r = 1;
        let g = 1;
        let b = 1;
        if (t < 0.35) {
          const k = t / 0.35;
          r = 0.85 * (1 - k) + 0.12 * k;
          g = 0.92 * (1 - k) + 0.85 * k;
          b = 0.96 * (1 - k) + 0.96 * k;
        } else if (t < 0.7) {
          const k = (t - 0.35) / 0.35;
          r = 0.12 * (1 - k) + 0.98 * k;
          g = 0.85 * (1 - k) + 0.78 * k;
          b = 0.96 * (1 - k) + 0.14 * k;
        } else {
          const k = (t - 0.7) / 0.3;
          r = 0.98 * (1 - k) + 0.92 * k;
          g = 0.78 * (1 - k) + 0.16 * k;
          b = 0.14 * (1 - k) + 0.18 * k;
        }
        colArr[idx] = r;
        colArr[idx + 1] = g;
        colArr[idx + 2] = b;
      }
    }

    colAttr.needsUpdate = true;
    mat.vertexColors = true;
    mat.needsUpdate = true;
  }
}

/**
 * Estimates anatomical nose landmarks automatically if a raw GLB file is loaded without landmarks_3d.
 */
export function estimateLandmarksFromMesh(
  mesh: THREE.Mesh,
  unitScaleMm = 1000,
): Landmarks3D {
  mesh.geometry.computeBoundingBox();
  const box = mesh.geometry.boundingBox ?? new THREE.Box3();
  const center = new THREE.Vector3();
  box.getCenter(center);

  const posAttr = mesh.geometry.getAttribute('position') as THREE.BufferAttribute;
  let bestZ = -Infinity;
  let tipX = center.x;
  let tipY = center.y;
  let tipZ = box.max.z;

  // Find most anterior point near facial center (pronasale)
  const size = new THREE.Vector3();
  box.getSize(size);
  const searchRadiusX = size.x * 0.22;
  const minY = center.y - size.y * 0.2;
  const maxY = center.y + size.y * 0.2;

  for (let i = 0; i < posAttr.count; i++) {
    const x = posAttr.getX(i);
    const y = posAttr.getY(i);
    const z = posAttr.getZ(i);
    if (Math.abs(x - center.x) < searchRadiusX && y > minY && y < maxY) {
      if (z > bestZ) {
        bestZ = z;
        tipX = x;
        tipY = y;
        tipZ = z;
      }
    }
  }

  const mm = 1 / unitScaleMm;
  return {
    glabella: [center.x, tipY + 42 * mm, tipZ - 21 * mm],
    sellion: [center.x, tipY + 30 * mm, tipZ - 25 * mm],
    rhinion: [tipX, tipY + 17 * mm, tipZ - 12 * mm],
    pronasale: [tipX, tipY, tipZ],
    subnasale: [tipX, tipY - 8.5 * mm, tipZ - 18 * mm],
    upper_lip: [center.x, tipY - 21 * mm, tipZ - 19 * mm],
    alar_left: [tipX + 17 * mm, tipY - 2 * mm, tipZ - 19 * mm],
    alar_right: [tipX - 17 * mm, tipY - 2 * mm, tipZ - 19 * mm],
    columella: [tipX, tipY - 5 * mm, tipZ - 10 * mm],
  };
}
