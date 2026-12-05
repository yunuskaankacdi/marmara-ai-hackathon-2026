import * as THREE from 'three';
import type { Landmarks3D, ReconstructionResult } from '../types/rhinoplasty';

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

function gaussian2D(dx: number, dy: number, sx: number, sy: number): number {
  return Math.exp(-((dx * dx) / (2 * sx * sx) + (dy * dy) / (2 * sy * sy)));
}

function createPrng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

/**
 * Generates a realistic 1024x1024 skin/facial texture mapped to our parametric head UVs.
 * u = 0.5 is front center (+Z), u = 0 / 1 is back of skull (-Z).
 * v = 1 is crown (+Y), v = 0 is neck base (-Y).
 */
function createProceduralFaceTexture(): THREE.CanvasTexture {
  const size = 1024;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    return new THREE.CanvasTexture(canvas);
  }

  // Base warm natural skin fill
  const skinGrad = ctx.createLinearGradient(0, 0, 0, size);
  skinGrad.addColorStop(0.0, '#b9896c');
  skinGrad.addColorStop(0.25, '#d6a485');
  skinGrad.addColorStop(0.55, '#dfa98a');
  skinGrad.addColorStop(0.85, '#d49d7e');
  skinGrad.addColorStop(1.0, '#c08b6e');
  ctx.fillStyle = skinGrad;
  ctx.fillRect(0, 0, size, size);

  // Subtle subsurface warmth on cheeks, nose bridge, forehead
  const radialBlush = (cx: number, cy: number, rx: number, ry: number, color: string) => {
    ctx.save();
    ctx.translate(cx, cy);
    ctx.scale(1, ry / rx);
    const g = ctx.createRadialGradient(0, 0, rx * 0.1, 0, 0, rx);
    g.addColorStop(0, color);
    g.addColorStop(1, 'rgba(220,150,120,0)');
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(0, 0, rx, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  };

  // UV reference (phi=0 at u=0.5 front, theta=PI/2 around eye/nose level at v=0.52)
  // Left/right cheeks
  radialBlush(size * 0.435, size * 0.56, 56, 46, 'rgba(212, 128, 108, 0.26)');
  radialBlush(size * 0.565, size * 0.56, 56, 46, 'rgba(212, 128, 108, 0.26)');
  // Forehead glow
  radialBlush(size * 0.5, size * 0.36, 85, 50, 'rgba(246, 206, 178, 0.28)');
  // Nose bridge highlight + tip blush
  radialBlush(size * 0.50, size * 0.515, 19, 48, 'rgba(248, 212, 186, 0.32)');
  radialBlush(size * 0.50, size * 0.575, 22, 20, 'rgba(214, 134, 112, 0.22)');

  // Under-eye soft shading
  radialBlush(size * 0.445, size * 0.494, 28, 16, 'rgba(130, 84, 68, 0.18)');
  radialBlush(size * 0.555, size * 0.494, 28, 16, 'rgba(130, 84, 68, 0.18)');

  // Hair cap on top & back of skull
  const drawHairRegion = () => {
    ctx.save();
    // Top crown hair
    const crownGrad = ctx.createLinearGradient(0, 0, 0, size * 0.33);
    crownGrad.addColorStop(0, '#231b17');
    crownGrad.addColorStop(0.75, '#2b211c');
    crownGrad.addColorStop(1, 'rgba(43, 33, 28, 0)');
    ctx.fillStyle = crownGrad;
    ctx.fillRect(0, 0, size, size * 0.33);

    // Side & back hair wrap with smooth feathered bottom edge (no hard step)
    const hairCanvas = document.createElement('canvas');
    hairCanvas.width = size;
    hairCanvas.height = size;
    const hCtx = hairCanvas.getContext('2d')!;

    const leftSideGrad = hCtx.createLinearGradient(size * 0.16, 0, size * 0.27, 0);
    leftSideGrad.addColorStop(0, '#231b17');
    leftSideGrad.addColorStop(1, 'rgba(35, 27, 23, 0)');
    hCtx.fillStyle = leftSideGrad;
    hCtx.fillRect(0, 0, size * 0.27, size * 0.60);

    const rightSideGrad = hCtx.createLinearGradient(size * 0.84, 0, size * 0.73, 0);
    rightSideGrad.addColorStop(0, '#231b17');
    rightSideGrad.addColorStop(1, 'rgba(35, 27, 23, 0)');
    hCtx.fillStyle = rightSideGrad;
    hCtx.fillRect(size * 0.73, 0, size * 0.27, size * 0.60);

    hCtx.globalCompositeOperation = 'destination-in';
    const vertFade = hCtx.createLinearGradient(0, size * 0.44, 0, size * 0.60);
    vertFade.addColorStop(0, 'rgba(0, 0, 0, 1)');
    vertFade.addColorStop(1, 'rgba(0, 0, 0, 0)');
    hCtx.fillStyle = vertFade;
    hCtx.fillRect(0, 0, size, size * 0.60);

    ctx.drawImage(hairCanvas, 0, 0);

    // Subtle hairline contour at forehead
    ctx.beginPath();
    ctx.moveTo(size * 0.24, size * 0.24);
    ctx.quadraticCurveTo(size * 0.5, size * 0.285, size * 0.76, size * 0.24);
    ctx.lineTo(size * 0.76, size * 0.12);
    ctx.lineTo(size * 0.24, size * 0.12);
    ctx.closePath();
    const hlGrad = ctx.createLinearGradient(0, size * 0.16, 0, size * 0.29);
    hlGrad.addColorStop(0, '#241c18');
    hlGrad.addColorStop(0.65, 'rgba(36, 28, 24, 0.85)');
    hlGrad.addColorStop(1, 'rgba(36, 28, 24, 0)');
    ctx.fillStyle = hlGrad;
    ctx.fill();
    ctx.restore();
  };
  drawHairRegion();

  // Natural eyebrows (aligned to brow ridge y=+28mm -> y_canvas=0.442)
  const drawBrow = (side: -1 | 1) => {
    const cx = size * (0.5 + side * 0.056);
    const cy = size * 0.442;
    ctx.save();
    ctx.strokeStyle = 'rgba(42, 31, 26, 0.82)';
    ctx.lineCap = 'round';
    for (let i = 0; i < 48; i++) {
      const t = i / 47;
      const xStart = cx - side * (26 - t * 52);
      const arch = Math.sin(t * Math.PI) * 7.5;
      const yStart = cy - arch + (t > 0.72 ? (t - 0.72) * 14 : 0);
      ctx.lineWidth = 1.8 + (1 - Math.abs(t - 0.45)) * 1.4;
      ctx.beginPath();
      ctx.moveTo(xStart, yStart + 3);
      ctx.lineTo(xStart + side * 6, yStart - 4);
      ctx.stroke();
    }
    ctx.restore();
  };
  drawBrow(-1);
  drawBrow(1);

  // Realistic eyes (aligned directly with orbital sockets at x=±31mm, y=+14mm -> u=0.5±0.055, y_canvas=0.488)
  const drawEye = (side: -1 | 1) => {
    const ex = size * (0.5 + side * 0.055);
    const ey = size * 0.488;
    const ew = 22;
    const eh = 10.5;

    ctx.save();
    // Crease shadow above eyelid
    ctx.strokeStyle = 'rgba(110, 68, 52, 0.48)';
    ctx.lineWidth = 2.0;
    ctx.beginPath();
    ctx.moveTo(ex - ew * 0.95, ey - 5);
    ctx.quadraticCurveTo(ex, ey - 16, ex + ew * 0.95, ey - 4.5);
    ctx.stroke();

    // Almond eye clipping path
    ctx.beginPath();
    ctx.moveTo(ex - ew, ey);
    ctx.quadraticCurveTo(ex, ey - eh * 1.35, ex + ew, ey);
    ctx.quadraticCurveTo(ex, ey + eh * 1.15, ex - ew, ey);
    ctx.closePath();
    ctx.save();
    ctx.clip();

    // Sclera gradient
    const sclGrad = ctx.createRadialGradient(ex, ey, 3, ex, ey, ew);
    sclGrad.addColorStop(0, '#f5f1ec');
    sclGrad.addColorStop(0.75, '#e8ded7');
    sclGrad.addColorStop(1, '#c7aea2');
    ctx.fillStyle = sclGrad;
    ctx.fillRect(ex - ew, ey - eh * 1.4, ew * 2, eh * 2.8);

    // Iris
    const irisR = 10.0;
    const irisGrad = ctx.createRadialGradient(ex, ey, 2, ex, ey, irisR);
    irisGrad.addColorStop(0, '#5a3f2b');
    irisGrad.addColorStop(0.7, '#3f291a');
    irisGrad.addColorStop(1, '#1e140e');
    ctx.fillStyle = irisGrad;
    ctx.beginPath();
    ctx.arc(ex, ey, irisR, 0, Math.PI * 2);
    ctx.fill();

    // Pupil
    ctx.fillStyle = '#0d0907';
    ctx.beginPath();
    ctx.arc(ex, ey, 4.2, 0, Math.PI * 2);
    ctx.fill();

    // Catchlight
    ctx.fillStyle = 'rgba(255,255,255,0.88)';
    ctx.beginPath();
    ctx.arc(ex + 2.8, ey - 2.8, 1.9, 0, Math.PI * 2);
    ctx.fill();

    // Upper eyelid shadow
    const lidShadow = ctx.createLinearGradient(0, ey - eh, 0, ey);
    lidShadow.addColorStop(0, 'rgba(35, 22, 16, 0.35)');
    lidShadow.addColorStop(1, 'rgba(35, 22, 16, 0)');
    ctx.fillStyle = lidShadow;
    ctx.fillRect(ex - ew, ey - eh * 1.4, ew * 2, eh * 1.5);
    ctx.restore();

    // Upper & lower lash line
    ctx.strokeStyle = '#2d1f19';
    ctx.lineWidth = 2.6;
    ctx.beginPath();
    ctx.moveTo(ex - ew, ey);
    ctx.quadraticCurveTo(ex, ey - eh * 1.35, ex + ew, ey);
    ctx.stroke();

    ctx.strokeStyle = 'rgba(95, 62, 48, 0.55)';
    ctx.lineWidth = 1.3;
    ctx.beginPath();
    ctx.moveTo(ex - ew * 0.9, ey + 0.5);
    ctx.quadraticCurveTo(ex, ey + eh * 1.15, ex + ew * 0.9, ey + 0.5);
    ctx.stroke();
    ctx.restore();
  };
  drawEye(-1);
  drawEye(1);

  // Nostril shadows under the nose tip (y=-21.5mm -> y_canvas=0.600)
  radialBlush(size * 0.486, size * 0.600, 10, 6.5, 'rgba(58, 32, 22, 0.78)');
  radialBlush(size * 0.514, size * 0.600, 10, 6.5, 'rgba(58, 32, 22, 0.78)');
  // Alar crease soft shadow
  radialBlush(size * 0.466, size * 0.585, 11, 15, 'rgba(135, 86, 66, 0.25)');
  radialBlush(size * 0.534, size * 0.585, 11, 15, 'rgba(135, 86, 66, 0.25)');

  // Lips (aligned to mouthCrease y=-42mm -> y_canvas=0.666)
  const lx = size * 0.5;
  const ly = size * 0.666;
  ctx.save();
  // Upper lip cupid bow
  ctx.beginPath();
  ctx.moveTo(lx - 54, ly + 2);
  ctx.quadraticCurveTo(lx - 22, ly - 11, lx - 8, ly - 7);
  ctx.quadraticCurveTo(lx, ly - 3.5, lx + 8, ly - 7);
  ctx.quadraticCurveTo(lx + 22, ly - 11, lx + 54, ly + 2);
  ctx.quadraticCurveTo(lx, ly + 4, lx - 54, ly + 2);
  ctx.closePath();
  ctx.fillStyle = 'rgba(168, 86, 82, 0.80)';
  ctx.fill();

  // Lower lip
  ctx.beginPath();
  ctx.moveTo(lx - 48, ly + 2);
  ctx.quadraticCurveTo(lx, ly + 22, lx + 48, ly + 2);
  ctx.quadraticCurveTo(lx, ly + 4, lx - 48, ly + 2);
  ctx.closePath();
  const lipGrad = ctx.createLinearGradient(0, ly, 0, ly + 20);
  lipGrad.addColorStop(0, 'rgba(176, 94, 88, 0.80)');
  lipGrad.addColorStop(0.6, 'rgba(196, 114, 106, 0.76)');
  lipGrad.addColorStop(1, 'rgba(182, 108, 96, 0.25)');
  ctx.fillStyle = lipGrad;
  ctx.fill();

  // Lip parting line
  ctx.strokeStyle = 'rgba(84, 38, 36, 0.68)';
  ctx.lineWidth = 2.0;
  ctx.beginPath();
  ctx.moveTo(lx - 51, ly + 2);
  ctx.quadraticCurveTo(lx, ly + 3.5, lx + 51, ly + 2);
  ctx.stroke();
  ctx.restore();

  // Subtle natural skin pore micro-texture (deterministic PRNG)
  const rand = createPrng(20261205);
  ctx.save();
  for (let i = 0; i < 6500; i++) {
    const px = rand() * size;
    const py = size * 0.22 + rand() * size * 0.58;
    const dark = rand() > 0.5;
    ctx.fillStyle = dark ? 'rgba(110, 72, 54, 0.045)' : 'rgba(255, 230, 210, 0.045)';
    ctx.fillRect(px, py, 1.4, 1.4);
  }
  ctx.restore();

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 8;
  texture.needsUpdate = true;
  return texture;
}

/**
 * Evaluates anatomical surface offset (in millimeters) on top of base cranial ellipsoid.
 * Ensures realistic brow, nose (with mild dorsal hump & slight deviation), cheekbones, lips, chin, and neck.
 */
function evaluateHeadPointMm(u: number, v: number): [number, number, number] {
  // u in [0, 1] -> azimuth around Y, with u=0.5 pointing straight at +Z
  const phi = (u - 0.5) * Math.PI * 2;
  // v in [0, 1] -> 1 at crown (+Y), 0 at base of neck (-Y)
  // Map v smoothly from crown down to neck
  const theta = (1 - v) * Math.PI * 0.94; // 0 = crown, ~169 deg = neck bottom

  const sinT = Math.sin(theta);
  const cosT = Math.cos(theta);
  const sinP = Math.sin(phi);
  const cosP = Math.cos(phi);

  // Base cranial ellipsoid (in mm)
  let rx = 76;
  let ry = 109;
  let rz = 92;

  // Taper toward lower jaw (v < 0.45) and flare gently into neck below chin (v < 0.22)
  const jawTaper = smoothstep(0.55, 0.25, v);
  rx *= 1 - 0.21 * jawTaper;
  rz *= 1 - 0.14 * jawTaper;

  let x = rx * sinT * sinP;
  let y = ry * cosT;
  let z = rz * sinT * cosP;

  // Neck sculpting at the bottom (v < 0.26)
  if (v < 0.27) {
    const neckBlend = smoothstep(0.27, 0.07, v);
    const neckRx = 52;
    const neckRz = 54;
    const neckZOffset = -18;
    const neckY = -102 - (0.27 - v) * 210;
    const nx = neckRx * sinP;
    const nz = neckZOffset + neckRz * cosP;
    x = x * (1 - neckBlend) + nx * neckBlend;
    z = z * (1 - neckBlend) + nz * neckBlend;
    y = y * (1 - neckBlend) + neckY * neckBlend;
  }

  // Facial sculpting only on front hemisphere (z > 0)
  if (cosP > -0.25) {
    const frontMask = smoothstep(-0.2, 0.25, cosP);

    // Flatten slightly at temples
    const temple = gaussian2D(Math.abs(x) - 67, y - 22, 16, 26);
    x -= Math.sign(x) * temple * 4.5;

    // Brow ridge & glabella
    const brow = gaussian2D(x, y - 28, 36, 10) * frontMask;
    z += brow * 5.5;

    // Orbital hollows (eye sockets)
    const eyeL = gaussian2D(x - 31, y - 14, 15, 11) * frontMask;
    const eyeR = gaussian2D(x + 31, y - 14, 15, 11) * frontMask;
    z -= (eyeL + eyeR) * 8.5;

    // Subtle eyeball / eyelid bulge inside sockets
    const lidL = gaussian2D(x - 31, y - 14, 9, 5.5) * frontMask;
    const lidR = gaussian2D(x + 31, y - 14, 9, 5.5) * frontMask;
    z += (lidL + lidR) * 5.0;

    // Cheekbones (malar prominence)
    const cheekL = gaussian2D(x - 42, y + 6, 22, 18) * frontMask;
    const cheekR = gaussian2D(x + 42, y + 6, 22, 18) * frontMask;
    z += (cheekL + cheekR) * 6.5;

    // ---- NOSE SCULPTING (realistic test nose with mild dorsal hump & slight 2.2 mm deviation) ----
    // Nasal midline has slight realistic S-deviation (~ -2.2 mm around rhinion/tip) so "Eğrilik Düzeltme" works visibly
    const devT = smoothstep(22, -16, y);
    const devCenter = -2.2 * Math.sin(devT * Math.PI * 0.85);
    const nx = x - devCenter;

    // Radix (sellion dip between brow & bridge)
    const radix = gaussian2D(nx, y - 16, 10, 7.5) * frontMask;
    z += radix * 3.5;

    // Nasal bridge spine from sellion (y=16) to tip (y=-15)
    const bridgeProgress = smoothstep(18, -16, y);
    const bridgeWindow = smoothstep(22, 13, y) * smoothstep(-21, -11, y);
    const bridgeWidth = 7.8 + 3.2 * bridgeProgress;
    const bridgeRidge = Math.exp(-(nx * nx) / (2 * bridgeWidth * bridgeWidth)) * bridgeWindow * frontMask;

    // Distinct dorsal hump centered around y = +3 mm
    const hump = gaussian2D(nx, y - 3, 9.5, 8.5) * frontMask;

    // Nasal tip projection (pronasale at y = -14 mm)
    const tip = gaussian2D(nx, y + 14.5, 10.5, 8.5) * frontMask;

    // Alar wings (left & right flares around y = -16, x = +-16.5)
    const alarL = gaussian2D(x - (15.5 + devCenter * 0.6), y + 16.5, 7.2, 6.2) * frontMask;
    const alarR = gaussian2D(x + (15.5 - devCenter * 0.6), y + 16.5, 7.2, 6.2) * frontMask;

    // Columella ridge connecting tip to subnasale
    const columella = gaussian2D(nx, y + 20, 4.8, 4.5) * frontMask;

    // Subtle nostril indentations underneath alar base
    const nostrilL = gaussian2D(x - (8.2 + devCenter * 0.5), y + 21.5, 3.8, 3.0) * frontMask;
    const nostrilR = gaussian2D(x + (8.2 - devCenter * 0.5), y + 21.5, 3.8, 3.0) * frontMask;

    z += bridgeRidge * (10.5 + 9.5 * bridgeProgress) + hump * 4.2 + tip * 15.8 + (alarL + alarR) * 8.2 + columella * 5.8 - (nostrilL + nostrilR) * 3.8;
    y -= tip * 1.8 + columella * 1.4;
    x += (alarL - alarR) * 2.4;

    // Upper lip & philtrum + mouth & chin
    const upperLip = gaussian2D(x, y + 36, 23, 7) * frontMask;
    const lowerLip = gaussian2D(x, y + 48, 21, 7.5) * frontMask;
    const mouthCrease = gaussian2D(x, y + 42, 20, 2.2) * frontMask;
    const chin = gaussian2D(x, y + 73, 20, 14) * frontMask;

    z += upperLip * 7.2 + lowerLip * 6.8 - mouthCrease * 3.5 + chin * 9.5;
    y -= chin * 2.5;
  }

  // Subtle ears on sides (|x| > 70, y around 0..10, z slightly behind midline)
  const earSide = smoothstep(0.75, 0.98, Math.abs(sinP));
  const earVertical = gaussian2D(y - 2, cosP * 90 + 12, 14, 15);
  x += Math.sign(sinP) * earSide * earVertical * 11.5;

  return [x, y, z];
}

export function createDemoHeadBundle(): {
  sceneGroup: THREE.Group;
  headMesh: THREE.Mesh;
  result: ReconstructionResult;
} {
  const uSegs = 144;
  const vSegs = 108;

  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];

  for (let iv = 0; iv <= vSegs; iv++) {
    const v = 1 - iv / vSegs; // top=1 -> bottom=0
    for (let iu = 0; iu <= uSegs; iu++) {
      const u = iu / uSegs;
      const [xMm, yMm, zMm] = evaluateHeadPointMm(u, v);
      positions.push(xMm * 0.001, yMm * 0.001, zMm * 0.001);
      uvs.push(u, v);
    }
  }

  const rowStride = uSegs + 1;
  for (let iv = 0; iv < vSegs; iv++) {
    for (let iu = 0; iu < uSegs; iu++) {
      const a = iv * rowStride + iu;
      const b = a + 1;
      const c = (iv + 1) * rowStride + iu;
      const d = c + 1;
      indices.push(a, c, b);
      indices.push(b, c, d);
    }
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();

  const texture = createProceduralFaceTexture();
  const material = new THREE.MeshStandardMaterial({
    map: texture,
    roughness: 0.74,
    metalness: 0.02,
    envMapIntensity: 0.35,
  });

  const headMesh = new THREE.Mesh(geometry, material);
  headMesh.name = 'DemoHumanHead';
  headMesh.castShadow = true;
  headMesh.receiveShadow = true;

  const sceneGroup = new THREE.Group();
  sceneGroup.add(headMesh);

  // Exact landmarks sampled directly from the sculpted demo head coordinates (in meters)
  const landmarks_3d: Landmarks3D = {
    glabella: [0, 0.028, 0.095],
    sellion: [-0.0002, 0.016, 0.091],
    rhinion: [-0.0017, 0.003, 0.1045],
    pronasale: [-0.0018, -0.0145, 0.1165],
    subnasale: [-0.0008, -0.023, 0.0985],
    upper_lip: [0, -0.036, 0.097],
    alar_left: [0.0165, -0.0165, 0.0975],
    alar_right: [-0.0178, -0.0165, 0.0975],
    columella: [-0.0012, -0.0195, 0.106],
  };

  const result: ReconstructionResult = {
    job_id: 'demo-katan-001',
    source: 'demo',
    model_url: 'internal://demo-head',
    unit_scale_mm: 1000,
    head_center: [0, -0.005, 0.01],
    landmarks_3d,
    timings_ms: {
      validation: 340,
      geometry: 14200,
      texture: 3150,
      total: 17690,
    },
    video_frames_used: 4,
  };

  return { sceneGroup, headMesh, result };
}
