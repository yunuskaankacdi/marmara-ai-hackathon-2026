import React, { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { CAMERA_PRESETS, ORDERED_VIEW_IDS } from '../config/noseTools';
import { buildMeasurementOverlay, computeAnatomicalMetrics } from '../three/measurements';
import { loadHeadPairFromResult, type LoadedHeadPair } from '../three/modelLoader';
import { NoseDeformer } from '../three/noseDeformer';
import type {
  AnatomicalMetricSnapshot,
  CompareMode,
  DeformerMode,
  Landmarks3D,
  NoseToolValues,
  ProjectedLabelBadge,
  ProjectedLineSegment,
  ReconstructionResult,
  ViewId,
} from '../types/rhinoplasty';

export interface SceneHandle {
  beforeGroup: THREE.Group;
  afterGroup: THREE.Group;
  boundingCenter: THREE.Vector3;
  boundingSize: THREE.Vector3;
}

interface ThreeViewportProps {
  reconstruction: ReconstructionResult;
  toolValues: NoseToolValues;
  deformerMode: DeformerMode;
  compareMode: CompareMode;
  activeView: ViewId;
  viewTriggerSeq: number;
  showMeasurements: boolean;
  showHeatmap: boolean;
  peekOriginal: boolean;
  onSceneReady: (handle: SceneHandle) => void;
  onHasMorphTargetsChange?: (hasMorphs: boolean) => void;
  onMetricsUpdate: (
    beforeMetrics: AnatomicalMetricSnapshot,
    afterMetrics: AnatomicalMetricSnapshot,
    maxDispMm: number,
  ) => void;
  onViewManualChange?: () => void;
}

interface OverlaySnapshot {
  beforeLines: ProjectedLineSegment[];
  beforeBadges: ProjectedLabelBadge[];
  afterLines: ProjectedLineSegment[];
  afterBadges: ProjectedLabelBadge[];
}

function addClinicalLights(scene: THREE.Scene): void {
  const hemi = new THREE.HemisphereLight(0xfffaf5, 0xd8dde6, 0.42);
  scene.add(hemi);

  const keyLight = new THREE.DirectionalLight(0xfff8f0, 0.68);
  keyLight.position.set(1.3, 1.5, 2.2);
  scene.add(keyLight);

  const fillLight = new THREE.DirectionalLight(0xf3f7fc, 0.36);
  fillLight.position.set(-1.6, 0.35, 1.55);
  scene.add(fillLight);

  // Soft lower bounce light illuminates nostrils, columella & subnasale in Alt (Basal) view
  const basalFill = new THREE.DirectionalLight(0xfff5eb, 0.2);
  basalFill.position.set(0.0, -1.6, 1.7);
  scene.add(basalFill);

  const rimLight = new THREE.DirectionalLight(0xffffff, 0.3);
  rimLight.position.set(0, 1.4, -2.0);
  scene.add(rimLight);
}

function shortestAngleDiff(from: number, to: number): number {
  let diff = (to - from) % (Math.PI * 2);
  if (diff > Math.PI) diff -= Math.PI * 2;
  if (diff < -Math.PI) diff += Math.PI * 2;
  return diff;
}

export const ThreeViewport: React.FC<ThreeViewportProps> = ({
  reconstruction,
  toolValues,
  deformerMode,
  compareMode,
  activeView,
  viewTriggerSeq,
  showMeasurements,
  showHeatmap,
  peekOriginal,
  onSceneReady,
  onHasMorphTargetsChange,
  onMetricsUpdate,
  onViewManualChange,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [curtainRatio, setCurtainRatio] = useState(0.5);
  const [isDraggingCurtain, setIsDraggingCurtain] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [isLoadingMesh, setIsLoadingMesh] = useState(true);
  const [maxDispMm, setMaxDispMm] = useState(0);
  const [overlay, setOverlay] = useState<OverlaySnapshot>({
    beforeLines: [],
    beforeBadges: [],
    afterLines: [],
    afterBadges: [],
  });

  // Mutable engine refs shared with RAF loop
  const engineRef = useRef<{
    renderer: THREE.WebGLRenderer;
    camera: THREE.PerspectiveCamera;
    controls: OrbitControls;
    beforeScene: THREE.Scene;
    afterScene: THREE.Scene;
    loaded: LoadedHeadPair | null;
    deformer: NoseDeformer | null;
    deformedLandmarks: Landmarks3D | null;
    beforeMetrics: AnatomicalMetricSnapshot | null;
    afterMetrics: AnatomicalMetricSnapshot | null;
    baseDist: number;
    anim: {
      active: boolean;
      startTime: number;
      duration: number;
      startAz: number;
      startEl: number;
      startDist: number;
      endAz: number;
      endEl: number;
      endDist: number;
      startTarget: THREE.Vector3;
      endTarget: THREE.Vector3;
    };
  } | null>(null);

  const propsRef = useRef({
    toolValues,
    showHeatmap,
    deformerMode,
    compareMode,
    showMeasurements,
    peekOriginal,
    curtainRatio,
    onViewManualChange,
  });
  propsRef.current = {
    toolValues,
    showHeatmap,
    deformerMode,
    compareMode,
    showMeasurements,
    peekOriginal,
    curtainRatio,
    onViewManualChange,
  };

  // Initialize Three.js Renderer, Scenes, Camera, Controls
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      preserveDrawingBuffer: true,
      powerPreference: 'high-performance',
    });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 0.86;
    renderer.autoClear = false;
    renderer.domElement.className = 'three-canvas';
    container.appendChild(renderer.domElement);

    const pmrem = new THREE.PMREMGenerator(renderer);
    const roomEnv = new RoomEnvironment();
    const studioEnvTex = pmrem.fromScene(roomEnv, 0.04).texture;
    roomEnv.dispose();

    const beforeScene = new THREE.Scene();
    beforeScene.background = new THREE.Color('#eef2f6');
    beforeScene.environment = studioEnvTex;
    addClinicalLights(beforeScene);

    const afterScene = new THREE.Scene();
    afterScene.background = new THREE.Color('#eef2f6');
    afterScene.environment = studioEnvTex;
    addClinicalLights(afterScene);

    const camera = new THREE.PerspectiveCamera(32, 1, 0.01, 50);
    camera.position.set(0, 0, 0.72);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.enablePan = true;
    controls.minDistance = 0.25;
    controls.maxDistance = 2.0;

    engineRef.current = {
      renderer,
      camera,
      controls,
      beforeScene,
      afterScene,
      loaded: null,
      deformer: null,
      deformedLandmarks: null,
      beforeMetrics: null,
      afterMetrics: null,
      baseDist: 0.72,
      anim: {
        active: false,
        startTime: 0,
        duration: 340,
        startAz: 0,
        startEl: 0,
        startDist: 0.72,
        endAz: 0,
        endEl: 0,
        endDist: 0.72,
        startTarget: new THREE.Vector3(),
        endTarget: new THREE.Vector3(),
      },
    };

    const handleControlStart = () => {
      if (engineRef.current) {
        engineRef.current.anim.active = false;
      }
      propsRef.current.onViewManualChange?.();
    };
    controls.addEventListener('start', handleControlStart);

    const handleResize = () => {
      const eng = engineRef.current;
      if (!eng || !container) return;
      const w = Math.max(1, container.clientWidth);
      const h = Math.max(1, container.clientHeight);
      eng.renderer.setSize(w, h);
    };
    const resizeObs = new ResizeObserver(handleResize);
    resizeObs.observe(container);
    handleResize();

    let rafId = 0;
    let lastOverlayHash = '';

    const animate = () => {
      rafId = requestAnimationFrame(animate);
      const eng = engineRef.current;
      if (!eng || !container) return;

      const w = Math.max(1, container.clientWidth);
      const h = Math.max(1, container.clientHeight);

      // Update camera preset spherical interpolation if active
      if (eng.anim.active) {
        const elapsed = performance.now() - eng.anim.startTime;
        const rawT = Math.min(1, elapsed / eng.anim.duration);
        const t = 1 - Math.pow(1 - rawT, 3); // cubic ease-out

        const az = eng.anim.startAz + shortestAngleDiff(eng.anim.startAz, eng.anim.endAz) * t;
        const el = eng.anim.startEl + (eng.anim.endEl - eng.anim.startEl) * t;
        const dist = eng.anim.startDist + (eng.anim.endDist - eng.anim.startDist) * t;

        eng.controls.target.lerpVectors(eng.anim.startTarget, eng.anim.endTarget, t);
        const cosEl = Math.cos(el);
        eng.camera.position.set(
          eng.controls.target.x + dist * cosEl * Math.sin(az),
          eng.controls.target.y + dist * Math.sin(el),
          eng.controls.target.z + dist * cosEl * Math.cos(az),
        );
        if (rawT >= 1) {
          eng.anim.active = false;
        }
      }

      eng.controls.update();

      const {
        compareMode: mode,
        showMeasurements: showMeas,
        peekOriginal: peek,
        curtainRatio: ratio,
      } = propsRef.current;

      // Render pass
      if (mode === 'single') {
        eng.renderer.setScissorTest(false);
        eng.renderer.setViewport(0, 0, w, h);
        eng.camera.aspect = w / h;
        eng.camera.updateProjectionMatrix();
        eng.renderer.clear(true, true, true);
        eng.renderer.render(peek ? eng.beforeScene : eng.afterScene, eng.camera);
      } else if (mode === 'side_by_side') {
        const halfW = Math.floor(w / 2);
        const rightW = w - halfW;
        eng.camera.aspect = Math.max(0.2, halfW / h);
        eng.camera.updateProjectionMatrix();

        eng.renderer.setScissorTest(true);

        // Left: ÖNCESİ
        eng.renderer.setViewport(0, 0, halfW, h);
        eng.renderer.setScissor(0, 0, halfW, h);
        eng.renderer.clear(true, true, true);
        eng.renderer.render(eng.beforeScene, eng.camera);

        // Right: SONRASI
        eng.renderer.setViewport(halfW, 0, rightW, h);
        eng.renderer.setScissor(halfW, 0, rightW, h);
        eng.renderer.clear(true, true, true);
        eng.renderer.render(eng.afterScene, eng.camera);
      } else {
        // Curtain wipe
        const splitPx = Math.max(1, Math.min(w - 1, Math.round(w * ratio)));
        eng.camera.aspect = w / h;
        eng.camera.updateProjectionMatrix();
        eng.renderer.setScissorTest(true);

        // Left of curtain: ÖNCESİ
        eng.renderer.setViewport(0, 0, w, h);
        eng.renderer.setScissor(0, 0, splitPx, h);
        eng.renderer.clear(true, true, true);
        eng.renderer.render(eng.beforeScene, eng.camera);

        // Right of curtain: SONRASI
        eng.renderer.setViewport(0, 0, w, h);
        eng.renderer.setScissor(splitPx, 0, w - splitPx, h);
        eng.renderer.clear(true, true, true);
        eng.renderer.render(eng.afterScene, eng.camera);
      }

      // Measurement overlay projection (only re-set React state when values actually changed)
      if (showMeas && eng.loaded && eng.deformedLandmarks && eng.beforeMetrics && eng.afterMetrics) {
        let nextOverlay: OverlaySnapshot;
        if (mode === 'side_by_side') {
          const halfW = Math.floor(w / 2);
          const leftOv = buildMeasurementOverlay(
            eng.loaded.landmarks,
            eng.beforeMetrics,
            eng.camera,
            0,
            0,
            halfW,
            h,
          );
          const rightOv = buildMeasurementOverlay(
            eng.deformedLandmarks,
            eng.afterMetrics,
            eng.camera,
            halfW,
            0,
            w - halfW,
            h,
          );
          nextOverlay = {
            beforeLines: leftOv.lines,
            beforeBadges: leftOv.badges,
            afterLines: rightOv.lines,
            afterBadges: rightOv.badges,
          };
        } else {
          const activeLandmarks = peek ? eng.loaded.landmarks : eng.deformedLandmarks;
          const activeMetrics = peek ? eng.beforeMetrics : eng.afterMetrics;
          const singleOv = buildMeasurementOverlay(
            activeLandmarks,
            activeMetrics,
            eng.camera,
            0,
            0,
            w,
            h,
          );
          nextOverlay = {
            beforeLines: [],
            beforeBadges: [],
            afterLines: singleOv.lines,
            afterBadges: singleOv.badges,
          };
        }

        const hash =
          `${w}:${h}:${mode}:${peek}:${eng.camera.position.x.toFixed(4)}:${eng.camera.position.y.toFixed(4)}:${eng.camera.position.z.toFixed(4)}:` +
          `${nextOverlay.afterLines.map((l) => l.x1.toFixed(1) + ',' + l.y1.toFixed(1) + l.valueText).join('|')}`;
        if (hash !== lastOverlayHash) {
          lastOverlayHash = hash;
          setOverlay(nextOverlay);
        }
      } else if (lastOverlayHash !== '') {
        lastOverlayHash = '';
        setOverlay({
          beforeLines: [],
          beforeBadges: [],
          afterLines: [],
          afterBadges: [],
        });
      }
    };

    rafId = requestAnimationFrame(animate);

    return () => {
      cancelAnimationFrame(rafId);
      resizeObs.disconnect();
      controls.removeEventListener('start', handleControlStart);
      controls.dispose();
      studioEnvTex.dispose();
      pmrem.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
      engineRef.current = null;
    };
  }, []);

  // Load 3D head mesh when reconstruction changes
  useEffect(() => {
    let cancelled = false;
    setIsLoadingMesh(true);
    setLoadError(null);

    loadHeadPairFromResult(reconstruction)
      .then((loaded) => {
        if (cancelled || !engineRef.current) return;
        const eng = engineRef.current;

        // Remove previous heads
        if (eng.loaded) {
          eng.beforeScene.remove(eng.loaded.beforeGroup);
          eng.afterScene.remove(eng.loaded.afterGroup);
        }

        eng.loaded = loaded;
        eng.beforeScene.add(loaded.beforeGroup);
        eng.afterScene.add(loaded.afterGroup);

        const maxDim = Math.max(
          loaded.boundingSize.x,
          loaded.boundingSize.y,
          loaded.boundingSize.z,
        );
        const baseDist = (maxDim * 0.96) / Math.tan(THREE.MathUtils.degToRad(16));
        eng.baseDist = baseDist;

        // Target slightly centered toward nose/face height
        const noseTarget = new THREE.Vector3(
          loaded.boundingCenter.x,
          (loaded.landmarks.sellion[1] + loaded.landmarks.pronasale[1]) * 0.5,
          loaded.boundingCenter.z,
        );
        eng.controls.target.copy(noseTarget);
        eng.controls.minDistance = maxDim * 0.6;
        eng.controls.maxDistance = maxDim * 5.0;
        eng.camera.near = maxDim * 0.02;
        eng.camera.far = maxDim * 40;
        eng.camera.position.set(noseTarget.x, noseTarget.y, noseTarget.z + baseDist);
        eng.camera.updateProjectionMatrix();
        eng.controls.update();

        const activeMorphTargets = loaded.morphTargets ?? reconstruction.morph_targets;
        onHasMorphTargetsChange?.(
          Boolean(activeMorphTargets && Object.keys(activeMorphTargets).length > 0),
        );

        const deformer = new NoseDeformer(
          loaded.afterMesh,
          loaded.unitScaleMm,
          loaded.landmarks,
          activeMorphTargets,
        );
        eng.deformer = deformer;

        const beforeMetrics = computeAnatomicalMetrics(
          loaded.landmarks,
          loaded.unitScaleMm,
        );
        eng.beforeMetrics = beforeMetrics;

        const latestProps = propsRef.current;
        const deformedLandmarks = deformer.applyValues(
          latestProps.toolValues,
          latestProps.showHeatmap,
          latestProps.deformerMode,
        );
        eng.deformedLandmarks = deformedLandmarks;

        const afterMetrics = computeAnatomicalMetrics(
          deformedLandmarks,
          loaded.unitScaleMm,
          latestProps.toolValues,
        );
        eng.afterMetrics = afterMetrics;
        setMaxDispMm(deformer.maxDisplacementMm);
        onMetricsUpdate(beforeMetrics, afterMetrics, deformer.maxDisplacementMm);

        onSceneReady({
          beforeGroup: loaded.beforeGroup,
          afterGroup: loaded.afterGroup,
          boundingCenter: noseTarget.clone(),
          boundingSize: loaded.boundingSize.clone(),
        });

        setIsLoadingMesh(false);
      })
      .catch((err) => {
        if (!cancelled) {
          setLoadError(err instanceof Error ? err.message : '3D model yüklenemedi.');
          setIsLoadingMesh(false);
        }
      });

    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [reconstruction]);

  // Apply real-time 60 FPS nose deformation whenever sliders, A/B mode or heatmap toggle change
  useEffect(() => {
    const eng = engineRef.current;
    if (!eng || !eng.deformer || !eng.loaded || !eng.beforeMetrics) return;

    const deformedLandmarks = eng.deformer.applyValues(
      toolValues,
      showHeatmap,
      deformerMode,
    );
    eng.deformedLandmarks = deformedLandmarks;

    const afterMetrics = computeAnatomicalMetrics(
      deformedLandmarks,
      eng.loaded.unitScaleMm,
      toolValues,
    );
    eng.afterMetrics = afterMetrics;
    setMaxDispMm(eng.deformer.maxDisplacementMm);
    onMetricsUpdate(eng.beforeMetrics, afterMetrics, eng.deformer.maxDisplacementMm);
  }, [toolValues, showHeatmap, deformerMode, onMetricsUpdate]);

  // Animate camera smoothly to selected canonical view
  useEffect(() => {
    const eng = engineRef.current;
    if (!eng || !eng.loaded) return;

    const preset = CAMERA_PRESETS[activeView];
    const target = new THREE.Vector3(
      eng.loaded.boundingCenter.x,
      (eng.loaded.landmarks.sellion[1] + eng.loaded.landmarks.pronasale[1]) * 0.5,
      eng.loaded.boundingCenter.z,
    );

    const rel = new THREE.Vector3().subVectors(eng.camera.position, eng.controls.target);
    const startDist = Math.max(0.05, rel.length());
    const startAz = Math.atan2(rel.x, rel.z);
    const startEl = Math.asin(THREE.MathUtils.clamp(rel.y / startDist, -0.999, 0.999));

    eng.anim = {
      active: true,
      startTime: performance.now(),
      duration: 340,
      startAz,
      startEl,
      startDist,
      endAz: THREE.MathUtils.degToRad(preset.azimuthDeg),
      endEl: THREE.MathUtils.degToRad(preset.elevationDeg),
      endDist: eng.baseDist * preset.distanceMultiplier,
      startTarget: eng.controls.target.clone(),
      endTarget: target,
    };
  }, [activeView, viewTriggerSeq]);

  // Curtain drag handling
  useEffect(() => {
    if (!isDraggingCurtain) return;
    const handleMove = (e: PointerEvent) => {
      const el = containerRef.current;
      if (!el) return;
      const rect = el.getBoundingClientRect();
      const ratio = THREE.MathUtils.clamp((e.clientX - rect.left) / rect.width, 0.05, 0.95);
      setCurtainRatio(ratio);
    };
    const handleUp = () => setIsDraggingCurtain(false);

    window.addEventListener('pointermove', handleMove);
    window.addEventListener('pointerup', handleUp);
    window.addEventListener('pointercancel', handleUp);
    return () => {
      window.removeEventListener('pointermove', handleMove);
      window.removeEventListener('pointerup', handleUp);
      window.removeEventListener('pointercancel', handleUp);
    };
  }, [isDraggingCurtain]);

  return (
    <div ref={containerRef} className="viewport-canvas-wrap">
      {isLoadingMesh && (
        <div className="viewport-status-overlay">
          <div className="spinner" />
          <span>3D kafa ve ten dokusu sahneye yükleniyor...</span>
        </div>
      )}

      {loadError && (
        <div className="viewport-status-overlay error">
          <span>{loadError}</span>
        </div>
      )}

      {/* Measurement SVG Overlay */}
      {showMeasurements && (
        <svg className="measurement-svg" aria-hidden="true">
          {[...overlay.beforeLines, ...overlay.afterLines].map((line, i) => (
            <line
              key={`${line.id}-${i}`}
              x1={line.x1}
              y1={line.y1}
              x2={line.x2}
              y2={line.y2}
              stroke={line.color}
              strokeWidth={2}
              strokeDasharray={line.dashed ? '5 4' : undefined}
            />
          ))}
          {[...overlay.beforeBadges, ...overlay.afterBadges].map((badge, i) => (
            <g key={`${badge.id}-${i}`} transform={`translate(${badge.x}, ${badge.y})`}>
              <rect
                x={-4}
                y={-13}
                width={badge.text.length * 6.8 + 14}
                height={20}
                rx={5}
                fill="rgba(15, 23, 42, 0.84)"
                stroke={badge.color}
                strokeWidth={1}
              />
              <text x={3} y={1} fill="#ffffff" fontSize={11} fontWeight={600}>
                {badge.text}
              </text>
            </g>
          ))}
        </svg>
      )}

      {/* Explicit Before / After Labels */}
      {compareMode === 'single' && (
        <div className={`stage-badge ${peekOriginal ? 'before' : 'after'}`}>
          {peekOriginal ? 'ÖNCESİ (Orijinal)' : 'SONRASI (Simülasyon)'}
        </div>
      )}

      {compareMode === 'side_by_side' && (
        <>
          <div className="side-divider" />
          <div className="stage-badge left-corner before">ÖNCESİ (Orijinal)</div>
          <div className="stage-badge right-corner after">SONRASI (Simülasyon)</div>
        </>
      )}

      {compareMode === 'curtain' && (
        <>
          <div className="stage-badge left-corner before">ÖNCESİ</div>
          <div className="stage-badge right-corner after">SONRASI</div>
          <div
            className="curtain-line"
            style={{ left: `${curtainRatio * 100}%` }}
            onPointerDown={(e) => {
              e.stopPropagation();
              setIsDraggingCurtain(true);
            }}
          >
            <div className="curtain-handle" title="Sürükleyerek karşılaştırın">
              <span>◀ ▶</span>
            </div>
          </div>
        </>
      )}

      {/* Heatmap Colorbar Legend */}
      {showHeatmap && (
        <div className="heatmap-legend">
          <div className="heatmap-legend-title">
            Fark Isı Haritası (Maks: {maxDispMm.toFixed(1)} mm)
          </div>
          <div className="heatmap-bar" />
          <div className="heatmap-ticks">
            <span>0 mm</span>
            <span>1.5 mm</span>
            <span>3.0 mm</span>
            <span>4+ mm</span>
          </div>
        </div>
      )}

      {/* Subtle Orbit Instruction */}
      <div className="orbit-hint">
        Sürükle: Döndür · Tekerlek: Yakınlaştır · Görünümler:{' '}
        {ORDERED_VIEW_IDS.map((id) => CAMERA_PRESETS[id].angleTag).join(' · ')}
      </div>
    </div>
  );
};
