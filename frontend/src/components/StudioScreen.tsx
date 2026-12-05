import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowLeft,
  Columns2,
  Download,
  Eye,
  FileJson,
  FileSpreadsheet,
  Film,
  Flame,
  ImageDown,
  Layers,
  Ruler,
  SlidersHorizontal,
  SplitSquareHorizontal,
  Timer,
  X,
} from 'lucide-react';
import {
  CAMERA_PRESETS,
  DEFAULT_TOOL_VALUES,
  isSameToolValues,
  ORDERED_VIEW_IDS,
} from '../config/noseTools';
import {
  exportChangesJson,
  exportGroupAsGlb,
  exportGroupAsObjWithTexture,
} from '../three/exportUtils';
import {
  downloadCanvasAsPdf,
  downloadCanvasAsPng,
  generateSixViewPaftaCanvas,
} from '../three/paftaGenerator';
import type {
  AnatomicalMetricSnapshot,
  ClinicalPreset,
  CompareMode,
  DeformerMode,
  NoseToolDefinition,
  NoseToolId,
  NoseToolValues,
  ReconstructionResult,
  ViewId,
} from '../types/rhinoplasty';
import { ThreeViewport, type SceneHandle } from './ThreeViewport';
import { ToolPanel } from './ToolPanel';

interface StudioScreenProps {
  reconstruction: ReconstructionResult;
  onBackToUpload: () => void;
}

export const StudioScreen: React.FC<StudioScreenProps> = ({
  reconstruction,
  onBackToUpload,
}) => {
  const [history, setHistory] = useState<NoseToolValues[]>([{ ...DEFAULT_TOOL_VALUES }]);
  const [historyIdx, setHistoryIdx] = useState(0);
  const [toolValues, setToolValues] = useState<NoseToolValues>({ ...DEFAULT_TOOL_VALUES });

  const [selectedToolId, setSelectedToolId] = useState<NoseToolId | null>(null);
  const [activeView, setActiveView] = useState<ViewId>('front');
  const [viewTriggerSeq, setViewTriggerSeq] = useState(0);
  const [autoCamera, setAutoCamera] = useState(true);
  const [showAbToggle] = useState<boolean>(
    () => new URLSearchParams(window.location.search).get('ab') === '1',
  );
  const [deformerMode, setDeformerMode] = useState<DeformerMode>('procedural');
  const [hasMorphTargets, setHasMorphTargets] = useState(
    Boolean(reconstruction.morph_targets && Object.keys(reconstruction.morph_targets).length > 0),
  );

  const [compareMode, setCompareMode] = useState<CompareMode>('single');
  const [showMeasurements, setShowMeasurements] = useState(false);
  const [showHeatmap, setShowHeatmap] = useState(false);
  const [peekOriginal, setPeekOriginal] = useState(false);
  const [showExportMenu, setShowExportMenu] = useState(false);
  const [exportStatus, setExportStatus] = useState<string | null>(null);
  const [dismissedWarnings, setDismissedWarnings] = useState(false);

  const [beforeMetrics, setBeforeMetrics] = useState<AnatomicalMetricSnapshot | null>(null);
  const [afterMetrics, setAfterMetrics] = useState<AnatomicalMetricSnapshot | null>(null);

  const sceneHandleRef = useRef<SceneHandle | null>(null);
  const exportMenuRef = useRef<HTMLDivElement | null>(null);

  const commitValues = useCallback(
    (nextValues: NoseToolValues) => {
      setHistory((prev) => {
        const current = prev[historyIdx];
        if (current && isSameToolValues(current, nextValues)) {
          return prev;
        }
        const truncated = prev.slice(0, historyIdx + 1);
        const updated = [...truncated, { ...nextValues }];
        setHistoryIdx(updated.length - 1);
        return updated;
      });
    },
    [historyIdx],
  );

  const handleUndo = useCallback(() => {
    if (historyIdx <= 0) return;
    const nextIdx = historyIdx - 1;
    setHistoryIdx(nextIdx);
    setToolValues({ ...history[nextIdx] });
  }, [history, historyIdx]);

  const handleRedo = useCallback(() => {
    if (historyIdx >= history.length - 1) return;
    const nextIdx = historyIdx + 1;
    setHistoryIdx(nextIdx);
    setToolValues({ ...history[nextIdx] });
  }, [history, historyIdx]);

  const handleResetAll = useCallback(() => {
    const clean = { ...DEFAULT_TOOL_VALUES };
    setToolValues(clean);
    commitValues(clean);
  }, [commitValues]);

  // Keyboard shortcuts for Undo / Redo
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'z') {
        e.preventDefault();
        if (e.shiftKey) handleRedo();
        else handleUndo();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [handleUndo, handleRedo]);

  // Close export popover when clicking outside
  useEffect(() => {
    if (!showExportMenu) return;
    const handleClick = (e: MouseEvent) => {
      if (exportMenuRef.current && !exportMenuRef.current.contains(e.target as Node)) {
        setShowExportMenu(false);
      }
    };
    window.addEventListener('mousedown', handleClick);
    return () => window.removeEventListener('mousedown', handleClick);
  }, [showExportMenu]);

  const triggerView = useCallback((viewId: ViewId) => {
    setActiveView(viewId);
    setViewTriggerSeq((n) => n + 1);
  }, []);

  const handleSelectTool = useCallback(
    (tool: NoseToolDefinition) => {
      setSelectedToolId(tool.id);
      if (autoCamera) {
        triggerView(tool.primaryView);
      }
    },
    [autoCamera, triggerView],
  );

  const handlePreviewValue = useCallback((tool: NoseToolDefinition, value: number) => {
    setToolValues((prev) => ({
      ...prev,
      [tool.id]: value,
    }));
  }, []);

  const handleCommitValue = useCallback(
    (tool: NoseToolDefinition, value: number) => {
      setToolValues((prev) => {
        const next = { ...prev, [tool.id]: value };
        commitValues(next);
        return next;
      });
    },
    [commitValues],
  );

  const handleResetTool = useCallback(
    (tool: NoseToolDefinition) => {
      setToolValues((prev) => {
        const next = { ...prev, [tool.id]: tool.defaultValue };
        commitValues(next);
        return next;
      });
    },
    [commitValues],
  );

  const handleApplyPreset = useCallback(
    (preset: ClinicalPreset) => {
      const next: NoseToolValues = {
        ...DEFAULT_TOOL_VALUES,
        ...preset.values,
      };
      setToolValues(next);
      commitValues(next);
      if (autoCamera) {
        triggerView('oblique_right');
      }
    },
    [autoCamera, commitValues, triggerView],
  );

  const handleSceneReady = useCallback((handle: SceneHandle) => {
    sceneHandleRef.current = handle;
  }, []);

  const handleMetricsUpdate = useCallback(
    (beforeM: AnatomicalMetricSnapshot, afterM: AnatomicalMetricSnapshot) => {
      setBeforeMetrics(beforeM);
      setAfterMetrics(afterM);
    },
    [],
  );

  const runExport = async (
    kind:
      | 'orig_glb'
      | 'edited_glb'
      | 'orig_obj'
      | 'edited_obj'
      | 'json'
      | 'pafta_png'
      | 'pafta_pdf',
  ) => {
    const handle = sceneHandleRef.current;
    if (!handle) return;
    setShowExportMenu(false);

    try {
      if (kind === 'orig_glb') {
        setExportStatus('Düzenlenmemiş dokulu GLB hazırlanıyor...');
        await exportGroupAsGlb(
          handle.beforeGroup,
          `katan_orijinal_${reconstruction.job_id}.glb`,
          true,
        );
      } else if (kind === 'edited_glb') {
        setExportStatus('Düzenlenmiş dokulu GLB hazırlanıyor...');
        await exportGroupAsGlb(
          handle.afterGroup,
          `katan_simulasyon_${reconstruction.job_id}.glb`,
          true,
        );
      } else if (kind === 'orig_obj') {
        setExportStatus('Orijinal OBJ + MTL + PNG doku hazırlanıyor...');
        await exportGroupAsObjWithTexture(
          handle.beforeGroup,
          `katan_orijinal_${reconstruction.job_id}`,
        );
      } else if (kind === 'edited_obj') {
        setExportStatus('Simülasyon OBJ + MTL + PNG doku hazırlanıyor...');
        await exportGroupAsObjWithTexture(
          handle.afterGroup,
          `katan_simulasyon_${reconstruction.job_id}`,
        );
      } else if (kind === 'json') {
        if (beforeMetrics && afterMetrics) {
          exportChangesJson(reconstruction, toolValues, beforeMetrics, afterMetrics);
        }
      } else if (kind === 'pafta_png' || kind === 'pafta_pdf') {
        if (!beforeMetrics || !afterMetrics) return;
        setExportStatus('6 görünüm paftası oluşturuluyor...');
        const canvas = await generateSixViewPaftaCanvas({
          beforeGroup: handle.beforeGroup,
          afterGroup: handle.afterGroup,
          boundingCenter: handle.boundingCenter,
          boundingSize: handle.boundingSize,
          reconstruction,
          values: toolValues,
          metricsBefore: beforeMetrics,
          metricsAfter: afterMetrics,
        });
        if (kind === 'pafta_png') {
          downloadCanvasAsPng(canvas, `katan_pafta_${reconstruction.job_id}.png`);
        } else {
          downloadCanvasAsPdf(canvas, `katan_pafta_${reconstruction.job_id}.pdf`);
        }
      }
    } finally {
      setExportStatus(null);
    }
  };

  const totalSec = (reconstruction.timings_ms.total / 1000).toFixed(1);

  return (
    <div className="studio-page">
      <header className="studio-topbar">
        <div className="studio-brand-left">
          <button type="button" className="btn btn-sm btn-ghost" onClick={onBackToUpload}>
            <ArrowLeft size={15} />
            <span>Yeni Yükleme</span>
          </button>

          <div className="studio-title-badge">
            <span className="brand-dot" />
            <strong>Katan 3D Stüdyo</strong>
            <span className="source-tag">
              {reconstruction.source === 'demo'
                ? 'Demo Kafa'
                : reconstruction.source === 'local_glb'
                  ? 'Yerel GLB'
                  : reconstruction.source === 'flame_json'
                    ? 'FLAME 5023 (İndeksli)'
                    : 'Canlı Pipeline'}
            </span>
          </div>

          <div className="timing-chip" title="Yüklemeden düzenlenebilir modele geçen süre">
            <Timer size={14} />
            <span>{totalSec} sn</span>
          </div>

          {reconstruction.video_frames_used && reconstruction.video_frames_used > 0 ? (
            <div className="video-bonus-chip" title="Kısa videodan seçilen en net ek kareler">
              <Film size={13} />
              <span>+{reconstruction.video_frames_used} Video (+5 Bonus)</span>
            </div>
          ) : null}
        </div>

        <div className="compare-tabs" role="group" aria-label="Karşılaştırma Modu">
          <button
            type="button"
            className={`compare-tab ${compareMode === 'single' ? 'active' : ''}`}
            onClick={() => setCompareMode('single')}
          >
            <SlidersHorizontal size={14} />
            <span>Düzenleme</span>
          </button>
          <button
            type="button"
            className={`compare-tab ${compareMode === 'side_by_side' ? 'active' : ''}`}
            onClick={() => setCompareMode('side_by_side')}
          >
            <Columns2 size={14} />
            <span>Yan Yana</span>
          </button>
          <button
            type="button"
            className={`compare-tab ${compareMode === 'curtain' ? 'active' : ''}`}
            onClick={() => setCompareMode('curtain')}
          >
            <SplitSquareHorizontal size={14} />
            <span>Perde</span>
          </button>
        </div>

        <div className="studio-tools-right">
          {compareMode === 'single' && (
            <button
              type="button"
              className={`btn btn-sm ${peekOriginal ? 'btn-amber' : 'btn-outline'}`}
              onPointerDown={() => setPeekOriginal(true)}
              onPointerUp={() => setPeekOriginal(false)}
              onPointerLeave={() => setPeekOriginal(false)}
              title="Basılı tutarak orijinal burnu görün"
            >
              <Eye size={14} />
              <span>Öncesi (Basılı Tut)</span>
            </button>
          )}

          <button
            type="button"
            className={`btn btn-sm ${showMeasurements ? 'btn-teal' : 'btn-outline'}`}
            onClick={() => setShowMeasurements((v) => !v)}
          >
            <Ruler size={14} />
            <span>Ölçüm Çizgisi</span>
          </button>

          <button
            type="button"
            className={`btn btn-sm ${showHeatmap ? 'btn-teal' : 'btn-outline'}`}
            onClick={() => setShowHeatmap((v) => !v)}
          >
            <Flame size={14} />
            <span>Fark Haritası</span>
          </button>

          <div className="export-dropdown" ref={exportMenuRef}>
            <button
              type="button"
              className="btn btn-sm btn-primary"
              onClick={() => setShowExportMenu((v) => !v)}
            >
              <Download size={14} />
              <span>Dışa Aktar</span>
            </button>

            {showExportMenu && (
              <div className="export-menu">
                <div className="export-menu-section">3D Model & Parametreler</div>
                <button type="button" onClick={() => void runExport('edited_glb')}>
                  <Layers size={15} />
                  <span>Simülasyon Modeli (Dokulu .GLB)</span>
                </button>
                <button type="button" onClick={() => void runExport('orig_glb')}>
                  <Layers size={15} />
                  <span>Orijinal Model (Dokulu .GLB)</span>
                </button>
                <button type="button" onClick={() => void runExport('edited_obj')}>
                  <ImageDown size={15} />
                  <span>Simülasyon (.OBJ + .PNG Doku)</span>
                </button>
                <button type="button" onClick={() => void runExport('orig_obj')}>
                  <ImageDown size={15} />
                  <span>Orijinal (.OBJ + .PNG Doku)</span>
                </button>
                <button type="button" onClick={() => void runExport('json')}>
                  <FileJson size={15} />
                  <span>Değişiklik Listesi (.JSON)</span>
                </button>
                <div className="export-menu-divider" />
                <div className="export-menu-section">6 Görünüm Öncesi/Sonrası Pafta</div>
                <button type="button" onClick={() => void runExport('pafta_png')}>
                  <ImageDown size={15} />
                  <span>Tek Sayfa Pafta (.PNG)</span>
                </button>
                <button type="button" onClick={() => void runExport('pafta_pdf')}>
                  <FileSpreadsheet size={15} />
                  <span>Klinik Rapor Paftası (.PDF)</span>
                </button>
              </div>
            )}
          </div>
        </div>
      </header>

      {exportStatus && <div className="export-toast">{exportStatus}</div>}

      {!dismissedWarnings && reconstruction.warnings && reconstruction.warnings.length > 0 && (
        <div className="studio-warnings-bar">
          <div className="studio-warnings-text">
            <AlertTriangle size={15} />
            <span>{reconstruction.warnings.join(' · ')}</span>
          </div>
          <button
            type="button"
            className="icon-clear-btn"
            title="Kapat"
            onClick={() => setDismissedWarnings(true)}
          >
            <X size={14} />
          </button>
        </div>
      )}

      <div className="studio-body">
        <div className="viewport-column">
          <div className="view-presets-bar">
            <span className="view-bar-label">Standart Görünümler:</span>
            <div className="view-buttons">
              {ORDERED_VIEW_IDS.map((vid) => {
                const preset = CAMERA_PRESETS[vid];
                return (
                  <button
                    key={vid}
                    type="button"
                    className={`view-btn ${activeView === vid ? 'active' : ''}`}
                    onClick={() => triggerView(vid)}
                  >
                    <span>{preset.shortLabel}</span>
                  </button>
                );
              })}
            </div>
          </div>

          <ThreeViewport
            reconstruction={reconstruction}
            toolValues={toolValues}
            deformerMode={deformerMode}
            compareMode={compareMode}
            activeView={activeView}
            viewTriggerSeq={viewTriggerSeq}
            showMeasurements={showMeasurements}
            showHeatmap={showHeatmap}
            peekOriginal={peekOriginal}
            onSceneReady={handleSceneReady}
            onHasMorphTargetsChange={setHasMorphTargets}
            onMetricsUpdate={handleMetricsUpdate}
          />
        </div>

        <ToolPanel
          values={toolValues}
          selectedToolId={selectedToolId}
          autoCamera={autoCamera}
          hasMorphTargets={showAbToggle && hasMorphTargets}
          deformerMode={deformerMode}
          canUndo={historyIdx > 0}
          canRedo={historyIdx < history.length - 1}
          beforeMetrics={beforeMetrics}
          afterMetrics={afterMetrics}
          onToggleAutoCamera={() => setAutoCamera((v) => !v)}
          onChangeDeformerMode={setDeformerMode}
          onSelectTool={handleSelectTool}
          onPreviewValue={handlePreviewValue}
          onCommitValue={handleCommitValue}
          onResetTool={handleResetTool}
          onApplyPreset={handleApplyPreset}
          onResetAll={handleResetAll}
          onUndo={handleUndo}
          onRedo={handleRedo}
        />
      </div>
    </div>
  );
};
