import React, { useState } from 'react';
import {
  Camera,
  ChevronDown,
  ChevronUp,
  Redo2,
  RotateCcw,
  SlidersHorizontal,
  Sparkles,
  Undo2,
} from 'lucide-react';
import {
  CAMERA_PRESETS,
  CLINICAL_PRESETS,
  formatToolValue,
  getActiveToolChanges,
  NOSE_TOOLS,
} from '../config/noseTools';
import type {
  AnatomicalMetricSnapshot,
  ClinicalPreset,
  DeformerMode,
  NoseToolDefinition,
  NoseToolId,
  NoseToolValues,
} from '../types/rhinoplasty';

interface ToolPanelProps {
  values: NoseToolValues;
  selectedToolId: NoseToolId | null;
  autoCamera: boolean;
  hasMorphTargets: boolean;
  deformerMode: DeformerMode;
  canUndo: boolean;
  canRedo: boolean;
  beforeMetrics: AnatomicalMetricSnapshot | null;
  afterMetrics: AnatomicalMetricSnapshot | null;
  onToggleAutoCamera: () => void;
  onChangeDeformerMode: (mode: DeformerMode) => void;
  onSelectTool: (tool: NoseToolDefinition) => void;
  onPreviewValue: (tool: NoseToolDefinition, value: number) => void;
  onCommitValue: (tool: NoseToolDefinition, value: number) => void;
  onResetTool: (tool: NoseToolDefinition) => void;
  onApplyPreset: (preset: ClinicalPreset) => void;
  onResetAll: () => void;
  onUndo: () => void;
  onRedo: () => void;
}

export const ToolPanel: React.FC<ToolPanelProps> = ({
  values,
  selectedToolId,
  autoCamera,
  hasMorphTargets,
  deformerMode,
  canUndo,
  canRedo,
  beforeMetrics,
  afterMetrics,
  onToggleAutoCamera,
  onChangeDeformerMode,
  onSelectTool,
  onPreviewValue,
  onCommitValue,
  onResetTool,
  onApplyPreset,
  onResetAll,
  onUndo,
  onRedo,
}) => {
  const [showExtraTools, setShowExtraTools] = useState(true);
  const [showMetricsTable, setShowMetricsTable] = useState(true);

  const basicTools = NOSE_TOOLS.filter((t) => t.tier === 'basic');
  const extraTools = NOSE_TOOLS.filter((t) => t.tier === 'extra');
  const activeChanges = getActiveToolChanges(values);

  const renderSliderCard = (tool: NoseToolDefinition) => {
    const val = values[tool.id];
    const isModified = Math.abs(val - tool.defaultValue) > 1e-4;
    const isSelected = selectedToolId === tool.id;
    const refLabel = CAMERA_PRESETS[tool.primaryView].shortLabel;

    return (
      <div
        key={tool.id}
        className={`tool-card ${isSelected ? 'selected' : ''} ${isModified ? 'modified' : ''}`}
        onClick={() => onSelectTool(tool)}
      >
        <div className="tool-card-header">
          <div className="tool-name-wrap">
            <span className="tool-name">{tool.label}</span>
            <span className="tool-ref-tag" title={`Referans görünüm: ${refLabel}`}>
              {refLabel}
            </span>
          </div>
          <div className="tool-value-actions">
            <span className={`tool-value ${isModified ? 'active' : ''}`}>
              {formatToolValue(tool, val)}
            </span>
            {isModified && (
              <button
                type="button"
                className="tool-reset-mini"
                title="Bu aracı sıfırla"
                onClick={(e) => {
                  e.stopPropagation();
                  onResetTool(tool);
                }}
              >
                <RotateCcw size={12} />
              </button>
            )}
          </div>
        </div>

        <input
          type="range"
          min={tool.min}
          max={tool.max}
          step={tool.step}
          value={val}
          aria-label={tool.label}
          className="tool-slider"
          onPointerDown={() => onSelectTool(tool)}
          onChange={(e) => onPreviewValue(tool, parseFloat(e.target.value))}
          onMouseUp={(e) =>
            onCommitValue(tool, parseFloat((e.target as HTMLInputElement).value))
          }
          onTouchEnd={(e) =>
            onCommitValue(tool, parseFloat((e.target as HTMLInputElement).value))
          }
          onKeyUp={(e) =>
            onCommitValue(tool, parseFloat((e.target as HTMLInputElement).value))
          }
        />

        <div className="tool-range-bounds">
          <span>
            {tool.min}
            {tool.unit === 'derece' ? '°' : tool.unit === '%' ? '%' : ' mm'}
          </span>
          <span className="tool-desc-mini">{tool.description}</span>
          <span>
            {tool.max > 0 && tool.unit !== '%' ? `+${tool.max}` : tool.max}
            {tool.unit === 'derece' ? '°' : tool.unit === '%' ? '%' : ' mm'}
          </span>
        </div>
      </div>
    );
  };

  return (
    <aside className="tool-panel">
      <div className="panel-sticky-header">
        <div className="panel-title-row">
          <div className="panel-title">
            <SlidersHorizontal size={17} />
            <h2>Burun Düzenleme Araçları</h2>
          </div>
          <span className="changes-counter">{activeChanges.length} değişiklik</span>
        </div>

        <div className="panel-controls-row">
          <button
            type="button"
            className="btn btn-sm btn-ghost"
            disabled={!canUndo}
            onClick={onUndo}
            title="Geri Al"
          >
            <Undo2 size={14} />
            <span>Geri Al</span>
          </button>

          <button
            type="button"
            className="btn btn-sm btn-ghost"
            disabled={!canRedo}
            onClick={onRedo}
            title="İleri Al"
          >
            <Redo2 size={14} />
            <span>İleri</span>
          </button>

          <button
            type="button"
            className="btn btn-sm btn-ghost text-danger"
            disabled={activeChanges.length === 0}
            onClick={onResetAll}
            title="Tüm burun ayarlarını sıfırla"
          >
            <RotateCcw size={14} />
            <span>Sıfırla</span>
          </button>
        </div>

        <label className="auto-camera-toggle">
          <input
            type="checkbox"
            checked={autoCamera}
            onChange={onToggleAutoCamera}
          />
          <Camera size={14} />
          <span>Araç seçilince kamerayı referans açıya döndür</span>
        </label>

        {hasMorphTargets && (
          <div className="deformer-ab-row" role="group" aria-label="Deformasyon Motoru A/B Karşılaştırması">
            <span className="deformer-ab-label">Deformasyon Motoru (A/B Kıyas)</span>
            <div className="deformer-ab-pills">
              <button
                type="button"
                className={`deformer-ab-btn ${deformerMode === 'hybrid' ? 'active' : ''}`}
                onClick={() => onChangeDeformerMode('hybrid')}
                title="Mehmet'in FLAME 5023 vektör deltaları + çevre doku koruması"
              >
                FLAME Vektörleri
              </button>
              <button
                type="button"
                className={`deformer-ab-btn ${deformerMode === 'procedural' ? 'active' : ''}`}
                onClick={() => onChangeDeformerMode('procedural')}
                title="Klinik prosedürel RBF deformasyonu + çevre doku koruması"
              >
                Prosedürel RBF
              </button>
            </div>
          </div>
        )}
      </div>

      <div className="panel-scroll-body">
        <div className="tool-group">
          <div className="tool-group-label">
            <span>Klinik Önayarlar</span>
            <span className="preset-sub-tag">
              <Sparkles size={11} /> 1 Tık Plan
            </span>
          </div>
          <div className="presets-grid">
            {CLINICAL_PRESETS.map((preset) => (
              <button
                key={preset.id}
                type="button"
                className="preset-btn"
                onClick={() => onApplyPreset(preset)}
                title={preset.subtitle}
              >
                <strong>{preset.label}</strong>
                <span>{preset.subtitle}</span>
              </button>
            ))}
          </div>
        </div>

        <div className="tool-group">
          <div className="tool-group-label">
            <span>Temel Araçlar (6)</span>
            <span className="badge-must">Temel Set</span>
          </div>
          <div className="tool-list">{basicTools.map(renderSliderCard)}</div>
        </div>

        <div className="tool-group">
          <button
            type="button"
            className="tool-group-collapse"
            onClick={() => setShowExtraTools((v) => !v)}
          >
            <span>Ek Anatomik Araçlar (6)</span>
            <span className="collapse-right">
              <span className="badge-extra">İleri Düzey</span>
              {showExtraTools ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
            </span>
          </button>
          {showExtraTools && <div className="tool-list">{extraTools.map(renderSliderCard)}</div>}
        </div>

        {beforeMetrics && afterMetrics && (
          <>
            <div className="tool-group">
              <button
                type="button"
                className="tool-group-collapse"
                onClick={() => setShowMetricsTable((v) => !v)}
              >
                <span>Canlı Anatomik Ölçümler</span>
                {showMetricsTable ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
              </button>
              {showMetricsTable && (
                <div className="metrics-table">
                  <div className="metric-row head">
                    <span>Ölçüm</span>
                    <span>Önce</span>
                    <span>Sonra</span>
                  </div>
                  <div className="metric-row">
                    <span>Alın–Burun Açısı</span>
                    <span>{beforeMetrics.nasofrontalAngleDeg}°</span>
                    <strong>{afterMetrics.nasofrontalAngleDeg}°</strong>
                  </div>
                  <div className="metric-row">
                    <span>Burun–Dudak Açısı</span>
                    <span>{beforeMetrics.nasolabialAngleDeg}°</span>
                    <strong>{afterMetrics.nasolabialAngleDeg}°</strong>
                  </div>
                  <div className="metric-row">
                    <span>Burun Ucu Çıkıklığı</span>
                    <span>{beforeMetrics.tipProjectionMm} mm</span>
                    <strong>{afterMetrics.tipProjectionMm} mm</strong>
                  </div>
                  <div className="metric-row">
                    <span>Burun Uzunluğu</span>
                    <span>{beforeMetrics.noseLengthMm} mm</span>
                    <strong>{afterMetrics.noseLengthMm} mm</strong>
                  </div>
                  <div className="metric-row">
                    <span>Kanat Tabanı Genişliği</span>
                    <span>{beforeMetrics.alarBaseWidthMm} mm</span>
                    <strong>{afterMetrics.alarBaseWidthMm} mm</strong>
                  </div>
                  <div className="metric-row">
                    <span>Burun Sırtı Genişliği</span>
                    <span>{beforeMetrics.dorsumWidthMm} mm</span>
                    <strong>{afterMetrics.dorsumWidthMm} mm</strong>
                  </div>
                </div>
              )}
            </div>

            {(() => {
              const lipTensionScore =
                Math.abs(values.tip_rotation) / 15 * 0.45 +
                Math.abs(values.tip_projection) / 4 * 0.35 +
                Math.abs(values.nose_length) / 5 * 0.2;
              const cheekTensionScore =
                Math.abs(values.alar_base_width) / 4 * 0.5 +
                Math.abs(values.nostril_flare) / 2 * 0.3 +
                Math.abs(values.dorsum_width) / 2 * 0.2;
              const goodeRatio = afterMetrics.noseLengthMm > 1
                ? afterMetrics.tipProjectionMm / afterMetrics.noseLengthMm
                : 0;
              const nlOk = afterMetrics.nasolabialAngleDeg >= 90 && afterMetrics.nasolabialAngleDeg <= 110;
              const nfOk = afterMetrics.nasofrontalAngleDeg >= 115 && afterMetrics.nasofrontalAngleDeg <= 135;

              const tensionBadge = (score: number) => {
                if (score >= 0.65) return { text: 'Yüksek Gerilme', cls: 'warn' };
                if (score >= 0.3) return { text: 'Orta Gerilme', cls: 'mid' };
                return { text: 'Doğal / Düşük', cls: 'ok' };
              };
              const lipStatus = tensionBadge(lipTensionScore);
              const cheekStatus = tensionBadge(cheekTensionScore);

              return (
                <div className="tool-group">
                  <div className="tool-group-label">
                    <span>Estetisyen Klinik &amp; Doku Analizi</span>
                    <span className="badge-extra">Çeper Uyumu</span>
                  </div>
                  <div className="clinical-card">
                    <div className="clinical-row">
                      <span>Üst Dudak / Filtrum Çeperi</span>
                      <span className={`clinical-pill ${lipStatus.cls}`}>{lipStatus.text}</span>
                    </div>
                    <div className="clinical-row">
                      <span>Perialar / Yanak Çeperi</span>
                      <span className={`clinical-pill ${cheekStatus.cls}`}>{cheekStatus.text}</span>
                    </div>
                    <div className="clinical-row">
                      <span>Goode Oranı (İdeal 0.52–0.62)</span>
                      <span className={`clinical-pill ${goodeRatio >= 0.48 && goodeRatio <= 0.66 ? 'ok' : 'warn'}`}>
                        {goodeRatio.toFixed(2)}
                      </span>
                    </div>
                    <div className="clinical-row">
                      <span>Nasolabial &amp; Alın Açısı</span>
                      <span className={`clinical-pill ${nlOk && nfOk ? 'ok' : 'mid'}`}>
                        {nlOk && nfOk ? 'Klinik İdeal Aralık' : 'Sınır / Cerrahi Dikkat'}
                      </span>
                    </div>
                  </div>
                </div>
              );
            })()}
          </>
        )}
      </div>
    </aside>
  );
};
