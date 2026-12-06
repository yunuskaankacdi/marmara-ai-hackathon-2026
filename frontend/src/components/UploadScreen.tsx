import React, { useEffect, useRef, useState } from 'react';
import {
  AlertCircle,
  CheckCircle2,
  Clock,
  Film,
  Lock,
  Play,
  Server,
  Sparkles,
  Upload,
  X,
} from 'lucide-react';
import { MEDIA_SLOTS } from '../config/noseTools';
import {
  checkBackendHealth,
  getStoredBackendUrl,
  requestReconstruction,
  setStoredBackendUrl,
  validateMediaOnBackend,
} from '../services/api';
import { createLocalGlbReconstructionResult } from '../three/modelLoader';
import {
  createLocalIndexedFlameResult,
  loadBuiltinIndexedFlameResult,
} from '../three/mehmetFlameLoader';
import type {
  MediaSlotConfig,
  MediaSlotId,
  ReconstructionResult,
  UploadedSlotState,
  ValidationIssue,
} from '../types/rhinoplasty';
import { PoseIllustration } from './PoseIllustration';

interface UploadScreenProps {
  onModelReady: (result: ReconstructionResult) => void;
  onLaunchDemo: () => void;
}

const INITIAL_SLOTS: Record<MediaSlotId, UploadedSlotState> = {
  front: { file: null, previewUrl: null, clientIssues: [] },
  oblique_right: { file: null, previewUrl: null, clientIssues: [] },
  oblique_left: { file: null, previewUrl: null, clientIssues: [] },
  profile_right: { file: null, previewUrl: null, clientIssues: [] },
  profile_left: { file: null, previewUrl: null, clientIssues: [] },
  bottom: { file: null, previewUrl: null, clientIssues: [] },
  video: { file: null, previewUrl: null, clientIssues: [] },
};

interface ExtraPhotoItem {
  id: string;
  file: File;
  previewUrl: string;
}

const PIPELINE_STEPS = [
  'Yüz noktaları ve poz açısı doğrulanıyor (MediaPipe)',
  'Çoklu açıdan 3D kafa geometrisi hesaplanıyor (VGGT)',
  'Kişiye özgü burun profili ve FLAME şablonu oturtuluyor',
  'Gerçek ten dokusu UV haritasına aktarılıyor',
];

function readImageDimensions(url: string): Promise<{ width: number; height: number }> {
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => resolve({ width: img.naturalWidth, height: img.naturalHeight });
    img.onerror = () => resolve({ width: 0, height: 0 });
    img.src = url;
  });
}

function readVideoDuration(url: string): Promise<number> {
  return new Promise((resolve) => {
    const vid = document.createElement('video');
    vid.preload = 'metadata';
    vid.onloadedmetadata = () => resolve(Number.isFinite(vid.duration) ? vid.duration : 0);
    vid.onerror = () => resolve(0);
    vid.src = url;
  });
}

export const UploadScreen: React.FC<UploadScreenProps> = ({
  onModelReady,
  onLaunchDemo,
}) => {
  const [slots, setSlots] = useState<Record<MediaSlotId, UploadedSlotState>>(INITIAL_SLOTS);
  const [backendUrl, setBackendUrl] = useState<string>(() => getStoredBackendUrl());
  const [backendOnline, setBackendOnline] = useState<boolean | null>(null);
  const [showServerPanel, setShowServerPanel] = useState(false);

  const [isProcessing, setIsProcessing] = useState(false);
  const [elapsedMs, setElapsedMs] = useState(0);
  const [pipelineStepIdx, setPipelineStepIdx] = useState(0);
  const [issues, setIssues] = useState<ValidationIssue[]>([]);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);
  const [extraPhotos, setExtraPhotos] = useState<ExtraPhotoItem[]>([]);

  const glbInputRef = useRef<HTMLInputElement | null>(null);
  const extraInputRef = useRef<HTMLInputElement | null>(null);
  const timerRef = useRef<number | null>(null);

  useEffect(() => {
    let cancelled = false;
    checkBackendHealth(backendUrl).then((ok) => {
      if (!cancelled) setBackendOnline(ok);
    });
    return () => {
      cancelled = true;
    };
  }, [backendUrl]);

  useEffect(() => {
    return () => {
      if (timerRef.current) window.clearInterval(timerRef.current);
    };
  }, []);

  const handleSaveBackendUrl = async (val: string) => {
    setBackendUrl(val);
    setStoredBackendUrl(val);
    const ok = await checkBackendHealth(val);
    setBackendOnline(ok);
  };

  const handleFileSelect = async (slotConfig: MediaSlotConfig, file: File | null) => {
    setErrorBanner(null);
    setIssues((prev) => prev.filter((i) => i.slot !== slotConfig.id));

    if (!file) {
      setSlots((prev) => {
        if (prev[slotConfig.id].previewUrl) {
          URL.revokeObjectURL(prev[slotConfig.id].previewUrl!);
        }
        return {
          ...prev,
          [slotConfig.id]: { file: null, previewUrl: null, clientIssues: [] },
        };
      });
      return;
    }

    const previewUrl = URL.createObjectURL(file);
    const clientIssues: string[] = [];

    if (slotConfig.kind === 'image') {
      const isAllowedImage =
        file.type.startsWith('image/') ||
        /\.(jpe?g|png|webp|heic|heif)$/i.test(file.name);
      if (!isAllowedImage) {
        clientIssues.push('Lütfen JPG, PNG, WebP veya HEIC formatında bir fotoğraf seçin.');
      } else {
        const dims = await readImageDimensions(previewUrl);
        if (dims.width > 0 && (dims.width < 360 || dims.height < 360)) {
          clientIssues.push(
            `Çözünürlük çok düşük (${dims.width}×${dims.height}px). Net doku için daha yüksek kaliteli fotoğraf önerilir.`,
          );
        }
        setSlots((prev) => {
          if (prev[slotConfig.id].previewUrl) URL.revokeObjectURL(prev[slotConfig.id].previewUrl!);
          return {
            ...prev,
            [slotConfig.id]: {
              file,
              previewUrl,
              width: dims.width,
              height: dims.height,
              clientIssues,
            },
          };
        });
        return;
      }
    } else {
      if (!file.type.startsWith('video/')) {
        clientIssues.push('Lütfen MP4, MOV veya WebM formatında kısa bir video yükleyin.');
      } else {
        const dur = await readVideoDuration(previewUrl);
        if (dur > 0 && (dur < 2.5 || dur > 20)) {
          clientIssues.push(
            `Video süresi ${dur.toFixed(1)} sn. İdeal süre baş sağdan sola 5–10 saniyedir.`,
          );
        }
        setSlots((prev) => {
          if (prev[slotConfig.id].previewUrl) URL.revokeObjectURL(prev[slotConfig.id].previewUrl!);
          return {
            ...prev,
            [slotConfig.id]: {
              file,
              previewUrl,
              durationSec: dur,
              clientIssues,
            },
          };
        });
        return;
      }
    }

    setSlots((prev) => {
      if (prev[slotConfig.id].previewUrl) URL.revokeObjectURL(prev[slotConfig.id].previewUrl!);
      return {
        ...prev,
        [slotConfig.id]: { file, previewUrl, clientIssues },
      };
    });
  };

  const missingRequired = MEDIA_SLOTS.filter((s) => s.required && !slots[s.id].file);
  const uploadedRequiredCount = 3 - missingRequired.length;
  const hasVideo = Boolean(slots.video.file);

  const handleSubmit = async () => {
    setErrorBanner(null);
    setIssues([]);

    if (missingRequired.length > 0) {
      const names = missingRequired.map((m) => m.label).join(', ');
      setErrorBanner(
        `Henüz tüm zorunlu fotoğraflar yüklenmedi. Eksik: ${names}.`,
      );
      return;
    }

    const fileMap: Partial<Record<MediaSlotId, File>> = {};
    for (const slot of MEDIA_SLOTS) {
      const f = slots[slot.id].file;
      if (f) fileMap[slot.id] = f;
    }

    const startedAt = performance.now();
    setIsProcessing(true);
    setElapsedMs(0);
    setPipelineStepIdx(0);

    timerRef.current = window.setInterval(() => {
      const now = performance.now() - startedAt;
      setElapsedMs(now);
      if (now > 16000) setPipelineStepIdx(3);
      else if (now > 9000) setPipelineStepIdx(2);
      else if (now > 2500) setPipelineStepIdx(1);
      else setPipelineStepIdx(0);
    }, 100);

    try {
      const extraPhotoFiles = extraPhotos.map((p) => p.file);
      // Optional quick validation step if backend implements /api/validate-media
      const validation = await validateMediaOnBackend(fileMap, backendUrl, extraPhotoFiles);
      if (validation && !validation.valid) {
        setIssues(validation.issues);
        setErrorBanner(
          'Bazı fotoğraflarda çekim/açı sorunu tespit edildi. Lütfen aşağıdaki uyarıları kontrol edin.',
        );
        return;
      }
      if (validation?.issues?.length) {
        setIssues(validation.issues);
      }

      const result = await requestReconstruction(fileMap, backendUrl, extraPhotoFiles);
      const clientElapsed = Math.round(performance.now() - startedAt);
      onModelReady({
        ...result,
        timings_ms: {
          ...result.timings_ms,
          total: result.timings_ms?.total || clientElapsed,
        },
      });
    } catch (err) {
      const msg =
        err instanceof Error
          ? err.message
          : '3D model üretimi sırasında beklenmeyen bir hata oluştu.';
      setErrorBanner(
        `${msg} — Eğer yerel FastAPI sunucusu henüz başlatılmadıysa sağ üstten "Demo 3D Kafa ile Başlat" butonunu kullanabilirsiniz.`,
      );
    } finally {
      if (timerRef.current) {
        window.clearInterval(timerRef.current);
        timerRef.current = null;
      }
      setIsProcessing(false);
    }
  };

  const handleAddExtraPhotos = (e: React.ChangeEvent<HTMLInputElement>) => {
    const fileList = e.target.files;
    if (!fileList || fileList.length === 0) return;
    setErrorBanner(null);
    const added: ExtraPhotoItem[] = [];
    for (let i = 0; i < fileList.length; i++) {
      const f = fileList[i];
      if (!f) continue;
      const isAllowed =
        f.type.startsWith('image/') || /\.(jpe?g|png|webp|heic|heif)$/i.test(f.name);
      if (!isAllowed) continue;
      added.push({
        id: `${Date.now()}-${i}-${Math.random().toString(36).slice(2, 7)}`,
        file: f,
        previewUrl: URL.createObjectURL(f),
      });
    }
    if (added.length > 0) {
      setExtraPhotos((prev) => [...prev, ...added]);
    }
    e.target.value = '';
  };

  const handleRemoveExtraPhoto = (id: string) => {
    setExtraPhotos((prev) => {
      const target = prev.find((p) => p.id === id);
      if (target) URL.revokeObjectURL(target.previewUrl);
      return prev.filter((p) => p.id !== id);
    });
  };

  const handleClearExtraPhotos = () => {
    setExtraPhotos((prev) => {
      prev.forEach((p) => URL.revokeObjectURL(p.previewUrl));
      return [];
    });
  };

  const handleLoadLocalGlb = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setErrorBanner(null);
    try {
      const res = file.name.toLowerCase().endsWith('.json')
        ? await createLocalIndexedFlameResult(file)
        : await createLocalGlbReconstructionResult(file);
      onModelReady(res);
    } catch (err) {
      setErrorBanner(
        err instanceof Error ? err.message : 'Seçilen 3D model dosyası açılamadı.',
      );
    } finally {
      e.target.value = '';
    }
  };

  const handleLoadBuiltinFlame = async () => {
    setErrorBanner(null);
    try {
      const res = await loadBuiltinIndexedFlameResult();
      onModelReady(res);
    } catch (err) {
      setErrorBanner(
        err instanceof Error ? err.message : 'FLAME 5023 şablonu yüklenemedi.',
      );
    }
  };

  const requiredSlots = MEDIA_SLOTS.filter((s) => s.required);
  const optionalSlots = MEDIA_SLOTS.filter((s) => !s.required);

  const renderSlotCard = (slot: MediaSlotConfig) => {
    const state = slots[slot.id];
    const slotBackendIssues = issues.filter((i) => i.slot === slot.id);

    return (
      <div
        key={slot.id}
        className={`upload-card ${state.file ? 'has-file' : ''} ${
          slotBackendIssues.some((i) => i.level === 'error') ? 'has-error' : ''
        }`}
        onDragOver={(e) => e.preventDefault()}
        onDrop={(e) => {
          e.preventDefault();
          const f = e.dataTransfer.files?.[0] ?? null;
          if (f) void handleFileSelect(slot, f);
        }}
      >
        <div className="upload-card-top">
          <div>
            <div className="upload-title-row">
              <span className="upload-title">{slot.label}</span>
              <span className={`pill ${slot.required ? 'pill-required' : 'pill-optional'}`}>
                {slot.required ? 'Zorunlu' : 'İsteğe Bağlı'}
              </span>
              {slot.bonusBadge && <span className="pill pill-bonus">{slot.bonusBadge}</span>}
            </div>
            <div className="upload-angle">{slot.angleLabel}</div>
          </div>
          {state.file && (
            <button
              type="button"
              className="icon-clear-btn"
              title="Kaldır"
              onClick={() => void handleFileSelect(slot, null)}
            >
              <X size={15} />
            </button>
          )}
        </div>

        <label className="upload-dropzone">
          <input
            type="file"
            accept={slot.accept}
            className="sr-only"
            onChange={(e) => void handleFileSelect(slot, e.target.files?.[0] ?? null)}
          />
          {state.previewUrl ? (
            slot.kind === 'image' ? (
              <div className="preview-wrap">
                {state.width === 0 && /\.(heic|heif)$/i.test(state.file?.name || '') ? (
                  <div className="heic-fallback">
                    <CheckCircle2 size={24} className="text-teal" />
                    <span>{state.file?.name}</span>
                    <small>HEIC hazır · Sunucuda çözümlenecek</small>
                  </div>
                ) : (
                  <img src={state.previewUrl} alt={slot.label} className="preview-img" />
                )}
                {state.width ? (
                  <span className="preview-meta">
                    {state.width}×{state.height}px
                  </span>
                ) : null}
              </div>
            ) : (
              <div className="preview-wrap video-wrap">
                <video src={state.previewUrl} className="preview-img" muted playsInline />
                <span className="preview-meta">
                  <Film size={12} /> {state.durationSec ? `${state.durationSec.toFixed(1)} sn` : 'Video hazır'}
                </span>
              </div>
            )
          ) : (
            <div className="empty-drop-content">
              <PoseIllustration slotId={slot.id} />
              <span className="drop-cta">
                <Upload size={14} /> {slot.kind === 'video' ? 'Video Seç / Sürükle' : 'Fotoğraf Seç / Sürükle'}
              </span>
            </div>
          )}
        </label>

        <p className="upload-hint">{slot.hint}</p>

        {state.clientIssues.map((msg, idx) => (
          <div key={idx} className="slot-alert warning">
            <AlertCircle size={13} />
            <span>{msg}</span>
          </div>
        ))}
        {slotBackendIssues.map((issue, idx) => (
          <div key={`be-${idx}`} className={`slot-alert ${issue.level}`}>
            <AlertCircle size={13} />
            <span>{issue.message_tr}</span>
          </div>
        ))}
      </div>
    );
  };

  return (
    <div className="upload-page">
      <header className="top-bar">
        <div className="brand-block">
          <div className="brand-mark">K</div>
          <div>
            <h1>Katan 3D Burun Simülasyonu</h1>
            <p className="brand-sub">
              Telefon fotoğraflarından milimetrik 3D rinoplasti önizleme stüdyosu
            </p>
          </div>
        </div>

        <div className="top-bar-actions">
          <button
            type="button"
            className={`btn btn-ghost ${backendOnline ? 'status-ok' : ''}`}
            onClick={() => setShowServerPanel((v) => !v)}
          >
            <Server size={15} />
            <span>
              {backendOnline === true
                ? 'Backend Çevrimiçi'
                : backendOnline === false
                  ? 'Backend Bekleniyor'
                  : 'Sunucu Ayarı'}
            </span>
          </button>

          <input
            ref={glbInputRef}
            type="file"
            accept=".glb,.gltf,.json"
            className="sr-only"
            onChange={(e) => void handleLoadLocalGlb(e)}
          />
          <button
            type="button"
            className="btn btn-outline"
            onClick={() => glbInputRef.current?.click()}
          >
            <Upload size={15} />
            <span>Hazır GLB / JSON Aç</span>
          </button>

          <button
            type="button"
            className="btn btn-outline"
            onClick={() => void handleLoadBuiltinFlame()}
          >
            <Sparkles size={15} />
            <span>FLAME 5023 Aç</span>
          </button>

          <button type="button" className="btn btn-secondary" onClick={onLaunchDemo}>
            <Sparkles size={15} />
            <span>Demo 3D Kafa ile Başlat</span>
          </button>
        </div>
      </header>

      {showServerPanel && (
        <div className="server-bar">
          <label htmlFor="backend-url-input">FastAPI Sunucu Adresi (boşsa Vite proxy `/api`):</label>
          <input
            id="backend-url-input"
            type="url"
            placeholder="http://127.0.0.1:8000"
            value={backendUrl}
            onChange={(e) => void handleSaveBackendUrl(e.target.value)}
          />
          <span className={`server-status ${backendOnline ? 'online' : 'offline'}`}>
            {backendOnline ? 'Bağlantı hazır' : 'Sunucuya ulaşılamadı (Demo Modu aktif kullanılabilir)'}
          </span>
        </div>
      )}

      <main className="upload-main">
        <div className="privacy-banner">
          <Lock size={16} />
          <div>
            <strong>Yerel & KVKK Uyumlu İşleme:</strong> Yüklenen yüz fotoğrafları ve videolar
            yalnızca ekibin yerel sunucusunda işlenir; internete veya harici bulut API&apos;lerine
            gönderilmez.
          </div>
        </div>

        {errorBanner && (
          <div className="error-banner" role="alert">
            <AlertCircle size={18} />
            <span>{errorBanner}</span>
          </div>
        )}

        <section className="upload-section">
          <div className="section-header">
            <div>
              <h2>1. Zorunlu Fotoğraflar (3 Açı)</h2>
              <p>Eşit ışıkta, gözlüksüz, nötr ifadeyle ve alın açık çekilmiş fotoğraflar yükleyin.</p>
            </div>
            <div className="checklist-pill">
              {uploadedRequiredCount === 3 ? (
                <>
                  <CheckCircle2 size={16} className="text-teal" /> 3/3 Zorunlu Fotoğraf Hazır
                </>
              ) : (
                <span>{uploadedRequiredCount}/3 Zorunlu Fotoğraf Yüklendi</span>
              )}
            </div>
          </div>

          <div className="upload-grid-3">{requiredSlots.map(renderSlotCard)}</div>
        </section>

        <section className="upload-section">
          <div className="section-header">
            <div>
              <h2>2. İsteğe Bağlı Ek Kayıtlar (Profil &amp; Detay)</h2>
              <p>
                Profil ve bazal fotoğraflar kemer/uç uyumunu artırır; 5–10 sn video en net ek
                karelerle 3D kaliteyi güçlendirir.
              </p>
            </div>
            {hasVideo && (
              <div className="checklist-pill bonus">
                <Sparkles size={15} /> Video Kare Desteği Aktif
              </div>
            )}
          </div>

          <div className="upload-grid-3">{optionalSlots.map(renderSlotCard)}</div>

          <div className="extra-photos-box">
            <div className="extra-photos-head">
              <div>
                <strong>Ek Açılar / Saç &amp; Üst–Arka Fotoğraflar (Çoklu Seçim)</strong>
                <p>
                  Üstten, arkadan, saç çizgisi veya ara açılardan istediğiniz kadar ek fotoğraf
                  ekleyebilirsiniz (<code>extra_photos</code>).
                </p>
              </div>
              <div className="extra-photos-actions">
                <input
                  ref={extraInputRef}
                  type="file"
                  multiple
                  accept="image/jpeg,image/png,image/webp,image/heic,image/heif,.heic,.heif"
                  className="sr-only"
                  onChange={handleAddExtraPhotos}
                />
                {extraPhotos.length > 0 && (
                  <button
                    type="button"
                    className="btn btn-ghost"
                    onClick={handleClearExtraPhotos}
                  >
                    Tümünü Temizle ({extraPhotos.length})
                  </button>
                )}
                <button
                  type="button"
                  className="btn btn-outline"
                  onClick={() => extraInputRef.current?.click()}
                >
                  <Upload size={14} />
                  <span>Ek Fotoğraf Ekle</span>
                </button>
              </div>
            </div>

            {extraPhotos.length > 0 && (
              <div className="extra-photos-grid">
                {extraPhotos.map((item) => (
                  <div key={item.id} className="extra-photo-thumb">
                    <img src={item.previewUrl} alt={item.file.name} />
                    <button
                      type="button"
                      className="remove-slot-btn"
                      title="Kaldır"
                      onClick={() => handleRemoveExtraPhoto(item.id)}
                    >
                      <X size={13} />
                    </button>
                    <span className="extra-photo-name">{item.file.name}</span>
                  </div>
                ))}
              </div>
            )}
          </div>
        </section>

        <div className="action-footer">
          <div className="speed-targets">
            <Clock size={16} />
            <span>
              Yerel GPU Üretim Süresi: <strong>Ortalama 4–10 sn</strong> · Fotoğraflar cihazınızda işlenir
            </span>
          </div>

          <button
            type="button"
            className="btn btn-primary btn-lg"
            disabled={isProcessing}
            onClick={() => void handleSubmit()}
          >
            <Play size={18} />
            <span>
              {isProcessing
                ? `3D Kafa Üretiliyor (${(elapsedMs / 1000).toFixed(1)} sn)...`
                : '3D Kafa Modeli Oluştur'}
            </span>
          </button>
        </div>

        {isProcessing && (
          <div className="processing-panel">
            <div className="processing-top">
              <div>
                <strong>3D Kafa & Doku Üretimi Sürüyor</strong>
                <p>Yüklemeden düzenlenebilir modele geçen süre ölçülüyor...</p>
              </div>
              <div className="live-stopwatch">
                <Clock size={18} />
                <span>{(elapsedMs / 1000).toFixed(1)} sn</span>
              </div>
            </div>

            <div className="pipeline-steps">
              {PIPELINE_STEPS.map((label, idx) => (
                <div
                  key={label}
                  className={`pipeline-step ${
                    idx < pipelineStepIdx ? 'done' : idx === pipelineStepIdx ? 'active' : ''
                  }`}
                >
                  <span className="step-dot">{idx < pipelineStepIdx ? '✓' : idx + 1}</span>
                  <span>{label}</span>
                </div>
              ))}
            </div>
          </div>
        )}
      </main>
    </div>
  );
};
