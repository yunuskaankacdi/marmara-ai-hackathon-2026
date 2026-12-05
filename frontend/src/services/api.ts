import type {
  MediaSlotId,
  ReconstructionResult,
  ValidationResponse,
} from '../types/rhinoplasty';

const STORAGE_KEY = 'katan_backend_base_url';

export function getStoredBackendUrl(): string {
  try {
    const params = new URLSearchParams(window.location.search);
    if (params.has('backend')) {
      const fromQuery = (params.get('backend') ?? '').trim().replace(/\/+$/, '');
      localStorage.setItem(STORAGE_KEY, fromQuery);
      return fromQuery;
    }
    return localStorage.getItem(STORAGE_KEY) ?? '';
  } catch {
    return '';
  }
}

export function setStoredBackendUrl(url: string): void {
  try {
    localStorage.setItem(STORAGE_KEY, url.trim().replace(/\/+$/, ''));
  } catch {
    // ignore storage quota errors
  }
}

function buildApiUrl(path: string, baseUrl: string): string {
  const normalizedBase = baseUrl.trim().replace(/\/+$/, '');
  if (!normalizedBase) {
    return path; // uses Vite dev proxy (/api -> http://127.0.0.1:8000)
  }
  return `${normalizedBase}${path.startsWith('/') ? path : `/${path}`}`;
}

export async function checkBackendHealth(baseUrl: string): Promise<boolean> {
  try {
    const res = await fetch(buildApiUrl('/api/health', baseUrl), {
      method: 'GET',
      signal: AbortSignal.timeout(2500),
    });
    return res.ok;
  } catch {
    return false;
  }
}

function buildMediaFormData(
  files: Partial<Record<MediaSlotId, File>>,
  extraPhotos: File[] = [],
): FormData {
  const form = new FormData();
  for (const [slot, file] of Object.entries(files)) {
    if (file) {
      form.append(slot, file);
    }
  }
  for (const extra of extraPhotos) {
    form.append('extra_photos', extra);
  }
  return form;
}

export async function validateMediaOnBackend(
  files: Partial<Record<MediaSlotId, File>>,
  baseUrl: string,
  extraPhotos: File[] = [],
): Promise<ValidationResponse | null> {
  const form = buildMediaFormData(files, extraPhotos);
  try {
    const res = await fetch(buildApiUrl('/api/validate-media', baseUrl), {
      method: 'POST',
      body: form,
    });
    if (!res.ok) return null;
    return (await res.json()) as ValidationResponse;
  } catch {
    return null;
  }
}

export async function requestReconstruction(
  files: Partial<Record<MediaSlotId, File>>,
  baseUrl: string,
  extraPhotos: File[] = [],
): Promise<ReconstructionResult> {
  const form = buildMediaFormData(files, extraPhotos);

  const res = await fetch(buildApiUrl('/api/reconstruct', baseUrl), {
    method: 'POST',
    body: form,
  });

  if (!res.ok) {
    let detail = `Sunucu hatası (${res.status})`;
    try {
      const errJson = await res.json();
      if (typeof errJson?.detail === 'string') {
        detail = errJson.detail;
      } else if (Array.isArray(errJson?.issues) && errJson.issues.length > 0) {
        detail = errJson.issues.map((i: { message_tr?: string }) => i.message_tr).join(' · ');
      }
    } catch {
      // keep default detail
    }
    throw new Error(detail);
  }

  const data = (await res.json()) as ReconstructionResult & {
    morph_targets_url?: string;
  };
  const resolveAssetUrl = (assetUrl: string) =>
    assetUrl.startsWith('http') || assetUrl.startsWith('blob:') || assetUrl.startsWith('data:')
      ? assetUrl
      : buildApiUrl(assetUrl, baseUrl);

  let morphTargets = data.morph_targets;
  if (!morphTargets && data.morph_targets_url) {
    try {
      const mRes = await fetch(resolveAssetUrl(data.morph_targets_url));
      if (mRes.ok) {
        morphTargets = await mRes.json();
      }
    } catch {
      // Fallback to client-side anatomical RBF deformer seamlessly
    }
  }

  return {
    ...data,
    source: 'backend',
    model_url: resolveAssetUrl(data.model_url),
    morph_targets: morphTargets,
    unit_scale_mm: data.unit_scale_mm || 0,
    head_center: data.head_center || [0, 0, 0],
  };
}
