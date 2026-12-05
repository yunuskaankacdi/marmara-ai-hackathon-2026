import type {
  CameraPreset,
  ClinicalPreset,
  MediaSlotConfig,
  NoseToolDefinition,
  NoseToolId,
  NoseToolValues,
  ViewId,
} from '../types/rhinoplasty';

export const MEDIA_SLOTS: MediaSlotConfig[] = [
  {
    id: 'front',
    label: 'Ön Fotoğraf',
    angleLabel: '0° Karşıdan',
    required: true,
    accept: 'image/jpeg,image/png,image/webp,image/heic,image/heif,.heic,.heif',
    kind: 'image',
    hint: 'Yüz kameraya düz bakar, nötr ifade, gözlük yok, alın açık.',
  },
  {
    id: 'oblique_right',
    label: 'Sağ Çapraz',
    angleLabel: '+45°',
    required: true,
    accept: 'image/jpeg,image/png,image/webp,image/heic,image/heif,.heic,.heif',
    kind: 'image',
    hint: 'Baş sağa yaklaşık 45° dönük, burun sırtı ve yanak belirgin.',
  },
  {
    id: 'oblique_left',
    label: 'Sol Çapraz',
    angleLabel: '−45°',
    required: true,
    accept: 'image/jpeg,image/png,image/webp,image/heic,image/heif,.heic,.heif',
    kind: 'image',
    hint: 'Baş sola yaklaşık 45° dönük, eşit aydınlatma.',
  },
  {
    id: 'profile_right',
    label: 'Sağ Profil',
    angleLabel: '+90°',
    required: false,
    accept: 'image/jpeg,image/png,image/webp,image/heic,image/heif,.heic,.heif',
    kind: 'image',
    hint: 'Tam yandan sağ profil. Kemer ve uç profilini ekstra netleştirir.',
  },
  {
    id: 'profile_left',
    label: 'Sol Profil',
    angleLabel: '−90°',
    required: false,
    accept: 'image/jpeg,image/png,image/webp,image/heic,image/heif,.heic,.heif',
    kind: 'image',
    hint: 'Tam yandan sol profil. Simetri ve burun ucu açısını güçlendirir.',
  },
  {
    id: 'bottom',
    label: 'Alttan (Burun Tabanı)',
    angleLabel: 'Bazal',
    required: false,
    accept: 'image/jpeg,image/png,image/webp,image/heic,image/heif,.heic,.heif',
    kind: 'image',
    hint: 'Çene hafif yukarı kalkık, burun delikleri ve taban simetrisi net.',
  },
  {
    id: 'video',
    label: 'Kısa Video',
    angleLabel: '5–10 sn',
    required: false,
    accept: 'video/mp4,video/quicktime,video/webm',
    kind: 'video',
    hint: 'Baş sağdan sola yavaşça döner. Otomatik en net kareler seçilir.',
    bonusBadge: '+5 Bonus',
  },
];

export const CAMERA_PRESETS: Record<ViewId, CameraPreset> = {
  front: {
    id: 'front',
    label: 'Ön (0°)',
    shortLabel: 'Ön',
    angleTag: '0°',
    azimuthDeg: 0,
    elevationDeg: 2,
    distanceMultiplier: 1.0,
  },
  oblique_right: {
    id: 'oblique_right',
    label: 'Sağ Çapraz (+45°)',
    shortLabel: 'Sağ +45°',
    angleTag: '+45°',
    azimuthDeg: -45,
    elevationDeg: 3,
    distanceMultiplier: 1.02,
  },
  profile_right: {
    id: 'profile_right',
    label: 'Sağ Profil (+90°)',
    shortLabel: 'Sağ +90°',
    angleTag: '+90°',
    azimuthDeg: -90,
    elevationDeg: 2,
    distanceMultiplier: 1.05,
  },
  oblique_left: {
    id: 'oblique_left',
    label: 'Sol Çapraz (−45°)',
    shortLabel: 'Sol −45°',
    angleTag: '−45°',
    azimuthDeg: 45,
    elevationDeg: 3,
    distanceMultiplier: 1.02,
  },
  profile_left: {
    id: 'profile_left',
    label: 'Sol Profil (−90°)',
    shortLabel: 'Sol −90°',
    angleTag: '−90°',
    azimuthDeg: 90,
    elevationDeg: 2,
    distanceMultiplier: 1.05,
  },
  bottom: {
    id: 'bottom',
    label: 'Alt Görünüm (Bazal)',
    shortLabel: 'Alt',
    angleTag: 'Alttan',
    azimuthDeg: 0,
    elevationDeg: -68,
    distanceMultiplier: 0.88,
  },
};

export const ORDERED_VIEW_IDS: ViewId[] = [
  'front',
  'oblique_right',
  'profile_right',
  'oblique_left',
  'profile_left',
  'bottom',
];

export const NOSE_TOOLS: NoseToolDefinition[] = [
  // 6 Temel Araç (Zorunlu - 24 puan)
  {
    id: 'dorsal_hump',
    label: 'Burun Sırtı Kemeri',
    description: 'Yandan bakınca görünen kemer azaltılır ya da artırılır',
    tier: 'basic',
    unit: 'mm',
    min: -4,
    max: 2,
    step: 0.1,
    defaultValue: 0,
    primaryView: 'profile_right',
    refViews: ['profile_right', 'profile_left'],
    symmetric: true,
  },
  {
    id: 'tip_projection',
    label: 'Burun Ucu Çıkıklığı',
    description: 'Burun ucu yüzden öne çıkar ya da geri gider',
    tier: 'basic',
    unit: 'mm',
    min: -4,
    max: 4,
    step: 0.1,
    defaultValue: 0,
    primaryView: 'profile_right',
    refViews: ['profile_right', 'bottom'],
    symmetric: true,
  },
  {
    id: 'tip_rotation',
    label: 'Burun Ucu Kalkıklığı',
    description: 'Burun ucu yukarı kalkar ya da aşağı iner; burun–üst dudak açısı değişir',
    tier: 'basic',
    unit: 'derece',
    min: -15,
    max: 15,
    step: 0.5,
    defaultValue: 0,
    primaryView: 'profile_right',
    refViews: ['profile_right', 'profile_left'],
    symmetric: true,
  },
  {
    id: 'tip_width',
    label: 'Burun Ucu Genişliği',
    description: 'Yuvarlak, iri burun ucu incelir ya da genişler',
    tier: 'basic',
    unit: 'mm',
    min: -3,
    max: 1,
    step: 0.1,
    defaultValue: 0,
    primaryView: 'front',
    refViews: ['front', 'bottom'],
    symmetric: true,
  },
  {
    id: 'alar_base_width',
    label: 'Kanat Tabanı Genişliği',
    description: 'Burun kanatlarının yüze birleştiği genişlik',
    tier: 'basic',
    unit: 'mm',
    min: -4,
    max: 2,
    step: 0.1,
    defaultValue: 0,
    primaryView: 'bottom',
    refViews: ['bottom', 'front'],
    symmetric: true,
  },
  {
    id: 'dorsum_width',
    label: 'Burun Sırtı Genişliği',
    description: 'Önden bakışta burun sırt çizgisinin genişliği',
    tier: 'basic',
    unit: 'mm',
    min: -2,
    max: 2,
    step: 0.1,
    defaultValue: 0,
    primaryView: 'front',
    refViews: ['front'],
    symmetric: true,
  },

  // 6 Ek Araç (Artı Puan - 6 puan)
  {
    id: 'radix_height',
    label: 'Burun Kökü',
    description: 'Gözler arasındaki başlangıç noktasının yüksekliği',
    tier: 'extra',
    unit: 'mm',
    min: -3,
    max: 3,
    step: 0.1,
    defaultValue: 0,
    primaryView: 'profile_right',
    refViews: ['profile_right'],
    symmetric: true,
  },
  {
    id: 'nose_length',
    label: 'Burun Uzunluğu',
    description: 'Burun kökünden ucuna olan toplam uzunluk',
    tier: 'extra',
    unit: 'mm',
    min: -5,
    max: 5,
    step: 0.1,
    defaultValue: 0,
    primaryView: 'profile_right',
    refViews: ['profile_right'],
    symmetric: true,
  },
  {
    id: 'columella_show',
    label: 'Delikler Arası Köprü',
    description: 'Burun delikleri arasındaki köprünün yandan görünürlüğü',
    tier: 'extra',
    unit: 'mm',
    min: -3,
    max: 3,
    step: 0.1,
    defaultValue: 0,
    primaryView: 'profile_right',
    refViews: ['profile_right', 'bottom'],
    symmetric: true,
  },
  {
    id: 'nostril_flare',
    label: 'Kanat Açıklığı',
    description: 'Burun deliklerinin dışa açılma ve kavisi',
    tier: 'extra',
    unit: 'mm',
    min: -2,
    max: 2,
    step: 0.1,
    defaultValue: 0,
    primaryView: 'bottom',
    refViews: ['bottom', 'front'],
    symmetric: true,
  },
  {
    id: 'deviation_correction',
    label: 'Eğrilik Düzeltme',
    description: 'Eğri burnu yüzün orta çizgisine yaklaştırır',
    tier: 'extra',
    unit: '%',
    min: 0,
    max: 100,
    step: 1,
    defaultValue: 0,
    primaryView: 'front',
    refViews: ['front'],
    symmetric: false,
  },
  {
    id: 'supratip_break',
    label: 'Uç Üstü Çukurluğu',
    description: 'Burun ucunun hemen üstündeki hafif estetik çukurluk',
    tier: 'extra',
    unit: 'mm',
    min: -2,
    max: 2,
    step: 0.1,
    defaultValue: 0,
    primaryView: 'oblique_right',
    refViews: ['profile_right', 'oblique_right'],
    symmetric: true,
  },
];

export const DEFAULT_TOOL_VALUES: NoseToolValues = NOSE_TOOLS.reduce(
  (acc, tool) => {
    acc[tool.id] = tool.defaultValue;
    return acc;
  },
  {} as NoseToolValues,
);

export function formatToolValue(tool: NoseToolDefinition, value: number): string {
  const rounded = tool.unit === '%' ? Math.round(value) : Number(value.toFixed(1));
  const prefix = rounded > 0 && tool.unit !== '%' ? '+' : '';
  const unitText = tool.unit === 'derece' ? '°' : tool.unit === '%' ? '%' : ' mm';
  return `${prefix}${rounded}${unitText}`;
}

export function getActiveToolChanges(values: NoseToolValues): Array<{
  tool: NoseToolDefinition;
  value: number;
  formatted: string;
}> {
  return NOSE_TOOLS.filter((t) => Math.abs(values[t.id] - t.defaultValue) > 1e-4).map((t) => ({
    tool: t,
    value: values[t.id],
    formatted: formatToolValue(t, values[t.id]),
  }));
}

export function isSameToolValues(a: NoseToolValues, b: NoseToolValues): boolean {
  return (Object.keys(DEFAULT_TOOL_VALUES) as NoseToolId[]).every(
    (k) => Math.abs(a[k] - b[k]) < 1e-4,
  );
}

export const CLINICAL_PRESETS: ClinicalPreset[] = [
  {
    id: 'natural_hump',
    label: 'Doğal Kemer',
    subtitle: 'Düz sırt · hafif uç desteği',
    values: {
      dorsal_hump: -2.4,
      tip_rotation: 3.5,
      supratip_break: 0.7,
    },
  },
  {
    id: 'refined_profile',
    label: 'Zarif Profil',
    subtitle: 'İnce uç · yumuşak kalkıklık',
    values: {
      dorsal_hump: -3.0,
      tip_rotation: 8.5,
      tip_width: -1.4,
      alar_base_width: -1.5,
      supratip_break: 1.0,
    },
  },
  {
    id: 'masculine_natural',
    label: 'Erkek Doğal',
    subtitle: 'Güçlü düz sırt · korunan açı',
    values: {
      dorsal_hump: -2.0,
      tip_projection: 1.0,
      tip_rotation: 1.5,
      radix_height: 0.5,
    },
  },
  {
    id: 'symmetry_balance',
    label: 'Simetri Denge',
    subtitle: 'Orta hat · kanat uyumu',
    values: {
      deviation_correction: 85,
      alar_base_width: -1.5,
      dorsum_width: -0.8,
    },
  },
];
