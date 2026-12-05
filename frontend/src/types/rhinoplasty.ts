export type ViewId =
  | 'front'
  | 'oblique_right'
  | 'profile_right'
  | 'oblique_left'
  | 'profile_left'
  | 'bottom';

export type NoseToolId =
  | 'dorsal_hump'
  | 'tip_projection'
  | 'tip_rotation'
  | 'tip_width'
  | 'alar_base_width'
  | 'dorsum_width'
  | 'radix_height'
  | 'nose_length'
  | 'columella_show'
  | 'nostril_flare'
  | 'deviation_correction'
  | 'supratip_break';

export type NoseToolValues = Record<NoseToolId, number>;

export type CompareMode = 'single' | 'side_by_side' | 'curtain';

export type DeformerMode = 'hybrid' | 'procedural';

export type MediaSlotId =
  | 'front'
  | 'oblique_right'
  | 'oblique_left'
  | 'profile_right'
  | 'profile_left'
  | 'bottom'
  | 'video';

export interface MediaSlotConfig {
  id: MediaSlotId;
  label: string;
  angleLabel: string;
  required: boolean;
  accept: string;
  kind: 'image' | 'video';
  hint: string;
  bonusBadge?: string;
}

export interface UploadedSlotState {
  file: File | null;
  previewUrl: string | null;
  width?: number;
  height?: number;
  durationSec?: number;
  clientIssues: string[];
}

export interface NoseToolDefinition {
  id: NoseToolId;
  label: string;
  description: string;
  tier: 'basic' | 'extra';
  unit: 'mm' | 'derece' | '%';
  min: number;
  max: number;
  step: number;
  defaultValue: number;
  primaryView: ViewId;
  refViews: ViewId[];
  symmetric: boolean;
}

export interface ClinicalPreset {
  id: string;
  label: string;
  subtitle: string;
  values: Partial<NoseToolValues>;
}

export interface CameraPreset {
  id: ViewId;
  label: string;
  shortLabel: string;
  angleTag: string;
  azimuthDeg: number;
  elevationDeg: number;
  distanceMultiplier: number;
}

export type Vec3Tuple = [number, number, number];

export interface Landmarks3D {
  glabella: Vec3Tuple;
  sellion: Vec3Tuple;
  rhinion: Vec3Tuple;
  pronasale: Vec3Tuple;
  subnasale: Vec3Tuple;
  upper_lip: Vec3Tuple;
  alar_left: Vec3Tuple;
  alar_right: Vec3Tuple;
  columella?: Vec3Tuple;
}

export interface BackendMorphTarget {
  /** Vertex indices in the mesh affected by 1 unit (1 mm / 1 deg / 1 %) of this tool */
  indices: number[];
  /** Flat [dx0, dy0, dz0, dx1, dy1, dz1, ...] per 1 slider unit */
  deltas_per_unit: number[];
}

export interface ReconstructionResult {
  job_id: string;
  source: 'backend' | 'demo' | 'local_glb' | 'flame_json';
  model_url: string;
  unit_scale_mm: number;
  head_center: Vec3Tuple;
  landmarks_3d: Landmarks3D;
  morph_targets?: Partial<Record<NoseToolId, BackendMorphTarget>>;
  timings_ms: {
    validation?: number;
    geometry?: number;
    texture?: number;
    total: number;
  };
  video_frames_used?: number;
  warnings?: string[];
}

export interface ValidationIssue {
  slot: MediaSlotId | 'general';
  level: 'error' | 'warning';
  message_tr: string;
}

export interface ValidationResponse {
  valid: boolean;
  issues: ValidationIssue[];
}

export interface AnatomicalMetricSnapshot {
  nasofrontalAngleDeg: number;
  nasolabialAngleDeg: number;
  tipProjectionMm: number;
  noseLengthMm: number;
  dorsumWidthMm: number;
  alarBaseWidthMm: number;
  columellaBridgeMm: number;
  midlineDeviationMm: number;
}

export interface ProjectedLineSegment {
  id: string;
  label: string;
  valueText: string;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  color: string;
  dashed?: boolean;
}

export interface ProjectedLabelBadge {
  id: string;
  text: string;
  x: number;
  y: number;
  color: string;
}
