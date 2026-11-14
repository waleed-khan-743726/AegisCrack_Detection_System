export type CrackClass = 'microcrack' | 'hairline' | 'fine' | 'macro'

export interface Calibration {
  px_per_mm: number | null
}

export interface OrientationStats {
  mean_angle_deg: number
  std_angle_deg: number
}

export interface DetectedCrack {
  id: number
  length_px: number
  length_mm: number | null
  average_width_px: number
  average_width_mm: number | null
  max_width_px: number
  max_width_mm: number | null
  classification: CrackClass
  area_px: number
  bbox: [number, number, number, number]
  orientation_deg: number
}

export interface ClassificationCounts {
  microcrack: number
  hairline: number
  fine: number
  macro: number
}

export interface AnalysisResult {
  image_filename: string
  analyzed_at: string
  inference_time_ms: number
  model_confidence: number
  calibration: Calibration
  crack_count: number
  total_length_px: number
  total_length_mm: number | null
  average_width_px: number
  average_width_mm: number | null
  max_width_px: number
  max_width_mm: number | null
  crack_density_per_mm2: number | null
  coverage_percentage: number
  largest_crack_length_px: number
  branch_count: number
  orientation_stats: OrientationStats
  classification_counts: ClassificationCounts
  cracks: DetectedCrack[]
  image_width_px: number
  image_height_px: number
}

export type ImageVariant = 'original' | 'enhanced' | 'mask' | 'overlay' | 'heatmap' | 'skeleton'

export type ReportFormat = 'csv' | 'excel' | 'pdf' | 'png'

export type LicenseState =
  | 'valid_permanent'
  | 'valid_trial'
  | 'valid_fixed_expiry'
  | 'expired'
  | 'missing'
  | 'invalid_signature'
  | 'wrong_machine'
  | 'clock_rollback'
  | 'fingerprint_unavailable'

export interface LicenseStatus {
  state: LicenseState
  is_valid: boolean
  message: string
  issued_to: string | null
  license_type: 'trial' | 'permanent' | 'fixed_expiry' | null
  issued_at: string | null
  expires_at: string | null
  days_remaining: number | null
}

export interface SystemInfo {
  offline: boolean
  platform: string
  python_version: string
  onnxruntime_version: string
  torch_version_used_for_training_only: string
  onnx_providers_available: string[]
  model_loaded: boolean
  model_config: {
    architecture?: string
    preprocessing_pipeline?: string
    image_size?: number
  }
}
