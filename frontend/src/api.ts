import axios from 'axios'
import type { AnalysisResult, ImageVariant, LicenseStatus, ReportFormat, SystemInfo } from './types'

const client = axios.create({ baseURL: '/api' })

export async function analyzeImage(file: File, pxPerMm: number | null): Promise<AnalysisResult> {
  const form = new FormData()
  form.append('file', file)
  if (pxPerMm !== null) form.append('px_per_mm', String(pxPerMm))
  const { data } = await client.post<AnalysisResult>('/analyze', form)
  return data
}

export async function listAnalyses(): Promise<AnalysisResult[]> {
  const { data } = await client.get<AnalysisResult[]>('/analyses')
  return data
}

export async function getAnalysis(id: string): Promise<AnalysisResult> {
  const { data } = await client.get<AnalysisResult>(`/analyses/${id}`)
  return data
}

export async function recalibrate(id: string, pxPerMm: number | null): Promise<AnalysisResult> {
  const form = new FormData()
  if (pxPerMm !== null) form.append('px_per_mm', String(pxPerMm))
  const { data } = await client.patch<AnalysisResult>(`/analyses/${id}/calibration`, form)
  return data
}

export function imageVariantUrl(id: string, variant: ImageVariant): string {
  return `/api/analyses/${id}/image/${variant}`
}

export function reportUrl(id: string, format: ReportFormat): string {
  return `/api/analyses/${id}/report/${format}`
}

export async function downloadReport(id: string, format: ReportFormat, suggestedName: string): Promise<void> {
  const response = await client.get(`/analyses/${id}/report/${format}`, { responseType: 'blob' })
  const disposition = response.headers['content-disposition'] as string | undefined
  const match = disposition?.match(/filename="?([^"]+)"?/)
  const filename = match?.[1] ?? suggestedName
  const url = window.URL.createObjectURL(response.data as Blob)
  const anchor = document.createElement('a')
  anchor.href = url
  anchor.download = filename
  document.body.appendChild(anchor)
  anchor.click()
  anchor.remove()
  window.URL.revokeObjectURL(url)
}

export async function getSystemInfo(): Promise<SystemInfo> {
  const { data } = await client.get<SystemInfo>('/system-info')
  return data
}

export async function getLicenseStatus(): Promise<LicenseStatus> {
  const { data } = await client.get<LicenseStatus>('/license/status')
  return data
}

export async function getLicenseFingerprint(): Promise<string | null> {
  const { data } = await client.get<{ fingerprint: string | null }>('/license/fingerprint')
  return data.fingerprint
}

export function extractErrorMessage(error: unknown): string {
  if (axios.isAxiosError(error)) {
    const detail = (error.response?.data as { detail?: unknown } | undefined)?.detail
    if (typeof detail === 'string') return detail
    // license-gated endpoints return detail as {error, license_state, message}
    if (detail && typeof detail === 'object' && 'message' in detail) return String((detail as { message: unknown }).message)
    if (error.code === 'ERR_NETWORK') return 'Cannot reach the backend service. Confirm it is running.'
    return error.message
  }
  if (error instanceof Error) return error.message
  return 'An unexpected error occurred'
}
