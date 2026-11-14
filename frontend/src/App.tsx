import { useCallback, useEffect, useState } from 'react'
import { analyzeImage, extractErrorMessage, getAnalysis, getSystemInfo, listAnalyses, recalibrate } from './api'
import type { AnalysisResult, SystemInfo } from './types'
import { UploadPanel } from './components/UploadPanel'
import { ImageViewer } from './components/ImageViewer'
import { StatisticsPanel } from './components/StatisticsPanel'
import { CrackTable } from './components/CrackTable'
import { ChartsPanel } from './components/ChartsPanel'
import { SystemInfoPanel } from './components/SystemInfoPanel'
import { CalibrationControl } from './components/CalibrationControl'
import { DownloadButtons } from './components/DownloadButtons'
import { HistoryPanel } from './components/HistoryPanel'

function AppContent() {
  const [result, setResult] = useState<AnalysisResult | null>(null)
  const [isAnalyzing, setIsAnalyzing] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [systemInfo, setSystemInfo] = useState<SystemInfo | null>(null)
  const [history, setHistory] = useState<AnalysisResult[]>([])
  const [fileNames, setFileNames] = useState<Record<string, string>>({})

  useEffect(() => {
    getSystemInfo()
      .then(setSystemInfo)
      .catch(() => setSystemInfo(null))
    listAnalyses()
      .then(setHistory)
      .catch(() => undefined)
  }, [])

  const refreshHistory = useCallback(() => {
    listAnalyses()
      .then(setHistory)
      .catch(() => undefined)
  }, [])

  const handleAnalyze = useCallback(
    async (file: File, pxPerMm: number | null) => {
      setIsAnalyzing(true)
      setError(null)
      try {
        const analysis = await analyzeImage(file, pxPerMm)
        setFileNames((prev) => ({ ...prev, [analysis.image_filename]: file.name }))
        setResult(analysis)
        refreshHistory()
      } catch (err) {
        setError(extractErrorMessage(err))
      } finally {
        setIsAnalyzing(false)
      }
    },
    [refreshHistory],
  )

  const handleRecalibrate = useCallback(
    async (pxPerMm: number | null) => {
      if (!result) return
      const updated = await recalibrate(result.image_filename, pxPerMm)
      setResult(updated)
      refreshHistory()
    },
    [result, refreshHistory],
  )

  const handleSelectHistory = useCallback(async (id: string) => {
    setError(null)
    try {
      const analysis = await getAnalysis(id)
      setResult(analysis)
    } catch (err) {
      setError(extractErrorMessage(err))
    }
  }, [])

  const modelUnavailable = systemInfo !== null && !systemInfo.model_loaded

  return (
    <div className="min-h-screen">
      <header className="border-b" style={{ borderColor: 'var(--border-hairline)', backgroundColor: 'var(--surface-1)' }}>
        <div className="mx-auto flex max-w-7xl items-center justify-between px-4 py-4 sm:px-6">
          <div>
            <h1 className="text-lg font-semibold tracking-tight" style={{ color: 'var(--text-primary)' }}>
              Concrete Crack Detection &amp; Analysis
            </h1>
            <p className="text-xs" style={{ color: 'var(--text-muted)' }}>
              Offline structural inspection dashboard
            </p>
          </div>
          {systemInfo ? (
            <span
              className="hidden items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-medium sm:flex"
              style={{ borderColor: 'var(--border-hairline)', color: 'var(--text-secondary)' }}
            >
              <span
                className="h-1.5 w-1.5 rounded-full"
                style={{ backgroundColor: systemInfo.model_loaded ? 'var(--status-good)' : 'var(--status-critical)' }}
              />
              {systemInfo.model_loaded ? 'Model ready' : 'Model unavailable'}
            </span>
          ) : null}
        </div>
      </header>

      <main className="mx-auto max-w-7xl space-y-6 px-4 py-6 sm:px-6">
        {error ? (
          <div
            className="rounded-md border px-4 py-3 text-sm"
            style={{ borderColor: 'var(--status-critical)', color: 'var(--status-critical)', backgroundColor: 'color-mix(in srgb, var(--status-critical) 8%, transparent)' }}
          >
            {error}
          </div>
        ) : null}

        <div className="grid grid-cols-1 gap-6 lg:grid-cols-[22rem_1fr]">
          <div className="space-y-6">
            <UploadPanel
              onAnalyze={handleAnalyze}
              isAnalyzing={isAnalyzing}
              disabled={modelUnavailable}
              disabledReason={modelUnavailable ? 'The segmentation model is not loaded on the backend. Analysis is unavailable.' : undefined}
            />
            {result ? <DownloadButtons analysisId={result.image_filename} /> : null}
          </div>

          <div className="space-y-6">
            {history.length > 0 ? (
              <HistoryPanel analyses={history} activeId={result?.image_filename ?? null} fileNames={fileNames} onSelect={handleSelectHistory} />
            ) : null}

            {result ? (
              <>
                <ImageViewer analysisId={result.image_filename} />
                <CalibrationControl result={result} onRecalibrate={handleRecalibrate} />
                <StatisticsPanel result={result} />
                <ChartsPanel result={result} />
                <CrackTable cracks={result.cracks} calibrated={result.calibration.px_per_mm !== null} />
              </>
            ) : (
              <div
                className="flex min-h-64 flex-col items-center justify-center gap-2 rounded-lg border border-dashed px-6 py-12 text-center"
                style={{ borderColor: 'var(--baseline)' }}
              >
                <p className="text-sm font-medium" style={{ color: 'var(--text-secondary)' }}>
                  No analysis yet
                </p>
                <p className="max-w-sm text-xs" style={{ color: 'var(--text-muted)' }}>
                  Upload a concrete surface image on the left and run an analysis to see segmentation results, measurements, and detected cracks here.
                </p>
              </div>
            )}
          </div>
        </div>
      </main>

      <SystemInfoPanel />
    </div>
  )
}

function App() {
  return <AppContent />
}

export default App
