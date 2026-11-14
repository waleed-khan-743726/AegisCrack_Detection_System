import type React from 'react'

interface LicenseGateProps {
  children: React.ReactNode
}

export function TrialBanner() {
  return null
}

export function LicenseGate({ children }: LicenseGateProps) {
  return <>{children}</>
}
