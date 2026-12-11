import { useCallback, useRef, useState } from 'react'
import { MAX_VISIBLE_TOASTS, TOAST_DURATION_MS } from '@/constants/ui'
import type { ViolationType, WarningToast } from '@/types/proctoring'

/** Short-lived warning toasts on the webcam view, one per logged violation. */
export function useWarningToasts() {
  const [toasts, setToasts] = useState<WarningToast[]>([])
  const countByTypeRef = useRef<Map<ViolationType, number>>(new Map())

  const dismissToast = useCallback((id: string) => {
    setToasts(prev => prev.filter(t => t.id !== id))
  }, [])

  const pushToast = useCallback((type: ViolationType, label: string) => {
    const count = (countByTypeRef.current.get(type) || 0) + 1
    countByTypeRef.current.set(type, count)
    const id = `${type}-${Date.now()}`
    setToasts(prev => [...prev, { id, type, label, count }].slice(-MAX_VISIBLE_TOASTS))
    window.setTimeout(() => dismissToast(id), TOAST_DURATION_MS)
  }, [dismissToast])

  const clearToasts = useCallback(() => setToasts([]), [])

  return { toasts, pushToast, dismissToast, clearToasts }
}
