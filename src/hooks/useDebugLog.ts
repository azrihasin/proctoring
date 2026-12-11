import { useCallback, useEffect, useRef, useState } from 'react'
import { MAX_LOG_ENTRIES, UI_TICK_MS } from '@/constants/ui'
import { useLatestRef } from '@/hooks/useLatestRef'
import { formatLocalDateTime } from '@/lib/time'
import { getEpisodeGapMs } from '@/proctoring/violationTypes'
import type { LogEntry, ViolationType } from '@/types/proctoring'

type Params = {
  /** Countdowns only run while the log is shown (?debug=true). */
  showCountdowns: boolean
  /** Time until the type's episode closes, or null if it is closed. */
  getEpisodeRemainingMs: (type: ViolationType) => number | null
}

/** Violation log lines, each with an optional countdown until its episode closes. */
export function useDebugLog({ showCountdowns, getEpisodeRemainingMs }: Params) {
  const [logEntries, setLogEntries] = useState<LogEntry[]>([])
  const nextIdRef = useRef(0)
  const getRemainingRef = useLatestRef(getEpisodeRemainingMs)

  const appendLog = useCallback((message: string, timerType?: ViolationType) => {
    const text = `${formatLocalDateTime(new Date())} ${message}`
    console.log(`[Violation] ${text}`)
    const entry: LogEntry = {
      id: ++nextIdRef.current,
      text,
      timer: timerType ? { type: timerType, remainingMs: getEpisodeGapMs(timerType), ready: false } : undefined,
    }
    setLogEntries(prev => [...prev.slice(-(MAX_LOG_ENTRIES - 1)), entry])
  }, [])

  const clearLog = useCallback(() => setLogEntries([]), [])

  const hasOpenTimer = showCountdowns && logEntries.some(e => e.timer && !e.timer.ready)
  useEffect(() => {
    if (!hasOpenTimer) return
    const intervalId = window.setInterval(() => {
      setLogEntries(prev => prev.map(entry => {
        const timer = entry.timer
        if (!timer || timer.ready) return entry
        const remainingMs = getRemainingRef.current(timer.type)
        if (remainingMs === null) {
          return { ...entry, timer: { ...timer, remainingMs: 0, ready: true } }
        }
        return remainingMs === timer.remainingMs ? entry : { ...entry, timer: { ...timer, remainingMs } }
      }))
    }, UI_TICK_MS)
    return () => clearInterval(intervalId)
  }, [hasOpenTimer, getRemainingRef])

  return { logEntries, appendLog, clearLog }
}
