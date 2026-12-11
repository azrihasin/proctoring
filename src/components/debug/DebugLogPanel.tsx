import { useEffect, useRef } from 'react'
import { Check, Loader2 } from 'lucide-react'
import { Badge } from '@/components/ui/badge'
import { CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { OverlayMenu } from '@/components/debug/OverlayMenu'
import { cn } from '@/lib/utils'
import type { LogEntry, OverlayFlags } from '@/types/proctoring'

type Props = {
  sessionId: string | null
  logEntries: LogEntry[]
  overlays: OverlayFlags
  onToggleOverlay: (key: keyof OverlayFlags) => void
  /** Wrong-face checker status; the badge is hidden when undefined. */
  faceCheckStatus?: string
}

/** Violation log with episode countdowns (?debug=true). */
export function DebugLogPanel({ sessionId, logEntries, overlays, onToggleOverlay, faceCheckStatus }: Props) {
  const logRef = useRef<HTMLDivElement>(null)

  // Keyed on the newest entry id so timer ticks don't reset the scroll position.
  const lastEntryId = logEntries.length > 0 ? logEntries[logEntries.length - 1].id : 0
  useEffect(() => {
    if (logRef.current) logRef.current.scrollTop = logRef.current.scrollHeight
  }, [lastEntryId])

  return (
    <div className="rounded-lg bg-[#f5f5f5] flex flex-col">
      <CardHeader className="flex-row items-center justify-between gap-2 space-y-0 py-3">
        <div className="flex items-center gap-2 flex-wrap">
          <CardTitle className="text-lg">Log Section</CardTitle>
          <Badge variant="secondary" className="font-normal">
            <span className="font-semibold mr-1">Session ID:</span>
            {sessionId || 'No Session ID'}
          </Badge>
          {faceCheckStatus !== undefined && (
            <Badge
              variant={faceCheckStatus.includes('DISABLED') || faceCheckStatus.includes('FAILED') ? 'destructive' : 'secondary'}
              className="font-normal"
              title="Live status of the wrong-face (KYC mismatch) checker"
            >
              {faceCheckStatus}
            </Badge>
          )}
        </div>
        <OverlayMenu overlays={overlays} onToggle={onToggleOverlay} />
      </CardHeader>
      <CardContent className="p-4 flex-1 flex flex-col">
        <div
          ref={logRef}
          className="h-[300px] w-full overflow-y-auto rounded-md border border-input bg-background px-3 py-2 font-mono text-xs"
        >
          {logEntries.length === 0 ? (
            <span className="text-muted-foreground">Log entries will appear here...</span>
          ) : (
            logEntries.map(entry => <LogLine key={entry.id} entry={entry} />)
          )}
        </div>
      </CardContent>
    </div>
  )
}

function LogLine({ entry }: { entry: LogEntry }) {
  const timer = entry.timer
  const isRunning = timer !== undefined && !timer.ready

  return (
    <div className="flex items-center gap-2 whitespace-pre-wrap leading-5">
      <span>{entry.text}</span>
      {timer && (
        <span
          className={cn(
            'inline-flex items-center gap-1 tabular-nums',
            isRunning ? 'text-amber-600' : 'text-muted-foreground'
          )}
          title={isRunning
            ? 'Time until this violation can be recorded again (holds while still detected)'
            : 'This violation will be recorded again on its next detection'}
        >
          {isRunning ? <Loader2 className="h-3 w-3 animate-spin" /> : <Check className="h-3 w-3" />}
          {isRunning ? `next in ${(timer.remainingMs / 1000).toFixed(1)}s` : 'ready'}
        </span>
      )}
    </div>
  )
}
