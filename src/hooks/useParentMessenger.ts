import { useEffect } from 'react'
import { useLatestRef } from '@/hooks/useLatestRef'
import { PARENT_STOP_COMMAND, PROCTORING_STOPPED_EVENT, sendEventToParent } from '@/lib/parentMessenger'

/**
 * Host stop command: { type: 'stop-proctoring' }, answered with
 * { type: 'proctoring-stopped' } once onStop resolves. Every request gets its
 * own reply. See README "Stopping Proctoring from the Host".
 */
export function useHostStopCommand(onStop: () => Promise<void>) {
  const onStopRef = useLatestRef(onStop)

  useEffect(() => {
    const handleParentMessage = (event: MessageEvent) => {
      // Only the embedding page may send commands (window.parent is this
      // window when the page is opened directly).
      if (event.source !== window.parent) return
      const data = event.data as { type?: unknown } | null
      if (!data || typeof data !== 'object' || data.type !== PARENT_STOP_COMMAND) return
      void onStopRef.current().then(() => {
        sendEventToParent(PROCTORING_STOPPED_EVENT, null, 'Proctoring stopped')
      })
    }
    window.addEventListener('message', handleParentMessage)
    return () => window.removeEventListener('message', handleParentMessage)
  }, [onStopRef])
}
