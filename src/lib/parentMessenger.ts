// Communicates with the host exam application this app is embedded into via <iframe>.
// The host listens with window.addEventListener('message', ...) and expects
// event.data to be an object of the form { type, eventType, message }.

const TARGET_ORIGIN = '*'

// Host -> iframe: stop proctoring (detection, recording and camera). Send with
// iframe.contentWindow.postMessage({ type: 'stop-proctoring' }, '*').
export const PARENT_STOP_COMMAND = 'stop-proctoring'

// Iframe -> host reply to PARENT_STOP_COMMAND, sent once in-flight clips are
// uploaded: { type: 'proctoring-stopped', eventType: null, message: 'Proctoring stopped' }.
export const PROCTORING_STOPPED_EVENT = 'proctoring-stopped'

function isEmbedded(): boolean {
  return typeof window !== 'undefined' && window.parent !== window
}

/** Posts a { type, eventType, message } object to the parent window. */
export function sendEventToParent(type: string, eventType: string | null, message: string): void {
  const payload = { type, eventType, message }
  if (!isEmbedded()) {
    console.log('[parentMessenger] not embedded — skipped sending:', payload)
    return
  }
  console.log('[parentMessenger] posting to parent:', payload)
  window.parent.postMessage(payload, TARGET_ORIGIN)
}
