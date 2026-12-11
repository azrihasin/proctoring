// Values the host passes in the iframe URL. They are fixed for the page's lifetime.
// `lang` is read in src/lib/i18n.ts.

export type SessionParams = {
  /** Proctoring session (UUID string; do not coerce to a number). */
  sessionId: string | null
  userId: string | null
}

/** sessionId falls back to idNo; userId falls back to idNo, then sessionId. */
export function readSessionParams(): SessionParams {
  const urlParams = new URLSearchParams(window.location.search)
  const idNo = urlParams.get('idNo')
  const sessionId = urlParams.get('sessionId') || idNo
  const userId = urlParams.get('userId') || idNo

  if (!sessionId) {
    console.warn('Missing URL parameter: neither sessionId nor idNo found')
    return { sessionId: null, userId: userId || null }
  }
  return { sessionId, userId: userId || sessionId }
}

/** ?debug=true shows the log panel and the overlay menu. */
export function readDebugMode(): boolean {
  return new URLSearchParams(window.location.search).get('debug') === 'true'
}
