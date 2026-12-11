/** ISO 8601 without milliseconds or zone, e.g. "2025-12-30T19:34:50" (what the API expects). */
export function toApiTimestamp(date: Date): string {
  return date.toISOString().slice(0, 19)
}

/** Filename-safe ISO time, e.g. "2025-12-30T19-34-50". */
export function toFilenameTimestamp(date: Date): string {
  return date.toISOString().replace(/[:.]/g, '-').slice(0, -5)
}

/** "12/30/2025, 07:34:50 PM", used in the debug log and clip list. */
export function formatLocalDateTime(date: Date): string {
  return date.toLocaleString('en-US', {
    month: '2-digit',
    day: '2-digit',
    year: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
    hour12: true,
  })
}
