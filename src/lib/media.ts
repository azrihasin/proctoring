import { PREFERRED_MIME_TYPES } from '@/constants/recording'
import type { VideoExt } from '@/types/recording'

export function getBestMimeType(): string {
  for (const mimeType of PREFERRED_MIME_TYPES) {
    if (MediaRecorder.isTypeSupported(mimeType)) {
      return mimeType
    }
  }
  return 'video/webm'
}

export function extFromMimeType(mimeType: string): VideoExt {
  return mimeType.includes('webm') ? 'webm' : 'mp4'
}

/** True if the stream has a live video track MediaRecorder can record. Logs why not. */
export function isStreamRecordable(stream: MediaStream | null): stream is MediaStream {
  if (!stream || !stream.active) {
    console.error('Stream is not active or invalid')
    return false
  }
  const videoTracks = stream.getVideoTracks()
  if (videoTracks.length === 0) {
    console.error('No video tracks in stream')
    return false
  }
  if (videoTracks[0].readyState !== 'live') {
    console.error(`Video track not live: ${videoTracks[0].readyState}`)
    return false
  }
  return true
}

/** Saves a blob through a temporary download link. */
export function downloadBlob(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  a.style.display = 'none'
  document.body.appendChild(a)
  a.click()

  setTimeout(() => {
    document.body.removeChild(a)
    URL.revokeObjectURL(url)
  }, 100)
}
