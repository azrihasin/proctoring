export type VideoExt = 'mp4' | 'webm'

export type SavedVideo = {
  blob: Blob
  mime: string
  ext: VideoExt
  converted: boolean
}

/**
 * - pending: the clip is still recording
 * - ready: the clip is captured and downloadable
 * - failed: recording produced no usable video
 */
export type RecordedVideoStatus = 'pending' | 'ready' | 'failed'

export type RecordedVideo = {
  id: string
  filename: string
  /** Undefined while the clip is pending. */
  blob?: Blob
  mime: string
  ext: VideoExt
  converted: boolean
  timestamp: Date
  type: 'exam' | 'violation'
  size: number
  mp4Blob?: Blob
  status: RecordedVideoStatus
  recordingStartedAt?: number
  recordingDurationMs?: number
}
