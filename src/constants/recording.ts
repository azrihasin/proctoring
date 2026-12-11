/** Each violation clip records this long from the detection. */
export const VIOLATION_CLIP_DURATION_MS = 10000

/** Longest stopProctoring waits for clip uploads before acknowledging the host. */
export const STOP_UPLOAD_TIMEOUT_MS = 30000

export const VIDEO_BITS_PER_SECOND = 1500000

/** MediaRecorder emits a chunk this often. */
export const RECORDER_TIMESLICE_MS = 1000

/** A clip smaller than this is treated as a failed recording. */
export const MIN_CLIP_BYTES = 50_000

/** First supported entry wins. */
export const PREFERRED_MIME_TYPES = [
  'video/webm;codecs=vp9,opus',
  'video/webm;codecs=vp8,opus',
  'video/webm',
] as const
