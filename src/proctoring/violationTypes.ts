import { EPISODE_GAP_MS, WRONG_FACE_EPISODE_GAP_MS } from '@/constants/thresholds'
import { toFilenameTimestamp } from '@/lib/time'
import type { ViolationType } from '@/types/proctoring'
import type { VideoExt } from '@/types/recording'

type ViolationMeta = {
  /**
   * `eventType` in the /proctor/event body and in the parent postMessage.
   * Backend and host contract (README "Event Reporting"): do not rename.
   */
  eventType: string
  /** Debug log line (English). */
  logMessage: (score?: number) => string
  /** `message` in the parent postMessage. Host contract, always English. */
  parentMessage: string
  /** Show an episode countdown on the debug log line. */
  logTimer: boolean
}

/** Every per-type string and setting in one place. On-screen text is in src/lib/i18n.ts. */
export const VIOLATIONS: Record<ViolationType, ViolationMeta> = {
  potential_prohibited_object: {
    eventType: 'potential-prohibited-object',
    logMessage: score => `Potential Prohibited Object (${((score || 0) * 100).toFixed(1)}%)`,
    parentMessage: 'Potential prohibited object detected',
    logTimer: true,
  },
  face_not_visible: {
    eventType: 'face-not-visible',
    logMessage: () => 'Face Not Visible',
    parentMessage: 'Face Not Visible',
    logTimer: true,
  },
  multiple_faces: {
    eventType: 'multiple-faces',
    logMessage: () => 'Multiple Faces Detected',
    parentMessage: 'Multiple Faces',
    logTimer: true,
  },
  tab_switch: {
    eventType: 'tab-switch',
    logMessage: () => 'Tab Switch Detected',
    parentMessage: 'Tab Switch',
    logTimer: true,
  },
  wrong_face: {
    eventType: 'face-mismatch',
    logMessage: () => 'Face Mismatch Detected',
    parentMessage: 'Face Mismatch',
    logTimer: true,
  },
  eyes_off_screen: {
    eventType: 'eyes-off-screen',
    logMessage: () => 'Possible Looking Away Violation',
    parentMessage: 'Looking Away',
    logTimer: true,
  },
  head_turned: {
    eventType: 'head-turned',
    logMessage: () => 'Head Turned Away Detected',
    parentMessage: 'Head Turned Away',
    logTimer: true,
  },
}

/** How long a type must be absent before its episode closes. */
export function getEpisodeGapMs(type: ViolationType): number {
  return type === 'wrong_face' ? WRONG_FACE_EPISODE_GAP_MS : EPISODE_GAP_MS
}

/** e.g. "head_turned_detection_2025-12-30T19-34-50.webm" */
export function getClipFilename(type: ViolationType, detectionTime: Date, ext: VideoExt): string {
  return `${type}_detection_${toFilenameTimestamp(detectionTime)}.${ext}`
}
