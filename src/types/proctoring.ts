/**
 * Violation type ids. Host and backend contracts are keyed on these through
 * `VIOLATIONS` in src/proctoring/violationTypes.ts. Do not rename.
 */
export type ViolationType =
  | 'potential_prohibited_object'
  | 'multiple_faces'
  | 'face_not_visible'
  | 'tab_switch'
  | 'wrong_face'
  | 'eyes_off_screen'
  | 'head_turned'

export type ViolationEntry = {
  type: ViolationType
  violationTime: Date
  startTime: Date
  endTime: Date
  score?: number
}

/** A violation the frame analyzer confirmed this frame. */
export type FiredViolation = {
  type: ViolationType
  score: number
}

/** Countdown shown on a debug log line until the violation's episode closes. */
export type LogTimer = {
  type: ViolationType
  /** Held at the full episode gap while the violation is still detected. */
  remainingMs: number
  /** Episode closed: the next detection of this type is recorded again. */
  ready: boolean
}

export type LogEntry = {
  id: number
  text: string
  timer?: LogTimer
}

export type WarningToast = {
  id: string
  type: ViolationType
  label: string
  count: number
}

/** Debug overlays drawn on the webcam canvas (?debug=true). */
export type OverlayFlags = {
  person: boolean
  phone: boolean
  eyes: boolean
  headTurn: boolean
  /** Hand skeletons; also keeps the Hand Landmarker running without a phone candidate. */
  hands: boolean
}
