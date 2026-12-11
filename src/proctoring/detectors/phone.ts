import type { Detection } from '@mediapipe/tasks-vision'
import {
  PHONE_DEBOUNCE_MS,
  PHONE_REQUIRED_CONSECUTIVE_FRAMES,
  PHONE_SCORE_THRESHOLD,
} from '@/constants/thresholds'

const PHONE_LABELS = new Set(['cell phone', 'phone', 'mobile', 'mobile phone', 'smartphone'])

/** COCO labels counted as a phone for the violation. */
export function isPhoneLabel(categoryName: string): boolean {
  const label = categoryName.toLowerCase()
  return PHONE_LABELS.has(label) || label.includes('cell phone') || label.includes('cellphone')
}

/** Looser match used only by the debug overlay. */
export function isPhoneOverlayLabel(categoryName: string): boolean {
  const label = categoryName.toLowerCase()
  return label.includes('phone') || label.includes('mobile')
}

export type PhoneReading = {
  detected: boolean
  /** Highest phone score this frame (0 if none). */
  score: number
}

/** Highest-scoring phone among the object detections, by each detection's top category. */
export function findPhone(detections: Detection[]): PhoneReading {
  let score = 0
  let detected = false
  for (const detection of detections) {
    const category = detection.categories?.[0]
    if (!category) continue
    if (isPhoneLabel(category.categoryName) && category.score >= PHONE_SCORE_THRESHOLD) {
      detected = true
      score = Math.max(score, category.score)
    }
  }
  return { detected, score }
}

/**
 * Confirms a phone over consecutive frames and rate-limits repeat triggers.
 * - alert: fire the violation now
 * - ongoing: phone still in view between alerts (extend the active entry)
 * - none: no phone this frame
 */
export class PhoneAlertGate {
  private consecutiveFrames = 0
  private lastAlertAt = 0

  update(detected: boolean, now: number): 'alert' | 'ongoing' | 'none' {
    if (!detected) {
      this.consecutiveFrames = 0
      return 'none'
    }
    this.consecutiveFrames++
    if (this.consecutiveFrames >= PHONE_REQUIRED_CONSECUTIVE_FRAMES && now - this.lastAlertAt >= PHONE_DEBOUNCE_MS) {
      this.lastAlertAt = now
      return 'alert'
    }
    return 'ongoing'
  }

  /** Restarts the consecutive-frame count (tab switch). The debounce is kept. */
  resetCount(): void {
    this.consecutiveFrames = 0
  }
}
