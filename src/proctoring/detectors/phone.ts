import type { Detection } from '@mediapipe/tasks-vision'
import {
  PHONE_BACKGROUND_RATIO,
  PHONE_DEBOUNCE_MS,
  PHONE_SCORE_THRESHOLD,
  PHONE_UNCERTAIN_RATIO,
  PHONE_VERIFY_HELD_RATIO,
  PHONE_VERIFY_MIN_HELD,
  PHONE_VERIFY_MIN_OBSERVATIONS,
  PHONE_VERIFY_MIN_SPAN_MS,
  PHONE_VERIFY_WINDOW_MS,
} from '@/constants/thresholds'
import type { HandInteraction, PhoneCandidate, TrackEvidence } from '@/proctoring/detectors/phoneVerifier'

const PHONE_LABELS = new Set(['cell phone', 'phone', 'mobile', 'mobile phone', 'smartphone'])

/** COCO labels counted as a phone for the violation. */
export function isPhoneLabel(categoryName: string): boolean {
  const label = categoryName.toLowerCase()
  return PHONE_LABELS.has(label) || label.includes('cell phone') || label.includes('cellphone')
}

/**
 * Every phone among the object detections (by each detection's top category),
 * with its pixel box, score and frame timestamp.
 *
 * @param threshold PHONE_SCORE_THRESHOLD, or PHONE_LOW_LIGHT_SCORE_THRESHOLD in low light
 */
export function findPhone(detections: Detection[], timestampMs: number, threshold = PHONE_SCORE_THRESHOLD): PhoneCandidate[] {
  const candidates: PhoneCandidate[] = []
  for (const detection of detections) {
    const category = detection.categories?.[0]
    const bbox = detection.boundingBox
    if (!category || !bbox) continue
    if (isPhoneLabel(category.categoryName) && category.score >= threshold) {
      candidates.push({
        box: { x: bbox.originX, y: bbox.originY, width: bbox.width, height: bbox.height },
        score: category.score,
        label: category.categoryName,
        timestampMs,
      })
    }
  }
  return candidates
}

/**
 * Internal verification state of one tracked object. Never sent anywhere: the
 * only external outcome is the existing potential_prohibited_object violation.
 * - NOT_DETECTED: tracked, but not detected this frame
 * - BACKGROUND_OBJECT: hands visible and consistently away from it
 * - PHONE_PRESENT: detected, not enough holding evidence yet
 * - UNCERTAIN: mostly no usable hand landmarks, so it cannot be verified
 * - LIKELY_PHONE_HELD: sustained holding evidence; the only state that fires
 */
export type PhoneVerificationState =
  | 'NOT_DETECTED'
  | 'BACKGROUND_OBJECT'
  | 'PHONE_PRESENT'
  | 'UNCERTAIN'
  | 'LIKELY_PHONE_HELD'

export type TrackVerdict = {
  trackId: number
  state: PhoneVerificationState
  reason: string
  /** Fresh observations in the window. */
  observations: number
  held: number
  /** Observations with hand evidence (held, near or away). */
  known: number
  /** First to last held observation in the window. */
  spanMs: number
  /** held / known (0 with none). */
  heldRatio: number
  /** Reached LIKELY_PHONE_HELD and has not been rejected as background since. */
  verified: boolean
}

export type PhoneGateResult = {
  /**
   * - alert: fire the violation now
   * - ongoing: still detected between alerts (extend the active entry)
   * - none: nothing that holds the violation this frame
   */
  action: 'alert' | 'ongoing' | 'none'
  /** Detector score reported with the violation. */
  score: number
  /** Keeps the episode open this frame (ledger.markSeen). */
  holdsEpisode: boolean
  /** A phone is (or is about to be) in use: the face checks pause, as before. */
  pausesOtherChecks: boolean
  /** Most significant state among the tracks, for the debug overlay. */
  state: PhoneVerificationState
  reason: string
  verdicts: Map<number, TrackVerdict>
}

type History = {
  observations: Array<{ t: number; interaction: HandInteraction }>
  verified: boolean
}

const STATE_PRIORITY: PhoneVerificationState[] = [
  'LIKELY_PHONE_HELD',
  'PHONE_PRESENT',
  'UNCERTAIN',
  'BACKGROUND_OBJECT',
  'NOT_DETECTED',
]

/**
 * Phone verification, step 2 of 2: a rolling time window per tracked object
 * over the hand evidence from PhoneVerifier, plus the repeat debounce.
 *
 * Fires only when one object's window holds at least PHONE_VERIFY_MIN_HELD
 * held observations spanning PHONE_VERIFY_MIN_SPAN_MS, and at least
 * PHONE_VERIFY_HELD_RATIO of the observations with hand evidence show it held.
 * Frames where the detector missed the object, or where hand landmarks are
 * missing, neither help nor hurt. Histories are per track, so evidence from
 * different objects is never mixed.
 *
 * A phone without a detected hand never fires, however high it scores: an
 * office chair back scored 0.78 as a phone on real webcam footage.
 *
 * Once an object has fired it keeps the episode open while it stays detected
 * and is not rejected as background, also through frames without hand
 * landmarks (occlusion counts as uncertain, not as "no hand").
 */
export class PhoneAlertGate {
  private readonly histories = new Map<number, History>()
  private lastAlertAt = 0

  /**
   * @param evidence every live track this frame, from PhoneVerifier.update
   * @param timestampMs frame timestamp (the window's clock)
   * @param now Date.now() (the debounce's clock)
   */
  update(evidence: TrackEvidence[], timestampMs: number, now: number): PhoneGateResult {
    const live = new Set(evidence.map(e => e.trackId))
    for (const id of this.histories.keys()) if (!live.has(id)) this.histories.delete(id)

    const verdicts = new Map<number, TrackVerdict>()
    let held: TrackEvidence | null = null
    let episodeTrack: TrackEvidence | null = null
    let pausesOtherChecks = false

    for (const track of evidence) {
      let history = this.histories.get(track.trackId)
      if (!history) {
        history = { observations: [], verified: false }
        this.histories.set(track.trackId, history)
      }
      if (track.observed) history.observations.push({ t: timestampMs, interaction: track.interaction })
      history.observations = history.observations.filter(o => timestampMs - o.t <= PHONE_VERIFY_WINDOW_MS)

      const verdict = judge(track, history)
      verdicts.set(track.trackId, verdict)

      if (verdict.state === 'LIKELY_PHONE_HELD' && (!held || track.score > held.score)) held = track
      const holdsEpisode = track.observed &&
        (verdict.state === 'LIKELY_PHONE_HELD' || (verdict.verified && verdict.state !== 'BACKGROUND_OBJECT'))
      if (holdsEpisode && (!episodeTrack || track.score > episodeTrack.score)) episodeTrack = track
      if (holdsEpisode || (track.observed && track.interaction === 'held')) pausesOtherChecks = true
    }

    let action: PhoneGateResult['action'] = 'none'
    if (held && now - this.lastAlertAt >= PHONE_DEBOUNCE_MS) {
      this.lastAlertAt = now
      action = 'alert'
    } else if (episodeTrack) {
      action = 'ongoing'
    }

    const summary = [...verdicts.values()].sort(
      (a, b) => STATE_PRIORITY.indexOf(a.state) - STATE_PRIORITY.indexOf(b.state),
    )[0]
    return {
      action,
      score: (held ?? episodeTrack)?.score ?? 0,
      holdsEpisode: episodeTrack !== null,
      pausesOtherChecks,
      state: summary?.state ?? 'NOT_DETECTED',
      reason: summary ? `#${summary.trackId} ${summary.reason}` : 'no phone candidate',
      verdicts,
    }
  }

  /** Forgets all evidence (tab switch). The debounce is kept. */
  resetHistory(): void {
    this.histories.clear()
  }
}

function judge(track: TrackEvidence, history: History): TrackVerdict {
  const obs = history.observations
  const n = obs.length
  const count = (kind: HandInteraction) => obs.filter(o => o.interaction === kind).length
  const held = count('held')
  const away = count('away')
  const unknown = count('unknown')
  const heldTimes = obs.filter(o => o.interaction === 'held').map(o => o.t)
  const spanMs = heldTimes.length > 1 ? Math.round(heldTimes[heldTimes.length - 1] - heldTimes[0]) : 0
  // Ratio over the frames that say anything about the hands.
  const known = n - unknown
  const heldRatio = known > 0 ? held / known : 0
  const pct = (k: number, of = n) => `${k}/${of} (${Math.round((k / Math.max(of, 1)) * 100)}%)`
  const enoughHeld = held >= PHONE_VERIFY_MIN_HELD && spanMs >= PHONE_VERIFY_MIN_SPAN_MS

  let state: PhoneVerificationState
  let reason: string
  if (!track.observed) {
    state = 'NOT_DETECTED'
    reason = track.reason
  } else if (enoughHeld && heldRatio >= PHONE_VERIFY_HELD_RATIO) {
    state = 'LIKELY_PHONE_HELD'
    reason = `ACCEPTED: held ${pct(held, known)} over ${spanMs}ms; ${track.reason}`
  } else if (n >= PHONE_VERIFY_MIN_OBSERVATIONS && away / n >= PHONE_BACKGROUND_RATIO) {
    state = 'BACKGROUND_OBJECT'
    reason = `REJECTED: hands visible but away ${pct(away)}`
  } else if (n > 0 && unknown / n >= PHONE_UNCERTAIN_RATIO) {
    state = 'UNCERTAIN'
    reason = `UNCERTAIN: no usable hand landmarks ${pct(unknown)}; ${track.reason}`
  } else if (!enoughHeld) {
    state = 'PHONE_PRESENT'
    reason = `COLLECTING: held ${held}/${PHONE_VERIFY_MIN_HELD}, ${spanMs}/${PHONE_VERIFY_MIN_SPAN_MS}ms; ${track.reason}`
  } else {
    state = 'PHONE_PRESENT'
    reason = `NOT HELD: held ${pct(held, known)} < ${Math.round(PHONE_VERIFY_HELD_RATIO * 100)}%; ${track.reason}`
  }

  if (state === 'LIKELY_PHONE_HELD') history.verified = true
  if (state === 'BACKGROUND_OBJECT') history.verified = false

  return { trackId: track.trackId, state, reason, observations: n, held, known, spanMs, heldRatio, verified: history.verified }
}
