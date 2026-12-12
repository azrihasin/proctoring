import type { HandLandmarkerResult, NormalizedLandmark } from '@mediapipe/tasks-vision'
import { HAND_LANDMARKER_NUM_HANDS } from '@/constants/models'
import {
  PHONE_BOX_EXPANSION,
  PHONE_DECOUPLED_HAND_PATH,
  PHONE_HAND_NEAR_DISTANCE,
  PHONE_HAND_TOUCH_DISTANCE,
  PHONE_HELD_MIN_LANDMARKS,
  PHONE_MOTION_CORRELATION_MIN,
  PHONE_MOTION_MIN_PATH,
  PHONE_MOTION_WINDOW_MS,
  PHONE_PALM_MIN_LANDMARKS,
  PHONE_RELATIVE_STABILITY_MAX,
  PHONE_TRACK_CENTER_MAX,
  PHONE_TRACK_IOU_MIN,
  PHONE_TRACK_MAX_MISSING_MS,
} from '@/constants/thresholds'

/**
 * Phone verification, step 1 of 2: cross-checks each phone candidate from the
 * object detector against the hand landmarks of the same frame and keeps one id
 * per object across frames. Step 2, the time window, is PhoneAlertGate in
 * phone.ts.
 *
 * Coordinate convention: everything is in pixels of the raw video frame, the
 * image both models received (same frame, same timestamp, no rotation, never
 * mirrored). Object boxes come in those pixels; hand landmarks come normalized
 * to it and are scaled by the same frame size.
 */

export type Point = { x: number; y: number }

/** Pixel box: top-left corner plus size. */
export type Box = { x: number; y: number; width: number; height: number }

/** A detection that passed the phone label and score check. */
export type PhoneCandidate = {
  box: Box
  score: number
  label: string
  /** performance.now() timestamp of the frame it was detected in. */
  timestampMs: number
}

export type Hand = {
  /** The 21 landmarks in frame pixels. */
  points: Point[]
  /** The same landmarks as the model returned them (0..1), for DrawingUtils. */
  normalized: NormalizedLandmark[]
  /** Wrist to middle-finger knuckle in pixels: the unit for distances. */
  scale: number
  /** The candidate's own hand (the model's label is swapped, see toHandFrame). */
  side: 'Left' | 'Right'
  sideScore: number
}

export type HandFrame = {
  /** False when the landmarker did not run this frame or threw. */
  ran: boolean
  hands: Hand[]
}

/**
 * Contact between the hands and one object on one frame.
 * - held: hand landmarks on the object in a holding pattern
 * - near: a hand close to it, not touching it
 * - away: every hand the model can report is visible and none is close
 * - unknown: hand landmarks missing or partial, or a hand touching it without a
 *   clear grip, so nothing can be concluded
 */
export type HandInteraction = 'held' | 'near' | 'away' | 'unknown'

export type MotionReading = {
  /** Cosine of the hand and object displacements; null unless both moved. */
  correlation: number | null
  /** Spread of the hand-to-object offset in hand scales; null with too few samples. */
  stability: number | null
  /** They move together with a steady offset. */
  together: boolean
  /** The hand moved while the object stayed put. */
  decoupled: boolean
}

/** One tracked object on the current frame, for PhoneAlertGate and the debug overlay. */
export type TrackEvidence = {
  trackId: number
  /** Detected this frame. Only these frames add an observation to the gate. */
  observed: boolean
  box: Box
  expandedBox: Box
  score: number
  label: string
  lastSeenMs: number
  interaction: HandInteraction
  reason: string
  /** Distance from the nearest hand to the box in hand scales (0 = touching), null with no hand. */
  proximity: number | null
  /** Landmarks of the closest hand inside the expanded box. */
  nearbyLandmarks: number
  hand: Hand['side'] | null
  motion: MotionReading
}

// Hand landmark indices (MediaPipe hand model).
const WRIST = 0
const THUMB_TIP = 4
const MIDDLE_MCP = 9
const FINGERTIPS = [4, 8, 12, 16, 20]
const PALM = [0, 5, 9, 13, 17]

type MotionSample = {
  t: number
  /** Object centre, divided by the frame diagonal. */
  object: Point
  /** Palm centre of the associated hand, divided by the frame diagonal. */
  hand: Point | null
  side: Hand['side'] | null
  /** Hand scale divided by the frame diagonal. */
  handScale: number
}

type Track = {
  id: number
  box: Box
  score: number
  label: string
  lastSeenMs: number
  motion: MotionSample[]
}

type Contact = {
  interaction: Exclude<HandInteraction, 'unknown'>
  reason: string
  proximity: number
  nearby: number
  palm: Point
  hand: Hand
}

const NO_MOTION: MotionReading = { correlation: null, stability: null, together: false, decoupled: false }

/**
 * MediaPipe reports handedness as if the image were mirrored (a selfie view).
 * Both models get the raw, unmirrored camera frame, so its label is the
 * candidate's other hand.
 */
export function toHandFrame(result: HandLandmarkerResult | null, width: number, height: number): HandFrame {
  if (!result) return { ran: false, hands: [] }
  const hands: Hand[] = []
  result.landmarks.forEach((landmarks, i) => {
    if (landmarks.length < 21) return
    const points = landmarks.map(l => ({ x: l.x * width, y: l.y * height }))
    const category = result.handedness?.[i]?.[0]
    const modelSide = category?.categoryName === 'Left' ? 'Left' : 'Right'
    hands.push({
      points,
      normalized: landmarks,
      scale: Math.max(distance(points[WRIST], points[MIDDLE_MCP]), Math.hypot(width, height) * 0.02),
      side: modelSide === 'Left' ? 'Right' : 'Left',
      sideScore: category?.score ?? 0,
    })
  })
  return { ran: true, hands }
}

export function expandBox(box: Box, margin = PHONE_BOX_EXPANSION): Box {
  const dx = box.width * margin
  const dy = box.height * margin
  return { x: box.x - dx, y: box.y - dy, width: box.width + 2 * dx, height: box.height + 2 * dy }
}

export class PhoneVerifier {
  private tracks: Track[] = []
  private nextId = 1

  /** A track is alive (keeps the hand landmarker running during short dropouts). */
  hasTracks(): boolean {
    return this.tracks.length > 0
  }

  /** Box of the most recently seen track, to look there again on the next frame. */
  latestBox(): Box | null {
    let latest: Track | null = null
    for (const track of this.tracks) {
      if (!latest || track.lastSeenMs > latest.lastSeenMs ||
        (track.lastSeenMs === latest.lastSeenMs && track.score > latest.score)) latest = track
    }
    return latest?.box ?? null
  }

  reset(): void {
    this.tracks = []
  }

  /**
   * @param candidates this frame's phone candidates
   * @param hands this frame's hand landmarks (same frame and timestamp)
   */
  update(
    candidates: PhoneCandidate[],
    hands: HandFrame,
    frame: { width: number; height: number },
    timestampMs: number,
  ): TrackEvidence[] {
    const diag = Math.hypot(frame.width, frame.height) || 1
    const observedIds = this.assign(candidates, timestampMs)
    this.tracks = this.tracks.filter(t => timestampMs - t.lastSeenMs <= PHONE_TRACK_MAX_MISSING_MS)

    return this.tracks.map(track => {
      const expandedBox = expandBox(track.box)
      const base = {
        trackId: track.id,
        box: track.box,
        expandedBox,
        score: track.score,
        label: track.label,
        lastSeenMs: track.lastSeenMs,
      }
      if (!observedIds.has(track.id)) {
        return {
          ...base,
          observed: false,
          interaction: 'unknown',
          reason: `not detected for ${Math.round(timestampMs - track.lastSeenMs)}ms`,
          proximity: null,
          nearbyLandmarks: 0,
          hand: null,
          motion: NO_MOTION,
        }
      }

      const contact = closestContact(track.box, expandedBox, hands.hands)
      track.motion.push({
        t: timestampMs,
        object: { x: (track.box.x + track.box.width / 2) / diag, y: (track.box.y + track.box.height / 2) / diag },
        hand: contact ? { x: contact.palm.x / diag, y: contact.palm.y / diag } : null,
        side: contact?.hand.side ?? null,
        handScale: contact ? contact.hand.scale / diag : 0,
      })
      track.motion = track.motion.filter(s => timestampMs - s.t <= PHONE_MOTION_WINDOW_MS)
      const motion = readMotion(track.motion)

      let interaction: HandInteraction
      let reason: string
      if (!hands.ran) {
        interaction = 'unknown'
        reason = 'hand landmarker did not run'
      } else if (!contact) {
        interaction = 'unknown'
        reason = 'no hands visible'
      } else if (contact.interaction === 'away' && hands.hands.length < HAND_LANDMARKER_NUM_HANDS) {
        // The hand that is not visible could be the one holding it.
        interaction = 'unknown'
        reason = `${hands.hands.length} hand away (${contact.proximity.toFixed(1)}), other not visible`
      } else {
        interaction = contact.interaction
        reason = contact.reason
      }

      // Movement adjusts the evidence but is never required: a phone held
      // still is judged on contact alone.
      if (interaction === 'near' && motion.together) {
        interaction = 'held'
        reason = `moves with hand (corr ${motion.correlation?.toFixed(2)})`
      } else if (interaction === 'held' && motion.decoupled) {
        interaction = 'near'
        reason = 'hand moves, object static'
      } else if (interaction === 'near' && contact && contact.proximity <= PHONE_HAND_TOUCH_DISTANCE) {
        interaction = 'unknown'
        reason = `hand touching object (${contact.proximity.toFixed(2)}), grip unclear`
      }

      return {
        ...base,
        observed: true,
        interaction,
        reason,
        proximity: contact?.proximity ?? null,
        nearbyLandmarks: contact?.nearby ?? 0,
        hand: contact?.hand.side ?? null,
        motion,
      }
    })
  }

  /** Matches candidates to tracks (greedy, lowest cost first). Returns the ids seen this frame. */
  private assign(candidates: PhoneCandidate[], timestampMs: number): Set<number> {
    const pairs: Array<{ track: Track; candidate: PhoneCandidate; cost: number }> = []
    for (const track of this.tracks) {
      for (const candidate of candidates) {
        const overlap = iou(track.box, candidate.box)
        const shift = distance(center(track.box), center(candidate.box)) /
          Math.max(diagonal(track.box), diagonal(candidate.box), 1)
        if (overlap >= PHONE_TRACK_IOU_MIN || shift <= PHONE_TRACK_CENTER_MAX) {
          pairs.push({ track, candidate, cost: (1 - overlap) + shift })
        }
      }
    }
    pairs.sort((a, b) => a.cost - b.cost)

    const seen = new Set<number>()
    const used = new Set<PhoneCandidate>()
    for (const { track, candidate } of pairs) {
      if (seen.has(track.id) || used.has(candidate)) continue
      this.refresh(track, candidate, timestampMs)
      seen.add(track.id)
      used.add(candidate)
    }
    for (const candidate of candidates) {
      if (used.has(candidate)) continue
      const track: Track = { id: this.nextId++, box: candidate.box, score: 0, label: '', lastSeenMs: 0, motion: [] }
      this.refresh(track, candidate, timestampMs)
      this.tracks.push(track)
      seen.add(track.id)
    }
    return seen
  }

  private refresh(track: Track, candidate: PhoneCandidate, timestampMs: number): void {
    track.box = candidate.box
    track.score = candidate.score
    track.label = candidate.label
    track.lastSeenMs = timestampMs
  }
}

/** The hand with the strongest contact (held > near > away, then closest). */
function closestContact(box: Box, expanded: Box, hands: Hand[]): Contact | null {
  const rank = { held: 0, near: 1, away: 2 }
  let best: Contact | null = null
  for (const hand of hands) {
    const contact = measureContact(box, expanded, hand)
    if (!best ||
      rank[contact.interaction] < rank[best.interaction] ||
      (rank[contact.interaction] === rank[best.interaction] && contact.proximity < best.proximity)) {
      best = contact
    }
  }
  return best
}

/** Contact between one hand and one object box, from the landmark layout alone. */
export function measureContact(box: Box, expanded: Box, hand: Hand): Contact {
  const { points, scale } = hand
  const palm = mean(PALM.map(i => points[i]))
  const nearby = points.filter(p => contains(expanded, p)).length
  const tipsInside = FINGERTIPS.filter(i => contains(expanded, points[i])).length
  const thumbInside = contains(expanded, points[THUMB_TIP])
  const palmInside = contains(expanded, palm)
  const proximity = Math.min(...[...points, palm].map(p => distanceToBox(p, box))) / scale
  const base = { proximity, nearby, palm, hand }

  if (thumbInside && tipsInside >= 2) {
    return { ...base, interaction: 'held', reason: 'thumb-finger grip on object' }
  }
  if (nearby >= PHONE_HELD_MIN_LANDMARKS && tipsInside >= 1) {
    return { ...base, interaction: 'held', reason: `${nearby} landmarks incl. fingertip on object` }
  }
  if (palmInside && nearby >= PHONE_PALM_MIN_LANDMARKS) {
    return { ...base, interaction: 'held', reason: `palm on object (${nearby} landmarks)` }
  }
  if (nearby > 0 || proximity <= PHONE_HAND_NEAR_DISTANCE) {
    return { ...base, interaction: 'near', reason: `hand near object (${proximity.toFixed(2)}), not holding` }
  }
  return { ...base, interaction: 'away', reason: `hands away from object (${proximity.toFixed(1)})` }
}

/**
 * Hand vs object movement over the motion window, from consecutive samples that
 * have the same hand.
 */
export function readMotion(samples: MotionSample[]): MotionReading {
  let dot = 0
  let objectSq = 0
  let handSq = 0
  let objectPath = 0
  let handPath = 0
  for (let i = 1; i < samples.length; i++) {
    const a = samples[i - 1]
    const b = samples[i]
    if (!a.hand || !b.hand || a.side !== b.side) continue
    const ox = b.object.x - a.object.x
    const oy = b.object.y - a.object.y
    const hx = b.hand.x - a.hand.x
    const hy = b.hand.y - a.hand.y
    dot += ox * hx + oy * hy
    objectSq += ox * ox + oy * oy
    handSq += hx * hx + hy * hy
    objectPath += Math.hypot(ox, oy)
    handPath += Math.hypot(hx, hy)
  }

  const correlation = objectPath >= PHONE_MOTION_MIN_PATH && handPath >= PHONE_MOTION_MIN_PATH
    ? dot / Math.sqrt(objectSq * handSq)
    : null

  // Offset of the object from the palm, in hand scales, for the latest hand.
  const last = samples[samples.length - 1]
  const offsets = samples
    .filter(s => s.hand && s.side === last?.side && s.handScale > 0)
    .map(s => ({ x: (s.object.x - s.hand!.x) / s.handScale, y: (s.object.y - s.hand!.y) / s.handScale }))
  let stability: number | null = null
  if (offsets.length >= 3) {
    const m = mean(offsets)
    stability = Math.sqrt(offsets.reduce((sum, o) => sum + (o.x - m.x) ** 2 + (o.y - m.y) ** 2, 0) / offsets.length)
  }

  return {
    correlation,
    stability,
    together: correlation !== null && correlation >= PHONE_MOTION_CORRELATION_MIN &&
      stability !== null && stability <= PHONE_RELATIVE_STABILITY_MAX,
    decoupled: handPath >= PHONE_DECOUPLED_HAND_PATH && objectPath < PHONE_MOTION_MIN_PATH,
  }
}

// --- geometry ----------------------------------------------------------------

function center(box: Box): Point {
  return { x: box.x + box.width / 2, y: box.y + box.height / 2 }
}

function diagonal(box: Box): number {
  return Math.hypot(box.width, box.height)
}

function distance(a: Point, b: Point): number {
  return Math.hypot(a.x - b.x, a.y - b.y)
}

function mean(points: Point[]): Point {
  const sum = points.reduce((acc, p) => ({ x: acc.x + p.x, y: acc.y + p.y }), { x: 0, y: 0 })
  return { x: sum.x / points.length, y: sum.y / points.length }
}

function contains(box: Box, p: Point): boolean {
  return p.x >= box.x && p.x <= box.x + box.width && p.y >= box.y && p.y <= box.y + box.height
}

/** 0 inside the box. */
function distanceToBox(p: Point, box: Box): number {
  const dx = Math.max(box.x - p.x, 0, p.x - (box.x + box.width))
  const dy = Math.max(box.y - p.y, 0, p.y - (box.y + box.height))
  return Math.hypot(dx, dy)
}

export function iou(a: Box, b: Box): number {
  const x1 = Math.max(a.x, b.x)
  const y1 = Math.max(a.y, b.y)
  const x2 = Math.min(a.x + a.width, b.x + b.width)
  const y2 = Math.min(a.y + a.height, b.y + b.height)
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1)
  const union = a.width * a.height + b.width * b.height - inter
  return union > 0 ? inter / union : 0
}
