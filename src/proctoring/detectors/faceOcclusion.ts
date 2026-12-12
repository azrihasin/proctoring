import type { NormalizedLandmark } from '@mediapipe/tasks-vision'
import {
  FACE_OCCLUSION_ANCHOR_MAX_AGE_MS,
  FACE_OCCLUSION_BOX_EXPANSION,
  FACE_OCCLUSION_GRACE_MS,
  FACE_OCCLUSION_MAX_MS,
  FACE_OCCLUSION_MIN_LANDMARKS,
} from '@/constants/thresholds'
import { expandBox, type Box, type HandFrame, type Point } from '@/proctoring/detectors/phoneVerifier'

/**
 * Tells a face hidden behind the candidate's own hand (rubbing the eyes, face
 * in the hands) apart from a face that left the frame, so the first is not
 * reported as face_not_visible.
 *
 * Neither face model finds a face covered by a hand. When the face goes missing
 * and a hand sits where the face was last seen, the face counts as covered, not
 * gone. Pixels of the raw video frame, like phoneVerifier.
 */

export type FaceOcclusionReading = {
  occluded: boolean
  /** Last seen face box, expanded: the area a hand has to cover. Null with no recent face. */
  area: Box | null
  /** Landmarks of the best hand inside the area this frame. */
  landmarksInside: number
  reason: string
}

// MediaPipe hand landmark indices.
const PALM = [0, 5, 9, 13, 17]

export class FaceOcclusionTracker {
  private faceBox: Box | null = null
  /** Last frame the face was visible or covered: keeps the face box current. */
  private anchorAt = -Infinity
  /** Last frame a hand was seen over the face. */
  private handOverFaceAt = -Infinity
  /** Start of the current covered stretch. */
  private occludedSince: number | null = null

  reset(): void {
    this.faceBox = null
    this.anchorAt = -Infinity
    this.handOverFaceAt = -Infinity
    this.occludedSince = null
  }

  /** The face is visible this frame. */
  noteFace(box: Box | null, now: number): void {
    if (box) this.faceBox = box
    this.anchorAt = now
    this.handOverFaceAt = -Infinity
    this.occludedSince = null
  }

  /** The face is missing this frame. */
  update(hands: HandFrame, now: number): FaceOcclusionReading {
    const area = this.faceBox && now - this.anchorAt <= FACE_OCCLUSION_ANCHOR_MAX_AGE_MS
      ? expandBox(this.faceBox, FACE_OCCLUSION_BOX_EXPANSION)
      : null
    if (!area) return this.notOccluded(null, 0, 'no recent face position')

    let best = 0
    let palmInside = false
    for (const hand of hands.hands) {
      const inside = hand.points.filter(p => contains(area, p)).length
      best = Math.max(best, inside)
      if (contains(area, mean(PALM.map(i => hand.points[i])))) palmInside = true
    }
    const handOverFace = palmInside || best >= FACE_OCCLUSION_MIN_LANDMARKS

    if (handOverFace) {
      this.handOverFaceAt = now
    } else if (now - this.handOverFaceAt > FACE_OCCLUSION_GRACE_MS) {
      // The hand landmarker can miss a fast-moving hand or one very close to
      // the camera for a frame or two, hence the grace.
      return this.notOccluded(area, best, hands.ran ? 'no hand over the face' : 'hand landmarker did not run')
    }

    this.occludedSince ??= now
    const coveredMs = now - this.occludedSince
    if (coveredMs > FACE_OCCLUSION_MAX_MS) {
      // A hand held over the face (or the camera) this long is reported again.
      return this.notOccluded(area, best, `covered ${Math.round(coveredMs / 1000)}s, over the limit`)
    }

    this.anchorAt = now
    return {
      occluded: true,
      area,
      landmarksInside: best,
      reason: handOverFace
        ? `hand over face (${palmInside ? 'palm, ' : ''}${best} landmarks)`
        : `hand lost ${Math.round(now - this.handOverFaceAt)}ms ago (grace)`,
    }
  }

  private notOccluded(area: Box | null, landmarksInside: number, reason: string): FaceOcclusionReading {
    // occludedSince is kept: only a visible face ends the covered stretch, so
    // the limit cannot be reset by briefly moving the hand away.
    return { occluded: false, area, landmarksInside, reason }
  }
}

/** Box around face landmarks (normalized 0..1) in frame pixels. */
export function landmarksBox(landmarks: NormalizedLandmark[], width: number, height: number): Box | null {
  if (landmarks.length === 0) return null
  let minX = Infinity
  let minY = Infinity
  let maxX = -Infinity
  let maxY = -Infinity
  for (const l of landmarks) {
    minX = Math.min(minX, l.x)
    minY = Math.min(minY, l.y)
    maxX = Math.max(maxX, l.x)
    maxY = Math.max(maxY, l.y)
  }
  return { x: minX * width, y: minY * height, width: (maxX - minX) * width, height: (maxY - minY) * height }
}

function contains(box: Box, p: Point): boolean {
  return p.x >= box.x && p.x <= box.x + box.width && p.y >= box.y && p.y <= box.y + box.height
}

function mean(points: Point[]): Point {
  const sum = points.reduce((acc, p) => ({ x: acc.x + p.x, y: acc.y + p.y }), { x: 0, y: 0 })
  return { x: sum.x / points.length, y: sum.y / points.length }
}
