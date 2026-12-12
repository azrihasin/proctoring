import type { ObjectDetector } from '@mediapipe/tasks-vision'
import { OBJECT_DETECTOR_INPUT_SIZE } from '@/constants/models'
import {
  PHONE_CANDIDATE_MERGE_IOU,
  PHONE_FOLLOW_MIN_SIDE,
  PHONE_FOLLOW_SPAN,
  PHONE_HAND_ZOOM_HAND_SPAN,
  PHONE_HAND_ZOOM_IDLE_INTERVAL_MS,
  PHONE_HAND_ZOOM_MERGE_GROWTH,
  PHONE_HAND_ZOOM_MIN_SIDE,
  PHONE_SQUARE_SPLIT_MIN_ASPECT,
} from '@/constants/thresholds'
import { findPhone } from '@/proctoring/detectors/phone'
import { iou, type Box, type Hand, type PhoneCandidate } from '@/proctoring/detectors/phoneVerifier'

type Size = { width: number; height: number }

export type ScanRegion = { kind: 'search' | 'follow' | 'hand'; box: Box }

/**
 * Chooses which parts of the frame the object detector looks at, and returns
 * the phones found in frame pixels.
 *
 * EfficientDet-Lite2 squashes its input to a 448px square. A whole 16:9 webcam
 * frame gets 1.8x narrower, so a held phone ends up small and distorted, and
 * one that is tilted, edge-on or seen from the back is often missed. Square
 * crops are not distorted and show the phone larger:
 * - search: the left and the right square of the frame, one per frame in turns
 *   (together they cover all of it, for the cost of one whole-frame pass)
 * - follow: around the phone seen last, so the second look that confirms it
 *   comes on the next frame
 * - hand: around each hand (scanHands)
 *
 * Every candidate goes through the same PhoneVerifier / PhoneAlertGate, so it
 * fires only when held.
 */
export class PhoneScanner {
  private canvas: HTMLCanvasElement | null = null
  private lastHandScanAt = -Infinity
  private searchTurn = 0
  private runsThisFrame = 0
  /** Squares scanned on the last frame, for the debug overlay. */
  regions: ScanRegion[] = []

  /**
   * Search square plus, with a phone seen recently, the follow square.
   * Call first on every frame.
   *
   * @param lastPhone box of the most recently seen phone track, or null
   */
  scanFrame(
    detector: ObjectDetector,
    frame: CanvasImageSource,
    size: Size,
    lastPhone: Box | null,
    timestampMs: number,
    threshold: number,
  ): PhoneCandidate[] {
    this.runsThisFrame = 0
    this.regions = [{ kind: 'search', box: this.nextSearchSquare(size) }]
    if (lastPhone) this.regions.push({ kind: 'follow', box: followSquare(lastPhone, size) })
    return mergeCandidates(
      this.regions.flatMap(region => this.detect(detector, frame, region, timestampMs, threshold)),
    )
  }

  /**
   * Whether to scan the hands this frame: every frame while a phone is detected
   * or tracked, otherwise every PHONE_HAND_ZOOM_IDLE_INTERVAL_MS.
   */
  handScanDue(timestampMs: number, phoneActive: boolean): boolean {
    return phoneActive || timestampMs - this.lastHandScanAt >= PHONE_HAND_ZOOM_IDLE_INTERVAL_MS
  }

  /**
   * A square around each hand, except hands already inside the follow square.
   * Resets the idle timer even with no hands, so the Hand Landmarker keeps its
   * idle rate.
   */
  scanHands(
    detector: ObjectDetector,
    frame: CanvasImageSource,
    hands: Hand[],
    size: Size,
    timestampMs: number,
    threshold: number,
  ): PhoneCandidate[] {
    this.lastHandScanAt = timestampMs
    const follow = this.regions.find(r => r.kind === 'follow')?.box
    const regions = handSquares(hands, size)
      .filter(box => !follow || !containsCenter(follow, box))
      .map((box): ScanRegion => ({ kind: 'hand', box }))
    this.regions.push(...regions)
    return regions.flatMap(region => this.detect(detector, frame, region, timestampMs, threshold))
  }

  reset(): void {
    this.lastHandScanAt = -Infinity
    this.regions = []
  }

  private nextSearchSquare({ width, height }: Size): Box {
    if (width / height < PHONE_SQUARE_SPLIT_MIN_ASPECT) return { x: 0, y: 0, width, height }
    this.searchTurn = 1 - this.searchTurn
    return { x: this.searchTurn * (width - height), y: 0, width: height, height }
  }

  private detect(
    detector: ObjectDetector,
    frame: CanvasImageSource,
    { kind, box: region }: ScanRegion,
    timestampMs: number,
    threshold: number,
  ): PhoneCandidate[] {
    const input = OBJECT_DETECTOR_INPUT_SIZE
    if (!this.canvas) {
      this.canvas = document.createElement('canvas')
      this.canvas.width = input
      this.canvas.height = input
    }
    const ctx = this.canvas.getContext('2d')
    if (!ctx) return []
    ctx.drawImage(frame, region.x, region.y, region.width, region.height, 0, 0, input, input)

    let result
    try {
      // VIDEO mode needs strictly increasing timestamps, so each run in a frame
      // gets a few microseconds more; the next frame is ~100ms later.
      result = detector.detectForVideo(this.canvas, timestampMs + 0.01 * this.runsThisFrame++)
    } catch (error) {
      console.error(`Error during phone detection (${kind}):`, error)
      return []
    }

    const sx = region.width / input
    const sy = region.height / input
    return findPhone(result.detections ?? [], timestampMs, threshold).map(candidate => ({
      ...candidate,
      label: `${candidate.label} (${kind})`,
      box: {
        x: region.x + candidate.box.x * sx,
        y: region.y + candidate.box.y * sy,
        width: candidate.box.width * sx,
        height: candidate.box.height * sy,
      },
    }))
  }
}

/** PHONE_FOLLOW_SPAN times the phone's longer side, kept inside the frame. */
function followSquare(phone: Box, size: Size): Box {
  const side = Math.max(
    Math.max(phone.width, phone.height) * PHONE_FOLLOW_SPAN,
    Math.min(size.width, size.height) * PHONE_FOLLOW_MIN_SIDE,
  )
  return square(phone.x + phone.width / 2, phone.y + phone.height / 2, side, size)
}

/**
 * One square per hand, centred on the hand's landmarks, PHONE_HAND_ZOOM_HAND_SPAN
 * times their extent (at least PHONE_HAND_ZOOM_MIN_SIDE of the frame's shorter
 * side), kept inside the frame. Two hands holding one phone usually give
 * overlapping squares; those become one square when it is not much larger.
 */
function handSquares(hands: Hand[], size: Size): Box[] {
  const shorter = Math.min(size.width, size.height)
  const squares = hands.map(hand => {
    const xs = hand.points.map(p => p.x)
    const ys = hand.points.map(p => p.y)
    const minX = Math.min(...xs)
    const maxX = Math.max(...xs)
    const minY = Math.min(...ys)
    const maxY = Math.max(...ys)
    const extent = Math.max(maxX - minX, maxY - minY)
    const side = Math.max(extent * PHONE_HAND_ZOOM_HAND_SPAN, shorter * PHONE_HAND_ZOOM_MIN_SIDE)
    return square((minX + maxX) / 2, (minY + maxY) / 2, side, size)
  })

  if (squares.length === 2) {
    const [a, b] = squares
    const minX = Math.min(a.x, b.x)
    const minY = Math.min(a.y, b.y)
    const side = Math.max(Math.max(a.x + a.width, b.x + b.width) - minX, Math.max(a.y + a.height, b.y + b.height) - minY)
    if (side <= Math.max(a.width, b.width) * PHONE_HAND_ZOOM_MERGE_GROWTH) {
      return [square(minX + side / 2, minY + side / 2, side, size)]
    }
  }
  return squares
}

function square(cx: number, cy: number, side: number, { width, height }: Size): Box {
  const s = Math.min(side, width, height)
  return {
    x: Math.max(0, Math.min(width - s, cx - s / 2)),
    y: Math.max(0, Math.min(height - s, cy - s / 2)),
    width: s,
    height: s,
  }
}

function containsCenter(outer: Box, inner: Box): boolean {
  const cx = inner.x + inner.width / 2
  const cy = inner.y + inner.height / 2
  return cx >= outer.x && cx <= outer.x + outer.width && cy >= outer.y && cy <= outer.y + outer.height
}

/**
 * Drops duplicates: of two boxes on the same object (IoU >=
 * PHONE_CANDIDATE_MERGE_IOU) the higher score is kept.
 */
export function mergeCandidates(candidates: PhoneCandidate[]): PhoneCandidate[] {
  const merged: PhoneCandidate[] = []
  for (const candidate of [...candidates].sort((a, b) => b.score - a.score)) {
    if (!merged.some(kept => iou(kept.box, candidate.box) >= PHONE_CANDIDATE_MERGE_IOU)) merged.push(candidate)
  }
  return merged
}
