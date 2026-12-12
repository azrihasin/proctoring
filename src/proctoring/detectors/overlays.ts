import { DrawingUtils, FaceLandmarker, HandLandmarker, type Detection } from '@mediapipe/tasks-vision'
import {
  EYES_HEAD_PITCH_DOWN_LIMIT_DEG,
  EYES_HEAD_PITCH_UP_LIMIT_DEG,
  EYES_HEAD_YAW_LIMIT_DEG,
  HEAD_TURN_CALIBRATION_SAMPLES,
  HEAD_TURN_HOLD_MS,
  HEAD_TURN_YAW_LIMIT_DEG,
} from '@/constants/thresholds'
import type { EyesHud } from '@/proctoring/detectors/eyesOffScreen'
import type { FaceOcclusionReading } from '@/proctoring/detectors/faceOcclusion'
import { WEBCAM_MIRRORED } from '@/constants/ui'
import type { HeadTurnReading } from '@/proctoring/detectors/headTurn'
import type { PhoneGateResult, PhoneVerificationState } from '@/proctoring/detectors/phone'
import type { Box, HandFrame, PhoneCandidate, TrackEvidence } from '@/proctoring/detectors/phoneVerifier'

// Debug drawings on the webcam canvas (?debug=true overlay menu). They never
// affect detection.
//
// Shapes are drawn in raw-frame pixels. The canvas has the video's intrinsic
// size and the same object-fit and mirroring as the video (WebcamPanel), so the
// browser scales and flips both alike. Text goes through fillLabel, which
// flips it back when mirrored so it stays readable.

const HUD_WIDTH = 250

/** fillText that stays readable on a mirrored canvas. */
function fillLabel(ctx: CanvasRenderingContext2D, text: string, x: number, y: number): void {
  if (!WEBCAM_MIRRORED) {
    ctx.fillText(text, x, y)
    return
  }
  const width = ctx.measureText(text).width
  ctx.save()
  ctx.translate(x + width / 2, 0)
  ctx.scale(-1, 1)
  ctx.fillText(text, -width / 2, y)
  ctx.restore()
}

export function drawFaceBoxes(ctx: CanvasRenderingContext2D, detections: Detection[]): void {
  const boxColor = detections.length > 1 ? '#ff0000' : '#00ff00'
  detections.forEach((detection, index) => {
    const bbox = detection.boundingBox
    if (!bbox) return
    const { originX: x, originY: y, width, height } = bbox

    ctx.strokeStyle = boxColor
    ctx.lineWidth = 3
    ctx.strokeRect(x, y, width, height)

    ctx.fillStyle = boxColor
    ctx.fillRect(x, y - 25, 180, 25)

    ctx.fillStyle = '#ffffff'
    ctx.font = '16px Arial'
    const confidence = detection.categories?.[0] ? (detection.categories[0].score * 100).toFixed(1) : '0.0'
    fillLabel(ctx, `Face ${index + 1} (${confidence}%)`, x + 5, y - 8)
  })
}

export function drawFaceCountBanner(ctx: CanvasRenderingContext2D, faceCount: number): void {
  if (faceCount < 1) return
  const multiple = faceCount > 1
  ctx.fillStyle = multiple ? '#ff0000' : '#00ff00'
  ctx.fillRect(10, 10, multiple ? 220 : 200, 40)
  ctx.fillStyle = '#ffffff'
  ctx.font = 'bold 18px Arial'
  fillLabel(ctx, multiple ? `Multiple Faces: ${faceCount}` : 'Face Detected', 15, 35)
}

/** While the face is missing: the area a hand must cover (last seen face, dashed) and the verdict. */
export function drawFaceOcclusion(ctx: CanvasRenderingContext2D, reading: FaceOcclusionReading): void {
  const color = reading.occluded ? '#00b0ff' : '#ff0000'
  const { area } = reading
  if (area) {
    ctx.strokeStyle = color
    ctx.lineWidth = 3
    ctx.setLineDash([10, 6])
    ctx.strokeRect(area.x, area.y, area.width, area.height)
    ctx.setLineDash([])
  }
  ctx.fillStyle = color
  ctx.fillRect(10, 10, 320, 46)
  ctx.fillStyle = '#ffffff'
  ctx.font = 'bold 16px Arial'
  fillLabel(ctx, reading.occluded ? 'FACE COVERED BY HAND (ok)' : 'FACE NOT VISIBLE', 15, 30)
  ctx.font = '13px Arial'
  fillLabel(ctx, reading.reason, 15, 48)
}

export function drawPhoneBoxes(ctx: CanvasRenderingContext2D, candidates: PhoneCandidate[]): void {
  for (const { box: { x, y, width, height }, label, score } of candidates) {
    const boxColor = '#ff00ff'

    ctx.strokeStyle = boxColor
    ctx.lineWidth = 4
    ctx.strokeRect(x, y, width, height)

    ctx.fillStyle = boxColor
    ctx.fillRect(x, y - 25, Math.max(200, label.length * 10), 25)

    ctx.fillStyle = '#ffffff'
    ctx.font = 'bold 16px Arial'
    fillLabel(ctx, `${label} (${(score * 100).toFixed(1)}%)`, x + 5, y - 8)
  }
}

/**
 * @param top y of the box (moved down when the eyes HUD is shown)
 * @param noPoseReason shown when there is no head pose
 */
export function drawHeadTurnHud(
  ctx: CanvasRenderingContext2D,
  videoWidth: number,
  top: number,
  reading: HeadTurnReading,
  noPoseReason: string,
): void {
  const boxX = videoWidth - HUD_WIDTH - 10

  if (!reading.hasPose) {
    ctx.fillStyle = 'rgba(90,90,90,0.75)'
    ctx.fillRect(boxX, top, HUD_WIDTH, 48)
    ctx.fillStyle = '#ffffff'
    ctx.font = 'bold 16px Arial'
    fillLabel(ctx, 'HEAD TURN: NO POSE', boxX + 10, top + 22)
    ctx.font = '13px Arial'
    fillLabel(ctx, noPoseReason, boxX + 10, top + 40)
    return
  }

  const { isTurned, dYaw, restYaw, isCalibrating, calibrationSamples, heldMs } = reading
  ctx.fillStyle = isTurned ? 'rgba(200,0,0,0.75)' : 'rgba(0,140,60,0.75)'
  ctx.fillRect(boxX, top, HUD_WIDTH, 66)
  ctx.fillStyle = '#ffffff'
  ctx.font = 'bold 16px Arial'
  fillLabel(ctx, isTurned ? `HEAD TURNED ${dYaw > 0 ? 'RIGHT' : 'LEFT'}` : 'HEAD FACING SCREEN', boxX + 10, top + 22)
  ctx.font = '13px Arial'
  fillLabel(ctx, 
    isCalibrating
      ? `yaw ${dYaw.toFixed(0)}° / ${HEAD_TURN_YAW_LIMIT_DEG}°  (calibrating ${calibrationSamples}/${HEAD_TURN_CALIBRATION_SAMPLES})`
      : `yaw ${dYaw.toFixed(0)}° / ${HEAD_TURN_YAW_LIMIT_DEG}°  (rest ${restYaw.toFixed(0)}°)`,
    boxX + 10,
    top + 42,
  )
  fillLabel(ctx, `held ${Math.round(heldMs)}ms / ${HEAD_TURN_HOLD_MS}ms`, boxX + 10, top + 60)
}

/** Height the eyes HUD takes, so the head-turn HUD can sit below it. */
export const EYES_HUD_BOTTOM = 140

export function drawEyesHud(ctx: CanvasRenderingContext2D, videoWidth: number, hud: EyesHud): void {
  const landmarks = hud.landmarks
  if (!landmarks) return
  const { isEyesOff } = hud

  const drawingUtils = new DrawingUtils(ctx)
  const meshColor = isEyesOff ? 'rgba(255,64,64,0.45)' : 'rgba(0,255,128,0.35)'
  const eyeColor = isEyesOff ? '#ff2d2d' : '#00ff88'
  drawingUtils.drawConnectors(landmarks, FaceLandmarker.FACE_LANDMARKS_TESSELATION, { color: meshColor, lineWidth: 1 })
  drawingUtils.drawConnectors(landmarks, FaceLandmarker.FACE_LANDMARKS_RIGHT_EYE, { color: eyeColor, lineWidth: 2 })
  drawingUtils.drawConnectors(landmarks, FaceLandmarker.FACE_LANDMARKS_LEFT_EYE, { color: eyeColor, lineWidth: 2 })
  drawingUtils.drawConnectors(landmarks, FaceLandmarker.FACE_LANDMARKS_RIGHT_IRIS, { color: eyeColor, lineWidth: 2 })
  drawingUtils.drawConnectors(landmarks, FaceLandmarker.FACE_LANDMARKS_LEFT_IRIS, { color: eyeColor, lineWidth: 2 })

  const boxX = videoWidth - HUD_WIDTH - 10
  ctx.fillStyle = isEyesOff ? 'rgba(200,0,0,0.75)' : 'rgba(0,140,60,0.75)'
  ctx.fillRect(boxX, 10, HUD_WIDTH, 122)
  ctx.fillStyle = '#ffffff'
  ctx.font = 'bold 16px Arial'
  fillLabel(ctx, isEyesOff ? 'EYES OFF SCREEN' : hud.eyesClosed ? 'EYES CLOSED' : 'EYES ON SCREEN', boxX + 10, 32)
  ctx.font = '13px Arial'
  fillLabel(ctx, 
    `yaw ${hud.dYaw.toFixed(0)}°/${EYES_HEAD_YAW_LIMIT_DEG}°  pitch ${hud.dPitch.toFixed(0)}° (up/${EYES_HEAD_PITCH_UP_LIMIT_DEG}° dn/${EYES_HEAD_PITCH_DOWN_LIMIT_DEG}°)`,
    boxX + 10,
    54,
  )
  fillLabel(ctx, `irisH ${hud.dGazeH.toFixed(2)}  irisV ${hud.dGazeV.toFixed(2)}`, boxX + 10, 72)
  fillLabel(ctx, `H-score ${Math.abs(hud.hScore).toFixed(2)}/1.0 (head+eyes)`, boxX + 10, 90)
  fillLabel(ctx, 
    `V-score ${hud.vScore.toFixed(2)}/1.0 (up ${hud.vScoreUp.toFixed(2)} / dn ${hud.vScoreDown.toFixed(2)})`,
    boxX + 10,
    108,
  )
  fillLabel(ctx, `held ${hud.heldMs}ms / ${hud.requiredHoldMs}ms`, boxX + 10, 126)
}

// --- hands and phone verification ---------------------------------------------

/** The candidate's left and right hand (handedness already corrected, see toHandFrame). */
const HAND_COLORS = { Left: '#2979ff', Right: '#00e676' } as const

/** Box colour per verification state. */
const PHONE_STATE_COLORS: Record<PhoneVerificationState, string> = {
  PHONE_PRESENT: '#ffd600', // unverified candidate
  BACKGROUND_OBJECT: '#9e9e9e', // rejected
  UNCERTAIN: '#ff9100', // cannot verify (no hand landmarks)
  LIKELY_PHONE_HELD: '#ff1744', // verified holding evidence
  NOT_DETECTED: '#607d8b', // tracked, missing this frame
}

/** All 21 landmarks and the skeleton of every hand, with handedness and its score. */
export function drawHands(ctx: CanvasRenderingContext2D, frame: HandFrame): void {
  if (!frame.ran) return
  const drawingUtils = new DrawingUtils(ctx)
  frame.hands.forEach(hand => {
    const { normalized } = hand
    const color = HAND_COLORS[hand.side]
    drawingUtils.drawConnectors(normalized, HandLandmarker.HAND_CONNECTIONS, { color, lineWidth: 3 })
    drawingUtils.drawLandmarks(normalized, { color: '#ffffff', fillColor: color, lineWidth: 1, radius: 4 })

    const wrist = hand.points[0]
    const text = `${hand.side} ${(hand.sideScore * 100).toFixed(0)}%`
    ctx.font = 'bold 14px Arial'
    const width = ctx.measureText(text).width + 10
    ctx.fillStyle = color
    ctx.fillRect(wrist.x - width / 2, wrist.y + 8, width, 20)
    ctx.fillStyle = '#000000'
    fillLabel(ctx, text, wrist.x - width / 2 + 5, wrist.y + 23)
  })
}

/** The squares the object detector scanned this frame (thin dashed cyan). */
export function drawScanRegions(ctx: CanvasRenderingContext2D, regions: Box[]): void {
  ctx.strokeStyle = '#00e5ff'
  ctx.lineWidth = 1
  ctx.setLineDash([4, 4])
  for (const r of regions) ctx.strokeRect(r.x, r.y, r.width, r.height)
  ctx.setLineDash([])
}

/**
 * Per tracked object: the detector box and the expanded verification box in the
 * state colour, with id, hand proximity, nearby landmarks, movement, window
 * ratio, state and the reason. Plus a summary at the bottom right.
 */
export function drawPhoneVerification(
  ctx: CanvasRenderingContext2D,
  frameWidth: number,
  frameHeight: number,
  evidence: TrackEvidence[],
  gate: PhoneGateResult,
  status: string[],
): void {
  const frame = { width: frameWidth, height: frameHeight }
  const placed: Rect[] = []

  // Summary first, at the bottom right, clear of the warning toasts on the left.
  drawTextBlock(
    ctx,
    [`PHONE: ${gate.state}  (${gate.action})`, ...splitReason(gate.reason), ...status],
    { x: frameWidth, y: frameHeight },
    PHONE_STATE_COLORS[gate.state],
    frame,
    placed,
  )

  for (const track of evidence) {
    const verdict = gate.verdicts.get(track.trackId)
    if (!verdict) continue
    const color = PHONE_STATE_COLORS[verdict.state]
    const { box, expandedBox: ex } = track

    ctx.globalAlpha = track.observed ? 1 : 0.5
    ctx.strokeStyle = color
    ctx.lineWidth = 2
    ctx.strokeRect(box.x, box.y, box.width, box.height)
    ctx.setLineDash([8, 6])
    ctx.lineWidth = 3
    ctx.strokeRect(ex.x, ex.y, ex.width, ex.height)
    ctx.setLineDash([])

    const motion = track.motion
    const lines = [
      `#${track.trackId} ${verdict.state}${verdict.verified ? ' (verified)' : ''}  ${(track.score * 100).toFixed(0)}%  ${track.label}`,
      track.proximity === null
        ? 'hand: none'
        : `hand ${track.hand}  dist ${track.proximity.toFixed(2)}  landmarks ${track.nearbyLandmarks}`,
      motion.correlation === null
        ? `motion: static/none  stab ${motion.stability?.toFixed(2) ?? '-'}${motion.decoupled ? '  DECOUPLED' : ''}`
        : `motion corr ${motion.correlation.toFixed(2)}  stab ${motion.stability?.toFixed(2) ?? '-'}${motion.together ? '  TOGETHER' : ''}`,
      `window held ${verdict.held}/${verdict.known} hand frames (${Math.round(verdict.heldRatio * 100)}%), ${verdict.observations} obs  ${verdict.spanMs}ms  frame: ${track.interaction}`,
      ...splitReason(verdict.reason),
    ]
    drawTextBlock(ctx, lines, { x: ex.x, y: ex.y + ex.height + 4, aboveY: ex.y - 4 }, color, frame, placed)
    ctx.globalAlpha = 1
  }
}

const LINE_HEIGHT = 16

type Rect = { x: number; y: number; width: number; height: number }

/** "VERDICT: detail; detail" on separate lines. */
function splitReason(reason: string): string[] {
  return reason.split('; ')
}

function overlaps(a: Rect, b: Rect): boolean {
  return a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height
}

/**
 * Text panel at the preferred spot (below a box, else above it, else the first
 * free row), so panels of different objects do not cover each other.
 */
function drawTextBlock(
  ctx: CanvasRenderingContext2D,
  lines: string[],
  at: { x: number; y: number; aboveY?: number },
  color: string,
  frame: { width: number; height: number },
  placed: Rect[],
): void {
  ctx.font = '13px Arial'
  const width = Math.min(Math.max(...lines.map(l => ctx.measureText(l).width)) + 12, frame.width)
  const height = lines.length * LINE_HEIGHT + 8
  const x = Math.max(0, Math.min(at.x, frame.width - width))
  const clampY = (y: number) => Math.max(0, Math.min(y, frame.height - height))
  const tops = [at.y, ...(at.aboveY !== undefined ? [at.aboveY - height] : [])].map(clampY)
  for (let y = 0; y + height <= frame.height; y += LINE_HEIGHT) tops.push(y)
  const free = tops.find(y => !placed.some(r => overlaps(r, { x, y, width, height })))
  const rect = { x, y: free ?? tops[0], width, height }
  placed.push(rect)

  ctx.fillStyle = 'rgba(0,0,0,0.7)'
  ctx.fillRect(rect.x, rect.y, width, height)
  ctx.fillStyle = color
  ctx.fillRect(rect.x, rect.y, 4, height)
  ctx.fillStyle = '#ffffff'
  lines.forEach((line, i) => fillLabel(ctx, line, rect.x + 8, rect.y + 4 + (i + 1) * LINE_HEIGHT - 3))
}
