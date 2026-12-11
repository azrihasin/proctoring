import { DrawingUtils, FaceLandmarker, type Detection } from '@mediapipe/tasks-vision'
import {
  EYES_HEAD_PITCH_DOWN_LIMIT_DEG,
  EYES_HEAD_PITCH_UP_LIMIT_DEG,
  EYES_HEAD_YAW_LIMIT_DEG,
  HEAD_TURN_CALIBRATION_SAMPLES,
  HEAD_TURN_HOLD_MS,
  HEAD_TURN_YAW_LIMIT_DEG,
  PHONE_SCORE_THRESHOLD,
} from '@/constants/thresholds'
import type { EyesHud } from '@/proctoring/detectors/eyesOffScreen'
import type { HeadTurnReading } from '@/proctoring/detectors/headTurn'
import { isPhoneOverlayLabel } from '@/proctoring/detectors/phone'

// Debug drawings on the webcam canvas (?debug=true overlay menu). They never
// affect detection.

const HUD_WIDTH = 250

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
    ctx.fillText(`Face ${index + 1} (${confidence}%)`, x + 5, y - 8)
  })
}

export function drawFaceCountBanner(ctx: CanvasRenderingContext2D, faceCount: number): void {
  if (faceCount < 1) return
  const multiple = faceCount > 1
  ctx.fillStyle = multiple ? '#ff0000' : '#00ff00'
  ctx.fillRect(10, 10, multiple ? 220 : 200, 40)
  ctx.fillStyle = '#ffffff'
  ctx.font = 'bold 18px Arial'
  ctx.fillText(multiple ? `Multiple Faces: ${faceCount}` : 'Face Detected', 15, 35)
}

export function drawPhoneBoxes(ctx: CanvasRenderingContext2D, detections: Detection[]): void {
  for (const detection of detections) {
    const category = detection.categories?.[0]
    if (!category) continue
    const categoryName = category.categoryName || ''
    if (!isPhoneOverlayLabel(categoryName) || category.score < PHONE_SCORE_THRESHOLD) continue

    const bbox = detection.boundingBox
    if (!bbox) continue
    const { originX: x, originY: y, width, height } = bbox
    const boxColor = '#ff00ff'

    ctx.strokeStyle = boxColor
    ctx.lineWidth = 4
    ctx.strokeRect(x, y, width, height)

    ctx.fillStyle = boxColor
    ctx.fillRect(x, y - 25, Math.max(200, categoryName.length * 10), 25)

    ctx.fillStyle = '#ffffff'
    ctx.font = 'bold 16px Arial'
    ctx.fillText(`${categoryName} (${(category.score * 100).toFixed(1)}%)`, x + 5, y - 8)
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
    ctx.fillText('HEAD TURN: NO POSE', boxX + 10, top + 22)
    ctx.font = '13px Arial'
    ctx.fillText(noPoseReason, boxX + 10, top + 40)
    return
  }

  const { isTurned, dYaw, restYaw, isCalibrating, calibrationSamples, heldMs } = reading
  ctx.fillStyle = isTurned ? 'rgba(200,0,0,0.75)' : 'rgba(0,140,60,0.75)'
  ctx.fillRect(boxX, top, HUD_WIDTH, 66)
  ctx.fillStyle = '#ffffff'
  ctx.font = 'bold 16px Arial'
  ctx.fillText(isTurned ? `HEAD TURNED ${dYaw > 0 ? 'RIGHT' : 'LEFT'}` : 'HEAD FACING SCREEN', boxX + 10, top + 22)
  ctx.font = '13px Arial'
  ctx.fillText(
    isCalibrating
      ? `yaw ${dYaw.toFixed(0)}° / ${HEAD_TURN_YAW_LIMIT_DEG}°  (calibrating ${calibrationSamples}/${HEAD_TURN_CALIBRATION_SAMPLES})`
      : `yaw ${dYaw.toFixed(0)}° / ${HEAD_TURN_YAW_LIMIT_DEG}°  (rest ${restYaw.toFixed(0)}°)`,
    boxX + 10,
    top + 42,
  )
  ctx.fillText(`held ${Math.round(heldMs)}ms / ${HEAD_TURN_HOLD_MS}ms`, boxX + 10, top + 60)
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
  ctx.fillText(isEyesOff ? 'EYES OFF SCREEN' : hud.eyesClosed ? 'EYES CLOSED' : 'EYES ON SCREEN', boxX + 10, 32)
  ctx.font = '13px Arial'
  ctx.fillText(
    `yaw ${hud.dYaw.toFixed(0)}°/${EYES_HEAD_YAW_LIMIT_DEG}°  pitch ${hud.dPitch.toFixed(0)}° (up/${EYES_HEAD_PITCH_UP_LIMIT_DEG}° dn/${EYES_HEAD_PITCH_DOWN_LIMIT_DEG}°)`,
    boxX + 10,
    54,
  )
  ctx.fillText(`irisH ${hud.dGazeH.toFixed(2)}  irisV ${hud.dGazeV.toFixed(2)}`, boxX + 10, 72)
  ctx.fillText(`H-score ${Math.abs(hud.hScore).toFixed(2)}/1.0 (head+eyes)`, boxX + 10, 90)
  ctx.fillText(
    `V-score ${hud.vScore.toFixed(2)}/1.0 (up ${hud.vScoreUp.toFixed(2)} / dn ${hud.vScoreDown.toFixed(2)})`,
    boxX + 10,
    108,
  )
  ctx.fillText(`held ${hud.heldMs}ms / ${hud.requiredHoldMs}ms`, boxX + 10, 126)
}
