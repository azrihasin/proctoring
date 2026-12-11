import type { FaceLandmarkerResult } from '@mediapipe/tasks-vision'
import { ENABLE_EYES_OFF_SCREEN, ENABLE_HEAD_TURN } from '@/constants/featureFlags'
import {
  DETECTION_TIMING_LOG_INTERVAL_MS,
  FACE_NOT_VISIBLE_STARTUP_GRACE_MS,
  FACE_NOT_VISIBLE_THRESHOLD_MS,
  MULTIPLE_FACES_THRESHOLD_MS,
} from '@/constants/thresholds'
import { EyesOffScreenTracker } from '@/proctoring/detectors/eyesOffScreen'
import { HeadTurnTracker } from '@/proctoring/detectors/headTurn'
import {
  drawEyesHud,
  drawFaceBoxes,
  drawFaceCountBanner,
  drawHeadTurnHud,
  drawPhoneBoxes,
  EYES_HUD_BOTTOM,
} from '@/proctoring/detectors/overlays'
import { findPhone, PhoneAlertGate } from '@/proctoring/detectors/phone'
import { SustainedCondition } from '@/proctoring/detectors/sustainedCondition'
import type { VisionModels } from '@/proctoring/detectors/visionModels'
import type { ViolationLedger } from '@/proctoring/violationLedger'
import type { FiredViolation, OverlayFlags, ViolationType } from '@/types/proctoring'

/**
 * Runs the MediaPipe models on one video frame and decides which violations it
 * shows. Plain class, no React.
 *
 * Priority: at most one of phone, multiple_faces, face_not_visible, head_turned
 * and eyes_off_screen is detected per frame, in that order; a detected one
 * pauses the checks after it. The analyzer marks episodes seen and ends entries
 * in the ledger directly, and returns what fired so the caller can record and
 * notify.
 */
export class FrameAnalyzer {
  private readonly models: VisionModels
  private readonly ledger: ViolationLedger
  private readonly phoneGate = new PhoneAlertGate()
  private readonly multipleFaces = new SustainedCondition(MULTIPLE_FACES_THRESHOLD_MS)
  private readonly faceNotVisible = new SustainedCondition(FACE_NOT_VISIBLE_THRESHOLD_MS)
  private readonly headTurn = new HeadTurnTracker()
  private readonly eyes = new EyesOffScreenTracker()
  private examStartedAt: number | null = null
  private faceSeenSinceExamStart = false
  private lastTimingLogAt = 0

  constructor(models: VisionModels, ledger: ViolationLedger) {
    this.models = models
    this.ledger = ledger
  }

  resetForExam(now: number): void {
    this.multipleFaces.clear()
    this.faceNotVisible.clear()
    this.examStartedAt = now
    this.faceSeenSinceExamStart = false
    this.headTurn.reset()
    this.eyes.reset()
  }

  /** A tab switch interrupts the phone's consecutive-frame count. */
  resetPhoneCount(): void {
    this.phoneGate.resetCount()
  }

  /**
   * @param timestampMs performance.now() for this frame; MediaPipe requires it to increase
   */
  analyze(
    video: HTMLVideoElement,
    ctx: CanvasRenderingContext2D,
    overlays: OverlayFlags,
    timestampMs: number,
  ): FiredViolation[] {
    const { faceDetector, objectDetector, faceLandmarker } = this.models
    const ledger = this.ledger
    const fired: FiredViolation[] = []
    const now = Date.now()

    const faceResults = faceDetector.detectForVideo(video, timestampMs)
    const objectResults = objectDetector.detectForVideo(video, timestampMs)
    this.logCycleTime(performance.now() - timestampMs, now)

    const videoWidth = video.videoWidth
    ctx.clearRect(0, 0, videoWidth, video.videoHeight)

    const faceCount = faceResults.detections.length
    const objectDetections = objectResults.detections ?? []
    if (overlays.person) drawFaceBoxes(ctx, faceResults.detections)
    if (overlays.phone) drawPhoneBoxes(ctx, objectDetections)
    if (overlays.person) drawFaceCountBanner(ctx, faceCount)

    let current: ViolationType | null = null

    // Phone. Fires through the gate at the end of the frame.
    const phone = findPhone(objectDetections)
    if (phone.detected) {
      ledger.markSeen('potential_prohibited_object', now)
      current = 'potential_prohibited_object'
    } else {
      // Ending the entry does not close the episode; the ledger sweep does that,
      // so a brief dropout is not re-reported.
      ledger.end('potential_prohibited_object', now)
    }

    // Multiple faces.
    if (faceCount > 1) {
      ledger.markSeen('multiple_faces', now)
      if (this.multipleFaces.hold(now) && !current) {
        current = 'multiple_faces'
        fired.push({ type: 'multiple_faces', score: faceCount })
      }
    } else {
      this.multipleFaces.clear()
      ledger.end('multiple_faces', now)
    }

    if (faceCount > 0) this.faceSeenSinceExamStart = true
    const faceNotVisibleArmed = this.faceSeenSinceExamStart ||
      this.examStartedAt === null ||
      now - this.examStartedAt >= FACE_NOT_VISIBLE_STARTUP_GRACE_MS

    // FaceLandmarker runs at most once per frame (a repeated timestamp throws)
    // and is shared by head_turned and eyes_off_screen. It also runs on 0
    // BlazeFace faces because it keeps tracking a head turned past ~40 deg,
    // which BlazeFace short-range drops.
    let landmarks: FaceLandmarkerResult | null = null
    if ((ENABLE_HEAD_TURN || ENABLE_EYES_OFF_SCREEN) && faceCount <= 1 && !current) {
      try {
        landmarks = faceLandmarker.detectForVideo(video, timestampMs)
      } catch (lmError) {
        console.error('Error during FaceLandmarker detection:', lmError)
      }
    }
    const landmarkerSeesFace = (landmarks?.faceLandmarks?.length ?? 0) > 0
    const faceVisible = faceCount > 0 || landmarkerSeesFace
    const singleFaceForPose = faceCount === 1 || (faceCount === 0 && landmarkerSeesFace)

    // Face not visible.
    if (!faceVisible && !current && faceNotVisibleArmed) {
      ledger.markSeen('face_not_visible', now)
      if (this.faceNotVisible.hold(now)) {
        current = 'face_not_visible'
        fired.push({ type: 'face_not_visible', score: 0 })
      }
    } else if (faceVisible) {
      this.faceNotVisible.clear()
      ledger.end('face_not_visible', now)
    }

    // Head turn.
    if (ENABLE_HEAD_TURN) {
      const matrix = landmarks?.facialTransformationMatrixes?.[0]?.data
      const reading = this.headTurn.update(matrix, singleFaceForPose, now)
      if (reading.fire) {
        // Only a held turn keeps the episode alive; short glances do not.
        ledger.markSeen('head_turned', now)
        current = 'head_turned'
        fired.push({ type: 'head_turned', score: reading.score })
      }
      if (!reading.isTurned) ledger.end('head_turned', now)

      if (overlays.headTurn) {
        const noPoseReason = faceCount > 1 ? 'multiple faces' : current ? `paused: ${current}` : 'no face landmarks'
        const top = ENABLE_EYES_OFF_SCREEN && overlays.eyes ? EYES_HUD_BOTTOM : 10
        drawHeadTurnHud(ctx, videoWidth, top, reading, noPoseReason)
      }
    }

    // Eyes off screen.
    if (ENABLE_EYES_OFF_SCREEN) {
      const reading = this.eyes.update(faceCount, current !== null, landmarks, now)
      if (reading.scored) {
        if (reading.isEyesOff) {
          ledger.markSeen('eyes_off_screen', now)
          if (reading.fire) {
            current = 'eyes_off_screen'
            fired.push({ type: 'eyes_off_screen', score: reading.score })
          }
        } else {
          ledger.end('eyes_off_screen', now)
        }
        if (overlays.eyes && reading.hud) drawEyesHud(ctx, videoWidth, reading.hud)
      }
    }

    // Phone: needs consecutive frames plus a debounce to fire; the face-based
    // violations above fire directly.
    const phoneState = this.phoneGate.update(phone.detected, now)
    if (phoneState === 'alert') {
      fired.push({ type: 'potential_prohibited_object', score: phone.score })
    } else if (phoneState === 'ongoing') {
      ledger.extend('potential_prohibited_object', now, phone.score)
    }

    return fired
  }

  private logCycleTime(cycleMs: number, now: number): void {
    if (now - this.lastTimingLogAt < DETECTION_TIMING_LOG_INTERVAL_MS) return
    this.lastTimingLogAt = now
    console.debug(`[proctoring] MediaPipe detection cycle: ${cycleMs.toFixed(1)}ms (budget 100ms)`)
  }
}
