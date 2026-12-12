import type { FaceLandmarkerResult } from '@mediapipe/tasks-vision'
import { ENABLE_EYES_OFF_SCREEN, ENABLE_HEAD_TURN, ENABLE_PHONE_HAND_ZOOM } from '@/constants/featureFlags'
import {
  DETECTION_TIMING_LOG_INTERVAL_MS,
  FACE_NOT_VISIBLE_STARTUP_GRACE_MS,
  FACE_NOT_VISIBLE_THRESHOLD_MS,
  HAND_LANDMARKER_DEBUG_INTERVAL_MS,
  MULTIPLE_FACES_THRESHOLD_MS,
  PHONE_LOW_LIGHT_SCORE_THRESHOLD,
  PHONE_SCORE_THRESHOLD,
} from '@/constants/thresholds'
import { EyesOffScreenTracker } from '@/proctoring/detectors/eyesOffScreen'
import { FaceOcclusionTracker, landmarksBox, type FaceOcclusionReading } from '@/proctoring/detectors/faceOcclusion'
import { HeadTurnTracker } from '@/proctoring/detectors/headTurn'
import { LowLightEnhancer } from '@/proctoring/detectors/lowLight'
import {
  drawEyesHud,
  drawFaceBoxes,
  drawFaceCountBanner,
  drawFaceOcclusion,
  drawHands,
  drawHeadTurnHud,
  drawPhoneBoxes,
  drawPhoneVerification,
  drawScanRegions,
  EYES_HUD_BOTTOM,
} from '@/proctoring/detectors/overlays'
import { PhoneAlertGate } from '@/proctoring/detectors/phone'
import { mergeCandidates, PhoneScanner } from '@/proctoring/detectors/phoneScanner'
import { PhoneVerifier, toHandFrame, type HandFrame } from '@/proctoring/detectors/phoneVerifier'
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
 *
 * Phone: object detector candidates -> PhoneVerifier (tracking + hand
 * landmarks) -> PhoneAlertGate (per-object time window). A phone candidate on
 * its own neither fires, keeps the episode open nor pauses the face checks;
 * only verified hand-held evidence does. Candidates come from square crops
 * (PhoneScanner): half of the frame in turns, around the phone seen last, and
 * around each hand.
 *
 * Face not visible: a face hidden behind the candidate's hand, where the face
 * was last seen, is covered rather than gone and does not count
 * (FaceOcclusionTracker).
 *
 * The Hand Landmarker runs at most once per frame, only when something needs
 * it: a phone to verify, the hand zoom (every PHONE_HAND_ZOOM_IDLE_INTERVAL_MS
 * with no phone), a missing face, or the debug hand overlay.
 *
 * Low light: the object detector and hand landmarker get a brightened copy of
 * a dark frame (LowLightEnhancer, same size, so boxes and landmarks stay in
 * video pixels), and phones count from PHONE_LOW_LIGHT_SCORE_THRESHOLD. The
 * face models keep the raw frame.
 */
export class FrameAnalyzer {
  private readonly models: VisionModels
  private readonly ledger: ViolationLedger
  private readonly phoneVerifier = new PhoneVerifier()
  private readonly phoneGate = new PhoneAlertGate()
  private readonly lowLight = new LowLightEnhancer()
  private readonly phoneScanner = new PhoneScanner()
  private lastHandRunAt = -Infinity
  private readonly multipleFaces = new SustainedCondition(MULTIPLE_FACES_THRESHOLD_MS)
  private readonly faceNotVisible = new SustainedCondition(FACE_NOT_VISIBLE_THRESHOLD_MS)
  private readonly faceOcclusion = new FaceOcclusionTracker()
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
    this.faceOcclusion.reset()
    this.examStartedAt = now
    this.faceSeenSinceExamStart = false
    this.headTurn.reset()
    this.eyes.reset()
  }

  /** A tab switch restarts phone verification. The repeat debounce is kept. */
  resetPhoneVerification(): void {
    this.phoneVerifier.reset()
    this.phoneGate.resetHistory()
    this.phoneScanner.reset()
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
    const { faceDetector, objectDetector, faceLandmarker, handLandmarker } = this.models
    const ledger = this.ledger
    const fired: FiredViolation[] = []
    const now = Date.now()

    const phoneFrame = this.lowLight.frame(video, timestampMs)
    const lowLight = this.lowLight.state
    const phoneThreshold = lowLight.active ? PHONE_LOW_LIGHT_SCORE_THRESHOLD : PHONE_SCORE_THRESHOLD

    const faceResults = faceDetector.detectForVideo(video, timestampMs)
    const videoWidth = video.videoWidth
    const videoHeight = video.videoHeight
    const frameSize = { width: videoWidth, height: videoHeight }
    const frameCandidates = this.phoneScanner.scanFrame(
      objectDetector, phoneFrame, frameSize, this.phoneVerifier.latestBox(), timestampMs, phoneThreshold,
    )
    this.logCycleTime(performance.now() - timestampMs, now)

    ctx.clearRect(0, 0, videoWidth, videoHeight)

    const faceCount = faceResults.detections.length
    if (overlays.person) drawFaceBoxes(ctx, faceResults.detections)
    if (overlays.person) drawFaceCountBanner(ctx, faceCount)

    let current: ViolationType | null = null

    // Hand Landmarker, at most once per frame (a repeated timestamp throws), on
    // the same frame and timestamp as the object detector.
    let hands: HandFrame = { ran: false, hands: [] }
    let handRunReason: string | null = null
    const runHands = (reason: string) => {
      if (handRunReason) return
      handRunReason = reason
      this.lastHandRunAt = timestampMs
      let result = null
      try {
        result = handLandmarker.detectForVideo(phoneFrame, timestampMs)
      } catch (handError) {
        console.error('Error during HandLandmarker detection:', handError)
      }
      hands = toHandFrame(result, videoWidth, videoHeight)
    }

    // Phone. Fires through the gate at the end of the frame. Hands are needed
    // while there is a phone to verify (or a track in a short dropout), and
    // for the hand zoom pass.
    const phoneActive = frameCandidates.length > 0 || this.phoneVerifier.hasTracks()
    const zoomDue = ENABLE_PHONE_HAND_ZOOM && this.phoneScanner.handScanDue(timestampMs, phoneActive)
    if (frameCandidates.length > 0) runHands('phone candidate')
    else if (this.phoneVerifier.hasTracks()) runHands('tracking')
    else if (zoomDue) runHands('hand zoom')
    let candidates = frameCandidates
    if (zoomDue) {
      const handCandidates = this.phoneScanner.scanHands(
        objectDetector, phoneFrame, hands.hands, frameSize, timestampMs, phoneThreshold,
      )
      candidates = mergeCandidates([...frameCandidates, ...handCandidates])
    }
    if (overlays.phone) drawPhoneBoxes(ctx, candidates)
    const phoneEvidence = this.phoneVerifier.update(candidates, hands, frameSize, timestampMs)
    const phone = this.phoneGate.update(phoneEvidence, timestampMs, now)
    if (phone.holdsEpisode) {
      ledger.markSeen('potential_prohibited_object', now)
    } else {
      // Ending the entry does not close the episode; the ledger sweep does that,
      // so a brief dropout is not re-reported.
      ledger.end('potential_prohibited_object', now)
    }
    if (phone.pausesOtherChecks) current = 'potential_prohibited_object'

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

    // Face not visible, unless the candidate's hand covers it.
    let occlusion: FaceOcclusionReading | null = null
    if (faceVisible) {
      if (faceCount === 1) {
        const bbox = faceResults.detections[0].boundingBox
        this.faceOcclusion.noteFace(bbox ? { x: bbox.originX, y: bbox.originY, width: bbox.width, height: bbox.height } : null, now)
      } else if (faceCount === 0) {
        this.faceOcclusion.noteFace(landmarksBox(landmarks?.faceLandmarks?.[0] ?? [], videoWidth, videoHeight), now)
      }
    } else if (!current && faceNotVisibleArmed) {
      runHands('face not visible')
      occlusion = this.faceOcclusion.update(hands, now)
    }
    const faceCovered = occlusion?.occluded ?? false
    if (!faceVisible && !faceCovered && !current && faceNotVisibleArmed) {
      ledger.markSeen('face_not_visible', now)
      if (this.faceNotVisible.hold(now)) {
        current = 'face_not_visible'
        fired.push({ type: 'face_not_visible', score: 0 })
      }
    } else if (faceVisible || faceCovered) {
      this.faceNotVisible.clear()
      ledger.end('face_not_visible', now)
    }
    if (overlays.person && occlusion) drawFaceOcclusion(ctx, occlusion)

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

    // Hand and phone debug overlays, once the frame's hands are final.
    if (overlays.hands && timestampMs - this.lastHandRunAt >= HAND_LANDMARKER_DEBUG_INTERVAL_MS) {
      runHands('debug overlay')
    }
    if (overlays.hands) drawHands(ctx, hands)
    if (overlays.phone) {
      const handStatus = handRunReason
        ? `hands: ${hands.ran ? hands.hands.length : 'error'} (run: ${handRunReason})`
        : 'hands: not run (no phone candidate)'
      const { regions } = this.phoneScanner
      const scanStatus = `scanned: ${regions.map(r => r.kind).join(' + ')}; ${candidates.length} phone candidate(s)`
      drawScanRegions(ctx, regions.map(r => r.box))
      const lightStatus = lowLight.luma === null
        ? 'light: not measured yet'
        : `light ${Math.round(lowLight.luma * 100)}%: ${lowLight.active
          ? `LOW, brightened x${lowLight.gain.toFixed(1)}, phone >= ${phoneThreshold}`
          : `normal, phone >= ${phoneThreshold}`}`
      drawPhoneVerification(ctx, videoWidth, videoHeight, phoneEvidence, phone, [handStatus, scanStatus, lightStatus])
    }

    // Phone: needs verified hand-held evidence plus a debounce to fire; the
    // face-based violations above fire directly.
    if (phone.action === 'alert') {
      fired.push({ type: 'potential_prohibited_object', score: phone.score })
    } else if (phone.action === 'ongoing') {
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
