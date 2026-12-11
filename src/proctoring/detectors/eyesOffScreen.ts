import type { FaceLandmarkerResult, NormalizedLandmark } from '@mediapipe/tasks-vision'
import {
  EYES_BASELINE_ADAPT_RATE,
  EYES_BASELINE_RESET_AFTER_NO_FACE_MS,
  EYES_BASELINE_SEED_GAZE_H_CLAMP,
  EYES_BASELINE_SEED_GAZE_V_CLAMP,
  EYES_BASELINE_SEED_PITCH_CLAMP_DEG,
  EYES_BASELINE_SEED_YAW_CLAMP_DEG,
  EYES_CLOSED_BLINK_SCORE,
  EYES_GAZE_DOWN_LOOK_AWAY,
  EYES_GAZE_HORIZONTAL_LOOK_AWAY,
  EYES_GAZE_UP_LOOK_AWAY,
  EYES_GROSS_LOOK_AWAY_SCORE,
  EYES_HEAD_PITCH_DOWN_LIMIT_DEG,
  EYES_HEAD_PITCH_UP_LIMIT_DEG,
  EYES_HEAD_YAW_LIMIT_DEG,
  EYES_OFF_SCREEN_DOWN_MS,
  EYES_OFF_SCREEN_GROSS_MS,
  EYES_OFF_SCREEN_HORIZONTAL_MS,
  EYES_OFF_SCREEN_UP_MS,
  EYES_ON_RESET_GRACE_MS,
} from '@/constants/thresholds'
import { pitchDegFromMatrix, yawDegFromMatrix } from '@/proctoring/detectors/headPose'

type GazeBaseline = { yaw: number; pitch: number; gazeH: number; gazeV: number }

/** Values for the debug HUD, from a frame that was scored. */
export type EyesHud = {
  landmarks: NormalizedLandmark[] | undefined
  isEyesOff: boolean
  eyesClosed: boolean
  dYaw: number
  dPitch: number
  dGazeH: number
  dGazeV: number
  hScore: number
  vScore: number
  vScoreUp: number
  vScoreDown: number
  /** Look-away time before this frame. */
  heldMs: number
  requiredHoldMs: number
}

export type EyesOffScreenReading = {
  /** The frame was scored (one face, landmarks, no other violation). */
  scored: boolean
  isEyesOff: boolean
  /** The look-away has been held long enough: report eyes_off_screen this frame. */
  fire: boolean
  score: number
  hud?: EyesHud
}

const clampAbs = (v: number, lim: number) => Math.max(-lim, Math.min(lim, v))

/**
 * Sustained look-away from head pose plus gaze blendshapes, scored as deviation
 * from the candidate's resting posture so a camera below the screen does not
 * read as a permanent downward look-away.
 */
export class EyesOffScreenTracker {
  private offSince: number | null = null
  /** Start of continuous on-screen evidence; the look-away hold resets only after this persists. */
  private onGraceStart: number | null = null
  private noSingleFaceSince: number | null = null
  /**
   * The transformation-matrix pitch sign is camera-dependent while blendshape
   * gaze is not. Head and eyes move the same way in vertical glances, so their
   * accumulated sign agreement reveals the camera's convention (negative = inverted).
   */
  private pitchSignEvidence = 0
  private baseline: GazeBaseline | null = null

  /** Exam start. The learned pitch sign is kept: it belongs to the camera. */
  reset(): void {
    this.offSince = null
    this.onGraceStart = null
    this.noSingleFaceSince = null
    this.baseline = null
  }

  /**
   * @param blocked another violation was already detected this frame
   */
  update(faceCount: number, blocked: boolean, landmarks: FaceLandmarkerResult | null, now: number): EyesOffScreenReading {
    if (faceCount === 1) this.noSingleFaceSince = null

    if (faceCount === 1 && !blocked && landmarks) {
      return this.scoreFrame(landmarks, now)
    }

    if (faceCount !== 1) {
      // A turned head often makes the detector drop the face briefly, so
      // apply the same grace, and recalibrate only after a long absence.
      if (this.noSingleFaceSince === null) this.noSingleFaceSince = now
      this.applyOnScreenGrace(now)
      if (now - this.noSingleFaceSince >= EYES_BASELINE_RESET_AFTER_NO_FACE_MS) {
        this.baseline = null
      }
    }
    return { scored: false, isEyesOff: false, fire: false, score: 0 }
  }

  private applyOnScreenGrace(now: number): void {
    if (this.onGraceStart === null) this.onGraceStart = now
    if (now - this.onGraceStart >= EYES_ON_RESET_GRACE_MS) {
      this.offSince = null
    }
  }

  private scoreFrame(lmResult: FaceLandmarkerResult, now: number): EyesOffScreenReading {
    let isEyesOff = false
    let offMagnitude = 0
    let requiredHoldMs = EYES_OFF_SCREEN_HORIZONTAL_MS
    let hud: EyesHud | undefined

    try {
      let headYaw = 0
      let headPitch = 0
      const matrix = lmResult.facialTransformationMatrixes?.[0]?.data
      if (matrix) {
        headYaw = yawDegFromMatrix(matrix)
        headPitch = pitchDegFromMatrix(matrix)
      }

      // Signed blendshape gaze: +gazeH = iris to the subject's right, +gazeV = up.
      let gazeH = 0
      let gazeV = 0
      let eyesClosed = false
      const shapes = lmResult.faceBlendshapes?.[0]?.categories
      if (shapes) {
        const shape = (name: string) => shapes.find(c => c.categoryName === name)?.score ?? 0
        // Looking right is "out" for the right eye and "in" for the left eye.
        const gazeRight = shape('eyeLookOutRight') + shape('eyeLookInLeft')
        const gazeLeft = shape('eyeLookOutLeft') + shape('eyeLookInRight')
        gazeH = gazeRight - gazeLeft
        const gazeUp = Math.max(shape('eyeLookUpLeft'), shape('eyeLookUpRight'))
        const gazeDown = Math.max(shape('eyeLookDownLeft'), shape('eyeLookDownRight'))
        gazeV = gazeUp - gazeDown
        // Both lids must be closed, so a wink does not disable scoring.
        eyesClosed = Math.min(shape('eyeBlinkLeft'), shape('eyeBlinkRight')) >= EYES_CLOSED_BLINK_SCORE
      }

      // Head and gaze deviations from the resting baseline are each normalized
      // to their limit and summed per axis, so a moderate head move plus a
      // moderate eye move in the same direction reach 1.0. Horizontal is a
      // signed sum: eyes counter-rotating against a turned head to keep the
      // screen in view cancel out.
      const baseline = this.baseline
      const dYaw = headYaw - (baseline?.yaw ?? headYaw)
      const dPitch = headPitch - (baseline?.pitch ?? headPitch)
      let dGazeH = gazeH - (baseline?.gazeH ?? gazeH)
      let dGazeV = gazeV - (baseline?.gazeV ?? gazeV)
      // Gaze is unreliable with closed lids; head pose is still scored.
      if (eyesClosed) {
        dGazeH = 0
        dGazeV = 0
      }

      const hScore = dYaw / EYES_HEAD_YAW_LIMIT_DEG + dGazeH / EYES_GAZE_HORIZONTAL_LOOK_AWAY

      // Learn whether this camera inverts pitch (see pitchSignEvidence).
      if (Math.abs(dGazeV) > 0.15 && Math.abs(dPitch) > 3) {
        const agree = Math.sign(dPitch) === Math.sign(dGazeV) ? 1 : -1
        this.pitchSignEvidence = Math.max(-50, Math.min(50, this.pitchSignEvidence + agree))
      }
      const dPitchV = (this.pitchSignEvidence < 0 ? -1 : 1) * dPitch

      // Up and down are scored separately so that head-down with eyes-up
      // (slouching while reading the screen) does not add up.
      const vScoreUp =
        Math.max(0, dPitchV) / EYES_HEAD_PITCH_UP_LIMIT_DEG + Math.max(0, dGazeV) / EYES_GAZE_UP_LOOK_AWAY
      const vScoreDown =
        Math.max(0, -dPitchV) / EYES_HEAD_PITCH_DOWN_LIMIT_DEG + Math.max(0, -dGazeV) / EYES_GAZE_DOWN_LOOK_AWAY
      const vScore = Math.max(vScoreUp, vScoreDown)

      // In profile one eye is occluded and gaze can report the opposite
      // direction, cancelling the yaw in hScore, so a clear turn counts alone.
      const grossHeadTurn = Math.abs(dYaw) >= EYES_HEAD_YAW_LIMIT_DEG
      const horizontalLookAway = Math.abs(hScore) >= 1 || grossHeadTurn
      const upLookAway = vScoreUp >= 1
      const downLookAway = vScoreDown >= 1

      if (!baseline) {
        this.baseline = {
          yaw: clampAbs(headYaw, EYES_BASELINE_SEED_YAW_CLAMP_DEG),
          pitch: clampAbs(headPitch, EYES_BASELINE_SEED_PITCH_CLAMP_DEG),
          gazeH: clampAbs(gazeH, EYES_BASELINE_SEED_GAZE_H_CLAMP),
          gazeV: clampAbs(gazeV, EYES_BASELINE_SEED_GAZE_V_CLAMP),
        }
      } else if (Math.abs(hScore) < 0.5 && vScore < 0.5 && !eyesClosed) {
        // Slow EMA, only while clearly on-screen, so a sustained look-away
        // never trains the baseline toward itself.
        const a = EYES_BASELINE_ADAPT_RATE
        baseline.yaw += a * (headYaw - baseline.yaw)
        baseline.pitch += a * (headPitch - baseline.pitch)
        baseline.gazeH += a * (gazeH - baseline.gazeH)
        baseline.gazeV += a * (gazeV - baseline.gazeV)
      }

      if (horizontalLookAway || upLookAway || downLookAway) {
        isEyesOff = true
        requiredHoldMs = Math.min(
          horizontalLookAway ? EYES_OFF_SCREEN_HORIZONTAL_MS : Infinity,
          upLookAway ? EYES_OFF_SCREEN_UP_MS : Infinity,
          downLookAway ? EYES_OFF_SCREEN_DOWN_MS : Infinity,
        )
        offMagnitude = Math.max(
          Math.abs(hScore),
          grossHeadTurn ? Math.abs(dYaw) / EYES_HEAD_YAW_LIMIT_DEG : 0,
          vScore,
        )
        if (offMagnitude >= EYES_GROSS_LOOK_AWAY_SCORE) {
          requiredHoldMs = Math.min(requiredHoldMs, EYES_OFF_SCREEN_GROSS_MS)
        }
      }

      hud = {
        landmarks: lmResult.faceLandmarks?.[0],
        isEyesOff,
        eyesClosed,
        dYaw,
        dPitch: dPitchV,
        dGazeH,
        dGazeV,
        hScore,
        vScore,
        vScoreUp,
        vScoreDown,
        heldMs: this.offSince ? now - this.offSince : 0,
        requiredHoldMs,
      }
    } catch (lmError) {
      console.error('Error during FaceLandmarker detection:', lmError)
    }

    let fire = false
    if (isEyesOff) {
      this.onGraceStart = null
      if (this.offSince === null) this.offSince = now
      fire = now - this.offSince >= requiredHoldMs
    } else {
      this.applyOnScreenGrace(now)
    }
    return { scored: true, isEyesOff, fire, score: offMagnitude, hud }
  }
}
