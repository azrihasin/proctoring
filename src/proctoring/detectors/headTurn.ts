import {
  HEAD_TURN_ADAPT_RATE,
  HEAD_TURN_ADAPT_ZONE_DEG,
  HEAD_TURN_BASELINE_MAX_DRIFT_DEG,
  HEAD_TURN_BASELINE_RESET_MS,
  HEAD_TURN_BASELINE_SEED_CLAMP_DEG,
  HEAD_TURN_CALIBRATION_SAMPLES,
  HEAD_TURN_HOLD_MS,
  HEAD_TURN_MAX_FRAME_STEP_MS,
  HEAD_TURN_RELEASE_DEG,
  HEAD_TURN_RESET_GRACE_MS,
  HEAD_TURN_YAW_LIMIT_DEG,
} from '@/constants/thresholds'
import { yawDegFromMatrix } from '@/proctoring/detectors/headPose'

export type HeadTurnReading =
  | { hasPose: false; isTurned: false; fire: false }
  | {
      hasPose: true
      isTurned: boolean
      /** Yaw relative to the resting yaw, degrees; + = subject's right. */
      dYaw: number
      restYaw: number
      isCalibrating: boolean
      calibrationSamples: number
      /** Accumulated turned-away time toward HEAD_TURN_HOLD_MS. */
      heldMs: number
      /** The turn has been held long enough: report head_turned this frame. */
      fire: boolean
      score: number
    }

const NO_POSE: HeadTurnReading = { hasPose: false, isTurned: false, fire: false }

const clamp = (v: number, min: number, max: number) => Math.max(min, Math.min(max, v))

function median(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b)
  const mid = Math.floor(sorted.length / 2)
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2
}

/** Left/right head turn from head yaw, scored against a calibrated resting yaw. */
export class HeadTurnTracker {
  private baselineYaw: number | null = null
  private calibratedYaw: number | null = null
  private calibrationSamples: number[] = []
  private isTurned = false
  private heldMs = 0
  private lastFrameAt: number | null = null
  private graceStart: number | null = null
  private noFaceSince: number | null = null

  reset(): void {
    this.baselineYaw = null
    this.calibratedYaw = null
    this.calibrationSamples = []
    this.isTurned = false
    this.heldMs = 0
    this.lastFrameAt = null
    this.graceStart = null
    this.noFaceSince = null
  }

  /**
   * @param matrix FaceLandmarker transformation matrix, undefined when there is no pose
   * @param singleFaceForPose whether one face is in view for pose purposes
   */
  update(matrix: ArrayLike<number> | undefined, singleFaceForPose: boolean, now: number): HeadTurnReading {
    const reading = matrix ? this.scorePose(yawDegFromMatrix(matrix), now) : NO_POSE

    if (!reading.isTurned) {
      if (this.graceStart === null) this.graceStart = now
      if (now - this.graceStart >= HEAD_TURN_RESET_GRACE_MS) {
        this.heldMs = 0
        this.lastFrameAt = null
        this.isTurned = false
      }
    }

    // Recalibrate once the candidate has left or repositioned.
    if (singleFaceForPose) {
      this.noFaceSince = null
    } else {
      if (this.noFaceSince === null) this.noFaceSince = now
      if (now - this.noFaceSince >= HEAD_TURN_BASELINE_RESET_MS) {
        this.baselineYaw = null
        this.calibratedYaw = null
        this.calibrationSamples = []
      }
    }

    return reading
  }

  private scorePose(headYaw: number, now: number): HeadTurnReading {
    // A brief glance cannot move the median; a turn held throughout
    // calibration is capped by the seed clamp.
    if (this.baselineYaw === null) {
      this.calibrationSamples.push(headYaw)
      if (this.calibrationSamples.length >= HEAD_TURN_CALIBRATION_SAMPLES) {
        const seed = clamp(median(this.calibrationSamples), -HEAD_TURN_BASELINE_SEED_CLAMP_DEG, HEAD_TURN_BASELINE_SEED_CLAMP_DEG)
        this.baselineYaw = seed
        this.calibratedYaw = seed
        this.calibrationSamples = []
      }
    }
    const isCalibrating = this.baselineYaw === null
    // Scores against 0 while calibrating, so a turn at exam start is still caught.
    const restYaw = this.baselineYaw ?? 0
    const dYaw = headYaw - restYaw
    const isTurned = this.isTurned
      ? Math.abs(dYaw) >= HEAD_TURN_RELEASE_DEG
      : Math.abs(dYaw) >= HEAD_TURN_YAW_LIMIT_DEG
    this.isTurned = isTurned

    let fire = false
    if (isTurned) {
      this.graceStart = null
      this.heldMs += this.lastFrameAt === null ? 0 : Math.min(HEAD_TURN_MAX_FRAME_STEP_MS, now - this.lastFrameAt)
      this.lastFrameAt = now
      fire = this.heldMs >= HEAD_TURN_HOLD_MS
    } else if (!isCalibrating && Math.abs(dYaw) < HEAD_TURN_ADAPT_ZONE_DEG && this.calibratedYaw !== null) {
      const next = restYaw + HEAD_TURN_ADAPT_RATE * (headYaw - restYaw)
      this.baselineYaw = clamp(
        next,
        this.calibratedYaw - HEAD_TURN_BASELINE_MAX_DRIFT_DEG,
        this.calibratedYaw + HEAD_TURN_BASELINE_MAX_DRIFT_DEG,
      )
    }

    return {
      hasPose: true,
      isTurned,
      dYaw,
      restYaw,
      isCalibrating,
      calibrationSamples: this.calibrationSamples.length,
      heldMs: this.heldMs,
      fire,
      score: Math.abs(dYaw) / HEAD_TURN_YAW_LIMIT_DEG,
    }
  }
}
