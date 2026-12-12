import { FaceDetector, FaceLandmarker, FilesetResolver, HandLandmarker, ObjectDetector } from '@mediapipe/tasks-vision'
import {
  FACE_DETECTOR_MIN_CONFIDENCE,
  FACE_DETECTOR_MIN_SUPPRESSION,
  FACE_DETECTOR_MODEL_URL,
  FACE_LANDMARKER_MODEL_URL,
  HAND_LANDMARKER_MIN_DETECTION_CONFIDENCE,
  HAND_LANDMARKER_MIN_PRESENCE_CONFIDENCE,
  HAND_LANDMARKER_MIN_TRACKING_CONFIDENCE,
  HAND_LANDMARKER_MODEL_URL,
  HAND_LANDMARKER_NUM_HANDS,
  MEDIAPIPE_WASM_URL,
  OBJECT_DETECTOR_MAX_RESULTS,
  OBJECT_DETECTOR_MODEL_URL,
} from '@/constants/models'
import { PHONE_LOW_LIGHT_SCORE_THRESHOLD, PHONE_SCORE_THRESHOLD } from '@/constants/thresholds'

/** Pause before each model's warm-up run, long enough for a frame to paint. */
const WARM_UP_PAUSE_MS = 50

export type VisionModels = {
  faceDetector: FaceDetector
  objectDetector: ObjectDetector
  faceLandmarker: FaceLandmarker
  handLandmarker: HandLandmarker
}

/**
 * Loads the four MediaPipe models (GPU delegate, VIDEO mode) in parallel, so
 * their downloads (~24MB, EfficientDet-Lite2 alone 12MB) overlap. If any fails,
 * the ones that loaded are closed and the first error is thrown.
 */
export async function createVisionModels(): Promise<VisionModels> {
  const vision = await FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_URL)

  const results = await Promise.allSettled([
    FaceDetector.createFromOptions(vision, {
      baseOptions: { modelAssetPath: FACE_DETECTOR_MODEL_URL, delegate: 'GPU' },
      runningMode: 'VIDEO',
      minDetectionConfidence: FACE_DETECTOR_MIN_CONFIDENCE,
      minSuppressionThreshold: FACE_DETECTOR_MIN_SUPPRESSION,
    }),
    ObjectDetector.createFromOptions(vision, {
      baseOptions: { modelAssetPath: OBJECT_DETECTOR_MODEL_URL, delegate: 'GPU' },
      runningMode: 'VIDEO',
      // The lower of the two: findPhone applies the one for the current light.
      scoreThreshold: Math.min(PHONE_SCORE_THRESHOLD, PHONE_LOW_LIGHT_SCORE_THRESHOLD),
      maxResults: OBJECT_DETECTOR_MAX_RESULTS,
    }),
    FaceLandmarker.createFromOptions(vision, {
      baseOptions: { modelAssetPath: FACE_LANDMARKER_MODEL_URL, delegate: 'GPU' },
      runningMode: 'VIDEO',
      numFaces: 1,
      outputFaceBlendshapes: true,
      outputFacialTransformationMatrixes: true,
    }),
    // Run only while a phone candidate is detected or tracked (and continuously
    // for the debug hand overlay), never as a violation of its own.
    HandLandmarker.createFromOptions(vision, {
      baseOptions: { modelAssetPath: HAND_LANDMARKER_MODEL_URL, delegate: 'GPU' },
      runningMode: 'VIDEO',
      numHands: HAND_LANDMARKER_NUM_HANDS,
      minHandDetectionConfidence: HAND_LANDMARKER_MIN_DETECTION_CONFIDENCE,
      minHandPresenceConfidence: HAND_LANDMARKER_MIN_PRESENCE_CONFIDENCE,
      minTrackingConfidence: HAND_LANDMARKER_MIN_TRACKING_CONFIDENCE,
    }),
  ])

  const [face, object, landmarker, hand] = results
  if (face.status === 'fulfilled' && object.status === 'fulfilled' &&
      landmarker.status === 'fulfilled' && hand.status === 'fulfilled') {
    return {
      faceDetector: face.value,
      objectDetector: object.value,
      faceLandmarker: landmarker.value,
      handLandmarker: hand.value,
    }
  }
  for (const result of results) {
    if (result.status === 'fulfilled') result.value.close()
  }
  throw results.find(result => result.status === 'rejected')?.reason
}

/**
 * Runs each model once on a small blank frame so the GPU delegate compiles its
 * shaders now, not on the first exam frame. The first run costs ~0.6-1.3s per
 * model on a browser without a shader cache (a candidate's first exam), ~0.1-0.2s
 * with one, and blocks the main thread either way. Pauses between models so the
 * page can paint in between (a 0ms timeout does not reliably let a frame through).
 * Afterwards the first real frame costs ~10-30ms.
 *
 * Covers the Hand Landmarker too, which otherwise compiles mid-exam on the first
 * phone candidate. A blank frame has no face or hand, so VIDEO-mode tracking
 * starts empty. Stops early (models left open) when isCancelled returns true.
 */
export async function warmUpVisionModels(models: VisionModels, isCancelled: () => boolean): Promise<void> {
  const frame = document.createElement('canvas')
  frame.width = 64
  frame.height = 64
  frame.getContext('2d')?.fillRect(0, 0, frame.width, frame.height)

  const detectors = [models.faceDetector, models.objectDetector, models.faceLandmarker, models.handLandmarker]
  for (const detector of detectors) {
    await new Promise(resolve => setTimeout(resolve, WARM_UP_PAUSE_MS))
    if (isCancelled()) return
    // Timestamps only have to increase per model; the detection loop's later
    // performance.now() values are larger than this one.
    detector.detectForVideo(frame, performance.now())
  }
}

export function closeVisionModels(models: VisionModels): void {
  models.faceDetector.close()
  models.objectDetector.close()
  models.faceLandmarker.close()
  models.handLandmarker.close()
}
