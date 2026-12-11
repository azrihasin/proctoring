import { FaceDetector, FaceLandmarker, FilesetResolver, ObjectDetector } from '@mediapipe/tasks-vision'
import {
  FACE_DETECTOR_MIN_CONFIDENCE,
  FACE_DETECTOR_MIN_SUPPRESSION,
  FACE_DETECTOR_MODEL_URL,
  FACE_LANDMARKER_MODEL_URL,
  MEDIAPIPE_WASM_URL,
  OBJECT_DETECTOR_MAX_RESULTS,
  OBJECT_DETECTOR_MODEL_URL,
} from '@/constants/models'
import { PHONE_SCORE_THRESHOLD } from '@/constants/thresholds'

export type VisionModels = {
  faceDetector: FaceDetector
  objectDetector: ObjectDetector
  faceLandmarker: FaceLandmarker
}

/** Loads the three MediaPipe models (GPU delegate, VIDEO mode). */
export async function createVisionModels(): Promise<VisionModels> {
  const vision = await FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_URL)

  const faceDetector = await FaceDetector.createFromOptions(vision, {
    baseOptions: { modelAssetPath: FACE_DETECTOR_MODEL_URL, delegate: 'GPU' },
    runningMode: 'VIDEO',
    minDetectionConfidence: FACE_DETECTOR_MIN_CONFIDENCE,
    minSuppressionThreshold: FACE_DETECTOR_MIN_SUPPRESSION,
  })

  const objectDetector = await ObjectDetector.createFromOptions(vision, {
    baseOptions: { modelAssetPath: OBJECT_DETECTOR_MODEL_URL, delegate: 'GPU' },
    runningMode: 'VIDEO',
    scoreThreshold: PHONE_SCORE_THRESHOLD,
    maxResults: OBJECT_DETECTOR_MAX_RESULTS,
  })

  const faceLandmarker = await FaceLandmarker.createFromOptions(vision, {
    baseOptions: { modelAssetPath: FACE_LANDMARKER_MODEL_URL, delegate: 'GPU' },
    runningMode: 'VIDEO',
    numFaces: 1,
    outputFaceBlendshapes: true,
    outputFacialTransformationMatrixes: true,
  })

  return { faceDetector, objectDetector, faceLandmarker }
}

export function closeVisionModels(models: VisionModels): void {
  models.faceDetector.close()
  models.objectDetector.close()
  models.faceLandmarker.close()
}
