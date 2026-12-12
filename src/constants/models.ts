// MediaPipe Tasks Vision runtime and models. The WASM version must match the
// @mediapipe/tasks-vision package version.

export const MEDIAPIPE_WASM_URL =
  'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.22-rc.20250304/wasm'

/** Face count for multiple_faces and face_not_visible. */
export const FACE_DETECTOR_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite'
export const FACE_DETECTOR_MIN_CONFIDENCE = 0.6
export const FACE_DETECTOR_MIN_SUPPRESSION = 0.5

/**
 * EfficientDet-Lite2 is the most accurate variant MediaPipe hosts; smaller ones
 * score real phones below threshold on weak webcams or in poor light.
 */
export const OBJECT_DETECTOR_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite2/float16/1/efficientdet_lite2.tflite'
export const OBJECT_DETECTOR_MAX_RESULTS = 10
/** EfficientDet-Lite2's input side in pixels; hand zoom crops are drawn at this size. */
export const OBJECT_DETECTOR_INPUT_SIZE = 448

/**
 * Hand landmarks for phone verification: a phone candidate only counts when a
 * hand is holding it.
 */
export const HAND_LANDMARKER_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task'
export const HAND_LANDMARKER_NUM_HANDS = 2
export const HAND_LANDMARKER_MIN_DETECTION_CONFIDENCE = 0.5
export const HAND_LANDMARKER_MIN_PRESENCE_CONFIDENCE = 0.5
export const HAND_LANDMARKER_MIN_TRACKING_CONFIDENCE = 0.5

/** Head pose (transformation matrix) and gaze (blendshapes) for head_turned and eyes_off_screen. */
export const FACE_LANDMARKER_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task'

/** face-api.js weights for the wrong-face check, served from public/models. */
export const FACE_API_MODEL_URL = '/models'
