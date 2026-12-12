/** Eyes-off-screen detection (head pose + iris gaze). Flip to true to re-enable. */
export const ENABLE_EYES_OFF_SCREEN = false

/** Left/right head turn from head yaw only (no iris gaze, no pitch). */
export const ENABLE_HEAD_TURN = true

/**
 * Phone detection also on a square around each hand, on top of the search and
 * follow squares (PhoneScanner). Costs the Hand Landmarker plus 1-2 extra object
 * detector runs every 300ms, and every frame while a phone is detected.
 */
export const ENABLE_PHONE_HAND_ZOOM = true

/** Debug badge with the live wrong-face checker status (needs ?debug=true). */
export const SHOW_FACE_CHECK_STATUS = false

/** Debug list of recorded violation clips with download buttons (needs ?debug=true). */
export const SHOW_RECORDED_VIDEOS_PANEL = false
