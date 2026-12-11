// ---------------------------------------------------------------------------
// Episodes and cooldowns
// ---------------------------------------------------------------------------

/**
 * Minimum gap between /event sends and clip uploads for the same violation type.
 * Detection re-fires every frame (~10/s) while a violation is visible.
 */
export const VIOLATION_COOLDOWN_MS = 30000

/**
 * A violation is one episode until it has been absent for longer than this, so
 * a brief dropout (face turning, phone leaving the frame) does not produce a
 * duplicate event or clip.
 */
export const EPISODE_GAP_MS = 3000

/**
 * Episode gap for wrong_face. Mismatch readings arrive once a second and the
 * checker needs several readings to flip state, so the generic gap would turn
 * every match/mismatch flip of a borderline candidate into a new incident.
 */
export const WRONG_FACE_EPISODE_GAP_MS = 60000

/** A violation entry spans this long before the detection and after its last frame. */
export const VIOLATION_ENTRY_PADDING_MS = 10000

// ---------------------------------------------------------------------------
// Detection loop
// ---------------------------------------------------------------------------

/** 10 FPS. */
export const DETECTION_INTERVAL_MS = 100

/** How often the detection cycle time is written to console.debug. */
export const DETECTION_TIMING_LOG_INTERVAL_MS = 3000

// ---------------------------------------------------------------------------
// Faces (BlazeFace)
// ---------------------------------------------------------------------------

/** Time-based rather than frame-based, since the loop can run slower than 100ms. */
export const FACE_NOT_VISIBLE_THRESHOLD_MS = 150
export const MULTIPLE_FACES_THRESHOLD_MS = 150

/**
 * The first camera frames are often dark or unfocused. face_not_visible is armed
 * once a face has been seen or this much time has passed since exam start.
 */
export const FACE_NOT_VISIBLE_STARTUP_GRACE_MS = 3000

// ---------------------------------------------------------------------------
// Phone (ObjectDetector)
// ---------------------------------------------------------------------------

export const PHONE_SCORE_THRESHOLD = 0.42
/** Consecutive phone frames before a phone violation fires. */
export const PHONE_REQUIRED_CONSECUTIVE_FRAMES = 2
/** Minimum time between repeat phone triggers. */
export const PHONE_DEBOUNCE_MS = 800

// ---------------------------------------------------------------------------
// Head turn (FaceLandmarker yaw)
// ---------------------------------------------------------------------------

/**
 * Reading anywhere on a laptop screen moves the head ~5-15 deg; looking at notes,
 * a phone or a second monitor takes ~30-60 deg.
 */
export const HEAD_TURN_YAW_LIMIT_DEG = 25
/** Hysteresis: once turned, the head stays turned until back under this angle. */
export const HEAD_TURN_RELEASE_DEG = 20
/** Accumulated turned-away time before the violation fires. */
export const HEAD_TURN_HOLD_MS = 1000
/** Longest frame gap counted toward the hold, so a stalled loop cannot jump it. */
export const HEAD_TURN_MAX_FRAME_STEP_MS = 250
/**
 * The hold accumulator only clears after facing the screen for this long, so a
 * detector flicker pauses it instead of restarting it.
 */
export const HEAD_TURN_RESET_GRACE_MS = 500
/** Resting yaw is the median of the first ~1s of frames. */
export const HEAD_TURN_CALIBRATION_SAMPLES = 10
/** Keeps a pose that was turned during calibration from becoming "facing the screen". */
export const HEAD_TURN_BASELINE_SEED_CLAMP_DEG = 10
/**
 * After calibration the resting yaw adapts slowly, only from frames inside the
 * adapt zone, and never further than MAX_DRIFT from the calibrated value, so it
 * cannot be crept sideways to hide a turn.
 */
export const HEAD_TURN_ADAPT_ZONE_DEG = 12
export const HEAD_TURN_ADAPT_RATE = 0.03
export const HEAD_TURN_BASELINE_MAX_DRIFT_DEG = 10
/** Resting yaw is recalibrated after the single-face view has been gone this long. */
export const HEAD_TURN_BASELINE_RESET_MS = 10000

// ---------------------------------------------------------------------------
// Eyes off screen (FaceLandmarker head pose + gaze blendshapes)
//
// Targets sustained, gross look-aways, not natural glances. Head angles are in
// degrees; gaze values are blendshape scores. Holds and limits are split by
// direction: up is lenient (browser chrome sits at the top of the screen), down
// is strict (desk notes, phone in the lap).
// ---------------------------------------------------------------------------

export const EYES_OFF_SCREEN_HORIZONTAL_MS = 1500
export const EYES_OFF_SCREEN_UP_MS = 2000
export const EYES_OFF_SCREEN_DOWN_MS = 800
/** A score well past 1.0 is unambiguous and fires after a shorter hold. */
export const EYES_GROSS_LOOK_AWAY_SCORE = 1.4
export const EYES_OFF_SCREEN_GROSS_MS = 600
export const EYES_HEAD_YAW_LIMIT_DEG = 30
/**
 * Gaze deviation that alone equals one unit of look-away. gazeH sums two
 * blendshapes (~-2..2) while gazeV takes a single-eye max (~-1..1).
 */
export const EYES_GAZE_HORIZONTAL_LOOK_AWAY = 0.6
export const EYES_HEAD_PITCH_UP_LIMIT_DEG = 50
export const EYES_HEAD_PITCH_DOWN_LIMIT_DEG = 20
export const EYES_GAZE_UP_LOOK_AWAY = 1.0
/**
 * Looking at the bottom of the screen is an eye drop of ~0.3-0.5; reading the
 * desk also needs head-down or an extreme eye drop.
 */
export const EYES_GAZE_DOWN_LOOK_AWAY = 0.65
/**
 * Gaze blendshapes read as "down" while the lids are closed. Kept strict because
 * a steep down-gaze also droops the lids (~0.3-0.5).
 */
export const EYES_CLOSED_BLINK_SCORE = 0.7
/** The look-away hold resets only after reading on-screen for this long. */
export const EYES_ON_RESET_GRACE_MS = 500
export const EYES_BASELINE_RESET_AFTER_NO_FACE_MS = 10000
/**
 * Seed clamps keep a look-away pose at calibration from becoming the on-screen
 * reference; normal camera offsets fall inside them.
 */
export const EYES_BASELINE_SEED_YAW_CLAMP_DEG = 15
export const EYES_BASELINE_SEED_PITCH_CLAMP_DEG = 15
export const EYES_BASELINE_SEED_GAZE_H_CLAMP = 0.3
export const EYES_BASELINE_SEED_GAZE_V_CLAMP = 0.25
/** Baseline EMA rate, applied only while clearly on-screen. */
export const EYES_BASELINE_ADAPT_RATE = 0.03

// ---------------------------------------------------------------------------
// Wrong face (face-api.js, KYC selfie vs webcam)
// ---------------------------------------------------------------------------

/**
 * face-api descriptors are compared with Euclidean distance (the metric
 * FaceMatcher uses). Smaller distance = more similar. Same person is typically
 * < 0.5, a different person is typically > 0.6. Cosine similarity is NOT a
 * reliable metric here because the descriptors are not normalized: different
 * people routinely score 0.85-0.95, so a mismatch would never be flagged.
 * 0.6 is face-api's same-person boundary (the dlib model was trained to keep
 * each identity within a 0.6 radius), so the same candidate with a turned head,
 * different lighting or an older KYC photo often lands just above it. For
 * flagging a DIFFERENT person, mismatch sits above that with a buffer:
 * borderline 0.6-0.7 readings are not penalized. Tune with real distances.
 */
export const DISTANCE_THRESHOLD = 0.7 // above => mismatch
/** Consecutive mismatching ticks required to open an incident. */
export const GRACE_OPEN_COUNT = 5
/** Consecutive matching ticks required to resolve it. */
export const RESOLVE_COUNT = 3
/** One comparison per second. */
export const TICK_INTERVAL_MS = 1000
/**
 * After the tab becomes visible again, wait this long before comparing. While
 * hidden, comparisons are skipped entirely: that period is already covered by
 * the tab_switch violation, and readings are slowed (tfjs readback ~1s/op).
 */
export const VISIBLE_RESUME_GRACE_MS = 3000
