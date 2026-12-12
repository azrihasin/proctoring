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

// Face covered by the candidate's own hand (FaceOcclusionTracker): not
// face_not_visible. Pilot feedback: rubbing the eyes or the face in the hands
// was reported as "Wajah Tidak Kelihatan".

/** Each side of the last seen face box is pushed out by this fraction of its size. */
export const FACE_OCCLUSION_BOX_EXPANSION = 0.25
/** Hand landmarks (of 21) inside that box that count as covering the face; the palm centre inside also counts. */
export const FACE_OCCLUSION_MIN_LANDMARKS = 5
/** The last face position is only trusted for this long after the face was last visible (or covered). */
export const FACE_OCCLUSION_ANCHOR_MAX_AGE_MS = 5000
/** The face still counts as covered this long after the hand landmarker last saw the hand over it. */
export const FACE_OCCLUSION_GRACE_MS = 1000
/** Covered longer than this without the face showing, it is reported as face_not_visible again. */
export const FACE_OCCLUSION_MAX_MS = 30000

// ---------------------------------------------------------------------------
// Phone (ObjectDetector)
// ---------------------------------------------------------------------------

/**
 * Kept low on purpose: a higher threshold misses real phones on weak webcams or
 * in poor light. False positives (e.g. gaming-chair parts) are rejected by the
 * hand verification below instead.
 */
export const PHONE_SCORE_THRESHOLD = 0.42
/**
 * Phone score threshold while the frame is low light (LowLightEnhancer
 * active). In a dark room the phone scores lower even after brightening, and
 * the hand verification still filters the extra candidates.
 */
export const PHONE_LOW_LIGHT_SCORE_THRESHOLD = 0.3
/** Minimum time between repeat phone triggers. */
export const PHONE_DEBOUNCE_MS = 800

// Where the object detector looks (PhoneScanner): square crops, because it
// squashes a whole 16:9 frame to a square, which shrinks and distorts a phone.

/** Frames at least this wide (width / height) are searched as a left and a right square, in turns. */
export const PHONE_SQUARE_SPLIT_MIN_ASPECT = 1.15
/** Side of the square around a phone seen recently, as a multiple of its longer side. */
export const PHONE_FOLLOW_SPAN = 2.5
/** Smallest follow square, as a fraction of the frame's shorter side. */
export const PHONE_FOLLOW_MIN_SIDE = 0.5

// Hand zoom: one more pass on a square around each hand.

/** Zoom square side as a multiple of the hand landmarks' extent (a held phone reaches past the hand). */
export const PHONE_HAND_ZOOM_HAND_SPAN = 3
/** Smallest zoom square, as a fraction of the frame's shorter side (keeps context for a small hand). */
export const PHONE_HAND_ZOOM_MIN_SIDE = 0.35
/** Two hands' squares become one when that square is at most this much larger than the bigger one. */
export const PHONE_HAND_ZOOM_MERGE_GROWTH = 1.3
/** With no phone detected or tracked, hands are found and zoomed this often (every frame otherwise). */
export const PHONE_HAND_ZOOM_IDLE_INTERVAL_MS = 300
/** Boxes from two squares at this IoU or more are the same object; the higher score is kept. */
export const PHONE_CANDIDATE_MERGE_IOU = 0.5

// Hand verification (PhoneVerifier). Distances are in "hand scales": the
// wrist-to-middle-knuckle length of the hand, so they do not depend on how far
// the candidate sits from the camera.

/** Each side of the phone box is pushed out by this fraction of its size before landmarks are tested. */
export const PHONE_BOX_EXPANSION = 0.15
/** Landmarks inside the expanded box (with at least one fingertip) that count as holding it. */
export const PHONE_HELD_MIN_LANDMARKS = 4
/** Landmarks inside the expanded box that count as holding it when the palm centre is inside too. */
export const PHONE_PALM_MIN_LANDMARKS = 3
/** A hand within this many hand scales of the box is near it (not holding, not away). */
export const PHONE_HAND_NEAR_DISTANCE = 1.0
/**
 * A hand this close to the box without a clear grip is touching it: it counts
 * neither for nor against holding, because the fingers behind a phone are
 * guessed by the hand model.
 */
export const PHONE_HAND_TOUCH_DISTANCE = 0.25

// Tracking: phone candidates keep one id across frames.

/** A candidate continues a track at this IoU or more... */
export const PHONE_TRACK_IOU_MIN = 0.3
/** ...or when its centre moved less than this fraction of the larger box diagonal. */
export const PHONE_TRACK_CENTER_MAX = 0.6
/** A track not seen for this long is dropped with its history. */
export const PHONE_TRACK_MAX_MISSING_MS = 1500

// Hand-object movement. It can only strengthen or weaken evidence; a phone
// held still is judged on contact alone.

export const PHONE_MOTION_WINDOW_MS = 1000
/** Path length (fraction of the frame diagonal) below which a box or hand counts as still. */
export const PHONE_MOTION_MIN_PATH = 0.02
/** Cosine of hand vs object displacement at or above which they move together. */
export const PHONE_MOTION_CORRELATION_MIN = 0.6
/** Spread of the hand-to-object offset (hand scales) at or below which their relative position is stable. */
export const PHONE_RELATIVE_STABILITY_MAX = 0.35
/** The hand travelled this far (frame diagonal) while the object stayed still: they are not attached. */
export const PHONE_DECOUPLED_HAND_PATH = 0.06

// Temporal verification (PhoneAlertGate), per tracked object, on the hand
// evidence above rather than on raw detections. EfficientDet-Lite2 at 0.42
// finds a held phone on only some frames, so the gate counts held frames, not
// detections: missed frames cost nothing as long as the held ones add up.

export const PHONE_VERIFY_WINDOW_MS = 1500
/**
 * Held observations (object detected, hand holding it) needed in the window.
 * 2 on separate frames is as fast as the detector-only gate was; hand contact
 * is what keeps background objects out, not the frame count.
 */
export const PHONE_VERIFY_MIN_HELD = 2
/** First to last held observation must span at least this long: two separate frames (~100ms apart, with jitter). */
export const PHONE_VERIFY_MIN_SPAN_MS = 50

/**
 * Share of the window's observations with hand evidence (held / near / away)
 * that must show the phone held. Frames without usable hand landmarks count
 * neither way.
 */
export const PHONE_VERIFY_HELD_RATIO = 0.7
/** Observations in the window before an object can be rejected as background. */
export const PHONE_VERIFY_MIN_OBSERVATIONS = 5
/** Share with hands visible but away from the object that marks it as background. */
export const PHONE_BACKGROUND_RATIO = 0.7
/** Share with no hand landmarks that makes the object uncertain. */
export const PHONE_UNCERTAIN_RATIO = 0.5

/** Hand Landmarker rate in debug mode with the hand overlay on and no phone candidate. */
export const HAND_LANDMARKER_DEBUG_INTERVAL_MS = 100

// Low light (LowLightEnhancer): in a dark room the phone frame is brightened
// (auto-levels) before the object detector and hand landmarker see it.
// Simulated on COCO phone photos with EfficientDet-Lite2: at mean luma 0.14,
// phones caught 52% -> 63% (68% with the 0.30 threshold; 68% in normal light).

/** Mean frame luma (0..1) below which the frame counts as low light. */
export const LOW_LIGHT_ENTER_LUMA = 0.3
/** Mean frame luma above which it stops counting as low light (hysteresis). */
export const LOW_LIGHT_EXIT_LUMA = 0.35
/** Upper limit on the brightening gain; more mostly amplifies sensor noise. */
export const LOW_LIGHT_MAX_GAIN = 4
/** How often the frame brightness is measured. */
export const LOW_LIGHT_SAMPLE_INTERVAL_MS = 500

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
