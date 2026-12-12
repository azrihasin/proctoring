/** One toast per logged violation, so the toast, parent message and API event tally. */
export const MAX_VISIBLE_TOASTS = 1
export const TOAST_DURATION_MS = 2000

/** The debug log keeps the newest entries only. */
export const MAX_LOG_ENTRIES = 100

/** Refresh rate of the debug log countdowns and clip progress bars. */
export const UI_TICK_MS = 200

/**
 * Whether the webcam is shown mirrored. The detection canvas copies the video's
 * flip so debug overlays stay aligned; the models always see the raw frame.
 */
export const WEBCAM_MIRRORED = false
