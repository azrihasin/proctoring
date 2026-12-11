// Tait-Bryan angles from FaceLandmarker's column-major 4x4 facial transformation
// matrix (R[row][col] = data[col * 4 + row]).

const RAD_TO_DEG = 180 / Math.PI

/** +yaw = head turned to the subject's right. */
export function yawDegFromMatrix(m: ArrayLike<number>): number {
  return Math.atan2(m[2], Math.sqrt(m[6] * m[6] + m[10] * m[10])) * RAD_TO_DEG
}

/** +pitch = up. The sign is camera-dependent (see EyesOffScreenTracker). */
export function pitchDegFromMatrix(m: ArrayLike<number>): number {
  return Math.atan2(-m[6], m[10]) * RAD_TO_DEG
}
