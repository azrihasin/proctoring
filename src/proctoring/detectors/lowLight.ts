import {
  LOW_LIGHT_ENTER_LUMA,
  LOW_LIGHT_EXIT_LUMA,
  LOW_LIGHT_MAX_GAIN,
  LOW_LIGHT_SAMPLE_INTERVAL_MS,
} from '@/constants/thresholds'

/** Size of the downscaled copy the brightness is measured on. */
const SAMPLE_WIDTH = 64
const SAMPLE_HEIGHT = 36
/** Below this gain the frame is passed through unchanged. */
const MIN_USEFUL_GAIN = 1.05

export type LowLightReading = {
  /** Mean luma (0..1) of the last sample; null before the first one. */
  luma: number | null
  /** The frame counts as low light: brightened, and the low-light phone threshold applies. */
  active: boolean
  /** Brightening gain applied to the phone models' frame (1 = unchanged). */
  gain: number
}

/**
 * Brightens dark frames for the phone pipeline (object detector and hand
 * landmarker). EfficientDet-Lite2 loses phones in a dark room: in a simulation
 * on COCO phone photos, phones caught at 0.42 fell from 68% in normal light to
 * 52% at mean luma 0.14 and 39% at 0.08. Auto-levels brings that back to 63% and
 * 51%. A gamma lift was worse than nothing (it amplifies the shadow noise).
 *
 * Auto-levels: the luma 1st..99th percentile of a small sample is stretched to
 * the full range, a per-channel affine map y = gain * (x - lo), capped at
 * LOW_LIGHT_MAX_GAIN. It runs on the GPU as a canvas filter (contrast then
 * brightness) and falls back to a lookup table where ctx.filter is missing.
 *
 * The brightened frame has the same size as the video, so boxes and landmarks
 * stay in video pixels. The face models keep the raw frame.
 */
export class LowLightEnhancer {
  private sampleCtx: CanvasRenderingContext2D | null = null
  private outputCanvas: HTMLCanvasElement | null = null
  private outputCtx: CanvasRenderingContext2D | null = null
  private lastSampleAt = -Infinity
  private reading: LowLightReading = { luma: null, active: false, gain: 1 }
  private lo = 0

  get state(): LowLightReading {
    return this.reading
  }

  /**
   * The image the phone models should see this frame: the video itself, or a
   * brightened copy of it while the frame is low light.
   */
  frame(video: HTMLVideoElement, timestampMs: number): HTMLVideoElement | HTMLCanvasElement {
    if (timestampMs - this.lastSampleAt >= LOW_LIGHT_SAMPLE_INTERVAL_MS) {
      this.lastSampleAt = timestampMs
      this.measure(video)
    }
    if (!this.reading.active || this.reading.gain < MIN_USEFUL_GAIN) return video
    return this.brighten(video) ?? video
  }

  private measure(video: HTMLVideoElement): void {
    if (!this.sampleCtx) {
      const canvas = document.createElement('canvas')
      canvas.width = SAMPLE_WIDTH
      canvas.height = SAMPLE_HEIGHT
      this.sampleCtx = canvas.getContext('2d', { willReadFrequently: true })
      if (!this.sampleCtx) return
    }
    let data: Uint8ClampedArray
    try {
      this.sampleCtx.drawImage(video, 0, 0, SAMPLE_WIDTH, SAMPLE_HEIGHT)
      data = this.sampleCtx.getImageData(0, 0, SAMPLE_WIDTH, SAMPLE_HEIGHT).data
    } catch {
      return
    }

    const histogram = new Uint32Array(256)
    let sum = 0
    for (let i = 0; i < data.length; i += 4) {
      const y = Math.round(0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2])
      histogram[y]++
      sum += y
    }
    const pixels = data.length / 4
    const luma = sum / pixels / 255
    const lo = percentile(histogram, pixels, 0.01) / 255
    const hi = percentile(histogram, pixels, 0.99) / 255

    const active = this.reading.active ? luma < LOW_LIGHT_EXIT_LUMA : luma < LOW_LIGHT_ENTER_LUMA
    // lo is capped so the contrast() factor below stays finite.
    this.lo = Math.min(lo, 0.25)
    const gain = active ? Math.min(LOW_LIGHT_MAX_GAIN, Math.max(1, 1 / Math.max(hi - this.lo, 1e-3))) : 1
    this.reading = { luma, active, gain }
  }

  private brighten(video: HTMLVideoElement): HTMLCanvasElement | null {
    const { videoWidth: width, videoHeight: height } = video
    if (!this.outputCanvas) {
      this.outputCanvas = document.createElement('canvas')
      this.outputCtx = this.outputCanvas.getContext('2d', { willReadFrequently: !supportsFilter() })
    }
    const canvas = this.outputCanvas
    const ctx = this.outputCtx
    if (!ctx || !width || !height) return null
    if (canvas.width !== width) canvas.width = width
    if (canvas.height !== height) canvas.height = height

    const { gain } = this.reading
    const lo = this.lo
    if (supportsFilter()) {
      // contrast(c): (x - 0.5) * c + 0.5, then brightness(b): x * b, which is
      // gain * (x - lo) for c = 1 / (1 - 2 lo) and b = gain * (1 - 2 lo).
      const c = 1 / (1 - 2 * lo)
      const b = gain * (1 - 2 * lo)
      ctx.filter = `contrast(${c.toFixed(4)}) brightness(${b.toFixed(4)})`
      ctx.drawImage(video, 0, 0, width, height)
      ctx.filter = 'none'
      return canvas
    }

    ctx.drawImage(video, 0, 0, width, height)
    const image = ctx.getImageData(0, 0, width, height)
    const lut = new Uint8ClampedArray(256)
    for (let v = 0; v < 256; v++) lut[v] = Math.round(gain * (v - lo * 255))
    const px = image.data
    for (let i = 0; i < px.length; i += 4) {
      px[i] = lut[px[i]]
      px[i + 1] = lut[px[i + 1]]
      px[i + 2] = lut[px[i + 2]]
    }
    ctx.putImageData(image, 0, 0)
    return canvas
  }
}

let filterSupport: boolean | null = null

/** Canvas 2D ctx.filter (missing in some Safari versions). */
function supportsFilter(): boolean {
  if (filterSupport === null) {
    const ctx = document.createElement('canvas').getContext('2d')
    filterSupport = !!ctx && typeof ctx.filter === 'string'
  }
  return filterSupport
}

/** Smallest luma value with at least `fraction` of the pixels at or below it. */
function percentile(histogram: Uint32Array, total: number, fraction: number): number {
  const target = total * fraction
  let count = 0
  for (let v = 0; v < 256; v++) {
    count += histogram[v]
    if (count >= target) return v
  }
  return 255
}
