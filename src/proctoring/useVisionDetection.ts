import { useCallback, useEffect, useRef, useState, type RefObject } from 'react'
import { DETECTION_INTERVAL_MS } from '@/constants/thresholds'
import { useLatestRef } from '@/hooks/useLatestRef'
import { closeVisionModels, createVisionModels, warmUpVisionModels } from '@/proctoring/detectors/visionModels'
import { FrameAnalyzer } from '@/proctoring/frameAnalyzer'
import type { ViolationLedger } from '@/proctoring/violationLedger'
import type { OverlayFlags, ViolationType } from '@/types/proctoring'

type Params = {
  ledger: ViolationLedger
  getVideo: () => HTMLVideoElement | null | undefined
  canvasRef: RefObject<HTMLCanvasElement | null>
  overlaysRef: RefObject<OverlayFlags>
  onViolation: (type: ViolationType, score: number) => void
}

/**
 * Loads and warms up the MediaPipe models, then analyzes a frame every DETECTION_INTERVAL_MS
 * until stop() is called or the component unmounts.
 */
export function useVisionDetection({ ledger, getVideo, canvasRef, overlaysRef, onViolation }: Params) {
  const [modelsLoaded, setModelsLoaded] = useState(false)
  const analyzerRef = useRef<FrameAnalyzer | null>(null)
  const intervalRef = useRef<number | null>(null)
  const stoppedRef = useRef(false)
  const busyRef = useRef(false)
  const getVideoRef = useLatestRef(getVideo)
  const onViolationRef = useLatestRef(onViolation)

  useEffect(() => {
    let cancelled = false
    let models: Awaited<ReturnType<typeof createVisionModels>> | null = null

    const tick = () => {
      ledger.sweep(Date.now())

      // A cycle can exceed the interval; overlapping detectForVideo calls
      // would throw on non-monotonic timestamps.
      if (busyRef.current) return
      busyRef.current = true
      try {
        const video = getVideoRef.current()
        const canvas = canvasRef.current
        const analyzer = analyzerRef.current
        if (!video || video.readyState !== 4 || !canvas || !analyzer) return

        const { videoWidth, videoHeight } = video
        video.width = videoWidth
        video.height = videoHeight
        canvas.width = videoWidth
        canvas.height = videoHeight

        const ctx = canvas.getContext('2d')
        if (!ctx) return
        try {
          const fired = analyzer.analyze(video, ctx, overlaysRef.current, performance.now())
          for (const { type, score } of fired) onViolationRef.current(type, score)
        } catch (error) {
          console.error('Error during MediaPipe detection:', error)
        }
      } finally {
        busyRef.current = false
      }
    }

    createVisionModels()
      .then(async loaded => {
        // Warm-up failure is not fatal: the first exam frame compiles instead.
        await warmUpVisionModels(loaded, () => cancelled)
          .catch(error => console.warn('MediaPipe warm-up failed:', error))
        if (cancelled) {
          closeVisionModels(loaded)
          return
        }
        models = loaded
        analyzerRef.current = new FrameAnalyzer(loaded, ledger)
        setModelsLoaded(true)
        // Skipped if proctoring was stopped while the models loaded.
        if (!stoppedRef.current) {
          intervalRef.current = window.setInterval(tick, DETECTION_INTERVAL_MS)
        }
      })
      .catch(error => console.error('Error loading MediaPipe models:', error))

    return () => {
      cancelled = true
      if (intervalRef.current) {
        clearInterval(intervalRef.current)
        intervalRef.current = null
      }
      analyzerRef.current = null
      if (models) closeVisionModels(models)
    }
  }, [ledger, canvasRef, overlaysRef, getVideoRef, onViolationRef])

  /** Stops the loop for good; it does not restart. */
  const stop = useCallback(() => {
    stoppedRef.current = true
    if (intervalRef.current) {
      clearInterval(intervalRef.current)
      intervalRef.current = null
    }
  }, [])

  const resetForExam = useCallback(() => {
    analyzerRef.current?.resetForExam(Date.now())
  }, [])

  const resetPhoneVerification = useCallback(() => {
    analyzerRef.current?.resetPhoneVerification()
  }, [])

  return { modelsLoaded, stop, resetForExam, resetPhoneVerification }
}
