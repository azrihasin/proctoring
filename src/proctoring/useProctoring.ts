import { useCallback, useEffect, useRef, useState } from 'react'
import { sendProctorEvent } from '@/api/proctorApi'
import { SHOW_FACE_CHECK_STATUS } from '@/constants/featureFlags'
import { STOP_UPLOAD_TIMEOUT_MS } from '@/constants/recording'
import { useCamera } from '@/hooks/useCamera'
import { useDebugLog } from '@/hooks/useDebugLog'
import { useLatestRef } from '@/hooks/useLatestRef'
import { useHostStopCommand } from '@/hooks/useParentMessenger'
import { useStrings } from '@/hooks/useStrings'
import { useTabSwitch } from '@/hooks/useTabSwitch'
import { useViolationRecorder } from '@/hooks/useViolationRecorder'
import { useWarningToasts } from '@/hooks/useWarningToasts'
import { sendEventToParent } from '@/lib/parentMessenger'
import { readDebugMode, readSessionParams } from '@/lib/urlParams'
import { useFaceProctoring } from '@/proctoring/useFaceProctoring'
import { useVisionDetection } from '@/proctoring/useVisionDetection'
import { ViolationLedger } from '@/proctoring/violationLedger'
import { VIOLATIONS } from '@/proctoring/violationTypes'
import type { OverlayFlags, ViolationType } from '@/types/proctoring'

const NO_OVERLAYS: OverlayFlags = { person: false, phone: false, eyes: false, headTurn: false, hands: false }

/**
 * The proctoring session: camera, detection, violation episodes, clips, host
 * messaging and the stop flow. The exam starts by itself once the camera and
 * models are ready; stopProctoring ends it for good.
 *
 * Every violation, whatever detected it, goes through addViolation: one log
 * line, toast, parent message, /event and clip per episode (see ViolationLedger).
 */
export function useProctoring() {
  const t = useStrings()
  const [isDebugMode] = useState(readDebugMode)
  const [{ sessionId }] = useState(readSessionParams)
  const [ledger] = useState(() => new ViolationLedger())

  const canvasRef = useRef<HTMLCanvasElement>(null)
  const isExamActiveRef = useRef(false)
  // Final once set: detection, recording and the camera stay off until reload.
  const proctoringStoppedRef = useRef(false)
  const [proctoringStopped, setProctoringStopped] = useState(false)
  const stopPromiseRef = useRef<Promise<void> | null>(null)
  const hasAutoStartedRef = useRef(false)

  // Debug overlays only control drawing on the canvas.
  const [overlays, setOverlays] = useState<OverlayFlags>(NO_OVERLAYS)
  const overlaysRef = useLatestRef(overlays)
  const toggleOverlay = useCallback((key: keyof OverlayFlags) => {
    setOverlays(prev => ({ ...prev, [key]: !prev[key] }))
  }, [])
  const [faceCheckStatus, setFaceCheckStatus] = useState('Wrong-face check: initializing…')

  const camera = useCamera(t)
  const { getMediaStream, getVideoElement, stopCamera, mediaStreamRef } = camera
  const { toasts, pushToast, dismissToast, clearToasts } = useWarningToasts()

  const getEpisodeRemainingMs = useCallback((type: ViolationType) => (
    isExamActiveRef.current ? ledger.episodeRemainingMs(type, Date.now()) : null
  ), [ledger])
  const { logEntries, appendLog, clearLog } = useDebugLog({ showCountdowns: isDebugMode, getEpisodeRemainingMs })

  const isStopped = useCallback(() => proctoringStoppedRef.current, [])
  const { recordedVideos, startViolationRecording, stopAllRecordings, waitForUploads } =
    useViolationRecorder({ ledger, sessionId, isStopped })

  // --- violations ------------------------------------------------------------

  /** Logs the violation and sends its /event, throttled per type. Returns true only if logged. */
  const logViolation = useCallback((type: ViolationType, score?: number): boolean => {
    if (!isExamActiveRef.current) return false
    if (!ledger.claimLogSlot(type, Date.now())) return false
    const meta = VIOLATIONS[type]
    appendLog(meta.logMessage(score), meta.logTimer ? type : undefined)
    if (sessionId) void sendProctorEvent(sessionId, meta.eventType, new Date())
    return true
  }, [ledger, appendLog, sessionId])

  /** Opens or extends the violation entry. Only a new episode is logged and notified. */
  const addViolation = useCallback((type: ViolationType, score?: number) => {
    if (!ledger.open(type, score, Date.now())) return
    if (!logViolation(type, score)) return
    // The toast follows ?lang=; the parent message stays English (host contract).
    pushToast(type, t.violations[type] ?? t.violations.default)
    sendEventToParent('violation', VIOLATIONS[type].eventType, VIOLATIONS[type].parentMessage)
  }, [ledger, logViolation, pushToast, t])

  const recordClip = useCallback((type: ViolationType, detectionTime = new Date()) => {
    const stream = getMediaStream()
    if (stream) startViolationRecording(stream, detectionTime, type)
  }, [getMediaStream, startViolationRecording])

  // MediaPipe violations (phone, faces, head turn, eyes).
  const handleDetectedViolation = useCallback((type: ViolationType, score: number) => {
    if (isExamActiveRef.current) recordClip(type)
    addViolation(type, score)
  }, [recordClip, addViolation])

  const detection = useVisionDetection({
    ledger,
    getVideo: getVideoElement,
    canvasRef,
    overlaysRef,
    onViolation: handleDetectedViolation,
  })
  const { modelsLoaded, stop: stopDetection, resetForExam, resetPhoneVerification } = detection

  useTabSwitch({
    isActiveRef: isExamActiveRef,
    onHidden: () => {
      const detectionTime = new Date()
      resetPhoneVerification()
      ledger.markSeen('tab_switch', Date.now())
      addViolation('tab_switch')
      recordClip('tab_switch', detectionTime)
    },
    onVisible: () => {
      if (ledger.end('tab_switch', Date.now())) resetPhoneVerification()
    },
  })

  // Live webcam vs. KYC selfie mismatch, handled like every other violation.
  const handleWrongFaceMismatch = useCallback((distance: number) => {
    if (!isExamActiveRef.current) return
    // A mismatch within WRONG_FACE_EPISODE_GAP_MS of the last one is the same
    // episode: no new clip, and addViolation extends the existing entry.
    const isNewEpisode = !ledger.isEpisodeOpen('wrong_face')
    ledger.markSeen('wrong_face', Date.now())
    if (isNewEpisode) recordClip('wrong_face')
    addViolation('wrong_face', distance)
  }, [ledger, recordClip, addViolation])

  // The wrong_face entry stays attached so a mismatch within the episode gap
  // extends it. The ledger sweep detaches it.
  const handleWrongFaceMatch = useCallback(() => {
    ledger.extend('wrong_face', Date.now())
  }, [ledger])

  useFaceProctoring({
    sessionId,
    enabled: !proctoringStopped,
    onMismatch: handleWrongFaceMismatch,
    onMatch: handleWrongFaceMatch,
    onStatus: SHOW_FACE_CHECK_STATUS && isDebugMode ? setFaceCheckStatus : undefined,
  })

  // --- start / stop ----------------------------------------------------------

  // Starts monitoring. No recording starts here; clips are recorded per violation.
  const startExam = useCallback(() => {
    const stream = getVideoElement()?.srcObject as MediaStream | null | undefined
    if (!stream) {
      console.error('Video stream not available for exam recording')
      return
    }
    mediaStreamRef.current = stream
    if (!stream.active) console.warn('Stream is not active')

    isExamActiveRef.current = true
    ledger.reset()
    clearLog()
    resetForExam()
  }, [getVideoElement, mediaStreamRef, ledger, clearLog, resetForExam])

  useEffect(() => {
    if (camera.webcamReady && modelsLoaded && !hasAutoStartedRef.current && !proctoringStoppedRef.current) {
      hasAutoStartedRef.current = true
      startExam()
    }
  }, [camera.webcamReady, modelsLoaded, startExam])

  /**
   * Permanently stops detection, wrong-face checks, recording and the camera.
   * In-progress clips are cut short but still uploaded; resolves once they are
   * done or after STOP_UPLOAD_TIMEOUT_MS. Repeat calls return the same promise.
   */
  const stopProctoring = useCallback((reason: string): Promise<void> => {
    if (stopPromiseRef.current) return stopPromiseRef.current

    const run = async () => {
      console.log(`[proctoring] stopping (${reason})`)
      // Set first so an in-flight detection cannot log, notify or start a clip.
      proctoringStoppedRef.current = true
      isExamActiveRef.current = false

      stopDetection()
      stopAllRecordings()
      // The recorders already hold their data. proctoringStopped also unmounts
      // <Webcam>, which releases its own stream.
      stopCamera()
      const canvas = canvasRef.current
      canvas?.getContext('2d')?.clearRect(0, 0, canvas.width, canvas.height)
      clearToasts()
      setProctoringStopped(true)

      await waitForUploads(STOP_UPLOAD_TIMEOUT_MS)
      ledger.reset()
      console.log('[proctoring] stopped')
    }

    stopPromiseRef.current = run()
    return stopPromiseRef.current
  }, [stopDetection, stopAllRecordings, stopCamera, clearToasts, waitForUploads, ledger])

  useEffect(() => {
    const handleBeforeUnload = () => {
      if (isExamActiveRef.current) void stopProctoring('page unload')
    }
    window.addEventListener('beforeunload', handleBeforeUnload)
    return () => window.removeEventListener('beforeunload', handleBeforeUnload)
  }, [stopProctoring])

  useHostStopCommand(() => stopProctoring('host request'))

  return {
    isDebugMode,
    sessionId,
    proctoringStopped,
    canvasRef,
    webcamRef: camera.webcamRef,
    webcamReady: camera.webcamReady,
    webcamError: camera.webcamError,
    handleUserMedia: camera.handleUserMedia,
    handleUserMediaError: camera.handleUserMediaError,
    toasts,
    dismissToast,
    logEntries,
    overlays,
    toggleOverlay,
    faceCheckStatus,
    recordedVideos,
  }
}
