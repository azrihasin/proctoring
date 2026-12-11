import { useCallback, useEffect, useRef, useState } from 'react'
import type Webcam from 'react-webcam'
import type { Strings } from '@/lib/i18n'

type CameraErrorStrings = Pick<Strings, 'cameraAccessDenied' | 'cameraNotFound' | 'cameraFailed'>

/** The candidate's webcam: the <Webcam> ref, its stream, readiness and errors. */
export function useCamera(strings: CameraErrorStrings) {
  const webcamRef = useRef<Webcam>(null)
  const mediaStreamRef = useRef<MediaStream | null>(null)
  const [webcamReady, setWebcamReady] = useState(false)
  const [webcamError, setWebcamError] = useState<string | null>(null)

  const getVideoElement = useCallback(() => webcamRef.current?.video, [])

  // Prefers the stored stream, falling back to the video element's srcObject.
  const getMediaStream = useCallback((): MediaStream | null => {
    if (mediaStreamRef.current) {
      if (mediaStreamRef.current.active) {
        return mediaStreamRef.current
      }
      console.warn('mediaStreamRef stream is not active')
    } else {
      console.warn('mediaStreamRef.current is null')
    }

    const stream = webcamRef.current?.video?.srcObject as MediaStream | null | undefined
    if (stream) {
      if (stream.active) {
        mediaStreamRef.current = stream
        return stream
      }
      console.warn('Stream from video element is not active')
    }

    console.error('No active stream found from any source')
    return null
  }, [])

  const handleUserMedia = useCallback((stream: MediaStream) => {
    mediaStreamRef.current = stream
    setWebcamReady(true)
    setWebcamError(null)
  }, [])

  const handleUserMediaError = useCallback((error: string | DOMException) => {
    console.error('Error initializing webcam:', error)
    const errorMessage = typeof error === 'string' ? error : error.message

    if (errorMessage.includes('NotAllowedError') || errorMessage.includes('Permission denied')) {
      setWebcamError(strings.cameraAccessDenied)
    } else if (errorMessage.includes('NotFoundError') || errorMessage.includes('No camera')) {
      setWebcamError(strings.cameraNotFound)
    } else {
      setWebcamError(strings.cameraFailed)
    }
    setWebcamReady(false)
  }, [strings])

  /** Turns the camera off. Unmounting <Webcam> also releases its own stream. */
  const stopCamera = useCallback(() => {
    mediaStreamRef.current?.getTracks().forEach(track => track.stop())
    mediaStreamRef.current = null
  }, [])

  useEffect(() => stopCamera, [stopCamera])

  return {
    webcamRef,
    mediaStreamRef,
    webcamReady,
    webcamError,
    getVideoElement,
    getMediaStream,
    handleUserMedia,
    handleUserMediaError,
    stopCamera,
  }
}
