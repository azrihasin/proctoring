import { useCallback, useEffect, useRef, useState } from 'react'
import { uploadViolationClip } from '@/api/proctorApi'
import {
  MIN_CLIP_BYTES,
  RECORDER_TIMESLICE_MS,
  VIDEO_BITS_PER_SECOND,
  VIOLATION_CLIP_DURATION_MS,
} from '@/constants/recording'
import { useLatestRef } from '@/hooks/useLatestRef'
import { getBestMimeType, extFromMimeType, isStreamRecordable } from '@/lib/media'
import { fixWebmMetadata } from '@/lib/utils'
import type { ViolationLedger } from '@/proctoring/violationLedger'
import { getClipFilename, VIOLATIONS } from '@/proctoring/violationTypes'
import type { ViolationType } from '@/types/proctoring'
import type { RecordedVideo, SavedVideo, VideoExt } from '@/types/recording'

/** A clip that is recording or being finalized. */
type ActiveClip = {
  recorder: MediaRecorder
  mimeType: string
  chunks: Blob[]
  detectionTime: Date
  /** Id of the pending entry in recordedVideos. */
  pendingId: string
  timeoutId: number | null
  /** onerror already released the clip; onstop must not finalize it. */
  failed: boolean
}

type Params = {
  ledger: ViolationLedger
  sessionId: string | null
  /** Proctoring was stopped for good: no new clips. */
  isStopped: () => boolean
}

const newVideoId = () => `${Date.now()}_${Math.random().toString(36).slice(2, 11)}`

/**
 * Records one VIOLATION_CLIP_DURATION_MS clip per violation episode and uploads
 * it. One MediaRecorder per type, so types can record the same stream concurrently.
 */
export function useViolationRecorder({ ledger, sessionId, isStopped }: Params) {
  const [recordedVideos, setRecordedVideos] = useState<RecordedVideo[]>([])
  const clipsRef = useRef<Map<ViolationType, ActiveClip>>(new Map())
  // One promise per clip, settled after its finalize + upload.
  const pendingUploadsRef = useRef<Set<Promise<void>>>(new Set())
  const sessionIdRef = useLatestRef(sessionId)

  // --- recordedVideos list -------------------------------------------------

  // Placeholder shown while the clip records; filled in by finalizeVideo or failVideo.
  const addPendingVideo = useCallback((filename: string, ext: VideoExt): string => {
    const id = newVideoId()
    setRecordedVideos(prev => [...prev, {
      id,
      filename,
      blob: undefined,
      mime: '',
      ext,
      converted: false,
      timestamp: new Date(),
      type: 'violation',
      size: 0,
      status: 'pending',
      recordingStartedAt: Date.now(),
      recordingDurationMs: VIOLATION_CLIP_DURATION_MS,
    }])
    return id
  }, [])

  const finalizeVideo = useCallback((id: string, saved: SavedVideo, filename: string) => {
    setRecordedVideos(prev => prev.map(v => v.id !== id ? v : {
      ...v,
      filename,
      blob: saved.blob,
      mime: saved.mime,
      ext: saved.ext,
      converted: saved.converted,
      size: saved.blob.size,
      mp4Blob: saved.converted && saved.ext === 'mp4' ? saved.blob : undefined,
      status: 'ready',
    }))
  }, [])

  const failVideo = useCallback((id: string) => {
    setRecordedVideos(prev => prev.map(v => (v.id === id ? { ...v, status: 'failed' } : v)))
  }, [])

  // --- clips ---------------------------------------------------------------

  /** Frees the type for its next clip (the episode gate still applies). */
  const releaseClip = useCallback((type: ViolationType, clip: ActiveClip) => {
    if (clip.timeoutId) clearTimeout(clip.timeoutId)
    clip.timeoutId = null
    if (clipsRef.current.get(type) === clip) clipsRef.current.delete(type)
  }, [])

  const failClip = useCallback((type: ViolationType, clip: ActiveClip) => {
    releaseClip(type, clip)
    failVideo(clip.pendingId)
  }, [releaseClip, failVideo])

  // Runs after the recorder stops (full length, or cut short by stopAll).
  const finishClip = useCallback(async (type: ViolationType, clip: ActiveClip) => {
    const stoppedAt = Date.now()
    // Give the final dataavailable event time to arrive.
    await new Promise(resolve => setTimeout(resolve, 100))
    if (clip.failed) return

    if (clip.chunks.length === 0) {
      console.error(`Recording failed for ${type}: no video chunks captured`)
      failClip(type, clip)
      return
    }

    try {
      const blob = new Blob(clip.chunks, { type: clip.mimeType })
      if (blob.size < MIN_CLIP_BYTES) {
        console.error(`Video too small for ${type}: ${blob.size} bytes (expected at least 50KB)`)
        failClip(type, clip)
        return
      }

      // MediaRecorder WebM output lacks a duration, which breaks seeking.
      const fixedBlob = await fixWebmMetadata(blob)
      const ext = extFromMimeType(clip.mimeType)
      finalizeVideo(
        clip.pendingId,
        { blob: fixedBlob, mime: clip.mimeType, ext, converted: false },
        getClipFilename(type, clip.detectionTime, ext),
      )
      releaseClip(type, clip)

      const sid = sessionIdRef.current
      if (sid) {
        // Awaited so the clip's pending promise settles only after the upload.
        await uploadViolationClip({
          sessionId: sid,
          blob: fixedBlob,
          eventType: VIOLATIONS[type].eventType,
          startTime: clip.detectionTime,
          endTime: new Date(Math.min(clip.detectionTime.getTime() + VIOLATION_CLIP_DURATION_MS, stoppedAt)),
        })
      }
    } catch (error) {
      console.error(`Error processing recording for ${type}:`, error)
      failClip(type, clip)
    }
  }, [failClip, finalizeVideo, releaseClip, sessionIdRef])

  /** Records a clip from detectionTime, at most one per violation episode. */
  const startViolationRecording = useCallback((stream: MediaStream | null, detectionTime: Date, type: ViolationType) => {
    if (isStopped()) return
    if (clipsRef.current.has(type)) return
    // Cleared by the ledger's episode sweep, so the next episode gets a fresh clip.
    if (ledger.hasEpisodeClip(type)) return
    if (!isStreamRecordable(stream)) return

    // Set at recording start so concurrent frames don't queue more clips.
    ledger.markEpisodeClip(type)

    const mimeType = getBestMimeType()
    const ext = extFromMimeType(mimeType)
    const pendingId = addPendingVideo(getClipFilename(type, detectionTime, ext), ext)

    let recorder: MediaRecorder
    try {
      recorder = new MediaRecorder(stream, { mimeType, videoBitsPerSecond: VIDEO_BITS_PER_SECOND })
    } catch (error) {
      console.error(`Error starting violation recording for ${type}:`, error)
      failVideo(pendingId)
      return
    }

    const clip: ActiveClip = { recorder, mimeType, chunks: [], detectionTime, pendingId, timeoutId: null, failed: false }
    clipsRef.current.set(type, clip)

    let settle: () => void = () => {}
    const uploaded = new Promise<void>(resolve => { settle = resolve })
    pendingUploadsRef.current.add(uploaded)
    void uploaded.then(() => pendingUploadsRef.current.delete(uploaded))

    recorder.ondataavailable = (event) => {
      if (event.data && event.data.size > 0) {
        clip.chunks.push(event.data)
      } else {
        console.warn(`Empty chunk received for ${type}`)
      }
    }
    recorder.onstop = () => {
      void finishClip(type, clip).finally(settle)
    }
    recorder.onerror = (event) => {
      console.error(`Violation recorder error for ${type}:`, event)
      clip.failed = true
      failClip(type, clip)
    }

    try {
      recorder.start(RECORDER_TIMESLICE_MS)
    } catch (error) {
      console.error(`Error starting recorder for ${type}:`, error)
      settle()
      clip.failed = true
      failClip(type, clip)
      return
    }

    clip.timeoutId = window.setTimeout(async () => {
      clip.timeoutId = null
      if (recorder.state === 'recording') {
        recorder.requestData()
        await new Promise(resolve => setTimeout(resolve, 200))
        recorder.stop()
      } else {
        console.warn(`${type} recorder state: ${recorder.state}`)
        releaseClip(type, clip)
      }
    }, VIOLATION_CLIP_DURATION_MS)
  }, [ledger, isStopped, addPendingVideo, failVideo, finishClip, failClip, releaseClip])

  /** Cuts every recording short. stop() flushes the last chunk and fires onstop, which finalizes and uploads. */
  const stopAllRecordings = useCallback(() => {
    for (const clip of clipsRef.current.values()) {
      if (clip.timeoutId) clearTimeout(clip.timeoutId)
      clip.timeoutId = null
      if (clip.recorder.state !== 'inactive') {
        try {
          clip.recorder.stop()
        } catch (error) {
          console.error('Error stopping violation recorder:', error)
        }
      }
    }
  }, [])

  /** Resolves when every in-flight clip has uploaded, or after timeoutMs. */
  const waitForUploads = useCallback(async (timeoutMs: number) => {
    const pending = [...pendingUploadsRef.current]
    if (pending.length === 0) return
    console.log(`[proctoring] waiting for ${pending.length} clip upload(s)`)
    let capTimer: number | undefined
    await Promise.race([
      Promise.allSettled(pending),
      new Promise<void>(resolve => {
        capTimer = window.setTimeout(() => {
          console.warn(`[proctoring] clip uploads still running after ${timeoutMs}ms, stopping anyway`)
          resolve()
        }, timeoutMs)
      }),
    ])
    clearTimeout(capTimer)
  }, [])

  useEffect(() => {
    const clips = clipsRef.current
    return () => {
      for (const clip of clips.values()) {
        if (clip.timeoutId) clearTimeout(clip.timeoutId)
        if (clip.recorder.state !== 'inactive') clip.recorder.stop()
      }
      clips.clear()
    }
  }, [])

  return { recordedVideos, startViolationRecording, stopAllRecordings, waitForUploads }
}
