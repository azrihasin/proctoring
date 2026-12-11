import { http, describeHttpError } from '@/api/httpClient'
import { extFromMimeType } from '@/lib/media'
import { toApiTimestamp } from '@/lib/time'

// Both calls log failures and never throw: a lost event or clip must not break
// detection. Neither retries.

/** POST /proctor/event: one violation event. */
export async function sendProctorEvent(sessionId: string, eventType: string, timestamp: Date): Promise<void> {
  const body = {
    sessionId,
    timestamp: toApiTimestamp(timestamp),
    eventType,
  }
  console.log('Log event sent to API:', body)

  try {
    const res = await http.post('/proctor/event', body)
    console.log('Log event sent successfully:', res.data)
  } catch (error) {
    console.error('Error sending log to API:', describeHttpError(error))
  }
}

export type ClipUpload = {
  sessionId: string
  blob: Blob
  /** API eventType; only used in the uploaded file's name. */
  eventType: string
  startTime: Date
  endTime: Date
}

/** POST /proctor/upload: multipart `data` (JSON) + `file` (the clip). */
export async function uploadViolationClip({ sessionId, blob, eventType, startTime, endTime }: ClipUpload): Promise<void> {
  const startTimeStr = toApiTimestamp(startTime)
  const endTimeStr = toApiTimestamp(endTime)
  const payload = { sessionId, startTime: startTimeStr, endTime: endTimeStr }
  const fileName = `${eventType}_${startTimeStr.replace(/[:.]/g, '-')}.${extFromMimeType(blob.type)}`

  const formData = new FormData()
  formData.append('data', new Blob([JSON.stringify(payload)], { type: 'application/json' }))
  formData.append('file', blob, fileName)

  console.log('Recorded video sent to API:', {
    blobSize: blob.size,
    blobSizeMB: (blob.size / (1024 * 1024)).toFixed(2) + ' MB',
    mimeType: blob.type,
    eventType,
    sessionId,
    startTime: startTimeStr,
    endTime: endTimeStr,
    filename: fileName,
  })

  try {
    // Content-Type is left to axios so it sets the multipart boundary.
    const res = await http.post('/proctor/upload', formData, {
      headers: { Accept: 'application/json' },
    })
    console.log('Video uploaded successfully:', res.data)
  } catch (error) {
    console.error('Error sending video to API:', describeHttpError(error))
  }
}
