import { useEffect, useRef, useState } from 'react'
import { Download } from 'lucide-react'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { VideoPreview } from '@/components/VideoPreview'
import { VIOLATION_CLIP_DURATION_MS } from '@/constants/recording'
import { UI_TICK_MS } from '@/constants/ui'
import { downloadBlob } from '@/lib/media'
import { formatLocalDateTime } from '@/lib/time'
import type { RecordedVideo } from '@/types/recording'

/** Downloads the clip exactly as recorded and uploaded (no transcoding). */
function downloadVideo(video: RecordedVideo) {
  if (!video.blob || video.blob.size === 0) {
    console.error('Video blob is null or empty')
    return
  }
  try {
    downloadBlob(video.blob, video.filename)
  } catch (error) {
    console.error('Error downloading video:', error)
  }
}

/** Recorded violation clips with progress and download (debug only). */
export function RecordedVideosPanel({ videos }: { videos: RecordedVideo[] }) {
  const listRef = useRef<HTMLDivElement>(null)

  // Drives the pending progress bars; runs only while a clip is recording.
  const [nowTick, setNowTick] = useState(() => Date.now())
  const hasPending = videos.some(v => v.status === 'pending')
  useEffect(() => {
    if (!hasPending) return
    const intervalId = window.setInterval(() => setNowTick(Date.now()), UI_TICK_MS)
    return () => clearInterval(intervalId)
  }, [hasPending])

  useEffect(() => {
    if (listRef.current) listRef.current.scrollTop = listRef.current.scrollHeight
  }, [videos])

  return (
    <div className="rounded-lg bg-[#f5f5f5]">
      <CardHeader className="py-3">
        <CardTitle className="text-lg">Recorded Videos</CardTitle>
        <CardDescription>
          {videos.length > 0
            ? `${videos.length} video${videos.length > 1 ? 's' : ''} recorded`
            : 'No videos recorded yet'}
        </CardDescription>
      </CardHeader>
      <CardContent className="p-4">
        {videos.length === 0 ? (
          <div className="min-h-[100px] border rounded-md flex items-center justify-center">
            <p className="text-muted-foreground text-sm">Videos will appear here after recording</p>
          </div>
        ) : (
          <div
            ref={listRef}
            className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 gap-3 max-h-[520px] overflow-y-auto"
          >
            {videos.map(video => <VideoCard key={video.id} video={video} nowTick={nowTick} />)}
          </div>
        )}
      </CardContent>
    </div>
  )
}

function VideoCard({ video, nowTick }: { video: RecordedVideo; nowTick: number }) {
  const isPending = video.status === 'pending'
  const elapsed = video.recordingStartedAt ? nowTick - video.recordingStartedAt : 0
  const durationMs = video.recordingDurationMs || VIOLATION_CLIP_DURATION_MS
  const progress = isPending ? Math.min(99, Math.max(0, Math.round((elapsed / durationMs) * 100))) : 100
  const remainingSec = isPending ? Math.max(0, Math.ceil((durationMs - elapsed) / 1000)) : 0

  return (
    <div className="border rounded-lg p-2 flex flex-col gap-2 bg-card hover:bg-accent/40 transition-colors">
      {video.status === 'ready' && video.blob ? (
        <VideoPreview blob={video.blob} />
      ) : (
        <div className="w-full aspect-video rounded-md bg-muted flex items-center justify-center">
          {isPending ? (
            <span className="w-2.5 h-2.5 bg-amber-500 rounded-full animate-pulse" />
          ) : (
            <span className="text-xs text-muted-foreground">No preview</span>
          )}
        </div>
      )}

      <div className="flex items-center gap-1 flex-wrap">
        <Badge variant={video.type === 'exam' ? 'default' : 'destructive'}>
          {video.type === 'exam' ? 'Exam' : 'Violation'}
        </Badge>
        <Badge variant="outline">{video.ext.toUpperCase()}</Badge>
        {isPending && (
          <Badge variant="outline" className="gap-1">
            <span className="w-2 h-2 bg-amber-500 rounded-full animate-pulse" />
            Pending
          </Badge>
        )}
        {video.status === 'ready' && <Badge variant="secondary">Ready</Badge>}
        {video.status === 'failed' && (
          <Badge variant="outline" className="text-muted-foreground">Failed</Badge>
        )}
      </div>

      <p className="text-xs font-medium truncate" title={video.filename}>
        {video.filename}
      </p>

      {isPending ? (
        <div>
          <div className="w-full h-2 bg-muted rounded-full overflow-hidden">
            <div
              className="h-full bg-amber-500 transition-all duration-200 ease-linear"
              style={{ width: `${progress}%` }}
            />
          </div>
          <div className="flex items-center justify-between mt-1 text-[11px] text-muted-foreground">
            <span>Recording… {progress}%</span>
            <span>~{remainingSec}s left</span>
          </div>
        </div>
      ) : (
        <div className="flex flex-col gap-0.5 text-[11px] text-muted-foreground">
          <span>{formatLocalDateTime(video.timestamp)}</span>
          {video.status === 'ready' && <span>{(video.size / (1024 * 1024)).toFixed(2)} MB</span>}
        </div>
      )}

      <Button
        type="button"
        size="sm"
        variant="secondary"
        disabled={video.status !== 'ready'}
        onClick={(e) => {
          e.preventDefault()
          e.stopPropagation()
          downloadVideo(video)
        }}
        className="w-full mt-auto shadow-none"
      >
        <Download className="w-4 h-4" />
        {isPending ? 'Recording…' : 'Download'}
      </Button>
    </div>
  )
}
