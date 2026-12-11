import { DebugLogPanel } from '@/components/debug/DebugLogPanel'
import { RecordedVideosPanel } from '@/components/debug/RecordedVideosPanel'
import { WebcamPanel } from '@/components/proctoring/WebcamPanel'
import { SHOW_FACE_CHECK_STATUS, SHOW_RECORDED_VIDEOS_PANEL } from '@/constants/featureFlags'
import { useProctoring } from '@/proctoring/useProctoring'

// The exam starts automatically, so there are no start/stop controls. Avoid
// transformed or hidden wrappers here: they still take layout space and make
// the embedding page scroll.
export default function App() {
  const p = useProctoring()

  return (
    <div className="bg-transparent">
      <WebcamPanel
        webcamRef={p.webcamRef}
        canvasRef={p.canvasRef}
        webcamReady={p.webcamReady}
        webcamError={p.webcamError}
        proctoringStopped={p.proctoringStopped}
        onUserMedia={p.handleUserMedia}
        onUserMediaError={p.handleUserMediaError}
        toasts={p.toasts}
        onDismissToast={p.dismissToast}
      />

      <div className="max-w-7xl mx-auto space-y-4">
        {p.isDebugMode && (
          <DebugLogPanel
            sessionId={p.sessionId}
            logEntries={p.logEntries}
            overlays={p.overlays}
            onToggleOverlay={p.toggleOverlay}
            faceCheckStatus={SHOW_FACE_CHECK_STATUS ? p.faceCheckStatus : undefined}
          />
        )}
        {p.isDebugMode && SHOW_RECORDED_VIDEOS_PANEL && <RecordedVideosPanel videos={p.recordedVideos} />}
      </div>
    </div>
  )
}
