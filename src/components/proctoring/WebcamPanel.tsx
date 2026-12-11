import type { RefObject } from 'react'
import Webcam from 'react-webcam'
import { Card, CardContent } from '@/components/ui/card'
import { WarningToastStack } from '@/components/proctoring/WarningToastStack'
import { useStrings } from '@/hooks/useStrings'
import type { WarningToast } from '@/types/proctoring'

const VIDEO_CONSTRAINTS: MediaTrackConstraints = {
  width: { ideal: 854, max: 854 },
  height: { ideal: 480, max: 480 },
  facingMode: 'user',
  frameRate: { ideal: 30, min: 24 },
}

type Props = {
  webcamRef: RefObject<Webcam | null>
  canvasRef: RefObject<HTMLCanvasElement | null>
  webcamReady: boolean
  webcamError: string | null
  proctoringStopped: boolean
  onUserMedia: (stream: MediaStream) => void
  onUserMediaError: (error: string | DOMException) => void
  toasts: WarningToast[]
  onDismissToast: (id: string) => void
}

/** Full-width 16:9 webcam with the detection overlay canvas and warning toasts. */
export function WebcamPanel({
  webcamRef,
  canvasRef,
  webcamReady,
  webcamError,
  proctoringStopped,
  onUserMedia,
  onUserMediaError,
  toasts,
  onDismissToast,
}: Props) {
  const t = useStrings()

  return (
    <Card className="overflow-hidden rounded-none border-x-0">
      <CardContent className="p-0">
        <div className="relative w-full aspect-video bg-black overflow-hidden">
          {proctoringStopped ? (
            <div className="w-full h-full flex items-center justify-center text-white p-4">
              <p className="text-sm text-center">{t.proctoringEnded}</p>
            </div>
          ) : webcamError ? (
            <div className="w-full h-full flex flex-col items-center justify-center text-white p-4">
              <p className="text-lg font-semibold mb-2">{t.cameraAccessError}</p>
              <p className="text-sm text-center">{webcamError}</p>
              <p className="text-xs text-center mt-2 text-gray-300">{t.cameraAllowAndRefresh}</p>
            </div>
          ) : (
            <>
              {/* The id is how useFaceProctoring finds the video element. */}
              <Webcam
                ref={webcamRef}
                id="proctoring-video"
                audio={false}
                videoConstraints={VIDEO_CONSTRAINTS}
                onUserMedia={onUserMedia}
                onUserMediaError={onUserMediaError}
                className="w-full h-full object-cover"
                mirrored={false}
              />
              {!webcamReady && (
                <div className="absolute inset-0 flex items-center justify-center bg-black bg-opacity-50 text-white">
                  <p>{t.requestingCamera}</p>
                </div>
              )}
            </>
          )}
          <canvas
            ref={canvasRef}
            className="absolute top-0 left-0 w-full h-full pointer-events-none"
            style={{ zIndex: 10 }}
          />
          <WarningToastStack toasts={toasts} onDismiss={onDismissToast} />
        </div>
      </CardContent>
    </Card>
  )
}
