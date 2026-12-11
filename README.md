# Proctoring App

A browser-based, webcam-driven exam proctoring application. It watches a candidate through their webcam during an exam session, automatically detects suspicious behavior in real time, records short video clips of each incident, and reports both events and clips to a backend API for later review.

## Getting Started

### Prerequisites

- Node.js 20.19+ or 22.12+ (required by Vite 7)
- npm
- A browser with webcam access (Chrome / Edge recommended)

### Installation

```bash
git clone <repository-url>
cd proctoring
npm install
```

### Environment Configuration

The backend API base URL is set at build time through `VITE_API_BASE_URL`. Each environment has its own `.env.[mode]` file:

| File | Mode | API |
|---|---|---|
| `.env.development` | `development` | `https://proctor-dev.cidb.gov.my/api` |
| `.env.sit` | `sit` | `https://proctor-sit.cidb.gov.my/api` |
| `.env.stg` | `stg` | `https://proctor-stg.cidb.gov.my/api` |
| `.env.production` | `production` | `https://proctor.cidb.gov.my/api` |

An environment variable of the same name set in the shell or on the hosting platform (e.g. Vercel) takes precedence over the file. If `VITE_API_BASE_URL` is missing, the app throws on startup.

### Running Locally

```bash
npm run dev        # development API
npm run dev:sit    # SIT API
npm run dev:stg    # staging API
npm run dev:prod   # production API
```

Then open the app with a session ID in the URL:

```
http://localhost:5173/?sessionId=<session-id>&userId=<user-id>
```

| Parameter | Required | Description |
|---|---|---|
| `sessionId` | Yes* | Exam session ID. Falls back to `idNo` if absent. |
| `idNo` | Yes* | Candidate ID number, used as the session ID when `sessionId` is absent. |
| `userId` | No | User ID. Defaults to `idNo`, then `sessionId`. |
| `lang` | No | UI language (see [Language](#language)). |
| `debug` | No | `true` to enable debug mode. |

\* One of `sessionId` or `idNo` is required.

### Building for Deployment

```bash
npm run build:dev    # development API
npm run build:sit    # SIT API
npm run build:stg    # staging API
npm run build:prod   # production API
```

`npm run build` (no suffix) builds in `development` mode and uses `.env.development`. This is what Vercel runs by default. Use `npm run build:prod` for production.

Output is written to `dist/`. Preview a build locally with:

```bash
npm run preview
```

## Project Structure

```
src/
  App.tsx                    Page layout only; all logic comes from useProctoring
  api/                       Backend calls, one axios client
    httpClient.ts              axios instance on VITE_API_BASE_URL
    proctorApi.ts              POST /proctor/event, POST /proctor/upload
    kycApi.ts                  GET /kyc/getPhoto (KYC selfie)
  constants/                 Every tunable value
    featureFlags.ts            ENABLE_HEAD_TURN, ENABLE_EYES_OFF_SCREEN, hidden debug panels
    thresholds.ts              Episode gaps, cooldowns, per-detector thresholds
    recording.ts               Clip length, bitrate, stop upload timeout
    models.ts                  MediaPipe / face-api model URLs and options
    ui.ts                      Toast and debug log settings
  types/                     Shared types (ViolationType, RecordedVideo, ...)
  proctoring/                Detection and violation logic
    useProctoring.ts           Session orchestrator: start, stop, every violation path
    useVisionDetection.ts      Loads MediaPipe, runs the 10 FPS loop
    frameAnalyzer.ts           One frame -> which violations fired (plain class)
    violationLedger.ts         Episodes, cooldowns, violation entries (plain class)
    violationTypes.ts          Per-type eventType, log text, parent message
    useFaceProctoring.ts       Wrong-face check (face-api.js vs KYC selfie)
    detectors/                 phone, headTurn, eyesOffScreen, headPose, overlays, models
  hooks/                     React hooks: camera, clip recorder, toasts, debug log,
                             tab switch, host stop command, strings
  components/
    proctoring/                WebcamPanel, WarningToastStack
    debug/                     DebugLogPanel, OverlayMenu, RecordedVideosPanel (?debug=true)
    ui/                        shadcn/ui primitives
  lib/                       config, i18n, parentMessenger, URL params, media/time helpers
```

The detectors, `FrameAnalyzer` and `ViolationLedger` have no React dependency, so they can be
unit-tested on their own.

## Features

- **Real-time webcam monitoring** — uses the candidate's webcam feed for continuous, on-device analysis for the duration of the exam session. No footage is analyzed server-side; detection runs entirely in the browser.
- **Automatic violation detection** — a detection loop continuously checks the live video for the violation types listed below and flags them the moment they occur.
- **Automatic incident recording** — the moment a violation is detected, a ~10 second video clip is recorded and attached to that incident. Recording only happens around violations; there is no continuous full-session recording.
- **Violation cooldown & episode handling** — a violation that persists (e.g. a phone left in frame) is treated as one continuous "episode" rather than re-triggering repeatedly; a new incident (new clip, new event) is only created once the same violation has cleared and re-occurs. This avoids duplicate clips/events for a single ongoing incident.
- **On-screen warning toasts** — a short-lived warning notification appears on screen each time a new violation episode starts, showing the violation type and how many times it has occurred so far in the session.
- **Live activity log** — a running, timestamped log of detected violations is kept and shown during the session.
- **Recorded clip list** — every violation clip is listed with its status (recording in progress / ready / failed) and can be downloaded individually. A live progress indicator shows while a clip is still being captured.
- **Violation event reporting** — each violation is reported to the backend as an event (type + timestamp), independent of the video clip upload.
- **Violation clip upload** — each recorded clip is uploaded to the backend, tagged with the violation type and the time window it covers.
- **Identity verification against KYC photo (wrong-face / face mismatch check)** — the live face in the webcam feed is continuously compared against a reference selfie photo retrieved from the candidate's KYC (Know Your Customer) verification record, to confirm the same person who was verified is the one taking the exam.
- **Detection overlay toggles** — optional on-screen overlays can be switched on to visualize what the detectors are seeing: person/face detection boxes, phone detection boxes, and eye/gaze tracking — useful for demonstration or troubleshooting.
- **Session identification** — the exam session is tied to a session ID (and user/ID number) passed in the URL, which is used to associate all events, clips, and identity checks with the correct candidate.

## Violations Detected

| Violation | Description |
|---|---|
| **Cell Phone / Possible Phone Usage** | A mobile phone is detected in view of the webcam, suggesting the candidate may be using it during the exam. |
| **Face Not Visible** | No face can be detected in the webcam feed (e.g. candidate has stepped away, is out of frame, or the camera is obstructed). Not checked at exam start until a face has been seen or 3 seconds have passed, so dark/blurry camera warm-up frames don't trigger it. |
| **Multiple Faces Detected** | More than one face is detected in the frame, suggesting another person may be present with the candidate. |
| **Tab Switch Detected** | The candidate has switched away from the exam browser tab/window. |
| **Face Mismatch (Wrong Face) Detected** | The face currently on webcam does not match the candidate's verified KYC selfie, suggesting the exam may be taken by someone else. |
| **Possible Looking Away Violation (Eyes Off Screen)** | The candidate's gaze/head pose indicates they are looking away from the screen for a sustained period, rather than briefly glancing away. |

Each violation type is tracked independently, with its own on-screen warning, log entry, recorded clip, and reported event.

## Violation Episodes

A violation that keeps being detected is one **episode**. It stays open through short dropouts
(a detection flickering off for a frame or two). It closes only after the violation has not been
detected for the type's **episode gap**. The next detection after that starts a new episode.

Each episode produces exactly **1** log line, **1** toast, **1** parent postMessage, **1** `/event`
and **1** clip. The clip is 10s long from the moment of detection (`VIOLATION_CLIP_DURATION_MS`).
Episodes have no maximum length: an episode lasts from the first detection to the last detection
plus the gap.

| Violation | Starts after | Episode gap (ends after) | Episode length | What counts as "still detected" |
|---|---|---|---|---|
| **Possible phone usage** | 2 frames in a row with phone score ≥ 0.42, plus 800ms debounce | **3s** | First detection → last phone frame + 3s. **Min 3s**, no max | Any single frame with phone score ≥ 0.42, even one not confirmed |
| **Face not visible** | 150ms with no face (armed after a 3s camera warm-up at exam start) | **3s** | First detection → last no-face frame + 3s. **Min ~3s**, no max | Every frame with no face |
| **Multiple faces** | 150ms with more than 1 face | **3s** | First detection → last multi-face frame + 3s. **Min ~3s**, no max | Every frame with more than 1 face |
| **Head turned away** | \|yaw − resting yaw\| ≥ 25° for 1s in total (stays turned until back under 20°; the count resets after 0.5s facing the screen). Resting yaw = median of the first ~1s of frames, clamped to ±10° | **3s** | First held-turn frame → last held-turn frame + 3s. **Min ~3s**, no max | Every turned frame **after** the 1s hold is reached (a shorter glance does not extend the episode) |
| **Tab switch** | Immediately when the tab is hidden | **3s**, counted from **leaving** the tab | **Always 3s**, however long the candidate stays away. Only extended if they leave again within those 3s | Only the moment of leaving |
| **Face mismatch** | 5 mismatch readings in a row (distance > 0.7, 1 reading/s, so about 5s) | **60s** | First reported mismatch → last reported mismatch + 60s. **Min 60s**, no max | Every mismatch reading while the mismatch is open (closes after 3 matches in a row, but the episode stays open until 60s) |
| Eyes off screen | disabled (`ENABLE_EYES_OFF_SCREEN = false`) | 3s | — | — |

The gaps are `EPISODE_GAP_MS` (3s) and `WRONG_FACE_EPISODE_GAP_MS` (60s) in
[src/constants/thresholds.ts](src/constants/thresholds.ts), together with the face-mismatch and
every other detection threshold. Episode bookkeeping is in
[src/proctoring/violationLedger.ts](src/proctoring/violationLedger.ts).

The violation entry in the on-screen list has its own window: it starts 10s before detection and
ends 10s after the last detection.

## Detection Models

Detection runs entirely client-side ([src/proctoring/frameAnalyzer.ts](src/proctoring/frameAnalyzer.ts)
and [src/proctoring/detectors/](src/proctoring/detectors/)), using three independently loaded
MediaPipe Tasks Vision models plus two checks that don't require a model. Each violation type uses
its own model — swapping one does not affect the others.

| Violation | Detection method | Model |
|---|---|---|
| Cell Phone | MediaPipe `ObjectDetector` — object must be classified as a phone category (`cell phone` / `phone` / `mobile phone` / `smartphone`) with confidence `>= 0.42`, sustained for 2 consecutive frames, with an 800ms debounce between repeat triggers | **EfficientDet-Lite2** (float16, GPU delegate) |
| Multiple Faces / Face Not Visible | MediaPipe `FaceDetector`, minimum detection confidence 0.6 | BlazeFace short-range |
| Eyes Off Screen | MediaPipe `FaceLandmarker` — head pose (yaw/pitch from the facial transformation matrix) + gaze blendshapes | Face Landmarker (blendshapes + facial transformation matrix) |
| Tab Switch | Browser visibility/blur events | n/a — no ML model |
| Face Mismatch (Wrong Face) | face-api.js, in [src/proctoring/useFaceProctoring.ts](src/proctoring/useFaceProctoring.ts) | face-api.js models |

There is no rule engine layered on top of the object detector for phone detection — no hand-overlap,
gaze-toward-object, or geometry gates. A single object-detector confidence pass above threshold is
what confirms a Cell Phone violation.

**Cell-phone model choice:** the object detector uses EfficientDet-Lite2, the highest-accuracy
variant MediaPipe publishes for the Object Detector task (Lite0 is the only other option Google
hosts; Lite3+ is not published). Lite2 replaced the previously-used Lite0 after under-detection was
observed on lower-quality webcams/lighting, where Lite0's confidence scores fell under the 0.42
threshold for real phones.

### Face mismatch check

The wrong-face check ([src/proctoring/useFaceProctoring.ts](src/proctoring/useFaceProctoring.ts))
compares the candidate's live webcam face with their KYC selfie once every second
(`TICK_INTERVAL_MS = 1000`, thresholds in [src/constants/thresholds.ts](src/constants/thresholds.ts)). On each check, face-api.js detects the face in the current video frame,
computes its face descriptor and measures the Euclidean distance to the KYC selfie's descriptor. A
distance above 0.7 (`DISTANCE_THRESHOLD`) counts as a mismatch and 0.7 or below counts as a match. A
check is skipped, and counts as neither a match nor a mismatch, when the previous check is still
running (so on slower devices readings can arrive about every 2 seconds), when the tab is hidden or
became visible less than 3 seconds ago, when the video is not ready, or when no face is found in the
frame. A face mismatch incident opens after 5 consecutive mismatches (`GRACE_OPEN_COUNT`). Every
further mismatch keeps the same incident open and restarts its 60-second countdown
(`WRONG_FACE_EPISODE_GAP_MS`), so a new "Face Mismatch Detected" incident can be logged only after
60 seconds with no mismatch reading.

## Language

On-screen alerts (warning toast, camera errors) follow the `lang` URL parameter:
`?lang=ms` for Bahasa Melayu, `?lang=en` for English. Missing or unknown values fall back to
English. Strings live in [src/lib/i18n.ts](src/lib/i18n.ts). The API `eventType` and the
postMessage `message` below are always English, regardless of `lang`.

## Event Reporting

Every violation is reported to two independent destinations, both driven from the same `eventType`
value (`VIOLATIONS` in [src/proctoring/violationTypes.ts](src/proctoring/violationTypes.ts)) so they always agree:

- **Backend API** — `POST {VITE_API_BASE_URL}/proctor/event` with
  `{ sessionId, timestamp, eventType }`. The base URL depends on the build mode (see
  [Environment Configuration](#environment-configuration)).
- **Host application** — `window.parent.postMessage({ type: 'violation', eventType, message }, '*')`,
  sent from [src/lib/parentMessenger.ts](src/lib/parentMessenger.ts). The host listens with
  `window.addEventListener('message', ...)` and reads `event.data.eventType` /
  `event.data.message`.

Both are sent once per violation episode (see [Violation Episodes](#violation-episodes)), so a
detection that flickers on and off produces **one** postMessage and one toast, not one per flicker.
The postMessage is sent immediately and never waits for the API response.

| Violation (`DetectionType`) | Sent to API (`eventType` in POST body) | `eventType` in postMessage | `message` in postMessage |
|---|---|---|---|
| Cell Phone (`potential_prohibited_object`) | `potential-prohibited-object` | `potential-prohibited-object` | `Potential prohibited object detected` |
| Face Not Visible (`face_not_visible`) | `face-not-visible` | `face-not-visible` | `Face Not Visible` |
| Multiple Faces Detected (`multiple_faces`) | `multiple-faces` | `multiple-faces` | `Multiple Faces` |
| Tab Switch Detected (`tab_switch`) | `tab-switch` | `tab-switch` | `Tab Switch` |
| Face Mismatch (`wrong_face`) | `face-mismatch` | `face-mismatch` | `Face Mismatch` |
| Eyes Off Screen (`eyes_off_screen`) | `eyes-off-screen` | `eyes-off-screen` | `Looking Away` |
| Head Turned Away (`head_turned`) | `head-turned` | `head-turned` | `Head Turned Away` |

## Stopping Proctoring from the Host

The host (parent page that embeds this app in an `<iframe>`) can end proctoring without closing
the tab, e.g. when the candidate submits the exam or time runs out. There is no JS function to
call across the iframe; the host talks to the proctor with `postMessage`.

**Message contract**

| Direction | `event.data` |
|---|---|
| Host → proctor iframe | `{ type: 'stop-proctoring' }` |
| Proctor iframe → host (reply) | `{ type: 'proctoring-stopped', eventType: null, message: 'Proctoring stopped' }` |

**Host steps**

1. Send `{ type: 'stop-proctoring' }` to the iframe's `contentWindow`.
2. Wait for the `proctoring-stopped` reply (usually a few seconds, at most ~30 s).
3. Only then remove the iframe, navigate away, or show the result page.

**Copy-paste helper for the host**

```js
/**
 * Stops proctoring in the embedded proctor iframe.
 * Resolves true when the proctor confirms, false if no reply in time.
 */
function stopProctoring(iframe, timeoutMs = 35000) {
  return new Promise((resolve) => {
    const onMessage = (event) => {
      // Only accept the reply from this iframe.
      if (event.source !== iframe.contentWindow) return
      if (event.data?.type !== 'proctoring-stopped') return
      cleanup()
      resolve(true)
    }
    const timer = setTimeout(() => { cleanup(); resolve(false) }, timeoutMs)
    const cleanup = () => {
      clearTimeout(timer)
      window.removeEventListener('message', onMessage)
    }

    // Listen first, then send, so a fast reply is not missed.
    window.addEventListener('message', onMessage)
    // Replace '*' with the proctor's origin (e.g. 'https://proctor.example.com') to lock it down.
    iframe.contentWindow.postMessage({ type: 'stop-proctoring' }, '*')
  })
}

// Usage, e.g. on exam submit:
const iframe = document.getElementById('proctor') // <iframe id="proctor" allow="camera" src="...">
await stopProctoring(iframe)
iframe.remove() // safe now: pending clips are uploaded
```

The `timeoutMs` default (35 s) is a little above the proctor's own 30 s upload cap, so the
host normally gets the reply. If the helper resolves `false`, the host can still continue; at worst
a clip that was uploading is lost.

The same `message` listener also receives `{ type: 'violation', ... }` events (see
[Event Reporting](#event-reporting)); check `event.data.type` to tell them apart.

**What the proctor does**

On `stop-proctoring` the proctor (`stopProctoring` in [src/proctoring/useProctoring.ts](src/proctoring/useProctoring.ts)):

1. Stops all detection (MediaPipe loop and wrong-face checks). No more violations, toasts,
   `/event` calls or postMessages are sent after this point.
2. Cuts any violation clip that is still recording short, then finalizes and uploads it as usual.
   The upload's `endTime` is when the clip actually stopped.
3. Turns the camera off and shows "Exam has ended" (translated by `lang`).
4. Replies `{ type: 'proctoring-stopped', eventType: null, message: 'Proctoring stopped' }`
   once those uploads finish, or after 30 s (`STOP_UPLOAD_TIMEOUT_MS`) if an upload is stuck.

Wait for `proctoring-stopped` before removing the iframe, or a clip still uploading may be lost.
The stop is final until the page reloads. Each repeat of `stop-proctoring` gets its own reply.
Only messages from `window.parent` are accepted. Opened directly (not embedded), you can test it
from the browser console with `window.postMessage({ type: 'stop-proctoring' }, '*')`.
