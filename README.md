# Jetson Camera AI

Local RTSP camera AI starter for the Jetson Orin Nano.

## Project Goal

Record each person who enters the office while the user is away, save the cleanest
available face snapshot with a timestamp, and allow unknown visitors to be named
and enrolled later from the web UI.

Core requirements:

- Capture office entries unattended while the web app is running.
- Save only one useful entry per person or visit, not every video frame.
- Prefer the cleanest face crop captured over a short observation window.
- Store the timestamp, face snapshot, full-frame snapshot, recognition result, and
  match score for each entry.
- Show entries in the web UI with newest entries first.
- Allow unknown entries to be named later.
- Enrolling an entry should add that face to the recognition database and update
  the entry log.
- Keep the current system local to the Jetson and camera network.
- Avoid depending on a browser tab being open for capture.
- make the entries capture off by default
- show wifi connected name in status
- show drive mounted in status
- remove camera user and password from status
Current camera network:

- Jetson wired interface: `enP8p1s0`
- Jetson static IP: `192.168.1.10/24`
- Camera static IP: `192.168.1.108`

## 1. Configure Camera Credentials

Edit `config/camera.env` and set the camera password:

```bash
CAMERA_USER=admin
CAMERA_PASSWORD=your-password
```

The default RTSP path is Dahua-style:

```text
/cam/realmonitor?channel=1&subtype=0
```

If the camera uses a different RTSP URL, set `CAMERA_RTSP_URL` instead.

## 2. Download Face Models

```bash
cd ~/jetson-camera-ai
./scripts/download_models.sh
```

This downloads OpenCV Zoo YuNet face detection and SFace recognition ONNX models.

## 3. Check the Stream

```bash
cd ~/jetson-camera-ai
python3 scripts/check_stream.py
```

Expected result: a frame saved to `data/snapshots/stream-check.jpg`.

## 4. Enroll a Face

Stand in view of the camera with only one face visible:

```bash
python3 scripts/enroll_face.py --name "Sajid"
```

The script stores face crops in `data/faces/Sajid/` and the recognition embedding in
`data/known_faces/faces.npz`.

## 5. Run Recognition

```bash
python3 scripts/recognize_faces.py
```

Annotated snapshots are written to:

```text
data/snapshots/latest-recognition.jpg
```

## Web Interface

```bash
cd ~/jetson-camera-ai
./scripts/run_web.sh
```

Open:

```text
http://localhost:8088/
```

From another machine on the same network, use the Jetson's Wi-Fi IP:

```text
http://192.168.111.187:8088/
```

## Office Entry Capture

The web app now keeps an entry log for tomorrow-style unattended capture. While the
web app is running, a background monitor reads the camera stream. When a face is
seen, the app keeps the cleanest crop for a few seconds, saves one entry with the
timestamp, and suppresses repeats of the same person for 12 hours by default.

Review captured visitors in the **Entries** tab. Unknown entries can be named there;
submitting a name enrolls that saved face into the recognition database and updates
the log entry.

The Entries tab also supports filtering by unknown, known, or enrolled visitors,
filtering by date, searching by name/time, and deleting bad captures.

Entry images and metadata are saved under:

```text
data/entry_log/
data/entry_log/entries.db
```

Entry capture tuning lives in `config/camera.env`:

```text
WEB_MAX_FPS=8
ENTRY_OBSERVE_SECONDS=4
ENTRY_DEDUP_SECONDS=43200
ENTRY_UNKNOWN_SIMILARITY=0.58
```

## Web UI and Backend Requirements

The UI should stay responsive even when camera and AI work are active. The long-term
design should avoid doing expensive camera reads, JPEG encoding, and recognition
inside normal web request handling.

Backend requirements:

- Run camera ingestion and AI detection as a background worker.
- Keep latest status, latest frame, and entry metadata cached for fast reads.
- Serve browser video from the cached latest frame, not from a second RTSP reader.
- Persist entry metadata in a database instead of relying only on JSON files.
- Save snapshots to disk using stable paths referenced by the database.
- Push entry/status updates to the UI instead of requiring frequent polling.
- Keep face enrollment and entry naming as explicit user actions.

Frontend requirements:

- Camera view for live monitoring and current status.
- Entries view for reviewing captured office visitors.
- Clear unknown/known state on each entry.
- One action to name and enroll an unknown entry.
- Fast refresh when a new entry is captured.

## Implementation Sequence

1. Current prototype: Flask + single low-latency OpenCV/GStreamer background
   monitor + cached MJPEG frame + SQLite entry log.
   This is implemented and is good enough for the next unattended test.

2. Add entry review filters and cleanup actions.
   SQLite makes it straightforward to show unknown-only, filter by date, hide
   already-enrolled entries, and delete bad captures.

3. Move the web backend from Flask to FastAPI.
   FastAPI gives a cleaner structure for API routes, background services,
   WebSocket or server-sent event updates, and future separation between capture
   workers and UI reads.

4. Add push updates with WebSockets or server-sent events.
   The Entries view should update immediately when a new visitor is captured,
   without the browser polling every few seconds.

5. Move live video away from Python MJPEG when needed.
   The current MJPEG stream is simple but inefficient. Better long-term options
   are GStreamer/WebRTC for low-latency viewing or HLS if latency is less
   important.

6. Promote DeepStream to the main person detection and tracking pipeline.
   DeepStream should handle person detection and tracking on Jetson hardware.
   Face recognition can then run on selected crops when a tracked person crosses
   the office entry area.

7. Add a doorway zone or crossing line.
   Because the camera is fixed, define the office entry area once and log only
   people who cross into that area. This reduces false entries from people just
   standing in view.

## Best Next Option

The best next engineering step is **entry review controls on top of SQLite while
keeping the current Flask app for one more iteration**.

Reason: the current app is already running and capturing entries into SQLite.
Review controls give the biggest workflow improvement for tomorrow's use: show
unknown visitors first, filter by date, and remove bad captures without touching
the recognition database. After the review workflow is solid, moving from Flask
to FastAPI is straightforward because the API can read from the same database.

Recommended next sequence:

```text
SQLite entry database -> review filters/actions -> FastAPI backend -> WebSocket/SSE updates -> DeepStream tracking
```

## Production Path

DeepStream 7.1 is installed on this Jetson for the production object/person detection path.
After camera credentials are set:

```bash
./scripts/run_deepstream.sh
```

That runs the NVIDIA sample TrafficCamNet-style primary detector with tracking against the
camera RTSP stream. It currently uses a fake sink for headless operation; enable `sink1` in
the generated config if you want annotated MP4 output.

The intended final pipeline is:

```text
RTSP camera -> DeepStream person/object detection + tracking -> face recognition on face crops -> alerts/logging/snapshots
```
