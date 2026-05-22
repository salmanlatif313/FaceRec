#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from camera_ai.config import DATA_DIR, get_camera_config
from camera_ai.faces import FaceMatch, create_detector, detect_faces, draw_match, face_box, face_embedding, load_known_faces, match_face
from camera_ai.stream import open_capture


def main() -> int:
    parser = argparse.ArgumentParser(description="Run face recognition on the live camera.")
    parser.add_argument("--url", default="", help="Full RTSP URL override.")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--save-every", type=float, default=5.0, help="Seconds between annotated snapshots. 0 disables.")
    parser.add_argument("--display", action="store_true", help="Show local OpenCV window if a display is attached.")
    parser.add_argument("--no-gstreamer", action="store_true")
    args = parser.parse_args()

    names, known = load_known_faces()
    if not names:
        print("warning: no enrolled faces yet. Run scripts/enroll_face.py first.")

    cfg = get_camera_config()
    threshold = cfg.face_match_threshold if args.threshold is None else args.threshold
    rtsp_url = args.url or cfg.rtsp_url
    cap = open_capture(rtsp_url, use_gstreamer=not args.no_gstreamer)
    if not cap.isOpened():
        print("failed: could not open RTSP stream")
        return 2

    ok, frame = cap.read()
    if not ok or frame is None:
        print("failed: stream opened but no frame was read")
        return 3

    detector, recognizer = create_detector(frame.shape[1], frame.shape[0])
    snap_dir = DATA_DIR / "snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)
    last_save = 0.0

    print("running recognition. Press q in the display window, or Ctrl+C in terminal, to stop.")
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            time.sleep(0.1)
            continue

        faces = detect_faces(detector, frame)
        matches = []
        for face in faces:
            emb = face_embedding(recognizer, frame, face)
            name, score = match_face(emb, names, known, threshold=threshold)
            match = FaceMatch(name=name, score=score, box=face_box(face))
            matches.append(match)
            draw_match(frame, match)

        if matches:
            print(", ".join(f"{m.name}:{m.score:.2f}" for m in matches))

        now = time.monotonic()
        if args.save_every > 0 and now - last_save >= args.save_every:
            cv2.imwrite(str(snap_dir / "latest-recognition.jpg"), frame)
            last_save = now

        if args.display:
            cv2.imshow("camera-ai recognition", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    if args.display:
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
