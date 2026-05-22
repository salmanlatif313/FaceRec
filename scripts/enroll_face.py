#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from camera_ai.config import DATA_DIR, get_camera_config
from camera_ai.faces import create_detector, detect_faces, face_embedding, upsert_known_face
from camera_ai.stream import open_capture


def main() -> int:
    parser = argparse.ArgumentParser(description="Enroll one person from the live camera.")
    parser.add_argument("--name", required=True, help="Person label to store.")
    parser.add_argument("--samples", type=int, default=20, help="Face samples to average.")
    parser.add_argument("--url", default="", help="Full RTSP URL override.")
    parser.add_argument("--no-gstreamer", action="store_true")
    args = parser.parse_args()

    cfg = get_camera_config()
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
    embeddings = []
    saved = 0
    person_dir = DATA_DIR / "faces" / args.name
    person_dir.mkdir(parents=True, exist_ok=True)

    print(f"enrolling {args.name}: keep the face visible until {args.samples} samples are collected")
    while len(embeddings) < args.samples:
        ok, frame = cap.read()
        if not ok or frame is None:
            continue

        faces = detect_faces(detector, frame)
        if len(faces) != 1:
            print(f"waiting: saw {len(faces)} faces, need exactly 1")
            time.sleep(0.2)
            continue

        emb = face_embedding(recognizer, frame, faces[0])
        embeddings.append(emb)

        x, y, w, h = faces[0][:4].astype(int).tolist()
        crop = frame[max(0, y): y + h, max(0, x): x + w]
        if crop.size:
            saved += 1
            cv2.imwrite(str(person_dir / f"{saved:03d}.jpg"), crop)
        print(f"sample {len(embeddings)}/{args.samples}")

    cap.release()
    mean_embedding = np.mean(np.vstack(embeddings), axis=0)
    mean_embedding /= max(np.linalg.norm(mean_embedding), 1e-12)
    upsert_known_face(args.name, mean_embedding)
    print(f"ok: enrolled {args.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
