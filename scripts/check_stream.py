#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from camera_ai.config import DATA_DIR, get_camera_config
from camera_ai.stream import open_capture, read_frame


def main() -> int:
    parser = argparse.ArgumentParser(description="Check camera RTSP and save one frame.")
    parser.add_argument("--url", default="", help="Full RTSP URL override.")
    parser.add_argument("--output", default=str(DATA_DIR / "snapshots" / "stream-check.jpg"))
    parser.add_argument("--no-gstreamer", action="store_true")
    args = parser.parse_args()

    cfg = get_camera_config()
    rtsp_url = args.url or cfg.rtsp_url
    print(f"opening: {rtsp_url}")

    cap = open_capture(
        rtsp_url,
        use_gstreamer=not args.no_gstreamer,
        latency_ms=cfg.rtsp_latency_ms,
        protocols=cfg.rtsp_protocols,
    )
    if not cap.isOpened():
        print("failed: could not open RTSP stream")
        return 2

    ok, frame = read_frame(cap, warmup_frames=30)
    cap.release()
    if not ok or frame is None:
        print("failed: stream opened but no frame was read")
        return 3

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), frame)
    print(f"ok: frame {frame.shape[1]}x{frame.shape[0]} saved to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
