from __future__ import annotations

import os

import cv2


def gstreamer_rtsp_pipeline(rtsp_url: str, latency_ms: int = 50, protocols: str = "udp", codec: str = "h265") -> str:
    protocol_flag = "4" if protocols == "tcp" else "1"
    if codec == "h264":
        depay_parse = "rtph264depay ! h264parse"
    else:
        depay_parse = "rtph265depay ! h265parse"
    return (
        f'rtspsrc location="{rtsp_url}" latency={latency_ms} protocols={protocol_flag} drop-on-latency=true ! '
        f"{depay_parse} ! nvv4l2decoder disable-dpb=true ! "
        "nvvidconv ! video/x-raw,format=BGR ! "
        "appsink name=appsink emit-signals=false drop=true sync=false max-buffers=1"
    )


def open_capture(rtsp_url: str, use_gstreamer: bool = True, latency_ms: int = 50, protocols: str = "udp") -> cv2.VideoCapture:
    if use_gstreamer:
        fallback_protocols = []
        for protocol in (protocols, "tcp"):
            if protocol not in fallback_protocols:
                fallback_protocols.append(protocol)
        for protocol in fallback_protocols:
            for codec in ("h265", "h264"):
                cap = cv2.VideoCapture(gstreamer_rtsp_pipeline(rtsp_url, latency_ms=latency_ms, protocols=protocol, codec=codec), cv2.CAP_GSTREAMER)
                if cap.isOpened():
                    return cap
                cap.release()

    transport = "tcp" if protocols == "tcp" else "udp"
    os.environ.setdefault(
        "OPENCV_FFMPEG_CAPTURE_OPTIONS",
        f"rtsp_transport;{transport}|fflags;nobuffer|flags;low_delay|max_delay;500000|stimeout;5000000",
    )
    cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def read_frame(cap: cv2.VideoCapture, warmup_frames: int = 5):
    frame = None
    ok = False
    for _ in range(max(1, warmup_frames)):
        ok, frame = cap.read()
        if ok and frame is not None:
            break
    return ok, frame
