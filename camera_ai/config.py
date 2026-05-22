from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config" / "camera.env"
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"
KNOWN_FACES_PATH = DATA_DIR / "known_faces" / "faces.npz"


def load_env(path: Path = CONFIG_PATH) -> None:
    if not path.exists():
        return

    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


@dataclass(frozen=True)
class CameraConfig:
    host: str
    user: str
    password: str
    rtsp_path: str
    rtsp_url_override: str
    face_match_threshold: float
    web_frame_width: int
    web_jpeg_quality: int
    web_detect_every: int
    web_max_fps: float
    web_rtsp_path: str
    rtsp_latency_ms: int
    rtsp_protocols: str
    entry_observe_seconds: float
    entry_dedup_seconds: int
    entry_unknown_similarity: float

    def build_rtsp_url(self, path: str) -> str:
        if self.rtsp_url_override:
            return self.rtsp_url_override

        auth = ""
        if self.user and self.password:
            auth = quote(self.user, safe="")
            auth += ":" + quote(self.password, safe="")
            auth += "@"

        normalized_path = path if path.startswith("/") else f"/{path}"
        return f"rtsp://{auth}{self.host}:554{normalized_path}"

    @property
    def rtsp_url(self) -> str:
        return self.build_rtsp_url(self.rtsp_path)

    @property
    def web_rtsp_url(self) -> str:
        return self.build_rtsp_url(self.web_rtsp_path or self.rtsp_path)


def get_camera_config() -> CameraConfig:
    load_env()
    threshold_raw = os.environ.get("FACE_MATCH_THRESHOLD", "0.45")
    try:
        face_match_threshold = float(threshold_raw)
    except ValueError:
        face_match_threshold = 0.45

    try:
        web_frame_width = int(os.environ.get("WEB_FRAME_WIDTH", "960"))
    except ValueError:
        web_frame_width = 960

    try:
        web_jpeg_quality = int(os.environ.get("WEB_JPEG_QUALITY", "65"))
    except ValueError:
        web_jpeg_quality = 65

    try:
        web_detect_every = int(os.environ.get("WEB_DETECT_EVERY", "3"))
    except ValueError:
        web_detect_every = 3

    try:
        web_max_fps = float(os.environ.get("WEB_MAX_FPS", "8"))
    except ValueError:
        web_max_fps = 8.0

    try:
        rtsp_latency_ms = int(os.environ.get("RTSP_LATENCY_MS", "50"))
    except ValueError:
        rtsp_latency_ms = 50

    try:
        entry_observe_seconds = float(os.environ.get("ENTRY_OBSERVE_SECONDS", "4"))
    except ValueError:
        entry_observe_seconds = 4.0

    try:
        entry_dedup_seconds = int(os.environ.get("ENTRY_DEDUP_SECONDS", "43200"))
    except ValueError:
        entry_dedup_seconds = 43200

    try:
        entry_unknown_similarity = float(os.environ.get("ENTRY_UNKNOWN_SIMILARITY", "0.58"))
    except ValueError:
        entry_unknown_similarity = 0.58

    return CameraConfig(
        host=os.environ.get("CAMERA_HOST", "192.168.1.108"),
        user=os.environ.get("CAMERA_USER", "admin"),
        password=os.environ.get("CAMERA_PASSWORD", ""),
        rtsp_path=os.environ.get("CAMERA_RTSP_PATH", "/cam/realmonitor?channel=1&subtype=0"),
        rtsp_url_override=os.environ.get("CAMERA_RTSP_URL", ""),
        face_match_threshold=face_match_threshold,
        web_frame_width=max(320, web_frame_width),
        web_jpeg_quality=min(95, max(35, web_jpeg_quality)),
        web_detect_every=max(1, web_detect_every),
        web_max_fps=min(30.0, max(1.0, web_max_fps)),
        web_rtsp_path=os.environ.get("WEB_CAMERA_RTSP_PATH", "/cam/realmonitor?channel=1&subtype=1"),
        rtsp_latency_ms=max(0, rtsp_latency_ms),
        rtsp_protocols=os.environ.get("RTSP_PROTOCOLS", "udp").lower(),
        entry_observe_seconds=max(1.0, entry_observe_seconds),
        entry_dedup_seconds=max(60, entry_dedup_seconds),
        entry_unknown_similarity=min(0.95, max(0.3, entry_unknown_similarity)),
    )
