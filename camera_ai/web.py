from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from camera_ai.config import DATA_DIR, KNOWN_FACES_PATH, PROJECT_ROOT, get_camera_config
from camera_ai.entry_log import (
    EntryCandidate,
    append_entry,
    backup_db,
    count_entries,
    delete_entry,
    entry_embedding,
    face_quality,
    get_entry_by_id,
    load_entries,
    query_entries,
    update_entry_name,
)
from camera_ai.faces import (
    FaceMatch,
    create_detector,
    detect_faces,
    draw_match,
    face_box,
    face_embedding,
    load_known_faces,
    match_face,
    remove_known_face,
    upsert_known_face,
)
from camera_ai.stream import open_capture


ADDRESS_BOOK_DIR = DATA_DIR / "address_book"
ADDRESS_BOOK_PATH = ADDRESS_BOOK_DIR / "people.json"
PROFILE_DIR = ADDRESS_BOOK_DIR / "profiles"
UPLOAD_DIR = ADDRESS_BOOK_DIR / "uploads"

latest_crops: dict[str, bytes] = {}
latest_crops_lock = threading.Lock()
pending_entries: dict[str, EntryCandidate] = {}
entry_lock = threading.Lock()
capture_thread_started = False
capture_thread_lock = threading.Lock()
latest_jpeg: bytes | None = None
latest_frame_id = 0
latest_frame_lock = threading.Condition()

latest_status = {
    "stream": "not started",
    "last_error": "",
    "faces": [],
    "recent_faces": [],
    "frames": 0,
    "entries": 0,
    "updated_at": 0.0,
}
status_lock = threading.Lock()

_deepstream_version: str = subprocess.run(
    ["bash", "-lc", "command -v deepstream-app >/dev/null && deepstream-app --version-all | sed -n '1p'"],
    check=False, text=True, capture_output=True,
).stdout.strip()

_dedup_cache: list[tuple[str, np.ndarray, float]] = []
_dedup_cache_lock = threading.Lock()
_dedup_cache_loaded_at: float = 0.0
_DEDUP_CACHE_TTL = 60.0

entry_capture_enabled = True


# ---------------------------------------------------------------------------
# Business logic helpers
# ---------------------------------------------------------------------------

def safe_name(name: str) -> str:
    cleaned = "".join(ch if ch.isalnum() else "-" for ch in name.strip().lower())
    cleaned = "-".join(part for part in cleaned.split("-") if part)
    return cleaned or "person"


def load_address_book() -> dict[str, dict[str, Any]]:
    if not ADDRESS_BOOK_PATH.exists():
        return {}
    try:
        data = json.loads(ADDRESS_BOOK_PATH.read_text())
    except json.JSONDecodeError:
        return {}
    people = data.get("people", {})
    return people if isinstance(people, dict) else {}


def save_address_book(people: dict[str, dict[str, Any]]) -> None:
    ADDRESS_BOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    ADDRESS_BOOK_PATH.write_text(json.dumps({"people": people}, indent=2, sort_keys=True) + "\n")


def update_person(name: str, **fields) -> dict[str, Any]:
    people = load_address_book()
    person = people.get(name, {"name": name, "created_at": time.strftime("%Y-%m-%d %H:%M:%S")})
    person.update(fields)
    person["name"] = name
    person["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    people[name] = person
    save_address_book(people)
    return person


def people_payload() -> list[dict[str, Any]]:
    names, _ = load_known_faces()
    people = load_address_book()
    for name in names:
        people.setdefault(name, {"name": name})

    result = []
    for name in sorted(people):
        person = dict(people[name])
        person["name"] = name
        photo = person.get("profile_photo", "")
        person["profile_photo_url"] = f"/address-book/photo/{name}" if photo and (PROJECT_ROOT / photo).exists() else ""
        result.append(person)
    return result


def save_profile_image(name: str, image: np.ndarray, source: str) -> str:
    PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    path = PROFILE_DIR / f"{safe_name(name)}.jpg"
    cv2.imwrite(str(path), image)
    rel_path = str(path.relative_to(PROJECT_ROOT))
    update_person(name, profile_photo=rel_path, photo_source=source)
    return rel_path


def enroll_from_image(name: str, image: np.ndarray, source: str) -> tuple[bool, str]:
    if image is None or image.size == 0:
        return False, "No image data was found."

    detector, recognizer = create_detector(image.shape[1], image.shape[0])
    faces = detect_faces(detector, image)
    if len(faces) != 1:
        return False, f"Expected exactly 1 face in the image, found {len(faces)}."

    embedding = face_embedding(recognizer, image, faces[0])
    upsert_known_face(name, embedding)
    x, y, w, h = face_box(faces[0])
    crop = image[max(0, y): y + h, max(0, x): x + w]
    save_profile_image(name, crop if crop.size else image, source)
    return True, f"Updated {name} from {source} image."


def enroll_from_embedding(name: str, embedding: np.ndarray, image: np.ndarray | None, source: str) -> tuple[bool, str]:
    if embedding is None or embedding.size == 0:
        return False, "No face embedding was found for this entry."
    upsert_known_face(name, embedding)
    if image is not None and image.size:
        save_profile_image(name, image, source)
    return True, f"Enrolled {name} from {source}."


def update_status(**kwargs) -> None:
    with status_lock:
        latest_status.update(kwargs)
        latest_status["updated_at"] = time.time()


def current_status() -> dict:
    with status_lock:
        data = dict(latest_status)
    cfg = get_camera_config()
    names, _ = load_known_faces()
    data.update(
        {
            "camera_host": cfg.host,
            "camera_user": cfg.user,
            "camera_password_set": bool(cfg.password),
            "rtsp_path": cfg.rtsp_path,
            "known_faces": names,
            "entries": count_entries(),
            "entry_capture_enabled": entry_capture_enabled,
            "deepstream": _deepstream_version,
        }
    )
    return data


def _refresh_dedup_cache(cfg) -> None:
    global _dedup_cache_loaded_at
    entries = load_entries(limit=500)
    now = time.time()
    cache = []
    for entry in entries:
        try:
            ts = time.mktime(time.strptime(entry.get("timestamp", ""), "%Y-%m-%d %H:%M:%S"))
        except ValueError:
            continue
        if now - ts > cfg.entry_dedup_seconds:
            continue
        emb = entry_embedding(entry)
        if emb is not None:
            cache.append((entry.get("name", "unknown"), emb, ts))
    with _dedup_cache_lock:
        _dedup_cache[:] = cache
        _dedup_cache_loaded_at = now


def find_recent_logged_key(name: str, embedding: np.ndarray, cfg) -> str | None:
    global _dedup_cache_loaded_at
    now = time.time()
    if now - _dedup_cache_loaded_at > _DEDUP_CACHE_TTL:
        _refresh_dedup_cache(cfg)

    with _dedup_cache_lock:
        cache = list(_dedup_cache)

    emb = embedding.reshape(-1)
    for entry_name, other, _ts in cache:
        if name != "unknown" and entry_name == name:
            return f"known:{name}"
        if float(other @ emb) >= cfg.entry_unknown_similarity:
            return "entry:cached"
    return None


def pending_key(name: str, embedding: np.ndarray, cfg) -> str:
    if name != "unknown":
        return f"known:{name}"

    with entry_lock:
        for key, candidate in pending_entries.items():
            if float(candidate.embedding @ embedding.reshape(-1)) >= cfg.entry_unknown_similarity:
                return key
    return f"pending:{time.time():.3f}"


def track_entry_candidate(name: str, score: float, embedding: np.ndarray, frame: np.ndarray, box: tuple[int, int, int, int], cfg) -> None:
    if find_recent_logged_key(name, embedding, cfg):
        return

    x, y, w, h = box
    pad_x = max(12, int(w * 0.25))
    pad_y = max(12, int(h * 0.35))
    left = max(0, x - pad_x)
    top = max(0, y - pad_y)
    right = min(frame.shape[1], x + w + pad_x)
    bottom = min(frame.shape[0], y + h + pad_y)
    face_image = frame[top:bottom, left:right].copy()
    if face_image.size == 0:
        return

    key = pending_key(name, embedding, cfg)
    now = time.time()
    quality = face_quality(face_image, box)
    with entry_lock:
        candidate = pending_entries.get(key)
        if candidate is None:
            pending_entries[key] = EntryCandidate(
                key=key,
                first_seen=now,
                last_seen=now,
                name=name,
                score=score,
                embedding=embedding.copy(),
                best_quality=quality,
                face_image=face_image,
                full_image=frame.copy(),
            )
            return

        candidate.last_seen = now
        if name != "unknown" and candidate.name == "unknown":
            candidate.name = name
        if quality > candidate.best_quality:
            candidate.score = score
            candidate.embedding = embedding.copy()
            candidate.best_quality = quality
            candidate.face_image = face_image
            candidate.full_image = frame.copy()


def flush_entry_candidates(cfg) -> None:
    global _dedup_cache_loaded_at
    now = time.time()
    ready = []
    with entry_lock:
        for key, candidate in list(pending_entries.items()):
            observed_long_enough = now - candidate.first_seen >= cfg.entry_observe_seconds
            disappeared = now - candidate.last_seen >= 2.0
            if observed_long_enough or disappeared:
                ready.append(candidate)
                del pending_entries[key]

    for candidate in ready:
        if not find_recent_logged_key(candidate.name, candidate.embedding, cfg):
            append_entry(candidate)
            _dedup_cache_loaded_at = 0.0
    if ready:
        update_status(entries=count_entries())


def process_frame_for_entries(frame: np.ndarray, detector, recognizer, names: list[str], known: np.ndarray, cfg) -> list[dict]:
    detected = []
    faces = detect_faces(detector, frame)
    for face in faces:
        emb = face_embedding(recognizer, frame, face)
        name, score = match_face(emb, names, known, threshold=cfg.face_match_threshold)
        x, y, w, h = face_box(face)
        match = FaceMatch(name=name, score=score, box=(x, y, w, h))
        detected.append({"name": name, "score": round(score, 3), "box": match.box})
        remember_crop(name, frame[max(0, y): y + h, max(0, x): x + w])
        if entry_capture_enabled:
            track_entry_candidate(name, score, emb, frame, match.box, cfg)
    if entry_capture_enabled:
        flush_entry_candidates(cfg)
    return detected


def entry_capture_loop() -> None:
    cfg = get_camera_config()
    while True:
        cap = open_capture(cfg.web_rtsp_url, latency_ms=cfg.rtsp_latency_ms, protocols=cfg.rtsp_protocols)
        if not cap.isOpened():
            update_status(stream="error", last_error="Background capture could not open RTSP stream.")
            time.sleep(5)
            continue

        ok, raw_frame = cap.read()
        if not ok or raw_frame is None:
            update_status(stream="error", last_error="Background capture opened RTSP but read no frame.")
            cap.release()
            time.sleep(5)
            continue

        frame = resize_for_web(raw_frame, cfg.web_frame_width)
        detector, recognizer = create_detector(frame.shape[1], frame.shape[0])
        names, known = load_known_faces()
        known_faces_mtime = KNOWN_FACES_PATH.stat().st_mtime if KNOWN_FACES_PATH.exists() else 0.0
        frame_count = 0
        detected = []
        update_status(stream="running", last_error="")

        while True:
            loop_started = time.monotonic()
            ok, raw_frame = cap.read()
            if not ok or raw_frame is None:
                update_status(stream="waiting", last_error="Background capture lost camera frame.")
                cap.release()
                time.sleep(1)
                break

            frame_count += 1
            frame = resize_for_web(raw_frame, cfg.web_frame_width)
            try:
                ran_detection = frame_count == 1 or frame_count % cfg.web_detect_every == 0
                if ran_detection:
                    current_mtime = KNOWN_FACES_PATH.stat().st_mtime if KNOWN_FACES_PATH.exists() else 0.0
                    if current_mtime != known_faces_mtime:
                        names, known = load_known_faces()
                        known_faces_mtime = current_mtime

                    detected = process_frame_for_entries(frame, detector, recognizer, names, known, cfg)
                for face in detected:
                    draw_match(frame, FaceMatch(name=face["name"], score=face["score"], box=tuple(face["box"])))
                publish_frame(frame, cfg.web_jpeg_quality)
                if frame_count % 30 == 0:
                    snapshot = DATA_DIR / "snapshots" / "latest-web.jpg"
                    snapshot.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(snapshot), frame)
                if ran_detection and detected:
                    remember_faces(detected)
                update_status(stream="running", faces=detected, frames=frame_count)
            except Exception as exc:
                update_status(last_error=f"Background capture: {exc}")

            elapsed = time.monotonic() - loop_started
            sleep_for = (1.0 / cfg.web_max_fps) - elapsed
            if sleep_for > 0:
                time.sleep(sleep_for)


def start_entry_capture_thread() -> None:
    global capture_thread_started
    if os.environ.get("ENTRY_CAPTURE_BACKGROUND", "1") == "0":
        return
    with capture_thread_lock:
        if capture_thread_started:
            return
        thread = threading.Thread(target=entry_capture_loop, name="entry-capture", daemon=True)
        thread.start()
        capture_thread_started = True


def seed_address_book_from_known_faces() -> None:
    names, _ = load_known_faces()
    people = load_address_book()
    changed = False
    for name in names:
        if name not in people:
            people[name] = {
                "name": name,
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            changed = True
    if changed:
        save_address_book(people)


def remember_faces(faces: list[dict]) -> None:
    if not faces:
        return

    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    with status_lock:
        recent_faces = list(latest_status.get("recent_faces", []))
        for face in faces:
            recent_faces.insert(
                0,
                {
                    "name": face["name"],
                    "score": face["score"],
                    "timestamp": timestamp,
                },
            )
        latest_status["recent_faces"] = recent_faces[:10]
        latest_status["updated_at"] = time.time()


def remember_crop(name: str, crop) -> None:
    if name == "unknown" or crop is None or crop.size == 0:
        return
    ok, encoded = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        return
    with latest_crops_lock:
        latest_crops[name] = encoded.tobytes()


def resize_for_web(frame, target_width: int):
    height, width = frame.shape[:2]
    if width <= target_width:
        return frame
    scale = target_width / width
    return cv2.resize(frame, (target_width, int(height * scale)), interpolation=cv2.INTER_AREA)


def publish_frame(frame: np.ndarray, quality: int) -> None:
    global latest_jpeg, latest_frame_id
    ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return
    with latest_frame_lock:
        latest_jpeg = encoded.tobytes()
        latest_frame_id += 1
        latest_frame_lock.notify_all()


def cached_video_frames():
    last_seen_id = -1
    while True:
        with latest_frame_lock:
            latest_frame_lock.wait_for(lambda: latest_jpeg is not None and latest_frame_id != last_seen_id, timeout=2.0)
            if latest_jpeg is None:
                continue
            frame = latest_jpeg
            last_seen_id = latest_frame_id
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"


# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    backup_db()
    start_entry_capture_thread()
    yield


app = FastAPI(lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(PROJECT_ROOT / "web" / "static")), name="static")
templates = Jinja2Templates(directory=str(PROJECT_ROOT / "web" / "templates"))


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/")
def index(request: Request):
    seed_address_book_from_known_faces()
    return templates.TemplateResponse(request, "index.html")


@app.get("/api/status")
def api_status():
    return current_status()


@app.get("/video.mjpg")
def video():
    return StreamingResponse(
        cached_video_frames(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/snapshot")
def snapshot():
    path = DATA_DIR / "snapshots" / "latest-web.jpg"
    if not path.exists():
        path = DATA_DIR / "snapshots" / "stream-check.jpg"
    if not path.exists():
        raise HTTPException(status_code=404, detail="No snapshot yet")
    return FileResponse(path)


@app.post("/api/enroll")
def enroll(name: str = Form(...)):
    if not name.strip():
        return JSONResponse({"ok": False, "error": "Name is required"}, status_code=400)
    cmd = ["python3", str(PROJECT_ROOT / "scripts" / "enroll_face.py"), "--name", name.strip()]
    proc = subprocess.Popen(cmd, cwd=str(PROJECT_ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return {"ok": True, "pid": proc.pid, "message": f"Enrollment started for {name}. Watch terminal logs if running foreground."}


@app.get("/api/address-book")
def api_address_book():
    seed_address_book_from_known_faces()
    return {"people": people_payload()}


@app.post("/api/address-book/upload")
async def api_address_book_upload(name: str = Form(...), photo: UploadFile = File(...)):
    name = name.strip()
    if not name:
        return JSONResponse({"ok": False, "error": "Name is required."}, status_code=400)
    if not photo.filename:
        return JSONResponse({"ok": False, "error": "Photo is required."}, status_code=400)

    raw = await photo.read()
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return JSONResponse({"ok": False, "error": "Could not read that image."}, status_code=400)

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    upload_path = UPLOAD_DIR / f"{safe_name(name)}-{int(time.time())}.jpg"
    cv2.imwrite(str(upload_path), image)
    ok, message = enroll_from_image(name, image, "uploaded")
    status_code = 200 if ok else 400
    return JSONResponse({"ok": ok, "message": message, "error": "" if ok else message, "people": people_payload()}, status_code=status_code)


@app.get("/api/entries")
def api_entries(scope: str = "all", day: str = "", search: str = "", limit: int = 200):
    limit = max(1, min(500, limit))
    return {"entries": query_entries(limit=limit, scope=scope, day=day.strip(), search=search.strip())}


@app.post("/api/entries/{entry_id}/enroll")
def api_entry_enroll(entry_id: str, name: str = Form(...)):
    name = name.strip()
    if not name:
        return JSONResponse({"ok": False, "error": "Name is required."}, status_code=400)

    entry = get_entry_by_id(entry_id)
    if not entry:
        return JSONResponse({"ok": False, "error": "Entry was not found."}, status_code=404)

    embedding = entry_embedding(entry)
    image = None
    face_path = PROJECT_ROOT / entry.get("face_image", "")
    if face_path.exists():
        image = cv2.imread(str(face_path))
    ok, message = enroll_from_embedding(name, embedding, image, "entry log")
    if not ok:
        return JSONResponse({"ok": False, "error": message}, status_code=400)
    update_entry_name(entry_id, name)
    return {"ok": True, "message": message, "entries": query_entries(limit=200), "people": people_payload()}


@app.delete("/api/entries/{entry_id}")
def api_entry_delete(entry_id: str):
    ok = delete_entry(entry_id)
    if not ok:
        return JSONResponse({"ok": False, "error": "Entry was not found."}, status_code=404)
    return {"ok": True, "message": "Entry deleted.", "entries": query_entries(limit=200)}


@app.post("/api/capture/toggle")
def api_capture_toggle():
    global entry_capture_enabled
    entry_capture_enabled = not entry_capture_enabled
    return {"ok": True, "entry_capture_enabled": entry_capture_enabled}


@app.get("/entry-log/image/{image_path:path}")
def entry_log_image(image_path: str):
    path = PROJECT_ROOT / image_path
    try:
        path.relative_to(PROJECT_ROOT / "data" / "entry_log")
    except ValueError:
        raise HTTPException(status_code=404, detail="Not found")
    if not path.exists():
        raise HTTPException(status_code=404, detail="Not found")
    return FileResponse(path)


@app.post("/api/address-book/capture")
def api_address_book_capture(name: str = Form(...)):
    name = name.strip()
    if not name:
        return JSONResponse({"ok": False, "error": "Name is required."}, status_code=400)

    with latest_crops_lock:
        raw = latest_crops.get(name)
    if not raw:
        return JSONResponse({"ok": False, "error": f"No recent camera crop for {name}. Keep them visible in the stream first."}, status_code=404)

    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    save_profile_image(name, image, "camera")
    return {"ok": True, "message": f"Updated {name} from the latest camera crop.", "people": people_payload()}


@app.delete("/api/address-book/{name}")
def api_address_book_forget(name: str):
    global _dedup_cache_loaded_at
    removed_face = remove_known_face(name)
    people = load_address_book()
    people.pop(name, None)
    save_address_book(people)
    _dedup_cache_loaded_at = 0.0
    if not removed_face and name not in people:
        return JSONResponse({"ok": False, "error": f"{name} was not found."}, status_code=404)
    return {"ok": True, "message": f"Forgot {name}.", "people": people_payload()}


@app.get("/address-book/photo/{name}")
def address_book_photo(name: str):
    person = load_address_book().get(name)
    if not person:
        raise HTTPException(status_code=404, detail="Not found")
    photo = person.get("profile_photo", "")
    path = PROJECT_ROOT / photo
    if not photo or not path.exists():
        raise HTTPException(status_code=404, detail="Not found")
    return FileResponse(path)
