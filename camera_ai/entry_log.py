from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from camera_ai.config import DATA_DIR, PROJECT_ROOT


ENTRY_DIR = DATA_DIR / "entry_log"
ENTRY_IMAGE_DIR = ENTRY_DIR / "snapshots"
ENTRY_LOG_PATH = ENTRY_DIR / "entries.jsonl"
ENTRY_DB_PATH = ENTRY_DIR / "entries.db"


@dataclass
class EntryCandidate:
    key: str
    first_seen: float
    last_seen: float
    name: str
    score: float
    embedding: np.ndarray
    best_quality: float
    face_image: np.ndarray
    full_image: np.ndarray


def _now_label() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


def public_path(path: Path) -> str:
    return str(path.relative_to(PROJECT_ROOT))


def image_url(path: str) -> str:
    return f"/entry-log/image/{path}" if path else ""


def backup_db() -> None:
    if not ENTRY_DB_PATH.exists():
        return
    import shutil
    stamp = time.strftime("%Y%m%d")
    backup = ENTRY_DB_PATH.with_name(f"entries.bak-{stamp}.db")
    if not backup.exists():
        shutil.copy2(ENTRY_DB_PATH, backup)
    # Keep only 7 most recent daily backups
    backups = sorted(ENTRY_DIR.glob("entries.bak-*.db"))
    for old in backups[:-7]:
        old.unlink(missing_ok=True)


def connect_db() -> sqlite3.Connection:
    ENTRY_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(ENTRY_DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS entries (
            id TEXT PRIMARY KEY,
            timestamp TEXT NOT NULL,
            name TEXT NOT NULL DEFAULT 'unknown',
            score REAL NOT NULL DEFAULT 0,
            quality REAL NOT NULL DEFAULT 0,
            face_image TEXT NOT NULL,
            full_image TEXT NOT NULL,
            embedding TEXT,
            enrolled INTEGER NOT NULL DEFAULT 0,
            updated_at TEXT
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_entries_timestamp ON entries(timestamp DESC)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_entries_name ON entries(name)")
    return conn


def _row_to_entry(row: sqlite3.Row) -> dict:
    entry = dict(row)
    entry["enrolled"] = bool(entry.get("enrolled"))
    embedding = entry.get("embedding")
    if isinstance(embedding, str) and embedding:
        try:
            entry["embedding"] = json.loads(embedding)
        except json.JSONDecodeError:
            entry["embedding"] = []
    else:
        entry["embedding"] = []
    entry["face_image_url"] = image_url(entry.get("face_image", ""))
    entry["full_image_url"] = image_url(entry.get("full_image", ""))
    return entry


def _legacy_json_entries() -> list[dict]:
    if not ENTRY_LOG_PATH.exists():
        return []

    entries = []
    for line in ENTRY_LOG_PATH.read_text().splitlines():
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        entries.append(entry)
    return entries


def migrate_jsonl_to_sqlite() -> None:
    legacy_entries = _legacy_json_entries()
    if not legacy_entries:
        return

    with connect_db() as conn:
        for entry in legacy_entries:
            embedding = entry.get("embedding", [])
            conn.execute(
                """
                INSERT OR IGNORE INTO entries (
                    id, timestamp, name, score, quality, face_image, full_image,
                    embedding, enrolled, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.get("id", ""),
                    entry.get("timestamp", ""),
                    entry.get("name", "unknown"),
                    float(entry.get("score", 0) or 0),
                    float(entry.get("quality", 0) or 0),
                    entry.get("face_image", ""),
                    entry.get("full_image", ""),
                    json.dumps(embedding),
                    1 if entry.get("enrolled") else 0,
                    entry.get("updated_at"),
                ),
            )


def face_quality(face_image: np.ndarray, box: tuple[int, int, int, int]) -> float:
    if face_image is None or face_image.size == 0:
        return 0.0

    gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    _, _, width, height = box
    area = max(0, width) * max(0, height)
    return area + min(sharpness, 1000.0) * 25.0


def get_entry_by_id(entry_id: str) -> dict | None:
    with connect_db() as conn:
        row = conn.execute("SELECT * FROM entries WHERE id = ?", (entry_id,)).fetchone()
    return _row_to_entry(row) if row else None


def count_entries() -> int:
    with connect_db() as conn:
        row = conn.execute("SELECT COUNT(*) FROM entries").fetchone()
    return row[0] if row else 0


def load_entries(limit: int | None = None) -> list[dict]:
    return query_entries(limit=limit)


def query_entries(
    *,
    limit: int | None = None,
    scope: str = "all",
    day: str = "",
    search: str = "",
) -> list[dict]:
    migrate_jsonl_to_sqlite()
    clauses = []
    params: list[object] = []

    if scope == "unknown":
        clauses.append("name = 'unknown'")
    elif scope == "known":
        clauses.append("name != 'unknown'")
    elif scope == "enrolled":
        clauses.append("enrolled = 1")

    if day:
        clauses.append("timestamp >= ? AND timestamp < datetime(?, '+1 day')")
        params.extend([f"{day} 00:00:00", f"{day} 00:00:00"])

    if search:
        clauses.append("(name LIKE ? OR timestamp LIKE ?)")
        like = f"%{search}%"
        params.extend([like, like])

    sql = "SELECT * FROM entries"
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    sql += " ORDER BY timestamp DESC, id DESC"
    if limit:
        sql += " LIMIT ?"
        params.append(limit)

    with connect_db() as conn:
        rows = conn.execute(sql, params).fetchall()
    return [_row_to_entry(row) for row in rows]


def append_entry(candidate: EntryCandidate) -> dict:
    ENTRY_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    ENTRY_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    entry_id = f"{_now_label()}-{uuid4().hex[:8]}"
    face_path = ENTRY_IMAGE_DIR / f"{entry_id}-face.jpg"
    full_path = ENTRY_IMAGE_DIR / f"{entry_id}-full.jpg"
    cv2.imwrite(str(face_path), candidate.face_image, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    cv2.imwrite(str(full_path), candidate.full_image, [int(cv2.IMWRITE_JPEG_QUALITY), 82])

    entry = {
        "id": entry_id,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "name": candidate.name,
        "score": round(candidate.score, 3),
        "quality": round(candidate.best_quality, 1),
        "face_image": public_path(face_path),
        "full_image": public_path(full_path),
        "embedding": candidate.embedding.astype(float).round(6).tolist(),
        "enrolled": candidate.name != "unknown",
    }

    with connect_db() as conn:
        conn.execute(
            """
            INSERT INTO entries (
                id, timestamp, name, score, quality, face_image, full_image,
                embedding, enrolled, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                entry["id"],
                entry["timestamp"],
                entry["name"],
                entry["score"],
                entry["quality"],
                entry["face_image"],
                entry["full_image"],
                json.dumps(entry["embedding"]),
                1 if entry["enrolled"] else 0,
                None,
            ),
        )

    entry["face_image_url"] = image_url(entry["face_image"])
    entry["full_image_url"] = image_url(entry["full_image"])
    return entry


def update_entry_name(entry_id: str, name: str) -> dict | None:
    migrate_jsonl_to_sqlite()
    updated_at = time.strftime("%Y-%m-%d %H:%M:%S")
    with connect_db() as conn:
        result = conn.execute(
            """
            UPDATE entries
            SET name = ?, enrolled = 1, updated_at = ?
            WHERE id = ?
            """,
            (name, updated_at, entry_id),
        )
        if result.rowcount == 0:
            return None
        row = conn.execute("SELECT * FROM entries WHERE id = ?", (entry_id,)).fetchone()
    return _row_to_entry(row) if row else None


def delete_entry(entry_id: str) -> bool:
    migrate_jsonl_to_sqlite()
    with connect_db() as conn:
        row = conn.execute("SELECT face_image, full_image FROM entries WHERE id = ?", (entry_id,)).fetchone()
        if row is None:
            return False
        conn.execute("DELETE FROM entries WHERE id = ?", (entry_id,))

    for rel in (row["face_image"], row["full_image"]):
        path = PROJECT_ROOT / rel
        if path.exists():
            try:
                path.unlink()
            except OSError:
                pass
    return True


def entry_embedding(entry: dict) -> np.ndarray | None:
    values = entry.get("embedding")
    if not isinstance(values, list):
        return None
    embedding = np.asarray(values, dtype=np.float32).reshape(-1)
    norm = np.linalg.norm(embedding)
    return embedding / norm if norm else None
