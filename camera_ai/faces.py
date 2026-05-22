from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from camera_ai.config import KNOWN_FACES_PATH, MODEL_DIR


FACE_DETECTOR_MODEL = MODEL_DIR / "face_detection_yunet_2023mar.onnx"
FACE_RECOGNIZER_MODEL = MODEL_DIR / "face_recognition_sface_2021dec.onnx"


@dataclass
class FaceMatch:
    name: str
    score: float
    box: tuple[int, int, int, int]


def require_models() -> None:
    missing = [str(p) for p in (FACE_DETECTOR_MODEL, FACE_RECOGNIZER_MODEL) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing model files:\n"
            + "\n".join(missing)
            + "\nRun: ./scripts/download_models.sh"
        )


def create_detector(width: int, height: int):
    require_models()
    detector = cv2.FaceDetectorYN_create(
        str(FACE_DETECTOR_MODEL),
        "",
        (width, height),
        score_threshold=0.75,
        nms_threshold=0.3,
        top_k=5000,
    )
    recognizer = cv2.FaceRecognizerSF_create(str(FACE_RECOGNIZER_MODEL), "")
    return detector, recognizer


def detect_faces(detector, frame: np.ndarray) -> np.ndarray:
    height, width = frame.shape[:2]
    detector.setInputSize((width, height))
    _, faces = detector.detect(frame)
    if faces is None:
        return np.empty((0, 15), dtype=np.float32)
    return faces


def face_embedding(recognizer, frame: np.ndarray, face: np.ndarray) -> np.ndarray:
    aligned = recognizer.alignCrop(frame, face)
    feature = recognizer.feature(aligned)
    feature = np.asarray(feature, dtype=np.float32).reshape(-1)
    norm = np.linalg.norm(feature)
    if norm:
        feature = feature / norm
    return feature


def save_known_faces(names: list[str], embeddings: np.ndarray, path: Path = KNOWN_FACES_PATH) -> None:
    import time as _time
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        backup = path.with_name(path.name + ".bak-" + _time.strftime("%Y%m%d-%H%M%S"))
        import shutil as _shutil
        _shutil.copy2(path, backup)
        # Keep only the 5 most recent backups
        backups = sorted(path.parent.glob(path.name + ".bak-*"))
        for old in backups[:-5]:
            old.unlink(missing_ok=True)
    np.savez_compressed(path, names=np.asarray(names), embeddings=embeddings.astype(np.float32))


def load_known_faces(path: Path = KNOWN_FACES_PATH) -> tuple[list[str], np.ndarray]:
    if not path.exists():
        return [], np.empty((0, 128), dtype=np.float32)
    data = np.load(path, allow_pickle=False)
    return [str(x) for x in data["names"].tolist()], data["embeddings"].astype(np.float32)


def append_known_face(name: str, embedding: np.ndarray, path: Path = KNOWN_FACES_PATH) -> None:
    names, embeddings = load_known_faces(path)
    names.append(name)
    embeddings = np.vstack([embeddings, embedding.reshape(1, -1)]) if embeddings.size else embedding.reshape(1, -1)
    save_known_faces(names, embeddings, path)


def upsert_known_face(name: str, embedding: np.ndarray, path: Path = KNOWN_FACES_PATH) -> None:
    names, embeddings = load_known_faces(path)
    embedding = embedding.reshape(1, -1)
    keep = [i for i, existing_name in enumerate(names) if existing_name != name]
    names = [names[i] for i in keep] + [name]
    if embeddings.size:
        embeddings = np.vstack([embeddings[keep], embedding])
    else:
        embeddings = embedding
    save_known_faces(names, embeddings, path)


def remove_known_face(name: str, path: Path = KNOWN_FACES_PATH) -> bool:
    names, embeddings = load_known_faces(path)
    keep = [i for i, n in enumerate(names) if n != name]
    if len(keep) == len(names):
        return False
    names = [names[i] for i in keep]
    embeddings = embeddings[keep] if embeddings.size else embeddings
    save_known_faces(names, embeddings, path)
    return True


def match_face(embedding: np.ndarray, names: list[str], embeddings: np.ndarray, threshold: float = 0.45) -> tuple[str, float]:
    if not names or embeddings.size == 0:
        return "unknown", 0.0

    scores = embeddings @ embedding.reshape(-1)
    best_idx = int(np.argmax(scores))
    score = float(scores[best_idx])
    if score < threshold:
        return "unknown", score
    return names[best_idx], score


def face_box(face: np.ndarray) -> tuple[int, int, int, int]:
    x, y, w, h = face[:4].astype(int).tolist()
    return x, y, w, h


def draw_match(frame: np.ndarray, match: FaceMatch) -> None:
    x, y, w, h = match.box
    color = (0, 180, 0) if match.name != "unknown" else (0, 160, 255)
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    label = f"{match.name} {match.score:.2f}"
    cv2.putText(frame, label, (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
