import re
import threading
import urllib.request
from pathlib import Path

from fastapi import HTTPException
from pydantic import BaseModel

from constants import settings


ZOO = "https://github.com/opencv/opencv_zoo/raw/main/models"
DETECTOR_URL = f"{ZOO}/face_detection_yunet/face_detection_yunet_2023mar.onnx"
RECOGNIZER_URL = f"{ZOO}/face_recognition_sface/face_recognition_sface_2021dec.onnx"
PICTURE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
# YuNet misses faces larger than a few hundred pixels, so big pictures are shrunk before detection.
DETECTION_SIDE = 640

_MODELS = None
_MODELS_LOCK = threading.Lock()


class CVFace(BaseModel):
    name: str | None
    similarity: float
    bbox: list[int]


def _weights(url: str) -> str:
    path = settings.CV_WEIGHTS_DIR / url.rsplit("/", 1)[-1]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part")
        try:
            urllib.request.urlretrieve(url, partial)
        except OSError as exc:
            raise HTTPException(status_code=503, detail=f"Could not download {url}: {exc}") from exc
        partial.replace(path)
    return str(path)


def _get_models():
    global _MODELS
    with _MODELS_LOCK:
        if _MODELS is None:
            import cv2

            detector = cv2.FaceDetectorYN.create(_weights(DETECTOR_URL), "", (320, 320), settings.CV_FACE_DETECTION_THRESHOLD)
            recognizer = cv2.FaceRecognizerSF.create(_weights(RECOGNIZER_URL), "")
            _MODELS = (detector, recognizer)
        return _MODELS


def _embed(image) -> list[tuple[list[int], object]]:
    """Returns (bbox, feature) for every face in a PIL RGB image, largest first."""
    import numpy as np

    detector, recognizer = _get_models()
    scale = min(1.0, DETECTION_SIDE / max(image.size))
    small = image.resize((round(image.width * scale), round(image.height * scale)))
    pixels = np.asarray(small)[:, :, ::-1].copy()
    detector.setInputSize(small.size)
    _, found = detector.detect(pixels)
    faces = []
    for row in found if found is not None else []:
        left, top, width, height = (float(value) / scale for value in row[:4])
        feature = recognizer.feature(recognizer.alignCrop(pixels, row))
        bbox = [round(left), round(top), round(left + width), round(top + height)]
        faces.append((bbox, feature.copy()))
    return sorted(faces, key=lambda face: (face[0][2] - face[0][0]) * (face[0][3] - face[0][1]), reverse=True)


def _similarity(first, second) -> float:
    import numpy as np

    first, second = np.ravel(first), np.ravel(second)
    return float(np.dot(first, second) / (np.linalg.norm(first) * np.linalg.norm(second)))


def _known_faces() -> list[tuple[str, object]]:
    from PIL import Image

    known = []
    for path in sorted(settings.ASSETS_FACES_DIR.glob("*")):
        if path.suffix.lower() not in PICTURE_SUFFIXES:
            continue
        faces = _embed(Image.open(path).convert("RGB"))
        if faces:
            known.append((path.stem, faces[0][1]))
    return known


def recognize(image) -> list[CVFace]:
    faces = _embed(image)
    known = _known_faces() if faces else []
    results = []
    for bbox, feature in faces:
        name, best = None, 0.0
        for candidate, reference in known:
            score = _similarity(feature, reference)
            if score > best:
                name, best = candidate, score
        if best < settings.CV_FACE_MATCH_THRESHOLD:
            name = None
        results.append(CVFace(name=name, similarity=round(best, 4), bbox=bbox))
    return results


def remember(name: str, image) -> Path:
    cleaned = re.sub(r"[^\w ]", "", name).strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail="A name needs at least one letter or digit.")
    if not _embed(image):
        raise HTTPException(status_code=422, detail="No face found in that picture.")
    settings.ASSETS_FACES_DIR.mkdir(parents=True, exist_ok=True)
    destination = settings.ASSETS_FACES_DIR / f"{cleaned}.jpg"
    image.save(destination, quality=92)
    return destination
