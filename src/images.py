from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read_image(path):
    path = Path(path)
    frame = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"Unreadable image: {path}")
    return frame


def save_image(path, frame):
    path = Path(path)
    ok, encoded = cv2.imencode(path.suffix, frame)
    if not ok:
        raise ValueError(f"Cannot encode {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    encoded.tofile(temporary)
    temporary.replace(path)


def pixels(box, shape):
    height, width = shape[:2]
    return tuple(round(v * scale) for v, scale in zip(box, (width, height, width, height)))


def normalized(box, shape):
    height, width = shape[:2]
    return tuple(v / scale for v, scale in zip(box, (width, height, width, height)))


def crop(frame, box):
    x1, y1, x2, y2 = pixels(box, frame.shape)
    return frame[y1:y2, x1:x2]
