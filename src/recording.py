"""Local sanitized frames and JSONL. Only events from this project are recorded."""
from dataclasses import asdict
import json
from pathlib import Path
import time
from uuid import uuid4

import cv2

from .images import ROOT, pixels, read_image, save_image

# Includes all known standard chat history and input locations in project fixtures.
CHAT_REGION = (0, 0.03, .30, .53)
SAFE_FIELDS = {"chapter", "act", "wave", "enemies", "currency", "base_health", "auto_upgrade",
               "observed_units", "placement_validity"}


def redact(frame, overlays=()):
    output = frame.copy()
    boxes = [CHAT_REGION]
    boxes.extend(item.bbox for item in overlays if item.name == "CHAT_OPEN" and item.bbox)
    for box in boxes:
        x, y, right, bottom = pixels(box, output.shape)
        output[y:bottom, x:right] = 0
    return output


def sanitized(result):
    data = result.to_dict()
    data["ocr"] = {name: value for name, value in data["ocr"].items()
                   if name in {"hud", "currency", "enemies"}}
    data["fields"] = {name: value for name, value in data["fields"].items() if name in SAFE_FIELDS}
    for item in [data["state"], *data["overlays"]]:
        if item["evidence"] and "provisional OCR" in item["evidence"][0]:
            item["text"] = None
    return data


def replay_ocr(row):
    """Legacy asynchronous readings can represent an earlier frame in the match."""
    text = dict(row["result"].get("ocr", {}))
    text.pop("currency", None)
    if "hud" in text:
        text["hud"] = "\n".join(line for line in text["hud"].splitlines() if "wave" not in line.lower())
    return text


class Recorder:
    def __init__(self, directory=None):
        session_name = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:6]
        self.directory = Path(directory) if directory is not None else ROOT/"recordings"/session_name
        self.directory.mkdir(parents=True, exist_ok=True)
        self.log = (self.directory/"session.jsonl").open("x", encoding="utf-8")
        self.start = time.monotonic()
        self.index = 0

    def write(self, row):
        self.log.write(json.dumps({"offset": time.monotonic()-self.start,
                                   "timestamp": time.time(), **row}, ensure_ascii=False) + "\n")
        self.log.flush()

    def frame(self, frame, client, result, cursor=None, calibration=None):
        if frame.shape[:2] != (client.height, client.width):
            raise ValueError("Recording frame does not match Roblox client dimensions")
        if any(item.name == "CHAT_OPEN" for item in result.overlays):
            self.event("frame withheld for chat")
            return
        relative = f"frames/{self.index:06d}.jpg"
        save_image(self.directory/relative, redact(frame, result.overlays))
        self.write({"type": "frame", "file": relative, "window": asdict(client),
                    "cursor": cursor, "result": sanitized(result), "calibration": calibration})
        self.index += 1

    def event(self, label, error=None):
        self.write({"type": "event", "event": label, "error": error})

    def close(self):
        self.log.close()


class Replay:
    def __init__(self, directory):
        self.directory = Path(directory)
        rows = (self.directory/"session.jsonl").read_text(encoding="utf-8").splitlines()
        self.rows = [json.loads(row) for row in rows if row.strip()]
        self.frames = [row for row in self.rows if row["type"] == "frame"]
        if not self.frames:
            raise ValueError("The recording contains no saved frames")
        self.index = 0

    def step(self):
        if self.index >= len(self.frames):
            return None
        row = self.frames[self.index]
        target = (self.directory/row["file"]).resolve()
        if not target.is_relative_to(self.directory.resolve()):
            raise ValueError("A replay image points outside the recording")
        frame = read_image(target)
        self.index += 1
        return frame, row

    def delay_ms(self, speed=1):
        if speed <= 0:
            raise ValueError("Replay speed must be positive")
        if not 0 < self.index < len(self.frames):
            return 0
        return max(1, round(1000*(self.frames[self.index]["offset"] -
                                  self.frames[self.index-1]["offset"])/speed))


def compare(directory, detector):
    before = Replay(directory)
    changed = []
    while (item := before.step()) is not None:
        frame, row = item
        after = detector.detect(frame, timestamp=row["timestamp"], cursor=row.get("cursor")).to_dict()
        old = row["result"]
        old_state, new_state = old["state"]["name"], after["state"]["name"]
        old_overlays = sorted(item["name"] for item in old["overlays"])
        new_overlays = sorted(item["name"] for item in after["overlays"])
        if (old_state, old_overlays) != (new_state, new_overlays):
            changed.append({"file": row["file"], "was": [old_state, old_overlays],
                            "now": [new_state, new_overlays]})
    return {"frames": len(before.frames), "changed": changed}


if __name__ == "__main__":
    import argparse
    from .perception import Detector

    parser = argparse.ArgumentParser(description="Compare visual detections on an offline session")
    parser.add_argument("directory")
    args = parser.parse_args()
    print(json.dumps(compare(args.directory, Detector()), indent=2))
